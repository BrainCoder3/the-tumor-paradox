"""Replay the four one-epoch native CNN checkpoints on both archived cohorts.

Run from extensions/ or pass --root pointing to the local archive containing
data/peer_protocol_cache, runs/peer_protocol and the pinned upstream_reference.
Only aggregate diagnostics are printed. This script does not train or write results.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "2"

import numpy as np
import torch

import peer_protocol_external as external
import peer_protocol_train as protocol

# The archive was produced on CUDA. CPU kernels differ in accumulation order.
# Require exact class decisions and matrices in addition to probability bounds.
SLICE_TOLERANCE = 2e-4
PATIENT_TOLERANCE = 1e-4


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class ReplayMismatch(ValueError):
    """A non-identifying validation failure suitable for aggregate logs."""


def require(condition, reason):
    if not condition:
        raise ReplayMismatch(reason)


def align(records, level):
    aligned = {}
    for row in records:
        key = (row["patient_id"], int(row["slice_id"]) if level == "slices" else None)
        require(key not in aligned, f"{level}: duplicate observation.")
        aligned[key] = row
    return aligned


def compare_scores(actual, expected, level, tolerance):
    left, right = align(actual, level), align(expected, level)
    require(left.keys() == right.keys(), f"{level}: identities differ.")
    require(
        all(left[k]["label"] == right[k]["label"] for k in left),
        f"{level}: labels differ.",
    )
    values = np.asarray([left[k]["probability"] for k in left])
    archived = np.asarray([right[k]["probability"] for k in left])
    for vectors in (values, archived):
        require(vectors.shape == (len(left), 3), "Missing class scores.")
        require(
            np.isfinite(vectors).all() and (vectors >= 0).all(), "Invalid probability."
        )
        require(
            np.allclose(vectors.sum(1), 1, atol=1e-6, rtol=0), "Invalid softmax sum."
        )
    changed = int(np.count_nonzero(values.argmax(1) != archived.argmax(1)))
    delta = float(np.max(np.abs(values - archived)))
    require(changed == 0, f"{level}: {changed} argmax decisions changed.")
    require(
        delta <= tolerance,
        f"{level}: probability drift {delta:g} exceeded {tolerance:g}.",
    )
    return delta


def check_native(actual, archived, summary, rows):
    slices = {
        (row["patient_id"], int(row["slice_id"])): int(row["label"]) for row in rows
    }
    patients = {(r["patient_id"], None): int(r["label"]) for r in rows}
    errors = []
    for level, target, metric, tolerance in (
        ("slices", slices, "slice_metrics", SLICE_TOLERANCE),
        ("predictions", patients, "metrics", PATIENT_TOLERANCE),
    ):
        observed = align(actual[level], level)
        require(
            {k: row["label"] for k, row in observed.items()} == target,
            "Internal cohort mismatch.",
        )
        errors.append(compare_scores(actual[level], archived[level], level, tolerance))
        for source in (archived, summary):
            require(
                actual[metric] == source[metric],
                f"{level}: metrics or confusion matrix differ.",
            )
    return errors


def check_external(actual, original, source, metrics):
    expected = []
    for row in original:
        prediction = int(row["original_prediction"])
        scores = [float(row[f"original_p{i}"]) for i in range(3)]
        require(
            prediction == np.argmax(scores),
            "External archived class differs from its scores.",
        )
        require(
            row["correct"] == str(prediction == external.LABEL),
            "External correctness flag changed.",
        )
        expected.append(
            {
                "patient_id": row["patient_id"],
                "slice_id": int(row["slice_index"]),
                "label": int(row["label"]),
                "probability": scores,
            }
        )
    expected_keys = {(r["patient_id"], int(r["slice_index"])) for r in source}
    require(
        set(align(expected, "slices")) == expected_keys, "External identities differ."
    )
    require(
        all(r["label"] == external.LABEL for r in expected), "External labels differ."
    )
    error = compare_scores(actual["slices"], expected, "slices", PATIENT_TOLERANCE)
    matrix = actual["metrics"]["confusion_matrix"]
    counts = [metrics["predictions"][str(k)] for k in range(3)]
    require(
        matrix == [[0, 0, 0], [0, 0, 0], counts], "External prediction counts differ."
    )
    hits = matrix[external.LABEL][external.LABEL]
    require(hits == metrics["pituitary_correct"], "Pituitary correct count differs.")
    require(
        hits / len(source) == metrics["sensitivity"], "Pituitary sensitivity differs."
    )
    require(
        external.wilson(hits, len(source)) == metrics["wilson_ci95"],
        "Wilson interval differs.",
    )
    average = np.mean([r["probability"][external.LABEL] for r in actual["slices"]])
    require(
        abs(average - metrics["mean_pituitary_probability"]) <= PATIENT_TOLERANCE,
        "External score drift.",
    )
    return error


def external_inputs(cohort, manifest_hash):
    manifest = cohort / "subset_manifest.csv"
    metadata = cohort / "dataset_metadata.json"
    source = read_csv(manifest)
    description = read_json(metadata)
    report = read_json(cohort / "evaluation/sensitivity.json")
    require(
        description["preview_sha256"] == external.SOURCE_SHA256,
        "External source changed.",
    )
    require(
        protocol.sha256(manifest) == description["subset_manifest_sha256"],
        "External manifest changed.",
    )
    require(
        protocol.sha256(metadata) == report["dataset_metadata_sha256"],
        "External metadata changed.",
    )
    require(
        report["training_manifest_sha256"] == manifest_hash,
        "External run split differs.",
    )
    require(
        len(source)
        == len({r["patient_id"] for r in source})
        == report["patients"]
        == 20,
        "Expected 20 external patients.",
    )
    require(
        [r["patient_id"] for r in source] == description["selected_ids"],
        "External order changed.",
    )
    require(
        all(
            int(r["label"]) == 2 and r["split"] == "external_test_only" for r in source
        ),
        "External class differs.",
    )
    observed = read_csv(cohort / "evaluation/external_predictions.csv")
    require(
        len(observed) == 80 and {r["model"] for r in observed} == set(protocol.MODELS),
        "External run incomplete.",
    )
    return source, observed, report["models"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = perf_counter()
    root = args.root.resolve()
    run = root / "runs/peer_protocol"
    protocol.UPSTREAM = root / "upstream_reference"
    protocol.reference_source()
    import peer_protocol_data as adapter

    adapter.PREPROCESSING_CONFIG = protocol.UPSTREAM / "configs/preprocessing.json"
    summary = read_json(run / "summary.json")
    config = summary["protocol"]
    require(
        config["reference_commit"] == protocol.REFERENCE, "Reference commit differs."
    )
    require(
        config["epochs"] == 1 and config["image_size"] is None,
        "Expected one native epoch.",
    )
    require(
        adapter.CLASS_NAMES == {1: "meningioma", 2: "glioma", 3: "pituitary tumor"},
        "Unknown label order.",
    )
    manifest = run / "splits/local_manifest.csv"
    require(
        protocol.sha256(manifest) == config["manifest_sha256"],
        "Unexpected split manifest.",
    )
    rows = [row for row in protocol.load_manifest(manifest) if row["split"] == "test"]
    require(
        len(rows) == 619 and len({r["patient_id"] for r in rows}) == 47,
        "Expected 619 slices from 47 patients.",
    )
    cache = root / "data/peer_protocol_cache"
    adapter.validate_cache_for_manifest(cache, rows, "test")
    cohort = run / "external"
    source, observations, recorded = external_inputs(cohort, config["manifest_sha256"])
    print("Starting CPU replay (2 threads).", flush=True)
    device = torch.device("cpu")
    for key in protocol.MODELS:
        saved = summary["final"][key]
        require(
            saved["model"] == key and saved["fold"] == "final",
            "Unexpected final model.",
        )
        require(
            saved["selected_epoch"] == saved["epochs"] == 1, "Wrong checkpoint epoch."
        )
        checkpoint = run / "final" / f"{key}.pt"
        require(
            protocol.sha256(checkpoint)
            == saved["checkpoint_sha256"]
            == recorded[key]["checkpoint_sha256"],
            "Checkpoint integrity failed.",
        )
        model = protocol.get_reference_model(key)
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        model.requires_grad_(False).to(memory_format=torch.channels_last).eval()
        dataset = protocol.dataset_for(cache, rows, key, None, saved["seed"], "final")
        actual = protocol.evaluate(model, dataset, device, config["micro_batch"])
        archived = read_json(run / "test" / f"{key}_predictions.json")
        slices, patients = check_native(actual, archived, summary["test"][key], rows)
        foreign = external.ExternalDataset(
            cohort, source, "whole" if key.startswith("A") else "roi", None
        )
        out = protocol.evaluate(model, foreign, device, 4)
        original = [r for r in observations if r["model"] == key]
        foreign_error = check_external(out, original, source, recorded[key])
        print(
            f"{key}: {actual['metrics']['correct']}/47 internal, {out['metrics']['correct']}/20 external; "
            f"max absolute probability errors (slice, patient, external) = "
            f"{slices:.3g}, {patients:.3g}, {foreign_error:.3g}; elapsed {perf_counter() - started:.1f}s",
            flush=True,
        )
    print(
        "PASS: all four one-epoch checkpoints, 619 slices / 47 patients and 20 external cases."
    )


if __name__ == "__main__":
    try:
        main()
    except ReplayMismatch as error:
        sys.exit(f"FAIL: {error}")
    except Exception as error:
        # Upstream exceptions may include patient identifiers or local filenames.
        origin = error.__traceback__
        while origin.tb_next:
            origin = origin.tb_next
        sys.exit(f"FAIL: {type(error).__name__} in {origin.tb_frame.f_code.co_name}.")
