"""Replay all sixteen saved controls from the local 163/35/35-patient experiment."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import context_ablation as context
import regularization
import transfer_learning as transfer
from data import CLASS_NAMES, IMAGE_SIZE
from train import Slices, read_splits, scores_by_patient
from verify_enhancements import read_csv, read_json, sha256


ROOT = Path(__file__).resolve().parent
CPU = torch.device("cpu")
ATOL = 1e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_weights(folder, name, reference):
    path = folder / f"{name}.pt"
    require(
        sha256(path) == reference["checkpoint_sha256"], f"Checkpoint mismatch: {name}."
    )
    return torch.load(path, map_location=CPU, weights_only=True)


def load_model(group, name, weights, record, factory):
    if group == "context":
        model = factory(name.split("_")[0]).to(memory_format=torch.channels_last)
    elif group == "regularization":
        policy = name.split("_", 1)[1]
        dropout, augmentation = regularization.POLICIES[policy]
        require(
            (record["dropout"], record["augmentation"]) == (dropout, augmentation),
            "Incorrect regularization policy.",
        )
        model = regularization.make_model(42, dropout, CPU)
    else:
        encoder, tail = transfer.model_parts(42, None, CPU)
        encoder.load_state_dict(weights["encoder"])
        tail.load_state_dict(weights["tail"])
        return torch.nn.Sequential(encoder, tail).eval()
    model.load_state_dict(weights)
    return model.eval()


@torch.inference_mode()
def replay(model, images, rows, name, group, batch_size):
    if group == "context":
        dataset = images[name.split("_")[1]]
    else:
        dataset = Slices(images[name.split("_")[0]], rows)
    if group == "transfer":
        transform = transfer.WEIGHTS.transforms()
        mean = torch.tensor(transform.mean).view(1, 3, 1, 1)
        std = torch.tensor(transform.std).view(1, 3, 1, 1)
    probabilities, loss = [], 0.0
    for pixels, labels, *_ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        if group != "context":
            pixels = pixels.float() / 255
        if group == "transfer":
            pixels = (pixels - mean) / std
        logits = model(pixels.contiguous(memory_format=torch.channels_last))
        loss += torch.nn.functional.cross_entropy(logits, labels).item() * len(labels)
        probabilities.append(logits.softmax(1).numpy())
    patients, targets, scores = context.aggregate(np.concatenate(probabilities), rows)
    require(np.isfinite(scores).all(), "Non-finite prediction.")
    return patients, targets, scores, loss / len(rows)


def compare_csv(records, name, patients, targets, probabilities, group):
    if group == "context":
        records = [row for row in records if row["variant"] == name]
        prediction, columns = "prediction", ["p0", "p1", "p2"]
    else:
        prediction = f"prediction_{name}"
        columns = [f"p_{name}_{i}" for i in range(3)]
    lookup = {row["patient_id"]: row for row in records}
    require(
        len(records) == len(lookup) == len(patients) and sorted(lookup) == patients,
        f"Patient coverage differs for {name}.",
    )
    ordered = [lookup[patient] for patient in patients]
    expected = np.asarray(
        [[float(row[column]) for column in columns] for row in ordered]
    )
    np.testing.assert_array_equal(targets, [int(row["label"]) for row in ordered])
    np.testing.assert_array_equal(
        probabilities.argmax(1), [int(row[prediction]) for row in ordered]
    )
    np.testing.assert_allclose(probabilities, expected, atol=ATOL, rtol=0)
    return float(np.max(np.abs(probabilities - expected)))


def check_scores(computed, archived):
    for field in ("accuracy", "balanced_accuracy", "macro_f1", "confusion_matrix"):
        np.testing.assert_allclose(computed[field], archived[field], atol=1e-12, rtol=0)
    for label in CLASS_NAMES:
        np.testing.assert_allclose(
            computed["recall_by_class"][label], archived["recall_by_class"][label]
        )


def verify_group(folder, group, evidence, views, splits, manifest_sha, factory=None):
    context_arm = group == "context"
    summary = folder / ("summary.json" if context_arm else "metrics.json")
    require(
        sha256(summary) == evidence["summary_sha256"], f"Wrong summary for {group}."
    )
    data = read_json(summary)
    if context_arm:
        require(
            data["upstream_commit"] == context.PINNED_COMMIT,
            "Reference version changed.",
        )
        require(data["manifest_sha256"] == manifest_sha, "Wrong context partition.")
        models = data["models"]
    else:
        require(
            sha256(folder / "manifest.csv") == manifest_sha,
            "Wrong experiment partition.",
        )
        models = data["checkpoints"]
    require(
        models.keys() == evidence["table"].keys(), f"Missing or extra models: {group}."
    )
    records = (
        {"test": read_csv(folder / "patient_predictions.csv")}
        if group != "regularization"
        else {
            split: read_csv(folder / f"{field}_patient_predictions.csv")
            for split, field in (("val", "validation"), ("test", "test"))
        }
    )
    if context_arm:
        require(
            {row["variant"] for row in records["test"]} == set(models),
            "Unexpected context variants.",
        )
    outputs = {}
    for name, record in models.items():
        reference = evidence["table"][name]
        best = max(record["history"], key=lambda entry: entry["val_macro_f1"])
        require(
            best["epoch"] == record["best_epoch"] == reference["epoch"],
            f"Incorrect validation selection: {name}.",
        )
        model = load_model(
            group, name, verified_weights(folder, name, reference), record, factory
        )
        result = {"checkpoint_sha256": reference["checkpoint_sha256"]}
        for split, field in (("val", "validation"), ("test", "test")):
            patients, truth, probabilities, loss = replay(
                model, views[split], splits[split], name, group, data["batch_size"]
            )
            counts = scores_by_patient(truth, probabilities.argmax(1))
            np.testing.assert_allclose(
                counts["macro_f1"], reference[f"{field}_macro_f1"], atol=1e-12, rtol=0
            )
            if split == "val":
                np.testing.assert_allclose(loss, best["val_loss"], atol=ATOL, rtol=0)
                np.testing.assert_allclose(
                    counts["macro_f1"], record["best_val_macro_f1"], atol=1e-12, rtol=0
                )
            if context_arm and split == "test":
                check_scores(counts, record["test"])
                np.testing.assert_allclose(
                    loss, record["test"]["loss"], atol=ATOL, rtol=0
                )
            elif group == "regularization" or split == "test":
                check_scores(counts, data[field]["arms"][name])
            result[field] = {
                "macro_f1": counts["macro_f1"],
                "accuracy": counts["accuracy"],
            }
            if split in records:
                error = compare_csv(
                    records[split], name, patients, truth, probabilities, group
                )
                result[field]["max_probability_error"] = error
        outputs[name] = result
        print(f"{group}/{name}: verified validation and test", flush=True)
    return outputs


def audit(archive, reference):
    published = read_json(ROOT / "report/results_73.json")
    prepared = archive / "data/prepared"
    manifest = prepared / "manifest.csv"
    digest = sha256(manifest)
    require(
        digest == published["cohorts"]["local"]["manifest_sha256"],
        "Wrong split manifest.",
    )
    splits = read_splits(manifest)
    runs = archive / "runs"
    views = {
        name: np.load(prepared / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in ("full", "roi", "masks")
    }
    shape = (sum(map(len, splits.values())), IMAGE_SIZE, IMAGE_SIZE)
    require(all(a.shape == shape for a in views.values()), "Image shape mismatch.")
    require(
        views["full"].dtype == views["roi"].dtype == np.uint8, "Unexpected image type."
    )
    context.UPSTREAM = reference.resolve()
    changes = subprocess.check_output(
        ["git", "-C", str(context.UPSTREAM), "status", "--porcelain", "--", "src"],
        text=True,
    )
    require(not changes.strip(), "The reference source tree contains changes.")
    factory = context.upstream_factory()
    size = read_json(runs / "enhancements/context_ablation/summary.json")["size"]
    require(size == 64, "Expected a 64-pixel context replay.")
    context_views = {
        split: context.make_inputs(views["full"], views["masks"], splits[split], size)
        for split in ("val", "test")
    }
    compact_views = {"val": views, "test": views}
    regularization_results = verify_group(
        runs / "enhancements/regularization",
        "regularization",
        published["D.2"],
        compact_views,
        splits,
        digest,
    )
    context_results = verify_group(
        runs / "enhancements/context_ablation",
        "context",
        published["D.4"],
        context_views,
        splits,
        digest,
        factory,
    )
    transfer_results = verify_group(
        runs / "transfer",
        "transfer",
        published["D.1"]["partial_transfer"],
        compact_views,
        splits,
        digest,
    )
    return {
        "status": "passed",
        "manifest_sha256": digest,
        "upstream_commit": context.PINNED_COMMIT,
        "probability_atol": ATOL,
        "validation_and_test": {
            name: {
                "patients": len({row["patient_id"] for row in splits[name]}),
                "slices": len(splits[name]),
            }
            for name in ("val", "test")
        },
        "regularization": regularization_results,
        "context": context_results,
        "transfer": transfer_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=ROOT,
        help="Workspace containing data/ and runs/.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Pinned upstream checkout, by default ARCHIVE/upstream_reference.",
    )
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument(
        "--output", type=Path, help="Optional aggregate-only JSON file."
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Thread count must be positive.")
    torch.set_num_threads(args.threads)
    result = audit(args.archive, args.reference or args.archive / "upstream_reference")
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print("All 16 control checkpoints verified against the archived cohort and report.")


if __name__ == "__main__":
    main()
