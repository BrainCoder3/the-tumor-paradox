"""Check the published model comparison and optionally replay private patient tables.

The archived comparison uses patients as statistical units. The browser cases
are illustrative slices and never enter the computation of a cohort score.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extensions"
ENGINE = ROOT / "web/public/engine"
CLASSES = ["Méningiome", "Gliome", "Tumeur hypophysaire"]
SPECS = {
    "baseline": ("full", "final", "full"),
    "crop": ("roi", "final", "roi"),
    "finetuned": ("roi", "progressive", "roi_imagenet"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def score(matrix):
    """Independently compute patient macro F1 from true rows and predicted columns."""
    require(
        len(matrix) == 3 and all(len(row) == 3 for row in matrix),
        "Expected a 3 × 3 table.",
    )
    require(
        all(type(n) is int and n >= 0 for row in matrix for n in row), "Invalid counts."
    )
    support = [sum(row) for row in matrix]
    require(all(support), "Missing reference class.")
    correct = sum(matrix[i][i] for i in range(3))
    f1 = [
        2 * matrix[i][i] / (support[i] + sum(row[i] for row in matrix))
        for i in range(3)
    ]
    return correct, sum(f1) / 3, support


def check_cohort(manifest):
    patients = {}
    counts = {"train": 0, "val": 0, "test": 0}
    for row in manifest:
        key = row["patient_id"]
        split, label = row["split"], int(row["label"])
        require(key and label in range(3) and split in counts, "Invalid slice record.")
        require(
            patients.setdefault(key, (split, label)) == (split, label),
            "Patient leakage or label change.",
        )
        counts[split] += 1
    require(list(counts.values()) == [2150, 494, 420], "Unexpected slice counts.")
    require(
        sorted(int(r["index"]) for r in manifest) == list(range(3064)),
        "Slice index mismatch.",
    )
    require(
        sorted(int(r["slice_id"]) for r in manifest) == list(range(1, 3065)),
        "Slice ID mismatch.",
    )
    require(
        [sum(s == split for s, _ in patients.values()) for split in counts]
        == [163, 35, 35],
        "Unexpected patient counts.",
    )
    return {key: label for key, (group, label) in patients.items() if group == "test"}


def patient_labels(records, truth, name):
    labels = {}
    for record in records:
        key = record["patient_id"]
        require(
            key not in labels and truth.get(key) == int(record["label"]),
            "Duplicate or unexpected patient.",
        )
        values = [float(record[f"p_{name}_{i}"]) for i in range(3)]
        require(
            all(0 <= n <= 1 for n in values)
            and math.isclose(sum(values), 1, abs_tol=1e-6),
            "Invalid model probabilities.",
        )
        predicted = values.index(max(values))
        require(
            predicted == int(record[f"prediction_{name}"]),
            "Label differs from the highest score.",
        )
        labels[key] = predicted
    require(labels.keys() == truth.keys(), "Missing patients.")
    return labels


def check_archive(folder, models, digest):
    manifest = folder / "data/prepared/manifest.csv"
    require(
        hashlib.sha256(manifest.read_bytes()).hexdigest() == digest,
        "Different partition.",
    )
    truth = check_cohort(read_csv(manifest))
    predictions = {}
    for key, (view, run, arm) in SPECS.items():
        run_dir = folder / "runs" / run
        require(
            (run_dir / "manifest.csv").read_bytes() == manifest.read_bytes(),
            f"{run} split mismatch.",
        )
        checkpoint = run_dir / f"{arm}.pt"
        require(
            hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            == models[key]["checkpointSha256"],
            f"{key} uses a different checkpoint.",
        )
        labels = patient_labels(
            read_csv(run_dir / "patient_predictions.csv"), truth, arm
        )
        predictions[key] = labels
        matrix = [[0] * 3 for _ in CLASSES]
        for patient, label in truth.items():
            matrix[label][labels[patient]] += 1
        require(
            matrix == models[key]["confusion"], f"{key} patient-level result mismatch."
        )
        scores = read_json(run_dir / "metrics.json")["test"]
        recorded = scores[arm] if run == "final" else scores["arms"][arm]
        require(
            recorded["confusion_matrix"] == matrix, f"{key} archived matrix differs."
        )
        require(
            math.isclose(recorded["macro_f1"], score(matrix)[1], abs_tol=1e-10),
            f"{key} archived macro F1 differs.",
        )
        if key == "finetuned":
            prior = folder / "runs/transfer"
            require(
                (prior / "manifest.csv").read_bytes() == manifest.read_bytes(),
                "Transfer split differs.",
            )
            previous = patient_labels(
                read_csv(prior / "patient_predictions.csv"), truth, arm
            )
            require(
                labels == previous,
                "Patient agreement with the earlier transfer run changed.",
            )
    print(
        "PASS  Three checkpoint identities and three sets of patient decisions on the same test cohort."
    )
    return truth, predictions


def paired_results(truth, predictions):
    """Use the same stratified patient resamples for both members of each pair."""
    import sys

    import numpy as np

    sys.path.insert(0, str(EXT))
    from train import paired_bootstrap

    order = sorted(truth)
    labels = np.asarray([truth[key] for key in order])
    paired = {
        name: np.asarray([arm[key] for key in order])
        for name, arm in predictions.items()
    }
    for first, second in (
        ("baseline", "crop"),
        ("crop", "finetuned"),
        ("baseline", "finetuned"),
    ):
        left, right = paired[first], paired[second]
        gained = int(((right == labels) & (left != labels)).sum())
        lost = int(((left == labels) & (right != labels)).sum())
        low, high = paired_bootstrap(labels, left, right, 42)
        print(
            f"{second} versus {first}: {gained} corrected, {lost} new errors; "
            f"paired 95% macro F1 difference interval [{low:+.4f}, {high:+.4f}]"
        )


def check_public():
    metadata = read_json(ENGINE / "models.json")
    audit = read_json(EXT / "report/results_73.json")
    progressive = read_json(EXT / "progressive_results.json")
    require(metadata["training"] == "progressive", "Expected progressive training.")
    require(
        metadata["classes"] == progressive["class_names"] == CLASSES,
        "Label order differs.",
    )
    cohort = audit["cohorts"]["local"]
    require(
        cohort["manifest_sha256"]
        == metadata["manifestSha256"]
        == progressive["manifest_sha256"],
        "The report and public models use different partitions.",
    )
    models = {m["id"]: m for m in metadata["models"]}
    require(
        len(metadata["models"]) == len(SPECS) and models.keys() == SPECS.keys(),
        "Expected three distinct model entries.",
    )
    for key, (view, _, _) in SPECS.items():
        model = models[key]
        correct, f1, support = score(model["confusion"])
        require(
            model["view"] == view and support == [13, 13, 9],
            f"{key}: unexpected cohort or input.",
        )
        require(
            model["patients"] == sum(support) and model["correct"] == correct,
            f"{key}: accuracy or denominator changed.",
        )
        require(
            math.isclose(f1, model["macroF1"], abs_tol=1e-10),
            f"{key}: macro F1 mismatch.",
        )
        print(
            f"{key:>10}  {correct}/35  accuracy {correct / 35:.2%}  macro F1 {f1:.2%}"
        )
    mobile = models["finetuned"]
    require(
        mobile["checkpointSha256"] == progressive["checkpoint_sha256"],
        "Wrong MobileNet export.",
    )
    require(
        mobile["confusion"]
        == progressive["test"]["arms"]["roi_imagenet"]["confusion_matrix"],
        "Progressive test matrix differs.",
    )
    for stage in progressive["stages"].values():
        best = max(stage["history"], key=lambda row: row["val_macro_f1"])
        require(
            (best["epoch"], best["val_macro_f1"])
            == (stage["best_epoch"], stage["best_val_macro_f1"]),
            "Validation checkpoint selection mismatch.",
        )
    return models, metadata["manifestSha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Optional private workspace with data/ and runs/."
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Also compute paired differences using NumPy and PyTorch.",
    )
    args = parser.parse_args()
    if args.paired and not args.archive:
        parser.error("--paired needs --archive to match the same people across runs.")
    models, digest = check_public()
    if args.archive:
        truth, predictions = check_archive(args.archive, models, digest)
        if args.paired:
            paired_results(truth, predictions)
