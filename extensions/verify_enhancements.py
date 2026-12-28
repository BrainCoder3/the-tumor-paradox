"""Audit the extended experiments from saved patient predictions and checkpoint hashes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from train import paired_bootstrap, read_splits, scores_by_patient


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs/enhancements"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_patient_rows(rows, expected):
    ids = [row["patient_id"] for row in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(expected):
        raise AssertionError(
            "Patient coverage or uniqueness differs from the manifest."
        )
    truth = np.asarray([int(row["label"]) for row in rows])
    np.testing.assert_array_equal(truth, [expected[pid] for pid in ids])
    return truth


def check_predictions(rows, expected, prediction_field, probability_fields, metrics):
    truth = check_patient_rows(rows, expected)
    scores = np.array([[float(row[key]) for key in probability_fields] for row in rows])
    if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1):
        raise AssertionError("Invalid probability vector.")
    np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6, rtol=0)
    predictions = np.array([int(row[prediction_field]) for row in rows])
    np.testing.assert_array_equal(predictions, scores.argmax(axis=1))
    computed = scores_by_patient(truth, predictions)
    for name in ("accuracy", "macro_f1", "balanced_accuracy", "confusion_matrix"):
        np.testing.assert_allclose(computed[name], metrics[name], atol=1e-10)
    return truth, predictions


def context(expected, manifest):
    folder = RUNS / "context_ablation"
    path = folder / "summary.json"
    data = read_json(path)
    assert data["manifest_sha256"] == sha256(manifest)
    rows = read_csv(folder / "patient_predictions.csv")
    predictions = {}
    for name, record in data["models"].items():
        subset = sorted(
            (row for row in rows if row["variant"] == name),
            key=lambda row: row["patient_id"],
        )
        truth, predictions[name] = check_predictions(
            subset, expected, "prediction", ["p0", "p1", "p2"], record["test"]
        )
        assert len(record["history"]) == data["epochs"]
        assert (
            record["best_epoch"]
            == max(record["history"], key=lambda row: row["val_macro_f1"])["epoch"]
        )
        assert sha256(folder / f"{name}.pt") == record["checkpoint_sha256"]
    for model_id, contrast in data["contrasts"].items():
        visible, hidden = (
            predictions[f"{model_id}_visible"],
            predictions[f"{model_id}_hidden"],
        )
        np.testing.assert_allclose(
            paired_bootstrap(truth, visible, hidden, data["seed"]),
            contrast["paired_95_ci"],
        )
    return {"models": len(predictions), "sha256": sha256(path)}


def regularization(expected, manifest):
    folder = RUNS / "regularization"
    path = folder / "metrics.json"
    data = read_json(path)
    assert (
        data["status"] == "complete"
        and (folder / "manifest.csv").read_bytes() == manifest.read_bytes()
    )
    for split, field in (("val", "validation"), ("test", "test")):
        rows = read_csv(folder / f"{field}_patient_predictions.csv")
        predictions = {}
        for name, record in data[field]["arms"].items():
            truth, predictions[name] = check_predictions(
                rows,
                expected[split],
                f"prediction_{name}",
                [f"p_{name}_{i}" for i in range(3)],
                record,
            )
        for name, contrast in data[field]["contrasts"].items():
            candidate, baseline = name.split("_minus_")
            np.testing.assert_allclose(
                paired_bootstrap(
                    truth, predictions[baseline], predictions[candidate], data["seed"]
                ),
                contrast["paired_patient_bootstrap_ci95"],
            )
    for name, record in data["checkpoints"].items():
        assert len(record["history"]) == data["epochs"]
        assert (
            record["best_epoch"]
            == max(record["history"], key=lambda row: row["val_macro_f1"])["epoch"]
        )
        assert (folder / f"{name}.pt").is_file()
    return {
        "models": len(data["checkpoints"]),
        "sha256": sha256(path),
        "checkpoints": {
            name: sha256(folder / f"{name}.pt") for name in data["checkpoints"]
        },
    }


def shortcut(expected, manifest):
    folder = RUNS / "shortcut_baseline"
    path = folder / "metrics.json"
    data = read_json(path)
    assert data["method"]["manifest_sha256"] == sha256(manifest)
    rows = read_csv(folder / "patient_predictions.csv")
    for split, field in (("val", "validation"), ("test", "test")):
        for name, record in data[field].items():
            subset = [
                row for row in rows if row["split"] == split and row["model"] == name
            ]
            check_predictions(
                subset, expected[split], "prediction", ["p_0", "p_1", "p_2"], record
            )
    cv_path = folder / "development_cv.json"
    cv = read_json(cv_path)
    assert cv["development_patients"] == len(expected["train"]) + len(expected["val"])
    return {
        "models": len(data["test"]),
        "sha256": sha256(path),
        "cv_sha256": sha256(cv_path),
    }


def attribution(expected):
    folder = RUNS / "attribution"
    path = folder / "summary.json"
    data = read_json(path)
    for name, record in data["models"].items():
        assert record["baseline_replay"]["same_predicted_labels"]
        rows = read_csv(folder / f"{name}_patient_predictions.csv")
        original = np.asarray([int(row["original_prediction"]) for row in rows])
        for condition, metrics in record["overall"]["patient_metrics"].items():
            truth, predictions = check_predictions(
                rows,
                expected,
                f"{condition}_prediction",
                [f"{condition}_p{i}" for i in range(3)],
                metrics,
            )
            assert metrics["correct_patients"] == int(
                np.count_nonzero(predictions == truth)
            )
            assert metrics["retained_original_label"] == int(
                np.count_nonzero(predictions == original)
            )
            assert metrics["retained_original_correct"] == int(
                np.count_nonzero((predictions == original) & (original == truth))
            )
        assert record["overall"]["patients"] == len(expected)
    return {"models": len(data["models"]), "sha256": sha256(path)}


def calibration(expected, manifest):
    folder = RUNS / "calibration"
    path = folder / "metrics.json"
    data = read_json(path)
    assert data["method"]["manifest_sha256"] == sha256(manifest)
    rows = read_csv(folder / "patient_predictions.csv")
    for variant, record in data["models"].items():
        for field, split in (("validation", "val"), ("test", "test")):
            selected = [
                row
                for row in rows
                if row["variant"] == variant and row["split"] == field
            ]
            truth = check_patient_rows(selected, expected[split])
            predicted = np.array([int(row["prediction"]) for row in selected])
            for condition in ("original", "calibrated"):
                probabilities = np.array(
                    [
                        [float(row[f"{condition}_p{i}"]) for i in range(3)]
                        for row in selected
                    ]
                )
                np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-9)
                np.testing.assert_array_equal(predicted, probabilities.argmax(axis=1))
                metrics = record[field][condition]
                np.testing.assert_allclose(
                    -np.log(probabilities[np.arange(len(truth)), truth]).mean(),
                    metrics["negative_log_likelihood"],
                    atol=1e-9,
                )
                np.testing.assert_allclose(
                    ((probabilities - np.eye(3)[truth]) ** 2).sum(axis=1).mean(),
                    metrics["multiclass_brier"],
                    atol=1e-9,
                )
                assert metrics["correct"] == int(np.count_nonzero(predicted == truth))
    return {"models": len(data["models"]), "sha256": sha256(path)}


def main():
    global RUNS
    if not __debug__:
        raise RuntimeError("Run this audit without -O so that all checks execute.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=ROOT,
        help="Workspace containing data/ and runs/.",
    )
    parser.add_argument("--output", type=Path, help="Aggregate audit JSON destination.")
    args = parser.parse_args()
    RUNS = args.archive / "runs/enhancements"
    manifest = args.archive / "data/prepared/manifest.csv"
    expected = {
        split: {row["patient_id"]: int(row["label"]) for row in rows}
        for split, rows in read_splits(manifest).items()
    }
    audit = {
        "status": "passed",
        "manifest_sha256": sha256(manifest),
        "context": context(expected["test"], manifest),
        "shortcut": shortcut(expected, manifest),
        "attribution": attribution(expected["test"]),
        "regularization": regularization(expected, manifest),
        "calibration": calibration(expected, manifest),
    }
    output = args.output or RUNS / "audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
