"""Fit a scalar patient-level temperature on validation probabilities only."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from torch import nn
from torch.utils.data import DataLoader

from data import CLASS_NAMES, IMAGE_SIZE
from train import CNN, Slices, read_splits, run_epoch


TEMPERATURE_BOUNDS = (0.1, 10.0)
BIN_COUNT = 5


def normalize_probabilities(values):
    values = np.asarray(values, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != len(CLASS_NAMES)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not np.allclose(values.sum(axis=1), 1)
    ):
        raise ValueError("Expected finite, nonnegative class probabilities with row sums of one.")
    values = np.maximum(values, np.finfo(np.float64).tiny)
    return values / values.sum(axis=1, keepdims=True)


def temperature_log_probabilities(probabilities, temperature):
    logits = np.log(probabilities) / temperature
    return logits - logsumexp(logits, axis=1, keepdims=True)


def fit_temperature(validation_probabilities, validation_labels):
    """Fit temperature on a separate patient-level validation distribution."""

    def objective(log_temperature):
        log_probs = temperature_log_probabilities(
            validation_probabilities, math.exp(log_temperature)
        )
        return -float(log_probs[np.arange(len(validation_labels)), validation_labels].mean())

    lower, upper = map(math.log, TEMPERATURE_BOUNDS)
    optimized = minimize_scalar(
        objective, method="bounded", bounds=(lower, upper), options={"xatol": 1e-10}
    )
    if not optimized.success:
        raise RuntimeError(f"Temperature fitting failed: {optimized.message}")
    # Explicitly test the boundaries. A perfectly classified validation sample can favor the smallest T.
    chosen = min((lower, float(optimized.x), 0.0, upper), key=objective)
    temperature = math.exp(chosen)
    at_bound = (
        "lower" if abs(chosen - lower) < 1e-6 else "upper" if abs(chosen - upper) < 1e-6 else None
    )
    return temperature, at_bound


def probability_metrics(log_probabilities, labels):
    probabilities = np.exp(log_probabilities)
    predicted = probabilities.argmax(axis=1)
    correct = predicted == labels
    confidence = probabilities.max(axis=1)
    memberships = np.minimum((confidence * BIN_COUNT).astype(int), BIN_COUNT - 1)
    bins = []
    for number in range(BIN_COUNT):
        included = memberships == number
        count = int(included.sum())
        bins.append(
            {
                "bin": number,
                "lower": number / BIN_COUNT,
                "upper": (number + 1) / BIN_COUNT,
                "patients": count,
                "mean_confidence": float(confidence[included].mean()) if count else None,
                "accuracy": float(correct[included].mean()) if count else None,
            }
        )
    ece = sum(
        row["patients"] * abs(row["accuracy"] - row["mean_confidence"])
        for row in bins
        if row["patients"]
    ) / len(labels)
    return {
        "patients": len(labels),
        "correct": int(correct.sum()),
        "negative_log_likelihood": -float(log_probabilities[np.arange(len(labels)), labels].mean()),
        "multiclass_brier": float(
            np.mean(np.sum((probabilities - np.eye(len(CLASS_NAMES))[labels]) ** 2, axis=1))
        ),
        "mean_top_class_confidence": float(confidence.mean()),
        "top_label_ece_5_bins": float(ece),
        "reliability_bins": bins,
    }


def validation_probabilities(prepared, reference, rows, variant):
    images = np.load(prepared / f"{variant}.npy", mmap_mode="r", allow_pickle=False)
    if images.dtype != np.uint8 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("Prepared image dimensions or storage type are invalid.")
    model = CNN()
    checkpoint = reference / f"{variant}.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    loader = DataLoader(Slices(images, rows), batch_size=32, shuffle=False)
    _, result = run_epoch(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"))
    return (
        result["patients"],
        np.asarray(result["label"]),
        normalize_probabilities(result["probability"]),
    )


def archived_test_probabilities(reference, test_rows):
    with (reference / "patient_predictions.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    expected = {row["patient_id"]: int(row["label"]) for row in test_rows}
    observed = {row["patient_id"]: int(row["label"]) for row in records}
    if observed != expected or len(records) != len(expected):
        raise ValueError("Archived test predictions do not match the local held-out patients.")
    records.sort(key=lambda row: row["patient_id"])
    labels = np.asarray([int(row["label"]) for row in records])
    patients = [row["patient_id"] for row in records]
    result = {}
    for variant in ("full", "roi"):
        probabilities = normalize_probabilities(
            [
                [float(row[f"p_{variant}_{label}"]) for label in range(len(CLASS_NAMES))]
                for row in records
            ]
        )
        if not np.array_equal(
            probabilities.argmax(axis=1), [int(row[f"prediction_{variant}"]) for row in records]
        ):
            raise ValueError("Archived labels disagree with archived probability scores.")
        result[variant] = patients, labels, probabilities
    return result


def evaluate_split(probabilities, labels, temperature):
    original = temperature_log_probabilities(probabilities, 1.0)
    calibrated = temperature_log_probabilities(probabilities, temperature)
    if not np.array_equal(original.argmax(axis=1), calibrated.argmax(axis=1)):
        raise ValueError("Positive temperature scaling must preserve the predicted class.")
    metrics = {
        "original": probability_metrics(original, labels),
        "calibrated": probability_metrics(calibrated, labels),
    }
    return metrics, np.exp(original), np.exp(calibrated)


def draw_reliability(path, results):
    figure, axes = plt.subplots(
        1, 2, figsize=(9.5, 4.6), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (variant, result) in zip(axes, results.items()):
        ax.plot([0, 1], [0, 1], color="#969ca2", linestyle="--", linewidth=1, label="Ideal")
        for status, color in (("original", "#1c4966"), ("calibrated", "#087f71")):
            metric = result["test"][status]
            rows = [row for row in metric["reliability_bins"] if row["patients"]]
            xs = [row["mean_confidence"] for row in rows]
            ys = [row["accuracy"] for row in rows]
            sizes = [32 + 6 * row["patients"] for row in rows]
            ax.plot(xs, ys, color=color, linewidth=1, alpha=0.8)
            ax.scatter(
                xs,
                ys,
                s=sizes,
                color=color,
                alpha=0.75,
                label=f"{status.capitalize()} · ECE {metric['top_label_ece_5_bins']:.3f}",
            )
        ax.set(
            title=f"{'Full slice' if variant == 'full' else 'Expert crop'} (T = {result['temperature']:.3g})",
            xlabel="Mean confidence",
            xlim=(0, 1.02),
            ylim=(0, 1.02),
            xticks=np.linspace(0, 1, 6),
            yticks=np.linspace(0, 1, 6),
        )
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, loc="upper left", fontsize=8)
    axes[0].set_ylabel("Fraction correct")
    figure.suptitle("Patient-level reliability on 35 held-out patients")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--reference-run", type=Path, default=Path("runs/final"))
    parser.add_argument("--run", type=Path, default=Path("runs/enhancements/calibration"))
    args = parser.parse_args()
    if args.run.exists():
        parser.error(f"{args.run} already exists. Choose a new output directory.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    manifest = args.prepared / "manifest.csv"
    if manifest.read_bytes() != (args.reference_run / "manifest.csv").read_bytes():
        raise ValueError("Prepared manifest differs from the archived compact benchmark.")
    splits = read_splits(manifest)

    fit_results = {}
    validation_predictions = {}
    for variant in ("full", "roi"):
        validation_predictions[variant] = validation_probabilities(
            args.prepared, args.reference_run, splits["val"], variant
        )
        _, labels, probabilities = validation_predictions[variant]
        temperature, boundary = fit_temperature(probabilities, labels)
        fit_results[variant] = {"temperature": temperature, "bound_reached": boundary}

    # All temperatures have been chosen. Only now read the historical held-out predictions.
    test_predictions = archived_test_probabilities(args.reference_run, splits["test"])
    prediction_rows = []
    for variant, result in fit_results.items():
        temperature = result["temperature"]
        for split, predictions in (
            ("validation", validation_predictions),
            ("test", test_predictions),
        ):
            patients, labels, probabilities = predictions[variant]
            result[split], original, calibrated = evaluate_split(probabilities, labels, temperature)
            for patient, label, p_orig, p_cal in zip(patients, labels, original, calibrated):
                prediction_rows.append(
                    [variant, split, patient, label, int(p_orig.argmax()), *p_orig, *p_cal]
                )
        checkpoint = args.reference_run / f"{variant}.pt"
        result["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    args.run.mkdir(parents=True, exist_ok=False)
    summary = {
        "method": {
            "model_scope": "Archived compact CNNs, one temperature per input variant after patient-probability averaging",
            "transform": "softmax(log(normalized patient probabilities) / T)",
            "objective": "Minimum patient negative log-likelihood on validation patients only",
            "temperature_bounds": TEMPERATURE_BOUNDS,
            "brier": "Mean summed squared error across all class probabilities (range 0 to 2)",
            "ece": "Fixed five equal-width top-label confidence bins, weighted absolute accuracy-confidence gap",
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "validation_patients": len({row["patient_id"] for row in splits["val"]}),
            "test_patients": len({row["patient_id"] for row in splits["test"]}),
            "limitations": "The validation set was previously used to select the checkpoints; test predictions were previously examined. The fixed bounds and 35-patient sample affect calibration estimates. ECE is descriptive and bin-sensitive, and no external cohort is available.",
        },
        "models": fit_results,
    }
    (args.run / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.run / "patient_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "variant",
                "split",
                "patient_id",
                "label",
                "prediction",
                "original_p0",
                "original_p1",
                "original_p2",
                "calibrated_p0",
                "calibrated_p1",
                "calibrated_p2",
            ]
        )
        writer.writerows(prediction_rows)
    draw_reliability(args.run / "reliability.png", fit_results)
    for variant, result in fit_results.items():
        before = result["test"]["original"]["negative_log_likelihood"]
        after = result["test"]["calibrated"]["negative_log_likelihood"]
        print(
            f"{variant}: T={result['temperature']:.4g}, bound={result['bound_reached']}, test NLL {before:.4f} -> {after:.4f}"
        )


if __name__ == "__main__":
    main()
