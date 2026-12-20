"""Evaluate geometry and slice-count predictors on the reconstructed peer protocol."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import IMAGE_SIZE
from shortcut_baseline import (
    FEATURE_GROUPS,
    logistic_model,
    matrix,
    patient_features,
    probability_scores,
)


FOLDS = tuple(f"fold_{i}" for i in range(1, 6))
MODEL_NAMES = ("majority", *FEATURE_GROUPS)


def load_manifest(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if sorted(int(row["index"]) for row in rows) != list(range(3064)):
        raise ValueError("The peer manifest must cover the complete source slice series.")
    assignments = {}
    for row in rows:
        split, fold, label = row["split"], row["fold"], int(row["label"])
        detail = (split, fold, label)
        if (
            (split == "development" and fold not in FOLDS)
            or (split == "test" and fold != "")
            or split not in ("development", "test")
            or label not in range(3)
            or not row["patient_id"]
            or assignments.setdefault(row["patient_id"], detail) != detail
        ):
            raise ValueError("Manifest has invalid or inconsistent patient membership.")
    if (
        sum(value[0] == "development" for value in assignments.values()) != 186
        or sum(value[0] == "test" for value in assignments.values()) != 47
    ):
        raise ValueError("Patient counts are incompatible with the reconstructed Stage A.")
    return rows, assignments


def predictions_for(train_rows, query_rows):
    prior, fitted = fit_models(train_rows)
    return predict_models(prior, fitted, query_rows)


def fit_models(train_rows):
    true = np.array([row["label"] for row in train_rows])
    priors = np.bincount(true, minlength=3) / len(true)
    fitted = {}
    for name, features in FEATURE_GROUPS.items():
        fitted[name] = logistic_model().fit(matrix(train_rows, features), true)
    return priors, fitted


def predict_models(prior, fitted, rows):
    output = {"majority": np.tile(prior, (len(rows), 1))}
    output.update(
        {
            name: estimator.predict_proba(matrix(rows, FEATURE_GROUPS[name]))
            for name, estimator in fitted.items()
        }
    )
    return output


def pooled_cross_validation(development):
    staged = {name: {} for name in MODEL_NAMES}
    fold_metrics = {}
    for fold in FOLDS:
        train = [row for row in development if row["fold"] != fold]
        validation = [row for row in development if row["fold"] == fold]
        labels = np.array([row["label"] for row in validation])
        predictions = predictions_for(train, validation)
        fold_metrics[fold] = {
            "training_patients": len(train),
            "validation_patients": len(validation),
            "models": {
                name: probability_scores(labels, probs) for name, probs in predictions.items()
            },
        }
        for name, probabilities in predictions.items():
            for row, scores in zip(validation, probabilities, strict=True):
                if row["patient_id"] in staged[name]:
                    raise ValueError("A patient received more than one out-of-fold prediction.")
                staged[name][row["patient_id"]] = scores
    patients = [row["patient_id"] for row in development]
    if any(set(values) != set(patients) for values in staged.values()):
        raise ValueError("Out-of-fold predictions do not cover all development patients.")
    pooled = {
        name: np.array([values[patient] for patient in patients]) for name, values in staged.items()
    }
    return pooled, fold_metrics


def bootstrap(labels, predictions, seed=42):
    """Class-stratified paired 5,000-patient-resample protocol for fixed predictions."""
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(labels == label) for label in range(3)]
    distributions = {name: [] for name in predictions}
    encoded = {name: 3 * labels + probs.argmax(axis=1) for name, probs in predictions.items()}
    for start in range(0, 5000, 256):
        count = min(256, 5000 - start)
        selection = np.concatenate(
            [rng.choice(group, size=(count, len(group)), replace=True) for group in strata], axis=1
        )
        for name, codes in encoded.items():
            counts = np.bincount(
                (codes[selection] + (9 * np.arange(count))[:, None]).ravel(), minlength=9 * count
            )
            confusion = counts.reshape(count, 3, 3)
            denominator = confusion.sum(axis=1) + confusion.sum(axis=2)
            f1 = 2 * np.diagonal(confusion, axis1=1, axis2=2) / denominator
            distributions[name].extend(f1.mean(axis=1))

    def interval(values):
        return np.percentile(values, [2.5, 97.5]).tolist()

    baseline = np.asarray(distributions["majority"])
    return (
        {name: interval(values) for name, values in distributions.items()},
        {
            name: interval(np.asarray(values) - baseline)
            for name, values in distributions.items()
            if name != "majority"
        },
    )


def write_predictions(path, splits):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["evaluation", "fold", "patient_id", "label", "model", "prediction", "p0", "p1", "p2"]
        )
        for evaluation, (rows, predictions) in splits.items():
            for name, probs in predictions.items():
                for row, score in zip(rows, probs, strict=True):
                    writer.writerow(
                        [
                            evaluation,
                            row["fold"],
                            row["patient_id"],
                            row["label"],
                            name,
                            int(score.argmax()),
                            *score,
                        ]
                    )


def plot_scores(output, development, test):
    names = ["Majority class", "Slice count", "Mask geometry", "Geometry + count"]
    positions = np.arange(len(MODEL_NAMES))
    figure, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    width = 0.34
    for source, offset, title, color in (
        (development, -width / 2, "Pooled out-of-fold (186)", "#244c6a"),
        (test, width / 2, "Held-out test (47)", "#087e74"),
    ):
        values = [source[name]["macro_f1"] for name in MODEL_NAMES]
        bars = ax.bar(positions + offset, values, width, label=title, color=color)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=3, fontsize=9)
    ax.set(xticks=positions, xticklabels=names, ylim=(0, 1), ylabel="Macro F1 per patient")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("runs/peer_protocol/splits/local_manifest.csv")
    )
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--run", type=Path, default=Path("runs/peer_protocol/baseline"))
    args = parser.parse_args()
    if args.run.exists():
        parser.error(f"{args.run} already exists.")
    scope = json.loads((args.manifest.parent / "split_summary.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if digest != scope["manifest_sha256"]["local_manifest.csv"]:
        raise ValueError("Selected reconstructed manifest changed since its audit.")
    rows, assignments = load_manifest(args.manifest)
    masks = np.load(args.prepared / "masks.npy", mmap_mode="r", allow_pickle=False)
    if masks.shape != (len(rows), IMAGE_SIZE, IMAGE_SIZE) or masks.dtype != np.uint8:
        raise ValueError("Cached annotation masks do not match the 128 × 128 preparation grid.")
    development = patient_features(
        {"development": [r for r in rows if r["split"] == "development"]}, masks
    )["development"]
    for row in development:
        row["fold"] = assignments[row["patient_id"]][1]

    development_predictions, fold_metrics = pooled_cross_validation(development)
    final_prior, final_models = fit_models(development)
    # All final parameters have been fitted before extracting the test patients' features.
    test = patient_features({"test": [r for r in rows if r["split"] == "test"]}, masks)["test"]
    for row in test:
        row["fold"] = ""
    test_predictions = predict_models(final_prior, final_models, test)

    development_labels = np.array([r["label"] for r in development])
    test_labels = np.array([r["label"] for r in test])
    development_metrics = {
        name: probability_scores(development_labels, probs)
        for name, probs in development_predictions.items()
    }
    test_metrics = {
        name: probability_scores(test_labels, probs) for name, probs in test_predictions.items()
    }
    intervals, paired = bootstrap(test_labels, test_predictions)
    for name, interval in intervals.items():
        test_metrics[name]["patient_bootstrap_ci95"] = interval
    comparisons = {
        name: {
            "delta_macro_f1": test_metrics[name]["macro_f1"] - test_metrics["majority"]["macro_f1"],
            "paired_ci95": ci,
        }
        for name, ci in paired.items()
    }
    summary = {
        "protocol": {
            "upstream_commit": scope["upstream_commit"],
            "manifest_sha256": digest,
            "stage_a_exact": scope["stage_a"][
                "exact_membership_proven_from_published_counts_and_unique_cost"
            ],
            "historical_stage_b_hash_match": scope["exact_historical_manifest_hashes_match"],
            "published_fold_class_counts_match": scope["published_fold_counts_match"],
            "fold_patient_counts": scope["patient_counts_by_fold_and_class"],
            "fold_slice_counts": scope["slice_counts_by_fold_and_class"],
            "development_patients": len(development),
            "test_patients": len(test),
            "annotation_grid": [128, 128],
            "model": "Fixed scaler + logistic regression, C=1, lbfgs",
            "feature_groups": FEATURE_GROUPS,
            "bootstrap_replicates": 5000,
            "bootstrap_seed": 42,
            "limitations": "Historical Stage A membership recovered by the unique published objective; local folds reconstruct the published class and slice totals. Annotation geometry requires expert masks, count reflects selected slices, and the prior separate local benchmark had already evaluated some patients.",
        },
        "development_oof": development_metrics,
        "by_fold": fold_metrics,
        "test": test_metrics,
        "test_paired_against_majority": comparisons,
    }
    args.run.mkdir(parents=True, exist_ok=False)
    all_features = [*development, *test]
    with (args.run / "patient_features.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_features[0]))
        writer.writeheader()
        writer.writerows(all_features)
    write_predictions(
        args.run / "patient_predictions.csv",
        {
            "development_oof": (development, development_predictions),
            "test": (test, test_predictions),
        },
    )
    (args.run / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_scores(args.run / "baseline_comparison.png", development_metrics, test_metrics)
    for name in MODEL_NAMES:
        print(
            f"{name}: OOF F1={development_metrics[name]['macro_f1']:.4f}; test F1={test_metrics[name]['macro_f1']:.4f}; "
            f"correct={test_metrics[name]['correct']}/47",
            flush=True,
        )


if __name__ == "__main__":
    main()
