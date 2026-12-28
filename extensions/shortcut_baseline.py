"""Evaluate lesion geometry and slice-count cues without MRI intensities."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import CLASS_NAMES, IMAGE_SIZE
from train import paired_bootstrap, read_splits, scores_by_patient


GEOMETRY_FEATURES = (
    "median_mask_area_fraction",
    "median_centroid_row_fraction",
    "median_centroid_column_fraction",
    "median_log_bbox_aspect_ratio",
)
COUNT_FEATURE = "log1p_slice_count"
FEATURE_GROUPS = {
    "slice_count": (COUNT_FEATURE,),
    "mask_geometry": GEOMETRY_FEATURES,
    "geometry_plus_slice_count": (*GEOMETRY_FEATURES, COUNT_FEATURE),
}
DISPLAY_NAMES = {
    "majority": "Training class prior",
    "slice_count": "Slice-count metadata",
    "mask_geometry": "Expert mask geometry",
    "geometry_plus_slice_count": "Geometry + slice count",
}


def slice_geometry(mask):
    """Read annotation geometry in image coordinates, with no intensities."""
    if (mask > 1).any():
        raise ValueError("Prepared masks must contain only zero and one.")
    rows, columns = np.nonzero(mask)
    if not len(rows):
        raise ValueError("An annotated tumor mask is empty.")
    height = int(rows.max() - rows.min() + 1)
    width = int(columns.max() - columns.min() + 1)
    return (
        float(mask.mean()),
        float(rows.mean() / (mask.shape[0] - 1)),
        float(columns.mean() / (mask.shape[1] - 1)),
        math.log(width / height),
    )


def patient_features(splits, masks):
    """Give each patient a single row, taking a median over their tumor slices."""
    patients = {}
    for split, entries in splits.items():
        grouped = defaultdict(list)
        for entry in entries:
            grouped[entry["patient_id"]].append(entry)
        patients[split] = []
        for patient, group in sorted(grouped.items()):
            geometry = [slice_geometry(masks[int(entry["index"])]) for entry in group]
            features = dict(zip(GEOMETRY_FEATURES, np.median(geometry, axis=0).tolist()))
            patients[split].append(
                {
                    "patient_id": patient,
                    "label": int(group[0]["label"]),
                    "split": split,
                    "slice_count": len(group),
                    **features,
                    COUNT_FEATURE: math.log1p(len(group)),
                }
            )
    return patients


def matrix(rows, features):
    return np.asarray([[row[feature] for feature in features] for row in rows], dtype=np.float64)


def logistic_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000))


def probability_scores(labels, probabilities):
    predicted = probabilities.argmax(axis=1)
    scores = scores_by_patient(labels, predicted)
    one_hot = np.eye(len(CLASS_NAMES))[labels]
    scores.update(
        {
            "correct": int((predicted == labels).sum()),
            "patients": len(labels),
            "log_loss": float(
                log_loss(labels, probabilities, labels=list(range(len(CLASS_NAMES))))
            ),
            "multiclass_brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        }
    )
    return scores


def fit_baselines(patients):
    train_labels = np.asarray([row["label"] for row in patients["train"]])
    priors = np.bincount(train_labels, minlength=len(CLASS_NAMES)) / len(train_labels)
    predictions = {}
    for split in ("val", "test"):
        predictions[split] = {"majority": np.tile(priors, (len(patients[split]), 1))}

    for name, features in FEATURE_GROUPS.items():
        # Scaler and classifier are fitted exclusively on the training patients.
        estimator = logistic_model()
        estimator.fit(matrix(patients["train"], features), train_labels)
        for split in ("val", "test"):
            predictions[split][name] = estimator.predict_proba(matrix(patients[split], features))
    return priors, predictions


def cross_validate_development(rows, partition_seeds=(42, 43, 44)):
    """Measure partition sensitivity using one row per development patient."""
    rows = sorted(rows, key=lambda row: row["patient_id"])
    if {row["split"] for row in rows} != {"train", "val"} or len(
        {row["patient_id"] for row in rows}
    ) != len(rows):
        raise ValueError(
            "The cross-validation input must contain unique development patients only."
        )
    features = FEATURE_GROUPS["geometry_plus_slice_count"]
    X = matrix(rows, features)
    labels = np.asarray([int(row["label"]) for row in rows])
    repeats = []
    for seed in partition_seeds:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        out_of_fold = np.empty((len(rows), len(CLASS_NAMES)), dtype=np.float64)
        folds = []
        for fold, (training, validation) in enumerate(splitter.split(X, labels), start=1):
            estimator = logistic_model().fit(X[training], labels[training])
            probabilities = estimator.predict_proba(X[validation])
            out_of_fold[validation] = probabilities
            scores = probability_scores(labels[validation], probabilities)
            folds.append(
                {
                    "fold": fold,
                    "training_patients": len(training),
                    "validation_patients": len(validation),
                    "macro_f1": scores["macro_f1"],
                    "accuracy": scores["accuracy"],
                }
            )
        pooled = probability_scores(labels, out_of_fold)
        repeats.append({"partition_seed": seed, "folds": folds, "pooled_out_of_fold": pooled})

    def summarize(metric):
        values = np.asarray([repeat["pooled_out_of_fold"][metric] for repeat in repeats])
        return {
            "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    return {
        "method": "Five stratified patient folds per split seed; one feature row per patient; held-out test excluded",
        "features": features,
        "model": "Fixed StandardScaler + multinomial LogisticRegression (C=1, lbfgs); fit inside each fold",
        "development_patients": len(rows),
        "development_class_counts": dict(
            zip(CLASS_NAMES, np.bincount(labels, minlength=len(CLASS_NAMES)).tolist())
        ),
        "repeats": repeats,
        "pooled_macro_f1": summarize("macro_f1"),
        "pooled_accuracy": summarize("accuracy"),
        "limitations": "Repeated splits are correlated and summarize partition sensitivity, rather than statistical confidence or variation from stochastic model initialization. The test patients are outside this calculation.",
    }


def reference_probabilities(run, prepared_manifest, patients):
    """Align the archived CNN results with the exact test membership if requested."""
    if (run / "manifest.csv").read_bytes() != prepared_manifest.read_bytes():
        raise ValueError("The reference CNN was evaluated with a different manifest.")
    with (run / "patient_predictions.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    by_patient = {row["patient_id"]: row for row in rows}
    if len(by_patient) != len(rows) or set(by_patient) != {row["patient_id"] for row in patients}:
        raise ValueError("The reference prediction file must match the test patients exactly.")
    aligned = [by_patient[row["patient_id"]] for row in patients]
    if [int(row["label"]) for row in aligned] != [row["label"] for row in patients]:
        raise ValueError("Reference patient labels differ from the prepared manifest.")

    output = {}
    for name in ("full", "roi"):
        probabilities = np.asarray(
            [
                [float(row[f"p_{name}_{label}"]) for label in range(len(CLASS_NAMES))]
                for row in aligned
            ]
        )
        if (
            not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1)
        ):
            raise ValueError("The reference classifier exported invalid probabilities.")
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        if not np.array_equal(
            probabilities.argmax(axis=1), [int(row[f"prediction_{name}"]) for row in aligned]
        ):
            raise ValueError("The reference labels disagree with the probability predictions.")
        output[f"compact_{name}"] = probabilities
    return output


def paired_comparison(labels, first, second, seed):
    reference = first.argmax(axis=1)
    predicted = second.argmax(axis=1)
    delta = (
        scores_by_patient(labels, predicted)["macro_f1"]
        - scores_by_patient(labels, reference)["macro_f1"]
    )
    interval = paired_bootstrap(labels, reference, predicted, seed)
    return {"delta_macro_f1": delta, "paired_patient_bootstrap_ci95": interval}


def save_predictions(output, patients, predictions):
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["split", "patient_id", "label", "model", "prediction", "p_0", "p_1", "p_2"]
        )
        for split, methods in predictions.items():
            for name, probabilities in methods.items():
                for row, scores in zip(patients[split], probabilities):
                    writer.writerow(
                        [
                            split,
                            row["patient_id"],
                            row["label"],
                            name,
                            int(scores.argmax()),
                            *scores,
                        ]
                    )


def draw_confusion_matrices(output, test):
    fig, axes = plt.subplots(
        2, 2, figsize=(9.2, 7.1), sharex=True, sharey=True, layout="constrained"
    )
    names = ("Meningioma", "Glioma", "Pituitary")
    for ax, (name, scores) in zip(axes.flat, test.items()):
        confusion = np.asarray(scores["confusion_matrix"])
        ax.imshow(confusion, cmap="Blues", vmin=0, vmax=int(max(confusion.sum(axis=1))))
        for (row, col), count in np.ndenumerate(confusion):
            ax.text(
                col,
                row,
                str(count),
                ha="center",
                va="center",
                color="white" if count > 7 else "#163247",
            )
        ax.set(
            title=f"{DISPLAY_NAMES[name]}\nMacro F1 = {scores['macro_f1']:.3f}",
            xticks=range(3),
            yticks=range(3),
            xticklabels=names,
            yticklabels=names,
        )
    fig.supxlabel("Predicted class")
    fig.supylabel("Reference class")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--run", type=Path, default=Path("runs/enhancements/shortcut_baseline"))
    parser.add_argument(
        "--reference-run",
        type=Path,
        help="Optional completed compact-CNN run to compare on the same patients.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for patient bootstrap draws.")
    parser.add_argument(
        "--development-cv-only",
        action="store_true",
        help="Cross-validate the combined baseline using only the development patients from an existing run.",
    )
    args = parser.parse_args()
    if args.development_cv_only:
        with (args.run / "patient_features.csv").open(encoding="utf-8", newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["split"] in ("train", "val")]
        cv_result = cross_validate_development(rows)
        with (args.run / "development_cv.json").open("x", encoding="utf-8") as stream:
            json.dump(cv_result, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        print(f"Development-only CV macro F1: {cv_result['pooled_macro_f1']['mean']:.3f}")
        return
    if args.run.exists():
        parser.error(f"{args.run} already exists. Select a new result directory.")

    manifest = args.prepared / "manifest.csv"
    splits = read_splits(manifest)
    masks = np.load(args.prepared / "masks.npy", mmap_mode="r", allow_pickle=False)
    if masks.dtype != np.uint8 or masks.shape != (
        sum(map(len, splits.values())),
        IMAGE_SIZE,
        IMAGE_SIZE,
    ):
        raise ValueError("Prepared masks do not match the expected manifest and input dimensions.")
    patients = patient_features(splits, masks)
    priors, predictions = fit_baselines(patients)
    evaluation = {}
    for split, methods in predictions.items():
        true = np.asarray([row["label"] for row in patients[split]])
        evaluation[split] = {
            name: probability_scores(true, probs) for name, probs in methods.items()
        }

    test_labels = np.asarray([row["label"] for row in patients["test"]])
    test_probs = predictions["test"]
    majority_f1 = evaluation["test"]["majority"]["macro_f1"]
    contrasts = {}
    for name in FEATURE_GROUPS:
        contrast = paired_comparison(
            test_labels, test_probs["majority"], test_probs[name], args.seed
        )
        contrasts[f"{name}_minus_majority"] = contrast
        # The class-stratified bootstrap gives the constant majority rule the same F1 on each draw.
        evaluation["test"][name]["patient_bootstrap_ci95"] = [
            majority_f1 + point for point in contrast["paired_patient_bootstrap_ci95"]
        ]
    evaluation["test"]["majority"]["patient_bootstrap_ci95"] = [majority_f1, majority_f1]

    reference = {}
    if args.reference_run is not None:
        reference_probs = reference_probabilities(args.reference_run, manifest, patients["test"])
        reference = {
            name: probability_scores(test_labels, probs) for name, probs in reference_probs.items()
        }
        for name, probs in reference_probs.items():
            contrasts[f"{name}_minus_mask_geometry"] = paired_comparison(
                test_labels,
                test_probs["mask_geometry"],
                probs,
                args.seed,
            )

    result = {
        "method": {
            "inputs": "manifest and prepared binary masks only; no MRI intensity values or feature maps",
            "aggregation": "per-patient median for mask features; log(1 + number of released slices)",
            "feature_groups": FEATURE_GROUPS,
            "majority_probabilities": priors.tolist(),
            "model": "StandardScaler then multinomial LogisticRegression with C=1, fit on train patients only",
            "classes": CLASS_NAMES,
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "partitions": {
                split: {"patients": len(rows), "slices": sum(row["slice_count"] for row in rows)}
                for split, rows in patients.items()
            },
            "patient_bootstrap_replicates": 2000,
            "patient_bootstrap_seed": args.seed,
            "uncertainty": "Class-stratified paired patient bootstrap. Percentile intervals condition on fitted models and observed test classes; no adjustment for multiple comparisons.",
            "limitations": "Secondary analysis using the previously evaluated 35-patient internal test set. Mask geometry requires the expert localization; slice count can reflect release selection. Even strong prediction from these cues does not prove any CNN uses them. The probability scores are descriptive, without recalibration or external validation.",
            "multiclass_brier_definition": "mean over patients of sum over classes of squared probability error (range 0 to 2)",
        },
        "validation": evaluation["val"],
        "test": evaluation["test"],
        "test_contrasts": contrasts,
        "archived_compact_cnn_reference": reference,
    }

    args.run.mkdir(parents=True, exist_ok=False)
    rows = [row for group in patients.values() for row in group]
    with (args.run / "patient_features.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_predictions(args.run / "patient_predictions.csv", patients, predictions)
    (args.run / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    draw_confusion_matrices(args.run / "confusion_matrices.png", evaluation["test"])
    for name, scores in evaluation["test"].items():
        print(
            f"{name:>28}: {scores['correct']}/{scores['patients']} patients | macro F1 {scores['macro_f1']:.3f}"
        )
    print(f"Saved to {args.run}")


if __name__ == "__main__":
    main()
