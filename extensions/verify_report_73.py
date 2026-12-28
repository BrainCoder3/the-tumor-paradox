"""Verify the supplementary results of the 73-page report from archived evidence.

This command reads experiment artifacts without retraining or rewriting them. The
optional JSON export contains only aggregate results and artifact fingerprints.
The historical 15-epoch results in Chapters 1–15 are a separate archived study.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

import verify_enhancements as local_audit
from calibration import probability_metrics, temperature_log_probabilities
from enhance_attribution import bootstrap_ci
from peer_protocol_explain import OCCLUSIONS, paired_interval
from peer_protocol_external import wilson
from peer_protocol_train import load_manifest, patient_bootstrap
from train import paired_bootstrap, scores_by_patient

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
NATIVE = RUNS / "peer_protocol"
LOCAL = RUNS / "enhancements"
MODELS = ("A1", "A2", "B1", "B2")


def read_json(path):
    return local_audit.read_json(path)


def read_csv(path):
    return local_audit.read_csv(path)


def sha256(path):
    return local_audit.sha256(path)


def need(condition, description):
    if not condition:
        raise ValueError(description)


def displayed(value, expected, decimals=3):
    """Compare with the report's displayed precision, avoiding double rounding."""
    need(
        f"{value:.{decimals}f}" == f"{expected:.{decimals}f}",
        f"Report value {expected} differs from archived value {value} at {decimals} decimals.",
    )


def display_many(values, expected, decimals=3):
    for value, target in zip(values, expected, strict=True):
        displayed(value, target, decimals)


def cohort(rows, groups):
    partitions = {group: {} for group in groups}
    for row in rows:
        group, patient, label = row["split"], row["patient_id"], int(row["label"])
        need(patient.strip() and label in (0, 1, 2), "Invalid patient or class.")
        need(group in groups, f"Unknown partition {group}.")
        need(
            partitions[group].setdefault(patient, label) == label,
            "Patient label changed.",
        )
    need(
        sum(map(len, partitions.values()))
        == len(set().union(*map(set, partitions.values()))),
        "Patient leakage across partitions.",
    )
    return partitions


def metric_check(truth, predicted, archived):
    computed = scores_by_patient(truth, predicted)
    for name in ("macro_f1", "accuracy", "balanced_accuracy", "confusion_matrix"):
        np.testing.assert_allclose(computed[name], archived[name], atol=1e-10)
    if "correct" in archived:
        need(
            int(np.sum(truth == predicted)) == archived["correct"],
            "Correct-count mismatch.",
        )
    return computed


def probabilities(values):
    p = np.asarray(values, dtype=np.float64)
    need(
        p.ndim == 2 and p.shape[1] == 3 and len(p),
        "Expected three-class probabilities.",
    )
    need(np.all(np.isfinite(p)) and np.all(p >= 0), "Invalid probability vector.")
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6, rtol=0)
    return p


def json_predictions(records, expected, archived=None):
    records = sorted(records, key=lambda row: row["patient_id"])
    truth = local_audit.check_patient_rows(records, expected)
    p = probabilities([row["probability"] for row in records])
    pred = p.argmax(1)
    if archived is None:
        metric = scores_by_patient(truth, pred)
    else:
        metric = metric_check(truth, pred, archived)
    return truth, pred, p, metric


def json_test(path, expected, slice_manifest, archived):
    data = read_json(path)
    truth, pred, p, _ = json_predictions(
        data["predictions"], expected, archived["metrics"]
    )
    expected_slices = {int(row["slice_id"]): row for row in slice_manifest}
    seen = set()
    patient_prob = defaultdict(list)
    slice_truth, slice_pred = [], []
    for row in data["slices"]:
        slice_id = int(row["slice_id"])
        need(
            slice_id in expected_slices and slice_id not in seen,
            "Invalid test slice coverage.",
        )
        seen.add(slice_id)
        reference = expected_slices[slice_id]
        need(row["patient_id"] == reference["patient_id"], "Slice patient changed.")
        need(row["label"] == int(reference["label"]), "Slice label changed.")
        patient_prob[row["patient_id"]].append(row["probability"])
        slice_truth.append(row["label"])
        slice_pred.append(int(np.argmax(row["probability"])))
    need(seen == set(expected_slices), "Incomplete test slice coverage.")
    probabilities([row["probability"] for row in data["slices"]])
    metric_check(np.array(slice_truth), np.array(slice_pred), archived["slice_metrics"])
    np.testing.assert_allclose(
        p, [np.mean(patient_prob[pid], axis=0) for pid in sorted(expected)], atol=1e-6
    )
    return truth, pred, p


def checkpoint(path, expected=None):
    digest = sha256(path)
    if expected is not None:
        need(digest == expected, f"Checkpoint fingerprint mismatch: {path.name}")
    return digest


def table_entry(epoch, validation, test, correct=None):
    entry = {"epoch": epoch, "validation_macro_f1": validation, "test_macro_f1": test}
    if correct is not None:
        entry["test_correct"] = correct
    return entry


def local_transfer(expected, manifest):
    folder = RUNS / "transfer"
    data = read_json(folder / "metrics.json")
    need(
        sha256(folder / "manifest.csv") == sha256(manifest), "Transfer split mismatch."
    )
    need(
        data["epochs"] == 4 and data["frozen_feature_modules"] == 9,
        "Transfer protocol changed.",
    )
    rows = read_csv(folder / "patient_predictions.csv")
    targets = {
        "full_random": (1, 0.170, 13, 0.181),
        "full_imagenet": (3, 0.923, 29, 0.835),
        "roi_random": (1, 0.136, 9, 0.136),
        "roi_imagenet": (3, 0.974, 34, 0.969),
    }
    output, predictions = {}, {}
    for name, (epoch, val, correct, test) in targets.items():
        model = data["checkpoints"][name]
        metrics = data["test"]["arms"][name]
        truth, pred = local_audit.check_predictions(
            rows,
            expected,
            f"prediction_{name}",
            [f"p_{name}_{i}" for i in range(3)],
            metrics,
        )
        predictions[name] = pred
        need(
            model["best_epoch"] == epoch and int((truth == pred).sum()) == correct,
            "D.1 count mismatch.",
        )
        if name.endswith("_random"):
            need(len(set(pred)) == 1, "D.1 random classifier collapse differs.")
        display_many([model["best_val_macro_f1"], metrics["macro_f1"]], [val, test])
        need(
            model["trainable_backbone_changed"],
            "Transfer did not change trainable weights.",
        )
        output[name] = {
            **table_entry(
                epoch, model["best_val_macro_f1"], metrics["macro_f1"], correct
            ),
            "checkpoint_sha256": checkpoint(folder / f"{name}.pt"),
        }
    for name, contrast in data["test"]["contrasts"].items():
        candidate, reference = name.split("_minus_")
        np.testing.assert_allclose(
            paired_bootstrap(
                truth, predictions[reference], predictions[candidate], data["seed"]
            ),
            contrast["paired_patient_bootstrap_ci95"],
        )
    contrasts = data["test"]["contrasts"]
    display_many(
        [
            100 * contrasts[k]["delta_macro_f1"]
            for k in (
                "full_imagenet_minus_full_random",
                "roi_imagenet_minus_roi_random",
                "roi_imagenet_minus_full_imagenet",
            )
        ],
        [65.4, 83.3, 13.4],
        1,
    )
    display_many(
        100
        * np.asarray(
            contrasts["roi_imagenet_minus_full_imagenet"][
                "paired_patient_bootstrap_ci95"
            ]
        ),
        [3.2, 25.3],
        1,
    )
    need(
        np.diag(data["test"]["arms"]["roi_imagenet"]["confusion_matrix"]).tolist()
        == [12, 13, 9],
        "D.1 class counts differ.",
    )
    return {
        "table": output,
        "contrasts": contrasts,
        "recorded_imagenet_weights_sha256": data["imagenet_weights_sha256"],
        "summary_sha256": sha256(folder / "metrics.json"),
    }


def regularization(expected, manifest):
    checked = local_audit.regularization(expected, manifest)
    prior = read_json(LOCAL / "audit.json")["regularization"]
    need(checked == prior, "Regularization artifacts differ from their archived audit.")
    path = LOCAL / "regularization/metrics.json"
    data = read_json(path)
    need(data["epochs"] == 8, "D.2 requires eight epochs.")
    need(
        data["augmentation"]["operation_probability"] == 0.3,
        "D.2 augmentation probability changed.",
    )
    targets = {
        "full_baseline": (5, 0.818, 0.861),
        "full_dropout": (4, 0.814, 0.861),
        "full_augmentation": (5, 0.696, 0.748),
        "full_dropout_augmentation": (2, 0.708, 0.801),
        "roi_baseline": (5, 0.941, 0.848),
        "roi_dropout": (7, 0.891, 0.693),
        "roi_augmentation": (4, 0.841, 0.903),
        "roi_dropout_augmentation": (8, 0.940, 0.823),
    }
    result = {}
    for name, (epoch, val, test) in targets.items():
        item = data["checkpoints"][name]
        metrics = data["test"]["arms"][name]
        need(item["best_epoch"] == epoch, "D.2 selected checkpoint mismatch.")
        need(
            item["dropout"] == (0.2 if "dropout" in name else 0)
            and item["augmentation"] == ("augmentation" in name),
            "D.2 policy values changed.",
        )
        display_many([item["best_val_macro_f1"], metrics["macro_f1"]], [val, test])
        result[name] = {
            **table_entry(epoch, item["best_val_macro_f1"], metrics["macro_f1"]),
            "checkpoint_sha256": prior["checkpoints"][name],
        }
    need(
        all(
            name.endswith("_baseline")
            for name in data["selected_variants_by_validation"].values()
        ),
        "D.2 validation policy selection differs.",
    )
    need(
        max(
            epoch["val_loss"]
            for epoch in data["checkpoints"]["full_dropout"]["history"]
        )
        < max(
            epoch["val_loss"]
            for epoch in data["checkpoints"]["full_baseline"]["history"]
        ),
        "D.2 reported dropout loss comparison differs.",
    )
    return {
        "table": result,
        "selected_variants": data["selected_variants_by_validation"],
        "summary_sha256": sha256(path),
    }


def local_baseline(expected, manifest):
    local_audit.shortcut(expected, manifest)
    path = LOCAL / "shortcut_baseline/metrics.json"
    data = read_json(path)
    result = {}
    for name, (val, correct, test) in {
        "majority": (0.190, 13, 0.181),
        "slice_count": (0.246, 16, 0.354),
        "mask_geometry": (0.550, 16, 0.464),
        "geometry_plus_slice_count": (0.618, 21, 0.603),
    }.items():
        a, b = data["validation"][name], data["test"][name]
        display_many([a["macro_f1"], b["macro_f1"]], [val, test])
        need(b["correct"] == correct, "D.3 baseline count mismatch.")
        result[name] = {
            "validation_macro_f1": a["macro_f1"],
            "test_correct": correct,
            "test_macro_f1": b["macro_f1"],
        }
    return {"table": result, "summary_sha256": sha256(path)}


def context(expected, manifest):
    local_audit.context(expected, manifest)
    path = LOCAL / "context_ablation/summary.json"
    data = read_json(path)
    need(data["epochs"] == 5, "D.4 training budget mismatch.")
    result = {}
    for name, (epoch, val, test) in {
        "A1_visible": (3, 0.839, 0.826),
        "A1_hidden": (3, 0.839, 0.826),
        "A2_visible": (5, 0.872, 0.830),
        "A2_hidden": (2, 0.839, 0.829),
    }.items():
        model = data["models"][name]
        need(
            model["best_epoch"] == epoch
            and round(model["test"]["accuracy"] * 35) == 29,
            "D.4 checkpoint/count mismatch.",
        )
        display_many(
            [model["best_val_macro_f1"], model["test"]["macro_f1"]], [val, test]
        )
        result[name] = {
            **table_entry(
                epoch, model["best_val_macro_f1"], model["test"]["macro_f1"], 29
            ),
            "checkpoint_sha256": model["checkpoint_sha256"],
        }
    predictions = read_csv(path.parent / "patient_predictions.csv")
    agreements = {}
    for name, expected_count in (("A1", 35), ("A2", 33)):
        labels = [
            {
                row["patient_id"]: row["prediction"]
                for row in predictions
                if row["variant"] == f"{name}_{condition}"
            }
            for condition in ("visible", "hidden")
        ]
        agreements[name] = sum(labels[0][pid] == labels[1][pid] for pid in expected)
        need(agreements[name] == expected_count, "D.4 patient agreement mismatch.")
    delta = data["contrasts"]["A2"]
    displayed(100 * delta["hidden_minus_visible_macro_f1"], -0.07, 2)
    display_many(100 * np.asarray(delta["paired_95_ci"]), [-7.9, 7.5], 1)
    return {
        "table": result,
        "agreement": agreements,
        "contrasts": data["contrasts"],
        "summary_sha256": sha256(path),
    }


def local_explanations(expected):
    local_audit.attribution(expected)
    path = LOCAL / "attribution/summary.json"
    data = read_json(path)
    output = {}
    targets = {
        "compact": [
            ("zero", 31, 35, 35, 1.37, 0.42, 2.55),
            ("foreground_mean", 31, 35, 35, 1.05, 0.18, 2.02),
        ],
        "imagenet": [
            ("zero", 29, 31, 32, 2.51, -0.59, 6.26),
            ("foreground_mean", 29, 31, 34, 2.00, -1.26, 5.21),
        ],
    }
    for model, cases in targets.items():
        entry = data["models"][model]["overall"]
        metrics, contrasts = (
            entry["patient_metrics"],
            entry["patient_weighted_occlusion"],
        )
        rows = read_csv(path.parent / f"{model}_patient_predictions.csv")
        output[model] = {}
        for fill, correct, retained, control, delta, lower, upper in cases:
            original = metrics["original"]["correct_patients"]
            t = metrics[f"{fill}_tumor"]["retained_original_label"]
            c = metrics[f"{fill}_all_controls"]["retained_original_label"]
            need(
                (original, t, c) == (correct, retained, control),
                "D.5 retention mismatch.",
            )
            record = contrasts[fill]["all_controls"]
            differences = np.array(
                [
                    float(row[f"{fill}_all_controls_p{row['label']}"])
                    - float(row[f"{fill}_tumor_p{row['label']}"])
                    for row in rows
                ]
            )
            np.testing.assert_allclose(
                100 * differences.mean(), record["tumor_minus_control_drop_pp"]
            )
            np.testing.assert_allclose(
                bootstrap_ci(differences), record["paired_patient_bootstrap_ci95_pp"]
            )
            display_many(
                [
                    record["tumor_minus_control_drop_pp"],
                    *record["paired_patient_bootstrap_ci95_pp"],
                ],
                [delta, lower, upper],
                2,
            )
            output[model][fill] = {
                "original_correct": original,
                "tumor_retained": t,
                "control_retained": c,
                **record,
            }
    cams = data["models"]["compact"]["cam_by_correctness"]["incorrect"][
        "paired_valid_targets"
    ]
    need(cams["slices"] == 65, "D.5 incorrect-slice count mismatch.")
    display_many(
        [
            cams["true_class_mass_percent"],
            cams["predicted_class_mass_percent"],
            cams["true_minus_predicted_mass_pp"],
            *cams["paired_patient_bootstrap_ci95_pp"],
        ],
        [1.90, 0.84, 1.06, 0.36, 1.86],
        2,
    )
    return {
        "occlusion": output,
        "incorrect_slice_cam": cams,
        "summary_sha256": sha256(path),
    }


def calibration_local(expected, manifest):
    local_audit.calibration(expected, manifest)
    path = LOCAL / "calibration/metrics.json"
    data = read_json(path)
    output = {}
    rows = read_csv(path.parent / "patient_predictions.csv")
    for name, targets in {
        "full": [1.446, 0.399, 0.414, 0.216, 0.225, 0.045, 0.088],
        "roi": [0.100, 0.357, 0.715, 0.198, 0.138, 0.147, 0.069],
    }.items():
        entry = data["models"][name]
        selected = [
            row for row in rows if row["variant"] == name and row["split"] == "test"
        ]
        truth = local_audit.check_patient_rows(selected, expected["test"])
        for condition in ("original", "calibrated"):
            p = probabilities(
                [
                    [float(row[f"{condition}_p{i}"]) for i in range(3)]
                    for row in selected
                ]
            )
            computed = probability_metrics(np.log(p), truth)
            for field in (
                "negative_log_likelihood",
                "multiclass_brier",
                "top_label_ece_5_bins",
            ):
                np.testing.assert_allclose(
                    computed[field], entry["test"][condition][field]
                )
        a, b = entry["test"]["original"], entry["test"]["calibrated"]
        display_many(
            [
                entry["temperature"],
                a["negative_log_likelihood"],
                b["negative_log_likelihood"],
                a["multiclass_brier"],
                b["multiclass_brier"],
                a["top_label_ece_5_bins"],
                b["top_label_ece_5_bins"],
            ],
            targets,
        )
        output[name] = {
            "temperature": entry["temperature"],
            "test_original": a,
            "test_calibrated": b,
        }
    return {"models": output, "summary_sha256": sha256(path)}


def native_training(expected, rows, manifest):
    path = NATIVE / "summary.json"
    data = read_json(path)
    need(
        data["protocol"]["manifest_sha256"] == sha256(manifest), "Native split differs."
    )
    need(
        data["selected_final_epochs"] == 1 and data["protocol"]["image_size"] is None,
        "D.7 requires one native-resolution epoch.",
    )
    need(
        data["protocol"]["seeds"] == [42, 43]
        and data["protocol"]["micro_batch"] == 4
        and data["protocol"]["effective_batch"] == 16,
        "Native training configuration changed.",
    )
    outputs, oof, times = {}, {}, []
    for seed, f1 in ((42, 0.809), (43, 0.877)):
        group = data["development"][f"B1_seed{seed}"]
        need(
            group["complete_five_folds"] and len(group["fits"]) == 5,
            "Native CV incomplete.",
        )
        truth, _, p, _ = json_predictions(
            group["predictions"], expected["development"], group["pooled_oof"]
        )
        displayed(group["pooled_oof"]["macro_f1"], f1)
        union = []
        fold_results = []
        for fit in group["fits"]:
            fold = fit["fold"]
            folder = NATIVE / "development" / str(seed) / fold / "B1"
            fold_expected = {
                r["patient_id"]: int(r["label"]) for r in rows if r["fold"] == fold
            }
            records = read_json(folder / "validation_predictions.json")
            _, _, _, computed = json_predictions(records, fold_expected)
            np.testing.assert_allclose(computed["macro_f1"], fit["best_val_macro_f1"])
            need(fit["epochs"] == 1, "CV training budget mismatch.")
            fold_results.append(
                {
                    "fold": fold,
                    "macro_f1": computed["macro_f1"],
                    "checkpoint_sha256": checkpoint(
                        folder / "selected.pt", fit["checkpoint_sha256"]
                    ),
                }
            )
            union.extend(records)
            times.append(fit["history"][0]["seconds"])
        _, _, pooled, _ = json_predictions(
            union, expected["development"], group["pooled_oof"]
        )
        np.testing.assert_allclose(p, pooled)
        oof[seed] = (truth, p)
        outputs[str(seed)] = {
            "pooled_macro_f1": group["pooled_oof"]["macro_f1"],
            "folds": fold_results,
        }
    scores = [values["pooled_macro_f1"] for values in outputs.values()]
    displayed(statistics.mean(scores), 0.843)
    displayed(statistics.stdev(scores), 0.048)
    all_f1 = [r["macro_f1"] for values in outputs.values() for r in values["folds"]]
    display_many([min(all_f1), max(all_f1)], [0.590, 0.945])
    for value, target in zip([min(times), max(times)], [108, 327]):
        displayed(value, target, 0)
    result, predictions, probs = {}, {}, {}
    for model, (correct, patient_f1, lo, hi, slice_f1) in {
        "A1": (44, 0.938, 0.861, 1.000, 0.891),
        "A2": (42, 0.893, 0.803, 0.977, 0.870),
        "B1": (42, 0.875, 0.763, 0.953, 0.776),
        "B2": (37, 0.709, 0.576, 0.837, 0.711),
    }.items():
        entry = data["test"][model]
        fit = data["final"][model]
        need(
            fit["epochs"] == 1 and entry["metrics"]["correct"] == correct,
            "D.7 test count mismatch.",
        )
        truth, predictions[model], probs[model] = json_test(
            NATIVE / "test" / f"{model}_predictions.json",
            expected["test"],
            [r for r in rows if r["split"] == "test"],
            entry,
        )
        display_many(
            [
                entry["metrics"]["macro_f1"],
                *entry["macro_f1_ci95"],
                entry["slice_metrics"]["macro_f1"],
            ],
            [patient_f1, lo, hi, slice_f1],
        )
        result[model] = {
            "patients_correct": correct,
            "macro_f1": entry["metrics"]["macro_f1"],
            "macro_f1_ci95": entry["macro_f1_ci95"],
            "slice_macro_f1": entry["slice_metrics"]["macro_f1"],
            "pituitary_correct": entry["metrics"]["confusion_matrix"][2][2],
            "checkpoint_sha256": checkpoint(
                NATIVE / "final" / f"{model}.pt", fit["checkpoint_sha256"]
            ),
        }
    bootstrap = patient_bootstrap(truth, predictions)
    for model in MODELS:
        np.testing.assert_allclose(
            np.percentile(bootstrap[model], (2.5, 97.5)), result[model]["macro_f1_ci95"]
        )
    for contrast_name, contrast in data["test_contrasts"].items():
        right, left = contrast_name.split("_minus_")
        np.testing.assert_allclose(
            result[right]["macro_f1"] - result[left]["macro_f1"],
            contrast["macro_f1_difference"],
        )
        np.testing.assert_allclose(
            np.percentile(bootstrap[right] - bootstrap[left], (2.5, 97.5)),
            contrast["paired_ci95"],
        )
    for name, value, low, high in (
        ("B1_minus_A1", -6.4, -19.3, 5.3),
        ("B2_minus_A2", -18.4, -33.9, -3.3),
    ):
        contrast = data["test_contrasts"][name]
        display_many(
            100 * np.array([contrast["macro_f1_difference"], *contrast["paired_ci95"]]),
            [value, low, high],
            1,
        )
    need(
        result["B1"]["pituitary_correct"] == 8
        and result["B2"]["pituitary_correct"] == 3,
        "D.7 pituitary counts mismatch.",
    )
    return (
        {
            "table": result,
            "cross_validation": outputs,
            "mean_oof_macro_f1": statistics.mean(scores),
            "sample_sd_oof_macro_f1": statistics.stdev(scores),
            "contrasts": data["test_contrasts"],
            "summary_sha256": sha256(path),
        },
        oof,
        probs,
    )


def native_transfer(expected, rows, manifest):
    path = NATIVE / "transfer/summary.json"
    data = read_json(path)
    need(
        data["protocol"]["manifest_sha256"] == sha256(manifest),
        "Native transfer split mismatch.",
    )
    need(
        data["protocol"]["all_layers_trainable"] and data["final_epochs"] == 1,
        "D.1 native transfer protocol mismatch.",
    )
    output = {}
    fold = "fold_1"
    fold_expected = {
        r["patient_id"]: int(r["label"]) for r in rows if r["fold"] == fold
    }
    need(
        len(fold_expected) == 38 and data["protocol"]["folds"] == [fold],
        "The fully trainable comparison requires only validation fold 1.",
    )
    for arm, f1, count in (("random", 13.6, 12), ("imagenet", 61.0, 30)):
        development = data["development"][arm]
        (fit,) = development["fits"]
        need(
            not development["full_five_folds"]
            and fit["trainable_parameters"] == 1520931,
            "Native transfer development protocol mismatch.",
        )
        development_folder = path.parent / "development" / fold / arm
        _, _, _, validation = json_predictions(
            read_json(development_folder / "validation_predictions.json"),
            fold_expected,
            development["out_of_fold"],
        )
        np.testing.assert_allclose(validation["macro_f1"], fit["best_val_macro_f1"])
        need(
            fit["selected_epoch"] == 1 and fit["fold"] == fold,
            "Native transfer checkpoint selection differs.",
        )
        validation_hash = checkpoint(
            development_folder / "selected.pt", fit["checkpoint_sha256"]
        )
        entry = data["test"][arm]
        truth, pred, _ = json_test(
            path.parent / "test" / f"{arm}_predictions.json",
            expected["test"],
            [r for r in rows if r["split"] == "test"],
            entry,
        )
        displayed(100 * entry["metrics"]["macro_f1"], f1, 1)
        need(
            int((truth == pred).sum()) == count, "Native transfer test count mismatch."
        )
        fit = data["final"][arm]
        output[arm] = {
            "test_macro_f1": entry["metrics"]["macro_f1"],
            "test_correct": count,
            "validation_macro_f1": validation["macro_f1"],
            "validation_checkpoint_sha256": validation_hash,
            "checkpoint_sha256": checkpoint(
                path.parent / "final" / arm / "selected.pt", fit["checkpoint_sha256"]
            ),
        }
    return {
        "models": output,
        "development_folds": 1,
        "validation_patients": 38,
        "recorded_imagenet_weights_sha256": data["protocol"]["official_weight_sha256"],
        "summary_sha256": sha256(path),
    }


def native_baseline(expected, manifest):
    path = NATIVE / "baseline/metrics.json"
    data = read_json(path)
    need(
        data["protocol"]["manifest_sha256"] == sha256(manifest),
        "Native baseline split mismatch.",
    )
    rows = read_csv(path.parent / "patient_predictions.csv")
    output = {}
    for evaluation, split in (("development_oof", "development"), ("test", "test")):
        for name, metrics in data[evaluation].items():
            subset = [
                r for r in rows if r["evaluation"] == evaluation and r["model"] == name
            ]
            local_audit.check_predictions(
                subset, expected[split], "prediction", ["p0", "p1", "p2"], metrics
            )
            if evaluation == "test":
                output[name] = {
                    "macro_f1": metrics["macro_f1"],
                    "correct": metrics["correct"],
                }
    displayed(output["geometry_plus_slice_count"]["macro_f1"], 0.601)
    need(
        output["geometry_plus_slice_count"]["correct"] == 28,
        "D.3 native baseline count mismatch.",
    )
    return {"models": output, "summary_sha256": sha256(path)}


def native_calibration(expected, manifest, oof, test_probs):
    path = NATIVE / "calibration/metrics.json"
    data = read_json(path)
    need(
        data["manifest_sha256"] == sha256(manifest),
        "Native calibration split mismatch.",
    )
    entry = data["models"]["B1"]
    t = entry["temperature"]
    rows = sorted(
        read_csv(path.parent / "patient_predictions.csv"), key=lambda r: r["patient_id"]
    )
    truth = local_audit.check_patient_rows(rows, expected["test"])
    p = probabilities(
        [[float(row[f"original_p{i}"]) for i in range(3)] for row in rows]
    )
    np.testing.assert_allclose(p, test_probs["B1"], atol=1e-6)
    calibrated = probabilities(
        [[float(row[f"calibrated_p{i}"]) for i in range(3)] for row in rows]
    )
    np.testing.assert_allclose(
        calibrated, np.exp(temperature_log_probabilities(p, t)), atol=1e-6
    )
    np.testing.assert_array_equal(p.argmax(1), calibrated.argmax(1))
    development_truth, development_p = oof[42]
    for split, source_p, labels in (
        ("validation", development_p, development_truth),
        ("test", p, truth),
    ):
        for name, logp in (
            ("original", np.log(source_p)),
            ("calibrated", temperature_log_probabilities(source_p, t)),
        ):
            observed = probability_metrics(logp, labels)
            for field in (
                "negative_log_likelihood",
                "multiclass_brier",
                "top_label_ece_5_bins",
            ):
                np.testing.assert_allclose(
                    observed[field], entry[split][name][field], atol=1e-6
                )
    before, after = entry["test"]["original"], entry["test"]["calibrated"]
    displayed(t, 0.79, 2)
    display_many(
        [
            before["negative_log_likelihood"],
            after["negative_log_likelihood"],
            before["top_label_ece_5_bins"],
            after["top_label_ece_5_bins"],
        ],
        [0.452, 0.388, 0.204, 0.147],
    )
    return {
        "temperature": t,
        "test_original": before,
        "test_calibrated": after,
        "summary_sha256": sha256(path),
    }


def native_explanations(expected, manifest, test_probs):
    path = NATIVE / "explanations/summary.json"
    data = read_json(path)
    need(data["manifest_sha256"] == sha256(manifest), "Native CAM split mismatch.")
    cohort_slices = {
        int(row["slice_id"]): (row["patient_id"], int(row["label"]))
        for row in read_csv(manifest)
        if row["split"] == "test"
    }
    result = {}
    for name in MODELS:
        rows = sorted(
            read_csv(path.parent / f"patients-{name}.csv"),
            key=lambda r: r["patient_id"],
        )
        truth = local_audit.check_patient_rows(rows, expected["test"])
        p = probabilities(
            [[float(r[f"original_p{i}"]) for i in range(3)] for r in rows]
        )
        np.testing.assert_allclose(p, test_probs[name], atol=1e-6)
        entry = data["models"][name]
        need(
            set(entry.get("occlusion", {}))
            == (set(OCCLUSIONS) if name in ("A1", "A2") else set()),
            "D.7 requires all three occlusion protocols for each whole-image model.",
        )
        need(
            sum(int(r["slices"]) for r in rows) == 619,
            "Native explanation slice coverage changed.",
        )
        slices = read_csv(path.parent / f"slices-{name}.csv")
        need(
            len(slices) == len(cohort_slices)
            and {
                int(row["slice_id"]): (row["patient_id"], int(row["label"]))
                for row in slices
            }
            == cohort_slices,
            "Explanation slice manifest mismatch.",
        )
        for target in ("true", "predicted"):
            valid = [row for row in slices if row[f"{target}_mass"] != ""]
            patients = defaultdict(list)
            for row in valid:
                patients[row["patient_id"]].append(row)
            summary = entry["cam"][target]["all"]
            need(
                len(valid) == summary["valid_slices"]
                and len(patients) == summary["valid_patients"],
                "Native CAM validity counts differ.",
            )
            for field in ("mass", "area", "enrichment", "peak_hit"):
                vals = [
                    np.mean([float(row[f"{target}_{field}"]) for row in group])
                    for group in patients.values()
                ]
                np.testing.assert_allclose(np.mean(vals), summary[f"mean_{field}"])
        checkpoint(NATIVE / "final" / f"{name}.pt", data["checkpoint_sha256"][name])
        for protocol, metrics in entry.get("occlusion", {}).items():
            need(metrics["patients"] == 47, "D.7 occlusion lost patients.")
            original, tumor, control = [
                probabilities(
                    [
                        [float(r[f"{protocol}_{kind}_p{i}"]) for i in range(3)]
                        for r in rows
                    ]
                )
                for kind in ("original", "tumor", "control")
            ]
            retained = int(np.sum(original.argmax(1) == tumor.argmax(1)))
            need(
                retained == metrics["tumor_prediction_retained"] == 47,
                "D.7 native retentions differ.",
            )
            index = np.arange(47), truth
            delta = control[index] - tumor[index]
            np.testing.assert_allclose(delta.mean(), metrics["mean_paired_drop"])
            np.testing.assert_allclose(
                paired_interval(delta, truth), metrics["paired_ci95"]
            )
        result[name] = {
            "predicted_cam": entry["cam"]["predicted"]["all"],
            "occlusion": entry.get("occlusion", {}),
            "original_correct_patients": entry["original_correct_patients"],
        }
    display_many(
        [
            100 * result["A1"]["predicted_cam"]["mean_mass"],
            100 * result["A1"]["predicted_cam"]["mean_area"],
        ],
        [1.16, 1.47],
        2,
    )
    return {"models": result, "summary_sha256": sha256(path)}


def native_external(manifest):
    folder = NATIVE / "external"
    path = folder / "evaluation/sensitivity.json"
    data = read_json(path)
    need(
        data["training_manifest_sha256"] == sha256(manifest),
        "External training manifest mismatch.",
    )
    patients = {
        row["patient_id"]: int(row["label"])
        for row in read_csv(folder / "subset_manifest.csv")
    }
    need(
        len(patients) == 20 and set(patients.values()) == {2},
        "Expected 20 external pituitary patients.",
    )
    rows = read_csv(path.parent / "external_predictions.csv")
    output = {}
    for name, count in zip(MODELS, (19, 20, 4, 1), strict=True):
        entry = data["models"][name]
        selected = [row for row in rows if row["model"] == name]
        truth = local_audit.check_patient_rows(selected, patients)
        p = probabilities(
            [[float(row[f"original_p{i}"]) for i in range(3)] for row in selected]
        )
        pred = p.argmax(1)
        np.testing.assert_array_equal(
            pred, [int(row["original_prediction"]) for row in selected]
        )
        need(
            int(np.sum(pred == truth)) == entry["pituitary_correct"] == count,
            "D.7 external count mismatch.",
        )
        np.testing.assert_allclose(entry["sensitivity"], count / 20)
        np.testing.assert_allclose(entry["wilson_ci95"], wilson(count, 20))
        output[name] = {
            "pituitary_correct": count,
            "sensitivity": count / 20,
            "wilson_ci95": entry["wilson_ci95"],
            "checkpoint_sha256": checkpoint(
                NATIVE / "final" / f"{name}.pt", entry["checkpoint_sha256"]
            ),
        }
    return {
        "patients": 20,
        "scope": "one-class pituitary sensitivity only",
        "models": output,
        "summary_sha256": sha256(path),
    }


def timing():
    old = read_json(NATIVE / "interrupted_attempt/diagnostic.json")[
        "retained_progress"
    ]["native_A1_seed42_fold1"][0]
    pilot = read_json(
        NATIVE / "native_pilot_3epoch/development/42/fold_1/A1/result.json"
    )
    new = pilot["history"][0]
    display_many(
        [old["seconds"], new["seconds"], 100 * (1 - new["seconds"] / old["seconds"])],
        [503, 164, 67],
        0,
    )
    for key in ("train_loss", "val_loss", "val_macro_f1"):
        np.testing.assert_allclose(old[key], new[key])
    regularization = read_json(LOCAL / "regularization/metrics.json")
    context = read_json(LOCAL / "context_ablation/summary.json")
    native = read_json(NATIVE / "summary.json")
    transfer = read_json(NATIVE / "transfer/summary.json")
    explanations = read_json(NATIVE / "explanations/summary.json")

    def total_seconds(fits):
        return sum(epoch["seconds"] for fit in fits for epoch in fit["history"])

    phases = {
        "regularization": total_seconds(regularization["checkpoints"].values()),
        "context_ablation": sum(fit["seconds"] for fit in context["models"].values()),
        "native_pilot": total_seconds([pilot]),
        "native_repeated_cv": total_seconds(
            fit
            for experiment in native["development"].values()
            for fit in experiment["fits"]
        ),
        "native_final_training": total_seconds(native["final"].values()),
        "native_transfer": total_seconds(
            [
                fit
                for experiment in transfer["development"].values()
                for fit in experiment["fits"]
            ]
            + list(transfer["final"].values())
        ),
        "native_explanations": sum(
            fit["seconds"] for fit in explanations["models"].values()
        ),
    }
    displayed(sum(phases.values()) / 60, 95, 0)
    return {
        "windows_first_epoch_seconds": old["seconds"],
        "linux_first_epoch_seconds": new["seconds"],
        "same_first_epoch_loss_and_validation_f1": True,
        "phase_seconds": phases,
        "total_measured_seconds": sum(phases.values()),
    }


def main():
    global RUNS, NATIVE, LOCAL
    if not __debug__:
        raise RuntimeError("Run the supplementary audit without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=ROOT,
        help="Workspace containing data/ and runs/.",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "report/results_73.json")
    args = parser.parse_args()
    RUNS = args.archive / "runs"
    NATIVE = RUNS / "peer_protocol"
    LOCAL = RUNS / "enhancements"
    local_audit.RUNS = LOCAL
    manifest = args.archive / "data/prepared/manifest.csv"
    rows = read_csv(manifest)
    local = cohort(rows, ("train", "val", "test"))
    need(
        [len(local[k]) for k in local] == [163, 35, 35],
        "D local patient counts differ.",
    )
    need(
        [sum(r["split"] == k for r in rows) for k in local] == [2150, 494, 420],
        "D local slice counts differ.",
    )
    native_manifest = NATIVE / "splits/local_manifest.csv"
    native_rows = read_csv(native_manifest)

    def slice_identity(records):
        return {row["slice_id"]: (row["patient_id"], row["label"]) for row in records}

    need(
        len(rows) == len(native_rows) == len(slice_identity(rows)) == 3064
        and slice_identity(rows) == slice_identity(native_rows),
        "The two manifests disagree on slice identity.",
    )
    native = cohort(native_rows, ("development", "test"))
    load_manifest(native_manifest)
    need([len(native[k]) for k in native] == [186, 47], "Native patient counts differ.")
    need(
        [sum(r["split"] == k for r in native_rows) for k in native] == [2445, 619],
        "Native slice counts differ.",
    )
    overlap = [len(set(local[group]) & set(native["test"])) for group in local]
    need(overlap == [33, 10, 4], "Historical holdout exposure counts changed.")
    split = read_json(NATIVE / "splits/split_summary.json")
    need(
        split["stage_a"][
            "exact_membership_proven_from_published_counts_and_unique_cost"
        ]
        and split["published_fold_counts_match"]
        and not split["exact_historical_manifest_hashes_match"],
        "Expected reconstructed native split provenance.",
    )
    training, oof, test_probs = native_training(native, native_rows, native_manifest)
    results = {
        "status": "passed",
        "scope": "Supplementary Appendix D of the 73-page report; archived outputs checked without retraining",
        "historical_main_study": {
            "status": "transcribed historical results; original 15-epoch checkpoint archives unavailable for an independent local replay",
            "reported_patient_macro_f1": {
                "A1": 0.9619,
                "A2": 0.9619,
                "B1": 0.9766,
                "B2": 0.9568,
            },
        },
        "cohorts": {
            "local": {
                "patients": [163, 35, 35],
                "slices": [2150, 494, 420],
                "manifest_sha256": sha256(manifest),
            },
            "native": {
                "patients": [186, 47],
                "slices": [2445, 619],
                "manifest_sha256": sha256(native_manifest),
                "historical_holdout_membership_recovered": True,
                "historical_fold_manifest_hash_match": False,
                "historical_holdout_patients_in_earlier_local_splits": overlap,
            },
        },
        "D.1": {
            "partial_transfer": local_transfer(local["test"], manifest),
            "fully_trainable_transfer": native_transfer(
                native, native_rows, native_manifest
            ),
        },
        "D.2": regularization(local, manifest),
        "D.3": {
            "local": local_baseline(local, manifest),
            "native": native_baseline(native, native_manifest),
        },
        "D.4": context(local["test"], manifest),
        "D.5": local_explanations(local["test"]),
        "D.6": {
            "local": calibration_local(local, manifest),
            "native": native_calibration(native, native_manifest, oof, test_probs),
        },
        "D.7": {
            "training": training,
            "explanations": native_explanations(native, native_manifest, test_probs),
            "external": native_external(native_manifest),
        },
        "D.8": timing(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("Verified all supplementary sections D.1–D.8; aggregate output saved.")


if __name__ == "__main__":
    main()
