"""Recompute the reported held-out results from the saved CNN checkpoints."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import IMAGE_SIZE
from explain import analyse, read_test_rows, summarize
from train import CNN, Slices, paired_bootstrap, read_splits, run_epoch, scores_by_patient


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_images(path, count):
    images = np.load(path, mmap_mode="r", allow_pickle=False)
    if images.shape != (count, IMAGE_SIZE, IMAGE_SIZE) or images.dtype != np.uint8:
        raise ValueError(f"{path} does not match the prepared manifest and image format.")
    return images


def load_checkpoint(path):
    model = CNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def verify_classifiers(prepared, run, metrics, splits):
    with (run / "patient_predictions.csv").open(encoding="utf-8", newline="") as stream:
        saved = sorted(csv.DictReader(stream), key=lambda row: row["patient_id"])
    labels = np.asarray([int(row["label"]) for row in saved])
    patients = [row["patient_id"] for row in saved]
    if not patients or len(set(patients)) != len(patients):
        raise ValueError("The prediction file must contain one row per test patient.")
    predictions = {}
    for view in ("full", "roi"):
        images = load_images(prepared / f"{view}.npy", sum(map(len, splits.values())))
        loader = DataLoader(Slices(images, splits["test"]), batch_size=metrics["batch_size"])
        model = load_checkpoint(run / f"{view}.pt")
        _, result = run_epoch(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"))
        if result["patients"] != patients or result["label"] != labels.tolist():
            raise ValueError("Recomputed and saved patient identities or labels differ.")
        probabilities = np.asarray(result["probability"])
        reference = [[float(row[f"p_{view}_{label}"]) for label in range(3)] for row in saved]
        np.testing.assert_allclose(probabilities, reference, rtol=5e-4, atol=2e-6)
        predictions[view] = probabilities.argmax(axis=1)
        np.testing.assert_array_equal(
            predictions[view], [int(row[f"prediction_{view}"]) for row in saved]
        )
        observed = scores_by_patient(labels, predictions[view])
        for key in ("macro_f1", "accuracy", "balanced_accuracy", "confusion_matrix"):
            np.testing.assert_allclose(
                observed[key], metrics["test"][view][key], rtol=0, atol=1e-12
            )
        print(
            f"{view:>4} | {int((predictions[view] == labels).sum())}/{len(labels)} patients correct "
            f"| macro F1 {observed['macro_f1']:.4f}",
            flush=True,
        )
    interval = paired_bootstrap(labels, predictions["full"], predictions["roi"], metrics["seed"])
    np.testing.assert_allclose(
        interval, metrics["test"]["paired_patient_bootstrap_ci95"], rtol=0, atol=1e-12
    )
    print(
        f"Paired ROI minus full macro F1 interval: [{interval[0]:+.4f}, {interval[1]:+.4f}]",
        flush=True,
    )


def verify_explanations(prepared, run, splits):
    reference = read_json(run / "explanations" / "summary.json")
    seed = reference["method"]["seed"]
    rows = read_test_rows(prepared, run)
    count = sum(map(len, splits.values()))
    full = load_images(prepared / "full.npy", count)
    masks = load_images(prepared / "masks.npy", count)
    model = load_checkpoint(run / "full.pt")
    observed, _, grid = analyse(
        model, rows, full, masks, torch.device("cpu"), batch_size=16, seed=seed
    )
    if grid != reference["method"]["grad_cam_grid"]:
        raise ValueError("The Grad-CAM grid differs from the recorded grid.")
    groups = (
        ("all", observed, reference["overall"]),
        (
            "correct",
            [row for row in observed if row["correct"]],
            reference["by_prediction"]["correct"],
        ),
        (
            "incorrect",
            [row for row in observed if not row["correct"]],
            reference["by_prediction"]["incorrect"],
        ),
    )
    for group, group_rows, saved in groups:
        computed = summarize(group_rows, seed)
        for key in ("slices", "patients", "null_cam_slices", "slices_without_control"):
            if computed[key] != saved[key]:
                raise ValueError(f"Recomputed {key} differs in the {group} group.")
        for field in ("patient_weighted_means", "patient_bootstrap_95_ci"):
            for key, value in computed[field].items():
                if value is None:
                    if saved[field][key] is not None:
                        raise ValueError(f"Unexpected missing {field}.{key} in the {group} group.")
                else:
                    np.testing.assert_allclose(value, saved[field][key], rtol=1e-3, atol=2e-5)

    with (run / "explanations" / "slice_metrics.csv").open(encoding="utf-8", newline="") as stream:
        saved_rows = list(csv.DictReader(stream))
    expected_labels = [(int(row["index"]), int(row["prediction"])) for row in saved_rows]
    if [(row["index"], row["prediction"]) for row in observed] != expected_labels:
        raise ValueError("Some slice-level predictions differ from the saved analysis.")
    outside = sum(row["correct"] and row["cam_peak_in_mask"] == 0 for row in observed)
    total_correct = sum(row["correct"] for row in observed)
    print(
        f"Grad-CAM/occlusion: {len(rows)} slices; {outside}/{total_correct} correct slices "
        "had every peak outside the mask.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--run", type=Path, default=Path("runs/final"))
    parser.add_argument("--skip-explanations", action="store_true")
    args = parser.parse_args()
    manifest = args.prepared / "manifest.csv"
    if manifest.read_bytes() != (args.run / "manifest.csv").read_bytes():
        raise ValueError("The current manifest differs from the one recorded for this run.")
    metrics = read_json(args.run / "metrics.json")
    if metrics.get("test") is None:
        parser.error("Select a completed run with held-out test metrics.")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    splits = read_splits(manifest)
    verify_classifiers(args.prepared, args.run, metrics, splits)
    if not args.skip_explanations:
        verify_explanations(args.prepared, args.run, splits)
    print("Verification passed. The saved experiment files were read only.")


if __name__ == "__main__":
    main()
