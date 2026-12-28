"""Replay the selected ROI checkpoint and audit the patient-level predictions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import CLASS_NAMES
from train import Slices, read_splits, scores_by_patient
from transfer_learning import FROZEN_MODULES, WEIGHTS, model_parts
from verify_enhancements import check_predictions, read_csv, read_json, sha256


@torch.inference_mode()
def predict(path, seed, images, rows):
    """Replay directly from pixels, bypassing training's cached features."""
    encoder, tail = model_parts(seed, None, torch.device("cpu"))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    encoder.load_state_dict(checkpoint["encoder"])
    tail.load_state_dict(checkpoint["tail"])
    model = torch.nn.Sequential(encoder, tail).eval()
    transform = WEIGHTS.transforms()
    mean = torch.tensor(transform.mean).view(1, 3, 1, 1)
    std = torch.tensor(transform.std).view(1, 3, 1, 1)
    probabilities = {}
    for pixels, _, patients in DataLoader(Slices(images, rows), batch_size=16):
        inputs = (pixels.float() / 255 - mean) / std
        for patient, probability in zip(
            patients, model(inputs).softmax(1), strict=True
        ):
            probabilities.setdefault(patient, []).append(probability)
    return {
        pid: torch.stack(probs).mean(0).numpy() for pid, probs in probabilities.items()
    }


def verify(run, prepared, comparison):
    manifest = prepared / "manifest.csv"
    checkpoint = run / "roi_imagenet.pt"
    report = read_json(run / "metrics.json")
    if sha256(manifest) != report["manifest_sha256"] or sha256(
        run / "manifest.csv"
    ) != sha256(manifest):
        raise ValueError("Manifest changed.")
    if sha256(checkpoint) != report["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed.")
    if report["frozen_feature_modules"] != FROZEN_MODULES or report[
        "class_names"
    ] != list(CLASS_NAMES):
        raise ValueError("Architecture or class order changed.")
    for stage in report["stages"].values():
        best = max(stage["history"], key=lambda item: item["val_macro_f1"])
        if (
            best["epoch"] != stage["best_epoch"]
            or best["val_macro_f1"] != stage["best_val_macro_f1"]
        ):
            raise ValueError("Checkpoint selection disagrees with validation history.")

    splits = read_splits(manifest)
    expected = {row["patient_id"]: int(row["label"]) for row in splits["test"]}
    if (
        len(expected) != report["test"]["patients"]
        or len(splits["test"]) != report["test"]["slices"]
    ):
        raise ValueError("Test cohort size changed.")
    rows = read_csv(run / "patient_predictions.csv")
    fields = [f"p_roi_imagenet_{i}" for i in range(len(CLASS_NAMES))]
    metrics = report["test"]["arms"]["roi_imagenet"]
    labels, archived = check_predictions(
        rows, expected, "prediction_roi_imagenet", fields, metrics
    )
    images = np.load(prepared / "roi.npy", mmap_mode="r", allow_pickle=False)
    predictions = predict(checkpoint, report["seed"], images, splits["test"])
    probabilities = np.stack([predictions[row["patient_id"]] for row in rows])
    stored = np.asarray([[float(row[field]) for field in fields] for row in rows])
    np.testing.assert_allclose(probabilities, stored, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(probabilities.argmax(1), archived)
    print(
        f"Replayed {len(expected)} patients. Maximum probability difference: "
        f"{np.max(np.abs(probabilities - stored)):.2g}."
    )
    print(f"Patient macro F1: {scores_by_patient(labels, archived)['macro_f1']:.6f}.")
    if comparison:
        if sha256(comparison / "manifest.csv") != sha256(manifest):
            raise ValueError("The earlier model used a different split.")
        earlier = read_csv(comparison / "patient_predictions.csv")
        earlier_metrics = read_json(comparison / "metrics.json")["test"]["arms"][
            "roi_imagenet"
        ]
        check_predictions(
            earlier, expected, "prediction_roi_imagenet", fields, earlier_metrics
        )
        reference = {
            row["patient_id"]: int(row["prediction_roi_imagenet"]) for row in earlier
        }
        same = sum(
            reference[row["patient_id"]] == prediction
            for row, prediction in zip(rows, archived, strict=True)
        )
        print(
            f"Matching labels with the earlier partial fine-tune: {same}/{len(rows)}."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--run", type=Path, default=Path("runs/progressive"))
    parser.add_argument(
        "--compare", type=Path, help="Earlier four-arm transfer experiment folder."
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    verify(args.run, args.prepared, args.compare)


if __name__ == "__main__":
    main()
