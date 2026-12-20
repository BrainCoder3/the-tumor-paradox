"""Evaluate the two frozen fully-trainable MobileNet CNNs on external PitNETs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from peer_protocol_explain import attach_probs, digest, save_json, write_csv
from peer_protocol_external import ExternalDataset, LABEL, SAMPLE_SIZE, SOURCE_SHA256, wilson
from peer_protocol_transfer import CONDITIONS, MobileNetMRI


def evaluate(directory, transfer_run, threads):
    torch.set_num_threads(threads)
    metadata_path = directory / "dataset_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    manifest = directory / "subset_manifest.csv"
    if (
        digest(manifest) != metadata["subset_manifest_sha256"]
        or metadata["preview_sha256"] != SOURCE_SHA256
    ):
        raise ValueError("External cohort identity changed")
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != SAMPLE_SIZE or [r["patient_id"] for r in rows] != metadata["selected_ids"]:
        raise ValueError("Expected the fixed, preselected external patient sample.")

    summary_path = transfer_run / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    protocol = summary["protocol"]
    finals = summary.get("final", {})
    if set(finals) != set(CONDITIONS):
        raise ValueError(
            "Both final MobileNet checkpoints must be frozen before external inference"
        )
    if protocol["view"] != "roi" or protocol["size"] != 128 or not protocol["all_layers_trainable"]:
        raise ValueError("The saved native-ROI-to-128 fully trainable experiment differs")
    checkpoints = {}
    for name in CONDITIONS:
        path = transfer_run / "final" / name / "selected.pt"
        if digest(path) != finals[name]["checkpoint_sha256"]:
            raise ValueError(f"Final MobileNet weights changed: {name}")
        checkpoints[name] = path

    output = directory / "transfer_metrics.json"
    prediction_path = directory / "transfer_predictions.csv"
    figure_path = directory / "transfer_sensitivity.png"
    if any(p.exists() for p in (output, prediction_path, figure_path)):
        raise FileExistsError("External MobileNet evaluation files already exist")

    # MobileNetMRI applies the remaining intensity and ImageNet normalization.
    dataset = ExternalDataset(directory, rows, protocol["view"], protocol["size"])
    inputs = torch.from_numpy(np.stack([dataset[i]["image"] for i in range(len(dataset))])[:, None])
    metrics = {
        "scope": "Independent external one-class pituitary sensitivity on 20 fixed patients",
        "patients": SAMPLE_SIZE,
        "slices_per_patient": 1,
        "patient_ids": metadata["selected_ids"],
        "external_metadata_sha256": digest(metadata_path),
        "external_manifest_sha256": digest(manifest),
        "transfer_summary_sha256": digest(summary_path),
        "training_manifest_sha256": protocol["manifest_sha256"],
        "input_view": protocol["view"],
        "image_size": protocol["size"],
        "all_layers_trainable": protocol["all_layers_trainable"],
        "training_epochs": summary["final_epochs"],
        "device": "cpu",
        "pytorch": str(torch.__version__),
        "models": {},
        "preprocessing": "Lossless 8-bit preview intensity, nonzero foreground z-score, native 20% tumor bounds crop, antialiased resize to 128×128, MobileNetMRI clamp [-3,3], grayscale [0,1] and ImageNet channel normalization.",
        "limitations": "Expert-guided ROI input, one tumor class, one max-tumor-area preview slice per patient, 20 selected patients. No multiclass accuracy/F1, specificity, deployment validity, or calibrated probability claims; source image quantization and tumor-gland annotation differ from Cheng.",
        "source": metadata["source_publication"],
        "mirror": metadata["mirror"],
        "mirror_revision": metadata["mirror_revision"],
    }
    observations, correctness = [], {}
    for name in CONDITIONS:
        # Loading the full checkpoint restores the head and normalization buffers.
        model = MobileNetMRI("random", None, protocol["seed"])
        model.load_state_dict(torch.load(checkpoints[name], weights_only=True, map_location="cpu"))
        model.to(memory_format=torch.channels_last).requires_grad_(False).eval()
        with torch.inference_mode():
            probabilities = torch.cat(
                [model(inputs[i : i + 4]).softmax(dim=1) for i in range(0, len(inputs), 4)]
            ).numpy()
        if probabilities.shape != (SAMPLE_SIZE, 3) or not np.isfinite(probabilities).all():
            raise ValueError("Expected finite three-class probabilities for all 20 patients")
        predictions = probabilities.argmax(axis=1)
        correct = predictions == LABEL
        correctness[name] = correct
        hits = int(correct.sum())
        metrics["models"][name] = {
            "checkpoint_sha256": finals[name]["checkpoint_sha256"],
            "pituitary_correct": hits,
            "pituitary_sensitivity": hits / SAMPLE_SIZE,
            "wilson_ci95": wilson(hits, SAMPLE_SIZE),
            "mean_pituitary_probability": float(probabilities[:, LABEL].mean()),
            "prediction_counts": {
                str(label): int((predictions == label).sum()) for label in range(3)
            },
        }
        for row, values in zip(rows, probabilities, strict=True):
            result = {
                "initialization": name,
                "patient_id": row["patient_id"],
                "slice_index": int(row["slice_index"]),
                "true_class": LABEL,
                "correct": bool(values.argmax() == LABEL),
            }
            attach_probs(result, "model", values)
            observations.append(result)
        print(f"External MobileNet {name}: {hits}/{SAMPLE_SIZE} pituitary patients", flush=True)

    random, pretrained = correctness["random"], correctness["imagenet"]
    metrics["paired"] = {
        "both_correct": int((random & pretrained).sum()),
        "random_only_correct": int((random & ~pretrained).sum()),
        "imagenet_only_correct": int((~random & pretrained).sum()),
        "both_incorrect": int((~random & ~pretrained).sum()),
        "sensitivity_difference_imagenet_minus_random": float(pretrained.mean() - random.mean()),
    }

    fig, axis = plt.subplots(figsize=(6.5, 3.7), layout="constrained")
    for i, (name, label, color) in enumerate(
        (
            ("random", "Random initialization", "#173a53"),
            ("imagenet", "ImageNet initialization", "#087f83"),
        )
    ):
        result = metrics["models"][name]
        value = result["pituitary_sensitivity"]
        lower, upper = result["wilson_ci95"]
        axis.errorbar(
            i,
            100 * value,
            yerr=[[max(0, 100 * (value - lower))], [max(0, 100 * (upper - value))]],
            marker="o",
            capsize=5,
            color=color,
            linewidth=2,
            markersize=8,
        )
        axis.annotate(
            f"{result['pituitary_correct']}/{SAMPLE_SIZE}",
            (i, 100 * value),
            xytext=(10, 0),
            textcoords="offset points",
            color=color,
            va="center",
        )
    axis.set(
        xticks=[0, 1],
        xticklabels=["Random initialization", "ImageNet initialization"],
        xlim=(-0.5, 1.5),
        ylim=(-5, 108),
        ylabel="Pituitary sensitivity (%)",
        title="Independent external UK pituitary sample",
    )
    axis.grid(axis="y", alpha=0.2)
    fig.savefig(figure_path, dpi=250)
    plt.close(fig)
    write_csv(prediction_path, observations)
    save_json(output, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", type=Path, default=Path("runs/peer_protocol/external"))
    parser.add_argument("--transfer-run", type=Path, default=Path("runs/peer_protocol/transfer"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    evaluate(args.external, args.transfer_run, args.threads)
