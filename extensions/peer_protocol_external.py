"""Small, independent, one-class PitNET sensitivity check on a fixed public sample.

The 2D preview archive is a verified 31 MB CC-BY mirror of the external UK
cohort, not the 47 GB volume archive. It supplies one preselected maximum
tumor-area slice per patient. This experiment cannot estimate multiclass
accuracy and never changes training or model selection.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from peer_protocol_explain import (
    CAM_TARGETS,
    MODELS,
    attach_probs,
    cam_summary,
    digest,
    grad_cams,
    localization,
    save_json,
    shape_batches,
    write_csv,
)


MIRROR = "https://huggingface.co/datasets/MedOtter/Pituitary_tumor"
REVISION = "a1c133e54ebed240b0b0ea45f6d165689294bb5b"
SOURCE_URL = f"{MIRROR}/resolve/{REVISION}/preview/train-00000-of-00001.parquet"
SOURCE_SHA256 = "e7191c0ae569382334bb25231ebc23fda3139dd4d6e59b8cac24eab37987d4f2"
SOURCE_BYTES = 31_145_695
SAMPLE_SIZE = 20
TUMOR = (220, 50, 47)
CAROTID = (38, 139, 210)
BACKGROUND = (0, 0, 0)
LABEL = 2


def read_png(data, mode):
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.mode != mode:
            raise ValueError(f"Expected lossless PNG in {mode!r} mode")
        return np.asarray(image).copy()


def decode_tumor(mask_rgb):
    tumor = np.all(mask_rgb == TUMOR, axis=-1)
    carotid = np.all(mask_rgb == CAROTID, axis=-1)
    background = np.all(mask_rgb == BACKGROUND, axis=-1)
    if not np.all(tumor | carotid | background) or not tumor.any():
        raise ValueError("Mask has unsupported colors or lacks a tumor annotation")
    return tumor, carotid


def selection_rank(patient_id):
    return hashlib.sha256(f"external-v1:{patient_id}".encode("ascii")).hexdigest()


def subset_figure(directory, rows):
    """Show the first four hash-ranked cases, retaining their source geometry."""
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.3), layout="constrained")
    for axis, row in zip(axes, rows[:4], strict=True):
        folder = directory / "patients" / row["patient_id"]
        image = read_png((folder / "image.png").read_bytes(), "L")
        mask, _ = decode_tumor(read_png((folder / "mask.png").read_bytes(), "RGB"))
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.contour(mask, levels=[0.5], colors=["#5adad2"], linewidths=1.1)
        axis.set_title(f"Patient sample {row['rank']}")
        axis.axis("off")
    fig.suptitle("External UK pituitary MRI preview · first four preselected cases")
    fig.savefig(directory / "subset_examples.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def prepare(directory):
    parquet = directory / "source_preview.parquet"
    if parquet.stat().st_size != SOURCE_BYTES or digest(parquet) != SOURCE_SHA256:
        raise ValueError(
            "Pinned preview archive failed its expected size or SHA-256 check"
        )
    # PyArrow is optional and only needed to prepare the external cohort.
    try:
        import pyarrow.parquet as pq
    except ImportError:
        optional = (
            Path(__file__).resolve().parent / ".venv/report-build/external-python"
        )
        sys.path.insert(0, str(optional))
        import pyarrow.parquet as pq
    table = pq.read_table(
        parquet,
        columns=[
            "patient_id",
            "slice_index",
            "slice_selection",
            "image",
            "mask",
            "has_carotids",
            "resampled_to_image_grid",
        ],
    )
    entries = table.to_pylist()
    if len(entries) != 136 or {int(row["patient_id"]) for row in entries} != set(
        range(1, 137)
    ):
        raise ValueError("Expected exactly 136 unique external patient IDs")
    if {row["slice_selection"] for row in entries} != {"max_tumor_area"}:
        raise ValueError("Preview slice selection does not match the documented rule")

    # Check the RGB mask encoding using cases without carotid annotations.
    absent_carotid = [row for row in entries if not row["has_carotids"]]
    if {row["patient_id"] for row in absent_carotid} != {"73", "75", "132"}:
        raise ValueError("Unexpected absent-carotid validation cases")
    for row in absent_carotid:
        tumor, carotid = decode_tumor(read_png(row["mask"]["bytes"], "RGB"))
        if carotid.any():
            raise ValueError(
                "The preview's documented absent carotid has a nonempty carotid color"
            )

    # Rank patients by identifier before inspecting model predictions.
    selected = sorted(entries, key=lambda row: selection_rank(row["patient_id"]))[
        :SAMPLE_SIZE
    ]
    rows = []
    patients_dir = directory / "patients"
    if patients_dir.exists():
        raise FileExistsError("Subset already extracted; use the existing manifest")
    patients_dir.mkdir()
    for rank, row in enumerate(selected, 1):
        patient_id = row["patient_id"]
        image_bytes, mask_bytes = row["image"]["bytes"], row["mask"]["bytes"]
        image = read_png(image_bytes, "L")
        mask_rgb = read_png(mask_bytes, "RGB")
        tumor, carotid = decode_tumor(mask_rgb)
        if image.shape != tumor.shape or not np.any(image):
            raise ValueError(
                f"Image/mask shape or foreground error for external patient {patient_id}"
            )
        patient_dir = patients_dir / patient_id
        patient_dir.mkdir()
        image_file, mask_file = patient_dir / "image.png", patient_dir / "mask.png"
        image_file.write_bytes(image_bytes)
        mask_file.write_bytes(mask_bytes)
        rows.append(
            {
                "rank": rank,
                "patient_id": patient_id,
                "label": LABEL,
                "split": "external_test_only",
                "slice_index": int(row["slice_index"]),
                "slice_selection": row["slice_selection"],
                "height": image.shape[0],
                "width": image.shape[1],
                "tumor_pixels": int(tumor.sum()),
                "carotid_pixels": int(carotid.sum()),
                "source_mask_resampled": bool(row["resampled_to_image_grid"]),
                "rank_hash": selection_rank(patient_id),
                "image_sha256": digest(image_file),
                "mask_sha256": digest(mask_file),
            }
        )
    manifest = directory / "subset_manifest.csv"
    write_csv(manifest, rows)
    metadata = {
        "scope": "independent external one-class pituitary sensitivity only",
        "source_publication": "https://doi.org/10.1038/s41597-024-04218-8",
        "source_data": "https://doi.org/10.6084/m9.figshare.27894084.v1",
        "mirror": MIRROR,
        "license": "CC BY 4.0",
        "mirror_revision": REVISION,
        "preview_source_url": SOURCE_URL,
        "preview_bytes": SOURCE_BYTES,
        "preview_sha256": SOURCE_SHA256,
        "eligible_patient_ids": 136,
        "selected_patients": SAMPLE_SIZE,
        "selection_rule": "First 20 by ascending SHA256('external-v1:' + patient_id); one slice per patient",
        "selected_ids": [r["patient_id"] for r in rows],
        "subset_manifest_sha256": digest(manifest),
        "patient_source": "Queen Square / University College London, 2021–2023; distinct cohort from Cheng's Chinese source",
        "mask_semantics": {
            "tumor_gland_complex": TUMOR,
            "carotids_excluded": CAROTID,
            "background": BACKGROUND,
        },
        "mask_validation": "Exact lossless RGB palette validated with 3 documented cases without carotid annotation (73,75,132)",
        "image_representation": "Source preview 8-bit grayscale PNG, one maximum-tumor-area slice per patient. Float NIfTI volumes and their rendering transform are unavailable here.",
        "transformations": "At inference, original peer nonzero-preview-intensity z-score; native 20% bounding-box ROI for B models; identical explicit resize as frozen training if applicable; any-coverage binary mask resizing.",
        "limitations": "One class, small sample, selected maximal lesion slices; clinical spectrum, image preprocessing, intensity quantization, field-of-view and geometry differ. The mask is the tumor-gland complex, not necessarily the lesion alone. No estimate of three-class discrimination, specificity or clinical generalization.",
    }
    save_json(directory / "dataset_metadata.json", metadata)
    subset_figure(directory, rows)
    print(
        f"Prepared {len(rows)} external patients: {', '.join(metadata['selected_ids'])}",
        flush=True,
    )


class ExternalDataset:
    def __init__(self, directory, rows, view, size):
        self.directory, self.rows, self.view, self.size = directory, rows, view, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from peer_protocol_data import _resize, extract_roi, normalize_foreground

        row = self.rows[index]
        patient_id = row["patient_id"]
        patient_dir = self.directory / "patients" / patient_id
        image_file, mask_file = patient_dir / "image.png", patient_dir / "mask.png"
        if (
            digest(image_file) != row["image_sha256"]
            or digest(mask_file) != row["mask_sha256"]
        ):
            raise ValueError("External source image or mask digest mismatch")
        raw = read_png(image_file.read_bytes(), "L")
        mask, _ = decode_tumor(read_png(mask_file.read_bytes(), "RGB"))
        normalized = normalize_foreground(raw, min_foreground_std=1e-8)
        image, foreground = normalized.image, normalized.foreground
        if self.view == "roi":
            image, mask, crop = extract_roi(image, mask, 20)
            foreground = foreground[crop.expanded_box.slices]
        if self.size is not None:
            image, mask, foreground = _resize(image, mask, foreground, self.size)
        return {
            "image": image.copy(order="C"),
            "mask": mask.copy(order="C"),
            "foreground": foreground.copy(order="C"),
            "label": LABEL,
            "patient_id": patient_id,
            "slice_id": int(row["slice_index"]),
        }


def wilson(successes, total):
    proportion, z = successes / total, 1.959963984540054
    center = (proportion + z * z / (2 * total)) / (1 + z * z / total)
    radius = (
        z
        * np.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total**2))
        / (1 + z * z / total)
    )
    return [float(max(0, center - radius)), float(min(1, center + radius))]


def evaluate(directory, run_directory, models, device, threads):
    from peer_protocol_train import get_reference_model

    metadata = json.loads(
        (directory / "dataset_metadata.json").read_text(encoding="utf-8")
    )
    manifest = directory / "subset_manifest.csv"
    if (
        digest(manifest) != metadata["subset_manifest_sha256"]
        or metadata["preview_sha256"] != SOURCE_SHA256
    ):
        raise ValueError("External cohort manifest identity changed")
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [r["patient_id"] for r in rows] != metadata["selected_ids"] or len(
        {r["patient_id"] for r in rows}
    ) != SAMPLE_SIZE:
        raise ValueError("The fixed 20-patient cohort changed")
    run = json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
    size = run["protocol"]["image_size"]
    torch.set_num_threads(threads)
    selected = {}
    for model_id in dict.fromkeys(models):
        checkpoint = run_directory / "final" / f"{model_id}.pt"
        recorded = run.get("final", {}).get(model_id)
        if recorded is None or not checkpoint.exists():
            continue
        if digest(checkpoint) != recorded["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed for {model_id}")
        selected[model_id] = checkpoint, recorded["checkpoint_sha256"]
    if not selected:
        raise ValueError("No verified final checkpoints available")
    output = directory / "evaluation"
    if output.exists():
        raise FileExistsError("An external evaluation already exists")
    output.mkdir()
    summary = {
        "scope": "one-class external pituitary sensitivity, frozen models only",
        "patients": SAMPLE_SIZE,
        "dataset_metadata_sha256": digest(directory / "dataset_metadata.json"),
        "training_manifest_sha256": run["protocol"]["manifest_sha256"],
        "image_size": size,
        "unavailable_models": [m for m in models if m not in selected],
        "models": {},
    }
    observations = []
    for model_id, (checkpoint, checkpoint_sha) in selected.items():
        model = get_reference_model(model_id)
        model.load_state_dict(
            torch.load(checkpoint, weights_only=True, map_location="cpu")
        )
        model.requires_grad_(False).to(device).eval()
        dataset = ExternalDataset(
            directory, rows, "whole" if model_id.startswith("A") else "roi", size
        )
        result = []
        for samples in shape_batches(dataset, 4):
            probabilities, maps, grid = grad_cams(model, samples, device)
            for i, (sample, scores) in enumerate(
                zip(samples, probabilities, strict=True)
            ):
                entry = {
                    "model": model_id,
                    "patient_id": sample["patient_id"],
                    "slice_index": sample["slice_id"],
                    "label": LABEL,
                    "correct": bool(scores.argmax() == LABEL),
                    "cam_height": grid[0],
                    "cam_width": grid[1],
                }
                attach_probs(entry, "original", scores)
                for target in CAM_TARGETS:
                    entry.update(
                        {
                            f"{target}_{key}": value
                            for key, value in localization(
                                maps[target][i], sample["mask"]
                            ).items()
                        }
                    )
                result.append(entry)
        hits = sum(r["correct"] for r in result)
        summary["models"][model_id] = {
            "checkpoint_sha256": checkpoint_sha,
            "pituitary_correct": hits,
            "sensitivity": hits / SAMPLE_SIZE,
            "wilson_ci95": wilson(hits, SAMPLE_SIZE),
            "mean_pituitary_probability": float(
                np.mean([r["original_p2"] for r in result])
            ),
            "predictions": {
                str(label): sum(r["original_prediction"] == label for r in result)
                for label in range(3)
            },
            "cam": {target: cam_summary(result, target) for target in CAM_TARGETS},
        }
        observations.extend(result)
        print(
            f"External {model_id}: {hits}/{SAMPLE_SIZE} pituitary patients correctly labeled",
            flush=True,
        )
    write_csv(output / "external_predictions.csv", observations)
    save_json(output / "sensitivity.json", summary)
    labels = list(summary["models"])
    fig, ax = plt.subplots(figsize=(7.0, 3.8), layout="constrained")
    for i, name in enumerate(labels):
        result = summary["models"][name]
        value = result["sensitivity"]
        low, high = result["wilson_ci95"]
        ax.errorbar(
            i,
            100 * value,
            yerr=[[100 * (value - low)], [100 * (high - value)]],
            fmt="o",
            capsize=4,
            color="#087f83",
            linewidth=2,
        )
        ax.annotate(
            f"{result['pituitary_correct']}/{SAMPLE_SIZE}",
            (i, 100 * value),
            xytext=(8, 3),
            textcoords="offset points",
            color="#173a53",
        )
    ax.set(
        xticks=range(len(labels)),
        xticklabels=labels,
        ylim=(-5, 108),
        xlim=(-0.5, len(labels) - 0.3),
        ylabel="Pituitary sensitivity (%)",
        title="Independent UK pituitary cohort · one slice per patient",
    )
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "sensitivity.png", dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "evaluate"), default="prepare")
    parser.add_argument(
        "--external", type=Path, default=Path("runs/peer_protocol/external")
    )
    parser.add_argument("--run", type=Path, default=Path("runs/peer_protocol"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.external)
    else:
        name = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if args.device == "auto"
            else args.device
        )
        evaluate(args.external, args.run, args.models, torch.device(name), args.threads)


if __name__ == "__main__":
    main()
