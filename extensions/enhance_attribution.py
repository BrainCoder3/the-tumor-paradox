"""Extra held-out interpretability checks for the two trained full-image CNNs."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from explain import MAX_TRANSLATIONS, control_masks, grad_cam, localization_fields, read_test_rows
from train import CNN, get_device, scores_by_patient


CLASS_NAMES = ("meningioma", "glioma", "pituitary_tumor")
FILLS = ("zero", "foreground_mean")
CONDITIONS = (
    "original",
    *(
        f"{fill}_{region}"
        for fill in FILLS
        for region in ("tumor", "first_control", "all_controls")
    ),
)
CAM_FIELDS = (
    "cam_mass_in_mask",
    "uniform_mass_in_mask",
    "cam_mass_in_controls",
    "cam_mass_minus_uniform",
    "cam_mass_tumor_minus_controls",
    "cam_peak_in_mask",
)
TRUE_CAM_FIELDS = tuple(f"true_class_{field}" for field in CAM_FIELDS)
BOOTSTRAP_REPLICATES = 2000
SEED = 42


class MobileWholeCNN(nn.Module):
    """The saved encoder and tail, with the exact transfer-training normalization."""

    def __init__(self, encoder, tail, mean, std):
        super().__init__()
        self.features = nn.Sequential(encoder, tail[0])
        self.classifier = tail[1:]
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, grayscale):
        images = ((grayscale - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        return self.classifier(self.features(images))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_model(model_name, run, device):
    if model_name == "compact":
        model = CNN()
        model.load_state_dict(torch.load(run / "full.pt", map_location="cpu", weights_only=True))
    else:
        from transfer_learning import model_parts, WEIGHTS

        encoder, tail = model_parts(SEED, None, device)
        checkpoint = torch.load(run / "full_imagenet.pt", map_location="cpu", weights_only=True)
        encoder.load_state_dict(checkpoint["encoder"])
        tail.load_state_dict(checkpoint["tail"])
        normalization = WEIGHTS.transforms()
        model = MobileWholeCNN(encoder, tail, normalization.mean, normalization.std)
    return model.to(device).eval()


def prepare_test(rows, prepared):
    full = np.load(prepared / "full.npy", mmap_mode="r")
    masks = np.load(prepared / "masks.npy", mmap_mode="r")
    cases = []
    for row in rows:
        index = int(row["index"])
        image = full[index].astype(np.float32) / 255
        tumor = masks[index].astype(bool)
        if not tumor.any() or not (image > 0).any():
            raise ValueError(f"Empty foreground or tumor at slice {row['slice_id']}.")
        # Reuse the same control regions for every model and fill.
        controls = control_masks(image, tumor, np.random.default_rng([SEED, index]))
        if not controls:
            raise ValueError(
                f"Slice {row['slice_id']} has no matched control in the archived cohort protocol."
            )
        foreground_mean = image[image > 0].mean(dtype=np.float32)
        cases.append((row, image, tumor, controls, foreground_mean))
    return cases


@torch.inference_mode()
def predict(model, altered, device, batch_size):
    outputs = []
    for first in range(0, len(altered), batch_size):
        images = np.stack(altered[first : first + batch_size])[:, None]
        probabilities = model(torch.from_numpy(images).to(device)).softmax(dim=1)
        outputs.append(probabilities.cpu().numpy())
    probabilities = np.concatenate(outputs)
    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite probability during occlusion.")
    return probabilities


def attach_probabilities(row, name, probabilities):
    row[f"{name}_prediction"] = int(probabilities.argmax())
    for label, value in enumerate(probabilities):
        row[f"{name}_p{label}"] = float(value)


def analyse(model, cases, device, batch_size, model_name):
    results = []
    started = perf_counter()
    for first in range(0, len(cases), batch_size):
        batch = cases[first : first + batch_size]
        gray = np.stack([case[1] for case in batch])
        original, cams, grid = grad_cam(model, torch.from_numpy(gray[:, None]).to(device))
        original = original.cpu().numpy()
        if not np.isfinite(original).all():
            raise ValueError("Nonfinite original probability.")
        perturbed = {}
        for fill_name in FILLS:
            altered = []
            for _, image, tumor, controls, mean_value in batch:
                fill = np.float32(0) if fill_name == "zero" else mean_value
                altered.extend(np.where(mask, fill, image) for mask in [tumor, *controls])
            perturbed[fill_name] = predict(model, altered, device, batch_size)

        offset = 0
        for (record, _, tumor, controls, mean_value), original_probs, cam in zip(
            batch, original, cams
        ):
            # Keep all class probabilities for patient-level aggregation.
            count = len(controls)
            row = {
                "index": int(record["index"]),
                "slice_id": record["slice_id"],
                "patient_id": record["patient_id"],
                "label": int(record["label"]),
                "control_count": count,
                "foreground_mean_fill": float(mean_value),
                **localization_fields(cam, tumor, controls),
            }
            attach_probabilities(row, "original", original_probs)
            for fill_name, all_probabilities in perturbed.items():
                group = all_probabilities[offset : offset + 1 + count]
                attach_probabilities(row, f"{fill_name}_tumor", group[0])
                attach_probabilities(row, f"{fill_name}_first_control", group[1])
                attach_probabilities(row, f"{fill_name}_all_controls", group[1:].mean(axis=0))
            results.append(row)
            offset += 1 + count
        if first == 0 or (first // batch_size + 1) % 4 == 0 or len(results) == len(cases):
            print(
                f"{model_name}: {len(results)}/{len(cases)} slices in {perf_counter() - started:.1f} s",
                flush=True,
            )
    return results, grid


def true_class_heatmaps(model, images, labels):
    """Use the ground-truth logit instead of the model's predicted logit."""
    activations = []
    hook = model.features.register_forward_hook(lambda _, args, output: activations.append(output))
    try:
        logits = model(images)
    finally:
        hook.remove()
    (features,) = activations
    scores = logits.gather(1, labels[:, None])
    (gradients,) = torch.autograd.grad(scores.sum(), features)
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    maps = (weights * features).sum(dim=1, keepdim=True).relu()
    return (
        F.interpolate(maps, size=images.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        .detach()
        .cpu()
        .numpy()
    )


def add_true_class_cams(model, cases, slices, device, batch_size):
    """Only wrong predictions require another map; the two targets coincide on a correct prediction."""
    lookup = {row["index"]: row for row in slices}
    incorrect = [
        case
        for case in cases
        if (row := lookup[int(case[0]["index"])])["original_prediction"] != row["label"]
    ]
    for row in slices:
        if row["original_prediction"] == row["label"]:
            row.update({f"true_class_{field}": row[field] for field in CAM_FIELDS})
    for first in range(0, len(incorrect), batch_size):
        batch = incorrect[first : first + batch_size]
        images = torch.from_numpy(np.stack([case[1] for case in batch])[:, None]).to(device)
        labels = torch.tensor([int(case[0]["label"]) for case in batch], device=device)
        cams = true_class_heatmaps(model, images, labels)
        for (record, _, mask, controls, _), cam in zip(batch, cams):
            fields = localization_fields(cam, mask, controls)
            lookup[int(record["index"])].update(
                {f"true_class_{field}": fields[field] for field in CAM_FIELDS}
            )
    print(
        f"True-class Grad-CAM: {len(incorrect)} additional maps for originally incorrect slices",
        flush=True,
    )


def average_available(values):
    available = [v for v in values if v is not None]
    return float(np.mean(available)) if available else None


def by_patient(rows):
    patient_slices = defaultdict(list)
    for row in rows:
        patient_slices[row["patient_id"]].append(row)
    patients = []
    for patient, group in sorted(patient_slices.items()):
        record = {
            "patient_id": patient,
            "label": group[0]["label"],
            "slices": len(group),
            **{
                field: average_available([row[field] for row in group])
                for field in (*CAM_FIELDS, *TRUE_CAM_FIELDS)
            },
        }
        for condition in CONDITIONS:
            probabilities = np.mean(
                [[r[f"{condition}_p{label}"] for label in range(3)] for r in group], axis=0
            )
            attach_probabilities(record, condition, probabilities)
        patients.append(record)
    return patients


def bootstrap_ci(values):
    if len(values) < 2:
        return None
    rng = np.random.default_rng(SEED)
    sample = rng.choice(values, size=(BOOTSTRAP_REPLICATES, len(values)), replace=True)
    return (100 * np.percentile(sample.mean(axis=1), [2.5, 97.5])).tolist()


def patient_metrics(patients):
    truth = np.array([row["label"] for row in patients])
    baseline = np.array([row["original_prediction"] for row in patients])
    metrics = {}
    for condition in CONDITIONS:
        prediction = np.array([row[f"{condition}_prediction"] for row in patients])
        if len(np.unique(truth)) == len(CLASS_NAMES):
            result = scores_by_patient(truth, prediction)
            result["recall_by_class"] = dict(zip(CLASS_NAMES, result["recall_by_class"].values()))
        else:
            # Within a single class, accuracy is recall.
            result = {"recall": float((prediction == truth).mean())}
        unchanged = prediction == baseline
        result.update(
            {
                "patients": len(truth),
                "correct_patients": int((prediction == truth).sum()),
                "retained_original_label": int(unchanged.sum()),
                "retained_original_correct": int((unchanged & (baseline == truth)).sum()),
                "originally_correct_patients": int((baseline == truth).sum()),
            }
        )
        metrics[condition] = result
    return metrics


def slice_metrics(rows):
    truth = np.array([row["label"] for row in rows])
    baseline = np.array([row["original_prediction"] for row in rows])
    outcomes = {}
    for condition in CONDITIONS:
        prediction = np.array([row[f"{condition}_prediction"] for row in rows])
        unchanged = prediction == baseline
        outcomes[condition] = {
            "slices": len(truth),
            "correct_slices": int((prediction == truth).sum()),
            "retained_original_label": int(unchanged.sum()),
            "retained_original_correct": int((unchanged & (baseline == truth)).sum()),
            "originally_correct_slices": int((baseline == truth).sum()),
        }
    return outcomes


def occlusion_contrasts(rows):
    contrasts = {}
    original = np.array([r[f"original_p{r['label']}"] for r in rows])
    for fill_name in FILLS:
        tumor = original - np.array([r[f"{fill_name}_tumor_p{r['label']}"] for r in rows])
        comparison = {"mean_tumor_drop_pp": float(100 * tumor.mean())}
        for control_name in ("first_control", "all_controls"):
            control = original - np.array(
                [r[f"{fill_name}_{control_name}_p{r['label']}"] for r in rows]
            )
            difference = tumor - control
            comparison[control_name] = {
                "mean_control_drop_pp": float(100 * control.mean()),
                "tumor_minus_control_drop_pp": float(100 * difference.mean()),
                "paired_patient_bootstrap_ci95_pp": bootstrap_ci(difference),
            }
        contrasts[fill_name] = comparison
    return contrasts


def summarize_group(slices):
    patients = by_patient(slices)
    correct = [r for r in slices if r["original_prediction"] == r["label"]]
    return {
        "patients": len(patients),
        "slices": len(slices),
        "correct_original_slices": len(correct),
        "null_cam_slices": sum(r["cam_mass_in_mask"] is None for r in slices),
        "true_class_null_cam_slices": sum(r["true_class_cam_mass_in_mask"] is None for r in slices),
        "correct_slices_with_all_peak_pixels_outside": sum(
            r["cam_peak_in_mask"] == 0 for r in correct
        ),
        "cam_patient_weighted_percent": {
            field: None
            if (value := average_available([r[field] for r in patients])) is None
            else 100 * value
            for field in CAM_FIELDS
        },
        "true_class_cam_patient_weighted_percent": {
            field: None
            if (value := average_available([r[f"true_class_{field}"] for r in patients])) is None
            else 100 * value
            for field in CAM_FIELDS
        },
        "patient_metrics": patient_metrics(patients),
        "slice_metrics": slice_metrics(slices),
        "patient_weighted_occlusion": occlusion_contrasts(patients),
    }


def cam_by_correctness(slices):
    results = {}
    for name, correct in (("correct", True), ("incorrect", False)):
        rows = [r for r in slices if (r["original_prediction"] == r["label"]) == correct]
        patients = by_patient(rows)
        valid = [
            r
            for r in rows
            if r["cam_mass_in_mask"] is not None and r["true_class_cam_mass_in_mask"] is not None
        ]
        paired = by_patient(valid)
        predicted_mass = np.array([r["cam_mass_in_mask"] for r in paired])
        true_mass = np.array([r["true_class_cam_mass_in_mask"] for r in paired])
        results[name] = {
            "slices": len(rows),
            "patients": len(patients),
            "null_cam_slices": sum(r["cam_mass_in_mask"] is None for r in rows),
            "true_class_null_cam_slices": sum(
                r["true_class_cam_mass_in_mask"] is None for r in rows
            ),
            "patient_weighted_percent": {
                field: None
                if (value := average_available([r[field] for r in patients])) is None
                else 100 * value
                for field in CAM_FIELDS
            },
            "true_class_patient_weighted_percent": {
                field: None
                if (value := average_available([r[f"true_class_{field}"] for r in patients]))
                is None
                else 100 * value
                for field in CAM_FIELDS
            },
            "paired_valid_targets": {
                "slices": len(valid),
                "patients": len(paired),
                "predicted_class_mass_percent": 100 * float(predicted_mass.mean())
                if len(paired)
                else None,
                "true_class_mass_percent": 100 * float(true_mass.mean()) if len(paired) else None,
                "uniform_area_percent": 100
                * float(np.mean([r["uniform_mass_in_mask"] for r in paired]))
                if len(paired)
                else None,
                "true_minus_predicted_mass_pp": 100 * float((true_mass - predicted_mass).mean())
                if len(paired)
                else None,
                "paired_patient_bootstrap_ci95_pp": bootstrap_ci(true_mass - predicted_mass),
            },
        }
    return results


def replay_baseline(patients, run, name):
    arm = "full" if name == "compact" else "full_imagenet"
    archived = {r["patient_id"]: r for r in read_csv(run / "patient_predictions.csv")}
    if {r["patient_id"] for r in patients} != set(archived):
        raise ValueError("Patient baseline replay membership differs.")
    errors = []
    for row in patients:
        old = archived[row["patient_id"]]
        if row["original_prediction"] != int(old[f"prediction_{arm}"]):
            raise ValueError("Patient baseline replay prediction differs.")
        errors.extend(abs(row[f"original_p{k}"] - float(old[f"p_{arm}_{k}"])) for k in range(3))
    if max(errors) > 2e-5:
        raise ValueError(f"Patient baseline replay probability differs by {max(errors):.7g}.")
    return {"same_predicted_labels": True, "max_probability_absolute_difference": max(errors)}


def replay_compact_zero(rows, run):
    archived = {r["slice_id"]: r for r in read_csv(run / "explanations/slice_metrics.csv")}
    errors = defaultdict(list)
    for row in rows:
        old = archived[row["slice_id"]]
        label = row["label"]
        if row["original_prediction"] != int(old["prediction"]) or row["control_count"] != int(
            old["control_count"]
        ):
            raise ValueError("Archived compact slice prediction or control count differs.")
        comparisons = {
            "true_probability": row[f"original_p{label}"],
            "tumor_probability_drop": row[f"original_p{label}"] - row[f"zero_tumor_p{label}"],
            "control_probability_drop": row[f"original_p{label}"]
            - row[f"zero_all_controls_p{label}"],
            "cam_mass_in_mask": row["cam_mass_in_mask"],
        }
        for key, value in comparisons.items():
            errors[key].append(abs(value - float(old[key])))
    maximums = {key: max(values) for key, values in errors.items()}
    if max(maximums.values()) > 2e-5:
        raise ValueError(f"Compact replay differs from archived slice metrics: {maximums}.")
    return {"same_slice_predictions_and_control_counts": True, "max_absolute_differences": maximums}


def plot(summary, output):
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.6,
            "text.color": "#183952",
            "axes.labelcolor": "#183952",
            "axes.edgecolor": "#DCE4E9",
            "axes.titlesize": 9.5,
            "axes.titleweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.color": "#4F6271",
            "ytick.color": "#4F6271",
            "legend.fontsize": 8,
            "legend.frameon": False,
            "grid.color": "#DCE4E9",
        }
    )
    models = summary["models"]
    names = {"compact": "Compact CNN", "imagenet": "ImageNet MobileNetV3"}
    colors = {"tumor": "#08796E", "all_controls": "#A64730"}
    for metric, ylabel, file_name in (
        ("correct_patients", "Correct patients (of 35)", "occlusion_patient_accuracy.png"),
        (
            "retained_original_label",
            "Patients retaining original label (of 35)",
            "occlusion_patient_retention.png",
        ),
    ):
        fig, axes = plt.subplots(
            1, len(models), figsize=(6.5, 3), sharey=True, squeeze=False, layout="constrained"
        )
        for axis, (name, model) in zip(axes[0], models.items()):
            metrics = model["overall"]["patient_metrics"]
            count = metrics["original"]["patients"]
            baseline = metrics["original"][metric]
            axis.axhline(baseline, linestyle="--", linewidth=1, color="#183952", label="Original")
            for offset, region in ((-0.18, "tumor"), (0.18, "all_controls")):
                values = [metrics[f"{fill}_{region}"][metric] for fill in FILLS]
                bars = axis.bar(
                    np.arange(len(FILLS)) + offset,
                    values,
                    width=0.31,
                    color=colors[region],
                    label="Tumor" if region == "tumor" else "Matched controls",
                )
                axis.bar_label(bars, padding=-13, color="white", fontsize=8)
            axis.set(
                xticks=[0, 1],
                xticklabels=["Zero fill", "Mean fill"],
                ylim=(0, count + 2),
                title=f"{names[name]}\nOriginal {baseline}/{count}",
            )
            axis.grid(axis="y", linewidth=0.4, alpha=0.4)
            axis.set_axisbelow(True)
        axes[0, 0].set_ylabel(ylabel)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
        fig.savefig(output / file_name, dpi=300)
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.5, 3), layout="constrained")
    positions = []
    labels = []
    for i, (name, model) in enumerate(models.items()):
        for j, fill_name in enumerate(FILLS):
            contrast = model["overall"]["patient_weighted_occlusion"][fill_name]["all_controls"]
            value = contrast["tumor_minus_control_drop_pp"]
            low, high = contrast["paired_patient_bootstrap_ci95_pp"]
            y = i * 3 + j
            axis.errorbar(
                value,
                y,
                xerr=[[value - low], [high - value]],
                fmt="o",
                capsize=3,
                color=("#183952", "#08796E")[j],
            )
            positions.append(y)
            labels.append(f"{names[name]}\n{'Zero fill' if j == 0 else 'Mean fill'}")
    axis.axvline(0, color="#4F6271", linestyle="--", linewidth=0.8)
    axis.set(
        yticks=positions,
        yticklabels=labels,
        xlabel="Tumor minus control probability drop\n(percentage points; 95% paired CI)",
    )
    axis.invert_yaxis()
    axis.grid(axis="x", linewidth=0.4, alpha=0.5)
    fig.savefig(output / "occlusion_paired_differences.png", dpi=300)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.5, 3), layout="constrained")
    target_groups = [
        model["cam_by_correctness"]["incorrect"]["paired_valid_targets"]
        for model in models.values()
    ]
    styles = (
        ("predicted_class_mass_percent", "Predicted-class map", "#A64730"),
        ("true_class_mass_percent", "Annotated-class map", "#08796E"),
        ("uniform_area_percent", "Mask area", "#A9BCC8"),
    )
    for offset, (field, label, color) in zip((-0.22, 0, 0.22), styles):
        values = [group[field] for group in target_groups]
        bars = axis.bar(
            np.arange(len(models)) + offset, values, width=0.2, label=label, color=color
        )
        axis.bar_label(bars, fmt="%.2f", padding=2.5, fontsize=8)
    axis.set(
        xticks=np.arange(len(models)),
        xticklabels=[
            f"{names[name]}\n{group['slices']} valid error slices, {group['patients']} patients"
            for name, group in zip(models, target_groups)
        ],
        ylabel="Positive activation or area (%)",
        ylim=(0, None),
    )
    axis.set_ylim(top=axis.get_ylim()[1] * 1.12)
    axis.grid(axis="y", linewidth=0.4, alpha=0.5)
    axis.set_axisbelow(True)
    fig.legend(*axis.get_legend_handles_labels(), loc="outside upper center", ncol=3)
    fig.savefig(output / "cam_target_comparison.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--compact-run", type=Path, default=Path("runs/final"))
    parser.add_argument("--transfer-run", type=Path, default=Path("runs/transfer"))
    parser.add_argument("--output", type=Path, default=Path("runs/enhancements/attribution"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    rows = read_test_rows(args.prepared, args.compact_run)
    if (args.prepared / "manifest.csv").read_bytes() != (
        args.transfer_run / "manifest.csv"
    ).read_bytes():
        raise ValueError("The transfer and compact experiments did not share the same manifest.")
    cases = prepare_test(rows, args.prepared)
    args.output.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    summary = {
        "protocol": {
            "seed": SEED,
            "cohort": "archived held-out test manifest",
            "slices": len(cases),
            "patients": len({row["patient_id"] for row in rows}),
            "control_rule": "up to five same-shape nonintersecting integer mask translations, foreground fraction within 0.10; original script and seed",
            "maximum_candidate_translations_per_slice": MAX_TRANSLATIONS,
            "control_counts_by_slice": dict(
                sorted(Counter(len(case[3]) for case in cases).items())
            ),
            "zero_fill": "0 in normalized intensity space",
            "foreground_mean_fill": "mean of strictly positive pixels of the entire original normalized slice; same value for tumor and controls",
            "all_controls": "mean of all available control probability vectors on each slice; then mean across slices of each patient; represents a control ensemble",
            "first_control": "single first accepted matched translation per slice; evaluated using actual fixed perturbed images",
            "retention": "perturbed patient argmax remains the original patient argmax, after mean probabilities across equal-weight slices",
            "cam": "predicted and annotated class logits; last convolutional features; positive heatmap; bilinear resize; mass and area fractions; targets coincide on correct slices",
            "bootstrap": "2,000 resamples of patient pairs; percentile 95% confidence interval; probabilities expressed in percentage points",
            "class_names": CLASS_NAMES,
            "device": str(device),
        },
        "models": {},
    }
    for name, run in (("compact", args.compact_run), ("imagenet", args.transfer_run)):
        model = load_model(name, run, device)
        slices, grid = analyse(model, cases, device, args.batch_size, name)
        add_true_class_cams(model, cases, slices, device, args.batch_size)
        patients = by_patient(slices)
        verification = replay_baseline(patients, run, name)
        if name == "compact":
            verification["compact_original_explanation_replay"] = replay_compact_zero(slices, run)
        model_summary = {
            "checkpoint": str(run / ("full.pt" if name == "compact" else "full_imagenet.pt")),
            "cam_grid": grid,
            "baseline_replay": verification,
            "overall": summarize_group(slices),
            "cam_by_correctness": cam_by_correctness(slices),
            "by_class": {
                class_name: summarize_group([r for r in slices if r["label"] == index])
                for index, class_name in enumerate(CLASS_NAMES)
            },
        }
        write_csv(args.output / f"{name}_slice_predictions.csv", slices)
        write_csv(args.output / f"{name}_patient_predictions.csv", patients)
        summary["models"][name] = model_summary
        # Save each model before starting the next one.
        temporary = args.output / "summary.json.tmp"
        temporary.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        temporary.replace(args.output / "summary.json")
        print(f"{name}: verified and saved", flush=True)
    plot(summary, args.output)


if __name__ == "__main__":
    main()
