"""Held-out explanation of newly fitted four-configuration reference CNNs.

The original study's historical checkpoint bytes are unavailable. This script
uses the local reconstructed protocol only, with its own frozen model hashes.
Every patient contributes equally to the aggregate explanation metrics.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.signal import fftconvolve
import torch
from torch.nn import functional as F


MODELS = ("A1", "A2", "B1", "B2")
CLASS_NAMES = ("Meningioma", "Glioma", "Pituitary tumor")
CAM_TARGETS = ("true", "predicted")
CAM_FIELDS = ("mass", "area", "enrichment", "peak_hit")
OCCLUSIONS = ("nearest_zero", "interior_zero", "interior_local")
CONTROL_LIMIT = 2
BOOTSTRAPS = 5000
SEED = 42


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def average(values):
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def by_patient(rows):
    patients = defaultdict(list)
    for row in rows:
        patients[row["patient_id"]].append(row)
    return patients


def shape_batches(dataset, batch_size):
    """Within each chunk, batch only samples having identical spatial shape."""
    for start in range(0, len(dataset), batch_size):
        shapes = defaultdict(list)
        for index in range(start, min(start + batch_size, len(dataset))):
            sample = dataset[index]
            shapes[sample["image"].shape].append(sample)
        yield from shapes.values()


def grad_cams(model, samples, device):
    """Use logits, not softmax scores, and the original pre-pooling block.

    Both class targets share one forward pass. Gradients of sums across
    independent batch examples are the corresponding per-example gradients.
    GroupNorm is per sample and dropout is disabled in evaluation mode.
    """
    inputs = torch.from_numpy(np.stack([s["image"] for s in samples])[:, None]).to(
        device
    )
    inputs.requires_grad_(True)
    labels = torch.tensor([s["label"] for s in samples], device=device)
    features = []
    hook = model.grad_cam_target.register_forward_hook(
        lambda _, args, output: features.append(output)
    )
    try:
        logits = model(inputs)
    finally:
        hook.remove()
    (activation,) = features
    probabilities = logits.detach().softmax(1)
    predicted = probabilities.argmax(1)
    maps = {}
    for name, targets in (("true", labels), ("predicted", predicted)):
        if name == "predicted" and torch.equal(labels, predicted):
            maps[name] = maps["true"]
            continue
        (gradients,) = torch.autograd.grad(
            logits.gather(1, targets[:, None]).sum(),
            activation,
            retain_graph=name == "true",
        )
        weighted = (activation * gradients.mean((2, 3), keepdim=True)).sum(
            1, keepdim=True
        )
        maps[name] = (
            F.interpolate(
                weighted.relu(),
                size=inputs.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            .detach()
            .cpu()
            .numpy()
        )
    values = probabilities.cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite classifier probabilities")
    return values, maps, tuple(activation.shape[-2:])


def localization(heat, tumor):
    """Positive CAM mass inside annotation; uniform area is its reference.

    ROI maps use the visible crop domain only. A missing or all-zero map is
    undefined and cannot be treated as a map highlighting an outside region.
    Peak hits use the first maximum in row-major order, as explicitly logged.
    """
    mask = np.asarray(tumor, dtype=bool)
    area = float(mask.mean())
    if mask.shape != heat.shape or not mask.any():
        raise ValueError("Aligned nonempty mask required for attribution")
    if not np.isfinite(heat).all() or heat.max() <= 0:
        issue = "nonfinite" if not np.isfinite(heat).all() else "all_zero"
        return {
            "mass": None,
            "area": area,
            "enrichment": None,
            "peak_hit": None,
            "issue": issue,
        }
    scaled = heat.astype(np.float64) / float(heat.max())
    mass = float(scaled[mask].sum() / scaled.sum())
    return {
        "mass": mass,
        "area": area,
        "enrichment": mass / area,
        "peak_hit": int(mask.flat[heat.argmax()]),
        "issue": None,
    }


def candidate_positions(shape, allowed):
    """Correlate the unchanged footprint with allowed pixels to find exact translations."""
    area = int(shape.sum())
    if allowed.sum() < area:
        return np.empty((0, 2), dtype=int)
    overlap = fftconvolve(allowed.astype(np.float64), shape[::-1, ::-1], mode="valid")
    return np.argwhere(overlap >= area - 0.25)


def make_control(shape, position, allowed):
    top, left = map(int, position)
    height, width = shape.shape
    region = np.s_[top : top + height, left : left + width]
    if not np.all(allowed[region][shape]):
        raise ValueError("Inexact control from correlation")
    result = np.zeros_like(allowed)
    result[region] = shape
    return result


def ring_values(image, foreground, mask, radius):
    ring = (distance_transform_edt(~mask) <= radius) & ~mask & foreground
    return image[ring]


def choose_controls(sample):
    """Return peer-style exact translation and stricter intensity-matched controls.

    A conservative image-interior proxy uses eroded nonzero foreground and a
    distance from the expert lesion. It deliberately avoids claiming expert
    anatomical segmentation. Candidate ring intensities, not lesion interior
    intensities, are matched before evaluating model predictions.
    """
    image, tumor, foreground = (sample[key] for key in ("image", "mask", "foreground"))
    ys, xs = np.nonzero(tumor)
    top, left, bottom, right = ys.min(), xs.min(), ys.max() + 1, xs.max() + 1
    shape = tumor[top:bottom, left:right]
    original = np.array([top, left])
    allowed = foreground & ~tumor
    positions = candidate_positions(shape, allowed)
    nearest = []
    if positions.size:
        i = np.argmin(((positions - original) ** 2).sum(1))
        nearest = [make_control(shape, positions[i], allowed)]

    radius = max(1, round(0.015 * min(image.shape)))
    interior = (distance_transform_edt(np.pad(foreground, 1))[1:-1, 1:-1] > radius) & (
        distance_transform_edt(~tumor) > radius
    )
    positions = candidate_positions(shape, interior)
    target = ring_values(image, foreground, tumor, 2 * radius)
    if not positions.size or target.size == 0:
        return nearest, [], radius

    # Sample candidate positions to keep native-image matching affordable.
    padded = np.pad(shape, 2 * radius)
    ring = (distance_transform_edt(~padded) <= 2 * radius) & ~padded
    ry, rx = np.nonzero(ring)
    ry, rx = ry - 2 * radius, rx - 2 * radius
    distances = np.linalg.norm(positions - original, axis=1)
    close = np.argsort(distances, kind="stable")[:64]
    seed = int.from_bytes(
        hashlib.sha256(str(sample["slice_id"]).encode()).digest()[:8], "little"
    )
    rng = np.random.default_rng(seed)
    spread = rng.choice(len(positions), min(64, len(positions)), replace=False)
    selected = np.unique(np.concatenate([close, spread]))
    scores = []
    target_mean, target_std = float(target.mean()), float(target.std())
    for i in selected:
        y, x = positions[i]
        yy, xx = y + ry, x + rx
        inside = (yy >= 0) & (xx >= 0) & (yy < image.shape[0]) & (xx < image.shape[1])
        yy, xx = yy[inside], xx[inside]
        keep = foreground[yy, xx] & ~tumor[yy, xx]
        values = image[yy[keep], xx[keep]]
        if len(values) < max(1, 0.60 * target.size):
            continue
        score = (
            abs(float(values.mean()) - target_mean)
            + abs(float(values.std()) - target_std)
            + 0.25 * distances[i] / min(image.shape)
        )
        scores.append((score, int(i)))
    chosen = []
    centers = []
    separation = max(1, round(0.5 * min(shape.shape)))
    for _, i in sorted(scores):
        position = positions[i]
        if any(np.linalg.norm(position - center) < separation for center in centers):
            continue
        chosen.append(make_control(shape, position, interior))
        centers.append(position)
        if len(chosen) == CONTROL_LIMIT:
            break
    return nearest, chosen, radius


def obscure(sample, region, method, radius):
    """Fill in normalized intensity space, equally for tumor and controls.

    Global foreground mean is zero under native per-slice z-scoring. The local
    alternative is the mean of the surrounding foreground ring, excluding the
    actual tumor when filling a control to avoid mixing true lesion intensity.
    """
    image = sample["image"]
    fill = 0.0
    if method == "local":
        foreground = sample["foreground"] & ~sample["mask"]
        values = ring_values(image, foreground, region, 2 * radius)
        if values.size == 0:
            return None
        fill = float(values.mean(dtype=np.float64))
    return np.where(region, np.float32(fill), image)


@torch.inference_mode()
def predict_perturbations(model, images, device, batch_size):
    arrays = []
    for start in range(0, len(images), batch_size):
        batch = np.stack(images[start : start + batch_size])[:, None]
        arrays.append(
            model(torch.from_numpy(batch).to(device)).softmax(1).cpu().numpy()
        )
    values = np.concatenate(arrays)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite occlusion probabilities")
    return values


def attach_probs(row, name, probs):
    for label, value in enumerate(probs):
        row[f"{name}_p{label}"] = float(value)
    row[f"{name}_prediction"] = int(probs.argmax())


def probs_for(row, name):
    return np.array([row[f"{name}_p{i}"] for i in range(3)])


def occlusion_batch(model, samples, rows, device, batch_size):
    altered, groups, examples = [], [], []
    for sample, row in zip(samples, rows, strict=True):
        nearest, interior, radius = choose_controls(sample)
        row.update(
            nearest_controls=len(nearest),
            interior_controls=len(interior),
            interior_radius=radius,
        )
        for protocol, controls, fill in (
            ("nearest_zero", nearest, "zero"),
            ("interior_zero", interior, "zero"),
            ("interior_local", interior, "local"),
        ):
            row[f"{protocol}_eligible"] = False
            if not controls:
                continue
            # Every eligible slice has the same set of perturbation conditions.
            tumor = obscure(sample, sample["mask"], fill, radius)
            control_images = [
                obscure(sample, control, fill, radius) for control in controls
            ]
            if tumor is None or any(image is None for image in control_images):
                continue
            images = [tumor, *control_images]
            groups.append((row, protocol, len(altered), len(images)))
            altered.extend(images)
            row[f"{protocol}_eligible"] = True
        examples.append((nearest, interior, radius))
    if altered:
        probabilities = predict_perturbations(model, altered, device, batch_size)
        for row, protocol, start, count in groups:
            group = probabilities[start : start + count]
            attach_probs(row, f"{protocol}_tumor", group[0])
            attach_probs(row, f"{protocol}_control", group[1:].mean(0))
    return examples


def cam_summary(rows, target):
    valid = [row for row in rows if row[f"{target}_mass"] is not None]
    patients = by_patient(rows)
    valid_patients = by_patient(valid)
    field_means = {}
    for field in CAM_FIELDS:
        key = f"{target}_{field}"
        field_means[f"mean_{field}"] = average(
            [average([r[key] for r in group]) for group in valid_patients.values()]
        )
    return {
        "slices": len(rows),
        "patients": len(patients),
        "valid_slices": len(valid),
        "valid_patients": len(valid_patients),
        "invalid_reasons": dict(
            Counter(
                row[f"{target}_issue"]
                for row in rows
                if row[f"{target}_issue"] is not None
            )
        ),
        **field_means,
    }


def patient_probabilities(rows, condition):
    result = []
    for patient, group in sorted(by_patient(rows).items()):
        labels = {r["label"] for r in group}
        (label,) = labels
        p = np.mean([probs_for(r, condition) for r in group], axis=0)
        result.append((patient, label, p))
    return result


def paired_interval(values, labels):
    """Stratified patient bootstrap, paired across perturbation conditions."""
    if len(values) < 2:
        return None
    vals, labels = np.asarray(values), np.asarray(labels)
    rng = np.random.default_rng(SEED)
    groups = [vals[labels == label] for label in np.unique(labels)]
    draws = [
        rng.choice(group, size=(BOOTSTRAPS, len(group)), replace=True)
        for group in groups
    ]
    return np.quantile(np.concatenate(draws, axis=1).mean(1), [0.025, 0.975]).tolist()


def paired_metrics(eligible, protocol):
    if not eligible:
        return {"slices": 0, "patients": 0}
    orig = patient_probabilities(eligible, "original")
    tumor = patient_probabilities(eligible, f"{protocol}_tumor")
    control = patient_probabilities(eligible, f"{protocol}_control")
    labels = np.array([entry[1] for entry in orig])
    p0, pt, pc = (
        np.stack([entry[2] for entry in group]) for group in (orig, tumor, control)
    )
    pred0, predt, predc = (p.argmax(1) for p in (p0, pt, pc))
    correct = pred0 == labels
    idx = np.arange(len(labels)), labels
    tumor_drop, control_drop = p0[idx] - pt[idx], p0[idx] - pc[idx]
    difference = tumor_drop - control_drop
    by_class = {}
    for label, name in enumerate(CLASS_NAMES):
        group = labels == label
        by_class[name] = {
            "patients": int(group.sum()),
            "mean_paired_drop": average(difference[group]),
        }
    return {
        "slices": len(eligible),
        "patients": len(orig),
        "original_correct": int(correct.sum()),
        "tumor_correct": int((predt == labels).sum()),
        "control_correct": int((predc == labels).sum()),
        "tumor_prediction_retained": int((predt == pred0).sum()),
        "control_prediction_retained": int((predc == pred0).sum()),
        "originally_correct_still_correct_tumor": int(
            ((predt == labels) & correct).sum()
        ),
        "originally_correct_still_correct_control": int(
            ((predc == labels) & correct).sum()
        ),
        "mean_tumor_drop": float(tumor_drop.mean()),
        "mean_control_drop": float(control_drop.mean()),
        "mean_paired_drop": float(difference.mean()),
        "paired_ci95": paired_interval(difference, labels),
        "by_class": by_class,
    }


def summarize(rows, whole):
    cam = {
        target: {
            "all": cam_summary(rows, target),
            "correct": cam_summary([r for r in rows if r["correct"]], target),
            "incorrect": cam_summary([r for r in rows if not r["correct"]], target),
            "by_class": {
                name: cam_summary([r for r in rows if r["label"] == label], target)
                for label, name in enumerate(CLASS_NAMES)
            },
        }
        for target in CAM_TARGETS
    }
    original = patient_probabilities(rows, "original")
    result = {
        "slices": len(rows),
        "patients": len(original),
        "original_correct_patients": sum(
            int(p.argmax() == label) for _, label, p in original
        ),
        "cam": cam,
    }
    if whole:
        result["occlusion"] = {}
        for protocol in OCCLUSIONS:
            eligible = [r for r in rows if r[f"{protocol}_eligible"]]
            result["occlusion"][protocol] = paired_metrics(eligible, protocol)
    return result


def patient_rows(rows, whole):
    result = []
    for patient, group in sorted(by_patient(rows).items()):
        item = {"patient_id": patient, "label": group[0]["label"], "slices": len(group)}
        attach_probs(
            item, "original", np.mean([probs_for(r, "original") for r in group], axis=0)
        )
        for target in CAM_TARGETS:
            for field in CAM_FIELDS:
                item[f"{target}_{field}"] = average(
                    [r[f"{target}_{field}"] for r in group]
                )
        if whole:
            for protocol in OCCLUSIONS:
                paired = [r for r in group if r[f"{protocol}_eligible"]]
                item[f"{protocol}_slices"] = len(paired)
                if paired:
                    for condition in (
                        "original",
                        f"{protocol}_tumor",
                        f"{protocol}_control",
                    ):
                        name = (
                            f"{protocol}_original"
                            if condition == "original"
                            else condition
                        )
                        attach_probs(
                            item,
                            name,
                            np.mean([probs_for(r, condition) for r in paired], axis=0),
                        )
        result.append(item)
    return result


def examples_plot(path, examples, model_id):
    if not examples:
        return
    ordered = sorted(examples.items())
    fig, axes = plt.subplots(
        len(ordered),
        5,
        figsize=(12, 2.55 * len(ordered)),
        squeeze=False,
        layout="constrained",
    )
    for axis, ((label, correct), (_, sample, row, heatmaps, controls)) in zip(
        axes, ordered, strict=True
    ):
        image, mask = sample["image"], sample["mask"]
        axis[0].imshow(image, cmap="gray")
        axis[0].contour(mask, levels=[0.5], colors=["#51d8cf"], linewidths=0.8)
        axis[0].set_title(
            f"Slice {sample['slice_id']} · {CLASS_NAMES[label]}\nPred. {CLASS_NAMES[row['original_prediction']]}"
        )
        for index, target in enumerate(CAM_TARGETS, 1):
            axis[index].imshow(image, cmap="gray")
            heat = heatmaps[target]
            if np.isfinite(heat).all() and heat.max() > 0:
                axis[index].imshow(
                    heat / heat.max(), cmap="magma", alpha=0.55, vmin=0, vmax=1
                )
            axis[index].contour(mask, levels=[0.5], colors=["#51d8cf"], linewidths=0.9)
            value = row[f"{target}_mass"]
            title = "undefined" if value is None else f"{value:.1%} mass in tumor"
            axis[index].set_title(f"{target.capitalize()} class CAM\n{title}")
        if controls:
            nearest, interior, radius = controls
            tumor_image = obscure(sample, mask, "local", radius)
            control_image = (
                obscure(sample, interior[0], "local", radius) if interior else None
            )
            for plot, shown, title in (
                (axis[3], tumor_image, "Tumor · local mean"),
                (axis[4], control_image, "Interior control · local mean"),
            ):
                if shown is not None:
                    plot.imshow(shown, cmap="gray", vmin=image.min(), vmax=image.max())
                else:
                    plot.text(
                        0.5,
                        0.5,
                        "No eligible control",
                        transform=plot.transAxes,
                        ha="center",
                    )
                plot.set_title(title)
        else:
            axis[3].imshow(mask, cmap="gray")
            axis[3].set_title("Visible ROI annotation")
            axis[4].text(
                0.5, 0.5, "ROI-only input", transform=axis[4].transAxes, ha="center"
            )
        for plot in axis:
            plot.axis("off")
    fig.suptitle(
        f"{model_id} · hash-selected examples by true class and slice correctness"
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def analyze_model(model, dataset, device, batch_size, model_id, output):
    rows, examples, grid_sizes = [], {}, Counter()
    started = perf_counter()
    whole = model_id.startswith("A")
    for samples in shape_batches(dataset, batch_size):
        probabilities, maps, grid = grad_cams(model, samples, device)
        group = []
        for index, (sample, p) in enumerate(zip(samples, probabilities, strict=True)):
            row = {
                "slice_id": sample["slice_id"],
                "patient_id": sample["patient_id"],
                "label": sample["label"],
                "correct": bool(p.argmax() == sample["label"]),
                "height": sample["image"].shape[0],
                "width": sample["image"].shape[1],
                "cam_height": grid[0],
                "cam_width": grid[1],
            }
            attach_probs(row, "original", p)
            for target in CAM_TARGETS:
                row.update(
                    {
                        f"{target}_{key}": value
                        for key, value in localization(
                            maps[target][index], sample["mask"]
                        ).items()
                    }
                )
            group.append(row)
        controls = (
            occlusion_batch(model, samples, group, device, batch_size)
            if whole
            else [None] * len(group)
        )
        for index, (sample, row, example_control) in enumerate(
            zip(samples, group, controls, strict=True)
        ):
            key = row["label"], row["correct"]
            rank = hashlib.sha256(
                f"peer-examples-v1:{sample['slice_id']}".encode()
            ).hexdigest()
            if key not in examples or rank < examples[key][0]:
                examples[key] = (
                    rank,
                    sample,
                    row,
                    {target: maps[target][index].copy() for target in CAM_TARGETS},
                    example_control,
                )
        rows.extend(group)
        grid_sizes[f"{grid[0]}x{grid[1]}"] += len(group)
        if (
            len(rows) == len(group)
            or len(rows) % 64 < len(group)
            or len(rows) == len(dataset)
        ):
            print(
                f"{model_id}: {len(rows)}/{len(dataset)} slices · {perf_counter() - started:.1f}s",
                flush=True,
            )
    rows.sort(key=lambda row: int(row["slice_id"]))
    if len(rows) != len(dataset) or len({r["slice_id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or duplicate attribution coverage")
    write_csv(output / f"slices-{model_id}.csv", rows)
    write_csv(output / f"patients-{model_id}.csv", patient_rows(rows, whole))
    examples_plot(output / f"examples-{model_id}.png", examples, model_id)
    summary = summarize(rows, whole)
    summary["cam_grid_sizes"] = dict(grid_sizes)
    summary["seconds"] = perf_counter() - started
    return summary


def summary_plots(output, summary):
    models = summary["models"]
    ids = list(models)
    if not ids:
        return
    fig, ax = plt.subplots(figsize=(8.1, 4.1), layout="constrained")
    x = np.arange(len(ids))
    for index, (target, color) in enumerate(
        (("true", "#173a53"), ("predicted", "#068888"))
    ):
        vals = [models[name]["cam"][target]["all"]["mean_mass"] for name in ids]
        ax.bar(
            x + (index - 0.5) * 0.24,
            [100 * v if v is not None else np.nan for v in vals],
            0.22,
            color=color,
            label=f"{target.capitalize()}-class mass",
        )
    area = [models[name]["cam"]["true"]["all"]["mean_area"] for name in ids]
    ax.scatter(
        x,
        [100 * v if v is not None else np.nan for v in area],
        marker="D",
        s=32,
        color="#aa5e37",
        label="Uniform-map tumor area",
        zorder=3,
    )
    ax.set(
        xticks=x,
        xticklabels=ids,
        ylabel="Patient-weighted mean (%)",
        title="Grad-CAM within the visible annotation",
    )
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "gradcam-summary.png", dpi=250)
    plt.close(fig)

    entries = [
        (name, protocol, result)
        for name, model in models.items()
        for protocol, result in model.get("occlusion", {}).items()
        if result["patients"]
    ]
    if not entries:
        return
    fig, (ax, retention) = plt.subplots(
        1,
        2,
        figsize=(11, 4.4),
        layout="constrained",
        gridspec_kw={"width_ratios": (1.3, 1)},
    )
    names = {
        "nearest_zero": "Nearest / zero",
        "interior_zero": "Interior / zero",
        "interior_local": "Interior / local",
    }
    for i, (name, protocol, result) in enumerate(entries):
        value = 100 * result["mean_paired_drop"]
        ax.scatter(value, i, color="#087f83", zorder=3)
        if result["paired_ci95"] is not None:
            lo, hi = (100 * v for v in result["paired_ci95"])
            ax.hlines(i, lo, hi, color="#087f83", lw=2)
        n = result["patients"]
        share = 100 * result["tumor_prediction_retained"] / n
        retention.barh(i, share, height=0.6, color="#173a53")
        retention.text(
            max(share - 1, 1),
            i,
            f"{result['tumor_prediction_retained']}/{n}",
            ha="right" if share >= 20 else "left",
            va="center",
            color="white" if share >= 20 else "#173a53",
            fontsize=9,
        )
    ax.axvline(0, color="gray", ls="--", lw=1)
    ax.set(
        yticks=range(len(entries)),
        yticklabels=[f"{m} · {names[p]}" for m, p, _ in entries],
        xlabel="Additional tumor score drop (percentage points)",
        title="Tumor vs matched control",
    )
    ax.invert_yaxis()
    retention.set(
        yticks=range(len(entries)),
        yticklabels=[],
        xlim=(0, 100),
        xlabel="Original patient label retained (%)",
        title="After tumor occlusion",
    )
    retention.invert_yaxis()
    fig.savefig(output / "occlusion-summary.png", dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/peer_protocol_cache"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("runs/peer_protocol/splits/local_manifest.csv"),
    )
    parser.add_argument("--run", type=Path, default=Path("runs/peer_protocol"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Positive batch size and thread count required")
    from peer_protocol_data import PeerDataset, read_manifest
    from peer_protocol_train import get_reference_model

    output = args.output or args.run / "explanations"
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    run = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    protocol = run["protocol"]
    manifest_sha = digest(args.manifest)
    if protocol["manifest_sha256"] != manifest_sha:
        raise ValueError(
            "The evaluated manifest differs from the frozen training manifest"
        )
    size = protocol["image_size"]
    if size is not None and (not isinstance(size, int) or size < 9):
        raise ValueError("The saved input resolution is invalid")
    rows = [r for r in read_manifest(args.manifest) if r["split"] == "test"]
    if len(rows) != 619 or len({r["patient_id"] for r in rows}) != 47:
        raise ValueError(
            "Expected the reconstructed independent cohort: 619 slices from 47 patients"
        )
    device_name = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    device = torch.device(device_name)
    torch.set_num_threads(args.threads)
    selected, missing = {}, []
    for model_id in dict.fromkeys(args.models):
        checkpoint = args.run / "final" / f"{model_id}.pt"
        recorded = run.get("final", {}).get(model_id)
        if not checkpoint.is_file() or recorded is None:
            missing.append(model_id)
            continue
        if digest(checkpoint) != recorded["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {model_id}")
        selected[model_id] = (checkpoint, recorded["checkpoint_sha256"])
    if not selected:
        raise FileNotFoundError(
            "No locally frozen checkpoints found for requested models"
        )
    output.mkdir(parents=True)
    summary = {
        "scope": "held-out reconstructed reference-protocol experiment",
        "manifest_sha256": manifest_sha,
        "image_size": size,
        "device": str(device),
        "test_slices": len(rows),
        "test_patients": 47,
        "checkpoint_sha256": {m: details[1] for m, details in selected.items()},
        "requested_models": list(dict.fromkeys(args.models)),
        "unavailable_models": missing,
        "models": {},
        "protocol_notes": {
            "historical_weights": "New local fits; exact historical peer checkpoints unavailable.",
            "cam": "True and predicted logits; post-ReLU final block; positive mass, area, enrichment, first peak; visible domain only; patient-weighted means over valid maps.",
            "nearest_zero": "Exact nearest integer shift of tumor footprint, inside nonzero foreground and disjoint from tumor; normalized zero equals native foreground mean.",
            "interior": "Erode nonzero foreground by 1.5% of minimum image dimension and exclude same-radius lesion halo. Select up to two same-shape controls by surrounding ring mean/SD and spatial displacement. This is a geometry/intensity proxy without expert anatomical segmentation.",
            "local_mean": "Mean intensity in surrounding foreground ring of twice the erosion radius, excluding the tumor; independently calculated for tumor and control masks.",
            "control_aggregation": "Average control probability vectors per slice. For each protocol, original and changed predictions use identical eligible slices and equal patient weights.",
            "retention": "Patient-level argmax of mean slice probabilities; all-original-label retention and originally-correct retention both reported; patients with no eligible paired slice excluded.",
            "limitations": "Perturbed images are synthetic; masks preserve their shape; nonzero foreground may include extracranial tissue; geometry proxy differs across acquisition planes; classwise exclusions may bias paired cohort. Test is used only after checkpoint hashes are frozen. ROI models receive Grad-CAM only because outside-tumor matched translations in a tight crop are a distinct question.",
        },
    }
    for model_id, (checkpoint, _) in selected.items():
        model = get_reference_model(model_id)
        model.load_state_dict(
            torch.load(checkpoint, weights_only=True, map_location="cpu")
        )
        model.requires_grad_(False).to(device).eval()
        cache = args.cache.parent if args.cache.name == "test" else args.cache
        dataset = PeerDataset(
            cache,
            rows,
            view="whole" if model_id.startswith("A") else "roi",
            size=size,
            training=False,
        )
        summary["models"][model_id] = analyze_model(
            model, dataset, device, args.batch_size, model_id, output
        )
        save_json(output / "summary.json", summary)
        del model, dataset
    summary_plots(output, summary)


if __name__ == "__main__":
    main()
