"""Frozen-model attribution and controlled perturbation primitives."""

import numpy as np
from scipy.signal import fftconvolve
import torch
from torch.nn.functional import interpolate

from src.data.roi import tight_tumor_box

from .metrics import N_CLASSES, _f1_scores

CONDITIONS = ("original", "tumor_occluded", "matched_control")


def grad_cam(model, image, true_class, *, explain_prediction=False):
    """Return original probabilities and native Grad-CAM maps for one slice."""
    if model.training:
        raise ValueError("Grad-CAM requires evaluation mode.")
    features = []

    def capture(_layer, _inputs, output):
        features.append(output)

    with torch.enable_grad(), model.grad_cam_target.register_forward_hook(capture):
        logits = model(image.detach().requires_grad_(True))
        if logits.shape != (1, N_CLASSES) or not torch.isfinite(logits).all():
            raise ValueError("Expected finite single-slice logits in the accepted class order.")
        probabilities = logits.detach().softmax(dim=1)[0].cpu().numpy()
        prediction = int(probabilities.argmax())
        classes = [true_class]
        if explain_prediction and prediction != true_class:
            classes.append(prediction)
        if len(features) != 1:
            raise RuntimeError("The designated block must be called exactly once.")
        activation = features[0]
        maps = {}
        for index, label in enumerate(classes):
            gradient, = torch.autograd.grad(
                logits[0, label], activation, retain_graph=index + 1 < len(classes),
            )
            if not torch.isfinite(gradient).all():
                maps[label] = np.full(image.shape[-2:], np.nan, dtype=np.float32)
                continue
            weighted = (gradient.mean(dim=(2, 3), keepdim=True) * activation).sum(dim=1, keepdim=True)
            resized = interpolate(weighted.relu(), size=image.shape[-2:],
                                  mode="bilinear", align_corners=False)
            maps[label] = resized.detach()[0, 0].cpu().numpy()
    return probabilities, maps


def matched_control(tumor, foreground):
    """Find the nearest exact integer translation contained in non-tumor foreground."""
    if tumor.ndim != 2 or tumor.shape != foreground.shape or not tumor.any():
        raise ValueError("Expected an aligned native foreground and nonempty tumor mask.")
    box = tight_tumor_box(tumor)
    shape = tumor[box.slices]
    allowed = foreground & ~tumor
    target_area = int(shape.sum())
    if int(allowed.sum()) < target_area:
        return None
    # Correlation counts the number of translated tumor pixels on allowed foreground.
    # Round off FFT noise using a sub-pixel-count tolerance and verify the integer match.
    overlap = fftconvolve(allowed.astype(np.float64), shape[::-1, ::-1], mode="valid")
    positions = np.argwhere(overlap >= target_area - 0.25)
    if not positions.size:
        return None
    squared_distances = ((positions - (box.top, box.left)) ** 2).sum(axis=1)
    for position in positions[np.argsort(squared_distances, kind="stable")]:
        row, col = map(int, position)
        h, w = shape.shape
        region = np.s_[row:row + h, col:col + w]
        if np.all(allowed[region][shape]):
            control = np.zeros_like(allowed)
            control[region] = shape
            return control
    return None


def zero_occlusion(image, tumor, control):
    """Apply the proposed zero-normalized-value operator to matched native masks."""
    shape = (1, *tumor.shape)
    if image.shape != shape or tumor.shape != control.shape or not tumor.any():
        raise ValueError("Expected one native MRI and two aligned masks.")
    if tumor.sum() != control.sum() or (tumor & control).any():
        raise ValueError("Perturbations must be disjoint and remove equal pixel counts.")
    inputs = np.repeat(image[np.newaxis], len(CONDITIONS), axis=0)
    inputs[1, 0, tumor] = 0
    inputs[2, 0, control] = 0
    return inputs


def paired_condition_intervals(probabilities, bootstrap):
    """Patient-stratified percentile intervals with shared draws across conditions.

    Each condition maps the same IDs to (true class, predicted class, true-class probability).
    """
    if set(probabilities) != set(CONDITIONS):
        raise ValueError("Expected all three occlusion conditions.")
    ids = sorted(probabilities["original"])
    if any(set(condition) != set(ids) for condition in probabilities.values()):
        raise ValueError("The paired condition cohorts differ.")
    truth = np.array([probabilities["original"][pid][0] for pid in ids], dtype=int)
    strata = [np.flatnonzero(truth == label) for label in range(N_CLASSES)]
    if not all(indices.size for indices in strata):
        return {"issue": "missing_eligible_class"}
    labels, scores = [], []
    for condition in CONDITIONS:
        rows = [probabilities[condition][pid] for pid in ids]
        if any(row[0] != y for row, y in zip(rows, truth, strict=True)):
            raise ValueError("A patient's label differs across conditions.")
        labels.append([row[1] for row in rows])
        scores.append([row[2] for row in rows])
    labels, scores = np.asarray(labels), np.asarray(scores)
    codes = N_CLASSES * truth + labels

    def metrics(indices):
        sampled = codes[:, indices]
        confusion = np.eye(N_CLASSES**2, dtype=int)[sampled].sum(axis=2)
        f1 = _f1_scores(confusion.reshape(*sampled.shape[:2], N_CLASSES, N_CLASSES)).mean(axis=-1)
        return np.stack(((labels[:, indices] == truth[indices]).mean(axis=-1),
                         f1, scores[:, indices].mean(axis=-1)), axis=-1)

    observed = metrics(np.arange(len(ids))[None, :])[:, 0]
    rng = np.random.Generator(np.random.PCG64(bootstrap.seed))
    batches = []
    for offset in range(0, bootstrap.resamples, 256):
        count = min(256, bootstrap.resamples - offset)
        draws = np.concatenate([
            rng.choice(indices, size=(count, indices.size), replace=True) for indices in strata
        ], axis=1)
        batches.append(metrics(draws))
    sampled = np.concatenate(batches, axis=1)
    tail = (1 - bootstrap.confidence_level) * 50
    result = {}
    for first, second in [(1, 0), (2, 0), (1, 2)]:
        lower, upper = np.percentile(sampled[first] - sampled[second], (tail, 100 - tail), axis=0)
        result[f"{CONDITIONS[first]} - {CONDITIONS[second]}"] = {
            metric: {"observed": float(value), "lower": float(lo), "upper": float(hi)}
            for metric, value, lo, hi in zip(
                ("accuracy", "macro_f1", "mean_true_class_probability"),
                observed[first] - observed[second], lower, upper, strict=True,
            )
        }
    return result
