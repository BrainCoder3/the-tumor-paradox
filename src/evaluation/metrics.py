"""Classification metrics in the authoritative model-index order."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.data.loader import CLASS_NAMES


CLASS_ORDER = tuple(CLASS_NAMES[label] for label in sorted(CLASS_NAMES))
N_CLASSES = len(CLASS_ORDER)


@dataclass(frozen=True)
class ClassMetrics:
    class_name: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class ClassificationMetrics:
    macro_f1: float
    accuracy: float
    per_class: tuple[ClassMetrics, ...]
    confusion_counts: NDArray[np.int64]
    confusion_row_percentages: NDArray[np.float64]


def is_class_index(value: object) -> bool:
    return (isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
            and 0 <= value < N_CLASSES)


def _labels(values: ArrayLike, field: str) -> NDArray[np.int64]:
    indices = np.asarray(values, dtype=object)
    if indices.ndim != 1 or indices.size == 0 or not all(map(is_class_index, indices)):
        raise ValueError(f"{field} must be a nonempty vector of zero-based class indices.")
    return indices.astype(np.int64)


def _divide(numerator: NDArray, denominator: NDArray) -> NDArray[np.float64]:
    return np.divide(numerator, denominator, out=np.zeros(numerator.shape), where=denominator != 0)


def _f1_scores(counts: NDArray) -> NDArray[np.float64]:
    """Compute fixed-order class F1 for one confusion matrix or a batch."""
    correct = np.diagonal(counts, axis1=-2, axis2=-1)
    return _divide(2 * correct, counts.sum(axis=-1) + counts.sum(axis=-2))


def classification_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> ClassificationMetrics:
    """Return metrics and confusion matrices with true classes on rows."""
    truth = _labels(y_true, "y_true")
    predicted = _labels(y_pred, "y_pred")
    if truth.shape != predicted.shape:
        raise ValueError("y_true and y_pred must describe the same number of examples.")
    counts = np.bincount(N_CLASSES * truth + predicted, minlength=N_CLASSES**2)
    counts = counts.reshape(N_CLASSES, N_CLASSES).astype(np.int64, copy=False)
    correct = counts.diagonal()
    support = counts.sum(axis=1)
    precision = _divide(correct, counts.sum(axis=0))
    recall = _divide(correct, support)
    f1 = _f1_scores(counts)
    per_class = tuple(
        ClassMetrics(name, float(precision[index]), float(recall[index]), float(f1[index]), int(support[index]))
        for index, name in enumerate(CLASS_ORDER)
    )
    percentages = _divide(100.0 * counts, support[:, None])
    return ClassificationMetrics(float(f1.mean()), float(correct.sum() / truth.size),
                                 per_class, counts, percentages)


def mean_cross_entropy(y_true: ArrayLike, logits: ArrayLike) -> float:
    """Mean unweighted multiclass cross-entropy from finite, raw slice logits."""
    truth = _labels(y_true, "y_true")
    scores = np.asarray(logits)
    if scores.shape != (truth.size, N_CLASSES) or scores.dtype.kind not in "iuf":
        raise ValueError(f"logits must be a real matrix of shape ({truth.size}, {N_CLASSES}).")
    scores = scores.astype(np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("logits must be finite.")
    with np.errstate(over="ignore"):
        shifted = scores - scores.max(axis=1, keepdims=True)
        losses = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(truth.size), truth]
        mean_loss = float((losses / truth.size).sum())
    if not np.isfinite(mean_loss):
        raise ValueError("Cross-entropy exceeds the finite float64 range.")
    return mean_loss
