"""Development-only fold evaluation and pooled out-of-fold metrics."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from src.data.splits import Partitions

from .aggregation import PatientPrediction, SlicePrediction, _aggregate_validated, validate_slice_predictions
from .config import EvaluationConfig
from .metrics import CLASS_ORDER, ClassificationMetrics, classification_metrics


@dataclass(frozen=True)
class EvaluationMetrics:
    slice: ClassificationMetrics
    patient: ClassificationMetrics


@dataclass(frozen=True)
class FoldSpread:
    mean: float
    sample_std: float


@dataclass(frozen=True)
class CrossValidationResult:
    model: str
    evaluation_sha256: str
    folds: dict[str, EvaluationMetrics]
    fold_summary: dict[str, FoldSpread]
    pooled: EvaluationMetrics
    slice_predictions: tuple[SlicePrediction, ...]
    patient_predictions: tuple[PatientPrediction, ...]


def _metrics(rows: Iterable[SlicePrediction | PatientPrediction]) -> ClassificationMetrics:
    pairs = [(row.true_class, row.predicted_class) for row in rows]
    truth, predictions = zip(*pairs, strict=True)
    return classification_metrics(truth, predictions)


def _fold_summary(folds: dict[str, EvaluationMetrics]) -> dict[str, FoldSpread]:
    summary = {}
    for level in ("slice", "patient"):
        metrics = [getattr(result, level) for result in folds.values()]
        values = {name: [getattr(result, name) for result in metrics] for name in ("macro_f1", "accuracy")}
        for index, class_name in enumerate(CLASS_ORDER):
            for name in ("precision", "recall", "f1"):
                values[f"{class_name}.{name}"] = [getattr(result.per_class[index], name) for result in metrics]
        for key, scores in values.items():
            summary[f"{level}.{key}"] = FoldSpread(float(np.mean(scores)), float(np.std(scores, ddof=1)))
    return summary


def evaluate_oof(
    predictions: Iterable[SlicePrediction], partitions: Partitions, *,
    model: str, config: EvaluationConfig,
) -> CrossValidationResult:
    """Require exactly one prediction from its assigned validation fold per development slice."""
    if len(partitions.folds) < 2 or len(set(partitions.folds)) != len(partitions.folds):
        raise ValueError("Out-of-fold evaluation requires at least two distinct development folds.")

    expected = partitions.select("development")
    if any(row.split != "development" or row.fold not in partitions.folds for row in expected):
        raise ValueError("Expected only development slices assigned to accepted folds.")
    slices = validate_slice_predictions(predictions, expected, model=model, config=config)
    patients = _aggregate_validated(slices)
    slices_by_fold = {fold: [] for fold in partitions.folds}
    patients_by_fold = {fold: [] for fold in partitions.folds}
    for row in slices:
        slices_by_fold[row.fold].append(row)
    for row in patients:
        patients_by_fold[row.fold].append(row)
    if any(not rows for rows in slices_by_fold.values()):
        raise ValueError("Every accepted development fold must have validation predictions.")
    folds = {
        fold: EvaluationMetrics(_metrics(slices_by_fold[fold]), _metrics(patients_by_fold[fold]))
        for fold in partitions.folds
    }
    return CrossValidationResult(
        model, config.sha256, folds, _fold_summary(folds),
        EvaluationMetrics(_metrics(slices), _metrics(patients)), slices, patients,
    )
