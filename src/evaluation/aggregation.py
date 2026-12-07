"""Prediction contracts and manifest-aligned slice-to-patient aggregation."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.data.splits import SliceRecord

from .config import MODELS, EvaluationConfig
from .metrics import CLASS_ORDER, N_CLASSES, is_class_index


@dataclass(frozen=True)
class SlicePrediction:
    sample_id: str
    patient_id: str
    true_class: int
    predicted_class: int
    probabilities: ArrayLike
    model: str
    split: Literal["development", "test"]
    fold: str | None


@dataclass(frozen=True)
class PatientPrediction:
    patient_id: str
    true_class: int
    predicted_class: int
    probabilities: tuple[float, ...]
    model: str
    split: str
    fold: str | None
    sample_ids: tuple[str, ...]


def _expected_slices(records: Iterable[SliceRecord]) -> dict[str, SliceRecord]:
    samples = {}
    patient_assignments = {}
    for row in records:
        if not isinstance(row, SliceRecord):
            raise ValueError("Expected a SliceRecord from the accepted partitions.")
        if (any(not isinstance(value, str) or not value.strip() for value in (row.sample_id, row.patient_id))
                or row.sample_id in samples):
            raise ValueError(f"Empty identifier or duplicate expected sample {row.sample_id!r}.")
        if row.tumor_class not in CLASS_ORDER:
            raise ValueError(f"Invalid manifest class for sample {row.sample_id!r}.")
        if not ((row.split == "development" and isinstance(row.fold, str) and row.fold.strip())
                or (row.split == "test" and row.fold is None)):
            raise ValueError(f"Invalid manifest partition for sample {row.sample_id!r}.")
        assignment = (row.tumor_class, row.split, row.fold)
        if assignment != patient_assignments.setdefault(row.patient_id, assignment):
            raise ValueError(f"Inconsistent manifest class or partition for patient {row.patient_id!r}.")
        samples[row.sample_id] = row
    if not samples:
        raise ValueError("Expected at least one manifest slice.")
    return samples


def _check_coverage(observed: set[str], expected: set[str], unit: str) -> None:
    if observed != expected:
        missing, unexpected = sorted(expected - observed), sorted(observed - expected)
        raise ValueError(f"{unit} coverage mismatch: {len(missing)} missing {missing[:5]}, "
                         f"{len(unexpected)} unexpected {unexpected[:5]}.")


def _check_probabilities(
    probabilities: ArrayLike, predicted_class: int, identifier: str, config: EvaluationConfig,
) -> NDArray[np.float64]:
    values = np.asarray(probabilities)
    if values.shape != (N_CLASSES,) or values.dtype.kind not in "iuf":
        raise ValueError(f"{identifier!r} requires {N_CLASSES} real class probabilities.")
    values = values.astype(np.float64)
    if (not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)
            or abs(values.sum() - 1) > config.probability_sum_absolute_tolerance):
        raise ValueError(f"Invalid normalized probabilities for {identifier!r}.")
    if not is_class_index(predicted_class) or predicted_class != values.argmax():
        raise ValueError(f"Predicted class for {identifier!r} disagrees with the probability argmax.")
    return values


def validate_slice_predictions(
    predictions: Iterable[SlicePrediction], expected: Iterable[SliceRecord], *,
    model: str, config: EvaluationConfig,
) -> tuple[SlicePrediction, ...]:
    """Validate exact slice coverage and return predictions in sample-ID order."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}.")
    samples = _expected_slices(expected)
    observed = {}
    for row in predictions:
        if not isinstance(row, SlicePrediction) or not isinstance(row.sample_id, str):
            raise ValueError("Expected a SlicePrediction with a string sample identifier.")
        if row.sample_id in observed:
            raise ValueError(f"Duplicate slice prediction for {row.sample_id!r}.")
        observed[row.sample_id] = row
    _check_coverage(set(observed), set(samples), "Slice")

    validated = []
    for sample_id in sorted(samples):
        row, reference = observed[sample_id], samples[sample_id]
        true_class = CLASS_ORDER.index(reference.tumor_class)
        if (not is_class_index(row.true_class) or row.true_class != true_class
                or (row.patient_id, row.split, row.fold, row.model)
                != (reference.patient_id, reference.split, reference.fold, model)):
            raise ValueError(f"Prediction class, patient, partition or model mismatch for {sample_id!r}.")
        probabilities = _check_probabilities(row.probabilities, row.predicted_class, sample_id, config)
        validated.append(SlicePrediction(
            sample_id, row.patient_id, true_class, int(row.predicted_class),
            tuple(map(float, probabilities)), model, row.split, row.fold,
        ))
    return tuple(validated)


def _aggregate_validated(predictions: Iterable[SlicePrediction]) -> tuple[PatientPrediction, ...]:
    groups = {}
    for row in predictions:
        groups.setdefault(row.patient_id, []).append(row)

    patients = []
    for patient_id, rows in sorted(groups.items()):
        reference = rows[0]
        probabilities = np.mean([row.probabilities for row in rows], axis=0)
        patients.append(PatientPrediction(
            patient_id, reference.true_class, int(probabilities.argmax()),
            tuple(map(float, probabilities)), reference.model, reference.split, reference.fold,
            tuple(row.sample_id for row in rows),
        ))
    return tuple(patients)


def aggregate_patients(
    predictions: Iterable[SlicePrediction], expected: Iterable[SliceRecord], *,
    model: str, config: EvaluationConfig,
) -> tuple[PatientPrediction, ...]:
    """Build one probability-mean prediction per patient from validated slices."""
    return _aggregate_validated(validate_slice_predictions(predictions, expected, model=model, config=config))
