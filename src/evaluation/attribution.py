"""Measure spatial attribution on already aligned heatmaps and masks."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from src.data.splits import SliceRecord

from .aggregation import _check_coverage, _expected_slices
from .config import MODELS


@dataclass(frozen=True)
class AttributionResult:
    tar: float | None = None
    ae: float | None = None
    tumor_area_fraction: float | None = None
    issue: str | None = None


@dataclass(frozen=True)
class SliceAttribution:
    sample_id: str
    patient_id: str
    model: str
    correct: bool
    result: AttributionResult


@dataclass(frozen=True)
class PatientAttribution:
    valid_slices: int
    invalid_slices: int
    mean_tar: float | None
    mean_ae: float | None


@dataclass(frozen=True)
class AttributionSummary:
    model: str
    valid_slices: int
    invalid_slices: int
    invalid_reasons: dict[str, int]
    valid_patients: int
    invalid_patients: int
    mean_tar: float | None
    mean_ae: float | None
    patients: dict[str, PatientAttribution]


def _is_binary(mask: np.ndarray) -> bool:
    return mask.dtype.kind in "biuf" and bool(np.all((mask == 0) | (mask == 1)))


def attribution_metrics(
    heatmap: ArrayLike | None, tumor_mask: ArrayLike, visible_domain: ArrayLike,
) -> AttributionResult:
    """Measure TAR and AE on the visible domain, with explicit invalid results."""
    if heatmap is None:
        return AttributionResult(issue="missing_heatmap")
    try:
        heat, tumor, visible = map(np.asarray, (heatmap, tumor_mask, visible_domain))
    except (TypeError, ValueError):
        return AttributionResult(issue="invalid_arrays")
    if heat.ndim != 2 or heat.shape != tumor.shape or heat.shape != visible.shape:
        return AttributionResult(issue="shape_mismatch")
    if not _is_binary(tumor):
        return AttributionResult(issue="invalid_tumor_mask")
    if not _is_binary(visible):
        return AttributionResult(issue="invalid_visible_domain")

    visible = visible.astype(bool)
    visible_area = np.count_nonzero(visible)
    if visible_area == 0:
        return AttributionResult(issue="empty_visible_domain")
    visible_tumor = tumor[visible].astype(bool)
    tumor_area = np.count_nonzero(visible_tumor)
    if tumor_area == 0:
        return AttributionResult(issue="empty_visible_tumor")
    if heat.dtype.kind not in "iuf":
        return AttributionResult(issue="invalid_heatmap_dtype")
    values = heat[visible]
    if not np.isfinite(values).all():
        return AttributionResult(issue="nonfinite_attribution")
    if np.any(values < 0):
        return AttributionResult(issue="negative_attribution")
    maximum = values.max()
    if maximum == 0:
        return AttributionResult(issue="zero_attribution")

    # Scaling cancels in TAR and keeps the sums finite for large activations.
    scaled = values / maximum
    tar = float(scaled[visible_tumor].sum(dtype=np.float64) / scaled.sum(dtype=np.float64))
    fraction = tumor_area / visible_area
    return AttributionResult(tar, tar / fraction, fraction)


def _summarize(rows: Iterable[SliceAttribution], model: str) -> AttributionSummary:
    groups = {}
    for row in rows:
        groups.setdefault(row.patient_id, []).append(row.result)

    patients = {}
    reasons: Counter[str] = Counter()
    for patient_id, results in sorted(groups.items()):
        valid = [result for result in results if result.issue is None]
        reasons.update(result.issue for result in results if result.issue is not None)
        patients[patient_id] = PatientAttribution(
            len(valid), len(results) - len(valid),
            float(np.mean([result.tar for result in valid])) if valid else None,
            float(np.mean([result.ae for result in valid])) if valid else None,
        )
    valid_patients = [patient for patient in patients.values() if patient.valid_slices]
    return AttributionSummary(
        model,
        sum(patient.valid_slices for patient in valid_patients), sum(reasons.values()), dict(reasons),
        len(valid_patients), len(patients) - len(valid_patients),
        float(np.mean([patient.mean_tar for patient in valid_patients])) if valid_patients else None,
        float(np.mean([patient.mean_ae for patient in valid_patients])) if valid_patients else None,
        patients,
    )


def summarize_attribution(
    observations: Iterable[SliceAttribution], expected: Iterable[SliceRecord], *, model: str,
) -> dict[str, AttributionSummary]:
    """Account for every expected slice of one model, then summarize by patient."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}.")
    samples = _expected_slices(expected)
    observed = {}
    for row in observations:
        if not isinstance(row, SliceAttribution) or not isinstance(row.sample_id, str):
            raise ValueError("Expected a SliceAttribution with a string sample identifier.")
        if row.sample_id in observed:
            raise ValueError(f"Duplicate slice attribution for {row.sample_id!r}.")
        observed[row.sample_id] = row
    _check_coverage(set(observed), set(samples), "Attribution slice")

    rows = []
    for sample_id, row in sorted(observed.items()):
        if (row.patient_id != samples[sample_id].patient_id or row.model != model
                or type(row.correct) is not bool):
            raise ValueError(f"Invalid patient identifier, model or correctness flag for {sample_id!r}.")
        if not isinstance(row.result, AttributionResult):
            raise ValueError(f"Expected an AttributionResult for {sample_id!r}.")
        values = (row.result.tar, row.result.ae, row.result.tumor_area_fraction)
        if row.result.issue is None:
            if any(value is None or not np.isfinite(value) for value in values):
                raise ValueError(f"Missing or nonfinite attribution metric for {sample_id!r}.")
        elif (not isinstance(row.result.issue, str) or not row.result.issue.strip()
                or any(value is not None for value in values)):
            raise ValueError(f"Invalid result for {sample_id!r} requires a reason and undefined metrics.")
        rows.append(row)
    return {
        "all": _summarize(rows, model),
        "correct": _summarize((row for row in rows if row.correct), model),
        "incorrect": _summarize((row for row in rows if not row.correct), model),
    }
