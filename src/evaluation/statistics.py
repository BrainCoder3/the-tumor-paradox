"""Paired, class-stratified patient bootstrap for Macro F1 and model contrasts."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.data.splits import SliceRecord

from .aggregation import PatientPrediction, _check_coverage, _check_probabilities, _expected_slices
from .config import MODELS, BootstrapConfig, EvaluationConfig
from .metrics import CLASS_ORDER, N_CLASSES, _f1_scores, classification_metrics, is_class_index


@dataclass(frozen=True)
class BootstrapInterval:
    observed: float
    lower: float
    upper: float


@dataclass(frozen=True)
class PairedEvaluation:
    patient_ids: tuple[str, ...]
    bootstrap: BootstrapConfig
    evaluation_sha256: str
    models: dict[str, BootstrapInterval]
    comparisons: dict[str, BootstrapInterval]


def _aligned_patients(
    predictions: Iterable[PatientPrediction], expected: dict[str, list[SliceRecord]],
    patient_ids: tuple[str, ...], model: str, config: EvaluationConfig,
) -> NDArray[np.int64]:
    observed = {}
    for row in predictions:
        if not isinstance(row, PatientPrediction) or not isinstance(row.patient_id, str):
            raise ValueError("Expected a PatientPrediction with a string patient identifier.")
        if row.patient_id in observed:
            raise ValueError(f"Duplicate patient {row.patient_id!r} for model {model}.")
        observed[row.patient_id] = row
    _check_coverage(set(observed), set(expected), f"{model} patient")

    aligned = []
    for patient_id in patient_ids:
        row, samples = observed[patient_id], expected[patient_id]
        reference = samples[0]
        if (not is_class_index(row.true_class) or row.true_class != CLASS_ORDER.index(reference.tumor_class)
                or (row.model, row.split, row.fold) != (model, reference.split, reference.fold)):
            raise ValueError(f"Patient class, model or partition mismatch for {model}, {patient_id!r}.")
        expected_ids = {sample.sample_id for sample in samples}
        if len(row.sample_ids) != len(expected_ids) or set(row.sample_ids) != expected_ids:
            raise ValueError(f"Patient slice coverage mismatch for {model}, {patient_id!r}.")
        _check_probabilities(row.probabilities, row.predicted_class, patient_id, config)
        aligned.append(row.predicted_class)
    return np.asarray(aligned, dtype=np.int64)


def compare_models(
    predictions: Mapping[str, Iterable[PatientPrediction]], expected: Iterable[SliceRecord], *,
    config: EvaluationConfig,
) -> PairedEvaluation:
    """Compare manifest-aligned models using a shared stream of patient resamples."""
    required_models = {model for comparison in config.comparisons for model in comparison.add + comparison.subtract}
    if set(predictions) != required_models:
        raise ValueError(f"Paired evaluation requires predictions for models {sorted(required_models)}.")

    samples = _expected_slices(expected)
    if len({row.split for row in samples.values()}) != 1:
        raise ValueError("Paired evaluation requires a single cohort.")
    patients = {}
    for row in samples.values():
        patients.setdefault(row.patient_id, []).append(row)
    patient_ids = tuple(sorted(patients))
    truth = np.array([CLASS_ORDER.index(patients[pid][0].tumor_class) for pid in patient_ids])
    strata = [np.flatnonzero(truth == index) for index in range(N_CLASSES)]
    if any(indices.size == 0 for indices in strata):
        raise ValueError("The paired bootstrap cohort must include patients from every class.")
    aligned = {
        model: _aligned_patients(predictions[model], patients, patient_ids, model, config)
        for model in MODELS if model in required_models
    }

    observed = {model: classification_metrics(truth, labels).macro_f1 for model, labels in aligned.items()}
    bootstrap = config.bootstrap
    rng = np.random.Generator(np.random.PCG64(bootstrap.seed))
    distributions = {model: np.empty(bootstrap.resamples) for model in aligned}
    confusion_cells = N_CLASSES**2
    encoded = {model: N_CLASSES * truth + labels for model, labels in aligned.items()}
    for start in range(0, bootstrap.resamples, 256):
        size = min(256, bootstrap.resamples - start)
        # Every model receives the same indices, including every repeated draw.
        draws = np.concatenate(
            [rng.choice(indices, size=(size, indices.size), replace=True) for indices in strata], axis=1,
        )
        offsets = np.arange(size)[:, None] * confusion_cells
        for model, codes in encoded.items():
            counts = np.bincount((codes[draws] + offsets).ravel(), minlength=size * confusion_cells)
            counts = counts.reshape(size, N_CLASSES, N_CLASSES)
            distributions[model][start:start + size] = _f1_scores(counts).mean(axis=1)

    tail = (1 - bootstrap.confidence_level) * 50

    def interval(value: float, scores: NDArray[np.float64]) -> BootstrapInterval:
        lower, upper = np.percentile(scores, (tail, 100 - tail), method="linear")
        return BootstrapInterval(value, float(lower), float(upper))

    model_intervals = {model: interval(observed[model], scores) for model, scores in distributions.items()}
    contrasts = {}
    for comparison in config.comparisons:
        value = sum(observed[model] for model in comparison.add) - sum(observed[model] for model in comparison.subtract)
        distribution = (sum(distributions[model] for model in comparison.add)
                        - sum(distributions[model] for model in comparison.subtract))
        contrasts[comparison.name] = interval(value, distribution)

    return PairedEvaluation(patient_ids, bootstrap, config.sha256, model_intervals, contrasts)
