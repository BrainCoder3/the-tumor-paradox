"""Load versioned evaluation settings and fingerprint the exact JSON bytes."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


MODELS = ("A1", "A2", "B1", "B2")


@dataclass(frozen=True)
class BootstrapConfig:
    resamples: int
    confidence_level: float
    seed: int


@dataclass(frozen=True)
class Comparison:
    name: str
    add: tuple[str, ...]
    subtract: tuple[str, ...]
    role: str


@dataclass(frozen=True)
class EvaluationConfig:
    bootstrap: BootstrapConfig
    probability_sum_absolute_tolerance: float
    comparisons: tuple[Comparison, ...]
    sha256: str


# Schema v1 supports one policy for each of these fields.
_FIXED_POLICIES = {
    "schema_version": 1,
    "class_mapping_reference": "src.data.loader.CLASS_NAMES",
    "granularities": ["slice", "patient"],
    "primary_metric": "patient_macro_f1",
    "secondary_metrics": ["patient_accuracy", "slice_macro_f1", "slice_accuracy"],
    "per_class_metrics": ["precision", "recall", "f1"],
    "confusion_matrices": ["counts", "row_percentages"],
    "undefined_class_metric": "zero",
    "monitoring_loss": "cross_entropy",
    "patient_aggregation": "arithmetic_mean_probabilities",
    "prediction_tie_break": "first_in_class_order",
    "explainability_metrics": ["TAR", "AE"],
}


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate evaluation configuration key {key!r}.")
        result[key] = value
    return result


def _read_comparisons(values: object) -> tuple[Comparison, ...]:
    if not isinstance(values, list) or not values:
        raise ValueError("comparisons must be a nonempty list.")
    comparisons = {}
    for value in values:
        if not isinstance(value, dict) or value.keys() != {"name", "add", "subtract", "role"}:
            raise ValueError("Each comparison requires name, add, subtract and role.")
        name, add, subtract, role = (value[key] for key in ("name", "add", "subtract", "role"))
        if not isinstance(name, str) or not name.strip() or name in comparisons:
            raise ValueError("Comparison names must be nonempty and unique.")
        if role not in ("principal", "secondary", "descriptive"):
            raise ValueError(f"Invalid comparison role for {name!r}.")
        size = 2 if role == "descriptive" else 1
        if any(not isinstance(terms, list) or len(terms) != size for terms in (add, subtract)):
            raise ValueError(f"Comparison {name!r} requires {size} models on each side.")
        if any(model not in MODELS for model in add + subtract) or len(set(add + subtract)) != 2 * size:
            raise ValueError(f"Comparison {name!r} requires distinct known models.")
        comparisons[name] = Comparison(name, tuple(add), tuple(subtract), role)
    return tuple(comparisons.values())


def load_evaluation_config(path: Path) -> EvaluationConfig:
    """Validate schema v1. Use the checked-in JSON for the approved settings."""
    try:
        payload = path.read_bytes()
        document = json.loads(payload, object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"Cannot read evaluation configuration {path}: {error}") from error

    fields = _FIXED_POLICIES.keys() | {"bootstrap", "comparisons", "probability_sum_absolute_tolerance"}
    if not isinstance(document, dict) or document.keys() != fields:
        raise ValueError("The evaluation configuration does not match the schema v1 fields.")
    for key, expected in _FIXED_POLICIES.items():
        value = document[key]
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"{key} must be {expected!r} in evaluation schema v1.")

    tolerance = document["probability_sum_absolute_tolerance"]
    if type(tolerance) not in (float, int) or not 0 < tolerance <= 1e-3:
        raise ValueError("probability_sum_absolute_tolerance must be in (0, 0.001].")

    bootstrap = document["bootstrap"]
    if not isinstance(bootstrap, dict) or bootstrap.keys() != {"method", "resamples", "confidence_level", "seed"}:
        raise ValueError("bootstrap requires method, resamples, confidence_level and seed.")
    if bootstrap["method"] != "paired_class_stratified_patient_percentile":
        raise ValueError("Unsupported bootstrap method.")
    resamples, confidence, seed = (bootstrap[key] for key in ("resamples", "confidence_level", "seed"))
    if type(resamples) is not int or resamples < 2:
        raise ValueError("bootstrap.resamples must be an integer of at least two.")
    if type(confidence) not in (float, int) or not 0 < confidence < 1:
        raise ValueError("bootstrap.confidence_level must be between zero and one.")
    if type(seed) is not int or seed < 0:
        raise ValueError("bootstrap.seed must be a nonnegative integer.")

    return EvaluationConfig(
        BootstrapConfig(resamples, float(confidence), seed),
        float(tolerance),
        _read_comparisons(document["comparisons"]),
        hashlib.sha256(payload).hexdigest(),
    )
