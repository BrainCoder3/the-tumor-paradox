"""Load and validate the versioned preprocessing configuration."""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path


class ConfigurationError(ValueError):
    """The configuration is malformed or requests unsupported behavior."""


@dataclass(frozen=True)
class AugmentationConfig:
    flip_probability: float
    rotation_probability: float
    rotation_degrees: tuple[float, float]
    contrast_probability: float
    contrast_factor: tuple[float, float]
    noise_probability: float
    noise_std: tuple[float, float]


@dataclass(frozen=True)
class PreprocessingConfig:
    global_seed: int
    min_foreground_std: float
    margins: tuple[int, ...]
    augmentation: AugmentationConfig
    sha256: str


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigurationError(f"Duplicate configuration key {key!r}.")
        result[key] = value
    return result


def _fields(value: object, section: str, *keys: str) -> dict:
    if not isinstance(value, dict) or value.keys() != set(keys):
        raise ConfigurationError(f"{section} requires exactly these keys: {', '.join(keys)}.")
    return value


def _fixed(value: object, expected: object, field: str) -> None:
    if type(value) is not type(expected) or value != expected:
        raise ConfigurationError(f"{field} must be {expected!r} in schema version 1.")


def _number(value: object, field: str, low: float, high: float) -> float:
    if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
        raise ConfigurationError(f"{field} must be finite and in [{low}, {high}].")
    return float(value)


def _range(value: object, field: str, low: float, high: float) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ConfigurationError(f"{field} must contain two endpoints.")
    lower, upper = (_number(endpoint, field, low, high) for endpoint in value)
    if lower > upper:
        raise ConfigurationError(f"{field} endpoints must be in ascending order.")
    return lower, upper


def load_config(path: Path, *, payload: bytes | None = None) -> PreprocessingConfig:
    """Validate schema v1 and fingerprint the exact JSON bytes used."""
    try:
        if payload is None:
            payload = path.read_bytes()
        document = json.loads(payload, object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"Cannot read preprocessing configuration {path}: {error}") from error

    doc = _fields(document, "root", "schema_version", "global_seed", "normalization",
                  "roi", "augmentation", "caching", "methodology_status")
    _fixed(doc["schema_version"], 1, "schema_version")
    seed = doc["global_seed"]
    if type(seed) is not int or seed < 0:
        raise ConfigurationError("global_seed must be a nonnegative integer.")

    normal = _fields(doc["normalization"], "normalization", "method", "min_foreground_std", "output_dtype")
    _fixed(normal["method"], "per_slice_nonzero_foreground_zscore", "normalization.method")
    _fixed(normal["output_dtype"], "float32", "normalization.output_dtype")
    tolerance = _number(normal["min_foreground_std"], "normalization.min_foreground_std", 0, sys.float_info.max)
    if tolerance == 0:
        raise ConfigurationError("normalization.min_foreground_std must be positive.")

    roi = _fields(doc["roi"], "roi", "margin_percent", "margin_calculation", "bounds")
    _fixed(roi["margin_calculation"], "ceil_percent_per_side", "roi.margin_calculation")
    _fixed(roi["bounds"], "half_open_clipped_to_native_frame", "roi.bounds")
    margins = roi["margin_percent"]
    if (not isinstance(margins, list) or not margins
            or any(type(margin) is not int or not 1 <= margin <= 100 for margin in margins)
            or sorted(set(margins)) != margins):
        raise ConfigurationError("roi.margin_percent must be increasing, distinct integers in [1, 100].")

    aug = _fields(doc["augmentation"], "augmentation", "order", "horizontal_flip", "rotation",
                  "contrast", "gaussian_noise", "background")
    _fixed(aug["order"], ["horizontal_flip", "rotation", "contrast", "gaussian_noise"], "augmentation.order")
    _fixed(aug["background"], "zero_outside_transformed_foreground", "augmentation.background")
    flip = _fields(aug["horizontal_flip"], "horizontal_flip", "probability", "eligibility")
    _fixed(flip["eligibility"], "explicit_sample_anatomical_evidence", "horizontal_flip.eligibility")
    rotation = _fields(aug["rotation"], "rotation", "probability", "degrees", "output_shape",
                       "image_interpolation", "mask_interpolation", "foreground_interpolation", "exterior_fill")
    for field, expected in {
        "output_shape": "native", "image_interpolation": "bilinear", "mask_interpolation": "nearest",
        "foreground_interpolation": "nearest", "exterior_fill": 0,
    }.items():
        _fixed(rotation[field], expected, f"rotation.{field}")
    contrast = _fields(aug["contrast"], "contrast", "probability", "factor")
    noise = _fields(aug["gaussian_noise"], "gaussian_noise", "probability", "mean", "std")
    _fixed(noise["mean"], 0, "gaussian_noise.mean")
    augmentation = AugmentationConfig(
        flip_probability=_number(flip["probability"], "horizontal_flip.probability", 0, 1),
        rotation_probability=_number(rotation["probability"], "rotation.probability", 0, 1),
        rotation_degrees=_range(rotation["degrees"], "rotation.degrees", -180, 180),
        contrast_probability=_number(contrast["probability"], "contrast.probability", 0, 1),
        contrast_factor=_range(contrast["factor"], "contrast.factor", 0, 10),
        noise_probability=_number(noise["probability"], "gaussian_noise.probability", 0, 1),
        noise_std=_range(noise["std"], "gaussian_noise.std", 0, 10),
    )
    caching = _fields(doc["caching"], "caching", "enabled")
    _fixed(caching["enabled"], False, "caching.enabled")
    status = _fields(doc["methodology_status"], "methodology_status", "pipeline_design",
                     "roi_margin_candidates", "augmentation_order_and_numerical_parameters")
    if any(not isinstance(value, str) or not value.strip() for value in status.values()):
        raise ConfigurationError("Methodology statuses must be nonempty text.")
    return PreprocessingConfig(seed, tolerance, tuple(margins), augmentation,
                               hashlib.sha256(payload).hexdigest())
