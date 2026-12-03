"""Per-slice normalization using the original nonzero intensity support."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray


FloatImage = NDArray[np.float32]
BinaryImage = NDArray[np.bool_]
NormalizationIssue = Literal["invalid_shape_or_dtype", "non_finite", "negative",
                             "empty_foreground", "near_constant_foreground", "non_finite_output"]


class NormalizationError(ValueError):
    """A raw image cannot be normalized under the configured policy."""

    def __init__(self, issue: NormalizationIssue, message: str):
        super().__init__(message)
        self.issue = issue


@dataclass(frozen=True)
class NormalizedSlice:
    image: FloatImage
    foreground: BinaryImage
    foreground_mean: float
    foreground_std: float


def normalize_foreground(image: NDArray, *, min_foreground_std: float) -> NormalizedSlice:
    """Use float64 mean and centered population SD, then store float32 Z-scores.

    Reject SD less than or equal to an absolute tolerance in raw intensity units.
    The original zero background stays exactly zero, and valid normalized zeros
    within the foreground remain part of the separately returned support.
    """
    if not np.isfinite(min_foreground_std) or min_foreground_std <= 0:
        raise ValueError("The minimum foreground SD must be finite and positive.")
    if image.ndim != 2 or not image.size or image.dtype.kind not in "iuf":
        raise NormalizationError("invalid_shape_or_dtype", "Expected a nonempty 2D real MRI.")
    if not np.isfinite(image).all():
        raise NormalizationError("non_finite", "Raw MRI contains non-finite intensities.")
    if np.any(image < 0):
        raise NormalizationError("negative", "Raw MRI contains unexpected negative intensities.")
    foreground = image != 0
    values = image[foreground].astype(np.float64, copy=False)
    if not values.size:
        raise NormalizationError("empty_foreground", "Raw MRI has no nonzero foreground.")

    mean = float(values.mean())
    std = float(values.std(ddof=0))
    if not np.isfinite(mean) or not np.isfinite(std):
        raise NormalizationError("non_finite_output", "Foreground statistics exceed float64 range.")
    if std <= min_foreground_std:
        raise NormalizationError("near_constant_foreground", f"Foreground SD {std:g} is at or below tolerance.")
    normalized = np.zeros(image.shape, dtype=np.float32)
    normalized[foreground] = (values - mean) / std
    if not np.isfinite(normalized).all():
        raise NormalizationError("non_finite_output", "Normalization produced non-finite intensities.")
    return NormalizedSlice(normalized, foreground, mean, std)
