"""Sample-level random augmentation with shared MRI and annotation geometry."""

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, special

from .config import AugmentationConfig
from .normalization import BinaryImage, FloatImage, NormalizedSlice


@dataclass(frozen=True)
class AugmentationParameters:
    horizontal_flip: bool = False
    rotation_degrees: float = 0.0
    contrast_factor: float = 1.0
    noise_std: float = 0.0
    noise_seed: int | None = None
    sample_seed: int | None = None
    flip_evidence: str | None = None


@dataclass(frozen=True)
class Geometry:
    """Inverse affine from output pixel centers to original pixel centers in row/column order.

    Positive angles rotate counterclockwise in a conventional upper-origin MRI
    display. The flip reverses columns first. Rotation is about (shape - 1) / 2.
    """

    shape: tuple[int, int]
    matrix: tuple[tuple[float, float], tuple[float, float]]
    offset: tuple[float, float]
    horizontal_flip: bool
    rotation_degrees: float

    def to_original(self, output_points: NDArray) -> NDArray[np.float64]:
        """Map row/column coordinates. Fractional coordinates imply interpolation."""
        return np.asarray(output_points) @ np.asarray(self.matrix).T + self.offset

    def from_original(self, original_points: NDArray) -> NDArray[np.float64]:
        """Map source points forward using the transpose of the orthogonal inverse."""
        return (np.asarray(original_points) - self.offset) @ np.asarray(self.matrix)


def sample_seed(global_seed: int, run_id: str, epoch: int, sample_id: str) -> int:
    """Use the first 128 SHA-256 bits of a versioned, canonical ASCII JSON tuple.

    A run ID is the validation fold defining the training set or "final".
    Representation, pooling, margin, worker and access order are absent.
    """
    if type(global_seed) is not int or global_seed < 0 or type(epoch) is not int or epoch < 0:
        raise ValueError("The experiment seed and epoch must be nonnegative integers.")
    if not isinstance(run_id, str) or not run_id or not isinstance(sample_id, str) or not sample_id:
        raise ValueError("The run and sample identifiers must be nonempty strings.")
    payload = json.dumps(["tumor-paradox-augmentation-v1", global_seed, run_id, epoch, sample_id],
                         ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")


def sample_parameters(
    config: AugmentationConfig, *, global_seed: int, run_id: str, epoch: int, sample_id: str,
    flip_evidence: str | None = None,
) -> AugmentationParameters:
    """Draw all gates and values in fixed positions using a local PCG64 generator.

    A supplied evidence string must identify a trusted, sample-specific source
    confirming that reversing columns is an anatomically eligible reflection.
    """
    if flip_evidence is not None and (not isinstance(flip_evidence, str) or not flip_evidence.strip()):
        raise ValueError("Flip evidence must identify the external orientation source.")
    seed = sample_seed(global_seed, run_id, epoch, sample_id)
    rng = np.random.Generator(np.random.PCG64(seed))
    flip_gate, rotate_gate, contrast_gate, noise_gate = rng.random(4)
    angle = float(rng.uniform(*config.rotation_degrees))
    factor = float(rng.uniform(*config.contrast_factor))
    std = float(rng.uniform(*config.noise_std))
    noise_on = noise_gate < config.noise_probability
    return AugmentationParameters(
        horizontal_flip=flip_evidence is not None and bool(flip_gate < config.flip_probability),
        rotation_degrees=angle if rotate_gate < config.rotation_probability else 0.0,
        contrast_factor=factor if contrast_gate < config.contrast_probability else 1.0,
        noise_std=std if noise_on else 0.0,
        noise_seed=int(rng.bit_generator.random_raw()) if noise_on else None,
        sample_seed=seed,
        flip_evidence=flip_evidence,
    )


def make_geometry(shape: tuple[int, int], parameters: AugmentationParameters) -> Geometry:
    """Construct the common output-to-input affine for flip followed by rotation."""
    if parameters.horizontal_flip and not (
        isinstance(parameters.flip_evidence, str) and parameters.flip_evidence.strip()
    ):
        raise ValueError("Horizontal flip requires explicit anatomical eligibility evidence.")
    angle = parameters.rotation_degrees
    if not math.isfinite(angle):
        raise ValueError("Rotation must be finite.")
    cosine, sine = float(special.cosdg(angle)), float(special.sindg(angle))
    direction = -1.0 if parameters.horizontal_flip else 1.0
    matrix = ((cosine, sine), (-sine * direction, cosine * direction))
    center = (np.asarray(shape, dtype=np.float64) - 1) / 2
    offset = center - np.asarray(matrix) @ center
    return Geometry(shape, matrix, (float(offset[0]), float(offset[1])),
                    parameters.horizontal_flip, angle)


def resample_geometry(array: NDArray, geometry: Geometry, *, order: int) -> NDArray:
    """Apply bilinear (1) or nearest-neighbor (0) sampling with zero exterior.

    SciPy grid-constant samples beyond the center grid using zero-valued
    exterior grid points. Pure flips are exact column reversals.
    """
    if array.shape != geometry.shape or order not in (0, 1):
        raise ValueError("Resampling requires the original frame and interpolation order 0 or 1.")
    if geometry.rotation_degrees == 0:
        return array[:, ::-1] if geometry.horizontal_flip else array
    return ndimage.affine_transform(
        array, geometry.matrix, offset=geometry.offset, output_shape=geometry.shape,
        order=order, mode="grid-constant", cval=0, prefilter=False,
    )


def apply_augmentation(
    normalized: NormalizedSlice, parameters: AugmentationParameters, *, mask: BinaryImage | None = None,
) -> tuple[FloatImage, BinaryImage, BinaryImage | None, Geometry]:
    """Apply one realization and preserve exact zero outside transformed foreground.

    Rotation can blend boundary intensities with zero-valued input background.
    The transformed nearest-neighbor support gates that image and subsequent
    intensity changes. Independent nearest-neighbor mask sampling uses the
    same geometry. The mask never gates intensities or random draws.
    """
    geometry = make_geometry(normalized.image.shape, parameters)
    if mask is not None and (mask.dtype != np.bool_ or mask.shape != geometry.shape):
        raise ValueError("An augmentation mask must be boolean and match the native frame.")
    foreground = resample_geometry(normalized.foreground, geometry, order=0)
    image = resample_geometry(normalized.image, geometry, order=1).copy(order="C")
    image[~foreground] = 0
    if parameters.contrast_factor != 1.0:
        image[foreground] *= parameters.contrast_factor
    if parameters.noise_std:
        if parameters.noise_seed is None:
            raise ValueError("A local noise seed is required for Gaussian noise.")
        noise_rng = np.random.Generator(np.random.PCG64(parameters.noise_seed))
        image[foreground] += noise_rng.normal(0.0, parameters.noise_std, size=int(foreground.sum())).astype(np.float32)
    transformed_mask = None if mask is None else resample_geometry(mask, geometry, order=0)
    return image, foreground, transformed_mask, geometry
