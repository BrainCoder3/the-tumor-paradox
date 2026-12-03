"""Native-coordinate rectangular tumor crops."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .loader import validate_binary_mask
from .normalization import BinaryImage, FloatImage


class EmptyTumorMaskError(ValueError):
    """A tight tumor bounding box is undefined for the supplied empty mask."""


@dataclass(frozen=True)
class Box:
    top: int
    left: int
    bottom: int
    right: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.bottom - self.top, self.right - self.left

    @property
    def slices(self) -> tuple[slice, slice]:
        return slice(self.top, self.bottom), slice(self.left, self.right)

    def contains(self, other: "Box") -> bool:
        return (self.top <= other.top and self.left <= other.left
                and self.bottom >= other.bottom and self.right >= other.right)


@dataclass(frozen=True)
class CropMetadata:
    original_shape: tuple[int, int]
    tight_box: Box
    expanded_box: Box
    margin_percent: int
    margin_pixels: tuple[int, int]
    clipped_sides: tuple[str, ...]


def tight_tumor_box(mask: NDArray) -> Box:
    """Return a tight half-open bounding box in (row, column) array coordinates."""
    binary = validate_binary_mask(mask, mask.shape)
    rows = np.flatnonzero(binary.any(axis=1))
    columns = np.flatnonzero(binary.any(axis=0))
    if not rows.size:
        raise EmptyTumorMaskError("Tumor mask is empty. A rectangular ROI is undefined.")
    return Box(int(rows[0]), int(columns[0]), int(rows[-1]) + 1, int(columns[-1]) + 1)


def expand_tumor_box(box: Box, shape: tuple[int, int], margin_percent: int) -> CropMetadata:
    """Expand each side by ceil(integer_percent × native extent / 100), using integer math."""
    if type(margin_percent) is not int or not 1 <= margin_percent <= 100:
        raise ValueError("ROI margin must be an integer percent in [1, 100].")
    height, width = box.shape
    if height < 1 or width < 1 or not Box(0, 0, *shape).contains(box):
        raise ValueError("Tight tumor box must be nonempty and inside the image.")
    vertical = (margin_percent * height + 99) // 100
    horizontal = (margin_percent * width + 99) // 100
    extended = Box(box.top - vertical, box.left - horizontal, box.bottom + vertical, box.right + horizontal)
    expanded = Box(max(extended.top, 0), max(extended.left, 0),
                   min(extended.bottom, shape[0]), min(extended.right, shape[1]))
    clipped = tuple(side for side in ("top", "left", "bottom", "right")
                    if getattr(extended, side) != getattr(expanded, side))
    return CropMetadata(shape, box, expanded, margin_percent, (vertical, horizontal), clipped)


def extract_roi(
    image: FloatImage, mask: BinaryImage, margin_percent: int,
) -> tuple[FloatImage, BinaryImage, CropMetadata]:
    """Crop the transformed image and mask with the same native array slices."""
    mask = validate_binary_mask(mask, image.shape)
    crop = expand_tumor_box(tight_tumor_box(mask), image.shape, margin_percent)
    region = crop.expanded_box.slices
    return image[region], mask[region], crop
