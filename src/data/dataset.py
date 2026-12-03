"""Framework-independent, variable-sized dataset and preprocessing results."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .augmentation import AugmentationParameters, Geometry
from .loader import RawSlice
from .normalization import BinaryImage, FloatImage
from .roi import CropMetadata
from .splits import SliceRecord, Subset

if TYPE_CHECKING:
    from .pipeline import PreprocessingPipeline


@dataclass(frozen=True)
class SampleMetadata:
    sample_id: str
    patient_id: str
    tumor_class: str
    matlab_label: int
    original_shape: tuple[int, int]
    split: str
    patient_fold: str | None
    subset: Subset
    run_id: str | None
    epoch: int | None
    foreground: BinaryImage
    tumor_mask: BinaryImage | None
    crop: CropMetadata | None
    augmentation: AugmentationParameters
    geometry: Geometry

    def to_original(self, input_points: NDArray) -> NDArray[np.float64]:
        """Map model-space row/column locations to original MRI pixel centers.

        Evaluation crops map by integer translation. In training the inverse
        affine may yield fractional positions or positions outside the source
        field. Interpolation and any clipped content are irreversible.
        """
        points = np.asarray(input_points, dtype=np.float64)
        if self.crop is not None:
            box = self.crop.expanded_box
            points = points + (box.top, box.left)
        return self.geometry.to_original(points)


@dataclass(frozen=True)
class ProcessedSample:
    image: FloatImage
    label: int
    metadata: SampleMetadata

    @property
    def model_input(self) -> tuple[FloatImage, int]:
        """Return only the contiguous (1, height, width) float32 image and zero-based class."""
        return self.image, self.label


@dataclass(frozen=True)
class PreprocessedDataset:
    """On-demand dataset view, with epoch bound before handing it to workers.

    A future trainer should use with_epoch() and build or rebind its worker
    dataset for the returned epoch view. Existing persistent worker copies
    retain the old view. This class defines no batching or PyTorch dependency.
    """

    _pipeline: "PreprocessingPipeline"
    records: tuple[SliceRecord, ...]
    subset: Subset
    run_id: str | None
    epoch: int | None
    margin_percent: int | None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> ProcessedSample:
        return self._pipeline._process(self, self.records[index])

    def load_raw(self, index: int, *, include_mask: bool = False) -> RawSlice:
        """Read a member of this verified subset for validation and profiling."""
        return self._pipeline._load(self.records[index], include_mask=include_mask)

    def with_epoch(self, epoch: int) -> "PreprocessedDataset":
        """Return a training view with the new epoch serialized with the dataset."""
        if self.epoch is None or type(epoch) is not int or epoch < 0:
            raise ValueError("Changing epochs requires an augmented training view and a nonnegative integer epoch.")
        return replace(self, epoch=epoch)
