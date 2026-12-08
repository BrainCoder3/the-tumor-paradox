"""Read the Cheng release's MATLAB 7.3 cjdata format in MATLAB row/column order."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import BinaryIO

import h5py
import numpy as np
from numpy.typing import NDArray

from .normalization import BinaryImage, FloatImage


CLASS_NAMES = {1: "meningioma", 2: "glioma", 3: "pituitary tumor"}


class SliceLoadError(ValueError):
    """A MATLAB slice is unreadable or disagrees with the accepted manifest."""


@dataclass(frozen=True)
class RawSlice:
    image: FloatImage
    patient_id: str
    matlab_label: int
    mask: BinaryImage | None


def decode_patient_id(values: NDArray, matlab_class: bytes | str | None) -> str:
    """Decode the validated MATLAB uint16 text representation and retain leading zeros."""
    if not values.size:
        raise ValueError("Patient ID is empty.")
    if matlab_class in (b"char", "char") and values.dtype.kind == "u" and values.dtype.itemsize == 2:
        if values.ndim > 2 or (values.ndim == 2 and 1 not in values.shape):
            raise ValueError(f"Expected a PID character vector, got shape {values.shape}.")
        patient_id = values.ravel().astype("<u2", copy=False).tobytes().decode("utf-16-le")
    elif values.size == 1 and values.dtype.kind in "SU":
        patient_id = values.item()
        if isinstance(patient_id, bytes):
            patient_id = patient_id.decode("utf-8")
    else:
        raise ValueError("Expected a MATLAB character array or scalar text for PID.")
    patient_id = patient_id.strip().rstrip("\0").strip()
    if patient_id.lower() in {"", "nan", "none", "null", "na", "n/a", "missing", "unknown", "-"}:
        raise ValueError("Patient ID is blank or a missing-value marker.")
    if not patient_id.isprintable():
        raise ValueError("Patient ID contains non-printable characters.")
    return patient_id


def decode_label(values: NDArray) -> int:
    """Decode a numeric scalar in the release's one-based class encoding."""
    if values.size != 1 or values.dtype.kind not in "iuf":
        raise ValueError("Expected a numeric label scalar.")
    value = values.item()
    if value not in CLASS_NAMES:
        raise ValueError(f"Unexpected MATLAB class label {value!r}.")
    return int(value)


def _member(group: h5py.Group, name: str, *, internal_only: bool):
    if internal_only:
        # The caller supplies a direct child name. Inspect the link before opening its target.
        key = name.encode("ascii")
        links = group.id.links
        if not links.exists(key):
            return None
        if links.get_info(key).type != h5py.h5l.TYPE_HARD:
            raise ValueError(f"HDF5 link {name!r} must point to an object in the same MRI file.")
    return group.get(name)


def _field(group: h5py.Group, name: str, *, internal_only: bool = False) -> h5py.Dataset:
    dataset = _member(group, name, internal_only=internal_only)
    if not isinstance(dataset, h5py.Dataset) or dataset.shape is None:
        raise ValueError(f"Missing or invalid cjdata.{name} dataset.")
    if internal_only and (dataset.external or dataset.is_virtual):
        raise ValueError(f"cjdata.{name} must store its data inside the verified MRI file.")
    return dataset


def validate_binary_mask(values: NDArray, shape: tuple[int, int]) -> BinaryImage:
    """Check spatial correspondence and binary values without coercing invalid labels."""
    if values.ndim != 2 or values.shape != shape:
        raise ValueError(f"Tumor mask shape {values.shape} differs from image shape {shape}.")
    if values.dtype == np.bool_:
        return values
    if values.dtype.kind not in "iuf" or not np.all((values == 0) | (values == 1)):
        raise ValueError("Tumor mask must contain only binary values 0 and 1.")
    return values.astype(np.bool_, copy=False)


def load_mat_slice(
    path: Path, *, include_mask: bool, expected_patient: str, expected_class: str,
    expected_shape: tuple[int, int], stream: BinaryIO | None = None,
) -> RawSlice:
    """Read model pixels and manifest metadata, optionally decoding the expert mask.

    The HDF5 axes are transposed to restore the validated MATLAB row/column order.
    That storage correction supplies no evidence of anatomical axes.
    A verified stream constrains HDF5 reads to that open file and its own objects.
    """
    try:
        internal_only = stream is not None
        read_field = partial(_field, internal_only=True) if internal_only else _field
        with h5py.File(stream if internal_only else path, "r") as handle:
            group = _member(handle, "cjdata", internal_only=internal_only)
            if not isinstance(group, h5py.Group):
                raise ValueError("Expected a cjdata group.")
            pid = read_field(group, "PID")
            patient = decode_patient_id(np.asarray(pid[()]), pid.attrs.get("MATLAB_class"))
            label = decode_label(np.asarray(read_field(group, "label")[()]))
            if (patient, CLASS_NAMES[label]) != (expected_patient, expected_class):
                raise ValueError("Decoded patient or class disagrees with the slice manifest.")

            stored = np.asarray(read_field(group, "image")[()])
            if stored.ndim != 2 or stored.T.shape != expected_shape or not stored.size:
                raise ValueError(f"Expected MATLAB image dimensions {expected_shape}, got {stored.T.shape}.")
            if stored.dtype.kind not in "iuf" or not np.isfinite(stored).all():
                raise ValueError("MRI intensities must be finite real numbers.")
            if stored.dtype.kind == "f" and stored.dtype.itemsize > 4:
                max_float32 = np.finfo(np.float32).max
                if stored.min() < -max_float32 or stored.max() > max_float32:
                    raise ValueError("MRI intensities exceed the float32 range.")
            image = np.ascontiguousarray(stored.T, dtype=np.float32)

            mask = None
            if include_mask:
                mask = validate_binary_mask(np.asarray(read_field(group, "tumorMask")[()]).T, image.shape)
        return RawSlice(image, patient, label, mask)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise SliceLoadError(f"{path.name}: {error}") from error
