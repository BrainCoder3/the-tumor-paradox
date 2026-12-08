"""Select patient-isolated subsets from the authoritative Phase 4.3 manifests."""

import csv
import io
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dataset_integrity import (
    CSV_COLUMNS, DevelopmentIntegritySummary, IntegrityError, IntegritySummary,
    validate_partition_folds,
)

from .loader import CLASS_NAMES


Subset = Literal["train", "validation", "development", "final_train", "test"]


@dataclass(frozen=True)
class SliceRecord:
    sample_id: str
    patient_id: str
    tumor_class: str
    shape: tuple[int, int]
    split: str
    fold: str | None


@dataclass(frozen=True)
class Partitions:
    _development: tuple[SliceRecord, ...]
    _test: tuple[SliceRecord, ...]
    folds: tuple[str, ...]

    def select(self, subset: Subset, *, fold: str | None = None) -> tuple[SliceRecord, ...]:
        """Return the requested immutable subset. Test selection requires the literal 'test'."""
        if subset in ("train", "validation"):
            if fold not in self.folds:
                raise ValueError(f"{subset} requires an accepted validation fold from {self.folds}.")
            return tuple(row for row in self._development if (row.fold == fold) == (subset == "validation"))
        if fold is not None:
            raise ValueError(f"Subset {subset!r} cannot take a cross-validation fold.")
        if subset in ("development", "final_train"):
            return self._development
        if subset == "test":
            return self._test
        raise ValueError(f"Unknown preprocessing subset {subset!r}.")

    def summary(self) -> dict[str, tuple[int, int]]:
        """Report patient and slice counts, including the held-out cohort in aggregate."""
        partitions = {"development": self._development, "test": self._test}
        partitions.update({fold: self.select("validation", fold=fold) for fold in self.folds})
        return {name: (len({row.patient_id for row in rows}), len(rows))
                for name, rows in partitions.items()}


def _rows(manifest_bytes, name: str) -> list[dict[str, str]]:
    with io.StringIO(manifest_bytes(name).decode("utf-8"), newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS[name]:
            raise IntegrityError(f"Unexpected columns in {name}.")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise IntegrityError(f"Malformed rows in {name}.")
        return rows


def read_verified_partitions(root: Path, verification: IntegritySummary) -> Partitions:
    """Resolve patients and slice dimensions after a successful immutable baseline check."""
    data_dir = root / "Data"
    if isinstance(verification, DevelopmentIntegritySummary):
        manifest_bytes = verification.manifest_bytes
    else:
        def manifest_bytes(name):
            return (data_dir / name).read_bytes()

    try:
        config = json.loads(manifest_bytes("split_config.json"))
        patients = {}
        for row in _rows(manifest_bytes, "patient_splits.csv"):
            pid = row["patient_id"]
            if not pid or pid in patients or row["tumor_class"] not in CLASS_NAMES.values():
                raise IntegrityError(f"Duplicate patient or invalid patient assignment for {pid!r}.")
            patients[pid] = row
        folds = validate_partition_folds(config, patients)

        development, test = [], []
        slice_counts: Counter[str] = Counter()
        paths: set[str] = set()
        for row in _rows(manifest_bytes, "slice_splits.csv"):
            path, pid = row["relative_path"], row["patient_id"]
            patient = patients.get(pid)
            if path in paths or patient is None or any(
                row[key] != patient[key] for key in ("tumor_class", "split", "fold")
            ):
                raise IntegrityError(f"Inconsistent or duplicate slice membership for {path!r}.")
            dimensions = re.fullmatch(r"([1-9][0-9]*) × ([1-9][0-9]*)", row["native_dimensions"])
            if dimensions is None:
                raise IntegrityError(f"Invalid native dimensions for {path!r}.")
            height, width = map(int, dimensions.groups())
            record = SliceRecord(path, pid, row["tumor_class"], (height, width), row["split"], row["fold"] or None)
            paths.add(path)
            slice_counts[pid] += 1
            (development if record.split == "development" else test).append(record)

        if (len(patients) != verification.patients or len(paths) != verification.slices
                or any(slice_counts[pid] < 1 or str(slice_counts[pid]) != row["slice_count"]
                       for pid, row in patients.items())):
            raise IntegrityError("Manifest coverage disagrees with verified cohort or per-patient counts.")
    except (OSError, KeyError, TypeError, csv.Error, ValueError) as error:
        if isinstance(error, IntegrityError):
            raise
        raise IntegrityError(f"Cannot read the accepted split assignments: {error}") from error
    return Partitions(tuple(development), tuple(test), folds)
