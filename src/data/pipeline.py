"""Verify the authoritative cohort and construct comparable preprocessing views."""

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import numpy as np

from dataset_integrity import (
    DevelopmentIntegritySummary, IntegrityError, IntegritySummary, VerificationScope,
    open_project_file_without_links, verify_baseline,
)

from .augmentation import AugmentationParameters, apply_augmentation, make_geometry, sample_parameters
from .config import load_config
from .dataset import PreprocessedDataset, ProcessedSample, SampleMetadata
from .loader import RawSlice, load_mat_slice
from .normalization import NormalizationError, normalize_foreground
from .roi import EmptyTumorMaskError, extract_roi
from .splits import SliceRecord, Subset, read_verified_partitions


EXPECTED_DATASET_SHA256 = "5aa7dfce802eeead68878fe6fd2bec7824652bcb1a9c5209789ec5d0b29e9d01"
InputKind = Literal["whole", "roi"]


class PreprocessingPipeline:
    """One verified session, reusable across folds, epochs and representations.

    Optional horizontal_flip_evidence maps sample IDs to external evidence
    already reviewed for anatomical eligibility. The Cheng release supplies
    no such evidence. This setting must be shared across paired experiments.

    Development scope restricts the pipeline's own file access. It is an
    application-level restriction, with filesystem permissions managed separately.
    """

    def __init__(
        self, project_root: str | Path, *, config_path: Path | None = None,
        horizontal_flip_evidence: Mapping[str, str] | None = None,
        verification_scope: VerificationScope = "full",
    ):
        self.project_root = Path(project_root).resolve()
        if config_path is None:
            config_path = self.project_root / "configs" / "preprocessing.json"
        if type(verification_scope) is str and verification_scope == "full":
            self.config = load_config(config_path)
            self._integrity = verify_baseline(self.project_root)
        else:
            self._integrity = verify_baseline(self.project_root, scope=verification_scope)
            config_path = config_path.absolute()
            if (config_path.suffix.lower() != ".json"
                    or config_path.is_relative_to(self.project_root / "Data" / "raw")):
                raise IntegrityError("Development preprocessing requires a JSON config outside Data/raw.")
            anchor = Path(config_path.anchor)
            with open_project_file_without_links(anchor, config_path.relative_to(anchor).as_posix()) as stream:
                self.config = load_config(config_path, payload=stream.read())
        if self.integrity.dataset_content_sha256 != EXPECTED_DATASET_SHA256:
            raise IntegrityError("Verified dataset SHA-256 differs from the accepted Cheng content SHA-256.")
        self._partitions = read_verified_partitions(self.project_root, self.integrity)
        if isinstance(self.integrity, DevelopmentIntegritySummary):
            self._development_records = {row.sample_id: row for row in self._partitions.select("development")}
        self._flip_evidence = dict(horizontal_flip_evidence or {})
        if any(not isinstance(value, str) or not value.strip() for value in self._flip_evidence.values()):
            raise ValueError("Each horizontal flip evidence entry must identify an external source.")

    @property
    def integrity(self) -> IntegritySummary:
        return self._integrity

    @property
    def folds(self) -> tuple[str, ...]:
        return self._partitions.folds

    def partition_summary(self) -> dict[str, tuple[int, int]]:
        """Report aggregate patient and slice counts without opening MRI files."""
        return self._partitions.summary()

    def dataset(
        self, subset: Subset, *, fold: str | None = None, input_kind: InputKind = "whole",
        margin_percent: int | None = None, epoch: int | None = None, augment: bool | None = None,
    ) -> PreprocessedDataset:
        """Build a subset view. Training uses an explicit epoch with augmentation on by default.

        Use augment=False for deterministic evaluation of a training subset.
        Validation, development inventory and explicit test views are deterministic.
        """
        if isinstance(self.integrity, DevelopmentIntegritySummary) and subset == "test":
            raise IntegrityError("Independent test views require full verification.")
        records = self._partitions.select(subset, fold=fold)
        if input_kind == "roi":
            if type(margin_percent) is not int or margin_percent not in self.config.margins:
                raise ValueError(f"An ROI requires a configured margin from {self.config.margins}.")
        elif input_kind != "whole" or margin_percent is not None:
            raise ValueError("Specify input_kind='whole' without a margin, or input_kind='roi' with a margin.")

        training = subset in ("train", "final_train")
        use_augmentation = training if augment is None else augment
        if type(use_augmentation) is not bool or (use_augmentation and not training):
            raise ValueError("Augmentation is available only in training subsets.")
        if use_augmentation and (type(epoch) is not int or epoch < 0):
            raise ValueError("Augmented training requires a nonnegative integer epoch.")
        if not use_augmentation and epoch is not None:
            raise ValueError("Deterministic preprocessing takes no augmentation epoch.")
        run_id = "final" if subset == "final_train" else fold
        return PreprocessedDataset(self, records, subset, run_id, epoch, margin_percent)

    def _load(self, record: SliceRecord, *, include_mask: bool) -> RawSlice:
        path = self.project_root / record.sample_id
        options = dict(include_mask=include_mask, expected_patient=record.patient_id,
                       expected_class=record.tumor_class, expected_shape=record.shape)
        if isinstance(self.integrity, DevelopmentIntegritySummary):
            if self._development_records.get(record.sample_id) != record:
                raise IntegrityError(f"Sample is outside the verified development records: {record.sample_id!r}.")
            with self.integrity.open_slice(record.sample_id) as stream:
                return load_mat_slice(path, stream=stream, **options)
        return load_mat_slice(path, **options)

    def _process(self, dataset: PreprocessedDataset, record: SliceRecord) -> ProcessedSample:
        raw = self._load(record, include_mask=dataset.margin_percent is not None)
        try:
            normalized = normalize_foreground(raw.image, min_foreground_std=self.config.min_foreground_std)
        except NormalizationError as error:
            raise NormalizationError(error.issue, f"{record.sample_id}: {error}") from error
        image, foreground, mask = normalized.image, normalized.foreground, raw.mask
        parameters = AugmentationParameters()
        if dataset.epoch is not None:
            if dataset.run_id is None:
                raise RuntimeError("An augmented view requires a training run identifier.")
            parameters = sample_parameters(
                self.config.augmentation, global_seed=self.config.global_seed,
                run_id=dataset.run_id, epoch=dataset.epoch, sample_id=record.sample_id,
                flip_evidence=self._flip_evidence.get(record.sample_id),
            )
            image, foreground, mask, geometry = apply_augmentation(normalized, parameters, mask=mask)
        else:
            geometry = make_geometry(record.shape, parameters)

        crop = None
        if dataset.margin_percent is not None:
            if mask is None:
                raise RuntimeError(f"{record.sample_id}: expected a tumor mask for the ROI.")
            try:
                image, mask, crop = extract_roi(image, mask, dataset.margin_percent)
            except EmptyTumorMaskError as error:
                raise EmptyTumorMaskError(f"{record.sample_id}: {error}") from error
            image = image.copy(order="C")
            mask = mask.copy()
            foreground = foreground[crop.expanded_box.slices].copy()

        metadata = SampleMetadata(
            record.sample_id, raw.patient_id, record.tumor_class, raw.matlab_label, record.shape,
            record.split, record.fold, dataset.subset, dataset.run_id, dataset.epoch,
            foreground, mask, crop, parameters, geometry,
        )
        return ProcessedSample(np.ascontiguousarray(image[np.newaxis, ...]), raw.matlab_label - 1, metadata)
