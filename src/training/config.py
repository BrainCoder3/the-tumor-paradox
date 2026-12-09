"""Validate the approved common settings and resolve a development run."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from math import isfinite
from pathlib import Path
from typing import Literal, TypeVar

from ..evaluation.config import MODELS


Stage = Literal["integration", "roi_pilot", "primary", "final"]
FOLDS = ("fold_1", "fold_2", "fold_3", "fold_4", "fold_5")
ROI_MARGINS = (20, 30, 40)
# Slice and patient counts for the accepted training and validation cohorts.
INTEGRATION_COVERAGE = ((1945, 148), (500, 38))
_SEED_VERSION = "tumor-paradox-training-v1"
_PRIMARY_MAX_EPOCHS = 30


class _ApprovedSettings:
    """Schema v1 accepts only the approved defaults, including for direct construction."""

    __slots__ = ()

    def __post_init__(self) -> None:
        for setting in fields(self):
            value = getattr(self, setting.name)
            expected = setting.default
            name = f"{type(self).__name__}.{setting.name}"
            if type(value) is not type(expected):
                raise ValueError(f"{name} must have type {type(expected).__name__}.")
            if type(value) is float and not isfinite(value):
                raise ValueError(f"{name} must be finite.")
            if value != expected:
                raise ValueError(f"{name} must be {expected!r} under the approved training protocol.")


@dataclass(frozen=True, slots=True)
class _OptimizerSettings(_ApprovedSettings):
    name: str = "AdamW"
    learning_rate: float = 0.0003
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    amsgrad: bool = False
    weight_decay: float = 0.01
    no_decay_weight: float = 0.0


@dataclass(frozen=True, slots=True)
class _SchedulerSettings(_ApprovedSettings):
    name: str = "CosineAnnealingLR"
    minimum_learning_rate: float = 0.00001
    step_frequency: str = "once_per_completed_epoch"
    warmup: bool = False
    warm_restarts: bool = False


@dataclass(frozen=True, slots=True)
class _ObjectiveSettings(_ApprovedSettings):
    loss: str = "unweighted_slice_cross_entropy"
    gradient_clipping: None = None
    additional_dropout: None = None


@dataclass(frozen=True, slots=True)
class _BatchingSettings(_ApprovedSettings):
    effective_batch_size: int = 16
    max_training_micro_batch_size: int = 4
    max_validation_batch_size: int = 4
    drop_last: bool = False
    preserve_native_shape: bool = True
    artificial_padding: bool = False
    resize: bool = False


@dataclass(frozen=True, slots=True)
class _DataLoaderSettings(_ApprovedSettings):
    num_workers: int = 0
    persistent_workers: bool = False
    pin_memory: bool = False
    drop_last: bool = False
    training_order: str = "deterministic_per_epoch"
    validation_order: str = "manifest"
    cache: bool = False


@dataclass(frozen=True, slots=True)
class _ReproducibilitySettings(_ApprovedSettings):
    master_seed: int = 42
    precision: str = "fp32"
    seed_derivation: str = _SEED_VERSION
    augmentation_seed_derivation: str = "tumor-paradox-augmentation-v1"
    cudnn_benchmark: bool = False
    cudnn_deterministic: bool = True
    deterministic_algorithms: bool = True
    deterministic_warn_only: bool = True
    cuda_workspace_config: str = ":4096:8"


@dataclass(frozen=True, slots=True)
class CommonTrainingConfig:
    """Immutable versioned settings shared by every scientific run."""

    optimizer: _OptimizerSettings
    scheduler: _SchedulerSettings
    objective: _ObjectiveSettings
    batching: _BatchingSettings
    data_loader: _DataLoaderSettings
    reproducibility: _ReproducibilitySettings
    schema_version: int = 1
    verification_scope: Literal["development"] = "development"

    def __post_init__(self) -> None:
        for name, section_type in _SECTIONS.items():
            if type(getattr(self, name)) is not section_type:
                raise ValueError(f"{name} requires validated {section_type.__name__}.")
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("schema_version must be integer 1.")
        if type(self.verification_scope) is not str or self.verification_scope != "development":
            raise ValueError("verification_scope must be 'development' for all training stages.")


_SECTIONS = {
    "optimizer": _OptimizerSettings,
    "scheduler": _SchedulerSettings,
    "objective": _ObjectiveSettings,
    "batching": _BatchingSettings,
    "data_loader": _DataLoaderSettings,
    "reproducibility": _ReproducibilitySettings,
}


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate training configuration key {key!r}.")
        result[key] = value
    return result


def _reject_constant(token: str) -> None:
    raise ValueError(f"Training configuration values must be finite, got {token}.")


def _validate_fields(value: object, expected: set[str], context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object.")
    missing, unknown = expected - value.keys(), value.keys() - expected
    if missing or unknown:
        raise ValueError(f"{context} has missing fields {sorted(missing)} and unknown fields {sorted(unknown)}.")
    return value


_Section = TypeVar("_Section", bound=_ApprovedSettings)


def _load_section(section_type: type[_Section], value: object, name: str) -> _Section:
    return section_type(**_validate_fields(value, {item.name for item in fields(section_type)}, name))


def load_training_config(path: str | Path) -> CommonTrainingConfig:
    """Load every required training setting from a UTF-8 JSON file."""
    try:
        raw = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read training configuration {path}: {error}") from error
    root = _validate_fields(raw, {item.name for item in fields(CommonTrainingConfig)}, "Training configuration")
    return CommonTrainingConfig(
        optimizer=_load_section(_OptimizerSettings, root["optimizer"], "optimizer"),
        scheduler=_load_section(_SchedulerSettings, root["scheduler"], "scheduler"),
        objective=_load_section(_ObjectiveSettings, root["objective"], "objective"),
        batching=_load_section(_BatchingSettings, root["batching"], "batching"),
        data_loader=_load_section(_DataLoaderSettings, root["data_loader"], "data_loader"),
        reproducibility=_load_section(_ReproducibilitySettings, root["reproducibility"], "reproducibility"),
        schema_version=root["schema_version"],
        verification_scope=root["verification_scope"],
    )


def _require_identifier(value: str, name: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")


def _require_margin(value: int | None) -> None:
    if type(value) is not int or value not in ROI_MARGINS:
        raise ValueError(f"ROI margin must be an integer percent from {ROI_MARGINS}.")


@dataclass(frozen=True, slots=True)
class FrozenMargin:
    """Record the selected common ROI margin and its external approval reference."""

    margin_percent: int
    approval_reference: str

    def __post_init__(self) -> None:
        _require_margin(self.margin_percent)
        _require_identifier(self.approval_reference, "Margin approval_reference")


@dataclass(frozen=True, slots=True)
class ApprovedFinalDuration:
    """Record the confirmed median-derived duration and its external approval reference."""

    epochs: int
    approval_reference: str

    def __post_init__(self) -> None:
        if type(self.epochs) is not int or not 1 <= self.epochs <= _PRIMARY_MAX_EPOCHS:
            raise ValueError(f"Approved final duration must be an integer from 1 to {_PRIMARY_MAX_EPOCHS}.")
        _require_identifier(self.approval_reference, "Duration approval_reference")


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    """Identify a run and supply any stage selection records it requires."""

    stage: Stage
    model_id: str
    experiment_id: str
    attempt_id: str
    validation_fold: str | None = None
    margin_percent: int | None = None
    frozen_margin: FrozenMargin | None = None
    final_duration: ApprovedFinalDuration | None = None

    def __post_init__(self) -> None:
        if type(self.stage) is not str or self.stage not in ("integration", "roi_pilot", "primary", "final"):
            raise ValueError("stage must be 'integration', 'roi_pilot', 'primary' or 'final'.")
        if type(self.model_id) is not str or self.model_id not in MODELS:
            raise ValueError(f"model_id must be one of {MODELS}.")
        _require_identifier(self.experiment_id, "experiment_id")
        _require_identifier(self.attempt_id, "attempt_id")
        if self.stage == "final":
            if self.validation_fold is not None:
                raise ValueError("Final training uses all development folds without a validation fold.")
            if type(self.final_duration) is not ApprovedFinalDuration:
                raise ValueError("Final training requires an ApprovedFinalDuration with approval provenance.")
        else:
            if type(self.validation_fold) is not str or self.validation_fold not in FOLDS:
                raise ValueError(f"{self.stage} requires a validation_fold from {FOLDS}.")
            if self.final_duration is not None:
                raise ValueError("Only final training accepts an approved final duration.")

        if self.stage == "integration":
            if self.validation_fold != "fold_1" or self.frozen_margin is not None:
                raise ValueError("Integration requires validation fold_1 with no scientific frozen margin.")
            expected_margin = 40 if self.model_id.startswith("B") else None
            if (self.margin_percent != expected_margin
                    or expected_margin is not None and type(self.margin_percent) is not int):
                raise ValueError("Integration requires 40% for ROI models and no margin for whole MRI.")
        elif self.stage == "roi_pilot":
            if not self.model_id.startswith("B") or self.validation_fold != "fold_1":
                raise ValueError("ROI margin pilots require B1 or B2 with validation fold_1.")
            _require_margin(self.margin_percent)
            if self.frozen_margin is not None:
                raise ValueError("ROI margin pilots use a candidate margin; frozen_margin is for later stages.")
        elif self.model_id.startswith("A"):
            if self.margin_percent is not None or self.frozen_margin is not None:
                raise ValueError("Whole-image configurations cannot have an ROI margin.")
        else:
            if self.margin_percent is not None or type(self.frozen_margin) is not FrozenMargin:
                raise ValueError("Primary and final ROI configurations require a FrozenMargin with approval provenance.")


@dataclass(frozen=True, slots=True)
class _EarlyStopping:
    patience: int = 10
    min_delta: float = 0.0
    monitor: str = "validation_patient_macro_f1"
    mode: str = "maximize"
    reset_on: str = "strict_improvement"


@dataclass(frozen=True, slots=True)
class ResolvedRunConfig:
    """Combine the shared settings with stage policy. Construction never launches a run."""

    common: CommonTrainingConfig
    spec: ExperimentSpec
    minimum_epochs: int = field(init=False)
    maximum_epochs: int = field(init=False)
    early_stopping: _EarlyStopping | None = field(init=False)
    checkpoint_priority: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        if type(self.common) is not CommonTrainingConfig or type(self.spec) is not ExperimentSpec:
            raise ValueError("Resolution requires a validated CommonTrainingConfig and ExperimentSpec.")
        if self.spec.stage == "primary":
            minimum, maximum = 20, _PRIMARY_MAX_EPOCHS
            early_stopping = _EarlyStopping()
            priority = (
                "highest_validation_patient_macro_f1",
                "lowest_validation_slice_mean_cross_entropy",
                "earliest_epoch",
            )
        else:
            fixed_epochs = 2 if self.spec.stage == "integration" else 15
            if self.spec.stage == "final":
                duration = self.spec.final_duration
                assert duration is not None  # Required by the validated experiment specification.
                fixed_epochs = duration.epochs
            minimum = maximum = fixed_epochs
            early_stopping = None
            priority = ("fixed_terminal_epoch",) if self.spec.stage == "integration" else ("final_epoch",)
        object.__setattr__(self, "minimum_epochs", minimum)
        object.__setattr__(self, "maximum_epochs", maximum)
        object.__setattr__(self, "early_stopping", early_stopping)
        object.__setattr__(self, "checkpoint_priority", priority)

    @property
    def margin_percent(self) -> int | None:
        """Return the candidate or frozen margin for the preprocessing view."""
        frozen = self.spec.frozen_margin
        return frozen.margin_percent if frozen is not None else self.spec.margin_percent

    @property
    def input_kind(self) -> Literal["whole", "roi"]:
        """Match the preprocessing representation to the approved model ID."""
        return "whole" if self.spec.model_id.startswith("A") else "roi"

    @property
    def training_folds(self) -> tuple[str, ...]:
        """Return the accepted development folds eligible for training."""
        return tuple(fold for fold in FOLDS if fold != self.spec.validation_fold)

    @property
    def training_subset(self) -> Literal["train", "final_train"]:
        """Return the subset understood by the existing preprocessing pipeline."""
        return "final_train" if self.spec.stage == "final" else "train"

    @property
    def initialization_id(self) -> str:
        """Return the seed identity shared across corresponding model initializations."""
        return self.spec.validation_fold or "final"

    @property
    def augmentation_id(self) -> str:
        """Return the fold or final run_id used by the preprocessing pipeline."""
        return self.initialization_id

    @property
    def t_max(self) -> int:
        """Keep the original cosine horizon even when primary training stops early."""
        return self.maximum_epochs

    @property
    def checkpoint_epoch(self) -> int | None:
        """Return the fixed selection epoch, or None for validation-ranked selection."""
        return self.maximum_epochs if self.early_stopping is None else None

    @property
    def scientific_fingerprint(self) -> str:
        """Return SHA-256 of the scientific settings in canonical UTF-8 JSON."""
        scientific = {
            "common": asdict(self.common),
            "stage": self.spec.stage,
            "model_id": self.spec.model_id,
            "validation_fold": self.spec.validation_fold,
            "input_kind": self.input_kind,
            "margin_percent": self.margin_percent,
            "training_folds": self.training_folds,
            "training_subset": self.training_subset,
            "minimum_epochs": self.minimum_epochs,
            "maximum_epochs": self.maximum_epochs,
            "t_max": self.t_max,
            "early_stopping": asdict(self.early_stopping) if self.early_stopping is not None else None,
            "checkpoint_priority": self.checkpoint_priority,
            "checkpoint_epoch": self.checkpoint_epoch,
            "initialization_id": self.initialization_id,
            "augmentation_id": self.augmentation_id,
        }
        payload = json.dumps(scientific, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
