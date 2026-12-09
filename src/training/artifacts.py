"""Local experiment registry with one atomic publication point per attempt.

Only generations listed in commit.json are authoritative. Published artifacts
are immutable. A status-only commit can reference existing epoch files.
Use a trusted local artifact root on a filesystem that supports flock, atomic
replacement and directory fsync. Hashes detect corruption, not authenticity.
"""

import csv
import fcntl
import hashlib
import io
import json
import os
import re
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset_integrity import CSV_COLUMNS, DEVELOPMENT_SCOPES, SPLIT_CONFIG

from ..data.splits import SliceRecord
from ..evaluation.aggregation import SlicePrediction, aggregate_patients, validate_slice_predictions
from ..evaluation.config import EvaluationConfig
from ..evaluation.metrics import CLASS_ORDER, ClassificationMetrics, classification_metrics
from .checkpoints import (
    CHECKPOINT_SCHEMA, Selection, TrainingProgress, ValidationScore, advance_selection,
    capture_training_state, load_model_state, read_checkpoint, restore_training_state, verify_training_state,
)
from .config import INTEGRATION_COVERAGE, ResolvedRunConfig
from .engine import EpochLearningRates, TrainEpochResult, ValidationEpochResult
from .reproducibility import build_matched_model, training_order


ARTIFACT_SCHEMA = 1
RunStatus = Literal["pending", "running", "interrupted", "failed", "finalizing", "completed"]
_STAGE_DIR = {"integration": "integration", "roi_pilot": "pilots", "primary": "primary", "final": "final"}
_INTEGRATION_EVIDENCE = "integration_evidence.json"
_TRANSITIONS = {
    "pending": {"running"}, "running": {"interrupted", "failed", "finalizing"},
    "interrupted": {"running", "finalizing"}, "failed": {"running", "finalizing"},
    "finalizing": {"interrupted", "failed", "completed"}, "completed": set(),
}
_BASE_FILES = {"config.json", "metadata.json", "history.csv"}
_EPOCH_FILES = {"last.pt", "membership.json"}
_PREDICTIONS = {"slice_predictions.csv", "patient_predictions.json"}
_STATES = {"model", "optimizer", "optimizer_groups", "scheduler", "rng", "learning_rate"}
_HistoryRow = dict[str, int | float | None]


@dataclass(frozen=True)
class EnvironmentProvenance:
    python: str
    pytorch: str
    numpy: str
    device: str
    determinism: Mapping[str, object]
    cuda: str | None = None
    cudnn: str | int | None = None
    gpu_model: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunProvenance:
    dataset_content_sha256: str
    split_candidate_sha256: str
    manifest_sha256: Mapping[str, str]
    preprocessing_sha256: str
    evaluation_sha256: str
    git_commit: str
    environment: EnvironmentProvenance
    dirty_files: tuple[str, ...] = ()
    source_sha256: Mapping[str, str] | None = None
    verification_scope: Literal["development", "remote_development"] = "development"


@dataclass(frozen=True)
class CommitReference:
    generation: str
    epoch: int
    sha256: str


@dataclass(frozen=True)
class SelectedCheckpoint:
    selection: Selection
    sha256: str


@dataclass(frozen=True)
class AttemptState:
    commit: CommitReference
    status: RunStatus
    progress: TrainingProgress
    history: tuple[_HistoryRow, ...]
    selected: SelectedCheckpoint | None

    @property
    def next_epoch(self) -> int:
        return self.progress.completed_epoch + 1

    @property
    def next_epoch_index(self) -> int:
        return self.progress.completed_epoch


@dataclass(frozen=True)
class EpochPlan:
    base: CommitReference
    training: TrainEpochResult
    validation: ValidationEpochResult | None
    progress: TrainingProgress


@dataclass(frozen=True)
class RecoveryOffer:
    corrupted: CommitReference
    verified: CommitReference
    failure: str

    @property
    def lost_epochs(self) -> tuple[int, ...]:
        return tuple(range(self.verified.epoch + 1, self.corrupted.epoch + 1))


@dataclass(frozen=True)
class RestoredTraining:
    state: AttemptState
    model: nn.Module
    optimizer: AdamW
    scheduler: CosineAnnealingLR


@dataclass(frozen=True)
class AttemptArtifacts:
    state: AttemptState
    paths: Mapping[str, Path]
    environment: Mapping[str, object]
    integration_evidence: Mapping[str, object] | None = None


class PersistenceError(RuntimeError):
    """The operation could not verify or publish an authoritative state."""


class WriteConflict(PersistenceError):
    """A writer owns the attempt lock or the plan names a stale commit."""


class IncompatibleAttempt(PersistenceError):
    """The supplied run, dataset, implementation or environment differs."""


@dataclass(frozen=True)
class _FileRef:
    generation: str
    size: int
    sha256: str


@dataclass
class _Snapshot:
    state: AttemptState
    files: dict[str, _FileRef]
    recovery: dict | None
    environment: dict
    integration_evidence: dict | None = None


def _identifier(value: object, field: str, pattern: str = r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}") -> str:
    if type(value) is not str or re.fullmatch(pattern, value) is None:
        raise ValueError(f"Invalid {field}.")
    return value


def _digest(value: object) -> str:
    return _identifier(value, "SHA-256 digest", r"[a-f0-9]{64}")


def _mapping(value: object, fields: set[str]) -> dict:
    if type(value) is not dict or value.keys() != fields:
        raise ValueError(f"Expected schema fields {sorted(fields)}.")
    return value


def _int(value: object, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {field}.")
    return value


def _number(value: object, field: str, limit: float = float("inf")) -> float:
    if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= limit:
        raise ValueError(f"Invalid {field}.")
    return float(value)


def _text(value: object, field: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"Missing {field}.")
    return value


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
            + "\n").encode()


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    output = dict(pairs)
    if len(output) != len(pairs):
        raise ValueError("Duplicate JSON fields.")
    return output


def _read_json(path: Path):
    def invalid(constant):
        raise ValueError(f"Nonfinite JSON value {constant}.")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_json_object, parse_constant=invalid)


def _document(value: object):
    """Normalize dataclass data to its actual JSON representation for exact comparisons."""
    return json.loads(_json_bytes(value))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path(base: Path, *parts: str) -> Path:
    for part in parts:
        if part in ("", ".", "..") or Path(part).name != part:
            raise ValueError("Invalid artifact path component.")
        base = base / part
        if base.is_symlink():
            raise ValueError(f"Artifact paths may not be symlinks: {base.name!r}.")
    return base


def _attempt_path(root: Path, run: ResolvedRunConfig) -> Path:
    return _path(root, _STAGE_DIR[run.spec.stage], _identifier(run.spec.experiment_id, "experiment ID"),
                 _identifier(run.spec.attempt_id, "attempt ID"))


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _create_root(path: Path) -> None:
    if path.is_dir():
        return
    _create_root(path.parent)
    path.mkdir(exist_ok=True)
    _sync_directory(path.parent)


@contextmanager
def _exclusive_file(path: Path, conflict: str) -> Iterator[None]:
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise WriteConflict(conflict) from error
        yield
    finally:
        os.close(descriptor)


def _write_bytes(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _write_checkpoint(path: Path, payload: dict) -> None:
    with path.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())


def _file_reference(generation: str, path: Path) -> _FileRef:
    if not path.is_file():
        raise ValueError(f"Required artifact {path.name} is absent.")
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        return _FileRef(generation, size, hashlib.file_digest(stream, "sha256").hexdigest())


def _publish_commit(path: Path, document: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".commit-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(_json_bytes(document))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def _reference(value: object) -> CommitReference:
    value = _mapping(value, {"generation", "epoch", "sha256"})
    return CommitReference(_identifier(value["generation"], "generation ID", r"[a-f0-9]{32}"),
                           _int(value["epoch"], "commit epoch"), _digest(value["sha256"]))


def _csv_bytes(fields: Sequence[str], rows: Sequence[dict]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def _csv_rows(path: Path, fields: Sequence[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != tuple(fields):
            raise ValueError(f"Invalid CSV schema for {path.name}.")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"Malformed CSV rows in {path.name}.")
        return rows


# All nullable columns are explicit. CSV empty values represent absent validation or selection data.
_HISTORY_FIELDS = {
    "epoch": int, "train_slices": int, "train_loss": float, "train_accuracy": float, "train_macro_f1": float,
    "validation_slices": int, "validation_patients": int, "validation_loss": float,
    "validation_slice_accuracy": float, "validation_slice_macro_f1": float,
    "validation_patient_accuracy": float, "validation_patient_macro_f1": float,
    "learning_rate_used": float, "learning_rate_next": float, "optimizer_updates": int,
    "train_micro_batches": int, "validation_batches": int, "train_seconds": float, "validation_seconds": float,
    "train_peak_gpu_bytes": int, "validation_peak_gpu_bytes": int, "selected_epoch": int, "stale_epochs": int,
    "selected_this_epoch": int, "early_stopping": int,
}
_NULLABLE_HISTORY = {"train_peak_gpu_bytes", "selected_epoch"} | {
    name for name in _HISTORY_FIELDS if name.startswith("validation_")
}
_SLICE_FIELDS = ("sample_id", "patient_id", "true_class", "predicted_class",
                 "p_meningioma", "p_glioma", "p_pituitary_tumor", "model", "split", "fold")


def _history(path: Path, run: ResolvedRunConfig) -> tuple[tuple[_HistoryRow, ...], TrainingProgress]:
    rows = []
    progress = TrainingProgress()
    rate = run.common.optimizer.learning_rate
    for cells in _csv_rows(path, tuple(_HISTORY_FIELDS)):
        row = {}
        for field, converter in _HISTORY_FIELDS.items():
            value = cells[field]
            if value == "" and field in _NULLABLE_HISTORY:
                row[field] = None
            else:
                number = converter(value)
                row[field] = (_int(number, field) if converter is int else
                              _number(number, field, 1 if field.endswith(("accuracy", "f1")) else float("inf")))
        if row["learning_rate_used"] != rate or not row["learning_rate_next"]:
            raise ValueError("Inconsistent history learning rates.")
        rate = row["learning_rate_next"]
        validation_fields = [value for key, value in row.items()
                             if key.startswith("validation_") and key != "validation_peak_gpu_bytes"]
        has_validation = run.spec.validation_fold is not None
        if ((has_validation and None in validation_fields)
                or (not has_validation and (any(v is not None for v in validation_fields)
                                            or row["validation_peak_gpu_bytes"] is not None))):
            raise ValueError("Inconsistent validation data in epoch history.")
        score = (ValidationScore(row["validation_patient_macro_f1"], row["validation_loss"])
                 if has_validation else None)
        progress = advance_selection(run, progress, row["epoch"], score)
        selected_epoch = progress.selected.epoch if progress.selected else None
        if (row["selected_epoch"] != selected_epoch or row["stale_epochs"] != progress.stale_epochs
                or row["selected_this_epoch"] != int(selected_epoch == row["epoch"])
                or row["early_stopping"] != int(progress.termination == "early_stopping")):
            raise ValueError("History selection or patience data disagree with the approved policy.")
        rows.append(row)
    return tuple(rows), progress


def _metric_details(result: ClassificationMetrics) -> dict:
    return {
        "accuracy": result.accuracy, "macro_f1": result.macro_f1,
        "per_class": [asdict(metric) for metric in result.per_class],
        "confusion_counts": result.confusion_counts.tolist(),
        "confusion_row_percentages": result.confusion_row_percentages.tolist(),
    }


def _config_record(run: ResolvedRunConfig) -> dict:
    return _document({
        "resolved": asdict(run), "scientific_fingerprint": run.scientific_fingerprint,
        "input_kind": run.input_kind, "pooling": "aap" if run.spec.model_id.endswith("1") else "spp",
        "margin_percent": run.margin_percent, "initialization_id": run.initialization_id,
        "augmentation_id": run.augmentation_id, "t_max": run.t_max,
    })


def _membership(run: ResolvedRunConfig, records: Sequence[SliceRecord], *, validation: bool) -> list[dict]:
    folds = (run.spec.validation_fold,) if validation else run.training_folds
    assignments = {}
    seen = set()
    for row in records:
        if (not isinstance(row, SliceRecord) or row.split != "development" or row.fold not in folds
                or row.fold is None or row.tumor_class not in CLASS_ORDER or type(row.shape) is not tuple
                or len(row.shape) != 2 or any(type(dimension) is not int or dimension < 1 for dimension in row.shape)):
            raise ValueError("Declared membership must consist of eligible development slices.")
        sample_id, patient = _text(row.sample_id, "sample ID"), _text(row.patient_id, "patient ID")
        assignment = (row.fold, row.tumor_class)
        if sample_id in seen or assignments.setdefault(patient, assignment) != assignment:
            raise ValueError(f"Duplicate sample or inconsistent patient assignment for {sample_id!r}.")
        seen.add(sample_id)
    return _document([asdict(row) for row in records])


def _environment(value: object) -> dict:
    value = _mapping(value, set(EnvironmentProvenance.__dataclass_fields__))
    for field in ("python", "pytorch", "numpy"):
        _text(value[field], field)
    _identifier(value["device"], "environment device", r"cpu|cuda(?::[0-9]+)?")
    if type(value["determinism"]) is not dict or not value["determinism"]:
        raise ValueError("Environment provenance requires recorded determinism settings.")
    for field in ("cuda", "gpu_model"):
        if value[field] is not None:
            _text(value[field], field)
    if value["cudnn"] is not None and type(value["cudnn"]) not in (str, int):
        raise ValueError("Invalid cuDNN version.")
    if type(value["warnings"]) is not list or any(type(warning) is not str for warning in value["warnings"]):
        raise ValueError("Invalid runtime warnings.")
    return value


def _provenance_record(provenance: RunProvenance, evaluation: EvaluationConfig) -> tuple[dict, dict]:
    value = _document(asdict(provenance))
    environment = _environment(value.pop("environment"))
    for name in ("dataset_content_sha256", "split_candidate_sha256", "preprocessing_sha256", "evaluation_sha256"):
        _digest(value[name])
    hashes = value["manifest_sha256"]
    required = {*CSV_COLUMNS, SPLIT_CONFIG}
    if type(hashes) is not dict or not required <= hashes.keys() <= required | {"dataset_integrity.json"}:
        raise ValueError("Require hashes for the accepted patient, slice and split configuration manifests.")
    for digest in hashes.values():
        _digest(digest)
    _identifier(value["git_commit"], "Git commit", r"[a-f0-9]{40}|[a-f0-9]{64}")
    source = value["source_sha256"] or {}
    if type(source) is not dict or type(value["dirty_files"]) is not list:
        raise ValueError("Invalid source fingerprint or dirty-file metadata.")
    for digest in source.values():
        _digest(digest)
    if not set(value["dirty_files"]) <= source.keys():
        raise ValueError("Dirty implementation files require source fingerprints as well as a Git commit.")
    if value["verification_scope"] not in DEVELOPMENT_SCOPES or value["evaluation_sha256"] != evaluation.sha256:
        raise ValueError("Require development provenance and the matching evaluation configuration.")
    return value, environment


class ExperimentRegistry:
    """Open or create attempts beneath an explicitly authorized local artifact root."""

    def __init__(self, root: str | Path, *, synthetic: bool = False):
        self.root = Path(root).resolve()
        self.synthetic = synthetic
        if synthetic:
            self.root = _path(self.root, "_synthetic")

    def attempt_path(self, run: ResolvedRunConfig) -> Path:
        return _attempt_path(self.root, run)

    @contextmanager
    def execution_lock(self) -> Iterator[None]:
        """Exclude cooperating runners using this local artifact root."""
        _create_root(self.root)
        with _exclusive_file(_path(self.root, ".runner.lock"), "Another runner owns this artifact root."):
            yield

    def create(
        self, run: ResolvedRunConfig, provenance: RunProvenance, training_records: Sequence[SliceRecord],
        validation_records: Sequence[SliceRecord], *, evaluation: EvaluationConfig,
    ) -> "ExperimentAttempt":
        attempt = ExperimentAttempt(self.root, run, provenance, training_records, validation_records, evaluation,
                                    synthetic=self.synthetic)
        _create_root(self.root)
        parent = self.root
        for segment in (_STAGE_DIR[run.spec.stage], run.spec.experiment_id):
            child = _path(parent, segment)
            child.mkdir(exist_ok=True)
            _sync_directory(parent)
            parent = child
        try:
            attempt.path.mkdir()
        except FileExistsError as error:
            raise WriteConflict("Attempt already exists. Open that attempt or choose a new attempt ID.") from error
        _sync_directory(parent)
        _path(attempt.path, "generations").mkdir()
        _sync_directory(attempt.path)
        with attempt._writer():
            attempt._commit({"schema": ARTIFACT_SCHEMA, "commits": [], "recoveries": []}, {}, "pending",
                            TrainingProgress(), {}, {
                                "config.json": _json_bytes(attempt._config),
                                "metadata.json": _json_bytes({"created_at": _now(), **attempt._metadata,
                                                             "environment": attempt._environment}),
                                "history.csv": _csv_bytes(tuple(_HISTORY_FIELDS), []),
                            })
        return attempt

    def open(
        self, run: ResolvedRunConfig, provenance: RunProvenance, training_records: Sequence[SliceRecord],
        validation_records: Sequence[SliceRecord], *, evaluation: EvaluationConfig,
        environment_approval: str | None = None,
    ) -> "ExperimentAttempt":
        """Open an existing attempt. Read-time verification also supports diagnosing corruption."""
        attempt = ExperimentAttempt(self.root, run, provenance, training_records, validation_records,
                                    evaluation, environment_approval, synthetic=self.synthetic)
        if not attempt.path.is_dir():
            raise PersistenceError("Unknown attempt.")
        return attempt

    def inspect_saved(
        self, run: ResolvedRunConfig, *, evaluation: EvaluationConfig,
    ) -> AttemptArtifacts | RecoveryOffer:
        """Inspect committed artifacts using their stored bindings, with no live cohort check."""
        attempt = self._open_saved(run, evaluation)
        try:
            return attempt.inspect_artifacts()
        except IncompatibleAttempt:
            raise
        except PersistenceError:
            recovery = attempt.recovery_offer()
            if recovery is None:
                raise
            return recovery

    def _open_saved(self, run: ResolvedRunConfig, evaluation: EvaluationConfig) -> "ExperimentAttempt":
        path = self.attempt_path(run)
        if not path.is_dir():
            raise PersistenceError("Unknown attempt.")
        _, commits = _read_head(path)
        try:
            metadata = _stored_metadata(path, commits)
            environment = _environment(metadata["environment"])
            provenance = RunProvenance(environment=EnvironmentProvenance(**environment), **metadata["provenance"])

            def records(key: str) -> tuple[SliceRecord, ...]:
                return tuple(SliceRecord(**{**row, "shape": tuple(row["shape"])}) for row in metadata[key])

            return self.open(run, provenance, records("declared_training"), records("declared_validation"),
                             evaluation=evaluation)
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise PersistenceError(f"Cannot inspect stored attempt bindings. {error}") from error


def _generation_document(path: Path, commit: CommitReference) -> dict:
    index = _path(path, "generations", commit.generation, "generation.json")
    if _file_reference(commit.generation, index).sha256 != commit.sha256:
        raise ValueError("Generation manifest SHA-256 mismatch.")
    return _read_json(index)


def _stored_metadata(path: Path, commits: Sequence[CommitReference]) -> dict:
    """Verify immutable creation metadata against a published generation manifest."""
    origin = commits[0].generation
    metadata_path = _path(path, "generations", origin, "metadata.json")
    reference = asdict(_file_reference(origin, metadata_path))
    # The current manifest is sufficient. If it is damaged, a predecessor can
    # supply the binding while normal snapshot verification evaluates recovery.
    for commit in reversed(commits):
        try:
            document = _generation_document(path, commit)
            if document["files"]["metadata.json"] == reference:
                return _read_json(metadata_path)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    raise ValueError("Creation metadata has no verified committed reference.")


def _read_head(path: Path) -> tuple[dict, list[CommitReference]]:
    try:
        head = _mapping(_read_json(_path(path, "commit.json")), {"schema", "commits", "recoveries"})
        if (type(head["schema"]) is not int or head["schema"] != ARTIFACT_SCHEMA
                or type(head["commits"]) is not list or not head["commits"]
                or type(head["recoveries"]) is not list):
            raise ValueError("Invalid authoritative commit index.")
        commits = [_reference(row) for row in head["commits"]]
        epochs = [ref.epoch for ref in commits]
        if (len({ref.generation for ref in commits}) != len(commits) or epochs[0] != 0
                or any(current - previous not in (0, 1) for previous, current in zip(epochs, epochs[1:]))):
            raise ValueError("Invalid committed generation sequence.")
        return head, commits
    except (OSError, ValueError, TypeError) as error:
        raise PersistenceError(f"Cannot read the authoritative commit index. {error}") from error


class ExperimentAttempt:
    """Verify, publish and resume one versioned attempt. Create through ExperimentRegistry."""

    def __init__(
        self, root: Path, run: ResolvedRunConfig, provenance: RunProvenance, train: Sequence[SliceRecord],
        validation: Sequence[SliceRecord], evaluation: EvaluationConfig, environment_approval: str | None = None,
        *, synthetic: bool = False,
    ):
        self.run = run
        self.evaluation = evaluation
        self.path = _attempt_path(root, run)
        self._training, self._validation = tuple(train), tuple(validation)
        if (run.common.verification_scope != "development" or not self._training
                or bool(self._validation) != (run.spec.validation_fold is not None)):
            raise ValueError("Declared cohorts must match the resolved development run.")
        train_rows = _membership(run, self._training, validation=False)
        val_rows = _membership(run, self._validation, validation=True)
        train_patients = {row.patient_id for row in self._training}
        val_patients = {row.patient_id for row in self._validation}
        if (train_patients & val_patients
                or {row.sample_id for row in self._training} & {row.sample_id for row in self._validation}):
            raise ValueError("Declared training and validation cohorts overlap.")
        provenance_dict, self._environment = _provenance_record(provenance, evaluation)
        if provenance.verification_scope == "remote_development" and (
            run.spec.stage != "integration" or synthetic or "dataset_integrity.json" not in provenance.manifest_sha256
        ):
            raise ValueError("Remote development provenance requires a production integration attempt and baseline digest.")
        self._approval = _text(environment_approval, "environment approval") if environment_approval is not None else None
        self._config = _config_record(run)
        self._binding = {
            "experiment_id": run.spec.experiment_id, "attempt_id": run.spec.attempt_id,
            "model_id": run.spec.model_id, "scientific_fingerprint": run.scientific_fingerprint,
            "provenance": provenance_dict,
        }
        self._integration = run.spec.stage == "integration"
        self._integration_commit_timing: tuple[CommitReference, float] | None = None
        if self._integration:
            counts = ((len(train_rows), len(train_patients)), (len(val_rows), len(val_patients)))
            if not synthetic and counts != INTEGRATION_COVERAGE:
                raise ValueError("Production integration requires the full accepted training and validation coverage.")
            if synthetic and self._environment["device"] != "cpu":
                raise ValueError("Synthetic integration artifacts require a CPU fixture.")
            self._binding.update(stage="integration", synthetic=synthetic)
        self._metadata = {
            "artifact_schema": ARTIFACT_SCHEMA, "checkpoint_schema": CHECKPOINT_SCHEMA, **self._binding,
            "declared_training": train_rows, "declared_validation": val_rows,
        }

    @contextmanager
    def _writer(self) -> Iterator[None]:
        with _exclusive_file(_path(self.path, ".writer.lock"), "Another writer is publishing to this attempt."):
            yield

    def _head(self) -> tuple[dict, list[CommitReference]]:
        return _read_head(self.path)

    def _file(self, ref: _FileRef, name: str) -> Path:
        return _path(self.path, "generations", ref.generation, name)

    def _snapshot(self, commits: Sequence[CommitReference]) -> _Snapshot:
        try:
            return self._verify(commits)
        except (OSError, ValueError, TypeError, KeyError, OverflowError, csv.Error) as error:
            raise PersistenceError(f"Generation {commits[-1].generation} failed verification. {error}") from error

    def _verify(self, commits: Sequence[CommitReference]) -> _Snapshot:
        current = commits[-1]
        manifest = _mapping(_generation_document(self.path, current),
                            {"schema", "generation", "parent", "status", "progress", "files",
                             "updated_at", "event", "writer_environment", "environment_review"})
        parent = asdict(commits[-2]) if len(commits) > 1 else None
        status = manifest["status"]
        if (type(manifest["schema"]) is not int or manifest["schema"] != ARTIFACT_SCHEMA
                or manifest["generation"] != current.generation or manifest["parent"] != parent
                or status not in _TRANSITIONS):
            raise ValueError("Inconsistent generation schema, parent or status.")
        _text(manifest["updated_at"], "generation timestamp")
        _environment(manifest["writer_environment"])
        committed_progress = _mapping(manifest["progress"], set(TrainingProgress.__dataclass_fields__))
        expected_files = set(_BASE_FILES)
        if current.epoch:
            expected_files |= _EPOCH_FILES
        if committed_progress["selected"] is not None:
            expected_files.add("best.pt")
        if status == "completed":
            expected_files.add("final_metrics.json")
            if self._validation:
                expected_files |= _PREDICTIONS
        if self._integration:
            expected_files.add(_INTEGRATION_EVIDENCE)
        raw_files = _mapping(manifest["files"], expected_files)
        allowed = {ref.generation for ref in commits}
        files = {}
        for name, value in raw_files.items():
            value = _mapping(value, {"generation", "size", "sha256"})
            ref = _FileRef(_identifier(value["generation"], "artifact generation", r"[a-f0-9]{32}"),
                           _int(value["size"], "artifact size"), _digest(value["sha256"]))
            if ref.generation not in allowed or _file_reference(ref.generation, self._file(ref, name)) != ref:
                raise ValueError(f"Integrity mismatch or unpublished reference for {name}.")
            files[name] = ref
        metadata = _mapping(_read_json(self._file(files["metadata.json"], "metadata.json")),
                            {"created_at", "environment", *self._metadata})
        _text(metadata.pop("created_at"), "creation timestamp")
        environment = _environment(metadata.pop("environment"))
        if metadata != self._metadata or _read_json(self._file(files["config.json"], "config.json")) != self._config:
            raise IncompatibleAttempt("Run identity, scientific configuration, membership or provenance differs.")
        history, progress = _history(self._file(files["history.csv"], "history.csv"), self.run)
        if (current.epoch != len(history) or committed_progress != asdict(progress)
                or (status == "pending" and current.epoch)
                or (status in {"finalizing", "completed"} and (not progress.termination or not progress.selected))):
            raise ValueError("History, epoch, status and selection disagree.")
        expected_patients = len({row.patient_id for row in self._validation})
        for row in history:
            self._check_epoch_counts(row["train_slices"], row["optimizer_updates"], row["train_micro_batches"],
                                     row["validation_batches"])
            if self._validation and (row["validation_slices"], row["validation_patients"]) != (
                len(self._validation), expected_patients
            ):
                raise ValueError("History validation counts disagree with declared membership.")

        selected = None
        if progress.selected is not None:
            ref = files["best.pt"]
            self._read_selected(ref, progress.selected, history[progress.selected.epoch - 1])
            selected = SelectedCheckpoint(progress.selected, ref.sha256)
        recovery = None
        if current.epoch:
            recovery = self._read_recovery(files, history, progress)
            environment = _environment(recovery["environment"])
        state = AttemptState(current, status, progress, history, selected)
        if status == "completed":
            self._verify_final_files(files, state)
        integration_evidence = None
        if self._integration:
            integration_evidence = _read_json(self._file(files[_INTEGRATION_EVIDENCE], _INTEGRATION_EVIDENCE))
            expected = self._integration_document(
                files, status, history, current.generation, commits[:-1], manifest["writer_environment"],
                integration_evidence["observations"], manifest["event"], manifest["environment_review"],
            )
            if integration_evidence != expected:
                raise ValueError("Integration evidence disagrees with the committed attempt.")
        return _Snapshot(state, files, recovery, environment, integration_evidence)

    def _read_selected(self, ref: _FileRef, selection: Selection, row: _HistoryRow) -> dict:
        saved = _mapping(read_checkpoint(self._file(ref, "best.pt")),
                         {"schema", "role", "binding", "selection", "policy", "model", "validation", "environment"})
        if (saved["role"] != "selected" or saved["binding"] != self._binding
                or saved["selection"] != asdict(selection) or saved["policy"] != self.run.checkpoint_priority
                or saved["validation"] != self._validation_summary(row)
                or not isinstance(saved["model"], dict) or not saved["model"]):
            raise ValueError("Selected checkpoint identity or policy disagrees with the committed selection.")
        _environment(saved["environment"])
        return saved

    def _actual_membership(self, epoch: int) -> dict:
        ordered = training_order(self._training, self.run, epoch_index=epoch - 1)
        return {
            "epoch": epoch, "training_samples": [row.sample_id for row in ordered],
            "training_patients": list(dict.fromkeys(row.patient_id for row in ordered)),
            "validation_samples": [row.sample_id for row in self._validation],
            "validation_patients": list(dict.fromkeys(row.patient_id for row in self._validation)),
        }

    def _read_recovery(
        self, files: dict[str, _FileRef], history: tuple[_HistoryRow, ...], progress: TrainingProgress,
    ) -> dict:
        saved = _mapping(read_checkpoint(self._file(files["last.pt"], "last.pt")),
                         {"schema", "role", "binding", "environment", "progress", "next_epoch", "selected_ref",
                          "history_position", "history_sha256", "membership_sha256", "state"})
        state = _mapping(saved["state"], _STATES)
        best = files.get("best.pt")
        epoch = progress.completed_epoch
        if (saved["role"] != "recovery" or saved["binding"] != self._binding
                or saved["progress"] != asdict(progress) or saved["next_epoch"] != epoch + 1
                or saved["selected_ref"] != (asdict(best) if best is not None else None)
                or saved["history_position"] != epoch or saved["history_sha256"] != files["history.csv"].sha256
                or saved["membership_sha256"] != files["membership.json"].sha256
                or state["learning_rate"] != history[-1]["learning_rate_next"]):
            raise ValueError("Recovery checkpoint disagrees with the committed history or selected checkpoint.")
        actual = _read_json(self._file(files["membership.json"], "membership.json"))
        if actual != self._actual_membership(epoch):
            raise ValueError("Committed membership disagrees with the accepted development cohort.")
        verify_training_state(self.run, state, completed_epoch=epoch)
        return saved

    def _review_environment(self, snapshot: _Snapshot) -> dict | None:
        changed = {key: {"saved": old, "current": self._environment[key]}
                   for key, old in snapshot.environment.items()
                   if key != "warnings" and old != self._environment[key]}
        if not changed:
            return None
        if self._approval is None:
            raise IncompatibleAttempt(f"Environment differs and requires explicit review and approval. {changed}")
        return {"approval": self._approval, "changes": changed}

    def inspect(self) -> AttemptState:
        _, commits = self._head()
        return self._snapshot(commits).state

    def artifact_path(self, name: str) -> Path:
        """Return the read-only path of a verified logical artifact in the current generation."""
        _, commits = self._head()
        saved = self._snapshot(commits)
        if name not in saved.files:
            raise PersistenceError(f"Unknown or unavailable logical artifact {name!r}.")
        return self._file(saved.files[name], name)

    def inspect_artifacts(self) -> AttemptArtifacts:
        """Read state, checkpoint environment and logical paths from one verified generation."""
        _, commits = self._head()
        saved = self._snapshot(commits)
        return AttemptArtifacts(saved.state, {name: self._file(ref, name) for name, ref in saved.files.items()},
                                saved.environment, saved.integration_evidence)

    def check_resume_environment(self, recovery: RecoveryOffer | None = None) -> None:
        """Require any environment approval before mutating a stored resume boundary."""
        _, commits = self._head()
        if recovery is not None:
            if self._recovery_offer(commits) != recovery:
                raise WriteConflict("Recovery offer no longer matches the committed attempt.")
            commits = commits[:commits.index(recovery.verified) + 1]
        self._review_environment(self._snapshot(commits))

    def record_runtime_warnings(self, messages: Sequence[str]) -> None:
        """Carry observed warnings into future publications from this writer."""
        self._environment["warnings"] = list(dict.fromkeys([*self._environment["warnings"], *messages]))

    @staticmethod
    def _integration_event(generation: str, epoch: int, status: str, event: dict, review: dict | None) -> dict:
        return {"generation": generation, "epoch": epoch, "status": status,
                "reason": event.get("reason"), "environment_review": review}

    def _integration_document(
        self, files: dict[str, _FileRef], status: str, history: tuple[_HistoryRow, ...],
        generation: str, parents: Sequence[CommitReference], environment: dict,
        observations: dict, event: dict, review: dict | None,
    ) -> dict:
        observations = _mapping(observations, {"epochs", "lifecycle"})
        epochs, lifecycle = observations["epochs"], observations["lifecycle"]
        completed = len(history)
        generations = {ref.generation: ref.epoch for ref in parents}
        generations[generation] = completed
        first_for_epoch = {}
        for saved_generation, epoch in generations.items():
            first_for_epoch.setdefault(epoch, saved_generation)
        if type(epochs) is not list or len(epochs) != completed or type(lifecycle) is not list:
            raise ValueError("Integration observations must match the committed epoch count.")
        if (event or review is not None) and (not lifecycle or lifecycle[-1] != self._integration_event(
            generation, completed, status, event, review,
        )):
            raise ValueError("Integration lifecycle observations disagree with the commit.")
        for entry in lifecycle:
            _mapping(entry, {"generation", "epoch", "status", "reason", "environment_review"})
            if (entry["generation"] not in generations or entry["epoch"] != generations[entry["generation"]]
                    or entry["status"] not in _TRANSITIONS):
                raise ValueError("Invalid integration lifecycle evidence.")

        coverage, resources = [], []
        missing = []
        for epoch, (row, observed) in enumerate(zip(history, epochs, strict=True), start=1):
            _mapping(observed, {"generation", "device", "gpu_model", "train", "validation", "commit_seconds",
                                "epoch_artifact_bytes", "recovery_checkpoint"})
            if observed["generation"] != first_for_epoch[epoch]:
                raise ValueError("Integration measurements reference a different epoch commit.")
            device = _text(observed["device"], "integration measurement device")
            if device != "cpu" and not re.fullmatch(r"cuda:\d+", device):
                raise ValueError("Invalid integration measurement device.")
            gpu_model = observed["gpu_model"]
            if gpu_model is not None:
                _text(gpu_model, "integration measurement GPU model")
                if device == "cpu":
                    raise ValueError("CPU integration measurements cannot identify a GPU.")
            epoch_bytes = _int(observed["epoch_artifact_bytes"], "epoch artifact bytes", minimum=1)
            checkpoint = _mapping(observed["recovery_checkpoint"], {"generation", "sha256", "size"})
            _digest(checkpoint["sha256"])
            if (checkpoint["generation"] != observed["generation"] or _int(checkpoint["size"], "checkpoint size", 1)
                    > epoch_bytes or epoch == completed and checkpoint != asdict(files["last.pt"])):
                raise ValueError("Integration recovery reference disagrees with the committed epoch.")
            if epoch == completed and epoch_bytes != sum(
                ref.size for name, ref in files.items()
                if name != _INTEGRATION_EVIDENCE and ref.generation == observed["generation"]
            ):
                raise ValueError("Integration artifact sizes disagree with the latest epoch payloads.")
            if observed["commit_seconds"] is not None:
                _number(observed["commit_seconds"], "commit duration")
            else:
                missing.append(f"epoch {epoch} commit_seconds")
            measurement = {"epoch": epoch, "device": device, "gpu_model": gpu_model,
                           "commit_seconds": observed["commit_seconds"], "epoch_artifact_bytes": epoch_bytes}
            for phase in ("train", "validation"):
                seconds = row[f"{phase}_seconds"]
                peak = row[f"{phase}_peak_gpu_bytes"]
                phase_data = observed[phase]
                fields = {"data_loading_seconds", "peak_reserved_gpu_bytes", "gpu_total_bytes",
                          "process_lifetime_peak_rss_bytes"}
                phase_data = _mapping(phase_data, fields) if phase_data is not None else dict.fromkeys(fields)
                for key in sorted(fields):
                    value = phase_data[key]
                    if value is None:
                        missing.append(f"epoch {epoch} {phase} {key}")
                    elif key == "data_loading_seconds":
                        _number(value, key, seconds)
                    else:
                        _int(value, key)
                reserved, capacity = phase_data["peak_reserved_gpu_bytes"], phase_data["gpu_total_bytes"]
                if (device == "cpu" and any(value is not None for value in (peak, reserved, capacity))
                        or peak is not None and reserved is not None and peak > reserved
                        or reserved is not None and capacity is not None and reserved > capacity):
                    raise ValueError("Inconsistent integration GPU measurements.")
                if peak is None:
                    missing.append(f"epoch {epoch} {phase} peak_allocated_gpu_bytes")
                if not seconds:
                    missing.append(f"epoch {epoch} {phase} slices_per_second")
                measurement[phase] = {**phase_data, "duration_seconds": seconds, "peak_allocated_gpu_bytes": peak,
                                      "slices_per_second": row[f"{phase}_slices"] / seconds if seconds else None}
            resources.append(measurement)
            coverage.append({**self._actual_membership(epoch), "optimizer_updates": row["optimizer_updates"],
                             "train_micro_batches": row["train_micro_batches"],
                             "validation_batches": row["validation_batches"], "scheduler_advancements": epoch})

        references = {name: asdict(ref) for name, ref in files.items() if name != _INTEGRATION_EVIDENCE}
        source = self._binding["provenance"]["source_sha256"]
        return {
            "schema": 1, "protocol_version": "1.0", "purpose": "technical_attempt",
            "identity": self._binding, "validation_fold": self.run.spec.validation_fold,
            "roi_margin_percent": self.run.margin_percent, "status": status, "generation": generation,
            "committed_predecessors": [asdict(ref) for ref in parents],
            "implementation_sha256": hashlib.sha256(_json_bytes(source)).hexdigest() if source else None,
            "runtime_environment": environment, "completed_epochs": completed,
            "expected_membership": {
                split: {"samples": [row.sample_id for row in records],
                        "patients": list(dict.fromkeys(row.patient_id for row in records))}
                for split, records in (("training", self._training), ("validation", self._validation))
            },
            "coverage": coverage, "patient_separation_verified": True,
            "physical_batch_limits": {"training": self.run.common.batching.max_training_micro_batch_size,
                                      "validation": self.run.common.batching.max_validation_batch_size},
            "scope": "synthetic_cpu" if self._binding["synthetic"] else self._binding["provenance"]["verification_scope"],
            "resources": resources, "observations": observations, "missing_measurements": missing,
            "remote_backup_seconds": None, "artifact_references": references,
            "referenced_artifact_bytes": sum(ref["size"] for ref in references.values()),
            "terminal_selected_epoch": history[-1]["selected_epoch"] if history else None,
            "finalization_verified": status == "completed",
            "outstanding": (["real-data GPU validation"] if self._binding["synthetic"] else [])
            + ["remote recovery and backup verification", "trusted campaign-level evidence"],
        }

    def _commit(
        self, head: dict, previous_files: dict[str, _FileRef], status: RunStatus, progress: TrainingProgress,
        event: dict, artifacts: dict[str, bytes | dict], *,
        environment_review: dict | None = None, recovery: dict | None = None,
        integration_epoch: dict | None = None,
    ) -> AttemptState:
        generation_id = uuid4().hex
        generation = _path(self.path, "generations", generation_id)
        generation.mkdir()
        files = dict(previous_files)
        for name, payload in artifacts.items():
            if isinstance(payload, bytes):
                files[name] = _FileRef(generation_id, len(payload), hashlib.sha256(payload).hexdigest())
            else:
                path = _path(generation, name)
                _write_checkpoint(path, payload)
                files[name] = _file_reference(generation_id, path)
        if recovery is not None:
            best = files.get("best.pt")
            recovery.update(
                selected_ref=asdict(best) if best is not None else None,
                history_sha256=files["history.csv"].sha256, membership_sha256=files["membership.json"].sha256,
            )
            path = _path(generation, "last.pt")
            _write_checkpoint(path, recovery)
            files["last.pt"] = _file_reference(generation_id, path)
        for name, payload in artifacts.items():
            if isinstance(payload, bytes):
                _write_bytes(_path(generation, name), payload)
        parents = [_reference(row) for row in head["commits"]]
        if self._integration:
            prior = previous_files.get(_INTEGRATION_EVIDENCE)
            observations = (_read_json(self._file(prior, _INTEGRATION_EVIDENCE))["observations"] if prior
                            else {"epochs": [], "lifecycle": []})
            if integration_epoch is not None:
                observations["epochs"].append({
                    "generation": generation_id, **integration_epoch,
                    "epoch_artifact_bytes": sum(ref.size for ref in files.values() if ref.generation == generation_id),
                    "recovery_checkpoint": asdict(files["last.pt"]),
                })
            if self._integration_commit_timing is not None:
                ref, seconds = self._integration_commit_timing
                if ref.epoch <= len(observations["epochs"]):
                    observed = observations["epochs"][ref.epoch - 1]
                    if observed["generation"] == ref.generation:
                        observed["commit_seconds"] = seconds
            if event or environment_review is not None:
                observations["lifecycle"].append(self._integration_event(
                    generation_id, progress.completed_epoch, status, event, environment_review,
                ))
            history, _ = _history(self._file(files["history.csv"], "history.csv"), self.run)
            evidence = self._integration_document(files, status, history, generation_id, parents,
                                                  self._environment, observations, event, environment_review)
            path = _path(generation, _INTEGRATION_EVIDENCE)
            _write_bytes(path, _json_bytes(evidence))
            files[_INTEGRATION_EVIDENCE] = _file_reference(generation_id, path)
        manifest = {
            "schema": ARTIFACT_SCHEMA, "generation": generation_id,
            "parent": head["commits"][-1] if head["commits"] else None,
            "files": {name: asdict(ref) for name, ref in files.items()}, "progress": asdict(progress),
            "status": status, "updated_at": _now(), "event": event, "writer_environment": self._environment,
            "environment_review": environment_review,
        }
        path = _path(generation, "generation.json")
        _write_bytes(path, _json_bytes(manifest))
        _sync_directory(generation)
        _sync_directory(generation.parent)

        ref = CommitReference(generation_id, progress.completed_epoch, _file_reference(generation_id, path).sha256)
        commits = [*parents, ref]
        verified = self._snapshot(commits)
        _publish_commit(_path(self.path, "commit.json"), {**head, "commits": [asdict(row) for row in commits]})
        self._integration_commit_timing = None
        return verified.state

    def transition(self, status: RunStatus, *, reason: str | None = None) -> AttemptState:
        """Publish a lifecycle transition. Completion is reserved for finalize()."""
        with self._writer():
            head, commits = self._head()
            saved = self._snapshot(commits)
            state = saved.state
            if (status == "completed" or status not in _TRANSITIONS[state.status]
                    or (status == "finalizing" and not state.progress.termination)
                    or (status == "running" and state.progress.termination)):
                raise PersistenceError(f"Invalid attempt transition {state.status!r} to {status!r}.")
            if status in {"failed", "interrupted"}:
                _text(reason, "failure or interruption reason")
            return self._commit(head, saved.files, status, state.progress, {"reason": reason}, {},
                                environment_review=self._review_environment(saved))

    def _validation_metrics(self, result: ValidationEpochResult, epoch: int) -> tuple:
        if result.run != self.run or result.epoch_number != epoch or not self._validation:
            raise ValueError("Validation result belongs to a different attempt, epoch or cohort.")
        model = self.run.spec.model_id
        slices = validate_slice_predictions(result.slice_predictions, self._validation, model=model,
                                            config=self.evaluation)
        patients = aggregate_patients(slices, self._validation, model=model, config=self.evaluation)
        if ((result.slice_count, result.patient_count) != (len(slices), len(patients))
                or patients != result.patient_predictions):
            raise ValueError("Validation patient predictions or counts disagree with verified slices.")
        scores = self._scores(slices, patients, result.mean_cross_entropy)
        if (scores["slice"] != _metric_details(result.slice_metrics)
                or scores["patient"] != _metric_details(result.patient_metrics)):
            raise ValueError("Validation classification metrics disagree with verified predictions.")
        return slices, patients, scores

    @staticmethod
    def _scores(slices: Sequence, patients: Sequence, loss: float) -> dict:
        def score(rows):
            return _metric_details(classification_metrics([row.true_class for row in rows],
                                                          [row.predicted_class for row in rows]))
        return {"slice_count": len(slices), "patient_count": len(patients),
                "mean_cross_entropy": _number(loss, "validation loss"),
                "slice": score(slices), "patient": score(patients)}

    def _planned_progress(
        self, state: AttemptState, train: TrainEpochResult, validation: ValidationEpochResult | None,
    ) -> TrainingProgress:
        if state.status != "running" or train.run != self.run or train.epoch_number != state.next_epoch:
            raise PersistenceError("An epoch plan requires the next completed training result for this running attempt.")
        epoch = train.epoch_number
        member = self._actual_membership(epoch)
        if (train.slice_count != len(self._training) or list(train.sample_ids) != member["training_samples"]
                or list(train.patient_ids) != member["training_patients"]):
            raise ValueError("Consumed training membership disagrees with the accepted epoch order.")
        self._check_epoch_counts(train.slice_count, train.optimizer_updates, train.micro_batch_count,
                                 validation.physical_batch_count if validation is not None else None)
        if (validation is None) != (not self._validation):
            raise ValueError("Validation is required only for runs with a held-out development fold.")
        score = None
        if validation is not None:
            self._validation_metrics(validation, epoch)
            score = ValidationScore(validation.patient_metrics.macro_f1, validation.mean_cross_entropy)
        return advance_selection(self.run, state.progress, epoch, score)

    def _check_epoch_counts(
        self, slices: int, updates: int, batches: int, validation_batches: int | None,
    ) -> None:
        settings = self.run.common.batching
        expected_updates = (slices + settings.effective_batch_size - 1) // settings.effective_batch_size
        if (slices != len(self._training) or updates != expected_updates
                or not max(updates, (slices + settings.max_training_micro_batch_size - 1)
                           // settings.max_training_micro_batch_size) <= batches <= slices):
            raise ValueError("Invalid training slice, update or physical batch count.")
        if validation_batches is not None:
            count = len(self._validation)
            minimum = (count + settings.max_validation_batch_size - 1) // settings.max_validation_batch_size
            if not max(1, minimum) <= validation_batches <= count:
                raise ValueError("Invalid validation physical batch count.")

    def plan_epoch(self, training: TrainEpochResult, validation: ValidationEpochResult | None = None) -> EpochPlan:
        """Verify results and compute the selection and stopping decision before the scheduler step."""
        _, commits = self._head()
        saved = self._snapshot(commits)
        self._review_environment(saved)
        return EpochPlan(saved.state.commit, training, validation,
                         self._planned_progress(saved.state, training, validation))

    def commit_epoch(
        self, plan: EpochPlan, rates: EpochLearningRates, model: nn.Module, optimizer: AdamW,
        scheduler: CosineAnnealingLR, *, generators: Mapping[str, torch.Generator] | None = None,
    ) -> AttemptState:
        """Publish a complete epoch after the runner has called the existing scheduler boundary."""
        started = perf_counter() if self._integration else None
        with self._writer():
            head, commits = self._head()
            if commits[-1] != plan.base:
                raise WriteConflict("Epoch plan is stale. Inspect the authoritative attempt before continuing.")
            saved = self._snapshot(commits)
            review = self._review_environment(saved)
            train, val = plan.training, plan.validation
            progress = self._planned_progress(saved.state, train, val)
            if progress != plan.progress:
                raise ValueError("Epoch selection no longer matches the plan.")
            previous_rate = (saved.state.history[-1]["learning_rate_next"] if saved.state.history
                             else self.run.common.optimizer.learning_rate)
            if rates.used != train.learning_rate or rates.used != previous_rate:
                raise ValueError("Learning rate used differs from the preceding epoch boundary.")
            epoch = progress.completed_epoch
            state = capture_training_state(self.run, model, optimizer, scheduler, completed_epoch=epoch,
                                           next_rate=rates.next_epoch, generators=generators)
            row = self._history_row(train, val, rates, progress)
            artifacts = {
                "membership.json": _json_bytes(self._actual_membership(epoch)),
                "history.csv": _csv_bytes(tuple(_HISTORY_FIELDS), [*saved.state.history, row]),
            }
            if progress.selected is not None and progress.selected.epoch == epoch:
                artifacts["best.pt"] = {
                    "schema": CHECKPOINT_SCHEMA, "role": "selected", "binding": self._binding,
                    "model": state["model"], "selection": asdict(progress.selected), "policy": self.run.checkpoint_priority,
                    "validation": self._validation_summary(row), "environment": self._environment,
                }
            recovery = {
                "schema": CHECKPOINT_SCHEMA, "role": "recovery", "binding": self._binding,
                "environment": self._environment, "progress": asdict(progress), "next_epoch": epoch + 1,
                "history_position": epoch, "state": state,
            }
            measured = None
            if self._integration:
                assert val is not None
                measured = {
                    "device": self._environment["device"], "commit_seconds": None,
                    "gpu_model": self._environment["gpu_model"],
                    "train": asdict(train.resources) if train.resources is not None else None,
                    "validation": asdict(val.resources) if val.resources is not None else None,
                }
            committed = self._commit(head, saved.files, "running", progress, {}, artifacts,
                                     environment_review=review, recovery=recovery, integration_epoch=measured)
            if started is not None:
                self._integration_commit_timing = committed.commit, perf_counter() - started
            return committed

    @staticmethod
    def _validation_summary(row: _HistoryRow) -> dict | None:
        if row["validation_slices"] is None:
            return None
        fields = ("slices", "patients", "loss", "slice_accuracy", "slice_macro_f1",
                  "patient_accuracy", "patient_macro_f1")
        return {key: row[f"validation_{key}"] for key in fields}

    @staticmethod
    def _history_row(
        train: TrainEpochResult, validation: ValidationEpochResult | None, rates: EpochLearningRates,
        progress: TrainingProgress,
    ) -> _HistoryRow:
        v = validation
        selected = progress.selected
        return {
            "epoch": train.epoch_number, "train_slices": train.slice_count, "train_loss": train.mean_cross_entropy,
            "train_accuracy": train.slice_metrics.accuracy, "train_macro_f1": train.slice_metrics.macro_f1,
            "validation_slices": v.slice_count if v else None, "validation_patients": v.patient_count if v else None,
            "validation_loss": v.mean_cross_entropy if v else None,
            "validation_slice_accuracy": v.slice_metrics.accuracy if v else None,
            "validation_slice_macro_f1": v.slice_metrics.macro_f1 if v else None,
            "validation_patient_accuracy": v.patient_metrics.accuracy if v else None,
            "validation_patient_macro_f1": v.patient_metrics.macro_f1 if v else None,
            "learning_rate_used": rates.used, "learning_rate_next": rates.next_epoch,
            "optimizer_updates": train.optimizer_updates, "train_micro_batches": train.micro_batch_count,
            "validation_batches": v.physical_batch_count if v else None, "train_seconds": train.duration_seconds,
            "validation_seconds": v.duration_seconds if v else None, "train_peak_gpu_bytes": train.peak_gpu_memory_bytes,
            "validation_peak_gpu_bytes": v.peak_gpu_memory_bytes if v else None,
            "selected_epoch": selected.epoch if selected else None, "stale_epochs": progress.stale_epochs,
            "selected_this_epoch": int(selected is not None and selected.epoch == train.epoch_number),
            "early_stopping": int(progress.termination == "early_stopping"),
        }

    def restore(
        self, *, model_factory: Callable[[ResolvedRunConfig], nn.Module] = build_matched_model,
        generators: Mapping[str, torch.Generator] | None = None,
    ) -> RestoredTraining:
        """Rebuild from the authoritative boundary, restoring RNG after model and optimizer setup."""
        _, commits = self._head()
        saved = self._snapshot(commits)
        self._review_environment(saved)
        if saved.recovery is None or saved.state.status == "completed":
            raise PersistenceError("Training restoration requires an unfinished attempt with a committed epoch.")
        model = model_factory(self.run).to(self._environment["device"])
        optimizer, scheduler = restore_training_state(
            self.run, model, saved.recovery["state"], completed_epoch=saved.state.progress.completed_epoch,
            generators=generators,
        )
        return RestoredTraining(saved.state, model, optimizer, scheduler)

    def recovery_offer(self) -> RecoveryOffer | None:
        """Report a corrupt tip and its newest verified committed predecessor without publishing."""
        _, commits = self._head()
        return self._recovery_offer(commits)

    def _recovery_offer(self, commits: list[CommitReference]) -> RecoveryOffer | None:
        try:
            self._snapshot(commits)
        except IncompatibleAttempt:
            raise
        except PersistenceError as error:
            for index in range(len(commits) - 1, 0, -1):
                try:
                    candidate = self._snapshot(commits[:index])
                except IncompatibleAttempt:
                    raise
                except PersistenceError:
                    continue
                if commits[-1].epoch and candidate.recovery is None:
                    continue
                return RecoveryOffer(commits[-1], candidate.state.commit, str(error))
            raise PersistenceError(f"No verified committed generation is available. {error}") from error
        return None

    def accept_recovery(self, offer: RecoveryOffer, *, approval: str) -> AttemptState:
        """Explicitly re-publish an older verified boundary and keep abandoned files for diagnosis."""
        _text(approval, "recovery approval")
        with self._writer():
            head, commits = self._head()
            current = self._recovery_offer(commits)
            if current is None or (current.corrupted, current.verified) != (offer.corrupted, offer.verified):
                raise WriteConflict("Recovery offer no longer matches the committed attempt.")
            index = commits.index(current.verified) + 1
            state = self._snapshot(commits[:index]).state
            history = [*head["recoveries"], {
                "approved_at": _now(), "approval": approval, "abandoned": asdict(current.corrupted),
                "restored": asdict(current.verified), "lost_epochs": current.lost_epochs, "failure": current.failure,
            }]
            _publish_commit(_path(self.path, "commit.json"),
                            {**head, "commits": head["commits"][:index], "recoveries": history})
            return state

    def load_selected(
        self, *, model_factory: Callable[[ResolvedRunConfig], nn.Module] = build_matched_model,
    ) -> tuple[nn.Module, SelectedCheckpoint]:
        """Return verified selected weights and the digest the finalizer must supply."""
        _, commits = self._head()
        saved = self._snapshot(commits)
        self._review_environment(saved)
        if not saved.state.selected:
            kind = "selected" if self._integration else "scientifically selected"
            raise PersistenceError(f"The attempt has no {kind} checkpoint yet.")
        selection = saved.state.selected.selection
        checkpoint = self._read_selected(saved.files["best.pt"], selection, saved.state.history[selection.epoch - 1])
        model = model_factory(self.run).to(self._environment["device"])
        load_model_state(self.run, model, checkpoint["model"])
        return model, saved.state.selected

    def _final_metrics(self, state: AttemptState, scores: dict | None) -> dict:
        selected = state.selected
        assert selected is not None
        return {
            "schema": ARTIFACT_SCHEMA, "binding": self._binding, "selected_epoch": selected.selection.epoch,
            "selection_reason": selected.selection.reason, "selected_sha256": selected.sha256,
            "training_termination": state.progress.termination, "validation": scores,
        }

    def _verify_final_files(self, files: dict[str, _FileRef], state: AttemptState) -> None:
        metrics = _read_json(self._file(files["final_metrics.json"], "final_metrics.json"))
        scores = None
        if self._validation:
            rows = _csv_rows(self._file(files["slice_predictions.csv"], "slice_predictions.csv"), _SLICE_FIELDS)
            slices = [
                SlicePrediction(row["sample_id"], row["patient_id"], int(row["true_class"]),
                                int(row["predicted_class"]), tuple(float(row[key]) for key in _SLICE_FIELDS[4:7]),
                                row["model"], row["split"], row["fold"])
                for row in rows
            ]
            patients = aggregate_patients(slices, self._validation, model=self.run.spec.model_id, config=self.evaluation)
            if _read_json(self._file(files["patient_predictions.json"], "patient_predictions.json")) != _document(
                [asdict(patient) for patient in patients]
            ):
                raise ValueError("Persisted patient predictions disagree with slice aggregation.")
            scores = self._scores(slices, patients, metrics["validation"]["mean_cross_entropy"])
        if metrics != self._final_metrics(state, scores):
            raise ValueError("Final metrics or selected-checkpoint provenance disagree with committed artifacts.")

    def finalize(self, selected: SelectedCheckpoint, validation: ValidationEpochResult | None = None) -> AttemptState:
        """Publish verified outputs for the selected checkpoint, or final-model metadata without validation."""
        with self._writer():
            head, commits = self._head()
            saved = self._snapshot(commits)
            state = saved.state
            if state.status != "finalizing" or selected != state.selected or state.selected is None:
                raise PersistenceError("Finalization requires the durable selected checkpoint for this finalizing attempt.")
            if (validation is None) != (not self._validation):
                raise ValueError("Final validation artifacts are required for held-out-fold runs.")
            artifacts, scores = {}, None
            if validation is not None:
                slices, patients, scores = self._validation_metrics(validation, selected.selection.epoch)
                rows = [
                    dict(zip(_SLICE_FIELDS, (
                        row.sample_id, row.patient_id, row.true_class, row.predicted_class,
                        *row.probabilities, row.model, row.split, row.fold,
                    ), strict=True)) for row in slices
                ]
                artifacts["slice_predictions.csv"] = _csv_bytes(_SLICE_FIELDS, rows)
                artifacts["patient_predictions.json"] = _json_bytes([asdict(row) for row in patients])
            artifacts["final_metrics.json"] = _json_bytes(self._final_metrics(state, scores))
            return self._commit(head, saved.files, "completed", state.progress, {}, artifacts,
                                environment_review=self._review_environment(saved))
