"""Coordinate one explicitly authorized development experiment at a time."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from math import ceil
from pathlib import Path
from statistics import median
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from torch import nn

from dataset_integrity import CSV_COLUMNS, DEVELOPMENT_SCOPES, SPLIT_CONFIG, DevelopmentIntegritySummary

from ..colab_provisioning import ReviewedColabSource
from ..data.config import load_config as load_preprocessing_config
from ..data.pipeline import PreprocessingPipeline
from ..data.splits import SliceRecord, read_verified_partitions
from ..evaluation.config import MODELS, EvaluationConfig, load_evaluation_config
from .artifacts import (
    AttemptArtifacts, AttemptState, EnvironmentProvenance, ExperimentAttempt, ExperimentRegistry,
    PersistenceError, RecoveryOffer, RunProvenance, WriteConflict,
)
from .colab_backup import CheckpointBackups
from .config import (
    FOLDS, INTEGRATION_COVERAGE, ROI_MARGINS, ApprovedFinalDuration, ExperimentSpec, FrozenMargin, ResolvedRunConfig, Stage,
    load_training_config,
)
from .engine import EpochSource, prepare_epoch, step_epoch_scheduler, train_epoch, validate_epoch
from .optimization import build_optimizer, build_scheduler
from .reproducibility import (
    build_matched_model, capture_rng_state, configure_determinism, establish_cuda_workspace, restore_rng_state,
    verify_cublas,
)

if TYPE_CHECKING:
    from .campaign import Campaign


_LOG = logging.getLogger(__name__)
_PROCESS_LOCK = Lock()
_VERIFIER_PENDING = "Real execution is locked until a trusted Phase 6.3 evidence verifier is implemented."
# Exact checked-in artifacts of the approved Phase 6.1 protocol. Binding these
# also guards fresh attempts, where there is no saved provenance to compare.
_FROZEN_PREPROCESSING_SHA256 = "73d177e8257dab3882d4cbc89c7d52ef494db3906d2b235f8fa4393a6f6c2f12"
_FROZEN_EVALUATION_SHA256 = "85b5312db59f33095d4b8456cb96422fb9a15b773b2f25e8df7c1777524fbf8c"


@dataclass(frozen=True)
class IntegrationEvidence:
    """Reference and digest of a successful development-only integration report."""

    reference: str
    report_sha256: str


@dataclass(frozen=True)
class CompletedPrerequisite:
    """Identity and committed generation of a verified prerequisite run."""

    model_id: str
    validation_fold: str
    margin_percent: int | None
    selected_epoch: int
    experiment_id: str
    attempt_id: str
    commit_sha256: str


@dataclass(frozen=True)
class StageAuthorization:
    """Explicit operator approval for integration, or evidence for a gated stage."""

    stage: Stage
    approval_reference: str
    integration: IntegrationEvidence | None = None
    pilots: tuple[CompletedPrerequisite, ...] = ()
    frozen_margin: FrozenMargin | None = None
    primary: tuple[CompletedPrerequisite, ...] = ()
    final_duration: ApprovedFinalDuration | None = None
    synthetic: bool = False


@dataclass(frozen=True)
class RunRequest:
    project_root: str | Path
    artifact_root: str | Path
    spec: ExperimentSpec
    device: str
    mode: Literal["new", "resume"] = "new"
    verification_scope: Literal["development", "remote_development"] = "development"
    colab_source: ReviewedColabSource | None = None


@dataclass(frozen=True)
class RecoveryApproval:
    offer: RecoveryOffer
    approval_reference: str


@dataclass(frozen=True)
class RuntimeInfo:
    python: str
    pytorch: str
    numpy: str
    device: str
    cuda_available: bool
    cuda: str | None
    cudnn: int | None
    gpu_model: str | None
    gpu_free_bytes: int | None
    gpu_total_bytes: int | None


@dataclass(frozen=True)
class ColabPreparation:
    """Verified provisioning observations. Execution approval is a separate stage gate."""

    schema: int
    source: ReviewedColabSource
    implementation_sha256: str
    configuration_sha256: Mapping[str, str]
    run_fingerprint: str
    dataset_content_sha256: str
    manifest_sha256: Mapping[str, str]
    verification_scope: Literal["remote_development"]
    held_out_metadata_slices: int
    held_out_files_opened: int
    membership: Mapping[str, Mapping[str, str | int]]
    runtime: RuntimeInfo
    dependencies: Mapping[str, str]
    gpu_compute_capability: tuple[int, int]
    free_active_storage_bytes: int


@dataclass(frozen=True)
class AttemptReport:
    state: AttemptState
    paths: Mapping[str, Path]
    metadata: Mapping[str, object]
    checkpoint_environment: Mapping[str, object]
    final_metrics: Mapping[str, object] | None
    integration_evidence: Mapping[str, object] | None = None


@dataclass(frozen=True)
class ExperimentPreflight:
    run: ResolvedRunConfig
    project_root: Path
    artifact_root: Path
    attempt_path: Path
    runtime: RuntimeInfo | None
    free_storage_bytes: int | None
    config_sha256: Mapping[str, str]
    authorization_issues: tuple[str, ...]
    issues: tuple[str, ...]
    attempt: AttemptReport | None
    recovery: RecoveryOffer | None


@dataclass(frozen=True)
class CommittedEpoch:
    experiment_id: str
    attempt_id: str
    epoch: int
    maximum_epochs: int
    duration_seconds: float
    metrics: Mapping[str, int | float | None]
    status: Literal["committed"] = "committed"


@dataclass(frozen=True)
class _RunInputs:
    source: EpochSource
    train: tuple[SliceRecord, ...]
    validation: tuple[SliceRecord, ...]
    provenance: RunProvenance


def _text(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _digest(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _complete_evidence(rows: tuple[CompletedPrerequisite, ...], expected: set[tuple], *, pilot: bool) -> bool:
    if type(rows) is not tuple or len(rows) != len(expected) or not all(
        type(row) is CompletedPrerequisite and _text(row.experiment_id) and _text(row.attempt_id)
        and _text(row.model_id) and _text(row.validation_fold)
        and _digest(row.commit_sha256) and type(row.selected_epoch) is int
        and (row.selected_epoch == 15 if pilot else 1 <= row.selected_epoch <= 30)
        and (row.margin_percent is None or type(row.margin_percent) is int)
        for row in rows
    ):
        return False
    return (len({row.experiment_id for row in rows}) == len(rows)
            and len({row.commit_sha256 for row in rows}) == len(rows)
            and {(row.model_id, row.validation_fold, row.margin_percent) for row in rows} == expected)


def _authorization_issues(
    run: ResolvedRunConfig, authorization: StageAuthorization | None, *, synthetic: bool, campaign: bool = False,
) -> tuple[str, ...]:
    issues = []
    stage = run.spec.stage
    if type(authorization) is not StageAuthorization:
        authorization = None
    if (authorization is None or authorization.stage != stage or not _text(authorization.approval_reference)):
        issues.append(f"Explicit {stage} authorization is required.")
    if authorization is not None and authorization.synthetic is not synthetic:
        issues.append("Synthetic authorization is restricted to the isolated CPU fixture path."
                      if not synthetic else "The fixture path requires explicit synthetic authorization.")
    if stage == "integration":
        if authorization is not None and (
            authorization.integration is not None or authorization.pilots != () or authorization.primary != ()
            or authorization.frozen_margin is not None or authorization.final_duration is not None
        ):
            issues.append("Integration authorization cannot carry scientific-stage prerequisite evidence.")
        return tuple(issues)
    integration = authorization.integration if authorization else None
    if (type(integration) is not IntegrationEvidence or not _text(integration.reference)
            or not _digest(integration.report_sha256)):
        issues.append("Verified successful development-only integration evidence is required.")
    if stage != "roi_pilot":
        pilots = {(model, "fold_1", margin) for margin in ROI_MARGINS for model in ("B1", "B2")}
        if authorization is None or not _complete_evidence(authorization.pilots, pilots, pilot=True):
            issues.append("Evidence for all six distinct, completed and verified ROI margin pilots is required.")
        margin = authorization.frozen_margin if authorization else None
        if type(margin) is not FrozenMargin:
            issues.append("An explicitly frozen common ROI margin is required for every model.")
        elif run.input_kind == "roi" and margin != run.spec.frozen_margin:
            issues.append("The ROI configuration must match the common margin and its approval.")
        if stage == "final":
            primary = {(model, fold, margin.margin_percent if type(margin) is FrozenMargin and model.startswith("B")
                        else None) for model in MODELS for fold in FOLDS}
            rows = authorization.primary if authorization else ()
            if not _complete_evidence(rows, primary, pilot=False):
                issues.append("Evidence for all twenty distinct, completed and verified primary runs is required.")
            elif run.spec.final_duration.epochs != ceil(median(row.selected_epoch for row in rows)):
                issues.append("Final duration must equal the ceiling of the median of the twenty selected epochs.")
            if authorization is None or authorization.final_duration != run.spec.final_duration:
                issues.append("The common final duration and matching explicit approval are required.")
    if not synthetic and not campaign:
        issues.append(_VERIFIER_PENDING)
    return tuple(issues)


def _device(device: str) -> torch.device:
    if not _text(device):
        raise ValueError("Select an explicit CPU or CUDA device.")
    target = torch.device(device)
    if target.type == "cpu" and target.index is None:
        return target
    if target.type != "cuda":
        raise ValueError("Only CPU and CUDA are supported.")
    if not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    index = target.index if target.index is not None else 0
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index {index} is unavailable.")
    return torch.device("cuda", index)


def inspect_runtime(device: str) -> RuntimeInfo:
    """Inspect device availability without initializing a CUDA context."""
    target = _device(device)
    gpu = free = total = cudnn = None
    if target.type == "cuda" and torch.cuda.is_initialized():
        gpu = torch.cuda.get_device_name(target)
        free, total = torch.cuda.mem_get_info(target)
        cudnn = torch.backends.cudnn.version()
    return RuntimeInfo(platform.python_version(), str(torch.__version__), np.__version__, str(target),
                       torch.cuda.is_available(), torch.version.cuda, cudnn, gpu, free, total)


def _resolve(
    request: RunRequest,
) -> tuple[Path, ExperimentRegistry, ResolvedRunConfig, EvaluationConfig]:
    if request.verification_scope not in DEVELOPMENT_SCOPES:
        raise ValueError("Only development verification is supported.")
    if request.verification_scope == "remote_development":
        if not isinstance(request.colab_source, ReviewedColabSource):
            raise ValueError("Remote development requires reviewed Colab source.")
    elif request.colab_source is not None:
        raise ValueError("Reviewed Colab source requires explicit remote_development verification.")
    if request.mode not in ("new", "resume"):
        raise ValueError("Select new or resume mode.")
    project = Path(request.project_root).resolve(strict=True)
    root = Path(request.artifact_root).resolve()
    for protected in (project / "Data" / "raw", project / ".git"):
        if root.is_relative_to(protected) or root.is_relative_to(protected.resolve()):
            raise ValueError("The artifact root must be outside raw data and Git metadata.")
    configs = project / "configs"
    for name in ("training.json", "evaluation.json", "preprocessing.json"):
        path = configs / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Provide a regular, non-symlinked {path}.")
    run = ResolvedRunConfig(load_training_config(configs / "training.json"), request.spec)
    return project, ExperimentRegistry(root), run, load_evaluation_config(configs / "evaluation.json")


def _storage_ancestor(path: Path) -> Path:
    return next(candidate for candidate in (path, *path.parents) if candidate.exists())


def _protocol_config_issues(preprocessing_sha256: str, evaluation_sha256: str) -> tuple[str, ...]:
    files = (
        ("preprocessing.json", preprocessing_sha256, _FROZEN_PREPROCESSING_SHA256),
        ("evaluation.json", evaluation_sha256, _FROZEN_EVALUATION_SHA256),
    )
    return tuple(f"configs/{name} differs from the approved frozen protocol file."
                 for name, actual, approved in files if actual != approved)


def _report(artifacts: AttemptArtifacts) -> AttemptReport:
    def read(name: str) -> dict:
        return json.loads(artifacts.paths[name].read_text(encoding="utf-8"))

    metrics = read("final_metrics.json") if "final_metrics.json" in artifacts.paths else None
    return AttemptReport(artifacts.state, artifacts.paths, read("metadata.json"), artifacts.environment, metrics,
                         artifacts.integration_evidence)


def _validate_pause(run: ResolvedRunConfig, target: int | None, *, completed: int = 0) -> None:
    if target is None:
        return
    if run.spec.stage != "integration" or type(target) is not int or not 1 <= target <= run.maximum_epochs:
        raise ValueError("Pause requires an integration epoch from 1 through the fixed epoch budget.")
    if target <= completed:
        raise ValueError("The pause target has already been committed.")


def _colab_launch_issues(
    request: RunRequest, backup: CheckpointBackups | None, *, campaign: bool = False,
) -> tuple[str, ...]:
    if request.spec.stage != "integration" and not campaign:
        return ()
    if request.verification_scope != "remote_development":
        return ("Colab training requires explicit remote_development verification and provisioning evidence.",)
    from .kaggle_backup import KaggleCheckpointBackups

    if type(backup) is KaggleCheckpointBackups and not campaign:
        return ("Kaggle backups require the verified Kaggle campaign.",)
    if type(backup) not in (CheckpointBackups, KaggleCheckpointBackups):
        return ("Production training requires a verified checkpoint backup destination.",)
    try:
        backup.validate_target(Path(request.artifact_root))
    except (OSError, ValueError) as error:
        return (f"Checkpoint backup destination is unavailable. {error}",)
    return ()


def preflight_experiment(
    request: RunRequest, *, authorization: StageAuthorization | None = None, pause_after_epoch: int | None = None,
    backup: CheckpointBackups | None = None,
) -> ExperimentPreflight:
    """Inspect configuration and stored artifacts without writing or starting a data session."""
    project, registry, run, evaluation = _resolve(request)
    preprocessing = load_preprocessing_config(project / "configs" / "preprocessing.json")
    path = registry.attempt_path(run)
    issues = list(_protocol_config_issues(preprocessing.sha256, evaluation.sha256))
    runtime = None
    try:
        runtime = inspect_runtime(request.device)
    except (ValueError, RuntimeError) as error:
        issues.append(f"Device inspection failed. {error}")

    available = None
    try:
        ancestor = _storage_ancestor(registry.root)
        if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
            issues.append(f"Select a writable artifact directory. Checked {ancestor}.")
        available = shutil.disk_usage(ancestor).free
    except OSError as error:
        issues.append(f"Could not measure artifact storage. {error}")
    try:
        ancestor = _storage_ancestor(path)
        if not ancestor.is_dir():
            issues.append(f"An attempt path component is not a directory. Checked {ancestor}.")
        elif path.exists() and not os.access(path, os.W_OK | os.X_OK):
            issues.append(f"The existing attempt is not writable. Checked {path}.")
        if request.colab_source is not None:
            _implementation(project, request.colab_source)
        elif _git(project, "rev-parse", "--show-toplevel").strip() != os.fsencode(project):
            issues.append("Production provenance requires the project root of a Git checkout.")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        issues.append(f"Cannot determine artifact accessibility or source provenance. {error}")

    attempt = recovery = None
    if path.is_dir():
        if request.mode == "new":
            issues.append("Attempt already exists. Select resume or choose a new attempt ID.")
        try:
            stored = registry.inspect_saved(run, evaluation=evaluation)
            if isinstance(stored, RecoveryOffer):
                recovery = stored
                issues.append("Latest generation is corrupt. Review the explicit recovery offer.")
            else:
                attempt = _report(stored)
                provenance = attempt.metadata["provenance"]
                if provenance["preprocessing_sha256"] != preprocessing.sha256:
                    issues.append("The saved preprocessing configuration differs from the current file.")
                if request.mode == "resume" and attempt.state.status != "completed":
                    try:
                        commit, dirty, source_hashes = _implementation(project, request.colab_source)
                        if (commit != provenance["git_commit"] or list(dirty) != provenance["dirty_files"]
                                or source_hashes != provenance["source_sha256"]):
                            issues.append("Stored Git or implementation provenance differs from this checkout.")
                    except (ValueError, OSError, subprocess.SubprocessError) as error:
                        issues.append(f"Cannot compare current implementation provenance. {error}")
                if attempt.state.status != "completed" and not attempt.state.progress.completed_epoch:
                    issues.append("No committed epoch is available. A new attempt ID is required for a fresh start.")
                if runtime is not None and attempt.state.status != "completed":
                    saved = attempt.checkpoint_environment
                    observed = asdict(runtime)
                    changed = [key for key in ("python", "pytorch", "numpy", "device", "cuda", "cudnn", "gpu_model")
                               if (key in ("python", "pytorch", "numpy", "device", "cuda")
                                   or observed[key] is not None) and observed[key] != saved[key]]
                    if changed:
                        issues.append(f"Potential environment changes require review before resume. {', '.join(changed)}.")
        except (PersistenceError, OSError, ValueError) as error:
            issues.append(f"Cannot verify the stored attempt. {error}")
    elif request.mode == "resume":
        issues.append("No existing attempt at the requested identity.")
    completed = attempt.state.progress.completed_epoch if attempt else recovery.verified.epoch if recovery else 0
    try:
        _validate_pause(run, pause_after_epoch, completed=completed)
    except ValueError as error:
        issues.append(str(error))
    return ExperimentPreflight(
        run, project, registry.root, path, runtime, available,
        {"preprocessing": preprocessing.sha256, "evaluation": evaluation.sha256},
        _authorization_issues(run, authorization, synthetic=False) + _colab_launch_issues(request, backup),
        tuple(issues), attempt, recovery,
    )


def _git(project: Path, *args: str) -> bytes:
    return subprocess.run(["git", "--no-optional-locks", "-C", str(project), *args],
                          check=True, capture_output=True, timeout=15).stdout


def _implementation(
    project: Path, colab_source: ReviewedColabSource | None = None,
) -> tuple[str, tuple[str, ...], dict[str, str]]:
    if Path(__file__).resolve().parents[2] != project:
        raise ValueError("Use the checkout from which the runner was imported for source provenance.")
    if colab_source is not None:
        return colab_source.git_revision, (), colab_source.verify(project)
    if _git(project, "rev-parse", "--show-toplevel").strip() != os.fsencode(project):
        raise ValueError("Use the root of the reviewed project checkout for source provenance.")
    commit = _git(project, "rev-parse", "HEAD").decode("ascii").strip()
    scope = ("--", "src", "configs", "dataset_integrity.py")
    # Include the bytes of relevant implementation and config files, even in a clean checkout.
    files = _git(project, "ls-files", "-z", "--cached", "--others", "--exclude-standard", *scope)
    names = {os.fsdecode(entry) for entry in files.split(b"\0") if entry}
    status = _git(project, "status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all", *scope)
    dirty = sorted(os.fsdecode(entry[3:]) for entry in status.split(b"\0") if entry)
    hashes = {}
    for name in sorted(names):
        path = project / name
        if path.suffix not in {".py", ".json"}:
            continue
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Cannot bind implementation provenance for {name}.")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return commit, tuple(name for name in dirty if name in hashes), hashes


def _development_cohorts(project: Path, run: ResolvedRunConfig, evaluation: EvaluationConfig, scope: str):
    session = PreprocessingPipeline(project, verification_scope=scope)
    integrity = session.integrity
    if (not isinstance(integrity, DevelopmentIntegritySummary) or integrity.test_files_opened != 0
            or integrity.scope != scope):
        raise ValueError("A development-verified session with independent test contents closed is required.")
    partitions = read_verified_partitions(project, integrity)
    development = partitions.select("development")
    if (partitions.folds != FOLDS or integrity.development_patients != 186
            or len(development) != 2445 or len({row.patient_id for row in development}) != 186
            or {row.sample_id for row in development} != set(integrity.development_paths)):
        raise ValueError("The verified development membership differs from the accepted cohort.")
    fold = run.spec.validation_fold
    train = partitions.select(run.training_subset, fold=fold)
    validation = partitions.select("validation", fold=fold) if fold is not None else ()
    if (tuple(row for row in development if row.fold in run.training_folds) != train
            or {row.patient_id for row in train} & {row.patient_id for row in validation}
            or len(train) + len(validation) != len(development)):
        raise ValueError("The training and validation cohorts do not match the accepted patient folds.")
    if run.spec.stage == "integration" and (
        tuple(row for row in development if row.fold == fold) != validation
        or tuple((len(rows), len({row.patient_id for row in rows})) for rows in (train, validation))
        != INTEGRATION_COVERAGE
    ):
        raise ValueError("Integration requires the exact accepted Fold 1 membership and training complement.")
    if session.config.global_seed != run.common.reproducibility.master_seed:
        raise ValueError("The preprocessing seed differs from the training seed.")
    if run.margin_percent is not None and run.margin_percent not in session.config.margins:
        raise ValueError("The requested ROI margin is absent from the preprocessing configuration.")
    issues = _protocol_config_issues(session.config.sha256, evaluation.sha256)
    if issues:
        raise ValueError(" ".join(issues))
    return session, train, validation


def _development_inputs(
    project: Path, run: ResolvedRunConfig, evaluation: EvaluationConfig, device: torch.device,
    request: RunRequest,
) -> _RunInputs:
    commit, dirty, source_hashes = _implementation(project, request.colab_source)
    if request.verification_scope == "remote_development":
        verify_cublas(run.common, device)
        _verify_colab_runtime(request.device)
    session, train, validation = _development_cohorts(project, run, evaluation, request.verification_scope)
    integrity = session.integrity
    environment = _configure_environment(run, device)
    manifests = {name: integrity.manifest_bytes(name) for name in (*CSV_COLUMNS, SPLIT_CONFIG)}
    if request.verification_scope == "remote_development":
        manifests["dataset_integrity.json"] = integrity.manifest_bytes("dataset_integrity.json")
    split = json.loads(manifests[SPLIT_CONFIG])
    provenance = RunProvenance(
        integrity.dataset_content_sha256, split["review"]["candidate_sha256"],
        {name: hashlib.sha256(payload).hexdigest() for name, payload in manifests.items()},
        session.config.sha256, evaluation.sha256, commit, environment, dirty, source_hashes,
        verification_scope=request.verification_scope,
    )
    return _RunInputs(session, train, validation, provenance)


def verify_colab_preparation(request: RunRequest) -> ColabPreparation:
    """Explicitly verify deployment inputs and CUDA availability without training or writing artifacts."""
    if request.verification_scope != "remote_development":
        raise ValueError("Request explicit remote_development verification for Colab preparation.")
    preview = preflight_experiment(request)
    if preview.issues:
        raise ValueError(" ".join(preview.issues))
    project, _, run, evaluation = _resolve(request)
    _, _, source_hashes = _implementation(project, request.colab_source)
    if not establish_cuda_workspace(run.common):
        raise RuntimeError("Restart the Python process before verifying Colab CUDA preparation.")
    runtime, dependencies, capability = _verify_colab_runtime(request.device)
    session, train, validation = _development_cohorts(project, run, evaluation, request.verification_scope)
    integrity = session.integrity
    manifest_hashes = {name: hashlib.sha256(integrity.manifest_bytes(name)).hexdigest()
                       for name in (*CSV_COLUMNS, SPLIT_CONFIG, "dataset_integrity.json")}
    membership = {}
    for label, rows in (("train", train), ("validation", validation)):
        members = [(row.sample_id, row.patient_id, row.tumor_class, row.fold) for row in rows]
        membership[label] = {
            "slices": len(rows), "patients": len({row.patient_id for row in rows}),
            "membership_sha256": _provisioning_digest(members),
        }
    config_hashes = {**preview.config_sha256, "training": source_hashes["configs/training.json"]}
    return ColabPreparation(
        1, request.colab_source, _provisioning_digest(source_hashes), config_hashes, run.scientific_fingerprint,
        integrity.dataset_content_sha256, manifest_hashes, "remote_development", integrity.held_out_metadata_slices,
        integrity.test_files_opened, membership, runtime, dependencies, capability, preview.free_storage_bytes,
    )


def _provisioning_digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _verify_colab_runtime(device: str) -> tuple[RuntimeInfo, dict[str, str], tuple[int, int]]:
    if platform.system() != "Linux" or platform.python_version_tuple()[:2] not in (("3", "12"), ("3", "13")):
        raise ValueError("Use a Linux Colab runtime with Python 3.12 or 3.13.")
    versions = {name: version(name) for name in ("torch", "numpy", "scipy", "h5py")}
    for name, minimum, ceiling in (
        ("torch", (2, 6, 0), (3, 0, 0)), ("numpy", (1, 26, 0), (3, 0, 0)),
        ("scipy", (1, 11, 4), (2, 0, 0)), ("h5py", (3, 10, 0), (4, 0, 0)),
    ):
        release = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\+[a-zA-Z0-9.]+)?", versions[name])
        if release is None or not minimum <= tuple(map(int, release.groups())) < ceiling:
            raise ValueError(f"Review Colab compatibility for {name} {versions[name]}.")
    target = _device(device)
    if target.type != "cuda" or not torch.version.cuda:
        raise ValueError("Select a CUDA-enabled PyTorch runtime and an explicit CUDA device.")
    capability = torch.cuda.get_device_capability(target)
    runtime = inspect_runtime(str(target))
    if not runtime.cudnn or not runtime.gpu_total_bytes or not runtime.gpu_model:
        raise ValueError("CUDA device capacity and cuDNN must be observable before provisioning is accepted.")
    if torch.ones(1, dtype=torch.float32, device=target).sum().item() != 1:
        raise ValueError("The selected CUDA device failed a basic FP32 operation.")
    return runtime, versions, capability


@contextmanager
def _exclusive_run(registry: ExperimentRegistry) -> Iterator[None]:
    if not _PROCESS_LOCK.acquire(blocking=False):
        raise WriteConflict("Another runner is active in this process.")
    try:
        with registry.execution_lock():
            yield
    finally:
        _PROCESS_LOCK.release()


def _configure_environment(run: ResolvedRunConfig, device: torch.device) -> EnvironmentProvenance:
    determinism = configure_determinism(run.common, device=device)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    cudnn = torch.backends.cudnn.version() if device.type == "cuda" else None
    flags = asdict(determinism.effective)
    if device.type == "cuda":
        flags["cuda_workspace_config"] = determinism.cuda_workspace_environment
        flags["cuda_capabilities_by_index"] = [
            torch.cuda.get_device_capability(index) for index in range(torch.cuda.device_count())
        ]
    flags["precision"] = run.common.reproducibility.precision
    return EnvironmentProvenance(platform.python_version(), str(torch.__version__), np.__version__, str(device),
                                 flags, torch.version.cuda, cudnn, gpu, determinism.setup_warnings)


@contextmanager
def _record_warnings(attempt: ExperimentAttempt) -> Iterator[None]:
    with warnings.catch_warnings():
        show = warnings.showwarning

        def record(message, category, filename, lineno, file=None, line=None):
            attempt.record_runtime_warnings((f"{category.__name__}: {message}",))
            show(message, category, filename, lineno, file=file, line=line)
            if attempt.run.spec.stage != "integration" and "cublas_workspace_config" in str(message).lower():
                raise RuntimeError("A cuBLAS workspace warning interrupted scientific execution.")

        warnings.showwarning = record
        yield


def _progress(
    callback: Callable[[CommittedEpoch], None] | None, run: ResolvedRunConfig, state: AttemptState, start: float,
) -> None:
    if callback is not None:
        rng = capture_rng_state()
        try:
            callback(CommittedEpoch(run.spec.experiment_id, run.spec.attempt_id, state.progress.completed_epoch,
                                    run.maximum_epochs, perf_counter() - start, dict(state.history[-1])))
        except Exception as error:
            _LOG.warning("Progress callback failed after committing epoch %s. %s", state.progress.completed_epoch, error)
        finally:
            restore_rng_state(rng)


def _backup_boundary(backup: CheckpointBackups, attempt: ExperimentAttempt, state: AttemptState) -> None:
    rng = capture_rng_state()
    try:
        snapshot = backup.publish(attempt.path, state.commit)
        _LOG.info("Verified checkpoint backup for epoch %s at %s", state.commit.epoch, snapshot)
    finally:
        restore_rng_state(rng)


def _failure(attempt: ExperimentAttempt, error: BaseException, operation: str, epoch: int | None) -> None:
    spec = attempt.run.spec
    reason = f"{spec.experiment_id}/{spec.attempt_id}, {operation}, epoch {epoch}: {type(error).__name__}: {error}"
    error.add_note(reason)
    try:
        state = attempt.inspect()
        error.add_note(f"Verified published tip: {state.status}, epoch {state.progress.completed_epoch}.")
        if not isinstance(error, WriteConflict) and state.status in ("running", "finalizing"):
            attempt.transition("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", reason=reason)
        if state.status == "completed":
            error.add_note("Verified final artifacts already exist. Inspect the completed attempt.")
        elif state.progress.termination:
            error.add_note("Resume this attempt to finish selected-checkpoint finalization.")
        elif state.progress.completed_epoch:
            error.add_note("Resume explicitly from the verified committed checkpoint before further computation.")
        else:
            error.add_note("No epoch checkpoint exists. Use an explicit new attempt ID to restart.")
    except Exception as inspection_error:
        error.add_note(f"Could not verify or record failure status. Inspect the attempt and any recovery offer. "
                       f"{inspection_error}")


def _continue(
    registry: ExperimentRegistry, run: ResolvedRunConfig, evaluation: EvaluationConfig, inputs: _RunInputs,
    device: torch.device, *, mode: Literal["new", "resume"],
    model_factory: Callable[[ResolvedRunConfig], nn.Module], authorization: StageAuthorization,
    recovery: RecoveryApproval | None, environment_approval: str | None,
    progress: Callable[[CommittedEpoch], None] | None, pause_after_epoch: int | None,
    backup: CheckpointBackups | None,
) -> AttemptReport:
    binding = (run, inputs.provenance, inputs.train, inputs.validation)
    if mode == "new":
        model = model_factory(run).to(device)
        optimizer = build_optimizer(run, model)
        scheduler = build_scheduler(run, optimizer)
        attempt = registry.create(*binding, evaluation=evaluation)
    else:
        attempt = registry.open(*binding, evaluation=evaluation, environment_approval=environment_approval)
        offer = attempt.recovery_offer()
        if offer is not None and (recovery is None or recovery.offer != offer or not _text(recovery.approval_reference)):
            raise PersistenceError(f"Explicit approval of the current recovery offer is required. {offer}")
        if offer is None and recovery is not None:
            raise WriteConflict("Recovery approval was supplied for an attempt with no current recovery offer.")
        attempt.check_resume_environment(offer)
        if offer is not None:
            attempt.accept_recovery(offer, approval=recovery.approval_reference)
    state = attempt.inspect()
    if state.status == "completed":
        return _report(attempt.inspect_artifacts())
    if mode == "resume" and not state.progress.completed_epoch:
        raise PersistenceError("No committed epoch. An explicit fresh start with a new attempt ID is required.")

    log_authorization = f"Stage authorization {authorization.stage}: {authorization.approval_reference}"
    if run.spec.stage == "integration" and mode == "resume":
        log_authorization = f"Resume from verified epoch {state.progress.completed_epoch}. {log_authorization}"
    operation = "initialization or restoration"
    epoch = None
    with _record_warnings(attempt):
        try:
            if mode == "resume" and backup is not None:
                operation = "verify backup before resuming the committed boundary"
                epoch = state.progress.completed_epoch
                _backup_boundary(backup, attempt, state)
                operation = "restoration"
            if not state.progress.termination:
                if mode == "resume":
                    restored = attempt.restore(model_factory=model_factory)
                    state, model, optimizer, scheduler = restored.state, restored.model, restored.optimizer, restored.scheduler
                if state.status != "running":
                    state = attempt.transition("running", reason=log_authorization)
                while not state.progress.termination:
                    epoch = state.next_epoch
                    assert state.next_epoch_index == epoch - 1
                    start = perf_counter()
                    operation = "training"
                    prepared = prepare_epoch(run, inputs.source, inputs.train, epoch_number=epoch)
                    training = train_epoch(model, optimizer, prepared, device=device)
                    operation = "validation"
                    validation = None
                    if inputs.validation:
                        prepared = prepare_epoch(run, inputs.source, inputs.validation, epoch_number=epoch, validation=True)
                        validation = validate_epoch(model, prepared, attempt.evaluation, device=device)
                    operation = "checkpoint selection and epoch planning"
                    plan = attempt.plan_epoch(training, validation)
                    if plan.base != state.commit:
                        raise WriteConflict("The authoritative boundary changed during the epoch.")
                    operation = "scheduler step"
                    rates = step_epoch_scheduler(scheduler, training, validation)
                    operation = "epoch commit"
                    published = attempt.commit_epoch(plan, rates, model, optimizer, scheduler)
                    state = attempt.inspect()
                    if state.commit != published.commit or state.progress != plan.progress:
                        raise WriteConflict("The authoritative commit differs from the published epoch.")
                    controlled_pause = epoch == pause_after_epoch and not state.progress.termination
                    if controlled_pause:
                        operation = "controlled pause"
                        state = attempt.transition("interrupted", reason=f"Controlled pause after committed epoch {epoch}.")
                    if backup is not None:
                        operation = "verified epoch backup"
                        _backup_boundary(backup, attempt, state)
                    operation = "post-commit progress reporting"
                    _progress(progress, run, state, start)
                    if controlled_pause:
                        report = _report(attempt.inspect_artifacts())
                        if report.state != state:
                            raise WriteConflict("The controlled pause is no longer the authoritative attempt state.")
                        return report
                del prepared, model, optimizer, scheduler
                if mode == "resume":
                    del restored
            operation = "selected-checkpoint finalization"
            epoch = state.selected.selection.epoch
            if state.status != "finalizing":
                attempt.transition("finalizing", reason=log_authorization)
            selected_model, selected = attempt.load_selected(model_factory=model_factory)
            selected_validation = None
            if inputs.validation:
                selected_epoch = prepare_epoch(run, inputs.source, inputs.validation,
                                               epoch_number=selected.selection.epoch, validation=True)
                selected_validation = validate_epoch(selected_model, selected_epoch, attempt.evaluation, device=device)
            completed = attempt.finalize(selected, selected_validation)
            report = _report(attempt.inspect_artifacts())
            if report.state != completed or report.state.status != "completed":
                raise WriteConflict("The finalized generation is not the authoritative completed state.")
            if backup is not None and not registry.synthetic:
                operation = "verified completion backup"
                _backup_boundary(backup, attempt, completed)
            return report
        except (Exception, KeyboardInterrupt) as error:
            _failure(attempt, error, operation, epoch)
            raise


def _execute(
    request: RunRequest, *, authorization: StageAuthorization | None, execute: bool,
    recovery: RecoveryApproval | None, environment_approval: str | None,
    progress: Callable[[CommittedEpoch], None] | None, synthetic_inputs: _RunInputs | None = None,
    model_factory: Callable[[ResolvedRunConfig], nn.Module] = build_matched_model,
    pause_after_epoch: int | None = None, backup: CheckpointBackups | None = None,
    campaign: Campaign | None = None,
) -> AttemptReport:
    if execute is not True:
        raise PermissionError("Explicit execution intent is required.")
    project, registry, run, evaluation = _resolve(request)
    synthetic = synthetic_inputs is not None
    issues = _authorization_issues(run, authorization, synthetic=synthetic, campaign=campaign is not None)
    if not synthetic:
        issues += _colab_launch_issues(request, backup, campaign=campaign is not None)
    if issues:
        raise PermissionError(" ".join(issues))
    if synthetic and request.verification_scope != "development":
        raise ValueError("Synthetic execution requires the development fixture scope.")
    _validate_pause(run, pause_after_epoch)

    preprocessing = load_preprocessing_config(project / "configs" / "preprocessing.json")
    config_issues = _protocol_config_issues(preprocessing.sha256, evaluation.sha256)
    if config_issues:
        raise ValueError(" ".join(config_issues))
    if campaign is not None:
        from .campaign import Campaign
        from .kaggle_campaign import KaggleCampaign

        if type(campaign) not in (Campaign, KaggleCampaign) or synthetic:
            raise PermissionError("Scientific requests require the verified Colab campaign.")
        campaign.verify_request(request, authorization, backup)
    device = _device(request.device)
    if synthetic:
        if device.type != "cpu" or isinstance(synthetic_inputs.source, PreprocessingPipeline):
            raise ValueError("Synthetic execution requires a CPU and an in-memory fixture source.")
        registry = ExperimentRegistry(registry.root, synthetic=True)
    if recovery is not None and request.mode != "resume":
        raise ValueError("Recovery approval applies only to resume mode.")
    path = registry.attempt_path(run)
    if request.mode == "resume" and not path.is_dir():
        raise PersistenceError(f"Unknown attempt at {path}.")
    try:
        with _exclusive_run(registry):
            if request.mode == "new" and path.exists():
                raise WriteConflict("Attempt already exists. Choose resume mode or an unused attempt ID.")
            if request.mode == "resume" and not path.is_dir():
                raise PersistenceError("Unknown attempt.")
            if request.mode == "resume":
                saved = registry.inspect_saved(run, evaluation=evaluation)
                if isinstance(saved, RecoveryOffer):
                    if (recovery is None or recovery.offer != saved or not _text(recovery.approval_reference)):
                        raise PersistenceError(f"Explicit approval of the current recovery offer is required. {saved}")
                    _validate_pause(run, pause_after_epoch, completed=saved.verified.epoch)
                else:
                    _validate_pause(run, pause_after_epoch, completed=saved.state.progress.completed_epoch)
                    if saved.state.status == "completed":
                        return _report(saved)
                    if not saved.state.progress.completed_epoch:
                        raise PersistenceError("No committed epoch. An explicit fresh start with a new attempt ID is required.")

            if synthetic:
                environment = _configure_environment(run, device)
                inputs = replace(synthetic_inputs, provenance=replace(synthetic_inputs.provenance, environment=environment))
            else:
                inputs = _development_inputs(project, run, evaluation, device, request)
                if campaign is not None and type(campaign) is KaggleCampaign and request.mode == "resume":
                    inputs = campaign.bind_resume_inputs(run, saved, inputs)
            return _continue(registry, run, evaluation, inputs, device, mode=request.mode, model_factory=model_factory,
                             authorization=authorization, recovery=recovery, environment_approval=environment_approval,
                             backup=backup, progress=progress, pause_after_epoch=pause_after_epoch)
    except (Exception, KeyboardInterrupt) as error:
        error.add_note(f"Requested attempt {run.spec.experiment_id}/{run.spec.attempt_id} at {path}.")
        raise


def run_experiment(
    request: RunRequest, *, authorization: StageAuthorization | None = None, execute: bool = False,
    recovery: RecoveryApproval | None = None, environment_approval: str | None = None,
    progress: Callable[[CommittedEpoch], None] | None = None,
    pause_after_epoch: int | None = None, backup: CheckpointBackups | None = None,
    campaign: Campaign | None = None,
) -> AttemptReport:
    """Explicitly create or resume a single development attempt when all gates pass."""
    return _execute(request, authorization=authorization, execute=execute, recovery=recovery,
                    environment_approval=environment_approval, progress=progress, pause_after_epoch=pause_after_epoch,
                    backup=backup, campaign=campaign)


def _run_synthetic_experiment(
    request: RunRequest, inputs: _RunInputs, *, model_factory: Callable[[ResolvedRunConfig], nn.Module],
    authorization: StageAuthorization, recovery: RecoveryApproval | None = None,
    environment_approval: str | None = None, progress: Callable[[CommittedEpoch], None] | None = None,
    pause_after_epoch: int | None = None, backup: CheckpointBackups | None = None,
) -> AttemptReport:
    """Dataset-free test boundary. Artifacts stay under a separate synthetic namespace."""
    return _execute(request, authorization=authorization, execute=True, recovery=recovery,
                    environment_approval=environment_approval, progress=progress,
                    synthetic_inputs=inputs, model_factory=model_factory, pause_after_epoch=pause_after_epoch, backup=backup)
