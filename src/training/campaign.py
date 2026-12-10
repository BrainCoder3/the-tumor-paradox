"""Run the approved Phase 6 sequence from verified local and Drive boundaries."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tarfile
import warnings
from dataclasses import asdict, dataclass, field, replace
from heapq import nsmallest
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Mapping

import torch

from dataset_integrity import COLAB_BASELINE_SHA256
from scripts.prepare_colab_bundle import extract_bundle

from ..colab_provisioning import ReviewedColabSource
from ..data.splits import read_verified_partitions
from ..evaluation.aggregation import SlicePrediction
from ..evaluation.config import MODELS, load_evaluation_config
from ..evaluation.cross_validation import evaluate_oof
from ..evaluation.statistics import compare_models
from . import runner
from .artifacts import (
    CommitReference, ExperimentRegistry, PersistenceError, RecoveryOffer, _exclusive_file, _json_bytes,
    _metric_details, _path, _read_head, _read_json,
)
from .colab_backup import CheckpointBackups
from .config import (
    FOLDS, ROI_MARGINS, ApprovedFinalDuration, ExperimentSpec, FrozenMargin, ResolvedRunConfig,
    load_training_config,
)
from .reproducibility import verify_cublas

if TYPE_CHECKING:
    from .engine import TrainEpochResult, ValidationEpochResult

LEGACY_REVISION = "cdea1570e44618b83fcbedcf926888cd17f4d62b"
LEGACY_SHA256 = "e37a5e4e91a8572b8852e8dd26eca63bd36f133ea051d2345d1cea8dfec7e981"
LEGACY_EPOCH_ONE = CommitReference(
    "0143b4b9485349119333df15df7bf526", 1,
    "00d7bdc47689fb19c73c2aac3c6cd60e338850082340dc1ea7e651c7c2caac82",
)
DEVELOPMENT_SHA256 = "a8b216c13417bbe0e9f4a95db9efccaf3aae3733fbd9e82d636e269a106771f2"
A1 = ExperimentSpec("integration", "A1", "integration_A1_fold_1_s42", "attempt_001", "fold_1")
# Exact implementation inventory from the reviewed archive that completed A2/B1/B2 before the ROI reporting crash.
_INTEGRATION_PREDECESSOR_REVISION = "e28ab81a8b606eaf3bfca3c67aa49647b38bc439"
_INTEGRATION_PREDECESSOR_IMPLEMENTATION_SHA256 = "f5be7e6937ee5d2cbb03ac2702c6d1b980074daf76f716a103d03f9f778898d1"
_CAMPAIGN_SOURCE_FILE = "src/training/campaign.py"
STRESS_PLAN = ("fold_1, epoch index 0, smallest 16 native ROIs by shorter axis then area, "
               "from one seeded training slice per patient and all validation slices; one optimizer update")
_MIB = 1024**2


class ApprovalRequired(Exception):
    """A verified result is ready for explicit scientific review."""


@dataclass(frozen=True)
class Approval:
    evidence_sha256: str
    execution_reference: str
    decision_reference: str


def integration_specs() -> tuple[ExperimentSpec, ...]:
    return (A1, *(ExperimentSpec(
        "integration", model, f"integration_{model}_fold_1_s42", "attempt_001", "fold_1",
        40 if model.startswith("B") else None,
    ) for model in MODELS[1:]))


def pilot_specs() -> tuple[ExperimentSpec, ...]:
    return tuple(ExperimentSpec("roi_pilot", model, f"pilot_{model}_m{margin}_fold_1_s42",
                                "attempt_001", "fold_1", margin)
                 for margin in ROI_MARGINS for model in ("B1", "B2"))


def primary_specs(margin: FrozenMargin) -> tuple[ExperimentSpec, ...]:
    return tuple(ExperimentSpec("primary", model, f"primary_{model}_{fold}_s42", "attempt_001", fold,
                                frozen_margin=margin if model.startswith("B") else None)
                 for fold in FOLDS for model in MODELS)


def final_specs(margin: FrozenMargin, duration: ApprovedFinalDuration) -> tuple[ExperimentSpec, ...]:
    return tuple(ExperimentSpec("final", model, f"final_{model}_s42", "attempt_001",
                                frozen_margin=margin if model.startswith("B") else None, final_duration=duration)
                 for model in MODELS)


def choose_margin(terminal_scores: Mapping[tuple[str, int], float]) -> tuple[int, dict[int, float]]:
    expected = {(model, margin) for model in ("B1", "B2") for margin in ROI_MARGINS}
    if terminal_scores.keys() != expected or any(not 0 <= score <= 1 for score in terminal_scores.values()):
        raise ValueError("Common margin selection requires all six verified terminal patient Macro F1 scores.")
    means = {margin: (terminal_scores["B1", margin] + terminal_scores["B2", margin]) / 2
             for margin in ROI_MARGINS}
    return max(ROI_MARGINS, key=lambda margin: (means[margin], -margin)), means


def final_epochs(selected_epochs: tuple[int, ...]) -> int:
    if len(selected_epochs) != 20 or any(type(epoch) is not int or not 1 <= epoch <= 30 for epoch in selected_epochs):
        raise ValueError("Final duration requires exactly twenty eligible selected checkpoint epochs.")
    return math.ceil(median(selected_epochs))


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _persist(directory: Path, name: str, report: dict) -> tuple[Path, str]:
    payload = _json_bytes(report)
    digest = hashlib.sha256(payload).hexdigest()
    path = _path(directory, f"{name}-{digest}.json")
    directory.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with TemporaryDirectory(dir=directory, prefix=".report-") as temporary:
            staged = Path(temporary) / path.name
            with staged.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staged, path)
    if path.read_bytes() != payload:
        raise PersistenceError(f"Report read-back verification failed: {path}")
    return path, digest


def _selected_slices(report: runner.AttemptReport) -> tuple[SlicePrediction, ...]:
    with report.paths["slice_predictions.csv"].open(newline="", encoding="utf-8") as stream:
        return tuple(SlicePrediction(
            row["sample_id"], row["patient_id"], int(row["true_class"]), int(row["predicted_class"]),
            tuple(float(row[key]) for key in ("p_meningioma", "p_glioma", "p_pituitary_tumor")),
            row["model"], row["split"], row["fold"],
        ) for row in csv.DictReader(stream))


def _storage_estimate(observed: dict, pending_epochs: int, runs: int) -> int:
    # Reserve a selected checkpoint each epoch, plus growing histories, receipts and metadata.
    return 2 * (pending_epochs * (observed["last_pt"] + observed["best_pt"] + 512 * 1024)
                + runs * (observed["other"] + 2 * _MIB)) + 128 * _MIB


def _snapshot_storage(receipts: list[dict]) -> dict:
    files = [receipt["files"] for receipt in receipts]
    sizes = {name: max(row["size"] for index in files for path, row in index.items() if path.endswith("/" + name))
             for name in ("last.pt", "best.pt")}
    return {"last_pt": sizes["last.pt"], "best_pt": sizes["best.pt"],
            "other": max(sum(row["size"] for path, row in index.items() if not path.endswith(".pt"))
                         for index in files)}


def _roi_resources(result: TrainEpochResult | ValidationEpochResult) -> dict:
    return {"duration_seconds": result.duration_seconds, "peak_allocated_gpu_bytes": result.peak_gpu_memory_bytes,
            "loader_resources": asdict(result.resources) if result.resources is not None else None}


@dataclass
class Campaign:
    project: Path
    artifacts: Path
    backup: CheckpointBackups
    reports: Path
    source: ReviewedColabSource
    legacy_archive: Path
    development_archive: Path
    device: str = "cuda:0"
    integration_approval: str | None = None
    approvals: Mapping[str, Approval] = field(default_factory=dict)
    environment_reviews: Mapping[str, str] = field(default_factory=dict)
    attempt_overrides: Mapping[str, str] = field(default_factory=dict)
    drive_quota_free_bytes: int | None = None

    def __post_init__(self) -> None:
        self.project = self.project.resolve(strict=True)
        self.artifacts = self.artifacts.resolve()
        self.reports = self.reports.resolve(strict=True)
        self.backup.validate_target(self.artifacts)
        if self.reports == self.backup.root or self.reports.is_relative_to(self.artifacts):
            raise ValueError("Use a separate persistent directory for campaign evidence.")
        if self.drive_quota_free_bytes is not None and (
            type(self.drive_quota_free_bytes) is not int or self.drive_quota_free_bytes <= 0
        ):
            raise ValueError("Provide verified free quota bytes as a positive integer.")
        self.registry = ExperimentRegistry(self.artifacts)
        self.common = load_training_config(self.project / "configs/training.json")
        self.evaluation = load_evaluation_config(self.project / "configs/evaluation.json")
        self.source_hashes = self.source.verify(self.project)
        self._legacy_hashes = None
        self._partitions = None
        self._integrity = None
        self._probe = None
        self._observed_storage = None
        self._trusted_authorizations = {}
        self._stage_capacity = {}
        self._capacity_observed_at_start = None
        self._integration_reports = ()

    def _spec(self, spec: ExperimentSpec) -> ExperimentSpec:
        attempt = self.attempt_overrides.get(spec.experiment_id, spec.attempt_id)
        if spec == A1 and attempt != spec.attempt_id:
            raise ValueError("The existing A1 attempt identity is fixed.")
        return replace(spec, attempt_id=attempt)

    def _request(self, spec: ExperimentSpec, mode: str = "new") -> runner.RunRequest:
        return runner.RunRequest(self.project, self.artifacts, spec, self.device, mode,
                                 "remote_development", self.source)

    def prepare(self) -> dict:
        """Verify the current runtime, source, cohort and mounted backup transport."""
        self.artifacts.mkdir(parents=True, exist_ok=True)
        request = self._request(A1)
        # A fixed unused preview identity keeps preparation independent of the legacy attempt.
        preparation = runner.verify_colab_preparation(replace(
            request, spec=replace(A1, experiment_id="campaign_preparation_preview")))
        self._probe = verify_cublas(self.common, torch.device(self.device))
        session, _, _ = runner._development_cohorts(
            self.project, ResolvedRunConfig(self.common, A1), self.evaluation, "remote_development")
        self._integrity = session.integrity
        self._partitions = read_verified_partitions(self.project, self._integrity)
        if (preparation.manifest_sha256.get("dataset_integrity.json") != COLAB_BASELINE_SHA256
                or preparation.held_out_files_opened or preparation.held_out_metadata_slices != 619
                or preparation.membership["train"]["slices"] != 1945
                or preparation.membership["validation"]["slices"] != 500):
            raise PersistenceError("Preparation differs from the approved development-only cohort.")
        subprocess.run([sys.executable, "-m", "unittest", "-q", "test_training_colab_backup"],
                       cwd=self.project, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "",
                           "COLAB_BACKUP_FIXTURE_ROOT": str(self.backup.root)})
        free = self._drive_free()
        self._capacity_observed_at_start = free
        record = asdict(preparation)
        record["source"]["archive"] = str(record["source"]["archive"])
        environment = {key: record.pop(key) for key in (
            "source", "runtime", "dependencies", "gpu_compute_capability", "free_active_storage_bytes",
            "configuration_sha256", "implementation_sha256")}
        environment.update(cublas=self._probe, backup_fixture_verified=True, backup_root=str(self.backup.root),
                           drive_mount_free_bytes=free)
        record["source"] = environment["source"]
        _persist(self.reports, "colab-environment", environment)
        _persist(self.reports, "colab-development", record)
        return {"environment": environment, "development": record}

    def _drive_free(self) -> int:
        if self.backup.root.stat().st_dev == self.artifacts.stat().st_dev:
            raise PersistenceError("The resolved backup directory must be on the mounted Drive filesystem.")
        storage = shutil.disk_usage(self.backup.root)
        if not 0 < storage.free <= storage.total:
            raise PersistenceError("The resolved Drive mount did not report usable free capacity.")
        return storage.free

    def _check_capacity(self, observed: dict, pending_epochs: int, runs: int) -> dict:
        required = _storage_estimate(observed, pending_epochs, runs)
        mounted_free = self._drive_free()
        quota_remaining = self.drive_quota_free_bytes
        if quota_remaining is not None:
            quota_remaining -= max(0, self._capacity_observed_at_start - mounted_free)
        usable = min(mounted_free, quota_remaining) if quota_remaining is not None else mounted_free
        active = shutil.disk_usage(self.artifacts).free
        if usable < required or active < required:
            raise PersistenceError(f"Storage gate needs {required:,} bytes. Drive free {usable:,}; local free {active:,}.")
        return {"measured_bytes": observed, "estimated_required_bytes": required, "drive_mount_free_bytes": mounted_free,
                "operator_verified_quota_remaining_bytes": quota_remaining, "local_free_bytes": active,
                "pending_maximum_epochs": pending_epochs}

    def _run_path(self, spec: ExperimentSpec) -> tuple[ResolvedRunConfig, Path, Path]:
        run = ResolvedRunConfig(self.common, spec)
        local = self.registry.attempt_path(run)
        return run, local, local.relative_to(self.registry.root)

    def _local_report(self, run: ResolvedRunConfig) -> runner.AttemptReport:
        saved = self.registry.inspect_saved(run, evaluation=self.evaluation)
        if isinstance(saved, RecoveryOffer):
            raise PersistenceError(f"Corruption requires review of the registry's explicit recovery offer. {saved}")
        report = runner._report(saved)
        provenance = report.metadata["provenance"]
        expected_manifests = {name: hashlib.sha256(self._integrity.manifest_bytes(name)).hexdigest()
                              for name in provenance["manifest_sha256"]}
        if (provenance["verification_scope"] != "remote_development"
                or provenance["dataset_content_sha256"] != self._integrity.dataset_content_sha256
                or provenance["manifest_sha256"] != expected_manifests
                or not self._source_matches(run, report) or provenance["dirty_files"]
                or provenance["preprocessing_sha256"] != self.source_hashes["configs/preprocessing.json"]):
            raise PersistenceError(f"Saved provenance differs from the reviewed campaign for {run.spec.experiment_id}.")
        fold = run.spec.validation_fold
        for key, subset in (("declared_training", run.training_subset), ("declared_validation", "validation")):
            expected = () if subset == "validation" and fold is None else self._partitions.select(subset, fold=fold)
            if _json_bytes(report.metadata[key]) != _json_bytes([asdict(row) for row in expected]):
                raise PersistenceError("Stored membership differs from the accepted split manifest.")
        return report

    def _source_matches(self, run, report, *, base_hashes=None) -> bool:
        provenance = report.metadata["provenance"]
        current_hashes = self.source_hashes if base_hashes is None else base_hashes
        expected_hashes = self._legacy_source_hashes() if run.spec == A1 else current_hashes
        expected_git = LEGACY_REVISION if run.spec == A1 else self.source.git_revision
        saved_hashes = provenance["source_sha256"]
        source_matches = provenance["git_commit"] == expected_git and saved_hashes == expected_hashes
        if (run.spec in integration_specs()[1:] and report.state.status == "completed"
                and provenance["git_commit"] == _INTEGRATION_PREDECESSOR_REVISION
                and hashlib.sha256(_json_bytes(saved_hashes)).hexdigest()
                == _INTEGRATION_PREDECESSOR_IMPLEMENTATION_SHA256):
            # Reuse completed technical evidence under its original binding. The ROI report fix is
            # the only implementation difference allowed here. Training resumes still require exact source.
            source_matches = (_CAMPAIGN_SOURCE_FILE in current_hashes
                              and {key: value for key, value in saved_hashes.items() if key != _CAMPAIGN_SOURCE_FILE}
                              == {key: value for key, value in current_hashes.items()
                                  if key != _CAMPAIGN_SOURCE_FILE})
        return source_matches

    def _reconcile(self, spec: ExperimentSpec) -> runner.AttemptReport | None:
        run, local, relative = self._run_path(spec)
        latest = self.backup.latest(relative)
        if not os.path.lexists(local):
            if latest is None:
                return None
            snapshot, _, _ = latest
            self.backup.restore(snapshot, self.registry, run, evaluation=self.evaluation)
            print(f"Restored {spec.experiment_id}/{spec.attempt_id} from Drive", flush=True)
        report = self._local_report(run)
        if latest is not None:
            _, local_chain = _read_head(local)
            remote_chain = latest[2]
            if tuple(local_chain[:len(remote_chain)]) != remote_chain:
                raise PersistenceError(f"Local and Drive checkpoint chains disagree for {spec.experiment_id}.")
        if report.state.status == "completed" and (latest is None or latest[2][-1] != report.state.commit):
            with self.registry.execution_lock():
                self.backup.publish(local, report.state.commit)
        return report

    def _completed(self, spec: ExperimentSpec) -> runner.AttemptReport:
        run, _, relative = self._run_path(spec)
        report = self._local_report(run)
        latest = self.backup.latest(relative)
        if report.state.status != "completed" or latest is None or latest[2][-1] != report.state.commit:
            raise PersistenceError(f"Expected verified local and Drive completion for {spec.experiment_id}.")
        return report

    def _legacy_source(self) -> ReviewedColabSource:
        return ReviewedColabSource(self.legacy_archive, LEGACY_SHA256, LEGACY_REVISION)

    def _legacy_project(self) -> Path:
        project = self.project.parent / f"tumor_paradox_a1_{LEGACY_REVISION[:12]}"
        legacy = self._legacy_source()
        if _hash(self.legacy_archive) != LEGACY_SHA256:
            raise ValueError("The A1 recovery archive differs from its original reviewed digest.")
        if not project.exists():
            with TemporaryDirectory(dir=project.parent, prefix=".a1-source-") as stage:
                extracted = Path(stage) / "project"
                extracted.mkdir()
                with tarfile.open(self.legacy_archive, "r:") as archive:
                    archive.extractall(extracted, filter="data")
                legacy.verify(extracted)
                extracted.rename(project)
        self._legacy_hashes = legacy.verify(project)
        return project

    def _legacy_source_hashes(self) -> dict[str, str]:
        if self._legacy_hashes is None:
            self._legacy_project()
        return self._legacy_hashes

    def _original_a1_snapshot(self) -> tuple[Path, dict]:
        _, _, relative = self._run_path(A1)
        parent = _path(self.backup.root, *relative.parts)
        prefix = f"epoch-01-{LEGACY_EPOCH_ONE.generation}-"
        for path in sorted(parent.glob(f"{prefix}*")):
            if not (path / "verified-backup.json").exists():
                continue
            receipt = self.backup.inspect(path)
            if receipt["commit"] == asdict(LEGACY_EPOCH_ONE):
                return path, receipt
        raise PersistenceError("The pinned A1 epoch-1 Drive snapshot could not be verified.")

    def _recover_a1(self) -> tuple[runner.AttemptReport, dict]:
        run, local, relative = self._run_path(A1)
        original, _ = self._original_a1_snapshot()
        latest = self.backup.latest(relative)
        if latest is None or LEGACY_EPOCH_ONE not in latest[2]:
            raise PersistenceError("The A1 backup chain does not descend from its saved epoch-1 pause.")
        if not local.exists() and latest[2][-1] == LEGACY_EPOCH_ONE:
            self.backup.restore(original, self.registry, run, evaluation=self.evaluation)
            verified = self._local_report(run)
            if verified.state.status != "interrupted" or verified.state.next_epoch != 2:
                raise PersistenceError("Expected the verified A1 controlled pause with epoch 2 next.")
            _persist(self.reports, "a1-drive-restore", {
                "epoch_one": asdict(verified.state.commit), "snapshot": original.name,
                "next_epoch": 2, "legacy_archive_sha256": LEGACY_SHA256,
            })
            print(f"Restored A1 epoch 1 from {original}; epoch 2 is next.", flush=True)
        restore = {"epoch_one": asdict(LEGACY_EPOCH_ONE), "snapshot": original.name,
                   "next_epoch": 2, "legacy_archive_sha256": LEGACY_SHA256}
        digest = hashlib.sha256(_json_bytes(restore)).hexdigest()
        path = _path(self.reports, f"a1-drive-restore-{digest}.json")
        if not path.is_file() or _hash(path) != digest:
            raise PersistenceError("A1 requires a recorded Drive restore into a fresh registry before continuation.")
        report = self._reconcile(A1)
        if report.state.status != "completed":
            if not 1 <= report.state.progress.completed_epoch <= 2:
                raise PersistenceError("A1 requires its original committed epoch before resuming.")
            legacy = self._legacy_project()
            if not (legacy / "Data").exists():
                extract_bundle(self.development_archive, legacy, DEVELOPMENT_SHA256)
            args = [
                str(self.artifacts), str(self.backup.root), str(self.legacy_archive), self.device,
                self.integration_approval, self.environment_reviews.get(f"{A1.experiment_id}/{A1.attempt_id}", ""),
                LEGACY_REVISION, LEGACY_SHA256,
            ]
            subprocess.run([sys.executable, "-c", _LEGACY_RESUME, *args], cwd=legacy, check=True,
                           env={**os.environ, "PYTHONPATH": "", "CUBLAS_WORKSPACE_CONFIG": self._probe["workspace"]})
            report = self._reconcile(A1)
        evidence = report.integration_evidence
        if (report.state.status != "completed" or [row["epoch"] for row in report.state.history] != [1, 2]
                or not any(entry["epoch"] == 1 and entry["status"] == "running"
                           and (entry["reason"] or "").startswith("Resume from verified epoch 1.")
                           for entry in evidence["observations"]["lifecycle"])):
            raise PersistenceError("A1 did not verify recovery and continuation from epoch 1 to epoch 2.")
        return report, {**restore, "restore_report_sha256": digest, "continued_epoch": 2,
                        "source_revision": LEGACY_REVISION}

    @staticmethod
    def _progress(event: runner.CommittedEpoch) -> None:
        row = event.metrics
        print(f"{event.experiment_id}/{event.attempt_id} | epoch {event.epoch}/{event.maximum_epochs}"
              f" | {event.duration_seconds:.1f} s through backup | train loss {row['train_loss']:.4f}"
              f" | validation patient Macro F1 {row['validation_patient_macro_f1']}", flush=True)

    def _launch(self, spec: ExperimentSpec, authorization: runner.StageAuthorization,
                saved: runner.AttemptReport | None) -> runner.AttemptReport:
        label = f"{spec.experiment_id}/{spec.attempt_id}"
        if saved is not None and saved.state.status == "completed":
            print(f"Verified completion, skipping {label}", flush=True)
            return saved
        if saved is not None and not saved.state.progress.completed_epoch:
            raise PersistenceError(f"{label} has no committed checkpoint. Review and provide a fresh attempt ID.")
        mode = "resume" if saved is not None else "new"
        print(f"{mode.capitalize()} {label}", flush=True)
        request = self._request(spec, mode)
        runner.run_experiment(request, authorization=authorization, execute=True, progress=self._progress,
                              environment_approval=self.environment_reviews.get(label), backup=self.backup,
                              campaign=None if spec.stage == "integration" else self)
        return self._completed(spec)

    def _sequence(self, specs: tuple[ExperimentSpec, ...], authorization: runner.StageAuthorization,
                  results: dict) -> list[runner.AttemptReport]:
        specs = tuple(self._spec(spec) for spec in specs)
        planned = [(spec, self._reconcile(spec)) for spec in specs]
        if specs[0].stage != "integration":
            pending = [(spec, saved) for spec, saved in planned if saved is None or saved.state.status != "completed"]
            budgets = [ResolvedRunConfig(self.common, spec).maximum_epochs
                       - (saved.state.progress.completed_epoch if saved is not None else 0)
                       for spec, saved in pending]
            if pending:
                capacity = self._check_capacity(self._observed_storage, sum(budgets), len(pending))
                self._stage_capacity[specs[0].stage] = capacity
                _persist(self.reports, f"{specs[0].stage}-storage", capacity)
                print(f"Storage verified for {len(pending)} pending runs. Estimated bytes "
                      f"{capacity['estimated_required_bytes']:,}.", flush=True)
        reports = []
        for spec, saved in planned:
            report = self._launch(spec, authorization, saved)
            self._record(results, spec, report)
            reports.append(report)
        return reports

    @staticmethod
    def _record(results: dict, spec: ExperimentSpec, report: runner.AttemptReport) -> None:
        results["experiments"].append({
            "stage": spec.stage, "model": spec.model_id, "fold": spec.validation_fold,
            "experiment": spec.experiment_id, "attempt": spec.attempt_id, "status": report.state.status,
            "completed_epochs": report.state.progress.completed_epoch,
            "selected_epoch": report.state.selected.selection.epoch, "commit": asdict(report.state.commit),
            "selection_reason": report.final_metrics["selection_reason"],
            "history": report.state.history, "validation": report.final_metrics["validation"],
            "selected_sha256": report.final_metrics["selected_sha256"],
        })

    def _integration_evidence(self, reports: list[runner.AttemptReport], stress: dict, recovery: dict) -> dict:
        receipts, attempts, ranges = [], [], {}
        for spec, report in zip(map(self._spec, integration_specs()), reports, strict=True):
            _, _, relative = self._run_path(spec)
            latest = self.backup.latest(relative)
            if latest is None or latest[2][-1] != report.state.commit:
                raise PersistenceError("Integration completion requires a verified Drive snapshot.")
            epoch_receipts = {}
            parent = latest[0].parent
            for epoch in (1, 2):
                candidates = [path for path in sorted(parent.glob(f"epoch-{epoch:02d}-*"))
                              if (path / "verified-backup.json").exists()]
                for path in candidates:
                    if _read_json(path / "verified-backup.json")["commit"] == latest[1]["commit"]:
                        continue
                    receipt = self.backup.inspect(path)
                    if CommitReference(**receipt["commit"]) in latest[2]:
                        epoch_receipts[epoch] = receipt
                if epoch not in epoch_receipts:
                    raise PersistenceError(f"No separately verified epoch-{epoch} backup for {spec.experiment_id}.")
            evidence = report.integration_evidence
            if (evidence["scope"] != "remote_development" or not evidence["finalization_verified"]
                    or not evidence["patient_separation_verified"] or evidence["completed_epochs"] != 2
                    or evidence["terminal_selected_epoch"] != 2 or evidence["physical_batch_limits"] != {
                        "training": 4, "validation": 4}
                    or any(row["optimizer_updates"] != 122 or row["train_slices"] != 1945
                           or row["validation_slices"] != 500 or row["validation_patients"] != 38
                           for row in report.state.history)
                    or any(item["device"] != self.device or not item["gpu_model"]
                           for item in evidence["observations"]["epochs"])
                    or any("out of memory" in (event["reason"] or "").lower()
                           for event in evidence["observations"]["lifecycle"])):
                raise PersistenceError(f"Integration acceptance evidence failed for {spec.experiment_id}.")
            receipts.append(latest[1])
            attempts.append({"experiment": spec.experiment_id, "attempt": spec.attempt_id,
                             "commit": asdict(report.state.commit), "evidence": evidence,
                             "source_revision": report.metadata["provenance"]["git_commit"],
                             "epoch_backups": {epoch: {"commit": receipt["commit"], "seconds": receipt["seconds"]}
                                               for epoch, receipt in epoch_receipts.items()}})
            ranges[spec.model_id] = [row["train_seconds"] + row["validation_seconds"] for row in report.state.history]
        self._observed_storage = _snapshot_storage(receipts)
        return {"protocol": "phase_6_3", "schema": 1, "implementation": self.source_hashes,
                "git_revision": self.source.git_revision, "archive_sha256": self.source.archive_sha256,
                "dataset_content_sha256": self._integrity.dataset_content_sha256,
                "manifest_sha256": reports[1].metadata["provenance"]["manifest_sha256"],
                "scope": "remote_development", "held_out_files_opened": self._integrity.test_files_opened,
                "coverage_verified": {"development_slices": len(self._integrity.development_paths),
                                      "development_patients": self._integrity.development_patients,
                                      "held_out_metadata_slices": self._integrity.held_out_metadata_slices},
                "integration_authorization": self.integration_approval, "roi_feasibility": stress,
                "a1_recovery": recovery,
                "cublas": self._probe, "attempts": attempts, "measured_checkpoint_bytes": self._observed_storage,
                "observed_epoch_compute_seconds": ranges,
                "estimate_seconds_before_backup_and_finalization": {
                    "roi_pilots_from_40_percent_integration": 45 * sum(max(ranges[m]) for m in ("B1", "B2")),
                    "primary_maximum_from_fold_1_integration": 150 * sum(max(row) for row in ranges.values())},
                "projected_checkpoint_storage_bytes_at_maximum_budget": {
                    "pilots": _storage_estimate(self._observed_storage, 90, 6),
                    "primary": _storage_estimate(self._observed_storage, 600, 20),
                    "final_upper_bound": _storage_estimate(self._observed_storage, 120, 4),
                },
                "limitations": ["Times are extrapolations from Fold 1; other folds and ROI margins vary.",
                                "GPU determinism remains best effort for operations outside the cuBLAS probe."]}

    def _approve(self, stage: str, record: dict) -> tuple[Approval, Path, str]:
        path, digest = _persist(self.reports, f"review-before-{stage}", record)
        approval = self.approvals.get(stage)
        if approval is None:
            raise ApprovalRequired(f"{stage} awaits approval of {path.name}. Evidence SHA-256 {digest}.")
        if (type(approval) is not Approval or approval.evidence_sha256 != digest
                or not runner._text(approval.execution_reference) or not runner._text(approval.decision_reference)):
            raise ApprovalRequired(f"Approval for {stage} must match {path.name} with both approval references.")
        _persist(self.reports, f"authorization-{stage}", asdict(approval))
        return approval, path, digest

    def _authorize(self, authorization: runner.StageAuthorization, specs: tuple[ExperimentSpec, ...]) -> None:
        self._trusted_authorizations[authorization.stage] = (authorization, tuple(map(self._spec, specs)))

    def verify_request(self, request: runner.RunRequest, authorization: runner.StageAuthorization,
                       backup: CheckpointBackups) -> None:
        """The runner accepts only requests enabled by this verified campaign sequence."""
        trusted = self._trusted_authorizations.get(request.spec.stage)
        if (trusted is None or trusted[0] != authorization or request.spec not in trusted[1]
                or request != self._request(request.spec, request.mode) or backup is not self.backup
                or request.spec.stage not in self._stage_capacity):
            raise PermissionError("No matching verified campaign authorization and capacity check for this request.")
        integration = authorization.integration
        if _hash(Path(integration.reference)) != integration.report_sha256:
            raise PersistenceError("Approved integration evidence changed after review.")
        # Each prerequisite was fully verified against Drive, the active registry and accepted cohort.
        # The immutable commit identity must still match immediately before launch.
        checks = [(self._spec(spec), refs.state.commit) for spec, refs in self._integration_reports]
        for stage, rows in (("roi_pilot", authorization.pilots), ("primary", authorization.primary)):
            if not rows:
                continue
            candidates = pilot_specs() if stage == "roi_pilot" else primary_specs(authorization.frozen_margin)
            by_id = {row.experiment_id: row for row in rows}
            for spec in map(self._spec, candidates):
                _, path, _ = self._run_path(spec)
                _, chain = _read_head(path)
                if chain[-1].sha256 != by_id[spec.experiment_id].commit_sha256:
                    raise PersistenceError("An approved prerequisite commit changed after verification.")
        for spec, commit in checks:
            _, path, _ = self._run_path(spec)
            if _read_head(path)[1][-1] != commit:
                raise PersistenceError("An integration commit changed after verification.")
        capacity = self._stage_capacity[request.spec.stage]
        # A fresh free-space observation catches mount or capacity loss between runs.
        run, local, _ = self._run_path(request.spec)
        completed = _read_head(local)[1][-1].epoch if request.mode == "resume" else 0
        self._check_capacity(capacity["measured_bytes"], run.maximum_epochs - completed, 1)

    def _prerequisites(self, specs: tuple[ExperimentSpec, ...], reports: list[runner.AttemptReport]) -> tuple:
        return tuple(runner.CompletedPrerequisite(
            spec.model_id, spec.validation_fold, ResolvedRunConfig(self.common, spec).margin_percent,
            report.state.selected.selection.epoch, spec.experiment_id, spec.attempt_id, report.state.commit.sha256,
        ) for spec, report in zip(map(self._spec, specs), reports, strict=True))

    def _comparison(self, specs: tuple[ExperimentSpec, ...], reports: list[runner.AttemptReport]) -> dict:
        by_model = {model: [] for model in MODELS}
        losses = {model: {} for model in MODELS}
        for spec, report in zip(specs, reports, strict=True):
            by_model[spec.model_id].extend(_selected_slices(report))
            losses[spec.model_id][spec.validation_fold] = report.final_metrics["validation"]["mean_cross_entropy"]
        folds = {model: evaluate_oof(rows, self._partitions, model=model, config=self.evaluation)
                 for model, rows in by_model.items()}
        if any(len(row.slice_predictions) != 2445 or len(row.patient_predictions) != 186 for row in folds.values()):
            raise PersistenceError("Out-of-fold evaluation does not cover the accepted development cohort.")
        paired = compare_models({model: row.patient_predictions for model, row in folds.items()},
                                self._partitions.select("development"), config=self.evaluation)

        def metrics(row):
            return {"slice": _metric_details(row.slice), "patient": _metric_details(row.patient)}

        return {"evaluation_sha256": self.evaluation.sha256, "scope": "development_out_of_fold",
                "models": {model: {"folds": {fold: metrics(value) for fold, value in row.folds.items()},
                                   "fold_summary": {name: asdict(value) for name, value in row.fold_summary.items()},
                                   "pooled": metrics(row.pooled), "fold_validation_loss": losses[model]}
                           for model, row in folds.items()},
                "paired_patient_macro_f1": asdict(paired)}

    def execute(self) -> dict:
        """Run eligible stages sequentially and return a summary at the next approval gate."""
        if self._probe is None:
            raise RuntimeError("Complete automated preparation in this runtime before launching.")
        results = {"experiments": []}
        self._trusted_authorizations.clear()
        self._stage_capacity.clear()
        with _exclusive_file(self.artifacts / ".campaign.lock", "Another campaign is active in this runtime."):
            try:
                self._execute_stages(results)
                results["status"] = "Final development models verified and backed up."
            except ApprovalRequired as pending:
                results["status"] = str(pending)
            except (Exception, KeyboardInterrupt) as error:
                results["status"] = f"Stopped during campaign. {type(error).__name__}: {error}"
                try:
                    _persist(self.reports, "campaign-stopped", results)
                except (OSError, ValueError, PersistenceError) as report_error:
                    error.add_note(f"Could not save the stop summary. {report_error}")
                raise
            finally:
                self._trusted_authorizations.clear()
                self._stage_capacity.clear()
        _persist(self.reports, "campaign-summary", results)
        return results

    def _execute_stages(self, results: dict) -> None:
        if not runner._text(self.integration_approval):
            raise ApprovalRequired("Integration awaits explicit A1 resume, A2/B1/B2 and ROI stress execution approval.")
        _, receipt = self._original_a1_snapshot()
        initial_size = max(row["size"] for path, row in receipt["files"].items() if path.endswith("/last.pt"))
        self._check_capacity({"last_pt": initial_size, "best_pt": initial_size, "other": 2 * _MIB}, 8, 4)
        integration, recovery = self._recover_a1()
        self._record(results, A1, integration)
        specs = integration_specs()
        integration_auth = runner.StageAuthorization("integration", self.integration_approval)
        main_reports = [integration, *self._sequence(specs[1:], integration_auth, results)]
        self._integration_reports = tuple(zip(specs, main_reports, strict=True))
        stress = self._roi_feasibility()
        evidence = self._integration_evidence(main_reports, stress, recovery)
        results["integration_storage"] = evidence["measured_checkpoint_bytes"]
        pilot_approval, evidence_path, digest = self._approve("roi_pilot", evidence)
        evidence_ref = runner.IntegrationEvidence(str(evidence_path), digest)
        pilot_auth = runner.StageAuthorization("roi_pilot", pilot_approval.execution_reference, integration=evidence_ref)
        pilots = pilot_specs()
        self._authorize(pilot_auth, pilots)
        pilot_reports = self._sequence(pilots, pilot_auth, results)
        pilot_refs = self._prerequisites(pilots, pilot_reports)
        terminal_scores = {(ref.model_id, ref.margin_percent): report.final_metrics["validation"]["patient"]["macro_f1"]
                           for ref, report in zip(pilot_refs, pilot_reports, strict=True)}
        margin, means = choose_margin(terminal_scores)
        results["roi_margin"] = {"proposed_percent": margin, "mean_patient_macro_f1": means}
        primary_approval, _, _ = self._approve("primary", {
            "integration_evidence_sha256": digest, "pilot_approval": asdict(pilot_approval),
            "pilots": [{"run": asdict(ref), "epoch_15_patient_macro_f1": terminal_scores[ref.model_id, ref.margin_percent]}
                       for ref in pilot_refs], **results["roi_margin"],
        })
        frozen = FrozenMargin(margin, primary_approval.decision_reference)
        results["roi_margin"]["approval_reference"] = frozen.approval_reference
        primary_auth = runner.StageAuthorization("primary", primary_approval.execution_reference, evidence_ref,
                                                 pilot_refs, frozen)
        primaries = primary_specs(frozen)
        self._authorize(primary_auth, primaries)
        primary_reports = self._sequence(primaries, primary_auth, results)
        primary_refs = self._prerequisites(primaries, primary_reports)
        comparison = self._comparison(primaries, primary_reports)
        results["comparison"] = comparison
        _, comparison_digest = _persist(self.reports, "development-comparison", comparison)
        duration = final_epochs(tuple(ref.selected_epoch for ref in primary_refs))
        results["final_plan"] = {"epochs": duration, "t_max": duration, "models": MODELS,
                                 "development_slices": 2445, "development_patients": 186}
        final_approval, _, _ = self._approve("final", {
            "integration_evidence_sha256": digest, "primary_approval": asdict(primary_approval),
            "comparison_sha256": comparison_digest, "common_margin": asdict(frozen),
            "primary": [asdict(ref) for ref in primary_refs], **results["final_plan"],
        })
        approved_duration = ApprovedFinalDuration(duration, final_approval.decision_reference)
        results["final_plan"]["approval_reference"] = approved_duration.approval_reference
        final_auth = runner.StageAuthorization("final", final_approval.execution_reference, evidence_ref, pilot_refs,
                                               frozen, primary_refs, approved_duration)
        finals = final_specs(frozen, approved_duration)
        self._authorize(final_auth, finals)
        self._sequence(finals, final_auth, results)

    def _roi_feasibility(self, *, reuse_only: bool = False) -> dict:
        """Run the four reviewable short technical checks with the unchanged engine."""
        from ..architecture_validation import _sample_training_indices
        from ..data.batching import collate_native
        from .engine import PreparedEpoch, train_epoch, validate_epoch
        from .optimization import build_optimizer
        from .reproducibility import build_matched_model, configure_determinism, training_order

        # A binding-specific index enables a skip after a fresh runtime without trusting a loose report.
        binding = {"source_sha256": self.source.archive_sha256,
                   "data_sha256": self._integrity.dataset_content_sha256,
                   "manifest_sha256": {name: hashlib.sha256(self._integrity.manifest_bytes(name)).hexdigest()
                                       for name in ("patient_splits.csv", "slice_splits.csv", "split_config.json",
                                                    "dataset_integrity.json")},
                   "plan": STRESS_PLAN, "approval": self.integration_approval}
        slug = hashlib.sha256(_json_bytes(binding)).hexdigest()
        completed = []
        selected_by_margin = {}
        for spec in pilot_specs():
            if spec.margin_percent == 40:
                continue
            name = f"technical-roi-{spec.model_id}-{spec.margin_percent}-{slug}"
            candidates = tuple(self.reports.glob(f"{name}-*.json"))
            if len(candidates) > 1:
                raise PersistenceError(f"Conflicting technical ROI evidence for {spec.model_id}.")
            if candidates:
                record = _read_json(candidates[0])
                if (_hash(candidates[0]) != candidates[0].stem.split("-")[-1] or record["binding"] != binding
                        or record["model"] != spec.model_id or record["margin_percent"] != spec.margin_percent
                        or record["train_slices"] != 16 or record["validation_slices"] != 16
                        or record["optimizer_updates"] != 1 or not record["runtime"]["device"].startswith("cuda:")):
                    raise PersistenceError(f"Technical ROI evidence failed verification for {spec.model_id}.")
                completed.append(record)
                continue

            if reuse_only:
                raise PersistenceError("Kaggle requires the approved original technical ROI evidence.")

            run = ResolvedRunConfig(self.common, spec)
            print(f"Technical ROI check {spec.model_id} at {spec.margin_percent}%", flush=True)
            device = torch.device(self.device)
            if run.margin_percent not in selected_by_margin:
                session, _, _ = runner._development_cohorts(self.project, run, self.evaluation, "remote_development")
                selected = []
                for validation in (False, True):
                    view = session.dataset("validation" if validation else "train", fold="fold_1", input_kind="roi",
                                           margin_percent=run.margin_percent, epoch=None if validation else 0,
                                           augment=not validation)
                    indices = (range(len(view)) if validation else
                               _sample_training_indices(view, self.common.reproducibility.master_seed))
                    selected.append(sorted(nsmallest(16, ((index, view[index]) for index in indices),
                                                       key=_roi_geometry), key=lambda row: row[0]))
                selected_by_margin[run.margin_percent] = (session, *selected)
            session, train, validation = selected_by_margin[run.margin_percent]

            def prepared(pairs, *, validating):
                view = session.dataset("validation" if validating else "train", fold="fold_1", input_kind="roi",
                                       margin_percent=run.margin_percent, epoch=None if validating else 0,
                                       augment=not validating)
                ordered = pairs if validating else training_order(pairs, run, epoch_index=0)
                samples = [sample for _, sample in ordered]
                window = 4 if validating else 16
                batches = tuple(collate_native(samples[start:start + window], max_batch_size=4)
                                for start in range(0, len(samples), window))
                return PreparedEpoch(run, 0, validating, tuple(view.records[index] for index, _ in ordered), batches)

            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter("always")
                configure_determinism(self.common, device=device)
                model = build_matched_model(run).to(device)
                optimizer = build_optimizer(run, model)
                train_result = train_epoch(model, optimizer, prepared(train, validating=False), device=device)
                val_result = validate_epoch(model, prepared(validation, validating=True), self.evaluation,
                                            device=device)
            if train_result.optimizer_updates != 1 or train_result.slice_count != 16 or val_result.slice_count != 16:
                raise PersistenceError("The technical ROI check failed its expected coverage.")
            record = {"binding": binding, "model": spec.model_id, "margin_percent": spec.margin_percent,
                      "runtime": asdict(runner.inspect_runtime(self.device)),
                      "train_slices": train_result.slice_count, "optimizer_updates": train_result.optimizer_updates,
                      "train_sample_ids": train_result.sample_ids,
                      "validation_slices": val_result.slice_count,
                      "validation_sample_ids": [row.sample_id for row in val_result.slice_predictions],
                      "training_resources": _roi_resources(train_result),
                      "validation_resources": _roi_resources(val_result),
                      "training_micro_batches": train_result.micro_batch_count,
                      "validation_batches": val_result.physical_batch_count,
                      "train_native_shapes": {sample.metadata.sample_id: sample.image.shape[-2:]
                                              for _, sample in train},
                      "validation_native_shapes": {sample.metadata.sample_id: sample.image.shape[-2:]
                                                   for _, sample in validation},
                      "warnings": sorted({str(warning.message) for warning in observed})}
            _persist(self.reports, name, record)
            completed.append(record)
        for margin in (20, 30):
            first, second = [record for record in completed if record["margin_percent"] == margin]
            for key in ("train_sample_ids", "validation_sample_ids"):
                if tuple(first[key]) != tuple(second[key]) or len(set(first[key])) != 16:
                    raise PersistenceError(f"ROI checks disagree on paired sample coverage at {margin}%.")
        return {"plan": STRESS_PLAN, "checks": completed}


def _roi_geometry(item) -> tuple[int, int, int]:
    index, sample = item
    height, width = sample.image.shape[-2:]
    return min(height, width), height * width, index


_LEGACY_RESUME = """
from pathlib import Path
import sys

from src.colab_provisioning import ReviewedColabSource
from src.training import runner
from src.training.colab_backup import CheckpointBackups
from src.training.config import ExperimentSpec

artifacts, backups, archive, device, approval, env_review, revision, digest = sys.argv[1:]
spec = ExperimentSpec("integration", "A1", "integration_A1_fold_1_s42", "attempt_001", "fold_1")
request = runner.RunRequest(Path.cwd(), Path(artifacts), spec, device, "resume", "remote_development",
                            ReviewedColabSource(Path(archive), digest, revision))
def progress(event):
    print(f"A1 original attempt | epoch {event.epoch}/{event.maximum_epochs} | "
          f"{event.duration_seconds:.1f} s through verified Drive backup", flush=True)
result = runner.run_experiment(request, execute=True, authorization=runner.StageAuthorization("integration", approval),
                               environment_approval=env_review or None, progress=progress,
                               backup=CheckpointBackups(Path(backups)))
if result.state.status != "completed":
    raise RuntimeError("A1 original attempt did not complete.")
"""
