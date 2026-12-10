"""Kaggle deployment for the reviewed Phase 6 campaign and its saved Colab attempts."""

import hashlib
import shutil
import tarfile
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..colab_provisioning import ReviewedColabSource, implementation_file
from . import runner
from .artifacts import PersistenceError, RecoveryOffer, _json_bytes, _read_json
from .campaign import Campaign, _hash, _persist, _storage_estimate, integration_specs
from .kaggle_backup import KaggleCheckpointBackups
from .reproducibility import establish_cuda_workspace

BASE_REVISION = "3612f8a33704bc595afa6a68e06b60bebe218b02"
BASE_SHA256 = "e0e678fb661a916bac8d451bb20ded6b03b4a3c33b012ba93c3200a95f38b5d6"
ROI_APPROVAL_SHA256 = "0e276cca39e6c1f857367f939b421a182adc1ec342e1404ac70b330208131b13"
OVERLAY_FILES = frozenset({
    "src/training/campaign.py",
    "src/training/runner.py",
    "src/training/kaggle_backup.py",
    "src/training/kaggle_campaign.py",
})
_RESUME = ("pilot_B2_m30_fold_1_s42", "attempt_001")
# Only the two completed 40% pilots used this exact earlier Kaggle overlay.
_PILOT_OVERLAY_HASHES = {
    "src/training/campaign.py": "b29a7a8b19d63b56e5e8625b8f62828b2201bcefbf6405314bdbe08db8b7e5bd",
    "src/training/runner.py": "6ffc1545fd27eabb2b10642c09f4cc3186264be81976ae73da3b18a6b6f9bf9b",
    "src/training/kaggle_backup.py": "976c9ad40c5465e37c71ff34793f48ec384f80c79a05d972826aee2551b74aae",
    "src/training/kaggle_campaign.py": "b1b92682868dcded9b55499cf94d07e7dd4b4e8ddfcda411528f16926dec5780",
}


class KaggleReviewedSource(ReviewedColabSource):
    """Record the real base Git revision and hash the separately reviewed deployment overlay."""

    def __init__(self, base_archive, base_project, overlay, overlay_sha256):
        super().__init__(base_archive, BASE_SHA256, BASE_REVISION)
        object.__setattr__(self, "base_project", Path(base_project))
        object.__setattr__(self, "overlay", Path(overlay))
        object.__setattr__(self, "overlay_sha256", overlay_sha256)

    def verify_base(self):
        return ReviewedColabSource(self.archive, self.archive_sha256, self.git_revision).verify(self.base_project)

    def verify(self, project):
        expected = self.verify_base()
        if _hash(self.overlay) != self.overlay_sha256:
            raise ValueError("Kaggle deployment archive SHA-256 differs from the reviewed digest.")
        with tarfile.open(self.overlay, "r:") as archive:
            members = archive.getmembers()
            if len(members) != len(OVERLAY_FILES) or {row.name for row in members} != OVERLAY_FILES:
                raise ValueError("Kaggle deployment archive has an unexpected file inventory.")
            for member in members:
                if not member.isfile():
                    raise ValueError("Kaggle deployment entries must be regular files.")
                with archive.extractfile(member) as original:
                    expected[member.name] = hashlib.file_digest(original, "sha256").hexdigest()
        actual = {}
        for path in (project / "dataset_integrity.py", *(project / "src").rglob("*"), *(project / "configs").rglob("*")):
            name = path.relative_to(project).as_posix()
            if path.is_symlink():
                raise ValueError(f"Unexpected link in the Kaggle deployment: {name}.")
            if path.is_file() and implementation_file(name):
                actual[name] = _hash(path)
        if actual != expected:
            raise ValueError("Kaggle working source differs from the verified base and deployment archive.")
        return actual


class KaggleCampaign(Campaign):
    """Change storage and deployment provenance while retaining the existing scientific gates."""

    def __post_init__(self):
        if type(self.backup) is not KaggleCheckpointBackups or type(self.source) is not KaggleReviewedSource:
            raise ValueError("Kaggle requires the private checkpoint transport and verified deployment source.")
        super().__post_init__()
        self._base_hashes = self.source.verify_base()

    def prepare(self):
        if not establish_cuda_workspace(self.common):
            raise RuntimeError("Establish the approved cuBLAS workspace before CUDA initialization.")
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(self.device) != (7, 5):
            raise ValueError("Expose one Tesla T4 to the subprocess before importing PyTorch.")
        report = super().prepare()
        integration = []
        for spec in integration_specs():
            saved = self._reconcile(spec)
            if saved is None or saved.state.status != "completed":
                raise PersistenceError("Kaggle requires all four completed and verified integration attempts.")
            integration.append(saved)
        _, recovery = self._recover_a1()
        self._integration_reports = tuple(zip(integration_specs(), integration, strict=True))
        evidence = self._integration_evidence(integration, self._roi_feasibility(), recovery)
        digest = hashlib.sha256(_json_bytes(evidence)).hexdigest()
        if digest != ROI_APPROVAL_SHA256:
            raise PersistenceError("The original ROI evidence no longer matches the approved record.")
        storage = self.backup.storage
        with TemporaryDirectory(prefix="kaggle-probe-", dir=self.artifacts) as stage:
            probe = Path(stage) / "probe.txt"
            probe.write_text("Tumor Paradox private checkpoint transport v1\n")
            version = storage.publish(f"{storage.prefix}-transport", probe, "Synthetic backup preflight")
        report["kaggle"] = {
            "private_storage_owner": storage.owner,
            "private_storage_prefix": storage.prefix,
            "private_quota_free_bytes": storage.free_bytes,
            "transport_probe_version": version,
            "deployment_overlay_sha256": self.source.overlay_sha256,
            "base_revision": self.source.git_revision,
            "approved_roi_evidence_sha256": digest,
        }
        _persist(self.reports, "kaggle-preparation", report["kaggle"])
        return report

    def _drive_free(self):
        return self.backup.storage.free_bytes

    def _check_capacity(self, observed, pending_epochs, runs):
        active_required = _storage_estimate(observed, pending_epochs, runs)
        # Each retained version can contain all data for a 30-epoch attempt.
        # Reserve two additional boundaries per pending attempt.
        per_version = _storage_estimate(observed, 30, 1) - 128 * 1024**2
        remote_required = (pending_epochs + 2 * runs) * (per_version // 2)
        active = shutil.disk_usage(self.artifacts).free
        remote = self.backup.storage.free_bytes
        if active < active_required or remote < remote_required:
            raise PersistenceError(f"Insufficient checkpoint storage. Local {active:,}/{active_required:,} bytes. "
                                   f"Private Kaggle {remote:,}/{remote_required:,} bytes.")
        return {"measured_bytes": observed, "estimated_required_bytes": active_required,
                "estimated_kaggle_version_bytes": remote_required, "local_free_bytes": active,
                "private_kaggle_free_bytes": remote, "pending_maximum_epochs": pending_epochs}

    def _source_matches(self, run, report, *, base_hashes=None):
        accepted = (super()._source_matches(run, report)
                    or super()._source_matches(run, report, base_hashes=self._base_hashes))
        previous_pilot = (run.spec.stage == "roi_pilot" and run.spec.margin_percent == 40
                          and run.spec.attempt_id == "attempt_001" and report.state.status == "completed")
        return accepted or (
            previous_pilot
            and super()._source_matches(run, report, base_hashes={**self._base_hashes, **_PILOT_OVERLAY_HASHES})
        )

    def _roi_feasibility(self):
        return super()._roi_feasibility(reuse_only=True)

    def _integration_evidence(self, reports, stress, recovery):
        evidence = super()._integration_evidence(reports, stress, recovery)
        evidence["implementation"] = self._base_hashes
        return evidence

    def bind_resume_inputs(self, run, saved, inputs):
        if isinstance(saved, RecoveryOffer):
            raise PersistenceError("Review the explicit registry recovery offer before migrating.")
        stored = _read_json(saved.paths["metadata.json"])["provenance"]
        if stored["source_sha256"] == self.source_hashes:
            return inputs
        spec = run.spec
        if ((spec.experiment_id, spec.attempt_id) != _RESUME
                or stored["source_sha256"] != self._base_hashes or stored["git_commit"] != BASE_REVISION
                or saved.state.commit.epoch < 10):
            raise PersistenceError("Only the reviewed epoch-10 migration may retain a previous runtime provenance.")
        _persist(self.reports, "kaggle-resume-provenance", {
            "experiment": spec.experiment_id, "attempt": spec.attempt_id,
            "previous_checkpoint_sha256": saved.state.commit.sha256,
            "original_revision": stored["git_commit"],
            "original_implementation": self._base_hashes, "current_implementation": self.source_hashes,
            "deployment_overlay_sha256": self.source.overlay_sha256,
        })
        return replace(inputs, provenance=replace(inputs.provenance, source_sha256=self._base_hashes))

    def execute(self):
        if not runner._text(self.integration_approval):
            raise PermissionError("Keep the original technical integration execution approval.")
        if self._probe is None:
            raise RuntimeError("Run Kaggle preparation in this session before training.")
        result = super().execute()
        storage = self.backup.storage
        with TemporaryDirectory(prefix="kaggle-evidence-", dir=self.artifacts) as stage:
            archive = Path(stage) / "reports.bundle"
            with archive.open("wb") as stream:
                stream.write(b"TUMOR_REPORTS_V1")
                with tarfile.open(fileobj=stream, mode="w|") as tar:
                    for report in sorted(self.reports.glob("*.json")):
                        tar.add(report, arcname=report.name)
            storage.publish(f"{storage.prefix}-reports", archive, result["status"])
        return result
