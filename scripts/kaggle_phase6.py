"""Bootstrap the pinned Kaggle Phase 6 deployment and launch only on explicit request."""

import base64
import hashlib
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

_BASE_SHA = "e0e678fb661a916bac8d451bb20ded6b03b4a3c33b012ba93c3200a95f38b5d6"
_RECOVERY_SHA = "18f34811349a19084198addb9ae535bc809a97ef13ea3c48ad5a8a425991c3ae"
_DEVELOPMENT_SHA = "a8b216c13417bbe0e9f4a95db9efccaf3aae3733fbd9e82d636e269a106771f2"
_OVERLAY_MEMBERS = {"src/training/" + name for name in
                    ("campaign.py", "runner.py", "kaggle_backup.py", "kaggle_campaign.py")}


def _input(name):
    matches = list(Path("/kaggle/input").rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f"Attach exactly one private input file named {name}. Found {len(matches)}.")
    return matches[0]


def _checked_source(encoded_name, destination, expected_sha):
    decoded = base64.b64decode(_input(encoded_name).read_bytes())
    if hashlib.sha256(decoded).hexdigest() != expected_sha:
        raise ValueError(f"{encoded_name} differs from its pinned source digest.")
    destination.write_bytes(decoded)


def _extract_seed(root):
    with _input("campaign-recovery.bundle").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _RECOVERY_SHA:
            raise ValueError("Recovery input differs from its verified checksum.")
        stream.seek(0)
        if stream.read(16) != b"TUMOR_CAMPAIGN_1":
            raise ValueError("Invalid recovery input header.")
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            archive.extractall(root, filter="data")


def _bootstrap(root, overlay_sha):
    # Stage a fresh layout atomically. Successful checkpoints are never overwritten by the seed.
    with TemporaryDirectory(prefix=".phase6-setup-", dir=root.parent) as temp:
        stage = Path(temp) / "deployment"
        stage.mkdir()
        _checked_source("reviewed-source.b64.txt", stage / "source.tar", _BASE_SHA)
        _checked_source("reviewed-kaggle-overlay-v5.b64.txt", stage / "overlay.tar", overlay_sha)
        with tarfile.open(stage / "source.tar", "r:") as archive:
            archive.extractall(stage / "base", filter="data")
        shutil.copytree(stage / "base", stage / "project")
        with tarfile.open(stage / "overlay.tar", "r:") as archive:
            members = archive.getmembers()
            if len(members) != len(_OVERLAY_MEMBERS) or {item.name for item in members} != _OVERLAY_MEMBERS:
                raise ValueError("Unexpected Kaggle source overlay inventory.")
            if not all(row.isfile() for row in members):
                raise ValueError("Expected regular files in the Kaggle source overlay.")
            archive.extractall(stage / "project", filter="data")
        _extract_seed(stage)
        with _input("development.bundle").open("rb") as original, (stage / "development.tar").open("xb") as target:
            if original.read(16) != b"TUMOR_DEV_TAR_V1":
                raise ValueError("Invalid development input header.")
            shutil.copyfileobj(original, target)
        stage.rename(root)


def main():
    mode, raw = sys.argv[1:]
    if mode not in ("prepare", "execute"):
        raise ValueError("Choose prepare or execute.")
    settings = json.loads(raw)
    overlay_sha = settings["overlay_sha256"]
    if len(overlay_sha) != 64 or any(letter not in "0123456789abcdef" for letter in overlay_sha):
        raise ValueError("Set the reviewed Kaggle source overlay checksum.")
    if mode == "execute" and settings["run_campaign"] is not True:
        raise PermissionError("Enable the master execution switch to launch the campaign.")

    root = Path("/kaggle/working") / f"phase6-{overlay_sha[:12]}"
    if not root.exists():
        _bootstrap(root, overlay_sha)
    project = root / "project"
    os.chdir(project)
    sys.path.insert(0, str(project))
    from scripts.prepare_colab_bundle import extract_bundle
    from src.training.campaign import Approval
    from src.training.kaggle_backup import KaggleCheckpointBackups, PrivateKaggleDatasets
    from src.training.kaggle_campaign import KaggleCampaign, KaggleReviewedSource
    from src.training.campaign import pilot_specs

    source = KaggleReviewedSource(root / "source.tar", root / "base", root / "overlay.tar", overlay_sha)
    source.verify(project)
    if not (project / "Data").exists():
        summary = extract_bundle(root / "development.tar", project, _DEVELOPMENT_SHA)
        print(f"Verified {len(summary.development_paths)} development MRI files. Held-out files opened: "
              f"{summary.test_files_opened}.", flush=True)
    storage = PrivateKaggleDatasets(settings["owner"], settings["prefix"], settings["private_free_bytes"])
    backup = root / "campaign-backup"
    campaign = KaggleCampaign(
        project, root / "active", KaggleCheckpointBackups(backup / "experiments", storage),
        backup / "reports", source, root / "legacy-source.tar", root / "development.tar",
        integration_approval=settings["integration_approval"],
        approvals={stage: Approval(*entry) for stage, entry in settings["approvals"].items()},
        environment_reviews=settings["environment_reviews"], attempt_overrides=settings["attempt_overrides"],
    )
    preparation = campaign.prepare()
    print("Private Kaggle backup readback verified. Strict cuBLAS and development-only checks passed.", flush=True)
    pending = next((spec for spec in pilot_specs() if spec.experiment_id == "pilot_B2_m30_fold_1_s42"))
    saved = campaign._reconcile(campaign._spec(pending))
    if saved is None:
        raise RuntimeError("The original B2 30% attempt must be verified before running the campaign.")
    if saved.state.status == "completed":
        print(f"{pending.experiment_id} completed at epoch {saved.state.commit.epoch}.", flush=True)
    else:
        print(f"{pending.experiment_id}/{pending.attempt_id}: next epoch {saved.state.next_epoch}.", flush=True)
    print("Preparation evidence", json.dumps(preparation["kaggle"], sort_keys=True), flush=True)
    if mode == "prepare":
        print("Preparation complete. No training was launched.", flush=True)
    else:
        result = campaign.execute()
        (root / "latest-result.json").write_text(json.dumps(result, indent=2))
        print(result["status"], flush=True)


if __name__ == "__main__":
    main()
