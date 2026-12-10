"""Dataset-free Kaggle backup regression using the real checkpoint registry."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from src.training.artifacts import PersistenceError
from src.training.runner import _RunInputs
from src.training.kaggle_campaign import KaggleCampaign
from src.training.kaggle_backup import KaggleCheckpointBackups
from test_training_colab_backup import IntegrationFixture


class DatasetStub:
    prefix = "fixture"

    def __init__(self, path):
        self.path = path
        self.versions = {}
        self.fail_publish = False

    def version(self, slug):
        return self.versions.get(slug)

    def download(self, slug, version, name):
        return self.path / slug / str(version) / name

    def publish(self, slug, payload, notes):
        if self.fail_publish:
            raise OSError("Backup interrupted")
        version = self.versions.get(slug, 0) + 1
        dest = self.download(slug, version, payload.name)
        dest.parent.mkdir(parents=True)
        shutil.copyfile(payload, dest)
        self.versions[slug] = version
        return version


class KaggleBackupTests(unittest.TestCase):
    def test_resume_binding_reads_verified_checkpoint_metadata(self):
        with TemporaryDirectory() as tmp:
            fixture = IntegrationFixture(stage="integration")
            attempt = fixture.create(Path(tmp))
            attempt.transition("running")
            fixture.commit(attempt, 1)
            saved = attempt.inspect_artifacts()
            provenance = fixture.provenance
            inputs = _RunInputs(None, (), (), provenance)
            campaign = SimpleNamespace(source_hashes=provenance.source_sha256)
            self.assertIs(KaggleCampaign.bind_resume_inputs(campaign, fixture.run, saved, inputs), inputs)
    def test_interrupted_upload_preserves_backup_and_fresh_runtime_recovers_latest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("local", "fresh", "remote", "tampered"):
                (root / name).mkdir()
            storage = DatasetStub(root / "remote")
            backup = KaggleCheckpointBackups(root / "local", storage)
            fixture = IntegrationFixture(stage="integration")
            attempt = fixture.create(root / "active")
            attempt.transition("running")
            first = fixture.commit(attempt, 1)
            first_path = backup.publish(attempt.path, first.commit)
            self.assertEqual(backup.publish(attempt.path, first.commit), first_path)
            relative = attempt.path.relative_to(fixture.registry(root / "active").root)
            second = fixture.commit(attempt, 2)
            storage.fail_publish = True
            with self.assertRaisesRegex(OSError, "Backup interrupted"):
                backup.publish(attempt.path, second.commit)
            self.assertEqual(backup.latest(relative)[2][-1], first.commit)
            storage.fail_publish = False
            backup.publish(attempt.path, second.commit)

            fresh = KaggleCheckpointBackups(root / "fresh", storage)
            latest, _, chain = fresh.latest(relative)
            self.assertEqual(chain[-1], second.commit)
            registry = fixture.registry(root / "restored")
            fresh.restore(latest, registry, fixture.run, evaluation=fixture.evaluation)
            self.assertEqual(registry.inspect_saved(fixture.run, evaluation=fixture.evaluation).state.commit,
                             second.commit)

            slug = next(iter(storage.versions))
            destination = storage.download(slug, 2, "snapshot.bundle")
            destination.write_bytes(b"damaged archive")
            tampered = KaggleCheckpointBackups(root / "tampered", storage)
            with self.assertRaisesRegex(PersistenceError, "invalid header"):
                tampered.latest(relative)
            self.assertEqual(list((root / "tampered").iterdir()), [])
