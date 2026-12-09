"""Manual, dataset-free checkpoint transport tests using disposable CPU fixtures."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.training import colab_backup
from src.training.artifacts import ExperimentRegistry, PersistenceError
from src.training.colab_backup import CheckpointBackups
from test_training_checkpoints import Fixture


class IntegrationFixture(Fixture):
    def registry(self, root):
        return ExperimentRegistry(root, synthetic=True)


class CheckpointBackupTests(unittest.TestCase):
    def test_verified_restore_and_preservation_under_copy_failure_and_corruption(self):
        storage = os.environ.get("COLAB_BACKUP_FIXTURE_ROOT")
        with (
            TemporaryDirectory(prefix="backup-fixture-", dir=storage) as drive_fixture,
            TemporaryDirectory(prefix="active-fixture-") as active_fixture,
        ):
            backup = CheckpointBackups(Path(drive_fixture))
            active = Path(active_fixture)
            fixture = IntegrationFixture(stage="integration")
            attempt = fixture.create(active / "first")
            attempt.transition("running")
            fixture.commit(attempt, 1)
            paused = attempt.transition("interrupted", reason="Disposable epoch-one fixture")
            first = backup.publish(attempt.path, paused.commit)
            self.assertEqual(backup.publish(attempt.path, paused.commit), first)
            first_receipt = backup.inspect(first)
            self.assertEqual(first_receipt["commit"]["epoch"], 1)

            restored = fixture.registry(active / "fresh")
            self.assertEqual(backup.restore(first, restored, fixture.run, evaluation=fixture.evaluation), paused.commit)
            saved = restored.inspect_saved(fixture.run, evaluation=fixture.evaluation)
            self.assertEqual((saved.state.status, saved.state.next_epoch), ("interrupted", 2))
            with self.assertRaises(FileExistsError):
                backup.restore(first, restored, fixture.run, evaluation=fixture.evaluation)

            attempt.transition("running")
            second = fixture.commit(attempt, 2)

            def interrupted_copy(_, destination, __):
                (destination / "commit.json").write_bytes(b"disposable partial copy")
                raise OSError("simulated Drive failure")

            with patch.object(colab_backup, "_copy", side_effect=interrupted_copy):
                with self.assertRaisesRegex(OSError, "simulated Drive failure"):
                    backup.publish(attempt.path, second.commit)
            partial = next(first.parent.glob("epoch-02-*"))
            with self.assertRaisesRegex(PersistenceError, "no verified backup receipt"):
                backup.inspect(partial)
            self.assertEqual(backup.inspect(first), first_receipt)

            second_snapshot = backup.publish(attempt.path, second.commit)
            second_receipt = backup.inspect(second_snapshot)
            self.assertTrue(any(name.endswith("/best.pt") for name in second_receipt["files"]))
            self.assertTrue(all(name in second_receipt["files"] for name in first_receipt["files"]))
            other = fixture.registry(active / "other")
            self.assertEqual(backup.restore(second_snapshot, other, fixture.run, evaluation=fixture.evaluation),
                             second.commit)
            selected_file = next(name for name in second_receipt["files"] if name.endswith("/best.pt"))
            (second_snapshot / selected_file).write_bytes(b"corrupt disposable selected checkpoint")
            with self.assertRaisesRegex(PersistenceError, "SHA-256 mismatch"):
                backup.restore(second_snapshot, fixture.registry(active / "rejected"),
                               fixture.run, evaluation=fixture.evaluation)
            self.assertFalse((active / "rejected").exists())
            self.assertEqual(backup.inspect(first), first_receipt)
            replacement = backup.publish(attempt.path, second.commit)
            self.assertNotEqual(replacement, second_snapshot)
            self.assertEqual(backup.inspect(replacement)["commit"], second_receipt["commit"])
