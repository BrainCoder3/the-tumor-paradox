"""Dataset-free local generation and prediction persistence tests (manual execution)."""

import csv
import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from src.training import artifacts
from src.training.artifacts import IncompatibleAttempt, PersistenceError, WriteConflict
from src.training.engine import EpochLearningRates
from test_training_checkpoints import Fixture, specimen_model


def json_record(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def path_for(attempt, state, name):
    manifest = json_record(attempt.path / "generations" / state.commit.generation / "generation.json")
    return attempt.path / "generations" / manifest["files"][name]["generation"] / name


def rewrite_committed_file(attempt, state, name, mutate):
    """Update synthetic integrity digests to exercise schema checks independently of corruption detection."""
    path = path_for(attempt, state, name)
    mutate(path)
    contents = path.read_bytes()
    generation = attempt.path / "generations" / state.commit.generation / "generation.json"
    manifest = json_record(generation)
    manifest["files"][name].update(size=len(contents), sha256=hashlib.sha256(contents).hexdigest())
    write_json(generation, manifest)
    head_path = attempt.path / "commit.json"
    index = json_record(head_path)
    index["commits"][-1]["sha256"] = hashlib.sha256(generation.read_bytes()).hexdigest()
    write_json(head_path, index)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def running(self, fixture):
        attempt = fixture.create(self.root)
        attempt.transition("running")
        return attempt

    def test_create_and_reopen_round_trip_metadata_and_keep_attempt_ids_separate(self):
        fixture = Fixture()
        attempt = fixture.create(self.root)
        state = attempt.inspect()
        self.assertEqual(state.status, "pending")
        self.assertEqual(state.next_epoch_index, 0)
        metadata = json_record(path_for(attempt, state, "metadata.json"))
        config = json_record(path_for(attempt, state, "config.json"))
        self.assertEqual(metadata["declared_validation"][1]["patient_id"], "00000")
        self.assertEqual(metadata["provenance"]["dataset_content_sha256"], fixture.provenance.dataset_content_sha256)
        self.assertEqual(config["scientific_fingerprint"], fixture.run.scientific_fingerprint)
        self.assertEqual(fixture.open(self.root).inspect(), state)
        other = Fixture(attempt="attempt_002").create(self.root)
        self.assertNotEqual(other.path, attempt.path)
        with self.assertRaisesRegex(WriteConflict, "already exists"):
            fixture.create(self.root)

    def test_two_epochs_keep_full_history_and_reference_the_unchanged_selected_checkpoint(self):
        fixture = Fixture()
        attempt = self.running(fixture)
        one = fixture.commit(attempt, 1)
        two = fixture.commit(attempt, 2, perfect=False)
        self.assertEqual([row["epoch"] for row in two.history], [1, 2])
        self.assertEqual(two.history[-1]["selected_this_epoch"], 0)
        self.assertEqual(two.history[-1]["stale_epochs"], 1)
        self.assertEqual(one.selected, two.selected)
        self.assertEqual(path_for(attempt, one, "best.pt"), path_for(attempt, two, "best.pt"))
        self.assertEqual(attempt.artifact_path("best.pt"), path_for(attempt, one, "best.pt"))
        self.assertNotEqual(path_for(attempt, one, "last.pt"), path_for(attempt, two, "last.pt"))
        self.assertEqual(json_record(path_for(attempt, two, "membership.json"))["epoch"], 2)
        with self.assertRaisesRegex(PersistenceError, "next completed"):
            fixture.plan(attempt, 2)

    def test_saved_inspection_uses_valid_tip_when_creation_manifest_is_damaged(self):
        fixture = Fixture()
        attempt = self.running(fixture)
        committed = fixture.commit(attempt, 1)
        head = json_record(attempt.path / "commit.json")
        creation = head["commits"][0]["generation"]
        (attempt.path / "generations" / creation / "generation.json").write_bytes(b"damaged old manifest")

        inspected = fixture.registry(self.root).inspect_saved(fixture.run, evaluation=fixture.evaluation)
        self.assertEqual(inspected.state, committed)
        self.assertEqual(attempt.inspect(), committed)
        self.assertEqual(inspected.paths["last.pt"], attempt.artifact_path("last.pt"))
        self.assertEqual(json_record(attempt.path / "commit.json"), head)

    def test_invalid_cohorts_rates_and_lifecycle_transitions_fail(self):
        fixture = Fixture()
        attempt = fixture.create(self.root)
        with self.assertRaisesRegex(PersistenceError, "Invalid attempt transition"):
            attempt.transition("finalizing")
        attempt.transition("running")
        with self.assertRaisesRegex(PersistenceError, "Invalid attempt transition"):
            attempt.transition("completed")
        with self.assertRaisesRegex(ValueError, "Consumed training membership"):
            attempt.plan_epoch(replace(fixture.train_result(1), sample_ids=("unexpected",)),
                               fixture.validation_result(1))
        with self.assertRaisesRegex(ValueError, "Validation is required"):
            attempt.plan_epoch(fixture.train_result(1))
        val = replace(fixture.validation_result(1), epoch_number=2)
        with self.assertRaisesRegex(ValueError, "different attempt, epoch or cohort"):
            attempt.plan_epoch(fixture.train_result(1), val)
        plan = fixture.plan(attempt, 1)
        rates = fixture.step(plan)
        with self.assertRaisesRegex(ValueError, "Learning rate used"):
            attempt.commit_epoch(plan, EpochLearningRates(0.5, rates.next_epoch), fixture.model,
                                 fixture.optimizer, fixture.scheduler)
        self.assertEqual(attempt.inspect().next_epoch, 1)

    def test_invalid_directory_id_symlink_and_test_membership_are_rejected(self):
        fixture = Fixture()
        registry = fixture.registry(self.root)
        for value in ("/absolute", "../parent", "nested/path", ".", "path\\separator"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Invalid experiment ID"):
                run = replace(fixture.run, spec=replace(fixture.run.spec, experiment_id=value))
                registry.create(run, fixture.provenance, fixture.train, fixture.validation,
                                evaluation=fixture.evaluation)
        outside = self.root / "other"
        outside.mkdir()
        (self.root / "primary").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "may not be symlinks"):
            fixture.create(self.root)
        self.assertEqual(list(outside.iterdir()), [])
        (self.root / "primary").unlink()
        held_out = (replace(fixture.train[0], split="test", fold=None),)
        with self.assertRaisesRegex(ValueError, "eligible development slices"):
            registry.create(fixture.run, fixture.provenance, held_out, fixture.validation,
                            evaluation=fixture.evaluation)

    def test_implementation_dataset_manifest_and_scientific_configuration_mismatches_fail_closed(self):
        fixture = Fixture()
        attempt = self.running(fixture)
        fixture.commit(attempt, 1)
        other_model = replace(fixture.run, spec=replace(fixture.run.spec, model_id="A2"))
        for provenance, run in (
            (replace(fixture.provenance, dataset_content_sha256="7" * 64), None),
            (replace(fixture.provenance, split_candidate_sha256="7" * 64), None),
            (replace(fixture.provenance, preprocessing_sha256="7" * 64), None),
            (replace(fixture.provenance, git_commit="7" * 40), None),
            (replace(fixture.provenance, manifest_sha256={**fixture.provenance.manifest_sha256,
                                                         "slice_splits.csv": "7" * 64}), None),
            (None, other_model),
        ):
            with self.subTest(provenance=provenance, run=run), self.assertRaisesRegex(
                IncompatibleAttempt, "configuration, membership or provenance"
            ):
                fixture.open(self.root, provenance=provenance, run=run).inspect()
        with self.assertRaisesRegex(ValueError, "matching evaluation configuration"):
            fixture.open(self.root, provenance=replace(fixture.provenance, evaluation_sha256="7" * 64))
        with self.assertRaisesRegex(ValueError, "source fingerprints"):
            fixture.open(self.root, provenance=replace(fixture.provenance, dirty_files=("src/changed.py",)))
        for key in ("experiment_id", "attempt_id"):
            foreign = replace(fixture.run, spec=replace(fixture.run.spec, **{key: "foreign"}))
            with self.assertRaisesRegex(PersistenceError, "Unknown attempt"):
                fixture.open(self.root, run=foreign)

    def test_environment_changes_need_explicit_review_and_are_recorded(self):
        fixture = Fixture()
        attempt = self.running(fixture)
        fixture.commit(attempt, 1)
        environment = replace(fixture.provenance.environment, pytorch="different-torch")
        provenance = replace(fixture.provenance, environment=environment)
        changed = fixture.open(self.root, provenance=provenance)
        with self.assertRaisesRegex(IncompatibleAttempt, "requires explicit review"):
            changed.restore(model_factory=specimen_model)
        approved = fixture.open(self.root, provenance=provenance, environment_approval="Synthetic CPU review")
        self.assertEqual(approved.restore(model_factory=specimen_model).scheduler.last_epoch, 1)
        state = approved.transition("interrupted", reason="fixture interruption")
        manifest = json_record(approved.path / "generations" / state.commit.generation / "generation.json")
        self.assertEqual(manifest["environment_review"]["changes"]["pytorch"]["current"], "different-torch")

    def test_interruption_during_checkpoint_write_preserves_the_previous_commit(self):
        fixture = Fixture()
        attempt = self.running(fixture)
        before = fixture.commit(attempt, 1)
        plan = fixture.plan(attempt, 2, perfect=False)
        rates = fixture.step(plan)

        def partial_write(path, _):
            path.write_bytes(b"partial checkpoint")
            raise InterruptedError("during checkpoint write")

        with patch.object(artifacts, "_write_checkpoint", side_effect=partial_write):
            with self.assertRaisesRegex(InterruptedError, "during checkpoint write"):
                attempt.commit_epoch(plan, rates, fixture.model, fixture.optimizer, fixture.scheduler)
        self.assertEqual(attempt.inspect(), before)
        self.assertIsNone(attempt.recovery_offer())
        self.assertEqual(attempt.restore(model_factory=specimen_model).scheduler.last_epoch, 1)
        self.assertEqual(len(tuple((attempt.path / "generations").glob("*/last.pt"))), 2)

    def test_interruption_after_checkpoint_write_before_history_ignores_unpublished_files(self):
        fixture = Fixture()
        attempt = self.running(fixture)
        before = fixture.commit(attempt, 1)
        plan = fixture.plan(attempt, 2)
        rates = fixture.step(plan)
        original = artifacts._write_bytes

        def fail_before_history(path, payload):
            if path.name == "history.csv":
                self.assertTrue((path.parent / "last.pt").is_file())
                raise InterruptedError("before history")
            original(path, payload)

        with patch.object(artifacts, "_write_bytes", side_effect=fail_before_history):
            with self.assertRaisesRegex(InterruptedError, "before history"):
                attempt.commit_epoch(plan, rates, fixture.model, fixture.optimizer, fixture.scheduler)
        self.assertEqual(attempt.inspect(), before)
        state = attempt.commit_epoch(plan, rates, fixture.model, fixture.optimizer, fixture.scheduler)
        self.assertEqual([row["epoch"] for row in state.history], [1, 2])

    def test_interruption_during_verification_or_before_commit_publication_keeps_last_boundary(self):
        fixture = Fixture()
        attempt = self.running(fixture)
        before = fixture.commit(attempt, 1)
        plan = fixture.plan(attempt, 2)
        rates = fixture.step(plan)
        original = attempt._snapshot

        def fail_verification(refs):
            if refs[-1] != before.commit:
                raise InterruptedError("during verification")
            return original(refs)

        with patch.object(attempt, "_snapshot", side_effect=fail_verification):
            with self.assertRaisesRegex(InterruptedError, "during verification"):
                attempt.commit_epoch(plan, rates, fixture.model, fixture.optimizer, fixture.scheduler)
        with patch.object(artifacts, "_publish_commit", side_effect=InterruptedError("before publication")):
            with self.assertRaisesRegex(InterruptedError, "before publication"):
                attempt.commit_epoch(plan, rates, fixture.model, fixture.optimizer, fixture.scheduler)
        self.assertEqual(attempt.inspect(), before)

    def test_interruption_after_publication_keeps_the_new_epoch_and_rejects_replayed_plan(self):
        fixture = Fixture()
        attempt = self.running(fixture)
        plan = fixture.plan(attempt, 1)
        rates = fixture.step(plan)
        original = artifacts._publish_commit

        def publish_then_fail(path, state):
            original(path, state)
            raise InterruptedError("after publication")

        with patch.object(artifacts, "_publish_commit", side_effect=publish_then_fail):
            with self.assertRaisesRegex(InterruptedError, "after publication"):
                attempt.commit_epoch(plan, rates, fixture.model, fixture.optimizer, fixture.scheduler)
        self.assertEqual(attempt.inspect().next_epoch, 2)
        with self.assertRaisesRegex(WriteConflict, "stale"):
            attempt.commit_epoch(plan, rates, fixture.model, fixture.optimizer, fixture.scheduler)

    def test_corrupt_tip_requires_explicit_rollback_of_checkpoint_history_and_status_together(self):
        fixture = Fixture()
        attempt = self.running(fixture)
        one = fixture.commit(attempt, 1, loss=1.5)
        two = fixture.commit(attempt, 2, loss=0.5)
        path_for(attempt, two, "last.pt").write_bytes(b"corruption")
        with self.assertRaisesRegex(PersistenceError, "Integrity mismatch"):
            attempt.restore(model_factory=specimen_model)
        offer = attempt.recovery_offer()
        self.assertEqual((offer.verified, offer.corrupted, offer.lost_epochs), (one.commit, two.commit, (2,)))
        with self.assertRaisesRegex(ValueError, "recovery approval"):
            attempt.accept_recovery(offer, approval="")
        state = attempt.accept_recovery(offer, approval="Synthetic approved fallback")
        self.assertEqual(state, one)
        self.assertEqual(attempt.restore(model_factory=specimen_model).scheduler.last_epoch, 1)
        log = json_record(attempt.path / "commit.json")["recoveries"]
        self.assertEqual(log[-1]["lost_epochs"], [2])
        self.assertIsNone(attempt.recovery_offer())

    def test_corruption_without_a_verified_recovery_checkpoint_fails_clearly(self):
        fixture = Fixture()
        attempt = self.running(fixture)
        state = fixture.commit(attempt, 1)
        path_for(attempt, state, "last.pt").write_bytes(b"corrupt")
        with self.assertRaisesRegex(PersistenceError, "No verified committed generation"):
            attempt.recovery_offer()

    def test_duplicate_epoch_history_is_rejected_even_with_matching_file_digest(self):
        fixture = Fixture()
        attempt = self.running(fixture)
        state = fixture.commit(attempt, 1)

        def duplicate(path):
            original = path.read_text(encoding="utf-8")
            path.write_text(original + original.splitlines(keepends=True)[-1], encoding="utf-8")

        rewrite_committed_file(attempt, state, "history.csv", duplicate)
        with self.assertRaisesRegex(PersistenceError, "history learning rates|next epoch"):
            attempt.inspect()

    def test_wrong_checkpoint_identity_is_rejected_even_with_matching_file_digest(self):
        fixture = Fixture()
        attempt = self.running(fixture)
        state = fixture.commit(attempt, 1)

        def change_identity(path):
            payload = torch.load(path, weights_only=True)
            payload["binding"]["attempt_id"] = "another_attempt"
            torch.save(payload, path)

        rewrite_committed_file(attempt, state, "last.pt", change_identity)
        with self.assertRaisesRegex(PersistenceError, "Recovery checkpoint disagrees"):
            attempt.inspect()

    def test_writer_conflict_does_not_change_the_attempt(self):
        fixture = Fixture()
        attempt = fixture.create(self.root)
        before = attempt.inspect()
        with attempt._writer(), self.assertRaisesRegex(WriteConflict, "Another writer"):
            fixture.open(self.root).transition("running")
        self.assertEqual(attempt.inspect(), before)

    def test_interrupted_pilot_finalization_retries_with_same_weights_and_full_precision_predictions(self):
        fixture = Fixture(stage="roi_pilot")
        attempt = self.running(fixture)
        for epoch in range(1, fixture.run.maximum_epochs + 1):
            state = fixture.commit(attempt, epoch)
        self.assertEqual(state.selected.selection.epoch, 15)
        attempt.transition("finalizing")
        _, selected = attempt.load_selected(model_factory=specimen_model)
        val = fixture.validation_result(15)
        with self.assertRaisesRegex(ValueError, "Final validation artifacts"):
            attempt.finalize(selected)
        for rows in (val.slice_predictions[1:], (val.slice_predictions[0], *val.slice_predictions),
                     (replace(val.slice_predictions[0], patient_id="missing-patient"), *val.slice_predictions[1:])):
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                attempt.finalize(selected, replace(val, slice_predictions=rows))
        self.assertEqual(attempt.inspect().status, "finalizing")
        with patch.object(artifacts, "_publish_commit", side_effect=InterruptedError("final export")):
            with self.assertRaisesRegex(InterruptedError, "final export"):
                attempt.finalize(selected, val)
        attempt.transition("interrupted", reason="Fixture export interrupted")
        self.assertEqual(attempt.restore(model_factory=specimen_model).state.progress.termination, "epoch_budget")
        resumed = fixture.open(self.root)
        resumed.transition("finalizing")
        completed = resumed.finalize(selected, val)
        self.assertEqual((completed.status, len(completed.history)), ("completed", 15))
        self.assertEqual(path_for(resumed, completed, "last.pt"), path_for(attempt, state, "last.pt"))
        with path_for(resumed, completed, "slice_predictions.csv").open(newline="", encoding="utf-8") as stream:
            slices = {row["sample_id"]: row for row in csv.DictReader(stream)}
        for prediction in val.slice_predictions:
            row = slices[prediction.sample_id]
            self.assertEqual(row["patient_id"], prediction.patient_id)
            self.assertEqual(tuple(float(row[key]) for key in ("p_meningioma", "p_glioma", "p_pituitary_tumor")),
                             prediction.probabilities)
        metrics = json_record(path_for(resumed, completed, "final_metrics.json"))
        self.assertEqual(metrics["selected_epoch"], 15)
        self.assertEqual(metrics["validation"]["patient"]["macro_f1"], 1.0)
        self.assertEqual(resumed.inspect(), completed)
        with self.assertRaises(PersistenceError):
            resumed.finalize(selected, val)
        with self.assertRaises(PersistenceError):
            resumed.transition("running")
        with self.assertRaises(WriteConflict):
            fixture.create(self.root)
        path_for(resumed, completed, "final_metrics.json").unlink()
        offer = resumed.recovery_offer()
        self.assertEqual(offer.lost_epochs, ())
        boundary = resumed.accept_recovery(offer, approval="Synthetic repair of a missing export")
        self.assertEqual((boundary.status, boundary.progress.completed_epoch), ("finalizing", 15))

    def test_final_full_development_completes_without_validation_artifacts(self):
        fixture = Fixture(stage="final", model_id="B2")
        attempt = self.running(fixture)
        first = fixture.commit(attempt, 1)
        self.assertIsNone(first.selected)
        with self.assertRaisesRegex(PersistenceError, "no scientifically selected"):
            attempt.load_selected(model_factory=specimen_model)
        fixture.commit(attempt, 2)
        attempt.transition("finalizing")
        _, selected = attempt.load_selected(model_factory=specimen_model)
        completed = attempt.finalize(selected)
        manifest = json_record(attempt.path / "generations" / completed.commit.generation / "generation.json")
        self.assertNotIn("slice_predictions.csv", manifest["files"])
        self.assertNotIn("patient_predictions.json", manifest["files"])
        metrics = json_record(path_for(attempt, completed, "final_metrics.json"))
        self.assertEqual(metrics["selected_epoch"], fixture.run.maximum_epochs)
        self.assertIsNone(metrics["validation"])


if __name__ == "__main__":
    unittest.main()
