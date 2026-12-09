"""Dataset-free checkpoint policy and CPU restoration tests (manual execution)."""

import random
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from src.data.splits import SliceRecord
from src.evaluation.aggregation import SlicePrediction, aggregate_patients
from src.evaluation.config import load_evaluation_config
from src.evaluation.metrics import CLASS_ORDER, classification_metrics
from src.training.artifacts import EnvironmentProvenance, ExperimentRegistry, RunProvenance
from src.training.checkpoints import (
    CHECKPOINT_SCHEMA, TrainingProgress, ValidationScore, advance_selection, capture_training_state, read_checkpoint,
    restore_training_state,
)
from src.training.config import ApprovedFinalDuration, ExperimentSpec, FrozenMargin, ResolvedRunConfig, load_training_config
from src.training.engine import TrainEpochResult, ValidationEpochResult, step_epoch_scheduler
from src.training.optimization import build_optimizer, build_scheduler
from src.training.reproducibility import capture_rng_state, restore_rng_state, training_order


CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def specimen_model(run):
    return nn.Linear(3, 3)


class Fixture:
    """Fabricate module state and completed result records without an epoch loop."""

    def __init__(self, *, stage="primary", attempt="attempt_001", model_id=None):
        self.evaluation = load_evaluation_config(CONFIG_DIR / "evaluation.json")
        common = load_training_config(CONFIG_DIR / "training.json")
        model_id = model_id or ("B1" if stage == "roi_pilot" else "A1")
        self.run = ResolvedRunConfig(common, ExperimentSpec(
            stage, model_id, "fixture_experiment", attempt, None if stage == "final" else "fold_1",
            margin_percent=20 if stage == "roi_pilot" else None,
            frozen_margin=FrozenMargin(30, "synthetic approval") if stage != "roi_pilot"
            and model_id.startswith("B") else None,
            final_duration=ApprovedFinalDuration(2, "synthetic approval") if stage == "final" else None,
        ))
        self.train = tuple(SliceRecord(f"train-{i}", f"1{i:04d}", CLASS_ORDER[i],
                                       (17, 19), "development", "fold_2") for i in range(3))
        self.validation = () if stage == "final" else tuple(
            SliceRecord(f"valid-{i}", f"{i:05d}", CLASS_ORDER[i], (17, 19), "development", "fold_1")
            for i in (2, 0, 1)
        )
        self.provenance = RunProvenance(
            "a" * 64, "b" * 64,
            {"patient_splits.csv": "c" * 64, "slice_splits.csv": "d" * 64, "split_config.json": "e" * 64},
            "f" * 64, self.evaluation.sha256, "1" * 40,
            EnvironmentProvenance("fixture-python", "fixture-torch", "fixture-numpy", "cpu", {"mode": "fixture"}),
        )
        self.model = specimen_model(self.run)
        self.optimizer = build_optimizer(self.run, self.model)
        self.scheduler = build_scheduler(self.run, self.optimizer)

    def registry(self, root):
        return ExperimentRegistry(root)

    def open(self, root, *, provenance=None, run=None, **options):
        return self.registry(root).open(run or self.run, provenance or self.provenance, self.train, self.validation,
                                        evaluation=self.evaluation, **options)

    def create(self, root):
        return self.registry(root).create(self.run, self.provenance, self.train, self.validation,
                                          evaluation=self.evaluation)

    def train_result(self, epoch):
        ordered = training_order(self.train, self.run, epoch_index=epoch - 1)
        metrics = classification_metrics([0, 1, 2], [0, 1, 2])
        return TrainEpochResult(
            self.run, epoch, len(ordered), 0.149, metrics, 1, 1,
            tuple(row.sample_id for row in ordered), tuple(row.patient_id for row in ordered),
            self.optimizer.param_groups[0]["lr"], 0.25, None,
        )

    def validation_result(self, epoch, *, loss=0.25, perfect=True):
        if not self.validation:
            return None
        slices = []
        for row in self.validation:
            label = CLASS_ORDER.index(row.tumor_class)
            predicted = label if perfect else (label + 1) % 3
            # Deliberately retain probabilities that would change under presentation rounding.
            probabilities = [0.1000000000321, 0.1000000000321, 0.1000000000321]
            probabilities[predicted] = 1 - 2 * 0.1000000000321
            slices.append(SlicePrediction(row.sample_id, row.patient_id, label, predicted, tuple(probabilities),
                                          self.run.spec.model_id, "development", row.fold))
        patients = aggregate_patients(slices, self.validation, model=self.run.spec.model_id, config=self.evaluation)

        def metrics(rows):
            return classification_metrics([row.true_class for row in rows], [row.predicted_class for row in rows])

        return ValidationEpochResult(self.run, epoch, len(slices), len(patients), loss, metrics(slices), metrics(patients),
                                     tuple(slices), patients, 1, 0.125, None)

    def update(self, epoch):
        self.optimizer.zero_grad(set_to_none=True)
        self.model(torch.tensor([[0.5, 0.25, -float(epoch)]])).square().sum().backward()
        self.optimizer.step()

    def plan(self, attempt, epoch, *, loss=0.25, perfect=True):
        return attempt.plan_epoch(self.train_result(epoch), self.validation_result(epoch, loss=loss, perfect=perfect))

    def step(self, plan):
        self.update(plan.training.epoch_number)
        return step_epoch_scheduler(self.scheduler, plan.training, plan.validation)

    def commit(self, attempt, epoch, *, loss=0.25, perfect=True):
        plan = self.plan(attempt, epoch, loss=loss, perfect=perfect)
        return attempt.commit_epoch(plan, self.step(plan), self.model, self.optimizer, self.scheduler)


class SelectionTests(unittest.TestCase):
    def test_primary_ranks_full_precision_and_retains_earliest_exact_tie(self):
        run = Fixture().run
        state = advance_selection(run, TrainingProgress(), 1, ValidationScore(0.5, 1.0))
        self.assertEqual(state.selected.epoch, 1)
        state = advance_selection(run, state, 2, ValidationScore(0.5, 1.0))
        self.assertEqual((state.selected.epoch, state.stale_epochs), (1, 1))
        state = advance_selection(run, state, 3, ValidationScore(0.5, 0.9999999999999999))
        self.assertEqual((state.selected.epoch, state.stale_epochs), (3, 2))
        state = advance_selection(run, state, 4, ValidationScore(0.49999999999999994, 0.01))
        self.assertEqual((state.selected.epoch, state.stale_epochs), (3, 3))
        state = advance_selection(run, state, 5, ValidationScore(0.5000000000000001, 3.0))
        self.assertEqual((state.selected.epoch, state.stale_epochs), (5, 0))
        self.assertLess(state.selected.epoch, run.minimum_epochs)

    def test_patience_threshold_applies_only_at_the_minimum_completed_epoch(self):
        run = Fixture().run
        state = TrainingProgress()
        for epoch in range(1, run.minimum_epochs):
            state = advance_selection(run, state, epoch, ValidationScore(0.7, 1 / epoch))
            self.assertIsNone(state.termination)
        self.assertGreater(state.stale_epochs, run.early_stopping.patience)
        state = advance_selection(run, state, run.minimum_epochs, ValidationScore(0.7, 0.001))
        self.assertEqual(state.termination, "early_stopping")
        self.assertEqual(state.selected.epoch, run.minimum_epochs)
        with self.assertRaisesRegex(ValueError, "unfinished training budget"):
            advance_selection(run, state, run.minimum_epochs + 1, ValidationScore(0.9, 0.0))

    def test_strict_improvements_can_reach_the_maximum_budget(self):
        run = Fixture().run
        state = TrainingProgress()
        for epoch in range(1, run.maximum_epochs + 1):
            state = advance_selection(run, state, epoch, ValidationScore(epoch / run.maximum_epochs, 0.2))
            self.assertEqual(state.stale_epochs, 0)
        self.assertEqual(state.termination, "epoch_budget")
        self.assertEqual(state.selected.epoch, run.maximum_epochs)

    def test_pilot_selects_only_epoch_fifteen_even_with_lower_scoring_final_epoch(self):
        run = Fixture(stage="roi_pilot").run
        state = TrainingProgress()
        for epoch in range(1, 15):
            state = advance_selection(run, state, epoch, ValidationScore(1.0, 0.0))
            self.assertIsNone(state.selected)
            self.assertIsNone(state.termination)
            self.assertEqual(state.stale_epochs, 0)
        state = advance_selection(run, state, 15, ValidationScore(0.1, 2.0))
        self.assertEqual((state.selected.epoch, state.selected.score, state.termination),
                         (15, ValidationScore(0.1, 2.0), "epoch_budget"))

    def test_final_selects_approved_epoch_without_validation(self):
        run = Fixture(stage="final").run
        first = advance_selection(run, TrainingProgress(), 1, None)
        self.assertIsNone(first.selected)
        final = advance_selection(run, first, 2, None)
        self.assertEqual((final.selected.epoch, final.selected.score, final.stale_epochs, final.termination),
                         (run.maximum_epochs, None, 0, "epoch_budget"))
        with self.assertRaisesRegex(ValueError, "availability"):
            advance_selection(run, first, 2, ValidationScore(0.5, 1.0))

    def test_nonfinite_and_out_of_range_selection_metrics_or_epochs_are_rejected(self):
        for f1, loss in ((float("nan"), 0.0), (0.0, float("inf")), (-0.1, 0.1), (1.1, 0.1), (0.7, -1.0)):
            with self.subTest(f1=f1, loss=loss), self.assertRaisesRegex(ValueError, "selection metric"):
                ValidationScore(f1, loss)
        run = Fixture().run
        with self.assertRaisesRegex(ValueError, "next epoch"):
            advance_selection(run, TrainingProgress(), 2, ValidationScore(1.0, 0.0))
        with self.assertRaisesRegex(ValueError, "availability"):
            advance_selection(run, TrainingProgress(), 1, None)


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.fixture = Fixture()
        self.addCleanup(restore_rng_state, capture_rng_state())
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.attempt = self.fixture.create(self.root)
        self.attempt.transition("running")

    def test_exact_cpu_continuation_restores_rng_model_optimizer_scheduler_and_next_epoch(self):
        fixture = self.fixture
        named = torch.Generator().manual_seed(7)
        plan = fixture.plan(self.attempt, 1)
        rates = fixture.step(plan)
        saved = self.attempt.commit_epoch(plan, rates, fixture.model, fixture.optimizer, fixture.scheduler,
                                          generators={"fixture": named})

        def draw():
            return (random.random(), float(np.random.random()), torch.rand(3), torch.rand(3, generator=named))

        expected_draw = draw()
        fixture.update(2)
        expected_weights = deepcopy(fixture.model.state_dict())
        expected_optimizer = deepcopy(fixture.optimizer.state_dict())
        restored = self.attempt.restore(model_factory=specimen_model, generators={"fixture": named})
        self.assertEqual(restored.state.commit, saved.commit)
        self.assertEqual((restored.state.next_epoch, restored.state.next_epoch_index), (2, 1))
        self.assertEqual(restored.state.selected, saved.selected)
        self.assertEqual(restored.scheduler.state_dict(), fixture.scheduler.state_dict())
        self.assertEqual(restored.scheduler.last_epoch, 1)
        for actual, expected in zip(draw(), expected_draw, strict=True):
            if isinstance(actual, torch.Tensor):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            else:
                self.assertEqual(actual, expected)
        fixture.model, fixture.optimizer, fixture.scheduler = restored.model, restored.optimizer, restored.scheduler
        fixture.update(2)
        for name, actual in fixture.model.state_dict().items():
            torch.testing.assert_close(actual, expected_weights[name], rtol=0, atol=0)
        for parameter_id, state in fixture.optimizer.state_dict()["state"].items():
            for key, actual in state.items():
                torch.testing.assert_close(actual, expected_optimizer["state"][parameter_id][key], rtol=0, atol=0)

    def test_checkpoint_snapshots_are_independent_and_require_the_post_step_scheduler(self):
        fixture = self.fixture
        plan = fixture.plan(self.attempt, 1)
        with self.assertRaisesRegex(ValueError, "post-epoch scheduler step"):
            capture_training_state(fixture.run, fixture.model, fixture.optimizer, fixture.scheduler,
                                   completed_epoch=1, next_rate=plan.training.learning_rate)
        rates = fixture.step(plan)
        captured = capture_training_state(fixture.run, fixture.model, fixture.optimizer, fixture.scheduler,
                                          completed_epoch=1, next_rate=rates.next_epoch)
        saved_weights = captured["model"]["weight"].clone()
        moments = next(iter(captured["optimizer"]["state"].values()))["exp_avg"]
        saved_moments = moments.clone()
        fixture.update(2)
        self.assertFalse(torch.equal(fixture.model.weight, saved_weights))
        torch.testing.assert_close(captured["model"]["weight"], saved_weights, rtol=0, atol=0)
        torch.testing.assert_close(moments, saved_moments, rtol=0, atol=0)

    def test_restore_keeps_patience_when_equal_f1_and_lower_loss_replaces_the_best(self):
        self.fixture.commit(self.attempt, 1, loss=2.0)
        self.fixture.commit(self.attempt, 2, loss=1.5)
        restored = self.attempt.restore(model_factory=specimen_model)
        self.assertEqual(restored.state.progress.stale_epochs, 1)
        self.assertEqual(restored.state.progress.best_patient_macro_f1, 1.0)
        self.assertEqual(restored.state.selected.selection.epoch, 2)
        self.assertEqual(restored.scheduler.last_epoch, 2)

    def test_restore_rejects_bad_model_optimizer_scheduler_or_rng_state(self):
        fixture = self.fixture
        plan = fixture.plan(self.attempt, 1)
        rates = fixture.step(plan)
        saved = capture_training_state(fixture.run, fixture.model, fixture.optimizer, fixture.scheduler,
                                       completed_epoch=1, next_rate=rates.next_epoch)
        optimizer = deepcopy(saved["optimizer"])
        next(iter(optimizer["state"].values()))["exp_avg"] = torch.zeros(1)
        incomplete = deepcopy(saved["optimizer"])
        incomplete["state"].pop(next(iter(incomplete["state"])))
        for corrupted, message in (
            ({**saved, "optimizer": optimizer}, "AdamW exp_avg"),
            ({**saved, "optimizer": incomplete}, "Missing AdamW moments"),
            ({**saved, "scheduler": {**saved["scheduler"], "T_max": 12}}, "cosine scheduler"),
            ({**saved, "rng": {}}, "checkpoint RNG state"),
            ({**saved, "model": {**saved["model"], "weight": torch.zeros(2, 2)}}, "model state"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                restore_training_state(fixture.run, specimen_model(fixture.run), corrupted, completed_epoch=1)

    def test_checkpoint_reader_rejects_unknown_schemas(self):
        path = self.root / "fixture.pt"
        torch.save({"schema": CHECKPOINT_SCHEMA + 1, "model": {"weight": torch.tensor([1.0])}}, path)
        with self.assertRaisesRegex(ValueError, "Unsupported checkpoint schema"):
            read_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
