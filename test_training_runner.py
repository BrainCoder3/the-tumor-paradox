"""Manual CPU tests for the experiment runner. All epochs use in-memory slices."""

import ast
import json
import random
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from src.data.splits import SliceRecord
from src.evaluation.config import MODELS, load_evaluation_config
from src.evaluation.metrics import CLASS_ORDER
from src.training import runner
from src.training.artifacts import (
    EnvironmentProvenance, ExperimentAttempt, ExperimentRegistry, IncompatibleAttempt, PersistenceError,
    RecoveryOffer, RunProvenance, WriteConflict,
)
from src.training.checkpoints import read_checkpoint
from src.training.config import (
    FOLDS, ROI_MARGINS, ApprovedFinalDuration, ExperimentSpec, FrozenMargin, ResolvedRunConfig, load_training_config,
)
from src.training.engine import EpochError
from src.training.reproducibility import capture_rng_state, restore_rng_state
from test_training_checkpoints import Fixture
from test_training_engine import SyntheticSource, TrackedClassifier


PROJECT = Path(__file__).resolve().parent
CONFIGS = PROJECT / "configs"


class FoldSource(SyntheticSource):
    def dataset(self, subset, *, fold, input_kind, margin_percent, epoch, augment):
        if subset not in ("train", "final_train", "validation"):
            raise AssertionError(f"Unexpected subset {subset}")
        view = super().dataset(subset, fold=fold, input_kind=input_kind, margin_percent=margin_percent,
                               epoch=epoch, augment=augment)
        if subset == "final_train":
            return view
        return replace(view, records=tuple(row for row in view.records if (row.fold == fold) == (subset == "validation")))


def evidence(stage, *, final_epochs=2):
    margin = FrozenMargin(30, "synthetic common-margin approval")
    pilots = tuple(
        runner.CompletedPrerequisite(model, "fold_1", percent, 15, f"fixture-pilot-{index}", "one", f"{index:064x}")
        for index, (model, percent) in enumerate(
            ((model, percent) for percent in ROI_MARGINS for model in ("B1", "B2")), start=1,
        )
    )
    primary = tuple(
        runner.CompletedPrerequisite(model, fold, margin.margin_percent if model.startswith("B") else None,
                                     final_epochs, f"fixture-primary-{index}", "one", f"{index:064x}")
        for index, (model, fold) in enumerate(((model, fold) for fold in FOLDS for model in MODELS), start=100)
    )
    return runner.StageAuthorization(
        stage, "synthetic stage approval", runner.IntegrationEvidence("synthetic integration record", "f" * 64),
        pilots=pilots if stage != "roi_pilot" else (), frozen_margin=margin if stage != "roi_pilot" else None,
        primary=primary if stage == "final" else (),
        final_duration=ApprovedFinalDuration(final_epochs, "synthetic duration approval") if stage == "final" else None,
        synthetic=True,
    )


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.addClassCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled(),
                            warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
        cls.addClassCleanup(setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
        cls.addClassCleanup(setattr, torch.backends.cudnn, "deterministic", torch.backends.cudnn.deterministic)
        torch.set_num_threads(1)
        cls.common = load_training_config(CONFIGS / "training.json")
        cls.evaluation = load_evaluation_config(CONFIGS / "evaluation.json")

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "experiments"
        self.addCleanup(restore_rng_state, capture_rng_state())
        self.rows = tuple(
            SliceRecord(f"slice-{index:03d}", f"p{index:02d}", CLASS_ORDER[index % 3],
                        (17, 19), "development", "fold_1" if index < 3 else "fold_2")
            for index in range(6)
        )
        self.source = FoldSource(self.rows)
        self.provenance = RunProvenance(
            "a" * 64, "b" * 64,
            {"patient_splits.csv": "c" * 64, "slice_splits.csv": "d" * 64, "split_config.json": "e" * 64},
            "f" * 64, self.evaluation.sha256, "1" * 40,
            EnvironmentProvenance("fixture-python", "fixture-torch", "fixture-numpy", "cpu", {"mode": "fixture"}),
        )

    def request(self, stage="final", *, final_epochs=2, attempt="one", model_id=None):
        auth = evidence(stage, final_epochs=final_epochs)
        model = model_id or ("B1" if stage == "roi_pilot" else "A1")
        spec = ExperimentSpec(
            stage, model, f"fixture-{stage}-{model}", attempt, None if stage == "final" else "fold_1",
            margin_percent=20 if stage == "roi_pilot" else None,
            frozen_margin=auth.frozen_margin if stage != "roi_pilot" and model.startswith("B") else None,
            final_duration=auth.final_duration,
        )
        return runner.RunRequest(PROJECT, self.root, spec, "cpu"), auth

    def inputs(self, request):
        fold = request.spec.validation_fold
        validation = tuple(row for row in self.rows if row.fold == fold)
        training = tuple(row for row in self.rows if row.fold != fold)
        return runner._RunInputs(self.source, training, validation, self.provenance)

    def store(self, request):
        registry = ExperimentRegistry(self.root / "_synthetic")
        return registry.inspect_saved(ResolvedRunConfig(self.common, request.spec), evaluation=self.evaluation)

    def run_fixture(self, request, auth, *, model_factory=None, **options):
        return runner._run_synthetic_experiment(
            request, self.inputs(request), model_factory=model_factory or (lambda _: TrackedClassifier()),
            authorization=auth, **options,
        )

    def test_default_preflight_is_read_only_and_checks_the_legal_pilot(self):
        request, _ = self.request("roi_pilot")
        with patch.object(runner, "PreprocessingPipeline", side_effect=AssertionError) as pipeline:
            preview = runner.preflight_experiment(request)
        pipeline.assert_not_called()
        self.assertFalse(self.root.exists())
        self.assertIsNone(preview.attempt)
        self.assertIsNone(preview.recovery)
        self.assertEqual(preview.run.training_folds, FOLDS[1:])
        self.assertEqual(preview.run.t_max, 15)
        self.assertEqual(len(preview.run.scientific_fingerprint), 64)
        self.assertTrue(any("authorization" in item for item in preview.authorization_issues))

    def test_fresh_attempt_rejects_scientific_edits_to_frozen_protocol_files(self):
        request, auth = self.request("roi_pilot")
        project = self.root.parent / "checkout"
        configs = project / "configs"
        configs.mkdir(parents=True)
        for name in ("training.json", "preprocessing.json", "evaluation.json"):
            (configs / name).write_bytes((CONFIGS / name).read_bytes())
        request = replace(request, project_root=project)

        for name, edit in (
            ("preprocessing.json", lambda document: document["augmentation"]["rotation"].update(probability=0.8)),
            ("evaluation.json", lambda document: document.update(probability_sum_absolute_tolerance=0.0001)),
        ):
            with self.subTest(config=name):
                original = (CONFIGS / name).read_bytes()
                edited = json.loads(original)
                edit(edited)
                path = configs / name
                path.write_text(json.dumps(edited))
                preview = runner.preflight_experiment(request)
                self.assertTrue(any(name in issue and "frozen protocol" in issue for issue in preview.issues))
                with patch.object(runner, "train_epoch", side_effect=AssertionError("config drift reached training")):
                    with self.assertRaisesRegex(ValueError, "approved frozen protocol file"):
                        self.run_fixture(request, auth)
                self.assertFalse(self.root.exists())
                path.write_bytes(original)

    def test_production_requires_intent_and_auth_and_refuses_synthetic_or_unverified_evidence(self):
        request, auth = self.request("roi_pilot")
        with patch.object(runner, "_development_inputs", side_effect=AssertionError) as development:
            with self.assertRaisesRegex(PermissionError, "execution intent"):
                runner.run_experiment(request, authorization=auth)
            with self.assertRaisesRegex(PermissionError, "authorization"):
                runner.run_experiment(request, execute=True)
            with self.assertRaisesRegex(PermissionError, "Synthetic authorization"):
                runner.run_experiment(request, execute=True, authorization=auth)
            claimed = replace(auth, synthetic=False)
            with self.assertRaisesRegex(PermissionError, "trusted Phase 6.3 evidence verifier"):
                runner.run_experiment(request, execute=True, authorization=claimed)
        development.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_accepts_no_stage_for_test_or_full_verification(self):
        request, auth = self.request("roi_pilot")
        with self.assertRaisesRegex(ValueError, "stage must be"):
            replace(request.spec, stage="test")
        with self.assertRaisesRegex(ValueError, "Only development"):
            runner.preflight_experiment(replace(request, verification_scope="full"))
        with self.assertRaisesRegex(ValueError, "Only development"):
            self.run_fixture(replace(request, verification_scope="test"), auth)

    def test_pilot_needs_integration_and_matching_stage_approval(self):
        request, auth = self.request("roi_pilot")
        with self.assertRaisesRegex(PermissionError, "integration evidence"):
            self.run_fixture(request, replace(auth, integration=None))
        with self.assertRaisesRegex(PermissionError, "roi_pilot authorization"):
            self.run_fixture(request, replace(auth, stage="primary"))
        self.assertFalse(self.root.exists())

    def test_primary_needs_six_exact_pilots_and_frozen_margin_for_both_a_models(self):
        for model in ("A1", "A2"):
            with self.subTest(model=model):
                request, auth = self.request("primary", model_id=model)
                for pilots in ((), (*auth.pilots[1:], auth.pilots[1])):
                    with self.assertRaisesRegex(PermissionError, "all six distinct"):
                        self.run_fixture(request, replace(auth, pilots=pilots))
                with self.assertRaisesRegex(PermissionError, "margin is required for every model"):
                    self.run_fixture(request, replace(auth, frozen_margin=None))
        request, auth = self.request("primary", model_id="B2")
        with self.assertRaisesRegex(PermissionError, "match the common margin"):
            self.run_fixture(request, replace(auth, frozen_margin=FrozenMargin(40, "different synthetic margin")))
        self.assertFalse(self.root.exists())

    def test_final_needs_twenty_primary_runs_and_approved_ceiling_of_median(self):
        request, auth = self.request("final")
        with self.assertRaisesRegex(PermissionError, "matching explicit approval"):
            self.run_fixture(request, replace(auth, final_duration=None))
        with self.assertRaisesRegex(PermissionError, "all twenty distinct"):
            self.run_fixture(request, replace(auth, primary=auth.primary[:-1]))
        halfway = tuple(replace(row, selected_epoch=3) if index >= 10 else row
                        for index, row in enumerate(auth.primary))
        with self.assertRaisesRegex(PermissionError, "ceiling of the median"):
            self.run_fixture(request, replace(auth, primary=halfway))
        self.assertFalse(self.root.exists())

    def test_explicit_cuda_request_cannot_fall_back_to_cpu(self):
        request, _ = self.request("roi_pilot")
        with patch.object(torch.cuda, "is_available", return_value=False):
            preview = runner.preflight_experiment(replace(request, device="cuda:0"))
        self.assertIsNone(preview.runtime)
        self.assertTrue(any("CUDA was requested" in item for item in preview.issues))

    def test_pilot_uses_real_engine_and_artifact_interfaces_through_full_lifecycle(self):
        request, auth = self.request("roi_pilot")
        order = []

        def observe(name, original):
            def call(*args, **kwargs):
                order.append(name)
                return original(*args, **kwargs)
            return call

        def progress(event):
            stored = self.store(request)
            self.assertEqual(stored.state.history[-1], event.metrics)
            self.assertEqual(stored.state.progress.completed_epoch, event.epoch)
            order.append("progress")

        with (
            patch.object(runner, "train_epoch", side_effect=observe("train", runner.train_epoch)),
            patch.object(runner, "validate_epoch", side_effect=observe("validate", runner.validate_epoch)),
            patch.object(ExperimentAttempt, "plan_epoch", autospec=True,
                         side_effect=observe("plan", ExperimentAttempt.plan_epoch)),
            patch.object(runner, "step_epoch_scheduler", side_effect=observe("step", runner.step_epoch_scheduler)),
            patch.object(ExperimentAttempt, "commit_epoch", autospec=True,
                         side_effect=observe("commit", ExperimentAttempt.commit_epoch)),
        ):
            report = self.run_fixture(request, auth, progress=progress)
        self.assertEqual(order, ["train", "validate", "plan", "step", "commit", "progress"] * 15 + ["validate"])
        self.assertEqual([row["epoch"] for row in report.state.history], list(range(1, 16)))
        self.assertEqual([row["selected_epoch"] for row in report.state.history], [None] * 14 + [15])
        self.assertEqual(report.state.status, "completed")
        self.assertEqual(report.final_metrics["selected_epoch"], 15)
        counts = report.final_metrics["validation"]
        self.assertEqual((counts["slice_count"], counts["patient_count"]), (3, 3))
        self.assertTrue({"slice_predictions.csv", "patient_predictions.json", "best.pt", "last.pt"} <= report.paths.keys())
        self.assertEqual(report.state.history[-1]["learning_rate_next"], self.common.scheduler.minimum_learning_rate)
        train_views = [view for view in self.source.views if view[0] == "train"]
        valid_views = [view for view in self.source.views if view[0] == "validation"]
        self.assertEqual(train_views, [("train", "fold_1", "roi", 20, index, True) for index in range(15)])
        self.assertEqual(valid_views, [("validation", "fold_1", "roi", 20, None, False)] * 16)
        membership = json.loads(report.paths["membership.json"].read_text())
        self.assertEqual(set(membership["training_samples"]), {row.sample_id for row in self.rows[3:]})

    def test_fresh_attempts_use_independent_state_and_keep_completed_generation(self):
        request, auth = self.request("final")
        models, optimizers, schedulers = [], [], []

        def make_model(_):
            model = TrackedClassifier()
            models.append(model)
            return model

        def make_optimizer(run, model):
            optimizer = build_optimizer(run, model)
            self.assertFalse(optimizer.state)
            optimizers.append(optimizer)
            return optimizer

        def make_scheduler(run, optimizer):
            scheduler = build_scheduler(run, optimizer)
            self.assertEqual((scheduler.last_epoch, scheduler.T_max), (0, 2))
            schedulers.append(scheduler)
            return scheduler

        build_optimizer, build_scheduler = runner.build_optimizer, runner.build_scheduler
        second_request = replace(request, spec=replace(request.spec, attempt_id="two"))
        with (
            patch.object(runner, "build_optimizer", side_effect=make_optimizer),
            patch.object(runner, "build_scheduler", side_effect=make_scheduler),
        ):
            first = self.run_fixture(request, auth, model_factory=make_model)
            second = self.run_fixture(second_request, auth, model_factory=make_model)
        self.assertEqual(len(models), 4)  # Training and selected model for each run.
        self.assertIsNot(models[0], models[2])
        self.assertIsNot(optimizers[0], optimizers[1])
        self.assertIsNot(schedulers[0], schedulers[1])
        self.assertNotEqual(first.paths["history.csv"], second.paths["history.csv"])
        with self.assertRaisesRegex(WriteConflict, "already exists"):
            self.run_fixture(request, auth)
        with patch.object(runner, "train_epoch", side_effect=AssertionError("completed attempt retrained")):
            reopened = self.run_fixture(replace(request, mode="resume"), auth)
        self.assertEqual(reopened.state, first.state)

    def test_primary_reloads_selected_weights_and_keeps_original_scheduler_horizon(self):
        request, auth = self.request("primary")
        example = Fixture()
        example.run = ResolvedRunConfig(self.common, request.spec)
        example.validation = self.inputs(request).validation
        observed_weights = []
        horizons = []
        step = runner.step_epoch_scheduler

        def validation(model, epoch, evaluation, *, device):
            observed_weights.append((epoch.epoch_number, model.weight.detach().clone()))
            return example.validation_result(epoch.epoch_number, perfect=epoch.epoch_number == 1)

        def schedule(scheduler, training, validation):
            horizons.append(scheduler.T_max)
            return step(scheduler, training, validation)

        with (
            patch.object(runner, "validate_epoch", side_effect=validation),
            patch.object(runner, "step_epoch_scheduler", side_effect=schedule),
        ):
            report = self.run_fixture(request, auth)
        self.assertEqual((report.state.progress.completed_epoch, report.state.progress.termination),
                         (20, "early_stopping"))
        self.assertEqual(horizons, [30] * 20)
        self.assertEqual(report.final_metrics["selected_epoch"], 1)
        self.assertEqual([epoch for epoch, _ in observed_weights], list(range(1, 21)) + [1])
        torch.testing.assert_close(observed_weights[-1][1], observed_weights[0][1], rtol=0, atol=0)
        self.assertFalse(torch.equal(observed_weights[-1][1], observed_weights[-2][1]))

    def test_final_has_no_validation_and_selects_approved_final_epoch(self):
        request, auth = self.request("final", final_epochs=3, model_id="B2")
        with patch.object(runner, "validate_epoch", side_effect=AssertionError("final validation")):
            report = self.run_fixture(request, auth)
        self.assertEqual(self.source.views,
                         [("final_train", None, "roi", 30, index, True) for index in range(3)])
        self.assertEqual(report.final_metrics["selected_epoch"], 3)
        self.assertIsNone(report.final_metrics["validation"])
        self.assertNotIn("slice_predictions.csv", report.paths)
        self.assertTrue(all(row["validation_loss"] is None for row in report.state.history))
        self.assertTrue(all(row["train_slices"] == len(self.rows) for row in report.state.history))

    def test_resume_restores_rng_and_scheduler_at_next_epoch_without_repeating(self):
        request, auth = self.request("final")
        original_train = runner.train_epoch
        snapshots, resumed = [], []

        def interrupt(model, optimizer, epoch, *, device):
            if epoch.epoch_number == 2:
                raise KeyboardInterrupt
            original = original_train(model, optimizer, epoch, device=device)
            random.random()
            np.random.random()
            torch.rand(3)
            return original

        def capture(event):
            snapshots.append(capture_rng_state())

        with patch.object(runner, "train_epoch", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_fixture(request, auth, progress=capture)
        interrupted = self.store(request)
        self.assertEqual((interrupted.state.status, interrupted.state.next_epoch_index), ("interrupted", 1))
        random.seed(23)
        np.random.seed(23)
        torch.manual_seed(23)

        def training(model, optimizer, epoch, *, device):
            resumed.append((epoch.epoch_number, optimizer.param_groups[0]["lr"], capture_rng_state()))
            return original_train(model, optimizer, epoch, device=device)

        with patch.object(runner, "train_epoch", side_effect=training):
            report = self.run_fixture(replace(request, mode="resume"), auth)
        self.assertEqual([epoch for epoch, _, _ in resumed], [2])
        _, rate, actual = resumed[0]
        self.assertEqual(rate, interrupted.state.history[0]["learning_rate_next"])
        expected = snapshots[0]
        self.assertEqual(actual.python, expected.python)
        np.testing.assert_equal(actual.numpy, expected.numpy)
        torch.testing.assert_close(actual.torch_cpu, expected.torch_cpu, rtol=0, atol=0)
        self.assertEqual([row["epoch"] for row in report.state.history], [1, 2])
        self.assertEqual(report.state.history[-1]["learning_rate_next"], self.common.scheduler.minimum_learning_rate)

    def test_interrupted_pilot_matches_uninterrupted_commits_with_random_progress_callbacks(self):
        request, auth = self.request("roi_pilot")
        interrupted_request = replace(request, spec=replace(request.spec, attempt_id="interrupted"))

        class StochasticClassifier(TrackedClassifier):
            def forward(self, images):
                logits = super().forward(images)
                if self.training:
                    return logits + torch.rand_like(logits) * (0.1 + random.random() + np.random.random())
                return logits

        def model_factory(_):
            return StochasticClassifier()

        def observe(_):
            random.random()
            np.random.random()
            torch.rand(2)

        def interrupt(event):
            observe(event)
            raise KeyboardInterrupt

        reference = self.run_fixture(request, auth, model_factory=model_factory, progress=observe)
        with self.assertRaises(KeyboardInterrupt):
            self.run_fixture(interrupted_request, auth, model_factory=model_factory, progress=interrupt)
        boundary = self.store(interrupted_request).state
        self.assertEqual((boundary.status, boundary.progress.completed_epoch), ("interrupted", 1))
        resumed_epochs = []

        def observe_resumed(event):
            observe(event)
            resumed_epochs.append(event.epoch)

        resumed = self.run_fixture(replace(interrupted_request, mode="resume"), auth,
                                   model_factory=model_factory, progress=observe_resumed)
        self.assertEqual(resumed_epochs, list(range(2, 16)))
        self.assertEqual(resumed.state.progress, reference.state.progress)
        self.assertEqual(resumed.state.status, "completed")
        for actual, expected in zip(resumed.state.history, reference.state.history, strict=True):
            self.assertEqual({key: value for key, value in actual.items() if not key.endswith("_seconds")},
                             {key: value for key, value in expected.items() if not key.endswith("_seconds")})

        actual = read_checkpoint(resumed.paths["last.pt"])["state"]
        expected = read_checkpoint(reference.paths["last.pt"])["state"]
        for key in ("model", "optimizer"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        for key in ("optimizer_groups", "scheduler", "learning_rate"):
            self.assertEqual(actual[key], expected[key])
        for key in actual["rng"]:
            if key == "torch_cpu":
                torch.testing.assert_close(actual["rng"][key], expected["rng"][key], rtol=0, atol=0)
            else:
                self.assertEqual(actual["rng"][key], expected["rng"][key])
        self.assertEqual(resumed.final_metrics["validation"], reference.final_metrics["validation"])
        for name in ("slice_predictions.csv", "patient_predictions.json"):
            self.assertEqual(resumed.paths[name].read_bytes(), reference.paths[name].read_bytes())

    def test_invalid_training_leaves_no_epoch_and_refuses_unrecoverable_resume(self):
        request, auth = self.request("final")
        with patch.object(runner, "step_epoch_scheduler", side_effect=AssertionError("incomplete epoch stepped")):
            with self.assertRaises(EpochError):
                self.run_fixture(request, auth, model_factory=lambda _: TrackedClassifier(failure="logits"))
        attempt = self.store(request)
        self.assertEqual((attempt.state.status, attempt.state.history), ("failed", ()))
        self.assertNotIn("last.pt", attempt.paths)
        with self.assertRaisesRegex(PersistenceError, "new attempt ID"):
            self.run_fixture(replace(request, mode="resume"), auth)

    def test_failed_validation_prevents_epoch_publication_and_scheduler_step(self):
        request, auth = self.request("roi_pilot")
        with (
            patch.object(runner, "validate_epoch", side_effect=EpochError("validation failed")),
            patch.object(runner, "step_epoch_scheduler", side_effect=AssertionError("failed validation stepped")),
        ):
            with self.assertRaisesRegex(EpochError, "validation failed"):
                self.run_fixture(request, auth)
        attempt = self.store(request)
        self.assertEqual((attempt.state.status, attempt.state.history), ("failed", ()))

    def test_commit_failure_before_publication_discards_live_state_and_requires_restoration(self):
        self.check_commit_failure(published=False)

    def test_commit_error_after_publication_never_repeats_that_epoch(self):
        self.check_commit_failure(published=True)

    def check_commit_failure(self, *, published):
        request, auth = self.request("final", final_epochs=3)
        commit_epoch = ExperimentAttempt.commit_epoch
        original_step = runner.step_epoch_scheduler
        schedulers = []
        failed_states = []

        def persist(attempt, plan, rates, model, optimizer, scheduler):
            if plan.training.epoch_number != 2:
                return commit_epoch(attempt, plan, rates, model, optimizer, scheduler)
            failed_states.append(model.weight.detach().clone())
            if published:
                commit_epoch(attempt, plan, rates, model, optimizer, scheduler)
            raise OSError("synthetic publication error")

        def step(scheduler, training, validation):
            schedulers.append((scheduler, scheduler.last_epoch, training.epoch_number))
            return original_step(scheduler, training, validation)

        first = []
        with (
            patch.object(ExperimentAttempt, "commit_epoch", autospec=True, side_effect=persist),
            patch.object(runner, "step_epoch_scheduler", side_effect=step),
        ):
            with self.assertRaisesRegex(OSError, "publication error") as failure:
                self.run_fixture(request, auth, progress=lambda event: first.append(event.epoch))
        self.assertEqual(first, [1])
        stored = self.store(request)
        boundary = 2 if published else 1
        self.assertEqual(stored.state.progress.completed_epoch, boundary)
        self.assertTrue(any(f"epoch {boundary}." in note for note in failure.exception.__notes__))

        observed = []
        original_train = runner.train_epoch

        def inspect_state(model, optimizer, epoch, *, device):
            observed.append(model.weight.detach().clone())
            return original_train(model, optimizer, epoch, device=device)

        with (
            patch.object(runner, "step_epoch_scheduler", side_effect=step),
            patch.object(runner, "train_epoch", side_effect=inspect_state),
        ):
            report = self.run_fixture(replace(request, mode="resume"), auth)
        self.assertEqual([row["epoch"] for row in report.state.history], [1, 2, 3])
        self.assertEqual([epoch for _, _, epoch in schedulers], [1, 2, *range(boundary + 1, 4)])
        self.assertTrue(all(previous == epoch - 1 for _, previous, epoch in schedulers))
        self.assertIsNot(schedulers[1][0], schedulers[2][0])
        self.assertEqual(torch.equal(observed[0], failed_states[0]), published)

    def test_corruption_requires_explicit_current_offer_and_environment_review(self):
        request, auth = self.request("final", final_epochs=3)
        train = runner.train_epoch

        def fail_after_two(model, optimizer, epoch, *, device):
            if epoch.epoch_number == 3:
                raise EpochError("stop after two committed epochs")
            return train(model, optimizer, epoch, device=device)

        with patch.object(runner, "train_epoch", side_effect=fail_after_two):
            with self.assertRaises(EpochError):
                self.run_fixture(request, auth)
        self.store(request).paths["last.pt"].write_bytes(b"synthetic corruption")
        offer = self.store(request)
        self.assertIsInstance(offer, RecoveryOffer)
        self.assertEqual(offer.lost_epochs, (2,))
        resume = replace(request, mode="resume")
        with self.assertRaisesRegex(PersistenceError, "Explicit approval"):
            self.run_fixture(resume, auth)
        self.assertEqual(self.store(request), offer)

        configure = runner._configure_environment

        def changed_environment(*args):
            return replace(configure(*args), python="reviewed-synthetic-python")

        approval = runner.RecoveryApproval(offer, "synthetic rollback approval")
        with patch.object(runner, "_configure_environment", side_effect=changed_environment):
            with self.assertRaisesRegex(IncompatibleAttempt, "requires explicit review"):
                self.run_fixture(resume, auth, recovery=approval)
            self.assertEqual(self.store(request), offer)
            result = self.run_fixture(resume, auth, recovery=approval, environment_approval="synthetic environment approval")
        self.assertEqual(result.state.status, "completed")
        self.assertEqual([row["epoch"] for row in result.state.history], [1, 2, 3])

    def test_interrupted_finalization_resumes_selected_export_without_training(self):
        request, auth = self.request("final")
        with patch.object(ExperimentAttempt, "finalize", side_effect=OSError("export interrupted")):
            with self.assertRaisesRegex(OSError, "export interrupted"):
                self.run_fixture(request, auth)
        failed = self.store(request)
        self.assertEqual(failed.state.status, "failed")
        self.assertEqual(failed.state.progress.termination, "epoch_budget")
        self.assertNotIn("final_metrics.json", failed.paths)
        with (
            patch.object(runner, "train_epoch", side_effect=AssertionError("retraining")),
            patch.object(ExperimentAttempt, "restore", side_effect=AssertionError("optimizer restoration")),
        ):
            resumed = self.run_fixture(replace(request, mode="resume"), auth)
        self.assertEqual(resumed.state.status, "completed")
        self.assertEqual(resumed.state.history, failed.state.history)
        self.assertEqual(resumed.state.selected, failed.state.selected)

    def test_abrupt_exit_in_finalizing_leaves_the_same_selected_checkpoint(self):
        request, auth = self.request("final")
        with patch.object(ExperimentAttempt, "finalize", side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                self.run_fixture(request, auth)
        finalizing = self.store(request)
        self.assertEqual(finalizing.state.status, "finalizing")
        with patch.object(runner, "train_epoch", side_effect=AssertionError("retraining")):
            completed = self.run_fixture(replace(request, mode="resume"), auth)
        self.assertEqual(completed.state.selected, finalizing.state.selected)

    def test_reporting_uses_committed_history_and_handles_missing_final_artifact(self):
        request, auth = self.request("final")
        preview_request = replace(request, artifact_root=self.root / "_synthetic", mode="resume")
        missing = runner.preflight_experiment(preview_request)
        self.assertIsNone(missing.attempt)
        self.assertFalse(self.root.exists())
        with (
            patch.object(ExperimentAttempt, "finalize", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            self.run_fixture(request, auth)
        with patch.object(runner, "PreprocessingPipeline", side_effect=AssertionError) as pipeline:
            preview = runner.preflight_experiment(preview_request)
        pipeline.assert_not_called()
        self.assertEqual([row["epoch"] for row in preview.attempt.state.history], [1, 2])
        self.assertIsNone(preview.attempt.final_metrics)

    def test_progress_callback_failure_does_not_repeat_or_invalidate_epochs(self):
        request, auth = self.request("final")
        notified = []

        def callback(event):
            notified.append(event.epoch)
            event.metrics["train_loss"] = -1
            raise RuntimeError("display failed")

        with self.assertLogs("src.training.runner", level="WARNING") as logged:
            result = self.run_fixture(request, auth, progress=callback)
        self.assertEqual(len(logged.output), 2)
        self.assertEqual(notified, [1, 2])
        self.assertTrue(all(row["train_loss"] >= 0 for row in result.state.history))
        self.assertEqual(result.state.status, "completed")

    def test_nested_runner_is_rejected_before_it_can_train(self):
        request, auth = self.request("final")
        second = replace(request, spec=replace(request.spec, attempt_id="two"))
        blocked = []
        registry = ExperimentRegistry(self.root / "_synthetic")
        with registry.execution_lock():
            with self.assertRaisesRegex(WriteConflict, "owns this artifact root"):
                self.run_fixture(request, auth)

        def progress(event):
            try:
                self.run_fixture(second, auth)
            except WriteConflict as error:
                blocked.append(str(error))

        self.run_fixture(request, auth, progress=progress)
        self.assertEqual(len(blocked), 2)
        self.assertFalse(registry.attempt_path(ResolvedRunConfig(self.common, second.spec)).exists())


class NotebookContractTests(unittest.TestCase):
    def test_notebook_structure_and_safe_default_without_executing_cells(self):
        notebook = json.loads((PROJECT / "notbooks" / "phase_6_training.ipynb").read_text())
        self.assertEqual(notebook["nbformat"], 4)
        cells = notebook["cells"]
        self.assertEqual(len({cell["id"] for cell in cells}), len(cells))
        self.assertEqual([cell["id"] for cell in cells if cell["cell_type"] == "markdown"], [
            "introduction", "configuration-title", "preparation-title", "campaign-title",
            "historical-title",
        ])
        modules = {}
        archived = []
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("".join(cell["source"]))
            if "historical-evidence" in cell["metadata"].get("tags", ()):
                self.assertEqual(len(tree.body), 1)
                self.assertIsInstance(tree.body[0], ast.If)
                self.assertIs(tree.body[0].test.value, False)
                archived.append(cell)
                continue
            self.assertEqual(cell["outputs"], [])
            self.assertIsNone(cell["execution_count"])
            modules[cell["id"]] = tree
        self.assertTrue(any("76.5 s" in json.dumps(cell["outputs"]) for cell in archived))
        configuration = modules["configuration"]
        settings = {node.targets[0].id: ast.literal_eval(node.value) for node in configuration.body
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and isinstance(node.value, (ast.Constant, ast.Dict))}
        self.assertIs(settings["RUN_CAMPAIGN"], False)
        self.assertIsNone(settings["INTEGRATION_APPROVAL"])
        self.assertEqual(settings["APPROVALS"], {})
        execution = modules["campaign-execution"]
        guard = next(node for node in execution.body if isinstance(node, ast.If))
        self.assertEqual(guard.test.id, "RUN_CAMPAIGN")
        calls = [(key, node) for key, module in modules.items() for node in ast.walk(module)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "execute"]
        self.assertEqual([key for key, _ in calls], ["campaign-execution"])
        self.assertTrue(any(calls[0][1] in ast.walk(statement) for statement in guard.body))
        for module in modules.values():
            self.assertTrue(all(not isinstance(node, ast.Attribute)
                                or node.attr not in {"run_experiment", "_run_synthetic_experiment", "mount",
                                                     "verify_baseline", "train_epoch"}
                                for node in ast.walk(module)))


if __name__ == "__main__":
    unittest.main()
