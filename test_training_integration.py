"""Manual Phase 6.3.2 regressions using CPU fixtures and temporary artifacts."""

import ast
import hashlib
import json
import random
import shutil
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch

from src.data.splits import SliceRecord
from src.evaluation.config import MODELS, load_evaluation_config
from src.evaluation.metrics import CLASS_ORDER
from src.training import artifacts, engine, runner
from src.training.artifacts import (
    EnvironmentProvenance, ExperimentAttempt, ExperimentRegistry, PersistenceError, RecoveryOffer,
    RunProvenance, WriteConflict,
)
from src.training.checkpoints import TrainingProgress, ValidationScore, advance_selection, read_checkpoint
from src.training.colab_backup import CheckpointBackups
from src.training.config import ApprovedFinalDuration, ExperimentSpec, FrozenMargin, ResolvedRunConfig, load_training_config
from src.training.engine import EpochError
from src.training.reproducibility import (
    augmentation_seed, build_loader_generator, build_matched_model, capture_rng_state, restore_rng_state, training_order,
)
from test_training_engine import TrackedClassifier
from test_training_runner import CONFIGS, PROJECT, FoldSource


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.common = load_training_config(CONFIGS / "training.json")
        cls.evaluation = load_evaluation_config(CONFIGS / "evaluation.json")
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled(),
                            warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
        cls.addClassCleanup(setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
        cls.addClassCleanup(setattr, torch.backends.cudnn, "deterministic", torch.backends.cudnn.deterministic)
        torch.set_num_threads(1)

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "experiments"
        self.addCleanup(restore_rng_state, capture_rng_state())
        rows = tuple(
            SliceRecord(f"slice-{index:03d}", f"{index:05d}", CLASS_ORDER[index % 3],
                        (17, 19), "development", "fold_1" if index < 3 else "fold_2")
            for index in range(6)
        )
        self.source = FoldSource(rows)
        self.provenance = RunProvenance(
            "a" * 64, "b" * 64,
            {"patient_splits.csv": "c" * 64, "slice_splits.csv": "d" * 64, "split_config.json": "e" * 64},
            "f" * 64, self.evaluation.sha256, "1" * 40,
            EnvironmentProvenance("fixture-python", "fixture-torch", "fixture-numpy", "cpu", {"mode": "fixture"}),
        )
        self.inputs = runner._RunInputs(self.source, rows[3:], rows[:3], self.provenance)
        self.auth = runner.StageAuthorization("integration", "CPU integration fixture", synthetic=True)
        self.registry = ExperimentRegistry(self.root, synthetic=True)

    def request(self, model="A1", *, attempt="attempt_001"):
        margin = 40 if model.startswith("B") else None
        suffix = "_m40" if margin else ""
        spec = ExperimentSpec("integration", model, f"integration_{model}{suffix}_fold_1_s42", attempt,
                              "fold_1", margin_percent=margin)
        return runner.RunRequest(PROJECT, self.root, spec, "cpu")

    def resolve(self, request):
        return ResolvedRunConfig(self.common, request.spec)

    def run_fixture(self, request, *, factory=lambda _: TrackedClassifier(), **options):
        return runner._run_synthetic_experiment(
            request, self.inputs, model_factory=factory, authorization=self.auth, **options,
        )

    def inspect(self, request):
        return self.registry.inspect_saved(self.resolve(request), evaluation=self.evaluation)

    def test_four_models_share_fold_streams_and_use_fresh_matched_weights(self):
        runs = [self.resolve(self.request(model)) for model in MODELS]
        models = [build_matched_model(run) for run in runs]
        self.assertEqual(len({run.scientific_fingerprint for run in runs}), 4)
        for run, model in zip(runs, models, strict=True):
            self.assertEqual(model.model_id, run.spec.model_id)
            self.assertEqual((run.minimum_epochs, run.maximum_epochs, run.t_max, run.checkpoint_epoch), (2, 2, 2, 2))
            self.assertIsNone(run.early_stopping)
            self.assertEqual(run.training_folds, ("fold_2", "fold_3", "fold_4", "fold_5"))
            self.assertEqual(run.margin_percent, 40 if run.input_kind == "roi" else None)
            for epoch_index in (0, 1):
                order = training_order(tuple(range(32)), run, epoch_index=epoch_index)
                self.assertEqual(order, training_order(tuple(range(32)), runs[0], epoch_index=epoch_index))
                self.assertEqual(augmentation_seed(run, epoch_index=epoch_index, sample_id="fixture"),
                                 augmentation_seed(runs[0], epoch_index=epoch_index, sample_id="fixture"))
                self.assertEqual(build_loader_generator(run, epoch_index=epoch_index).initial_seed(),
                                 build_loader_generator(runs[0], epoch_index=epoch_index).initial_seed())
        first = next(models[0].parameters())
        for model in models[1:]:
            partner = next(model.parameters())
            torch.testing.assert_close(first, partner, rtol=0, atol=0)
            self.assertNotEqual(first.data_ptr(), partner.data_ptr())

    def test_integration_rejects_ineligible_configuration_and_preserves_scientific_stages(self):
        whole, roi = self.request().spec, self.request("B2").spec
        for spec, settings in (
            (whole, {"validation_fold": "fold_2"}), (whole, {"model_id": "A3"}),
            (whole, {"margin_percent": 40}), (roi, {"margin_percent": None}),
            (roi, {"margin_percent": 20}), (roi, {"margin_percent": 30}), (roi, {"margin_percent": 40.0}),
            (roi, {"frozen_margin": FrozenMargin(40, "fixture")}),
            (whole, {"final_duration": ApprovedFinalDuration(2, "fixture")}),
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                replace(spec, **settings)
        pilot = replace(roi, stage="roi_pilot")
        primary = replace(roi, stage="primary", margin_percent=None, frozen_margin=FrozenMargin(40, "fixture"))
        final = replace(whole, stage="final", validation_fold=None, final_duration=ApprovedFinalDuration(2, "fixture"))
        for spec, horizon, selection in ((pilot, 15, 15), (primary, 30, None), (final, 2, 2)):
            run = ResolvedRunConfig(self.common, spec)
            self.assertEqual((run.t_max, run.checkpoint_epoch), (horizon, selection))
            self.assertNotIn(run.scientific_fingerprint, {
                ResolvedRunConfig(self.common, whole).scientific_fingerprint,
                ResolvedRunConfig(self.common, roi).scientific_fingerprint,
            })

    def test_real_execution_and_preflight_fail_closed_before_data_access(self):
        request = self.request()
        approval = runner.StageAuthorization("integration", "unverified")
        with patch.object(runner, "PreprocessingPipeline", side_effect=AssertionError) as pipeline:
            preview = runner.preflight_experiment(request, authorization=approval, pause_after_epoch=1)
            self.assertIn("provisioning evidence", " ".join(preview.authorization_issues))
            self.assertNotIn("successful development-only integration evidence", " ".join(preview.authorization_issues))
            for authorization, message in ((None, "Explicit integration"), (approval, "provisioning evidence"),
                                           (self.auth, "isolated CPU fixture path")):
                with self.assertRaisesRegex(PermissionError, message):
                    runner.run_experiment(request, authorization=authorization, execute=True)
            with self.assertRaisesRegex(PermissionError, "execution intent"):
                runner.run_experiment(request, authorization=approval)
            with self.assertRaisesRegex(ValueError, "Only development"):
                runner.run_experiment(replace(request, verification_scope="test"), execute=True)
            pipeline.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_fixed_terminal_selection_ignores_earlier_better_diagnostics(self):
        run = self.resolve(self.request("B1"))
        for first, second in (
            ((0.8, 1.0), (0.3, 1.0)), ((0.5, 0.5), (0.5, 1.0)), ((0.8, 0.5), (0.3, 1.0)),
        ):
            with self.subTest(first=first, second=second):
                previous = advance_selection(run, TrainingProgress(), 1, ValidationScore(*first))
                self.assertIsNone(previous.selected)
                self.assertIsNone(previous.termination)
                progress = advance_selection(run, previous, 2, ValidationScore(*second))
                self.assertEqual((progress.selected.epoch, progress.selected.reason, progress.termination),
                                 (2, "fixed_terminal_epoch", "epoch_budget"))

    def test_backup_failure_leaves_a_committed_epoch_and_retry_precedes_more_training(self):
        request = self.request()
        destination = self.root.parent / "backups"
        destination.mkdir()
        backup = CheckpointBackups(destination)
        reported = []
        before_failure = []

        def fail_after_commit(attempt_path, commit):
            self.assertEqual(self.inspect(request).state.commit, commit)
            self.assertEqual(commit.epoch, 1)
            before_failure.append(capture_rng_state())
            random.random()
            np.random.random()
            torch.rand(1)
            raise OSError("synthetic backup failure")

        with patch.object(backup, "publish", side_effect=fail_after_commit):
            with self.assertRaisesRegex(OSError, "synthetic backup failure"):
                self.run_fixture(request, backup=backup, progress=reported.append)
        after_failure = capture_rng_state()
        self.assertEqual(after_failure.python, before_failure[0].python)
        np.testing.assert_array_equal(after_failure.numpy[1], before_failure[0].numpy[1])
        self.assertEqual(after_failure.numpy[2:], before_failure[0].numpy[2:])
        self.assertTrue(torch.equal(after_failure.torch_cpu, before_failure[0].torch_cpu))
        self.assertEqual(reported, [])
        saved = self.inspect(request).state
        self.assertEqual((saved.status, saved.progress.completed_epoch), ("failed", 1))
        self.assertEqual([view[4] for view in self.source.views if view[5]], [0])

        with patch.object(backup, "publish", wraps=backup.publish) as publish:
            completed = self.run_fixture(replace(request, mode="resume"), backup=backup, progress=reported.append)
        self.assertEqual([call.args[1].epoch for call in publish.call_args_list], [1, 2])
        self.assertEqual([event.epoch for event in reported], [2])
        self.assertEqual([view[4] for view in self.source.views if view[5]], [0, 1])
        self.assertEqual(completed.state.status, "completed")

    def test_complete_lifecycle_and_verified_resources(self):
        request = self.request("B2")
        reported = []
        result = self.run_fixture(request, pause_after_epoch=2, progress=lambda epoch: reported.append(epoch.epoch))
        self.assertEqual(reported, [1, 2])
        self.assertEqual(result.state.status, "completed")
        self.assertEqual(result.state.selected.selection.epoch, 2)
        self.assertEqual(set(result.final_metrics["validation"]), {
            "mean_cross_entropy", "slice_count", "patient_count", "slice", "patient",
        })
        self.assertEqual([view[4] for view in self.source.views if view[5]], [0, 1])
        self.assertEqual(len(self.source.views), 5)
        self.assertIn("slice_predictions.csv", result.paths)
        self.assertIn("patient_predictions.json", result.paths)

        evidence = self.inspect(request).integration_evidence
        self.assertEqual(result.integration_evidence, evidence)
        self.assertEqual(evidence["scope"], "synthetic_cpu")
        self.assertEqual(evidence["identity"]["attempt_id"], request.spec.attempt_id)
        self.assertEqual(evidence["identity"]["scientific_fingerprint"], self.resolve(request).scientific_fingerprint)
        self.assertEqual(evidence["status"], "completed")
        self.assertEqual(evidence["terminal_selected_epoch"], 2)
        self.assertTrue(evidence["finalization_verified"])
        self.assertEqual([row["scheduler_advancements"] for row in evidence["coverage"]], [1, 2])
        self.assertEqual([row["optimizer_updates"] for row in evidence["coverage"]], [1, 1])
        self.assertEqual(evidence["expected_membership"]["validation"]["patients"], ["00000", "00001", "00002"])
        self.assertIsNone(evidence["remote_backup_seconds"])
        self.assertGreater(evidence["referenced_artifact_bytes"], 0)
        for epoch in evidence["resources"]:
            self.assertEqual(epoch["device"], "cpu")
            self.assertGreaterEqual(epoch["commit_seconds"], 0)
            self.assertGreater(epoch["epoch_artifact_bytes"], 0)
            for phase in (epoch["train"], epoch["validation"]):
                self.assertIsNone(phase["peak_allocated_gpu_bytes"])
                self.assertIsNone(phase["peak_reserved_gpu_bytes"])
                self.assertIsNone(phase["gpu_total_bytes"])
                self.assertGreaterEqual(phase["data_loading_seconds"], 0)
                self.assertLessEqual(phase["data_loading_seconds"], phase["duration_seconds"])
                self.assertEqual(phase["slices_per_second"], 3 / phase["duration_seconds"])

    def test_controlled_pause_and_resume_match_an_uninterrupted_cpu_attempt(self):
        class StochasticClassifier(TrackedClassifier):
            def forward(self, images):
                logits = super().forward(images)
                if self.training:
                    return logits + torch.rand_like(logits) * (0.1 + random.random() + np.random.random())
                return logits

        def factory(_):
            return StochasticClassifier()

        def report_progress(_):
            random.random()
            np.random.random()
            torch.rand(2)

        before = capture_rng_state()
        with (
            patch.object(engine._LoaderTiming, "batches", autospec=True, side_effect=lambda _, source: iter(source)),
            patch.object(engine._LoaderTiming, "resources", return_value=None),
        ):
            reference = self.run_fixture(self.request(attempt="reference"), factory=factory, progress=report_progress)
        self.assertIsNone(reference.integration_evidence["resources"][0]["train"]["data_loading_seconds"])
        restore_rng_state(before)
        self.source.views.clear()
        request = self.request()
        paused = self.run_fixture(request, factory=factory, progress=report_progress, pause_after_epoch=1)
        self.assertEqual((paused.state.status, paused.state.next_epoch, paused.state.next_epoch_index),
                         ("interrupted", 2, 1))
        self.assertEqual(len(self.source.views), 2)
        self.assertNotIn("best.pt", paused.paths)
        self.assertFalse(paused.integration_evidence["finalization_verified"])
        self.assertIn("Controlled pause", paused.integration_evidence["observations"]["lifecycle"][-1]["reason"])
        checkpoint = read_checkpoint(paused.paths["last.pt"])
        self.assertEqual(checkpoint["state"]["scheduler"]["T_max"], 2)
        self.assertEqual(checkpoint["state"]["scheduler"]["last_epoch"], 1)
        paused_history = paused.paths["history.csv"].read_bytes()
        paused_evidence = paused.paths["integration_evidence.json"].read_bytes()

        resume = replace(request, mode="resume")
        with self.assertRaisesRegex(ValueError, "already been committed"):
            self.run_fixture(resume, pause_after_epoch=1)
        actual = self.run_fixture(resume, factory=factory, progress=report_progress)
        self.assertEqual([view[4] for view in self.source.views if view[5]], [0, 1])
        self.assertEqual([row["epoch"] for row in actual.state.history], [1, 2])
        self.assertEqual(paused.paths["history.csv"].read_bytes(), paused_history)
        self.assertEqual(paused.paths["integration_evidence.json"].read_bytes(), paused_evidence)
        self.assertEqual(actual.metadata["scientific_fingerprint"], checkpoint["binding"]["scientific_fingerprint"])
        self.assertEqual(actual.state.progress, reference.state.progress)
        for expected, resumed in zip(reference.state.history, actual.state.history, strict=True):
            self.assertEqual({k: v for k, v in expected.items() if not k.endswith("_seconds")},
                             {k: v for k, v in resumed.items() if not k.endswith("_seconds")})
        for name in ("best.pt", "last.pt", "slice_predictions.csv", "patient_predictions.json"):
            if name == "best.pt":
                expected, resumed = (read_checkpoint(report.paths[name]) for report in (reference, actual))
                torch.testing.assert_close(expected["model"], resumed["model"], rtol=0, atol=0)
                self.assertEqual(expected["selection"], resumed["selection"])
            elif name == "last.pt":
                expected, resumed = (read_checkpoint(report.paths[name])["state"] for report in (reference, actual))
                for key in ("model", "optimizer"):
                    torch.testing.assert_close(expected[key], resumed[key], rtol=0, atol=0)
                for key, value in expected["rng"].items():
                    if key == "torch_cpu":
                        torch.testing.assert_close(value, resumed["rng"][key], rtol=0, atol=0)
                    else:
                        self.assertEqual(value, resumed["rng"][key])
                for key in ("scheduler", "learning_rate", "optimizer_groups"):
                    self.assertEqual(expected[key], resumed[key])
            else:
                self.assertEqual(reference.paths[name].read_bytes(), actual.paths[name].read_bytes())

    def test_pause_validation_rejects_bad_targets_without_creating_an_attempt(self):
        request = self.request()
        for target in (True, False, 0, -1, 3, 1.0, "1"):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "Pause requires"):
                self.run_fixture(request, pause_after_epoch=target)
        pilot = replace(self.request("B1"), spec=replace(self.request("B1").spec, stage="roi_pilot"))
        preview = runner.preflight_experiment(pilot, pause_after_epoch=1)
        self.assertTrue(any("Pause requires" in issue for issue in preview.issues))
        self.assertFalse(self.root.exists())

    def test_stage_and_fixture_namespaces_do_not_share_checkpoints_or_approvals(self):
        request = self.request("B1")
        pilot = replace(request, spec=replace(request.spec, stage="roi_pilot"))
        resolved, scientific = self.resolve(request), self.resolve(pilot)
        sentinel = self.registry.attempt_path(scientific)
        sentinel.mkdir(parents=True)
        reserved = sentinel / "fixture.txt"
        reserved.write_text("scientific")
        with self.assertRaisesRegex(ValueError, "full accepted"):
            ExperimentRegistry(self.root).create(resolved, self.provenance, self.inputs.train, self.inputs.validation,
                                                 evaluation=self.evaluation)
        result = self.run_fixture(request)
        self.assertEqual(reserved.read_text(), "scientific")
        self.assertEqual(result.paths["config.json"].parents[2], self.registry.attempt_path(resolved))
        with self.assertRaisesRegex(PermissionError, "Explicit roi_pilot"):
            self.run_fixture(pilot)
        claim = runner.StageAuthorization("roi_pilot", "fixture",
                                          integration=result.integration_evidence, synthetic=True)
        with self.assertRaisesRegex(PermissionError, "Verified successful development-only integration evidence"):
            runner._run_synthetic_experiment(pilot, self.inputs, model_factory=lambda _: TrackedClassifier(),
                                             authorization=claim)
        with self.assertRaises(WriteConflict):
            self.run_fixture(request)
        renamed = replace(pilot, spec=replace(pilot.spec, attempt_id="copied"))
        copied = self.registry.attempt_path(self.resolve(renamed))
        shutil.copytree(self.registry.attempt_path(resolved), copied)
        with self.assertRaises(PersistenceError):
            self.registry.inspect_saved(self.resolve(renamed), evaluation=self.evaluation)
        with self.assertRaises(PersistenceError):
            ExperimentRegistry(self.root / "_synthetic").inspect_saved(resolved, evaluation=self.evaluation)

    def test_training_or_validation_failure_leaves_no_epoch_or_pause(self):
        original_step = runner.step_epoch_scheduler
        for operation in ("train_epoch", "validate_epoch"):
            request = self.request(attempt=operation)
            with (
                self.subTest(operation=operation),
                patch.object(runner, operation, side_effect=EpochError(f"failed {operation}")),
                patch.object(runner, "step_epoch_scheduler", wraps=original_step) as step,
                self.assertRaises(EpochError),
            ):
                self.run_fixture(request, pause_after_epoch=1)
            step.assert_not_called()
            failed = self.inspect(request)
            self.assertEqual((failed.state.status, failed.state.history), ("failed", ()))
            self.assertNotIn("last.pt", failed.paths)
            self.assertIn(operation.split("_")[0], failed.integration_evidence["observations"]["lifecycle"][-1]["reason"])

    def test_failed_epoch_publication_cannot_pause_or_reuse_uncommitted_state(self):
        request = self.request()
        original_publish = artifacts._publish_commit

        def publish(path, head):
            if head["commits"][-1]["epoch"] == 1:
                raise OSError("injected publication failure")
            return original_publish(path, head)

        callback = Mock()
        with patch.object(artifacts, "_publish_commit", side_effect=publish), self.assertRaises(OSError):
            self.run_fixture(request, progress=callback, pause_after_epoch=1)
        callback.assert_not_called()
        failed = self.inspect(request)
        self.assertEqual((failed.state.status, failed.state.progress.completed_epoch), ("failed", 0))
        with self.assertRaisesRegex(PersistenceError, "No committed epoch"):
            self.run_fixture(replace(request, mode="resume"))

    def test_interrupted_finalization_retries_only_terminal_validation(self):
        request = self.request()
        with patch.object(ExperimentAttempt, "finalize", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_fixture(request)
        interrupted = self.inspect(request)
        self.assertEqual((interrupted.state.status, interrupted.state.progress.completed_epoch), ("interrupted", 2))
        self.assertFalse(interrupted.integration_evidence["finalization_verified"])
        self.source.views.clear()
        with patch.object(runner, "train_epoch", side_effect=AssertionError("retraining")):
            result = self.run_fixture(replace(request, mode="resume"))
        self.assertEqual(result.state.status, "completed")
        self.assertEqual(result.state.history, interrupted.state.history)
        self.assertEqual(result.state.selected, interrupted.state.selected)
        self.assertEqual(len(self.source.views), 1)
        self.assertFalse(self.source.views[0][-1])

    def test_verified_evidence_rejects_valid_hashes_for_inconsistent_claims(self):
        request = self.request()
        result = self.run_fixture(request)
        path = result.paths["integration_evidence.json"]
        evidence = json.loads(path.read_text())
        evidence["terminal_selected_epoch"] = 1
        path.write_text(json.dumps(evidence))
        bad = self.inspect(request)
        self.assertIsInstance(bad, RecoveryOffer)

        # Rebind the changed bytes to show that logical inconsistency also fails verification.
        manifest_path = path.with_name("generation.json")
        manifest = json.loads(manifest_path.read_text())
        payload = path.read_bytes()
        manifest["files"][path.name].update(size=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        manifest_path.write_text(json.dumps(manifest))
        index_path = self.registry.attempt_path(self.resolve(request)) / "commit.json"
        index = json.loads(index_path.read_text())
        index["commits"][-1]["sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        index_path.write_text(json.dumps(index))
        offer = self.inspect(request)
        self.assertIsInstance(offer, RecoveryOffer)
        self.assertIn("Integration evidence disagrees", offer.failure)

    def test_notebook_defaults_to_a_read_only_integration_preview(self):
        path = PROJECT / "notbooks" / "phase_6_training.ipynb"
        notebook = json.loads(path.read_text())
        code = {}
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code" and "historical-evidence" not in cell["metadata"].get("tags", ()):
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                code[cell["id"]] = ast.parse("".join(cell["source"]))
        settings = {
            node.targets[0].id: node.value.value
            for node in code["selection"].body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
        }
        self.assertEqual((settings["STAGE"], settings["MODEL_ID"], settings["VALIDATION_FOLD"]),
                         ("integration", "A1", "fold_1"))
        self.assertIs(settings["EXECUTE_EXPERIMENT"], False)
        self.assertIsNone(settings["AUTHORIZATION"])
        self.assertEqual(settings["PAUSE_AFTER_EPOCH"], 1)
        self.assertEqual(settings["MODE"], "new")
        guard = next(node for node in code["execution"].body if isinstance(node, ast.If))
        self.assertEqual(guard.test.id, "EXECUTE_EXPERIMENT")
        calls = [
            (cell, node) for cell, tree in code.items() for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run_experiment"
        ]
        self.assertEqual([cell for cell, _ in calls], ["execution"])
        call = calls[0][1]
        self.assertTrue(any(call in ast.walk(statement) for statement in guard.body))
        self.assertTrue({"pause_after_epoch", "backup"} <= {keyword.arg for keyword in call.keywords})
        self.assertTrue(all(
            node.attr not in {"PreprocessingPipeline", "verify_baseline", "train_epoch", "mount", "upload"}
            for tree in code.values() for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        ))
