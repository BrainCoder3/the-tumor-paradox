"""Dataset-free Phase 6.2.2 tests for configuration, AdamW and cosine scheduling."""

import json
import math
import unittest
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.training.config import (
    ApprovedFinalDuration, ExperimentSpec, FrozenMargin, ResolvedRunConfig, load_training_config,
)
from src.training.optimization import build_optimizer, build_scheduler
from src.training.reproducibility import build_matched_model


CONFIG = Path(__file__).resolve().parent / "configs" / "training.json"
SYNTHETIC_MARGIN = FrozenMargin(30, "synthetic margin approval fixture")
SYNTHETIC_DURATION = ApprovedFinalDuration(24, "synthetic duration approval fixture")


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.common = load_training_config(CONFIG)
        self.document = json.loads(CONFIG.read_text(encoding="utf-8"))
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / "synthetic-training.json"

    def test_all_approved_settings(self):
        self.assertEqual(asdict(self.common), {
            "schema_version": 1,
            "verification_scope": "development",
            "optimizer": {
                "name": "AdamW", "learning_rate": 0.0003, "beta1": 0.9, "beta2": 0.999,
                "epsilon": 1e-8, "amsgrad": False, "weight_decay": 0.01, "no_decay_weight": 0.0,
            },
            "scheduler": {
                "name": "CosineAnnealingLR", "minimum_learning_rate": 0.00001,
                "step_frequency": "once_per_completed_epoch", "warmup": False, "warm_restarts": False,
            },
            "objective": {"loss": "unweighted_slice_cross_entropy", "gradient_clipping": None,
                          "additional_dropout": None},
            "batching": {
                "effective_batch_size": 16, "max_training_micro_batch_size": 4,
                "max_validation_batch_size": 4, "drop_last": False, "preserve_native_shape": True,
                "artificial_padding": False, "resize": False,
            },
            "data_loader": {
                "num_workers": 0, "persistent_workers": False, "pin_memory": False, "drop_last": False,
                "training_order": "deterministic_per_epoch", "validation_order": "manifest", "cache": False,
            },
            "reproducibility": {
                "master_seed": 42, "precision": "fp32", "seed_derivation": "tumor-paradox-training-v1",
                "augmentation_seed_derivation": "tumor-paradox-augmentation-v1", "cudnn_benchmark": False,
                "cudnn_deterministic": True, "deterministic_algorithms": True, "deterministic_warn_only": True,
                "cuda_workspace_config": ":4096:8",
            },
        })

    def test_rejects_malformed_duplicate_and_nonfinite_json(self):
        for payload, message in (
            ("{", "Cannot read"),
            ('{"schema_version": 1, "schema_version": 1}', "Duplicate"),
            ("[]", "JSON object"),
            ('{"optimizer":{"learning_rate": NaN}}', "finite"),
            ('{"optimizer":{"learning_rate": Infinity}}', "finite"),
            ('{"optimizer":{"learning_rate": -Infinity}}', "finite"),
            (json.dumps(self.document).replace("0.0003", "1e999"), "finite"),
        ):
            with self.subTest(payload=payload[:64]):
                self.path.write_text(payload, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_training_config(self.path)

    def test_rejects_missing_unknown_and_unauthorized_settings(self):
        for section, key, value, message in (
            (None, "verification_scope", "full", "development"),
            (None, "independent_test", True, "unknown fields.*independent_test"),
            (None, "schema_version", True, "integer 1"),
            ("scheduler", "t_max", 15, "unknown fields.*t_max"),
            ("scheduler", "name", "StepLR", "CosineAnnealingLR"),
            ("optimizer", "name", "SGD", "AdamW"),
            ("optimizer", "learning_rate", -1.0, "approved training protocol"),
            ("optimizer", "amsgrad", 0, "type bool"),
            ("batching", "effective_batch_size", True, "type int"),
            ("batching", "max_training_micro_batch_size", 8, "approved training protocol"),
            ("objective", "label_smoothing", 0.1, "unknown fields.*label_smoothing"),
            ("data_loader", "num_workers", 2, "approved training protocol"),
            ("reproducibility", "precision", "fp16", "fp32"),
        ):
            with self.subTest(section=section, key=key, value=value):
                document = deepcopy(self.document)
                target = document if section is None else document[section]
                target[key] = value
                self.path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_training_config(self.path)

        for section, key in ((None, "verification_scope"), ("optimizer", "weight_decay")):
            with self.subTest(section=section, missing=key):
                document = deepcopy(self.document)
                target = document if section is None else document[section]
                del target[key]
                self.path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, f"missing fields.*{key}"):
                    load_training_config(self.path)

    def test_resolves_all_six_pilots(self):
        for model in ("B1", "B2"):
            for margin in (20, 30, 40):
                with self.subTest(model=model, margin=margin):
                    spec = ExperimentSpec("roi_pilot", model, "fixture", "attempt", "fold_1", margin)
                    run = ResolvedRunConfig(self.common, spec)
                    self.assertEqual((run.minimum_epochs, run.maximum_epochs, run.t_max), (15, 15, 15))
                    self.assertEqual((run.checkpoint_priority, run.checkpoint_epoch), (("final_epoch",), 15))
                    self.assertIsNone(run.early_stopping)
                    self.assertEqual(run.training_folds, ("fold_2", "fold_3", "fold_4", "fold_5"))
                    self.assertEqual((run.input_kind, run.training_subset, run.margin_percent), ("roi", "train", margin))
                    self.assertEqual((run.initialization_id, run.augmentation_id), ("fold_1", "fold_1"))

    def test_resolves_primary_stage(self):
        folds = tuple(f"fold_{index}" for index in range(1, 6))
        for model in ("A1", "A2", "B1", "B2"):
            for fold in folds:
                with self.subTest(model=model, fold=fold):
                    margin = SYNTHETIC_MARGIN if model.startswith("B") else None
                    spec = ExperimentSpec("primary", model, "fixture", "attempt", fold, frozen_margin=margin)
                    run = ResolvedRunConfig(self.common, spec)
                    self.assertEqual(run.training_folds, tuple(member for member in folds if member != fold))
                    self.assertEqual(run.margin_percent, 30 if margin else None)
                    self.assertEqual((run.minimum_epochs, run.maximum_epochs, run.t_max), (20, 30, 30))
                    self.assertEqual(asdict(run.early_stopping), {
                        "patience": 10, "min_delta": 0.0, "monitor": "validation_patient_macro_f1",
                        "mode": "maximize", "reset_on": "strict_improvement",
                    })
                    self.assertEqual(run.checkpoint_priority, (
                        "highest_validation_patient_macro_f1", "lowest_validation_slice_mean_cross_entropy",
                        "earliest_epoch",
                    ))
                    self.assertIsNone(run.checkpoint_epoch)

    def test_resolves_final_stage_with_synthetic_approval(self):
        for model in ("A1", "A2", "B1", "B2"):
            with self.subTest(model=model):
                margin = SYNTHETIC_MARGIN if model.startswith("B") else None
                spec = ExperimentSpec("final", model, "fixture", "attempt", frozen_margin=margin,
                                      final_duration=SYNTHETIC_DURATION)
                run = ResolvedRunConfig(self.common, spec)
                self.assertIsNone(run.spec.validation_fold)
                self.assertIsNone(run.early_stopping)
                self.assertEqual(run.training_subset, "final_train")
                self.assertEqual(run.training_folds, tuple(f"fold_{index}" for index in range(1, 6)))
                self.assertEqual((run.initialization_id, run.augmentation_id), ("final", "final"))
                self.assertEqual((run.minimum_epochs, run.maximum_epochs, run.t_max), (24, 24, 24))
                self.assertEqual((run.checkpoint_priority, run.checkpoint_epoch), (("final_epoch",), 24))

    def test_invalid_stage_model_fold_margin_and_approval_combinations(self):
        primary = ExperimentSpec("primary", "A1", "fixture", "attempt", "fold_1")
        for options, message in (
            ({"stage": "test"}, "stage must be"),
            ({"model_id": "C1"}, "model_id"),
            ({"validation_fold": "fold_6"}, "validation_fold"),
            ({"validation_fold": None}, "validation_fold"),
            ({"experiment_id": ""}, "experiment_id"),
            ({"attempt_id": " "}, "attempt_id"),
            ({"margin_percent": 20}, "Whole-image"),
            ({"model_id": "B1"}, "FrozenMargin"),
            ({"model_id": "B1", "margin_percent": 30, "frozen_margin": SYNTHETIC_MARGIN}, "FrozenMargin"),
            ({"model_id": "B2", "frozen_margin": {"margin_percent": 30}}, "FrozenMargin"),
            ({"stage": "roi_pilot", "margin_percent": 20}, "require B1 or B2"),
            ({"stage": "roi_pilot", "model_id": "B1", "validation_fold": "fold_2"}, "validation fold_1"),
            ({"stage": "roi_pilot", "model_id": "B1", "margin_percent": 25}, "ROI margin"),
            ({"stage": "roi_pilot", "model_id": "B1", "margin_percent": 20.0}, "ROI margin"),
            ({"stage": "roi_pilot", "model_id": "B1", "margin_percent": True}, "ROI margin"),
            ({"stage": "final", "final_duration": SYNTHETIC_DURATION}, "without a validation fold"),
            ({"stage": "final", "validation_fold": None}, "ApprovedFinalDuration"),
            ({"stage": "final", "validation_fold": None, "final_duration": 24}, "ApprovedFinalDuration"),
            ({"final_duration": SYNTHETIC_DURATION}, "Only final training"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                replace(primary, **options)

        with self.assertRaisesRegex(ValueError, "approval_reference"):
            FrozenMargin(30, "")
        for epochs in (0, 31, float("nan"), True):
            with self.subTest(epochs=epochs), self.assertRaisesRegex(ValueError, "integer from 1 to 30"):
                ApprovedFinalDuration(epochs, "synthetic fixture")
        with self.assertRaises(TypeError):
            ExperimentSpec("primary", "A1", "fixture", "attempt", "fold_1", maximum_epochs=20)

    def test_configuration_objects_are_immutable_and_validate_direct_construction(self):
        spec = ExperimentSpec("primary", "B1", "fixture", "attempt", "fold_1", frozen_margin=SYNTHETIC_MARGIN)
        run = ResolvedRunConfig(self.common, spec)
        for instance, attribute in (
            (run, "maximum_epochs"), (run.early_stopping, "patience"), (spec, "attempt_id"),
            (SYNTHETIC_MARGIN, "margin_percent"), (SYNTHETIC_DURATION, "epochs"),
            (self.common, "verification_scope"), (self.common.optimizer, "learning_rate"),
        ):
            with self.subTest(attribute=attribute), self.assertRaises(FrozenInstanceError):
                setattr(instance, attribute, 1)
        self.assertIsInstance(run.checkpoint_priority, tuple)
        with self.assertRaisesRegex(ValueError, "requires validated"):
            replace(self.common, optimizer=self.document["optimizer"])
        with self.assertRaisesRegex(ValueError, "approved training protocol"):
            replace(self.common.optimizer, learning_rate=0.1)
        with self.assertRaisesRegex(ValueError, "development"):
            replace(self.common, verification_scope="full")

    def test_fingerprint_ignores_json_order_paths_and_operational_identifiers(self):
        other_path = self.directory / "relocated-and-reordered.json"
        other_path.write_text(json.dumps(self.document, sort_keys=True, indent=4), encoding="utf-8")
        other = load_training_config(other_path)
        spec = ExperimentSpec("primary", "B1", "fixture", "attempt", "fold_1", frozen_margin=SYNTHETIC_MARGIN)
        changed = replace(spec, experiment_id="another-id", attempt_id="another-attempt",
                          frozen_margin=FrozenMargin(30, "relocated synthetic approval"))
        original = ResolvedRunConfig(self.common, spec).scientific_fingerprint
        self.assertRegex(original, r"^[0-9a-f]{64}$")
        self.assertEqual(original, ResolvedRunConfig(other, changed).scientific_fingerprint)

    def test_scientific_configuration_changes_fingerprint(self):
        pilot = ExperimentSpec("roi_pilot", "B1", "fixture", "attempt", "fold_1", 30)
        primary = replace(pilot, stage="primary", margin_percent=None, frozen_margin=SYNTHETIC_MARGIN)
        final = replace(primary, stage="final", validation_fold=None, final_duration=SYNTHETIC_DURATION)
        specs = (
            pilot, replace(pilot, margin_percent=20), replace(pilot, model_id="B2"), primary,
            replace(primary, validation_fold="fold_2"), final,
            replace(final, final_duration=ApprovedFinalDuration(25, "synthetic fixture")),
        )
        fingerprints = {ResolvedRunConfig(self.common, spec).scientific_fingerprint for spec in specs}
        self.assertEqual(len(fingerprints), len(specs))


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        self.common = load_training_config(CONFIG)
        spec = ExperimentSpec("primary", "A1", "fixture", "attempt", "fold_1")
        self.run_config = ResolvedRunConfig(self.common, spec)

    def test_adamw_groups_exactly_cover_real_architecture(self):
        for model_id in ("A1", "A2", "B1", "B2"):
            with self.subTest(model_id=model_id):
                margin = SYNTHETIC_MARGIN if model_id.startswith("B") else None
                run = replace(self.run_config, spec=replace(self.run_config.spec, model_id=model_id, frozen_margin=margin))
                model = build_matched_model(run)
                model.backbone[0][0].weight.requires_grad_(False)
                optimizer = build_optimizer(run, model)
                self.assertIsInstance(optimizer, torch.optim.AdamW)
                decay = [id(p) for name, p in model.named_parameters()
                         if p.requires_grad and (name == "head.weight" or (p.ndim == 4 and name.endswith(".weight")))]
                no_decay = [id(p) for name, p in model.named_parameters()
                            if p.requires_grad and (name.endswith(".bias") or (p.ndim == 1 and name.endswith(".weight")))]
                actual = [[id(p) for p in group["params"]] for group in optimizer.param_groups]
                self.assertEqual(actual, [decay, no_decay])
                self.assertEqual(len(decay) + len(no_decay), len(set(decay + no_decay)))
                self.assertEqual(set(decay + no_decay), {id(p) for p in model.parameters() if p.requires_grad})
                self.assertEqual([group["weight_decay"] for group in optimizer.param_groups], [0.01, 0.0])
                for group in optimizer.param_groups:
                    self.assertEqual((group["lr"], group["betas"], group["eps"], group["amsgrad"]),
                                     (0.0003, (0.9, 0.999), 1e-8, False))
                self.assertEqual(len(optimizer.state), 0)

    def test_unsupported_trainable_parameter_and_conflicting_sharing_fail(self):
        with self.assertRaisesRegex(ValueError, "No approved weight-decay policy.*weight"):
            build_optimizer(self.run_config, nn.Embedding(2, 2, _weight=torch.zeros((2, 2))))
        with torch.random.fork_rng(devices=[]):
            model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
        model[1].bias = model[0].weight
        with self.assertRaisesRegex(ValueError, "conflicting weight-decay"):
            build_optimizer(self.run_config, model)
        model[1].bias = None
        model[1].weight = model[0].weight
        optimizer = build_optimizer(self.run_config, model)
        self.assertEqual(len(optimizer.param_groups[0]["params"]), 1)

    def test_optimizers_construct_independent_fresh_state(self):
        with torch.random.fork_rng(devices=[]):
            first = nn.Linear(2, 1)
            second = nn.Linear(2, 1)
        one = build_optimizer(self.run_config, first)
        two = build_optimizer(self.run_config, second)
        first.weight.grad = torch.ones_like(first.weight)
        one.step()
        self.assertIn(first.weight, one.state)
        self.assertEqual(len(two.state), 0)
        fresh = build_optimizer(self.run_config, first)
        self.assertEqual(len(fresh.state), 0)

    def make_schedule(self, run):
        parameter = nn.Parameter(torch.tensor([0.0]))
        optimizer = torch.optim.AdamW([parameter], lr=run.common.optimizer.learning_rate)
        return optimizer, build_scheduler(run, optimizer)

    def test_scheduler_uses_all_three_stage_horizons(self):
        pilot = ExperimentSpec("roi_pilot", "B1", "fixture", "attempt", "fold_1", 20)
        final = ExperimentSpec("final", "A1", "fixture", "attempt", final_duration=SYNTHETIC_DURATION)
        for spec, expected in ((pilot, 15), (self.run_config.spec, 30), (final, 24)):
            with self.subTest(stage=spec.stage):
                optimizer, scheduler = self.make_schedule(ResolvedRunConfig(self.common, spec))
                self.assertIsInstance(scheduler, CosineAnnealingLR)
                self.assertEqual((scheduler.T_max, scheduler.eta_min, scheduler.last_epoch), (expected, 1e-5, 0))
                self.assertEqual(optimizer.param_groups[0]["lr"], 0.0003)
                self.assertEqual(len(optimizer.state), 0)

    def test_cosine_trajectory_endpoint_and_state_restoration(self):
        run = self.run_config
        optimizer, scheduler = self.make_schedule(run)
        clone_optimizer, clone_scheduler = self.make_schedule(run)
        for epoch in range(1, run.t_max + 1):
            optimizer.step()
            scheduler.step()
            expected = 1e-5 + (0.0003 - 1e-5) * (1 + math.cos(math.pi * epoch / run.t_max)) / 2
            self.assertAlmostEqual(scheduler.get_last_lr()[0], expected, places=14)
            if epoch == 8:
                clone_scheduler.load_state_dict(deepcopy(scheduler.state_dict()))
                clone_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
                self.assertEqual(clone_scheduler.last_epoch, epoch)
                self.assertEqual(clone_optimizer.param_groups[0]["lr"], scheduler.get_last_lr()[0])
            if epoch > 8:
                clone_optimizer.step()
                clone_scheduler.step()
                self.assertEqual(scheduler.get_last_lr(), clone_scheduler.get_last_lr())
        self.assertEqual(optimizer.param_groups[0]["lr"], 1e-5)
        self.assertEqual(scheduler.T_max, run.maximum_epochs)

    def test_schedule_rejects_incorrect_initial_lr(self):
        optimizer = torch.optim.AdamW([nn.Parameter(torch.tensor([0.0]))], lr=0.001)
        with self.assertRaisesRegex(ValueError, "initial LR"):
            build_scheduler(self.run_config, optimizer)


if __name__ == "__main__":
    unittest.main()
