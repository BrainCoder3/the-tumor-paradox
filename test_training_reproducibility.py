"""Dataset-free Phase 6.2.2 tests for paired random streams and CPU RNG state."""

import os
import random
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.data.augmentation import sample_parameters, sample_seed
from src.data.config import load_config
from src.data.splits import SliceRecord
from src.training.config import (
    ApprovedFinalDuration, ExperimentSpec, FrozenMargin, ResolvedRunConfig, load_training_config,
)
from src.training.reproducibility import (
    augmentation_seed, build_loader_generator, build_matched_model, capture_rng_state,
    configure_determinism, derive_seed, restore_rng_state, training_order,
)


CONFIG_DIR = Path(__file__).resolve().parent / "configs"


class ReproducibilityTests(unittest.TestCase):
    def setUp(self):
        self.common = load_training_config(CONFIG_DIR / "training.json")
        self.addCleanup(restore_rng_state, capture_rng_state())

    def primary(self, model="A1", fold="fold_1", attempt="first"):
        margin = FrozenMargin(30, "synthetic margin approval fixture") if model.startswith("B") else None
        spec = ExperimentSpec("primary", model, "fixture", attempt, fold, frozen_margin=margin)
        return ResolvedRunConfig(self.common, spec)

    def pilot(self, model, margin, attempt="first"):
        return ResolvedRunConfig(
            self.common, ExperimentSpec("roi_pilot", model, "fixture", attempt, "fold_1", margin),
        )

    def assert_modules_match(self, first, second):
        first_state, second_state = first.state_dict(), second.state_dict()
        self.assertEqual(list(first_state), list(second_state))
        for name in first_state:
            with self.subTest(tensor=name):
                self.assertTrue(torch.equal(first_state[name], second_state[name]))

    def assert_global_states_equal(self, first, second):
        self.assertEqual(first.python, second.python)
        self.assertEqual(first.numpy[0], second.numpy[0])
        np.testing.assert_array_equal(first.numpy[1], second.numpy[1])
        self.assertEqual(first.numpy[2:], second.numpy[2:])
        self.assertTrue(torch.equal(first.torch_cpu, second.torch_cpu))

    def test_seed_encoding_and_separate_namespaces(self):
        self.assertEqual(derive_seed(42, "initialization", "fold_1"), 0x27A4A457D5096671)
        seeds = (
            derive_seed(42, "initialization", "fold_1"),
            derive_seed(42, "initialization", "fold_2"),
            derive_seed(42, "initialization", "final"),
            derive_seed(42, "sample_order", "fold_1", epoch_index=0),
            derive_seed(42, "sample_order", "fold_1", epoch_index=1),
            derive_seed(42, "data_loader", "fold_1", epoch_index=0),
        )
        self.assertEqual(len(set(seeds)), len(seeds))
        self.assertTrue(all(0 <= seed < 2**64 for seed in seeds))
        for namespace, shared_id, epoch in (("bad", "fold_1", 0), ("sample_order", "run-id", 0),
                                             ("sample_order", "fold_1", True), ("data_loader", "fold_1", -1),
                                             ("initialization", "fold_1", 0), ("sample_order", "fold_1", None)):
            with self.subTest(namespace=namespace, shared_id=shared_id, epoch=epoch):
                with self.assertRaises(ValueError):
                    derive_seed(42, namespace, shared_id, epoch_index=epoch)

    def test_exact_backbone_and_matching_head_initialization_within_fold(self):
        a1, a2, b1, b2 = (build_matched_model(self.primary(model)) for model in ("A1", "A2", "B1", "B2"))
        for other in (a2, b1, b2):
            self.assert_modules_match(a1.backbone, other.backbone)
        self.assert_modules_match(a1.head, b1.head)
        self.assert_modules_match(a2.head, b2.head)
        self.assertEqual(a1.head.in_features, 128)
        self.assertEqual(a2.head.in_features, 640)
        self.assertTrue(all(p.device.type == "cpu" and p.dtype == torch.float32 for p in a1.parameters()))

    def test_all_pilot_margins_match_fresh_primary_fold_one_initialization(self):
        for model in ("B1", "B2"):
            primary = build_matched_model(self.primary(model))
            for margin in (20, 30, 40):
                with self.subTest(model=model, margin=margin):
                    pilot = build_matched_model(self.pilot(model, margin))
                    self.assert_modules_match(primary, pilot)
                    for first, second in zip(primary.parameters(), pilot.parameters(), strict=True):
                        self.assertNotEqual(first.data_ptr(), second.data_ptr())

    def test_initialization_changes_across_folds_and_final_has_own_identity(self):
        fold1 = build_matched_model(self.primary())
        fold2 = build_matched_model(self.primary(fold="fold_2"))
        duration = ApprovedFinalDuration(24, "synthetic final duration fixture")
        final_spec = ExperimentSpec("final", "A1", "fixture", "attempt", final_duration=duration)
        final = build_matched_model(ResolvedRunConfig(self.common, final_spec))
        final_b1 = build_matched_model(ResolvedRunConfig(
            self.common,
            replace(final_spec, model_id="B1", frozen_margin=FrozenMargin(30, "synthetic margin fixture")),
        ))
        self.assertFalse(torch.equal(fold1.backbone[0][0].weight, fold2.backbone[0][0].weight))
        self.assertFalse(torch.equal(fold1.head.weight, fold2.head.weight))
        self.assertFalse(torch.equal(fold1.backbone[0][0].weight, final.backbone[0][0].weight))
        self.assert_modules_match(final, final_b1)

    def test_model_storage_is_independent_and_initialization_leaves_global_rng_untouched(self):
        initial = capture_rng_state()
        first = build_matched_model(self.primary())
        second = build_matched_model(self.primary(attempt="retry"))
        self.assert_global_states_equal(initial, capture_rng_state())
        for left, right in zip(first.parameters(), second.parameters(), strict=True):
            self.assertNotEqual(left.data_ptr(), right.data_ptr())
        before = second.head.weight.detach().clone()
        with torch.no_grad():
            first.head.weight.add_(1)
        self.assertTrue(torch.equal(second.head.weight, before))
        self.assertFalse(torch.equal(first.head.weight, second.head.weight))

    def test_model_construction_failure_also_restores_cpu_rng(self):
        initial = capture_rng_state()
        with patch("src.training.reproducibility.build_model", side_effect=RuntimeError("synthetic failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                build_matched_model(self.primary())
        self.assert_global_states_equal(initial, capture_rng_state())

    def test_order_is_the_same_permutation_across_models_margins_and_attempts(self):
        records = [SliceRecord(str(i), f"patient-{i}", "glioma", (33, 41), "development", "fold_2")
                   for i in range(32)]
        original = tuple(records)
        before = capture_rng_state()
        primary_order = training_order(records, self.primary(), epoch_index=0)
        self.assertEqual(len(primary_order), len(records))
        self.assertCountEqual([id(record) for record in primary_order], [id(record) for record in original])
        paired = [self.primary(model, attempt="retry") for model in ("A1", "A2", "B1", "B2")]
        paired.extend(self.pilot(model, margin, attempt="retry") for model in ("B1", "B2") for margin in (20, 30, 40))
        for run in paired:
            self.assertEqual(primary_order, training_order(records, run, epoch_index=0))
        self.assertEqual(tuple(records), original)
        self.assert_global_states_equal(before, capture_rng_state())

    def test_order_changes_by_epoch_and_is_independent_of_initialization_rng(self):
        ids = tuple(f"slice-{i}" for i in range(32))
        run = self.primary()
        first = training_order(ids, run, epoch_index=0)
        second = training_order(ids, run, epoch_index=1)
        self.assertNotEqual(first, second)
        build_matched_model(run)
        torch.rand(12)
        random.random()
        np.random.random()
        self.assertEqual(first, training_order(ids, run, epoch_index=0))
        self.assertEqual(second, training_order(ids, run, epoch_index=1))
        self.assertEqual((), training_order((), run, epoch_index=0))

    def test_augmentation_is_paired_through_existing_seed_and_parameters(self):
        preprocessing = load_config(CONFIG_DIR / "preprocessing.json")
        for epoch_index in (0, 1):
            sample_id = "synthetic-slice"
            original_seed = sample_seed(preprocessing.global_seed, "fold_1", epoch_index, sample_id)
            for run in (self.primary(), self.primary("A2", attempt="retry"), self.pilot("B1", 20), self.pilot("B2", 40)):
                self.assertEqual(augmentation_seed(run, epoch_index=epoch_index, sample_id=sample_id), original_seed)
                parameters = sample_parameters(
                    preprocessing.augmentation, global_seed=run.common.reproducibility.master_seed,
                    run_id=run.augmentation_id, epoch=epoch_index, sample_id=sample_id,
                )
                self.assertEqual(parameters, sample_parameters(
                    preprocessing.augmentation, global_seed=42, run_id="fold_1", epoch=epoch_index, sample_id=sample_id,
                ))
                self.assertEqual(parameters.sample_seed, original_seed)

    def test_loader_generator_is_independent_and_paired(self):
        before = capture_rng_state()
        one = build_loader_generator(self.primary(), epoch_index=0)
        two = build_loader_generator(self.pilot("B2", 40), epoch_index=0)
        next_epoch = build_loader_generator(self.primary(), epoch_index=1)
        self.assertIsNot(one, two)
        self.assertEqual(one.initial_seed(), two.initial_seed())
        self.assertNotEqual(one.initial_seed(), next_epoch.initial_seed())
        values = torch.rand(8, generator=one)
        self.assertTrue(torch.equal(values, torch.rand(8, generator=two)))
        self.assert_global_states_equal(before, capture_rng_state())

    def test_restores_python_numpy_cpu_and_named_generator_draws(self):
        loader = build_loader_generator(self.primary(), epoch_index=0)
        generators = {"loader": loader}
        state = capture_rng_state(generators=generators)
        expected = (random.random(), np.random.random(5), torch.rand(5), torch.rand(5, generator=loader))
        for _ in range(2):
            restore_rng_state(state, generators=generators)
            self.assertEqual(random.random(), expected[0])
            np.testing.assert_array_equal(np.random.random(5), expected[1])
            self.assertTrue(torch.equal(torch.rand(5), expected[2]))
            self.assertTrue(torch.equal(torch.rand(5, generator=loader), expected[3]))

    def test_restore_rejects_missing_names_and_invalid_rng_bytes_before_changes(self):
        loader = build_loader_generator(self.primary(), epoch_index=0)
        state = capture_rng_state(generators={"loader": loader})
        random.random()
        before = capture_rng_state()
        with self.assertRaisesRegex(ValueError, "generator names"):
            restore_rng_state(state)
        with self.assertRaisesRegex(ValueError, "distinct dedicated"):
            capture_rng_state(generators={"loader": loader, "alias": loader})
        invalid = replace(state, torch_cpu=torch.zeros(1, dtype=torch.uint8))
        with self.assertRaises(RuntimeError):
            restore_rng_state(invalid, generators={"loader": loader})
        self.assert_global_states_equal(before, capture_rng_state())

    def test_cpu_capture_and_restore_never_initialize_cuda(self):
        with (patch("torch.cuda.is_initialized", return_value=False),
              patch("torch.cuda.get_rng_state", side_effect=AssertionError("CUDA state accessed")),
              patch("torch.cuda.device_count", side_effect=AssertionError("CUDA was probed")),
              patch("torch.cuda.set_rng_state", side_effect=AssertionError("CUDA state applied"))):
            state = capture_rng_state()
            self.assertEqual((state.cuda_capabilities, state.torch_cuda), ((), ()))
            restore_rng_state(state)
            incompatible = replace(state, cuda_capabilities=((7, 5),), torch_cuda=(state.torch_cpu,))
            with self.assertRaisesRegex(ValueError, "matching initialized device capabilities"):
                restore_rng_state(incompatible)


class DeterminismTests(unittest.TestCase):
    def setUp(self):
        self.common = load_training_config(CONFIG_DIR / "training.json")
        self.addCleanup(restore_rng_state, capture_rng_state())
        torch_flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
        self.addCleanup(torch.use_deterministic_algorithms, torch_flags[0], warn_only=torch_flags[1])
        self.addCleanup(setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
        self.addCleanup(setattr, torch.backends.cudnn, "deterministic", torch.backends.cudnn.deterministic)

    def test_explicit_cpu_setup_reseeds_and_reports_backend_settings_without_cuda(self):
        with (patch("torch.cuda.is_available", side_effect=AssertionError("CUDA availability probed")),
              patch("torch.cuda.manual_seed_all", side_effect=AssertionError("CUDA seeded")),
              patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": "synthetic-existing-value"})):
            report = configure_determinism(self.common)
            draws = random.random(), np.random.random(), torch.rand(3)
            self.assertEqual(configure_determinism(self.common), report)
            self.assertEqual((random.random(), np.random.random()), draws[:2])
            self.assertTrue(torch.equal(torch.rand(3), draws[2]))
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], "synthetic-existing-value")
        self.assertEqual((report.device, report.seed, report.setup_warnings), ("cpu", 42, ()))
        self.assertEqual(report.requested, report.effective)
        self.assertFalse(report.effective.cudnn_benchmark)
        self.assertTrue(report.effective.cudnn_deterministic)
        self.assertTrue(report.effective.deterministic_algorithms)
        self.assertTrue(report.effective.warn_only)
        self.assertIsNone(report.effective.cuda_workspace_config)

    def test_unsupported_warn_only_mode_emits_and_reports_setup_warning(self):
        with patch("torch.use_deterministic_algorithms", side_effect=TypeError("synthetic older API")):
            with self.assertWarnsRegex(RuntimeWarning, "does not support") as warning:
                report = configure_determinism(self.common)
        self.assertEqual(report.setup_warnings, (str(warning.warning),))


if __name__ == "__main__":
    unittest.main()
