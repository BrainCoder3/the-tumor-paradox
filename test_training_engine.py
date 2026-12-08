"""Manual CPU tests for Phase 6.2.3 using only in-memory slices."""

import math
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.data.augmentation import AugmentationParameters, make_geometry, sample_parameters
from src.data.batching import AccumulationResult, backward_accumulation_window, collate_native
from src.data.config import load_config
from src.data.dataset import PreprocessedDataset, ProcessedSample, SampleMetadata
from src.data.roi import Box, expand_tumor_box
from src.data.splits import SliceRecord
from src.evaluation.config import MODELS, load_evaluation_config
from src.evaluation.metrics import CLASS_ORDER, classification_metrics, mean_cross_entropy
from src.training.config import (
    ApprovedFinalDuration, ExperimentSpec, FrozenMargin, ResolvedRunConfig, load_training_config,
)
from src.training.engine import EpochError, prepare_epoch, step_epoch_scheduler, train_epoch, validate_epoch
from src.training.optimization import build_optimizer, build_scheduler
from src.training.reproducibility import augmentation_seed, build_loader_generator, build_matched_model, training_order


CONFIG_DIR = Path(__file__).resolve().parent / "configs"
CPU = "cpu"


def records(count, *, fold="fold_2"):
    return tuple(
        SliceRecord(f"slice-{i:03d}", f"{i:05d}", CLASS_ORDER[i % 3], (17, 19), "development", fold)
        for i in range(count)
    )


class SyntheticSource:
    """Supply the real dataset-view contract without constructing a real pipeline."""

    def __init__(self, rows, *, scope="development"):
        self.integrity = SimpleNamespace(scope=scope)
        self.config = load_config(CONFIG_DIR / "preprocessing.json")
        self.records = tuple(rows)
        self.views = []
        self.visited = []

    def dataset(self, subset, *, fold, input_kind, margin_percent, epoch, augment):
        self.views.append((subset, fold, input_kind, margin_percent, epoch, augment))
        return PreprocessedDataset(
            self, self.records, subset, "final" if subset == "final_train" else fold, epoch, margin_percent,
        )

    def _process(self, view, row):
        self.visited.append(row.sample_id)
        index = int(row.sample_id.split("-")[-1])
        label = CLASS_ORDER.index(row.tumor_class)
        params = AugmentationParameters()
        if view.epoch is not None:
            params = sample_parameters(
                self.config.augmentation, global_seed=self.config.global_seed, run_id=view.run_id,
                epoch=view.epoch, sample_id=row.sample_id,
            )
        crop = None
        shape = row.shape
        if view.margin_percent is not None:
            crop = expand_tumor_box(Box(0, 0, 8 + index % 4, 9), row.shape, view.margin_percent)
            shape = crop.expanded_box.shape
        image = np.zeros((1, *shape), dtype=np.float32)
        image[0, 0, :3] = (index / 8, 2.0, 1.0 - index / 5)
        image[0, -1, -1] = index
        support = np.ones(shape, dtype=bool)
        meta = SampleMetadata(
            row.sample_id, row.patient_id, row.tumor_class, label + 1, row.shape, row.split, row.fold,
            view.subset, view.run_id, view.epoch, support, support.copy() if crop else None,
            crop, params, make_geometry(row.shape, params),
        )
        return ProcessedSample(image, label, meta)


class TrackedClassifier(nn.Linear):
    """Use three pixels as features and capture only detached synthetic monitoring data."""

    def __init__(self, *, failure=None, fail_at=1):
        super().__init__(3, 3)
        with torch.no_grad():
            self.weight.copy_(torch.eye(3))
            self.bias.zero_()
        self.failure = failure
        self.fail_at = fail_at
        self.calls = []
        self.logits = []

    def forward(self, images):
        self.calls.append((self.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
                           images.dtype, images[:, 0, -1, -1].tolist()))
        logits = super().forward(images[:, 0, 0, :3])
        if len(self.calls) == self.fail_at:
            if self.failure == "logits":
                logits = logits * float("nan")
            if self.failure == "loss":
                bound = torch.finfo(torch.float32).max
                logits = logits * 0 + logits.new_tensor((-bound, bound, -bound))
        self.logits.append(logits.detach().clone())
        return logits


def ids(windows):
    return [tuple(meta.sample_id for batch in window for meta in batch.metadata) for window in windows]


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.common = load_training_config(CONFIG_DIR / "training.json")
        cls.evaluation = load_evaluation_config(CONFIG_DIR / "evaluation.json")

    def run_config(self, model="A1", *, stage="primary", margin=20, attempt="synthetic"):
        return ResolvedRunConfig(self.common, ExperimentSpec(
            stage, model, f"fixture-{stage}-{model}-{margin}", attempt,
            None if stage == "final" else "fold_1",
            margin_percent=margin if stage == "roi_pilot" else None,
            frozen_margin=FrozenMargin(margin, "synthetic fixture") if model.startswith("B")
            and stage != "roi_pilot" else None,
            final_duration=ApprovedFinalDuration(3, "synthetic fixture") if stage == "final" else None,
        ))

    def prepare(self, rows, *, run=None, epoch=1, validation=False):
        return prepare_epoch(run or self.run_config(), SyntheticSource(rows), rows,
                             epoch_number=epoch, validation=validation)

    def test_native_cap_preserves_pixels_metadata_and_legacy_behavior(self):
        rows = list(records(16))
        source = SyntheticSource(rows)
        view = source.dataset("train", fold="fold_1", input_kind="whole",
                              margin_percent=None, epoch=0, augment=True)
        samples = [view[index] for index in range(len(rows))]
        self.assertEqual([len(batch.labels) for batch in collate_native(samples)], [16])
        self.assertEqual([len(batch.labels) for batch in collate_native(samples, max_batch_size=4)], [4] * 4)

        # A shape change breaks a consecutive run even if a later shape matches.
        smaller = replace(samples[5], image=samples[5].image[:, :-1, :])
        samples[5] = smaller
        batches = collate_native(samples, max_batch_size=4)
        self.assertEqual([len(batch.labels) for batch in batches], [4, 1, 1, 4, 4, 2])
        flattened = [(image, label, meta) for batch in batches
                     for image, label, meta in zip(batch.images, batch.labels, batch.metadata, strict=True)]
        for (images, label, metadata), sample in zip(flattened, samples, strict=True):
            torch.testing.assert_close(images, torch.from_numpy(sample.image), atol=0, rtol=0)
            self.assertEqual(label.item(), sample.label)
            self.assertIs(metadata, sample.metadata)
        for limit in (False, 0, -1, 4.0, "4"):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "positive integer"):
                collate_native(samples, max_batch_size=limit)
        with self.assertRaisesRegex(ValueError, "zero-based label"):
            collate_native([replace(samples[0], label=0.5)], max_batch_size=4)
        with self.assertRaisesRegex(ValueError, "FP32 pixels"):
            collate_native([samples[0], replace(samples[1], image=samples[1].image.astype(np.float16))],
                           max_batch_size=4)

    def test_epoch_preparation_pairs_order_windows_augmentation_and_loader_seed(self):
        rows = records(35)
        whole, pilot, roi = SyntheticSource(rows), SyntheticSource(rows), SyntheticSource(rows)
        configs = (
            self.run_config(), self.run_config("B1", stage="roi_pilot", margin=30),
            self.run_config("B2", attempt="different"),
        )
        prepared = tuple(prepare_epoch(run, source, rows, epoch_number=2)
                         for run, source in zip(configs, (whole, pilot, roi), strict=True))
        self.assertEqual([source.visited for source in (whole, pilot, roi)], [[], [], []])
        expected = training_order(rows, configs[0], epoch_index=1)
        window_ids = [tuple(row.sample_id for row in expected[start:start + 16]) for start in range(0, 35, 16)]
        physical_counts = []
        for source, epoch in zip((whole, pilot, roi), prepared, strict=True):
            self.assertEqual(epoch.epoch_index, 1)
            self.assertEqual(source.views[0][-2:], (1, True))
            self.assertEqual(epoch.batches.generator.initial_seed(),
                             build_loader_generator(epoch.run, epoch_index=1).initial_seed())
            windows = list(epoch.batches)
            self.assertEqual(ids(windows), window_ids)
            self.assertEqual(source.visited, [row.sample_id for row in expected])
            physical_counts.append([len(window) for window in windows])
            for window in windows:
                for batch in window:
                    for meta in batch.metadata:
                        self.assertEqual(meta.run_id, "fold_1")
                        self.assertEqual(meta.augmentation.sample_seed, augmentation_seed(
                            configs[0], epoch_index=1, sample_id=meta.sample_id,
                        ))
        self.assertEqual(physical_counts[0], [4, 4, 1])
        self.assertGreater(sum(physical_counts[-1]), sum(physical_counts[0]))
        self.assertEqual(ids(prepared[0].batches), window_ids)
        displayed_first = self.prepare(rows)
        self.assertEqual(displayed_first.epoch_index, 0)
        self.assertNotEqual(displayed_first.ordered_records, prepared[0].ordered_records)

    def test_backward_uses_short_window_denominator_and_detached_same_pass_logits(self):
        rows = list(records(3))
        rows[-1] = replace(rows[-1], shape=(13, 15))
        view = SyntheticSource(rows).dataset(
            "train", fold="fold_1", input_kind="whole", margin_percent=None, epoch=0, augment=True,
        )
        batches = collate_native([view[index] for index in range(len(rows))], max_batch_size=4)
        self.assertEqual([len(batch.labels) for batch in batches], [2, 1])
        model, legacy, reference = (TrackedClassifier() for _ in range(3))
        expected_logits = torch.cat([reference(batch.images) for batch in batches])
        expected_loss = F.cross_entropy(expected_logits, torch.cat([batch.labels for batch in batches]))
        expected_loss.backward()

        result = backward_accumulation_window(model, batches, collect_logits=True)
        legacy_loss = backward_accumulation_window(legacy, batches)
        self.assertIsInstance(result, AccumulationResult)
        self.assertEqual(result.slice_count, 3)
        self.assertIsNone(result.logits.grad_fn)
        self.assertFalse(result.logits.requires_grad)
        self.assertFalse(result.mean_loss.requires_grad)
        self.assertFalse(legacy_loss.requires_grad)
        self.assertEqual(len(model.calls), len(batches))
        torch.testing.assert_close(result.logits, expected_logits.detach())
        torch.testing.assert_close(result.mean_loss, expected_loss.detach())
        torch.testing.assert_close(legacy_loss, result.mean_loss)
        for actual, old, target in zip(model.parameters(), legacy.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, target.grad, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(old.grad, target.grad, atol=1e-6, rtol=1e-5)

    def test_training_updates_and_metrics_come_from_the_same_forward_passes(self):
        epoch = self.prepare(records(35))
        model = TrackedClassifier()
        optimizer = build_optimizer(epoch.run, model)
        scheduler = build_scheduler(epoch.run, optimizer)
        before = model.weight.detach().clone()
        with torch.autocast(device_type=CPU, dtype=torch.bfloat16):
            result = train_epoch(model, optimizer, epoch, device=CPU)
        self.assertEqual((result.slice_count, result.optimizer_updates, result.micro_batch_count), (35, 3, 9))
        self.assertEqual(result.sample_ids, tuple(row.sample_id for row in epoch.ordered_records))
        self.assertEqual(result.patient_ids, tuple(row.patient_id for row in epoch.ordered_records))
        self.assertEqual(len(model.calls), 9)
        self.assertTrue(all(call[:4] == (True, True, False, torch.float32) for call in model.calls))
        self.assertFalse(torch.equal(model.weight, before))
        self.assertEqual(optimizer.state[model.weight]["step"].item(), 3)
        truth = [CLASS_ORDER.index(row.tumor_class) for row in epoch.ordered_records]
        logits = torch.cat(model.logits)
        self.assertAlmostEqual(result.mean_cross_entropy, mean_cross_entropy(truth, logits.numpy()), places=6)
        expected = classification_metrics(truth, logits.argmax(dim=1).tolist())
        self.assertEqual(result.slice_metrics.accuracy, expected.accuracy)
        self.assertEqual(result.slice_metrics.macro_f1, expected.macro_f1)
        self.assertEqual(scheduler.last_epoch, 0)
        self.assertEqual(result.learning_rate, self.common.optimizer.learning_rate)
        self.assertGreater(result.duration_seconds, 0.0)
        self.assertIsNone(result.peak_gpu_memory_bytes)

    def test_bad_windows_fail_without_an_optimizer_update(self):
        epoch = self.prepare(records(4))
        ((batch,),) = list(epoch.batches)
        for bad_batches, reason in (
            ((), "Incomplete coverage"),
            (((),), "Wrong number of slices"),
            (((replace(batch, metadata=batch.metadata[:3]),),), "Wrong number of slices"),
            (((replace(batch, metadata=(batch.metadata[1], *batch.metadata[1:])),),), "ordered sample"),
            (((replace(batch, metadata=(replace(batch.metadata[0], sample_id="unexpected"), *batch.metadata[1:])),),),
             "ordered sample"),
            (((replace(batch, metadata=(replace(batch.metadata[0], patient_id="wrong"), *batch.metadata[1:])),),),
             "metadata mismatch"),
            (((replace(batch, labels=batch.labels + 3),),), "Class label mismatch"),
            (((replace(batch, images=batch.images[:, 0]),),), "shape"),
            (((replace(batch, images=batch.images * float("nan")),),), "Nonfinite input"),
        ):
            with self.subTest(reason=reason):
                model = TrackedClassifier()
                optimizer = build_optimizer(epoch.run, model)
                before = deepcopy(model.state_dict())
                with self.assertRaisesRegex(EpochError, reason):
                    train_epoch(model, optimizer, replace(epoch, batches=bad_batches), device=CPU)
                self.assertEqual(len(optimizer.state), 0)
                for key, tensor in model.state_dict().items():
                    torch.testing.assert_close(tensor, before[key], rtol=0, atol=0)

        oversized = self.prepare(records(5))
        (part,) = oversized.batches
        bad = replace(
            part[0], images=torch.cat([piece.images for piece in part]),
            labels=torch.cat([piece.labels for piece in part]), metadata=part[0].metadata + part[1].metadata,
        )
        model = TrackedClassifier()
        optimizer = build_optimizer(oversized.run, model)
        with self.assertRaisesRegex(EpochError, "violates the limit of 4"):
            train_epoch(model, optimizer, replace(oversized, batches=((bad,),)), device=CPU)
        self.assertEqual(len(optimizer.state), 0)

    def test_nonfinite_logits_loss_and_gradients_block_the_current_update(self):
        epoch = self.prepare(records(8))
        for mode, reason in (("logits", "Nonfinite logits"), ("loss", "Nonfinite cross-entropy"),
                             ("gradient", "nonfinite accumulated gradients")):
            with self.subTest(mode=mode):
                model = TrackedClassifier(failure=mode, fail_at=2)
                if mode == "gradient":
                    model.weight.register_hook(lambda grad: grad * float("inf"))
                optimizer = build_optimizer(epoch.run, model)
                initial = model.weight.detach().clone()
                with self.assertRaisesRegex(EpochError, reason):
                    train_epoch(model, optimizer, epoch, device=CPU)
                self.assertEqual(len(optimizer.state), 0)
                torch.testing.assert_close(model.weight, initial, rtol=0, atol=0)

    def test_failed_late_window_reports_partial_state_and_preserves_prior_update(self):
        epoch = self.prepare(records(19))
        model = TrackedClassifier(failure="logits", fail_at=5)
        optimizer = build_optimizer(epoch.run, model)
        scheduler = build_scheduler(epoch.run, optimizer)
        with self.assertRaisesRegex(EpochError, r"window 2.*updates: 1.*partial epoch updates"):
            train_epoch(model, optimizer, epoch, device=CPU)
        self.assertEqual(optimizer.state[model.weight]["step"].item(), 1)
        self.assertEqual(scheduler.last_epoch, 0)
        with self.assertRaisesRegex(ValueError, "successful training"):
            step_epoch_scheduler(scheduler, None)

    def test_nonfinite_post_update_parameters_fail_the_epoch(self):
        epoch = self.prepare(records(4))
        model = TrackedClassifier()
        optimizer = build_optimizer(epoch.run, model)

        def poison_parameters(*_):
            with torch.no_grad():
                model.weight.fill_(float("inf"))

        optimizer.register_step_post_hook(poison_parameters)
        with self.assertRaisesRegex(EpochError, "partial epoch updates.*nonfinite parameters"):
            train_epoch(model, optimizer, epoch, device=CPU)
        self.assertEqual(optimizer.state[model.weight]["step"].item(), 1)

    def test_validation_retains_manifest_order_and_aggregates_all_slices_per_patient(self):
        rows = list(records(6, fold="fold_1"))
        rows[3] = replace(rows[3], patient_id=rows[0].patient_id)
        rows = (rows[4], rows[3], rows[2], rows[0], rows[1], rows[5])
        source = SyntheticSource(rows)
        prepared = prepare_epoch(self.run_config(), source, rows, epoch_number=1, validation=True)
        model = TrackedClassifier()
        optimizer = build_optimizer(prepared.run, model)
        scheduler = build_scheduler(prepared.run, optimizer)
        before = deepcopy(model.state_dict())
        optimizer_before = deepcopy(optimizer.state_dict())
        with torch.autocast(device_type=CPU, dtype=torch.bfloat16):
            result = validate_epoch(model, prepared, self.evaluation, device=CPU)
        self.assertEqual(source.views[0][-2:], (None, False))
        self.assertEqual(source.visited, [row.sample_id for row in rows])
        self.assertEqual([v for call in model.calls for v in call[-1]], [4, 3, 2, 0, 1, 5])
        self.assertTrue(all(call[:4] == (False, False, True, torch.float32) for call in model.calls))
        for key, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, before[key], atol=0, rtol=0)
        self.assertEqual(optimizer.state_dict(), optimizer_before)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertEqual(scheduler.last_epoch, 0)
        self.assertEqual((result.slice_count, result.patient_count, result.physical_batch_count), (6, 5, 2))

        logits = torch.cat(model.logits)
        truth = [CLASS_ORDER.index(row.tumor_class) for row in rows]
        probs = logits.softmax(dim=1).numpy()
        expected_classes = probs.argmax(axis=1)
        self.assertAlmostEqual(result.mean_cross_entropy, mean_cross_entropy(truth, logits.numpy()), places=6)
        self.assertEqual(result.slice_metrics.macro_f1, classification_metrics(truth, expected_classes).macro_f1)
        for row, prediction, label, expected_prob in zip(rows, result.slice_predictions, truth, probs, strict=True):
            self.assertEqual((prediction.sample_id, prediction.patient_id, prediction.true_class,
                              prediction.model, prediction.split, prediction.fold),
                             (row.sample_id, row.patient_id, label, "A1", "development", "fold_1"))
            self.assertEqual(prediction.predicted_class, int(expected_prob.argmax()))
            np.testing.assert_array_equal(prediction.probabilities, expected_prob)
            self.assertAlmostEqual(sum(prediction.probabilities), 1.0, places=6)

        expected_patients = {}
        for row, prob in zip(rows, probs, strict=True):
            expected_patients.setdefault(row.patient_id, []).append(prob.astype(np.float64))
        for patient in result.patient_predictions:
            expected_prob = np.mean(expected_patients[patient.patient_id], axis=0)
            np.testing.assert_array_equal(patient.probabilities, expected_prob)
            self.assertEqual(patient.predicted_class, int(expected_prob.argmax()))
        metrics = classification_metrics(
            [next(label for row, label in zip(rows, truth) if row.patient_id == pid)
             for pid in sorted(expected_patients)],
            [np.mean(expected_patients[pid], axis=0).argmax() for pid in sorted(expected_patients)],
        )
        self.assertEqual(result.patient_metrics.macro_f1, metrics.macro_f1)
        self.assertEqual(result.patient_metrics.accuracy, metrics.accuracy)
        self.assertEqual(result.slice_metrics.accuracy, classification_metrics(truth, expected_classes).accuracy)
        self.assertEqual(result.patient_predictions[0].sample_ids, ("slice-000", "slice-003"))

    def test_validation_rejects_missing_duplicate_augmented_or_invalid_predictions(self):
        epoch = self.prepare(records(5, fold="fold_1"), validation=True)
        windows = tuple(epoch.batches)
        ((batch,), _) = windows
        duplicates = replace(batch, metadata=(batch.metadata[1], *batch.metadata[1:]))
        augmented = replace(batch.metadata[0], augmentation=AugmentationParameters(contrast_factor=1.1))
        augmented_batch = replace(batch, metadata=(augmented, *batch.metadata[1:]))
        for data, reason in ((windows[:1], "Incomplete coverage"),
                             (((duplicates,), windows[1]), "ordered sample"),
                             (((augmented_batch,), windows[1]), "Validation augmentation")):
            with self.subTest(reason=reason), self.assertRaisesRegex(EpochError, reason):
                validate_epoch(TrackedClassifier(), replace(epoch, batches=data), self.evaluation, device=CPU)
        with patch.object(torch.Tensor, "softmax", lambda tensor, dim: torch.full_like(tensor, float("nan"))):
            with self.assertRaisesRegex(EpochError, "Invalid normalized probabilities"):
                validate_epoch(TrackedClassifier(), epoch, self.evaluation, device=CPU)

    def test_all_approved_models_support_the_same_engine(self):
        for model_id in MODELS:
            with self.subTest(model=model_id):
                run = self.run_config(model_id)
                model = build_matched_model(run)
                optimizer = build_optimizer(run, model)
                train = train_epoch(model, optimizer, self.prepare(records(2), run=run), device=CPU)
                validation = validate_epoch(
                    model, self.prepare(records(2, fold="fold_1"), run=run, validation=True),
                    self.evaluation, device=CPU,
                )
                self.assertEqual((train.slice_count, train.optimizer_updates, validation.patient_count), (2, 1, 2))
                self.assertEqual({row.model for row in validation.slice_predictions}, {model_id})

    def test_scheduler_steps_only_at_an_explicit_successful_boundary(self):
        for stage in ("primary", "roi_pilot", "final"):
            with self.subTest(stage=stage):
                run = self.run_config("B1" if stage == "roi_pilot" else "A1", stage=stage)
                epoch = self.prepare(records(3), run=run)
                model = TrackedClassifier()
                optimizer = build_optimizer(run, model)
                scheduler = build_scheduler(run, optimizer)
                train = train_epoch(model, optimizer, epoch, device=CPU)
                self.assertEqual(scheduler.last_epoch, 0)
                self.assertEqual(scheduler.get_last_lr(), [self.common.optimizer.learning_rate] * 2)
                valid = None
                if stage != "final":
                    invalid_view = self.prepare(records(2, fold="fold_1"), run=run, validation=True)
                    with self.assertRaises(EpochError):
                        validate_epoch(TrackedClassifier(failure="logits"), invalid_view, self.evaluation, device=CPU)
                    with self.assertRaisesRegex(ValueError, "successful validation"):
                        step_epoch_scheduler(scheduler, train)
                    self.assertEqual(scheduler.last_epoch, 0)
                    valid = validate_epoch(model, invalid_view, self.evaluation, device=CPU)
                else:
                    self.assertEqual(run.augmentation_id, "final")
                    self.assertTrue(all(meta.run_id == "final" for window in epoch.batches
                                        for batch in window for meta in batch.metadata))
                self.assertEqual(scheduler.last_epoch, 0)

                rates = step_epoch_scheduler(scheduler, train, valid)
                minimum = self.common.scheduler.minimum_learning_rate
                self.assertEqual(rates.used, self.common.optimizer.learning_rate)
                self.assertAlmostEqual(rates.next_epoch,
                                       minimum + (rates.used - minimum) * (1 + math.cos(math.pi / run.t_max)) / 2)
                self.assertEqual(scheduler.T_max, run.maximum_epochs)
                self.assertEqual(scheduler.last_epoch, 1)
                with self.assertRaisesRegex(ValueError, "scheduler state"):
                    step_epoch_scheduler(scheduler, train, valid)

    def test_isolation_validates_scope_fold_and_manifest_before_reading_any_sample(self):
        rows = records(4)
        run = self.run_config()
        held_out = (replace(rows[0], split="test", fold=None), *rows[1:])
        same_patient_other_class = (rows[0], replace(rows[1], patient_id=rows[0].patient_id), *rows[2:])
        for expected, scope, validation, reason in (
            (rows, "full", False, "development verification"),
            (held_out, "development", False, "eligible development folds"),
            (held_out, "development", True, "eligible development folds"),
            (rows, "development", True, "eligible development folds"),
            ((rows[0], *rows), "development", False, "Duplicate expected sample"),
            (same_patient_other_class, "development", False, "Inconsistent class or fold"),
        ):
            with self.subTest(reason=reason):
                source = SyntheticSource(rows, scope=scope)
                with self.assertRaisesRegex(ValueError, reason):
                    prepare_epoch(run, source, expected, epoch_number=1, validation=validation)
                self.assertEqual(source.views, [])
                self.assertEqual(source.visited, [])
        source = SyntheticSource(rows[::-1])
        with self.assertRaisesRegex(ValueError, "manifest membership or order"):
            prepare_epoch(run, source, rows, epoch_number=1)
        self.assertEqual(source.visited, [])
        source.config = replace(source.config, global_seed=0)
        with self.assertRaisesRegex(ValueError, "augmentation seed"):
            prepare_epoch(run, source, rows, epoch_number=1)
        with self.assertRaisesRegex(ValueError, "Displayed epoch"):
            prepare_epoch(run, source, rows, epoch_number=0)
        with self.assertRaisesRegex(ValueError, "held-out development fold"):
            prepare_epoch(self.run_config(stage="final"), source, rows, epoch_number=1, validation=True)


if __name__ == "__main__":
    unittest.main()
