"""Manual Phase 5 regression tests using only synthetic tensors and records."""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.architecture_validation import assess_development_roi_feasibility
from src.data.augmentation import AugmentationParameters, make_geometry
from src.data.batching import EFFECTIVE_BATCH_SIZE, backward_accumulation_window, collate_native
from src.data.dataset import ProcessedSample, SampleMetadata
from src.data.loader import CLASS_NAMES
from src.data.roi import EmptyTumorMaskError
from src.data.splits import SliceRecord
from src.evaluation.config import MODELS
from src.models import GlobalAveragePooling, SpatialPyramidPooling, build_model, feature_map_shape


def setUpModule():
    torch.manual_seed(42)


def _sample(index, height, width):
    shape = (height, width)
    label = index % 3
    parameters = AugmentationParameters()
    pixels = np.random.default_rng(index).standard_normal((1, *shape), dtype=np.float32)
    metadata = SampleMetadata(
        f"slice-{index}", f"patient-{index}", CLASS_NAMES[label + 1], label + 1, shape,
        "development", "fold_2", "development", None, None,
        np.ones(shape, dtype=bool), None, None, parameters, make_geometry(shape, parameters),
    )
    return ProcessedSample(pixels, label, metadata)


def _trainable_parameters(module):
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


class ModelTests(unittest.TestCase):
    def test_factory_mapping_independence_and_raw_logits(self):
        expected = (
            ("whole", "aap", GlobalAveragePooling), ("whole", "spp", SpatialPyramidPooling),
            ("roi", "aap", GlobalAveragePooling), ("roi", "spp", SpatialPyramidPooling),
        )
        models = [build_model(model_id) for model_id in MODELS]
        all_parameters = [parameter for model in models for parameter in model.parameters()]
        self.assertEqual(len({parameter.untyped_storage().data_ptr() for parameter in all_parameters}),
                         len(all_parameters))
        self.assertTrue(all(parameter.requires_grad for parameter in all_parameters))
        for model_id, model, (input_kind, pooling, pooling_type) in zip(MODELS, models, expected, strict=True):
            with self.subTest(model=model_id), torch.no_grad():
                self.assertEqual((model.model_id, model.input_kind, model.pooling_kind),
                                 (model_id, input_kind, pooling))
                self.assertIsInstance(model.pooling, pooling_type)
                self.assertEqual(repr(model.backbone), repr(models[0].backbone))
                self.assertEqual(list(model.children()), [model.backbone, model.pooling, model.head])
                self.assertIsInstance(model.head, nn.Linear)
                model.head.weight.zero_()
                model.head.bias.copy_(torch.tensor([2.0, -1.0, 3.0]))
                torch.testing.assert_close(model(torch.zeros(2, 1, 13, 9)),
                                           torch.tensor([[2.0, -1.0, 3.0]] * 2))
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            build_model("C1")

    def test_backbone_block_structure(self):
        backbone = build_model("A1").backbone
        self.assertEqual(len(backbone), 4)
        for block, (in_channels, out_channels, stride) in zip(
            backbone, ((1, 16, 2), (16, 32, 2), (32, 64, 2), (64, 128, 1)), strict=True
        ):
            self.assertEqual(tuple(type(layer) for layer in block), (nn.Conv2d, nn.GroupNorm, nn.ReLU) * 2)
            for conv, norm, channels, step in ((block[0], block[1], in_channels, stride),
                                               (block[3], block[4], out_channels, 1)):
                self.assertEqual((conv.in_channels, conv.out_channels), (channels, out_channels))
                self.assertEqual(conv.stride, (step, step))
                self.assertEqual((conv.kernel_size, conv.padding, conv.dilation, conv.groups),
                                 ((3, 3), (1, 1), (1, 1), 1))
                self.assertIsNone(conv.bias)
                self.assertEqual((norm.num_groups, norm.num_channels, norm.affine), (8, out_channels, True))

    def test_parameter_counts(self):
        expected = {"A1": (128, 387, 294_099), "A2": (640, 1_923, 295_635),
                    "B1": (128, 387, 294_099), "B2": (640, 1_923, 295_635)}
        for model_id, (descriptor, head, total) in expected.items():
            with self.subTest(model=model_id):
                model = build_model(model_id)
                self.assertEqual((model.head.in_features, model.head.out_features), (descriptor, 3))
                self.assertEqual(_trainable_parameters(model.backbone), 293_712)
                self.assertEqual(_trainable_parameters(model.head), head)
                self.assertEqual(_trainable_parameters(model), total)

    @torch.inference_mode()
    def test_native_shapes_at_every_block(self):
        shapes = (
            (512, 512), (256, 256), (125, 125), (111, 111), (97, 97), (21, 24), (25, 26),
            (27, 30), (9, 9), (8, 8), (1, 1), (37, 53), (9, 257), (301, 9), (511, 510),
        )
        for model_id in ("A1", "A2"):
            model = build_model(model_id).eval()
            actual = []
            handles = [block.register_forward_hook(lambda module, inputs, output: actual.append(tuple(output.shape)))
                       for block in model.backbone]
            try:
                for height, width in shapes:
                    with self.subTest(model=model_id, height=height, width=width):
                        actual.clear()
                        logits = model(torch.zeros((1, height, width)))
                        expected = [(1, channels, (height + scale - 1) // scale, (width + scale - 1) // scale)
                                    for channels, scale in ((16, 2), (32, 4), (64, 8), (128, 8))]
                        self.assertEqual(actual, expected)
                        self.assertEqual(feature_map_shape(height, width), expected[-1][2:])
                        self.assertEqual(logits.shape, (1, 3))
                        self.assertTrue(logits.isfinite().all())
            finally:
                for handle in handles:
                    handle.remove()

    def test_rejects_invalid_dimensions_channel_counts_and_dtype(self):
        model = build_model("B2")
        for shape in ((9, 9), (1, 1, 1, 9, 9), (0, 1, 9, 9), (1, 0, 9, 9), (1, 1, 9, 0),
                      (1, 0, 9), (2, 9, 9), (1, 3, 9, 9)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "nonempty MRI tensor"):
                model(torch.empty(shape))
        with self.assertRaisesRegex(TypeError, "float32"):
            model(torch.ones(1, 1, 9, 9, dtype=torch.float64))

    def _check_backward(self, device):
        for model_id in MODELS:
            with self.subTest(model=model_id, device=device):
                model = build_model(model_id).to(device)
                target = []
                pooling_input = []

                def capture(module, inputs, output):
                    output.retain_grad()
                    target.append(output)

                handles = (
                    model.grad_cam_target.register_forward_hook(capture),
                    model.pooling.register_forward_pre_hook(lambda module, inputs: pooling_input.append(inputs[0])),
                )
                try:
                    logits = model(torch.randn(2, 1, 21, 24, device=device))
                    loss = F.cross_entropy(logits, torch.tensor([0, 2], device=device))
                    self.assertEqual(logits.shape, (2, 3))
                    self.assertTrue(logits.isfinite().all())
                    self.assertTrue(loss.isfinite())
                    loss.backward()
                finally:
                    for handle in handles:
                        handle.remove()
                self.assertEqual(len(target), 1)
                self.assertIs(target[0], pooling_input[0])
                self.assertEqual(target[0].shape, (2, 128, 3, 3))
                self.assertTrue(torch.all(target[0] >= 0))
                self.assertIsNotNone(target[0].grad)
                self.assertTrue(target[0].grad.isfinite().all())
                self.assertGreater(target[0].grad.abs().sum().item(), 0)
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(parameter.grad.isfinite().all())

    def test_cpu_forward_and_backward_to_grad_cam_target(self):
        self._check_backward("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "No CUDA-capable PyTorch device is available")
    def test_cuda_forward_and_backward_to_grad_cam_target(self):
        self._check_backward("cuda")


class PoolingTests(unittest.TestCase):
    def test_aap_values_shape_and_no_parameters(self):
        pool = GlobalAveragePooling()
        features = torch.tensor([[[[1., 2.], [3., 6.]], [[2., 4.], [6., 12.]]]])
        torch.testing.assert_close(pool(features), torch.tensor([[3., 6.]]))
        self.assertEqual(pool(torch.zeros(2, 128, 3, 5)).shape, (2, 128))
        self.assertIsInstance(pool[0], nn.AdaptiveAvgPool2d)
        self.assertEqual(pool[0].output_size, (1, 1))
        self.assertEqual(list(pool.parameters()), [])

    def test_spp_odd_overlapping_bins_and_channel_major_order(self):
        pool = SpatialPyramidPooling()
        first = torch.arange(1., 10.).reshape(3, 3)
        features = torch.stack((first, first * 2)).unsqueeze(0)
        expected = torch.tensor([[5., 10., 3., 4., 6., 7., 6., 8., 12., 14.]])
        torch.testing.assert_close(pool(features), expected)
        self.assertEqual([level.output_size for level in pool.levels], [(1, 1), (2, 2)])
        self.assertTrue(all(isinstance(level, nn.AdaptiveAvgPool2d) for level in pool.levels))
        self.assertEqual(pool(torch.zeros(2, 128, 3, 5)).shape, (2, 640))
        self.assertEqual(list(pool.parameters()), [])

    def test_spp_repeats_one_pixel_map(self):
        features = torch.tensor([[[[2.]], [[7.]]]])
        expected = torch.tensor([[2., 7., 2., 2., 2., 2., 7., 7., 7., 7.]])
        torch.testing.assert_close(SpatialPyramidPooling()(features), expected)


class BatchingTests(unittest.TestCase):
    def test_dataloader_preserves_native_pixels_order_and_metadata(self):
        samples = [_sample(index, *size) for index, size in enumerate(((9, 11), (9, 11), (17, 9), (9, 11)))]
        loader = DataLoader(samples, batch_size=EFFECTIVE_BATCH_SIZE, collate_fn=collate_native)
        (batches,) = loader
        self.assertEqual([tuple(batch.images.shape) for batch in batches],
                         [(2, 1, 9, 11), (1, 1, 17, 9), (1, 1, 9, 11)])
        flattened = [(image, label, meta) for batch in batches
                     for image, label, meta in zip(batch.images, batch.labels, batch.metadata, strict=True)]
        for (image, label, metadata), sample in zip(flattened, samples, strict=True):
            torch.testing.assert_close(image, torch.from_numpy(sample.image), rtol=0, atol=0)
            self.assertEqual(label.item(), sample.label)
            self.assertEqual(label.dtype, torch.long)
            self.assertIs(metadata, sample.metadata)

    @torch.inference_mode()
    def test_homogeneous_and_individual_logits_agree(self):
        samples = [_sample(index, 17, 21) for index in range(3)]
        (batch,) = collate_native(samples)
        for model_id in ("A1", "B2"):
            with self.subTest(model=model_id):
                model = build_model(model_id).eval()
                separate = torch.cat([model(image) for image in batch.images])
                torch.testing.assert_close(model(batch.images), separate, rtol=2e-4, atol=2e-5)

    def _check_accumulation(self, samples, batches, *, homogeneous):
        model = build_model("B2")
        reference = copy.deepcopy(model)
        if homogeneous:
            (full_batch,) = collate_native(samples)
            reference_logits = reference(full_batch.images)
            labels = full_batch.labels
        else:
            reference_logits = torch.cat([reference(torch.from_numpy(sample.image)) for sample in samples])
            labels = torch.tensor([sample.label for sample in samples])
        reference_loss = F.cross_entropy(reference_logits, labels)
        reference_loss.backward()
        loss = backward_accumulation_window(model, batches)
        self.assertFalse(loss.requires_grad)
        torch.testing.assert_close(loss, reference_loss.detach(), rtol=2e-4, atol=2e-5)
        for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-4, atol=2e-5)

    def test_unequal_micro_batches_match_homogeneous_reference(self):
        samples = [_sample(index, 17, 21) for index in range(EFFECTIVE_BATCH_SIZE)]
        batches = collate_native(samples[:5]) + collate_native(samples[5:])
        self._check_accumulation(samples, batches, homogeneous=True)

    def test_short_heterogeneous_final_window_uses_actual_slice_count(self):
        samples = [_sample(index, *size) for index, size in enumerate(((13, 13), (13, 13), (23, 11)))]
        batches = collate_native(samples)
        self.assertEqual([len(batch.labels) for batch in batches], [2, 1])
        self._check_accumulation(samples, batches, homogeneous=False)

    def test_empty_collation_and_window_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty batch"):
            collate_native([])
        with self.assertRaisesRegex(ValueError, "accumulation window"):
            backward_accumulation_window(build_model("A1"), ())


class FeasibilityTests(unittest.TestCase):
    def test_assessment_requires_development_verification_before_creating_views(self):
        pipeline = Mock(integrity=SimpleNamespace(scope="full"))
        with self.assertRaisesRegex(ValueError, "requires a development-verified pipeline"):
            assess_development_roi_feasibility(pipeline)
        pipeline.dataset.assert_not_called()

    def test_assessment_rejects_held_out_records_before_loading(self):
        held_out = SliceRecord("slice-test", "patient-test", "glioma", (256, 256), "test", None)
        development, training = Mock(), Mock()
        development.records = (held_out,)
        pipeline = Mock(folds=("fold_1", "fold_2"), config=SimpleNamespace(margins=(20, 30, 40)))
        pipeline.integrity = SimpleNamespace(scope="development")
        pipeline.dataset.side_effect = [development, training]
        with self.assertRaisesRegex(ValueError, "exclusively development"):
            assess_development_roi_feasibility(pipeline)
        self.assertEqual(development.mock_calls, [])
        self.assertEqual(training.mock_calls, [])

    def test_reports_small_and_empty_crops_and_both_pooling_paths(self):
        small, normal = _sample(2, 8, 11), _sample(1, 11, 13)
        records = (
            SliceRecord("slice-2", "patient-2", CLASS_NAMES[3], (11, 13), "development", "fold_2"),
            SliceRecord("slice-1", "patient-1", CLASS_NAMES[2], (11, 13), "development", "fold_1"),
        )

        class View:
            def __init__(self, records, samples):
                self.records = records
                self.samples = samples

            def __len__(self):
                return len(self.records)

            def __getitem__(self, index):
                sample = self.samples[index]
                if sample is None:
                    raise EmptyTumorMaskError("Synthetic empty mask")
                return sample

        pipeline = Mock(folds=("fold_1", "fold_2"), config=SimpleNamespace(
            margins=(20, 30, 40), global_seed=42, sha256="synthetic",
        ))
        pipeline.integrity = SimpleNamespace(scope="development")
        pipeline.dataset.side_effect = [View(records, (small, normal)), View(records[:1], (None,))] * 3
        report = assess_development_roi_feasibility(pipeline)
        self.assertEqual(report["verification_scope"], "development")
        self.assertEqual(tuple(report["margins_percent_per_side"]), (20, 30, 40))
        for result in report["margins_percent_per_side"].values():
            unaugmented = result["unaugmented"]
            self.assertEqual((unaugmented["assessed_slices"], unaugmented["assessed_patients"]), (2, 2))
            self.assertEqual(unaugmented["below_minimum_by_class"][CLASS_NAMES[3]], 1)
            self.assertEqual(unaugmented["below_minimum_slices"][0]["native_shape"], (8, 11))
            self.assertFalse(unaugmented["practical_minimum_met_for_all_assessed_slices"])
            for pooling in ("aap", "spp"):
                self.assertIn({"native_shape": (8, 11), "feature_map_shape": (1, 2), "passed": True},
                              unaugmented["representative_forward_checks"][pooling])
            augmented = result["sampled_augmentation"]
            self.assertEqual(augmented["assessed_slices"], 1)
            self.assertEqual(augmented["empty_crop_count_by_class"][CLASS_NAMES[3]], 1)
            self.assertFalse(augmented["practical_minimum_met_for_all_assessed_slices"])


if __name__ == "__main__":
    unittest.main()
