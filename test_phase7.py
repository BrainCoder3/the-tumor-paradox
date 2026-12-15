"""Dataset-free checks for frozen attribution and paired perturbations."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scripts.evaluate_phase7 import (
    CHECKPOINT_SHA256, FROZEN_WEIGHTS, PROPOSED_OCCLUSION, RECOVERED_SHA256,
    _gate, _implementation_digest, load_phase7_models,
)
from src.evaluation.config import BootstrapConfig
from src.evaluation.phase7 import CONDITIONS, grad_cam, matched_control, paired_condition_intervals, zero_occlusion
from src.models import build_model


class Phase7Tests(unittest.TestCase):
    def test_grad_cam_matches_native_shape_and_keeps_frozen_parameters(self):
        for name in ("A1", "A2", "B1", "B2"):
            with self.subTest(model=name):
                model = build_model(name).eval().requires_grad_(False)
                image = torch.ones(1, 1, 23, 31)
                with torch.no_grad():
                    expected = model(image).softmax(dim=1)[0].numpy()
                    actual, maps = grad_cam(model, image, (int(expected.argmax()) + 1) % 3,
                                            explain_prediction=True)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(len(maps), 2)
                for heatmap in maps.values():
                    self.assertEqual(heatmap.shape, (23, 31))
                    self.assertTrue(np.isfinite(heatmap).all())
                    self.assertTrue((heatmap >= 0).all())
                self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
                self.assertFalse(model.grad_cam_target._forward_hooks)

    def test_foreground_control_preserves_shape_and_leaves_other_pixels_intact(self):
        tumor = np.zeros((15, 17), dtype=bool)
        tumor[4, 4:6] = True
        tumor[5, 4] = True
        foreground = np.ones_like(tumor)
        foreground[:, :3] = False
        control = matched_control(tumor, foreground)
        self.assertIsNotNone(control)
        np.testing.assert_array_equal(matched_control(tumor, foreground), control)
        coords = np.argwhere(tumor)
        translated = np.argwhere(control)
        np.testing.assert_array_equal(coords - coords[0], translated - translated[0])
        self.assertFalse((control & (tumor | ~foreground)).any())
        self.assertIsNone(matched_control(tumor, tumor.copy()))
        image = np.ones((1, *tumor.shape), dtype=np.float32)
        original, hidden, matched = zero_occlusion(image, tumor, control)
        np.testing.assert_array_equal(original, image)
        np.testing.assert_array_equal(hidden[0] == 0, tumor)
        np.testing.assert_array_equal(matched[0] == 0, control)

    def test_bootstrap_uses_paired_population_and_contrast_direction(self):
        source = {str(i): (i, i, 0.9) for i in range(3)}
        tumor = {str(i): (i, (i + 1) % 3, 0.3) for i in range(3)}
        conditions = dict(zip(CONDITIONS, (source, tumor, source)))
        config = BootstrapConfig(30, .95, 42)
        intervals = paired_condition_intervals(conditions, config)
        self.assertEqual(intervals["tumor_occluded - original"]["accuracy"]["observed"], -1.0)
        self.assertEqual(intervals["matched_control - original"]["macro_f1"]["upper"], 0.0)
        del conditions["tumor_occluded"]["0"]
        with self.assertRaisesRegex(ValueError, "cohorts"):
            paired_condition_intervals(conditions, config)

    def test_unrecognized_package_rejected_before_loading_weights(self):
        with TemporaryDirectory() as stage:
            archive = Path(stage) / "recovered-final-checkpoints.zip"
            archive.write_bytes(b"incorrect package")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_phase7_models(Path(stage), archive)

    def test_test_gate_requires_reviewed_development_output_and_approval(self):
        with self.assertRaises(PermissionError):
            _gate("occlusion", "development", "", None, None, archive_sha=RECOVERED_SHA256)
        with self.assertRaises(PermissionError):
            _gate("occlusion", "test", "approved", None, None, archive_sha=RECOVERED_SHA256)
        with TemporaryDirectory() as stage:
            report = Path(stage) / "development.json"
            evidence = {
                "analysis": "occlusion", "subset": "development", "protocol": PROPOSED_OCCLUSION,
                "archive_sha256": RECOVERED_SHA256, "implementation_sha256": _implementation_digest(),
                "checkpoint_weights": FROZEN_WEIGHTS, "approval": "development review",
                "expected_slices": 2445, "expected_patients": 186,
                "results": {"eligible_masks": [{}] * 2445, "excluded": [], "models": {
                    name: {"conditions": {c: {"slice_predictions": [{}] * 2445} for c in CONDITIONS}}
                    for name in ("A1", "A2")
                }},
            }
            report.write_text(json.dumps(evidence))
            digest = sha256(report.read_bytes()).hexdigest()
            _gate("occlusion", "test", "approved", report, digest, archive_sha=RECOVERED_SHA256)
            with self.assertRaisesRegex(ValueError, "digest"):
                _gate("occlusion", "test", "approved", report, "0" * 64, archive_sha=RECOVERED_SHA256)
            with self.assertRaisesRegex(ValueError, "same-protocol"):
                _gate("occlusion", "test", "approved", report, digest, archive_sha=CHECKPOINT_SHA256)
            with self.assertRaisesRegex(PermissionError, "separate"):
                _gate("occlusion", "test", "development review", report, digest, archive_sha=RECOVERED_SHA256)
            del evidence["results"]["models"]["A2"]
            report.write_text(json.dumps(evidence))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                _gate("occlusion", "test", "approved", report, sha256(report.read_bytes()).hexdigest(),
                      archive_sha=RECOVERED_SHA256)


if __name__ == "__main__":
    unittest.main()
