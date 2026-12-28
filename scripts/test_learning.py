"""Small synthetic regression tests for optimization and attribution, with no downloads."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extensions"))

from explain import grad_cam
from regularization import augment_intensity, make_model
from train import CNN
from transfer_learning import model_parts


class TrainingChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_dropout_is_disabled_during_evaluation(self):
        brain = torch.rand(8, 1, 128, 128)
        cnn = make_model(42, 0.2, torch.device("cpu"))
        self.assertFalse(torch.equal(cnn(brain), cnn(brain)))
        cnn.eval()
        with torch.inference_mode():
            torch.testing.assert_close(cnn(brain), cnn(brain), rtol=0, atol=0)

    def test_augmentation_is_repeatable_and_preserves_background(self):
        batch = torch.zeros(24, 1, 32, 32)
        batch[:, :, 9:21, 11:20] = torch.rand(24, 1, 12, 9)
        a = augment_intensity(batch, torch.Generator().manual_seed(42))
        b = augment_intensity(batch, torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, batch))
        self.assertEqual(torch.count_nonzero(a[batch == 0]).item(), 0)
        self.assertTrue(((a >= 0) & (a <= 1)).all())

    def test_unfreezing_updates_only_the_selected_layers(self):
        encoder, tail = model_parts(42, None, torch.device("cpu"))
        self.assertTrue(
            all(not parameter.requires_grad for parameter in encoder.parameters())
        )
        self.assertFalse(encoder.training)
        frozen = {name: v.clone() for name, v in encoder.state_dict().items()}
        inputs = torch.rand(4, 3, 128, 128)
        labels = torch.tensor([0, 1, 2, 0])
        with torch.no_grad():
            features = encoder(inputs)
            pooled = tail[:2].eval()(features)
        head = tail[-1]
        before = head.weight.detach().clone()
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.003)
        torch.nn.functional.cross_entropy(head(pooled.flatten(1)), labels).backward()
        self.assertTrue(all(p.grad is None for p in tail[0].parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(head.weight, before))
        tail.train()
        optimizer = torch.optim.AdamW(
            [
                {"params": tail[0].parameters(), "lr": 0.0005},
                {"params": head.parameters(), "lr": 0.001},
            ]
        )
        start = next(tail[0].parameters()).detach().clone()
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(tail(features), labels).backward()
        optimizer.step()
        self.assertFalse(torch.equal(start, next(tail[0].parameters())))
        for key, value in encoder.state_dict().items():
            self.assertTrue(torch.equal(frozen[key], value))

    def test_grad_cam_releases_hooks_and_preserves_scores(self):
        network = CNN().eval()
        inputs = torch.rand(2, 1, 128, 128)
        with torch.no_grad():
            reference = network(inputs).softmax(1)
        for _ in range(2):
            probabilities, maps, grid = grad_cam(network, inputs)
            torch.testing.assert_close(probabilities, reference)
            self.assertEqual(maps.shape, (2, 128, 128))
            self.assertEqual(list(grid), [16, 16])
            self.assertTrue(np.isfinite(maps).all() and (maps >= 0).all())
            self.assertFalse(network.features._forward_hooks)


if __name__ == "__main__":
    unittest.main()
