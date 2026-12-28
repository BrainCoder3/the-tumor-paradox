"""Validate negative cases with synthetic inputs; no outside data are required."""

import csv
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extensions"))

from data import prepare_images
from peer_protocol_results import verify_predictions
from peer_protocol_train import load_manifest
from train import read_splits, scores_by_patient


class InputIntegrity(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "manifest.csv"

    def write(self, rows):
        with self.path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_compact_split_rejects_same_patient_or_slice(self):
        rows = [
            dict(index=i, slice_id=i + 1, patient_id=str(i), label=i % 3, split=group)
            for i, group in enumerate(["train"] * 3 + ["val"] * 3 + ["test"] * 3)
        ]
        self.write(rows)
        self.assertEqual(len(read_splits(self.path)["test"]), 3)
        for change in (
            {"patient_id": "2"},
            {"slice_id": "01"},
            {"split": "unknown"},
            {"label": 7},
            {"patient_id": " "},
            {"index": 0},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.write([*rows[:-1], {**rows[-1], **change}])
                read_splits(self.path)

    def test_native_assignment(self):
        plan = (
            (ROOT / "extensions/protocol_folds.txt").read_text(encoding="ascii").strip()
        )
        rows = []
        for i in range(3064):
            pid = i % 233
            code = plan[pid]
            rows.append(
                {
                    "patient_id": str(pid),
                    "label": pid % 3,
                    "slice_id": i + 1,
                    "split": "test" if code == "0" else "development",
                    "fold": "" if code == "0" else f"fold_{code}",
                }
            )
        self.write(rows)
        self.assertEqual(len(load_manifest(self.path)), 3064)
        test = next(i for i, row in enumerate(rows) if row["split"] == "test")
        dev = next(i for i, row in enumerate(rows) if row["split"] == "development")
        for i, change in (
            (test, {"fold": "fold_1"}),
            (dev, {"fold": "fold_8"}),
            (dev, {"split": "test", "fold": ""}),
            (test, {"label": "9"}),
            (1, {"slice_id": "1"}),
            (dev, {"patient_id": " "}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                altered = rows.copy()
                altered[i] = {**rows[i], **change}
                self.write(altered)
                load_manifest(self.path)

    def test_invalid_softmax_even_when_argmax_is_unchanged(self):
        truth = {str(i): i for i in range(3)}
        rows = [
            {"patient_id": pid, "label": i, "probability": p.tolist()}
            for (pid, i), p in zip(truth.items(), np.eye(3), strict=True)
        ]
        metrics = scores_by_patient([0, 1, 2], [0, 1, 2])
        verify_predictions(rows, truth, metrics)
        for vector in ([1.1, -0.1, 0], [1, 0.02, 0], [float("nan"), 0, 0], [1, 0]):
            with (
                self.subTest(vector=vector),
                self.assertRaises((ValueError, AssertionError)),
            ):
                verify_predictions(
                    [{**rows[0], "probability": vector}, *rows[1:]], truth, metrics
                )

    def test_prepare_images_rejects_empty_and_retains_small_annotations(self):
        image = np.arange(256 * 256, dtype=np.float32).reshape(256, 256)
        mask = np.zeros_like(image, dtype=bool)
        mask[127, 127] = True
        whole, crop, small = prepare_images(image, mask)
        self.assertEqual(whole.shape, crop.shape)
        self.assertEqual(int(small.sum()), 1)
        with self.assertRaises(ValueError):
            prepare_images(np.zeros_like(image), mask)


if __name__ == "__main__":
    unittest.main()
