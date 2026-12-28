"""Regression tests for patient separation, probability checks and the public model bundle."""

import math
import unittest

from check_submission import check_cohort, check_public, patient_labels, score


def prediction(patient, scores, predicted=0):
    return {
        "patient_id": patient,
        "label": 0,
        "prediction_cnn": predicted,
        **{f"p_cnn_{i}": value for i, value in enumerate(scores)},
    }


class ComparisonChecks(unittest.TestCase):
    def test_release_comparison(self):
        models, _ = check_public()
        self.assertEqual(
            [models[key]["correct"] for key in ("baseline", "crop", "finetuned")],
            [31, 32, 34],
        )

    def test_macro_f1_uses_all_classes(self):
        correct, macro, support = score([[12, 0, 1], [0, 13, 0], [0, 0, 9]])
        self.assertEqual((correct, support), (34, [13, 13, 9]))
        self.assertAlmostEqual(macro, (24 / 25 + 1 + 18 / 19) / 3)
        self.assertNotAlmostEqual(macro, 34 / 35)

    def test_missing_class_and_negative_counts_fail(self):
        for value in (0, -1, 0.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                score([[2, 0, 0], [0, value, 0], [0, 0, 2]])

    def test_bad_probability_tables_fail(self):
        row = prediction("a", [0.6, 0.3, 0.1])
        self.assertEqual(patient_labels([row], {"a": 0}, "cnn"), {"a": 0})
        for invalid in (
            [],
            [row, row],
            [dict(row, label=1)],
            [dict(row, patient_id="other")],
            [dict(row, prediction_cnn=1)],
            [dict(row, p_cnn_0=math.nan)],
            [dict(row, p_cnn_2=-0.1)],
            [dict(row, p_cnn_1=0.8)],
        ):
            with self.subTest(example=invalid), self.assertRaises(ValueError):
                patient_labels(invalid, {"a": 0}, "cnn")

    def test_slice_leakage_and_duplicate_indices_fail(self):
        rows = []
        for split, size, count in (
            ("train", 163, 2150),
            ("val", 35, 494),
            ("test", 35, 420),
        ):
            for i in range(count):
                rows.append(
                    {
                        "patient_id": f"{split}-{i % size}",
                        "label": str(i % size % 3),
                        "split": split,
                        "index": len(rows),
                        "slice_id": len(rows) + 1,
                    }
                )
        self.assertEqual(len(check_cohort(rows)), 35)
        for change in (
            {"patient_id": "train-0"},
            {"index": 0},
            {"slice_id": 1},
            {"split": "unassigned"},
            {"label": "3"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_cohort([*rows[:-1], dict(rows[-1], **change)])


if __name__ == "__main__":
    unittest.main()
