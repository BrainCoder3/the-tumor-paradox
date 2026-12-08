"""Synthetic evaluation tests. Run with python -m unittest -v test_evaluation."""

import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.data.splits import Partitions, SliceRecord
from src.evaluation.aggregation import SlicePrediction, aggregate_patients
from src.evaluation.attribution import SliceAttribution, attribution_metrics, summarize_attribution
from src.evaluation.config import MODELS, load_evaluation_config
from src.evaluation.cross_validation import evaluate_oof
from src.evaluation.metrics import CLASS_ORDER, classification_metrics, mean_cross_entropy
from src.evaluation.statistics import compare_models


CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "evaluation.json"


def manifest_slice(sample_id, patient_id, label, fold="fold_1", *, split="development"):
    return SliceRecord(sample_id, patient_id, CLASS_ORDER[label], (2, 3), split, fold)


def prediction(row, probabilities, model="A1"):
    return SlicePrediction(row.sample_id, row.patient_id, CLASS_ORDER.index(row.tumor_class),
                           int(np.argmax(probabilities)), probabilities, model, row.split, row.fold)


class ConfigurationTests(unittest.TestCase):
    def test_approved_settings_and_exact_byte_fingerprint(self):
        config = load_evaluation_config(CONFIG_PATH)
        bootstrap = config.bootstrap
        self.assertEqual((bootstrap.resamples, bootstrap.confidence_level, bootstrap.seed), (5000, 0.95, 42))
        self.assertEqual(config.sha256, hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest())
        self.assertEqual([item.name for item in config.comparisons],
                         ["B1 - A1", "B2 - A2", "A2 - A1", "B2 - B1", "(B2 - A2) - (B1 - A1)"])

    def test_rejects_bad_schema_and_bootstrap_settings(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "evaluation.json"
            for key, value in (("resamples", True), ("confidence_level", 1), ("seed", -1)):
                with self.subTest(key=key):
                    document = json.loads(CONFIG_PATH.read_bytes())
                    document["bootstrap"][key] = value
                    path.write_text(json.dumps(document), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, key):
                        load_evaluation_config(path)
            path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_evaluation_config(path)


class MetricsTests(unittest.TestCase):
    def test_imbalanced_metrics_and_row_percentages(self):
        result = classification_metrics([0, 0, 0, 0, 1, 2], [0, 0, 1, 0, 1, 1])
        self.assertEqual(tuple(row.class_name for row in result.per_class), CLASS_ORDER)
        self.assertEqual(tuple(row.support for row in result.per_class), (4, 1, 1))
        np.testing.assert_array_equal(result.confusion_counts, [[3, 1, 0], [0, 1, 0], [0, 1, 0]])
        np.testing.assert_allclose(result.confusion_row_percentages, [[75, 25, 0], [0, 100, 0], [0, 100, 0]])
        np.testing.assert_allclose([row.precision for row in result.per_class], [1, 1 / 3, 0])
        np.testing.assert_allclose([row.recall for row in result.per_class], [3 / 4, 1, 0])
        np.testing.assert_allclose([row.f1 for row in result.per_class], [6 / 7, 1 / 2, 0])
        self.assertAlmostEqual(result.macro_f1, (6 / 7 + 1 / 2) / 3)
        self.assertAlmostEqual(result.accuracy, 4 / 6)

    def test_absent_true_and_predicted_classes_are_retained(self):
        result = classification_metrics([1], [1])
        self.assertAlmostEqual(result.macro_f1, 1 / 3)
        np.testing.assert_array_equal(result.confusion_row_percentages, [[0, 0, 0], [0, 100, 0], [0, 0, 0]])
        self.assertEqual(result.per_class[0].precision, 0)
        self.assertEqual(result.per_class[0].recall, 0)

    def test_invalid_labels_and_shapes(self):
        for truth, predicted in (([], []), ([0.0], [0]), ([True, 0], [1, 0]), ([3], [2]), ([1], [1, 1])):
            with self.subTest(truth=truth, predicted=predicted), self.assertRaises(ValueError):
                classification_metrics(truth, predicted)

    def test_cross_entropy_from_logits(self):
        loss = mean_cross_entropy([1, 0], [[1000, 1000, 1000], [1000, 0, -1000]])
        self.assertAlmostEqual(loss, np.log(3) / 2)
        for logits in ([[0, 1]], [[0, np.inf, 0]]):
            with self.subTest(logits=logits), self.assertRaises(ValueError):
                mean_cross_entropy([0], logits)


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_evaluation_config(CONFIG_PATH)
        self.manifest = (
            manifest_slice("a1", "p1", 0), manifest_slice("a2", "p1", 0),
            manifest_slice("a3", "p1", 0), manifest_slice("b1", "p2", 1),
        )
        self.rows = [prediction(row, probabilities) for row, probabilities in zip(
            self.manifest, ((0.49, 0.51, 0), (0.49, 0.51, 0), (1, 0, 0), (0.5, 0.5, 0)), strict=True,
        )]

    def aggregate(self, rows):
        return aggregate_patients(rows, self.manifest, model="A1", config=self.config)

    def test_probability_mean_unequal_slice_counts_and_ties(self):
        first, second = self.aggregate(reversed(self.rows))
        self.assertEqual((first.patient_id, first.predicted_class, first.sample_ids), ("p1", 0, ("a1", "a2", "a3")))
        np.testing.assert_allclose(first.probabilities, [1.98 / 3, 1.02 / 3, 0])
        self.assertEqual((second.patient_id, second.true_class, second.predicted_class), ("p2", 1, 0))
        self.assertEqual(second.sample_ids, ("b1",))

    def test_invalid_probabilities_and_disagreeing_argmax(self):
        for values in ((1, 0), (1, 0, np.nan), (-0.1, 1.1, 0), (0.2, 0.2, 0.2), ("0", "1", "0")):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.aggregate([replace(self.rows[0], probabilities=values), *self.rows[1:]])

        mismatch = replace(self.rows[0], probabilities=(0, 1, 0), predicted_class=0)
        with self.assertRaisesRegex(ValueError, "disagrees with the probability argmax"):
            self.aggregate([mismatch, *self.rows[1:]])

    def test_rejects_inconsistent_patient_labels(self):
        with self.assertRaisesRegex(ValueError, "class"):
            self.aggregate([replace(self.rows[0], true_class=1), *self.rows[1:]])
        inconsistent = (replace(self.manifest[0], tumor_class=CLASS_ORDER[1]), *self.manifest[1:])
        with self.assertRaisesRegex(ValueError, "Inconsistent manifest"):
            aggregate_patients(self.rows, inconsistent, model="A1", config=self.config)

    def test_rejects_missing_duplicated_or_unexpected_slice_ids(self):
        cases = (
            (self.rows[1:], "1 missing"),
            ([*self.rows, self.rows[0]], "Duplicate slice prediction"),
            ([*self.rows, replace(self.rows[0], sample_id="unknown")], "1 unexpected"),
        )
        for rows, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.aggregate(rows)


class CrossValidationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_evaluation_config(CONFIG_PATH)
        folds = tuple(f"fold_{index}" for index in range(1, 6))
        development = tuple(
            manifest_slice(f"{fold}-{label}", f"{fold}-p{label}", label, fold)
            for fold in folds for label in range(len(CLASS_ORDER))
        )
        self.extra = replace(development[0], sample_id="extra")
        self.test = manifest_slice("held-out", "held-out-patient", 0, None, split="test")
        self.partitions = Partitions((*development, self.extra), (self.test,), folds)
        hot = np.eye(len(CLASS_ORDER))
        self.rows = [
            prediction(row, hot[(index % 3 + int(row.fold == "fold_2")) % 3])
            for index, row in enumerate(development)
        ]
        self.rows.append(prediction(self.extra, hot[1]))

    def evaluate(self, rows):
        return evaluate_oof(rows, self.partitions, model="A1", config=self.config)

    def test_fold_summary_and_pooled_metrics_from_predictions(self):
        result = self.evaluate(reversed(self.rows))
        self.assertEqual(tuple(result.folds), self.partitions.folds)
        self.assertEqual((len(result.slice_predictions), len(result.patient_predictions)), (16, 15))
        self.assertAlmostEqual(result.pooled.slice.accuracy, 12 / 16)
        self.assertAlmostEqual(result.pooled.patient.accuracy, 12 / 15)
        self.assertAlmostEqual(result.folds["fold_1"].slice.accuracy, 3 / 4)
        self.assertAlmostEqual(result.folds["fold_1"].patient.accuracy, 1)
        scores = [fold.slice.macro_f1 for fold in result.folds.values()]
        summary = result.fold_summary["slice.macro_f1"]
        self.assertAlmostEqual(summary.mean, np.mean(scores))
        self.assertAlmostEqual(summary.sample_std, np.std(scores, ddof=1))
        self.assertNotAlmostEqual(result.pooled.slice.macro_f1, summary.mean)

    def test_rejects_incomplete_duplicated_wrong_fold_and_held_out_predictions(self):
        cases = (
            (self.rows[1:], "1 missing"),
            ([*self.rows, self.rows[0]], "Duplicate"),
            ([replace(self.rows[0], fold="fold_2"), *self.rows[1:]], "partition"),
            ([*self.rows, prediction(self.test, (1, 0, 0))], "1 unexpected"),
            ([replace(self.rows[0], model="B1"), *self.rows[1:]], "model"),
        )
        for rows, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.evaluate(rows)

    def test_rejects_manifest_patient_in_multiple_folds(self):
        development = self.partitions.select("development")
        leaked = replace(development[0], sample_id="leaked", fold="fold_2")
        partitions = Partitions((*development, leaked), (self.test,), self.partitions.folds)
        with self.assertRaisesRegex(ValueError, "Inconsistent manifest"):
            evaluate_oof(self.rows, partitions, model="A1", config=self.config)


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.config = load_evaluation_config(CONFIG_PATH)
        self.manifest = tuple(manifest_slice(f"s{index}", f"p{index}", index // 2) for index in range(6))
        hot = np.eye(len(CLASS_ORDER))
        labels = {"A1": (1, 0, 1, 1, 2, 2), "A2": (1, 1, 2, 2, 0, 0)}
        self.rows = {}
        for model in MODELS:
            indices = labels.get(model, (0, 0, 1, 1, 2, 2))
            slices = [prediction(row, hot[index], model) for row, index in zip(self.manifest, indices, strict=True)]
            self.rows[model] = aggregate_patients(slices, self.manifest, model=model, config=self.config)

    def compare(self, rows):
        return compare_models(rows, self.manifest, config=self.config)

    def test_deterministic_intervals_and_contrast_signs(self):
        results = self.compare(self.rows)
        shuffled = {model: tuple(reversed(rows)) for model, rows in reversed(self.rows.items())}
        self.assertEqual(results, self.compare(shuffled))
        score = (2 / 3 + 4 / 5 + 1) / 3
        self.assertAlmostEqual(results.models["A1"].observed, score)
        self.assertAlmostEqual(results.models["A1"].lower, 5 / 9)
        self.assertAlmostEqual(results.models["A1"].upper, 1)
        self.assertAlmostEqual(results.comparisons["B1 - A1"].observed, 1 - score)
        self.assertAlmostEqual(results.comparisons["B2 - A2"].observed, 1)
        self.assertAlmostEqual(results.comparisons["A2 - A1"].observed, -score)
        self.assertAlmostEqual(results.comparisons["(B2 - A2) - (B1 - A1)"].observed, score)

    def test_identical_variable_models_share_every_draw(self):
        same = tuple(replace(row, model="B1") for row in self.rows["A1"])
        result = self.compare({**self.rows, "B1": same})
        self.assertLess(result.models["A1"].lower, result.models["A1"].upper)
        interval = result.comparisons["B1 - A1"]
        self.assertEqual((interval.observed, interval.lower, interval.upper), (0, 0, 0))

    def test_rejects_population_label_and_slice_membership_mismatches(self):
        first, *remaining = self.rows["A1"]
        cases = (
            (remaining, "1 missing"),
            ([first, first, *remaining], "Duplicate patient"),
            ([replace(first, patient_id="unknown"), *remaining], "1 unexpected"),
            ([replace(first, true_class=2), *remaining], "class"),
            ([replace(first, sample_ids=("unknown",)), *remaining], "slice coverage"),
        )
        for rows, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.compare({**self.rows, "A1": rows})


class AttributionTests(unittest.TestCase):
    def test_visible_domain_and_uniform_baseline(self):
        visible = [[1, 1, 0], [1, 1, 0]]
        tumor = [[0, 1, 1], [0, 0, 0]]
        result = attribution_metrics([[1, 3, np.nan], [2, 2, np.inf]], tumor, visible)
        self.assertIsNone(result.issue)
        self.assertAlmostEqual(result.tar, 3 / 8)
        self.assertAlmostEqual(result.tumor_area_fraction, 1 / 4)
        self.assertAlmostEqual(result.ae, 1.5)
        uniform = attribution_metrics(np.ones((2, 3)), tumor, visible)
        self.assertAlmostEqual(uniform.ae, 1)

    def test_invalid_attribution_has_explicit_reason(self):
        cases = (
            (None, [[1, 0]], [[1, 1]], "missing_heatmap"),
            ([[0, 0]], [[1, 0]], [[1, 1]], "zero_attribution"),
            ([[np.nan, 0]], [[1, 0]], [[1, 1]], "nonfinite_attribution"),
            ([[1, -1]], [[1, 0]], [[1, 1]], "negative_attribution"),
            ([[1, 0]], [[1]], [[1, 1]], "shape_mismatch"),
            ([[1, 0]], [[0, 0]], [[1, 1]], "empty_visible_tumor"),
            ([[1, 0]], [[1, 0]], [[0, 0]], "empty_visible_domain"),
            ([[1, 0]], [[1, 2]], [[1, 1]], "invalid_tumor_mask"),
        )
        for heatmap, tumor, visible, reason in cases:
            with self.subTest(reason=reason):
                result = attribution_metrics(heatmap, tumor, visible)
                self.assertEqual(result.issue, reason)
                self.assertIsNone(result.tar)
                self.assertIsNone(result.ae)

    def test_patient_first_summary_and_invalid_counts(self):
        manifest = tuple(manifest_slice(f"s{index}", patient, 0)
                         for index, patient in enumerate(("p1", "p1", "p2", "p3")))
        results = [attribution_metrics([[value, 1 - value]], [[1, 0]], [[1, 1]])
                   for value in (0, 0.5, 1)]
        results.append(attribution_metrics([[0, 0]], [[1, 0]], [[1, 1]]))
        rows = [SliceAttribution(row.sample_id, row.patient_id, "A1", index < 2, result)
                for index, (row, result) in enumerate(zip(manifest, results, strict=True))]
        summary = summarize_attribution(rows, manifest, model="A1")
        overall = summary["all"]
        self.assertEqual(overall.model, "A1")
        self.assertEqual((overall.valid_slices, overall.invalid_slices), (3, 1))
        self.assertEqual((overall.valid_patients, overall.invalid_patients), (2, 1))
        self.assertEqual(overall.invalid_reasons, {"zero_attribution": 1})
        self.assertAlmostEqual(overall.mean_tar, (0.25 + 1) / 2)
        self.assertAlmostEqual(overall.mean_ae, 1.25)
        self.assertAlmostEqual(summary["correct"].mean_tar, 0.25)
        self.assertAlmostEqual(summary["incorrect"].mean_tar, 1)
        with self.assertRaisesRegex(ValueError, "1 missing"):
            summarize_attribution(rows[:-1], manifest, model="A1")
        with self.assertRaisesRegex(ValueError, "model"):
            summarize_attribution([replace(rows[0], model="B1"), *rows[1:]], manifest, model="A1")
