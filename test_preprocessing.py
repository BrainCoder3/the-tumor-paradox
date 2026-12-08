"""Synthetic preprocessing tests. Run with python -m unittest -v test_preprocessing."""

import csv
import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h5py
import numpy as np

from dataset_integrity import BASELINE, IntegrityError, create_baseline, verify_baseline
from src.data.augmentation import AugmentationParameters, apply_augmentation, sample_parameters, sample_seed
from src.data.config import ConfigurationError, load_config
from src.data.loader import CLASS_NAMES, SliceLoadError, load_mat_slice
from src.data.normalization import NormalizationError, normalize_foreground
from src.data.pipeline import PreprocessingPipeline
from src.data.roi import Box, EmptyTumorMaskError, expand_tumor_box, extract_roi
from src.data.splits import read_verified_partitions


CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "preprocessing.json"
TOLERANCE = 1e-8


class ConfigurationTests(unittest.TestCase):
    def test_default_settings_and_fingerprint(self):
        config = load_config(CONFIG_PATH)
        self.assertEqual(config.sha256, hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest())
        self.assertEqual(config.global_seed, 42)
        self.assertEqual(config.margins, (20, 30, 40))
        self.assertEqual(config.augmentation.rotation_degrees, (-10, 10))
        self.assertEqual(config.augmentation.noise_std, (0.01, 0.05))

    def test_rejects_bad_schema_values(self):
        mutations = (
            (("schema_version",), True),
            (("normalization", "min_foreground_std"), 0),
            (("normalization", "output_dtype"), "float64"),
            (("roi", "margin_percent"), [20, 30, 30]),
            (("augmentation", "rotation", "probability"), 1.1),
            (("augmentation", "rotation", "degrees"), [10, -10]),
            (("augmentation", "rotation", "mask_interpolation"), "bilinear"),
            (("augmentation", "order"), []),
            (("caching", "enabled"), True),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "preprocessing.json"
            for fields, value in mutations:
                with self.subTest(fields=fields, value=value):
                    config = json.loads(CONFIG_PATH.read_bytes())
                    entry = config
                    for field in fields[:-1]:
                        entry = entry[field]
                    entry[fields[-1]] = value
                    path.write_text(json.dumps(config), encoding="utf-8")
                    with self.assertRaises(ConfigurationError):
                        load_config(path)
            path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
            with self.assertRaisesRegex(ConfigurationError, "Duplicate"):
                load_config(path)


class NormalizationTests(unittest.TestCase):
    def test_preserves_shape_zero_background_input_and_foreground_support(self):
        image = np.array([[0, 1, 2, 3], [0, 0, 0, 0]], dtype=np.int16)
        original = image.copy()
        result = normalize_foreground(image, min_foreground_std=TOLERANCE)
        self.assertEqual(result.image.dtype, np.float32)
        self.assertEqual(result.image.shape, image.shape)
        self.assertTrue(np.isfinite(result.image).all())
        self.assertEqual(result.foreground_mean, 2)
        self.assertAlmostEqual(result.foreground_std, np.sqrt(2 / 3))
        np.testing.assert_array_equal(result.foreground, original != 0)
        np.testing.assert_array_equal(result.image[~result.foreground], 0)
        self.assertEqual(result.image[0, 2], 0)
        self.assertTrue(result.foreground[0, 2])
        self.assertAlmostEqual(result.image[result.foreground].mean(), 0)
        self.assertAlmostEqual(result.image[result.foreground].std(), 1)
        np.testing.assert_array_equal(image, original)

    def test_float64_centered_statistics_for_large_offsets(self):
        raw = np.array([[0, 1e12, 1e12 + 1, 1e12 + 2]])
        result = normalize_foreground(raw, min_foreground_std=TOLERANCE)
        self.assertAlmostEqual(result.foreground_std, np.sqrt(2 / 3))
        self.assertLess(result.image[0, 1], 0)
        self.assertGreater(result.image[0, 3], 0)

    def test_invalid_images_raise_classified_errors(self):
        for values, expected in (
            ([0, 0], "empty_foreground"), ([0, 7, 7], "near_constant_foreground"),
            ([1, 1 + 1e-9], "near_constant_foreground"), ([0, 1, np.nan], "non_finite"),
            ([1, np.inf], "non_finite"), ([0, 1, -2], "negative"),
        ):
            with self.subTest(expected=expected), self.assertRaises(NormalizationError) as error:
                normalize_foreground(np.array([values]), min_foreground_std=TOLERANCE)
            self.assertEqual(error.exception.issue, expected)


class RoiTests(unittest.TestCase):
    def test_native_crop_clipping_nesting_and_tumor_coverage(self):
        image = np.arange(20 * 37, dtype=np.float32).reshape(20, 37)
        mask = np.zeros_like(image, dtype=bool)
        mask[:7, 11:21] = True
        mask[3, 12] = False
        previous = Box(0, 11, 7, 21)
        for margin, expected in (
            (20, Box(0, 9, 9, 23)), (30, Box(0, 8, 10, 24)), (40, Box(0, 7, 10, 25)),
        ):
            with self.subTest(margin=margin):
                cropped_image, cropped_mask, metadata = extract_roi(image, mask, margin)
                self.assertEqual(metadata.tight_box, Box(0, 11, 7, 21))
                self.assertEqual(metadata.expanded_box, expected)
                self.assertEqual(metadata.clipped_sides, ("top",))
                self.assertTrue(expected.contains(previous))
                self.assertEqual(cropped_image.shape, expected.shape)
                np.testing.assert_array_equal(cropped_image, image[expected.slices])
                np.testing.assert_array_equal(cropped_mask, mask[expected.slices])
                restored = np.zeros_like(mask)
                restored[expected.slices] = cropped_mask
                np.testing.assert_array_equal(restored, mask)
                previous = expected

    def test_integer_margins_and_all_clipping_sides(self):
        crop = expand_tumor_box(Box(30, 50, 85, 100), (160, 160), 30)
        self.assertEqual(crop.margin_pixels, (17, 15))
        self.assertEqual(crop.expanded_box, Box(13, 35, 102, 115))
        clipped = expand_tumor_box(Box(0, 0, 2, 3), (2, 3), 20)
        self.assertEqual(clipped.expanded_box, Box(0, 0, 2, 3))
        self.assertEqual(clipped.clipped_sides, ("top", "left", "bottom", "right"))

    def test_empty_and_misaligned_masks_are_errors(self):
        image = np.zeros((3, 4), dtype=np.float32)
        with self.assertRaises(EmptyTumorMaskError):
            extract_roi(image, np.zeros_like(image, dtype=bool), 20)
        with self.assertRaisesRegex(ValueError, "differs"):
            extract_roi(image, np.ones((4, 3), dtype=bool), 20)


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(CONFIG_PATH).augmentation

    def test_reproducibility_and_epoch_variation_with_guaranteed_noise(self):
        config = replace(self.config, noise_probability=1.0, rotation_probability=0, contrast_probability=0)
        options = dict(global_seed=42, run_id="fold_1", sample_id="Data/raw/a.mat")
        first = sample_parameters(config, epoch=0, **options)
        repeated = sample_parameters(config, epoch=0, **options)
        next_epoch = sample_parameters(config, epoch=1, **options)
        self.assertEqual(first, repeated)
        serialized = b'["tumor-paradox-augmentation-v1",42,"fold_1",0,"Data/raw/a.mat"]'
        self.assertEqual(first.sample_seed, int.from_bytes(hashlib.sha256(serialized).digest()[:16], "big"))
        self.assertNotEqual(first.sample_seed, next_epoch.sample_seed)
        self.assertNotEqual(first.sample_seed, sample_seed(42, "final", 0, options["sample_id"]))

        raw = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.float32)
        normalized = normalize_foreground(raw, min_foreground_std=TOLERANCE)
        image, support, _, _ = apply_augmentation(normalized, first)
        np.testing.assert_array_equal(image, apply_augmentation(normalized, repeated)[0])
        self.assertFalse(np.array_equal(image, apply_augmentation(normalized, next_epoch)[0]))
        np.testing.assert_array_equal(image[~support], 0)
        self.assertTrue(support[0, 2])
        self.assertNotEqual(image[0, 2], 0)

    def test_anatomical_eligibility_does_not_change_other_draws(self):
        config = replace(self.config, flip_probability=1)
        key = dict(global_seed=42, run_id="fold_2", epoch=0, sample_id="sample")
        disabled = sample_parameters(config, **key)
        enabled = sample_parameters(config, **key, flip_evidence="Synthetic known column orientation")
        self.assertFalse(disabled.horizontal_flip)
        self.assertTrue(enabled.horizontal_flip)
        self.assertEqual(disabled, replace(enabled, horizontal_flip=False, flip_evidence=None))
        normalized = normalize_foreground(np.arange(16).reshape(4, 4), min_foreground_std=TOLERANCE)
        with self.assertRaisesRegex(ValueError, "anatomical"):
            apply_augmentation(normalized, AugmentationParameters(horizontal_flip=True))

    def test_synchronized_flip_then_rotation_and_pixel_center_map(self):
        raw = np.arange(25, dtype=np.float32).reshape(5, 5)
        normalized = normalize_foreground(raw, min_foreground_std=TOLERANCE)
        mask = (raw == 7) | (raw == 13)
        parameters = AugmentationParameters(horizontal_flip=True, rotation_degrees=90,
                                            flip_evidence="Known synthetic orientation")
        image, support, transformed, geometry = apply_augmentation(normalized, parameters, mask=mask)
        np.testing.assert_array_equal(transformed, np.rot90(np.fliplr(mask)))
        np.testing.assert_array_equal(support, np.rot90(np.fliplr(normalized.foreground)))
        np.testing.assert_array_equal(image, np.rot90(np.fliplr(normalized.image)))
        original = geometry.to_original(np.argwhere(transformed)).astype(int)
        self.assertTrue(mask[original[:, 0], original[:, 1]].all())

    def test_small_angle_keeps_binary_mask_support_and_zero_background(self):
        raw = np.zeros((17, 23), dtype=np.float32)
        raw[4:14, 6:18] = np.arange(1, 121).reshape(10, 12)
        normalized = normalize_foreground(raw, min_foreground_std=TOLERANCE)
        parameters = AugmentationParameters(rotation_degrees=10, contrast_factor=1.1, noise_std=0.03, noise_seed=42)
        image, foreground, mask, _ = apply_augmentation(normalized, parameters, mask=normalized.foreground)
        self.assertEqual(image.shape, raw.shape)
        self.assertEqual(mask.dtype, np.bool_)
        np.testing.assert_array_equal(mask, foreground)
        np.testing.assert_array_equal(image[~foreground], 0)
        np.testing.assert_array_equal(image, apply_augmentation(normalized, parameters)[0])


def write_mat(path, patient_id, label, image, mask=None):
    """Write a synthetic MATLAB-like HDF5 group in the validated storage order."""
    with h5py.File(path, "w") as stream:
        group = stream.create_group("cjdata")
        pid = group.create_dataset("PID", data=np.frombuffer(patient_id.encode("utf-16-le"), dtype="<u2")[:, None])
        pid.attrs["MATLAB_class"] = np.bytes_("char")
        group.create_dataset("label", data=[[float(label)]])
        group.create_dataset("image", data=image.T)
        if mask is not None:
            group.create_dataset("tumorMask", data=mask.T)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "Data"
        mri_root = self.data / "raw" / "synthetic"
        mri_root.mkdir(parents=True)
        self.entries = (
            ("001", 1, "development", "fold_1", (11, 17), True),
            ("001", 1, "development", "fold_1", (11, 17), True),
            ("002", 2, "development", "fold_2", (25, 30), True),
            ("003", 3, "development", "fold_2", (18, 19), False),
            ("004", 3, "test", "", (8, 9), False),
        )
        patients = {}
        slices = []
        self.raw_images = []
        for index, (pid, label, split, fold, shape, include_mask) in enumerate(self.entries, start=1):
            path = mri_root / f"{index}.mat"
            image = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)
            mask = None
            if include_mask:
                mask = np.zeros(shape, dtype=np.uint8)
                mask[3:shape[0] - 4, 5:shape[1] - 7] = 1
            write_mat(path, pid, label, image, mask)
            self.raw_images.append(image)
            name = CLASS_NAMES[label]
            patients.setdefault(pid, [pid, name, 0, split, fold])[2] += 1
            slices.append([path.relative_to(self.root).as_posix(), pid, name,
                           f"{shape[0]} × {shape[1]}", split, fold])
        for filename, header, rows in (
            ("patient_splits.csv", "patient_id,tumor_class,slice_count,split,fold", patients.values()),
            ("slice_splits.csv", "relative_path,patient_id,tumor_class,native_dimensions,split,fold", slices),
        ):
            with (self.data / filename).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header.split(","))
                writer.writerows(rows)

        config = {
            "schema_version": 1,
            "dataset": {"patients": 4, "slices": 5, "mri_root": "Data/raw/synthetic",
                        "metadata_sha256": hashlib.sha256(b"synthetic inventory").hexdigest()},
            "slice_path_base": "project root",
            "number_of_folds": 2,
            "stage_a_patient_counts": {"development": 3, "test": 1},
            "stage_b_patient_counts": {"fold_1": 1, "fold_2": 2},
            "manifest_sha256": {name: hashlib.sha256((self.data / name).read_bytes()).hexdigest()
                                for name in ("patient_splits.csv", "slice_splits.csv")},
        }
        candidate = hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()
        config["review"] = {"explicitly_accepted": True, "candidate_sha256": candidate}
        (self.data / "split_config.json").write_text(json.dumps(config), encoding="utf-8")
        self.integrity = create_baseline(self.root)

    def pipeline(self, config_path=CONFIG_PATH, **options):
        with patch("src.data.pipeline.EXPECTED_DATASET_SHA256", self.integrity.dataset_content_sha256):
            return PreprocessingPipeline(self.root, config_path=config_path, **options)

    def test_patient_isolation_fold_selection_and_development_coverage(self):
        pipeline = self.pipeline()
        development = pipeline.dataset("development")
        patients = {row.patient_id for row in development.records}
        held_out = pipeline.dataset("test")
        self.assertEqual(len(development), 4)
        self.assertEqual(patients, {"001", "002", "003"})
        self.assertEqual({row.patient_id for row in held_out.records}, {"004"})
        self.assertEqual(held_out[0].image.shape, (1, 8, 9))
        self.assertIsNone(held_out[0].metadata.augmentation.sample_seed)
        validation_ids = []
        for fold in pipeline.folds:
            train = pipeline.dataset("train", fold=fold, epoch=0)
            valid = pipeline.dataset("validation", fold=fold)
            train_patients = {row.patient_id for row in train.records}
            valid_patients = {row.patient_id for row in valid.records}
            self.assertFalse(train_patients & valid_patients)
            self.assertEqual(train_patients | valid_patients, patients)
            validation_ids.extend(row.sample_id for row in valid.records)
        self.assertCountEqual(validation_ids, [row.sample_id for row in development.records])
        final = pipeline.dataset("final_train", epoch=5)
        self.assertEqual(final.records, development.records)
        self.assertEqual(final[0].metadata.run_id, "final")
        with self.assertRaises(ValueError):
            pipeline.dataset("train", fold="fold_3", epoch=0)
        with self.assertRaises(ValueError):
            pipeline.dataset("test", fold="fold_1")

    def test_rejects_inconsistent_fold_even_after_inventory_check(self):
        path = self.data / "patient_splits.csv"
        contents = path.read_text(encoding="utf-8")
        path.write_text(contents.replace("development,fold_1", "development,fold_3"), encoding="utf-8")
        with self.assertRaisesRegex(IntegrityError, "Invalid cohort or fold"):
            read_verified_partitions(self.root, self.integrity)

    def test_verifies_once_and_fails_closed(self):
        with patch("src.data.pipeline.verify_baseline", wraps=verify_baseline) as verify:
            pipeline = self.pipeline()
            validation = pipeline.dataset("validation", fold="fold_1")
            validation[0]
            validation[1]
            verify.assert_called_once_with(self.root)
        with self.assertRaisesRegex(IntegrityError, "content SHA-256"):
            PreprocessingPipeline(self.root, config_path=CONFIG_PATH)
        with (self.data / "raw" / "synthetic" / "1.mat").open("ab") as stream:
            stream.write(b"altered")
        with self.assertRaisesRegex(IntegrityError, "MRI SHA-256 mismatch"):
            self.pipeline()

    def test_development_pipeline_preserves_fold_views_and_native_preprocessing(self):
        full = self.pipeline()
        expected_held_out = self.data / "raw" / "synthetic" / "5.mat"
        references = []
        for fold in full.folds:
            for subset in ("train", "validation"):
                for inputs in ({}, {"input_kind": "roi", "margin_percent": 30}):
                    options = dict(fold=fold, augment=False, **inputs)
                    view = full.dataset(subset, **options)
                    references.append((subset, options, view.records, view[0].image))

        original_open = Path.open
        original_hdf5 = h5py.File

        def guard_path(path, *args, **kwargs):
            self.assertNotEqual(path.resolve(), expected_held_out)
            return original_open(path, *args, **kwargs)

        def guard_decoder(stream, mode):
            self.assertNotIsInstance(stream, Path)
            self.assertNotEqual(stream.name, expected_held_out.name)
            return original_hdf5(stream, mode)

        with patch.object(Path, "open", guard_path), patch("h5py.File", side_effect=guard_decoder):
            development = self.pipeline(verification_scope="development")
            self.assertEqual(development.partition_summary(), full.partition_summary())
            for subset, options, records, expected_image in references:
                actual = development.dataset(subset, **options)
                self.assertEqual(actual.records, records)
                sample = actual[0]
                self.assertEqual(sample.metadata.sample_id, records[0].sample_id)
                self.assertEqual(sample.metadata.patient_id, records[0].patient_id)
                self.assertEqual(sample.metadata.original_shape, records[0].shape)
                self.assertEqual(actual.load_raw(0).image.shape, records[0].shape)
                np.testing.assert_array_equal(sample.image, expected_image)

    def test_development_pipeline_rejects_test_views_and_direct_or_forged_requests(self):
        held_out = self.pipeline().dataset("test").records[0]
        pipeline = self.pipeline(verification_scope="development")
        view = pipeline.dataset("development")
        with patch("h5py.File", side_effect=AssertionError("A rejected record reached HDF5")) as decode:
            with self.assertRaisesRegex(IntegrityError, "test views require full verification"):
                pipeline.dataset("test")
            for record in (held_out, replace(held_out, split="development", fold="fold_1"),
                           replace(view.records[0], patient_id=held_out.patient_id)):
                with self.subTest(record=record):
                    forged_view = replace(view, records=(record,))
                    with self.assertRaisesRegex(IntegrityError, "outside the verified development records"):
                        pipeline._load(record, include_mask=False)
                    with self.assertRaisesRegex(IntegrityError, "outside the verified development records"):
                        forged_view.load_raw(0)
                    with self.assertRaisesRegex(IntegrityError, "outside the verified development records"):
                        forged_view[0]
            decode.assert_not_called()

    def test_development_pipeline_rejects_path_redirection_after_verification(self):
        mri_root = self.data / "raw" / "synthetic"
        path, held_out, backup = (mri_root / name for name in ("1.mat", "5.mat", "backup"))
        for redirect, issue in (
            (path.symlink_to, "regular file"), (path.hardlink_to, "hard link"),
            (lambda source: source.rename(path), "changed since verification"),
        ):
            with self.subTest(issue=issue):
                pipeline = self.pipeline(verification_scope="development")
                view = pipeline.dataset("development")
                path.rename(backup)
                redirect(held_out)
                try:
                    with patch("h5py.File") as decode, self.assertRaisesRegex(IntegrityError, issue):
                        view.load_raw(0)
                    decode.assert_not_called()
                finally:
                    if held_out.exists():
                        path.unlink()
                    else:
                        path.rename(held_out)
                    backup.rename(path)

    def test_development_pipeline_uses_verified_manifest_snapshot(self):
        slice_manifest = self.data / "slice_splits.csv"

        def change_manifest_after_verification(*args, **kwargs):
            verification = verify_baseline(*args, **kwargs)
            slice_manifest.write_bytes(b"rows replaced after verification")
            return verification

        with patch("src.data.pipeline.verify_baseline", side_effect=change_manifest_after_verification):
            pipeline = self.pipeline(verification_scope="development")
        self.assertEqual(len(pipeline.dataset("development")), 4)
        self.assertEqual(pipeline.dataset("development").load_raw(0).patient_id, "001")

    def test_development_decoder_rejects_hdf5_external_links(self):
        path = self.data / "raw" / "synthetic" / "1.mat"
        with h5py.File(path, "r+") as handle:
            del handle["cjdata/image"]
            handle["cjdata/image"] = h5py.ExternalLink("5.mat", "/cjdata/image")
        (self.root / BASELINE).unlink()
        self.integrity = create_baseline(self.root)
        pipeline = self.pipeline(verification_scope="development")
        with self.assertRaisesRegex(SliceLoadError, "must point to an object in the same MRI file"):
            pipeline.dataset("development").load_raw(0)

    def test_development_pipeline_rejects_held_out_file_as_config(self):
        held_out = self.data / "raw" / "synthetic" / "5.mat"
        alias = self.root / "redirection.json"
        alias.hardlink_to(held_out)
        for path, issue in ((held_out, "requires a JSON config"), (alias, "hard link")):
            with self.subTest(path=path), self.assertRaisesRegex(IntegrityError, issue):
                self.pipeline(config_path=path, verification_scope="development")

    def test_matching_whole_roi_realizations_and_separate_metadata(self):
        config_path = self.root / "forced_augmentations.json"
        document = json.loads(CONFIG_PATH.read_bytes())
        for transform in ("rotation", "contrast", "gaussian_noise"):
            document["augmentation"][transform]["probability"] = 1.0
        document["augmentation"]["rotation"]["degrees"] = [10, 10]
        document["augmentation"]["contrast"]["factor"] = [1.1, 1.1]
        config_path.write_text(json.dumps(document), encoding="utf-8")
        pipeline = self.pipeline(config_path)
        view = pipeline.dataset("train", fold="fold_1", epoch=7)
        whole, second = view[0], view.with_epoch(8)[0]
        self.assertEqual(whole.image.shape, (1, 25, 30))
        self.assertTrue(whole.image.flags.c_contiguous)
        self.assertEqual(whole.label, 1)
        self.assertIs(whole.model_input[0], whole.image)
        self.assertEqual(whole.model_input[1], 1)
        self.assertIsNone(whole.metadata.tumor_mask)
        self.assertEqual(whole.metadata.augmentation.rotation_degrees, 10)
        self.assertEqual(whole.metadata.augmentation.contrast_factor, 1.1)
        self.assertGreater(whole.metadata.augmentation.noise_std, 0)
        self.assertNotEqual(whole.metadata.augmentation.sample_seed, second.metadata.augmentation.sample_seed)
        self.assertFalse(np.array_equal(whole.image, second.image))
        view[1]  # Another sample must not advance or otherwise affect the first sample's draw.
        np.testing.assert_array_equal(view[0].image, whole.image)
        previous_box = None
        for margin in pipeline.config.margins:
            roi = pipeline.dataset("train", fold="fold_1", epoch=7, input_kind="roi", margin_percent=margin)[0]
            box = roi.metadata.crop.expanded_box
            np.testing.assert_array_equal(roi.image[0], whole.image[0][box.slices])
            np.testing.assert_array_equal(roi.metadata.foreground, whole.metadata.foreground[box.slices])
            self.assertEqual(roi.metadata.augmentation, whole.metadata.augmentation)
            self.assertEqual(roi.metadata.geometry, whole.metadata.geometry)
            self.assertEqual(roi.metadata.tumor_mask.shape, box.shape)
            self.assertTrue(roi.metadata.tumor_mask.any())
            if previous_box is not None:
                self.assertTrue(box.contains(previous_box))
            previous_box = box

    def test_validation_mapping_and_annotation_free_whole_images(self):
        pipeline = self.pipeline()
        options = dict(fold="fold_1")
        validation = pipeline.dataset("validation", **options)
        raw = validation.load_raw(0, include_mask=True)
        self.assertEqual(raw.patient_id, "001")
        np.testing.assert_array_equal(raw.image, self.raw_images[0])
        np.testing.assert_array_equal(validation[0].image, validation[1].image)
        self.assertEqual(validation[0].metadata.augmentation, AugmentationParameters())
        roi = pipeline.dataset("validation", input_kind="roi", margin_percent=20, **options)[0]
        box = roi.metadata.crop.expanded_box
        np.testing.assert_array_equal(roi.metadata.to_original(np.array([[0, 0], [1, 2]])),
                                      [[box.top, box.left], [box.top + 1, box.left + 2]])
        np.testing.assert_array_equal(roi.metadata.tumor_mask, raw.mask[box.slices])
        np.testing.assert_array_equal(roi.image[0], validation[0].image[0][box.slices])
        with self.assertRaises(ValueError):
            pipeline.dataset("validation", augment=True, epoch=0, **options)
        with self.assertRaises(ValueError):
            pipeline.dataset("train", **options)
        train = pipeline.dataset("train", epoch=0, **options)
        annotation_free = train[1]
        self.assertEqual(annotation_free.image.shape, (1, 18, 19))
        with self.assertRaisesRegex(SliceLoadError, "tumorMask"):
            train.load_raw(1, include_mask=True)

    def test_whole_augmentation_never_accesses_mask(self):
        pipeline = self.pipeline()
        train = pipeline.dataset("train", fold="fold_1", epoch=2)
        from src.data.loader import _field

        def reject_annotations(group, name):
            self.assertNotIn(name, {"tumorMask", "tumorBorder"})
            return _field(group, name)

        baseline = train[0]
        with patch("src.data.loader._field", side_effect=reject_annotations):
            whole = train[0]
        np.testing.assert_array_equal(whole.image, baseline.image)
        self.assertEqual(whole.metadata.augmentation, baseline.metadata.augmentation)

    def test_loader_rejects_bad_metadata_and_masks(self):
        path = self.data / "malformed.mat"
        image = self.raw_images[0]
        options = dict(expected_patient="001", expected_class="meningioma", expected_shape=image.shape)
        write_mat(path, "001", 1, image, np.full(image.shape, 2))
        np.testing.assert_array_equal(load_mat_slice(path, include_mask=False, **options).image, image)
        with self.assertRaisesRegex(SliceLoadError, "binary"):
            load_mat_slice(path, include_mask=True, **options)
        write_mat(path, "001", 1, image, np.ones((2, 2), dtype=bool))
        with self.assertRaisesRegex(SliceLoadError, "shape"):
            load_mat_slice(path, include_mask=True, **options)
        with self.assertRaisesRegex(SliceLoadError, "disagrees"):
            load_mat_slice(path, include_mask=False, **(options | {"expected_patient": "999"}))
        with self.assertRaisesRegex(SliceLoadError, "dimensions"):
            load_mat_slice(path, include_mask=False, **(options | {"expected_shape": image.T.shape}))
        with self.assertRaisesRegex(SliceLoadError, "disagrees"):
            load_mat_slice(path, include_mask=False, **(options | {"expected_class": "glioma"}))
        write_mat(path, "001", 1, np.full(image.shape, np.inf))
        with self.assertRaisesRegex(SliceLoadError, "finite"):
            load_mat_slice(path, include_mask=False, **options)


if __name__ == "__main__":
    unittest.main()
