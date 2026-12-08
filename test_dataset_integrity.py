"""Synthetic, standard-library tests. Run with python -m unittest -v test_dataset_integrity."""

import hashlib
import json
import os
import shutil
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dataset_integrity import BASELINE, IntegrityError, _hash_stream, create_baseline, verify_baseline


class DatasetIntegrityTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "project"
        data = self.root / "Data"
        mri_root = data / "raw" / "example"
        mri_root.mkdir(parents=True)
        self.mri = mri_root / "2.mat"
        self.mri.write_bytes(b"synthetic MRI two")
        (mri_root / "1.mat").write_bytes(b"synthetic MRI one")
        self.baseline = self.root / BASELINE
        self.config = data / "split_config.json"
        self.patient_csv = data / "patient_splits.csv"
        self.patient_csv.write_bytes(
            b"patient_id,tumor_class,slice_count,split,fold\n"
            b"001,glioma,1,development,fold_1\n"
            b"002,meningioma,1,test,\n"
        )
        self.slice_csv = data / "slice_splits.csv"
        self.slice_csv.write_bytes(
            b"relative_path,patient_id,tumor_class,native_dimensions,split,fold\n"
            b"Data/raw/example/2.mat,002,meningioma,2x2,test,\n"
            b"Data/raw/example/1.mat,001,glioma,2x2,development,fold_1\n"
        )
        config = {
            "schema_version": 1,
            "dataset": {
                "mri_root": "Data/raw/example",
                "patients": 2,
                "slices": 2,
                "metadata_sha256": hashlib.sha256(b"synthetic metadata").hexdigest(),
            },
            "slice_path_base": "project root",
            "manifest_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (self.patient_csv, self.slice_csv)
            },
        }
        candidate = json.dumps(config, sort_keys=True, allow_nan=False).encode("utf-8")
        config["review"] = {
            "explicitly_accepted": True,
            "candidate_sha256": hashlib.sha256(candidate).hexdigest(),
        }
        self.config.write_text(json.dumps(config), encoding="utf-8")

    def _update_accepted_metadata(self, **updates):
        """Bind synthetic manifest edits to new exact-byte and candidate hashes."""
        config = json.loads(self.config.read_bytes())
        config.pop("review")
        config.update(updates)
        config["manifest_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (self.patient_csv, self.slice_csv)
        }
        candidate = json.dumps(config, sort_keys=True, allow_nan=False).encode()
        config["review"] = {
            "explicitly_accepted": True, "candidate_sha256": hashlib.sha256(candidate).hexdigest(),
        }
        self.config.write_text(json.dumps(config), encoding="utf-8")
        if self.baseline.exists():
            baseline = json.loads(self.baseline.read_bytes())
            baseline["accepted_split_candidate_sha256"] = config["review"]["candidate_sha256"]
            baseline["split_manifest_sha256"] = config["manifest_sha256"] | {
                self.config.name: hashlib.sha256(self.config.read_bytes()).hexdigest(),
            }
            self.baseline.write_text(json.dumps(baseline), encoding="utf-8")

    def _development_baseline(self):
        self.dev = self.mri.with_name("1.mat")
        self.other_dev = self.mri.with_name("3.mat")
        self.other_dev.write_bytes(b"synthetic MRI three")
        self.patient_csv.write_bytes(self.patient_csv.read_bytes() + b"003,glioma,1,development,fold_2\n")
        self.slice_csv.write_bytes(self.slice_csv.read_bytes() + b"Data/raw/example/3.mat,003,glioma,2x2,development,fold_2\n")
        config = json.loads(self.config.read_bytes())
        self._update_accepted_metadata(
            dataset=config["dataset"] | {"patients": 3, "slices": 3}, number_of_folds=2,
            stage_a_patient_counts={"development": 2, "test": 1},
            stage_b_patient_counts={"fold_1": 1, "fold_2": 1},
        )
        create_baseline(self.root)

    @contextmanager
    def _guard_held_out_reads(self):
        held_out = self.mri.stat()
        descriptor_open = os.open
        path_open = Path.open

        def guard(path, *, dir_fd=None):
            try:
                info = os.stat(path, dir_fd=dir_fd)
            except FileNotFoundError:
                return
            self.assertNotEqual((info.st_dev, info.st_ino), (held_out.st_dev, held_out.st_ino),
                                f"Attempted to open held-out MRI: {path}")

        def guard_descriptor(path, flags, *args, dir_fd=None):
            guard(path, dir_fd=dir_fd)
            return descriptor_open(path, flags, *args, dir_fd=dir_fd)

        def guard_path(path, *args, **kwargs):
            guard(path)
            return path_open(path, *args, **kwargs)

        with patch("dataset_integrity.os.open", side_effect=guard_descriptor), patch.object(Path, "open", guard_path):
            yield

    def test_verifies_at_a_new_project_root(self):
        summary = create_baseline(self.root)
        original = self.baseline.read_bytes()
        manifest = json.loads(original)
        self.assertEqual((summary.patients, summary.slices), (2, 2))
        self.assertEqual(
            [row["path"] for row in manifest["files"]],
            ["Data/raw/example/1.mat", "Data/raw/example/2.mat"],
        )
        self.assertEqual(manifest["files"][1]["sha256"],
                        hashlib.sha256(self.mri.read_bytes()).hexdigest())
        self.assertEqual(manifest["files"][1]["size_bytes"], self.mri.stat().st_size)
        relocated = self.root.with_name("relocated")
        shutil.move(self.root, relocated)
        self.assertEqual(verify_baseline(relocated), summary)
        self.assertEqual((relocated / BASELINE).read_bytes(), original)

    def test_detects_same_size_mri_change(self):
        create_baseline(self.root)
        self.mri.write_bytes(b"synthetic MRI TWO")
        with self.assertRaisesRegex(IntegrityError, "MRI SHA-256 mismatch"):
            verify_baseline(self.root)

    def test_reports_both_size_and_hash_mismatches(self):
        create_baseline(self.root)
        self.mri.write_bytes(b"short")
        with self.assertRaisesRegex(IntegrityError, "size mismatch.*SHA-256 mismatch"):
            verify_baseline(self.root)

    def test_detects_missing_mri(self):
        create_baseline(self.root)
        self.mri.unlink()
        with self.assertRaisesRegex(IntegrityError, "missing MRI file"):
            verify_baseline(self.root)

    def test_detects_unexpected_mri(self):
        create_baseline(self.root)
        self.mri.with_name("3.MAT").write_bytes(b"unexpected")
        with self.assertRaisesRegex(IntegrityError, "unexpected MRI file"):
            verify_baseline(self.root)

    def test_detects_modified_split_manifests(self):
        create_baseline(self.root)
        for path in (self.patient_csv, self.slice_csv, self.config):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                try:
                    with self.assertRaisesRegex(IntegrityError, "Split manifest SHA-256 mismatch"):
                        verify_baseline(self.root)
                finally:
                    path.write_bytes(original)

    def test_detects_missing_split_manifest(self):
        create_baseline(self.root)
        self.patient_csv.unlink()
        with self.assertRaisesRegex(IntegrityError, "Missing split manifest"):
            verify_baseline(self.root)

    def test_rejects_modified_candidate_before_creation(self):
        config = json.loads(self.config.read_bytes())
        config["dataset"]["slices"] = 3
        self.config.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(IntegrityError, "Accepted split candidate SHA-256 mismatch"):
            create_baseline(self.root)
        self.assertFalse(self.baseline.exists())

    def test_rejects_duplicate_baseline_record(self):
        create_baseline(self.root)
        manifest = json.loads(self.baseline.read_bytes())
        manifest["files"].append(manifest["files"][0])
        self.baseline.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(IntegrityError, "Duplicate MRI path in the baseline"):
            verify_baseline(self.root)

    def test_does_not_replace_an_existing_baseline(self):
        create_baseline(self.root)
        original = self.baseline.read_bytes()
        with self.assertRaisesRegex(IntegrityError, "Integrity baseline already exists"):
            create_baseline(self.root)
        self.assertEqual(self.baseline.read_bytes(), original)

    def test_development_hashes_only_verified_paths_and_reports_scope(self):
        self._development_baseline()
        inputs = {path: path.read_bytes() for path in (self.baseline, self.config, self.patient_csv, self.slice_csv)}
        full = verify_baseline(self.root)

        def observe_hash(stream):
            hashed.append(os.fstat(stream.fileno()).st_ino)
            return _hash_stream(stream)

        hashed = []
        with self._guard_held_out_reads(), patch("dataset_integrity._hash_stream", side_effect=observe_hash):
            result = verify_baseline(self.root, scope="development")
        self.assertEqual(result.development_paths, tuple(
            path.relative_to(self.root).as_posix() for path in (self.dev, self.other_dev)
        ))
        self.assertEqual(hashed, [self.dev.stat().st_ino, self.other_dev.stat().st_ino])
        self.assertEqual((result.scope, result.development_patients, result.test_patients), ("development", 2, 1))
        self.assertEqual((full.scope, result.patients, result.slices), ("full", 3, 3))
        self.assertEqual(result.dataset_content_sha256, full.dataset_content_sha256)
        for line in (
            "Verification scope: development", "Split manifest verification: passed",
            "Development patients: 2", "Development MRI files verified: 2",
            "Independent test patients: 1", "Independent test MRI files opened: 0",
            "Independent test MRI contents verified: no", "Saved baseline aggregate SHA-256 (checked from records)",
        ):
            self.assertIn(line, str(result))
        for path, original in inputs.items():
            self.assertEqual(path.read_bytes(), original)

    def test_development_ignores_held_out_content_change_that_full_detects(self):
        self._development_baseline()
        self.mri.write_bytes(b"synthetic MRI TWO")
        with self._guard_held_out_reads():
            self.assertEqual(verify_baseline(self.root, scope="development").scope, "development")
        with self.assertRaisesRegex(IntegrityError, "MRI SHA-256 mismatch"):
            verify_baseline(self.root, scope="full")

    def test_development_detects_changed_missing_and_resized_development_files(self):
        self._development_baseline()
        original = self.dev.read_bytes()
        for replacement, issue in (
            (original.upper(), "MRI SHA-256 mismatch"),
            (b"short", "MRI file size mismatch.*MRI SHA-256 mismatch"),
            (None, "missing MRI file"),
        ):
            with self.subTest(issue=issue):
                if replacement is None:
                    self.dev.unlink()
                else:
                    self.dev.write_bytes(replacement)
                with self._guard_held_out_reads(), self.assertRaisesRegex(IntegrityError, issue):
                    verify_baseline(self.root, scope="development")

    def test_development_keeps_inventory_checks_for_held_out_paths(self):
        self._development_baseline()
        unexpected = self.mri.with_name("unexpected.MAT")
        unexpected.write_bytes(b"unexpected")
        with self._guard_held_out_reads(), self.assertRaisesRegex(IntegrityError, "unexpected MRI file"):
            verify_baseline(self.root, scope="development")
        unexpected.unlink()
        self.mri.unlink()
        with self.assertRaisesRegex(IntegrityError, "missing MRI file"):
            verify_baseline(self.root, scope="development")

    def test_development_checks_exact_bytes_of_all_split_manifests(self):
        self._development_baseline()
        for path in (self.patient_csv, self.slice_csv, self.config):
            with self.subTest(manifest=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(IntegrityError, "Split manifest SHA-256 mismatch"):
                    verify_baseline(self.root, scope="development")
                path.write_bytes(original)

    def test_development_rejects_bad_partition_rows_after_manifest_hash_checks(self):
        self._development_baseline()
        patients = self.patient_csv.read_bytes()
        slices = self.slice_csv.read_bytes()
        for patient_data, slice_data, issue in (
            (patients + patients.splitlines(keepends=True)[1], slices, "duplicate patient ID"),
            (patients, slices + slices.splitlines(keepends=True)[1], "Duplicate MRI path"),
            (patients, slices.replace(b"test,", b"development,fold_2"), "assignments disagree"),
            (patients.replace(b"test,", b"test,fold_1"), slices.replace(b"test,", b"test,fold_1"), "Invalid cohort or fold"),
        ):
            with self.subTest(issue=issue):
                self.patient_csv.write_bytes(patient_data)
                self.slice_csv.write_bytes(slice_data)
                self._update_accepted_metadata()
                with patch("dataset_integrity._hash_stream") as hash_stream:
                    with self.assertRaisesRegex(IntegrityError, issue):
                        verify_baseline(self.root, scope="development")
                    hash_stream.assert_not_called()

    def test_development_rechecks_candidate_and_saved_full_aggregate(self):
        self._development_baseline()
        baseline = json.loads(self.baseline.read_bytes())
        original_config = self.config.read_bytes()
        config = json.loads(original_config)
        config["review"]["candidate_sha256"] = "0" * 64
        self.config.write_text(json.dumps(config), encoding="utf-8")
        baseline["split_manifest_sha256"][self.config.name] = hashlib.sha256(self.config.read_bytes()).hexdigest()
        self.baseline.write_text(json.dumps(baseline), encoding="utf-8")
        with self.assertRaisesRegex(IntegrityError, "Accepted split candidate SHA-256 mismatch"):
            verify_baseline(self.root, scope="development")
        self.config.write_bytes(original_config)
        baseline["split_manifest_sha256"][self.config.name] = hashlib.sha256(original_config).hexdigest()
        baseline["files"][1]["sha256"] = "0" * 64
        self.baseline.write_text(json.dumps(baseline), encoding="utf-8")
        with self._guard_held_out_reads(), self.assertRaisesRegex(IntegrityError, "Baseline aggregate"):
            verify_baseline(self.root, scope="development")

    def test_rejects_unsupported_verification_scopes_before_file_access(self):
        for scope in ("train", "test", "", None):
            with self.subTest(scope=scope), self.assertRaisesRegex(IntegrityError, "Unsupported integrity"):
                verify_baseline(self.root, scope=scope)

    def test_development_rejects_unsafe_manifest_path(self):
        self._development_baseline()
        self.slice_csv.write_bytes(self.slice_csv.read_bytes().replace(
            b"example/1.mat", b"example/../example/1.mat",
        ))
        self._update_accepted_metadata()
        with self.assertRaisesRegex(IntegrityError, "Invalid project-relative path"):
            verify_baseline(self.root, scope="development")

    def test_development_rejects_links_to_held_out_file_before_opening(self):
        self._development_baseline()
        for link, issue in ((Path.symlink_to, "symbolic link"), (Path.hardlink_to, "hard link")):
            with self.subTest(issue=issue):
                self.dev.unlink()
                link(self.dev, self.mri)
                with self._guard_held_out_reads(), self.assertRaisesRegex(IntegrityError, issue):
                    verify_baseline(self.root, scope="development")


if __name__ == "__main__":
    unittest.main()
