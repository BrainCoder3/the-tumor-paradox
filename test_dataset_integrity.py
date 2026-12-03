"""Synthetic, standard-library tests. Run with python -m unittest -v test_dataset_integrity."""

import hashlib
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dataset_integrity import BASELINE, IntegrityError, create_baseline, verify_baseline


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


if __name__ == "__main__":
    unittest.main()
