"""Manual preparation regressions using only synthetic MRI byte fixtures."""

import hashlib
import io
import os
import tarfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from dataset_integrity import COHORT_METADATA, IntegrityError, read_colab_dataset_inventory, verify_baseline
from scripts.prepare_colab_bundle import (
    INVENTORY, create_bundle, dry_run, extract_bundle, inspect_bundle,
)
from src.colab_provisioning import SOURCE_FILES, ReviewedColabSource, source_file_allowed
from src.training import runner
from src.training.config import ExperimentSpec
import test_dataset_integrity as integrity_fixture


class ColabDatasetTests(unittest.TestCase):
    _update_accepted_metadata = integrity_fixture.DatasetIntegrityTests._update_accepted_metadata
    _guard_held_out_reads = integrity_fixture.DatasetIntegrityTests._guard_held_out_reads

    def setUp(self):
        integrity_fixture.DatasetIntegrityTests.setUp(self)
        integrity_fixture.DatasetIntegrityTests._development_baseline(self)
        self.remote = self.root.parent / "remote"
        self.remote.mkdir()
        self.bundle = self.root.parent / "development.tar"
        patcher = patch.multiple(
            "dataset_integrity", COLAB_BASELINE_SHA256=hashlib.sha256(self.baseline.read_bytes()).hexdigest(),
            COLAB_COHORT_COUNTS=(3, 3, 2, 2, 1, 1),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_dry_run_reads_only_metadata_and_leaves_no_outputs(self):
        with self._guard_held_out_reads(), patch("dataset_integrity._hash_stream", side_effect=AssertionError):
            document = dry_run(self.root)
        self.assertEqual(set(document["metadata"]), set(COHORT_METADATA))
        self.assertEqual({row["path"] for row in document["development_files"]},
                         {self.dev.relative_to(self.root).as_posix(), self.other_dev.relative_to(self.root).as_posix()})
        self.assertEqual(document["held_out_metadata_slices"], 1)
        self.assertFalse(self.bundle.exists())
        self.assertFalse((self.root / INVENTORY).exists())

    def test_bundle_round_trip_contains_only_development_and_exact_authoritative_metadata(self):
        with self._guard_held_out_reads():
            digest = create_bundle(self.root, self.bundle)
        document = inspect_bundle(self.bundle)
        with tarfile.open(self.bundle, "r:") as archive:
            self.assertEqual(set(archive.getnames()),
                             {*COHORT_METADATA, INVENTORY, *(row["path"] for row in document["development_files"])})
            self.assertEqual(set(archive.getnames()).intersection({self.mri.relative_to(self.root).as_posix()}), set())
        summary = extract_bundle(self.bundle, self.remote, digest)
        for name in COHORT_METADATA:
            self.assertEqual((self.remote / name).read_bytes(), (self.root / name).read_bytes())
        self.assertEqual((summary.scope, summary.held_out_metadata_slices, summary.test_files_opened),
                         ("remote_development", 1, 0))
        with summary.open_slice(self.dev.relative_to(self.root).as_posix()) as source:
            self.assertEqual(source.read(), self.dev.read_bytes())
        with self.assertRaisesRegex(IntegrityError, "outside the verified development inventory"):
            with summary.open_slice(self.mri.relative_to(self.root).as_posix()):
                self.fail("Held-out slice was opened")
        with self.assertRaises(FileExistsError):
            extract_bundle(self.bundle, self.remote, digest)

    def test_bad_bundle_digest_publishes_no_dataset(self):
        create_bundle(self.root, self.bundle)
        with self.assertRaisesRegex(IntegrityError, "archive SHA-256"):
            extract_bundle(self.bundle, self.remote, "0" * 64)
        self.assertFalse((self.remote / "Data").exists())

    def test_missing_file_fails_metadata_layout_check(self):
        self.dev.unlink()
        with patch("dataset_integrity._hash_stream", side_effect=AssertionError):
            with self.assertRaisesRegex(IntegrityError, "Missing approved development MRI"):
                dry_run(self.root)

    def test_altered_development_bytes_fail_package_creation_and_remote_verification(self):
        self.mri.unlink()
        self.dev.write_bytes(b"x" * self.dev.stat().st_size)
        with self.assertRaisesRegex(IntegrityError, "MRI SHA-256 mismatch"):
            verify_baseline(self.root, scope="remote_development")
        with self.assertRaisesRegex(IntegrityError, "SHA-256 or size mismatch"):
            create_bundle(self.root, self.bundle)
        self.assertFalse(self.bundle.exists())

    def test_unexpected_mri_is_rejected_before_content_hashing(self):
        self.mri.unlink()
        extra = self.root / "Data" / "raw" / "unexpected.mat"
        extra.write_bytes(b"unexpected")
        with patch("dataset_integrity._hash_stream", side_effect=AssertionError):
            with self.assertRaisesRegex(IntegrityError, "Unexpected MRI"):
                dry_run(self.root)
            with self.assertRaisesRegex(IntegrityError, "Unexpected MRI"):
                verify_baseline(self.root, scope="remote_development")

    def test_remote_rejects_a_held_out_entry_and_local_development_stays_unchanged(self):
        self.assertEqual(verify_baseline(self.root).scope, "full")
        with self._guard_held_out_reads():
            self.assertEqual(verify_baseline(self.root, scope="development").test_files_opened, 0)
            with self.assertRaisesRegex(IntegrityError, "Held-out MRI present"):
                verify_baseline(self.root, scope="remote_development")
        self.mri.unlink()
        for scope in ("full", "development"):
            with self.assertRaisesRegex(IntegrityError, "missing MRI file"):
                verify_baseline(self.root, scope=scope)
        self.assertEqual(verify_baseline(self.root, scope="remote_development").scope, "remote_development")

    def test_altered_authoritative_baseline_or_manifest_is_rejected(self):
        for path, message in ((self.baseline, "baseline byte SHA-256"), (self.slice_csv, "Split manifest SHA-256")):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaisesRegex(IntegrityError, message):
                    read_colab_dataset_inventory(self.root)
                path.write_bytes(original)

    def test_symlink_and_hard_link_files_are_rejected(self):
        self.dev.unlink()
        self.dev.symlink_to(self.mri)
        with self._guard_held_out_reads(), self.assertRaisesRegex(IntegrityError, "[Ss]ymbolic link"):
            dry_run(self.root)
        self.dev.unlink()
        os.link(self.other_dev, self.dev)
        with self.assertRaisesRegex(IntegrityError, "hard link"):
            dry_run(self.root)

    def test_archive_path_traversal_links_and_duplicates_are_rejected(self):
        for names, kind in (
            (("Data/../escape.mat",), tarfile.REGTYPE),
            (("Data/raw/example/link.mat",), tarfile.SYMTYPE),
            (("Data/raw/example/link.mat",), tarfile.LNKTYPE),
            (("Data/raw/example/duplicate.mat", "Data/raw/example/duplicate.mat"), tarfile.REGTYPE),
        ):
            with self.subTest(names=names, kind=kind):
                with tarfile.open(self.bundle, "w") as archive:
                    for name in names:
                        member = tarfile.TarInfo(name)
                        member.type = kind
                        member.linkname = "../outside" if kind != tarfile.REGTYPE else ""
                        archive.addfile(member)
                with self.assertRaisesRegex(IntegrityError, "unsafe development archive entry"):
                    inspect_bundle(self.bundle)

    def test_archive_rejects_added_held_out_member(self):
        create_bundle(self.root, self.bundle)
        with tarfile.open(self.bundle, "a") as archive:
            archive.addfile(tarfile.TarInfo(self.mri.relative_to(self.root).as_posix()))
        with self.assertRaisesRegex(IntegrityError, "exactly the accepted development MRI"):
            inspect_bundle(self.bundle)


class ColabSourceTests(unittest.TestCase):
    def test_source_policy_excludes_data_figures_caches_and_credentials(self):
        for name in ("Data/raw/example/1.mat", "Data/slice_splits.csv", ".env", "src/__pycache__/engine.pyc",
                     "src/.credentials.py", "docs/analytics/phase_3/05-seeded-whole-image-mri-examples.png",
                     "notbooks/03_dataset_splitting.ipynb", "src/../secrets.py", "src/example.pt"):
            with self.subTest(name=name):
                self.assertFalse(source_file_allowed(name))
        self.assertTrue(source_file_allowed("src/training/runner.py"))
        self.assertTrue(source_file_allowed("notbooks/phase_6_training.ipynb"))

    def test_source_verification_binds_revision_digest_and_extracted_bytes(self):
        from tempfile import TemporaryDirectory

        revision = "a" * 40
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            bundle = Path(temporary) / "source.tar"
            paths = {*SOURCE_FILES, "src/training/runner.py"}
            with tarfile.open(bundle, "w", format=tarfile.PAX_FORMAT, pax_headers={"comment": revision}) as archive:
                for name in sorted(paths):
                    payload = name.encode()
                    destination = root / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(payload)
                    member = tarfile.TarInfo(name)
                    member.size = len(payload)
                    archive.addfile(member, io.BytesIO(payload))
            source = ReviewedColabSource(bundle, hashlib.sha256(bundle.read_bytes()).hexdigest(), revision)
            self.assertIn("src/training/runner.py", source.verify(root))
            with self.assertRaisesRegex(ValueError, "reviewed Git revision"):
                replace(source, git_revision="b" * 40).verify(root)
            with self.assertRaisesRegex(ValueError, "reviewed digest"):
                replace(source, archive_sha256="0" * 64).verify(root)
            (root / "src/training/runner.py").write_text("modified")
            with self.assertRaisesRegex(ValueError, "differs from the reviewed archive"):
                source.verify(root)

    def test_remote_source_and_execution_intent_do_not_authorize_training(self):
        project = Path(__file__).resolve().parent
        source = ReviewedColabSource(project / "missing.tar", "a" * 64, "b" * 40)
        spec = ExperimentSpec("integration", "A1", "integration_A1_fold_1_s42", "attempt_001", "fold_1")
        request = runner.RunRequest(project, project / "Data" / "experiments", spec, "cuda:0",
                                    verification_scope="remote_development", colab_source=source)
        with (
            patch.object(runner, "_development_cohorts", side_effect=AssertionError) as cohorts,
            patch.object(ReviewedColabSource, "verify", side_effect=AssertionError) as verify,
        ):
            with self.assertRaisesRegex(PermissionError, "Explicit integration authorization"):
                runner.run_experiment(request, execute=True)
            approval = runner.StageAuthorization("integration", "Operator fixture approval")
            with self.assertRaisesRegex(PermissionError, "verified checkpoint backup"):
                runner.run_experiment(request, authorization=approval, execute=True)
        cohorts.assert_not_called()
        verify.assert_not_called()
        with self.assertRaisesRegex(ValueError, "reviewed Colab source"):
            runner.preflight_experiment(replace(request, colab_source=None))
