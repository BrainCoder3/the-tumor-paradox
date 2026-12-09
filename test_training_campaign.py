"""Dataset-free campaign and CUDA setup ordering regressions."""

import csv
import hashlib
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from src.colab_provisioning import ReviewedColabSource
from src.data.splits import Partitions
from src.evaluation.config import MODELS
from src.training import campaign, reproducibility, runner
from src.training.artifacts import _SLICE_FIELDS, _json_bytes
from src.training.colab_backup import CheckpointBackups
from src.training.config import FOLDS, ApprovedFinalDuration, FrozenMargin, ResolvedRunConfig
from test_evaluation import manifest_slice


PROJECT = Path(__file__).resolve().parent


class CampaignTests(unittest.TestCase):
    def setUp(self):
        storage = TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.root = Path(storage.name)
        self.backup = self.root / "drive"
        self.reports = self.root / "reports"
        self.backup.mkdir()
        self.reports.mkdir()
        with patch.object(ReviewedColabSource, "verify", return_value={}):
            self.campaign = campaign.Campaign(PROJECT, self.root / "active", CheckpointBackups(self.backup),
                                              self.reports, ReviewedColabSource(self.root / "source.tar",
                                                                               "a" * 64, "b" * 40),
                                              self.root / "legacy.tar", self.root / "development.tar")

    def test_schedule_uses_approved_epoch_budgets_and_orders(self):
        common = self.campaign.common
        integrations = campaign.integration_specs()
        pilots = campaign.pilot_specs()
        margin = FrozenMargin(30, "Fixture margin approval")
        primaries = campaign.primary_specs(margin)
        finals = campaign.final_specs(margin, ApprovedFinalDuration(17, "Fixture duration approval"))
        self.assertEqual(tuple(spec.model_id for spec in integrations), MODELS)
        self.assertEqual([(spec.margin_percent, spec.model_id) for spec in pilots],
                         [(margin, model) for margin in (20, 30, 40) for model in ("B1", "B2")])
        self.assertEqual([(spec.validation_fold, spec.model_id) for spec in primaries],
                         [(fold, model) for fold in FOLDS for model in MODELS])
        self.assertEqual([ResolvedRunConfig(common, specs[0]).t_max for specs in
                          (integrations, pilots, primaries, finals)], [2, 15, 30, 17])
        self.assertEqual({ResolvedRunConfig(common, spec).training_folds for spec in finals}, {FOLDS})
        self.assertEqual(campaign.final_epochs((10,) * 10 + (11,) * 10), 11)
        with self.assertRaisesRegex(ValueError, "twenty"):
            campaign.final_epochs((10,) * 19)

    def test_selection_uses_six_scores_and_exact_smaller_margin_tie(self):
        scores = {(model, margin): value for model, values in {
            "B1": (0.25, 0.5, 0.5), "B2": (0.75, 0.5, 0.25),
        }.items() for margin, value in zip((20, 30, 40), values, strict=True)}
        self.assertEqual(campaign.choose_margin(scores), (20, {20: 0.5, 30: 0.5, 40: 0.375}))
        scores["B1", 30] = 0.5000000000000004
        self.assertEqual(campaign.choose_margin(scores)[0], 30)
        scores.pop(("B2", 40))
        with self.assertRaisesRegex(ValueError, "six"):
            campaign.choose_margin(scores)

    def test_gate_requires_both_references_and_binds_the_current_evidence(self):
        evidence = {"margin": 30, "completed": ["fixture"]}
        digest = hashlib.sha256(_json_bytes(evidence)).hexdigest()
        self.campaign.approvals = {"primary": campaign.Approval(digest, "Execution", "")}
        with self.assertRaisesRegex(campaign.ApprovalRequired, "both approval references"):
            self.campaign._approve("primary", evidence)
        self.campaign.approvals = {"primary": campaign.Approval(digest, "Execution", "Margin")}
        approved, path, actual = self.campaign._approve("primary", evidence)
        self.assertEqual((approved.evidence_sha256, actual), (digest, digest))
        self.assertEqual(path.read_bytes(), _json_bytes(evidence))
        with self.assertRaises(campaign.ApprovalRequired):
            self.campaign._approve("primary", {**evidence, "margin": 20})
        request = self.campaign._request(campaign.pilot_specs()[0])
        with self.assertRaisesRegex(PermissionError, "No matching verified campaign"):
            self.campaign.verify_request(request, runner.StageAuthorization("roi_pilot", "Fixture"), self.campaign.backup)

    def test_launch_skips_completion_resumes_checkpoint_and_stops_on_failure(self):
        spec = campaign.integration_specs()[1]
        approval = runner.StageAuthorization("integration", "Fixture integration approval")
        completed = SimpleNamespace(state=SimpleNamespace(status="completed"))
        partial = SimpleNamespace(state=SimpleNamespace(status="failed",
                                                       progress=SimpleNamespace(completed_epoch=1)))
        with (
            patch.object(runner, "run_experiment") as launch,
            patch.object(self.campaign, "_completed", return_value=completed),
        ):
            self.assertIs(self.campaign._launch(spec, approval, completed), completed)
            launch.assert_not_called()
            self.assertIs(self.campaign._launch(spec, approval, partial), completed)
            self.assertEqual(launch.call_args.args[0].mode, "resume")
            launch.side_effect = OSError("fixture backup failure")
            with self.assertRaisesRegex(OSError, "fixture backup failure"):
                self.campaign._launch(spec, approval, partial)
            self.assertEqual(launch.call_count, 2)

    def test_out_of_fold_comparison_uses_both_granularities_and_serializes_matrices(self):
        rows = tuple(manifest_slice(f"s{i}", f"p{i % 186:03d}", i % 3,
                                    FOLDS[(i % 186) % 5]) for i in range(2445))
        self.campaign._partitions = Partitions(rows, (), FOLDS)
        specs = campaign.primary_specs(FrozenMargin(20, "Fixture margin"))
        reports = []
        for spec in specs:
            path = self.root / f"{spec.experiment_id}.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=_SLICE_FIELDS)
                writer.writeheader()
                for row in self.campaign._partitions.select("validation", fold=spec.validation_fold):
                    label = int(row.sample_id[1:]) % 3
                    writer.writerow(dict(zip(_SLICE_FIELDS, (
                        row.sample_id, row.patient_id, label, label, *(float(label == i) for i in range(3)),
                        spec.model_id, row.split, row.fold,
                    ), strict=True)))
            reports.append(SimpleNamespace(paths={"slice_predictions.csv": path},
                                           final_metrics={"validation": {"mean_cross_entropy": 0.125}}))
        comparison = self.campaign._comparison(specs, reports)
        self.assertEqual(comparison["models"]["A1"]["pooled"]["patient"]["confusion_counts"],
                         [[62, 0, 0], [0, 62, 0], [0, 0, 62]])
        self.assertEqual(comparison["models"]["B2"]["pooled"]["slice"]["macro_f1"], 1)
        self.assertEqual(comparison["paired_patient_macro_f1"]["comparisons"]["B1 - A1"]["observed"], 0)
        _json_bytes(comparison)


class WorkspaceTests(unittest.TestCase):
    def test_early_workspace_is_remembered_but_late_or_changed_workspace_fails(self):
        common = campaign.load_training_config(PROJECT / "configs/training.json")
        key = "CUBLAS_WORKSPACE_CONFIG"
        with (
            patch.dict(os.environ, {key: ":16:8"}),
            patch.object(reproducibility, "_established_workspace", None),
            patch("torch.cuda.is_initialized", return_value=True) as initialized,
        ):
            self.assertFalse(reproducibility.establish_cuda_workspace(common))
            self.assertEqual(os.environ[key], ":16:8")
            initialized.return_value = False
            self.assertTrue(reproducibility.establish_cuda_workspace(common))
            initialized.return_value = True
            self.assertTrue(reproducibility.establish_cuda_workspace(common))
            os.environ[key] = ":16:8"
            self.assertFalse(reproducibility.establish_cuda_workspace(common))
