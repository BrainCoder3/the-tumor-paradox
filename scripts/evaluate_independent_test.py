"""Evaluate four frozen development models once against the approved held-out cohort."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

import torch

from dataset_integrity import COLAB_BASELINE_SHA256
from src.data.batching import collate_native, slice_loss
from src.data.pipeline import PreprocessingPipeline
from src.data.splits import read_verified_partitions
from src.evaluation.aggregation import SlicePrediction, aggregate_patients, validate_slice_predictions
from src.evaluation.config import MODELS, load_evaluation_config
from src.evaluation.metrics import CLASS_ORDER, classification_metrics
from src.evaluation.statistics import compare_models
from src.training.artifacts import _metric_details
from src.training.campaign import final_specs
from src.training.checkpoints import load_model_state, read_checkpoint
from src.training.config import ApprovedFinalDuration, FrozenMargin, ResolvedRunConfig, load_training_config
from src.training.reproducibility import build_matched_model

_BASE_REVISION = "3612f8a33704bc595afa6a68e06b60bebe218b02"
_PRIMARY_REVIEW = "9d09b86bdd4c707d8f8b433a6f91fd436741474621ff24bf7a244fc5375e96c3"
_FINAL_REVIEW = "9055437a3d12fa85af8795129840d140f199981401d2a481f19a512e37ea7d96"
_MANIFESTS = ("patient_splits.csv", "slice_splits.csv", "split_config.json", "dataset_integrity.json")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_frozen(project, archive_path, expected_sha, staging):
    if _digest(archive_path) != expected_sha:
        raise ValueError("Frozen checkpoint archive SHA-256 differs from the verified Kaggle export.")
    common = load_training_config(project / "configs/training.json")
    evaluation = load_evaluation_config(project / "configs/evaluation.json")
    actual_manifests = {name: _digest(project / "Data" / name) for name in _MANIFESTS}
    if actual_manifests["dataset_integrity.json"] != COLAB_BASELINE_SHA256:
        raise ValueError("Local dataset baseline differs from the accepted archived bytes.")

    frozen = {}
    verified_source = None
    with ZipFile(archive_path) as archive:
        files = ["freeze.json", *(f"{model}.pt" for model in MODELS)]
        if sorted(archive.namelist()) != sorted(files):
            raise ValueError("The export must contain an exact four-model freeze.")
        freeze = json.loads(archive.read("freeze.json"))
        if (freeze["schema"] != 1 or freeze["epochs"] != 15 or freeze["roi_margin_percent"] != 20
                or set(freeze["models"]) != set(MODELS)
                or freeze["approvals"]["primary"][0] != _PRIMARY_REVIEW
                or freeze["approvals"]["final"][0] != _FINAL_REVIEW):
            raise ValueError("The frozen archive does not match the reviewed final plan.")
        margin = FrozenMargin(20, freeze["approvals"]["primary"][2])
        duration = ApprovedFinalDuration(15, freeze["approvals"]["final"][2])
        for spec in final_specs(margin, duration):
            name = spec.model_id
            run = ResolvedRunConfig(common, spec)
            entry = freeze["models"][name]
            if ((entry["experiment"], entry["attempt"]) != (spec.experiment_id, spec.attempt_id)
                    or entry["commit"]["epoch"] != duration.epochs):
                raise ValueError(f"{name} has an unexpected final experiment or epoch.")
            checkpoint = staging / f"{name}.pt"
            checkpoint.write_bytes(archive.read(checkpoint.name))
            if _digest(checkpoint) != entry["selected_sha256"]:
                raise ValueError(f"{name} checkpoint digest differs from the verified freeze.")
            saved = read_checkpoint(checkpoint)
            binding = saved["binding"]
            provenance = binding["provenance"]
            if (saved["role"] != "selected" or saved["selection"]["epoch"] != duration.epochs
                    or saved["policy"] != run.checkpoint_priority or saved["validation"] is not None
                    or binding["model_id"] != name or binding["scientific_fingerprint"] != run.scientific_fingerprint
                    or (binding["experiment_id"], binding["attempt_id"]) != (spec.experiment_id, spec.attempt_id)
                    or provenance["git_commit"] != _BASE_REVISION or provenance["dirty_files"]
                    or provenance["verification_scope"] != "remote_development"
                    or provenance["manifest_sha256"] != actual_manifests
                    or provenance["evaluation_sha256"] != evaluation.sha256):
                raise ValueError(f"{name} checkpoint is incompatible with the frozen evaluation protocol.")
            source = provenance["source_sha256"]
            if verified_source is None:
                for path, digest in source.items():
                    original = (project / path).resolve()
                    if not original.is_relative_to(project) or _digest(original) != digest:
                        raise ValueError(f"Local implementation does not match the final training provenance: {path}")
                verified_source = source
            if source != verified_source:
                raise ValueError("The final model source fingerprints disagree.")
            model = build_matched_model(run)
            load_model_state(run, model, saved["model"])
            frozen[name] = (run, model.eval(), provenance["dataset_content_sha256"])
    return frozen, freeze, evaluation


@torch.inference_mode()
def _predict(model, dataset, name, physical_batch_size, device="cpu"):
    predictions = []
    loss_sum = 0.0
    for start in range(0, len(dataset), physical_batch_size):
        samples = [dataset[i] for i in range(start, min(start + physical_batch_size, len(dataset)))]
        for batch in collate_native(samples, max_batch_size=physical_batch_size):
            logits, loss = slice_loss(model, batch.images.to(device), batch.labels.to(device), checked=True)
            loss_sum += float(loss)
            probabilities = logits.softmax(dim=1)
            for row, label, predicted, values in zip(
                batch.metadata, batch.labels.tolist(), probabilities.argmax(dim=1).tolist(),
                probabilities.tolist(), strict=True,
            ):
                predictions.append(SlicePrediction(
                    row.sample_id, row.patient_id, label, predicted, tuple(values), name, "test", None,
                ))
    return predictions, loss_sum / len(dataset)


def _metrics(rows):
    return _metric_details(classification_metrics(
        [row.true_class for row in rows], [row.predicted_class for row in rows],
    ))


def evaluate_independent(project, checkpoint_archive, expected_sha, output, *, device="cpu"):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Independent test results already exist at the requested path.")
    with TemporaryDirectory(prefix="frozen-model-verification-") as staging:
        models, freeze, evaluation = _load_frozen(project, checkpoint_archive, expected_sha, Path(staging))
        print("Verified the four frozen models and matching source. Verifying the local cohort.", flush=True)
        pipeline = PreprocessingPipeline(project, verification_scope="full")
        records = read_verified_partitions(project, pipeline.integrity).select("test")
        if len(records) != 619 or len({row.patient_id for row in records}) != 47:
            raise ValueError("The local held-out cohort differs from the approved test partition.")
        if any(saved_hash != pipeline.integrity.dataset_content_sha256 for _, _, saved_hash in models.values()):
            raise ValueError("The test cohort baseline and model training fingerprints differ.")
        all_patients, results = {}, {}
        torch.set_num_threads(min(4, torch.get_num_threads()))
        for name, (run, model, _) in models.items():
            dataset = pipeline.dataset("test", input_kind=run.input_kind, margin_percent=run.margin_percent,
                                       augment=False)
            limit = run.common.batching.max_validation_batch_size
            predicted, loss = _predict(model.to(device), dataset, name, limit, device)
            slices = validate_slice_predictions(predicted, records, model=name, config=evaluation)
            patients = aggregate_patients(slices, records, model=name, config=evaluation)
            all_patients[name] = patients
            results[name] = {
                "patient": _metrics(patients), "slice": _metrics(slices), "mean_cross_entropy": loss,
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                "patient_predictions": [asdict(row) for row in patients],
                "slice_predictions": [asdict(row) for row in slices],
            }
            print(f"{name}: verified inference coverage for {len(patients)} patients.", flush=True)

        report = {
            "scope": "independent_test", "runtime": {"device": device, "torch": str(torch.__version__)},
            "patient_count": 47, "slice_count": 619, "class_order": CLASS_ORDER,
            "dataset_content_sha256": pipeline.integrity.dataset_content_sha256,
            "evaluation_sha256": evaluation.sha256, "checkpoint_archive_sha256": expected_sha,
            "freeze": freeze, "models": results,
            "paired_patient_macro_f1": asdict(compare_models(all_patients, records, config=evaluation)),
        }
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
            staged_output = Path(stream.name)
            try:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
                os.link(staged_output, output)
            finally:
                staged_output.unlink()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda:0" and (torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (7, 5)):
        raise ValueError("Select the pinned Kaggle image and expose one Tesla T4.")
    report = evaluate_independent(Path.cwd().resolve(), args.checkpoints, args.sha256, args.output,
                                  device=args.device)
    for model, result in report["models"].items():
        print(f"{model} patient Macro F1 {result['patient']['macro_f1']:.4f}, "
              f"accuracy {result['patient']['accuracy']:.4f}")
    print(f"Saved independent test results to {args.output}.")


if __name__ == "__main__":
    main()
