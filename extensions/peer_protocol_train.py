"""Cross-validation and frozen holdout evaluation for the reconstructed peer protocol."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from train import scores_by_patient


ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream_reference"
REFERENCE = "d5f78fa23fb979fa6ba0c45da445d6675b79c539"
MODELS = ("A1", "A2", "B1", "B2")
FOLDS = tuple(f"fold_{i}" for i in range(1, 6))


def reference_source():
    commit = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != REFERENCE:
        raise ValueError(f"Expected upstream revision {REFERENCE}, found {commit}.")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))


def get_reference_model(model_id):
    reference_source()
    from src.models import build_model

    return build_model(model_id)


def upstream_seed(seed, namespace, fold, epoch=None):
    reference_source()
    from src.training.reproducibility import derive_seed

    return derive_seed(seed, namespace, fold, epoch_index=epoch)


def load_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if sorted(int(row["slice_id"]) for row in rows) != list(range(1, 3065)):
        raise ValueError("Expected one entry per native slice.")
    patients = {}
    for row in rows:
        patient = row["patient_id"]
        group = row["split"], row["fold"], row["label"]
        if not patient.strip() or row["label"] not in {"0", "1", "2"}:
            raise ValueError("Expected a patient identifier and a valid class.")
        if row["split"] == "test" and row["fold"]:
            raise ValueError("A test patient cannot participate in development folds.")
        if patients.setdefault(patient, group) != group:
            raise ValueError(f"Conflicting partition or label for patient {patient}.")
    if len(rows) != 3064 or len(patients) != 233:
        raise ValueError("Expected all 3,064 slices and 233 patients.")
    test = [p for p, group in patients.items() if group[0] == "test"]
    development = [p for p, group in patients.items() if group[0] == "development"]
    if len(test) != 47 or len(development) != 186:
        raise ValueError("Expected 186 development and 47 test patients.")
    if sorted(
        sum(group[:2] == ("development", fold) for group in patients.values())
        for fold in FOLDS
    ) != [37, 37, 37, 37, 38]:
        raise ValueError("The development folds have incorrect sizes.")
    if any(
        group[1] not in FOLDS
        for group in patients.values()
        if group[0] == "development"
    ):
        raise ValueError("Unknown development fold.")

    # The source manifest is sorted by the relative MATLAB path, not numerically.
    def relative_path(row):
        number = int(row["slice_id"])
        archive = (number - 1) // 766
        return f"brainTumorDataPublic_{archive * 766 + 1}-{(archive + 1) * 766}/{number}.mat"

    return sorted(rows, key=relative_path)


def choose_device(request):
    target = (
        "cuda"
        if request == "auto" and torch.cuda.is_available()
        else "cpu"
        if request == "auto"
        else request
    )
    if target == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available in this interpreter.")
    return torch.device(target)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def optimizer_for(model):
    decay, exempt = [], []
    for name, weight in model.named_parameters():
        if weight.requires_grad:
            group = decay if name.endswith("weight") and weight.ndim > 1 else exempt
            group.append(weight)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
            {"params": exempt, "weight_decay": 0.0},
        ],
        lr=0.0003,
    )


def initialized_model(model_id, seed, fold, device):
    torch.manual_seed(upstream_seed(seed, "initialization", fold))
    model = get_reference_model(model_id)
    return model.to(device=device, memory_format=torch.channels_last)


def dataset_for(cache, rows, model_id, size, seed, fold, epoch=None):
    from peer_protocol_data import PeerDataset

    return PeerDataset(
        cache,
        rows,
        view="whole" if model_id.startswith("A") else "roi",
        size=size,
        training=epoch is not None,
        seed=seed,
        fold=fold,
        epoch=epoch or 0,
        classification_only=True,
    )


def image_tensor(sample):
    image = np.asarray(sample["image"], dtype=np.float32)
    if image.ndim == 2:
        image = image[np.newaxis]
    if image.ndim != 3 or image.shape[0] != 1:
        raise ValueError(f"Invalid input shape {image.shape}.")
    return image


def ordered_samples(dataset, indices, executor):
    if executor is None:
        for index in indices:
            yield dataset[index]
        return
    remaining = iter(indices)
    queue = deque()
    for _ in range(8):
        index = next(remaining, None)
        if index is not None:
            queue.append(executor.submit(dataset.__getitem__, index))
    while queue:
        sample = queue.popleft().result()
        index = next(remaining, None)
        if index is not None:
            queue.append(executor.submit(dataset.__getitem__, index))
        yield sample


def batches(dataset, indices, cap, executor=None):
    """Keep order and stack only adjacent compatible input shapes."""
    images, samples = [], []
    for sample in ordered_samples(dataset, indices, executor):
        image = image_tensor(sample)
        if images and (image.shape != images[0].shape or len(images) == cap):
            yield np.stack(images), samples
            images, samples = [], []
        images.append(image)
        samples.append(sample)
    if images:
        yield np.stack(images), samples


def forward_batch(model, batch, device):
    images, samples = batch
    inputs = torch.from_numpy(images).to(
        device=device, memory_format=torch.channels_last
    )
    targets = torch.tensor([int(sample["label"]) for sample in samples], device=device)
    return model(inputs), targets


def train_epoch(
    model,
    dataset,
    optimizer,
    device,
    order,
    micro_batch,
    effective_batch,
    prefetch=0,
    progress_interval=0,
):
    model.train()
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    manager = (
        ThreadPoolExecutor(max_workers=prefetch) if prefetch else nullcontext(None)
    )
    with manager as executor:
        for start in range(0, len(order), effective_batch):
            window = order[start : start + effective_batch]
            optimizer.zero_grad(set_to_none=True)
            for batch in batches(dataset, window, micro_batch, executor):
                logits, targets = forward_batch(model, batch, device)
                loss = nn.functional.cross_entropy(logits, targets, reduction="sum")
                (loss / len(window)).backward()
                total_loss += loss.detach().double()
            optimizer.step()
            processed = start + len(window)
            if progress_interval and (
                processed % progress_interval == 0 or processed == len(order)
            ):
                print(f"  {processed}/{len(order)} training slices", flush=True)
    return total_loss.item() / len(order)


@torch.inference_mode()
def evaluate(model, dataset, device, micro_batch, prefetch=0):
    model.eval()
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    slice_scores, probability_batches, metadata = [], [], []
    patient_scores = defaultdict(list)
    patient_truth = {}
    manager = (
        ThreadPoolExecutor(max_workers=prefetch) if prefetch else nullcontext(None)
    )
    with manager as executor:
        for batch in batches(dataset, range(len(dataset)), micro_batch, executor):
            logits, targets = forward_batch(model, batch, device)
            loss_sum += nn.functional.cross_entropy(
                logits, targets, reduction="sum"
            ).double()
            probability_batches.append(logits.softmax(dim=1))
            metadata.extend(
                (str(sample["patient_id"]), sample["slice_id"], int(sample["label"]))
                for sample in batch[1]
            )
    probabilities = torch.cat(probability_batches).cpu().numpy()
    for (pid, slice_id, truth), probability in zip(
        metadata, probabilities, strict=True
    ):
        patient_scores[pid].append(probability)
        if patient_truth.setdefault(pid, truth) != truth:
            raise ValueError("Mixed diagnostic labels for one patient.")
        slice_scores.append(
            {
                "patient_id": pid,
                "slice_id": slice_id,
                "label": truth,
                "probability": probability.tolist(),
            }
        )
    patient_rows = [
        {
            "patient_id": pid,
            "label": patient_truth[pid],
            "probability": np.mean(patient_scores[pid], axis=0).tolist(),
        }
        for pid in sorted(patient_scores)
    ]
    return {
        "loss": loss_sum.item() / len(dataset),
        "metrics": classification_metrics(patient_rows),
        "slice_metrics": classification_metrics(slice_scores),
        "predictions": patient_rows,
        "slices": slice_scores,
    }


def classification_metrics(rows):
    labels = np.asarray([row["label"] for row in rows])
    scores = np.asarray([row["probability"] for row in rows])
    prediction = scores.argmax(axis=1)
    results = scores_by_patient(labels, prediction)
    return {
        **results,
        "correct": int(np.count_nonzero(labels == prediction)),
        "count": len(labels),
    }


def patient_bootstrap(truth, predictions, seed=42, replicates=5000):
    """Reference class-stratified patient resampling, shared by all compared models."""
    strata = [np.flatnonzero(truth == label) for label in range(3)]
    if not all(len(indices) for indices in strata):
        raise ValueError("Patient bootstrap requires all three classes.")
    rng = np.random.default_rng(seed)
    distributions = {model: np.empty(replicates) for model in predictions}
    for start in range(0, replicates, 256):
        count = min(256, replicates - start)
        draws = np.concatenate(
            [rng.choice(group, (count, len(group)), replace=True) for group in strata],
            axis=1,
        )
        offsets = np.arange(count)[:, None] * 9
        for model, predicted in predictions.items():
            codes = 3 * truth + predicted
            cells = np.bincount(
                (codes[draws] + offsets).ravel(), minlength=count * 9
            ).reshape(count, 3, 3)
            correct = np.diagonal(cells, axis1=1, axis2=2)
            denominator = cells.sum(axis=1) + cells.sum(axis=2)
            distributions[model][start : start + count] = (
                2 * correct / denominator
            ).mean(axis=1)
    return distributions


def save_checkpoint(model, path):
    temporary = path.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary)
    os.replace(temporary, path)


def fit(model_id, seed, fold, train_rows, val_rows, epochs, args, folder, device):
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "result.json"
    checkpoint = folder / "selected.pt"
    if result_path.is_file() and checkpoint.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("checkpoint_sha256") != sha256(checkpoint):
            raise ValueError(f"Checkpoint digest mismatch in {folder}.")
        return result
    model = initialized_model(model_id, seed, fold, device)
    optimizer = optimizer_for(model)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00001
    )
    training_history, best_score = [], -1.0
    validation = (
        dataset_for(args.dev_cache, val_rows, model_id, args.size, seed, fold)
        if val_rows
        else None
    )
    for epoch in range(epochs):
        start = perf_counter()
        training = dataset_for(
            args.dev_cache, train_rows, model_id, args.size, seed, fold, epoch
        )
        order = list(range(len(training)))
        random.Random(upstream_seed(seed, "sample_order", fold, epoch)).shuffle(order)
        training_loss = train_epoch(
            model,
            training,
            optimizer,
            device,
            order,
            args.micro_batch,
            args.effective_batch,
            args.prefetch,
            args.progress_interval,
        )
        result = {
            "epoch": epoch + 1,
            "train_loss": training_loss,
            "lr": optimizer.param_groups[0]["lr"],
        }
        if validation is not None:
            measured = evaluate(
                model, validation, device, args.micro_batch, args.prefetch
            )
            score = measured["metrics"]["macro_f1"]
            result.update(val_loss=measured["loss"], val_macro_f1=score)
            if score > best_score:
                best_score, selected = score, epoch + 1
                save_checkpoint(model, checkpoint)
                save_json(
                    folder / "validation_predictions.json", measured["predictions"]
                )
        else:
            selected = epoch + 1
            save_checkpoint(model, checkpoint)
        schedule.step()
        result["seconds"] = perf_counter() - start
        training_history.append(result)
        save_json(folder / "progress.json", training_history)
        val_text = (
            f"; val F1 {result['val_macro_f1']:.3f}" if validation is not None else ""
        )
        print(
            f"{model_id} seed {seed} {fold} epoch {epoch + 1}/{epochs}: train {training_loss:.3f}{val_text} ({result['seconds']:.1f}s)",
            flush=True,
        )
    summary = {
        "model": model_id,
        "seed": seed,
        "fold": fold,
        "epochs": epochs,
        "selected_epoch": selected,
        "history": training_history,
        "checkpoint_sha256": sha256(checkpoint),
    }
    if validation is not None:
        summary["best_val_macro_f1"] = best_score
    save_json(result_path, summary)
    return summary


def folds_for(rows, fold):
    development = [row for row in rows if row["split"] == "development"]
    validation = [row for row in development if row["fold"] == fold]
    training = [row for row in development if row["fold"] != fold]
    if {row["patient_id"] for row in training} & {
        row["patient_id"] for row in validation
    }:
        raise ValueError("Patient overlap in development fold.")
    return training, validation


def development(args, rows, device):
    for seed in args.seeds:
        for fold in FOLDS:
            train_rows, val_rows = folds_for(rows, fold)
            for model_id in args.models:
                folder = args.run / "development" / str(seed) / fold / model_id
                fit(
                    model_id,
                    seed,
                    fold,
                    train_rows,
                    val_rows,
                    args.epochs,
                    args,
                    folder,
                    device,
                )


def summarize_development(args, rows):
    expected_patients = {
        row["patient_id"] for row in rows if row["split"] == "development"
    }
    summary = {}
    for folder in sorted((args.run / "development").glob("*/*/*/result.json")):
        result = json.loads(folder.read_text(encoding="utf-8"))
        key = f"{result['model']}_seed{result['seed']}"
        group = summary.setdefault(key, {"fits": [], "predictions": []})
        group["fits"].append(result)
        group["predictions"].extend(
            json.loads(
                (folder.parent / "validation_predictions.json").read_text(
                    encoding="utf-8"
                )
            )
        )
    for group in summary.values():
        ids = [row["patient_id"] for row in group["predictions"]]
        group["complete_five_folds"] = (
            len(ids) == len(set(ids)) and set(ids) == expected_patients
        )
        if group["complete_five_folds"]:
            group["pooled_oof"] = classification_metrics(group["predictions"])
    durations = [
        fit["selected_epoch"]
        for record in summary.values()
        if record["complete_five_folds"]
        for fit in record["fits"]
    ]
    return summary, math.ceil(np.median(durations)) if durations else None


def final_train(args, rows, device, summary):
    duration = summary["selected_final_epochs"]
    if duration is None:
        raise ValueError(
            "Complete at least one five-fold development arm before final training."
        )
    train_rows = [row for row in rows if row["split"] == "development"]
    for model_id in args.models:
        folder = args.run / "final" / model_id
        result = fit(
            model_id,
            args.seeds[0],
            "final",
            train_rows,
            [],
            duration,
            args,
            folder,
            device,
        )
        destination = args.run / "final" / f"{model_id}.pt"
        if not destination.exists():
            destination.write_bytes((folder / "selected.pt").read_bytes())
        if sha256(destination) != result["checkpoint_sha256"]:
            raise ValueError("Final checkpoint copy differs from the fitted weights.")
        summary.setdefault("final", {})[model_id] = result
        save_json(args.run / "summary.json", summary)


def final_test(args, rows, device, summary):
    if not all(model_id in summary.get("final", {}) for model_id in args.models):
        raise ValueError(
            "Freeze all requested final models before opening the test cache."
        )
    test_rows = [row for row in rows if row["split"] == "test"]
    results = {}
    for model_id in args.models:
        result = summary["final"][model_id]
        checkpoint = args.run / "final" / f"{model_id}.pt"
        if sha256(checkpoint) != result["checkpoint_sha256"]:
            raise ValueError(f"Final {model_id} weights changed.")
        model = initialized_model(model_id, result["seed"], "final", device)
        model.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)
        )
        test = dataset_for(
            args.test_cache, test_rows, model_id, args.size, result["seed"], "final"
        )
        evaluated = evaluate(model, test, device, args.micro_batch, args.prefetch)
        save_json(args.run / "test" / f"{model_id}_predictions.json", evaluated)
        results[model_id] = {
            key: value
            for key, value in evaluated.items()
            if key not in ("predictions", "slices")
        }
        print(
            f"Test {model_id}: {evaluated['metrics']['correct']}/47, macro F1 {evaluated['metrics']['macro_f1']:.3f}",
            flush=True,
        )
    summary["test"] = results
    aligned, predictions = None, {}
    for model in results:
        records = json.loads(
            (args.run / "test" / f"{model}_predictions.json").read_text()
        )["predictions"]
        keys = [(row["patient_id"], row["label"]) for row in records]
        if aligned is None:
            aligned = keys
        elif keys != aligned:
            raise ValueError("Unpaired test predictions.")
        predictions[model] = np.array([row["probability"] for row in records]).argmax(1)
    truth = np.array([label for _, label in aligned])
    distributions = patient_bootstrap(truth, predictions)
    for model, samples in distributions.items():
        results[model]["macro_f1_ci95"] = np.percentile(samples, (2.5, 97.5)).tolist()
    contrasts = {}
    for left, right in (("A1", "B1"), ("A2", "B2"), ("A1", "A2"), ("B1", "B2")):
        if {left, right} <= set(results):
            contrasts[f"{right}_minus_{left}"] = {
                "macro_f1_difference": results[right]["metrics"]["macro_f1"]
                - results[left]["metrics"]["macro_f1"],
                "paired_ci95": np.percentile(
                    distributions[right] - distributions[left], (2.5, 97.5)
                ).tolist(),
            }
    summary["test_contrasts"] = contrasts
    save_json(args.run / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "runs/peer_protocol/splits/local_manifest.csv",
    )
    parser.add_argument(
        "--dev-cache", type=Path, default=ROOT / "data/peer_protocol_cache"
    )
    parser.add_argument(
        "--test-cache", type=Path, default=ROOT / "data/peer_protocol_cache"
    )
    parser.add_argument("--run", type=Path, default=ROOT / "runs/peer_protocol")
    parser.add_argument(
        "--stage", choices=("development", "final", "test", "summarize"), required=True
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        help="Defaults to B1 for repeated development and all four models for final/test.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="Defaults to 42 and 43 for development, and 42 for the other stages.",
    )
    parser.add_argument(
        "--epochs", type=int, default=1, help="Short replication budget in the report."
    )
    parser.add_argument(
        "--size",
        type=int,
        default=0,
        help="0 preserves native shapes; positive values are an explicit adaptation.",
    )
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--prefetch",
        type=int,
        default=0,
        help="Number of workers preparing ordered sample tensors.",
    )
    parser.add_argument("--progress-interval", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.models is None:
        args.models = ["B1"] if args.stage == "development" else list(MODELS)
    if args.seeds is None:
        args.seeds = [42, 43] if args.stage == "development" else [42]
    if args.size == 0:
        args.size = None
    if min(args.epochs, args.micro_batch, args.effective_batch, args.threads) < 1:
        parser.error("Epochs, batch sizes and thread count must be positive.")
    torch.set_num_threads(args.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    reference_source()
    rows = load_manifest(args.manifest)
    args.run.mkdir(parents=True, exist_ok=True)
    protocol = {
        "manifest_sha256": sha256(args.manifest),
        "image_size": args.size,
        "reference_commit": REFERENCE,
        "models": args.models,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "micro_batch": args.micro_batch,
        "effective_batch": args.effective_batch,
        "device": str(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "deterministic_warn_only": device.type == "cuda",
    }
    path = args.run / "summary.json"
    summary = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file()
        else {"protocol": protocol}
    )
    for field in ("manifest_sha256", "image_size", "micro_batch", "effective_batch"):
        if summary["protocol"][field] != protocol[field]:
            raise ValueError(f"Run protocol changed: {field}.")
    if args.stage == "development" and summary["protocol"]["epochs"] != args.epochs:
        raise ValueError("Development epoch budget changed within the same run.")
    summary["protocol"]["models"] = sorted(
        set(summary["protocol"]["models"]) | set(args.models)
    )
    summary["protocol"]["seeds"] = sorted(
        set(summary["protocol"]["seeds"]) | set(args.seeds)
    )
    save_json(path, summary)
    if args.stage == "development":
        development(args, rows, device)
    if args.stage in ("development", "summarize", "final"):
        summary["development"], summary["selected_final_epochs"] = (
            summarize_development(args, rows)
        )
        save_json(path, summary)
    if args.stage == "final":
        final_train(args, rows, device, summary)
    if args.stage == "test":
        final_test(args, rows, device, summary)


if __name__ == "__main__":
    main()
