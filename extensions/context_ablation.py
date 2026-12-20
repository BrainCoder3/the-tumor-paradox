"""Train the reference CNN with and without visible intratumoral intensities.

The upstream checkout is imported in place. This experiment uses the local
patient manifest and a short, fixed-resolution adaptation of the reference
architecture. It is independent of the reference team's historical results.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from train import paired_bootstrap, read_splits, scores_by_patient


ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream_reference"
PINNED_COMMIT = "d5f78fa23fb979fa6ba0c45da445d6675b79c539"
POOLING = ("A1", "A2")
CONDITIONS = ("visible", "hidden")


def upstream_factory():
    commit = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != PINNED_COMMIT:
        raise ValueError(f"Expected reference commit {PINNED_COMMIT}; found {commit}.")
    sys.path.insert(0, str(UPSTREAM))
    from src.models import build_model
    from src.data.loader import CLASS_NAMES

    if list(CLASS_NAMES) != [1, 2, 3]:
        raise ValueError("The original reference class order changed.")
    return build_model


def make_inputs(images, masks, rows, size):
    """Use identical non-tumor normalization in both views before downsampling."""
    indices = [int(row["index"]) for row in rows]
    original = np.asarray(images[indices], dtype=np.float32)
    tumor = np.asarray(masks[indices], dtype=bool)
    foreground = original > 0
    context = foreground & ~tumor
    counts = context.sum(axis=(1, 2), keepdims=True)
    if np.any(counts < 2) or not tumor.any(axis=(1, 2)).all():
        raise ValueError("Unexpected empty lesion or non-tumor foreground.")
    means = (original * context).sum(axis=(1, 2), keepdims=True, dtype=np.float64) / counts
    centered = original - means
    variance = (centered**2 * context).sum(axis=(1, 2), keepdims=True) / counts
    if np.any(variance <= 0):
        raise ValueError("Unexpected constant non-tumor context.")
    visible = np.where(foreground, centered / np.sqrt(variance), 0).astype(np.float32)
    hidden = np.where(tumor, 0, visible).astype(np.float32)
    if not np.array_equal(visible[~tumor], hidden[~tumor]) or np.any(hidden[tumor]):
        raise AssertionError("Masking changed pixels outside the lesion.")
    outputs = {}
    for condition, view in (("visible", visible), ("hidden", hidden)):
        tensor = torch.from_numpy(view).unsqueeze(1)
        outputs[condition] = F.interpolate(tensor, (size, size), mode="area")
    labels = torch.tensor([int(row["label"]) for row in rows])
    return {condition: TensorDataset(tensor, labels) for condition, tensor in outputs.items()}


def aggregate(probabilities, rows):
    by_patient = {}
    for row, probability in zip(rows, probabilities, strict=True):
        pid = row["patient_id"]
        label = int(row["label"])
        recorded_label, values = by_patient.setdefault(pid, (label, []))
        if recorded_label != label:
            raise ValueError("Patient label mismatch.")
        values.append(probability)
    patients = sorted(by_patient)
    truth = np.asarray([by_patient[pid][0] for pid in patients])
    scores = np.asarray([np.mean(by_patient[pid][1], axis=0) for pid in patients])
    return patients, truth, scores


def epoch(model, dataset, rows, batch_size, optimizer=None, seed=None):
    training = optimizer is not None
    model.train(training)
    generator = torch.Generator().manual_seed(seed) if training else None
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=training, generator=generator)
    loss_function = nn.CrossEntropyLoss()
    loss_sum = 0.0
    probability_batches = []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            logits = model(images.contiguous(memory_format=torch.channels_last))
            loss = loss_function(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            else:
                probability_batches.append(logits.softmax(dim=1).numpy())
            loss_sum += loss.item() * len(labels)
    result = {"loss": loss_sum / len(dataset)}
    if not training:
        patients, truth, scores = aggregate(np.concatenate(probability_batches), rows)
        result.update(scores_by_patient(truth, scores.argmax(axis=1)))
        result.update(patients=patients, labels=truth.tolist(), probabilities=scores.tolist())
    return result


def optimizer_for(model):
    # Match the reference's decay policy for convolution and linear weights.
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (decay if name.endswith("weight") and parameter.ndim > 1 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
            {"params": no_decay, "weight_decay": 0},
        ],
        lr=0.0003,
    )


def fit(build_model, model_id, condition, prepared, splits, args):
    name = f"{model_id}_{condition}"
    torch.manual_seed(args.seed)
    model = build_model(model_id).to(memory_format=torch.channels_last)
    optimizer = optimizer_for(model)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00001)
    history, best = [], -1.0
    started = perf_counter()
    for number in range(1, args.epochs + 1):
        training = epoch(
            model,
            prepared["train"][condition],
            splits["train"],
            args.batch_size,
            optimizer,
            args.seed + number,
        )
        validation = epoch(model, prepared["val"][condition], splits["val"], args.batch_size)
        row = {
            "epoch": number,
            "train_loss": training["loss"],
            "val_loss": validation["loss"],
            "val_macro_f1": validation["macro_f1"],
        }
        history.append(row)
        if validation["macro_f1"] > best:
            best = validation["macro_f1"]
            best_epoch = number
            torch.save(model.state_dict(), args.run / f"{name}.pt")
        schedule.step()
        print(
            f"{name} {number}/{args.epochs}: train {training['loss']:.3f}, "
            f"validation F1 {validation['macro_f1']:.3f}",
            flush=True,
        )
    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--run", type=Path, default=ROOT / "runs/enhancements/context_ablation")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.epochs <= 0 or args.size <= 8:
        parser.error("Use positive epochs and an image size of at least 9.")
    args.run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    build_model = upstream_factory()
    manifest = args.prepared / "manifest.csv"
    splits = read_splits(manifest)
    images = np.load(args.prepared / "full.npy", mmap_mode="r", allow_pickle=False)
    masks = np.load(args.prepared / "masks.npy", mmap_mode="r", allow_pickle=False)
    prepared = {
        name: make_inputs(images, masks, splits[name], args.size) for name in ("train", "val")
    }
    models = {}
    for model_id in POOLING:
        for condition in CONDITIONS:
            models[f"{model_id}_{condition}"] = fit(
                build_model, model_id, condition, prepared, splits, args
            )
            (args.run / "training_progress.json").write_text(
                json.dumps(models, indent=2), encoding="utf-8"
            )

    # All decisions are now frozen. The test images enter the extension only here.
    test = make_inputs(images, masks, splits["test"], args.size)
    evaluations = {}
    for model_id in POOLING:
        for condition in CONDITIONS:
            name = f"{model_id}_{condition}"
            model = build_model(model_id).to(memory_format=torch.channels_last)
            checkpoint = args.run / f"{name}.pt"
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
            evaluations[name] = epoch(model, test[condition], splits["test"], args.batch_size)
            models[name]["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    reference = evaluations["A1_visible"]
    truth = np.asarray(reference["labels"])
    contrasts = {}
    with (args.run / "patient_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["patient_id", "label", "variant", "prediction", "p0", "p1", "p2"])
        for name, evaluation in evaluations.items():
            if (
                evaluation["patients"] != reference["patients"]
                or evaluation["labels"] != reference["labels"]
            ):
                raise ValueError("Patient coverage differs between conditions.")
            probabilities = np.asarray(evaluation["probabilities"])
            for pid, label, probability in zip(
                reference["patients"], truth, probabilities, strict=True
            ):
                writer.writerow([pid, label, name, int(probability.argmax()), *probability])
            models[name]["test"] = {
                key: value
                for key, value in evaluation.items()
                if key not in {"patients", "labels", "probabilities"}
            }
    for model_id in POOLING:
        visible, hidden = (
            np.asarray(evaluations[f"{model_id}_{kind}"]["probabilities"]).argmax(axis=1)
            for kind in CONDITIONS
        )
        contrasts[model_id] = {
            "hidden_minus_visible_macro_f1": (
                models[f"{model_id}_hidden"]["test"]["macro_f1"]
                - models[f"{model_id}_visible"]["test"]["macro_f1"]
            ),
            "paired_95_ci": paired_bootstrap(truth, visible, hidden, args.seed),
        }
    result = {
        "upstream_commit": PINNED_COMMIT,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "epochs": args.epochs,
        "size": args.size,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "torch": torch.__version__,
        "threads": args.threads,
        "models": models,
        "contrasts": contrasts,
        "test_patients": len(truth),
        "test_slices": len(splits["test"]),
        "normalization": "prepared uint8; nonzero non-tumor mean/SD; zero lesion in hidden; area resize",
        "scope": "secondary exploratory comparison; local patient split; prior test scores known",
    }
    (args.run / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps({name: round(model["test"]["macro_f1"], 4) for name, model in models.items()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
