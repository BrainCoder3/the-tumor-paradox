"""Train a MobileNetV3-Small linear head, then unfreeze its final feature blocks."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from data import CLASS_NAMES, IMAGE_SIZE
from train import get_device, read_splits, scores_by_patient
from transfer_learning import (
    FROZEN_MODULES,
    WEIGHT_HASH,
    WEIGHTS,
    EncodedSlices,
    encode,
    epoch,
    evaluate_arms,
    model_parts,
)


@torch.no_grad()
def pool_features(tail, encoded, batch_size, device):
    """The linear probe keeps all feature weights and BatchNorm statistics fixed."""
    backbone = tail[:2].eval()
    pooled = []
    for features, _, _ in DataLoader(encoded, batch_size=batch_size):
        pooled.append(backbone(features.to(device)).cpu())
    return EncodedSlices(torch.cat(pooled), encoded)


def run_stage(name, model, datasets, optimizer, epochs, args, device):
    train_loader = DataLoader(
        datasets["train"],
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(datasets["val"], batch_size=args.batch_size)
    criterion = nn.CrossEntropyLoss()
    best_score = -1.0
    history = []
    for number in range(1, epochs + 1):
        started = perf_counter()
        train_loss, _ = epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val = epoch(model, val_loader, criterion, device)
        scores = scores_by_patient(val["label"], np.argmax(val["probability"], axis=1))
        score = float(scores["macro_f1"])
        history.append(
            {
                "epoch": number,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": score,
                "seconds": perf_counter() - started,
            }
        )
        print(
            f"{name} {number}/{epochs} | loss {train_loss:.4f} | patient F1 {score:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_epoch = number
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        elif number - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_score,
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "learning_rates": [group["lr"] for group in optimizer.param_groups],
        "history": history,
    }


def fit(images, splits, args, device):
    pretrained = torch.load(args.weights, map_location="cpu", weights_only=True)
    encoder, tail = model_parts(args.seed, pretrained, device)
    encoded = {
        split: encode(encoder, images, splits[split], args.batch_size, device)
        for split in ("train", "val")
    }
    tail[0].requires_grad_(False)
    pooled = {
        split: pool_features(tail, dataset, args.batch_size, device)
        for split, dataset in encoded.items()
    }
    linear = tail[2:]
    probe = run_stage(
        "head",
        linear,
        pooled,
        torch.optim.AdamW(linear.parameters(), lr=0.003),
        args.head_epochs,
        args,
        device,
    )
    before = next(tail[0].parameters()).detach().cpu().clone()
    tail[0].requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [
            {"params": tail[0].parameters(), "lr": 0.0005},
            {"params": tail[-1].parameters(), "lr": 0.001},
        ]
    )
    tuned = run_stage("tune", tail, encoded, optimizer, args.epochs, args, device)
    if torch.equal(before, next(tail[0].parameters()).detach().cpu()):
        raise RuntimeError("The unfrozen backbone did not change.")
    torch.save(
        {"encoder": encoder.state_dict(), "tail": tail.state_dict()},
        args.run / "roi_imagenet.pt",
    )
    return {"head": probe, "fine_tuning": tuned}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--run", type=Path, default=Path("runs/progressive"))
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(".venv/weights") / WEIGHTS.url.split("/")[-1],
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--head-epochs", type=int, default=2)
    parser.add_argument(
        "--epochs", type=int, default=6, help="Maximum number of unfrozen epochs."
    )
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()
    if (
        min(args.head_epochs, args.epochs, args.batch_size, args.patience, args.threads)
        < 1
    ):
        parser.error(
            "Training budgets, patience, threads and batch size must be positive."
        )
    if args.run.exists():
        parser.error("Use a new output directory to preserve earlier experiments.")
    if (
        not args.weights.is_file()
        or hashlib.sha256(args.weights.read_bytes()).hexdigest() != WEIGHT_HASH
    ):
        parser.error(f"Expected verified ImageNet weights from {WEIGHTS.url}.")
    torch.set_num_threads(args.threads)
    device = get_device(args.device)
    manifest = args.prepared / "manifest.csv"
    splits = read_splits(manifest)
    roi = np.load(args.prepared / "roi.npy", mmap_mode="r", allow_pickle=False)
    if (
        roi.shape != (sum(map(len, splits.values())), IMAGE_SIZE, IMAGE_SIZE)
        or roi.dtype != np.uint8
    ):
        parser.error("ROI image shape or type differs from the prepared manifest.")
    args.run.mkdir(parents=True)
    shutil.copyfile(manifest, args.run / "manifest.csv")
    started = perf_counter()
    stages = fit(roi, splits, args, device)
    arms = [("roi_imagenet", "roi", "imagenet")]
    test = evaluate_arms(arms, {"roi": roi}, splits, args, device)
    report = {
        "architecture": "MobileNetV3 Small, ROI, progressive unfreezing",
        "class_names": CLASS_NAMES,
        "input_size": IMAGE_SIZE,
        "frozen_feature_modules": FROZEN_MODULES,
        "seed": args.seed,
        "device": str(device),
        "threads": args.threads,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "optimizer": "AdamW",
        "batch_size": args.batch_size,
        "head_epochs": args.head_epochs,
        "max_fine_tuning_epochs": args.epochs,
        "patience": args.patience,
        "selection": "First maximum validation patient macro F1 within each stage.",
        "imagenet_weights_sha256": WEIGHT_HASH,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(
            (args.run / "roi_imagenet.pt").read_bytes()
        ).hexdigest(),
        "stages": stages,
        "test": test,
        "seconds": perf_counter() - started,
    }
    (args.run / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    scores = test["arms"]["roi_imagenet"]
    print(
        f"Patient test F1 {scores['macro_f1']:.4f}, accuracy {scores['accuracy']:.2%}"
    )


if __name__ == "__main__":
    main()
