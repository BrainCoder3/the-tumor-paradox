"""Compare fully trainable random and ImageNet MobileNetV3 on the reconstructed cohort."""

import argparse
import json
import math
import os
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

from peer_protocol_data import PeerDataset
from peer_protocol_train import (
    ROOT,
    FOLDS,
    choose_device,
    classification_metrics,
    evaluate,
    folds_for,
    load_manifest,
    optimizer_for,
    save_checkpoint,
    save_json,
    sha256,
    train_epoch,
    upstream_seed,
)


WEIGHT_SHA = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
CONDITIONS = ("random", "imagenet")


class MobileNetMRI(nn.Module):
    def __init__(self, initialization, weights, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.network = mobilenet_v3_small(weights=None)
        if initialization == "imagenet":
            self.network.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
        torch.manual_seed(seed)
        self.network.classifier[-1] = nn.Linear(
            self.network.classifier[-1].in_features, 3
        )
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )

    def forward(self, image):
        # Both conditions receive the same bounded grayscale mapping.
        grayscale = (image.clamp(-3, 3) + 3) / 6
        return self.network(
            ((grayscale - self.mean) / self.std).contiguous(
                memory_format=torch.channels_last
            )
        )


def new_model(initialization, args, fold, device):
    seed = upstream_seed(args.seed, "initialization", fold)
    return MobileNetMRI(initialization, args.weights, seed).to(
        device=device, memory_format=torch.channels_last
    )


def dataset(cache, rows, args, fold, epoch=None):
    return PeerDataset(
        cache,
        rows,
        view=args.view,
        size=args.size,
        training=epoch is not None,
        seed=args.seed,
        fold=fold,
        epoch=epoch or 0,
        classification_only=True,
    )


def fit(initialization, fold, train_rows, val_rows, epochs, args, folder, device):
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "selected.pt"
    result_path = folder / "result.json"
    if result_path.is_file() and checkpoint.is_file():
        result = json.loads(result_path.read_text())
        if sha256(checkpoint) != result["checkpoint_sha256"]:
            raise ValueError("Saved MobileNet checkpoint digest differs.")
        return result
    model = new_model(initialization, args, fold, device)
    optimizer = optimizer_for(model)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00001
    )
    validation = dataset(args.dev_cache, val_rows, args, fold) if val_rows else None
    history, best_score = [], -1.0
    for epoch in range(epochs):
        started = perf_counter()
        training = dataset(args.dev_cache, train_rows, args, fold, epoch)
        order = list(range(len(training)))
        random.Random(upstream_seed(args.seed, "sample_order", fold, epoch)).shuffle(
            order
        )
        train_loss = train_epoch(
            model,
            training,
            optimizer,
            device,
            order,
            args.micro_batch,
            args.effective_batch,
            args.prefetch,
        )
        entry = {"epoch": epoch + 1, "train_loss": train_loss}
        if validation is not None:
            measured = evaluate(
                model, validation, device, args.micro_batch, args.prefetch
            )
            score = measured["metrics"]["macro_f1"]
            entry.update(val_macro_f1=score, val_loss=measured["loss"])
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
        entry["seconds"] = perf_counter() - started
        history.append(entry)
        save_json(folder / "progress.json", history)
        val_text = (
            f", val F1 {entry['val_macro_f1']:.3f}" if validation is not None else ""
        )
        print(
            f"MobileNet {initialization} {fold} {epoch + 1}/{epochs}: loss {train_loss:.3f}{val_text} ({entry['seconds']:.1f}s)",
            flush=True,
        )
    result = {
        "initialization": initialization,
        "fold": fold,
        "selected_epoch": selected,
        "history": history,
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "checkpoint_sha256": sha256(checkpoint),
    }
    if validation is not None:
        result["best_val_macro_f1"] = best_score
    save_json(result_path, result)
    return result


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
    parser.add_argument(
        "--run", type=Path, default=ROOT / "runs/peer_protocol/transfer"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=ROOT / ".venv/weights/mobilenet_v3_small-047dcff4.pth",
    )
    parser.add_argument(
        "--stage", choices=("development", "final", "test"), required=True
    )
    parser.add_argument("--folds", nargs="+", choices=FOLDS, default=["fold_1"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--view", choices=("whole", "roi"), default="roi")
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--prefetch", type=int, default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if sha256(args.weights) != WEIGHT_SHA:
        raise ValueError("Unexpected official ImageNet weight fingerprint.")
    torch.set_num_threads(args.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    rows = load_manifest(args.manifest)
    args.run.mkdir(parents=True, exist_ok=True)
    protocol = {
        "manifest_sha256": sha256(args.manifest),
        "size": args.size,
        "view": args.view,
        "all_layers_trainable": True,
        "seed": args.seed,
        "epochs": args.epochs,
        "folds": args.folds,
        "device": str(device),
        "official_weight_sha256": WEIGHT_SHA,
        "micro_batch": args.micro_batch,
        "effective_batch": args.effective_batch,
    }
    path = args.run / "summary.json"
    summary = json.loads(path.read_text()) if path.is_file() else {"protocol": protocol}
    comparable = {
        key: value
        for key, value in protocol.items()
        if key != "device" or args.stage != "test"
    }
    if any(summary["protocol"].get(key) != value for key, value in comparable.items()):
        raise ValueError("The transfer run configuration changed.")
    if args.stage == "development":
        dev = {}
        for initialization in CONDITIONS:
            history, predictions = [], []
            for fold in args.folds:
                training, validation = folds_for(rows, fold)
                folder = args.run / "development" / fold / initialization
                history.append(
                    fit(
                        initialization,
                        fold,
                        training,
                        validation,
                        args.epochs,
                        args,
                        folder,
                        device,
                    )
                )
                predictions.extend(
                    json.loads((folder / "validation_predictions.json").read_text())
                )
            dev[initialization] = {
                "fits": history,
                "out_of_fold": classification_metrics(predictions),
                "full_five_folds": set(args.folds) == set(FOLDS),
            }
        summary["development"] = dev
        summary["final_epochs"] = math.ceil(
            np.median(
                [
                    fit_result["selected_epoch"]
                    for group in dev.values()
                    for fit_result in group["fits"]
                ]
            )
        )
        save_json(path, summary)
    elif args.stage == "final":
        if "development" not in summary:
            raise ValueError("Finish the paired development study first.")
        training = [row for row in rows if row["split"] == "development"]
        summary["final"] = {
            initialization: fit(
                initialization,
                "final",
                training,
                [],
                summary["final_epochs"],
                args,
                args.run / "final" / initialization,
                device,
            )
            for initialization in CONDITIONS
        }
        save_json(path, summary)
    else:
        if set(summary.get("final", {})) != set(CONDITIONS):
            raise ValueError(
                "Both final checkpoints must be frozen before test evaluation."
            )
        test_rows = [row for row in rows if row["split"] == "test"]
        results = {}
        for initialization in CONDITIONS:
            checkpoint = args.run / "final" / initialization / "selected.pt"
            if summary["final"][initialization]["checkpoint_sha256"] != sha256(
                checkpoint
            ):
                raise ValueError("Final MobileNet checkpoint has changed.")
            model = new_model(initialization, args, "final", device)
            model.load_state_dict(
                torch.load(checkpoint, map_location=device, weights_only=True)
            )
            measured = evaluate(
                model,
                dataset(args.test_cache, test_rows, args, "final"),
                device,
                args.micro_batch,
                args.prefetch,
            )
            save_json(
                args.run / "test" / f"{initialization}_predictions.json", measured
            )
            results[initialization] = {
                key: value
                for key, value in measured.items()
                if key not in ("slices", "predictions")
            }
        summary["test"] = results
        summary["test_device"] = str(device)
        save_json(path, summary)


if __name__ == "__main__":
    main()
