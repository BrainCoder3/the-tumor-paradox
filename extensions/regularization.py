"""Ablation factorielle entre dropout et augmentation d’intensité du CNN compact."""

import argparse
import csv
import json
import shutil
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import CLASS_NAMES, IMAGE_SIZE
from train import (
    CNN,
    Slices,
    get_device,
    paired_bootstrap,
    read_splits,
    run_epoch,
    scores_by_patient,
)


VIEWS = ("full", "roi")
POLICIES = {
    "baseline": (0.0, False),
    "dropout": (0.2, False),
    "augmentation": (0.0, True),
    "dropout_augmentation": (0.2, True),
}
AUGMENTATION_PROBABILITY = 0.30
CONTRAST_RANGE = (0.9, 1.1)
NOISE_SD_RANGE = (0.01, 0.05)


def make_model(seed, dropout, device):
    torch.manual_seed(seed)
    model = CNN()
    pooling, flatten, classifier = model.classifier
    model.classifier = nn.Sequential(pooling, flatten, nn.Dropout(dropout), classifier)
    return model.to(device=device, memory_format=torch.channels_last)


def augment_intensity(images, generator):
    """Contraste autour de la moyenne du premier plan et bruit gaussien."""
    foreground = images > 0
    shape = (len(images), 1, 1, 1)

    contrast_apply = (
        torch.rand(shape, device=images.device, generator=generator) < AUGMENTATION_PROBABILITY
    )
    contrast_factor = torch.rand(shape, device=images.device, generator=generator)
    contrast_factor = CONTRAST_RANGE[0] + (CONTRAST_RANGE[1] - CONTRAST_RANGE[0]) * contrast_factor
    contrast_factor = torch.where(contrast_apply, contrast_factor, 1.0)

    noise_apply = (
        torch.rand(shape, device=images.device, generator=generator) < AUGMENTATION_PROBABILITY
    )
    noise_sd = torch.rand(shape, device=images.device, generator=generator)
    noise_sd = NOISE_SD_RANGE[0] + (NOISE_SD_RANGE[1] - NOISE_SD_RANGE[0]) * noise_sd
    noise_sd = torch.where(noise_apply, noise_sd, 0.0)
    noise = torch.randn(images.shape, device=images.device, generator=generator, dtype=images.dtype)

    foreground_mean = images.sum((2, 3), keepdim=True) / foreground.sum(
        (2, 3), keepdim=True
    ).clamp_min(1)
    adjusted = foreground_mean + contrast_factor * (images - foreground_mean) + noise_sd * noise
    return torch.where(foreground, adjusted.clamp(0, 1), 0.0)


def train_epoch(model, loader, criterion, optimizer, device, augment, generator):
    model.train()
    total_loss = 0.0
    for images, labels, _ in loader:
        images = images.to(device=device, dtype=torch.float32).div_(255)
        if augment:
            images = augment_intensity(images, generator)
        images = images.contiguous(memory_format=torch.channels_last)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels.to(device))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fit(name, train, validation, policy, args, device):
    dropout, augment = POLICIES[policy]
    model = make_model(args.seed, dropout, device)
    train_loader = DataLoader(
        train,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(validation, batch_size=args.batch_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1000)
    best_score = -1.0
    history = []
    for step in range(1, args.epochs + 1):
        started = perf_counter()
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, augment, generator
        )
        val_loss, evaluation = run_epoch(model, val_loader, criterion, device)
        scores = scores_by_patient(
            evaluation["label"], np.argmax(evaluation["probability"], axis=1)
        )
        validation_f1 = scores["macro_f1"]
        duration = perf_counter() - started
        history.append(
            {
                "epoch": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": validation_f1,
                "val_accuracy": scores["accuracy"],
                "seconds": duration,
            }
        )
        if validation_f1 > best_score:
            best_score = validation_f1
            best_epoch = step
            best_evaluation = evaluation
            torch.save(model.state_dict(), args.run / f"{name}.pt")
        print(
            f"{name} {step}/{args.epochs} | train {train_loss:.3f} | val {val_loss:.3f} | F1 {validation_f1:.3f} | {duration:.1f} s",
            flush=True,
        )

    result = {
        "dropout": dropout,
        "augmentation": augment,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_score,
        "history": history,
    }
    return result, best_evaluation


def summarize(predictions, rows, seed, path):
    names = list(predictions)
    reference = predictions[names[0]]
    targets = np.asarray(reference["label"])
    classes = {}
    scores = {}
    for name, evaluation in predictions.items():
        if (
            evaluation["patients"] != reference["patients"]
            or evaluation["label"] != reference["label"]
        ):
            raise ValueError("Les bras doivent évaluer les mêmes patients dans le même ordre.")
        classes[name] = np.argmax(evaluation["probability"], axis=1)
        scores[name] = scores_by_patient(targets, classes[name])

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["patient_id", "label"]
            + [f"prediction_{name}" for name in names]
            + [f"p_{name}_{label}" for name in names for label in range(len(CLASS_NAMES))]
        )
        for i, patient in enumerate(reference["patients"]):
            writer.writerow(
                [
                    patient,
                    targets[i],
                    *[classes[name][i] for name in names],
                    *[p for name in names for p in predictions[name]["probability"][i]],
                ]
            )

    # Compare the regularization factors within each image view.
    policy_pairs = (
        ("dropout", "baseline"),
        ("augmentation", "baseline"),
        ("dropout_augmentation", "baseline"),
        ("dropout_augmentation", "augmentation"),
        ("dropout_augmentation", "dropout"),
    )
    pairs = [
        (f"{view}_{candidate}", f"{view}_{reference}")
        for view, (candidate, reference) in product(VIEWS, policy_pairs)
    ]
    contrasts = {}
    for candidate, baseline in pairs:
        contrasts[f"{candidate}_minus_{baseline}"] = {
            "delta_macro_f1": scores[candidate]["macro_f1"] - scores[baseline]["macro_f1"],
            "paired_patient_bootstrap_ci95": paired_bootstrap(
                targets, classes[baseline], classes[candidate], seed
            ),
        }
    return {"patients": len(targets), "slices": len(rows), "arms": scores, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--run", type=Path, default=Path("runs/enhancements/regularization"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.seed < 0:
        parser.error(
            "Les époques, les lots et les threads doivent être positifs, et la graine positive ou nulle."
        )
    if args.run.exists():
        parser.error(f"{args.run} existe déjà. Indique un nouveau dossier avec --run.")

    torch.set_num_threads(args.threads)
    device = get_device(args.device)
    manifest = args.prepared / "manifest.csv"
    splits = read_splits(manifest)
    images = {
        view: np.load(args.prepared / f"{view}.npy", mmap_mode="r", allow_pickle=False)
        for view in VIEWS
    }
    expected_shape = (sum(map(len, splits.values())), IMAGE_SIZE, IMAGE_SIZE)
    if any(value.shape != expected_shape or value.dtype != np.uint8 for value in images.values()):
        parser.error("Les données préparées sont incompatibles avec le manifeste.")

    args.run.mkdir(parents=True)
    shutil.copyfile(manifest, args.run / "manifest.csv")
    result = {
        "status": "training",
        "class_names": CLASS_NAMES,
        "architecture": "compact CNN; dropout after global pooling and flatten",
        "input_size": IMAGE_SIZE,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "threads": args.threads,
        "device": str(device),
        "torch": torch.__version__,
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "weight_decay": 0.01,
        "augmentation": {
            "training_only": True,
            "foreground_only": True,
            "operation_probability": AUGMENTATION_PROBABILITY,
            "contrast_factor": CONTRAST_RANGE,
            "gaussian_sd": NOISE_SD_RANGE,
            "geometry": "none",
            "seed": args.seed + 1000,
            "shared_draws": "same ordered slices and epoch sequence per arm",
        },
        "checkpoint_selection": "maximum validation patient macro F1; earliest epoch at ties",
        "checkpoint_policy_selection": "maximum best validation patient macro F1 per view; policy order breaks ties",
        "test_scope": "secondary evaluation on the previously examined holdout, conditional on a single seed and split",
        "checkpoints": {},
        "validation": None,
        "test": None,
    }
    save_json(args.run / "metrics.json", result)
    validation_predictions = {}
    for view in VIEWS:
        train = Slices(images[view], splits["train"])
        validation = Slices(images[view], splits["val"])
        for policy in POLICIES:
            name = f"{view}_{policy}"
            result["checkpoints"][name], validation_predictions[name] = fit(
                name, train, validation, policy, args, device
            )
            save_json(args.run / "metrics.json", result)

    result["validation"] = summarize(
        validation_predictions,
        splits["val"],
        args.seed,
        args.run / "validation_patient_predictions.csv",
    )
    result["selected_variants_by_validation"] = {
        view: max(
            (f"{view}_{policy}" for policy in POLICIES),
            key=lambda name: result["checkpoints"][name]["best_val_macro_f1"],
        )
        for view in VIEWS
    }
    result["status"] = "development_complete"
    save_json(args.run / "metrics.json", result)

    if not args.validation_only:
        print("Tous les points de contrôle sont gelés. Évaluation secondaire du test.", flush=True)
        test_predictions = {}
        for view in VIEWS:
            test = Slices(images[view], splits["test"])
            for policy, (dropout, _) in POLICIES.items():
                name = f"{view}_{policy}"
                model = make_model(args.seed, dropout, device)
                model.load_state_dict(
                    torch.load(args.run / f"{name}.pt", map_location=device, weights_only=True)
                )
                _, test_predictions[name] = run_epoch(
                    model,
                    DataLoader(test, batch_size=args.batch_size),
                    nn.CrossEntropyLoss(),
                    device,
                )
        result["test"] = summarize(
            test_predictions, splits["test"], args.seed, args.run / "test_patient_predictions.csv"
        )
        result["status"] = "complete"
        save_json(args.run / "metrics.json", result)
    print(f"Résultats enregistrés dans {args.run}", flush=True)


if __name__ == "__main__":
    main()
