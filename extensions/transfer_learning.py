"""Comparer l’initialisation ImageNet et aléatoire avec le même MobileNetV3 Small."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from data import CLASS_NAMES, IMAGE_SIZE
from train import Slices, get_device, paired_bootstrap, read_splits, scores_by_patient


FROZEN_MODULES = 9
VIEWS = ("full", "roi")
INITIALIZATIONS = ("random", "imagenet")
WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
WEIGHT_HASH = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"


class EncodedSlices(Dataset):
    def __init__(self, features, source):
        self.features = features
        self.labels = source.labels
        self.patients = source.patients

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.features[index], self.labels[index], self.patients[index]


def model_parts(seed, pretrained, device):
    torch.manual_seed(seed)
    model = mobilenet_v3_small(weights=None)
    if pretrained is not None:
        model.load_state_dict(pretrained)
    encoder = model.features[:FROZEN_MODULES].requires_grad_(False).eval()

    torch.manual_seed(seed)
    head = nn.Linear(model.classifier[0].in_features, len(CLASS_NAMES))
    tail = nn.Sequential(model.features[FROZEN_MODULES:], model.avgpool, nn.Flatten(1), head)
    return tuple(
        part.to(device=device, memory_format=torch.channels_last) for part in (encoder, tail)
    )


@torch.no_grad()
def encode(encoder, images, rows, batch_size, device):
    # Cache the frozen encoder outputs, including the fixed BatchNorm statistics.
    source = Slices(images, rows)
    transform = WEIGHTS.transforms()
    mean = torch.tensor(transform.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(transform.std, device=device).view(1, 3, 1, 1)
    parts = []
    for pixels, _, _ in DataLoader(source, batch_size=batch_size):
        grayscale = pixels.to(device=device, dtype=torch.float32).div_(255)
        inputs = ((grayscale - mean) / std).contiguous(memory_format=torch.channels_last)
        parts.append(encoder(inputs).cpu())
    return EncodedSlices(torch.cat(parts), source)


def epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    true_labels, by_patient = {}, defaultdict(list)
    with torch.set_grad_enabled(training):
        for features, labels, patient_ids in loader:
            features = features.to(device=device, memory_format=torch.channels_last)
            logits = model(features)
            loss = criterion(logits, labels.to(device))
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            else:
                probabilities = logits.softmax(dim=1).cpu().numpy()
                for patient, label, probability in zip(patient_ids, labels.tolist(), probabilities):
                    true_labels[patient] = label
                    by_patient[patient].append(probability)
            total_loss += loss.item() * len(labels)
    patients = sorted(by_patient)
    prediction = {
        "patients": patients,
        "label": [true_labels[patient] for patient in patients],
        "probability": [np.mean(by_patient[patient], axis=0) for patient in patients],
    }
    return total_loss / len(loader.dataset), prediction


def fit_arm(name, images, splits, pretrained, args, device):
    encoder, tail = model_parts(args.seed, pretrained, device)
    first_weight = next(tail[0].parameters()).detach().cpu().clone()
    started = perf_counter()
    train = encode(encoder, images, splits["train"], args.batch_size, device)
    validation = encode(encoder, images, splits["val"], args.batch_size, device)
    print(
        f"{name} | caractéristiques train et validation calculées en {perf_counter() - started:.1f} s",
        flush=True,
    )
    train_loader = DataLoader(
        train,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(validation, batch_size=args.batch_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(tail.parameters(), lr=args.learning_rate)
    history = []
    best_score = -1.0
    for step in range(1, args.epochs + 1):
        train_loss, _ = epoch(tail, train_loader, criterion, device, optimizer)
        val_loss, val = epoch(tail, val_loader, criterion, device)
        val_f1 = scores_by_patient(val["label"], np.argmax(val["probability"], axis=1))["macro_f1"]
        history.append(
            {"epoch": step, "train_loss": train_loss, "val_loss": val_loss, "val_macro_f1": val_f1}
        )
        if val_f1 > best_score:
            best_score = val_f1
            best_epoch = step
            best_weights = {
                key: value.detach().cpu().clone() for key, value in tail.state_dict().items()
            }
        print(
            f"{name} {step}/{args.epochs} | perte train {train_loss:.3f} | F1 macro val {val_f1:.3f}",
            flush=True,
        )

    tail.load_state_dict(best_weights)
    if torch.equal(first_weight, next(tail[0].parameters()).detach().cpu()):
        raise RuntimeError(f"Les poids du premier bloc ajustable n’ont pas changé pour {name}.")
    torch.save({"encoder": encoder.state_dict(), "tail": best_weights}, args.run / f"{name}.pt")
    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_score,
        "history": history,
        "trainable_backbone_changed": True,
        "frozen_parameters": sum(p.numel() for p in encoder.parameters()),
        "trainable_parameters": sum(p.numel() for p in tail.parameters()),
    }


def evaluate_arms(arms, images, splits, args, device):
    criterion = nn.CrossEntropyLoss()
    predictions = {}
    for name, view, _ in arms:
        encoder, tail = model_parts(args.seed, None, device)
        weights = torch.load(args.run / f"{name}.pt", map_location="cpu", weights_only=True)
        encoder.load_state_dict(weights["encoder"])
        tail.load_state_dict(weights["tail"])
        test = encode(encoder, images[view], splits["test"], args.batch_size, device)
        _, predictions[name] = epoch(
            tail, DataLoader(test, batch_size=args.batch_size), criterion, device
        )

    names = list(predictions)
    reference = predictions[names[0]]
    true = np.asarray(reference["label"])
    for prediction in predictions.values():
        if (
            prediction["patients"] != reference["patients"]
            or prediction["label"] != reference["label"]
        ):
            raise ValueError("Les bras doivent évaluer les mêmes patients dans le même ordre.")
    classes = {
        name: np.argmax(prediction["probability"], axis=1)
        for name, prediction in predictions.items()
    }
    scores = {name: scores_by_patient(true, predicted) for name, predicted in classes.items()}
    majority = np.bincount(
        list({row["patient_id"]: int(row["label"]) for row in splits["train"]}.values())
    ).argmax()

    with (args.run / "patient_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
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
                    true[i],
                    *[classes[name][i] for name in names],
                    *[
                        probability
                        for name in names
                        for probability in predictions[name]["probability"][i]
                    ],
                ]
            )

    contrasts = {}
    pairs = [(f"{view}_imagenet", f"{view}_random") for view in VIEWS]
    pairs += [(f"roi_{init}", f"full_{init}") for init in INITIALIZATIONS]
    for better, baseline in pairs:
        if better not in classes or baseline not in classes:
            continue
        contrasts[f"{better}_minus_{baseline}"] = {
            "delta_macro_f1": scores[better]["macro_f1"] - scores[baseline]["macro_f1"],
            "paired_patient_bootstrap_ci95": paired_bootstrap(
                true, classes[baseline], classes[better], args.seed
            ),
        }
    return {
        "patients": len(true),
        "slices": len(splits["test"]),
        "arms": scores,
        "contrasts": contrasts,
        "train_majority_class": CLASS_NAMES[majority],
        "majority_baseline": scores_by_patient(true, np.full_like(true, majority)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--run", type=Path, default=Path("runs/transfer"))
    parser.add_argument(
        "--weights", type=Path, default=Path(".venv/weights/mobilenet_v3_small-047dcff4.pth")
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.learning_rate) <= 0:
        parser.error(
            "Les époques, la taille du lot, les threads et le taux d’apprentissage doivent être positifs."
        )
    if not args.weights.is_file():
        parser.error(
            f"Poids introuvables. Télécharge {WEIGHTS.url} et indique leur chemin avec --weights."
        )
    with args.weights.open("rb") as stream:
        weight_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if weight_hash != WEIGHT_HASH:
        parser.error("Le SHA-256 des poids ImageNet ne correspond pas au fichier attendu.")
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
    if any(array.shape != expected_shape or array.dtype != np.uint8 for array in images.values()):
        parser.error("Les tableaux IRM préparés sont incompatibles avec le manifeste.")

    pretrained = torch.load(args.weights, map_location="cpu", weights_only=True)
    args.run.mkdir(parents=True)
    shutil.copyfile(manifest, args.run / "manifest.csv")
    arms = [(f"{view}_{init}", view, init) for view in VIEWS for init in INITIALIZATIONS]
    results = {
        name: fit_arm(
            name, images[view], splits, pretrained if init == "imagenet" else None, args, device
        )
        for name, view, init in arms
    }
    test = evaluate_arms(arms, images, splits, args, device)
    report = {
        "architecture": "MobileNetV3 Small with a 3-class linear head",
        "class_names": CLASS_NAMES,
        "input_size": IMAGE_SIZE,
        "frozen_feature_modules": FROZEN_MODULES,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "threads": args.threads,
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "device": str(device),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "imagenet_weights_url": WEIGHTS.url,
        "imagenet_weights_sha256": weight_hash,
        "checkpoints": results,
        "test": test,
    }
    (args.run / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for name, score in test["arms"].items():
        print(
            f"{name} | F1 macro test patient {score['macro_f1']:.3f} | exactitude {score['accuracy']:.1%}",
            flush=True,
        )


if __name__ == "__main__":
    main()
