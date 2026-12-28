"""Compare deux CNN identiques sur des coupes entières et recadrées."""

import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from data import CLASS_NAMES, IMAGE_SIZE


class CNN(nn.Module):
    """Une coupe en niveaux de gris, trois scores de classe."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 12, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(12),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 40, kernel_size=3, padding=1),
            nn.BatchNorm2d(40),
            nn.ReLU(),
            nn.Conv2d(40, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, len(CLASS_NAMES))
        )

    def forward(self, image):
        return self.classifier(self.features(image))


class Slices(Dataset):
    def __init__(self, images, rows):
        indices = [int(row["index"]) for row in rows]
        self.images = torch.from_numpy(images[indices]).unsqueeze(1)
        self.labels = torch.tensor([int(row["label"]) for row in rows])
        self.patients = [row["patient_id"] for row in rows]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index], self.patients[index]


def get_device(choice):
    if choice == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA indisponible avec cette installation de PyTorch. Essaie --device cpu."
        )
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(choice)


def read_splits(manifest):
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    splits = {
        name: [row for row in rows if row["split"] == name] for name in ("train", "val", "test")
    }
    indices = sorted(int(row["index"]) for row in rows)
    if indices != list(range(len(rows))) or sum(map(len, splits.values())) != len(rows):
        raise ValueError("Indices ou partitions invalides dans le manifeste.")
    if len({int(row["slice_id"]) for row in rows}) != len(rows):
        raise ValueError("Chaque coupe doit apparaître une seule fois.")
    patient_split = {}
    for split, entries in splits.items():
        if {int(row["label"]) for row in entries} != set(range(len(CLASS_NAMES))):
            raise ValueError(f"Les trois classes sont requises dans la partition {split}.")
        for row in entries:
            patient = row["patient_id"]
            details = (split, int(row["label"]))
            if not patient.strip() or patient_split.setdefault(patient, details) != details:
                raise ValueError(f"Partition ou étiquette incohérente pour le patient {patient!r}.")
    return splits


def run_epoch(model, loader, loss_function, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    by_patient = defaultdict(list)
    true_labels = {}
    with torch.set_grad_enabled(training):
        for images, labels, patient_ids in loader:
            images = images.to(device=device, dtype=torch.float32).div_(255)
            targets = labels.to(device)
            scores = model(images)
            loss = loss_function(scores, targets)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            if not training:
                probabilities = scores.softmax(dim=1).cpu().numpy()
                for patient, label, probability in zip(patient_ids, labels.tolist(), probabilities):
                    by_patient[patient].append(probability)
                    true_labels[patient] = label
    # Average slice probabilities so each patient contributes one prediction.
    patients = sorted(by_patient)
    prediction = {
        "patients": patients,
        "label": [true_labels[patient] for patient in patients],
        "probability": [np.mean(by_patient[patient], axis=0) for patient in patients],
    }
    return total_loss / len(loader.dataset), prediction


def scores_by_patient(true, predicted):
    labels = list(range(len(CLASS_NAMES)))
    recall = recall_score(true, predicted, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": f1_score(true, predicted, labels=labels, average="macro", zero_division=0),
        "accuracy": accuracy_score(true, predicted),
        "balanced_accuracy": float(np.mean(recall)),
        "recall_by_class": dict(zip(CLASS_NAMES, recall.tolist())),
        "confusion_matrix": confusion_matrix(true, predicted, labels=labels).tolist(),
    }


def train_variant(variant, args, splits, device):
    torch.manual_seed(args.seed)
    model = CNN().to(device)
    images = np.load(args.prepared / f"{variant}.npy", mmap_mode="r", allow_pickle=False)
    expected_shape = (sum(map(len, splits.values())), IMAGE_SIZE, IMAGE_SIZE)
    if images.shape != expected_shape or images.dtype != np.uint8:
        raise ValueError(f"Tableau {variant}.npy incompatible avec le manifeste.")

    def loader(split, shuffle=False):
        return DataLoader(
            Slices(images, splits[split]),
            batch_size=args.batch_size,
            shuffle=shuffle,
            generator=torch.Generator().manual_seed(args.seed),
        )

    train = loader("train", shuffle=True)
    validation = loader("val")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()
    checkpoint = args.run / f"{variant}.pt"
    history = []
    best_score = -1.0
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        train_loss, _ = run_epoch(model, train, loss_function, device, optimizer)
        val_loss, val = run_epoch(model, validation, loss_function, device)
        val_f1 = scores_by_patient(val["label"], np.argmax(val["probability"], axis=1))["macro_f1"]
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_macro_f1": val_f1}
        )
        if val_f1 > best_score:
            best_score = val_f1
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
        print(
            f"{variant} {epoch:02d}/{args.epochs} | perte train {train_loss:.3f} | F1 macro val {val_f1:.3f}",
            flush=True,
        )

    evaluation = None
    if not args.validation_only:
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        _, evaluation = run_epoch(model, loader("test"), loss_function, device)
    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_score,
        "history": history,
    }, evaluation


def paired_bootstrap(true, full, roi, seed):
    """Rééchantillonne les mêmes patients pour les deux modèles, au sein de chaque classe."""
    classes = range(len(CLASS_NAMES))
    groups = [np.flatnonzero(true == label) for label in classes]
    rng = np.random.default_rng(seed)

    def macro_f1(reference, prediction):
        matrix = np.bincount(
            len(CLASS_NAMES) * reference + prediction, minlength=len(CLASS_NAMES) ** 2
        )
        matrix = matrix.reshape(len(CLASS_NAMES), len(CLASS_NAMES))
        return np.mean(2 * matrix.diagonal() / (matrix.sum(axis=0) + matrix.sum(axis=1)))

    differences = []
    for _ in range(2000):
        selection = np.concatenate(
            [rng.choice(group, size=len(group), replace=True) for group in groups]
        )
        differences.append(
            macro_f1(true[selection], roi[selection]) - macro_f1(true[selection], full[selection])
        )
    return np.quantile(differences, [0.025, 0.975]).tolist()


def compare_test(args, splits, evaluations):
    full, roi = evaluations["full"], evaluations["roi"]
    if full["patients"] != roi["patients"] or full["label"] != roi["label"]:
        raise ValueError("Les deux évaluations doivent porter sur les mêmes patients.")
    true = np.asarray(full["label"])
    full_labels = np.argmax(full["probability"], axis=1)
    roi_labels = np.argmax(roi["probability"], axis=1)
    train_patients = {row["patient_id"]: int(row["label"]) for row in splits["train"]}
    majority_label = int(np.bincount(list(train_patients.values())).argmax())
    with (args.run / "patient_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["patient_id", "label", "prediction_full", "prediction_roi"]
            + [
                f"p_{variant}_{label}"
                for variant in ("full", "roi")
                for label in range(len(CLASS_NAMES))
            ]
        )
        for index, patient in enumerate(full["patients"]):
            writer.writerow(
                [
                    patient,
                    true[index],
                    full_labels[index],
                    roi_labels[index],
                    *full["probability"][index],
                    *roi["probability"][index],
                ]
            )
    result = {
        "patients": len(true),
        "slices": len(splits["test"]),
        "train_majority_class": CLASS_NAMES[majority_label],
        "majority_baseline": scores_by_patient(true, np.full_like(true, majority_label)),
        "full": scores_by_patient(true, full_labels),
        "roi": scores_by_patient(true, roi_labels),
        "paired_patient_bootstrap_ci95": paired_bootstrap(true, full_labels, roi_labels, args.seed),
    }
    result["delta_macro_f1_roi_minus_full"] = result["roi"]["macro_f1"] - result["full"]["macro_f1"]
    return result


def plot_results(output, histories, test):
    fig, (loss_ax, f1_ax) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for variant, name, color in [
        ("full", "Coupe entière", "#155E96"),
        ("roi", "Recadrage", "#B44A20"),
    ]:
        history = histories[variant]["history"]
        epoch = [row["epoch"] for row in history]
        loss_ax.plot(
            epoch, [row["train_loss"] for row in history], color=color, label=f"{name} · train"
        )
        loss_ax.plot(
            epoch, [row["val_loss"] for row in history], "--", color=color, label=f"{name} · val."
        )
        f1_ax.plot(
            epoch, [row["val_macro_f1"] for row in history], color=color, marker=".", label=name
        )
    loss_ax.set(xlabel="Époque", ylabel="Entropie croisée")
    f1_ax.set(xlabel="Époque", ylabel="F1 macro par patient · validation", ylim=(0, 1.03))
    for axis in (loss_ax, f1_ax):
        axis.legend(frameon=False, fontsize=8)
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)
    if test is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), layout="constrained", sharey=True)
    maximum = max(np.max(test[key]["confusion_matrix"]) for key in ("full", "roi"))
    names = ["Méningiome", "Gliome", "Hypophysaire"]
    for axis, variant, title in zip(axes, ("full", "roi"), ("Coupe entière", "Recadrage")):
        matrix = np.asarray(test[variant]["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        axis.set(
            title=title,
            xlabel="Classe prédite",
            xticks=range(3),
            yticks=range(3),
            xticklabels=names,
            yticklabels=names,
        )
        for (row, column), count in np.ndenumerate(matrix):
            axis.text(
                column,
                row,
                str(count),
                ha="center",
                va="center",
                color="white" if count > maximum / 2 else "#102736",
            )
    axes[0].set_ylabel("Classe annotée")
    fig.savefig(output / "confusion_matrices.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--run", type=Path, default=Path("runs/final"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Entraîne sans calculer les résultats du test.",
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Le nombre d'époques et la taille d'un lot doivent être positifs.")
    if args.seed < 0:
        parser.error("La graine doit être un entier positif ou nul.")
    manifest = args.prepared / "manifest.csv"
    if not manifest.is_file():
        parser.error(
            f"Manifeste introuvable ({manifest}). Prépare d'abord les données avec data.py."
        )
    splits = read_splits(manifest)
    device = get_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.deterministic = True
    try:
        args.run.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Le dossier {args.run} existe déjà. Choisis un nouveau nom avec --run.")
    shutil.copyfile(manifest, args.run / "manifest.csv")
    print(f"Entraînement sur {device} avec {len(splits['train'])} coupes.", flush=True)
    histories = {}
    evaluations = {}
    for variant in ("full", "roi"):
        histories[variant], evaluations[variant] = train_variant(variant, args, splits, device)
    test = None if args.validation_only else compare_test(args, splits, evaluations)
    results = {
        "class_names": CLASS_NAMES,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "device": str(device),
        "torch": torch.__version__,
        "checkpoints": histories,
        "test": test,
    }
    (args.run / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_results(args.run, histories, test)
    print(f"Résultats dans {args.run}")


if __name__ == "__main__":
    main()
