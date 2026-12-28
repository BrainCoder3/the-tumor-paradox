"""Mesurer la localisation Grad-CAM et la sensibilité à l'occlusion."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch.nn import functional as F

from data import CLASS_NAMES
from train import CNN, get_device


MAX_CONTROLS = 5
MAX_TRANSLATIONS = 256
FOREGROUND_TOLERANCE = 0.10
BOOTSTRAP_REPLICATES = 2000
CAM_METRICS = (
    "cam_mass_in_mask",
    "uniform_mass_in_mask",
    "cam_mass_minus_uniform",
    "cam_peak_in_mask",
    "cam_mass_in_controls",
    "cam_mass_tumor_minus_controls",
)
METRICS = CAM_METRICS + (
    "tumor_probability_drop",
    "paired_tumor_probability_drop",
    "control_probability_drop",
    "paired_drop_advantage",
)


def grad_cam(model, images):
    """Calcule une carte positive pour la classe prédite de chaque coupe."""
    activations = []
    hook = model.features.register_forward_hook(lambda _, args, output: activations.append(output))
    try:
        logits = model(images)
    finally:
        hook.remove()

    (features,) = activations
    predicted = logits.argmax(dim=1)
    selected_logits = logits.gather(1, predicted[:, None])
    # In eval mode, gradients are independent across batch samples.
    (gradients,) = torch.autograd.grad(selected_logits.sum(), features)
    channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
    maps = (channel_weights * features).sum(dim=1, keepdim=True).relu()
    grid = list(maps.shape[-2:])
    resized = F.interpolate(maps, size=images.shape[-2:], mode="bilinear", align_corners=False)
    return logits.detach().softmax(dim=1), resized[:, 0].detach().cpu().numpy(), grid


def localization_fields(cam, mask, controls):
    area = float(mask.mean())
    if not np.isfinite(cam).all():
        raise ValueError("Une carte Grad-CAM contient une valeur non finie.")
    mass = cam.sum(dtype=np.float64)
    if mass == 0:
        return {"mask_area": area, **{metric: None for metric in CAM_METRICS}}

    fraction = float(cam[mask].sum(dtype=np.float64) / mass)
    control_mass = mean_available(
        [float(cam[control].sum(dtype=np.float64) / mass) for control in controls]
    )
    # Count tied peaks by the fraction that falls inside the mask.
    peaks = cam == cam.max()
    return {
        "mask_area": area,
        "cam_mass_in_mask": fraction,
        "uniform_mass_in_mask": area,
        "cam_mass_minus_uniform": fraction - area,
        "cam_peak_in_mask": float(mask[peaks].mean()),
        "cam_mass_in_controls": control_mass,
        "cam_mass_tumor_minus_controls": None if control_mass is None else fraction - control_mass,
    }


def control_masks(image, tumor, rng):
    """Déplace la forme du masque vers des zones témoins avec un premier plan comparable."""
    tumor_y, tumor_x = np.nonzero(tumor)
    offset_y, offset_x = tumor_y - tumor_y.min(), tumor_x - tumor_x.min()
    rows = image.shape[0] - offset_y.max()
    columns = image.shape[1] - offset_x.max()
    foreground = image > 0
    tumor_foreground = foreground[tumor].mean()

    anchors = rng.choice(rows * columns, size=min(MAX_TRANSLATIONS, rows * columns), replace=False)
    controls = []
    for anchor in anchors:
        row, column = divmod(anchor, columns)
        y, x = row + offset_y, column + offset_x
        if (
            tumor[y, x].any()
            or abs(foreground[y, x].mean() - tumor_foreground) > FOREGROUND_TOLERANCE
        ):
            continue
        control = np.zeros_like(tumor)
        control[y, x] = True
        controls.append(control)
        if len(controls) == MAX_CONTROLS:
            break
    return controls


def read_test_rows(prepared, run):
    manifest = prepared / "manifest.csv"
    if manifest.read_bytes() != (run / "manifest.csv").read_bytes():
        raise ValueError("Le manifeste préparé diffère du manifeste enregistré à l'entraînement.")
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))
    rows = [row for row in records if row["split"] == "test"]
    if not rows:
        raise ValueError("Le manifeste ne contient aucune coupe de test.")
    patient_splits = defaultdict(set)
    for row in records:
        patient_splits[row["patient_id"]].add(row["split"])
    if any(len(splits) != 1 for splits in patient_splits.values()):
        raise ValueError("Un patient apparaît dans plusieurs partitions.")
    return rows


def analyse(model, rows, full, masks, device, batch_size, seed):
    results, examples = [], {}
    order = np.random.default_rng(seed).permutation(len(rows))
    for start in range(0, len(order), batch_size):
        batch = [rows[position] for position in order[start : start + batch_size]]
        indices = [int(row["index"]) for row in batch]
        gray = full[indices].astype(np.float32) / 255
        mask_batch = masks[indices]
        if (mask_batch > 1).any():
            raise ValueError("Les masques préparés doivent être binaires (0 ou 1).")
        tumor_masks = mask_batch.astype(bool)
        images = torch.from_numpy(gray[:, None]).to(device)
        base_probabilities, cams, grid = grad_cam(model, images)
        if not torch.isfinite(base_probabilities).all():
            raise ValueError("Une prédiction du modèle contient une valeur non finie.")
        base_probabilities = base_probabilities.cpu().numpy()

        controls, altered, labels = [], [], []
        for record, image, tumor in zip(batch, gray, tumor_masks):
            if not tumor.any():
                raise ValueError(
                    f"Le masque de la coupe {record['slice_id']} est vide à la taille d'entrée."
                )
            rng = np.random.default_rng([seed, int(record["index"])])
            sample_controls = control_masks(image, tumor, rng)
            controls.append(sample_controls)
            for mask in [tumor, *sample_controls]:
                # Use the same replacement for tumor and control.
                altered.append(np.where(mask, np.float32(0), image))
                labels.append(int(record["label"]))

        # Keep the class target fixed and bound the memory used by controls.
        occluded_probs = []
        with torch.inference_mode():
            for first in range(0, len(altered), batch_size):
                subset = torch.from_numpy(
                    np.stack(altered[first : first + batch_size])[:, None]
                ).to(device)
                targets = torch.tensor(labels[first : first + batch_size], device=device)
                probs = model(subset).softmax(dim=1).gather(1, targets[:, None])[:, 0]
                if not torch.isfinite(probs).all():
                    raise ValueError(
                        "Une prédiction sur une coupe occultée contient une valeur non finie."
                    )
                occluded_probs.extend(probs.cpu().tolist())

        offset = 0
        for record, image, tumor, probs, cam, sample_controls in zip(
            batch, gray, tumor_masks, base_probabilities, cams, controls
        ):
            label, prediction = int(record["label"]), int(probs.argmax())
            count = len(sample_controls)
            tumor_drop = float(probs[label]) - occluded_probs[offset]
            control_drop = None
            if count:
                control_drop = float(probs[label]) - float(
                    np.mean(occluded_probs[offset + 1 : offset + count + 1])
                )
            offset += 1 + count
            result = {
                "index": int(record["index"]),
                "slice_id": record["slice_id"],
                "patient_id": record["patient_id"],
                "label": label,
                "prediction": prediction,
                "correct": prediction == label,
                "true_probability": float(probs[label]),
                "control_count": count,
                **localization_fields(cam, tumor, sample_controls),
                "tumor_probability_drop": tumor_drop,
                "paired_tumor_probability_drop": tumor_drop if count else None,
                "control_probability_drop": control_drop,
                "paired_drop_advantage": None
                if control_drop is None
                else tumor_drop - control_drop,
            }
            results.append(result)
            key = (result["label"], result["correct"])
            if key not in examples:
                control_example = sample_controls[0] if count else None
                examples[key] = (result, image, tumor, cam, control_example)

    return sorted(results, key=lambda row: row["index"]), examples, grid


def mean_available(values):
    valid = [value for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def by_patient(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["patient_id"]].append(row)
    return [
        {
            "patient_id": patient_id,
            "label": group[0]["label"],
            "slices": len(group),
            "null_cam_slices": sum(row["cam_mass_in_mask"] is None for row in group),
            "slices_without_control": sum(row["control_count"] == 0 for row in group),
            **{metric: mean_available(row[metric] for row in group) for metric in METRICS},
        }
        for patient_id, group in sorted(groups.items())
    ]


def patient_bootstrap_interval(patients, metric, rng):
    values = np.array([patient[metric] for patient in patients if patient[metric] is not None])
    if len(values) < 2:
        return None
    samples = rng.choice(values, size=(BOOTSTRAP_REPLICATES, len(values)), replace=True)
    return np.percentile(samples.mean(axis=1), [2.5, 97.5]).tolist()


def summarize(rows, seed):
    patients = by_patient(rows)
    rng = np.random.default_rng(seed)
    return {
        "slices": len(rows),
        "patients": len(patients),
        "null_cam_slices": sum(patient["null_cam_slices"] for patient in patients),
        "slices_without_control": sum(patient["slices_without_control"] for patient in patients),
        "patient_weighted_means": {
            metric: mean_available(patient[metric] for patient in patients) for metric in METRICS
        },
        "patients_per_metric": {
            metric: sum(patient[metric] is not None for patient in patients) for metric in METRICS
        },
        "patient_bootstrap_95_ci": {
            metric: patient_bootstrap_interval(patients, metric, rng)
            for metric in (
                "cam_mass_minus_uniform",
                "cam_mass_tumor_minus_controls",
                "paired_drop_advantage",
            )
        },
    }


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_examples(path, examples):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        len(examples),
        4,
        figsize=(11, 2.65 * len(examples) + 0.42),
        squeeze=False,
        layout="constrained",
    )
    figure.suptitle("IRM entières du test · contour de la tumeur en cyan", fontsize=15)
    titles = (
        "Annotation",
        "Grad-CAM de la classe prédite\nÉchelle propre à chaque coupe",
        "Occlusion de la tumeur",
        "Occlusion témoin",
    )
    for axis, title in zip(axes[0], titles):
        axis.set_title(title, fontsize=10)
    cases = sorted(examples, key=lambda key: (key[0], not key[1]))
    for panels, case in zip(axes, cases):
        row, image, tumor, cam, control = examples[case]
        for ax in panels:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)
        panels[0].imshow(image, cmap="gray", vmin=0, vmax=1)
        panels[0].contour(tumor, levels=[0.5], colors=["#30e5e5"], linewidths=0.9)
        panels[0].set_xlabel(f"{CLASS_NAMES[row['label']]} · coupe {row['slice_id']}", fontsize=9)
        panels[1].imshow(image, cmap="gray", vmin=0, vmax=1)
        panels[1].contour(tumor, levels=[0.5], colors=["#30e5e5"], linewidths=0.9)
        mass = row["cam_mass_in_mask"]
        if mass is not None:
            display_cam = cam / cam.max()
            panels[1].imshow(display_cam, cmap="inferno", vmin=0, vmax=1, alpha=0.65 * display_cam)
        mass_text = "carte nulle" if mass is None else f"{100 * mass:.1f} % dans le masque"
        panels[1].set_xlabel(f"Prédit {CLASS_NAMES[row['prediction']]}\n{mass_text}", fontsize=8)
        panels[2].imshow(np.where(tumor, 0, image), cmap="gray", vmin=0, vmax=1)
        panels[2].set_xlabel(
            f"Baisse de probabilité de la classe annotée\n"
            f"{100 * row['tumor_probability_drop']:+.1f} points",
            fontsize=8,
        )
        if control is None:
            panels[3].text(0.5, 0.5, "Aucun témoin retenu", ha="center", va="center")
        else:
            panels[3].imshow(np.where(control, 0, image), cmap="gray", vmin=0, vmax=1)
            panels[3].set_xlabel(
                f"Baisse moyenne sur {row['control_count']} témoin(s)\n"
                f"{100 * row['control_probability_drop']:+.1f} points",
                fontsize=8,
            )
    figure.savefig(path, dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.seed < 0:
        parser.error(
            "La taille de lot doit être positive et la graine doit être entière et positive ou nulle."
        )

    metrics_path = args.run / "metrics.json"
    if not metrics_path.is_file():
        parser.error(
            f"Résultats d'entraînement introuvables ({metrics_path}). Exécute d'abord train.py."
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics.get("test") is None:
        parser.error(
            "Cette analyse exige un entraînement final avec évaluation du test. Utilise le dossier du run final."
        )

    rows = read_test_rows(args.prepared, args.run)
    full = np.load(args.prepared / "full.npy", mmap_mode="r")
    masks = np.load(args.prepared / "masks.npy", mmap_mode="r")
    if (
        full.ndim != 3
        or masks.shape != full.shape
        or masks.dtype != np.uint8
        or full.dtype != np.uint8
    ):
        raise ValueError(
            "Les images et masques doivent être des tableaux uint8 de mêmes dimensions N x H x W."
        )
    if any(not 0 <= int(row["index"]) < len(full) for row in rows):
        raise ValueError(
            "Un indice de coupe du manifeste est hors des limites des tableaux préparés."
        )

    device = get_device(args.device)
    model = CNN().to(device)
    state = torch.load(args.run / "full.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    results, examples, grid = analyse(model, rows, full, masks, device, args.batch_size, args.seed)
    output = args.run / "explanations"
    output.mkdir(exist_ok=True)
    save_csv(output / "slice_metrics.csv", results)
    save_csv(output / "patient_metrics.csv", by_patient(results))
    overall = summarize(results, args.seed)
    summary = {
        "method": {
            "seed": args.seed,
            "grad_cam_target": "predicted_class_logit",
            "grad_cam_grid": grid,
            "uniform_baseline": "tumor_mask_area_fraction_over_the_entire_input_field",
            "peak_ties": "fraction_of_equal_maxima_inside_tumor",
            "occlusion_target": "annotated_class_probability",
            "occlusion_fill": 0,
            "max_controls": MAX_CONTROLS,
            "max_candidate_translations": MAX_TRANSLATIONS,
            "foreground_fraction_tolerance": FOREGROUND_TOLERANCE,
            "patient_bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "aggregation": "mean_over_available_slices_per_patient_then_mean_over_patients",
            "limitations": (
                "Les aires sont mesurées sur l'entrée redimensionnée. Les cartes positives sont interpolées. "
                "Les témoins sont des translations du masque sans chevauchement avec la tumeur, "
                "avec une proportion de pixels strictement positifs comparable. "
                "Le témoin affiché est le premier retenu. Le score témoin moyenne tous les témoins retenus. "
                "Les coupes sans témoin sont exclues des comparaisons appariées. "
                "Les entrées occultées peuvent s'écarter de la distribution d'entraînement."
            ),
        },
        "overall": overall,
        "by_prediction": {
            "correct": summarize([row for row in results if row["correct"]], args.seed),
            "incorrect": summarize([row for row in results if not row["correct"]], args.seed),
        },
        "by_class": {
            name: summarize([row for row in results if row["label"] == label], args.seed)
            for label, name in enumerate(CLASS_NAMES)
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    save_examples(output / "examples.png", examples)
    print(f"Analysé {overall['slices']} coupes de {overall['patients']} patients de test.")
    print(f"Résultats dans {output}")


if __name__ == "__main__":
    main()
