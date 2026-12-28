"""Étape 1 : préparer et inspecter les coupes IRM du jeu de Jun Cheng."""

import argparse
import csv
import hashlib
import io
import json
import math
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, TemporaryFile
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image
from scipy.io import loadmat
from sklearn.model_selection import train_test_split


CLASS_NAMES = ("Méningiome", "Gliome", "Tumeur hypophysaire")
IMAGE_SIZE = 128
SPLITS = ("train", "val", "test")
SEED = 42
SLICE_COUNTS = (708, 1426, 930)
PATIENT_COUNT = 233
ROI_MARGIN = 0.20
HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def scan_zip(stream):
    """Lire les .mat directement, même dans les ZIP imbriqués de Figshare."""
    with ZipFile(stream) as archive:
        for item in archive.infolist():
            name = PurePosixPath(item.filename)
            if item.is_dir() or "__MACOSX" in name.parts:
                continue
            if name.suffix.lower() == ".mat" and name.stem.isdecimal():
                yield int(name.stem), archive.read(item)
            elif name.suffix.lower() == ".zip":
                with archive.open(item) as source, TemporaryFile() as nested:
                    shutil.copyfileobj(source, nested)
                    nested.seek(0)
                    yield from scan_zip(nested)


def scan_sources(raw):
    if raw.is_file() and raw.suffix.lower() == ".zip":
        yield from scan_zip(raw)
        return
    if not raw.is_dir():
        raise ValueError(
            f"{raw} est introuvable. Indique le dossier Figshare ou son ZIP avec --raw."
        )

    paths = sorted(path for path in raw.rglob("*") if path.is_file())
    extracted = [path for path in paths if path.suffix.lower() == ".mat" and path.stem.isdecimal()]
    for path in extracted:
        yield int(path.stem), path.read_bytes()
    if {int(path.stem) for path in extracted} == set(range(1, sum(SLICE_COUNTS) + 1)):
        return
    for path in paths:
        if path.suffix.lower() == ".zip":
            yield from scan_zip(path)


def read_mat_slice(payload):
    fields = ("PID", "label", "image", "tumorMask")
    if payload.startswith(HDF5_SIGNATURE) or payload.startswith(b"MATLAB 7.3 MAT-file"):
        import h5py

        with h5py.File(io.BytesIO(payload), "r") as mat:
            # MATLAB arrays are stored with transposed axes in HDF5.
            patient, label, image, mask = (mat["cjdata"][field][()].T for field in fields)
    else:
        structure = loadmat(io.BytesIO(payload), simplify_cells=True)["cjdata"]
        patient, label, image, mask = (structure[field] for field in fields)

    if not isinstance(patient, str):
        patient = np.asarray(patient).ravel()
        if patient.dtype.kind in "US":
            patient = "".join(patient.astype(str))
        else:
            patient = "".join(chr(int(code)) for code in patient if code)
    patient = patient.strip("\x00 \t\r\n")
    label = np.asarray(label).item()
    image = np.asarray(image, dtype=np.float32)
    mask = np.asarray(mask)

    if not patient or label not in (1, 2, 3):
        raise ValueError("Identifiant patient ou classe invalide.")
    if image.ndim != 2 or image.shape[0] != image.shape[1] or min(image.shape) < 2:
        raise ValueError(f"Dimensions de l’IRM inattendues ({image.shape}).")
    if not np.isfinite(image).all() or mask.shape != image.shape:
        raise ValueError("Image non finie ou dimensions du couple image–masque incompatibles.")
    if not np.isin(mask, (0, 1)).all() or not mask.any():
        raise ValueError("Le masque tumoral doit être binaire et non vide.")

    return patient, int(label) - 1, image, mask.astype(bool)


def prepare_images(image, mask):
    foreground = image != 0
    if not foreground.any():
        raise ValueError("La coupe est vide.")
    low, high = np.percentile(image[foreground], (1, 99))
    if high <= low:
        low, high = image.min(), image.max()
    if high <= low:
        raise ValueError("La coupe ne présente aucune variation d’intensité.")
    normalized = np.clip((image - low) / (high - low), 0, 1)
    normalized[~foreground] = 0
    normalized = Image.fromarray(np.rint(normalized * 255).astype(np.uint8))

    rows, cols = np.where(mask)
    width = int(cols.max() - cols.min() + 1)
    height = int(rows.max() - rows.min() + 1)
    side = min(image.shape[0], math.ceil(max(height, width) * (1 + 2 * ROI_MARGIN)))
    # Keep the crop square near image boundaries.
    left = max(0, min(int(cols.min()) - (side - width) // 2, image.shape[1] - side))
    top = max(0, min(int(rows.min()) - (side - height) // 2, image.shape[0] - side))
    roi = normalized.crop((left, top, left + side, top + side))

    size = (IMAGE_SIZE, IMAGE_SIZE)
    full = np.asarray(normalized.resize(size, Image.Resampling.BILINEAR))
    roi = np.asarray(roi.resize(size, Image.Resampling.BILINEAR))
    # Preserve small lesions when downsampling the mask.
    factor = mask.shape[0] // IMAGE_SIZE
    if factor and mask.shape[0] % IMAGE_SIZE == 0:
        resized_mask = mask.reshape(IMAGE_SIZE, factor, IMAGE_SIZE, factor).any(axis=(1, 3))
    else:
        resized_mask = np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))
    if not resized_mask.any():
        raise ValueError("Le masque tumoral disparaît au redimensionnement.")
    return full, roi, resized_mask


def split_patients(labels):
    # Assign every slice from a patient to the same split.
    patient_ids = sorted(labels)
    train, held_out = train_test_split(
        patient_ids,
        test_size=0.30,
        random_state=SEED,
        stratify=[labels[patient] for patient in patient_ids],
    )
    val, test = train_test_split(
        held_out,
        test_size=0.50,
        random_state=SEED,
        stratify=[labels[patient] for patient in held_out],
    )
    return {
        patient: split
        for split, patients in zip(SPLITS, (train, val, test))
        for patient in patients
    }


def inspect_images(path, rows, full, roi, masks):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(9, 9), layout="constrained")
    fig.suptitle("Coupes d’entraînement et annotations tumorales", fontsize=16)
    for label, class_name in enumerate(CLASS_NAMES):
        example = next(row for row in rows if row["split"] == "train" and row["label"] == label)
        index = example["index"]
        for col, array in enumerate((full, full, roi)):
            ax = axes[label, col]
            ax.imshow(array[index], cmap="gray", vmin=0, vmax=255)
            ax.set_axis_off()
        axes[label, 1].contour(masks[index], levels=[0.5], colors=["#48e5bb"], linewidths=1.2)
        axes[label, 0].text(
            0.02,
            0.04,
            class_name,
            color="white",
            transform=axes[label, 0].transAxes,
            bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.75},
        )
    for ax, title in zip(
        axes[0], ("Coupe entière", "Contour du masque", "Région tumorale recadrée")
    ):
        ax.set_title(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def prepare(raw, output):
    shape = (sum(SLICE_COUNTS), IMAGE_SIZE, IMAGE_SIZE)
    full, roi, masks = (np.empty(shape, dtype=np.uint8) for _ in range(3))
    slices = {}
    patient_labels = {}
    original_sizes = Counter()

    for slice_id, payload in scan_sources(raw):
        if not 1 <= slice_id <= shape[0] or slice_id in slices:
            raise ValueError(
                f"Coupe {slice_id}.mat hors de la série 1–{shape[0]} ou présente plusieurs fois."
            )
        try:
            patient, label, image, mask = read_mat_slice(payload)
            index = slice_id - 1
            full[index], roi[index], masks[index] = prepare_images(image, mask)
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ValueError(f"{slice_id}.mat — {error}") from error
        if patient_labels.setdefault(patient, label) != label:
            raise ValueError(
                f"Les coupes du patient de {slice_id}.mat indiquent des classes différentes."
            )
        # Check for identical images across splits.
        pixels = np.asarray(image, dtype="<f4", order="C")
        fingerprint = (image.shape, hashlib.sha256(pixels).digest())
        slices[slice_id] = (patient, label, fingerprint)
        original_sizes[image.shape[0]] += 1
        if len(slices) % 500 == 0:
            print(f"{len(slices)}/{shape[0]} coupes préparées.", flush=True)

    counts = Counter(label for _, label, _ in slices.values())
    if (
        tuple(counts[label] for label in range(len(CLASS_NAMES))) != SLICE_COUNTS
        or len(patient_labels) != PATIENT_COUNT
    ):
        raise ValueError(
            f"Jeu incomplet ou différent du jeu Figshare v8 : {len(slices)}/{shape[0]} coupes, "
            f"{len(patient_labels)}/{PATIENT_COUNT} patients. Vérifie la présence des quatre archives d’IRM."
        )

    memberships = split_patients(patient_labels)
    rows = []
    seen_images = {}
    for slice_id, (patient, label, fingerprint) in sorted(slices.items()):
        split = memberships[patient]
        previous_split, previous_id = seen_images.setdefault(fingerprint, (split, slice_id))
        if previous_split != split:
            raise ValueError(
                f"Les coupes {previous_id}.mat et {slice_id}.mat sont identiques dans des ensembles différents."
            )
        rows.append(
            {
                "index": slice_id - 1,
                "slice_id": slice_id,
                "patient_id": patient,
                "label": label,
                "split": split,
            }
        )

    summary = {
        "source": "10.6084/m9.figshare.1512427.v8",
        "seed": SEED,
        "total": {"slices": len(rows), "patients": len(patient_labels)},
        "native_square_sizes": dict(sorted(original_sizes.items())),
        "prepared_size": IMAGE_SIZE,
        "roi_margin_per_side": ROI_MARGIN,
        "splits": {},
    }
    for split in SPLITS:
        subset = [row for row in rows if row["split"] == split]
        summary["splits"][split] = {
            name: {
                "slices": sum(row["label"] == label for row in subset),
                "patients": len({row["patient_id"] for row in subset if row["label"] == label}),
            }
            for label, name in enumerate(CLASS_NAMES)
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        for name, array in (("full", full), ("roi", roi), ("masks", masks)):
            np.save(staging / f"{name}.npy", array, allow_pickle=False)
        (staging / "dataset_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        inspect_images(staging / "inspection.png", rows, full, roi, masks)
        with (staging / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        # Publish the manifest only after the arrays are saved.
        output.mkdir(exist_ok=True)
        for file in sorted(staging.iterdir(), key=lambda file: file.name == "manifest.csv"):
            file.replace(output / file.name)

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("data/raw"),
        help="Dossier des .mat / ZIP ou archive Figshare",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/prepared"), help="Dossier des données préparées"
    )
    args = parser.parse_args()
    try:
        summary = prepare(args.raw, args.output)
    except (BadZipFile, ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Préparation impossible. {error}\n")

    for split, counts in summary["splits"].items():
        n_patients = sum(values["patients"] for values in counts.values())
        n_slices = sum(values["slices"] for values in counts.values())
        print(f"{split:5}  {n_patients:3} patients  {n_slices:4} coupes")
    print(f"Données préparées dans {args.output}. Ouvre inspection.png pour vérifier le recadrage.")


if __name__ == "__main__":
    main()
