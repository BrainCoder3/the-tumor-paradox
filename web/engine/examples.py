"""Publish nine de-identified MRI slices and their aligned expert masks."""

import io
import math
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from data import IMAGE_SIZE, ROI_MARGIN, prepare_images, read_mat_slice


def choose_examples(test_rows, masks):
    """Largest annotated slice per patient, then approximate size quantiles per class."""
    by_patient = defaultdict(list)
    for row in test_rows:
        by_patient[row["patient_id"]].append(row)

    def area(row):
        return int(masks[int(row["index"])].sum())

    representatives = [max(rows, key=area) for rows in by_patient.values()]
    for label in range(3):
        group = sorted(
            (r for r in representatives if int(r["label"]) == label), key=area
        )
        for fraction in (0.5, 0.25, 0.75):
            yield group[round((len(group) - 1) * fraction)]


def raw_slice(raw, number):
    filename = f"{number}.mat"
    if (raw / filename).is_file():
        return (raw / filename).read_bytes()
    for path in sorted(raw.glob("*.zip")):
        with ZipFile(path) as archive:
            for name in archive.namelist():
                if Path(name).name == filename:
                    return archive.read(name)
                if name.lower().endswith(".zip"):
                    with ZipFile(io.BytesIO(archive.read(name))) as nested:
                        for member in nested.namelist():
                            if Path(member).name == filename:
                                return nested.read(member)
    raise FileNotFoundError(f"Place the Cheng archives in {raw}")


def crop_box(mask):
    # The prepared ROI comes from the native image, before the whole slice is resized.
    y, x = np.where(mask)
    height, width = int(np.ptp(y)) + 1, int(np.ptp(x)) + 1
    side = min(mask.shape[0], math.ceil(max(height, width) * (1 + 2 * ROI_MARGIN)))
    left = min(max(0, int(x.min()) - (side - width) // 2), mask.shape[1] - side)
    top = min(max(0, int(y.min()) - (side - height) // 2), mask.shape[0] - side)
    return (left, top, side)


def preview(image, destination):
    foreground = image != 0
    low, high = np.percentile(image[foreground], (1, 99))
    if high <= low:
        low, high = image.min(), image.max()
    normalized = np.clip((image - low) / (high - low), 0, 1)
    normalized[~foreground] = 0
    Image.fromarray(np.rint(normalized * 255).astype(np.uint8)).save(destination)


def export_examples(root, destination, test_rows):
    prepared = root / "data/prepared"
    masks = np.load(prepared / "masks.npy", mmap_mode="r")
    arrays = [
        np.load(prepared / f"{name}.npy", mmap_mode="r") for name in ("full", "roi")
    ]
    selected = list(choose_examples(test_rows, masks))
    assert len({row["patient_id"] for row in selected}) == len(selected) == 9
    cases = []
    with (destination / "cases.bin").open("wb") as stream:
        for i, row in enumerate(selected, 1):
            index = int(row["index"])
            payload = raw_slice(root / "data/raw", int(row["slice_id"]))
            patient, label, image, mask = read_mat_slice(payload)
            assert (patient, label) == (row["patient_id"], int(row["label"]))
            full, roi, full_mask = prepare_images(image, mask)
            for actual, expected in zip(
                (full, roi, full_mask), (*arrays, masks), strict=True
            ):
                np.testing.assert_array_equal(actual, expected[index])
            left, top, side = crop_box(mask)
            cropped = Image.fromarray(mask[top : top + side, left : left + side])
            roi_mask = np.asarray(
                cropped.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
            )
            for image_array in (full, roi, full_mask, roi_mask):
                stream.write(image_array.astype(np.uint8).tobytes())
            key = f"case-{i:02d}"
            preview(image, destination / f"{key}.png")
            cases.append(
                {
                    "id": key,
                    "label": label,
                    "box": [coord / image.shape[0] for coord in (left, top, side)],
                }
            )
    return cases
