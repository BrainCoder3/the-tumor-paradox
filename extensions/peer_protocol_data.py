"""Native Cheng ZIP adapter using the pinned companion preprocessing functions."""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


PROJECT = Path(__file__).resolve().parent
UPSTREAM = PROJECT / "upstream_reference"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

from src.data.augmentation import apply_augmentation, sample_parameters
from src.data.config import load_config
from src.data.loader import CLASS_NAMES, load_mat_slice
from src.data.normalization import NormalizedSlice, normalize_foreground
from src.data.roi import extract_roi


DEFAULT_MANIFEST = Path("runs/peer_protocol/splits/local_manifest.csv")
DEFAULT_SLICE_MANIFEST = Path("runs/peer_protocol/splits/slice_splits.csv")
DEFAULT_CACHE = Path("data/peer_protocol_cache")
PREPROCESSING_CONFIG = UPSTREAM / "configs/preprocessing.json"


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _csv_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _parse_row(row):
    result = {
        "index": int(row["index"]),
        "slice_id": int(row["slice_id"]),
        "patient_id": str(row["patient_id"]),
        "label": int(row["label"]),
        "split": row["split"],
        "fold": row.get("fold") or "",
    }
    if (
        result["slice_id"] != result["index"] + 1
        or not result["patient_id"]
        or result["label"] not in (0, 1, 2)
        or result["split"] not in ("development", "test")
    ):
        raise ValueError(f"Invalid manifest row: {result!r}")
    if (
        result["split"] == "test"
        and result["fold"]
        or result["fold"] not in ("", *(f"fold_{i}" for i in range(1, 6)))
    ):
        raise ValueError(f"Invalid fold assignment for slice {result['slice_id']}.")
    return result


def read_manifest(path=DEFAULT_MANIFEST):
    rows = [_parse_row(row) for row in _csv_rows(path)]
    if sorted(row["slice_id"] for row in rows) != list(range(1, 3065)):
        raise ValueError("Expected the complete 3,064-slice Cheng inventory.")
    patients = {}
    for row in rows:
        assignment = (row["label"], row["split"], row["fold"])
        if patients.setdefault(row["patient_id"], assignment) != assignment:
            raise ValueError("Every patient must have one consistent class and assignment.")
    if len(patients) != 233:
        raise ValueError("Expected 233 patient identifiers.")
    return sorted(rows, key=lambda row: row["slice_id"])


def membership_digest(rows, split):
    """Fingerprint the actual slice/patient allocation independently of later fold assignment."""
    records = sorted(
        (int(row["slice_id"]), row["patient_id"], int(row["label"]))
        for row in rows
        if row["split"] == split
    )
    payload = json.dumps(records, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _slice_details(path):
    result = {}
    for row in _csv_rows(path):
        relative = row["relative_path"]
        dimensions = re.fullmatch(r"(\d+)\s*[×x]\s*(\d+)", row["native_dimensions"])
        slice_id = int(Path(relative).stem)
        if dimensions is None or slice_id in result:
            raise ValueError(f"Invalid native dimensions or repeated slice: {relative}.")
        shape = tuple(map(int, dimensions.groups()))
        if shape not in ((512, 512), (256, 256)):
            raise ValueError(f"Unexpected native Cheng shape {shape}.")
        result[slice_id] = {
            "sample_id": relative,
            "shape": shape,
            "patient_id": row["patient_id"],
            "class": row["tumor_class"],
            "split": row["split"],
        }
    return result


def _archive_members(archives):
    members = {}
    for path, archive in archives.items():
        for member in archive.infolist():
            name = Path(member.filename)
            if name.suffix.lower() == ".mat" and name.stem.isdecimal():
                slice_id = int(name.stem)
                if slice_id in members:
                    raise ValueError(f"Duplicate archive entry for slice {slice_id}.")
                members[slice_id] = (archive, member, f"Data/raw/chang/{path.stem}/{name.name}")
    if set(members) != set(range(1, 3065)):
        raise ValueError("Expected the four complete Cheng MRI ZIP archives.")
    return members


def _cache_metadata(cache_dir, split):
    path = Path(cache_dir) / split / "metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if (
        metadata["version"] != 1
        or metadata["split"] != split
        or metadata["preprocessing_config_sha256"] != sha256_file(PREPROCESSING_CONFIG)
    ):
        raise ValueError(f"Incompatible preprocessing cache {path.parent}.")
    return metadata


def validate_cache_for_manifest(cache_dir, rows, split):
    metadata = _cache_metadata(cache_dir, split)
    if metadata["membership_sha256"] != membership_digest(rows, split):
        raise ValueError("Cached slice membership differs from the requested manifest.")
    return metadata


def prepare_cache(cache_dir, manifest, slice_manifest, raw_dir, split):
    """Decode only the requested partition and stage native float32/bool arrays on disk."""
    if split not in ("development", "test"):
        raise ValueError("Specify one partition explicitly.")
    rows = read_manifest(manifest)
    selected = [row for row in rows if row["split"] == split]
    expected = (2445, 186) if split == "development" else (619, 47)
    if (len(selected), len({row["patient_id"] for row in selected})) != expected:
        raise ValueError(f"Unexpected {split} cohort size.")
    details = _slice_details(slice_manifest)
    if set(details) != {row["slice_id"] for row in rows}:
        raise ValueError("Native-details manifest coverage disagrees with local manifest.")

    config = load_config(PREPROCESSING_CONFIG)
    root = Path(cache_dir)
    destination = root / split
    if destination.exists():
        validate_cache_for_manifest(root, rows, split)
        print(f"Verified existing {split} cache at {destination}.", flush=True)
        return destination
    root.mkdir(parents=True, exist_ok=True)

    shapes = Counter(details[row["slice_id"]]["shape"] for row in selected)
    with TemporaryDirectory(prefix=f".{split}-cache-", dir=root) as temp:
        staging = Path(temp) / split
        staging.mkdir()
        arrays = {}
        for shape, count in shapes.items():
            key = f"{shape[0]}x{shape[1]}"
            arrays[shape] = {
                field: np.lib.format.open_memmap(
                    staging / f"{key}-{field}.npy", mode="w+", dtype=dtype, shape=(count, *shape)
                )
                for field, dtype in (
                    ("image", np.float32),
                    ("mask", np.bool_),
                    ("foreground", np.bool_),
                )
            }
        records = {}
        offsets = Counter()
        try:
            with ExitStack() as stack:
                archives = {
                    path: stack.enter_context(ZipFile(path))
                    for path in sorted(Path(raw_dir).glob("brainTumorDataPublic_*.zip"))
                }
                members = _archive_members(archives)
                for count, row in enumerate(selected, 1):
                    slice_id = row["slice_id"]
                    detail = details[slice_id]
                    expected_class = CLASS_NAMES[row["label"] + 1]
                    archive, member, sample_id = members[slice_id]
                    if (
                        detail["patient_id"] != row["patient_id"]
                        or detail["class"] != expected_class
                        or detail["split"] != split
                        or detail["sample_id"] != sample_id
                    ):
                        raise ValueError(
                            f"Contradictory location, class or patient for slice {slice_id}."
                        )
                    payload = archive.read(member)
                    shape = detail["shape"]
                    raw = load_mat_slice(
                        Path(sample_id),
                        include_mask=True,
                        expected_patient=row["patient_id"],
                        expected_class=expected_class,
                        expected_shape=shape,
                        stream=io.BytesIO(payload),
                    )
                    normalized = normalize_foreground(
                        raw.image, min_foreground_std=config.min_foreground_std
                    )
                    if raw.mask is None or not raw.mask.any():
                        raise ValueError(f"Empty tumor annotation for slice {slice_id}.")
                    offset = offsets[shape]
                    arrays[shape]["image"][offset] = normalized.image
                    arrays[shape]["mask"][offset] = raw.mask
                    arrays[shape]["foreground"][offset] = normalized.foreground
                    records[str(slice_id)] = {
                        "shape": shape,
                        "offset": offset,
                        "patient_id": row["patient_id"],
                        "label": row["label"],
                        "sample_id": sample_id,
                        "mean": normalized.foreground_mean,
                        "std": normalized.foreground_std,
                        "source_sha256": hashlib.sha256(payload).hexdigest(),
                    }
                    offsets[shape] += 1
                    if count % 128 == 0:
                        print(f"{split}: {count}/{len(selected)} native slices cached", flush=True)
                        for group in arrays.values():
                            for mapped in group.values():
                                mapped.flush()
            if offsets != shapes:
                raise ValueError("Incomplete normalization cache.")
        finally:
            # Close files before publishing the directory, including on Windows.
            for group in arrays.values():
                for mapped in group.values():
                    mapped.flush()
                    mapped._mmap.close()
        metadata = {
            "version": 1,
            "split": split,
            "membership_sha256": membership_digest(rows, split),
            "source_manifest_sha256": sha256_file(manifest),
            "source_slice_manifest_sha256": sha256_file(slice_manifest),
            "preprocessing_config_sha256": config.sha256,
            "records": records,
            "shape_counts": {f"{h}x{w}": amount for (h, w), amount in shapes.items()},
            "normalization": "upstream per-slice nonzero-foreground native float32 z-score",
        }
        (staging / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(destination)
    print(
        f"Published {len(selected)} normalized native {split} slices at {destination}.", flush=True
    )
    return destination


def _resize(image, mask, foreground, size):
    """Explicit resource-limited fallback; native geometry remains the default."""
    shape = (size, size)
    if image.shape == shape:
        return image, mask, foreground
    intensity = torch.from_numpy(image.copy())[None, None]
    result = F.interpolate(
        intensity, size=shape, mode="bilinear", align_corners=False, antialias=True
    )[0, 0].numpy()

    def coverage(binary):
        return (
            F.adaptive_avg_pool2d(torch.from_numpy(binary.copy()).float()[None, None], shape)[0, 0]
            > 0
        ).numpy()

    foreground = coverage(foreground)
    result[~foreground] = 0
    return result, None if mask is None else coverage(mask), foreground


class PeerDataset(Dataset):
    """Read mmap slices, apply the original deterministic augmentation, and crop natively."""

    def __init__(
        self,
        cache_dir,
        rows,
        view="whole",
        size=None,
        training=False,
        seed=42,
        fold="final",
        epoch=0,
        margin_percent=20,
        classification_only=False,
    ):
        self.rows = [_parse_row(row) for row in rows]
        splits = {row["split"] for row in self.rows}
        if len(splits) != 1:
            raise ValueError("Each dataset must contain exactly one development/test partition.")
        split = next(iter(splits))
        if training and split != "development":
            raise ValueError("The test cohort is evaluation-only.")
        if view not in ("whole", "roi") or (
            size is not None and (type(size) is not int or size < 9)
        ):
            raise ValueError(
                "Specify a native whole/ROI view or an explicit square fallback size >=9."
            )
        if type(classification_only) is not bool:
            raise ValueError("classification_only must be a boolean.")
        self.config = load_config(PREPROCESSING_CONFIG)
        if view == "roi" and margin_percent not in self.config.margins:
            raise ValueError(f"ROI margin must belong to {self.config.margins}.")
        self.view, self.size, self.training = view, size, training
        self.seed, self.fold, self.epoch, self.margin_percent = seed, fold, epoch, margin_percent
        # Whole slices need the foreground; ROI extraction also needs the expert mask.
        fields = (
            ("image", "foreground")
            if classification_only and view == "whole"
            else ("image", "mask", "foreground")
        )
        metadata = _cache_metadata(cache_dir, split)
        self.records = metadata["records"]
        self.arrays = {}
        for row in self.rows:
            record = self.records[str(row["slice_id"])]
            if record["patient_id"] != row["patient_id"] or record["label"] != row["label"]:
                raise ValueError("Cached patient or class differs from the requested row.")
            shape = tuple(record["shape"])
            if shape not in self.arrays:
                key = f"{shape[0]}x{shape[1]}"
                self.arrays[shape] = {
                    field: np.load(
                        Path(cache_dir) / split / f"{key}-{field}.npy",
                        mmap_mode="r",
                        allow_pickle=False,
                    )
                    for field in fields
                }

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        row = self.rows[index]
        record = self.records[str(row["slice_id"])]
        native_shape = tuple(record["shape"])
        arrays = self.arrays[native_shape]
        offset = record["offset"]
        normalized = NormalizedSlice(
            arrays["image"][offset], arrays["foreground"][offset], record["mean"], record["std"]
        )
        image, foreground = normalized.image, normalized.foreground
        mask = arrays["mask"][offset] if "mask" in arrays else None
        if self.training:
            parameters = sample_parameters(
                self.config.augmentation,
                global_seed=self.seed,
                run_id=self.fold,
                epoch=self.epoch,
                sample_id=record["sample_id"],
                flip_evidence=None,
            )
            image, foreground, mask, _ = apply_augmentation(normalized, parameters, mask=mask)

        crop_bounds = None
        if self.view == "roi":
            image, mask, crop = extract_roi(image, mask, self.margin_percent)
            box = crop.expanded_box
            foreground = foreground[box.slices]
            crop_bounds = (box.top, box.left, box.bottom, box.right)
        if self.size is not None:
            image, mask, foreground = _resize(image, mask, foreground, self.size)
        return {
            "image": image.copy(order="C"),
            "mask": None if mask is None else mask.copy(order="C"),
            "foreground": foreground.copy(order="C"),
            "label": row["label"],
            "patient_id": row["patient_id"],
            "slice_id": row["slice_id"],
            "sample_id": record["sample_id"],
            "native_shape": native_shape,
            "crop_bounds": crop_bounds,
            "mean": record["mean"],
            "std": record["std"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--slice-manifest", type=Path, default=DEFAULT_SLICE_MANIFEST)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--split", choices=("development", "test"), required=True)
    args = parser.parse_args()
    prepare_cache(args.cache, args.manifest, args.slice_manifest, args.raw, args.split)
