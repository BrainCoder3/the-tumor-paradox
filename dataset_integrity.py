"""Create or verify the content baseline for the accepted Phase 4.3 split.

A baseline establishes integrity from its creation onward. It cannot establish
historical authenticity. Verification reads raw bytes without decoding images,
returning patient assignments, or writing to the project.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import stat
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


BASELINE = "Data/dataset_integrity.json"
SPLIT_CONFIG = "split_config.json"
CSV_COLUMNS = {
    "patient_splits.csv": ("patient_id", "tumor_class", "slice_count", "split", "fold"),
    "slice_splits.csv": (
        "relative_path", "patient_id", "tumor_class", "native_dimensions", "split", "fold",
    ),
}
SCHEMA_VERSION = 1
CANONICAL_SERIALIZATION = (
    "SHA-256 of the UTF-8 bytes of one JSON array with no trailing newline. "
    "Sort records by project-relative POSIX path in Unicode code-point order. "
    "Each object has path, size_bytes (integer), and sha256 (lowercase hex). "
    "Serialize using json.dumps with sort_keys=True, ensure_ascii=True, "
    "allow_nan=False and separators=(',', ':')."
)


class IntegrityError(ValueError):
    """A dataset, split manifest, or baseline failed an integrity check."""


@dataclass(frozen=True)
class IntegritySummary:
    patients: int
    slices: int
    dataset_content_sha256: str

    def __str__(self):
        return (
            f"{self.slices:,} MRI files from {self.patients:,} patients | "
            f"content SHA-256 {self.dataset_content_sha256}"
        )


def _require(condition, message):
    if not condition:
        raise IntegrityError(message)


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _project_path(root, relative):
    _require(isinstance(relative, str), "Expected a project-relative path string.")
    path = PurePosixPath(relative)
    _require(
        bool(path.parts) and not path.is_absolute() and ".." not in path.parts
        and path.as_posix() == relative and not any(char in relative for char in "\\:\x00"),
        f"Invalid project-relative path {relative!r}.",
    )
    location = root.joinpath(*path.parts)
    resolved = location.resolve()
    _require(resolved.is_relative_to(root), f"Path escapes the project root: {relative}.")
    _require(resolved == location, f"Unexpected symbolic link in project path: {relative}.")
    return location


def _read_bytes(path, label):
    try:
        return path.read_bytes()
    except FileNotFoundError as error:
        raise IntegrityError(f"Missing {label}.") from error
    except OSError as error:
        raise IntegrityError(f"Cannot read {label}: {error.strerror}.") from error


def _read_json(data, label):
    def unique_keys(pairs):
        obj = {}
        for key, value in pairs:
            _require(key not in obj, f"Duplicate JSON key in {label}: {key!r}.")
            obj[key] = value
        return obj

    try:
        result = json.loads(data, object_pairs_hook=unique_keys)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise IntegrityError(f"Invalid JSON in {label}.") from error
    _require(isinstance(result, dict), f"Expected a JSON object in {label}.")
    return result


def _csv_rows(data, name):
    try:
        reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
        columns = CSV_COLUMNS[name]
        _require(next(reader, None) == list(columns), f"Unexpected columns in {name}.")
        for row in reader:
            _require(len(row) == len(columns), f"Invalid row {reader.line_num} in {name}.")
            yield dict(zip(columns, row))
    except (UnicodeError, csv.Error) as error:
        raise IntegrityError(f"Invalid CSV in {name}.") from error


def _accepted_split(root, expected_hashes=None):
    payloads = {}
    hashes = {}
    for name in (*CSV_COLUMNS, SPLIT_CONFIG):
        path = _project_path(root, f"Data/{name}")
        payloads[name] = _read_bytes(path, f"split manifest Data/{name}")
        hashes[name] = hashlib.sha256(payloads[name]).hexdigest()
        if expected_hashes is not None:
            _require(hashes[name] == expected_hashes[name],
                     f"Split manifest SHA-256 mismatch: Data/{name}.")

    config = _read_json(payloads[SPLIT_CONFIG], f"Data/{SPLIT_CONFIG}")
    _require(type(config.get("schema_version")) is int and config["schema_version"] == 1
             and config.get("slice_path_base") == "project root",
             "Unsupported Phase 4.3 split configuration.")
    review = config.pop("review", None)
    _require(isinstance(review, dict) and review.get("explicitly_accepted") is True
             and _is_sha256(review.get("candidate_sha256")),
             "Split configuration is missing a valid explicit acceptance record.")
    # Match the splitting notebook's serialization before it added the review record.
    try:
        candidate = json.dumps(config, sort_keys=True, allow_nan=False).encode("utf-8")
    except ValueError as error:
        raise IntegrityError("Invalid values in the accepted split configuration.") from error
    candidate_hash = hashlib.sha256(candidate).hexdigest()
    _require(candidate_hash == review["candidate_sha256"],
             "Accepted split candidate SHA-256 mismatch.")
    _require(config.get("manifest_sha256") == {name: hashes[name] for name in CSV_COLUMNS},
             "Split CSV SHA-256 fingerprints differ from the accepted configuration.")

    dataset = config.get("dataset")
    _require(isinstance(dataset, dict) and _is_sha256(dataset.get("metadata_sha256"))
             and all(type(dataset.get(key)) is int and dataset[key] > 0
                     for key in ("patients", "slices")),
             "Invalid dataset metadata or counts in the split configuration.")
    mri_root = _project_path(root, dataset.get("mri_root"))
    _require(mri_root.is_relative_to(root / "Data" / "raw") and mri_root.is_dir(),
             "Missing or invalid MRI directory under Data/raw.")

    patients = {}
    for row in _csv_rows(payloads["patient_splits.csv"], "patient_splits.csv"):
        patient = row["patient_id"]
        _require(patient and patient not in patients,
                 "Empty or duplicate patient ID in patient_splits.csv.")
        patients[patient] = row

    counts = dict.fromkeys(patients, 0)
    paths = set()
    for row in _csv_rows(payloads["slice_splits.csv"], "slice_splits.csv"):
        name = row["relative_path"]
        path = _project_path(root, name)
        _require(path.is_relative_to(mri_root) and path.suffix.lower() == ".mat",
                 f"Slice inventory path is outside the MRI directory or lacks .mat: {name}.")
        _require(name not in paths, f"Duplicate MRI path in slice_splits.csv: {name}.")
        patient = row["patient_id"]
        _require(patient in patients and all(
            row[key] == patients[patient][key] for key in ("tumor_class", "split", "fold")
        ), f"Patient and slice assignments disagree for {name}.")
        paths.add(name)
        counts[patient] += 1

    _require(all(counts[patient] > 0 and str(counts[patient]) == row["slice_count"]
                 for patient, row in patients.items()),
             "Per-patient slice counts disagree between the accepted CSVs.")
    _require(len(patients) == dataset["patients"] and len(paths) == dataset["slices"],
             "Accepted CSV inventories disagree with the configured dataset counts.")

    manifest_fields = {
        "patients": len(patients),
        "slices": len(paths),
        "mri_root": dataset["mri_root"],
        "dataset_metadata_sha256": dataset["metadata_sha256"],
        "split_manifest_sha256": hashes,
        "accepted_split_candidate_sha256": candidate_hash,
    }
    return manifest_fields, sorted(paths), mri_root


def _inventory_sha256(records):
    serialized = json.dumps(records, sort_keys=True, ensure_ascii=True,
                            allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _file_fingerprint(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
        after = path.stat()
    # Catch ordinary replacements and writes during the read.
    _require(
        size == before.st_size
        and (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
        "MRI file changed while being hashed.",
    )
    return size, digest.hexdigest()


def _scan_mri(root, mri_root, paths, baseline=None):
    problems = {}

    def report(issue, path):
        problems.setdefault(issue, []).append(path)

    def walk_error(error):
        raise IntegrityError(f"Cannot scan the MRI inventory: {error.strerror}.") from error

    found = set()
    for directory, subdirectories, filenames in os.walk(mri_root, onerror=walk_error):
        parent = Path(directory)
        for name in subdirectories:
            path = parent / name
            if path.is_symlink():
                report("symbolic link in MRI inventory", path.relative_to(root).as_posix())
        found.update((parent / name).relative_to(root).as_posix()
                     for name in filenames if Path(name).suffix.lower() == ".mat")
    for path in sorted(found.difference(paths)):
        report("unexpected MRI file", path)

    records = []
    for name in paths:
        try:
            path = _project_path(root, name)
            if not stat.S_ISREG(path.stat().st_mode):
                report("MRI path is not a regular file", name)
                continue
            size, digest = _file_fingerprint(path)
        except FileNotFoundError:
            report("missing MRI file", name)
            continue
        except IntegrityError as error:
            report(str(error).rstrip("."), name)
            continue
        except OSError as error:
            report(f"unreadable MRI file ({error.strerror})", name)
            continue

        record = {"path": name, "size_bytes": size, "sha256": digest}
        records.append(record)
        if baseline is not None:
            if size != baseline[name]["size_bytes"]:
                report("MRI file size mismatch", name)
            if digest != baseline[name]["sha256"]:
                report("MRI SHA-256 mismatch", name)

    if problems:
        details = "; ".join(
            f"{issue} ({len(names)}): {', '.join(names[:3])}"
            + (" and more" if len(names) > 3 else "")
            for issue, names in problems.items()
        )
        raise IntegrityError(f"MRI inventory verification failed. {details}.")
    return records


def _summary(manifest):
    return IntegritySummary(manifest["patients"], manifest["slices"],
                            manifest["dataset_content_sha256"])


def create_baseline(project_root: str | Path) -> IntegritySummary:
    """Create the baseline once, publishing it atomically without replacement."""
    root = Path(project_root).resolve()
    destination = _project_path(root, BASELINE)
    if os.path.lexists(destination):
        raise IntegrityError(f"Integrity baseline already exists at {BASELINE}.")

    fields, paths, mri_root = _accepted_split(root)
    records = _scan_mri(root, mri_root, paths)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "hash_algorithm": "SHA-256",
        "canonical_serialization": CANONICAL_SERIALIZATION,
        **fields,
        "files": records,
        "dataset_content_sha256": _inventory_sha256(records),
    }
    # Like the split exporter, stage beside the destination and publish by hard link.
    with TemporaryDirectory(prefix=".integrity-", dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        staged.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")
        try:
            os.link(staged, destination)
        except FileExistsError as error:
            raise IntegrityError(f"Integrity baseline already exists at {BASELINE}.") from error
    return _summary(manifest)


def verify_baseline(project_root: str | Path) -> IntegritySummary:
    """Read and verify the baseline and its inputs, raising on any discrepancy."""
    root = Path(project_root).resolve()
    baseline_path = _project_path(root, BASELINE)
    manifest = _read_json(_read_bytes(baseline_path, f"integrity baseline {BASELINE}"), BASELINE)
    _require(type(manifest.get("schema_version")) is int
             and manifest["schema_version"] == SCHEMA_VERSION
             and manifest.get("hash_algorithm") == "SHA-256"
             and manifest.get("canonical_serialization") == CANONICAL_SERIALIZATION,
             "Unsupported integrity baseline schema, hash algorithm, or serialization.")
    try:
        created_at = datetime.fromisoformat(manifest.get("created_at_utc"))
    except (TypeError, ValueError) as error:
        raise IntegrityError("Invalid baseline creation timestamp.") from error
    _require(created_at.tzinfo == timezone.utc, "Baseline creation timestamp must be UTC.")
    hashes = manifest.get("split_manifest_sha256")
    _require(isinstance(hashes, dict) and hashes.keys() == {*CSV_COLUMNS, SPLIT_CONFIG}
             and all(_is_sha256(value) for value in hashes.values()),
             "Invalid split manifest SHA-256 inventory in the baseline.")
    fields, paths, mri_root = _accepted_split(root, hashes)
    for key, expected in fields.items():
        value = manifest.get(key)
        _require(type(value) is type(expected) and value == expected,
                 f"Baseline field {key!r} disagrees with the accepted split.")

    records = manifest.get("files")
    _require(isinstance(records, list), "Missing MRI file inventory in the baseline.")
    by_path = {}
    for record in records:
        _require(isinstance(record, dict) and record.keys() == {"path", "size_bytes", "sha256"}
                 and isinstance(record["path"], str)
                 and type(record["size_bytes"]) is int and record["size_bytes"] >= 0
                 and _is_sha256(record["sha256"]),
                 "Invalid MRI file record in the baseline.")
        name = record["path"]
        _require(name not in by_path, f"Duplicate MRI path in the baseline: {name}.")
        by_path[name] = record
    _require(list(by_path) == paths,
             "Baseline MRI paths disagree with the sorted accepted slice inventory.")
    _require(manifest.get("dataset_content_sha256") == _inventory_sha256(records),
             "Baseline aggregate dataset content SHA-256 mismatch.")
    _scan_mri(root, mri_root, paths, by_path)
    return _summary(manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("create", "verify"))
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent,
                        help="Project root (defaults to the directory containing this script).")
    args = parser.parse_args(argv)
    try:
        if args.operation == "create":
            summary = create_baseline(args.project_root)
            print(f"Created {BASELINE} | {summary}")
        else:
            summary = verify_baseline(args.project_root)
            print(f"Verified {BASELINE} | {summary}")
    except (IntegrityError, OSError, RuntimeError) as error:
        parser.exit(1, f"Dataset integrity check failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
