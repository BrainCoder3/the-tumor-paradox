"""Create or verify the content baseline for the accepted Phase 4.3 split.

A baseline establishes integrity from its creation onward. It cannot establish
historical authenticity. Verification reads raw bytes without decoding images
or writing to the project.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import stat
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import ClassVar, Literal


BASELINE = "Data/dataset_integrity.json"
SPLIT_CONFIG = "split_config.json"
CSV_COLUMNS = {
    "patient_splits.csv": ("patient_id", "tumor_class", "slice_count", "split", "fold"),
    "slice_splits.csv": (
        "relative_path", "patient_id", "tumor_class", "native_dimensions", "split", "fold",
    ),
}
SCHEMA_VERSION = 1
VerificationScope = Literal["full", "development", "remote_development"]
DEVELOPMENT_SCOPES = ("development", "remote_development")
COHORT_METADATA = (BASELINE, *(f"Data/{name}" for name in (*CSV_COLUMNS, SPLIT_CONFIG)))
# Exact accepted baseline bytes. The baseline in turn binds all three split manifests.
COLAB_BASELINE_SHA256 = "c18907105f0fede52cb0041a00c5ca5c0c42eae60697820437b1eef200e7d7be"
COLAB_COHORT_COUNTS = (233, 3064, 186, 2445, 47, 619)
FileIdentity = tuple[int, int, int, int, int]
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
    scope: ClassVar[VerificationScope] = "full"
    patients: int
    slices: int
    dataset_content_sha256: str

    def __str__(self):
        return (
            f"{self.slices:,} MRI files from {self.patients:,} patients | "
            f"content SHA-256 {self.dataset_content_sha256}"
        )


@dataclass(frozen=True)
class DevelopmentIntegritySummary(IntegritySummary):
    """Counts describe the baseline cohort. Only development contents were checked."""

    scope: ClassVar[VerificationScope] = "development"
    development_patients: int
    test_patients: int
    test_files_opened: int
    _root: Path
    _manifest_payloads: tuple[tuple[str, bytes], ...]
    _development_files: dict[str, FileIdentity]

    @property
    def development_paths(self) -> tuple[str, ...]:
        return tuple(self._development_files)

    def manifest_bytes(self, name: str) -> bytes:
        """Return the exact metadata snapshot used to derive the allowlist."""
        return dict(self._manifest_payloads)[name]

    def __str__(self):
        return (
            f"Verification scope: {self.scope}\n"
            "Split manifest verification: passed\n"
            f"Development patients: {self.development_patients}\n"
            f"Development MRI files verified: {len(self._development_files)}\n"
            f"Independent test patients: {self.test_patients}\n"
            f"Independent test MRI files opened: {self.test_files_opened}\n"
            "Independent test MRI contents verified: no\n"
            f"Saved baseline aggregate SHA-256 (checked from records): {self.dataset_content_sha256}"
        )

    @contextmanager
    def open_slice(self, relative: str):
        """Open a verified development slice and reject replacement since verification."""
        identity = self._development_files.get(relative)
        _require(identity is not None, f"Path is outside the verified development inventory: {relative!r}.")
        with open_project_file_without_links(self._root, relative, expected_identity=identity) as stream:
            yield stream


@dataclass(frozen=True)
class RemoteDevelopmentIntegritySummary(DevelopmentIntegritySummary):
    scope: ClassVar[VerificationScope] = "remote_development"
    held_out_metadata_slices: int

    def __str__(self):
        return (
            f"{super().__str__()}\n"
            f"Independent test slices accounted for by metadata: {self.held_out_metadata_slices}\n"
            "Independent test MRI files in remote inventory: 0"
        )


@dataclass(frozen=True)
class ColabDatasetInventory:
    root: Path
    mri_root: Path
    metadata: dict[str, bytes]
    development: dict[str, dict]
    held_out_paths: frozenset[str]
    patients: int
    development_patients: int
    held_out_patients: int
    dataset_content_sha256: str


def _require(condition, message):
    if not condition:
        raise IntegrityError(message)


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _relative_parts(relative):
    _require(isinstance(relative, str), "Expected a project-relative path string.")
    path = PurePosixPath(relative)
    _require(
        bool(path.parts) and not path.is_absolute() and ".." not in path.parts
        and path.as_posix() == relative and not any(char in relative for char in "\\:\x00"),
        f"Invalid project-relative path {relative!r}.",
    )
    return path.parts


def _project_path(root, relative):
    location = root.joinpath(*_relative_parts(relative))
    resolved = location.resolve()
    _require(resolved.is_relative_to(root), f"Path escapes the project root: {relative}.")
    _require(resolved == location, f"Unexpected symbolic link in project path: {relative}.")
    return location


def _file_identity(info: os.stat_result) -> FileIdentity:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _require_single_link_file(info, relative):
    _require(stat.S_ISREG(info.st_mode), f"Path is not a regular file: {relative}.")
    _require(info.st_nlink == 1, f"Unexpected hard link for project file: {relative}.")


@contextmanager
def open_project_file_without_links(root: Path, relative: str, *, expected_identity: FileIdentity | None = None):
    """Read a regular file without following directory or file links on Ubuntu/Colab."""
    *parents, filename = _relative_parts(relative)
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        directory = os.open(root, directory_flags)
        stack.callback(os.close, directory)
        for name in parents:
            directory = os.open(name, directory_flags, dir_fd=directory)
            stack.callback(os.close, directory)
        before = os.stat(filename, dir_fd=directory, follow_symlinks=False)
        _require_single_link_file(before, relative)
        identity = _file_identity(before)
        _require(expected_identity is None or identity == expected_identity,
                 f"Verified development file changed since verification: {relative}.")
        with open(filename, "rb", opener=lambda path, flags: os.open(
            path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )) as stream:
            opened = os.fstat(stream.fileno())
            _require_single_link_file(opened, relative)
            _require(_file_identity(opened) == identity, f"Project file changed while opening: {relative}.")
            yield stream
            after = os.stat(filename, dir_fd=directory, follow_symlinks=False)
            _require(_file_identity(after) == identity, f"Project file changed while reading: {relative}.")


def _read_bytes(path, label, *, no_links_from=None):
    try:
        if no_links_from is not None:
            relative = path.relative_to(no_links_from).as_posix()
            with open_project_file_without_links(no_links_from, relative) as stream:
                return stream.read()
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


def validate_partition_folds(config, patients):
    """Validate cohort labels, development folds and their accepted patient counts."""
    _require(isinstance(config, dict), "Invalid accepted split configuration.")
    count = config.get("number_of_folds")
    _require(type(count) is int and 2 <= count <= len(patients),
             "The accepted split must define at least two valid development folds.")
    folds = tuple(f"fold_{index}" for index in range(1, count + 1))
    for pid, row in patients.items():
        split, fold = row["split"], row["fold"]
        _require((split == "development" and fold in folds) or (split == "test" and fold == ""),
                 f"Invalid cohort or fold for patient {pid!r}.")
    stage_a = Counter(row["split"] for row in patients.values())
    stage_b = Counter(row["fold"] for row in patients.values() if row["split"] == "development")
    for actual, keys, field in (
        (stage_a, {"development", "test"}, "stage_a_patient_counts"),
        (stage_b, set(folds), "stage_b_patient_counts"),
    ):
        saved = config.get(field)
        _require(set(actual) == keys and isinstance(saved, dict) and actual == saved
                 and all(type(value) is int for value in saved.values()),
                 "Patient assignments disagree with the accepted cohort or fold counts.")
    return folds


def _accepted_split(root, expected_hashes=None, *, development_only=False, metadata_only=False):
    payloads = {}
    hashes = {}
    for name in (*CSV_COLUMNS, SPLIT_CONFIG):
        path = _project_path(root, f"Data/{name}")
        payloads[name] = _read_bytes(path, f"split manifest Data/{name}",
                                     no_links_from=root if development_only else None)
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
    _require(mri_root.is_relative_to(root / "Data" / "raw") and (metadata_only or mri_root.is_dir()),
             "Missing or invalid MRI directory under Data/raw.")

    patients = {}
    for row in _csv_rows(payloads["patient_splits.csv"], "patient_splits.csv"):
        patient = row["patient_id"]
        _require(patient and patient not in patients,
                 "Empty or duplicate patient ID in patient_splits.csv.")
        patients[patient] = row

    if development_only:
        validate_partition_folds(config, patients)
        _require(all(pid == pid.strip() and pid.isprintable() for pid in patients),
                 "Invalid patient ID in the accepted split.")

    counts = dict.fromkeys(patients, 0)
    paths = set()
    development_paths = set()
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
        if row["split"] == "development":
            development_paths.add(name)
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
    return manifest_fields, sorted(paths), mri_root, development_paths, patients, payloads


def _inventory_sha256(records):
    serialized = json.dumps(records, sort_keys=True, ensure_ascii=True,
                            allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _hash_stream(stream):
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        size += len(block)
        digest.update(block)
    return size, digest.hexdigest()


def _file_fingerprint(path):
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        size, digest = _hash_stream(stream)
        after = path.stat()
    # Catch ordinary replacements and writes during the read.
    _require(
        size == before.st_size and _file_identity(before) == _file_identity(after),
        "MRI file changed while being hashed.",
    )
    return size, digest


def _scan_mri(root, mri_root, paths, baseline=None, *, development_paths=None):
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
    development_files = {}
    for name in paths:
        try:
            path = _project_path(root, name)
            if not stat.S_ISREG(path.stat().st_mode):
                report("MRI path is not a regular file", name)
                continue
            if development_paths is None:
                size, digest = _file_fingerprint(path)
            elif name in development_paths:
                with open_project_file_without_links(root, name) as stream:
                    info = os.fstat(stream.fileno())
                    size, digest = _hash_stream(stream)
                    _require(size == info.st_size, "MRI file changed while being hashed.")
                development_files[name] = _file_identity(info)
            else:
                continue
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
    return records, development_files


def _summary(manifest):
    return IntegritySummary(manifest["patients"], manifest["slices"],
                            manifest["dataset_content_sha256"])


def create_baseline(project_root: str | Path) -> IntegritySummary:
    """Create the baseline once, publishing it atomically without replacement."""
    root = Path(project_root).resolve()
    destination = _project_path(root, BASELINE)
    if os.path.lexists(destination):
        raise IntegrityError(f"Integrity baseline already exists at {BASELINE}.")

    fields, paths, mri_root, *_ = _accepted_split(root)
    records, _ = _scan_mri(root, mri_root, paths)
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


def _baseline_metadata(root, *, development_only, metadata_only=False, pinned=False):
    baseline_path = _project_path(root, BASELINE)
    baseline_bytes = _read_bytes(baseline_path, f"integrity baseline {BASELINE}",
                                 no_links_from=root if development_only else None)
    if pinned:
        _require(hashlib.sha256(baseline_bytes).hexdigest() == COLAB_BASELINE_SHA256,
                 "The baseline byte SHA-256 differs from the reviewed Colab fingerprint.")
    manifest = _read_json(baseline_bytes, BASELINE)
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
    fields, paths, mri_root, development_paths, patients, payloads = _accepted_split(
        root, hashes, development_only=development_only, metadata_only=metadata_only,
    )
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
    return manifest, baseline_bytes, paths, mri_root, development_paths, patients, payloads, by_path


def read_colab_dataset_inventory(project_root: str | Path) -> ColabDatasetInventory:
    """Read only the pinned baseline and its accepted manifests."""
    root = Path(project_root).resolve()
    manifest, baseline_bytes, paths, mri_root, development, patients, payloads, records = _baseline_metadata(
        root, development_only=True, metadata_only=True, pinned=True,
    )
    cohort = Counter(row["split"] for row in patients.values())
    held_out = frozenset(paths).difference(development)
    _require((len(patients), len(paths), cohort["development"], len(development), cohort["test"], len(held_out))
             == COLAB_COHORT_COUNTS, "The Colab cohort differs from the accepted development and held-out counts.")
    metadata = {BASELINE: baseline_bytes, **{f"Data/{name}": data for name, data in payloads.items()}}
    return ColabDatasetInventory(
        root, mri_root, metadata, {name: records[name] for name in paths if name in development},
        held_out, len(patients), cohort["development"], cohort["test"], manifest["dataset_content_sha256"],
    )


def check_colab_dataset_layout(inventory: ColabDatasetInventory, *, local_source: bool = False) -> None:
    """Check filesystem metadata only. Local packaging permits the known held-out inventory."""
    root = inventory.root
    _require(inventory.mri_root.is_dir(), "Missing MRI directory under Data/raw.")

    def walk_error(error):
        raise IntegrityError(f"Cannot scan the MRI inventory: {error.strerror}.") from error

    scan_root = root / "Data" / "raw" if local_source else root / "Data"
    for directory, subdirectories, filenames in os.walk(scan_root, onerror=walk_error):
        directory = Path(directory)
        for name in subdirectories:
            _require(not (directory / name).is_symlink(), "Symbolic link in the Colab dataset layout.")
        for name in filenames:
            path = directory / name
            _require(not path.is_symlink(), "Symbolic link in the Colab dataset layout.")
            if path.suffix.lower() != ".mat":
                continue
            relative = path.relative_to(root).as_posix()
            if relative in inventory.held_out_paths:
                _require(local_source, "Held-out MRI present in the remote inventory.")
            else:
                _require(relative in inventory.development, "Unexpected MRI file in the Colab dataset layout.")
    for name, record in inventory.development.items():
        try:
            info = _project_path(root, name).lstat()
        except FileNotFoundError as error:
            raise IntegrityError(f"Missing approved development MRI: {name}.") from error
        _require_single_link_file(info, name)
        _require(info.st_size == record["size_bytes"], f"Development MRI file size mismatch: {name}.")


def verify_baseline(project_root: str | Path, *, scope: VerificationScope = "full") -> IntegritySummary:
    """Verify the immutable baseline using the explicitly selected physical inventory."""
    _require(type(scope) is str and scope in ("full", *DEVELOPMENT_SCOPES),
             f"Unsupported integrity verification scope: {scope!r}.")
    if scope == "remote_development":
        inventory = read_colab_dataset_inventory(project_root)
        check_colab_dataset_layout(inventory)
        checked, files = _scan_mri(inventory.root, inventory.mri_root, list(inventory.development),
                                  inventory.development, development_paths=inventory.development)
        _require({row["path"] for row in checked} == inventory.development.keys(),
                 "MRI content checks disagree with the accepted development inventory.")
        return RemoteDevelopmentIntegritySummary(
            inventory.patients, len(files) + len(inventory.held_out_paths), inventory.dataset_content_sha256,
            inventory.development_patients, inventory.held_out_patients, 0, inventory.root,
            tuple((Path(name).name, data) for name, data in inventory.metadata.items()), files,
            len(inventory.held_out_paths),
        )
    development_only = scope == "development"
    root = Path(project_root).resolve()
    manifest, _, paths, mri_root, development_paths, patients, payloads, by_path = _baseline_metadata(
        root, development_only=development_only,
    )
    checked, development_files = _scan_mri(root, mri_root, paths, by_path,
                                           development_paths=development_paths if development_only else None)
    if development_only:
        checked_paths = {record["path"] for record in checked}
        _require(checked_paths == development_paths,
                 "MRI content checks disagree with the development inventory.")
        counts = Counter(row["split"] for row in patients.values())
        return DevelopmentIntegritySummary(
            manifest["patients"], manifest["slices"], manifest["dataset_content_sha256"],
            counts["development"], counts["test"], len(checked_paths - development_paths),
            root, tuple(payloads.items()), development_files,
        )
    return _summary(manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("create", "verify"))
    parser.add_argument("--scope", choices=("full", *DEVELOPMENT_SCOPES), default="full")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent,
                        help="Project root (defaults to the directory containing this script).")
    args = parser.parse_args(argv)
    try:
        if args.operation == "create":
            if args.scope != "full":
                parser.error("Creating a baseline requires full scope.")
            summary = create_baseline(args.project_root)
            print(f"Created {BASELINE} | {summary}")
        else:
            summary = verify_baseline(args.project_root, scope=args.scope)
            if isinstance(summary, DevelopmentIntegritySummary):
                print(summary)
            else:
                print(f"Verified {BASELINE} | {summary}")
    except (IntegrityError, OSError, RuntimeError) as error:
        parser.exit(1, f"Dataset integrity check failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
