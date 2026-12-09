"""Copy verified commit chains between a local registry and mounted backup storage."""

import hashlib
import os
import shutil
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from time import perf_counter

from ..evaluation.config import EvaluationConfig
from .artifacts import (
    _STAGE_DIR, CommitReference, ExperimentRegistry, PersistenceError, RecoveryOffer, _create_root, _digest,
    _file_reference, _generation_document, _identifier, _int, _json_bytes, _mapping, _path,
    _read_head, _read_json, _reference, _sync_directory, _write_bytes,
)
from .config import ResolvedRunConfig


_RECEIPT = "verified-backup.json"


def _identity(attempt: Path) -> tuple[str, str, str]:
    stage, experiment, attempt_id = attempt.parts[-3:]
    if stage not in _STAGE_DIR.values() or attempt.resolve() != attempt:
        raise ValueError("Expected a non-symlinked development attempt path.")
    return stage, _identifier(experiment, "experiment ID"), _identifier(attempt_id, "attempt ID")


def _inventory(attempt: Path, objects: Path | None = None) -> tuple[CommitReference, dict]:
    """Verify every indexed manifest and the union of its referenced files."""
    index = _path(attempt, "commit.json")
    with index.open("rb") as stream:
        index_bytes = stream.read()
    _, commits = _read_head(attempt)
    tip = commits[-1]
    if tip.epoch < 1:
        raise PersistenceError("Backup requires a committed epoch.")
    files = {"commit.json": {"size": len(index_bytes), "sha256": hashlib.sha256(index_bytes).hexdigest()}}
    previous = None
    for commit in commits:
        relative = f"generations/{commit.generation}/generation.json"
        manifest_path = _path(attempt, *relative.split("/"))
        if objects is None:
            manifest = _generation_document(attempt, commit)
        else:
            manifest_path = _path(objects, commit.sha256)
            if _file_reference(commit.generation, manifest_path).sha256 != commit.sha256:
                raise PersistenceError("Backup generation SHA-256 mismatch.")
            manifest = _read_json(manifest_path)
        if manifest["generation"] != commit.generation or manifest["parent"] != previous:
            raise PersistenceError("Backup found a broken committed generation chain.")
        files[relative] = {"size": manifest_path.stat().st_size, "sha256": commit.sha256}
        for name, reference in manifest["files"].items():
            ref = _mapping(reference, {"generation", "size", "sha256"})
            # A commit can refer only to its own files or files from a preceding commit.
            generation = _identifier(ref["generation"], "artifact generation", r"[a-f0-9]{32}")
            if name == "generation.json" or f"generations/{generation}/generation.json" not in files:
                raise PersistenceError("Backup found an invalid checkpoint dependency.")
            path = _path(attempt, "generations", generation, name)
            relative = path.relative_to(attempt).as_posix()
            expected = {"size": _int(ref["size"], "artifact size"), "sha256": _digest(ref["sha256"])}
            if relative in files:
                if files[relative] != expected:
                    raise PersistenceError(f"Conflicting committed references for {relative}.")
            else:
                _verify_file(_path(objects, expected["sha256"]) if objects is not None else path, expected)
                files[relative] = expected
        previous = asdict(commit)
    if "last.pt" not in manifest["files"] or index.read_bytes() != index_bytes:
        raise PersistenceError("The backup source changed or has no committed recovery checkpoint.")
    return tip, files


def _verify_file(path: Path, expected: dict) -> None:
    actual = _file_reference("", path)
    if actual.size != expected["size"] or actual.sha256 != expected["sha256"]:
        raise PersistenceError(f"Backup size or SHA-256 mismatch at {path}.")


def _copy(source: Path, destination: Path, files: dict, *, objects: Path | None = None) -> None:
    for relative, expected in files.items():
        parts = relative.split("/")
        original = (_path(objects, expected["sha256"]) if objects is not None and relative != "commit.json"
                    else _path(source, *parts))
        target = _path(destination, *parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with original.open("rb") as input_stream, target.open("xb") as output_stream:
            shutil.copyfileobj(input_stream, output_stream, 1024 * 1024)
            output_stream.flush()
            os.fsync(output_stream.fileno())
        _verify_file(target, expected)


def _store_objects(attempt: Path, destination: Path, files: dict) -> None:
    destination.mkdir(exist_ok=True)
    for relative, expected in files.items():
        if relative == "commit.json":
            continue
        target = _path(destination, expected["sha256"])
        if not target.exists():
            with NamedTemporaryFile(dir=destination, prefix=".upload-", delete=False) as stage:
                staged = Path(stage.name)
                try:
                    with _path(attempt, *relative.split("/")).open("rb") as stream:
                        shutil.copyfileobj(stream, stage, 1024 * 1024)
                    stage.flush()
                    os.fsync(stage.fileno())
                    _verify_file(staged, expected)
                    os.replace(staged, target)
                finally:
                    staged.unlink(missing_ok=True)
        _verify_file(target, expected)


class CheckpointBackups:
    """Store each verified snapshot separately so a failed write leaves earlier receipts intact."""

    def __init__(self, root: Path, *, compact: bool = False):
        self.root = Path(root).absolute()
        self.compact = compact

    def validate_target(self, active_root: Path) -> None:
        active_root = Path(active_root).resolve()
        if (self.root.resolve() != self.root or not self.root.is_dir()
                or not os.access(self.root, os.W_OK | os.X_OK)
                or self.root.is_relative_to(active_root) or active_root.is_relative_to(self.root)):
            raise ValueError("Use an existing, writable backup directory separate from the active registry.")

    def publish(self, attempt: Path, expected: CommitReference) -> Path:
        """Capture the expected authoritative commit while the runner holds its execution lock."""
        identity = _identity(attempt)
        self.validate_target(attempt.parents[2])
        started = perf_counter()
        tip, files = _inventory(attempt)
        if tip != expected:
            raise PersistenceError("The authoritative commit changed before backup.")

        destination = _path(self.root, *identity)
        destination.mkdir(parents=True, exist_ok=True)
        prefix = f"epoch-{tip.epoch:02d}-{tip.generation}-"
        for candidate in sorted(destination.glob(f"{prefix}*")):
            try:
                receipt = self.inspect(candidate)
            except (OSError, ValueError, KeyError, TypeError, PersistenceError):
                # An unusable prior copy stays separate from the next verified publication.
                continue
            if receipt["files"] == files:
                _verify_file(_path(attempt, "commit.json"), files["commit.json"])
                return candidate
        snapshot = Path(mkdtemp(prefix=prefix, dir=destination))
        if self.compact:
            _store_objects(attempt, _path(destination, "objects"), files)
            _copy(attempt, snapshot, {"commit.json": files["commit.json"]})
        else:
            _copy(attempt, snapshot, files)
        _verify_file(_path(attempt, "commit.json"), files["commit.json"])
        receipt = {
            "schema": 2 if self.compact else 1, "attempt": list(identity), "commit": asdict(tip), "files": files,
            "verified_at": datetime.now(UTC).isoformat(), "seconds": perf_counter() - started,
        }
        marker = _path(snapshot, _RECEIPT)
        staged = _path(snapshot, f".{_RECEIPT}.pending")
        _write_bytes(staged, _json_bytes(receipt))
        if _read_json(staged) != receipt:
            raise PersistenceError("Staged backup receipt failed read-back verification.")
        os.replace(staged, marker)
        if _read_json(marker) != receipt:
            raise PersistenceError("Backup receipt failed read-back verification.")
        return snapshot

    def inspect(self, snapshot: Path) -> dict:
        """A receipt is usable only while the entire committed snapshot still verifies."""
        snapshot = Path(snapshot).absolute()
        if (snapshot.resolve() != snapshot or not snapshot.is_relative_to(self.root)
                or len(snapshot.relative_to(self.root).parts) != 4):
            raise ValueError("Choose a snapshot inside the development backup directory.")
        marker = _path(snapshot, _RECEIPT)
        if not marker.is_file():
            raise PersistenceError("Snapshot has no verified backup receipt.")
        receipt = _mapping(_read_json(marker), {"schema", "attempt", "commit", "files", "verified_at", "seconds"})
        if receipt["schema"] not in (1, 2):
            raise PersistenceError("Unknown backup receipt schema.")
        objects = _path(snapshot.parent, "objects") if receipt["schema"] == 2 else None
        tip, files = _inventory(snapshot, objects)
        if (receipt["attempt"] != list(_identity(snapshot.parent))
                or receipt["commit"] != asdict(tip) or receipt["files"] != files):
            raise PersistenceError("Backup receipt and committed snapshot disagree.")
        return receipt

    def latest(self, relative_attempt: Path) -> tuple[Path, dict, tuple[CommitReference, ...]] | None:
        """Find the newest receipted descendant. Reject divergent or damaged published tips."""
        attempt = _path(self.root, *relative_attempt.parts)
        _identity(attempt)
        snapshots = []
        for snapshot in sorted(attempt.glob("epoch-*")):
            if not _path(snapshot, _RECEIPT).exists():
                continue
            receipt = _read_json(_path(snapshot, _RECEIPT))
            tip = _reference(receipt["commit"])
            _, commits = _read_head(snapshot)
            if tip != commits[-1] or receipt["attempt"] != list(_identity(attempt)):
                raise PersistenceError("Backup receipt and indexed tip disagree.")
            snapshots.append((snapshot, commits))
        if not snapshots:
            return None
        path, commits = max(snapshots, key=lambda item: len(item[1]))
        if any(chain != commits[:len(chain)] for _, chain in snapshots):
            raise PersistenceError("Divergent Drive checkpoint chains require review.")
        return path, self.inspect(path), tuple(commits)

    def restore(
        self, snapshot: Path, registry: ExperimentRegistry, run: ResolvedRunConfig, *, evaluation: EvaluationConfig,
    ) -> CommitReference:
        """Verify a snapshot in a staged local registry before publishing an unused attempt path."""
        receipt = self.inspect(snapshot)
        destination = registry.attempt_path(run)
        if receipt["attempt"] != list(_identity(destination)):
            raise PersistenceError("Backup identity differs from the requested attempt.")
        self.validate_target(registry.root)
        with registry.execution_lock():
            if os.path.lexists(destination):
                raise FileExistsError(f"Restore requires an unused local attempt path: {destination}.")
            _create_root(destination.parent)
            with TemporaryDirectory(prefix=".restore-", dir=destination.parent) as temporary:
                staged_registry = ExperimentRegistry(temporary, synthetic=registry.synthetic)
                staged = staged_registry.attempt_path(run)
                staged.mkdir(parents=True)
                objects = _path(Path(snapshot).parent, "objects") if receipt["schema"] == 2 else None
                _copy(Path(snapshot), staged, receipt["files"], objects=objects)
                verified = staged_registry.inspect_saved(run, evaluation=evaluation)
                if isinstance(verified, RecoveryOffer) or asdict(verified.state.commit) != receipt["commit"]:
                    raise PersistenceError("Staged registry did not verify the backed-up recovery boundary.")
                for directory, _, _ in os.walk(staged, topdown=False):
                    _sync_directory(Path(directory))
                staged.rename(destination)
                _sync_directory(destination.parent)
        return verified.state.commit
