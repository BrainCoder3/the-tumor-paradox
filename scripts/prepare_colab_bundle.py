"""Review, create or verify the Colab development bundle without exporting held-out MRI."""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from dataset_integrity import (
    COHORT_METADATA, IntegrityError, check_colab_dataset_layout, open_project_file_without_links,
    read_colab_dataset_inventory, verify_baseline,
)
from src.colab_provisioning import SOURCE_FILES, implementation_file, source_file_allowed


INVENTORY = "Data/colab_bundle_inventory.json"


def source_files(root: Path, revision: str) -> list[str]:
    if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", revision):
        raise IntegrityError("Use the full reviewed Git commit ID.")
    result = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "-z", revision],
                            check=True, capture_output=True)
    paths = []
    for entry in result.stdout.split(b"\0"):
        if not entry:
            continue
        metadata, raw_name = entry.split(b"\t", 1)
        mode, kind, _ = metadata.split()
        name = os.fsdecode(raw_name)
        if source_file_allowed(name):
            if kind != b"blob" or mode not in (b"100644", b"100755"):
                raise IntegrityError(f"Review non-regular source entry: {name}.")
            paths.append(name)
        elif implementation_file(name):
            raise IntegrityError(f"Review omitted implementation file: {name}.")
    if not SOURCE_FILES <= set(paths):
        raise IntegrityError("The revision omits required Colab source files.")
    return sorted(paths)


def _inventory_document(inventory) -> dict:
    return {
        "schema": 1,
        "profile": "remote_development",
        "development_patients": inventory.development_patients,
        "held_out_metadata_slices": len(inventory.held_out_paths),
        "metadata": {name: {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                     for name, data in inventory.metadata.items()},
        "development_files": list(inventory.development.values()),
    }


def dry_run(root: Path) -> dict:
    """Validate metadata and layout without opening any MRI contents or writing files."""
    inventory = read_colab_dataset_inventory(root)
    check_colab_dataset_layout(inventory, local_source=True)
    return _inventory_document(inventory)


class _HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size):
        block = self.stream.read(size)
        self.digest.update(block)
        return block


def _add(archive, name, size, stream):
    entry = tarfile.TarInfo(name)
    entry.size = size
    entry.mode = 0o600
    archive.addfile(entry, stream)


def create_bundle(root: Path, output: Path) -> str:
    """Archive only reviewed development files, verifying the bytes as they are copied."""
    inventory = read_colab_dataset_inventory(root)
    check_colab_dataset_layout(inventory, local_source=True)
    output = output.absolute()
    if output.resolve().is_relative_to(inventory.root / "Data"):
        raise IntegrityError("Write the development archive outside the project Data directory.")
    if os.path.lexists(output):
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".colab-bundle-", dir=output.parent) as temporary:
        staged = Path(temporary) / "development.tar"
        staged.touch(mode=0o600, exist_ok=False)
        with tarfile.open(staged, "w") as archive:
            for name, data in inventory.metadata.items():
                _add(archive, name, len(data), io.BytesIO(data))
            for name, record in inventory.development.items():
                with open_project_file_without_links(inventory.root, name) as stream:
                    reader = _HashingReader(stream)
                    _add(archive, name, record["size_bytes"], reader)
                    if stream.read(1) or reader.digest.hexdigest() != record["sha256"]:
                        raise IntegrityError(f"Development MRI SHA-256 or size mismatch: {name}.")
            data = json.dumps(_inventory_document(inventory), sort_keys=True, indent=2).encode() + b"\n"
            _add(archive, INVENTORY, len(data), io.BytesIO(data))
        with staged.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        os.link(staged, output)
    return digest


def _members(archive):
    members = {}
    for member in archive:
        path = Path(member.name)
        if (not member.isfile() or member.name in members or path.is_absolute() or ".." in path.parts
                or path.as_posix() != member.name or "\\" in member.name
                or not member.name.startswith("Data/")):
            raise IntegrityError("Unexpected, duplicate or unsafe development archive entry.")
        members[member.name] = member
    if not {*COHORT_METADATA, INVENTORY} <= members.keys():
        raise IntegrityError("Development archive is missing required metadata.")
    return members


def _inspect(archive, metadata_root):
    members = _members(archive)
    for name in COHORT_METADATA:
        path = metadata_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.extractfile(members[name]).read())
    inventory = read_colab_dataset_inventory(metadata_root)
    document = _inventory_document(inventory)
    if set(members) != {*inventory.metadata, *inventory.development, INVENTORY}:
        raise IntegrityError("Archive inventory must contain exactly the accepted development MRI and metadata.")
    if json.load(archive.extractfile(members[INVENTORY])) != document:
        raise IntegrityError("Archive inventory document disagrees with accepted metadata.")
    for name, record in inventory.development.items():
        if members[name].size != record["size_bytes"]:
            raise IntegrityError(f"Development archive member size mismatch: {name}.")
    return members, document


def inspect_bundle(bundle: Path) -> dict:
    """Inspect headers and metadata against the pinned allowlist without reading MRI payloads."""
    with TemporaryDirectory(prefix="colab-inventory-") as temporary, tarfile.open(bundle, "r:") as archive:
        _, document = _inspect(archive, Path(temporary))
        return document


def extract_bundle(bundle: Path, project_root: Path, expected_sha256: str):
    """Verify and stage the exact development package before publishing a fresh Data directory."""
    project_root = project_root.resolve(strict=True)
    destination = project_root / "Data"
    if os.path.lexists(destination):
        raise FileExistsError("Use a fresh project without an existing Data directory.")
    with TemporaryDirectory(prefix=".colab-data-", dir=project_root) as temporary, bundle.open("rb") as stream:
        stage = Path(temporary)
        with tarfile.open(fileobj=stream, mode="r:") as archive:
            members, document = _inspect(archive, stage)
            stream.seek(0)
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
                raise IntegrityError("Development archive SHA-256 differs from the reviewed digest.")
            for record in document["development_files"]:
                name = record["path"]
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(members[name]) as source, path.open("xb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
            (stage / INVENTORY).write_text(json.dumps(document, sort_keys=True, indent=2) + "\n")
        summary = verify_baseline(stage, scope="remote_development")
        if os.path.lexists(destination):
            raise FileExistsError("Data directory appeared during extraction.")
        (stage / "Data").chmod(0o700)
        (stage / "Data").rename(destination)
    return replace(summary, _root=project_root)


def _print_plan(document, *, list_files):
    records = document["development_files"]
    print(f"{document['development_patients']} development patients, {len(records)} development MRI files")
    print(f"Held-out entries accounted for by metadata only: {document['held_out_metadata_slices']}")
    print("Independent test MRI files in the package allowlist: 0")
    payload_bytes = sum(row["size_bytes"] for row in records) + sum(
        row["size_bytes"] for row in document["metadata"].values()
    )
    print(f"Uncompressed input payload bytes: {payload_bytes}")
    print(f"Metadata: {', '.join(COHORT_METADATA)}, {INVENTORY} (generated)")
    if list_files:
        for row in records:
            print(row["path"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", nargs="?", default="dry-run",
                        choices=("dry-run", "create", "inspect", "extract", "source-files"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--revision")
    parser.add_argument("--list-files", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.operation == "dry-run":
            _print_plan(dry_run(args.project_root), list_files=args.list_files)
        elif args.operation == "source-files":
            if not args.revision:
                parser.error("source-files requires --revision.")
            for name in source_files(args.project_root, args.revision):
                print(name)
        elif args.archive is None:
            parser.error(f"{args.operation} requires --archive.")
        elif args.operation == "create":
            print(f"Development archive SHA-256: {create_bundle(args.project_root, args.archive)}")
        elif args.operation == "inspect":
            _print_plan(inspect_bundle(args.archive), list_files=args.list_files)
        else:
            if not args.sha256:
                parser.error("extract requires the reviewed --sha256.")
            print(extract_bundle(args.archive, args.project_root, args.sha256))
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Colab preparation failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
