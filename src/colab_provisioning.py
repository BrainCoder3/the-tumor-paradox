"""Bind an archive-based Colab checkout to a separately reviewed Git revision."""

import hashlib
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from dataset_integrity import open_project_file_without_links


SOURCE_FILES = frozenset({
    "dataset_integrity.py", "requirements-colab.txt", "scripts/prepare_colab_bundle.py",
    "configs/training.json", "configs/preprocessing.json", "configs/evaluation.json",
    "notbooks/phase_6_training.ipynb", "docs/colab_setup.md",
    "docs/PROJECT_STATE.md", "docs/DECISIONS.md", "docs/provisional_roadmap.md",
    "docs/phase_6_1_training_protocol.md", "docs/phase_6_3_integration_protocol.md",
    "docs/analytics/phase_4_3/report.md", "docs/analytics/phase_4_4_preprocessing_validation_report.md",
    "docs/analytics/phase_4_5_evaluation_methodology.md", "docs/analytics/phase_5_architecture_validation.md",
    "docs/analytics/phase_6_2_implementation_validation.md",
})


def source_file_allowed(name: str) -> bool:
    path = PurePosixPath(name)
    if (path.is_absolute() or path.as_posix() != name or ".." in path.parts
            or any(part.startswith(".") or part == "__pycache__" for part in path.parts)
            or re.fullmatch(r"[A-Za-z0-9_./-]+", name) is None):
        return False
    return (
        name in SOURCE_FILES
        or (name.startswith("src/") and path.suffix == ".py")
        or (len(path.parts) == 1 and re.fullmatch(r"test_[a-z0-9_]+\.py", name) is not None)
    )


def implementation_file(name: str) -> bool:
    return name == "dataset_integrity.py" or (
        name.startswith(("src/", "configs/")) and PurePosixPath(name).suffix in (".py", ".json")
    )


@dataclass(frozen=True)
class ReviewedColabSource:
    archive: Path
    archive_sha256: str
    git_revision: str

    def verify(self, project: Path) -> dict[str, str]:
        """Check source archive identity and the working files without requiring a Git clone."""
        if (not re.fullmatch(r"[0-9a-f]{64}", self.archive_sha256)
                or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", self.git_revision)):
            raise ValueError("Provide the separately reviewed archive SHA-256 and full Git revision.")
        hashes = {}
        seen = set()
        files = set()
        with Path(self.archive).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != self.archive_sha256:
                raise ValueError("Source archive SHA-256 differs from the reviewed digest.")
            stream.seek(0)
            with tarfile.open(fileobj=stream, mode="r:") as archive:
                if archive.pax_headers.get("comment") != self.git_revision:
                    raise ValueError("Source archive does not identify the reviewed Git revision.")
                for member in archive:
                    name = member.name
                    if (not name or name.startswith("/") or ".." in PurePosixPath(name).parts
                            or name in seen or "\\" in name):
                        raise ValueError("Unsafe or duplicate source archive entry.")
                    seen.add(name)
                    if member.isdir():
                        continue
                    if not member.isfile() or not source_file_allowed(name):
                        raise ValueError(f"Source archive member is outside the allowlist: {name}.")
                    files.add(name)
                    with archive.extractfile(member) as original, open_project_file_without_links(project, name) as local:
                        digest = hashlib.file_digest(original, "sha256").hexdigest()
                        if hashlib.file_digest(local, "sha256").hexdigest() != digest:
                            raise ValueError(f"Extracted source differs from the reviewed archive: {name}.")
                    if implementation_file(name):
                        hashes[name] = digest
        if not SOURCE_FILES <= files:
            raise ValueError("Source archive omits required project files.")
        actual = {"dataset_integrity.py"}
        for directory in ("src", "configs"):
            for path in (project / directory).rglob("*"):
                name = path.relative_to(project).as_posix()
                if path.is_symlink():
                    raise ValueError(f"Unexpected symbolic link in the project source: {name}.")
                if path.is_file() and implementation_file(name):
                    actual.add(name)
        if actual != hashes.keys():
            raise ValueError("Project implementation inventory differs from the reviewed archive.")
        return hashes
