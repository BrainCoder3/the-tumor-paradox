# Colab preparation for Phases 6.3.3 and 6.3.4

Prepare the runtime and authorized development data in one session. Record environment and dataset acceptance separately. Keep the shared execution notebook disabled. A successful preparation record carries no training approval.

## Local verification and source review

Run from the repository root using the existing local environment.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m unittest -v test_training_artifacts.ArtifactTests.test_final_full_development_completes_without_validation_artifacts
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m unittest -v test_colab_provisioning test_dataset_integrity
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m unittest -v test_training_config test_training_reproducibility test_training_engine test_training_checkpoints test_training_artifacts test_training_runner test_training_integration test_architecture.BatchingTests test_evaluation.AggregationTests test_dataset_integrity test_colab_provisioning

git status --short --branch
git diff --check
git diff
git ls-files
git log --all --name-only --format= | sort -u
```

The source allowlist includes Python under `src/`, the top-level integrity module and manual tests, the packaging utility, the three frozen configurations, the dependency declaration, the existing training notebook and selected Markdown documentation. The controlled development package carries the four authoritative metadata files. Exclude raw data, credentials, private environment variables, checkpoints, virtual environments, caches and generated assets. The inspected Git inventory contains tracked bytecode and MRI-derived figures. The filename review found no tracked raw MRI, authoritative manifests, archives, model checkpoints or credential files by the searched path patterns. A filename review does not establish that repository history is safe to publish. Use the reviewed revision from the private project repository. The transfer below uses a source archive rather than repository history.

## Local development package

The default command reads the pinned metadata and inspects filesystem names, types and recorded sizes. It opens no MRI payloads. Add `--list-files` to see the exact local development paths. After approval, run the explicit create command. It reads and checks only development MRI contents, writes a new tar without replacing existing files, and prints its SHA-256. Archive inspection validates the header inventory and metadata. Keep the archive, its digest and authoritative metadata within the authorized storage boundary.

```bash
umask 077
BUNDLE_DIR="$HOME/tumor-paradox-colab"
mkdir -p "$BUNDLE_DIR"
.venv/bin/python -m scripts.prepare_colab_bundle
.venv/bin/python -m scripts.prepare_colab_bundle create --archive "$BUNDLE_DIR/development.tar"
.venv/bin/python -m scripts.prepare_colab_bundle inspect --archive "$BUNDLE_DIR/development.tar"
sha256sum "$BUNDLE_DIR/development.tar"
```

The saved baseline records **738,609,225 bytes** of development MRI payload and **921,421 bytes** of required metadata. A local runtime copy of the tar plus extracted files needs at least about **1.48 GB** before tar overhead, the source, dependencies and checkpoints. Check actual free disk space and tar size. Checkpoint and retention capacity await real integration measurements. Keep active files in `/content/tumor_paradox` and active checkpoints in `/content/tumor_paradox_artifacts`. The approved future backup procedure verifies a Drive snapshot after every committed epoch. Phase 6.3.6 must validate the backup and restoration mechanism before controlled interruption. Drive remains a backup destination.

## Reviewed Git revision and source archive

If the preparation changes have yet to be committed, review and commit the explicit list below yourself. Skip this staging block if the reviewed revision already contains the changes.

```bash
git add -- dataset_integrity.py src/colab_provisioning.py src/data/pipeline.py \
  src/training/artifacts.py src/training/engine.py src/training/runner.py \
  scripts/prepare_colab_bundle.py requirements-colab.txt test_colab_provisioning.py \
  notbooks/phase_6_training.ipynb docs/colab_setup.md docs/PROJECT_STATE.md \
  docs/DECISIONS.md docs/provisional_roadmap.md docs/phase_6_3_integration_protocol.md
git diff --cached --name-status
git diff --cached --check
git diff --cached
git commit -m "Prepare Colab and development-only dataset provisioning"
```

Set `REVISION` to the reviewed commit. The example uses the current HEAD after review. Check the generated file list before creating the archive. Keep the source SHA-256 and full revision separately from the uploaded archive.

```bash
(
  set -euo pipefail
  BUNDLE_DIR="$HOME/tumor-paradox-colab"
  REVISION="$(git rev-parse --verify 'HEAD^{commit}')"
  git show --stat --oneline "$REVISION"
  .venv/bin/python -m scripts.prepare_colab_bundle source-files --revision "$REVISION" > "$BUNDLE_DIR/source-files.txt"
  cat "$BUNDLE_DIR/source-files.txt"
  read -r -p "Create source archive from the reviewed list? [yes] " answer
  test "$answer" = yes
  test ! -e "$BUNDLE_DIR/tumor-paradox-source.tar"
  mapfile -t SOURCE_FILES < "$BUNDLE_DIR/source-files.txt"
  git archive --format=tar --output="$BUNDLE_DIR/tumor-paradox-source.tar" "$REVISION" -- "${SOURCE_FILES[@]}"
  git get-tar-commit-id < "$BUNDLE_DIR/tumor-paradox-source.tar"
  sha256sum "$BUNDLE_DIR/tumor-paradox-source.tar"
)
```

## Remote cells

Open [phase_6_training.ipynb](../notbooks/phase_6_training.ipynb) in VS Code. In the kernel selector choose Colab and provision a GPU server, preferably a Tesla T4 when available. Run the following preparation cells manually in that runtime. Keep `EXECUTE_EXPERIMENT = False`. [Google Colab VS Code extension](https://github.com/googlecolab/colab-vscode) · [Colab accelerator and Drive guidance](https://research.google.com/colaboratory/faq.html)

### 1. Inspect the runtime

```python
import sys
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

print(sys.version)
for name in ("torch", "numpy", "scipy", "h5py", "matplotlib", "ipykernel"):
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print(name, "missing")
subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"], check=True)
assert (3, 12) <= sys.version_info[:2] < (3, 14)
```

### 2. Provision the reviewed source archive

Upload only `tumor-paradox-source.tar` to the runtime, or choose it through the explicit upload cell below. Paste the reviewed source digest, Git revision and development digest from the local records. The checks are explicit so the source bootstrap does not depend on executing an unverified project module.

```python
import hashlib
import os
import tarfile
from pathlib import PurePosixPath
from tempfile import TemporaryDirectory
from google.colab import files

PROJECT = Path("/content/tumor_paradox")
ARTIFACTS = Path("/content/tumor_paradox_artifacts")
SOURCE_TAR = Path("/content/tumor-paradox-source.tar")
SOURCE_SHA256 = "PASTE_REVIEWED_SOURCE_SHA256"
REVISION = "PASTE_FULL_REVIEWED_GIT_REVISION"
DEV_SHA256 = "PASTE_REVIEWED_DEVELOPMENT_SHA256"

if not SOURCE_TAR.is_file():
    os.chdir("/content")
    uploaded = files.upload()
    assert set(uploaded) == {SOURCE_TAR.name}
    del uploaded
assert not PROJECT.exists()
with SOURCE_TAR.open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == SOURCE_SHA256
    stream.seek(0)
    with tarfile.open(fileobj=stream, mode="r:") as archive:
        assert archive.pax_headers.get("comment") == REVISION
        seen = set()
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            assert not path.is_absolute() and ".." not in path.parts and "\\" not in member.name
            assert path.as_posix() == member.name and member.name not in seen
            assert path.parts and path.parts[0] not in {"Data", ".git"}
            assert member.isfile() or member.isdir()
            seen.add(member.name)
        with TemporaryDirectory(dir="/content") as temporary:
            stage = Path(temporary) / "source"
            stage.mkdir()
            archive.extractall(stage, filter="data")
            stage.rename(PROJECT)
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT))

from src.colab_provisioning import ReviewedColabSource

colab_source = ReviewedColabSource(SOURCE_TAR, SOURCE_SHA256, REVISION)
print("Reviewed source revision:", REVISION, "| implementation files:", len(colab_source.verify(PROJECT)))
```

### 3. Check dependencies and the GPU

Use Python 3.12 or 3.13 on Linux and a CUDA-enabled PyTorch 2.x build at least 2.6. The local Python 3.12.16 environment records PyTorch 2.15.0+cpu, NumPy 2.5.5, SciPy 1.18.1 and h5py 3.16.0. These describe the local environment. Keep a compatible Colab CUDA build. If PyTorch or CUDA fails the checks, use a compatible Colab runtime or review the CUDA build using the official PyTorch selector. The auxiliary requirement ranges are compatibility targets for provisioning, with real runtime verification still pending. NumPy supplies arrays and RNG, SciPy supplies augmentation transforms, and h5py reads MATLAB 7.3. Matplotlib and ipykernel support notebook plots and editing. Local versions are Matplotlib 3.11.2 and ipykernel 7.4.0. Pandas, scikit-learn and seaborn are for other local workflows. [PyTorch installation selector](https://pytorch.org/get-started/locally/) · [PyTorch checkpoint serialization](https://docs.pytorch.org/docs/stable/notes/serialization)

```python
from packaging.requirements import Requirement
from packaging.version import Version

reviewed = [
    Requirement(line)
    for raw in (PROJECT / "requirements-colab.txt").read_text().splitlines()
    if (line := raw.strip()) and not line.startswith("#")
]
needed = []
for requirement in reviewed:
    try:
        if Version(version(requirement.name)) not in requirement.specifier:
            needed.append(str(requirement))
    except PackageNotFoundError:
        needed.append(str(requirement))
print("Missing or incompatible:", needed)
print("Installed PyTorch:", version("torch"))
```

Run this cell only if `needed` is nonempty and you approve those package changes. Restart the kernel after resolving package changes and retain the source and digest variables before continuing. If the source is already extracted, re-create the variables and re-run `colab_source.verify(PROJECT)` without extracting again.

```python
if needed:
    subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed", *needed], check=True)
```

```python
import h5py
import numpy
import scipy.ndimage
import torch

assert Version("2.6") <= Version(version("torch")) < Version("3")
assert torch.version.cuda and torch.cuda.is_available()
DEVICE = "cuda:0"
print(torch.cuda.get_device_properties(DEVICE))
print("CUDA:", torch.version.cuda, "cuDNN:", torch.backends.cudnn.version())
assert torch.backends.cudnn.version()
assert torch.ones(1, device=DEVICE).sum().item() == 1
subprocess.run([sys.executable, "-m", "pip", "check"], check=False)
```

### 4. Mount authorized Drive storage

Place only the approved `development.tar` in the private project Drive folder. Mount manually through the Colab UI or the following cell. Confirm the account and path before continuing. Store checkpoint backups separately under the same project folder when the later backup mechanism is approved.

```python
from google.colab import drive

drive.mount("/content/drive")
DRIVE_PROJECT = Path("/content/drive/MyDrive/Tumor_Paradox")
assert (DRIVE_PROJECT / "development.tar").is_file()
```

### 5. Copy and safely provision development data

```python
import shutil

from scripts.prepare_colab_bundle import extract_bundle

DEV_TAR = Path("/content/development.tar")
drive_bundle = DRIVE_PROJECT / "development.tar"
baseline_payload_bytes = 739_530_646
assert shutil.disk_usage("/content").free > drive_bundle.stat().st_size + baseline_payload_bytes
assert not DEV_TAR.exists()
with drive_bundle.open("rb") as source, DEV_TAR.open("xb") as local:
    shutil.copyfileobj(source, local, 1024 * 1024)
print(extract_bundle(DEV_TAR, PROJECT, DEV_SHA256))
print("Verified development archive SHA-256:", DEV_SHA256)
ARTIFACTS.mkdir(exist_ok=True)
```

Extraction checks member types, paths and exact membership before staging, checks the approved archive digest and verifies every development file before publishing `Data/`. Allow additional disk space for tar overhead, runtime files and the later checkpoint generations. Remove the runtime tar after reviewing the verification if you need the space and still have the verified Drive copy.

### 6. Verify development-only integrity and record preparation

```python
import json
from dataclasses import asdict
from src.training import runner
from src.training.config import ExperimentSpec

EXECUTE_EXPERIMENT = False
spec = ExperimentSpec("integration", "A1", "integration_A1_fold_1_s42", "attempt_001", "fold_1")
request = runner.RunRequest(
    PROJECT, ARTIFACTS, spec, DEVICE,
    verification_scope="remote_development", colab_source=colab_source,
)
prepared = runner.verify_colab_preparation(request)
print(json.dumps(asdict(prepared), indent=2, default=str))
```

The explicit preparation check independently verifies the source and configuration hashes, CUDA runtime, development dataset and exact Fold 1 training and validation membership. It opens development MRI bytes for hashing without decoding or running the training engine. The 619 held-out slices are accounted for from the trusted metadata, with zero physical held-out files in the remote inventory. To repeat the standalone dataset check, run `python dataset_integrity.py verify --scope remote_development --project-root /content/tumor_paradox` in the remote environment.

### 7. Preview integration without training

```python
preview = runner.preflight_experiment(request, authorization=None)
print({
    "stage": preview.run.spec.stage,
    "t_max": preview.run.t_max,
    "epochs": preview.run.maximum_epochs,
    "attempt": str(preview.attempt_path),
    "free_active_storage_bytes": preview.free_storage_bytes,
    "issues": preview.issues,
    "execution_gate": preview.authorization_issues,
})
assert preview.run.maximum_epochs == preview.run.t_max == 2
assert preview.authorization_issues and not EXECUTE_EXPERIMENT
```

## Acceptance records

- **Phase 6.3.3.** Record the reviewed full Git revision, source tar SHA-256, matching implementation and configuration fingerprints, successful imports, compatible Linux/Python and CUDA-enabled PyTorch stack, GPU identity, compute capability, memory capacity and active storage. Retain the actual dependency versions from the preparation record.
- **Phase 6.3.4.** Record the development archive digest, accepted baseline and manifest fingerprints, 2,445 verified development files from 186 patients, zero held-out MRI files remotely, and the verified Fold 1 split of 1,945 training slices from 148 patients and 500 validation slices from 38 patients. The 619 held-out slices from 47 patients are metadata-only in this environment.
- Return both records and the manual CPU results for review. Explicit approval for real integration, verified epoch backup and restoration before the controlled interruption, and later campaign-level evidence remain separate.
