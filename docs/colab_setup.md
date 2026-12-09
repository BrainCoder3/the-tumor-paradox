# Colab preparation and manual A1 integration

Open [the local Phase 6 notebook](../notbooks/phase_6_training.ipynb) in VS Code and select the existing Colab GPU kernel. Keep the existing Drive connection. Active data and checkpoints use the runtime filesystem. The preparation cells and the CPU backup fixture can run with the training switch off.

## Archive pins and storage

The prepared Drive layout under `/content/drive/MyDrive/Tumor_Paradox` is:

| Path | Purpose |
|---|---|
| `source/tumor-paradox-source.tar` | Original reviewed source archive |
| `source/source-files.txt` | Original source archive file list |
| `dataset/development.tar` | Approved development-only package |
| `experiments/` | Verified checkpoint snapshots |
| `reports/` | Environment and dataset verification records |

Use the following pins with the original archive. It can produce preparation records. Its runner still blocks production integration. A1 requires a separately reviewed revision that includes the backup gate.

| Pin | Value |
|---|---|
| Original Git revision | `2712b850cd3411382ae76bcd7eb68892d849e2ce` |
| Original source tar SHA-256 | `cf83a8750a302b81e05641b06d044a22b989cc06df903c95d9d631fff89decd8` |
| Development tar SHA-256 | `a8b216c13417bbe0e9f4a95db9efccaf3aae3733fbd9e82d636e269a106771f2` |

The notebook verifies the source file list, archive digest, embedded revision and extracted files before running the reviewed implementation. Keep the local notebook outside this extracted tree. Use `/content/tumor_paradox` for the verified project and `/content/tumor_paradox_artifacts` for active attempts. Copying and extracting the development package needs about 1.48 GB before tar overhead and checkpoint storage. The notebook reports local free space and the capacity reported by the Drive mount.

## Review the backup-enabled source

Run the dataset-free checks from the project root in the existing local environment. The backup fixture uses temporary directories.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m unittest -v test_training_colab_backup test_training_integration test_colab_provisioning test_training_runner.NotebookContractTests
git diff --check
git status --short --branch
```

Review the runner, backup module, notebook, guide and targeted regressions before approving a replacement source revision. Keep the separate Phase 5 notebook edits out of that revision. After the replacement has been reviewed and committed, generate a new archive and file list from that exact commit. The snippet uses the current Git revision after review and puts the full revision in both filenames.

```bash
(
  set -euo pipefail
  umask 077
  set -o noclobber
  BUNDLE_DIR="$HOME/tumor-paradox-colab"
  REVISION="$(git rev-parse --verify 'HEAD^{commit}')"
  git cat-file -e "$REVISION:src/training/colab_backup.py"
  git show --stat --oneline "$REVISION"
  FILE_LIST="$BUNDLE_DIR/source-files-$REVISION.txt"
  SOURCE_ARCHIVE="$BUNDLE_DIR/tumor-paradox-source-$REVISION.tar"
  test ! -e "$FILE_LIST"
  test ! -e "$SOURCE_ARCHIVE"
  .venv/bin/python -m scripts.prepare_colab_bundle source-files --revision "$REVISION" > "$FILE_LIST"
  cat "$FILE_LIST"
  read -r -p "Create a replacement source archive from this reviewed list? [yes] " answer
  test "$answer" = yes
  mapfile -t SOURCE_FILES < "$FILE_LIST"
  git archive --format=tar --output="$SOURCE_ARCHIVE" "$REVISION" -- "${SOURCE_FILES[@]}"
  test "$(git get-tar-commit-id < "$SOURCE_ARCHIVE")" = "$REVISION"
  sha256sum "$SOURCE_ARCHIVE"
)
```

Once transfer is explicitly approved, place the new tar and list alongside the original files under Drive `source/`. Enter the new `SOURCE_ARCHIVE_NAME`, `SOURCE_LIST_NAME`, `SOURCE_REVISION` and `SOURCE_SHA256` in Section 1a. Use the existing development archive and digest. If the original source has already been extracted at the default project path, choose a fresh local `PROJECT` path such as `/content/tumor_paradox_backup_enabled`. Restart only the Python kernel if it has imported the original source or initialized CUDA before the approved workspace was set. Keep the existing GPU server and mounted Drive when the VS Code kernel restart allows it.

## Prepare and launch

1. Run the three cells in **Section 1 — Environment setup**. If the requirements cell lists changes, review the printed NumPy, SciPy or h5py requirements before enabling its install switch. It retains the Colab CUDA-enabled PyTorch installation. When an install is needed, restart the Python kernel and repeat Section 1 with the switch off. The setup checks the development archive inventory before copying its payload, and checks an existing runtime archive before reusing it.
2. Run **Section 2 — Preparation verification**. Review the two read-back-verified JSON reports in Drive `reports/` and the result of the disposable Drive fixture. The reports cover observed CUDA and cuDNN, package versions, source and configuration fingerprints, the development tar and baseline, manifest hashes and Fold 1 membership. Expect 2,445 development MRI from 186 patients, zero held-out MRI files remotely, and 619 held-out entries from 47 patients accounted for by metadata. The approved train/validation membership is 1,945 slices and 148 patients in Folds 2–5, and 500 slices and 38 patients in Fold 1. Preparation and backup evidence are separate from your execution approval.
3. In **Section 3 — Experiment configuration**, enter your explicit A1 approval in `APPROVAL_REFERENCE`. Keep `MODE = "new"` and `PAUSE_AFTER_EPOCH = 1`. The preview resolves two epochs, `T_max = 2`, effective batch 16, physical micro-batches up to four, FP32 and `cuda:0`. After the preflight issues are clear, set `EXECUTE_EXPERIMENT = True` and rerun Section 3. Manually run the **Manual A1 launch** cell in **Section 4 — Manual training execution**. Reset the switch to `False` after use.

The launch cell requires the reviewed backup-enabled source and a successful fixture in the current session. Scientific pilots, primary runs and final training remain gated.

## Inspect and recover

1. After the controlled epoch-1 pause, run the history, results and backup-status cells in **Section 5 — Results and recovery inspection**. Write down the exact verified epoch-1 snapshot directory. Backups contain the indexed generation chain and its referenced payloads. The receipt records each file's size and SHA-256 and is written after the copy verifies. A retry leaves previous snapshots in place.
2. Provision the same source and dataset in the fresh runtime. Run Sections 1–3 with the original attempt identity and the execution switch off. Use the **Restore and continue A1** cell in Section 5 with the exact snapshot directory. The restore cell verifies the Drive copy, stages it on the local filesystem, verifies the staged registry, then publishes it at the previously unused attempt path.
3. In Section 3 select `MODE = "resume"`, set `PAUSE_AFTER_EPOCH = None` and provide explicit resume approval for the same attempt. Review any environment change before adding a separate `ENVIRONMENT_APPROVAL` reference. Run the preflight, then manually enable and run Section 4. Confirm the resumed history contains one row per epoch and a verified epoch-2 backup. Real CUDA checkpoint and RNG restoration are evidence from this planned exercise.

A backup error stops the runner at the local committed epoch. Inspect the error, correct the storage issue and resume the intact local attempt at its committed boundary. The runner verifies or retries the boundary backup before continuing. If the runtime was lost, recover only from a snapshot whose receipt and files verify. Section 5 can recheck each saved receipt. Final diagnostics are read from the verified local completed generation. The per-epoch snapshots provide recovery through the relevant epoch boundary.

## Manual verification details

To rerun only the Drive transport check, execute this in the already provisioned Colab runtime with the reviewed backup-enabled source. Section 2 runs the same procedure in a CPU-only subprocess. The fixture creates a temporary namespace, verifies two synthetic snapshots and staged restore, and checks that an interrupted copy, damaged payload and attempted overwrite are rejected.

```bash
cd /content/tumor_paradox
CUDA_VISIBLE_DEVICES="" COLAB_BACKUP_FIXTURE_ROOT="/content/drive/MyDrive/Tumor_Paradox/experiments" \
  python -m unittest -v test_training_colab_backup
```

Use the configured `PROJECT` directory if it differs. Return the environment and dataset reports plus the CPU and mounted Drive fixture results for review. The saved preparations alone do not establish real-data throughput, recovery after actual runtime loss, or campaign completion.
