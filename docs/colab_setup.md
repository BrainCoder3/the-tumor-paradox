# Phase 6 Colab campaign

Use the [Phase 6 notebook](../notbooks/phase_6_training.ipynb) with the existing Colab GPU and authorized Drive connection. The notebook works from a verified source archive and the development-only dataset. Start the first recovery on a fresh Colab runtime. Keep one campaign active at a time.

## Reviewed inputs

| Drive path under `Tumor_Paradox/` | Input |
|---|---|
| `source/tumor-paradox-source-<revision>.tar` | New campaign source, built from the reviewed replacement commit |
| `source/source-files-<revision>.txt` | File list for the new source tar |
| `source/tumor-paradox-source-cdea1570e44618b83fcbedcf926888cd17f4d62b.tar` | Original backup-enabled implementation needed to continue the existing A1 |
| `dataset/development.tar` | Existing approved development-only archive |
| `experiments/` | Verified checkpoint backups, including the original paused A1 |
| `reports/` | Preparation records, approval requests, comparison and campaign reports |

Preserve the original A1 archive and its checkpoints. The A1 source archive SHA-256 is `e37a5e4e91a8572b8852e8dd26eca63bd36f133ea051d2345d1cea8dfec7e981`. The development archive SHA-256 is `a8b216c13417bbe0e9f4a95db9efccaf3aae3733fbd9e82d636e269a106771f2`. The earlier preparation-only source archive at revision `2712b850cd3411382ae76bcd7eb68892d849e2ce` remains historical.

## Build the replacement source archive

Review the changes and run the dataset-free checks from the repository root in the existing environment.

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" .venv/bin/python -m unittest discover -v
git diff --check
git status --short --branch
```

After reviewing and committing the campaign changes, run the following from the repository root. It selects source-only files from the exact commit and records the archive revision and SHA-256. Use a private directory for the two files.

```bash
(
  set -euo pipefail
  umask 077
  set -o noclobber
  BUNDLE_DIR="$(mktemp -d)"
  REVISION="$(git rev-parse --verify 'HEAD^{commit}')"
  git cat-file -e "$REVISION:src/training/campaign.py"
  git show --stat --oneline "$REVISION"
  FILE_LIST="$BUNDLE_DIR/source-files-$REVISION.txt"
  SOURCE_ARCHIVE="$BUNDLE_DIR/tumor-paradox-source-$REVISION.tar"
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m scripts.prepare_colab_bundle source-files --revision "$REVISION" > "$FILE_LIST"
  cat "$FILE_LIST"
  read -r -p "Archive this reviewed revision and file list? [yes] " answer
  test "$answer" = yes
  mapfile -t SOURCE_FILES < "$FILE_LIST"
  git archive --format=tar --output="$SOURCE_ARCHIVE" "$REVISION" -- "${SOURCE_FILES[@]}"
  test "$(git get-tar-commit-id < "$SOURCE_ARCHIVE")" = "$REVISION"
  sha256sum "$SOURCE_ARCHIVE"
  printf 'Source files are in %s\n' "$BUNDLE_DIR"
)
```

Once transfer is authorized, place the new tar and file list alongside the original archive under Drive `source/`. Keep the local notebook outside the runtime extraction directory. Use the same replacement archive throughout the campaign. Resume verifies the exact implementation and accepted cohort recorded at creation.

## Launch and continue

1. Start a fresh Colab GPU runtime for the first A1 recovery and connect the existing Drive mount. Enter the reviewed replacement revision and archive SHA-256 under **Configuration**. Run configuration and preparation with `RUN_CAMPAIGN = False`. Preparation resolves the Drive shortcut to its actual directory, validates the current source and CUDA runtime, and verifies all 2,445 development files from 186 patients. Expect 619 independent test entries accounted for by metadata and zero independent test files opened. The reviewed auxiliary package ranges apply if a dependency is missing or incompatible. Any installation requires an explicit reference in `AUXILIARY_INSTALL_APPROVAL`. Retain the runtime's compatible CUDA PyTorch.
2. Enter explicit approval to recover and continue A1, run A2/B1/B2 integration and execute the four short ROI feasibility checks. The proposal checks the smallest 16 eligible native ROIs at each of 20% and 30% for B1 and B2 in Fold 1, using one seeded training slice per patient, all validation slices and one training update per check. Set `RUN_CAMPAIGN = True`, then run configuration and campaign execution. The campaign verifies and restores the pinned A1 epoch-1 snapshot into the fresh active registry and continues under the original archive in a separate process. The original scheduler has `T_max = 2`. The new code establishes the workspace before CUDA initialization and runs a strict FP32 matrix multiply and backward check. The original runner may still print its legacy setup-order warning during A1 recovery. Its saved warnings remain part of the integration evidence.
3. At each stage boundary, review the `review-before-*.json` report printed by the notebook. Add its SHA-256, stage execution approval and separate decision approval to `APPROVALS`, then rerun configuration and campaign execution. The three decisions are successful integration, the shared ROI margin, and the fixed final duration. The only execution switch is `RUN_CAMPAIGN`. If the runtime changes, repeat preparation with the same pins and approvals.

The storage gate measures actual `last.pt`, `best.pt` and companion artifacts from verified integration backups. It reports a conservative projection from the remaining maximum epoch count and free space on the resolved Drive mount and active local filesystem. Each scientific stage checks capacity before launching its pending runs and checks Drive again between runs. If the actual quota for the shortcut destination is lower than the mount reports, enter the independently confirmed free bytes in `DRIVE_QUOTA_FREE_BYTES` and rerun preparation. A mount estimate cannot guarantee future provider quota, transfers or Colab session duration.

## Recovery and results

New backups retain verified receipts for each completed epoch and finalization. Checkpoint payloads with the same digest share storage **within the same attempt**. A compact snapshot needs its sibling `objects/` directory. Preserve that directory along with the snapshot receipts. The original A1 snapshots remain readable in their original format.

After an interruption, use the same configuration and approvals. The campaign verifies the newest committed Drive chain when an attempt is absent locally. A committed local epoch whose backup failed is retried before advancing. An unavailable or corrupt committed generation, incompatible environment or divergent chain stops the queue. Review any environment difference before entering a reference in `ENVIRONMENT_REVIEWS`. If a new attempt failed before any epoch committed, review the failure and enter an explicitly approved unused identity in `ATTEMPT_OVERRIDES`. Preserve `attempt_001` for A1.

### Continue after the ROI reporting error

If revision `e28ab81a8b606eaf3bfca3c67aa49647b38bc439` stopped at `asdict(train_result.resources)`, verify the patch with the campaign and backup tests. These tests can run alongside a notebook with saved results.

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" .venv/bin/python -m unittest -q test_training_campaign test_training_colab_backup
```

Build the patched source archive and upload its tar and file list alongside the existing archives. Restart the Python kernel, set `SOURCE_REVISION` and `SOURCE_SHA256` to the patched archive's values, and retain the existing integration approval and Drive folders. Run **Configuration**, **Automated preparation**, then **Campaign execution** with `RUN_CAMPAIGN = True`.

The campaign can reuse the verified completed A2, B1 and B2 `attempt_001` results from that exact revision when every other implementation file is identical. The original source provenance and checkpoint identities are retained. The unfinished ROI feasibility checks then run and the usual pilot approval gate applies. The recovery policy for incomplete attempts and scientific runs still requires a matching source revision.

**Verified results** shows committed learning curves, selected-checkpoint losses and classification metrics, patient and slice confusion matrices, and the pooled development comparison with paired patient bootstrap intervals. The reports directory contains the verified fold metrics, per-class metrics, margin inputs, comparison and final duration calculation. Final models train on all development data after the final gate, so their summaries have training metrics and frozen checkpoint digests. Independent test evaluation remains separately authorized under the experimental protocol.

[Integration protocol](phase_6_3_integration_protocol.md) · [Common training protocol](phase_6_1_training_protocol.md) · [Scientific decisions](DECISIONS.md)
