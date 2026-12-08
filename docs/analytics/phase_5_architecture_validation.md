# Phase 5 — Technical architecture and validation

The user approved the design on 2026-12-08. The architecture, batching, and validation code are implemented. The user reported that the previous 65-case regression suite passed. Exact pass and skip counts are unavailable. The user subsequently approved partition-aware verification, which is implemented. Manual execution of the new integrity tests and real development assessment, CUDA validation, and Phase 5 closure are pending. [DEC-014](../DECISIONS.md#dec-014--dataset-integrity-and-reproducible-execution)

## Architecture

`from src.models import build_model` provides `build_model("A1")`, `build_model("A2")`, `build_model("B1")`, and `build_model("B2")`. Each call creates a separately initialized and trainable PyTorch model. The `input_kind` and `pooling_kind` attributes identify the preprocessing view and the pooling alternative. The architecture in [`src/models.py`](../../src/models.py) is the executable configuration. [DEC-006 through DEC-010](../DECISIONS.md#dec-006--deep-learning-framework)

| Model | Approved preprocessing input | Pooling | Descriptor | Head parameters | Expected total | Runtime count |
|---|---|---|---:|---:|---:|---|
| A1 | Whole MRI | AAP | 128 | 387 | 294,099 | Pending |
| A2 | Whole MRI | SPP | 640 | 1,923 | 295,635 | Pending |
| B1 | Tumor-centered ROI | AAP | 128 | 387 | 294,099 | Pending |
| B2 | Tumor-centered ROI | SPP | 640 | 1,923 | 295,635 | Pending |

```mermaid
flowchart LR
    MRI[Native float32 MRI or ROI] --> B1[Block 1 · 16 channels]
    B1 --> B2[Block 2 · 32 channels]
    B2 --> B3[Block 3 · 64 channels]
    B3 --> B4[Block 4 · 128 channels · Grad-CAM target]
    B4 --> AAP[1 × 1 adaptive average pool]
    B4 --> SPP[1 × 1 then 2 × 2 adaptive average pools]
    AAP --> H1[Linear 128 → 3]
    SPP --> H2[Linear 640 → 3]
    H1 --> Out[Three raw logits]
    H2 --> Out
```

Every convolution has a 3 × 3 kernel, internal padding 1, dilation 1 and no bias. Eight-group affine GroupNorm and ReLU follow each convolution. PyTorch default initialization applies. Let `hₛ = ceil(H / s)` and `wₛ = ceil(W / s)`. GroupNorm and ReLU preserve the preceding layer's dimensions.

| Block | Conv 1 output per sample | Conv 2 output per sample | Conv and GroupNorm parameters |
|---|---|---|---:|
| 1 | `16 × h₂ × w₂`, stride 2 | `16 × h₂ × w₂`, stride 1 | 2,512 |
| 2 | `32 × h₄ × w₄`, stride 2 | `32 × h₄ × w₄`, stride 1 | 13,952 |
| 3 | `64 × h₈ × w₈`, stride 2 | `64 × h₈ × w₈`, stride 1 | 55,552 |
| 4 | `128 × h₈ × w₈`, stride 1 | `128 × h₈ × w₈`, stride 1 | 221,696 |
| Backbone | | | **293,712**, runtime count pending |

Each block contributes `9 × (C_in × C_out + C_out²)` convolution weights and `4 × C_out` normalization parameters. Pooling adds zero trainable parameters. Linear heads include three biases, so SPP adds 1,536 parameters to the AAP total, approximately 0.52%. AAP flattens one global descriptor. SPP concatenates the flattened global descriptor and then the 2 × 2 descriptor using standard channel-major order within each level. Adaptive bins can overlap when a feature-map axis is indivisible by the grid size. A singleton feature-map axis repeats information across bins.

The model accepts `[1, H, W]` or `[N, 1, H, W]` float32 and returns `[N, 3]` raw logits in `CLASS_NAMES` order. The approved pipeline handles ROI extraction and uses no expert mask for whole-MRI inputs. Cross-entropy consumes raw logits, with Softmax applied during probability-based evaluation. GroupNorm processes samples independently within a batch. [Preprocessing and evaluation decisions](../DECISIONS.md#dec-015--preprocessing-and-training-augmentation)

## Native shapes, Grad-CAM and compute

The proposed practical minimum is 9 pixels **on each axis**, for a final grid of at least 2 × 2. The theoretical mathematical minimum is 1 × 1, pending runtime verification. Tests exercise independent scientific and runtime criteria using native-size synthetic inputs, including 8 × 8, 1 × 1, odd and non-square sizes, elongated crops, and a near-full frame. The 256 × 256 check uses synthetic data. Phase 4.4 reports axis-wise minimum widths and heights of 24 and 21 pixels at 20%, 26 and 25 at 30%, and 30 and 27 at 40%. These separately summarized minima need not occur in the same slice. [Saved Phase 4.4 geometry](phase_4_4_preprocessing_validation_report.md#7-roi-geometry-analysis)

`model.grad_cam_target` is the final block module. A forward hook on that module receives its post-GroupNorm, post-ReLU output directly before pooling. A gradient test retains this tensor's gradient during cross-entropy backpropagation. Interpolation of coarse attribution maps cannot recover lost spatial information. Variable-size support alone cannot establish resolution invariance or resistance to shortcut learning. Native matrix size is confounded with patient, class, and partition here. Grad-CAM interpretation and controlled occlusion are covered by the Phase 4.5 methodology. [Phase 4.5 methodology](phase_4_5_evaluation_methodology.md#5-grad-cam-and-tumor-attribution) · [DEC-020](../DECISIONS.md#dec-020--resolution-and-independent-test-isolation)

| Native `H × W` | Final grid | Analytical convolution MACs per slice |
|---|---|---:|
| 512 × 512 | 64 × 64 | 1,519,386,624 |
| 256 × 256 | 32 × 32 | 379,846,656 |
| 125 × 125 | 16 × 16 | 94,650,768 |
| 111 × 111 | 14 × 14 | 72,705,024 |
| 97 × 97 | 13 × 13 | 61,242,768 |
| 21 × 24 | 3 × 3 | 3,309,120 |

Convolution multiply-accumulate counts sum `9 × C_in × C_out × H_out × W_out` for all eight convolutions. Each head adds 384 or 1,920 MACs, respectively. Actual runtime, memory and throughput depend on shape, micro-batch composition, device and framework kernels. The estimates omit normalization, pooling, activations, bias additions, backward passes and data handling. The effective window of 16 is pending practical GPU memory and throughput verification.

## Collation and accumulation

Use `DataLoader(view, batch_size=EFFECTIVE_BATCH_SIZE, collate_fn=collate_native)` with an approved [`PreprocessedDataset`](../../src/data/dataset.py). [`collate_native`](../../src/data/batching.py) stacks consecutive equal-sized slices and leaves other shapes in separate micro-batches, preserving image values, ordering, labels, sample and patient identifiers and spatial metadata. Pass only `micro_batch.images` to a model. Future training can call `backward_accumulation_window(model, micro_batches)` after clearing the previous window's gradients. It backpropagates each micro-batch's summed cross-entropy divided by the actual window slice count and returns the detached mean. The caller controls gradient clearing and optimizer steps, including the last partial window.

Use identical sample order and corresponding augmentation draws for paired configurations. The approved preprocessing config uses seed `42`. Augmentation derives its local PCG64 seed from a versioned SHA-256 serialization of the global seed, fold or final-training identifier, epoch and stable sample path. Model, pooling, margin and worker are excluded from the draw. Horizontal flipping remains disabled for the accepted preprocessing. [Phase 4.4 augmentation methodology](phase_4_4_preprocessing_validation_report.md#8-data-augmentation-validation)

## Manual runtime checks

At initial architecture implementation, the repository `.venv` had Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and h5py 3.16.0. The user subsequently reported installing PyTorch 2.15.0+cpu in that environment and confirmed local CUDA was unavailable. From the project root, run the expanded synthetic regression suite with the existing interpreter.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -B -m unittest -v test_dataset_integrity test_preprocessing test_evaluation test_architecture
```

The previous run covered 10 integrity, 19 preprocessing, 19 evaluation and 17 architecture cases. The expanded suite defines **82 cases**. It adds 10 integrity tests for scope, manifests, file fingerprints, inventory, and path isolation, six preprocessing tests for verified loading and unchanged development views, and one architecture test for the development-scope requirement. The original architecture cases cover the following behaviors.

| Cases | Scope |
|---:|---|
| 7 | Construction, independent storage, exact block structure and counts, native shapes, invalid input, CPU and optional CUDA gradients through the Grad-CAM target |
| 3 | Numerically known AAP and SPP averages, odd and singleton maps, descriptor order and parameter-free pooling |
| 5 | DataLoader collation, batch vs. individual logits, unequal micro-batches, short final window and empty input errors |
| 2 | Feasibility reporting with synthetic views and held-out-record rejection before image loading |

In an authorized Colab GPU session with the source checkout available from the project root, inspect the actual runtime and run the targeted synthetic case. The case skips when `torch.cuda.is_available()` is false. Record a skip separately from a passed CUDA check. [Synthetic architecture tests](../../test_architecture.py)

```bash
nvidia-smi
python -B -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name() if torch.cuda.is_available() else "CUDA unavailable")'
python -B -m unittest -v test_architecture.ModelTests.test_cuda_forward_and_backward_to_grad_cam_target
```

| Verification | Status |
|---|---|
| Previous synthetic regression | User reported success for the 65-case suite. Exact passed and skipped counts unavailable. |
| Expanded synthetic regression with partition-aware integrity tests | Pending manual execution |
| CUDA smoke and effective batch feasibility | Pending GPU availability and manual execution |
| Real development verification and ROI feasibility | Approved route implemented. Pending manual execution. |
| Final shared B1/B2 margin | Pending Phase 6 selection under DEC-011 |
| Phase 5 closure | Pending user approval |

## Development-only ROI feasibility

The three exact split manifest hashes match the saved integrity record. Their metadata identifies `fold_1` through `fold_5`, with 186 development patients and 2,445 development slices. `fold_1` has 38 patients and 500 slices. The other four folds contain 148 patients and 1,945 slices. These observations concern manifest metadata. Current MATLAB contents require a fresh verification before real preprocessing.

The default [`PreprocessingPipeline(project_root)`](../../src/data/pipeline.py) still verifies all MRI contents before building a view. A development view selected from that default pipeline comes after the content check for all 619 independent test files. Phase 5 feasibility requires `verification_scope="development"`, which verifies the exact split manifests, the accepted candidate, partition membership and coverage, and the saved canonical inventory SHA-256 before hashing the development files only. [Integrity API](../../dataset_integrity.py) · [DEC-020](../DECISIONS.md#dec-020--resolution-and-independent-test-isolation)

The filesystem inventory check still requires all manifest paths, including held-out paths, to exist as regular files and rejects unexpected MATLAB files and symbolic links within the MRI inventory. Held-out sizes and hashes are outside the check. The development pipeline loads only records from the verified manifest snapshot and checks path and file identity before MRI decoding. Its restriction applies at the application level. Operating-system permissions are managed separately. A custom development preprocessing config must be a regular JSON file outside `Data/raw` with a link-free path.

Run the following from the project root with the checked-in preprocessing config and no flip eligibility evidence. The pipeline first prints the scope-specific verification result. The feasibility assessment reuses that session.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -B - <<'PY'
from pathlib import Path
from pprint import pprint
from src.architecture_validation import assess_development_roi_feasibility
from src.data.pipeline import PreprocessingPipeline

pipeline = PreprocessingPipeline(Path.cwd(), verification_scope="development")
print(pipeline.integrity, flush=True)
pprint(assess_development_roi_feasibility(pipeline), sort_dicts=False)
PY
```

Expected verification output for the accepted cohort includes 186 development patients, 2,445 development files verified, 47 independent test patients, and zero independent test MRI files opened. These are expected counts. A successful development run confirms the current development bytes against the saved baseline. The saved aggregate is checked from canonical baseline records, and the current held-out contents remain unverified.

For each configured margin, the assessment inventories all unaugmented development crops. It samples one slice per `fold_1` training patient using NumPy PCG64 seeded from the approved config, then runs the actual preprocessing augmentation at epoch 0. It keeps manifest order and uses the same sampled slices and draws across margins. Each scope reports slice and patient coverage, axis and aspect-ratio quantiles, final grid counts, undersized slice dimensions and classes, and any empty crops. It retains the identity of each problematic slice. For each scope and margin it runs disposable CPU models at the smallest short axis, median crop area, largest crop area and greatest elongation, using synthetic tensors of the observed shapes. The report records each pooling path's forward check outcome or failure reason. Other grids are calculated analytically. The finite augmentation sample estimates observed feasibility for those draws. Continuous-angle safety, failures in rare shapes, and later training behavior require separate evidence.

Record the checkout revision or diff, PyTorch and dependency versions, operating system, device and CUDA information, and the seed and fold identifiers with the run. Use byte-identical split manifests and baseline across environments. Record the accepted split candidate SHA-256, the split configuration's **metadata** fingerprint and the baseline's separate **MATLAB content** fingerprint. Record exact-byte SHA-256 of the preprocessing and evaluation configs along with the source revision specifying the architecture. The inspected config hashes are `73d177e8257dab3882d4cbc89c7d52ef494db3906d2b235f8fa4393a6f6c2f12` for preprocessing and `85b5312db59f33095d4b8456cb96422fb9a15b773b2f25e8df7c1777524fbf8c` for evaluation. [Integrity requirements](../DECISIONS.md#dec-014--dataset-integrity-and-reproducible-execution) · [Approved margin selection](../DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection)
