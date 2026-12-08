# Phase 5 — Technical architecture and validation

## Executive summary

The user approved the PyTorch architecture and formally closed Phase 5 — Technical Architecture on 2026-12-08. The four classifiers, native-shape batching, gradient accumulation and development-scoped integrity verification are implemented. The planned Phase 5 technical validation is complete within the evaluated scope. Phase 6 begins with definition of the common training protocol. [Project state](../PROJECT_STATE.md#current-phase)

The saved development run verified 2,445 MRI files from 186 development patients and reported zero independent test files opened. At the three candidate ROI margins, 7,779 crop evaluations produced no empty or undersized crops, and all 48 representative forward checks passed. The saved Tesla T4 notebook shows that all four configurations passed forward/backward checks and processed a synthetic effective batch of 16 slices. The user reported successful local execution of the 65- and 82-definition regression suites. Exact local pass and skip counts and durations are unavailable. [Saved ROI output](../../phase_5_roi_feasibility.txt) · [Executed GPU notebook](../../notbooks/phase_5_gpu_validation.ipynb)

## Architecture

The four configurations share the same custom 2D CNN design. Each configuration has independently instantiated trainable weights and is designed for training from scratch. All eight convolutions have 3 × 3 kernels, one pixel of internal padding, dilation 1 and no bias. Each convolution is followed by eight-group affine GroupNorm and ReLU. PyTorch default initialization applies. The backbone has no additional spatial pooling, and each classifier uses a single linear head. [Model source](../../src/models.py) · [DEC-007](../DECISIONS.md#dec-007--cnn-architecture)

```mermaid
flowchart LR
    MRI["Native single-channel float32 MRI or ROI"] --> C1["Block 1 · 16 channels · strides 2, 1"]
    C1 --> C2["Block 2 · 32 channels · strides 2, 1"]
    C2 --> C3["Block 3 · 64 channels · strides 2, 1"]
    C3 --> C4["Block 4 · 128 channels · strides 1, 1 · Grad-CAM target"]
    C4 --> AAP["AAP · 1 × 1"]
    C4 --> SPP["Average SPP · 1 × 1 then 2 × 2"]
    AAP --> H1["Linear · 128 → 3"]
    SPP --> H2["Linear · 640 → 3"]
    H1 --> Out["Three raw logits"]
    H2 --> Out
```

The total spatial stride is 8. With `hₛ = ceil(H / s)` and `wₛ = ceil(W / s)`, the final feature map is `128 × h₈ × w₈` per slice. GroupNorm and ReLU preserve spatial dimensions.

| Block | Conv 1 output per sample | Conv 2 output per sample | Conv and GroupNorm parameters |
|---|---|---|---:|
| 1 | `16 × h₂ × w₂`, stride 2 | `16 × h₂ × w₂`, stride 1 | 2,512 |
| 2 | `32 × h₄ × w₄`, stride 2 | `32 × h₄ × w₄`, stride 1 | 13,952 |
| 3 | `64 × h₈ × w₈`, stride 2 | `64 × h₈ × w₈`, stride 1 | 55,552 |
| 4 | `128 × h₈ × w₈`, stride 1 | `128 × h₈ × w₈`, stride 1 | 221,696 |
| **Backbone total** | | | **293,712** |

Each block contributes `9 × (C_in × C_out + C_out²)` convolution weights and `4 × C_out` GroupNorm parameters.

## Model construction and parameter counts

```python
from src.models import build_model

model = build_model("A1")
target = model.grad_cam_target
```

The factory supports A1, A2, B1 and B2 and exposes `input_kind` and `pooling_kind`. The Grad-CAM target is the post-GroupNorm, post-ReLU output of block 4, immediately before pooling. The model accepts `[1, H, W]` or `[N, 1, H, W]` float32 and returns `[N, 3]` raw logits in the authoritative order of meningioma, glioma and pituitary tumor. Cross-entropy consumes raw logits. Probability-based evaluation applies softmax. [Class mapping](../../src/data/loader.py) · [Phase 4.5 evaluation methodology](phase_4_5_evaluation_methodology.md#2-classification-metrics-and-patient-aggregation)

| Configuration | Input | Pooling | Pooled features | Head parameters | Observed total trainable parameters |
|---|---|---|---:|---:|---:|
| A1 | Whole MRI | AAP | 128 | 387 | 294,099 |
| A2 | Whole MRI | SPP | 640 | 1,923 | 295,635 |
| B1 | Tumor-centered ROI | AAP | 128 | 387 | 294,099 |
| B2 | Tumor-centered ROI | SPP | 640 | 1,923 | 295,635 |

AAP flattens the 1 × 1 global descriptor. SPP concatenates the global descriptor followed by the 2 × 2 descriptor, with channel-major flattening within each level. Pooling contributes zero trainable parameters. SPP adds 1,536 head parameters, about 0.52% of the AAP model total. The natural heads remain approved. The saved CUDA smoke test verified the total for every model. [DEC-010](../DECISIONS.md#dec-010--whole-mri-and-tumor-roi-pooling-comparison) · [GPU notebook, In[4]](../../notbooks/phase_5_gpu_validation.ipynb)

## Native-dimension compatibility

The pipeline preserves source whole-MRI and cropped ROI dimensions without preprocessing resize or batch padding. Whole-MRI preprocessing uses no expert mask. GroupNorm operates per sample. The mathematical minimum is 1 × 1, exercised by synthetic runtime checks for both pooling designs in the user-reported local suite. The practical minimum is nine pixels on each input axis, yielding at least 2 × 2 spatial cells before pooling. Adaptive bins can overlap on odd-sized feature-map axes, and a singleton axis can repeat information across bins. These effects limit the distinct spatial information provided by SPP on small maps. [Architecture tests](../../test_architecture.py) · [DEC-009](../DECISIONS.md#dec-009--variable-spatial-input-dimensions)

`collate_native` stacks consecutive equal-shaped samples and preserves input order, pixels, labels and spatial metadata. `backward_accumulation_window` divides summed slice losses by the actual number of slices in the window, including a short final window. The caller handles gradient clearing and optimizer steps. The approved paired design uses common sample order and corresponding augmentation draws. The PCG64 seed is derived from SHA-256 over the global seed, run identifier, epoch and stable sample path. Pooling, ROI margin and worker are absent from this seed. Horizontal flipping is disabled for the accepted experiments. [Batching implementation](../../src/data/batching.py) · [Phase 4.4 augmentation methodology](phase_4_4_preprocessing_validation_report.md#8-data-augmentation-validation)

| Native `H × W` | Final spatial grid | Analytical convolution MACs per slice |
|---|---|---:|
| 512 × 512 | 64 × 64 | 1,519,386,624 |
| 256 × 256 | 32 × 32 | 379,846,656 |
| 125 × 125 | 16 × 16 | 94,650,768 |
| 111 × 111 | 14 × 14 | 72,705,024 |
| 97 × 97 | 13 × 13 | 61,242,768 |
| 21 × 24 | 3 × 3 | 3,309,120 |

The analytical counts sum `9 × C_in × C_out × H_out × W_out` over eight convolutions. Each linear head adds 384 MACs for AAP or 1,920 for SPP. The counts exclude normalization, activation, pooling, bias additions, backward passes and data movement. The 256 × 256 runtime check used synthetic input.

## Manual runtime checks

The user manually verified Ubuntu Linux, Python **3.12.16** under `uv` in the project-root `.venv`, and PyTorch **2.15.0+cpu**. CUDA availability was `False`, as expected for the installed CPU wheel.

| Validation stage | Test definitions | Evidence |
|---|---:|---|
| Original Phase 4 regression | 48 | Phase 4.5 verification record |
| Initial Phase 5 architecture additions | 17 | 65-definition suite reported successful by the user |
| Partition-aware integrity additions | 17 | 10 integrity, six preprocessing and one architecture test added |
| Final expanded regression | 82 | Manual run reported successful by the user |

The local pass and skip totals and elapsed times are unavailable. The CUDA-specific case has a separate saved Colab result. The local command used by the user is recorded below. [Phase 4.5 verification record](phase_4_5_evaluation_methodology.md#manual-runtime-verification) · [Architecture tests](../../test_architecture.py)

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
.venv/bin/python -B -m unittest -v \
test_dataset_integrity test_preprocessing test_evaluation test_architecture
```

## Partition-aware integrity verification

The original preprocessing constructor opened and hashed all 3,064 MATLAB files before selecting a view. This included 619 independent test files. The approved development scope verifies the byte-exact manifests, accepted split candidate fingerprint, patient assignments and coverage, saved baseline records and development MRI contents. It uses the verified manifest snapshot to limit supported raw and processed reads to development records and rejects independent test views and unsafe path redirection. Filesystem inventory checks still cover held-out paths. The restriction applies within the application. Operating-system permissions are managed separately. [Integrity implementation](../../dataset_integrity.py) · [Pipeline implementation](../../src/data/pipeline.py) · [DEC-014](../DECISIONS.md#dec-014--dataset-integrity-and-reproducible-execution)

| Interface | Verification or access scope |
|---|---|
| `verify_baseline(project_root)` | Full-dataset content verification for authorized workflows |
| `verify_baseline(project_root, scope="development")` | Development-only content verification |
| `PreprocessingPipeline(project_root, verification_scope="development")` | Verified development-only preprocessing |

The saved manual run reported development scope, passed split manifest verification, 186 development patients, 2,445 development MRI files verified, 47 independent test patients, and zero independent test MRI files opened. Independent test contents remained unverified. The run reproduced the saved aggregate SHA-256 from canonical baseline records. A fresh hash of all original MRI contents requires full verification. The independent test cohort remains reserved for authorized final evaluation. [Saved verification header](../../phase_5_roi_feasibility.txt#L1-L8) · [DEC-020](../DECISIONS.md#dec-020--resolution-and-independent-test-isolation)

## Development-only ROI feasibility

The saved assessment uses the accepted folds `fold_1` through `fold_5` and the checked-in preprocessing config. Each margin covers all 2,445 unaugmented development slices from 186 patients. The augmented subset contains one reproducibly sampled slice per training patient outside `fold_1`, for 148 slices from 148 patients per margin. Sampling uses seed 42 and preprocessing epoch 0. The same slices and draws are used across margins. For each scope and margin, disposable CPU models run synthetic tensors with observed ROI shapes selected by smallest short axis, median area, largest area and greatest elongation. The remaining feature-map shapes are calculated analytically. [Assessment implementation](../../src/architecture_validation.py) · [Saved ROI output](../../phase_5_roi_feasibility.txt)

### Unaugmented development crops

| Metric | 20% | 30% | 40% |
|---|---:|---:|---:|
| Assessed slices | 2,445 | 2,445 | 2,445 |
| Assessed patients | 186 | 186 | 186 |
| Slices with valid geometry | 2,445 | 2,445 | 2,445 |
| Minimum height, px | 21 | 25 | 27 |
| Minimum width, px | 24 | 26 | 30 |
| Median height, px | 97 | 111 | 125 |
| Median width, px | 97 | 111 | 125 |
| Maximum height, px | 409 | 467 | 512 |
| Maximum width, px | 444 | 478 | 511 |
| Minimum feature-map height | 3 | 4 | 4 |
| Minimum feature-map width | 3 | 4 | 4 |
| Median feature-map height | 13 | 14 | 16 |
| Median feature-map width | 13 | 14 | 16 |
| Undersized crops | 0 | 0 | 0 |
| Empty crops | 0 | 0 | 0 |
| AAP forward checks passed | 4/4 | 4/4 | 4/4 |
| SPP forward checks passed | 4/4 | 4/4 | 4/4 |

### Sampled augmented development crops

| Metric | 20% | 30% | 40% |
|---|---:|---:|---:|
| Assessed slices | 148 | 148 | 148 |
| Assessed patients | 148 | 148 | 148 |
| Slices with valid geometry | 148 | 148 | 148 |
| Minimum height, px | 24 | 26 | 30 |
| Minimum width, px | 24 | 26 | 30 |
| Median height, px | 90 | 104 | 116 |
| Median width, px | 89.5 | 102.5 | 115.5 |
| Maximum height, px | 257 | 293 | 331 |
| Maximum width, px | 256 | 292 | 328 |
| Minimum feature-map height | 3 | 4 | 4 |
| Minimum feature-map width | 3 | 4 | 4 |
| Median feature-map height | 12 | 13 | 15 |
| Median feature-map width | 12 | 13 | 15 |
| Nonzero rotations | 46 | 46 | 46 |
| Undersized crops | 0 | 0 | 0 |
| Empty crops | 0 | 0 | 0 |
| AAP forward checks passed | 4/4 | 4/4 | 4/4 |
| SPP forward checks passed | 4/4 | 4/4 | 4/4 |

Height and width are summarized independently. Extrema or medians for the two axes can come from different slices. The nonzero rotation statistics were identical at each margin, with a minimum of −8.1281°, median of −1.0125° and maximum of +9.7787°.

The saved output accounts for **7,335 unaugmented** and **444 augmented** crop evaluations, for **7,779 evaluations** including repeated source slices across margins. Every assessed crop exceeded the practical minimum on both axes. No empty or undersized crops were reported for meningioma, glioma or pituitary tumor in any group. AAP passed 24/24 forward checks and SPP passed 24/24, for **48/48** in total. Larger margins yielded larger median feature-map axes and retained more surrounding context. All three margins are architecturally feasible in the evaluated development settings and the observations require no architecture change. [Saved ROI output](../../phase_5_roi_feasibility.txt) · [Phase 4.4 ROI geometry](phase_4_4_preprocessing_validation_report.md#7-roi-geometry-analysis)

## Google Colab environment and GPU smoke tests

The user connected through the VS Code Colab extension. The executed notebook records the environment in In[1]. The initial import failed while the source was absent in In[2]. After the user placed `src/`, `dataset_integrity.py` and `test_architecture.py` in the remote environment, In[3] recorded a successful model import. The user confirmed that the GPU validation used only synthetic input and involved no MRI dataset upload. [GPU notebook, In[1]–In[4]](../../notbooks/phase_5_gpu_validation.ipynb)

| Component | Observed value |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| CUDA available | True |
| PyTorch CUDA version | 13.0 |
| Device | Tesla T4 |
| Total GPU memory | 14.56 GiB |

In[4] checked output shape, finite logits and cross-entropy loss, present and finite gradients for all trainable parameters, and exact parameter counts. The saved output includes all four memory readings and ends with `ALL FOUR GPU SMOKE TESTS PASSED`.

| Model | Synthetic input | Logits shape | Trainable parameters | Peak allocated memory, MiB | Status |
|---|---|---|---:|---:|---|
| A1 | 1 × 1 × 512 × 512 | 1 × 3 | 294,099 | 67.95 | Passed |
| A2 | 1 × 1 × 512 × 512 | 1 × 3 | 295,635 | 67.96 | Passed |
| B1 | 1 × 1 × 111 × 125 | 1 × 3 | 294,099 | 21.46 | Passed |
| B2 | 1 × 1 × 111 × 125 | 1 × 3 | 295,635 | 21.48 | Passed |

## CUDA and Grad-CAM target validation

In[5] selected `test_cuda_forward_and_backward_to_grad_cam_target` from the repository suite. The saved output reports **one executed, one passed, zero failed, zero skipped, 0.945 s**. The case exercises all four configurations and checks that the target is the input to pooling and that its gradient under cross-entropy is present, finite and nonzero. The result establishes CUDA gradient propagation to the designated block within the test scope. Full attribution generation, spatial alignment and attribution quality remain for Phase 7. [GPU notebook, In[5]](../../notbooks/phase_5_gpu_validation.ipynb) · [Test implementation](../../test_architecture.py) · [DEC-018](../DECISIONS.md#dec-018--grad-cam-and-spatial-attribution-metrics)

## Effective batch size and GPU memory

In[6] used four micro-batches of four synthetic 512 × 512 slices for A1 and A2. B1 and B2 used sixteen single-slice micro-batches. The ROI shape sequence `(21, 39), (48, 108), (97, 97), (111, 125), (125, 125), (202, 256), (260, 328), (391, 511)` was repeated twice. Each configuration divided micro-batch summed cross-entropy by 16 and made one optimizer update. The temporary AdamW optimizer at `lr=1e-3` served this synthetic check. Training optimizer and learning rate remain Phase 6 decisions. [GPU notebook, In[6]](../../notbooks/phase_5_gpu_validation.ipynb)

| Metric | A1 | A2 | B1 | B2 |
|---|---:|---:|---:|---:|
| Effective batch size | 16 | 16 | 16 | 16 |
| Micro-batches | 4 | 4 | 16 | 16 |
| Optimizer updates | 1 | 1 | 1 | 1 |
| Synthetic mean loss | 1.1878 | 0.9591 | 1.0676 | 1.2667 |
| Valid gradients | True | True | True | True |
| Peak allocated memory, MiB | 206.33 | 206.34 | 58.74 | 58.76 |
| Peak reserved memory, MiB | 252.0 | 252.0 | 74.0 | 74.0 |
| Duration, s | 1.053 | 0.113 | 0.188 | 0.078 |
| Status | Passed | Passed | Passed | Passed |

The maximum observed PyTorch allocator peaks were **206.34 MiB allocated** and **252 MiB reserved**. Peak allocation was about 71.5% lower for the ROI configurations under these specific inputs. Both tensor dimensions and physical micro-batch sizes differed. AAP and SPP had similar peaks within a representation under the same micro-batching strategy. The notebook timed single sequential runs without controlled warm-up or repetition. The timings do not support a pooling speed ranking. The notebook implemented its own accumulation loop, so the result establishes synthetic feasibility on the T4. Direct GPU coverage of every repository batching helper and full training-engine integration remain separate tasks. No experimental model weights or checkpoints were produced.

## Scientific conclusions

The recorded checks support the shared, stride-8 CNN design, native-size whole-MRI and ROI input handling, AAP and average-based SPP, and the natural classifier heads with their exact parameter counts. The development verification path checked the intended cohort while keeping all held-out files closed. Each candidate ROI margin met the architecture criteria within the evaluated scope. The CPU and CUDA checks support runtime compatibility in the recorded environments and the CUDA test establishes gradient flow to the future Grad-CAM target. Effective batch size 16 is feasible for the tested synthetic T4 workloads and remains the initial Phase 6 choice, subject to real training feasibility.

## Limitations and threats to validity

- The local regression suites are supported by the user's report. Exact pass and skip totals and durations remain unavailable. The CPU and Colab Python and PyTorch builds differ, and compatibility evidence is bounded by the recorded checks.
- The augmented feasibility sample covers one draw per eligible training patient at epoch 0. Continuous-angle behavior, rare shapes and later epochs remain untested by this assessment.
- Small pre-pooling grids can yield coarse attribution maps. Interpolation cannot recover lost spatial information. Attribution quality and causal reliance require separate evidence.
- Native-dimension compatibility establishes shape support. Resolution invariance and shortcut risk remain open. In the accepted cohort the 15 native 256 × 256 slices belong to one held-out patient with a pituitary tumor. The shape test used synthetic 256 × 256 inputs. Current independent test-image behavior remains unverified. [DEC-020](../DECISIONS.md#dec-020--resolution-and-independent-test-isolation)
- Synthetic memory, timing, losses and gradients support feasibility within specific test conditions. Real throughput, data loading, training-engine integration, classification performance and generalization remain unevaluated. Phase 5 provides no evidence that confirms a classification, shortcut-learning or attribution hypothesis.
- A single selection fold can favor a margin specific to its patients or pilot conditions. Development estimates that reuse the selection fold depend on that selection. [DEC-011](../DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection) · [Phase 4.5 development and independent test protocol](phase_4_5_evaluation_methodology.md#3-development-cross-validation-and-independent-testing)

## Evidence and reproducibility

| Evidence | Provenance and status |
|---|---|
| Development integrity and ROI feasibility | Original user-generated text output available at [phase_5_roi_feasibility.txt](../../phase_5_roi_feasibility.txt). |
| Colab CUDA, smoke and effective batch checks | Executed [notbooks/phase_5_gpu_validation.ipynb](../../notbooks/phase_5_gpu_validation.ipynb), with preserved working-tree outputs and counts. In[1] records environment, In[3] import, In[4] smoke, In[5] CUDA test and In[6] accumulation. |
| Local synthetic regression | User-reported successful runs of the 65- and 82-definition suites. No standalone local terminal log was found. If the original terminal output is available, the recommended local preservation path is the Git-ignored `Data/phase_5_cpu_regression.log`. |
| Historical methodology | [Phase 4.4 preprocessing](phase_4_4_preprocessing_validation_report.md) · [Phase 4.5 evaluation](phase_4_5_evaluation_methodology.md) · [Decision log](../DECISIONS.md) |

The inspected local source revision is `7cc68bb`. The saved runtime outputs do not record an exact source revision for the manually executed sessions. For future authorized runs, retain the checkout revision or working diff, exact runtime and dependency versions, device, random seed, fold, epoch and configuration fingerprints. Keep the accepted split manifests and baseline byte-identical across environments that have authorized dataset access. Keep MRI data, private patient-level information, environment directories and credentials outside version-controlled evidence. [DEC-014](../DECISIONS.md#dec-014--dataset-integrity-and-reproducible-execution)

| Recorded fingerprint | SHA-256 |
|---|---|
| Preprocessing configuration, matched to saved assessment | `73d177e8257dab3882d4cbc89c7d52ef494db3906d2b235f8fa4393a6f6c2f12` |
| Evaluation configuration, inspected checkout | `85b5312db59f33095d4b8456cb96422fb9a15b773b2f25e8df7c1777524fbf8c` |
| Accepted split candidate | `92bd4cd317d236e8518124730d1066b4d063d4f6486aad3ac80cf82060a71b7f` |
| Split dataset metadata | `606c8ed89cacfa38875811dba31d056bbd1c3a0a2bfeefdac646b9296361096a` |
| Saved baseline content aggregate, checked from records in the manual run | `5aa7dfce802eeead68878fe6fd2bec7824652bcb1a9c5209789ec5d0b29e9d01` |

The split metadata fingerprint covers the accepted inventory metadata. The baseline aggregate represents the saved inventory of full MATLAB-file hashes. The development assessment used `PreprocessingPipeline(Path.cwd(), verification_scope="development")` and `assess_development_roi_feasibility(pipeline)` with the checked-in configuration and no flip eligibility evidence. [Preprocessing config](../../configs/preprocessing.json) · [Assessment entry point](../../src/architecture_validation.py)

## Remaining Phase 6 decisions

Keep 20%, 30% and 40% as candidates. The closure brief specifies `fold_1` as the predetermined pilot validation fold. The earlier DEC-011 entry described Fold 1 as provisional. The validation procedure already excluded `fold_1` from augmentation sampling. Pilot execution follows definition and implementation of the common training protocol. [DEC-011](../DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection)

For each margin, use the other four accepted development folds for limited-budget B1 and B2 pilots, with comparable training conditions, budgets and seeds. Select the common margin maximizing `(MacroF1_B1(margin) + MacroF1_B2(margin)) / 2` on the patient-level validation metric. Resolve an exact tie by choosing the smaller feasible margin and freeze one margin for both ROI configurations before the primary experiments. Keep independent test data outside all selection. Pilot budget, optimizer, learning rate, scheduling, checkpoint policy and real-run verification of effective batch size 16 remain Phase 6 work. [Decision log](../DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection)

## Phase 5 acceptance checklist

- [x] PyTorch architecture approved and all four configurations implemented.
- [x] Native-size batching and slice-weighted accumulation implemented.
- [x] Local regression success reported by the user, with exact counts retained as an evidence limitation.
- [x] Development-scope integrity and all three ROI candidates validated within the evaluated scope.
- [x] All four CUDA smoke tests, the Grad-CAM target test, and synthetic effective batch size 16 verified from saved outputs.
- [x] Scientific report and evidence references finalized.
- [x] User formally approved and closed Phase 5 on 2026-12-08.

The final ROI margin remains pending Phase 6. Experimental training has yet to start.
