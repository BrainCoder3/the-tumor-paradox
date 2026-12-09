# Phase 6.3 — Real-Data Integration Protocol and Execution Strategy

| Item | Status |
|---|---|
| Protocol version | 1.0 |
| Phase 6.3 roadmap and protocol | Approved by the user |
| Phase 6.3.1 — Integration Protocol and Execution Strategy | Formally closed on 2026-12-09 |
| Phase 6.3.2 — Dedicated Integration Mode | Conditionally accepted under DEC-032. Message regression confirmation pending |
| Phases 6.3.3 and 6.3.4 | Combined preparation under DEC-033, with separate remote acceptance records pending |
| Real-data integration and scientific training | Pending |
| Independent test contents | Closed |

## 1. Executive summary

Phase 6.3 asks whether the complete training infrastructure can reliably train, validate, persist and recover all four CNN configurations on real development MRI data using available GPU resources. The approved main campaign uses four two-epoch runs with Fold 1 held out, plus targeted checks at the two smaller ROI margins. Integration acceptance depends on technical correctness, resource feasibility and recoverability. Scientific model comparison, ROI margin selection and final training-duration selection belong to later stages.

Phase 6.1 provides the approved scientific settings, and DEC-031 records the integration-specific decisions. The available evidence includes Phase 5 crop geometry and synthetic GPU results, plus the user's confirmation of 107 successful Phase 6.2 CPU tests. The real-data measurements and acceptance checks below are planned. [Common training protocol](phase_6_1_training_protocol.md) · [DEC-031](DECISIONS.md#dec-031--real-data-integration-protocol-and-execution-strategy) · [Phase 5 evidence](analytics/phase_5_architecture_validation.md) · [Phase 6.2 verification](analytics/phase_6_2_implementation_validation.md#test-coverage-and-manual-verification)

## 2. Integration objectives

- Verify real-data preprocessing, deterministic epoch preparation, native-shape batching, effective gradient accumulation and end-to-end compatibility for A1, A2, B1 and B2.
- Measure GPU memory consumption and actual training and validation throughput.
- Verify local checkpoint persistence, remote backup, restoration and continuation after interruption.
- Preserve independent test isolation and produce trusted evidence of technical completion.

## 3. Approved Phase 6.3 roadmap

| Subphase | Purpose and expected deliverable | Dependencies | Closure condition |
|---|---|---|---|
| 6.3.1 — Integration Protocol and Execution Strategy | Consolidate the approved workload, runtime, recovery strategy, acceptance criteria and gates in this protocol and the project records. | Phase 6.1 protocol, closed Phase 6.2, and user approval of integration decisions. | Approved protocol and formal closure recorded. |
| 6.3.2 — Dedicated Integration Mode | Design and implement an explicitly authorized development-only stage, isolated identities and artifacts, technical finalization, and controls for measurement and recovery. | Closed 6.3.1, separate implementation authorization and review of the design items in §17. | Reviewed implementation and verification of stage isolation, fixed workload, artifact contracts and execution controls within the authorized scope. |
| 6.3.3 — Colab Environment and Project Provisioning | Provide a matching checkout and an environment record with source and configuration fingerprints, dependency versions and explicit device selection. | Dedicated mode, separate provisioning authorization, available GPU runtime and approved source provisioning method. | Verify the imported checkout, approved configurations, dependencies, CUDA and cuDNN compatibility, and device identity and memory. |
| 6.3.4 — Development Dataset Provisioning and Verification | Provision authorized development files and exact metadata, with a verified development-only inventory and an isolation record. | Matching runtime and checkout, approved held-out inventory solution and explicit data transfer authorization. | Verify all 2,445 development files against the exact baseline and manifests, with zero independent test content access. |
| 6.3.5 — Real-Data GPU Feasibility Experiments | Produce verified coverage, diagnostics and resource measurements for the four main attempts and four targeted ROI checks. | Working integration mode, verified runtime and data, approved stress-check workload and explicit execution authorization. A1's second epoch depends on the recovery exercise in 6.3.6. | Complete the main workload and stress checks and verify the applicable feasibility and coverage criteria. |
| 6.3.6 — Persistence and Recovery Validation | Verify local commits, a coherent remote backup and A1 continuation after runtime recreation. | Explicit authorization for recovery and Drive access and transfers, supported pause mechanism, approved backup design and a verified local A1 epoch-1 commit from 6.3.5. | Verify backup, restore and resumed epoch-2 commit and finalization, with consistent history and all checkpoint dependencies. |
| 6.3.7 — Integration Results and Scientific Readiness | Consolidate verified results, limitations, resource estimates and trusted completion evidence. | Verified workload and recovery outcomes, a trusted evidence workflow and explicit review authorization. | Verify all acceptance criteria and obtain explicit approval of the completion record. Scientific launches have separate gates. |

Each subphase from 6.3.2 through 6.3.7 requires separate authorization. The A1 epoch boundary is the planned handoff between GPU execution and recovery validation. [Project roadmap](provisional_roadmap.md#phase-63-subphases)

## 4. Main workload and ROI stress checks

| Configuration | Representation | Pooling | Per-side ROI margin | Epochs |
|---|---|---|---:|---:|
| A1 | Whole MRI | Adaptive Average Pooling (AAP) | — | 2 |
| A2 | Whole MRI | Spatial Pyramid Pooling (SPP) | — | 2 |
| B1 | Tumor ROI | AAP | 40% | 2 |
| B2 | Tumor ROI | SPP | 40% | 2 |

Use fresh matched model initialization, independent optimizer state, approved preprocessing and augmentation, and identical ordered effective-window membership across configurations for each corresponding epoch. Native shapes can yield different physical micro-batch boundaries. Cover every expected training and validation sample. The user launches each attempt manually, one experiment at a time.

Epoch 1 exercises real-data loading, training, validation, checkpoint creation independent of score-based selection, and persistence. Epoch 2 exercises epoch-dependent augmentation, scheduler progression, continued training and recovery compatibility.

In Phase 5, unaugmented development median height and width both increased from 97 px at 20% to 111 px at 30% and 125 px at 40%. In the sampled augmented assessment, median height increased from 90 to 104 to 116 px, and median width from 89.5 to 102.5 to 115.5 px. Each axis was summarized independently. The larger observed crops motivate using 40% for initial memory and native-shape stress testing. All three per-side margins remain scientific candidates. [Phase 5 ROI geometry](analytics/phase_5_architecture_validation.md#development-only-roi-feasibility) · [DEC-011](DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection)

| Targeted check | Per-side ROI margin |
|---|---:|
| B1 | 20% |
| B1 | 30% |
| B2 | 20% |
| B2 | 30% |

These short real-data checks target small-ROI geometry, native-shape and spatial-pooling compatibility, augmentation-related crop behavior, physical micro-batching and numerical stability. Sample selection, duration and number of accumulation windows require review before execution. The checks are part of technical integration and remain separate from the six formal ROI margin pilots.

## 5. Dataset partition policy

| Accepted partition | Patients | MRI slices |
|---|---:|---:|
| Complete dataset | 233 | 3,064 |
| Development cohort | 186 | 2,445 |
| Independent test cohort | 47 | 619 |

| Integration purpose | Folds | Patients | MRI slices |
|---|---|---:|---:|
| Training | `fold_2` through `fold_5` | 148 | 1,945 |
| Validation | `fold_1` | 38 | 500 |

These counts come from the accepted split report. Reuse the exact `Data/patient_splits.csv`, `Data/slice_splits.csv`, `Data/split_config.json` and `Data/dataset_integrity.json`. Preserve the original MRI files and annotations, stable sample IDs, and exact string patient IDs including leading zeros. Verify membership and zero patient overlap between training and validation. Keep independent test images, tumor annotations and prediction results outside integration. [Accepted split report](analytics/phase_4_3/report.md) · [DEC-013](DECISIONS.md#dec-013--patient-level-splitting-and-accepted-manifests) · [DEC-014](DECISIONS.md#dec-014--dataset-integrity-and-reproducible-execution) · [DEC-020](DECISIONS.md#dec-020--resolution-and-independent-test-isolation)

Maintain the authoritative class order by mapping MATLAB labels 1, 2 and 3 to model indices 0, 1 and 2 for meningioma, glioma and pituitary tumor, respectively. Preserve full-precision probabilities and the approved all-slice patient aggregation and coverage checks. The split configuration's metadata fingerprint covers inventory fields such as paths and native dimensions. The baseline content fingerprint incorporates SHA-256 digests of the full original MATLAB files. Development verification checks live development contents and uses the saved records for the full baseline inventory. [Phase 6.1 evaluation contract](phase_6_1_training_protocol.md#7-common-epoch-and-evaluation-contracts) · [Phase 4.5 evaluation methodology](analytics/phase_4_5_evaluation_methodology.md#7-software-and-prediction-contracts)

## 6. Training settings

| Parameter | Integration setting | Basis |
|---|---|---|
| Optimizer | AdamW with fresh state and AMSGrad disabled | Common |
| Initial learning rate | 0.0003 | Common |
| Betas | 0.9, 0.999 | Common |
| Epsilon | 1e-8 | Common |
| Weight decay | 0.01 for convolutional and linear weights | Common |
| Weight decay exclusions | GroupNorm parameters and all biases | Common |
| Loss | Unweighted slice-level cross-entropy on raw logits | Common |
| Effective accumulation window | 16 slices | Common |
| Maximum physical training micro-batch | 4 slices | Common |
| Maximum physical validation batch | 4 slices | Common |
| Precision | FP32 | Common |
| Scheduler | `CosineAnnealingLR`, one advancement per completed epoch | Common |
| Minimum learning rate | 0.00001 | Common |
| Main run duration | 2 complete epochs per configuration | Integration |
| Main run `T_max` | 2 | Integration |
| Early stopping | Disabled for integration | Integration |
| Master seed | 42 | Common |
| Data-loader workers | 0 | Common |
| Persistent workers | Disabled | Common |
| Pinned memory | Disabled | Common |
| Drop last | False | Common |
| Gradient clipping | Disabled | Common |
| Data caching | Disabled | Common |
| Artificial resizing and padding | Disabled | Common |
| Checkpoint frequency | Every completed epoch | Common |

Reuse the frozen preprocessing and evaluation configurations. Normalize on nonzero foreground before cropping, preserve native dimensions and apply online augmentation only during training. Keep the approved rotation, contrast and noise settings, with horizontal flipping disabled under the approved eligibility policy. Synchronize the training image and mask geometry before ROI cropping. Use deterministic epoch-wise order, pair augmentation draws across corresponding samples and configurations, and retain fixed manifest order in validation. Use the approved PyTorch initialization, best-effort CUDA determinism and warning reporting. Keep the same learning rate, batch limits and FP32 precision if any run fails and report the failure. [Common optimization](phase_6_1_training_protocol.md#2-optimization-and-accumulation) · [Approved preprocessing](phase_6_1_training_protocol.md#3-preprocessing-and-augmentation) · [Reproducibility](phase_6_1_training_protocol.md#6-reproducibility) · [DEC-027](DECISIONS.md#dec-027--training-configuration-and-reproducibility-foundation)

Scientific pilots retain 15 fixed epochs and `T_max = 15`. Primary runs retain the 30-epoch maximum and `T_max = 30`, with early stopping after at least 20 completed epochs and patience 10 on strict patient Macro F1 improvement. Final scientific duration still follows the approved ceiling-of-median rule. Integration uses the shared seed namespaces for initialization, order and the loader with `fold_1` as the shared identity. Preprocessing shares the fold and stable sample identifier, and displayed epoch `e` supplies index `e - 1` for training order, the view, augmentation and loader construction. Experiment and attempt IDs, model and margin stay outside these seed inputs. [Development policy](phase_6_1_training_protocol.md#4-development-experiments) · [Final training policy](phase_6_1_training_protocol.md#5-final-full-development-training)

## 7. Expected workload

`1,945 = 121 × 16 + 9`. Each complete epoch has 121 full effective windows and one nine-slice tail. Divide each window's summed slice loss by its actual slice count, including nine for the tail, and perform one optimizer update per successful window.

| Quantity | Per complete epoch | Main four-run campaign |
|---|---:|---:|
| Integration runs | — | 4 |
| Training epochs | 1 | 8 |
| Training slice presentations | 1,945 | 15,560 |
| Validation slice presentations | 500 | 4,000 |
| Training patients | 148 | Same 148 across runs |
| Validation patients | 38 | Same 38 across runs |
| Full effective accumulation windows | 121 | 968 |
| Slices in the final incomplete window | 9 | 9 each epoch |
| Optimizer updates | 122 | 976 |
| Scheduler advancements | 1 | 8 |
| Completed epoch commits | 1 | 8 |

Campaign totals multiply the per-epoch workload by `4 × 2 = 8`. Slice presentations count repeat visits to the accepted development files. Exclude targeted ROI checks, terminal or selected-checkpoint inference, any independent recovery comparison run, retries of incomplete epochs, other failed or interrupted computation, provisioning and integrity verification from these totals. Actual durations await measurement.

## 8. GPU execution strategy and prior evidence

Use the Ubuntu laptop, VS Code, Codex and the existing Python 3.12 environment managed through uv for development, documentation and manual CPU tests. Preserve the original dataset locally. For GPU runs, use Google Colab through the VS Code Colab integration, explicitly select the device, and prefer a Tesla T4 when available. Verify GPU identity, memory and runtime availability per session. Colab availability, session duration and quota are variable. Provision the project checkout and verify Python, PyTorch, NumPy, CUDA, cuDNN and data-library compatibility in the remote runtime. The local environment, source tree and dependencies require explicit remote provisioning.

Phase 5 recorded a Tesla T4 with 14.56 GiB total GPU memory. The saved synthetic smoke and accumulation results were as follows. [Phase 5 GPU smoke tests](analytics/phase_5_architecture_validation.md#google-colab-environment-and-gpu-smoke-tests) · [Phase 5 GPU accumulation evidence](analytics/phase_5_architecture_validation.md#effective-batch-size-and-gpu-memory)

| Observed synthetic GPU result | A1 | A2 | B1 | B2 |
|---|---:|---:|---:|---:|
| Smoke test peak allocated, MiB | 67.95 | 67.96 | 21.46 | 21.48 |
| Accumulation micro-batches × slices | 4 × 4 | 4 × 4 | 16 × 1 | 16 × 1 |
| Accumulation peak allocated, MiB | 206.33 | 206.34 | 58.74 | 58.76 |
| Accumulation peak reserved, MiB | 252.0 | 252.0 | 74.0 | 74.0 |

Whole-MRI inputs were synthetic 512 × 512 slices. The ROI accumulation check used a sequence of synthetic shapes. Each configuration processed one effective 16-slice window with finite gradients and one update in a separate notebook loop. The smoke tests passed forward and backward checks for all four configurations. Real-data feasibility of the current full training engine, throughput and strict CUDA reproducibility remain unverified.

## 9. Required integration measurements

| Area | Record for each configuration |
|---|---|
| Environment and memory | GPU identity and total memory, peak allocated and peak reserved GPU memory where available, CPU memory consumption, relevant software versions and precision and determinism settings |
| Runtime and throughput | Data-loading and preprocessing time, training and validation durations, training and validation slices per second |
| Coverage and batching | Actual slice and patient coverage, physical training micro-batch and validation batch counts, ordered effective-window counts and optimizer updates |
| Persistence | Checkpoint-writing and remote-backup durations, checkpoint and generation sizes, and recovery outcomes or applicability |
| Diagnostics | Numerical errors and reproducibility warnings. Classification accuracy, cross-entropy and Macro F1 may be recorded as diagnostics. |

Training and validation durations use the existing synchronized CUDA phase boundaries or the CPU monotonic clock. Loader timing measures iterator setup and time retrieving native batches, including lazy preprocessing and collation. It excludes dataset verification and epoch-view setup. Throughput divides verified slice counts by the corresponding phase duration. Memory is reported in bytes, with separate CUDA allocator peaks and device capacity. CPU memory is the Linux process-lifetime peak RSS, with unsupported measurements and CPU-only GPU fields represented as null.

Checkpoint timing covers the epoch-commit call through verified publication and is recorded in the next published generation. If execution stops before that publication, the timing may remain null. Artifact sizes cover the referenced logical payloads excluding the evidence itself and the payloads written for each epoch, excluding registry metadata and filesystem overhead. Remote backup timing and retained on-disk capacity validation remain Phase 6.3.6 work. Collect real measurements before proposing thresholds or optimization changes. Diagnostic accuracy and Macro F1 have no minimum acceptance threshold. [Implementation audit](analytics/phase_6_2_implementation_validation.md#known-limitations)

## 10. Dedicated integration stage

The runner and registry support `integration` alongside `roi_pilot`, `primary` and `final`. Dedicated integration authorization is independent of scientific prerequisites. The public integration gate stays closed pending trusted approval and verified runtime and development-data provisioning. The scientific gate requires separate campaign-level evidence. The shared notebook defaults to a read-only A1 integration preview. [DEC-032](DECISIONS.md#dec-032--dedicated-integration-mode) · [Training configuration](../src/training/config.py) · [Runner](../src/training/runner.py) · [Artifact registry](../src/training/artifacts.py) · [Notebook](../notbooks/phase_6_training.ipynb)

The stage uses the approved development partition, a fixed budget and cosine horizon of two, no early stopping and fresh weights. The integration fingerprint includes the stage and resolved policy. The registry uses `<artifact_root>/integration/<experiment_id>/<attempt_id>/`. The notebook supplies the following example experiment identities.

```text
Data/experiments/
    integration/
        integration_A1_fold_1_s42/
        integration_A2_fold_1_s42/
        integration_B1_m40_fold_1_s42/
        integration_B2_m40_fold_1_s42/
    pilots/
    primary/
    final/
```

Keep integration attempts and their artifacts outside the six scientific pilots, twenty primaries and all scientific comparison results. Integration weights are disposable and ineligible for scientific initialization or independent testing. Integration artifacts are ineligible for choosing the frozen ROI margin or the final scientific training duration. [DEC-026](DECISIONS.md#dec-026--experiment-execution-persistence-and-recovery) · [DEC-030](DECISIONS.md#dec-030--experiment-runner-and-execution-notebook)

Commit the complete recovery state as `last.pt` after each epoch. Epoch 1 has no selected checkpoint. At epoch 2, publish `best.pt` with the `fixed_terminal_epoch` policy regardless of the diagnostic scores. Finalization reloads the verified terminal weights, validates complete Fold 1 coverage and publishes diagnostic metrics and predictions through the existing registry. Versioned `integration_evidence.json` is integrity-bound to the committed generation and presented through preflight. It reports attempt progress, coverage, checkpoint references, resources and lifecycle events. Synthetic CPU attempts use `<artifact_root>/_synthetic/integration/` and carry an explicit fixture scope. Attempt evidence serves technical inspection. Trusted campaign review remains separate.

## 11. Storage and backup strategy

Use the Colab runtime's local filesystem for active data loading, training, temporary files, versioned checkpoint generations and integrity-verified authoritative epoch commits. Reuse the existing local persistence design, including its committed generation index and checkpoint dependencies. Prepare to verify a Drive snapshot after each committed epoch once the backup mechanism is implemented and authorized. [DEC-029](DECISIONS.md#dec-029--checkpointing-and-experiment-persistence) · [DEC-033](DECISIONS.md#dec-033--colab-and-development-only-preparation) · [Local storage limitations](analytics/phase_6_2_implementation_validation.md#known-limitations)

Google Drive is the preferred persistent backup destination, subject to separate access and transfer authorization. The future backup workflow must:

1. Identify the verified local commit and all checkpoint and artifact dependencies required to restore it.
2. Copy a coherent recovery snapshot and verify copied sizes and integrity digests.
3. Publish backup completion evidence only after verification, while preserving prior recoverable backups.
4. Demonstrate restoration in a fresh runtime.

Local commitment establishes the authoritative epoch boundary within the running environment. A verified remote copy establishes a recoverable snapshot after runtime loss. A locally committed epoch can be lost before its remote snapshot is verified, and a partial copy is ineligible for recovery. Treat Drive locking, synchronization and atomic replacement semantics as unverified. Resolve the backup mechanism, frequency, retention and capacity before the affected activity. Ephemeral runtime storage cannot serve as the sole durable experiment copy.

## 12. Development dataset provisioning and isolation

The preferred remote setup transfers only authorized development MRI contents and required metadata. Provision matching source and approved configuration files, exact accepted split manifests and integrity baseline, byte-identical development MRI files, and the provenance and inventory information required to verify them.

The local development profile continues to require the full path inventory and checks held-out entries without opening their contents. The full profile continues to verify the entire physical dataset. DEC-033 adds the explicit `remote_development` profile for Colab. It pins the exact baseline bytes, checks manifest hashes and accepted membership, rejects held-out and unexpected MRI entries, and verifies all development MRI contents against their original SHA-256 and sizes. The 619 held-out entries are metadata-only on Colab. Independent test images remain local. [Integrity implementation](../dataset_integrity.py) · [DEC-033](DECISIONS.md#dec-033--colab-and-development-only-preparation)

The Phase 6.1 protocol and Phase 6.2 audit describe the original requirement to inventory held-out paths. That requirement still applies locally. DEC-033 governs the explicit Colab profile. [Original prerequisites](phase_6_1_training_protocol.md#9-outstanding-integration-prerequisites)

The preparation check binds source archive identity, configuration fingerprints, exact Fold 1 membership and observed runtime details. It verifies the development dataset through the remote profile. Preflight remains read-only and keeps MRI contents closed. Preparation evidence supports later execution approval. It does not satisfy that approval or the scientific campaign gate. Manual provisioning and separate phase acceptance records are pending. [Colab setup](colab_setup.md)

## 13. Controlled A1 recovery experiment

1. Initialize a fresh A1 integration model.
2. Complete epoch-1 training and validation.
3. Use `pause_after_epoch=1` to commit and verify epoch 1 locally and return with the supported `interrupted` status before epoch 2 preparation.
4. Back up the complete recoverable generation to the approved remote destination.
5. Verify backup integrity and every required dependency.
6. End and recreate the authorized runtime after backup verification.
7. Provision the matching authorized environment.
8. Restore the model, optimizer, scheduler, RNG and history from the verified generation.
9. Verify provenance and device compatibility before continuing.
10. Resume the same attempt with `mode="resume"` and the pause target cleared. The restored scheduler retains `T_max=2`, and displayed epoch 2 uses zero-based augmentation index 1.
11. Complete epoch-2 training and validation.
12. Commit epoch 2 and finalize the integration attempt.
13. Verify the recovery evidence and final artifacts.

Confirm that epoch 1 is never repeated, optimizer and scheduler states are restored, RNG restoration is compatible and committed history has one row per epoch. Verify that required checkpoint dependencies remain available and incomplete generations never become authoritative. Review any GPU or software change for restoration compatibility. If resources permit, a separately approved uninterrupted two-epoch A1 reference may be proposed outside the eight-epoch main workload. Exact GPU numerical equivalence remains unverified. [Phase 6.1 recovery policy](phase_6_1_training_protocol.md#8-execution-persistence-and-recovery) · [Phase 6.2 CUDA limitations](analytics/phase_6_2_implementation_validation.md#known-limitations)

## 14. Acceptance criteria

| Criterion | Required outcome |
|---|---|
| Development dataset integrity | All 2,445 expected development files verified against the accepted baseline |
| Independent test content access | Zero |
| Training coverage | Exactly 1,945 slices per complete epoch |
| Training patient membership | Exactly the 148 expected patients |
| Validation coverage | Exactly 500 slices per complete epoch |
| Validation patient membership | Exactly the 38 expected patients |
| Patient isolation | Zero training–validation patient overlap |
| Architecture compatibility | A1, A2, B1 and B2 successfully verified |
| ROI stress checks | Approved 20% and 30% checks completed for B1 and B2 |
| Deterministic epoch preparation | Verify shared training order and paired augmentation draws for corresponding epochs, and fixed manifest order in validation |
| Effective accumulation | Correct ordered windows of up to 16 slices, including the nine-slice tail in complete main-run epochs |
| Physical batch limits | At most four slices per training micro-batch and per validation batch |
| Optimizer updates | Exactly 122 per complete main-run epoch |
| Numerical stability | Zero nonfinite values |
| Precision | FP32 preserved |
| GPU feasibility | Zero out-of-memory failures under approved settings |
| Scheduler progression | One advancement per committed epoch |
| Epoch persistence | Required generations and artifacts verified |
| Remote backup | Integrity-verified recoverable backup |
| Runtime recovery | Successful restoration and continuation |
| History consistency | Zero repeated committed epochs |
| Scientific isolation | Zero reuse of integration weights in scientific runs |
| Authorization evidence | Trusted integration completion record available for review |

## 15. Scientific resource estimation

| Approved scientific development workload | Runs | Epochs per run | Total epochs |
|---|---:|---:|---:|
| B1/B2 ROI margin pilots | 6 | 15 fixed | 90 |
| A1–B2 primaries across five folds | 20 | Up to 30 | Up to 600 |
| Total development campaign | 26 | — | Up to 690 |

The maximum of 690 scientific epochs excludes integration and final full-development training. The final campaign trains four fresh full-development models for a common duration confirmed later from the ceiling of the median selected epoch across all 20 verified primary runs. [Approved pilot and primary budgets](phase_6_1_training_protocol.md#4-development-experiments) · [Final duration policy](phase_6_1_training_protocol.md#5-final-full-development-training)

Use observed integration times to estimate pilot and primary execution time, and observed artifact sizes and timings to estimate capacity, checkpoint-writing overhead and recovery overhead. Use configuration- and margin-specific estimates where the measurements support them. Label extrapolations as estimates and account for different fold sizes, short ROI checks, any terminal inference and potential retries. Neither current execution time nor guaranteed Colab availability or quota can be inferred from the prior synthetic runs.

## 16. Trusted integration evidence and stage gates

Keep the production scientific runner blocked pending trusted authorization evidence. Phase 6.3 must produce a completion record based on verified results. It should bind the protocol version, implementation and approved configuration fingerprints, dataset and manifest provenance, and runtime environment to completed experiment and attempt identities. Include verified coverage, resource measurements, ROI stress-check outcomes, persistence and recovery results, acceptance outcomes, remaining limitations and an explicit approval reference. The trusted producer and verifier remain future implementation work. Protocol closure alone carries no execution authorization.

| Subsequent stage | Required gate |
|---|---|
| ROI pilots | Successful and verified integration, trusted completion evidence, and separate user authorization |
| Primary experiments | All six verified pilots, an approved common frozen ROI margin, and separate user authorization |
| Final full-development training | All twenty verified primary experiments, an approved common final duration, and separate user authorization |
| Independent test evaluation | All final models frozen, with evaluation separately authorized. Independent test contents remain closed under this protocol. |

[DEC-022](DECISIONS.md#dec-022--development-experiments-and-checkpoint-selection) · [DEC-023](DECISIONS.md#dec-023--final-full-development-training) · [DEC-030](DECISIONS.md#dec-030--experiment-runner-and-execution-notebook)

## 17. Outstanding decisions and prerequisites

| Resolve before | Open items |
|---|---|
| 6.3.2 verification and closure | Manually confirm the corrected scientific-stage exception assertion and obtain explicit closure. |
| 6.3.3 runtime provisioning | Manually provision and verify the reviewed source, installed dependency compatibility, GPU capacity and active runtime storage. |
| 6.3.4 development data provisioning | Create and inspect the authorized development archive, verify the remote dataset and held-out absence, and record exact coverage and provenance. |
| 6.3.5 GPU execution | Trusted integration-only execution approval and verified provisioning prerequisites. Define an isolated partial-epoch workflow, sample selection, duration and number of effective windows for the short ROI checks. Verify actual preprocessing behavior, GPU memory and throughput, precision and numerical feasibility. |
| 6.3.6 persistence and recovery | Drive access and transfer authorization, backup implementation and frequency, storage capacity and retention, restoration authorization, CUDA reproducibility and compatible state restoration, and affordability and approval of an optional uninterrupted A1 reference. |
| 6.3.7 readiness gate | Trusted completion evidence producer and verifier, review of acceptance outcomes and limitations, and explicit approval of verified results. |

The open items belong to later subphases and must be resolved before the activities they affect.

## 18. Phase 6.3.1 closure

The user approved this protocol and closed Phase 6.3.1. Phase 6.3.2 is conditionally accepted, with confirmation of the message fix pending. DEC-033 authorizes combined Colab and dataset preparation with separate acceptance for Phases 6.3.3 and 6.3.4. Real-data integration and scientific training await separate authorization, and independent test contents remain closed. [Current project state](PROJECT_STATE.md#current-phase)
