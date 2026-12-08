# Phase 6.1 — Common Training Protocol

| Item | Status |
|---|---|
| Formal scientific approval | Approved and closed by the user on 2026-12-08 following the Phase 6.1 ChatGPT discussion |
| Training-engine implementation | Pending |
| Real-data integration and verification | Pending |
| Experimental training | Not started |

The approval date and protocol below come from the user's Phase 6.2.1 brief. The Phase 4 and 5 reports record the evidence available when they were written. Their provisional settings and lists of open decisions are historical. [Decision log](DECISIONS.md) · [Project state](PROJECT_STATE.md) · [Phase 6 roadmap](provisional_roadmap.md#6-implementation-and-training--current-stage)

## 1. Experimental foundation

Use the accepted Cheng brain tumor MRI cohort of 233 patients and 3,064 slices. Development contains 186 patients and 2,445 slices in five immutable patient-level folds. Independent test contains 47 patients and 619 slices. Keep independent test MRI contents closed throughout development and reserve them for authorized final evaluation after every model is frozen. Reuse the exact accepted `Data/patient_splits.csv`, `Data/slice_splits.csv`, `Data/split_config.json` and `Data/dataset_integrity.json`. Preserve all original MRI files and annotations. Verification failure stops the workflow. [Split report](analytics/phase_4_3/report.md) · [DEC-013](DECISIONS.md#dec-013--patient-level-splitting-and-accepted-manifests) · [DEC-014](DECISIONS.md#dec-014--dataset-integrity-and-reproducible-execution) · [DEC-020](DECISIONS.md#dec-020--resolution-and-independent-test-isolation)

| Configuration | Input | Pooling | Validated trainable parameters |
|---|---|---|---:|
| A1 | Whole MRI | Adaptive Average Pooling (AAP) | 294,099 |
| A2 | Whole MRI | Spatial Pyramid Pooling (SPP) | 295,635 |
| B1 | Expert-guided tumor ROI | Adaptive Average Pooling (AAP) | 294,099 |
| B2 | Expert-guided tumor ROI | Spatial Pyramid Pooling (SPP) | 295,635 |

Use the approved custom four-block PyTorch CNN with GroupNorm, native spatial inputs, natural linear heads and the common final-block target immediately before pooling for future Grad-CAM. Instantiate independent weights and train from scratch for each run. Preserve the natural head sizes. The 20%, 30% and 40% per-side ROI candidates passed the evaluated Phase 5 feasibility checks. Final margin selection awaits the six pilots. [DEC-007](DECISIONS.md#dec-007--cnn-architecture) · [DEC-009](DECISIONS.md#dec-009--variable-spatial-input-dimensions) · [DEC-010](DECISIONS.md#dec-010--whole-mri-and-tumor-roi-pooling-comparison) · [DEC-011](DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection) · [Phase 5 evidence](analytics/phase_5_architecture_validation.md)

## 2. Optimization and accumulation

| AdamW setting | Approved value |
|---|---|
| Initial learning rate | 0.0003 |
| Betas | (0.9, 0.999) |
| Epsilon | 1e-8 |
| AMSGrad | Disabled |
| Weight decay | 0.01 for convolutional and linear weights. Zero for GroupNorm parameters and all biases. |

Use AdamW for all scientific runs, with fresh optimizer state for each independent run and explicit parameter groups. Additional dropout and initial gradient clipping are disabled. Use unweighted slice-level cross-entropy on raw logits, with class weighting, label smoothing, focal loss and auxiliary localization loss disabled. Use softmax probabilities for evaluation. [DEC-021](DECISIONS.md#dec-021--optimization-and-effective-batch-policy)

Use PyTorch `CosineAnnealingLR` with initial learning rate 0.0003 and minimum learning rate 0.00001. Hold the rate fixed within each epoch. Step exactly once after optimizer updates for each successfully completed epoch. Set `T_max` to that stage's approved maximum or fixed epoch budget and preserve it if early stopping occurs. Warm-up, warm restarts and validation-dependent scheduling are disabled. Record the rate used in the completed epoch and the rate prepared for the next. Restore scheduler state on resume.

The initial effective batch size is 16 slices, subject to real development-data feasibility. Form effective windows from the common ordered slice sequence before native-shape collation. Physical micro-batches may differ across configurations. Reuse native-shape collation and slice-weighted accumulation. Clear gradients once per window, backpropagate the summed slice losses divided by the actual window slice count and make one optimizer update per successful window. Retain the short final window with its own denominator. Preserve native dimensions and every expected sample without artificial batch padding, resizing, dropping, duplicating or excluding slices. [Native-shape batching](../src/data/batching.py) · [Synthetic GPU evidence](analytics/phase_5_architecture_validation.md#effective-batch-size-and-gpu-memory)

Phase 6.2.2 records the approved initial physical limits, data-loader defaults and configuration validation policy. [DEC-027](DECISIONS.md#dec-027--training-configuration-and-reproducibility-foundation)

## 3. Preprocessing and augmentation

Use the evaluated DEC-015 policy and the frozen preprocessing configuration. Normalize each complete slice on its original nonzero foreground using a Z-score, preserve zero background and output float32. Normalize before ROI cropping. Keep the whole image and ROI at native dimensions. Whole-MRI preprocessing is independent of expert masks. For ROI training, transform the full-frame image and mask geometry together before cropping. Keep the native frame and zero background outside transformed foreground. Apply online augmentation only in training. Use deterministic preprocessing for validation and leave caching disabled pending profiling. [DEC-015](DECISIONS.md#dec-015--preprocessing-and-training-augmentation) · [Validation report](analytics/phase_4_4_preprocessing_validation_report.md) · [Frozen preprocessing configuration](../configs/preprocessing.json)

| Transform | Probability | Range |
|---|---:|---|
| Rotation | 30% | −10° to +10° |
| Contrast | 30% | Factor 0.9–1.1 |
| Gaussian noise | 30% | Mean zero, SD 0.01–0.05 |
| Horizontal flip | Disabled | No approved anatomical eligibility evidence |

The frozen JSON retains its provisional methodology-status fields and its evidence-gated 0.50 flip probability. For the approved protocol, supply no horizontal-flip eligibility evidence. DEC-015 records the later approval within the evaluated development scope.

## 4. Development experiments

### ROI margin pilots

Run six pilots, B1 and B2 at each of 20%, 30% and 40% per side. Use the predetermined `fold_1` for validation and `fold_2` through `fold_5` for training. Each run uses 15 fixed epochs, `T_max = 15`, seed 42, matched initialization, corresponding sample order and augmentation draws, and the common optimizer, loss and regularization. Early stopping is disabled.

Use each pilot's final epoch-15 checkpoint to measure patient-level validation Macro F1. A best validation checkpoint may also be retained for diagnostics. The margin score uses only epoch-15 results.

```text
S(m) = [patient Macro F1 of B1(m) + patient Macro F1 of B2(m)] / 2
```

Complete and verify all six pilots before selecting the highest-scoring margin. An exact tie selects the smaller feasible margin. Freeze that one margin for B1 and B2 before starting the primary experiments. The pilot budget is 90 training epochs. [DEC-011](DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection) · [DEC-022](DECISIONS.md#dec-022--development-experiments-and-checkpoint-selection)

### Primary experiments

Run 20 experiments, A1 through B2 on each of the five accepted development folds. Train on four folds and validate on the remaining fold every epoch. The maximum is 30 completed epochs with `T_max = 30`. Track patience from the first epoch using validation patient-level Macro F1. A strict improvement resets patience. With minimum delta 0.0, an exact tie counts as an epoch without improvement. The patience threshold is 10 consecutive epochs without strict improvement. Early termination is permitted once epoch 20 has completed.

Select the best checkpoint by the following hierarchy, comparing full-precision values.

1. Highest validation patient-level Macro F1.
2. Lowest validation slice-level mean cross-entropy when Macro F1 is exactly equal.
3. Earliest epoch when both metrics are exactly equal.

A lower validation loss can replace a checkpoint at equal Macro F1 while patience continues. After training, reload the selected checkpoint and run one final deterministic validation inference pass. Export verified predictions and metrics for those retained weights. The primary budget is at most 600 training epochs. The total development workload is 26 scientific runs and at most 690 epochs, excluding integration and final full-development training. The budgets require development-only feasibility verification. Any necessary revision requires explicit user approval before the affected scientific experiments. [DEC-016](DECISIONS.md#dec-016--classification-evaluation-and-partition-protocol) · [DEC-022](DECISIONS.md#dec-022--development-experiments-and-checkpoint-selection)

## 5. Final full-development training

After completing and verifying all 20 primary runs, collect their selected checkpoint epochs and calculate the single fixed duration below. Confirm the result before final training.

```text
E_final = ceil(median(e_1, e_2, ..., e_20))
```

Start four fresh models, A1, A2, B1 and B2, with matched initialization and independent training from scratch. Use all 186 development patients and 2,445 development slices, and use the frozen common ROI margin for both ROI models. Train all four for exactly `E_final` epochs with `T_max = E_final`, no validation-based early stopping and final-epoch checkpoint selection. Freeze all four models before authorized independent test evaluation. Independent test data have no role in choosing duration, hyperparameters, margin, checkpoints or stopping decisions.

Using all development slices changes the number of optimizer updates per epoch. The new cosine horizon changes the learning-rate trajectory. The median rule is a practical development-derived policy with unverified optimality. Final training and independent test evaluation require separate authorization. [DEC-023](DECISIONS.md#dec-023--final-full-development-training) · [Phase 4.5 partition protocol](analytics/phase_4_5_evaluation_methodology.md#3-development-cross-validation-and-independent-testing)

## 6. Reproducibility

Use the common experimental seed 42 and control the relevant Python, NumPy, PyTorch CPU, CUDA and data-loader random generators. Retain PyTorch default initialization. Verify tensor equality for the corresponding initial backbones within a fold, A1/B1 heads, A2/B2 heads and matching ROI pilot initializations. Keep the naturally different AAP and SPP head dimensions. Verify matching explicitly during implementation testing. Each run has independent trained weights and optimizer state.

Derive deterministic epoch-wise training order from the common seed, fold or common final-training identifier, and epoch. Use the same index sequence for corresponding configurations and margins. Shuffle before collation, preserve the incoming order during collation and use fixed manifest order for validation. This is the approved DEC-009 training-order clarification. The authoritative manifest files remain immutable.

Reuse the existing SHA-256 seed derivation and NumPy PCG64 for augmentation. The seed uses the common seed, validation-fold identifier or `final`, augmentation epoch and stable sample ID. Keep configuration, ROI margin and experiment or attempt identity out of this derivation so corresponding experiments pair augmentation draws. [DEC-009](DECISIONS.md#dec-009--variable-spatial-input-dimensions) · [DEC-024](DECISIONS.md#dec-024--matched-reproducibility-and-precision) · [Augmentation implementation](../src/data/augmentation.py)

Use FP32 initially. Mixed precision requires profiling and explicit approval. Use best-effort GPU determinism. Enable deterministic algorithms where supported, record warnings for unsupported operations, disable cuDNN benchmarking, enable deterministic cuDNN convolutions and configure relevant CUDA reproducibility settings where required. Keep the approved architecture. Verify strict deterministic compatibility during integration, especially CUDA adaptive average pooling backward for AAP and SPP. Bitwise equality across devices, runtimes and versions is unverified. The scientific workload uses one seed.

## 7. Common epoch and evaluation contracts

Use one reusable engine across the four configurations. Reuse the existing preprocessing, native-shape batching, slice-weighted backward pass, model factory and evaluation infrastructure. For each pilot and primary epoch, in order:

1. Prepare deterministic training order and synchronized augmentation.
2. Process every expected training slice in the effective windows.
3. Accumulate slice-weighted gradients and apply the approved AdamW updates.
4. Collect training metrics from the forward passes already used for optimization.
5. Run deterministic validation inference without gradients. Verify prediction coverage and compute the approved metrics.
6. Apply the checkpoint-selection policy and update patience where applicable.
7. Step the scheduler once and record both learning rates.
8. Safely persist history, checkpoints and run status, then evaluate termination.

Full-development training uses the same training mechanics with its fixed budget and final-epoch policy. For training metrics, use the observations made under changing model weights and augmented inputs as diagnostics. Skip any extra full training-set inference pass during the epoch. Record training and validation loss, slice accuracy and slice Macro F1, and always record validation patient accuracy and patient Macro F1. Patient-level training metrics are optional. Record epoch duration, sample counts and available GPU memory measurements. Generate per-class metrics and confusion matrices for the selected checkpoints. Fail explicitly on nonfinite outputs, losses or gradients, invalid inputs, integrity or coverage failures, and persistence failures. Block optimizer updates for nonfinite gradients and retain the configured precision, batch size, model and sample eligibility when reporting failures.

The loader maps MATLAB labels 1, 2 and 3 to meningioma, glioma and pituitary tumor respectively. The preprocessing pipeline converts them to model indices 0, 1 and 2 respectively. Use this order for logits, probabilities and metrics. Preserve full-precision probabilities, exact string patient IDs, stable slice IDs and partition metadata. Validate each probability vector, unique manifest coverage, class and patient assignment, model and held-out fold. Aggregate every expected slice's probabilities by their arithmetic mean for each patient. Exact argmax ties select the first class in the authoritative order. Reuse the fixed-order classification metrics, per-class metrics and confusion matrices, fold summaries, pooled out-of-fold metrics and paired comparisons under DEC-016 and DEC-017. Record actual training membership separately because prediction metadata alone cannot establish which patients were used to train the model. [Loader](../src/data/loader.py) · [Prediction contracts](analytics/phase_4_5_evaluation_methodology.md#7-software-and-prediction-contracts) · [DEC-025](DECISIONS.md#dec-025--shared-engine-and-evaluation-artifacts)

| Primary out-of-fold coverage | Expected slice predictions | Expected patient predictions |
|---|---:|---:|
| One configuration over all five folds | 2,445 | 186 |
| A1 through B2 combined | 9,780 | 744 |

These are required artifact counts. In each configuration every development slice must occur exactly once, from the model that held out its assigned fold, with no missing or duplicate records. Grad-CAM and occlusion implementation and experiments are deferred. [DEC-016](DECISIONS.md#dec-016--classification-evaluation-and-partition-protocol) · [DEC-017](DECISIONS.md#dec-017--paired-comparisons-and-patient-bootstrap) · [DEC-018](DECISIONS.md#dec-018--grad-cam-and-spatial-attribution-metrics) · [DEC-019](DECISIONS.md#dec-019--controlled-occlusion-of-frozen-whole-mri-models)

## 8. Execution, persistence and recovery

The user manually launches one run at a time in Google Colab through the VS Code extension. Check accelerator availability and memory for each session. Phase 5 verified a Tesla T4 in its recorded synthetic session. Use reusable Python modules with a lightweight execution notebook and a filesystem-based registry that requires no external tracking service. Track unique experiment and attempt identities. Examples of logical experiment IDs are `pilot_B1_m20_fold_1_s42` and `primary_A1_fold_3_s42`. Give new attempts distinct identities and protect existing run histories.

1. Perform development-only real-data integration checks. Keep integration runs separate and start every scientific run with fresh weights.
2. Run the B1/B2 pilots in pairs at 20%, 30% and 40%, in that order.
3. Select and freeze the common margin.
4. Run the primary experiments fold by fold, completing A1, A2, B1 and B2 for each fold.

Use Colab local storage for active computation, Google Drive for persistent artifacts subject to separate access and transfer authorization, and laptop backups after completed runs. Use structured JSON, CSV and PyTorch checkpoints with the existing evaluation contracts. Keep two logical rolling checkpoints.

| Checkpoint | Required contents |
|---|---|
| `best.pt` | Selected model weights, selected epoch, validation metrics, experiment identity and configuration fingerprint |
| `last.pt` | Model weights, optimizer and scheduler states, last committed epoch, best-score and selected-epoch tracking, early-stopping state, relevant RNG states, configuration and provenance fingerprints, and committed history position |

Persist a recovery checkpoint after every successful epoch. Update the primary best checkpoint when the approved hierarchy identifies a better model and keep the pilot's epoch-15 selection distinct from any diagnostic best checkpoint. Use safe replacement and retain the previous valid generation until the new recovery checkpoint, selected best checkpoint, history and run status are consistently committed. Verify persistence behavior on the selected backend during integration. Remote transaction guarantees are unverified.

Resume only from the last verified epoch boundary. Discard the uncommitted part of an interrupted epoch and rerun it from the committed state. Reject incompatible configuration, model architecture, dataset, manifest or checkpoint state. Record and review software or hardware changes before continuing. Prevent duplicate history rows and accidental overwrites of completed runs. Allow interrupted finalization to resume without retraining. Mark a run complete only after successful termination, durable checkpoint persistence, selected-checkpoint evaluation, verified prediction coverage and all required result artifacts. [DEC-026](DECISIONS.md#dec-026--experiment-execution-persistence-and-recovery)

Record experiment configuration and seed, the dataset baseline fingerprint, accepted split candidate fingerprint, exact manifest hashes, preprocessing and evaluation configuration hashes, Git revision and relevant dirty-working-tree information, Python, NumPy, PyTorch, CUDA and cuDNN versions, GPU model, precision and determinism settings, actual training and validation memberships, runtime warnings and recovery events. The accepted split metadata fingerprint covers inventory metadata. The dataset content fingerprint is based on SHA-256 records for each original MATLAB file's full contents. [DEC-014](DECISIONS.md#dec-014--dataset-integrity-and-reproducible-execution) · [Phase 4.5 reproducibility requirements](analytics/phase_4_5_evaluation_methodology.md#8-reproducibility-status-and-deferred-work)

## 9. Outstanding integration prerequisites

| Item | Status or required evidence |
|---|---|
| Remote dataset provisioning | Unresolved. Preserve the full inventory expected by the development verifier, the byte-identical development MRI files, and the exact manifests and baseline with authorized access. |
| Google Drive access and free storage | Authorization and available capacity unverified. Access and transfers require separate approval. |
| Secure dataset and manifest backup | Completion unverified. |
| Persistence and interruption recovery | Safe replacement, epoch-boundary resume and interrupted finalization remain unverified on the selected backend. |
| Effective batch size 16 on real data | Pending development-only verification. Phase 5 supports only the recorded synthetic feasibility scope. |
| GPU memory use and throughput | Real-data measurements pending. |
| Numerical stability, convergence and determinism | Real-data training behavior and strict CUDA compatibility pending. |
| Final common ROI margin | Pending the six completed and verified pilots. |

Use `PreprocessingPipeline(project_root, verification_scope="development")` for all development training and validation. It invokes `verify_baseline(project_root, scope="development")`, verifies the manifests and hashes development MRI contents. The verifier requires accepted held-out MRI paths to be visible as a filesystem inventory and keeps those file contents closed. Its open and load restrictions apply within the supported application workflow. Operating-system permissions are separate. Preserve the verification and inventory contract. A development-only copy missing the held-out paths will fail, and placeholder files, manifest regeneration or bypasses are outside the approved workflow. Provisioning and backend verification are separate integration work. [Integrity implementation](../dataset_integrity.py) · [Development verification evidence](analytics/phase_5_architecture_validation.md#partition-aware-integrity-verification)

## 10. Scientific limitations

- The independent patient population is limited to 47 patients. It is a held-out sample from the same dataset. External clinical validation remains open. [Split report](analytics/phase_4_3/report.md)
- Single-seed training leaves variability across seeds unmeasured. GPU determinism is best effort and numerical reproducibility depends on the recorded environment.
- ROI margin selection uses one fold, and primary checkpoints are selected using validation results. Development estimates can be optimistic and depend on these selections. The final fixed-duration rule derives from the selected development checkpoints. [Development evaluation methodology](analytics/phase_4_5_evaluation_methodology.md#3-development-cross-validation-and-independent-testing)
- Natural AAP/SPP head capacity differs. Expert-guided ROI results assume tumor localization is available at inference and include surrounding context within each crop. [Phase 5 architecture](analytics/phase_5_architecture_validation.md#architecture) · [Preprocessing limitations](analytics/phase_4_4_preprocessing_validation_report.md#14-limitations-and-threats-to-validity)
- Native matrix size is a potential confounder and shortcut signal. All 15 native 256 × 256 slices belong to one held-out patient, while every development slice is 512 × 512. This cohort cannot isolate a size effect from patient effects in that subgroup. [DEC-020](DECISIONS.md#dec-020--resolution-and-independent-test-isolation)
- Real-data feasibility and convergence remain unverified. Classification performance, shortcut learning, tumor reliance and explanation quality remain experimental questions. [Phase 5 limitations](analytics/phase_5_architecture_validation.md#limitations-and-threats-to-validity)
