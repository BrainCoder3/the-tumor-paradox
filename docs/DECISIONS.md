# Scientific and Technical Decision Log

## DEC-001 — Comparative research approach

Status: Accepted

Compare whole-image classification with tumor-region classification.

## DEC-002 — Patient-level separation

Status: Accepted research principle

Prevent patient overlap between training, validation and testing sets.

## DEC-003 — Cheng Brain Tumor Dataset

Status: Accepted

The 2026-12-02 decision was provisional while the accepted Phase 4.3 partitions already used the complete validated cohort. On 2026-12-08 the user approved all 233 patients and 3,064 MRI slices, including the independent test patient whose entire contribution consists of 15 slices at 256 × 256. Preserve all accepted patient and slice assignments, including the five development folds and the independent test partition. [Accepted splitting decision](#dec-013--patient-level-splitting-and-accepted-manifests) · [Resolution and held-out policy](#dec-020--resolution-and-independent-test-isolation)

Contour–mask agreement supports internal annotation consistency. Independent clinical accuracy would require an independent reference. [Phase 4.1 validation report](analytics/phase_4_1/report.md)

Updated: 2026-12-08

## DEC-004 — Explainability

Status: Accepted

Retain Grad-CAM as a primary explainability method and compare the resulting maps with expert tumor annotations. Grad-CAM can characterize spatial alignment with the annotated tumor. Establishing causal reliance on tumor information requires other evidence. [Phase 2 scientific background](phase_2_scientific_background_README.md#25--explainable-ai-and-grad-cam)

Updated: 2026-12-02

## DEC-005 — Complementary experiments

Status: Deferred

Defer tumor-only classification, tumor-hidden classification and controlled tumor occlusion until the four primary experiments are complete and available resources have been assessed. The primary comparisons can investigate shortcut-learning hypotheses only partially in the absence of controlled occlusion. [Approved primary configurations](#dec-010--whole-mri-and-tumor-roi-pooling-comparison) · [Phase 3 exploration report, §8](analytics/phase_3/phase-3-scientific-dataset-exploration-report.md#8-implications-for-the-research-hypotheses)

Updated: 2026-12-02

**2026-12-07 update.** DEC-019 approves a Phase 7 protocol for controlled occlusion on the two trained whole-MRI models. Execution remains deferred. The separately trained complementary classifiers remain deferred. [Approved occlusion protocol](#dec-019--controlled-occlusion-of-frozen-whole-mri-models)

## DEC-006 — Deep learning framework

Status: Accepted on 2026-12-08. CPU and CUDA compatibility validated within the recorded scope.

Use PyTorch for model development, CPU architecture validation and future authorized Colab GPU training. Keep the existing preprocessing and evaluation infrastructure framework-independent. PyTorch is the only essential new deep-learning dependency. [Phase 5 architecture and validation](analytics/phase_5_architecture_validation.md)

**2026-12-08 validation update.** The user reported successful local regression on PyTorch 2.15.0+cpu. The executed Colab notebook records successful synthetic CUDA validation on PyTorch 2.11.0+cu130 and a Tesla T4. Retain both environment records because the Python and PyTorch versions differ. [Local regression](analytics/phase_5_architecture_validation.md#manual-runtime-checks) · [Colab validation](analytics/phase_5_architecture_validation.md#google-colab-environment-and-gpu-smoke-tests)

## DEC-007 — CNN architecture

Status: Accepted on 2026-12-08. Implemented and validated within the evaluated scope.

Use one custom 2D CNN backbone design, with separately instantiated weights and training from scratch for A1, A2, B1 and B2. Four two-convolution blocks progress from 1 input channel through 16, 32, 64 and 128 channels. The first convolutions of blocks 1–3 use stride 2. All other convolutions use stride 1. Each convolution uses a 3 × 3 kernel, internal padding 1, dilation 1 and no bias, followed by eight-group affine GroupNorm and ReLU. Use default PyTorch initialization. The model exposes the final block output for Grad-CAM and returns three raw logits from the natural linear head in DEC-010. [Architecture specification and counts](analytics/phase_5_architecture_validation.md#architecture)

**2026-12-08 validation update.** The four synthetic CUDA smoke tests passed and the targeted CUDA test verified gradient propagation to the final block immediately before pooling. Model-dependent attribution remains deferred under DEC-018. [CUDA and Grad-CAM target validation](analytics/phase_5_architecture_validation.md#cuda-and-grad-cam-target-validation)

## DEC-008 — Location for scientific analysis reports

Status: Accepted

Use [`docs/analytics/`](analytics/) as the central location for phase-specific scientific analysis reports and their associated figures. Link to reports from the project state and decision log so the evidence, figures, interpretations and limitations stay together.

Date: 2026-12-02

The Phase 3 report and its figures are already grouped in a phase-specific directory. [Phase 3 Scientific Dataset Exploration Report](analytics/phase_3/phase-3-scientific-dataset-exploration-report.md)

## DEC-009 — Variable spatial input dimensions

Status: Accepted. Native-shape compatibility and synthetic accumulation feasibility validated within the evaluated scope.

The original direction was to investigate CNNs accepting variable spatial dimensions through Adaptive Average Pooling (AAP) and Spatial Pyramid Pooling (SPP). The Phase 4 closure confirms native whole MRI and tumor ROI dimensions as a requirement for the four configurations.

The dataset includes more than one native image size, and tumor crops can differ in extent. Variable-input CNNs can accommodate different input sizes, while resolution invariance and resistance to shortcut learning require empirical evaluation. [Phase 4.1 validation report](analytics/phase_4_1/report.md#what-the-smaller-slices-tell-us)

Date: 2026-12-02

**2026-12-07 update.** The approved preprocessing policy preserves native spatial dimensions with no resizing or padding. Architecture support for the observed shapes and for additional shape variability from online augmentation remains open. Some development ROI dimensions fall below 32 pixels, with pituitary crops disproportionately small and substantial variation in shape and aspect ratio. Assess minimum supported dimensions, downsampling, SPP levels, variable-size batching, and Grad-CAM resolution. Do not silently exclude undersized samples. [Phase 4.4 analytical report, §7](analytics/phase_4_4_preprocessing_validation_report.md#7-roi-geometry-analysis) · [Preprocessing decision](#dec-015--preprocessing-and-training-augmentation)

**2026-12-08 update.** Carry these feasibility requirements into Phase 5 across the three approved ROI candidates. Assess feasibility using development data and synthetic shape checks. Keep independent test images isolated from architecture and methodology selection. [ROI margin decision](#dec-011--tumor-roi-extraction-and-margin-selection) · [Resolution and held-out policy](#dec-020--resolution-and-independent-test-isolation)

The approved design downsamples by a factor of 8 with ceiling division. AAP uses a 1 × 1 adaptive average descriptor. SPP concatenates adaptive average descriptors in the order 1 × 1, then 2 × 2. Keep undersized samples visible in feasibility reports. Native-shape collation keeps manifest order and stacks compatible adjacent samples. Accumulate unweighted slice cross-entropy over an initial effective batch of 16 slices, dividing by actual slice count for incomplete windows. [Phase 5 validation design](analytics/phase_5_architecture_validation.md)

**2026-12-08 validation update.** The synthetic suite includes the mathematical 1 × 1 input minimum. Keep nine pixels per axis as the practical minimum. All assessed development ROI crops exceeded it. The synthetic T4 experiment supported an effective batch of 16 for A1–B2. Retain 16 as the initial Phase 6 choice, subject to real training feasibility. [Development ROI feasibility](analytics/phase_5_architecture_validation.md#development-only-roi-feasibility) · [GPU accumulation](analytics/phase_5_architecture_validation.md#effective-batch-size-and-gpu-memory)

**2026-12-08 Phase 6.1 training-order clarification.** Keep validation in fixed manifest order. For training, deterministically shuffle the accepted subset before collation using the common seed, fold or common final-training identifier, and epoch. Form effective windows from that sequence, then preserve the incoming order within native-shape collation. Corresponding configurations and margins share the index sequence. The manifest files and assignments remain immutable. [DEC-024](#dec-024--matched-reproducibility-and-precision) · [Approved protocol](phase_6_1_training_protocol.md#6-reproducibility)

## DEC-010 — Whole-MRI and tumor-ROI pooling comparison

Status: Accepted

The four configurations below are the primary experiments. They compare two pooling methods within each input representation and whole MRI with tumor ROI under each pooling method.

| Model | Input | Pooling |
|---|---|---|
| A1 | Whole MRI | Adaptive Average Pooling (AAP) |
| A2 | Whole MRI | Spatial Pyramid Pooling (SPP) |
| B1 | Tumor ROI | Adaptive Average Pooling (AAP) |
| B2 | Tumor ROI | Spatial Pyramid Pooling (SPP) |

Use the same CNN backbone architecture for all four models and train each independently under comparable conditions with identical patient-level splits. Use the natural classification head for each pooling method without artificially equalizing parameter counts. Report parameter counts and computational costs, and account for differences in classifier capacity when interpreting AAP versus SPP results. [DEC-001](#dec-001--comparative-research-approach) · [DEC-002](#dec-002--patient-level-separation) · [Phase 3 exploration report, §10](analytics/phase_3/phase-3-scientific-dataset-exploration-report.md#10-recommendations-for-phase-4)

Updated: 2026-12-02

**2026-12-08 validation update.** The saved CUDA smoke test verified 294,099 trainable parameters for A1/B1 and 295,635 for A2/B2. The approved natural heads were retained. The pooling comparison and any performance interpretation await the experimental runs. [Model construction and counts](analytics/phase_5_architecture_validation.md#model-construction-and-parameter-counts)

## DEC-011 — Tumor ROI extraction and margin selection

Status: Accepted for native ROI extraction, the candidate set and the Phase 6 selection protocol. All three candidates passed Phase 5 feasibility within the evaluated development scope. Final margin pending.

Use the expert tumor mask to define a native rectangular bounding box. Expand it with a relative margin proportional to its width and height, clip the bounds to the image frame, and retain native pixels. The expert-annotated ROI experiment assumes tumor localization is available at inference time. [Native-dimension decision](#dec-009--variable-spatial-input-dimensions) · [Phase 4.1 validation report](analytics/phase_4_1/report.md#interpretation-and-evidence)

The original 2026-12-02 decision accepted the crop design, left the candidate percentages open, and proposed a common margin. On 2026-12-07, **20%, 30%, and 40% per side** were approved as candidates. Carry all three into architecture feasibility assessment. Exclude the independent test cohort from margin selection. **B1 and B2 must use the same selected margin** to hold context extent constant in the pooling comparison. All tested native crops retained the full annotated tumor, with differences in crop dimensions, context area and margin clipping. [Phase 4.4 analytical report, §7](analytics/phase_4_4_preprocessing_validation_report.md#7-roi-geometry-analysis)

**2026-12-08 update.** Retain all architecturally feasible margins for Phase 6 pilots. Use one predetermined accepted development validation fold, provisionally Fold 1. The authoritative manifests identify it as `fold_1`. Train limited-budget B1 and B2 pilots for each feasible margin on the other four development folds, with identical budgets, seeds and partitions and comparable training conditions. Choose the common margin that maximizes the mean of B1 and B2 patient-level Macro F1. For an exact tie, choose the smaller feasible margin. Freeze this margin for both ROI configurations before the primary experiments. Exact budgets, optimizer and checkpoint selection remain Phase 6 decisions. One fold can favor a margin specific to its patients or pilot conditions. Subsequent development estimates that reuse selection data are dependent on that selection. [Development feasibility protocol](analytics/phase_5_architecture_validation.md#development-only-roi-feasibility)

Date: 2026-12-02. Updated: 2026-12-08.

**2026-12-08 closure-preparation update.** Carry all three margins into Phase 6. The user specifies `fold_1` as the predetermined pilot validation fold in the closure brief, clarifying the provisional wording above. Retain the approved patient-level scoring rule, exact-tie rule and shared B1/B2 margin. Pilot execution and final selection remain pending. [Saved feasibility results and pilot protocol](analytics/phase_5_architecture_validation.md#remaining-phase-6-decisions)

**2026-12-08 Phase 6.1 approval.** Run the six B1/B2 pilots for 15 fixed epochs on the predetermined split. Score each margin using the two epoch-15 checkpoints and complete and verify all pilots before freezing one margin for both primary ROI configurations and both final ROI models. [Common optimization](#dec-021--optimization-and-effective-batch-policy) · [Pilot and primary selection](#dec-022--development-experiments-and-checkpoint-selection) · [Final training](#dec-023--final-full-development-training)

## DEC-012 — H6 on spatial feature representation

Status: Proposed secondary hypothesis

H6 proposes that SPP may retain spatial information that AAP averages across the feature map, which could affect classification. The pooling comparison provides a way to investigate this hypothesis within each input representation, with classifier-capacity differences considered when interpreting the results. H6 would supplement the original H1–H5 research hypotheses. [Approved model comparison](#dec-010--whole-mri-and-tumor-roi-pooling-comparison) · [Original research hypotheses](phase_1_problem_definition.md#3-research-hypotheses)

Date: 2026-12-02

## DEC-013 — Patient-level splitting and accepted manifests

Status: Accepted

Use a two-stage patient-level mixed-integer linear program. First partition the complete working cohort into 186 development patients with 2,445 slices and 47 independent test patients with 619 slices. Then partition development into five mutually exclusive validation folds with 38, 37, 37, 37, and 37 patients. For each iteration, train on the other four development folds and keep independent test patients outside both training and validation.

Use exact partition patient counts, complete patient and slice coverage, patient isolation, and representation of each tumor class. Optimize normalized deviations from proportional targets in priority order. First minimize the sum of patient-class deviations, then the largest slice-class deviation, then the sum of slice-class and total-slice deviations. Preserve the achieved objectives as bounds for subsequent solves and apply the seed-42 tie-break. [Phase 4.3 analytical report](analytics/phase_4_3/report.md)

The exported allocation passed integrity and fingerprint checks and matches the reviewed candidate. The development/test stage verified all three scientific optima. In the development folds, the patient-class optimum was verified and the two slice objectives were accepted as feasible after reaching their time limits. The full hierarchy remains unproven for the development folds. [Phase 4.3 analytical report](analytics/phase_4_3/report.md#the-solver-verified-feasibility-and-established-some-optima)

The three local, Git-ignored files under `Data/` are the authoritative assignments and verification record for all future experiments, including A1–B2 and all ROI margin comparisons. Reuse the exported partitions across runs and keep the independent test group held out from model and margin selection. [Patient assignments](../Data/patient_splits.csv) · [Slice assignments](../Data/slice_splits.csv) · [Configuration and fingerprints](../Data/split_config.json)

Date: 2026-12-02

## DEC-014 — Dataset integrity and reproducible execution

Status: Accepted

Fingerprint the complete byte contents of each original MATLAB file with SHA-256. Store each file's hash and size under its project-relative POSIX path. Compute the aggregate SHA-256 from the canonical, path-sorted inventory. Preserve the metadata fingerprint in the accepted split configuration for its existing purpose of identifying inventory metadata. The content fingerprint establishes integrity from baseline creation onward. Historical authenticity requires independent evidence. [Integrity utility](../dataset_integrity.py)

Keep the content baseline separate from the accepted split configuration. The baseline records the exact SHA-256 of each accepted split manifest and the accepted candidate fingerprint. Preserve the original MRI files and annotations and treat the accepted partitions and baseline as immutable. Reuse byte-identical copies of the original dataset, all three split manifests and the baseline in local and future Colab experiments. [Accepted splitting decision](#dec-013--patient-level-splitting-and-accepted-manifests) · [Integrity baseline](../Data/dataset_integrity.json)

Use the reusable Python standard-library utility to check content and split integrity before preprocessing, training and final evaluation. Call `verify_baseline(project_root)` in Python workflows where appropriate. Stop the pipeline on any verification failure and never regenerate the baseline or partitions automatically. Project-relative paths let the same records serve local and remote project roots. [Integrity utility](../dataset_integrity.py) · [Synthetic tests](../test_dataset_integrity.py)

Keep secure backups of the original dataset, including annotations, the three accepted split manifests and the integrity baseline. Cloud uploads require authorization. Track backup completion separately from this decision. [Project state](PROJECT_STATE.md#authoritative-dataset-and-split-manifests)

Date: 2026-12-03

Update dated 2026-12-08. The user approved partition-aware integrity verification for Phase 5 under [DEC-020](#dec-020--resolution-and-independent-test-isolation). Use `verify_baseline(project_root, scope="development")` and `PreprocessingPipeline(project_root, verification_scope="development")` for development workflows that require independent test files to stay closed. Development verification checks the exact bytes of all three manifests, the accepted candidate fingerprint, partition coverage and patient isolation, and the saved aggregate against its canonical inventory. It checks each development file's size and SHA-256 against its original record and checks the held-out inventory using filesystem metadata. The saved aggregate still identifies the immutable full baseline. Current held-out bytes are unverified in this scope.

The development pipeline uses the verified manifest snapshot and permits only verified development records through raw and processed loading. The default full scope remains available for authorized workflows that require all MRI contents to be verified. Verification failures stop preprocessing in either scope.

**2026-12-08 validation update.** The user reported a successful expanded local regression run that included the partition-aware tests. The saved manual development run verified 2,445 MRI files from 186 patients and opened zero independent test files. The run checked the aggregate against the canonical saved inventory. Held-out MRI contents remain unverified in Phase 5. [Local regression](analytics/phase_5_architecture_validation.md#manual-runtime-checks) · [Development integrity results](analytics/phase_5_architecture_validation.md#partition-aware-integrity-verification)

## DEC-015 — Preprocessing and training augmentation

Status: Accepted within the evaluated development scope.

Use per-slice foreground Z-score normalization on the original nonzero pixels, preserve original zero-valued background during normalization, and output float32. Apply the same normalization to whole-MRI and ROI inputs before cropping. Use native expert-mask-guided rectangular ROIs under DEC-011. Preserve native spatial dimensions with no preprocessing resizing or padding. Keep authoritative patient assignments fixed and isolate the independent test cohort from methodological analysis and selection. [ROI decision](#dec-011--tumor-roi-extraction-and-margin-selection) · [Accepted partitions](#dec-013--patient-level-splitting-and-accepted-manifests) · [Validation report, §§5–7](analytics/phase_4_4_preprocessing_validation_report.md#5-development-dataset-inventory)

Apply augmentation online during training only. Use the order horizontal flip when eligible, rotation, contrast adjustment, and Gaussian noise. Horizontal flipping remains disabled for the approved experiments because reliable anatomical orientation evidence is unavailable. Preserve synchronized full-frame MRI and mask geometry and the existing deterministic SHA-256 seed derivation from the experiment seed, training fold or final-training identifier, epoch, and stable sample identifier. [Augmentation implementation](../src/data/augmentation.py) · [Validation report, §§8–9](analytics/phase_4_4_preprocessing_validation_report.md#8-data-augmentation-validation)

| Active transform | Probability | Approved range |
|---|---:|---|
| Rotation | 30% | −10° to +10° |
| Contrast adjustment | 30% | Factor 0.9–1.1 |
| Gaussian noise | 30% | Zero mean, SD 0.01–0.05 |

Retain the rotation policy within the evaluated scope. The sweep covered nine discrete angles. Continuous-range geometric safety remains unverified. Interpolation and artificial zero-fill borders can introduce unintended signals. Tumor-mask area preservation alone leaves local contour and anatomical fidelity unresolved. Background geometry, class-associated ROI dimensions, annotation-dependent framing, anatomical context, and augmentation artifacts are possible model signals. The validation did not demonstrate model shortcuts, classifier performance, or explainability. [Validation report, §§8 and 14](analytics/phase_4_4_preprocessing_validation_report.md#8-data-augmentation-validation)

Keep caching disabled until training-loop profiling establishes a reason to adopt it. Actual throughput and cache benefit, independent test-image behavior, and secure dataset backup remain unverified. The frozen validation configuration retains its pre-approval methodology-status metadata. Its 0.50 flip probability is conditional on explicit anatomical eligibility evidence, which is unavailable and must not be supplied for the approved experiments. This decision records the approval for the evaluated settings. [Validation configuration](../configs/preprocessing.json) · [Pipeline entry point](../src/data/pipeline.py) · [Phase 4.4 analytical report](analytics/phase_4_4_preprocessing_validation_report.md)

Date: 2026-12-07

## DEC-016 — Classification evaluation and partition protocol

Status: Accepted

Use patient-level Macro F1 as the primary metric. Use patient accuracy, slice Macro F1 and slice accuracy as secondary metrics. Report per-class precision, recall and F1, counts and row-normalized confusion matrices, and monitor training and validation cross-entropy. Compute one patient prediction from the mean of their complete slice probabilities in authoritative class order. Validate five-fold development coverage and report individual folds, sample variation and metrics recomputed from pooled out-of-fold predictions. Reserve independent testing for all four frozen configurations after complete-development training using policies selected on development data. This protocol gives each patient equal weight at the primary granularity, preserves pairing and separates development selection from final evaluation. [Phase 4.5 methodology, §§2–3](analytics/phase_4_5_evaluation_methodology.md#2-classification-metrics-and-patient-aggregation) · [Accepted partitions](#dec-013--patient-level-splitting-and-accepted-manifests)

Date: 2026-12-07

**2026-12-08 Phase 6.1 approval.** Use patient Macro F1 from the final pilot checkpoints for shared margin selection and use the approved primary checkpoint hierarchy with a fresh deterministic validation pass for exported predictions. Derive one fixed final training duration from the selected primary checkpoint epochs and freeze the four final models before authorized independent testing. [Pilot and primary selection](#dec-022--development-experiments-and-checkpoint-selection) · [Final training](#dec-023--final-full-development-training) · [Evaluation artifacts and coverage](#dec-025--shared-engine-and-evaluation-artifacts)

## DEC-017 — Paired comparisons and patient bootstrap

Status: Accepted

Treat B1 − A1 and B2 − A2 as the principal localization contrasts. Include A2 − A1 and B2 − B1 for pooling, and report the difference between the two localization effects descriptively. Estimate patient Macro F1 and contrast uncertainty from 5,000 shared, class-stratified patient draws with replacement, seed 42 and marginal 95% percentile intervals. Shared draws preserve the within-patient pairing and fixed class counts. Interpret the intervals conditional on the fitted models and with limited precision in the 47-patient test cohort. [Phase 4.5 methodology, §4](analytics/phase_4_5_evaluation_methodology.md#4-paired-comparisons-and-uncertainty)

Date: 2026-12-07

## DEC-018 — Grad-CAM and spatial attribution metrics

Status: Accepted methodology. Model-dependent implementation deferred to Phase 7.

Use native-aligned ground-truth-class Grad-CAM against expert masks and evaluate correct and incorrect predictions separately. Use TAR and AE over the observed input domain, retain invalid counts and summarize within patients first. AE accounts for the uniform spatial baseline across differing visible tumor-area fractions. Use predicted-class maps when investigating incorrect predictions. Grad-CAM remains spatial evidence with causal interpretation limits. [Phase 4.5 methodology, §5](analytics/phase_4_5_evaluation_methodology.md#5-grad-cam-and-tumor-attribution) · [Explainability decision](#dec-004--explainability)

Date: 2026-12-07

## DEC-019 — Controlled occlusion of frozen whole-MRI models

Status: Accepted methodology. Operator selection and experiment execution deferred to Phase 7.

Apply identical post-normalization occlusion operators to the tumor and to a deterministic area-matched non-tumor foreground control, matching shape where feasible. Compare both perturbations with the original MRI using frozen A1 and A2 weights and identical eligible samples. Use paired patient-level changes in accuracy, Macro F1 and true-class probability. Select the operator and matching rules on development data before independent testing. The matched control helps interpret sensitivity to perturbation, with limits from artificial boundaries, distribution shift and remaining tumor-associated information. [Phase 4.5 methodology, §6](analytics/phase_4_5_evaluation_methodology.md#6-controlled-tumor-occlusion) · [Complementary experiment decision](#dec-005--complementary-experiments)

Date: 2026-12-07

## DEC-020 — Resolution and independent test isolation

Status: Accepted at Phase 4 closure.

Retain the complete accepted cohort and its immutable patient and slice assignments. Preserve native image and ROI dimensions. Keep the held-out patient with all 15 native 256 × 256 slices in independent test and reserve independent test images for authorized final evaluation. Use development data for methodology, architecture and model selection, including the final shared ROI margin. [Cohort decision](#dec-003--cheng-brain-tumor-dataset) · [Partition decision](#dec-013--patient-level-splitting-and-accepted-manifests) · [Evaluation protocol](#dec-016--classification-evaluation-and-partition-protocol)

Record image resolution as a potential confounder and shortcut signal. All 256 × 256 slices come from that one held-out patient with a pituitary tumor, and every development slice is 512 × 512. Native matrix size is therefore entangled with patient identity, class and partition in this cohort. The smaller-image subgroup cannot isolate a resolution effect, physical pixel spacing is unverified for those images, and model use of matrix size remains untested. [Phase 4.1 validation report](analytics/phase_4_1/report.md#what-the-smaller-slices-tell-us) · [Phase 4.3 split report](analytics/phase_4_3/report.md#one-patient-accounts-for-the-native-size-difference-between-cohorts)

Date: 2026-12-08

**2026-12-08 validation update.** The saved development feasibility run reported zero independent test files opened. The architecture's 256 × 256 compatibility check used synthetic input. Preserve the accepted partition and independent test reservation. Resolution invariance, resolution-related shortcuts and independent test-image behavior remain unevaluated. [Development integrity and isolation](analytics/phase_5_architecture_validation.md#partition-aware-integrity-verification) · [Native dimensions](analytics/phase_5_architecture_validation.md#native-dimension-compatibility)

## Phase 5 closure and Phase 6 entry

The user formally approved and closed Phase 5 — Technical Architecture on 2026-12-08 within the evaluated scope. Phase 6 began with definition of the common training protocol for A1, A2, B1 and B2. [Phase 5 acceptance checklist](analytics/phase_5_architecture_validation.md#phase-5-acceptance-checklist) · [Phase 6 roadmap](provisional_roadmap.md#6-implementation-and-training--current-stage)

- Technical validation is complete within the evaluated scope. The user reported successful local regression for the 65- and 82-definition suites, with exact pass and skip counts and durations unavailable. Saved evidence covers development integrity and ROI feasibility, four GPU smoke tests, the targeted CUDA test and synthetic GPU accumulation. [Phase 5 acceptance checklist](analytics/phase_5_architecture_validation.md#phase-5-acceptance-checklist)
- The Phase 5 closure left the final shared B1/B2 margin, training policies and training-engine integration to Phase 6. [Phase 5 record of open decisions](analytics/phase_5_architecture_validation.md#remaining-phase-6-decisions)
- The project still needs to address resolution-related shortcut risk under the accepted native-dimension and independent test policies. [DEC-020](#dec-020--resolution-and-independent-test-isolation)

## Phase 6.1 closure and approved training decisions

On 2026-12-08 the user formally approved and closed Phase 6.1 and approved the Phase 6.2 roadmap. The user's Phase 6.2.1 brief records the approval from the preceding ChatGPT discussion. Implementation, real-data verification and experimental training remain pending. [Consolidated protocol](phase_6_1_training_protocol.md) · [Current phase](PROJECT_STATE.md#current-phase)

### DEC-021 — Optimization and effective batch policy

Status: Accepted on 2026-12-08. Implementation and real-data verification pending.

Use the common AdamW settings and selective weight decay, the epoch-stepped cosine schedule, raw-logit unweighted slice cross-entropy and slice-weighted native-shape accumulation. Preserve the short final window and initially use 16 effective slices. Additional dropout and initial gradient clipping are disabled. These rules hold optimization conditions and effective sample weighting comparable across representations. The synthetic Phase 5 check supports feasibility within its recorded scope. [User-approved protocol, §2](phase_6_1_training_protocol.md#2-optimization-and-accumulation) · [Phase 5 accumulation evidence](analytics/phase_5_architecture_validation.md#effective-batch-size-and-gpu-memory)

### DEC-022 — Development experiments and checkpoint selection

Status: Accepted on 2026-12-08. Feasibility, execution and selection pending.

Use six 15-epoch pilots with epoch-15 scoring on `fold_1`. Freeze the common margin using the paired mean patient Macro F1 and exact-tie rule in DEC-011. Run 20 primary experiments, with 30 maximum epochs, a 20-epoch minimum and patience 10 on strict patient Macro F1 improvement. Select primary checkpoints by full-precision patient Macro F1, then slice mean cross-entropy, then earliest epoch. Reload and deterministically evaluate the retained checkpoint for export. Fixed pilot exposure controls the margin comparison, and the primary ordering makes checkpoint selection reproducible while keeping patience tied to the primary metric. The at-most-690-epoch development workload is subject to feasibility and any budget revision requires explicit approval before the affected experiments. [User-approved protocol, §4](phase_6_1_training_protocol.md#4-development-experiments)

### DEC-023 — Final full-development training

Status: Accepted on 2026-12-08. Final duration and execution pending.

Confirm one fixed duration from the ceiling of the median selected checkpoint epoch across the 20 verified primary runs. Train four fresh models on the complete development cohort using that duration and cosine horizon, the frozen ROI margin, and final-epoch selection. Freeze all four before separately authorized independent testing. The rule gives every configuration the same practical, development-derived duration while keeping held-out patients outside model selection. The larger training set and new cosine horizon change the optimization trajectory. [User-approved protocol, §5](phase_6_1_training_protocol.md#5-final-full-development-training)

### DEC-024 — Matched reproducibility and precision

Status: Accepted on 2026-12-08. Matching and deterministic compatibility checks pending.

Use seed 42, matched initialization with PyTorch defaults and explicit tensor-equality checks, and deterministic epoch-wise training order before native-shape collation. Share augmentation draws through the existing fold- or final-training-based SHA-256 and PCG64 path. Preserve DEC-015 preprocessing, use FP32 and best-effort CUDA determinism, and record runtime warnings. Mixed precision requires profiling and explicit approval. Matching controls avoidable differences across the paired comparisons. A single seed leaves seed-to-seed variability unmeasured. [User-approved protocol, §6](phase_6_1_training_protocol.md#6-reproducibility) · [DEC-015](#dec-015--preprocessing-and-training-augmentation)

### DEC-025 — Shared engine and evaluation artifacts

Status: Accepted on 2026-12-08. Training-engine implementation and integration pending.

Use one engine for all four configurations and reuse existing modules. Compute training diagnostics from existing forward passes, verify deterministic validation coverage and use the existing patient probability aggregation, metrics and prediction contracts. Require complete out-of-fold slice and patient records per configuration and record actual training and validation memberships. Monitor numerical validity and stop explicitly on numerical, integrity, coverage, input or persistence failures. Common code and verified coverage support paired interpretation and traceability to the retained checkpoints. [User-approved protocol, §7](phase_6_1_training_protocol.md#7-common-epoch-and-evaluation-contracts) · [Phase 4.5 evaluation contracts](analytics/phase_4_5_evaluation_methodology.md#7-software-and-prediction-contracts)

### DEC-026 — Experiment execution, persistence and recovery

Status: Accepted on 2026-12-08. Access, provisioning and recovery verification pending.

Use manually launched, serial Colab runs, distinct experiment and attempt identities, and a filesystem registry. Separate integration from scientific runs and use authorized persistent storage. Persist rolling selected and recovery checkpoints with consistent epoch history and status. Resume from verified epoch boundaries and require durable checkpoints, verified evaluation and complete artifacts for completion. Record configuration, software, hardware, partition memberships and recovery provenance. This keeps interrupted runs recoverable and results traceable to their data, environment and checkpoint. [User-approved protocol, §8](phase_6_1_training_protocol.md#8-execution-persistence-and-recovery) · [Integration prerequisites](phase_6_1_training_protocol.md#9-outstanding-integration-prerequisites)

### DEC-027 — Training configuration and reproducibility foundation

Status: Accepted on 2026-12-08. Phase 6.2.2 was formally closed after the user reported 31 successful CPU unit tests. Real-data feasibility checks are pending.

Use at most four slices per physical training micro-batch and per physical validation batch. Keep 16 slices per effective training window, with comparable ordered membership across configurations. The physical limits are initial engineering choices informed by the Phase 5 synthetic T4 check. Begin with zero data-loader workers, persistent workers and pinned memory disabled, and validation in manifest order. Reconsider parallel loading or pinned memory only after development-only profiling and explicit approval. [Phase 5 synthetic evidence](analytics/phase_5_architecture_validation.md#effective-batch-size-and-gpu-memory) · [DEC-021 through DEC-026](#dec-021--optimization-and-effective-batch-policy)

Use versioned JSON, validated immutable configuration objects, and a canonical SHA-256 scientific configuration fingerprint. Pair PyTorch default initialization by fold and use independent deterministic streams for initialization, epoch ordering and the loader. Retain the existing per-sample augmentation stream. Configuration resolution requires development-only scope and references to final margin or duration approvals when applicable. Run identity, environment and data compatibility are verified separately before resume. These choices support paired comparisons and reproducible configuration identity. [Common training protocol](phase_6_1_training_protocol.md) · [Training configuration](../configs/training.json)

### DEC-028 — Core training and validation engine

Status: Implementation approved on 2026-12-08. Phase 6.2.3 was formally closed after the user reported 44 successful combined CPU unit tests and targeted regression checks. Real-data integration is pending.

Form common ordered 16-slice effective windows before grouping adjacent native shapes, cap physical training and validation batches at four, and normalize each training window by its actual slice count. Extend the existing accumulation helper to supply detached logits for same-pass training metrics while retaining its default detached-mean return. Training metrics describe augmented samples seen while weights are changing. This preserves paired optimization and monitors training without another inference pass. [Common training protocol](phase_6_1_training_protocol.md#7-common-epoch-and-evaluation-contracts) · [DEC-027](#dec-027--training-configuration-and-reproducibility-foundation)

Evaluate the held-out development fold in manifest order without augmentation. Verify exact slice coverage and reuse probability-mean patient aggregation and fixed-order metrics. Raise on invalid numerical values or membership. An invalid loss or accumulated gradient prevents the affected optimizer step, and failures after a step may leave partial in-memory updates. Return typed in-memory results carrying actual membership, metrics and prediction records. Advance the cosine scheduler through a separate operation after successful training, required validation and future selection decisions. Durable recovery belongs to the persistence subphase. [Common training protocol](phase_6_1_training_protocol.md#8-execution-persistence-and-recovery) · [DEC-025](#dec-025--shared-engine-and-evaluation-artifacts)

### DEC-029 — Checkpointing and experiment persistence

Status: Implementation approved on 2026-12-08. Phase 6.2.4 was formally closed after the user confirmed 72 combined training tests and 9 targeted batching and aggregation regressions passed on CPU. Real-data integration and remote persistence validation are pending.

Rank primary checkpoints by full-precision patient Macro F1, then lower slice loss, then earlier epoch. Reset primary patience only after a strict patient Macro F1 improvement. Select the approved last epoch for pilots and final full-development training. Verify completed epoch results and evaluate selection and termination before the runner steps the existing scheduler. Capture recovery state after that step and restore RNG after reconstruction. [DEC-022](#dec-022--development-experiments-and-checkpoint-selection) · [DEC-023](#dec-023--final-full-development-training) · [DEC-028](#dec-028--core-training-and-validation-engine)

Use distinct attempts, immutable artifact generations, SHA-256 integrity checks and one atomically replaced local commit index. Keep earlier checkpoint, history and status generations available together and require explicit acceptance before recovering from a corrupt current generation. Verify scientific, dataset and implementation compatibility on resume, and record approval for reviewed environment changes. Persist finalization against the selected checkpoint digest so interrupted exports can resume from durable training. Use an explicit trusted local root with file locking and directory synchronization. Remote Google Drive and CUDA recovery semantics require separate integration verification. [DEC-026](#dec-026--experiment-execution-persistence-and-recovery) · [Integration prerequisites](phase_6_1_training_protocol.md#9-outstanding-integration-prerequisites)

### DEC-030 — Experiment runner and execution notebook

Status: Phase 6.2.5 formally approved and closed after the user confirmed 95 training tests and 9 targeted batching and aggregation regressions passed on CPU. Phase 6.2.6 subsequently closed after the user confirmed all 107 CPU tests passed, including the three regressions for the audit corrections. [Phase 6.2 implementation validation](analytics/phase_6_2_implementation_validation.md#test-coverage-and-manual-verification)

Use a shared runner for A1, A2, B1 and B2. Preview the configuration, authorization requirements and committed artifacts without writing files or starting preprocessing. Explicit execution intent and independently verified stage prerequisites are required. Successful development integration precedes pilots. All six verified pilots and the approved common margin precede primary training for every model. All twenty verified primary runs and the approved median-derived duration precede final training. Real scientific execution stays blocked until a trusted workflow can verify official integration and authorization evidence. Phase 6.2.5 provided pilot, primary and final training support. DEC-031 approved a separate integration workflow, and DEC-032 records its subsequent implementation. Use one run at a time and keep independent test contents closed. [DEC-011](#dec-011--tumor-roi-extraction-and-margin-selection) · [DEC-020](#dec-020--resolution-and-independent-test-isolation) · [DEC-022–026](#dec-022--development-experiments-and-checkpoint-selection) · [DEC-031](#dec-031--real-data-integration-protocol-and-execution-strategy) · [DEC-032](#dec-032--dedicated-integration-mode)

Initialize new attempts from matched fresh weights. Resume an existing attempt from its verified checkpoint and RNG state. Plan selection and termination after training and any required validation, advance the scheduler once, and publish the epoch before reporting progress or acting on termination. Inspect the published boundary after persistence failures and require explicit review of environment changes and corruption rollback offers. When training already ended, continue selected-checkpoint finalization alone. Cooperating runners share a root lock on a supported local filesystem. Processes using different roots or bypassing the runner still require manual coordination. [DEC-027–029](#dec-027--training-configuration-and-reproducibility-foundation) · [Runner](../src/training/runner.py)

Use a thin, execution-disabled notebook to inspect settings, launch an explicitly approved attempt, and display verified history and selected-checkpoint results. Real provisioning must retain accepted held-out paths in the filesystem inventory while keeping their contents closed. Phase 6.3 must verify the authorized storage backend, real-data GPU feasibility and CUDA restoration. Retained generations require storage planning. [Notebook](../notbooks/phase_6_training.ipynb) · [Integration prerequisites](phase_6_1_training_protocol.md#9-outstanding-integration-prerequisites)

## Phase 6.3.1 closure and approved integration decisions

### DEC-031 — Real-data integration protocol and execution strategy

**Status.** Accepted on 2026-12-09 from the user's Phase 6.3.1 approval brief. Phase 6.3.1 is formally closed. DEC-032 records the subsequent implementation approval. Real integration execution requires separate authorization. [Approved integration protocol](phase_6_3_integration_protocol.md) · [Phase 6.3 roadmap](provisional_roadmap.md#phase-63-subphases)

Use a dedicated development-only integration stage with isolated experiment identities and artifacts. Run A1, A2, B1 and B2 for two complete epochs each, with `fold_1` for validation and `fold_2` through `fold_5` for training. Use 40% per side for B1 and B2 in the main runs. Add separate targeted 20% and 30% checks for both ROI configurations. Use an integration cosine horizon of two for the main runs, with no early stopping. Preserve common training and preprocessing settings, FP32, matched fresh initialization and the accepted partitions. This workload checks the complete epoch lifecycle and continued training. Phase 5 crop measurements support using 40% for initial resource and shape stress testing, and all three margins remain scientific candidates. [DEC-011](#dec-011--tumor-roi-extraction-and-margin-selection) · [DEC-013](#dec-013--patient-level-splitting-and-accepted-manifests) · [DEC-021](#dec-021--optimization-and-effective-batch-policy) · [DEC-024](#dec-024--matched-reproducibility-and-precision) · [Phase 5 ROI measurements](analytics/phase_5_architecture_validation.md#development-only-roi-feasibility)

Launch one run at a time manually in Colab with explicit GPU selection and a Tesla T4 preference when available. Commit authoritative active generations on the runtime's local filesystem. Use Google Drive as the preferred verified backup destination subject to separate access and transfer authorization. Recover A1 from a verified remote epoch-1 snapshot in a fresh runtime and continue at epoch 2. The local and remote checks establish whether the run can recover after runtime loss. [DEC-026](#dec-026--experiment-execution-persistence-and-recovery) · [DEC-029](#dec-029--checkpointing-and-experiment-persistence) · [Backup and recovery protocol](phase_6_3_integration_protocol.md#11-storage-and-backup-strategy)

Require verified development integrity and patient isolation, complete coverage, correct ordered accumulation and optimizer and scheduler counts, physical batches of at most four, finite FP32 execution without out-of-memory failures, and verified local and remote persistence and continuation. Keep independent test contents closed and exclude all integration weights and results from scientific training, selection, evaluation and experiment counts. Require trusted completion evidence binding verified outcomes to implementation, configuration, dataset and runtime provenance, and explicit approval before scientific pilots can be authorized. Scientific budgets, selection policies and later authorization gates follow DEC-022, DEC-023 and DEC-030. [DEC-020](#dec-020--resolution-and-independent-test-isolation) · [DEC-022](#dec-022--development-experiments-and-checkpoint-selection) · [DEC-023](#dec-023--final-full-development-training) · [DEC-030](#dec-030--experiment-runner-and-execution-notebook) · [Acceptance criteria](phase_6_3_integration_protocol.md#14-acceptance-criteria) · [Trusted completion evidence](phase_6_3_integration_protocol.md#16-trusted-integration-evidence-and-stage-gates)

### DEC-032 — Dedicated integration mode

**Status.** Accepted on 2026-12-09 from the user's Phase 6.3.2 implementation brief. The user later reported one failing exception-message assertion and conditionally accepted the phase. The scientific-stage message has been restored, with manual confirmation pending. [Project state](PROJECT_STATE.md#current-phase) · [DEC-031](#dec-031--real-data-integration-protocol-and-execution-strategy)

Use the shared runner and registry for the fixed two-epoch development-only integration stage. Bind the stage and settings into the existing fingerprint, place attempts under the `integration` namespace, and use integration-only authorization. Commit `last.pt` at each verified epoch boundary and select epoch 2 as the fixed terminal `best.pt`. Export deterministic Fold 1 diagnostics from those terminal weights. This gives a recoverable and reviewable record while keeping technical artifacts outside scientific selection. [Dedicated integration stage](phase_6_3_integration_protocol.md#10-dedicated-integration-stage)

Expose a controlled pause through `pause_after_epoch` and record it as an interruption after the verified commit. Resume the same attempt through the existing restoration contract. Store lightweight operational measurements and versioned per-attempt evidence in the registry, and surface them through the execution-disabled notebook preview. Defer remote provisioning, backup and restoration, partial-epoch ROI stress checks and trusted campaign-level evidence to their respective subphases. Both real integration and scientific execution remain gated. [Recovery protocol](phase_6_3_integration_protocol.md#13-controlled-a1-recovery-experiment) · [Measurements](phase_6_3_integration_protocol.md#9-required-integration-measurements) · [Notebook](../notbooks/phase_6_training.ipynb)

### DEC-033 — Colab and development-only preparation

**Status.** Approved for combined preparation of Phases 6.3.3 and 6.3.4 on 2026-12-09. Each phase retains its acceptance requirements. Manual runtime setup and dataset verification are pending. [Setup and acceptance records](colab_setup.md)

Provision a source-only archive of the reviewed private project revision. Verify the separately recorded source archive SHA-256, embedded Git revision and exact source and configuration bytes in Colab. Keep compatible CUDA-enabled PyTorch and use the reviewed auxiliary dependency ranges. Use a separate controlled archive for byte-identical development MRI and the four authoritative metadata files.

Require explicit `remote_development` verification to pin the original baseline bytes, validate the accepted manifests, verify development MRI and reject held-out MRI entries in the remote dataset inventory. Account for the held-out cohort using metadata. The full verifier and local development profile retain their existing contracts. Bind source, configuration, exact Fold 1 membership, data and runtime checks into preparation evidence. Real integration requires separate execution approval and scientific stages retain their campaign gate. Use the runtime filesystem for active artifacts and verify Drive backup after each committed epoch when the recovery mechanism is ready. [Integration protocol](phase_6_3_integration_protocol.md)

## Decision recording rules

Every new decision should include:

- Decision identifier
- Status
- Description
- Justification
- Date
- Relevant evidence

A recommendation must not be treated as an approved decision.
