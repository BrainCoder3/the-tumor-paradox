# Project State

## Current phase

Phase 6.3.1 is closed under DEC-031. The user conditionally accepted Phase 6.3.2 after reporting one failing exception-message assertion and passing results for the other planned regressions. The scientific checkpoint message has been restored, with manual confirmation pending. Phases 6.3.3 and 6.3.4 are in combined practical preparation under DEC-033, with separate environment and dataset acceptance criteria. Manual Colab provisioning and verification are pending. Real-data integration and scientific execution remain blocked, and independent test contents stay local and closed. [Dedicated mode](DECISIONS.md#dec-032--dedicated-integration-mode) · [Preparation decision](DECISIONS.md#dec-033--colab-and-development-only-preparation) · [Colab setup](colab_setup.md)

The user closed and approved Phase 4 — Experimental Methodology within the validated scope on 2026-12-08, after confirming the complete manual regression run passed. The closure covers the accepted cohort and partitions, development-scope preprocessing validation, and synthetic runtime verification of the evaluation infrastructure. Independent test-image behavior and model performance remain unverified. [Phase 4.5 verification record](analytics/phase_4_5_evaluation_methodology.md#manual-runtime-verification)

| Phase 5 item | Status |
|---|---|
| Architecture | Approved on 2026-12-08 |
| Implementation | Completed |
| Technical validation | Completed within the evaluated scope |
| Scientific documentation | Completed |
| Formal Phase 5 closure | Approved and closed on 2026-12-08 |
| Final ROI margin | Pending Phase 6 |
| Actual experimental training | Not started |

The user reported successful manual local runs of the 65- and 82-definition regression suites. Exact local passed and skipped counts and durations are unavailable. Saved evidence records development integrity and ROI feasibility, four CUDA smoke tests, the Grad-CAM target test and synthetic effective batch size 16. [Phase 5 validation report](analytics/phase_5_architecture_validation.md) · [Acceptance checklist](analytics/phase_5_architecture_validation.md#phase-5-acceptance-checklist)

## Completed

- [x] Phase 1 — Problem Definition
- [x] Phase 2 — Scientific Background
- [x] Phase 3 — Dataset Selection and Exploration. [Phase 3 Scientific Dataset Exploration Report](analytics/phase_3/phase-3-scientific-dataset-exploration-report.md)
- [x] Phase 4.1 — Dataset validation and interpretation completed. The user approved the complete Cheng cohort of 233 patients and 3,064 MRI slices at Phase 4 closure. [Phase 4.1 validation report](analytics/phase_4_1/report.md) · [Cohort decision](DECISIONS.md#dec-003--cheng-brain-tumor-dataset)
- [x] Phase 4.2 — Core experimental design completed. The four primary configurations and comparison conditions are recorded in the decision log. [Approved model comparison](DECISIONS.md#dec-010--whole-mri-and-tumor-roi-pooling-comparison)
- [x] Phase 4.3 — Dataset splitting completed. The accepted export covers 186 development patients in five folds and 47 independent test patients. Manifest fingerprints, cohort coverage, and patient isolation were verified. The development-fold allocation is feasible, with the slice-balance optima unproven. [Phase 4.3 analytical report](analytics/phase_4_3/report.md) · [Accepted splitting decision](DECISIONS.md#dec-013--patient-level-splitting-and-accepted-manifests)
- [x] Implemented the reusable dataset integrity utility. The user manually ran all 10 synthetic tests and reported that all passed. [`dataset_integrity.py`](../dataset_integrity.py) · [`test_dataset_integrity.py`](../test_dataset_integrity.py)
- [x] Created the real integrity baseline for 3,064 MRI files from 233 patients. The saved dataset content SHA-256 is `5aa7dfce802eeead68878fe6fd2bec7824652bcb1a9c5209789ec5d0b29e9d01`. [`Data/dataset_integrity.json`](../Data/dataset_integrity.json)
- [x] Phase 4.4 — Implemented the preprocessing pipeline, manually executed the validation notebook, reviewed the analytical report, and approved preprocessing within the evaluated development scope. The earlier manual run covered 29 tests across dataset integrity and preprocessing. [Phase 4.4 analytical report](analytics/phase_4_4_preprocessing_validation_report.md) · [Preprocessing decision](DECISIONS.md#dec-015--preprocessing-and-training-augmentation)
- [x] Phase 4.5 — Approved the evaluation methodology on 2026-12-07 and implemented the framework-independent evaluation infrastructure. Static compilation under Python 3.12.16 and exact-byte split manifest hash checks passed. Following the argmax test fixture correction, the user confirmed that all **48 tests passed** in the complete manual regression suite (10 dataset integrity, 19 preprocessing, 19 evaluation). [Evaluation methodology and fixture correction](analytics/phase_4_5_evaluation_methodology.md#manual-runtime-verification)
- [x] Phase 5 architecture and native-shape batching implemented for A1–B2, with the common Grad-CAM target and slice-weighted accumulation. [Architecture and parameter counts](analytics/phase_5_architecture_validation.md#architecture)
- [x] Phase 5 partition-aware verification implemented and manually validated. The saved development run kept independent test files closed and established feasibility for all three ROI margins within the assessed scope. [Integrity and ROI evidence](analytics/phase_5_architecture_validation.md#partition-aware-integrity-verification)
- [x] Phase 5 local regression and GPU validation recorded. The executed Colab notebook preserves the four synthetic smoke results, the targeted CUDA result and the effective batch size 16 experiment. [Local regression](analytics/phase_5_architecture_validation.md#manual-runtime-checks) · [GPU validation](analytics/phase_5_architecture_validation.md#google-colab-environment-and-gpu-smoke-tests)
- [x] Phase 5 — Technical Architecture formally approved and closed by the user on 2026-12-08 within the evaluated scope. [Acceptance checklist](analytics/phase_5_architecture_validation.md#phase-5-acceptance-checklist)
- [x] Phase 6.1 — Common Training Protocol formally approved and closed by the user on 2026-12-08. [Approved training protocol](phase_6_1_training_protocol.md)
- [x] Phase 6.2.1 — Protocol Documentation and Repository Inspection formally approved and closed by the user on 2026-12-08. [Phase 6.2 subdivisions](provisional_roadmap.md#phase-62-subdivisions)
- [x] Phase 6.2.2 — Configuration and Reproducibility formally approved and closed by the user after reporting 31 successful CPU unit tests. [Phase 6.2.2 decision](DECISIONS.md#dec-027--training-configuration-and-reproducibility-foundation)
- [x] Phase 6.2.3 — Core Training and Validation Engine formally approved and closed by the user after reporting 44 successful combined CPU unit tests and targeted batching and evaluation regression checks. [Phase 6.2.3 decision](DECISIONS.md#dec-028--core-training-and-validation-engine)
- [x] Phase 6.2.4 — Checkpointing and Experiment Persistence formally approved and closed by the user after confirming 72 combined training tests and 9 targeted batching and aggregation regressions passed on CPU. [Phase 6.2.4 decision](DECISIONS.md#dec-029--checkpointing-and-experiment-persistence)
- [x] Phase 6.2.5 — Experiment Runner and Execution Notebook formally approved and closed by the user after confirming 95 training tests and 9 targeted batching and aggregation regressions passed on CPU. [Runner and notebook decision](DECISIONS.md#dec-030--experiment-runner-and-execution-notebook) · [Execution notebook](../notbooks/phase_6_training.ipynb)
- [x] Phase 6.2.6 — Synthetic Testing and Implementation Review and the full Phase 6.2 — Training Infrastructure Implementation were formally approved and closed by the user. The user confirmed all 107 CPU tests passed, comprising 98 training tests and 9 targeted regressions. The full suite verified all three audit corrections through their dataset-free regressions for callback RNG isolation, frozen configuration fingerprints and inspection through an intact committed metadata reference. [Verification record](analytics/phase_6_2_implementation_validation.md#test-coverage-and-manual-verification)
- [x] Phase 6.3.1 — Integration Protocol and Execution Strategy approved, documented and formally closed. [Integration decision](DECISIONS.md#dec-031--real-data-integration-protocol-and-execution-strategy)

## Phase 4.1 findings

- The saved validation run scored **3,064 MRI slices from 233 decoded patient IDs** with **zero validation failures**. Slice-level median IoU was **0.9971**, median Dice was **0.9985**, and minimum IoU was **0.9727**. All slices exceeded the provisional **0.95 IoU diagnostic threshold**.
- All **15 slices at 256 × 256** came from one held-out patient with a pituitary tumor and are retained at their native dimensions. Every development slice is 512 × 512. Image matrix size is a potential confounder and shortcut signal linked to patient identity, tumor class and partition in this cohort. [Split report](analytics/phase_4_3/report.md#one-patient-accounts-for-the-native-size-difference-between-cohorts) · [Resolution decision](DECISIONS.md#dec-020--resolution-and-independent-test-isolation)
- Contour–mask agreement establishes internal annotation consistency. Independent clinical accuracy would require an independent reference. Phase 4.3 used the complete validated working cohort. [Phase 4.1 validation report](analytics/phase_4_1/report.md) · [Dataset selection decision](DECISIONS.md#dec-003--cheng-brain-tumor-dataset)

## Authoritative dataset and split manifests

Use the accepted local files for all future patient, slice, and development-fold assignments, and use the content baseline to verify the original MATLAB files and all three split manifests. These files are Git-ignored. [Patient assignments](../Data/patient_splits.csv) · [Slice assignments](../Data/slice_splits.csv) · [Accepted split configuration](../Data/split_config.json) · [Integrity baseline](../Data/dataset_integrity.json) · [Dataset integrity decision](DECISIONS.md#dec-014--dataset-integrity-and-reproducible-execution)

- [x] Real dataset verification against the saved baseline passed. The saved Phase 4.4 run verified 3,064 original MATLAB files from 233 patients and the authoritative split manifests. The independent test cohort remains isolated from methodological analysis and selection. [Phase 4.4 analytical report, §4](analytics/phase_4_4_preprocessing_validation_report.md#4-environment-and-dataset-integrity)
- [ ] Secure backup of the original dataset and authoritative manifests is approved. Backup completion is unverified.

## Phase 4.4 findings and limits

- The saved run confirmed **186 development patients and 2,445 slices**. All **2,445 slices** passed normalization checks, and all **7,335 unaugmented ROI crops** retained **100% of annotated tumor pixels**.
- Across **22,005 evaluations at nine sampled rotation angles**, there were **zero geometric tumor truncations, empty masks, or mask-area-change flags** under the provisional 5% diagnostic threshold.
- Exact pixel correspondence passed in **81/81** training ROI-to-whole-image comparisons. Exact coordinate mapping passed in **27/27** validation crop comparisons. All **seven implementation-check categories** passed in the saved notebook summary. [Phase 4.4 analytical report, §§5–11](analytics/phase_4_4_preprocessing_validation_report.md)
- Development ROI widths, heights, and aspect ratios vary. Some crops have an axis below 32 pixels, and pituitary crops are disproportionately small. Online augmentation may add shape variability. Architecture feasibility must account for the resulting size range without silently excluding undersized samples. [Phase 4.4 analytical report, §7](analytics/phase_4_4_preprocessing_validation_report.md#7-roi-geometry-analysis)
- Continuous-angle rotation safety, independent test-image behavior, actual training throughput, and caching benefit remain unverified. No model performance, shortcut-learning, or explainability conclusions were established. [Phase 4.4 analytical report, §14](analytics/phase_4_4_preprocessing_validation_report.md#14-limitations-and-threats-to-validity) · [Preprocessing decision](DECISIONS.md#dec-015--preprocessing-and-training-augmentation)

## Phase 6 prerequisites and experiment status

- All six ROI pilots and all twenty primary experiments are pending. Final ROI margin selection, full-development training and independent test evaluation are pending. [Development experiments](phase_6_1_training_protocol.md#4-development-experiments) · [Final training](phase_6_1_training_protocol.md#5-final-full-development-training)
- The explicit remote development profile accounts for held-out samples from the pinned metadata. Actual source, runtime and data provisioning, Drive access and capacity, verified backup and recovery, GPU feasibility and trusted completion evidence remain pending. [Integration prerequisites](phase_6_3_integration_protocol.md#17-outstanding-decisions-and-prerequisites)
- Interpretation must account for the limited independent patient population, single seed, selection dependence, natural head-capacity differences, expert ROI availability and native matrix-size confounding. [Scientific limitations](phase_6_1_training_protocol.md#10-scientific-limitations)

## Next pending task

- [ ] Recheck the Phase 6.3.2 assertion and run the preparation regressions manually. Prepare the reviewed source and approved development bundle, provision Colab manually, and return separate environment and dataset verification records. [Manual commands](colab_setup.md#local-verification-and-source-review) · [Acceptance records](colab_setup.md#acceptance-records)

## Pending decisions

- Final shared B1/B2 ROI margin after the Phase 6 development pilots. Retain 20%, 30% and 40% as candidates and use the predetermined `fold_1` validation split. [ROI extraction decision](DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection)
- Common optimization settings, pilot and primary budgets and checkpoint policies were approved in Phase 6.1. Feasibility remains open. Any necessary scientific budget revision requires explicit user approval before the affected experiments. [Approved optimization](phase_6_1_training_protocol.md#2-optimization-and-accumulation) · [Development budgets](phase_6_1_training_protocol.md#4-development-experiments)
- How to assess resolution-related shortcut risk under the approved native-dimension and held-out test policies. [Resolution decision](DECISIONS.md#dec-020--resolution-and-independent-test-isolation)

## Working environment

- Python
- Jupyter Notebook
- Git and GitHub
- Codex
