# Project State

## Current phase

Phase 4 — Experimental Methodology is in progress. Phase 4.4 was scientifically approved within the evaluated development scope. Phase 4.5 — Evaluation Methodology and Evaluation Infrastructure was approved on 2026-12-07. The framework-independent implementation has passed static source compilation and awaits manual runtime verification. [Preprocessing policy](DECISIONS.md#dec-015--preprocessing-and-training-augmentation) · [Phase 4.5 methodology](analytics/phase_4_5_evaluation_methodology.md)

## Completed

- [x] Phase 1 — Problem Definition
- [x] Phase 2 — Scientific Background
- [x] Phase 3 — Dataset Selection and Exploration. [Phase 3 Scientific Dataset Exploration Report](analytics/phase_3/phase-3-scientific-dataset-exploration-report.md)
- [x] Phase 4.1 — Dataset validation and interpretation completed. Final cohort approval is pending. [Phase 4.1 validation report](analytics/phase_4_1/report.md)
- [x] Phase 4.2 — Core experimental design completed. The four primary configurations and comparison conditions are recorded in the decision log. [Approved model comparison](DECISIONS.md#dec-010--whole-mri-and-tumor-roi-pooling-comparison)
- [x] Phase 4.3 — Dataset splitting completed. The accepted export covers 186 development patients in five folds and 47 independent test patients. Manifest fingerprints, cohort coverage, and patient isolation were verified. The development-fold allocation is feasible, with the slice-balance optima unproven. [Phase 4.3 analytical report](analytics/phase_4_3/report.md) · [Accepted splitting decision](DECISIONS.md#dec-013--patient-level-splitting-and-accepted-manifests)
- [x] Implemented the reusable dataset integrity utility. The user manually ran all 10 synthetic tests and reported that all passed. [`dataset_integrity.py`](../dataset_integrity.py) · [`test_dataset_integrity.py`](../test_dataset_integrity.py)
- [x] Created the real integrity baseline for 3,064 MRI files from 233 patients. The saved dataset content SHA-256 is `5aa7dfce802eeead68878fe6fd2bec7824652bcb1a9c5209789ec5d0b29e9d01`. [`Data/dataset_integrity.json`](../Data/dataset_integrity.json)
- [x] Implemented the preprocessing pipeline, manually executed the validation notebook, reviewed the analytical report, and approved Phase 4.4 within the evaluated scope. The user confirmed that all 29 automated tests passed during manual execution. An independent terminal log was unavailable. [Phase 4.4 analytical report](analytics/phase_4_4_preprocessing_validation_report.md) · [Preprocessing decision](DECISIONS.md#dec-015--preprocessing-and-training-augmentation)
- [x] Approved the Phase 4.5 evaluation methodology and implemented the framework-independent evaluation modules, versioned configuration and synthetic tests. Static compilation under Python 3.12.16 and the exact-byte split manifest hash checks passed. [Evaluation methodology](analytics/phase_4_5_evaluation_methodology.md) · [Evaluation configuration](../configs/evaluation.json) · [Synthetic tests](../test_evaluation.py)

## Phase 4.1 findings

- The saved validation run scored **3,064 MRI slices from 233 decoded patient IDs** with **zero validation failures**. Slice-level median IoU was **0.9971**, median Dice was **0.9985**, and minimum IoU was **0.9727**. All slices exceeded the provisional **0.95 IoU diagnostic threshold**.
- All **15 slices at 256 × 256** came from a single patient with a pituitary tumor. That patient contributed zero 512 × 512 slices.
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

## Next pending task

- [ ] Manually run `.venv/bin/python -m unittest -v test_evaluation` from the repository root and review the results. Runtime verification is pending.
- [ ] Resolve any verification findings and obtain explicit approval to close Phase 4 and begin Phase 5 — Technical Architecture. Final working-cohort approval and resolution-related shortcut mitigation remain open methodological decisions. Secure backup completion is tracked separately above. [Evaluation methodology](analytics/phase_4_5_evaluation_methodology.md) · [Provisional roadmap](provisional_roadmap.md#4-experimental-methodology--current-stage) · [Open decisions](DECISIONS.md#open-phase-4-decisions)

## Pending decisions

- Final approval of the proposed full cohort
- Deep learning framework
- CNN backbone, SPP pyramid levels and pooling implementation
- Variable-size batching, minimum supported ROI dimensions, downsampling and Grad-CAM feature-map resolution
- Architecture feasibility for the three ROI margin candidates and a development-only selection criterion. B1 and B2 will share the selected margin. [ROI extraction decision](DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection)
- Mitigation of resolution-related shortcuts

## Working environment

- Python
- Jupyter Notebook
- Git and GitHub
- Codex
