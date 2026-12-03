# Project State

## Current phase

Phase 4 — Experimental Methodology is in progress.

The next scientific discussion is **Phase 4.4.1 — MRI Intensity Normalization**, within Phase 4.4 — Image Preprocessing and Input Construction.

## Completed

- [x] Phase 1 — Problem Definition
- [x] Phase 2 — Scientific Background
- [x] Phase 3 — Dataset Selection and Exploration. [Phase 3 Scientific Dataset Exploration Report](analytics/phase_3/phase-3-scientific-dataset-exploration-report.md)
- [x] Phase 4.1 — Dataset validation and interpretation completed. Final cohort approval is pending. [Phase 4.1 validation report](analytics/phase_4_1/report.md)
- [x] Phase 4.2 — Core experimental design completed. The four primary configurations and comparison conditions are recorded in the decision log. [Approved model comparison](DECISIONS.md#dec-010--whole-mri-and-tumor-roi-pooling-comparison)
- [x] Phase 4.3 — Dataset splitting completed. The accepted export covers 186 development patients in five folds and 47 independent test patients. Manifest fingerprints, cohort coverage, and patient isolation were verified. The development-fold allocation is feasible, with the slice-balance optima unproven. [Phase 4.3 analytical report](analytics/phase_4_3/report.md) · [Accepted splitting decision](DECISIONS.md#dec-013--patient-level-splitting-and-accepted-manifests)
- [x] Implemented the reusable dataset integrity utility. The user manually ran all 10 synthetic tests and reported that all passed. [`dataset_integrity.py`](../dataset_integrity.py) · [`test_dataset_integrity.py`](../test_dataset_integrity.py)
- [x] Created the real integrity baseline for 3,064 MRI files from 233 patients. The saved dataset content SHA-256 is `5aa7dfce802eeead68878fe6fd2bec7824652bcb1a9c5209789ec5d0b29e9d01`. [`Data/dataset_integrity.json`](../Data/dataset_integrity.json)

## Phase 4.1 findings

- The saved validation run scored **3,064 MRI slices from 233 decoded patient IDs** with **zero validation failures**. Slice-level median IoU was **0.9971**, median Dice was **0.9985**, and minimum IoU was **0.9727**. All slices exceeded the provisional **0.95 IoU diagnostic threshold**.
- All **15 slices at 256 × 256** came from a single patient with a pituitary tumor. That patient contributed zero 512 × 512 slices.
- Contour–mask agreement establishes internal annotation consistency. Independent clinical accuracy would require an independent reference. Phase 4.3 used the complete validated working cohort. [Phase 4.1 validation report](analytics/phase_4_1/report.md) · [Dataset selection decision](DECISIONS.md#dec-003--cheng-brain-tumor-dataset)

## Authoritative dataset and split manifests

Use the accepted local files for all future patient, slice, and development-fold assignments, and use the content baseline to verify the original MATLAB files and all three split manifests. These files are Git-ignored. [Patient assignments](../Data/patient_splits.csv) · [Slice assignments](../Data/slice_splits.csv) · [Accepted split configuration](../Data/split_config.json) · [Integrity baseline](../Data/dataset_integrity.json) · [Dataset integrity decision](DECISIONS.md#dec-014--dataset-integrity-and-reproducible-execution)

- [ ] Real dataset verification against the saved baseline is pending. A successful post-creation verification run has yet to be documented.
- [ ] Secure backup of the original dataset and authoritative manifests is approved. Backup completion is unverified.

## Next pending task

- [ ] Discuss MRI intensity normalization for whole-MRI and tumor-ROI inputs using the accepted Phase 4.3 assignments. [Accepted splitting decision](DECISIONS.md#dec-013--patient-level-splitting-and-accepted-manifests) · [ROI extraction decision](DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection)

## Pending decisions

- Final approval of the proposed full cohort
- Deep learning framework
- CNN backbone, SPP pyramid levels and pooling implementation
- Batching strategy for variable-size inputs and minimum supported ROI dimensions
- Candidate ROI margin percentages and optimization protocol. A common margin across AAP and SPP is proposed. [ROI extraction decision](DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection)
- Preprocessing methodology
- Evaluation metrics
- Mitigation of resolution-related shortcuts

## Working environment

- Python
- Jupyter Notebook
- Git and GitHub
- Codex
