# Project State

## Current phase

Phase 4 — Experimental Methodology is in progress.

The next active methodological stage is **4.3 — Dataset Splitting Strategy**.

## Completed

- [x] Phase 1 — Problem Definition
- [x] Phase 2 — Scientific Background
- [x] Phase 3 — Dataset Selection and Exploration. [Phase 3 Scientific Dataset Exploration Report](analytics/phase_3/phase-3-scientific-dataset-exploration-report.md)
- [x] Phase 4.1 — Dataset validation and interpretation completed. Final cohort approval is pending. [Phase 4.1 validation report](analytics/phase_4_1/report.md)
- [x] Phase 4.2 — Core experimental design completed. The four primary configurations and comparison conditions are recorded in the decision log. [Approved model comparison](DECISIONS.md#dec-010--whole-mri-and-tumor-roi-pooling-comparison)

## Phase 4.1 findings

- The saved validation run scored **3,064 MRI slices from 233 decoded patient IDs** with **zero validation failures**. Slice-level median IoU was **0.9971**, median Dice was **0.9985**, and minimum IoU was **0.9727**. All slices exceeded the provisional **0.95 IoU diagnostic threshold**.
- All **15 slices at 256 × 256** came from a single patient with a pituitary tumor. That patient contributed zero 512 × 512 slices.
- Contour–mask agreement establishes internal annotation consistency. Independent clinical accuracy would require an independent reference. The complete dataset remains the proposed primary cohort. [Phase 4.1 validation report](analytics/phase_4_1/report.md) · [Provisional cohort decision](DECISIONS.md#dec-003--cheng-brain-tumor-dataset)

## Next pending task

- [ ] Define the Phase 4.3 patient-level splitting strategy. All four primary configurations will use identical patient partitions with no patient overlap between training, validation and test sets. [Patient-level separation](DECISIONS.md#dec-002--patient-level-separation) · [Approved model comparison](DECISIONS.md#dec-010--whole-mri-and-tumor-roi-pooling-comparison)

## Pending decisions

- Final approval of the proposed full cohort
- Deep learning framework
- CNN backbone, SPP pyramid levels and pooling implementation
- Batching strategy for variable-size inputs and minimum supported ROI dimensions
- Candidate ROI margin percentages and optimization protocol. A common margin across AAP and SPP is proposed. [ROI extraction decision](DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection)
- Preprocessing methodology
- Patient-level splitting strategy
- Evaluation metrics
- Mitigation of resolution-related shortcuts

## Working environment

- Python
- Jupyter Notebook
- Git and GitHub
- Codex
