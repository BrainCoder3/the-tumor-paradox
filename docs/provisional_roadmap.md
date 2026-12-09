# Our Provisional Roadmap

## 1. Problem comprehension

Define the problem, research questions, hypotheses and relevant concepts.

## 2. Scientific background

Study brain tumors, MRI, CNNs, shortcut learning and explainable AI.

## 3. Dataset selection and exploration

Investigate available datasets, tumor classes, patient identifiers and expert annotations.

## 4. Experimental methodology — Completed

The user approved Phase 4 within the validated scope on 2026-12-08. The approved methodology covers the full cohort, immutable patient partitions, native-dimension preprocessing, classification, patient aggregation, paired statistics, attribution and matched occlusion. The user manually ran the full regression suite and confirmed all 48 tests passed after the evaluation fixture correction. [Project state](PROJECT_STATE.md#current-phase) · [Verification record](analytics/phase_4_5_evaluation_methodology.md#manual-runtime-verification)

## 5. Technical architecture — Completed

The user approved the PyTorch design and formally closed Phase 5 on 2026-12-08. The implemented architecture uses a shared four-block CNN design with independent weights for A1–B2, AAP or average SPP at 1 × 1 and 2 × 2, native-shape batches and a common pre-pooling Grad-CAM target. Technical validation is complete within the evaluated scope, including local regression, development-only integrity and ROI feasibility, synthetic CUDA validation and effective batch size 16 on a Tesla T4. All three ROI margins remain eligible for Phase 6. [Phase 5 architecture and validation](analytics/phase_5_architecture_validation.md) · [Acceptance checklist](analytics/phase_5_architecture_validation.md#phase-5-acceptance-checklist)

Retain the smaller-image patient in independent test and keep all independent test images isolated from methodology and architecture selection. Account for native matrix size as a potential confounder and shortcut signal. [Resolution decision](DECISIONS.md#dec-020--resolution-and-independent-test-isolation)

## 6. Implementation and training — Current stage

The user approved and closed Phases 6.1 and 6.2.1 through 6.2.5. Phase 6.2.6 is active. The consolidated implementation audit and its targeted corrections await manual CPU verification. [Implementation validation report](analytics/phase_6_2_implementation_validation.md) · [Project state](PROJECT_STATE.md#current-phase)

| Phase | Status and scope |
|---|---|
| 6.1 — Common Training Protocol | Completed and approved on 2026-12-08 |
| 6.2 — Training Engine Implementation | Active, with the core engine approved and local persistence implemented |
| 6.3 — Real-Data Integration and Validation | Pending development-only integration, feasibility and recovery checks |
| 6.4 — ROI Margin Pilot Experiments | Pending six paired B1/B2 pilots with `fold_1` held out |
| 6.5 — ROI Margin Selection and Freezing | Pending verified pilot results and selection of one shared margin |
| 6.6 — Primary Experiments | Pending twenty runs and verified selected-checkpoint predictions |
| 6.7 — Development Results Analysis | Pending complete out-of-fold results across configurations |

### Phase 6.2 subdivisions

| Subdivision | Status |
|---|---|
| 6.2.1 — Protocol Documentation and Repository Inspection | Completed and approved |
| 6.2.2 — Configuration and Reproducibility | Completed and approved |
| 6.2.3 — Core Training and Validation Engine | Completed and approved |
| 6.2.4 — Checkpointing and Experiment Persistence | Approved and closed after 81 user-confirmed CPU tests |
| 6.2.5 — Experiment Runner and Execution Notebook | Approved and closed after 104 user-confirmed CPU tests |
| 6.2.6 — Synthetic Testing and Implementation Review | Active, audit documented and manual CPU verification pending |

Final full-development training and independent test evaluation follow the separately authorized procedure after the development experiments. [Final training policy](phase_6_1_training_protocol.md#5-final-full-development-training) · [Evaluation protocol](DECISIONS.md#dec-016--classification-evaluation-and-partition-protocol)

## 7. Explainable AI

Apply Grad-CAM and quantify spatial attribution against expert tumor annotations. Perform matched tumor and non-tumor occlusion on the trained whole-MRI models under the approved protocol. [Phase 4.5 methodology, §§5–6](analytics/phase_4_5_evaluation_methodology.md#5-grad-cam-and-tumor-attribution)

## 8. Results and scientific interpretation

Compare performance, analyze failures, investigate shortcuts and formulate conclusions.
