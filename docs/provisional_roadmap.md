# Our Provisional Roadmap

## 1. Problem comprehension

Define the problem, research questions, hypotheses and relevant concepts.

## 2. Scientific background

Study brain tumors, MRI, CNNs, shortcut learning and explainable AI.

## 3. Dataset selection and exploration

Investigate available datasets, tumor classes, patient identifiers and expert annotations.

## 4. Experimental methodology — Completed

The user approved Phase 4 within the validated scope on 2026-12-08. The approved methodology covers the full cohort, immutable patient partitions, native-dimension preprocessing, classification, patient aggregation, paired statistics, attribution and matched occlusion. The user manually ran the full regression suite and confirmed all 48 tests passed after the evaluation fixture correction. [Project state](PROJECT_STATE.md#current-phase) · [Verification record](analytics/phase_4_5_evaluation_methodology.md#manual-runtime-verification)

## 5. Technical architecture — Current stage

The user approved the PyTorch design on 2026-12-08. The implemented architecture uses a shared four-block CNN design with independent weights for A1–B2, AAP or average SPP at 1 × 1 and 2 × 2, native-shape batches and a common pre-pooling Grad-CAM target. Manual runtime validation and user approval of Phase 5 closure are pending. Carry all three ROI margins into development feasibility once an approved integrity check can support that work with independent test files closed. [Phase 5 architecture and validation](analytics/phase_5_architecture_validation.md) · [Open Phase 5 items](DECISIONS.md#open-phase-5-verification-and-decisions)

Retain the smaller-image patient in independent test and keep all independent test images isolated from methodology and architecture selection. Account for native matrix size as a potential confounder and shortcut signal. [Resolution decision](DECISIONS.md#dec-020--resolution-and-independent-test-isolation)

## 6. Implementation and training

After Phase 5 closure, use limited, paired development-fold pilots to select and freeze the common B1/B2 ROI margin under DEC-011. Develop and train the four primary configurations under comparable conditions after the required training policies are approved. [Approved margin-selection protocol](DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection)

## 7. Explainable AI

Apply Grad-CAM and quantify spatial attribution against expert tumor annotations. Perform matched tumor and non-tumor occlusion on the trained whole-MRI models under the approved protocol. [Phase 4.5 methodology, §§5–6](analytics/phase_4_5_evaluation_methodology.md#5-grad-cam-and-tumor-attribution)

## 8. Results and scientific interpretation

Compare performance, analyze failures, investigate shortcuts and formulate conclusions.
