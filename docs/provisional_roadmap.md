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

The user approved the PyTorch design on 2026-12-08. The implemented architecture uses a shared four-block CNN design with independent weights for A1–B2, AAP or average SPP at 1 × 1 and 2 × 2, native-shape batches and a common pre-pooling Grad-CAM target. Technical validation is complete within the evaluated scope, including local regression, development-only integrity and ROI feasibility, synthetic CUDA validation and effective batch size 16 on a Tesla T4. All three ROI margins remain eligible for Phase 6. Scientific documentation is ready for formal user approval of Phase 5 closure. [Phase 5 architecture and validation](analytics/phase_5_architecture_validation.md) · [Acceptance checklist](analytics/phase_5_architecture_validation.md#phase-5-acceptance-checklist)

Retain the smaller-image patient in independent test and keep all independent test images isolated from methodology and architecture selection. Account for native matrix size as a potential confounder and shortcut signal. [Resolution decision](DECISIONS.md#dec-020--resolution-and-independent-test-isolation)

## 6. Implementation and training — Pending approval to transition

After formal Phase 5 closure and explicit transition approval, Phase 6 has these objectives.

1. Define the training loop and policies for pilot budget, optimizer, learning rate, scheduling and checkpoint selection. Verify the initial effective batch size of 16 under real development training conditions.
2. Run limited, paired B1/B2 pilots on the four accepted development training folds with `fold_1` held out for validation. Select and freeze the common ROI margin under DEC-011.
3. Train and evaluate the four primary configurations under comparable conditions and the approved patient-level development protocol. Reserve independent test for the approved final evaluation procedure. [Margin-selection protocol](DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection) · [Evaluation protocol](DECISIONS.md#dec-016--classification-evaluation-and-partition-protocol)

## 7. Explainable AI

Apply Grad-CAM and quantify spatial attribution against expert tumor annotations. Perform matched tumor and non-tumor occlusion on the trained whole-MRI models under the approved protocol. [Phase 4.5 methodology, §§5–6](analytics/phase_4_5_evaluation_methodology.md#5-grad-cam-and-tumor-attribution)

## 8. Results and scientific interpretation

Compare performance, analyze failures, investigate shortcuts and formulate conclusions.
