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

Choose the framework and shared CNN backbone and organize the project repository. Assess native whole MRI and variable ROI shapes, minimum supported dimensions through downsampling, variable-size batching, AAP and SPP implementation, SPP pyramid levels, and feasible Grad-CAM map resolution. Carry all three ROI margin candidates into feasibility assessment and defer the final common B1/B2 margin to development-only architecture and model selection. [Phase 5 decisions](DECISIONS.md#open-phase-5-decisions) · [ROI geometry evidence](analytics/phase_4_4_preprocessing_validation_report.md#7-roi-geometry-analysis)

Retain the smaller-image patient in independent test and keep all independent test images isolated from methodology and architecture selection. Account for native matrix size as a potential confounder and shortcut signal. [Resolution decision](DECISIONS.md#dec-020--resolution-and-independent-test-isolation)

## 6. Implementation and training

Develop and train our classification models under comparable conditions.

## 7. Explainable AI

Apply Grad-CAM and quantify spatial attribution against expert tumor annotations. Perform matched tumor and non-tumor occlusion on the trained whole-MRI models under the approved protocol. [Phase 4.5 methodology, §§5–6](analytics/phase_4_5_evaluation_methodology.md#5-grad-cam-and-tumor-attribution)

## 8. Results and scientific interpretation

Compare performance, analyze failures, investigate shortcuts and formulate conclusions.
