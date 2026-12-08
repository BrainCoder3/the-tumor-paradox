# Phase 4.5 — Evaluation Methodology and Evaluation Infrastructure

**Methodology approved on 2026-12-07.** At Phase 4 closure on 2026-12-08, the user confirmed successful manual runtime verification of the framework-independent implementation in the full synthetic regression suite. The model-dependent protocols below describe future experiments. [Verification record](#manual-runtime-verification) · [Decision log](../DECISIONS.md#dec-016--classification-evaluation-and-partition-protocol)

## 1. Scientific objectives

Measure classification performance on unseen patients, estimate how much performance changes when models receive an expert-guided tumor crop, and investigate where models attribute predictions and how they respond to controlled image perturbations. Use a shared CNN backbone, the same patient assignments and comparable training conditions across all four configurations. Phase 4.4 established preprocessing and native ROI coordinate checks within the development scope. The small and variable ROI shapes constrain future architecture design and the achievable resolution of Grad-CAM. [Problem definition](../phase_1_problem_definition.md) · [Preprocessing validation report](phase_4_4_preprocessing_validation_report.md) · [Experimental design](../DECISIONS.md#dec-010--whole-mri-and-tumor-roi-pooling-comparison)

| Configuration | Input | Pooling |
|---|---|---|
| A1 | Whole MRI | Adaptive Average Pooling (AAP) |
| A2 | Whole MRI | Spatial Pyramid Pooling (SPP) |
| B1 | Expert-guided, tumor-centered ROI | AAP |
| B2 | Expert-guided, tumor-centered ROI | SPP |

| Research hypothesis | Evaluation evidence |
|---|---|
| H1 and optional H5, shortcut and contextual learning | Compare tumor occlusion with matched non-tumor occlusion on the same patients. Retained performance motivates follow-up about tumor-associated signals, anatomical context and acquisition or annotation effects. |
| H2, tumor localization | Estimate the paired B1 − A1 and B2 − A2 patient Macro F1 differences and their uncertainty. The ROI condition assumes expert localization is supplied. |
| H3 and H4, reliability and explainability | Examine performance, class-specific errors, spatial attribution and occlusion sensitivity together. Evaluate correct and incorrect predictions separately for spatial attribution. |
| Proposed H6, spatial representation | Compare SPP with AAP within each representation. Account for classification-head capacity and the resolution of the feature maps when interpreting differences. |

[Research hypotheses](../phase_1_problem_definition.md#3-research-hypotheses) · [Proposed H6](../DECISIONS.md#dec-012--h6-on-spatial-feature-representation)

## 2. Classification metrics and patient aggregation

| Output | Use |
|---|---|
| Patient Macro F1 | Primary metric |
| Patient accuracy, slice Macro F1, slice accuracy | Secondary metrics |
| Class precision, recall and F1 | Class-specific results at each granularity, with class support for interpretation |
| Confusion matrices | True class on rows, predicted class on columns. Report absolute counts and row-normalized percentages at each granularity. |
| Mean cross-entropy | Training and validation monitoring, calculated from raw slice logits and reduced as an unweighted mean over slices. |

Use the authoritative class mapping in ascending MATLAB-label order. Model indices 0, 1 and 2 correspond to MATLAB labels 1, 2 and 3. Probability columns and all class-specific outputs use this order. A zero denominator gives 0 for the affected precision, recall or F1. Macro F1 always averages the three class F1 values, including any zero assigned to an absent class. Confusion rows without true examples contain zero percentages. Evaluation of an empty population raises an error. [Class mapping](../../src/data/loader.py) · [Preprocessing model-label convention](../../src/data/pipeline.py)

For a patient $p$ with $n_p$ available slices, let $q_{p,i,c}$ be the predicted probability of class $c$ for slice $i$:

$$
\bar q_{p,c} = \frac{1}{n_p}\sum_{i=1}^{n_p} q_{p,i,c},
\qquad
\hat y_p = \operatorname*{arg\,max}_c \bar q_{p,c}.
$$

Average the probabilities from every expected slice and count the patient once. Exact ties select the first class in the authoritative order, for both slice and patient argmax. Each probability vector must have three finite real values in $[0,1]$ that sum to 1 within an absolute tolerance of $10^{-6}$. Accepted vectors are preserved as supplied. Verify exact manifest coverage, unique sample IDs, the supplied argmax, consistent class and fold within patients, and matching patient, class and partition metadata.

## 3. Development cross-validation and independent testing

Reuse the immutable Phase 4.3 manifests. The development cohort has 186 patients and 2,445 slices across five accepted validation folds. The isolated independent cohort has 47 patients and 619 slices. For each development iteration, train on four folds and predict only the remaining fold. Assign each prediction the identifier of the fold held out for its producing model. Validate it against the sample's accepted fold and require exactly one out-of-fold prediction for each development slice for each configuration. Prediction metadata checks cannot establish which patients were used for training. Future run records must establish that independently. [Authoritative split decision](../DECISIONS.md#dec-013--patient-level-splitting-and-accepted-manifests) · [Split verification report](phase_4_3/report.md)

Keep all 233 patients and 3,064 slices in the accepted partitions, preserving native dimensions. All 15 images at 256 × 256 belong to one patient with a pituitary tumor in independent test. Every development slice is 512 × 512. Image matrix size is a potential confounder and shortcut signal, and any smaller-image result is inseparable from the characteristics of that one patient in this split. Keep independent test images outside methodology and architecture selection. Assess architecture feasibility using development ROI dimensions and defer the shared B1/B2 margin to development-only architecture and model selection. [Resolution decision](../DECISIONS.md#dec-020--resolution-and-independent-test-isolation) · [ROI margin decision](../DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection)

```mermaid
flowchart LR
    D["Verified development folds"] --> V["One validation prediction per slice"]
    V --> F["Per-fold slice and patient metrics"]
    F --> S["Fold mean and sample standard deviation"]
    V --> P["Pool all development predictions"]
    P --> M["Pooled slice metrics"]
    P --> A["Mean probabilities within patient"]
    A --> N["Pooled patient metrics and paired comparisons"]
```

Report individual fold results, per-class results and confusion matrices. Summarize scalar fold metrics with the unweighted mean and sample standard deviation ($n-1$ denominator). Recompute pooled Macro F1 and the other pooled metrics from the complete out-of-fold predictions at each granularity. When model training exists, include epoch-wise training and validation loss and performance curves. All model selection, ROI margin selection, early stopping and hyperparameter decisions use development data. The cross-validation estimates used for those choices can be optimistic. Folds share training patients, so fold variability is descriptive.

For the authorized independent test stage, finalize architecture, the shared B1/B2 ROI margin and training settings on development data. Establish a training-duration and checkpoint-selection policy there. Train each final configuration on the complete development cohort, freeze all four, and evaluate each once on the same independent test patients with the predeclared analysis. Report the results without test-driven tuning. Verify the immutable dataset and split baseline before training and final evaluation. Independent testing here measures generalization to held-out patients in the same dataset. [Dataset integrity decision](../DECISIONS.md#dec-014--dataset-integrity-and-reproducible-execution)

## 4. Paired comparisons and uncertainty

| Patient Macro F1 contrast | Interpretation |
|---|---|
| B1 − A1 | Principal localization comparison under AAP |
| B2 − A2 | Principal localization comparison under SPP |
| A2 − A1 | Pooling comparison on whole MRI |
| B2 − B1 | Pooling comparison on tumor-centered ROI |
| (B2 − A2) − (B1 − A1) | Descriptive change in the localization effect across pooling strategies |

Report parameter counts and computational costs when the models exist. Differences involving pooling may reflect differences in classification-head capacity under the approved natural-head design. [Controlled model comparison](../DECISIONS.md#dec-010--whole-mri-and-tumor-roi-pooling-comparison)

Align patient predictions on the authoritative identifiers and ground-truth labels for one cohort. Require the same patients and expected slices for all models. Make 5,000 bootstrap resamples with NumPy PCG64 and seed 42. For each true tumor class, draw its observed number of patients with replacement. Reuse every draw across all models and contrasts, retaining each repeated patient draw. Calculate patient Macro F1 and the contrasts on each resample. Report the full-cohort estimates and marginal 95% percentile intervals using the 2.5th and 97.5th percentiles with linear interpolation.

Intervals quantify patient-sampling uncertainty conditional on the trained models and the observed class counts. For development out-of-fold comparisons they are conditional on the fitted fold models and omit variability from retraining and selecting configurations. They do not capture all training-seed variability or provide simultaneous multiplicity-adjusted coverage. The 47-patient independent cohort limits precision, especially within classes. Describe the interaction contrast as exploratory and avoid treating these intervals alone as confirmatory tests.

## 5. Grad-CAM and tumor attribution

In Phase 7, use comparable convolutional layers in the shared backbone for Grad-CAM. Standardize quantitative analysis on the ground-truth class. Report correct and incorrect slice predictions separately and inspect predicted-class explanations for incorrect predictions. Bring heatmaps to the native input dimensions and map ROI explanations back to original MRI coordinates using the existing crop metadata. Use the expert tumor mask as the reference. Evaluate a native crop directly with aligned arrays or use an explicit footprint when it is placed in the full frame. Pixels outside the footprint have no observed attribution. [Explainability decision](../DECISIONS.md#dec-004--explainability) · [ROI coordinate validation](phase_4_4_preprocessing_validation_report.md#9-controlled-experimental-comparisons)

For a non-negative heatmap $H$, expert tumor mask $M$ and visible input pixel domain $\Omega$:

$$
\mathrm{TAR} = \frac{\sum_{x \in M \cap \Omega} H(x)}{\sum_{x \in \Omega} H(x)},
\qquad
f_M = \frac{|M \cap \Omega|}{|\Omega|},
\qquad
\mathrm{AE} = \frac{\mathrm{TAR}}{f_M}.
$$

TAR is the fraction of visible heatmap activation within the tumor. AE compares TAR with the uniform spatial baseline for the visible input. Values above, equal to or below 1 indicate attribution above, at or below that baseline, respectively. Use the complete native image for whole MRI and the actual crop footprint for ROI. Normalization by visible tumor area addresses one geometric difference. Context, annotation-dependent framing, spatial resolution and the model's learned representation can still differ. Grad-CAM describes attribution and cannot establish causal reliance. IoU and Dice from earlier background discussion remain optional. [Phase 2 explainability background](../phase_2_scientific_background_README.md#25--explainable-ai-and-grad-cam)

Use aligned two-dimensional arrays, binary masks and finite non-negative heatmap values within the visible domain. Record invalid results by reason, including missing or malformed maps, shape mismatch, empty visible tumor or domain, nonfinite or negative visible attribution, and zero visible attribution. Require a result or explicit failure for each expected slice. For each model and correctness stratum, report valid and invalid slice counts and reasons, and valid and invalid patient counts. Compute means across valid slices within each patient, then give each patient with a defined value equal weight. Report the number of invalid slices even for patients who retain some valid slices.

## 6. Controlled tumor occlusion

During Phase 7, use frozen A1 and A2 weights and run the same eligible slice population under three conditions:

1. Original normalized whole MRI.
2. MRI with normalized intensities occluded in the annotated tumor region.
3. MRI with the same operator applied to a deterministic, area-matched non-tumor region within valid foreground and outside the mask. Match shape where feasible.

Define and freeze the exact operator and deterministic matching algorithm using development data before independent testing. Apply the operator after normalization and retain native image sizes. Document unmatched slices and report exclusions by class and patient. Use the same eligible slices for all three conditions for each paired analysis. Compare changes in patient accuracy, patient Macro F1 and true-class probability. Derive each patient probability by averaging over their eligible slices, then compare conditions on the same patients. Include the tumor-versus-control contrast alongside each perturbation's change from the original condition.

Artificial boundaries and distribution shift may influence the prediction. Occlusion can leave tumor shape or location cues, anatomical context and other tumor-associated information. Preserved classification after occlusion is therefore insufficient to establish shortcut learning. The experiment uses the two existing whole-MRI models. [Complementary experiment history](../DECISIONS.md#dec-005--complementary-experiments) · [Approved occlusion protocol](../DECISIONS.md#dec-019--controlled-occlusion-of-frozen-whole-mri-models)

## 7. Software and prediction contracts

| Module | Entry points and responsibilities |
|---|---|
| `config.py` | `load_evaluation_config` validates the versioned JSON and hashes its exact bytes. |
| `metrics.py` | `classification_metrics` returns scalar and class-specific metrics and both confusion matrices. `mean_cross_entropy` computes monitoring loss from raw logits. |
| `aggregation.py` | `validate_slice_predictions` checks exact expected coverage and metadata. `aggregate_patients` produces deterministic probability means and retains contributing IDs. |
| `cross_validation.py` | `evaluate_oof` accepts one model's slice records and the existing verified `Partitions`. It returns fold results, fold summaries, pooled metrics and aligned slice and patient predictions. |
| `statistics.py` | `compare_models` takes patient predictions by model and authoritative slice memberships for the same cohort. It returns observed Macro F1 and marginal intervals per model and configured contrast. |
| `attribution.py` | `attribution_metrics` scores a precomputed aligned map. `summarize_attribution` accounts for every expected slice and reports patient-first summaries and failure counts for one model. Derive the correctness flag from the matching validated slice prediction. |

[Evaluation package](../../src/evaluation/) · [Evaluation configuration](../../configs/evaluation.json) · [Verified partition loader](../../src/data/splits.py)

The in-memory `SlicePrediction` contract is framework-independent:

| Field | Requirement |
|---|---|
| `sample_id` | Exact project-relative POSIX path from the slice manifest. |
| `patient_id` | Exact manifest string, preserving leading zeros. |
| `true_class`, `predicted_class` | Zero-based integer model indices. The true class must match the manifest, and the predicted class must match the declared argmax rule. |
| `probabilities` | One real-valued vector in authoritative class order, subject to the normalization checks in §2. |
| `model` | One of A1, A2, B1 or B2. |
| `split`, `fold` | `development` and the accepted validation fold ID for out-of-fold predictions. The future held-out contract uses `test` and a null fold. |

Each derived patient record retains its identifier, model, true and predicted classes, mean probabilities, split, fold and ordered source sample IDs. The caller supplies data proven to match the authoritative partitions through the existing verification workflow. The evaluation package operates on records and arrays in memory. Future persistence and report generation will build on this contract.

## 8. Reproducibility, status and deferred work

For every future prediction and result artifact, record its dataset content SHA-256, accepted split candidate fingerprint and manifest hashes, preprocessing configuration SHA-256, evaluation configuration SHA-256, Git commit ID, experiment seed, complete training configuration and relevant environment versions. Record the bootstrap method, resample count, confidence level and seed with paired results. The split inventory metadata hash and the complete MRI-content hash have different scopes. The evaluation configuration hash reflects the exact JSON bytes. [Integrity baseline and workflow](../DECISIONS.md#dec-014--dataset-integrity-and-reproducible-execution) · [Evaluation configuration](../../configs/evaluation.json)

### Manual runtime verification

On 2026-12-08 the user confirmed that all 48 tests passed in the full manual regression run following the evaluation fixture correction.

| Suite | Tests passed |
|---|---:|
| Dataset integrity | 10 |
| Preprocessing | 19 |
| Evaluation | 19 |
| **Total** | **48** |

The original `test_invalid_probabilities_and_disagreeing_argmax` fixture derived `predicted_class=1` from `(0.49, 0.51, 0)`. The failing subtest replaced only the probabilities with `(0, 1, 0)`, a valid normalized vector that also has argmax `1`. The validator correctly accepted that record. The corrected test gives the valid vector an explicit `predicted_class=0` and asserts the specific argmax error. The malformed-probability cases retain their rejection assertions. The correction is confined to the test fixture. [Corrected synthetic test](../../test_evaluation.py) · [Prediction validator](../../src/evaluation/aggregation.py)

Phase 4 is complete within the validated methodology and implementation scope. Phase 5 takes up technical architecture and native-shape feasibility. Training, inference, checkpoint selection, training visualization, model-dependent Grad-CAM, actual occlusion, independent test evaluation and model performance reporting remain future work. [Project state](../PROJECT_STATE.md#next-pending-task)
