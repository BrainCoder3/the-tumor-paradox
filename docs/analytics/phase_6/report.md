# The Tumor Paradox — Training, independent testing, and final interpretation

## Executive summary

The campaign completed **34 training runs** and evaluated all four frozen models on **47 held-out patients and 619 slices**. B1, which uses an expert-mask-guided tumor crop with global average pooling, achieved the highest patient-level Macro F1 in both five-fold development cross-validation (**96.64%**) and independent testing (**97.66%**, 46 of 47 patients correct). A2, a whole-MRI model with spatial pyramid pooling, led the independent slice-level results (**97.48% Macro F1**, 604 of 619 slices correct). [Kaggle training and test outputs](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

**Tumor localization helped patient classification on the development cohort. Its benefit was inconclusive on the held-out cohort.** On the test set, B1 gained **1.47 percentage points** over its matched whole-MRI comparator A1 (95% interval **−5.02 to +9.09**), while B2 changed by **−0.50 points** relative to A2 (**−5.79 to +5.28**). These predictions establish what the four models achieved with the tumor visible. Whether either whole-MRI model can remain correct after the tumor is hidden, or is relying on a shortcut, remains open. [Research questions](../../phase_1_problem_definition.md) · [Kaggle test comparison](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

## 1. Models, cohorts, and metrics

| Model | Input | Pooling before classification | Parameters |
|---|---|---|---:|
| A1 | Whole MRI slice | Global adaptive average, 1×1 | 294,099 |
| A2 | Whole MRI slice | Average spatial pyramid, 1×1 and 2×2 | 295,635 |
| B1 | Expert-mask-guided rectangular tumor crop, 20% margin per side | Global adaptive average, 1×1 | 294,099 |
| B2 | Expert-mask-guided rectangular tumor crop, 20% margin per side | Average spatial pyramid, 1×1 and 2×2 | 295,635 |

| Partition | Patients | Slices | Use |
|---|---:|---:|---|
| Development | 186 | 2,445 | ROI margin selection, five patient-disjoint folds, then training of the four final models |
| Independent test | 47 | 619 | Evaluation of the four frozen final models |
| Total | 233 | 3,064 | Accepted Cheng brain tumor MRI cohort |

Patient predictions use the mean of all eligible slice probabilities for each patient, followed by the highest-probability class. Each patient contributes one prediction to the primary metric. Macro F1 averages the F1 scores of meningioma, glioma, and pituitary tumor equally. Slice metrics count each slice individually. Loss is mean slice cross-entropy, where lower values are better. The crop uses expert masks for localization and includes neighboring tissue. Both input conditions contain the tumor. [Architecture validation](../phase_5_architecture_validation.md) · [Evaluation methodology](../phase_4_5_evaluation_methodology.md) · [Training protocol](../../phase_6_1_training_protocol.md)

## 2. Training campaign

| Stage | Verified runs | Completed epochs | Outcome |
|---|---:|---:|---|
| Technical integration | 4 / 4 | 8 | Two epochs each. The existing A1 attempt was recovered and completed, and ROI feasibility checks passed. |
| ROI margin pilots | 6 / 6 | 90 | Both ROI models ran for 15 epochs at each candidate margin. The exact tie selected 20%. |
| Primary cross-validation | 20 / 20 | 444 | Four configurations across five folds. Seventeen runs stopped before epoch 30 and three reached it. |
| Final training | 4 / 4 | 60 | Four fresh models trained for 15 epochs on the complete development cohort. All four checkpoints were verified and backed up. |
| **Total** | **34 / 34** | **602** | Includes completed epochs only. |

The approved training protocol used seed 42, AdamW, cosine learning-rate scheduling, and slice cross-entropy. The 20 primary runs used a maximum of 30 epochs with a cosine horizon of 30. Early stopping was permitted once 20 epochs had completed, with patience 10 measured by strict patient-level Macro F1 improvement. Checkpoint selection first maximized patient Macro F1, then minimized validation slice cross-entropy at equal F1, then favored the earlier epoch at an exact tie. The median of the 20 selected epochs was **14.5**, so all four final runs used **15 fixed epochs** and a cosine horizon of 15. [Training protocol](../../phase_6_1_training_protocol.md) · [Kaggle campaign ledger](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

### Integration

Each row reports the epoch-2 validation result on development fold 1. The original Colab status recorded that A1's first committed epoch took 76.5 seconds and recorded 73.68% patient accuracy and 74.52% patient Macro F1. The table shows its completed two-epoch result.

| Model | Train loss, epoch 1 → 2 | Val. loss | Patient acc. | Patient Macro F1 | Slice acc. | Slice Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 0.9008 → 0.5996 | 0.7988 | 73.68% | 75.27% | 62.60% | 64.02% |
| A2 | 0.8181 → 0.5379 | 0.6764 | 73.68% | 74.52% | 65.20% | 65.23% |
| B1 | 0.7220 → 0.4212 | 0.3639 | 92.11% | 91.55% | 87.20% | 85.80% |
| B2 | 0.5572 → 0.3031 | 0.3007 | 94.74% | 94.19% | 90.20% | 89.40% |

The integration scores are feasibility diagnostics from one fold and two epochs. [Integration protocol](../../phase_6_3_integration_protocol.md) · [Kaggle campaign ledger](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

### ROI margin selection

The two models at each margin scored **94.191919…%** patient Macro F1 at epoch 15 on fold 1. All three pair means were exactly equal, so the approved smaller-feasible-margin rule selected **20%** for both B1 and B2. B2 at 40% had the highest pilot slice Macro F1, while the selection rule used patient Macro F1. The pilot tie records equal measured scores on this fold. [ROI decision](../../DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection) · [Kaggle pilot results and approval](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

| Model | Margin | Train loss, epoch 1 → 15 | Val. loss | Patient acc. | Patient Macro F1 | Slice acc. | Slice Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1 | 20% | 0.6693 → 0.1025 | 0.2768 | 94.74% | 94.19% | 90.40% | 89.49% |
| B2 | 20% | 0.5061 → 0.0252 | 0.2909 | 94.74% | 94.19% | 90.00% | 89.05% |
| B1 | 30% | 0.6664 → 0.1050 | 0.2825 | 94.74% | 94.19% | 91.60% | 90.82% |
| B2 | 30% | 0.5344 → 0.0217 | 0.2714 | 94.74% | 94.19% | 91.40% | 90.65% |
| B1 | 40% | 0.7220 → 0.1173 | 0.2585 | 94.74% | 94.19% | 90.80% | 89.94% |
| B2 | 40% | 0.5572 → 0.0289 | 0.2514 | 94.74% | 94.19% | 92.60% | 91.93% |

### Primary cross-validation run ledger

Training loss starts at epoch 1 and ends at the last completed epoch. Validation loss and scores are from the selected checkpoint, which may precede the last epoch. Epoch histories are retained in the campaign's archived reports. [Kaggle run reports](https://www.kaggle.com/datasets/touateoussama/tp-p6-v1-reports) · [Kaggle campaign output](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

| Fold | Model | Epochs completed | Epoch selected | Train loss, first → last | Val. loss | Patient acc. | Patient Macro F1 | Slice acc. | Slice Macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | A1 | 20 | 2 | 0.9008 → 0.1044 | 0.8244 | 76.32% | 77.36% | 65.80% | 66.64% |
| 1 | A2 | 20 | 18 | 0.8181 → 0.0800 | 0.5304 | 76.32% | 77.14% | 72.40% | 73.68% |
| 1 | B1 | 20 | 4 | 0.6693 → 0.0687 | 0.2825 | 97.37% | 97.08% | 90.00% | 88.95% |
| 1 | B2 | 23 | 14 | 0.5061 → 0.0043 | 0.3113 | 97.37% | 97.08% | 90.20% | 89.21% |
| 2 | A1 | 20 | 13 | 1.0377 → 0.2096 | 0.1035 | 91.89% | 92.55% | 97.74% | 97.61% |
| 2 | A2 | 30 | 29 | 1.0014 → 0.0874 | 0.0925 | 94.59% | 95.05% | 96.50% | 96.14% |
| 2 | B1 | 20 | 18 | 0.7019 → 0.0618 | 0.2717 | 100.00% | 100.00% | 91.77% | 91.13% |
| 2 | B2 | 20 | 16 | 0.6062 → 0.0104 | 0.3123 | 97.30% | 97.08% | 89.09% | 87.37% |
| 3 | A1 | 20 | 19 | 0.8989 → 0.1755 | 0.1241 | 91.89% | 92.55% | 94.87% | 94.78% |
| 3 | A2 | 20 | 18 | 0.8350 → 0.1511 | 0.1312 | 91.89% | 92.55% | 95.48% | 95.34% |
| 3 | B1 | 20 | 8 | 0.6668 → 0.0480 | 0.3253 | 94.59% | 94.10% | 88.50% | 87.10% |
| 3 | B2 | 21 | 11 | 0.4935 → 0.0116 | 0.3942 | 91.89% | 91.73% | 87.89% | 86.55% |
| 4 | A1 | 30 | 24 | 1.0410 → 0.1136 | 0.1798 | 97.30% | 97.53% | 91.98% | 91.63% |
| 4 | A2 | 24 | 14 | 0.9864 → 0.0835 | 0.3056 | 86.49% | 87.11% | 89.30% | 89.35% |
| 4 | B1 | 30 | 22 | 0.6934 → 0.0365 | 0.2885 | 94.59% | 94.49% | 90.12% | 88.61% |
| 4 | B2 | 20 | 3 | 0.5706 → 0.0130 | 0.3091 | 94.59% | 94.10% | 89.30% | 87.85% |
| 5 | A1 | 20 | 15 | 0.8789 → 0.2186 | 0.1317 | 91.89% | 92.59% | 98.15% | 98.11% |
| 5 | A2 | 20 | 3 | 0.9247 → 0.1889 | 0.3204 | 94.59% | 95.05% | 95.68% | 95.88% |
| 5 | B1 | 26 | 19 | 0.6261 → 0.0253 | 0.2459 | 97.30% | 97.52% | 91.56% | 90.13% |
| 5 | B2 | 20 | 2 | 0.6140 → 0.0099 | 0.3025 | 94.59% | 95.00% | 89.71% | 87.94% |

### Final full-development training

All four frozen checkpoints come from `attempt_001`, epoch 15, with final-epoch selection. This stage trained on every development patient, so it has training loss and no validation loss. The held-out evaluation in §3 supplies the first independent performance estimates for these exact weights. [Final-training protocol](../../phase_6_1_training_protocol.md#5-final-full-development-training) · [Kaggle checkpoint verification](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

| Model | Final run | Epochs | Train loss epoch 1 | Train loss epoch 15 |
|---|---|---:|---:|---:|
| A1 | `final_A1_s42` | 15 | 0.8256 | 0.1989 |
| A2 | `final_A2_s42` | 15 | 0.8136 | 0.1794 |
| B1 | `final_B1_s42` | 15 | 0.6831 | 0.0781 |
| B2 | `final_B2_s42` | 15 | 0.4972 | 0.0252 |

## 3. Development cross-validation versus independent testing

### Development cross-validation

The pooled scores use one out-of-fold prediction for each development slice and patient for each configuration. The second table summarizes the five separate folds using a mean and sample standard deviation. [Evaluation methodology](../phase_4_5_evaluation_methodology.md) · [Kaggle cross-validation summary](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

| Model | Patient acc. | Patient Macro F1 | Patient Macro F1 95% interval | Slice acc. | Slice Macro F1 |
|---|---:|---:|---:|---:|---:|
| A1 | 89.78% | 90.57% | 86.50%–94.11% | 89.57% | 89.60% |
| A2 | 88.71% | 89.53% | 85.34%–93.12% | 89.78% | **89.75%** |
| B1 | **96.77%** | **96.64%** | 93.77%–98.92% | **90.39%** | 89.17% |
| B2 | 95.16% | 94.98% | 91.62%–97.84% | 89.24% | 87.76% |

| Model | Fold patient acc., mean ± SD (%) | Fold patient Macro F1, mean ± SD (%) | Fold slice acc., mean ± SD (%) | Fold slice Macro F1, mean ± SD (%) |
|---|---:|---:|---:|---:|
| A1 | 89.86 ± 7.92 | 90.52 ± 7.66 | 89.71 ± 13.59 | 89.75 ± 13.18 |
| A2 | 88.78 ± 7.71 | 89.38 ± 7.57 | 89.87 ± 10.18 | 90.08 ± 9.58 |
| B1 | 96.77 ± 2.27 | 96.64 ± 2.42 | 90.39 ± 1.33 | 89.19 ± 1.53 |
| B2 | 95.15 ± 2.28 | 95.00 ± 2.24 | 89.24 ± 0.87 | 87.79 ± 0.97 |

### Independent test

| Model | Correct patients | Patient acc. | Patient Macro F1 | Patient Macro F1 95% interval | Correct slices | Slice acc. | Slice Macro F1 | Slice loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 45 / 47 | 95.74% | 96.19% | 90.44%–100.00% | 603 / 619 | 97.42% | 97.33% | 0.1362 |
| A2 | 45 / 47 | 95.74% | 96.19% | 90.44%–100.00% | **604 / 619** | **97.58%** | **97.48%** | **0.1270** |
| B1 | **46 / 47** | **97.87%** | **97.66%** | 93.07%–100.00% | 566 / 619 | 91.44% | 90.59% | 0.2726 |
| B2 | 45 / 47 | 95.74% | 95.68% | 88.79%–100.00% | 579 / 619 | 93.54% | 93.00% | 0.2086 |

Test scores came from a single evaluation of the verified frozen checkpoints on Kaggle. The saved results include patient and slice metrics for all four models and preserve the authoritative split. [Kaggle independent evaluation](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

### Test minus pooled cross-validation

Values below are percentage-point changes calculated before rounding. All four final models scored higher on the held-out cohort on these metrics. The cohorts differ and the final models were refit on more patients with a different epoch schedule. The changes describe the observed scores across those evaluations. The matched contrasts within each cohort provide the comparison of ROI and whole-MRI performance. [Final-training protocol](../../phase_6_1_training_protocol.md#5-final-full-development-training) · [Kaggle evaluation outputs](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

| Model | Δ patient acc. | Δ patient Macro F1 | Δ slice acc. | Δ slice Macro F1 |
|---|---:|---:|---:|---:|
| A1 | +5.96 | +5.62 | +7.84 | +7.73 |
| A2 | +7.04 | +6.66 | +7.80 | +7.73 |
| B1 | +1.10 | +1.01 | +1.05 | +1.42 |
| B2 | +0.58 | +0.70 | +4.29 | +5.23 |

### Paired patient-level Macro F1 contrasts

Each cohort uses 5,000 shared class-stratified patient bootstrap draws with seed 42. The intervals are marginal 95% percentile intervals conditional on the fitted models. There is no adjustment for multiple comparisons, and the difference between localization effects is descriptive. All changes and intervals below are in percentage points. [Paired evaluation decision](../../DECISIONS.md#dec-017--paired-comparisons-and-patient-bootstrap) · [Kaggle paired results](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

| Contrast | Development CV | 95% interval | Independent test | 95% interval |
|---|---:|---:|---:|---:|
| Localization with global pooling, B1 − A1 | **+6.08** | **[+1.71, +10.64]** | **+1.47** | **[−5.02, +9.09]** |
| Localization with pyramid pooling, B2 − A2 | **+5.45** | **[+0.70, +10.58]** | **−0.50** | **[−5.79, +5.28]** |
| Pyramid pooling on whole MRI, A2 − A1 | −1.04 | [−3.86, +1.69] | 0.00 | [0.00, 0.00] |
| Pyramid pooling on ROI, B2 − B1 | −1.66 | [−4.12, +0.51] | −1.97 | [−9.05, +5.02] |
| Difference in localization effects, (B2 − A2) − (B1 − A1) | −0.63 | [−4.31, +3.13] | −1.97 | [−9.05, +5.02] |

A1 and A2 tied in patient Macro F1 in the observed test data and under its paired resampling. That zero-width interval reflects the available predictions and leaves the relative performance on new patients open. [Kaggle paired test results](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

## 4. What the results mean for the Tumor Paradox

**What changed when we focused the input on the tumor?** Both ROI models improved patient Macro F1 in pooled development cross-validation relative to their matched whole-MRI comparators. They also showed lower fold-to-fold variability on patient Macro F1. The clearest error change was for glioma patients. A1 and A2 mislabeled 17 and 19 of 71 glioma patients as meningioma, respectively. B1 made none of those errors and B2 made one. On the held-out cohort, the regional classifiers each got 18 of 18 glioma patients right, and the whole-MRI models got 17 of 18 right. B1's overall lead was one correct patient. The paired test intervals include improvements and declines, so the development benefit has limited independent support. [Kaggle evaluation outputs](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

**Could the models be right without looking at the tumor?** This experiment cannot answer that directly. The original MRI shows the tumor, and the ROI keeps the annotated tumor plus surrounding anatomy. Cropping also changes the visible context and the spatial extent over which features are pooled. Strong whole-MRI performance is consistent with the models using the tumor, the surrounding anatomy, dataset-specific cues, or a combination. Strong ROI performance shows that an expert-localized neighborhood carries sufficient information for high scores under this setup. Inferring a shortcut requires identifying what the trained model depends on. [Research questions](../../phase_1_problem_definition.md) · [Scientific background](../../phase_2_scientific_background_README.md)

**High classification scores can hide disagreements at another level.** B1 classified all 12 held-out pituitary patients correctly after probability averaging, alongside only 153 of 188 correct pituitary slices. A2 got all 188 pituitary slices correct and also classified all 12 pituitary patients correctly. The ranking depends on the unit of analysis, and low training loss is also a poor proxy for this distinction. B2 ended final training at the lowest training loss (0.0252), while B1 led the independent patient metric. The accuracy and F1 results establish class prediction performance on this benchmark and leave localization, calibration, robustness, and clinical reliability unmeasured. [Kaggle training and test outputs](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

**What would resolve the reliance question?** The approved Phase 7 methodology uses native-aligned Grad-CAM to examine where attribution falls and pairs tumor occlusion with area-matched non-tumor occlusion on the same frozen whole-MRI models. A larger performance or true-class probability drop after tumor occlusion would support greater sensitivity to information in the tumor region under the chosen perturbation. Performance retained after tumor occlusion would support investigation of remaining information, including relevant anatomical context and possible shortcuts. Attribution has spatial interpretation limits, and occlusion can introduce artificial boundaries or leave tumor-associated cues visible. These experiments have no results in this report. [Attribution and occlusion methodology](../phase_4_5_evaluation_methodology.md#5-grad-cam-and-tumor-attribution)

### Limits of the comparison

- The independent test set is a patient-disjoint holdout from the same source cohort. It has 47 patients, with 12–18 per class, and the resulting intervals are wide. External clinical generalization remains unverified. [Accepted split](../phase_4_3/report.md) · [Evaluation protocol](../phase_4_5_evaluation_methodology.md)
- Development data determined the margin and checkpoint epochs. Fold results share training patients, and the bootstrap captures patient sampling conditional on the fitted models. Retraining variability across seeds, choice of split, and selection uncertainty are outside these intervals. [Training protocol](../../phase_6_1_training_protocol.md) · [Bootstrap methodology](../phase_4_5_evaluation_methodology.md#4-paired-comparisons-and-uncertainty)
- Every development slice is 512 × 512. The 15 native 256 × 256 test slices belong to one patient with a pituitary tumor. Matrix size, patient identity, class and partition are entangled in that subgroup. There is no isolated estimate of a resolution effect. [Resolution decision](../../DECISIONS.md#dec-020--resolution-and-independent-test-isolation)
- B1 and B2 used expert masks at evaluation. Their scores describe classification with expert-guided localization available. End-to-end performance with automatic tumor localization remains unmeasured. [ROI methodology](../../DECISIONS.md#dec-011--tumor-roi-extraction-and-margin-selection)

## Appendix A. Confusion matrices and per-class results

Each matrix uses true classes as rows and predicted classes as columns. The order in both dimensions is **meningioma, glioma, pituitary tumor**. Per-class cells give **precision / recall / F1**, in percent. Matrix row sums give class support. The row-normalized matrices below express each row as a percentage of its class support. [Evaluation methodology](../phase_4_5_evaluation_methodology.md) · [Kaggle saved metrics](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit)

| Cohort | Model | Unit | Confusion counts | Meningioma P / R / F1 | Glioma P / R / F1 | Pituitary P / R / F1 |
|---|---|---|---|---|---|---|
| CV | A1 | Patient | `[[64,1,0],[17,54,0],[0,1,49]]` | 79.0 / 98.5 / 87.7 | 96.4 / 76.1 / 85.0 | 100.0 / 98.0 / 99.0 |
| CV | A1 | Slice | `[[546,19,0],[176,939,23],[0,37,705]]` | 75.6 / 96.6 / 84.8 | 94.4 / 82.5 / 88.0 | 96.8 / 95.0 / 95.9 |
| CV | A2 | Patient | `[[63,1,1],[19,52,0],[0,0,50]]` | 76.8 / 96.9 / 85.7 | 98.1 / 73.2 / 83.9 | 98.0 / 100.0 / 99.0 |
| CV | A2 | Slice | `[[542,22,1],[184,934,20],[0,23,719]]` | 74.7 / 95.9 / 84.0 | 95.4 / 82.1 / 88.2 | 97.2 / 96.9 / 97.0 |
| CV | B1 | Patient | `[[60,2,3],[0,71,0],[1,0,49]]` | 98.4 / 92.3 / 95.2 | 97.3 / 100.0 / 98.6 | 94.2 / 98.0 / 96.1 |
| CV | B1 | Slice | `[[484,46,35],[35,1088,15],[69,35,638]]` | 82.3 / 85.7 / 84.0 | 93.1 / 95.6 / 94.3 | 92.7 / 86.0 / 89.2 |
| CV | B2 | Patient | `[[59,2,4],[1,70,0],[2,0,48]]` | 95.2 / 90.8 / 92.9 | 97.2 / 98.6 / 97.9 | 92.3 / 96.0 / 94.1 |
| CV | B2 | Slice | `[[474,42,49],[54,1066,18],[84,16,642]]` | 77.5 / 83.9 / 80.5 | 94.8 / 93.7 / 94.3 | 90.6 / 86.5 / 88.5 |
| Test | A1 | Patient | `[[16,1,0],[1,17,0],[0,0,12]]` | 94.1 / 94.1 / 94.1 | 94.4 / 94.4 / 94.4 | 100.0 / 100.0 / 100.0 |
| Test | A1 | Slice | `[[142,1,0],[12,276,0],[0,3,185]]` | 92.2 / 99.3 / 95.6 | 98.6 / 95.8 / 97.2 | 100.0 / 98.4 / 99.2 |
| Test | A2 | Patient | `[[16,1,0],[1,17,0],[0,0,12]]` | 94.1 / 94.1 / 94.1 | 94.4 / 94.4 / 94.4 | 100.0 / 100.0 / 100.0 |
| Test | A2 | Slice | `[[142,1,0],[12,274,2],[0,0,188]]` | 92.2 / 99.3 / 95.6 | 99.6 / 95.1 / 97.3 | 98.9 / 100.0 / 99.5 |
| Test | B1 | Patient | `[[16,0,1],[0,18,0],[0,0,12]]` | 100.0 / 94.1 / 97.0 | 100.0 / 100.0 / 100.0 | 92.3 / 100.0 / 96.0 |
| Test | B1 | Slice | `[[137,2,4],[8,276,4],[19,16,153]]` | 83.5 / 95.8 / 89.3 | 93.9 / 95.8 / 94.8 | 95.0 / 81.4 / 87.7 |
| Test | B2 | Patient | `[[15,1,1],[0,18,0],[0,0,12]]` | 100.0 / 88.2 / 93.8 | 94.7 / 100.0 / 97.3 | 92.3 / 100.0 / 96.0 |
| Test | B2 | Slice | `[[135,5,3],[5,281,2],[11,14,163]]` | 89.4 / 94.4 / 91.8 | 93.7 / 97.6 / 95.6 | 97.0 / 86.7 / 91.6 |

| Cohort | Model | Unit | Row-normalized confusion matrix (%) |
|---|---|---|---|
| CV | A1 | Patient | `[[98.5, 1.5, 0.0], [23.9, 76.1, 0.0], [0.0, 2.0, 98.0]]` |
| CV | A1 | Slice | `[[96.6, 3.4, 0.0], [15.5, 82.5, 2.0], [0.0, 5.0, 95.0]]` |
| CV | A2 | Patient | `[[96.9, 1.5, 1.5], [26.8, 73.2, 0.0], [0.0, 0.0, 100.0]]` |
| CV | A2 | Slice | `[[95.9, 3.9, 0.2], [16.2, 82.1, 1.8], [0.0, 3.1, 96.9]]` |
| CV | B1 | Patient | `[[92.3, 3.1, 4.6], [0.0, 100.0, 0.0], [2.0, 0.0, 98.0]]` |
| CV | B1 | Slice | `[[85.7, 8.1, 6.2], [3.1, 95.6, 1.3], [9.3, 4.7, 86.0]]` |
| CV | B2 | Patient | `[[90.8, 3.1, 6.2], [1.4, 98.6, 0.0], [4.0, 0.0, 96.0]]` |
| CV | B2 | Slice | `[[83.9, 7.4, 8.7], [4.7, 93.7, 1.6], [11.3, 2.2, 86.5]]` |
| Test | A1 | Patient | `[[94.1, 5.9, 0.0], [5.6, 94.4, 0.0], [0.0, 0.0, 100.0]]` |
| Test | A1 | Slice | `[[99.3, 0.7, 0.0], [4.2, 95.8, 0.0], [0.0, 1.6, 98.4]]` |
| Test | A2 | Patient | `[[94.1, 5.9, 0.0], [5.6, 94.4, 0.0], [0.0, 0.0, 100.0]]` |
| Test | A2 | Slice | `[[99.3, 0.7, 0.0], [4.2, 95.1, 0.7], [0.0, 0.0, 100.0]]` |
| Test | B1 | Patient | `[[94.1, 0.0, 5.9], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]]` |
| Test | B1 | Slice | `[[95.8, 1.4, 2.8], [2.8, 95.8, 1.4], [10.1, 8.5, 81.4]]` |
| Test | B2 | Patient | `[[88.2, 5.9, 5.9], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]]` |
| Test | B2 | Slice | `[[94.4, 3.5, 2.1], [1.7, 97.6, 0.7], [5.9, 7.4, 86.7]]` |

## Appendix B. Evidence and reproducibility

The aggregate training and test results were read from the saved private Kaggle outputs. Accuracy and Macro F1 were independently recomputed from all 16 published confusion count matrices and reconciled with the saved metrics. The local project state still describes an earlier milestone, so experiment status here follows the observed Kaggle completion and independent test records. [Kaggle training and test notebook](https://www.kaggle.com/code/touateoussama/notebooka7972a4007/edit) · [Kaggle run reports](https://www.kaggle.com/datasets/touateoussama/tp-p6-v1-reports) · [Local project state](../../PROJECT_STATE.md)

| Evidence | Identifier |
|---|---|
| Reviewed source Git revision | `3612f8a33704bc595afa6a68e06b60bebe218b02` |
| Kaggle source overlay SHA-256 | `80aaba1cefe6483c30ef7fa9fa61e7ee1f18cedcfaef1c6d465e8b9e4e1051ac` |
| Accepted complete MRI content SHA-256 | `5aa7dfce802eeead68878fe6fd2bec7824652bcb1a9c5209789ec5d0b29e9d01` |
| Saved campaign `latest-result.json` SHA-256 | `e6dd08ddceab891240da82eb2a411e3c091aa740f65e508e7c3f3c26a1554334` |
| Saved `independent-test-results.json` SHA-256 | `076e7bce4f8b26345c720a444e007dbddd61f39068ae21d9d7b54514ab7ef3c6` |
| Frozen checkpoint archive SHA-256 | `31464a83c43f6bca3f8475aab401c8af44e5e5de067939d254f689edf6d0fb6c` |
| A1 frozen weights SHA-256 | `8e73fe1258678ea1d74ae5607b55649cc0bcdd2d3bd66a7e9f730e309339841e` |
| A2 frozen weights SHA-256 | `89f86559adb1e758ec6afec27f4509bb98cd174c5df85b311b0c891e183d7f64` |
| B1 frozen weights SHA-256 | `e0c7450f6481b44d21e0dd315de3fa318bfd0e8465630e7d3422583e8e896861` |
| B2 frozen weights SHA-256 | `07974d37af0cd0fd890a1ee965fcf368a4e8924faa618af6df7c2650fef53d57` |
| Independent evaluation runtime | Kaggle Tesla T4, `cuda:0`, PyTorch `2.11.0+cu130`, FP32 |
