# Phase 4.3 — Patient-level splitting and joint balance

*The Tumor Paradox · 2 December 2026*

## Executive summary

The reviewed split was manually accepted and exported. It covers all **233 patients and 3,064 MRI slices**, with **186 patients and 2,445 slices** in development and **47 patients and 619 slices** in independent test. All **28 notebook integrity checks** passed, including patient isolation, class coverage, and agreement between the patient and slice assignments. Independent checks confirmed that the exported files match the reviewed candidate. [1](../../../notbooks/03_dataset_splitting.ipynb) · [4](../../../Data/split_config.json)

The development/test split reached verified optima for all three scientific balance objectives. The five development folds reached a verified patient-class optimum and stayed within **one slice of every proportional class target**. The solver reached its time limit before proving the two slice-balance objectives for those folds. The accepted fold allocation is feasible, with global optimality of the full hierarchy unproven. [1](../../../notbooks/03_dataset_splitting.ipynb)

## Development and test closely match the cohort’s slice composition

The full cohort contains 82 meningioma, 89 glioma, and 62 pituitary tumor patients. Glioma accounts for **38.20% of patients** and **46.54% of slices**, which illustrates why balancing at the patient level alone would leave a separate question about the distribution of slices. The split addresses both measures while keeping each patient’s slices together. [1](../../../notbooks/03_dataset_splitting.ipynb)

| Tumor class | Development patients | Test patients | Development slices | Test slices |
|---|---:|---:|---:|---:|
| Meningioma | 65 (34.95%) | 17 (36.17%) | 565 (23.11%) | 143 (23.10%) |
| Glioma | 71 (38.17%) | 18 (38.30%) | 1,138 (46.54%) | 288 (46.53%) |
| Pituitary tumor | 50 (26.88%) | 12 (25.53%) | 742 (30.35%) | 188 (30.37%) |
| **Total** | **186** | **47** | **2,445** | **619** |

*Percentages use the patient or slice total in the corresponding column. Source [1], In[3] and In[9].*

Development received **79.83% of patients** and **79.80% of slices**. The theoretical test allocation was **618.06 slices**, versus **619 observed**. The largest absolute slice-class deviation was **0.0434 percentage points** for pituitary tumors, with **188 test slices versus a target of 187.60**. The largest patient-class deviation was also for pituitary tumors, with **12 test patients versus a target of 12.51** and a normalized deviation of **0.8168 percentage points**. Here, normalized deviation is the absolute count difference divided by the relevant class total in the eligible cohort, multiplied by 100. It uses a different denominator from the within-partition class percentages in the table. [1](../../../notbooks/03_dataset_splitting.ipynb)

## The five validation folds stay close to their slice targets

Each validation fold has **13 meningioma patients and 10 pituitary tumor patients**. Fold 1 has **15 glioma patients** and the other four each have **14**. All three classes are represented in every training and validation set. Each development patient appears in validation once and in training four times. The independent test group is excluded from all five iterations. [1](../../../notbooks/03_dataset_splitting.ipynb)

| Validation fold | Patients | Meningioma slices | Glioma slices | Pituitary slices | Total slices | Training patients / slices |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 38 | 116 / 115.43 | 233 / 232.49 | 151 / 151.59 | 500 / 499.52 | 148 / 1,945 |
| 2 | 37 | 112 / 112.39 | 227 / 226.38 | 147 / 147.60 | 486 / 486.37 | 149 / 1,959 |
| 3 | 37 | 113 / 112.39 | 226 / 226.38 | 148 / 147.60 | 487 / 486.37 | 149 / 1,958 |
| 4 | 37 | 112 / 112.39 | 226 / 226.38 | 148 / 147.60 | 486 / 486.37 | 149 / 1,959 |
| 5 | 37 | 112 / 112.39 | 226 / 226.38 | 148 / 147.60 | 486 / 486.37 | 149 / 1,959 |

*Validation slice cells show observed counts / theoretical targets. Targets are proportional to each fold’s share of the 186 development patients. The training column shows observed counts. Source [1], In[9].*

The largest normalized slice-class deviation was **0.1075 percentage points** in Fold 3, where **113 meningioma slices** were observed versus **112.39 targeted**. Fold 3 also had the largest total-slice deviation, **0.0257 percentage points** of all development slices. Across folds, glioma’s share of validation slices ranged from **46.41% to 46.71%**, near the development share of **46.54%**. [1](../../../notbooks/03_dataset_splitting.ipynb)

| Iteration | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Independent test |
|---|---|---|---|---|---|---|
| 1 | **Validate** | Train | Train | Train | Train | Held out |
| 2 | Train | **Validate** | Train | Train | Train | Held out |
| 3 | Train | Train | **Validate** | Train | Train | Held out |
| 4 | Train | Train | Train | **Validate** | Train | Held out |
| 5 | Train | Train | Train | Train | **Validate** | Held out |

*Markdown recreation of the saved cross-validation visualization. Source [1], In[11].*

## The solver verified feasibility and established some optima

The synthetic check matched exhaustive enumeration on all three objectives for the smaller synthetic development/test case. Both synthetic stages reported zero solver gaps. For the real cohort, all returned assignments passed feasibility checks, but the proof status differed by objective. [1](../../../notbooks/03_dataset_splitting.ipynb)

| Stage | Priority | Verified objective | Solver gap | Interpretation |
|---|---|---:|---:|---|
| Development/test | Patient-class deviation sum | 2.859828 | 0% | Verified optimum |
| Development/test | Worst slice-class deviation | 0.043380 | 0% | Verified optimum |
| Development/test | Aggregate slice deviation | 0.249604 | 0% | Verified optimum |
| Development/test | Tie-break | 45,941 | 0% | Feasible assignment. The recomputed objective exceeded the notebook’s agreement tolerance relative to the solver value of 45,940.999957. |
| Development folds | Patient-class deviation sum | 3.113736 | 0% | Verified optimum |
| Development folds | Worst slice-class deviation | 0.107527 | 6.18% | Feasible at the 180-second limit. Solver lower bound was 0.100880. |
| Development folds | Aggregate slice deviation | 1.027956 | 5.83% | Feasible at the 180-second limit under the earlier caps. Solver lower bound was 0.968051. |
| Development folds | Tie-break | 51,403 | 10.18% | Feasible at the 60-second limit. |

*Scientific objectives use normalized percentage-point deviations or sums of those deviations. Tie-break scores are unitless. Solver gaps measure uncertainty about the objective optimum and should be read separately from the observed balance deviations. Source [1], In[7].*

The development/test tie-break discrepancy concerns which equally balanced assignment was selected. The selected assignment passed feasibility checks under all three prior scientific caps. For the development folds, the observed near-target class counts establish the balance of the accepted allocation. A better feasible solution may exist within the solver’s remaining bounds. The aggregate slice result is conditional on the saved minimax cap. [1](../../../notbooks/03_dataset_splitting.ipynb)

## One patient accounts for the native-size difference between cohorts

All **15 slices at 256 × 256** went to independent test with the same pituitary tumor patient. They account for **2.42% of test slices** and **7.98% of test pituitary slices**. Every development slice is **512 × 512**. Any performance difference involving the smaller images would be inseparable from this patient’s other characteristics in this split. The 15 slices provide observations from one patient for that size, which limits conclusions about robustness to different input dimensions. [1](../../../notbooks/03_dataset_splitting.ipynb) · [2](../phase_4_1/report.md)

Patient separation and similar class composition support a paired comparison of whole MRI and tumor ROI with AAP and SPP on the same patients. The checks establish separation by decoded patient ID and coverage within this release. Generalization to other populations, sites, or acquisition settings requires separate evidence. [1](../../../notbooks/03_dataset_splitting.ipynb) · [3](../../DECISIONS.md#dec-010--whole-mri-and-tumor-roi-pooling-comparison)

## Export verification and authoritative assignments

The successful export in In[17] records the same candidate SHA-256 as the original review, `92bd4cd317d236e8518124730d1066b4d063d4f6486aad3ac80cf82060a71b7f`. Recomputing it from the exported configuration before the acceptance record reproduced that value. Both CSVs match their recorded SHA-256 hashes. All 3,064 slice rows match the raw MATLAB files on path, patient ID, class, and native dimensions. The dataset metadata hash covers those fields and excludes pixel data. Checks on the exported rows also confirmed patient and slice coverage, class coverage, patient isolation, and the saved objective caps. [1](../../../notbooks/03_dataset_splitting.ipynb) · [4](../../../Data/split_config.json)

All future experiments use the accepted patient split and fold assignments from the three local, Git-ignored files. Slice paths are relative to the project root. The independent test rows have an empty fold field. [Patient assignments](../../../Data/patient_splits.csv) · [Slice assignments](../../../Data/slice_splits.csv) · [Configuration and fingerprints](../../../Data/split_config.json)

## Sources

1. [Phase 4.3 splitting notebook](../../../notbooks/03_dataset_splitting.ipynb) — saved cohort inventory In[3], synthetic check In[6], solver diagnostics In[7], integrity checks In[8], distribution tables In[9], cross-validation visualization In[11], and successful export In[17].
2. [Phase 4.1 validation report](../phase_4_1/report.md) — cohort and native-image-size context.
3. [Phase 4.2 decision log](../../DECISIONS.md#dec-010--whole-mri-and-tumor-roi-pooling-comparison) — shared patient partitions for the four primary configurations.
4. [Accepted split configuration](../../../Data/split_config.json) — recorded acceptance, solver results, and fingerprints for the dataset metadata and both manifests.
