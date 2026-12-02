# Phase 4.1 — Dataset and Tumor Annotation Validation

*The Tumor Paradox · 2 December 2026*

## Executive summary

The saved validation run scored **all 3,064 MRI slices from 233 decoded patient IDs**, with **zero validation failures**. Median contour–mask agreement was **0.9971 IoU** and **0.9985 Dice**. Every slice exceeded the provisional 0.95 IoU diagnostic threshold, and the lowest IoU was 0.9727. [1](../../../notbooks/02_dataset_validation.ipynb)

All **15 slices at 256 × 256** were pituitary tumor images from **one patient**. That patient's ID had no 512 × 512 slices in the dataset. Matrix size is therefore linked to both patient and class, and a 512 × 512-only analysis would remove the patient's entire contribution. [1](../../../notbooks/02_dataset_validation.ipynb)

## Cohort coverage and agreement

File, patient, class, and image-size counts all matched Phase 3. Every MRI had a matching nonempty binary mask, and every decoded patient ID had at least one scored slice. On `1.mat`, the fixed convention reproduced **0.9941 IoU** using MATLAB row/column order and one-based contour coordinates. The zero-based conversion gave 0.9309 with the same array order, and both stored-axis comparisons gave 0.0000 at the displayed precision. [1](../../../notbooks/02_dataset_validation.ipynb) · [2](../phase_3/phase-3-scientific-dataset-exploration-report.md)

| Metric | Mean | Sample SD | Minimum | 5th percentile | Median | 95th percentile | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IoU | 0.9965 | 0.0023 | 0.9727 | 0.9923 | 0.9971 | 0.9987 | 1.0000 |
| Dice | 0.9982 | 0.0011 | 0.9862 | 0.9961 | 0.9985 | 0.9994 | 1.0000 |

These are slice-level statistics over 3,064 scored pairs. The three IoU intervals below 0.95 each contained zero slices. After taking the median across each patient's slices, the median across 233 patient medians was **0.9968 IoU** and **0.9984 Dice**. [1](../../../notbooks/02_dataset_validation.ipynb)

| Group | Scored slices | Median IoU | Median Dice |
| --- | ---: | ---: | ---: |
| Meningioma | 708 | 0.9973 | 0.9987 |
| Glioma | 1,426 | 0.9974 | 0.9987 |
| Pituitary tumor | 930 | 0.9963 | 0.9981 |
| 512 × 512 | 3,049 | 0.9971 | 0.9985 |
| 256 × 256 | 15 | 0.9939 | 0.9969 |

![IoU and Dice distributions for all scored slices, with IoU boxplots by tumor class and native image dimensions. All groups cluster near 1.](cohort-agreement.png)

*Figure 1. Saved notebook output. Histograms use logarithmic counts. The tables give exact displayed medians for groups that cluster near 1 on the full score scale.* [1](../../../notbooks/02_dataset_validation.ipynb)

## Lowest-agreement cases

| File | Class | Dimensions | IoU | Dice | Reconstructed-only pixels | Supplied-only pixels |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `1034.mat` | Pituitary tumor | 512 × 512 | 0.9727 | 0.9862 | 3 | 9 |
| `2914.mat` | Glioma | 512 × 512 | 0.9736 | 0.9866 | 10 | 1 |
| `1207.mat` | Pituitary tumor | 256 × 256 | 0.9756 | 0.9877 | 1 | 3 |

In the lowest-scoring case, `1034.mat`, the masks shared 428 of the 440 pixels marked by either representation. The saved difference view shows the 12 mismatches along the boundary. The two displayed high-agreement cases, `1652.mat` and `1655.mat`, had no mismatched pixels. [1](../../../notbooks/02_dataset_validation.ipynb)

## What the smaller slices tell us

The 15 files are `955.mat`–`957.mat`, `1070.mat`–`1076.mat`, and `1203.mat`–`1207.mat`. The subset's IoU ranged from 0.9756 to 0.9973, with a median of 0.9939. That median describes 15 slices from one patient. The comparison with the 512 × 512 group cannot isolate an effect of matrix size. [1](../../../notbooks/02_dataset_validation.ipynb)

The file inspection found the expected `cjdata` fields and `int16` images, with no extra objects or attributes beyond MATLAB storage metadata in the inspected scope. The release README describes a 512 × 512 matrix and 0.49 × 0.49 mm spacing at the release level. The spacing, field of view, source site, and acquisition or resampling history of the smaller files remain unverified. [1](../../../notbooks/02_dataset_validation.ipynb) · [2](../phase_3/phase-3-scientific-dataset-exploration-report.md)

## Interpretation and evidence

The audit supports using the supplied masks as internally consistent reference regions for future ROI and Grad-CAM comparisons. Clinical boundary accuracy would require an independent reference. The 0.95 IoU cutoff is a diagnostic threshold, and final dataset selection remains provisional. [3](../../DECISIONS.md)

1. **Phase 4.1 saved run.** The notebook records execution counts 1–16 and zero saved error outputs. Orientation and synthetic checks are in In[4] and In[6], scores and patient summaries in In[9]–In[11], case review in In[12]–In[13], and smaller-slice linkage, metadata, and reconciliation in In[14]–In[16]. Contours were rasterized at native pixel centers using one coordinate convention. IoU is intersection divided by union, and Dice is twice the intersection divided by the summed mask areas. The report uses saved outputs. [Dataset validation notebook](../../../notbooks/02_dataset_validation.ipynb)
2. **Phase 3 baseline.** The prior report documents the original inventory, the single-slice orientation check, and the release metadata limits. [Phase 3 exploration report](../phase_3/phase-3-scientific-dataset-exploration-report.md)
3. **Project decision.** DEC-003 records the provisional dataset selection. [Decision log](../../DECISIONS.md#dec-003--cheng-brain-tumor-dataset)
