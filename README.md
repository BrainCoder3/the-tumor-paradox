# The Tumor Paradox

**Can AI be right without looking at the tumor?**

A brain MRI classifier can predict the correct tumor type for several reasons. It might recognize the tumor’s texture, use its anatomical location, or pick up a pattern specific to the dataset. This study asks how much each prediction depends on the visible tumor.

[Study design](#study-design) · [Classification results](#classification-results) · [Attribution and occlusion](#attribution-and-occlusion) · [Repository guide](#repository-guide)

![Three contrast-enhanced MRI slices showing meningioma, glioma, and pituitary tumor from left to right.](docs/analytics/phase_3/05-seeded-whole-image-mri-examples.png)

*From left to right, meningioma, glioma, and pituitary tumor. Each slice uses its own contrast window. [Image source and annotations](docs/analytics/phase_3/phase-3-scientific-dataset-exploration-report.md#seeded-whole-image-mri-examples).*

## Study design

The study uses **3,064 contrast-enhanced T1 MRI slices from 233 patients** in the Cheng Brain Tumor Dataset. All slices from a patient stay together. The [patient split](docs/analytics/phase_4_3/report.md) reserves 186 patients for five-fold development cross-validation and 47 for independent testing.

Four classifiers share the same [four-block convolutional architecture](src/models.py) and use independently trained weights. Two choices vary across the experiments.

- **Image region.** The model sees either the whole slice or a rectangular region of interest (ROI) around the tumor. The crop retains nearby tissue and requires an expert annotation at inference time.
- **Pooling.** Global average pooling summarizes each feature map with a single value. Spatial pyramid pooling adds averages from a 2 × 2 grid, preserving coarse spatial information.

## Classification results

**The tumor crop improved both models’ development scores. Its benefit on held-out patients was inconclusive.** The [Phase 6 report](docs/analytics/phase_6/report.md) gives the following patient-level Macro F1 scores. Each patient contributes one prediction, obtained by averaging class probabilities across their slices. Macro F1 gives equal weight to the three tumor classes.

| Model | Input       | Pooling         | Development (186 patients) | Test (47 patients) |
| :---- | :---------- | :-------------- | -------------------------: | -----------------: |
| A1    | Whole slice | Global average  |                     90.57% |             96.19% |
| A2    | Whole slice | Spatial pyramid |                     89.53% |             96.19% |
| B1    | Tumor ROI   | Global average  |           **96.64%** |   **97.66%** |
| B2    | Tumor ROI   | Spatial pyramid |                     94.98% |             95.68% |

B1 classified **46 of 47** held-out patients correctly, one more than A1. Its estimated advantage was 1.47 percentage points in Macro F1, with a [paired 95% bootstrap interval](docs/analytics/phase_6/report.md#paired-patient-level-macro-f1-contrasts) from −5.02 to +9.09 points. That range includes both a decrease and an increase. The test patients came from the same dataset, so performance at other sites remains unknown.

## Attribution and occlusion

Both input types leave the tumor visible. To investigate what the whole-slice models rely on, the [analysis protocol](docs/analytics/phase_4_5_evaluation_methodology.md) pairs two questions.

**Where does the model assign importance?** Grad-CAM highlights regions associated with a class prediction. Comparing these maps with expert masks measures spatial alignment. A heatmap alone cannot establish causal reliance.

**What changes when the tumor is hidden?** The occlusion analysis compares predictions on the original slice, the slice with the tumor obscured, and the slice with an equally large region outside the tumor obscured. This control helps distinguish sensitivity to the tumor region from sensitivity to obscuring part of the image.

![A glioma slice with its expert mask, contour, overlay, isolated tumor, tumor-centered crop, and tumor-hidden view.](docs/analytics/phase_3/07-glioma-annotation-and-image-representations.png)

*In this exploratory example, the crop keeps surrounding tissue and the hidden view still reveals the tumor’s outline. That outline can itself provide a clue. Both figures use MRI data by Jun Cheng ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) from the [dataset exploration report](docs/analytics/phase_3/phase-3-scientific-dataset-exploration-report.md).*

## Repository guide

| Explore                | Resources                                                                                                                                                                                 |
| :--------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Research rationale     | [Research questions](docs/phase_1_problem_definition.md) · [Scientific background](docs/phase_2_scientific_background_README.md)                                                           |
| Data and preprocessing | [Data pipeline](src/data/) · [Integrity checks](dataset_integrity.py) · [Preprocessing validation](docs/analytics/phase_4_4_preprocessing_validation_report.md)                            |
| Models and training    | [Architecture](docs/analytics/phase_5_architecture_validation.md) · [Training protocol](docs/phase_6_1_training_protocol.md) · [Training code](src/training/) · [Configurations](configs/) |
| Evaluation             | [Evaluation code](src/evaluation/) · [Attribution and occlusion notebook](notbooks/phase_7_attribution_occlusion.ipynb) · [All notebooks](notbooks/)                                       |

**Reproducibility.** The raw MRI files, accepted split manifests, and integrity baseline are excluded from Git. Reproducing the comparisons requires the original files and the [approved patient assignments](docs/DECISIONS.md#dec-013--patient-level-splitting-and-accepted-manifests). Verify their integrity before processing and keep the test cohort separate from model selection.
