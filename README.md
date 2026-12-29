# The Tumor Paradox

[Open the MRI lab](https://tumor-paradox-lab.vercel.app/) · [Final report (77 pages)](extensions/report/Tumor_Paradox.pdf) · [Reproduce the experiments](extensions/report/README.md) · [Validation checks](VALIDATION.md)

The four native models and the original study below are the reference project. The team extension compares a compact whole-slice CNN, the same architecture trained on expert crops and a progressively fine-tuned MobileNetV3-Small on the same 35 test patients. Its code and interpretations are documented in [extensions/](extensions/). [Validation and replay commands](VALIDATION.md) distinguish tests that run on a clean checkout from checks that require the original experiment archive.

Choose a sample or import a de-identified grayscale PNG or JPEG to start the three predictions. The browser estimates a crop for imported slices and lets you adjust it. **Reanalyze MRI** runs all three models again with the current crop. To reproduce the report's occlusion example, choose Case 06 and switch from **Original** to **Masked** under **Analysis tools**. The crop CNN changes from meningioma to the annotated class, glioma. See the [application guide](web/README.md) for the localization method, input limits, local build, tests and deployment.

**Can AI be right without looking at the tumor?**

A brain MRI classifier can predict the correct tumor type for several reasons. It might recognize the tumor’s texture, use its anatomical location, or pick up a pattern specific to the dataset. This study asks how much each prediction depends on the visible tumor.

[Study design](#study-design) · [Classification results](#classification-results) · [Attribution and occlusion](#attribution-and-occlusion) · [Repository guide](#repository-guide)

![Three contrast-enhanced MRI slices showing meningioma, glioma, and pituitary tumor from left to right.](assets/mri-examples.png)

*From left to right, meningioma, glioma, and pituitary tumor. Each slice uses its own contrast window. [View the exploration notebook](notbooks/01_dataset_exploration.ipynb).*

## Study design

The study uses **3,064 contrast-enhanced T1 MRI slices from 233 patients** in the Cheng Brain Tumor Dataset. All slices from a patient stay together. The [patient split](notbooks/03_dataset_splitting.ipynb) reserves 186 patients for five-fold development cross-validation and 47 for independent testing.

Four classifiers share the same [four-block convolutional architecture](src/models.py) and use independently trained weights. Two choices vary across the experiments.

- **Image region.** The model sees either the whole slice or a rectangular region of interest (ROI) around the tumor. The crop retains nearby tissue and requires an expert annotation at inference time.
- **Pooling.** Global average pooling summarizes each feature map with a single value. Spatial pyramid pooling adds averages from a 2 × 2 grid, preserving coarse spatial information.

## Classification results

**The tumor crop improved both models’ development scores. Its benefit on held-out patients was inconclusive.** The Phase 6 report gives the following patient-level Macro F1 scores. Each patient contributes one prediction, obtained by averaging class probabilities across their slices. Macro F1 gives equal weight to the three tumor classes.

| Model | Input       | Pooling         | Development (186 patients) | Test (47 patients) |
| :---- | :---------- | :-------------- | -------------------------: | -----------------: |
| A1    | Whole slice | Global average  |                     90.57% |             96.19% |
| A2    | Whole slice | Spatial pyramid |                     89.53% |             96.19% |
| B1    | Tumor ROI   | Global average  |           **96.64%** |   **97.66%** |
| B2    | Tumor ROI   | Spatial pyramid |                     94.98% |             95.68% |

B1 classified **46 of 47** held-out patients correctly, one more than A1. Its estimated advantage was 1.47 percentage points in Macro F1, with a [paired 95% bootstrap interval](src/evaluation/statistics.py) from −5.02 to +9.09 points. That range includes both a decrease and an increase. The test patients came from the same dataset, so performance at other sites remains unknown.

## Attribution and occlusion

Both input types leave the tumor visible. To investigate what the whole-slice models rely on, the [analysis notebook](notbooks/phase_7_attribution_occlusion.ipynb) pairs two questions.

**Where does the model assign importance?** Grad-CAM highlights regions associated with a class prediction. Comparing these maps with expert masks measures spatial alignment. A heatmap alone cannot establish causal reliance.

**What changes when the tumor is hidden?** The occlusion analysis compares predictions on the original slice, the slice with the tumor obscured, and the slice with an equally large region outside the tumor obscured. This control helps distinguish sensitivity to the tumor region from sensitivity to obscuring part of the image.

![A glioma slice with its expert mask, contour, overlay, isolated tumor, tumor-centered crop, and tumor-hidden view.](assets/glioma-annotations.png)

*In this exploratory example, the crop keeps surrounding tissue and the hidden view still reveals the tumor’s outline. That outline can itself provide a clue. Both figures use [Jun Cheng’s brain tumor dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).*

## Repository guide

| Explore | Resources |
| :--- | :--- |
| Dataset | [Exploration](notbooks/01_dataset_exploration.ipynb) · [Annotation validation](notbooks/02_dataset_validation.ipynb) · [Patient splits](notbooks/03_dataset_splitting.ipynb) |
| Preprocessing | [Data pipeline](src/data/) · [Integrity checks](dataset_integrity.py) · [Preprocessing validation](notbooks/04_preprocessing_validation.ipynb) |
| Models and training | [Architecture](src/models.py) · [Training code](src/training/) · [Configurations](configs/) |
| Evaluation | [Evaluation code](src/evaluation/) · [Attribution and occlusion notebook](notbooks/phase_7_attribution_occlusion.ipynb) · [All notebooks](notbooks/) |

**Reproducibility.** The raw MRI files, accepted split manifests, and integrity baseline are excluded from Git. Reproducing the comparisons requires the original files and the approved patient assignments. Verify their integrity before processing and keep the test cohort separate from model selection.
