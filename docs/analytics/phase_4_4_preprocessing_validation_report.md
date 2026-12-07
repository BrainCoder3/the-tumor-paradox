# Phase 4.4 — Scientific Preprocessing Validation Report

*The Tumor Paradox: Can AI Be Right Without Looking at the Tumor? · 7 December 2026*

## 1. Executive summary

The saved validation run verified the dataset against its previously created integrity baseline. All **2,445 development slices** from **186 patients** passed the foreground normalization checks, including native dimensions, finite float32 output, exact zero background, and the numerical tolerance for foreground mean and standard deviation. The three native ROI margins retained **100% of annotated tumor pixels** in the unaugmented development images. The controlled comparison found bit-for-bit agreement in **81 of 81 training ROI-to-whole-image comparisons** and exact coordinate mapping in **27 of 27 validation crops**. [Validation notebook, §§A–D and F](../../notbooks/04_preprocessing_validation.ipynb)

Margin size changed the experimental input substantially. At 20%, 30%, and 40% margins per side, the median crop occupied **3.629%, 4.733%, and 5.954%** of the full frame. The share of crops with at least one dimension below 64 pixels declined from **28.96%** to **14.97%** between the smallest and largest margin. Pituitary crops were especially small. This class dependence matters for architectural feasibility, coverage, and interpretation of the whole-MRI versus ROI comparison. [Validation notebook, §D, In[7]–In[10]](../../notbooks/04_preprocessing_validation.ipynb)

The nine-angle rotation audit found **zero geometric tumor truncations, zero empty masks, and zero area-change flags** across 22,005 slice–angle evaluations. The saved images show angled zero-fill borders and changes to the intensity field after rotation. The mask results support retaining the tested range for review, with image artifacts and behavior between sampled angles still open. Horizontal flipping remains disabled because reliable sample-level anatomical orientation evidence is unavailable. The evidence supports the preprocessing implementation for the tested development conditions. Final margin and augmentation choices require methodological approval. [Validation notebook, §§E and H](../../notbooks/04_preprocessing_validation.ipynb)

### Contents

- [2. Scientific objectives and experimental context](#2-scientific-objectives-and-experimental-context)
- [3. Preprocessing methodology and software architecture](#3-preprocessing-methodology-and-software-architecture)
- [4. Environment and dataset integrity](#4-environment-and-dataset-integrity)
- [5. Development dataset inventory](#5-development-dataset-inventory)
- [6. MRI normalization validation](#6-mri-normalization-validation)
- [7. ROI geometry analysis](#7-roi-geometry-analysis)
- [8. Data augmentation validation](#8-data-augmentation-validation)
- [9. Controlled experimental comparisons](#9-controlled-experimental-comparisons)
- [10. Computational performance](#10-computational-performance)
- [11. Final validation synthesis](#11-final-validation-synthesis)
- [12. Automated test summary](#12-automated-test-summary)
- [13. Key scientific findings](#13-key-scientific-findings)
- [14. Limitations and threats to validity](#14-limitations-and-threats-to-validity)
- [15. Recommendations and pending decisions](#15-recommendations-and-pending-decisions)
- [16. Phase 4.4 conclusion](#16-phase-44-conclusion)

## 2. Scientific objectives and experimental context

The project investigates whether a classifier depends on tumor features, surrounding anatomy, or potentially spurious signals. The primary experiments compare two input representations and two pooling strategies. Sharing patient partitions, normalization, and augmentation draws limits avoidable differences in what each model sees. The planned shared backbone controls another source of variation. Pooling comparisons can be made within each representation, and input comparisons within each pooling method. [Problem definition](../phase_1_problem_definition.md) · [Decision log, DEC-002 and DEC-010](../DECISIONS.md)

| Model | Input | Pooling |
|---|---|---|
| A1 | Whole MRI | Adaptive Average Pooling (AAP) |
| A2 | Whole MRI | Spatial Pyramid Pooling (SPP) |
| B1 | Tumor-centered rectangular ROI | Adaptive Average Pooling (AAP) |
| B2 | Tumor-centered rectangular ROI | Spatial Pyramid Pooling (SPP) |

A rectangular ROI preserves some local context by design. The input comparison therefore changes the available field of view and uses annotation-guided centering in the ROI arms. It does not, on its own, identify which visible features the model uses. The project has accepted the four-arm comparison, patient-level splitting, integrity protection, and the annotated rectangular crop design. Native dimensions are an agreed methodological direction. The configuration records approval for implementation, with margin choice and the augmentation policy still provisional. [Decision log, DEC-009–014](../DECISIONS.md) · [Preprocessing configuration](../../configs/preprocessing.json)

## 3. Preprocessing methodology and software architecture

```mermaid
flowchart TD
    A["Validate configuration and verify dataset baseline"] --> B["Select accepted patient partition and fold"]
    B --> C["Load native MRI in MATLAB row and column order"]
    C --> D["Normalize the whole slice on original nonzero support"]
    D --> E{"Augmented training view?"}
    E -->|Yes| F["Apply seeded full-frame geometry and intensity changes"]
    E -->|No| G["Retain deterministic normalization and geometry"]
    C --> H["Load and validate expert mask for ROI views"]
    H --> I["Use unchanged mask in evaluation and shared geometry in training"]
    F --> J{"Input representation"}
    G --> J
    J -->|Whole MRI| K["Keep native frame"]
    J -->|ROI| L["Crop to expanded native tumor box"]
    I --> L
    K --> M["Return image and class label with separate analysis metadata"]
    L --> M
```

- **Normalization.** For each slice, let $F$ be the original nonzero pixel support. At pixels in $F$, apply $z=(x-\mu_F)/\sigma_F$, where the mean and population SD use float64 arithmetic. Pixels outside $F$ remain exactly zero. The output is float32 and the support is tracked separately because a foreground pixel may become zero. The pipeline rejects empty, negative, nonfinite, and near-constant inputs under the configured policy, with an absolute SD threshold of $10^{-8}$ raw intensity units. Whole-slice normalization controls the intensity scale before the branch and avoids fitting on a cohort or conditioning whole-image inputs on a mask. [Normalization module](../../src/data/normalization.py) · [Validation notebook, §C](../../notbooks/04_preprocessing_validation.ipynb)
- **Native ROI.** A tight mask bounding box is expanded by `ceil(margin × width)` horizontally and `ceil(margin × height)` vertically per side, where margin is a fraction. The implementation computes the ceiling with integer percentages, uses half-open coordinates, and clips to the native frame. The image and mask use identical coordinates. There is no resizing or padding. The native crop makes local context an explicit experimental choice and preserves pixel sampling. [ROI module](../../src/data/roi.py) · [Decision log, DEC-009 and DEC-011](../DECISIONS.md)
- **Reproducible augmentation.** The provisional order is eligible horizontal flip, in-plane rotation, contrast, then Gaussian noise. A versioned SHA-256 derivation combines the global seed `42`, training fold or final-training identifier, epoch, and stable sample path into a local PCG64 seed. Model, pooling, margin, worker, and access order are absent from the seed inputs. A common inverse affine samples MRI bilinearly and masks and foreground support by nearest neighbor. The frame stays native, exterior fill is zero, and contrast and noise act only on transformed foreground support. There is no post-augmentation renormalization. Fold validation, development evaluation, and explicit testing use deterministic views. [Augmentation module](../../src/data/augmentation.py) · [Dataset module](../../src/data/dataset.py)
- **Software boundaries.** The framework-independent pipeline verifies data once per instance, checks configuration and hashes, reads accepted partition assignments, and loads slices on demand. Whole-MRI views do not read expert masks. Outputs separate the single-channel image and class label from the patient ID, coordinates, affine metadata, support, and optional mask. Evaluation coordinates map back by a crop offset. Training can map locations using the recorded inverse affine, with fractional sampling and irreversible interpolation where applicable. The implementation leaves caching disabled and defines no batching policy. [Pipeline](../../src/data/pipeline.py) · [Loader](../../src/data/loader.py) · [Partitions](../../src/data/splits.py) · [Configuration](../../configs/preprocessing.json)

## 4. Environment and dataset integrity

*Notebook Section A, In[1]–In[2].* The saved run used the repository's local `.venv/bin/python` kernel. Section G identifies Linux x86_64 (`7.0.0-44-generic`, glibc 2.43). The notebook records Python **3.12.16**, NumPy **2.5.5**, SciPy **1.18.1**, h5py **3.16.0**, pandas **3.1.2**, Matplotlib **3.11.2**, and ipykernel **7.4.0**. [Validation notebook, §§A and G](../../notbooks/04_preprocessing_validation.ipynb)

| Fingerprint | SHA-256 | Evidence and scope |
|---|---|---|
| MRI content inventory | `5aa7dfce802eeead68878fe6fd2bec7824652bcb1a9c5209789ec5d0b29e9d01` | In[2] reports verification of 3,064 MRI files and 233 patients. This canonical inventory incorporates per-file hashes of the full original MATLAB bytes. |
| Dataset metadata inventory | `606c8ed89cacfa38875811dba31d056bbd1c3a0a2bfeefdac646b9296361096a` | Accepted inventory fingerprint for paths, patient IDs, classes, and dimensions. |
| Accepted split candidate | `92bd4cd317d236e8518124730d1066b4d063d4f6486aad3ac80cf82060a71b7f` | Recorded in both the accepted split and baseline. Section A does not print this digest separately. |
| Preprocessing configuration | `73d177e8257dab3882d4cbc89c7d52ef494db3906d2b235f8fa4393a6f6c2f12` | In[2] prints this digest. The current configuration bytes reproduce it. |

The baseline records creation on **3 December 2026 at 15:04:54 UTC**. Section A records subsequent verification, where initialization successfully checked the original MRI bytes and the three authoritative manifests against that baseline. The current bytes of `patient_splits.csv`, `slice_splits.csv`, and `split_config.json` also match the stored manifest hashes. Test files are included in the byte-level integrity check. That check uses no test-image measurements. A content match establishes preservation since baseline creation. Historical provenance requires separate evidence. [Integrity utility](../../dataset_integrity.py) · [Saved baseline](../../Data/dataset_integrity.json) · [Accepted split configuration](../../Data/split_config.json) · [Validation notebook, §A](../../notbooks/04_preprocessing_validation.ipynb)

**Evidence record.** The reviewed notebook contains 17 saved code-cell results with execution counts In[1], In[2], and In[4]–In[18], with no saved error output. The execution count skips In[3]. Current notebook source-cell contents match the checked-in source cells. The saved outputs do not include a run timestamp or a signature binding all outputs to a source revision. The project state still lists a successful real baseline verification as pending, while In[2] records one. The state also leaves the preprocessing methodology open, consistent with the need to review these results and record final decisions. Backup completion remains unverified. [Validation notebook](../../notbooks/04_preprocessing_validation.ipynb) · [Project state](../PROJECT_STATE.md)

## 5. Development dataset inventory

*Notebook Section B, In[4], and the partition table in In[2].* All five development-inventory checks passed. Selected paths were unique and belonged to development. The five validation folds cover every development slice exactly once, with disjoint training and validation patient sets in each iteration. Development consists entirely of native **512 × 512** images. [Validation notebook, §§A–B](../../notbooks/04_preprocessing_validation.ipynb)

| Class | Development patients | Patient share | Development slices | Slice share |
|---|---:|---:|---:|---:|
| Meningioma | 65 | 34.95% | 565 | 23.11% |
| Glioma | 71 | 38.17% | 1,138 | 46.54% |
| Pituitary tumor | 50 | 26.88% | 742 | 30.35% |
| **Total** | **186** | **100%** | **2,445** | **100%** |

Validation folds 1–5 contain **38, 37, 37, 37, and 37 patients** and **500, 486, 487, 486, and 486 slices**, respectively. The class counts and fold totals reconcile with the accepted Phase 4.3 report. The independent test set contributes **47 patients and 619 slices** to the integrity inventory only. The known 15 smaller test slices (256 × 256) belong to one patient and were outside the methodological analysis. Glioma represents a larger share of slices than of patients, so slice-weighted summaries and patient-weighted inference have different interpretations. [Validation notebook, §§A–B](../../notbooks/04_preprocessing_validation.ipynb) · [Phase 4.3 report](phase_4_3/report.md) · [Phase 4.1 report](phase_4_1/report.md)

## 6. MRI normalization validation

*Notebook Section C, In[5]–In[6], with visual examples in In[10].* Every development slice passed the native-size, finite float32, and exact-zero background checks. The criterion for numerical moments was absolute mean error and absolute SD error at most $10^{-6}$ from zero and one, respectively, on the original foreground support. All **2,445/2,445** passed. All recorded issue counts were zero, including empty, near-constant, negative, nonfinite, dtype/shape, and load failures. The saved table rounds normalized moments to zero and one. The tolerance check establishes their precision. [Validation notebook, §C and In[10]](../../notbooks/04_preprocessing_validation.ipynb)

| Per-slice statistic | Minimum | P05 | Median | P95 | Maximum |
|---|---:|---:|---:|---:|---:|
| Raw maximum, stored units | 522 | 752.2 | 2,928 | 7,495 | 12,728 |
| Raw foreground mean, stored units | 80.409 | 147.024 | 543.040 | 1,143.942 | 1,694.514 |
| Raw foreground population SD, stored units | 71.565 | 110.727 | 489.413 | 1,061.270 | 1,645.117 |
| Normalized foreground minimum, Z | −1.932 | −1.471 | −1.110 | −0.829 | −0.537 |
| Normalized foreground maximum, Z | 3.106 | 3.997 | 5.022 | 6.896 | 11.228 |
| Original background, % of frame | 1.195 | 1.503 | 15.617 | 32.630 | 34.728 |

The mean across slices was **571.829** raw units for the foreground mean and **524.736** raw units for the foreground SD. Median raw foreground means by class were **468.844** for meningioma, **696.608** for glioma, and **357.648** for pituitary tumor. In the saved sampled-pixel histograms, glioma has a longer raw high-intensity tail. The normalized distributions overlap much more while retaining visible tail and shape differences. The histogram is descriptive and uses up to 192 nonzero pixels per slice, so patients with more slices contribute more pixels and very rare extremes may be missed. [Validation notebook, In[5]–In[6]](../../notbooks/04_preprocessing_validation.ipynb)

The displayed MRI panels retain native geometry and use different intensity windows for the raw and normalized views. The common normalized display window of −3 to +3 Z renders zero as mid-gray. The numerical maximum of **11.228 Z** and the code show that this is a display choice. The original support remains available, including its class-associated variation. Median background occupies **15.792%** of meningioma, **22.627%** of glioma, and **2.656%** of pituitary frames. The run supports the implementation and the scale-standardization objective. Background shape, spatial texture, and other class-associated signals remain candidates for later investigation. [Validation notebook, In[5]–In[6], In[10]](../../notbooks/04_preprocessing_validation.ipynb) · [Phase 3 report](phase_3/phase-3-scientific-dataset-exploration-report.md)

## 7. ROI geometry analysis

*Notebook Section D, In[7]–In[10].* All **7,335 unaugmented crops** were nested by margin and contained every pixel of the source tumor mask. There were no ROI-loading or empty-mask errors. Clipping means that the requested margin crossed the image boundary. It occurred on **3**, **4**, and **14** slices at the three margins, respectively. Every clipped slice was a glioma case. Coverage is relative to the supplied mask and does not establish that the source MRI contains the full biological extent of the lesion. [Validation notebook, §D](../../notbooks/04_preprocessing_validation.ipynb)

| Margin per side | Measure | Minimum | P05 | P25 | Median | P75 | P95 | Maximum |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 20% | Width, px | 24 | 46 | 68 | 97 | 133 | 193 | 444 |
| 20% | Height, px | 21 | 39 | 66 | 97 | 132 | 202 | 409 |
| 30% | Width, px | 26 | 52 | 78 | 111 | 153 | 221 | 478 |
| 30% | Height, px | 25 | 45 | 74 | 111 | 152 | 232 | 467 |
| 40% | Width, px | 30 | 58 | 88 | 125 | 171 | 247 | 511 |
| 40% | Height, px | 27 | 49 | 84 | 125 | 170 | 260 | 512 |

Width and height are summarized separately. Their minima and maxima may belong to different slices. The saved ROI outputs report quantiles and extrema. Arithmetic means of ROI dimensions, aspect ratios, and area ratios are unavailable from those outputs. The identities and paired aspect ratios of the smallest crops are also unavailable. [Validation notebook, In[7]–In[9]](../../notbooks/04_preprocessing_validation.ipynb)

| Margin | Width/height minimum–maximum | Width/height P05 / median / P95 | ROI share of frame, median / P95 / maximum | Tumor share of ROI, median / P05–P95 | Margin clipped |
|---:|---:|---:|---:|---:|---:|
| 20% | 0.303–3.333 | 0.664 / 1.008 / 1.667 | 3.629% / 14.285% / 51.659% | 36.662% / 25.900–41.135% | 3/2,445 (0.12%) |
| 30% | 0.304–3.355 | 0.662 / 1.007 / 1.667 | 4.733% / 18.564% / 63.638% | 28.085% / 19.909–31.513% | 4/2,445 (0.16%) |
| 40% | 0.312–3.314 | 0.664 / 1.007 / 1.657 | 5.954% / 23.603% / 76.218% | 22.277% / 15.772–24.995% | 14/2,445 (0.57%) |

The dimension distributions shift upward with increasing margins, and the aspect-ratio curves in In[9] nearly overlap. In[10] shows the nested margins adding adjacent pixels without stretching the tumor. Larger margins increase the median available context and reduce the mask's share of the crop. The retained pixels include both anatomy and any local background. These measures do not identify which context is informative. The largest crops occupy much more of the full frame than the medians suggest, especially for glioma. [Validation notebook, In[7], In[9]–In[10]](../../notbooks/04_preprocessing_validation.ipynb)

The threshold tables count crops with width or height **strictly below** each threshold. Counts use 2,445 slices per margin. A crop below the threshold on both axes contributes once.

| Criterion | 20% | 30% | 40% |
|---|---:|---:|---:|
| Either dimension <16 px | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Either dimension <32 px | 48 (1.96%) | 25 (1.02%) | 11 (0.45%) |
| Either dimension <64 px | 708 (28.96%) | 496 (20.29%) | 366 (14.97%) |
| Either dimension <128 px | 1,917 (78.40%) | 1,692 (69.20%) | 1,457 (59.59%) |

```text
Development crops with either dimension below 64 px
Each # represents approximately 1 percentage point.

20% margin | #############################  28.96%
30% margin | ####################           20.29%
40% margin | ###############                14.97%
```

| Class | Margin | Median width / height, px | Median ROI share of frame | Either <32 px | Either <64 px | Either <128 px |
|---|---:|---:|---:|---:|---:|---:|
| Meningioma (565) | 20% | 103 / 101 | 3.996% | 6 (1.06%) | 103 (18.23%) | 462 (81.77%) |
| Meningioma | 30% | 117 / 115 | 5.177% | 3 (0.53%) | 73 (12.92%) | 391 (69.20%) |
| Meningioma | 40% | 133 / 129 | 6.580% | 2 (0.35%) | 54 (9.56%) | 311 (55.04%) |
| Glioma (1,138) | 20% | 123 / 123 | 5.753% | 11 (0.97%) | 176 (15.47%) | 726 (63.80%) |
| Glioma | 30% | 141 / 141 | 7.487% | 3 (0.26%) | 109 (9.58%) | 584 (51.32%) |
| Glioma | 40% | 157 / 157 | 9.465% | 1 (0.09%) | 82 (7.21%) | 456 (40.07%) |
| Pituitary tumor (742) | 20% | 69 / 66 | 1.726% | 31 (4.18%) | 429 (57.82%) | 729 (98.25%) |
| Pituitary tumor | 30% | 79 / 74 | 2.247% | 19 (2.56%) | 314 (42.32%) | 717 (96.63%) |
| Pituitary tumor | 40% | 89 / 84 | 2.830% | 8 (1.08%) | 230 (31.00%) | 690 (92.99%) |

Pituitary crops account for **31 of 48** sub-32-pixel cases at 20% and **8 of 11** at 40%. At 20%, **30 pituitary slices** had height below 32 pixels and **one** had width below 32 pixels. The pituitary aspect ratio reaches **3.355** at 30%, while the narrowest relative widths occur in glioma, with a minimum width-to-height ratio of **0.303** at 20%. At 40%, the P05–P95 height interval is **40–160.95 px** for pituitary tumor, **57.2–223 px** for meningioma, and **66–286 px** for glioma. The aggregate below-64-pixel rate falls by **13.99 percentage points** from 20% to 40%, while the pituitary rate at 40% still exceeds the glioma rate by **23.79 points**. An input-size rule that drops unsupported crops would change the class composition. [Validation notebook, In[7]–In[8]](../../notbooks/04_preprocessing_validation.ipynb)

**Architectural implications.** Check width and height after each actual convolution, stride, and pooling operation using small and elongated crops. A positive final map is a minimum feasibility condition. SPP bins can still overlap heavily or reuse the same activations on small feature maps, depending on the implementation. AAP also needs a valid feature map. A later common backbone must accommodate both ROI arms, and shape-dependent fallback or exclusion could compromise the comparison. Variable-size batching needs to account for both small crops and near-full-frame outliers, including possible padding patterns and compute overhead. Small late-stage maps would coarsen Grad-CAM even when ROI coordinates map exactly to the original frame. Larger crops admit more context and may increase model-side work, while the saved profiling covers preprocessing only. Model-side shape feasibility, batching, and Grad-CAM resolution remain open. [Validation notebook, In[7]–In[9] and §G](../../notbooks/04_preprocessing_validation.ipynb) · [Decision log, DEC-004 and DEC-009–011](../DECISIONS.md)

## 8. Data augmentation validation

*Notebook Section E, In[11]–In[15].* The saved examples use three development slices per class from distinct patients within that class, selected near its 10th, 50th, and 90th mask-area percentiles. The nine examples cover **670 to 12,176 annotated pixels**. The illustrated transforms are forced comparisons at configured endpoints. Section F contains actual online draws. [Validation notebook, In[10]–In[16]](../../notbooks/04_preprocessing_validation.ipynb)

| Transform | Provisional training settings | Observed in the nine development examples | Interpretation |
|---|---|---|---|
| Gaussian noise | Probability 0.30, mean 0, SD 0.01–0.05 Z | At SD 0.05, foreground mean ranged from −0.0002 to 0.0001 Z and SD from 1.0011 to 1.0014 Z. Zero change in mask area. Fine grain is visible in the saved panels. | Behaves as a small appearance perturbation under the tested conditions. Task-level usefulness is unverified. |
| Contrast | Probability 0.30, factor 0.9–1.1 | At factor 1.1, foreground SD was 1.1000 Z to displayed precision. Mean remained near zero and mask area was unchanged. | The illustrated endpoint scales intensities as intended, with no geometric changes. |
| Rotation | Probability 0.30, angle uniformly drawn from −10° to +10° | Forced endpoint rotations changed mask area by −4 to +3 pixels. Foreground means were 0.0137–0.0836 Z and SDs 0.9703–1.0038 Z. Bilinear versus nearest-neighbor MRI mean absolute difference was 0.0204–0.0446 Z on transformed support. | Image interpolation and support changes shift moments. The interpolation comparison measures sensitivity to sampling and has no clinical reference. |
| Combined | Eligible operations applied in configured order | At endpoint rotation, factor 1.1, and noise SD 0.05, foreground means were 0.0148–0.0918 Z and SDs 1.0687–1.1052 Z. Mask area changes were again −4 to +3 pixels. | The combined examples preserve the rotation mask geometry and show the expected appearance changes. |
| Horizontal flip | Probability 0.50 only with sample-specific eligibility evidence | No supporting fields or attributes were found in the nine inspected development headers. No flip was applied to a development MRI in the saved examples or paired draws. A synthetic example shows synchronized image and mask reversal. | MATLAB array orientation does not establish anatomical left–right axes. Keep disabled pending independent evidence. |

Across the **45 saved reference and transform rows**, the background stayed exactly zero outside the transformed support, masks remained nonempty, and every positive output mask pixel mapped back to a positive nearest source mask pixel. That alignment check is directional. It does not measure detailed contour overlap, preservation of local intensities at the tumor boundary, or anatomical fidelity. The panels show mask contours moving with the MRI and angled borders created by the fixed output frame and exterior fill. Border and contextual anatomy changes may affect the whole-MRI and ROI arms differently even though the drawn transform is shared. [Validation notebook, In[11]–In[13]](../../notbooks/04_preprocessing_validation.ipynb)

### Rotation safety across all development slices

The sweep used 2,445 masks at each of nine angles from −10° through +10° in 2.5° steps, for **22,005 slice–angle evaluations** with no excluded slices. It modeled each annotated source pixel as a unit square and tested its rotated extent against the native frame. This geometric check can detect partial clipping even while the pixel center remains inside. Output mask area uses a separate nearest-neighbor rasterization. In the absence of geometric clipping, its nonzero count changes reflect rasterization on the discrete grid. [Validation notebook, In[14]–In[15]](../../notbooks/04_preprocessing_validation.ipynb)

| Angle | Geometric clipping | Empty masks | Signed mask area change, min to max | P95 absolute area change |
|---:|---:|---:|---:|---:|
| −10.0° | 0 | 0 | −0.877% to +0.737% | 0.241% |
| −7.5° | 0 | 0 | −0.649% to +0.880% | 0.204% |
| −5.0° | 0 | 0 | −0.649% to +0.436% | 0.157% |
| −2.5° | 0 | 0 | −0.392% to +0.491% | 0.135% |
| 0.0° | 0 | 0 | 0.000% | 0.000% |
| +2.5° | 0 | 0 | −0.336% to +0.617% | 0.133% |
| +5.0° | 0 | 0 | −0.597% to +0.733% | 0.157% |
| +7.5° | 0 | 0 | −0.601% to +0.588% | 0.200% |
| +10.0° | 0 | 0 | −0.629% to +0.660% | 0.227% |

Median signed area change was **0.0%** at every angle. None exceeded the notebook's provisional **5% absolute change** flag, overall or by class. The largest displayed loss and gain were **0.877%** and **0.880%**, respectively. These findings establish low area changes and no observed tumor-mask truncation at the sampled angles. Aggregate area can conceal local shape changes, and the sampled angles leave the continuous interval and effects on non-tumor tissue unverified. Noise and contrast appear suitable to carry forward as provisional settings based on the illustrated numerical behavior. Rotation merits review of image artifacts and the role of surrounding context before it is frozen. [Validation notebook, In[12], In[14]–In[15], In[18]](../../notbooks/04_preprocessing_validation.ipynb)

## 9. Controlled experimental comparisons

*Notebook Section F, In[16].* Nine slices, three epochs, and three margins yielded **81 training comparisons**. The code generated matching whole and ROI inputs in the same training fold for a given sample and epoch. The validation comparisons use nine slices in their own validation folds across the three margins. [Validation notebook, §F](../../notbooks/04_preprocessing_validation.ipynb)

| Check | Passed / evaluated | Evidence |
|---|---:|---|
| Independent A1 and A2 whole-image views agree | 81/81 | Pixel bit patterns and augmentation parameters match. |
| Training draw matches the expected seed and varies in seed across epochs | 81/81 | Matches the sample, fold, and epoch policy, with no flips. |
| Training ROI available | 81/81 | Each selected realization yields a valid ROI. |
| ROI pixels match their full-frame counterparts | 81/81 | Bit-for-bit float32 comparison of the corresponding subarray. |
| Independent B1 and B2 ROI views agree | 81/81 | Pixel bit patterns and augmentation parameters match. |
| ROI properties match the whole-image view | 81/81 | Parameters, affine, support within crop coordinates, and class label agree. |
| Evaluation identity, ROI pixels, mask crop, and coordinate map | 27/27 for each check | No random augmentation. ROI pixels and mask match their corresponding slices, with exact corner mapping to the native frame. |

The 81 rows use **27 unique sample–epoch draws** repeated across the three margins. The training views use folds 1 and 2 under the notebook's first-eligible-fold rule. The saved draws include both positive and negative rotations, contrast below and above one, and both active and inactive noise. They illustrate realized parameter variation, while the configured probabilities remain preset. Bitwise agreement supports shared normalization and augmentation across paired views. Pooling is a label for view selection in this notebook, so the comparison establishes preprocessing consistency across the planned input configurations. [Validation notebook, In[16]](../../notbooks/04_preprocessing_validation.ipynb)

The whole-image loader skips masks, and the augmentation path samples parameters without mask input. The user-confirmed synthetic suite exercises annotation isolation separately. This supports a fair test of whole-field versus annotation-guided inputs while retaining the intended difference in available information. The test API is explicitly selected and deterministic by construction. Section F establishes that behavior on real validation images. End-to-end behavior on independent test images remains outside this audit. [Pipeline source](../../src/data/pipeline.py) · [Synthetic tests](../../test_preprocessing.py) · [Validation notebook, §F](../../notbooks/04_preprocessing_validation.ipynb)

## 10. Computational performance

*Notebook Section G, In[17], and Section H, In[18].* The warm-cache CPU profile used **six development slices** in the training view for fold 1 at epoch 0 and **three repeats per stage and sample**. Wall-clock timing uses `perf_counter_ns`. Isolated compute stages reuse prepared inputs, while end-to-end measurements include actual loading and preprocessing. The pipeline initialized, including baseline verification, in **3,529.4 ms** in this run. [Validation notebook, §§G–H](../../notbooks/04_preprocessing_validation.ipynb)

| Preprocessing stage | Median, ms | P95, ms |
|---|---:|---:|
| MATLAB loading, image only | 4.088 | 4.895 |
| MATLAB loading, image and mask | 4.641 | 5.882 |
| Foreground normalization | 1.964 | 2.837 |
| Apply sampled online augmentation with mask | 14.613 | 31.889 |
| Apply endpoint rotation with mask | 27.755 | 40.640 |
| ROI extraction, 30% | 0.061 | 0.192 |
| End-to-end whole MRI | 17.915 | 27.841 |
| End-to-end ROI, 30% | 24.888 | 35.191 |

The profiled 30% ROI path had a **6.973 ms higher median** than the whole-image path. ROI construction itself took much less time, and both paths first read and process the full 512 × 512 slice. The benchmark establishes an end-to-end difference in this sample and does not apportion it precisely among component stages. It compares preprocessing representations. Pooling costs and model performance were outside the measurement, and neither the 20% nor the 40% ROI path was profiled end to end. [Validation notebook, In[17]](../../notbooks/04_preprocessing_validation.ipynb)

Image-and-mask loading and normalization component medians sum to **6.605 ms**, below the observed **14.613 ms** median for applying the sampled augmentation with mask. The component medians come from separate timings and do not constitute a decomposition or an estimate of recoverable latency. The observed workload gives deterministic caching lower priority. A decision would depend on a measured training-loop input bottleneck, worker and storage behavior, and the cost of caching deterministic full-frame inputs. The saved profile does not establish throughput on cold storage, Colab, or a production training loop. [Validation notebook, In[17]–In[18]](../../notbooks/04_preprocessing_validation.ipynb)

## 11. Final validation synthesis

*Notebook Section H, In[18].* All seven implementation-check categories are marked Pass in the saved summary. The matrix adds scientific interpretation and keeps unmeasured criteria explicit. **PASS** applies to the stated scope, **WARNING** identifies a material qualification, **FAIL** requires an observed breach, and **NOT VERIFIED** indicates insufficient evidence. No observed breach of a stated binary criterion is recorded. [Validation notebook, §H](../../notbooks/04_preprocessing_validation.ipynb)

| Validation criterion | Expected behavior | Observed result | Status | Scientific interpretation |
|---|---|---|---|---|
| Baseline and accepted manifest integrity | Verify original bytes and accepted assignments before preprocessing | In[2] verified 3,064 files and 233 patients. All three current manifest hashes match the baseline. | PASS | Supports reproducible use of the accepted working cohort. |
| Development coverage and patient isolation | Complete accepted inventory with five disjoint validation folds | 186 patients, 2,445 unique development slices, and all five inventory checks passed | PASS | Supports paired comparisons with patient-level separation. |
| Native float32 normalization and support | Preserve shape and zero background, reject invalid input, and match foreground moments within tolerance | 2,445/2,445 passed each check, with zero recorded issues | PASS | Implements the intended per-slice intensity standardization. |
| ROI nesting and tumor coverage | Preserve the complete supplied mask at all margins | 7,335/7,335 crops nested and retained all mask pixels | PASS | The crop preserves localization under the annotated development setup. |
| ROI context clipping and small inputs | Report finite-frame clipping and identify small crops | 3/4/14 clipped margins. Either dimension fell below 32 px in 48/25/11 crops. | WARNING | Some context is frame-limited. Architectural minimums could disproportionately affect pituitary slices. |
| Augmentation alignment and support | Preserve the expected mapping and zero background | 45/45 illustrative rows passed the directional mask mapping and zero-background checks | PASS | Supports shared implementation geometry on the illustrated development cases. |
| Rotation tumor-mask safety at sampled angles | No geometric truncation, empty masks, or provisional area-change flags | Zero cases across 22,005 slice–angle evaluations | PASS | Supports the tested mask-safety criterion on the finite grid. |
| Rotation image and contour fidelity | Assess visible artifacts and consequences for the comparison | Fill borders visible. Interpolation differences measured on nine examples. No task-level outcome or quantitative local contour fidelity check. | WARNING | Mask-area stability alone leaves image suitability unresolved. |
| Continuous rotation range | Demonstrate safety between sampled angles | Only nine angles were evaluated | NOT VERIFIED | The sweep cannot certify the full continuous range. |
| Anatomical eligibility for horizontal flips | Require reliable sample-level left–right evidence | None supplied for development examples. Only synthetic flip shown. | NOT VERIFIED | The disabled setting is appropriate given the available evidence. |
| Training pair reproducibility | Same sample, epoch, and fold yield identical realizations across views | 81/81 passed each training check across 27 unique draws and three margins | PASS | Controls per-sample preprocessing variation across the representations. |
| Deterministic validation and spatial mapping | Preserve pixel and mask correspondence and exact ROI coordinates | 27/27 passed each validation check | PASS | Supports later alignment of explanations with source coordinates. |
| Independent test-image behavior | Verify behavior at both test matrix sizes during authorized final evaluation | Test data were used for byte integrity and aggregate manifest counts only | NOT VERIFIED | The development run establishes no test performance or resolution robustness. |
| Representative CPU profiling | Complete the defined timings | Six-slice profile with 18 measurements per stage and zero recorded stage failures | PASS | Provides a local preprocessing reference. Training throughput and caching benefit remain unverified. |
| CNN, pooling, and shortcut-learning outcomes | Assess model behavior using controlled experiments | No model trained or evaluated in this phase | NOT VERIFIED | Data checks cannot establish classification reliability or causal feature reliance. |
| Automated test execution evidence | Confirm suite results independently from a retained terminal log | User confirms 29 passes. Source contains 29 test methods. No terminal log was supplied. | NOT VERIFIED | Manual pass is reported. Independent transcript verification remains open. |

## 12. Automated test summary

| Suite | Expected tests | Validation strategy |
|---|---:|---|
| Dataset integrity | 10 | Uses a synthetic dataset and manifests to test relocation, MRI byte or size changes, missing or unexpected files, manifest or candidate changes, duplicate records, and baseline protection. |
| Preprocessing | 19 | Tests configuration validation, normalization and invalid inputs, exact ROI arithmetic and coverage, deterministic augmentation and orientation gating, HDF5 loading, partition isolation, dataset fail-closed behavior, and paired pixels and annotation isolation. |
| **Total** | **29** | Static source inspection confirms the method counts. |

The user reports that all **29 tests passed** during manual execution. No independent terminal transcript, individual test results, or timing record was supplied for this report. The notebook and automated suites were not rerun. Synthetic tests exercise defined implementation behavior, while the notebook supplies development-data evidence on normalization, crops, rotation, and paired views. [Dataset integrity tests](../../test_dataset_integrity.py) · [Preprocessing tests](../../test_preprocessing.py)

## 13. Key scientific findings

- **Direct observations.** Preprocessing standardized the first two foreground moments on every development slice. Native crops were nested and retained every annotated tumor pixel. Larger margins increased crop area and reduced the share of very small crops. Shared realizations produced identical corresponding pixels in the sampled controlled comparison. [Validation notebook, §§C–D and F](../../notbooks/04_preprocessing_validation.ipynb)
- **Interpretation.** Margin selection is a choice about information available to the model as well as spatial feasibility. At the medians, the 40% margin covers approximately 1.64 times the frame area of the 20% margin. This ratio compares medians from the same cohort and does not describe the exact change for each slice. Pituitary crops remain smaller than the other classes across margins. [Validation notebook, §D](../../notbooks/04_preprocessing_validation.ipynb)
- **Methodological implication.** The pipeline can hold input construction fixed between AAP and SPP within a representation and share stochastic realizations between representations. A common ROI margin for B1 and B2 would preserve this control for the pooling comparison. The selection criterion is still open. [Validation notebook, §F](../../notbooks/04_preprocessing_validation.ipynb) · [Decision log, DEC-010–011](../DECISIONS.md)
- **Risks.** Native ROI dimensions and retained context vary by class, background fraction differs by class, and rotation produces border cues in whole images. These are possible signals for a model. Their predictive value and any effect on reliability remain unmeasured. [Validation notebook, §§C–E](../../notbooks/04_preprocessing_validation.ipynb)
- **Unresolved questions.** Which context extent supports a fair, usable comparison, how to accommodate the small and elongated input tail without distorting class coverage, and whether rotation's image changes are acceptable under the final experimental policy. [Validation notebook, §§D–E and H](../../notbooks/04_preprocessing_validation.ipynb)

## 14. Limitations and threats to validity

- **Orientation and acquisition metadata.** The stored MATLAB transpose has independent contour-to-mask support from Phase 4.1. Physical orientation, acquisition plane labels, and per-slice spacing and provenance are not reliably available for the analyzed cohort. Image-space pixel counts and angles should be interpreted accordingly. [Phase 4.1 report](phase_4_1/report.md) · [Validation notebook, In[11]–In[13]](../../notbooks/04_preprocessing_validation.ipynb)
- **Rotation and artifacts.** Nine fixed angles give finite coverage. The geometric audit concerns the tumor mask, and changes to surrounding tissue, border appearance, interpolation, and local lesion contours are less completely characterized. Preserved mask area can coexist with local contour changes. [Validation notebook, §E](../../notbooks/04_preprocessing_validation.ipynb)
- **Annotation dependency.** ROI classification assumes access to an expert tumor location at inference. Prior contour–mask concordance establishes internal agreement of supplied annotations. External annotation validity or transfer to automatic localization is unverified. [Phase 4.1 report](phase_4_1/report.md) · [Decision log, DEC-011](../DECISIONS.md)
- **Slice weighting and dataset transfer.** A patient can contribute multiple related slices. Geometry, intensity, and rotation tables describe slices from this development cohort. Cohort-specific relationships among class, acquisition, and representation may change with the patient population or external site. The 256 × 256 test subgroup comes from one patient, so matrix size and patient effects cannot be disentangled within that subgroup. [Phase 3 report](phase_3/phase-3-scientific-dataset-exploration-report.md) · [Phase 4.3 report](phase_4_3/report.md)
- **Architectural and computational limits.** The unaugmented ROI distribution does not establish minimum crop dimensions for every online realization. The profile gives a local warm-cache reference and leaves batch feasibility, throughput, and GPU memory unknown. Saved display outputs include a Matplotlib font fallback in In[10] and In[12]. It affects rendering and does not alter the numerical findings. [Validation notebook, §§D–G](../../notbooks/04_preprocessing_validation.ipynb)
- **Shortcut learning and explainability.** Normalization, matching pixels, and tumor coverage are preprocessing checks. Models could still exploit background geometry, crop dimensions, annotation-dependent framing, or other correlations. Grad-CAM can characterize spatial alignment with annotations when implemented later. Causal reliance requires additional experimental evidence. [Scientific background](../phase_2_scientific_background_README.md) · [Decision log, DEC-004–005](../DECISIONS.md)

## 15. Recommendations and pending decisions

| Recommendation | Supporting evidence | Approval and disposition |
|---|---|---|
| Retain per-slice foreground Z-score as the proposed common policy | All 2,445 development slices meet the configured checks, and matched views agree bitwise. The mask is absent from normalization. | Approve as the final policy and record it in the decision log after review. |
| Keep 20%, 30%, and 40% as candidate native margins and predefine a development-only selection rule | All retain the annotated tumor. Context area, clipping, and class-specific size coverage differ. | Approve the selection criterion and how the common margin for B1 and B2 would be chosen. The annotated rectangular crop itself is already accepted. |
| Keep noise and contrast provisional at the tested ranges | Endpoint examples produced small noise changes and the expected contrast scaling, with preserved masks. | Approve the final ranges, probabilities, and combined policy after review. |
| Review rotation before freezing it | The tested angles meet the mask criteria, and images show visible fill borders and measurable interpolation differences. | Decide whether to retain ±10° as proposed or authorize a targeted development-only review. If continuous geometric assurance is a prerequisite, authorize an interval-based or denser geometric assessment and review edge and context effects before fixing the policy. |
| Keep horizontal flips disabled | The inspected metadata lacks reliable anatomical eligibility, and the successful flip is synthetic. | Continue the existing setting. Enabling flips would require reliable evidence and explicit approval. |
| Retain the current cache-disabled setting | The sampled augmentation stage costs more than measured annotated loading and normalization combined in this warm-cache profile. | Defer any implementation decision until training-loop profiling establishes an input bottleneck and storage requirements. |
| Carry native ROI shape constraints into technical design | Even at 40%, 366 crops have an axis below 64 px and several are elongated. Exact coordinate mapping does not ensure useful feature-map resolution. | Later approve backbone operations, minimum supported shape, SPP levels, treatment of undersized crops, Grad-CAM layer, and variable-size batching. Check candidates using development data and account for class coverage. |
| Review the phase and reconcile project documentation | In[2] verifies the real baseline, while the project state still records it as pending. | Update the scientific records only after review and authorization. Keep the independent test cohort held out during these decisions. |

Evidence for the proposed policies is in the saved validation notebook. Existing approvals and the open methodology status are recorded in the decision log and configuration. [Validation notebook, §§A–H](../../notbooks/04_preprocessing_validation.ipynb) · [Decision log](../DECISIONS.md) · [Project state](../PROJECT_STATE.md) · [Configuration](../../configs/preprocessing.json)

## 16. Phase 4.4 conclusion

The saved run supports using the implemented pipeline as the basis for the planned comparison. It verifies the accepted data against the baseline, establishes deterministic normalization on all development slices, confirms full annotated tumor coverage for the unaugmented crops, and demonstrates exact correspondence and coordinates in the controlled checks. The sampled rotation results are favorable for tumor-mask preservation under the stated diagnostics. [Validation notebook, §§A–H](../../notbooks/04_preprocessing_validation.ipynb)

The evidence is sufficient to review and approve the preprocessing choices and to carry the measured native-shape constraints into subsequent technical design once authorized. Phase 4.4 remains open for approval of the common normalization policy, the margin selection rule, and the augmentation policy, especially rotation and the conditions for any future flipping. The phase supplies no model performance or shortcut-learning result. Architecture, batching, SPP levels, Grad-CAM resolution, and held-out evaluation remain decisions for later authorized work. [Decision log](../DECISIONS.md) · [Provisional roadmap](../provisional_roadmap.md)
