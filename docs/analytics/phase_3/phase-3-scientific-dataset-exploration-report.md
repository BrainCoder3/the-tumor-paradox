# Phase 3 Scientific Dataset Exploration Report

**The Tumor Paradox**

Can AI be right without looking at the tumor? Evidence from the Cheng brain MRI notebook’s saved run.

## 1. Executive summary

The Cheng dataset is a suitable **provisional candidate for controlled, patient-separated experiments**. The saved exploration reconciled 3,064 usable contrast-enhanced MRI slices and 233 unique patient IDs with the dataset README. All slices had a valid class, a usable patient identifier and a nonempty binary mask matching the image dimensions. The audit found zero conflicting patient labels and zero exact image-hash duplicate groups. [A, C, E]

The main discrepancy was image size. **All 15 of the 256 × 256 slices were pituitary tumors**, although the README gives 512 × 512 as the general acquisition size. Glioma accounted for **46.5% of slices and 38.2% of patients**. Differences in tumor position, tumor area, intensity and border pixels were also visible in patient-level comparisons. These observations identify controls for later experiments. Class-associated anatomy, sampling and acquisition remain competing explanations. [A, C, F]

Finalize dataset selection after checking the 15 smaller images, verifying annotation concordance beyond the inspection example, and defining a patient-level evaluation protocol. No model was trained in this exploration. The five research hypotheses remain open. [B, D, F, G]

## 2. Dataset structure and characteristics

The release contains 2D T1-weighted, contrast-enhanced brain MRI slices from three tumor classes. The README describes acquisitions at two Chinese hospitals from September 2005 to October 2010 and reports 0.49 × 0.49 mm in-plane pixel spacing, 6 mm slice thickness and a 1 mm gap. These are release-level descriptions. The notebook inventory found four MRI directories of 766 files each, plus one auxiliary cvind.mat file. The supplied cross-validation indices were identified by filename and excluded from the MRI scan. Their patient grouping and index mapping were outside the saved analysis. [A]

The inspection file 1.mat had a MATLAB 7.3/HDF5 header and a cjdata root group. In that file, image was a 512 × 512 int16 array, label a 1 × 1 float64 scalar, PID a 6 × 1 uint16 MATLAB character array, tumorBorder a 1 × 38 float64 vector of 19 interleaved coordinate pairs, and tumorMask a 512 × 512 uint8 MATLAB logical array with values 0 and 1. The loader verified the README mapping (1 meningioma, 2 glioma, 3 pituitary tumor), kept patient IDs as text and restored MATLAB row/column order for images and masks. All 3,064 candidates returned readable cjdata records. [A–C]

Across the cohort, every image was int16. The 3,049 larger images account for 99.51% of slices. The 15 smaller images account for 0.49% overall and 1.61% of pituitary slices. Their patient count, source site, in-plane spacing and resampling history are unavailable in the saved outputs. Report lesion area in pixels or as a fraction of the frame until per-image physical spacing can be established. [C, F]

### Image dimensions and dtype by class

| Image dimensions | Image dtype | Meningioma | Glioma | Pituitary tumor | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 256 × 256 | int16 | 0 | 0 | 15 | 15 |
| 512 × 512 | int16 | 708 | 1,426 | 915 | 3,049 |

## 3. Class distribution

All three slice counts match the README exactly. Glioma was the largest class at both levels, with a much larger share at the slice level. The largest-to-smallest class count ratio was 2.01 at the slice level (glioma to meningioma) and 1.44 at the patient level (glioma to pituitary tumor). Meningioma had the fewest slices and the second-most patients. Relative to patient share, glioma gained 8.3 percentage points at the slice level, pituitary tumor gained 3.8, and meningioma lost 12.1, using the displayed rounded shares. [C, F]

The change in class mix follows from unequal slice counts per patient. The class averages below are derived from the saved class totals. The medians come directly from the saved patient summary. Slice-level and patient-level performance will therefore summarize different class and patient weights even when evaluated on the same held-out patients. [C, F]

### Class distribution and patient representation

Slice and patient shares use denominators of 3,064 and 233. Source [C, F].

| Tumor class | MATLAB label | MRI slices | Slice share (%) | Patients | Patient share (%) | Slices per patient (mean) | Slices per patient (median) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| meningioma | 1 | 708 | 23.1 | 82 | 35.2 | 8.63 | 6.5 |
| glioma | 2 | 1,426 | 46.5 | 89 | 38.2 | 16.02 | 17 |
| pituitary tumor | 3 | 930 | 30.4 | 62 | 26.6 | 15 | 15 |

### Class balance and slices per patient

![Two class-count bar charts and a histogram of the number of slices per patient.](./01-class-balance-and-slices-per-patient.png)

The bars contrast class composition across 3,064 slices and 233 patients. The histogram shows slice counts per patient. Source [C], In[7].

## 4. Patient-level analysis

The 233 IDs accounted for all usable slices, and all 233 patients had a single valid class on every included slice. Patients contributed 1–38 slices, with a median of 13, an interquartile range of 7–18, a mean of 13.15 and a standard deviation of 7.66 slices. The class medians were 6.5 for meningioma, 17 for glioma and 15 for pituitary tumor. The saved boxplots show variation within each class as well. [C, E, F]

Multiple images from one patient can share anatomy, lesion characteristics and acquisition conditions. A slice-random split could place a patient in more than one partition even though no exact duplicate images were found. Use the same patient groups in every representation, including any sensitivity analysis, and calculate uncertainty with patients as the independent unit. The reported text IDs make grouping feasible. Agreement with the README total and internal label consistency do not independently establish that every ID maps to one distinct person across the two sites. [A, C, E, G]

### Distribution of slices per patient

The count row gives the number of patients. All other rows are in slices per patient. Source [C].

| Statistic | Slices per patient |
| --- | ---: |
| Count | 233 |
| Mean | 13.15 |
| Standard deviation | 7.66 |
| Minimum | 1 |
| 25th percentile | 7 |
| Median | 13 |
| 75th percentile | 18 |
| Maximum | 38 |

## 5. MRI and tumor annotation analysis

**Intensity.** Every slice had a raw minimum of zero. The median of slice maxima was 2,950 and the highest recorded pixel was 12,728. The median of slice means was 479.451 raw units, with slice means spanning 44.887–1,238.030. The median fraction of zero pixels was 15.6%. The saved histograms use a fixed-seed sample of up to 256 pixels per usable labeled slice, native intensities, and 60 within-panel common bins. Zeros change the distributions, but nonzero intensities remain concentrated at the low end and still differ descriptively across classes. Patients contributing more slices also contribute more sampled pixels. Histogram bin heights are within-class fractions per bin. [C]

**Mask area.** All 3,064 masks met the notebook’s usability checks. Median area was 3,365.5 pixels (interquartile range 1,706.5–6,058.5, full range 163–25,461) or 1.29% of the image (interquartile range 0.65–2.32%, full range 0.10–9.71%). Mean area was 4,421.7 pixels or 1.69% of the frame. The figures show right-skewed distributions. Pixel counts and frame fractions describe 2D extent and do not provide physical tumor area or volume. [C, E]

**Alignment.** In 1.mat, rasterizing the one-based contour after restoring MATLAB row/column order gave polygon–mask intersection over union (IoU) of 0.9941. Under zero-based interpretation in the same orientation, IoU fell to 0.9309. Both stored-HDF5-axis combinations yielded 0.0000. The figure visibly shows the offset in the untransposed panels. This supports the loader’s coordinate convention for the inspected slice. The audit’s all-slice dimension and in-bounds checks cannot detect a same-shape misregistration or certify clinical boundary accuracy. Patient-space orientation and aggregate contour–mask overlap were unavailable. [B, E]

**Visual examples.** The seeded gallery shows one example per class. The meningioma example has a relatively compact mask, the glioma example has an irregular lobulated contour and heterogeneous signal, and the pituitary example has a smaller, centrally placed mask in its displayed frame. Contours and masks appear co-located in the saved panels. These are illustrative slices, and the displayed gray levels use per-image 1st and 99th percentile windows, with the full intensity range as a fallback. Compare class brightness using the raw intensity summaries. [D]

The tumor-only panels retain the original mask silhouette and position within the frame. The tumor-centered crops retain nearby tissue because the bounding box is expanded by a 12-pixel display margin. The tumor-hidden panels visibly leave a zero-filled hole. Its outline can convey lesion geometry even when the underlying tumor intensities are removed. [D]

### Per-slice intensity summaries

All intensity quantities use raw storage units. Count equals 3,064 slices for every measure. Source [C].

| Statistic | Slice minimum | Slice maximum | Slice mean | Slice intensity SD | Zero pixels (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Count | 3,064 | 3,064 | 3,064 | 3,064 | — |
| Mean | 0 | 3,390.139 | 467.386 | 523.48 | 14.5 |
| Standard deviation | 0 | 2,146.146 | 215.989 | 291.207 | 11.6 |
| Minimum | 0 | 238 | 44.887 | 34.895 | 1.2 |
| 25th percentile | 0 | 1,999.75 | 309.202 | 334.603 | 2.4 |
| Median | 0 | 2,950 | 479.451 | 492.536 | 15.6 |
| 75th percentile | 0 | 4,476.5 | 604.206 | 698.195 | 26 |
| Maximum | 0 | 12,728 | 1,238.03 | 1,644.919 | 34.7 |

### Raw intensity in sampled pixels

![Class distributions are concentrated at low raw intensities, even after excluding zeros.](./02-raw-intensity-in-sampled-pixels.png)

Within-class fractions for sampled pixels, with and without zeros. The two panels bin the intensities independently. Source [C], In[8].

### Tumor mask area summaries

Both area measures cover all 3,064 usable masks. Source [C].

| Statistic | Tumor pixels | Image area (%) |
| --- | ---: | ---: |
| Count | 3,064 | — |
| Mean | 4,421.7174 | 1.69 |
| Standard deviation | 3,618.5181 | 1.38 |
| Minimum | 163 | 0.1 |
| 25th percentile | 1,706.5 | 0.65 |
| Median | 3,365.5 | 1.29 |
| 75th percentile | 6,058.5 | 2.32 |
| Maximum | 25,461 | 9.71 |

### Tumor mask area per slice

![Both tumor-area histograms are right-skewed.](./03-tumor-mask-area-per-slice.png)

The two histograms show the same 3,064 masks in pixel counts and as a percentage of the image. Source [C], In[9].

### Orientation diagnostic for 1.mat

IoU is evaluated on one inspection slice. Source [B].

| Image and mask order | Contour origin | Polygon–mask IoU |
| --- | ---: | ---: |
| MATLAB row/column order | 1 | 0.9941 |
| MATLAB row/column order | 0 | 0.9309 |
| Stored HDF5 order | 1 | 0.0000 |
| Stored HDF5 order | 0 | 0.0000 |

### Contour–mask alignment in the inspection slice

![The transposed images show close contour alignment. Both stored-axis views visibly misalign the contour and mask.](./04-contour-mask-alignment-in-the-inspection-slice.png)

Cyan marks the contour and red marks the mask. The four combinations test array order and coordinate origin on 1.mat. Source [B], In[4].

### Seeded whole-image MRI examples

![Three representative MRI slices, one for each tumor class.](./05-seeded-whole-image-mri-examples.png)

Left to right, meningioma (156.mat), glioma (2890.mat) and pituitary tumor (1293.mat). Contrast is windowed separately for each slice. Source [D], In[10].

### Meningioma annotation and image representations

![Seven panels show the whole MRI, mask, contour, overlay, tumor-only input, crop, and tumor-hidden input.](./06-meningioma-annotation-and-image-representations.png)

Example 156.mat. The crop retains nearby tissue and the hidden view leaves the lesion silhouette. Source [D], In[11], output 1 of 3.

### Glioma annotation and image representations

![Seven panels compare the MRI and an irregular tumor mask across the illustrative representations.](./07-glioma-annotation-and-image-representations.png)

Example 2890.mat. The irregular contour is visible in the overlay and as an edge in the hidden view. Source [D], In[11], output 2 of 3.

### Pituitary tumor annotation and image representations

![Seven panels highlight a small centrally placed mask, its overlay, and the illustrative transformations.](./08-pituitary-tumor-annotation-and-image-representations.png)

Example 1293.mat. The small mask lies near the center of the image frame. Source [D], In[11], output 3 of 3.

## 6. Data quality assessment

The saved audit found **zero flagged files in each of 14 checks**, including unreadable files, invalid cjdata, missing or invalid IDs and labels, image problems, unavailable or invalid masks, image–mask shape mismatches and invalid or out-of-frame contours. The counts cell independently shows 3,064 usable images and zero missing labels or IDs. The exact-duplicate scan found zero groups and zero files in those groups. It fingerprints image dimensions, dtype and ordered pixel bytes using SHA-256. It does not evaluate near-duplicates or matches after cropping, resampling, recoding or cross-release duplication. [C, E]

The 15 unusual image sizes passed the validity checks because each image still matched its own mask. Their exclusive association with one class makes them a scientific concern even though the files are structurally usable. Quantitative contour agreement for the rest of the cohort, adjudicated annotation accuracy, duplicate patients under different IDs, and missing acquisitions are unresolved by this audit. [B, C, E, F]

### Structural and field validation

All 14 checks use the 3,064 candidates as the file-level denominator. Source [E].

| Check | Affected files |
| --- | ---: |
| Unreadable MAT file | 0 |
| Invalid cjdata structure | 0 |
| Missing or invalid patient ID | 0 |
| Missing or invalid class label | 0 |
| Unavailable image | 0 |
| Invalid image | 0 |
| Constant image | 0 |
| Unavailable mask | 0 |
| Invalid mask | 0 |
| Empty mask | 0 |
| Nonbinary mask | 0 |
| Image–mask shape mismatch | 0 |
| Invalid contour | 0 |
| Contour outside image | 0 |

### Cross-file validation

| Check | Count |
| --- | ---: |
| Patients with conflicting valid labels | 0 |
| Exact duplicate image groups | 0 |
| Files belonging to exact duplicate groups | 0 |

## 7. Potential biases and shortcut-learning signals

**Tumor location and size.** Each patient contributes one median per feature, and the table takes a median across patients within each class. Pituitary centroids clustered narrowly near the middle of the horizontal frame and lower on the image than the class medians for glioma and meningioma. Pituitary tumors also occupied the smallest median image fraction (0.61%), followed by meningioma (1.12%) and glioma (1.77%). These positions and areas may encode clinically informative anatomy and morphology. The coordinates are tied to the image frame and can also reflect imaging plane, orientation, positioning, field of view or slice selection. A coordinate-wise median can combine views within the same patient. The centroid plot uses one point per patient, with overlapping points possible. [F, H]

**Raw intensities and image borders.** The class median of patient-level median slice means was 547.65 raw units for glioma, 378.55 for meningioma and 278.61 for pituitary tumor. The values vary within classes and overlap in the boxplot. The class medians for the percentage of outer-border pixels that were exactly zero were 62.23%, 60.97% and 47.99%, respectively. MRI raw intensity differences can arise from tissue contrast or acquisition, reconstruction and processing. The zero-border feature measures the outermost pixel ring. It may reflect padding, framing or background encoding, and the saved evidence does not establish which mechanism produced it. [C, F]

**Dimensions and sampling.** The native 256 × 256 size provides a class-associated cue for a small subset. Resizing can remove explicit dimensions and still leave artifacts from the original field of view or interpolation. Unequal slices per patient produce different class shares and give patients with more slices more influence under slice-weighted sampling. Acquisition-site and imaging-plane variation were not quantified by class. The saved evidence contains no hypothesis test, independence adjustment for pooled pixels, or predictive baseline for any of these features. [A, C, F]

Location, adjacent anatomy and tissue displacement are plausible medically relevant context. A class-linked image dimension, border pattern or slice-selection practice could also help prediction while failing to generalize. The dataset exploration establishes associations only. Wallis and Buvat reported that tumor classification remained possible with tumor information excluded and proposed representative 2D slice selection as an explanation. This prior result motivates controls for the same dataset. The mechanisms and magnitude of any reliance in this project remain open. [G, H]

### Class medians of patient medians

One value per patient per feature. Relative coordinates range from 0 to 1. Source [F].

| Tumor class | Patients | Tumor area (% of image) | Relative column | Relative row | Mean intensity (raw) | Intensity SD (raw) | Zero pixels at boundary (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| meningioma | 82 | 1.12 | 0.52 | 0.3881 | 378.55 | 432.87 | 60.97 |
| glioma | 89 | 1.77 | 0.5025 | 0.4163 | 547.65 | 653.81 | 62.23 |
| pituitary tumor | 62 | 0.61 | 0.489 | 0.5278 | 278.61 | 216.26 | 47.99 |

### Patient-level features by tumor class

![Four boxplots compare the class distributions of slice count, tumor area, intensity and border zeros.](./09-patient-level-features-by-tumor-class.png)

Boxes summarize slices per patient and the within-patient medians for mask area, mean raw intensity and outer-border zeros. Source [F], In[14].

### Patient median centroids in the image frame

![The pituitary centroid points are tightly clustered around the central image column and lower than the other class medians.](./10-patient-median-centroids-in-the-image-frame.png)

Panels cover 82 meningioma, 89 glioma and 62 pituitary tumor patients. The row axis increases downward. Source [F], In[14].

## 8. Implications for the research hypotheses

- **H1 — Shortcut learning.** Class associations in resolution, border zeros and peripheral context create plausible routes for whole-image classification to succeed using cues outside the tumor. Compare the whole-image model with controlled extra-tumor inputs and perturbations on held-out patients.
- **H2 — Tumor localization.** Usable masks for every slice enable paired comparisons of whole images, tumor-only images and tumor-centered crops. The class differences in size and location make it important to define spatial scaling, context margins and absolute position explicitly. Any gain in generalization requires evaluation on unseen patients.
- **H3 — Accuracy versus reliability.** Unequal class weights and nuisance correlations motivate class-wise metrics, error analysis, calibration and performance under controlled changes in framing or masking. Reliability cannot be inferred from dataset counts or from a future overall accuracy score alone.
- **H4 — Explainability.** Masks and contours provide reference regions for localization comparisons. Report overlap and its variation by class, tumor size and prediction outcome. An explanation map is a spatial indicator. Causal reliance requires complementary controls such as targeted occlusion.
- **H5 — Contextual learning (optional).** The tumor-hidden panels demonstrate an intervention and its main confound, a hole that reveals size, position and shape. An independently trained hidden-image model estimates what information remains predictive. Occluding a trained whole-image model estimates sensitivity to the intervention. A matched non-tumor occlusion and a mask-only baseline can help distinguish these effects. [B, D, F–H]

None of these hypotheses is confirmed or rejected by the saved notebook. Every proposed comparison requires trained models, patient-separated evaluation and controlled inputs. [G]

## 9. Dataset suitability

The dataset meets the essential internal requirements for a provisional three-class, annotation-based comparison: patient grouping is available, all usable slices have consistent categorical labels and matching nonempty masks, and the release counts reconcile. The dataset can support paired experiments on the same patients and a reference for spatial explanations. [A–F]

The evidence remains limited to selected 2D slices from the documented clinical sources. It provides no cohort-wide physical orientation, per-file site or scanner strata, validated resampling history, independent clinical delineation review, or evidence of external generalization. The three-class scope excludes healthy controls and supplies no basis for a clinical detection claim. The first sample’s strong contour–mask overlap and the plotted examples are promising, while systematic concordance and dimensional subgroup checks remain necessary for final selection. The decision log still lists the dataset as provisional. [A, B, D, E, G]

## 10. Recommendations for Phase 4

These are proposals for review before any methodology is finalized.

1. **Resolve the size discrepancy.** Identify how many patients contributed the 15 smaller pituitary slices, verify whether any also have 512 × 512 slices and check metadata for spacing, acquisition and processing. Inspect these masks visually and quantify contour–mask concordance across classes and sizes. Compare a harmonized full-cohort analysis with a 512 × 512-only sensitivity analysis using predetermined patient assignments and clearly reported coverage. Preserve all originals. [A, B, E, F]
2. **Freeze the patient grouping and evaluation plan.** Audit patient disjointness and class coverage in each split. Validate the publisher’s cvind.mat index mapping and patient-level separation before considering it. If needed, use a class-stratified grouped alternative, subject to approval. Perform near-duplicate screening across partitions, fit preprocessing on training patients, and reuse patient partitions for every representation and comparison. [A, C, E, G]
3. **Isolate the information available to the classifier.** Compare whole-image and tumor-region arms under matched training conditions, consistent reporting and a prespecified transform policy. Define ROI extent and resizing independently of the 12-pixel display illustration. For the optional hidden arm or occlusion study, test mask-only, background/border-only and size-matched non-tumor occlusion where appropriate. Audit input dimensions and interpolation artifacts before interpreting performance. [D, F–H]
4. **Report patient-level performance and explanation quality.** Prespecify the patient aggregation rule. Consider patient-level balanced accuracy, macro-F1, per-class recall, class confusion and patient-resampled uncertainty, with slice results presented at their own grain. For explanation maps, consider IoU, Dice or attribution inside the mask with size-matched or position-aware baselines. Interpret model response to perturbations alongside explanation overlap. [C, F–H]
5. **Separate internal reproducibility from external generalization.** If reliable plane, site or device metadata become available, check class composition and performance within those strata. Consider external validation only after source compatibility and patient overlap can be assessed. [A, F, H]

## 11. Conclusion

The saved analysis establishes complete internal coverage at the reported grain, clear labels and patient groupings, usable masks for all slices, and descriptive differences between classes. The strongest data-specific concern is the small image-size subset confined to a single class. A second concern is the mismatch between patient and slice weighting, which matters for both training and evaluation. [A, C, E, F]

The cohort supports a provisional comparative study. Final selection depends on the smaller-image provenance, systematic annotation checks and an approved patient-level methodology. Controlled experiments are still needed to evaluate how a model uses tumor and extra-tumor information. [B, D, G]

## Evidence and verification record

**Saved-run status.** The notebook records one apparent sequence, In[1] through In[14], under a kernel labeled Python 3.12.16. Thirteen code cells have saved outputs and no saved output is typed as an error. The loader-definition cell In[5] is silent by design. The final notebook section remains an interpretation template. Completion status is inferred from the contents and cross-checks, rather than from counts alone. The saved artifact supplies no execution timestamp or code-to-output signature. The notebook cells were neither rerun nor modified for this report.

**Cross-checks.** The file inventory, readable count and usable count all reconcile to 3,064. The class counts sum to 3,064 slices and 233 patients, their saved percentages match the class totals at the displayed precision, and the size-by-class table reconciles with the overall size summary. The saved orientation diagram agrees with its IoU table at the displayed plotting precision. The other figures were visually compared with their adjacent tables and code. No contradiction was observed between those reviewed outputs. Individual pixel samples, each patient’s feature values, exact paths for the 15 smaller files, fold membership, near-duplicate results and a full-cohort contour-overlap table are absent from the saved outputs. The published README’s general dimension description is the identified evidence discrepancy.

**Figure handling.** The report reproduces the saved notebook PNG outputs. In four visual example panels, only the top title row was cropped to omit patient identifiers. Class and file references appear in the report captions. No underlying MRI data or repository documentation was altered.

**Notebook source** — notbooks/01_dataset_exploration.ipynb. The labels A–F identify the relevant sections and saved code cells at their stable cell IDs.

- **[A] Inventory and release metadata.** §3, In[2] (03-inventory). Includes the readme excerpt and directory counts. Public release reference and license. [Jun Cheng, brain tumor dataset, Figshare](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)
- **[B] Sample structure, orientation and loader.** §4, In[3] (04-schema) and In[4] (04-orientation-check), and §5, In[5] (05-loader).
- **[C] Dataset metadata, cohort and distributions.** §6, In[6] (06-scan), and §7, In[7] (07-counts), In[8] (07-intensities), In[9] (07-tumor-size).
- **[D] MRI and annotation figures.** §8, In[10] (08-plot-mri), and §9, In[11] (09-plot-annotations). MRI source credited to Jun Cheng. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **[E] Structural and cross-file audit.** §10, In[12] (10-audit).
- **[F] Patient-weighted comparisons.** §11, In[13] (11-patient-summaries) and In[14] (11-comparisons).
- **[G] Internal research context.** Phase 1 problem definition §3, Phase 2 scientific background §§2.2–2.6, and the project State and Decisions files. The provisional roadmap still labels Phase 1 as current. This report follows the task brief and PROJECT_STATE.md, which identify Phase 3.
- **[H] External scientific context.** These studies motivate interpretation and future controls. The numerical project findings above come from saved notebook outputs. [Cheng et al., tumor-region augmentation and partition](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0140381) · [Wallis and Buvat, prior Clever Hans study on the dataset](https://pubmed.ncbi.nlm.nih.gov/35063892/) · [Selvaraju et al., Grad-CAM](https://arxiv.org/abs/1610.02391)

### Metric definitions

| Metric | Definition | Report evidence |
| --- | --- | --- |
| Slice share (%) | Share of the 3,064 usable labeled slices in a tumor class. | Class distribution and patient representation |
| Patient share (%) | Share of the 233 unambiguously labeled patients in a tumor class. | Class distribution and patient representation |
| Image area (%) | Mask pixels equal to one divided by all image pixels in the slice, as a percentage. | Tumor mask area summaries |
| Polygon–mask IoU | Intersection of the rasterized contour and the supplied mask divided by their union on the inspection slice. | Orientation diagnostic for 1.mat |
| Exact duplicate image groups | Groups of two or more images whose shape, dtype and ordered pixel bytes have the same SHA-256 fingerprint. | Cross-file validation |
| Zero pixels at boundary (%) | Median across patients of each patient’s median percentage of pixels equal to zero in the outermost ring of the slice. | Class medians of patient medians |
| Relative column and row | Class medians of patients’ coordinate-wise median mask centroids, normalized to the image frame. | Class medians of patient medians |

### Evidence scope and provenance

- **Image dimensions and dtype by class.** §7, In[7]; §11, In[13], 11-patient-summaries. All usable slices. Pixel spacing of the 256 × 256 subset and its processing history are unverified.
- **Class distribution and patient representation.** §7, In[7], 07-counts; §11, In[13], 11-patient-summaries. 3,064 usable labeled slices and 233 patients with one valid class across usable slices.
- **Distribution of slices per patient.** §7, In[7], 07-counts. 233 unique patient identifiers on usable slices.
- **Per-slice intensity summaries.** §7, In[8], 07-intensities. 3,064 usable slices.
- **Tumor mask area summaries.** §7, In[9], 07-tumor-size. 3,064 usable annotated slices.
- **Orientation diagnostic for 1.mat.** §4, In[4], 04-orientation-check. One inspection slice (1.mat), meningioma. One example only. Patient-space orientation and full-cohort contour concordance are unknown.
- **Structural and field validation.** §6, In[6]; §10, In[12], 10-audit. All 3,064 MATLAB candidates. Exact hash equality does not measure near duplicates. Shape agreement and valid mask values do not establish clinical annotation accuracy.
- **Cross-file validation.** §10, In[12], 10-audit. 3,064 candidate images and 233 known patient IDs.
- **Class medians of patient medians.** §11, In[13]–[14], 11-patient-summaries and 11-comparisons. 233 unambiguously labeled patients (82 meningioma, 89 glioma, 62 pituitary tumor). Each displayed feature is available for every included patient. Coordinate-wise medians can combine slices in different planes. Raw intensities are in acquisition or storage units.
- **Saved report figures.** Extract the saved image/png MIME value from the cited code cell output. No notebook execution. The four example images are cropped only at the title row to omit patient identifiers.
