# Phase 2 — Scientific Background

**Project:** The Tumor Paradox: Can AI Be Right Without Looking at the Tumor?

**Status:** Completed (initial scientific background)

## 1. Objective

Understand the scientific foundations of brain tumor classification before selecting a dataset and developing deep learning models. The central objective is to investigate whether correct predictions necessarily depend on medically relevant tumor information.

## 2.1 — Brain Tumors

A brain tumor is an abnormal growth of cells in or around the brain. Tumors can be benign or malignant, primary or secondary.

Three illustrative tumor categories were studied:

| Tumor type | Origin | Typical characteristics |
|---|---|---|
| Glioma | Glial-lineage cells | Within brain tissue; may infiltrate surrounding tissue |
| Meningioma | Meninges | Often near the brain surface and well-defined |
| Pituitary tumor | Pituitary gland | Located at the base of the brain |

We distinguished three categories of image information:

- **Intrinsic tumor features:** shape, texture, boundaries and internal structure.
- **Medically relevant context:** anatomical location, edema and tissue displacement.
- **Potentially spurious features:** scanner artifacts, image borders and hospital markings.

**Key takeaway:** Information outside the tumor is not necessarily irrelevant. Anatomical context can contribute to legitimate classification decisions. The final tumor classes have not yet been selected.

## 2.2 — MRI Images

Magnetic Resonance Imaging (MRI) uses magnetic fields and radiofrequency pulses to generate detailed images of internal tissues without ionizing radiation.

### Anatomical planes

- **Axial:** horizontal cross-section.
- **Sagittal:** side-oriented cross-section.
- **Coronal:** front-oriented cross-section.

### Common MRI sequences

| Sequence | Main information |
|---|---|
| T1 | Anatomical details |
| T2 | Water-rich tissues and edema |
| T1ce | Contrast-enhancing tissue |
| FLAIR | Abnormal tissue signal with cerebrospinal fluid suppression |

### Computer vision perspective

- A 2D MRI slice is a matrix of pixel intensities; a 3D MRI volume consists of voxels.
- MRI intensity values are not necessarily limited to 0–255 and may vary across acquisition protocols.
- A 2D CNN processes slices, while a 3D CNN processes volumetric information.
- Common file formats include PNG, JPG, DICOM (`.dcm`), NIfTI (`.nii`, `.nii.gz`) and MATLAB (`.mat`).

### Tumor annotations

Classification labels identify the tumor type. Bounding boxes, contours and segmentation masks provide spatial information about the tumor.

Let `I` represent the original MRI and `M` a binary tumor mask:

| Experimental input | Representation |
|---|---|
| Whole MRI | `I` |
| Masked tumor-only image | `I × M` |
| Tumor-hidden image | `I × (1 − M)` |

Multiplication is element-wise. These equations illustrate binary masking, not ROI cropping. A tumor-centered crop can retain nearby tissue, whereas tumor-only masking removes intensities outside the annotated region.

**Key takeaway:** MRI sequences, orientations, acquisition characteristics and slice selection may introduce unintended predictive signals. Patient-level splitting is essential to prevent leakage between slices from the same patient.

## 2.3 — Convolutional Neural Networks (CNNs)

A CNN is a deep learning architecture that automatically learns spatial features from images.

A typical classification pipeline is:

```text
MRI → Convolution → Activation → Pooling → Feature representation → Classification
```

| Concept | Role |
|---|---|
| Kernel / filter | Learns spatial patterns |
| Convolution | Applies filters to input data |
| Feature map | Represents learned responses |
| Stride | Controls filter movement |
| Padding | Controls treatment of image boundaries and output dimensions |
| ReLU | Introduces non-linearity |
| Pooling | Reduces spatial dimensions |
| Receptive field | Input region capable of influencing an activation |
| Dense layer / classification head | Combines features to generate class scores |
| Softmax | Converts class scores into probabilities |
| Cross-entropy | Measures classification loss |
| Backpropagation and optimization | Update model weights to reduce loss |

Early layers tend to learn simple patterns, while deeper layers combine them into more complex representations. Excessive downsampling may reduce spatial detail and explanation precision.

Architectures discussed include custom CNNs, LeNet, VGG, ResNet, DenseNet and EfficientNet. None has been selected yet.

**Key takeaway:** A standard CNN is optimized for prediction correctness, not explicitly for medically relevant reasoning. High confidence does not guarantee reliable decision-making.

## 2.4 — Shortcut Learning

Shortcut learning occurs when a model exploits predictive rules that work in its original data environment but may fail when those relationships change.

Potential shortcuts in brain MRI classification include MRI sequence, imaging plane, scanner identity, hospital markings, image borders, resolution, patient identity, slice selection and preprocessing artifacts.

| Concept | Meaning |
|---|---|
| Spurious correlation | An association that may not represent the intended relationship or generalize |
| Clever Hans effect | Apparently intelligent predictions based on unintended cues |
| Overfitting | Excessive adaptation to training data |
| Data leakage | Improper access to information from evaluation data during model development |
| Distribution shift | A change in the statistical properties of data across environments |

### Investigating shortcuts

- Compare CNNs trained on complete MRI images and tumor-centered regions.
- Use explainability methods to investigate influential regions.
- Perform controlled occlusion tests on an existing model to study its sensitivity to tumor removal.
- Optionally train a separate CNN on tumor-hidden images to assess remaining predictive information.
- Evaluate on unseen patients and, if feasible, an independent external dataset.

Occlusion tests and training a separate tumor-hidden classifier answer different questions. Masking can introduce artificial boundaries or reveal tumor position, shape and size.

**Key takeaway:** High internal test accuracy can coexist with shortcut learning, even without patient-level leakage. Non-tumor information is not automatically a shortcut.

## 2.5 — Explainable AI and Grad-CAM

Explainable Artificial Intelligence (XAI) refers to techniques that help investigate model predictions.

Gradient-weighted Class Activation Mapping (Grad-CAM) generates a class-specific heatmap using gradients and convolutional feature maps.

```text
CNN prediction → Class-specific gradients → Weighted feature maps → Heatmap → MRI overlay
```

The heatmap can be compared with expert tumor annotations using provisional metrics:

| Metric | Purpose |
|---|---|
| IoU | Spatial overlap between a thresholded heatmap and the tumor mask |
| Dice coefficient | Similarity between highlighted and annotated regions |
| Energy inside ROI | Proportion of non-negative heatmap attribution inside the tumor |

**Key takeaway:** Grad-CAM can suggest influential image regions, but it does not establish causal reliance on those regions or prove model reliability. It should be combined with controlled experiments and quantitative analysis.

## 2.6 — Scientific Literature

The initial literature review connects our hypotheses with existing research.

| Reference | Contribution to the project |
|---|---|
| [Cheng et al. (2015) — Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition](https://doi.org/10.1371/journal.pone.0140381) | Annotated MRI dataset and the potential value of local tumor context |
| [Selvaraju et al. (2017) — Grad-CAM](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html) | Foundation for class-specific visual explanations |
| [Geirhos et al. (2020) — Shortcut Learning in Deep Neural Networks](https://doi.org/10.1038/s42256-020-00257-z) | Theoretical foundation of shortcut learning |
| [Arun et al. (2021) — Assessing the Trustworthiness of Saliency Maps for Localizing Abnormalities in Medical Imaging](https://pubmed.ncbi.nlm.nih.gov/34870212/) | Limitations of saliency-based explanations |
| [Wallis & Buvat (2022) — Clever Hans effect found in a widely used brain tumour MRI dataset](https://doi.org/10.1016/j.media.2022.102368) | Direct evidence of hidden bias in brain tumor classification |

### Central reference: Wallis & Buvat (2022)

The study used radiomic features and Support Vector Machines on the Cheng dataset, with patient-level separation. The results discussed in our review included:

| Experimental input | Reported mean accuracy |
|---|---:|
| Whole MRI | 86% |
| Segmented tumor | 86% |
| Tumor hidden | 87% |
| Skull outline | 74% |

The authors investigated bias associated with the expert selection of representative MRI slices. The study shows why classification performance alone is insufficient to establish reliance on tumor tissue.

A recent study attributed to Akter et al. (2026), *Tumour-Guided Attention with Mask-Supervised Pooling for Leakage-Aware and Explainable Brain Tumour Classification in MRI*, was also discussed as a possible reference on CNNs, tumor guidance and leakage-aware evaluation. Its bibliographic details and findings should be independently verified before formal citation.

### Provisional scientific contribution

Our project can be positioned as a controlled comparative study of whole-image and tumor-region CNN classification, investigating performance, generalization and spatial explainability on unseen patients.

Possible extensions include comparing ROI margins, comparing tumor occlusion with similarly sized non-tumor occlusion, and studying explanation alignment for correct versus incorrect predictions.

The fundamental research question has already been investigated in the literature. Our project should therefore be presented as a reproduction, comparison or extension of existing research rather than a claim of an entirely new discovery.

## 3. Scientific Principles for the Next Phases

- Use expert tumor annotations and patient identifiers where available.
- Prevent patient-level data leakage and use identical patient splits across experiments.
- Keep architectures and training conditions comparable.
- Investigate performance and explainability together.
- Distinguish useful anatomical context from potentially spurious features.
- Interpret Grad-CAM and occlusion experiments with their limitations in mind.
- Accept experimental outcomes even when they contradict the initial hypotheses.

## 4. Phase 2 Conclusion

A CNN can potentially classify a brain tumor correctly without relying primarily on its visible tissue. However, whether this reflects useful medical context or unreliable shortcut learning must be tested experimentally.

This phase establishes the scientific background for our five research hypotheses. No models have been trained, and no experimental results have been produced. The literature review is initial rather than exhaustive; the dataset, architectures, evaluation metrics and exact methodology remain provisional.

## 5. Next Phase — Dataset Selection and Exploration

The first candidate discussed is the [Cheng Brain Tumor Dataset (Figshare)](https://doi.org/10.6084/m9.figshare.1512427), containing 3,064 T1 contrast-enhanced MRI slices from 233 patients, across three tumor categories, with tumor annotations.

Phase 3 will investigate its structure, patient identifiers, tumor labels, segmentation masks, file formats, class distribution, potential biases and suitability for our experiments before making a final dataset selection.

**Phase 2 — Scientific background completed (initial version).**
