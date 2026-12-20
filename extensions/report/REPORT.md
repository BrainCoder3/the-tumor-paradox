---
title: "Beyond the Diagnosis"
subtitle: "Does AI Really See the Brain Tumor?"
date: "December 2026"
lang: en
institution: "ENSA Tétouan"
academic_year: "2026–2027"
keywords: "brain MRI, convolutional networks, patient-disjoint evaluation, dropout, augmentation, Grad-CAM, occlusion, fine-tuning"
documentclass: article
fontsize: 11pt
papersize: a4
geometry: margin=24mm
mainfont: Georgia
sansfont: Arial
monofont: Consolas
linestretch: 1.12
colorlinks: true
linkcolor: ReportNavy
urlcolor: ReportTeal
abstract: >-
  We investigated whether correct brain-tumor classification implies that a convolutional neural network focuses on the annotated lesion. From 3,064 contrast-enhanced MR images of 233 patients, we trained matched CNNs on full slices and expert-guided crops. On 35 held-out patients, macro F1 was 0.892 and 0.913. The paired improvement was 2.09 percentage points with a 95% interval from −11.64 to +16.24. Every Grad-CAM maximum was outside the tumor in 324 of 355 correctly classified full slices. Tumor occlusion reduced the annotated-class probability by 1.37 points more than matched controls, while all 35 patient labels persisted. The pretrained MobileNetV3 Small crop correctly classified 34 of 35 patients. We extended the study using the companion project's CNN with global and pyramid pooling, training each on visible and tumor-hidden images. Each of the four classifiers correctly classified 29 of 35 patients, including those trained with hidden tumor intensities. In an eight-arm regularization comparison, dropout and intensity augmentation did not improve the best validation macro F1 over the matched baseline in either input view. A separate logistic regression using only annotation geometry and the number of selected slices classified 21 patients correctly, with macro F1 of 0.603. These findings show how predictive scores, spatial attribution, and sensitivity to an input intervention describe distinct properties of the trained models. The experiments concern the internal dataset, and the extensions are exploratory comparisons on a previously evaluated test cohort.
---

## Abbreviations

| Term | Meaning in this report |
| --- | --- |
| AdamW | Adam with decoupled weight decay |
| CAM | Class activation map |
| CNN | Convolutional neural network |
| CI | Confidence interval |
| EDA | Exploratory data analysis |
| ECE | Expected calibration error |
| GAP | Global average pooling |
| Grad-CAM | Gradient-weighted class activation mapping |
| HDF5 | Hierarchical Data Format 5 |
| IoU | Intersection over union |
| IQR | Interquartile range |
| MRI | Magnetic resonance imaging |
| NLL | Negative log-likelihood |
| OOF | Out-of-fold |
| PID | Released patient identifier |
| ReLU | Rectified linear unit |
| ROI | Region of interest |
| SHA-256 | 256-bit Secure Hash Algorithm |
| SPP | Spatial pyramid pooling |

## Chapter 1. General Introduction and Problem Definition

Does a correct prediction of brain tumor type imply that a convolutional neural network (CNN) focused on the annotated tumor? A classifier can learn texture, shape, and intensity within a lesion. It can also learn associations with anatomy around the lesion or with how images were acquired and selected. Agreement with the reference diagnosis measures classification performance. Spatial attribution and controlled changes to the input provide complementary evidence about how the classifier arrives at its scores.

This project distinguishes meningioma, glioma, and pituitary tumor in selected, contrast-enhanced T1-weighted MRI slices from the Cheng dataset. Each slice contains an annotated tumor. One compact CNN receives complete slices. A second CNN receives a tumor-centered neighborhood derived from the expert mask. The comparison evaluates how this crop affects classification on held-out patients. Analysis of the complete-slice model measures where the predicted-class activation is concentrated and how the probability of the annotated class responds to occlusion. [3] [4]

We extended this question after reviewing the companion project, *The Tumor Paradox*, which uses a deeper custom CNN with global and spatial pyramid pooling. Its public implementation helped us distinguish architectural choices from choices about how an image is prepared. The extension asks how regularization affects the compact classifiers, whether simple annotation geometry already contains predictive information, whether predictions survive stronger occlusion tests, and what a CNN learns when it trains on images whose lesion intensities are hidden. The companion project and these new experiments have different patient partitions. Their individual results have to be interpreted within their respective protocols. [12] [13]

## Chapter 2. Scientific Background and Literature Review

Cheng et al. evaluated hand-crafted intensity and texture representations of segmented tumor regions. Their study found that expanding the tumor region to include adjacent tissue improved classification in their setting. That experiment motivates retaining a margin around the lesion in the CNN comparison. [4]

Wallis and Buvat studied selection bias in the same benchmark. Their experiments demonstrated that information associated with the selection of representative 2D slices supported strong classification in the absence of the original intratumoral appearance. The presence of such cues motivates an input intervention in this project. It also means that patient separation and assessment of image cues address different threats to validity. In another brain MRI setting, Yagis et al. showed that splitting slices independently can inflate scores when related slices from the same person appear in both training and testing. [6] [5]

Selvaraju et al. introduced Grad-CAM as a class-specific, coarse localization method based on the gradients of a class score with respect to convolutional feature maps. Arun et al. evaluated saliency methods on chest radiographs and found weaknesses in localization or reliability across all tested techniques. That study concerns a different imaging task and supports the methodological choice to quantify Grad-CAM against an annotation and examine model responses under perturbation. [7] [8]

### Regularization, pooling and probability quality

Training and validation loss can move in different directions as a CNN begins to fit examples that it has already seen. Regularization changes how that fit is obtained. Dropout randomly sets a fraction of activations to zero during training and leaves the network's evaluation behavior deterministic. Augmentation adds variation to training examples while retaining the class label. For MRI, even a plausible transformation needs a justification: changing contrast is different from moving anatomical structures, and moving an image and annotation independently would corrupt the training pair. We test intensity transformations and dropout separately so that their measured effects can be compared. [14] [15]

Global average pooling produces one mean value for each final feature channel. Spatial pyramid pooling combines this global mean with means over four coarse spatial bins. For a tumor-classification problem, the latter can retain relative information about where features occur. That information may help identify the tumor or allow a network to exploit anatomical position and framing. The companion project's model provides both options with a common convolutional backbone. [13]

The class with the highest estimated probability determines the classifier's predicted label. Probability quality can change even when that label stays fixed. Logarithmic loss penalizes small probabilities assigned to the true class, and the multiclass Brier score measures the squared distance between the predicted probability vector and the one-hot reference label. These measures complement F1 when comparing patient predictions or observing the changes after masking.

The project applies the course sequence at ENSA Tétouan. The Vision Training System exercise uses a shared training and validation interface to isolate the change being tested. We apply that principle by changing the input view under a common CNN protocol. [2] Week 1 connects data splits, losses, and generalization to the patient-disjoint evaluation. Week 3 supplies the chain rule and automatic differentiation used in training and Grad-CAM. Weeks 4 and 5 connect optimization and training curves to the choice of optimizer and the monitoring of validation. Week 6 maps to PyTorch modules, data loaders, and train/evaluation loops. Week 7 supplies convolution, stride, receptive fields, and pooling. The fine-tuning extension applies the transfer learning concept introduced in the Week 8 vision architecture homework. Week 9 provides the distinction between the bounding box used for the crop and the pixel mask used for spatial evaluation. [1]

## Chapter 3. Research Methodology and Project Roadmap

The project was developed in stages. The notebook established that an archived MRI and its mask could be loaded, paired and passed through a classifier. The primary benchmark compared whole and cropped inputs using two instances of the same CNN and evaluated frozen checkpoints. The transfer extension asked a separate question about ImageNet initialization within a single MobileNet architecture. After studying the companion report, we added a regularization experiment, a geometry-only baseline, a new analysis of patient predictions after occlusion, and an experiment with the companion repository's CNN. The local scripts share the same patient partition. The additional analyses are exploratory because the original test results were already known.

![Project roadmap. The same patient assignments guide preparation, model selection and the held-out analysis.](figures/project_roadmap.png){width=100%}

**Table.** Experimental questions and the observations used to answer them.

| Question | Comparison | Evidence unit |
| --- | --- | --- |
| Does access to a tumor-centered view improve classification? | Matched compact CNNs trained on full slices and crops | Macro F1 on 35 test patients and a paired interval |
| Where are positive class scores localized? | Predicted-class Grad-CAM peak and mask overlap on full slices | 420 held-out slices; patient-weighted overlap summaries |
| How sensitive is the prediction to tumor pixels? | Tumor occlusion and translated non-tumor control masks | Paired changes in true-class probability, weighted by patient |
| Does ImageNet initialization help within the transfer budget? | Matched random and pretrained MobileNet arms at each input view | Patient macro F1 with the same internal test cohort |
| What is the effect of regularization? | Compact CNN with and without dropout and intensity augmentation | Validation F1 and a secondary fixed-checkpoint test |
| Is there predictive signal without MRI texture? | Lesion geometry and slice count using a patient-level classifier | Patient F1, Brier score and paired uncertainty |
| Can the reference CNN learn from tumor-hidden images? | Matched visible and hidden training, crossed with two pooling rules | Secondary patient F1 and paired contrast |
| Do the frozen models retain their diagnoses after masking? | Shape-matched control and alternative mean fill | Patient label transitions and probability changes |

Three hypotheses guide the analyses. **H1** is that training on expert-guided crops improves patient-level macro F1 relative to training on complete slices. **H2** is that correct slice classification can coexist with a Grad-CAM maximum outside the annotated tumor. The test records the frequency of this pattern and quantifies the activation mass over the full mask. **H3** is that masking the tumor reduces the annotated-class probability more than masking comparable non-tumor regions. A weak spatial overlap under H2 and a positive occlusion contrast under H3 can coexist because the two analyses probe different properties of a fixed model.

### Relationship to the reference repository

The public teammate repository, *The Tumor Paradox*, was inspected at commit `d5f78fa23fb979fa6ba0c45da445d6675b79c539`. The local checkout in `upstream_reference/` returns that exact commit. Its README identifies the Cheng MRI dataset and credits its CC BY 4.0 license. GitHub's repository metadata records the software license as null. The upstream README also records that the original MRI files, approved split manifests, and dataset integrity baseline were excluded from Git. The pinned checkout supplies the reference architecture for the local context experiment. The two projects' previously reported classification numbers retain their respective evaluation populations and training conditions. [Reference repository and README](https://github.com/OUSSAMA-444444/the-tumor-paradox/tree/d5f78fa23fb979fa6ba0c45da445d6675b79c539)

**Table.** Original companion protocol and the local primary compact-CNN protocol.

| Study decision | Teammate's original study | Local primary compact CNN study |
| --- | --- | --- |
| Dataset partition | 186 development patients, 47 held out; 2,445 and 619 slices | 163 training, 35 validation and 35 test patients; 2,150, 494 and 420 slices |
| Development | Five patient-disjoint folds, region margin pilots, common 15-epoch final fits | One fixed stratified training and validation split; 16 epochs per model |
| Input representation | Native slices and native rectangular expert-guided crops | Entire slices and square expert-guided crops resized to 128 × 128 |
| Intensity normalization | Per-slice nonzero-foreground z-score | Per-slice nonzero-foreground 1st and 99th percentile clipping and scaling |
| Architecture | Four blocks of two convolutions with GroupNorm; global average or spatial pyramid pooling | Four convolutions with BatchNorm and global average pooling |
| Optimization | AdamW at 0.0003, cosine schedule, effective batch size 16, controlled augmentation | AdamW at 0.001, batch size 32, deterministic image preparation |
| Prediction and statistics | Mean slice probabilities by patient; 5,000 class-stratified bootstrap replicates | Mean slice probabilities by patient; 2,000 class-stratified bootstrap replicates |
| Spatial analysis | True-class Grad-CAM and occlusion of models on the 186 development patients | Predicted-class Grad-CAM and annotated-class occlusion response on the 35 held-out patients |

Sources for the table are the pinned [training configuration](https://github.com/OUSSAMA-444444/the-tumor-paradox/blob/d5f78fa23fb979fa6ba0c45da445d6675b79c539/configs/training.json), [preprocessing configuration](https://github.com/OUSSAMA-444444/the-tumor-paradox/blob/d5f78fa23fb979fa6ba0c45da445d6675b79c539/configs/preprocessing.json), and [evaluation configuration](https://github.com/OUSSAMA-444444/the-tumor-paradox/blob/d5f78fa23fb979fa6ba0c45da445d6675b79c539/configs/evaluation.json), and the teammate's submitted report, *The Tumor Paradox*, printed pages 14–23, 29–40. In that report the crop with global average pooling (B1) achieves the highest held-out patient macro F1, 0.9766, with 46 of 47 patients correctly classified. Both whole-slice pooling variants obtain macro F1 of 0.9619. The crop improvement over its matching global-pooling model has a paired interval spanning −5.02 to +9.09 percentage points (printed pp. 33–35). Each estimate belongs to its own patient and model protocol. Comparing the implementations directly requires evaluation on identical patients under a common protocol.

## Chapter 4. Dataset Selection and Exploratory Data Analysis

The analysis uses version 8 of Jun Cheng’s public Figshare release. The source study describes MRI acquisitions from two Chinese hospitals between 2005 and 2010 and manual delineation of tumor boundaries. Of the 3,064 source slices, 708 show meningioma, 1,426 glioma, and 930 pituitary tumor. The released patient identifiers give 82, 89, and 62 patients respectively. [3] [4]

**Table.** Class representation and the number of slices contributed by each patient.

| Class | Slices | Patients | Median slices per patient | Range |
| --- | ---: | ---: | ---: | ---: |
| Meningioma | 708 | 82 | 6.5 | 1–21 |
| Glioma | 1,426 | 89 | 17 | 2–38 |
| Pituitary tumor | 930 | 62 | 15 | 1–25 |
| Total | 3,064 | 233 |  |  |

Glioma accounts for about 47% of slices and 38% of patients. Patient contributions also vary within each class. Slice accuracy therefore gives more weight to patients with longer series. This supports evaluating the primary endpoint after aggregation by patient and keeping the full distribution of per-class outcomes.

![Class distributions measured in slices and by unique patients. Counts come from the prepared inventory.](figures/dataset_profile.png){width=100%}

The three labels refer to different tumor families. Meningiomas commonly originate near the dura, gliomas within brain tissue, and pituitary tumors in or near the sellar region. The anatomical distributions give a plausible reason to examine spatial context as a predictive cue. The MRI slices show only one contrast and a selected plane, so their pixel coordinates cannot establish an anatomical coordinate system. [4] [6]

![One training slice per class, chosen near the median prepared-mask area within its class. Cyan outlines identify the annotation used by the crop and spatial analyses.](figures/class_examples.png){width=100%}

**Table.** Lesion size and location on the prepared full-slice grid, described by patient.

| Class | Median area [IQR], % of frame | Median centroid x | Median centroid y |
| --- | ---: | ---: | ---: |
| Meningioma | 1.28 [0.73, 2.19] | 0.520 | 0.387 |
| Glioma | 1.98 [1.32, 2.84] | 0.502 | 0.415 |
| Pituitary tumor | 0.72 [0.51, 1.00] | 0.489 | 0.527 |

For each patient we first took the median descriptors across their slices and then summarized patients within each class. Values are relative to the 128 × 128 frame. The y-coordinate increases down the displayed image. Acquisition plane and source spacing were unavailable at the level needed to explain these differences. Their main use here is to motivate the simple geometry-based classifier in the extended experiments.

## Chapter 5. Dataset Validation, Splitting, and Preprocessing

The four official ZIP archives passed the published MD5 checks. The data reader extracts the image, binary tumor mask, numeric label, and patient identifier from the MATLAB structure `cjdata`. It transposes the HDF5-loaded arrays from MATLAB storage order consistently for image and mask, decodes the character codes in `PID`, and maps source classes 1–3 to model classes 0–2. The preparation step verifies unique numbered slices, valid labels, finite intensities, square images, and matching image and mask dimensions. Each slice must have a nonempty binary mask, and each patient must have a consistent class. The size audit found 3,049 slices at 512 × 512 and 15 at 256 × 256. The preparation script's inspection output shows a training example of each class with its mask contour and corresponding crop.

The unit of allocation is the patient. A stratified split with seed 42 assigns about 70% of patients to training. A second class-stratified split divides the remaining patients equally between validation and test. The resulting manifest records the slice index, patient identifier, label, and assignment. It verifies that every patient occurs in a single partition and that all partitions contain all three classes. A SHA-256 fingerprint of each decoded image before normalization rejects pixel-identical arrays that cross partitions. These checks address overlaps under the released IDs and exact repetitions of the decoded arrays. Unidentified repeat patients and near-duplicates fall outside their scope.

**Table.** Patient-disjoint partitions used by the local scripted experiments.

| Partition | Patients | Slices | Meningioma patients | Glioma patients | Pituitary tumor patients |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 163 | 2,150 | 57 | 62 | 44 |
| Validation | 35 | 494 | 12 | 14 | 9 |
| Test | 35 | 420 | 13 | 13 | 9 |
| Total | 233 | 3,064 | 82 | 89 | 62 |

The same manifest indexes the complete-slice and crop arrays. Both models are evaluated on the same 35 held-out patients. These patients’ slices also supply the Grad-CAM and occlusion analyses. The split is internal to the Cheng release and shares its acquisition and slice-selection conventions.

### Image preparation and paired inputs

Following the source study’s percentile scaling, preparation uses the first and ninety-ninth intensity percentiles, computed here on nonzero pixels in the original slice. Subtracting the lower percentile, dividing by the range, and clipping maps pixels to [0, 1]. Originally zero-valued pixels remain zero. A degenerate percentile range triggers a fallback to the image minimum and maximum. Constant or empty images fail validation. Both views share the intensity transform computed from the original slice. Preparation stores the normalized value rounded to an unsigned eight-bit integer, then model loading converts it to `float32` and divides by 255. Scaling requires only the current slice’s intensities. [4]

The complete-slice view preserves the field of view. For the crop, the annotation’s tight bounding box defines its center. With width w and height h, the nominal crop side is ceil(1.4 × max(w, h)), corresponding to a margin of 20% of the longest box side on each side. The side is capped by the native frame size. The square is placed as close to the box center as the image bounds allow. This square is extracted from the already normalized slice, then resized to 128 × 128 pixels by bilinear interpolation. The complete slice is resized to the same dimensions with the same interpolation. Each model receives a single intensity channel. The crop changes the visible anatomical context and the scale of the lesion at the model input. It also assumes a human-provided annotation at inference.

![A prepared example from slice 3054. The same MRI supplies the full image and the 20%-margin square crop, and the contour comes from the expert mask.](figures/data_example.png){width=100%}

For spatial evaluation the mask must align with the 128 × 128 complete-slice representation. Where the native dimensions divide evenly into the target grid, a cell is marked positive if any corresponding source pixel belongs to the tumor. This preserves small lesions after downsampling and can slightly expand the measured boundary. The general fallback uses nearest-neighbor mask resizing. These resized masks support attribution measurement and occlusion. The CNN’s training inputs consist of intensity images and class labels.

## Chapter 6. Deep Learning Architecture and Experimental Design

### Compact CNN and learning objective

The model processes batches shaped B × 1 × 128 × 128. A convolution applies shared filters to local windows. Initial layers can respond to intensity transitions and local texture, while later layers combine such patterns over a larger receptive field. Stride and max pooling progressively reduce the spatial grid. Batch normalization follows each convolution and is followed by ReLU, defined by max(0, x). At evaluation, normalization uses the running training statistics. Global average pooling calculates the mean of each final activation channel across its 16 × 16 grid. The 64 resulting features feed a linear layer that emits three class logits. Each model contains 35,187 trainable parameters.

**Table.** Spatial shapes and channel counts of the shared compact CNN.

| Stage | Configuration | Output per image |
| --- | --- | --- |
| Input | One intensity channel | 1 × 128 × 128 |
| Convolution 1 and pooling | 12 filters, 5 × 5, stride 2, padding 2, then normalization, ReLU, and 2 × 2 max pooling | 12 × 32 × 32 |
| Convolution 2 and pooling | 24 filters, 3 × 3, stride 1, padding 1, then normalization, ReLU, and 2 × 2 max pooling | 24 × 16 × 16 |
| Convolution 3 | 40 filters, 3 × 3, stride 1, padding 1, then normalization and ReLU | 40 × 16 × 16 |
| Convolution 4 | 64 filters, 3 × 3, stride 1, padding 1, then normalization and ReLU | 64 × 16 × 16 |
| Classifier | Global average pooling and a linear layer | Three logits |

For slice logits $z$, the probability of class $c$ is $p_c = \exp(z_c)/\sum_j \exp(z_j)$. With reference class $y$, cross-entropy is $-\log(p_y)$, and the optimization objective is the mean over a batch of slices. PyTorch cross-entropy receives logits directly. Backpropagation uses automatic differentiation to compute parameter gradients, then AdamW updates the parameters using adaptive gradient moments and decoupled weight decay. Slice-wise optimization gives a patient with more slices more training observations, while the primary evaluation gives each patient one prediction. [9] [1]

### Controlled transfer learning design

The main experiment isolates input framing within a compact custom CNN. A second experiment studies initialization using MobileNetV3 Small, an architecture designed for low-resource CPU inference. Both input views are crossed with two initializations, official ImageNet-1K weights and random weights. This makes it possible to compare initializations within a single architecture and a single adaptation policy. The four runs use the same data preparation and patient assignments as the main study. [10] [11]

The 128 × 128 grayscale image supplies the values for all three color channels. Each channel is standardized with the ImageNet mean and standard deviation used by TorchVision. The MRI dimensions and field of view remain those of the prepared input. Each MobileNet instance uses the first nine feature modules as a fixed encoder, including their normalization statistics. The remaining feature modules, global pooling and a new three-class head form the trainable stage. The model has 190,520 frozen parameters and 738,219 trainable parameters. The head starts from the same seed in all arms. The frozen encoder runs once per slice, and its fixed activation is reused during the four training epochs. A checkpoint check confirmed a change in the weights of the first trainable backbone module in all four arms.

### Reference architecture and tumor-hidden training

We downloaded the original companion repository and pinned commit `d5f78fa23fb979fa6ba0c45da445d6675b79c539`. Its `src/models.py` defines four blocks, each with two 3 × 3 convolution, GroupNorm and ReLU sequences. The channel widths are 16, 32, 64 and 128. Its global average pooling classifier (A1) contains 294,099 trainable parameters. The spatial pyramid pooling classifier (A2) contains 295,635. We instantiate both directly through their original model factory. The original checkout remains intact. [13]

Our local adapter constructs two input conditions from the aligned prepared whole-frame images and tumor masks. We compute the mean and standard deviation using nonzero pixels outside the tumor in every slice and apply the same transformation in both conditions. In the visible condition the tumor pixels enter the model. In the hidden condition their normalized intensities are replaced by zero, the mean of the observed non-tumor foreground under this normalization. The images are then area-resampled from 128 × 128 to 64 × 64 for the CPU experiment. Masking comes before this second resizing step, and the inputs are identical outside the tumor before that resize. The earlier raw-to-128 normalization, quantization and resampling may have retained information from the original lesion in boundary pixels or overall intensity statistics. Both conditions also use the expert mask to compute non-tumor normalization. The hidden condition retains the shape and location of the replaced region.

### Compact CNN regularization experiment

The compact architecture was also trained with a dropout layer applied to its pooled 64-dimensional descriptor. A two-factor comparison crosses dropout probabilities of 0 and 0.2 with training-only intensity augmentation enabled or disabled. The contrast operation applies on 30% of slices, with a factor sampled uniformly from 0.9 to 1.1 around the foreground mean. The noise operation applies independently on 30% of slices, with zero-mean Gaussian noise and a standard deviation sampled uniformly between 0.01 and 0.05 on the [0, 1] intensity scale. Pixels outside positive-valued image support stay at zero and transformed intensities are clipped to [0, 1]. The augmentation preserves the prepared image geometry. We avoided rotation in this factorial experiment because a rotation after the tight crop could remove lesion pixels. Both whole-image and crop models receive the same combinations with the same patient assignment and paired seed. Dropout is disabled during validation and testing. Every fit receives eight epochs. The original 16-epoch benchmark remains a separate comparison. [14] [15]

## Chapter 7. Software Engineering and Project Organization

### Data contracts and entry points

The scripts make the split manifest a shared contract. Each row records one prepared image index, one patient, one class and one partition. A paired image array uses the same index for both input views. The evaluator checks that the current manifest agrees byte for byte with the copy saved by training before reusing a checkpoint. A second preparation from the four source archives reproduced the same assignments.

**Table.** Main program inputs and outputs.

| Program | Reads | Writes or reports |
| --- | --- | --- |
| `data.py` | Four source archives and their MATLAB records | Patient manifest, paired images, masks and inspection |
| `train.py` | Prepared array and manifest | Two checkpoints, learning histories and test patient scores |
| `explain.py` | Whole-slice checkpoint and prepared masks | Slice and patient attribution, control contrasts and examples |
| `transfer_learning.py` | Paired arrays, the same split and official weights | Four model states, predictions and paired test intervals |
| `regularization.py` | Paired arrays and fixed training/validation partitions | Eight trained checkpoints and matched policy scores |
| `context_ablation.py` | Prepared images, masks, manifest and pinned reference models | Four visible/hidden checkpoints and paired test scores |
| `shortcut_baseline.py` | Masks and patient manifest | Geometry/count predictors, patient probabilities and development CV |
| `enhance_attribution.py` | Frozen compact and MobileNet whole-image models | Full condition probabilities, retention and class-target comparisons |
| `calibration.py` | Compact checkpoints, development data and archived test probabilities | Temperatures selected on validation and probability-quality analysis |
| `verify_results.py` | Frozen runs and prepared arrays | An independent check of archived metrics and explanations |
| `report/make_figures.py`, `report/make_enhancement_figures.py` | Data and experimental outputs | English figures used in this document |

### Reproduction checks

The project includes a replay for the primary models, as well as commands that write to a fresh run directory. The replay compares predicted patient probabilities, class counts, aggregate test metrics and Grad-CAM statistics against the stored outputs. The transfer script verifies the downloaded weight file before adapting its backbone. Appendix C lists the locations required to reproduce the benchmark or inspect a recorded result.

The executed notebook `mon_projet/02_extended_experiments.ipynb` displays the saved metrics and figures for inspection.

## Chapter 8. Training Strategy and Computational Setup

### Training, model selection and test statistics

Both variants train from scratch for 16 epochs in the CPU benchmark. They share the initial parameter state, batch size of 32, AdamW learning rate of 0.001, seed 42, and reproducible shuffled order of the same training slices. Their subsequent weights and normalization statistics are learned separately. Image preparation is deterministic throughout training. A validation-only run provides an integration check before the longer benchmark. The full benchmark saves the checkpoint with the highest patient-level validation macro F1. A strict-improvement rule retains the earlier checkpoint in a tie. Test scores come from the selected checkpoints in evaluation mode.

For patient $i$ with $n_i$ slices, the classifier averages the $n_i$ softmax probabilities class by class and selects the class with the highest mean. This gives one prediction per patient. For a class c, F1 is 2TP / (2TP + FP + FN). Macro F1 averages the three class scores with equal weight. The saved metrics also include accuracy, per-class recall, balanced accuracy, and confusion matrices. A simple comparator always predicts the class most frequent among the training patients.

The primary comparison is the crop model’s test macro F1 minus the full-slice model’s test macro F1. A paired bootstrap draws patients with replacement within each annotated class and evaluates both sets of predictions on the same draws. It repeats this step 2,000 times and uses the 2.5th and 97.5th percentiles of the paired differences. This interval summarizes sampled-patient variability conditional on the selected models and partition. Variation across seeds, alternative training cohorts, and independent sites requires additional experiments.

### Transfer training and checkpointing

AdamW uses a learning rate of 0.001 and a batch size of 32. The training order is controlled with seed 42. As with the compact CNN, validation macro F1 by patient selects each checkpoint. The script selects all four checkpoints before scoring the test split and writes the joined probabilities used for paired comparisons.

### Training and selection in the extended experiments

The regularization grid and reference-CNN comparison use validation macro F1 to select the earliest epoch achieving the highest value. In the new reference-CNN fits, AdamW starts at 0.0003, with decoupled weight decay 0.01 on convolution and linear weights and zero decay on biases and GroupNorm weights. Cosine annealing reduces the learning rate toward 0.00001. The short CPU budget, fixed 64 × 64 frame and batch size of 32 differ from the companion report's native-resolution training. These changes define a local adaptation of the architecture and prevent direct reproduction claims about its previous scores. [13]

We kept the new test inputs outside both training loops until their candidate checkpoints had been saved. The test cohort had already been used for the earlier analyses. We therefore describe the new test comparisons as secondary within-dataset results, using validation to decide which regularization policy to carry forward. The same 35 patients must appear in each paired comparison. Repeated development partitions and retraining under independent seeds would help measure additional variability. The patient-level separation and repeated assessment follow the reporting priorities described in CLAIM. [16]

### Execution environments

The exploratory notebook ran in VS Code using a Python kernel in WSL Kali. The scripted primary run used Python 3.14 and PyTorch 2.10.0 CPU on Windows. The adaptation run also used TorchVision 0.25.0 CPU. Using separate environments made interpreter selection an explicit check before training. The saved experiments, split and checkpoint decisions can be reproduced from the commands in Appendix C.

## Chapter 9. Development Difficulties, Errors, and Solutions

The original development record covers the notebook and the first scripted study. The exploratory notebook made it possible to follow one MRI slice from the raw archive to the logits of a CNN. It then compared the two views after one epoch using accuracy per validation slice. The scripted experiment applied a fixed preprocessing protocol, trained two models for 16 epochs, and used patient-level macro F1 for checkpoint selection and final comparison. Several issues became visible only when the notebook and the scripts were checked at their own scales.

### Recovering the source data and establishing a working environment

The Figshare data arrived in four ZIP archives. The restricted terminal initially failed to resolve the Figshare and PyTorch hosts. The combined Figshare download also returned a site verification response. The development log records a recovery through the official version 8 metadata, which supplied the four individual download links and their MD5 checksums. Interrupted downloads were kept as partial files and resumed. After all four downloads completed, each archive matched its published checksum. This confirmed that later discrepancies could be investigated against a known set of source files.

The notebook and scripted experiment had different environment checks. An activation command in the notebook workflow pointed to a path that did not exist. The actual environment was under `~/asr-env`. Once activated, it supplied the Python kernel used from VS Code. A Python expression entered at the Bash prompt had produced a syntax error, so the archive inspection was moved into a notebook code cell. In the Windows environment for the scripts, `h5py` and `torch` were initially unavailable. The PyTorch download was interrupted, and an import attempted before the installation completed failed while loading `_C`. Resuming the official CPU wheel separately and installing it from the completed file resolved the package problem. A successful import reported PyTorch `2.10.0+cpu`, and `pip check` confirmed that the installed dependencies were consistent.

### Verifying that the MRI and annotation describe the same pixels

The first successful read opened `1.mat` directly from its archive with `ZipFile` and inspected the `cjdata` group with `h5py`. This exposed the individual fields for the grayscale image, tumor mask, patient identifier, and class. The first attempt to draw the tumor overlay raised a `NameError` because the mask had not been loaded into the kernel. Re-running the cell that read the image and mask created both arrays. The resulting contour gave an immediate visual check of the region used for the crop. On this example, the mask occupied 1.74% of the entire slice, including the background in the denominator. The tight bounding box produced a 77 × 113-pixel crop from the 512 × 512-pixel image.

Matching array dimensions alone could still conceal an axis error. In the scripted preparation, the development log compared the HDF5 mask with a rasterization of the original MATLAB `tumorBorder` coordinates on 26 slices from two archives. The median intersection over union rose from approximately 0.0014 to 0.996 after correcting the axis convention. The same transposition was applied to both the image and the mask. The full inventory also showed that the files had two native dimensions, with 3,049 slices of 512 × 512 pixels and 15 slices of 256 × 256 pixels. The preparation therefore used the dimensions stored with each image. On the final 128 × 128 grid, a mask cell is marked if it covers at least one annotated source pixel. This preserves small tumors at the cost of a possible slight expansion of the boundary.

### Moving from individual slices to batches and a working CNN

The first five `.mat` files shared patient identifier `100360`. That observation explained why shuffling files before splitting them would be risky. The inventory assigned each patient to one stratified split, then assigned every slice from that patient to the same split. The three pairwise patient intersections were empty, and the assignments covered all 233 patients. The training group contained 2,150 slices from 163 patients. The validation and test groups each contained 35 patients, with 494 and 420 slices respectively. The scripted preparation also checked for exact pixel duplicates between partitions. These checks addressed two distinct sources of leakage, repeated patients and duplicated images.

![Saved English-language notebook output showing the patient set intersections and complete coverage check.](../mon_projet/captures/english/13-verify-patient-split.png){width=100%}

Preparing a training example exposed an interface error. The notebook's `read_slice` function returned a dictionary. Calling `.astype()` on that dictionary raised an `AttributeError`. The corrected code converted `sample["image"]` to `float32`, normalized the full slice, then used `sample["mask"]` to crop the normalized image. For `1.mat`, observed intensities changed from 0–3,366 to 0–1. The notebook resized each view to 224 × 224 and added a grayscale channel. A real batch confirmed shape `[8, 1, 224, 224]` and `torch.float32` for both views, and shape `[8]` and `torch.int64` for the targets. Returning both views and their target together kept them paired when the data loader shuffled examples.

The initial CNN reached the classifier with 16 features after pooling and flattening, while the linear layer expected 64. The resulting matrix multiplication error made the mismatch visible. The corrected network defined and called the 32-channel and 64-channel blocks after the 16-channel block. Global average pooling then left 64 features per example. Running both batches through the model produced `[8, 3]` in each case, confirming that each input slice yielded one logit for each tumor class. This check was completed before running a full training epoch.

### Making the training and validation results interpretable

An early training draft averaged the two views in one model and reported the loss of the last mini-batch. The corrected notebook trained one CNN on full slices and another on tumor crops, starting each with the same initialization seed and Adam settings. Each epoch summed the batch mean losses after multiplying them by their batch sizes and divided by the number of slices seen. This calculation gave every slice equal weight, including those in the smaller final batch. The first epoch covered all 2,150 training slices for each model. Evaluation covered all 494 validation slices. The full-slice model classified 293 correctly and the crop model classified 308 correctly, giving 59.31% and 62.35% slice-level validation accuracy. These are one-epoch notebook results obtained with 224 × 224 inputs, a tight tumor crop, and a three-block CNN.

The final scripts used 128 × 128 inputs, a square crop with a margin, and their own shared CNN architecture. They selected checkpoints using validation macro F1 per patient. The full-slice F1 fell from 0.790 at epoch 5 to 0.191 at epoch 7 while the training loss fell from 0.342 to 0.263. The record establishes the divergence while leaving its precise cause unresolved. The model eventually reached its best validation F1 of 0.814 at epoch 12. Retaining the full curves and recording the selected checkpoint preserved evidence of both the instability and the selection decision. Variable epoch durations on CPU and the absence of progress output during the explanation step also made the run difficult to follow. Completion was verified through the saved checkpoints, metrics, and explanation files for all 420 test slices.

### An installation problem during the transfer extension

The official ImageNet checkpoint used the extension `.pth`. At the original download location, Python tried to interpret the binary checkpoint as path configuration during startup. Moving the file into a dedicated weights subdirectory restored startup. The training script then checked the downloaded bytes against the pinned SHA-256 digest before loading them. The four completed runs and their prediction file verified the recovery.

**Table.** Selected development incidents and their verification.

| Observed symptom | Corrective step | Confirming observation |
| --- | --- | --- |
| Interrupted archive transfers and inaccessible combined download | Used the four individual official links and resumed incomplete files | The four files matched their published MD5 values |
| Misaligned contour after decoding MATLAB arrays | Tested array orientation against independently rasterized source contours | Median mask–contour IoU rose from 0.0014 to about 0.996 on the audited subset |
| `AttributeError` while calling `.astype()` | Converted the array held in the sample dictionary | Both input batches had shape `[8, 1, 224, 224]` |
| Linear head received 16 features and expected 64 | Added the 32- and 64-channel convolutional blocks to the forward path | Both batches produced `[8, 3]` logits |
| Per-epoch loss reported the final mini-batch | Accumulated each batch mean weighted by its number of slices | The log counted all 2,150 training slices in the epoch |

### Reconstructing the companion experiment and managing CPU time

At the beginning of the extension we attempted to inspect the GitHub repository. The first network request from the restricted command environment failed with a DNS resolution error. The repository was available through the GitHub connector, and a local clone subsequently completed. Listing the returned files showed that the package contains model definitions and analysis notebooks but does not distribute the raw MR images, accepted split manifests or the integrity baseline. We had to decide whether an exact numerical reproduction was feasible before changing code. The solution was to record the reference commit, use its original model factory in a separate adapter, and continue with our already checked patient partition. A synthetic forward pass on two single-channel 64 × 64 tensors yielded a `[2, 3]` output for each pooling variant.

There was also a computational constraint. The Windows PyTorch installation exposed eight logical CPU threads and no CUDA device. Running multiple training and analysis experiments increased the elapsed time per epoch. We limited the thread count per process, recorded progress after each completed fit, and used small, fixed budgets for the extension. The regularization experiment preserves the same budget for every comparable arm, and the reference architecture comparison applies the same lower-resolution input to visible and hidden variants. These reductions were part of the comparison protocol, with their consequences recorded alongside the results.

Our earlier occlusion summary stored changes in class probabilities. It did not by itself tell us how many patient-level argmax labels changed. We addressed that missing output by retaining each condition's full three-class probability vector, checking exact patient coverage and replaying the original predictions. This gave us a direct patient-level measure of label retention alongside the previous probability-based measure.

## Chapter 10. Training Results and Experimental Analysis

### Notebook feasibility comparison

The early notebook was a useful check on the path from a MATLAB file to a trainable tensor. It used a three-block CNN, per-slice min–max scaling, tight crops and a 224 × 224 grid. Each view received one epoch on 2,150 training slices, and both were then measured on the same 494 validation slices. The notebook stored the executed outputs below.

**Table.** Notebook comparison after one epoch per view on the same validation slices.

| Input view in the notebook | Mean training loss | Mean validation loss | Validation accuracy by slice |
| --- | ---: | ---: | ---: |
| Full slice | 1.0305 | 0.9396 | 293 / 494 (59.31%) |
| Tight tumor crop | 0.8928 | 0.6938 | 308 / 494 (62.35%) |

The crop run made 15 more correct slice predictions in that validation set. The 3.04-point increase established a working comparison in the notebook. The formal benchmark below uses a different input size, crop, normalization, network, optimizer and duration. Its endpoint gives one vote to each patient.

### Learning curves and checkpoint selection

![Loss and patient-level validation F1 over the 16 training epochs of each custom CNN. The circles on the F1 curves show the checkpoints used for the held-out evaluation.](figures/learning_curves.png){width=100%}

Both training losses were lower at epoch 16 than at epoch 1. The full-slice loss went from 0.736 to 0.124 and the crop loss from 0.638 to 0.227. Validation was less steady. The full-slice patient macro F1 fell from 0.790 at epoch 5 to 0.191 at epoch 7 while its training loss also fell. Training loss and validation F1 quantify different things and are measured on different patients. The run log cannot establish the cause of that fluctuation.

The full-slice checkpoint at epoch 12 had a validation F1 of 0.814. The crop reached 1.000 at epoch 11 on 35 validation patients and finished at 0.908. These values selected stored weights. The test numbers below were computed after this choice with the weights fixed.

### Transfer validation and selected epochs

In the transfer extension, validation chose epoch 3 for each ImageNet arm. Patient-level validation macro F1 was 0.9230 with full slices and 0.9740 with crops. The random arms tied at their first selected validation F1 across all four epochs. Their recorded values were 0.1702 and 0.1364. Both the completed budget and the selected checkpoints are listed in Appendix A, since four completed epochs can yield a checkpoint from an earlier epoch.

### Training the companion CNN on visible and hidden images

The four reference-architecture fits completed five epochs each. The global-average model's validation macro F1 reached 0.839 at epoch 3 in both image conditions. The pyramid model obtained 0.872 at epoch 5 with visible intensities and 0.839 at epoch 2 with masked intensities. The later training loss continued to decline in the hidden-pyramid model, but its validation F1 had already peaked. We therefore used the validation-selected weights, keeping the earlier original protocol for ties.

**Table.** Independent reference-architecture fits with a five-epoch CPU budget.

| Model | Training inputs | Best epoch | Validation macro F1 | Final train loss |
| --- | --- | ---: | ---: | ---: |
| A1, global average | Visible | 3 | 0.839 | 0.244 |
| A1, global average | Tumor-hidden | 3 | 0.839 | 0.246 |
| A2, spatial pyramid | Visible | 5 | 0.872 | 0.092 |
| A2, spatial pyramid | Tumor-hidden | 2 | 0.839 | 0.110 |

![Validation curves for the four visible and tumor-hidden reference CNN fits.](figures/context_validation.png){width=100%}

### Regularization results on validation

The eight matched compact-CNN fits completed 64 epochs. The whole-image baseline reached the best validation macro F1 of 0.818. The dropout-only model reached 0.814, while the largest observed validation loss decreased from 2.334 to 0.914. In this run the lower loss peak did not improve the best validation class score. The other two whole-image policies achieved 0.696 and 0.708. On crops, the baseline reached 0.941. The combined policy reached 0.940, and the dropout-only and augmentation-only policies reached 0.891 and 0.841. We selected the policy with the highest validation F1 for each view. This selected the baseline in both cases.

![Validation macro F1 by epoch for the four compact CNN regularization policies in each image representation. Larger markers indicate the selected checkpoints.](figures/regularization_validation.png){width=100%}

These curves were particularly instructive because we originally expected that adding more training variation would be helpful for a small dataset. The results depended strongly on the view and the chosen training budget. A difference below one thousandth in validation macro F1 between the crop baseline and combined policy also makes the apparent ordering sensitive to a small number of patient decisions. Repeating the comparison over more training seeds would give a better estimate of that variation.

## Chapter 11. Held-out Testing and Model Evaluation

### Compact CNNs on the same test patients

**Table.** Primary test performance on 35 patients and the training-majority reference.

| Input or reference | Selected epoch | Patients correct | Accuracy | Macro F1 | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always predict glioma |  | 13 / 35 | 37.1% | 0.181 | 33.3% |
| Full slice | 12 | 31 / 35 | 88.6% | 0.892 | 88.6% |
| Tumor crop | 11 | 32 / 35 | 91.4% | 0.913 | 92.3% |

The point estimate favored the crop by **2.09 percentage points of patient macro F1**. Its paired 95% bootstrap interval was **−11.64 to +16.24 points**. This interval admits both a substantial loss and a substantial gain on patients drawn from a comparable cohort. It describes variation under resampling of these patients with the two fitted models fixed.

![Patient-level confusion matrices on the same 35 held-out patients. Each cell displays a count. The order is meningioma, glioma and pituitary tumor.](figures/confusion_matrices.png){width=100%}

The net improvement was one patient. The crop recovered three gliomas and one pituitary tumor that the full-slice model missed. It also introduced one glioma error and classified two meningioma patients as pituitary tumor. In the patient prediction export, 28 patients were correct for both inputs, four were correct only for the crop, and three only for the full slice. The evaluation uses the paired export to retain this relationship between the predictions.

### Transfer results on the same test patients

**Table.** Patient-level test performance of all four MobileNetV3 Small arms.

| Input | Initialization | Selected epoch | Correct patients | Test macro F1 |
| --- | --- | ---: | ---: | ---: |
| Full slice | Random, early encoder frozen | 1 | 13 / 35 | 0.181 |
| Full slice | ImageNet, partial fine-tuning | 3 | 29 / 35 | 0.835 |
| Tumor crop | Random, early encoder frozen | 1 | 9 / 35 | 0.136 |
| Tumor crop | ImageNet, partial fine-tuning | 3 | 34 / 35 | 0.969 |

The paired ImageNet-minus-random differences in macro F1 were +65.42 points on full slices (95% interval +52.03 to +76.79) and +83.28 points on crops (+77.25 to +86.36). Within the ImageNet arms, the crop gained +13.44 points (+3.20 to +25.26). The tuned crop recognized all 13 glioma and all nine pituitary tumor patients, and 12 of the 13 meningioma patients.

The two random controls each collapsed to a single predicted class on the test set. The full-slice control always predicted meningioma, and the crop control always predicted pituitary tumor. Their scores describe a four-epoch policy with fixed early random filters. A longer, fully trainable MobileNet trained from scratch would address a different question. These runs provide evidence that access to useful initial features mattered under the tested compute budget. The extension reused the main benchmark's held-out patients after the primary analysis had been conducted, so it should be treated as exploratory evidence on the same cohort.

The compact CNN and the fine-tuned network used different architectures and budgets. The matched transfer comparison is the one within the four MobileNet runs. Spatial attribution and controlled occlusion were measured on the primary compact full-slice checkpoint. An attribution comparison across initializations would require corresponding maps and masks for the MobileNet pair.

### Secondary test of the regularization policies

**Table.** Validation-selected checkpoints in the eight-epoch factorial experiment.

| Input | Policy | Chosen epoch | Validation F1 | Test F1 | Test patients correct |
| --- | --- | ---: | ---: | ---: | ---: |
| Whole | Neither | 5 | 0.8181 | 0.8611 | 30/35 |
| Whole | Dropout | 4 | 0.8136 | 0.8611 | 30/35 |
| Whole | Augmentation | 5 | 0.6957 | 0.7476 | 26/35 |
| Whole | Both | 2 | 0.7078 | 0.8005 | 28/35 |
| Crop | Neither | 5 | 0.9407 | 0.8482 | 30/35 |
| Crop | Dropout | 7 | 0.8911 | 0.6934 | 25/35 |
| Crop | Augmentation | 4 | 0.8409 | 0.9032 | 32/35 |
| Crop | Both | 8 | 0.9398 | 0.8233 | 29/35 |

**Table.** Secondary paired test contrasts against the matched baseline, expressed in macro-F1 percentage points.

| View | Policy minus no dropout or augmentation | Difference | 95% paired interval |
| --- | --- | ---: | --- |
| Whole | Dropout | 0.00 | [−9.66, +9.66] |
| Whole | Augmentation | −11.35 | [−23.05, −2.56] |
| Whole | Both | −6.06 | [−18.56, +7.72] |
| Crop | Dropout | −15.47 | [−28.63, −4.71] |
| Crop | Augmentation | +5.50 | [−7.83, +18.80] |
| Crop | Both | −2.49 | [−7.62, 0.00] |

The whole-slice dropout policy gave the same observed test macro F1 as the baseline, despite individual patient predictions differing. The crop dropout policy gave a lower score in this experiment. Augmentation alone yielded two additional correct crop patients on the secondary test, but it was markedly below the crop baseline on validation. The improvement interval includes zero and the holdout had previously been observed. Choosing this policy now on the basis of that test would compromise the intended selection procedure. The validation decision therefore remains the unregularized model for each view. The tested probability and augmentation strengths are only two settings in a larger space, so these results do not generalize to every possible dropout or augmentation policy. The eight runs consumed approximately 16.2 minutes of cumulative recorded training and validation epoch time under changing concurrent CPU load.

### Held-out results of separately trained tumor-hidden CNNs

**Table.** Test scores of the reference architecture trained under each image condition.

| Model | Input during training and test | Correct patients | Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| A1 | Visible | 29/35 | 82.86% | 0.8265 |
| A1 | Tumor-hidden | 29/35 | 82.86% | 0.8265 |
| A2 | Visible | 29/35 | 82.86% | 0.8301 |
| A2 | Tumor-hidden | 29/35 | 82.86% | 0.8294 |

The A1 classifiers independently learned from visible and hidden inputs and produced identical predicted patient labels for all 35 test patients. Their paired macro F1 difference (hidden minus visible) was 0.00 points. Since the observed paired labels are identical, the class-stratified bootstrap interval is [0.00, 0.00] for these same cases. The visible and hidden A2 classifiers agreed on 33 of 35 patient labels. Their difference was −0.07 points, with a paired interval [−7.87, +7.49]. The losses and the fitted weights were allowed to differ between conditions, so equality of a score does not imply that the networks learned identical representations.

This result answers a different question from hiding tumor intensities at inference in a classifier that was trained on visible images. Here a model was given the opportunity to learn from the altered input throughout training. The remaining context, tumor footprint, image preparation artifacts and acquisition features carry enough information to classify 29 patients correctly in this particular dataset and split. We cannot identify which of those cues accounts for the result. We also cannot generalize the observed zero difference to newly collected patients or claim that tumor appearance contributes no information.

### Geometry and slice-selection baseline

This additional experiment measures the classification information available in the expert-provided annotation geometry and the number of selected slices per patient. The predictors never read MRI intensities. For each prepared binary tumor mask, four geometric measurements are extracted. These are mask area as a fraction of the image, centroid row and column normalized to [0, 1], and the logarithm of the bounding-box width-to-height ratio. The four patient features are the respective medians of those measurements across that patient's slices. An additional feature is the logarithm of one plus the number of released slices. Each patient contributes exactly one feature vector.

Four prediction rules are compared using the local patient manifest. The majority rule uses the training class frequencies as a constant probability vector. Three multinomial logistic regressions use only slice count, only annotation geometry, or both groups of features. Each logistic regression fits a standard scaler and an L2-regularized classifier with C = 1 on the 163 training patients. The same fitted models then predict the original 35 validation and 35 held-out test patients. Model settings were fixed and the comparison is exploratory because the main experiment's test results were already available.

**Table.** Patient-level results of predictors using only derived metadata and annotation geometry.

| Features | Validation macro F1 | Test patients correct | Test macro F1 | Test macro F1 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Training class prior | 0.1905 | 13/35 | 0.1806 | [0.1806, 0.1806] |
| Slice count | 0.2463 | 16/35 | 0.3544 | [0.2425, 0.4612] |
| Expert mask geometry | 0.5504 | 16/35 | 0.4642 | [0.3048, 0.6111] |
| Geometry and slice count | 0.6182 | 21/35 | 0.6030 | [0.4467, 0.7450] |

The combined feature rule exceeds the majority rule by 42.25 macro-F1 percentage points (paired 95% interval +26.61 to +56.44). The intervals use 2,000 class-stratified paired patient bootstrap draws with fixed trained predictors. The majority rule's interval is degenerate because every resample preserves test class totals. These are marginal intervals. The analysis involves several exploratory comparisons.

![Validation and test macro F1 of the four patient-level baseline predictors.](figures/geometric_baselines.png){width=100%}

Probability-sensitive measures offer a complementary comparison on the same patients. The combined feature rule has a multiclass Brier score of 0.4944 and negative log-likelihood of 0.7488. The archived full-slice and crop CNN results yield Brier scores of 0.2159 and 0.1983, and negative log-likelihood of 0.3990 and 0.3570, respectively. The multiclass Brier score is the mean squared probability error summed over classes. These scores summarize probability accuracy under the local test distribution. The following analysis assesses recalibration separately.

To assess sensitivity to development partitioning, the fixed combined-feature procedure was also repeated on the 198 development patients (69 meningioma, 76 glioma and 53 pituitary tumor). Each repeat used five class-stratified folds assigned at the patient level, with fitting of both scaler and classifier inside each training fold. Every patient received exactly one out-of-fold prediction per repeat. The 35 test patients were excluded from this analysis, and the same fixed predictor definition was used for all repeats.

**Table.** Repeated five-fold out-of-fold results on the 198 development patients.

| Development partition seed | Pooled out-of-fold accuracy | Pooled out-of-fold macro F1 |
| --- | ---: | ---: |
| 42 | 0.6768 | 0.6830 |
| 43 | 0.6818 | 0.6863 |
| 44 | 0.6768 | 0.6812 |
| Mean and sample SD | 0.6785 ± 0.0029 | 0.6835 ± 0.0026 |

The out-of-fold scores show that the geometry-and-count signal persists across the three development partitions. Their spread describes partition sensitivity. The repeats share the same people and do not constitute independent cohorts. Geometry includes anatomical information supplied by expert annotations. Slice count may reflect how the MRI release selects representative images. The combined predictor classifies 21 of 35 held-out patients using these cues, establishing that the cues alone are associated with the labels in this dataset. An assessment of whether the CNN uses the same signals requires a model-specific intervention. The result also remains conditional on the historical Cheng release, with no external cohort validation.

Saved evidence is in `runs/enhancements/shortcut_baseline/metrics.json`, `patient_features.csv`, `patient_predictions.csv`, `confusion_matrices.png`, and `development_cv.json`. The baseline and the development-only sensitivity analysis are generated by `shortcut_baseline.py`.

### Patient probability recalibration

For the two original compact CNN checkpoints, we also tested a patient-level adaptation of scalar temperature scaling. [17] Given the mean of a patient's slice probabilities p, we compute softmax(log p / T). The temperature T is positive, so this transformation preserves the class ordering. We chose T by minimizing negative log-likelihood using only validation patient probabilities within the fixed interval [0.1, 10]. We then used the archived test probabilities to calculate negative log-likelihood, multiclass Brier score and expected calibration error (ECE) using five fixed equal-width confidence bins. No test patient entered the temperature fit.

**Table.** Descriptive change in probability quality on the 35 test patients after validation-based scaling.

| Model | Fitted T | NLL before → after | Brier before → after | ECE before → after |
| --- | ---: | ---: | ---: | ---: |
| Whole slice | 1.446 | 0.3990 → 0.4138 | 0.2159 → 0.2246 | 0.0445 → 0.0877 |
| Tumor crop | 0.100 | 0.3570 → 0.7152 | 0.1983 → 0.1379 | 0.1470 → 0.0691 |

The crop checkpoint had correctly classified all 35 validation patients. Minimizing validation NLL reached the lower temperature boundary and sharpened confidence substantially. On test, its average confidence increased from 0.767 to 0.983 and 34 of the 35 patients entered the highest confidence bin. The NLL doubled, while the Brier and ECE estimates decreased. These metrics respond differently to probability errors, and the small test sample makes the calibration curve uncertain. The whole-image model's three probability metrics worsened slightly. The accuracy and macro F1 of both models stayed fixed because their predicted classes were preserved. Our validation cohort was also used for checkpoint selection. These observations favor caution about interpreting the output probabilities as reliable confidence, especially when validation is small.

![Fixed-bin reliability plots for the two original compact CNNs before and after temperature scaling fitted on validation.](../runs/enhancements/calibration/reliability.png){width=100%}

## Chapter 12. Model Attribution and Shortcut-Learning Investigation

### Grad-CAM and spatial agreement

Grad-CAM uses the predicted class logit of the selected complete-slice model for each held-out slice. The implementation captures the post-ReLU activation maps from the final convolutional block and differentiates the selected logit with respect to them. For each activation channel $A^k$, its class weight $\alpha_k$ is the spatial mean of the gradients of that logit. The heatmap is $\mathrm{ReLU}(\sum_k \alpha_k A^k)$. It is computed on the 16 × 16 feature grid and bilinearly interpolated to 128 × 128 for evaluation against the resized mask. Interpolation aligns coordinates while preserving the limited spatial information of the original grid. [7]

For a positive heatmap H and tumor mask M, the within-mask mass is the sum of H inside M divided by the sum across the entire input. The area fraction of M provides the expected share under a uniform map, and averaging the mass in spatially translated masks supplies a second reference. A peak statistic measures the fraction of maximum-valued pixels inside M. When all tied maxima are outside M, the slice counts as a case with a peak outside the tumor. A heatmap with zero total positive mass has undefined overlap and is counted separately. The comparisons are tabulated for all test slices and by slice correctness. A patient can contribute slices to both correctness groups.

### Controlled occlusion and aggregation

The same fixed complete-slice checkpoint evaluates the original image, a version with tumor pixels set to zero, and versions with non-tumor control shapes also set to zero. Each control is an integer translation of the resized tumor mask with identical shape and area. Candidate translations stay inside the image and avoid intersecting the tumor. The fraction of strictly positive pixels within a candidate region must be within 0.10 of that in the tumor region. This condition limits simple differences in how many nonzero pixels are affected and can still admit regions with different anatomy and intensity. A reproducible random search considers up to 256 positions and keeps up to five controls per slice.

For both interventions, the score is the probability of the annotated class before minus after the change. Control scores are averaged per slice. A positive tumor-minus-control difference indicates a greater drop when occluding the tumor. Zero fill can reveal the outline of the occluded region and leaves its surroundings available. The paired contrast measures response to this specified input change.

Both spatial and occlusion measurements average eligible slices within each patient before assigning each patient equal weight. The analysis counts zero-mass heatmaps and slices without an accepted control. The contrasts pair observations within each slice, then resample patient means 2,000 times to estimate percentile intervals. Outputs include slice- and patient-level CSVs, estimates and intervals, and example overlays chosen by a fixed random ordering within each reference-class and correctness group.

### Spatial distribution of the Grad-CAM maps

The full-slice CNN correctly classified **355 of 420 test slices**. On **324 of those 355 slices (91.3%)**, every location tied for the largest interpolated Grad-CAM value was outside the annotation. The peak is one statistic. The positive mass inside the mask gives a second view and varies with lesion area.

**Table.** Patient-weighted spatial metrics on the full-slice test checkpoint.

| Slices in group | Slices | Patients represented | Positive CAM mass inside mask | Uniform area reference | CAM mass in control masks |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 420 | 35 | 2.01% | 1.44% | 1.70% |
| Correct predictions | 355 | 32 | 2.29% | 1.46% | 1.75% |
| Incorrect predictions | 65 | 14 | 0.84% | 1.24% | 1.31% |

For the mass and area columns, each patient contributes a mean over the slices in that row. A patient can contribute to both correctness groups. On correctly classified slices the patient-weighted mask mass exceeded the uniform area reference by 0.82 points, with a bootstrap interval of 0.38 to 1.38 points. The lesion occupied a small fraction of the input, so a low share of the entire heatmap can coexist with a higher density inside the mask. All 420 Grad-CAM maps contained positive mass in this run.

### What changed under occlusion

Masking the annotated tumor reduced the probability assigned to the true class by **1.26 percentage points** on average across patients. The matched control occlusions increased it by **0.11 points** on average. The paired tumor-minus-control drop was **1.37 points**, with a 95% patient bootstrap interval of **0.37 to 2.58 points**. Every slice had at least one admissible control. The estimate describes changes in annotated-class probability under the specified perturbation. An analysis of how often a patient retains the original predicted label would require storing and aggregating the perturbed class predictions.

![Attribution and occlusion summaries. Mass fractions and mask area use equal patient weights within each group. The interval for the paired contrast resamples patients.](figures/attribution_summary.png){width=100%}

### A held-out case where the map and intervention differ

On test slice 3054, the network predicted the correct class, glioma, at 63.08% probability. Only 4.88% of positive Grad-CAM mass lay inside the contour, and the largest value was outside it. Tumor occlusion reduced the annotated-class probability by 25.70 points, to about 37.38%. The five shape-matched controls increased it by 20.05 points on average. This is a single illustrated case. The paired cohort estimate above determines how much of that behavior appears on average under the same operator.

![Held-out glioma slice 3054. The case pairs the original full-slice prediction with its predicted-class Grad-CAM and the images used for the occlusion check.](figures/case_3054.png){width=100%}

### Patient prediction retention under two replacement values

The original attribution study focused on the compact whole-image CNN. The extension repeats its occlusion experiment with the same 420 held-out slices, retains every probability vector, and also evaluates the whole-image ImageNet MobileNet checkpoint. We compare two replacement values, zero and the mean positive intensity of the prepared slice. Each lesion mask has five accepted translated controls matched by shape, area and nonzero foreground fraction. For each slice we average its control probability vectors before averaging across slices from the same patient. We also report the first matched control in the archived results as a sensitivity check. This extension's probability-change intervals use 2,000 paired resamples of patients, without stratifying by tumor class.

**Table.** Patient decisions before and after occlusion on the 35 previously held-out patients.

| Model and replacement | Original correct | Tumor-hidden correct | Tumor-hidden label retention | Matched-control correct |
| --- | ---: | ---: | ---: | ---: |
| Compact, zero | 31 | 31 | 35/35 | 31 |
| Compact, foreground mean | 31 | 31 | 35/35 | 31 |
| ImageNet, zero | 29 | 25 | 31/35 | 29 |
| ImageNet, foreground mean | 29 | 27 | 31/35 | 30 |

In the compact CNN, every original patient label persisted under both tumor replacement values, even though some slice probabilities changed. This included the four originally incorrect patient labels. The MobileNet's patient classification was more sensitive to the perturbation in the observed set. Under zero tumor replacement it retained 25 of the 29 originally correct patient decisions. When the lesion was replaced by the positive-pixel mean, 26 of the 29 originally correct decisions persisted. The mean fill and control comparisons indicate that conclusions about reliance also depend on the replacement operation.

![Patient prediction retention for both whole-image checkpoints under the two replacement values and their matched controls.](../runs/enhancements/attribution/occlusion_patient_retention.png){width=100%}

**Table.** Patient-weighted loss of annotated-class probability, tumor occlusion minus the ensemble of matched controls.

| Model | Replacement | Paired difference (pp) | 95% paired interval (pp) |
| --- | --- | ---: | --- |
| Compact | Zero | +1.37 | [+0.42, +2.55] |
| Compact | Foreground mean | +1.05 | [+0.18, +2.02] |
| ImageNet | Zero | +2.51 | [−0.59, +6.26] |
| ImageNet | Foreground mean | +2.00 | [−1.26, +5.21] |

The compact model's mean probability drop was larger inside the lesion than under the matched controls for both fills, with the reported intervals above zero. All patient labels nevertheless persisted. The ImageNet estimates were positive with wide intervals that included zero. Its predicted-class Grad-CAM had a 4 × 4 native grid, with all maxima outside the annotated lesion in 321 of its 350 correctly classified slices. Across all patients the average positive attribution fraction inside the tumor was 2.62%, compared with a 1.44% mean tumor area. The corresponding average control mass was 1.53%. This coarse spatial resolution and the small lesion fractions limit what can be inferred from the maximum alone.

![Paired probability drop under tumor masking relative to the average of translated control masks, with patient bootstrap intervals shown for both models and replacement values.](../runs/enhancements/attribution/occlusion_paired_differences.png){width=100%}

### Choosing the target class for Grad-CAM

On correctly classified slices, the class predicted by a model and the annotated class coincide. On mistakes, choosing one of those scores changes the gradients and possibly the resulting attribution. We recomputed the annotated-class Grad-CAM for the incorrectly classified slices and compared only pairs of maps with positive mass. For the compact model, the same 65 incorrect slices from 14 patients gave a predicted-class mean mass of 0.84% in the tumor and an annotated-class mean mass of 1.90%. The paired increase was 1.06 percentage points, with a 95% interval from +0.36 to +1.86. For MobileNet, 61 slices from 16 patients could be compared with positive mass in both maps. The corresponding means were 2.43% and 2.73%, producing a paired change of +0.31 points with interval [−0.71, +1.36]. Nine additional incorrect MobileNet slices had zero positive mass for the annotated-class target, and those were excluded from this paired map comparison.

![Tumor attribution mass on incorrectly classified slices, comparing Grad-CAM targets for the predicted and annotated class. Only jointly valid maps enter the paired estimates.](../runs/enhancements/attribution/cam_target_comparison.png){width=100%}

The original compact-model occlusion result also varies by tumor class. Meningioma patients had an average paired tumor-minus-control decrease of +1.73 percentage points, glioma patients +1.52 points and pituitary tumor patients +0.63 points. Their 95% intervals were [+0.34, +3.44], [−0.60, +3.99] and [+0.19, +1.11] respectively. The class subgroups are small, with 13, 13 and 9 patients. Together with the differing map results, this warns against treating a single heatmap or an overall mean as a description of all classes.

This analysis starts from frozen models trained with visible tumors. A separate training experiment asks whether useful decisions can still be learned when the original tumor intensities are hidden during training, which is a different intervention. All masking variants retain some combination of tumor silhouette, neighboring anatomy and acquisition cues.

## Chapter 13. Scientific Discussion and Interpretation

**Table.** How the completed experiments answer the hypotheses.

| Hypothesis | Observed result | Interpretation |
| --- | --- | --- |
| H1. Cropping helps patient classification | Custom-CNN macro F1 rose by 2.09 points, with a paired interval spanning zero | The observed custom-CNN gain is uncertain. Cropping helped more in the exploratory pretrained MobileNet comparison. |
| H2. A correct prediction can have a distant Grad-CAM peak | All peak locations were outside the tumor on 324 of 355 correctly classified slices | This pattern occurred often in this test cohort. The within-mask mass and its area reference give additional spatial information. |
| H3. Tumor occlusion changes scores more than matched control occlusion | The mean paired drop difference was 1.37 percentage points | The fixed CNN showed greater sensitivity to tumor masking under this perturbation and matching rule. |
| E1. Some class information remains in the absence of original lesion intensities | The four reference CNNs, including both tumor-hidden fits, each classified 29 patients correctly | Information remains in the constructed hidden views. The specific cue and performance beyond the cohort remain uncertain. |
| E2. Annotation geometry and slice selection contain class signal | The combined logistic regression achieved 0.603 macro F1 against 0.181 for the majority rule | The measured descriptors are associated with class. Further interventions are needed to demonstrate whether a CNN depends on them. |
| E3. The predicted patient label can persist despite an intervention | The compact CNN retained all 35 patient labels under the two tumor masking values; transfer retained 31 | The decision can remain stable as probabilities and individual slices change. |
| E4. Tested regularization improves development scores | No regularized arm improved on its matched unregularized baseline | The result applies to the specified dropout rate, augmentation strengths and short budget. |

### Localization helped in some comparisons

The custom-CNN experiment gives a small positive point estimate for cropping and a wide paired interval. The four-epoch MobileNet experiment shows stronger crop performance under its pretrained configuration. Together, these results describe two settings on the same dataset. The tumor-centered view carries information about where the annotation lies, raises the relative scale of the lesion, and removes much of the original field of view. Each can influence classification. The crop still includes tissue around the lesion, so the gain cannot be assigned to intratumoral appearance alone.

The class-level errors illustrate why the average needs context. In the main run the crop corrected more glioma decisions than it introduced, while two meningioma patients changed from correct to pituitary tumor predictions. The 35-patient test comprises 13 meningiomas, 13 gliomas and nine pituitary tumors. A small number of decisions changes the class recalls and the F1 score appreciably. A follow-up could repeat the experiment over grouped splits and report both seed-to-seed variation and uncertainty over tested patients.

### A map and an intervention answer different questions

Grad-CAM reports positive contributions to a chosen score on a coarse feature grid. Its peak captures one location. The fraction of positive mass inside a lesion measures the whole map and can exceed the area reference even when the maximum is elsewhere. The observed combination is therefore coherent. The held-out cohort shows many correctly classified slices with distant maxima, and its correct subset has some positive concentration inside the tumor relative to a uniform map.

Occlusion asks how the same trained network responds when the input changes. In this experiment, masking the tumor decreased the annotated-class probability more than translating the same shape to a comparable foreground region. The absolute paired difference was modest on average and varied across patients. Slice 3054 shows why looking at both the map and the score change is useful. The maximum was outside its mask, and lesion occlusion substantially reduced the glioma score.

Placing zeros over a lesion creates edges and changes the input distribution. The mask outline and surrounding anatomy remain visible. The matching rule constrains shape, area and the share of foreground pixels, while control regions can still occupy different tissue. We repeated the perturbation with foreground-mean replacement and observed the same direction of the compact model's paired probability contrast. That improvement addresses sensitivity to the replacement value, although realistic inpainting and more specific anatomical control regions remain open challenges.

### What may be learned from the remaining image

The simple baseline and the reference-CNN experiment provide two independent ways of checking for residual information. The logistic classifier only requires annotation geometry and the count of selected slices, yet its score exceeds the training-majority rule on validation and test. It also achieves a similar macro F1 across three development fold assignments. The geometry is derived from expert masks, so the classifier's success reflects a combination of lesion-related position, shape and information about how the dataset was acquired or sampled. It does not show that the whole-frame CNN uses these exact variables.

The visible and tumor-hidden CNNs learn their own weights from different tensors under a paired training setup. Both pooling versions correctly classify 29 of the 35 test patients from the hidden view. A1 predicts the same patient labels under both fitted conditions. The masking construction still contains a silhouette and originally prepared intensities near lesion boundaries. These observations explain how correct classification can persist after the removal of the original lesion intensities under the tested protocol. A strong claim that the networks never use tumor anatomy would require separating location, context and residual image-processing evidence with further controlled experiments.

## Chapter 14. Limitations and Lessons Learned

### Scope of the evidence

The cohort contains selected contrast-enhanced slices with known tumors and three labels. These conditions support a three-way classification experiment inside one release. Deployment would require different evidence about patient populations, site transfer, uncertain labels and images containing other findings. The crop configuration assumes access to an expert annotation before inference. The low-resolution CAM and resampled mask limit the precision of comparisons near the lesion boundary. The deep learning experiments use one training seed and a shared internal test cohort. The regularization results are conditional on their short eight-epoch schedule. The geometry-only baseline repeats development splits, but that estimate does not measure training variability in the CNNs. The extended model and perturbation analyses were designed after the primary test scores were known and should be interpreted as exploratory. External validation, automatic lesion localization, multiple deep-learning seeds and a more anatomically specific masking procedure remain future work. [16]

### Define the comparison and the unit of evidence first

We would start with one question, one planned comparison, and one primary score. For this project, the question concerns classification and the use of the annotated tumor region. Full and cropped inputs should be paired from the same slice, and the patient should be the unit of the split and the primary evaluation. We would make the split manifest as soon as the inventory is verified. It would include patient identifiers, slice identifiers, and class labels, with counts by class and checks for patient overlap and duplicated images. Both model runs would refer to that manifest. We would set aside the test patients and use a small validation-only run to check the pipeline and select the training schedule.

The working notebook showed why the score needs a denominator and an evaluation unit. Its two accuracies count slices, so a patient contributing many slices has more influence in that comparison. The formal experiment averaged the class probabilities of each patient's slices before calculating patient-level macro F1. Because the two models classify the same patients, each bootstrap draw used the paired predictions for those patients. The observed crop advantage was 2.1 macro-F1 points in the scripted experiment, with an interval from −11.6 to +16.2 points. That interval supports describing a small advantage on the observed test set, with substantial uncertainty about its direction and size in comparable samples. We would specify this reporting rule at the start and keep checkpoints, split assignments, and patient predictions beside the figures.

### Check one real example end to end before training at scale

We would begin with a small set of real examples, including each class and any native image sizes found in the inventory. For one example, we would open the archive, print the relevant keys and array dimensions, decode the patient identifier, and overlay the contour before and after resizing. We would compare the overlay against the source contour coordinates where those coordinates are available. The visual and numerical checks would also establish which pixels are supplied to the full-slice and crop branches. The comparison only has a clear interpretation when both branches share the same normalization and labels, and when the report records that the crop uses an expert annotation and changes the apparent scale and visible context.

We would then take one paired sample through the data loader, check one batch of tensors and labels, run a forward and backward step, and verify a short validation pass. The error log would preserve the failing operation, the correction, and a concrete observation confirming the fix. This order would have exposed the dictionary conversion error and the classifier shape mismatch before any long run. Recording an early runtime estimate, epoch progress, and the location of saved outputs would make it easier to tell an active CPU run from an interrupted one. We would also document which interpreter is used for each entry point and test imports before processing the data.

### Plan the explanation measurements before choosing illustrations

The final results illustrate why the visualization, classification score, and response to occlusion each need their own measurement. On 324 of 355 correctly classified test slices, the Grad-CAM maximum lay outside the annotated tumor. At the same time, correctly classified slices had more activation inside the mask on average than a uniform map would put there, after accounting for the small area of the tumor. Tumor occlusion also reduced the annotated-class probability by 1.37 percentage points more than matched control occlusion, averaged across patients. These findings can coexist because the location of the most active pixel, the fraction of activation in a region, and the effect of changing pixels answer different questions.

At the start of a similar project, we would specify the target score for each analysis, the reference for mask overlap, and how the control regions are chosen. We would record the native Grad-CAM grid before interpolation and keep counts of undefined maps and slices without suitable control regions. We would choose examples by a reproducible rule and inspect both correct predictions and errors. A case such as slice 3054 can then illustrate the measured pattern with its paired results, a correct glioma prediction, 4.9% of the activation in the mask, and a 25.7-point fall in glioma probability after tumor occlusion. Annotation size, map resolution, available controls, and the artificial appearance of the occluded region remain part of the interpretation. Starting with those measurements gives the report a traceable path from source image to claim.

### Learn from a reference implementation and compare protocols

Studying the companion repository helped reveal how much of an experiment is encoded outside the network definition. Its native-shape batches, foreground normalization, pooling descriptor and checkpoint selection are part of its results. Copying only a model class would lose those decisions. We therefore recorded the source commit and read the configurations before using the original factory. When the approved original split was unavailable, we could continue with an explicit local adaptation and compare visible and hidden inputs under identical conditions. A future project would make the data manifest, training settings and selected model identities part of the first reproducible experiment.

The simple geometry classifier helped us question an initially tempting interpretation of high accuracy. Seeing a tumor-related heatmap outside the lesion does not immediately tell us whether the CNN uses irrelevant information. In this dataset, some of the spatial information is associated with tumor class even before intensity features are considered. We would now establish a majority or metadata baseline, run a feasible CNN implementation with a small development check, and only then add more complex architectures or regularization. A disappointing experiment would still be recorded if the comparison was fair. We would spend the remaining training budget on the experiment most directly connected to the research question.

## Chapter 15. General Conclusion

Correct classification and tight spatial localization came apart in this experiment. On the patient-disjoint test set, 324 of the 355 correct full-slice predictions had every Grad-CAM maximum outside the annotated tumor. When the tumor was occluded, the true-class probability fell more than it did under a shape-matched control, by 1.37 points on average. Together these measurements show why one should inspect both where the model's class-specific heatmap peaks and what happens to its scores when selected pixels change.

The custom crop CNN gained 2.09 points of patient-level macro F1, with a paired interval spanning decreases and increases. The additional MobileNet experiment found an advantage for ImageNet initialization within its short partially frozen regime, and the fine-tuned crop classified 34 of 35 patients. The experimental details explain why those results have different scopes.

After extending the project, we found that the compact CNN preserved all 35 patient labels under both tumor replacement values. The reference CNN could also learn from visible and hidden images, correctly classifying 29 patients in every tested pooling/condition combination. The regularization experiment selected the two unregularized compact CNN baselines after measuring all eight policies. A much simpler logistic regression that uses only geometry and slice count predicted 21 patients correctly. Together these results establish predictive information outside of the original annotated intensities under the tested constructions, while leaving the relative importance of anatomical context, annotation shape and acquisition choices uncertain. A patient-disjoint test set reduces one type of leakage but cannot remove every dataset association.

The calibration experiment also showed that more confident probabilities can have worse test logarithmic loss even with the same F1 score. We learned to evaluate classification, probability quality and spatial evidence separately, and to report negative experimental outcomes alongside the improvements.

Working through the project gave us a practical order for the next deep learning study. We would begin with data inspection, a reproducible split, an independent validation protocol, and one end-to-end sample before committing to long training. We would preserve errors, predictions and model checkpoints as part of the results. Planning an attribution study would also include the target score, map resolution, an independent evaluation cohort and appropriate control interventions from the beginning.

## References

1. A. Belcaid. *Deep Learning course schedule*. ENSA Tétouan. [Course schedule](https://anassbelcaid.github.io/deeplearning-course/schedule.html).
2. A. Belcaid. *Project 2. The Vision Training System*. ENSA Tétouan. [Course project notes](https://anassbelcaid.github.io/deeplearning-course/projects/04-vision-system/index.html).
3. J. Cheng. *Brain tumor dataset*, version 8. Figshare. [Dataset DOI 10.6084/m9.figshare.1512427.v8](https://doi.org/10.6084/m9.figshare.1512427.v8).
4. J. Cheng et al. “Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition.” *PLOS ONE* 10(10), e0140381, 2015. [Article](https://doi.org/10.1371/journal.pone.0140381).
5. E. Yagis et al. “Effect of data leakage in brain MRI classification using 2D convolutional neural networks.” *Scientific Reports* 11, 22544, 2021. [Article](https://doi.org/10.1038/s41598-021-01681-w).
6. D. Wallis and I. Buvat. “Clever Hans effect found in a widely used brain tumour MRI dataset.” *Medical Image Analysis* 77, 102368, 2022. [Article](https://doi.org/10.1016/j.media.2022.102368).
7. R. R. Selvaraju et al. “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.” *ICCV*, 2017. [Conference paper](https://doi.org/10.1109/ICCV.2017.74).
8. N. Arun et al. “Assessing the Trustworthiness of Saliency Maps for Localizing Abnormalities in Medical Imaging.” *Radiology: Artificial Intelligence* 3(6), e200267, 2021. [Article](https://doi.org/10.1148/ryai.2021200267).
9. I. Loshchilov and F. Hutter. “Decoupled Weight Decay Regularization.” *ICLR*, 2019. [Paper](https://arxiv.org/abs/1711.05101).
10. A. Howard et al. “Searching for MobileNetV3.” *ICCV*, 2019. [Conference paper](https://arxiv.org/abs/1905.02244).
11. PyTorch Foundation. *TorchVision MobileNetV3 Small and ImageNet-1K V1 weights*. [Model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html).
12. Project team. *The Tumor Paradox: Can AI Be Right Without Looking at the Tumor?* ENSA Tétouan, 2026–2027. Reference report supplied for chapter organization and presentation.
13. OUSSAMA-444444. *The Tumor Paradox*. GitHub repository, commit `d5f78fa23fb979fa6ba0c45da445d6675b79c539`. [Source code and protocol](https://github.com/OUSSAMA-444444/the-tumor-paradox/tree/d5f78fa23fb979fa6ba0c45da445d6675b79c539).
14. N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov. “Dropout: A Simple Way to Prevent Neural Networks from Overfitting.” *Journal of Machine Learning Research* 15, 1929–1958, 2014. [Article](https://www.jmlr.org/papers/v15/srivastava14a.html).
15. C. Shorten and T. M. Khoshgoftaar. “A survey on Image Data Augmentation for Deep Learning.” *Journal of Big Data* 6, 60, 2019. [Article](https://doi.org/10.1186/s40537-019-0197-0).
16. R. M. Tejani et al. “Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update.” *Radiology: Artificial Intelligence* 6, e240300, 2024. [Guideline](https://doi.org/10.1148/ryai.240300).
17. C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger. “On Calibration of Modern Neural Networks.” *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70, 1321–1330, 2017. [Article](https://proceedings.mlr.press/v70/guo17a.html).

## Appendix A. Experiment Ledger

The local deep learning experiments account for 18 completed fits and 132 epochs. The primary compact CNN campaign consists of two 16-epoch fits. MobileNetV3 Small consists of four 4-epoch fits. The compact regularization grid consists of eight 8-epoch fits, and the reference architecture context comparison consists of four 5-epoch fits. Each local campaign uses the same patient manifest and selects the earliest epoch with the highest validation macro F1 by patient. The exploratory notebook separately records one epoch per view with validation accuracy by slice. The companion report's 34 completed runs and 602 epochs belong to the separately reported reference project. [12]

**Table.** Completed local deep learning study campaigns and recorded epoch counts.

| Phase | Number of fits | Epochs per fit | Completed epochs |
| --- | ---: | ---: | ---: |
| Matched compact CNN | 2 | 16 | 32 |
| MobileNetV3 Small initialization | 4 | 4 | 16 |
| Compact regularization factorial | 8 | 8 | 64 |
| Reference CNN visible/hidden training | 4 | 5 | 20 |
| Total | 18 |  | 132 |

**Table.** Original six compact and transfer fits and checkpoint selection.

| Model | Input and initialization | Epochs | First train loss | Last train loss | Selected epoch | Best validation macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Compact CNN | Whole slice | 16 | 0.7363 | 0.1245 | 12 | 0.8136 |
| Compact CNN | Crop | 16 | 0.6379 | 0.2265 | 11 | 1.0000 |
| MobileNetV3 Small | Whole slice, random | 4 | 0.7609 | 0.4767 | 1 | 0.1702 |
| MobileNetV3 Small | Crop, random | 4 | 0.8778 | 0.6582 | 1 | 0.1364 |
| MobileNetV3 Small | Whole slice, ImageNet | 4 | 0.3765 | 0.0797 | 3 | 0.9230 |
| MobileNetV3 Small | Crop, ImageNet | 4 | 0.3644 | 0.0609 | 3 | 0.9740 |

The shared input resolution is 128 × 128. Both campaigns used CPU PyTorch 2.10.0+cpu, AdamW at 0.001, batch size 32, and seed 42. The transfer run used TorchVision 0.25.0+cpu and four PyTorch intra-operation threads. Its random and ImageNet arms both froze the first nine feature modules. The two ImageNet checkpoints preserve all 168 tensors of the frozen encoder and contain changes in all 16 trainable backbone convolution tensors compared with the initial checkpoint.

**Table.** Class allocation in the shared patient manifest.

| Partition | Meningioma slices / patients | Glioma slices / patients | Pituitary tumor slices / patients | Total slices / patients |
| --- | ---: | ---: | ---: | ---: |
| Training | 468 / 57 | 1,010 / 62 | 672 / 44 | 2,150 / 163 |
| Validation | 128 / 12 | 228 / 14 | 138 / 9 | 494 / 35 |
| Test | 112 / 13 | 188 / 13 | 120 / 9 | 420 / 35 |
| Cohort | 708 / 82 | 1,426 / 89 | 930 / 62 | 3,064 / 233 |

## Appendix B. Classification Detail and Paired Contrasts

Each patient receives one predicted class from the largest mean class probability across that patient's slices. The class-level precision, recall and F1 values below are percentages in that order. When a class has zero predicted patients, its precision is set to zero. Support counts patients by reference class.

**Table.** Compact CNN class results on the 35 held-out patients.

| Reference class | Support | Whole slice P / R / F1 | Crop P / R / F1 |
| --- | ---: | ---: | ---: |
| Meningioma | 13 | 76.47 / 100.00 / 86.67 | 91.67 / 84.62 / 88.00 |
| Glioma | 13 | 100.00 / 76.92 / 86.96 | 100.00 / 92.31 / 96.00 |
| Pituitary tumor | 9 | 100.00 / 88.89 / 94.12 | 81.82 / 100.00 / 90.00 |

**Table.** MobileNetV3 Small class results on the same held-out patients.

| Reference class | Support | Whole, random | Crop, random | Whole, ImageNet | Crop, ImageNet |
| --- | ---: | ---: | ---: | ---: | ---: |
| Meningioma | 13 | 37.14 / 100.00 / 54.17 | 0.00 / 0.00 / 0.00 | 76.92 / 76.92 / 76.92 | 100.00 / 92.31 / 96.00 |
| Glioma | 13 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 84.62 / 84.62 / 84.62 | 100.00 / 100.00 / 100.00 |
| Pituitary tumor | 9 | 0.00 / 0.00 / 0.00 | 25.71 / 100.00 / 40.91 | 88.89 / 88.89 / 88.89 | 90.00 / 100.00 / 94.74 |

Each classification contrast subtracts the reference arm's macro F1 as shown in the table. Differences are in percentage points. The 2,000 paired bootstrap replicates use seed 42 and resample the same patients for both arms within each reference class. Percentile bounds condition on the saved weights, the 35 test patients and the observed support of each class.

**Table.** Test contrasts with 95% paired patient-bootstrap intervals.

| Campaign | Patient macro F1 contrast | Difference, pp | 95% interval, pp |
| --- | --- | ---: | ---: |
| Compact CNN | Crop minus whole slice | +2.09 | [−11.64, +16.24] |
| MobileNetV3 Small | ImageNet minus random, whole slice | +65.42 | [+52.03, +76.79] |
| MobileNetV3 Small | ImageNet minus random, crop | +83.28 | [+77.25, +86.36] |
| MobileNetV3 Small | Crop minus whole slice, random | −4.42 | [−4.42, −4.42] |
| MobileNetV3 Small | Crop minus whole slice, ImageNet | +13.44 | [+3.20, +25.26] |

The two random transfer arms each produced a single class prediction for all patients. Because the bootstrap preserves class counts, the contrast between these two classifiers has a point interval. The transfer comparison holds the frozen modules and four-epoch update budget fixed.

The attribution and occlusion analyses use the compact whole-slice checkpoint. They average the relevant slice measurements within a patient before averaging across patients. The percentile intervals use 2,000 bootstrap replicates with seed 42 and sample patient means with replacement. The contrasts measure shares of positive activation or changes in annotated-class probability.

**Table.** Attribution and occlusion contrasts on the held-out cohort.

| Contrast | Slice subset | Patients | Estimate, pp | 95% interval, pp |
| --- | --- | ---: | ---: | ---: |
| Mask activation minus uniform-area baseline | All 420 | 35 | +0.57 | [+0.16, +1.03] |
| Mask activation minus uniform-area baseline | 355 correct | 32 | +0.82 | [+0.38, +1.38] |
| Mask activation minus matched controls | All 420 | 35 | +0.31 | [−0.11, +0.77] |
| Tumor probability drop minus control drop | All 420 | 35 | +1.37 | [+0.37, +2.58] |

## Appendix C. Validation, Provenance, and Repository Map

### Running and verifying the study

The experimental entry points are `data.py`, `train.py`, `explain.py`, and `transfer_learning.py`. The first exploratory record is `mon_projet/01_explorer.ipynb`. Archive links and the official MD5 sums are listed in the repository README. After placing the four original ZIPs in `data/raw/`, the short run below checks the entire learning path with validation metrics. The full run uses a fresh output directory and saves its own copy of the manifest.

```text
python data.py --output data/reproduction
python train.py --prepared data/reproduction --epochs 2 --validation-only --run runs/check
python train.py --prepared data/reproduction --epochs 16 --run runs/reproduction
python explain.py --prepared data/reproduction --run runs/reproduction
```

The archived custom-CNN run used Python 3.14, PyTorch 2.10.0+cpu and a CPU. The transfer run additionally used TorchVision 0.25.0+cpu. Install the matched CPU wheels with the two version pins below. Download the [official ImageNet weight file](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) and pass its path to the transfer script. The script checks the weight file's SHA-256 digest and saves the frozen encoder and selected trainable stage for each run.

```text
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python transfer_learning.py --prepared data/reproduction --run runs/transfer_reproduction --weights .venv/weights/mobilenet_v3_small-047dcff4.pth
python verify_results.py --prepared data/prepared --run runs/final
python report/make_figures.py
```

The verification program checks manifest equality, replays the two saved CNN checkpoints on test, compares the patient probability vectors and class predictions, recomputes the paired patient interval, and regenerates the held-out Grad-CAM and occlusion summaries. That replay confirmed 31 and 32 correct patients and 324 of 355 correct full-slice predictions with every CAM maximum outside the tumor. A separate check rebuilt all 3,064 slices from the raw ZIPs and reproduced the archived manifest byte for byte. A one-epoch validation-only run reproduced the stored first-epoch losses to three decimals (0.736 for full slices and 0.638 for crops) and the validation macro F1 (0.516 and 0.525).

The final command generates the primary report figures from the archived `data/prepared` and `runs/final` directories. The figure script also accepts `--prepared`, `--run`, and `--output` for a newly reproduced run.

The companion repository can be cloned locally and checked out at the pinned revision before running the context adapter. The following commands use fresh run directories and keep the archived outcomes intact. The scripts run from the project root.

```text
git clone https://github.com/OUSSAMA-444444/the-tumor-paradox.git upstream_reference
git -C upstream_reference checkout d5f78fa23fb979fa6ba0c45da445d6675b79c539
python shortcut_baseline.py --run runs/reproduction_shortcut --reference-run runs/final
python shortcut_baseline.py --run runs/reproduction_shortcut --development-cv-only
python context_ablation.py --run runs/reproduction_context --epochs 5 --threads 2
python regularization.py --run runs/reproduction_regularization --epochs 8
python enhance_attribution.py --output runs/reproduction_attribution --device cpu
python calibration.py --run runs/reproduction_calibration
python report/make_enhancement_figures.py
python verify_enhancements.py
```

The context and regularization scripts select all candidate checkpoints before entering the test stage. The enhancement verifier reconstructs patient metrics and prediction-retention counts from the saved three-class probability tables. It checks exact patient and class coverage, paired intervals for the CNN comparisons, and the reference architecture checkpoint hashes. The repeated development-only validation records are saved separately.

### Evidence map and archive fingerprints

The chapter sequence and the use of an experiment ledger, class-level results and a provenance appendix follow the final report supplied as the presentation reference. [12]

The input source recorded in the dataset summary is Cheng's Figshare release, version 8, DOI 10.6084/m9.figshare.1512427.v8. The prepared dataset and the original compact and transfer run directories contain byte-identical copies of the patient manifest. The extension audit also checks the shared manifest digest or patient coverage where appropriate. The checks below identify the local model and result files by their SHA-256 digest.

**Table.** Local reproduction map.

| Path relative to project root | Evidence and role |
| --- | --- |
| `mon_projet/01_explorer.ipynb` | Executed archive inspection, split checks, and initial one-epoch validation results. |
| `data.py` and `data/prepared/` | Preparation code, checked cohort, split manifest, full and crop arrays, and aligned binary masks. |
| `train.py` and `runs/final/` | Compact CNN training, patient aggregation, both 16-epoch histories, selected weights, predictions and paired intervals. |
| `explain.py` and `runs/final/explanations/` | Predicted-class Grad-CAM, annotated-class occlusion, per-slice and per-patient exports, and summary intervals. |
| `transfer_learning.py` and `runs/transfer/` | Matched MobileNetV3 Small initialization experiment, four learning histories and checkpoints, paired test predictions. |
| `context_ablation.py` and `runs/enhancements/context_ablation/` | Pinned reference CNN with visible and hidden training inputs, four model checkpoints, predictions and paired contrasts. |
| `regularization.py` and `runs/enhancements/regularization/` | Dropout and augmentation factorial experiment, eight selected checkpoints and paired estimates. |
| `shortcut_baseline.py` and `runs/enhancements/shortcut_baseline/` | Metadata and annotation-geometry classifiers, their probability vectors and repeated development cross-validation. |
| `enhance_attribution.py` and `runs/enhancements/attribution/` | Extended frozen-model CAM and perturbation comparisons with all condition probabilities and patient decision retention. |
| `calibration.py` and `runs/enhancements/calibration/` | Validation-fitted patient-level temperature scaling, predictions and descriptive test reliability. |
| `verify_enhancements.py` and `runs/enhancements/audit.json` | Independent saved-prediction metrics and digest checks. |
| `upstream_reference/` | Unmodified local checkout of the original companion project at commit d5f78fa…; model definitions are used by the context experiment. |
| `.venv/weights/` | Local copy of the official MobileNetV3 Small IMAGENET1K_V1 weights. |

Join the two 32-digit hexadecimal groups in each row to obtain the SHA-256 digest for that file.

**Table.** SHA-256 checks of the manifest, weights, and result files.

| Artifact | SHA-256 first 32 digits | SHA-256 remaining 32 digits |
| --- | --- | --- |
| Shared split manifest | `99fb09e8c2bf7e79fb21740bd8f69e4c` | `b1f40f60b921f17d81e96aa5879616b4` |
| Compact metrics | `fc9b3896432ca4a01e26c9abdd0dde81` | `bb8c3db0e20a2ad4b45fbb4f23583908` |
| Compact patient predictions | `1090683b9997128a61219a6ae5205a64` | `e611fa9a4c85c0b9f9f374d0137f29a6` |
| Compact whole-slice weights | `d39d30e430a4e390c63483991cbb7fe8` | `4ca55e7f9bb01f76c7ac36e28860c746` |
| Compact crop weights | `7be2c9e51d48c0ddf690e9e5218aa7fc` | `0128007a21e095e8afa4146926562c5f` |
| Attribution and occlusion summary | `c3868b44ba0bbab994dab09f3014c1d0` | `f43498e14c4f7944d39c8067e6717036` |
| Transfer metrics | `889cb8bd915c98b6a75735addd5d7a74` | `4b2d1ff3b2400c510e86f479468e00d4` |
| Transfer patient predictions | `a621efb4a060d147848afba6d54095e1` | `e5167a061314456a708238a4ca401fc6` |
| Transfer whole, random weights | `c13a80b0729d27a83e6279a3fa878796` | `f3462758b9d93db0ea58c4f03a9dd22c` |
| Transfer crop, random weights | `5fd6ad1142d7e757c6c79656e000dce4` | `2ed7bc619869fb9499bff1c2ec188255` |
| Transfer whole, ImageNet weights | `e5d8594b81b9a0c0bf6ced12e490d77a` | `8552f5f6fe4904c69bdd1f7552ddf03a` |
| Transfer crop, ImageNet weights | `9a558eabc616f7e63f0345104972f753` | `d735a057c85ad481a0418fd3a90a7de7` |
| Official ImageNet initialization | `047dcff4addef86ea5bc2eff13c9614d` | `c11f47ab1160d0a71a25e7db994f4e1f` |

**Table.** Verified summary-file SHA-256 fingerprints for the extension.

| Artifact | SHA-256 first 32 digits | SHA-256 remaining 32 digits |
| --- | --- | --- |
| Reference CNN context summary | `b33ef40268ccc3d3a0df958fa85194ad` | `770fd4ab22b93d094707e810961cd045` |
| Regularization grid metrics | `f64ced6b0143ae7f1eab95632f550e9d` | `61204c4edd01abde75d5fd422d07dbca` |
| Geometry baseline metrics | `a85d9ee39c8b2d22885f025802c56288` | `dac6edf1c16d5c584dd0c2a1a5fe257a` |
| Geometry development CV | `649446cf9ac556e46d44784490c1bdba` | `3a8c5c2f63cae18c58604782c1248485` |
| Extended attribution summary | `3d004cff47685370705409d4dc938e3d` | `432084d816a49af286a4fd4643b82394` |
| Calibration summary | `a0808d6bdb7539ab8d880d4659bfaadf` | `54fc8f43fe55d6fd3826a3e8d2acd195` |

### Model card

**Table.** Model card for the paired MRI experiments.

| Item | Study definition |
| --- | --- |
| Intended analysis | Compare input framing and examine attribution for three known tumor classes in the Cheng MRI release. |
| Inputs | Prepared single-channel contrast-enhanced T1 slices or squares derived from annotation bounds. |
| Outputs | Three class logits per slice and probabilities averaged across the slices of each patient. |
| Population and split | 233 released patient IDs. Training, validation and test contain 163, 35 and 35 IDs respectively. |
| Main score | Macro F1 by patient, complemented by confusion counts, class recalls and a paired interval. |
| Dependence on annotation | The crop uses the tumor location at evaluation. The annotation supplies a spatial reference and intervention region for the explanation analysis. |
| Evidence boundaries | Results are conditional on the dataset, split, preprocessing and trained weights. Clinical and external-site performance would require a separate study. |

### Contributions and evidence

The original companion report and repository are credited for their study design, written presentation and reference model architecture. The current project includes the student notebook, the original local training experiments and the independently recorded extension results. Software and drafting assistance was used during the extension. Numeric results are derived from the saved run files and checked using the documented audit scripts. The institutional cover can be completed with the team and supervisor details before submission.
