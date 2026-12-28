# Additional evaluation protocol

The additional experiments use a separately prepared local patient manifest for the same 233 released patient identifiers. The original report uses its own five-fold development protocol and internal holdout (printed pp. 14–15, 23 and 33–35). Every comparison in the addendum is made within the local partition. All CNN test comparisons give one vote to each patient by averaging the class probabilities across that patient's slices before selecting the predicted class.

Table: Local patient partition used by the supplementary experiments.

| Local partition | Patients | Slices |
| --- | ---: | ---: |
| Training | 163 | 2,150 |
| Validation | 35 | 494 |
| Held-out test | 35 | 420 |
| Total | 233 | 3,064 |

The local test patients were previously evaluated in the primary classification experiment. The additions therefore constitute secondary exploratory studies on the same internal holdout. All training and temperature selection decisions use development patients. Macro F1 comparison intervals use 2,000 paired, class-stratified patient bootstrap draws. The attribution probability contrasts resample complete patient observations without class stratification. Both describe variability conditional on the fitted models and observed patients.

The original report's model architecture was retrieved from its [public repository](https://github.com/OUSSAMA-444444/the-tumor-paradox), pinned at commit `d5f78fa23fb979fa6ba0c45da445d6675b79c539`. The release omits its historical accepted patient assignments and dataset integrity baseline. The original study's methodology and results remain the reference for Chapters 1–15; this appendix documents additional local experiments, and each test cohort retains its own evaluation scope.

# Controlled ImageNet initialization and partial fine-tuning

The fine-tuning and regularization experiments use the prepared 128 × 128 whole MRI and square expert-guided crop with a 20% margin, normalized to [0,1]. Each run uses AdamW at 0.001, batch size 32 and seed 42, then selects the earliest epoch with the highest validation patient macro F1.

The transfer experiment uses MobileNetV3 Small in four matched arms: full slices and expert-guided crops, crossed with random and official ImageNet-1K initialization. Each grayscale image supplies all three input channels and is standardized with the TorchVision per-channel statistics. The first nine feature modules, including their normalization buffers, form a frozen encoder. The remaining modules and a new three-class linear head receive gradients. The classification head starts with the same seeded initialization in all arms. Each model trains for four epochs.

The frozen encoder output is cached per slice. The saved ImageNet checkpoints retain all 168 frozen parameter and buffer tensors and contain changes in all 16 convolutional weight tensors of the trainable backbone, confirming fine-tuning beyond the classification head.

Table: Patient-level results of the four matched MobileNetV3 Small runs.

| Input | Initialization | Selected epoch | Validation macro F1 | Test correct | Test macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Whole MRI | Random | 1 | 0.1702 | 13/35 | 0.1806 |
| Whole MRI | ImageNet | 3 | 0.9230 | 29/35 | 0.8348 |
| Tumor crop | Random | 1 | 0.1364 | 9/35 | 0.1364 |
| Tumor crop | ImageNet | 3 | 0.9740 | 34/35 | 0.9691 |

For the whole-image model, switching from random initialization to ImageNet increased test macro F1 by 65.42 percentage points (paired 95% interval +52.03 to +76.79). For the cropped model, the difference was +83.28 points (+77.25 to +86.36). Within the pretrained configurations, the crop improved macro F1 by +13.44 points (+3.20 to +25.26). The pretrained crop classified all 13 glioma and all nine pituitary-tumor patients correctly, and 12 of 13 meningioma patients.

The random controls converged to single-class decisions on the observed test set. The whole-image arm predicted meningioma for all patients, while the crop arm predicted pituitary tumor. These controls intentionally retain the same frozen early modules and short update budget as the ImageNet arms. A fully trainable MobileNet initialized randomly would require a separate comparison. The large observed differences establish the importance of useful initial features under the tested adaptation policy, with generalization to other budgets and cohorts remaining uncertain.

![Validation and test patient macro F1 for the four initialization and input-view combinations.](latex/assets/appendix-d-peer_transfer_results.png){width=90%}

The script `transfer_learning.py` uses the official TorchVision `IMAGENET1K_V1` checkpoint. `runs/transfer/` contains the four saved checkpoints, patient probability export and `metrics.json`, which records PyTorch 2.10.0+cpu, TorchVision 0.25.0+cpu and the source weights' SHA-256 digest.

# Factorial experiment with dropout and intensity augmentation

To test two commonly used regularization techniques, the local compact CNN is trained under four policies for each input view. The architecture and shared split are retained, with `Dropout(p=0.2)` applied to the 64 pooled features before the classifier in the dropout arms. During training, dropout disables independently sampled activations. In evaluation mode it acts as the identity mapping.

The intensity augmentation independently applies contrast changes with probability 0.30 and Gaussian noise with probability 0.30. Contrast factors are uniformly sampled from 0.9 to 1.1 around the mean of positive-valued image pixels. Noise has zero mean and a standard deviation uniformly sampled from 0.01 to 0.05. Transformed intensities are clipped to [0, 1], and zero-valued pixels stay at zero. The existing crop geometry is preserved. Matching runs use the same initial parameters, slice order and a separate augmentation random stream. All eight arms use an eight-epoch budget. This is a new controlled benchmark separate from the earlier 16-epoch compact-CNN study.

Table: Validation-selected checkpoints in the compact-CNN regularization experiment.

| Input | Policy | Selected epoch | Validation macro F1 | Test correct | Test macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Whole MRI | Baseline | 5 | 0.8181 | 30/35 | 0.8611 |
| Whole MRI | Dropout | 4 | 0.8136 | 30/35 | 0.8611 |
| Whole MRI | Augment. | 5 | 0.6957 | 26/35 | 0.7476 |
| Whole MRI | Both | 2 | 0.7078 | 28/35 | 0.8005 |
| Tumor crop | Baseline | 5 | 0.9407 | 30/35 | 0.8482 |
| Tumor crop | Dropout | 7 | 0.8911 | 25/35 | 0.6934 |
| Tumor crop | Augment. | 4 | 0.8409 | 32/35 | 0.9032 |
| Tumor crop | Both | 8 | 0.9398 | 29/35 | 0.8233 |

![Validation patient macro F1 by epoch for all eight regularization arms. Larger markers identify checkpoints selected by the development criterion.](latex/assets/appendix-d-regularization_validation.png){width=100%}

Validation selects the baseline for both input views. Whole-slice dropout reduced the largest recorded validation loss from 2.334 to 0.914, but the best validation macro F1 decreased slightly from 0.8181 to 0.8136. The crop baseline and combined policy were separated by less than 0.001 macro F1 on validation. This illustrates the sampling sensitivity associated with small validation cohorts.

On the secondary test set, the whole-image dropout arm matched the baseline's macro F1 (paired difference 0.00 points, interval -9.66 to +9.66). The crop dropout arm fell by 15.47 points (-28.63 to -4.71). Augmentation alone increased crop test macro F1 by 5.50 points (-7.83 to +18.80), while its validation score was 0.8409 against 0.9407 for the baseline. The development-selected policy therefore remains the baseline. The eight runs recorded approximately 16.2 minutes of cumulative training and validation epoch time under varying CPU load.

Multiple training seeds and development-fold repetitions would help assess the stability of these results. `regularization.py` saves eight completed fits, 64 epoch records, prediction exports, checkpoints and paired contrast intervals in `runs/enhancements/regularization/`.

# Prediction using geometry and slice selection alone

The expert annotation and the file inventory can carry class information even before MRI intensities are considered. For each prepared 128 × 128 binary tumor mask, we measured its image-relative area, normalized row and column centroids, and logarithm of the bounding-box width-to-height ratio. Each patient received the corresponding four medians across their slices. An additional feature was log(1 + number of released slices). A standard scaler and an L2-regularized multinomial logistic regression (C = 1) were fitted only on the 163 training patients. The reference rule predicted the majority training class. Three feature sets were compared using the same simple logistic classifier and the same patient groups.

Table: Patient-level prediction using the available metadata or annotations.

| Predictor | Validation F1 | Test correct | Test macro F1 | Test 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Training class prior | 0.190 | 13/35 | 0.181 | [0.181, 0.181] |
| Slice count | 0.246 | 16/35 | 0.354 | [0.242, 0.461] |
| Expert mask geometry | 0.550 | 16/35 | 0.464 | [0.305, 0.611] |
| Geometry and slice count | 0.618 | 21/35 | 0.603 | [0.447, 0.745] |

![Validation and test macro F1 for each geometry or slice-selection baseline.](latex/assets/appendix-d-geometric_baselines.png){width=78%}

The combined rule improved test macro F1 by 42.25 percentage points over the majority reference (paired 95% interval +26.61 to +56.44). The majority interval is degenerate because class-stratified resampling preserves the test class totals. To assess partition sensitivity, the fixed combined classifier was also evaluated through five stratified patient folds on all 198 development patients, repeated with partition seeds 42, 43 and 44. Both scaling and regression were fitted within each training fold. The pooled out-of-fold macro F1 values were 0.6830, 0.6863 and 0.6812 (mean 0.6835, sample SD 0.0026). Mean accuracy was 0.6785 (sample SD 0.0029). The narrow spread describes these repeated partition assignments among the same development patients.

These results show that geometry and slice selection contain information associated with the reference classes. The location and shape measurements use expert annotations and may include valid anatomical clues. Slice count may reflect representative-image selection and other dataset characteristics. The success of this simple classifier raises a model-specific question about whether a whole-slice CNN learns any of the same cues.

# Separate CNN training with visible and hidden tumor pixels

The preceding baseline motivates a direct intervention during learning. The four-block CNN from the original companion implementation was instantiated through its model factory at pinned commit `d5f78fa23fb979fa6ba0c45da445d6675b79c539`. We used its two whole-slice architectures, A1 with global average pooling (294,099 parameters) and A2 with global and 2 × 2 spatial average pooling (295,635 parameters). The local experiment varies the visible versus hidden tumor condition within each architecture. The source implements the architecture originally described on pp. 19–20 of the original report. [Reference source](https://github.com/OUSSAMA-444444/the-tumor-paradox/tree/d5f78fa23fb979fa6ba0c45da445d6675b79c539)

Each slice starts from the local 128 × 128 previously prepared intensity array. We calculate the mean and standard deviation of positive pixels outside the tumor annotation, then apply this same transform to both conditions. The visible condition retains the normalized lesion pixels. In the hidden condition the annotation pixels are replaced by zero, corresponding to the normalized non-tumor foreground mean. We verify equality outside the mask and then area-resample both views to 64 × 64. Both views use the expert mask when computing normalization. The earlier 128 × 128 preparation uses whole-image percentile scaling, quantization and interpolation, so indirect lesion information can remain in the processed image or its boundary. The hidden condition also preserves the location and outline of the replacement region.

All four networks were fitted independently from paired initialization and shuffle seeds (42) on the local training patients. They used AdamW at 0.0003, cosine annealing towards 0.00001, batch size 32 and a five-epoch CPU budget. Validation patient macro F1 selected the earliest maximizer. These choices adapt the companion architecture to our fixed-resolution CPU setting. The companion's original native-image training and five-fold model development have a different scope.

Table: Validation and test results of the matched visible/hidden input experiment.

| Model | Input condition | Selected epoch | Validation macro F1 | Test correct | Test macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | Visible | 3 | 0.8386 | 29/35 | 0.8265 |
| A1 | Hidden | 3 | 0.8386 | 29/35 | 0.8265 |
| A2 | Visible | 5 | 0.8716 | 29/35 | 0.8301 |
| A2 | Hidden | 2 | 0.8386 | 29/35 | 0.8294 |

![Validation macro F1 over five epochs for the four separately trained reference CNNs.](latex/assets/appendix-d-context_validation.png){width=78%}

A1's independently trained visible and hidden models predicted identical patient labels for all 35 patients in the local holdout. Its observed hidden-minus-visible F1 difference and paired bootstrap interval are all zero. A2's models agreed on 33 of 35 patient labels, with an F1 difference of −0.07 percentage points (95% paired interval −7.87 to +7.49). These outcomes show that the prepared hidden inputs retain enough information for meaningful classification on this benchmark. The two masking conditions may still convey information from the annotation outline, surrounding anatomy or earlier preprocessing. The observed equality does not establish equivalence on another patient population or isolate a particular shortcut.

# Held-out attribution and patient decision persistence

## Study population and experimental design

The original report analyzed attribution on 186 development patients. The additional local analysis uses 35 held-out patients and 420 slices, including 13 meningioma, 13 glioma and nine pituitary tumor patients. Both local checkpoints were fitted without these patients. The cohort had already been evaluated during the primary local study, so the new analyses are exploratory.

The classifiers are the local compact CNN and the ImageNet-initialized MobileNetV3 Small with its early encoder frozen during adaptation. Both receive prepared 128 × 128 full slices. The original correct patient counts were 31 and 29 of 35, with F1 of 0.892 and 0.835. Replaying the checkpoints recovered all original patient labels and probabilities to within $1.4 \times 10^{-7}$. The compact zero-fill explanations also matched the recorded slice-level quantities within $1.1 \times 10^{-7}$.

Predicted-class Grad-CAM used final feature grids of 16 × 16 and 4 × 4, respectively, bilinearly interpolated to the prepared mask. All 420 maps of each model had positive mass. Patient-weighted tumor mass was 2.01% and 2.62%, against a mean tumor area of 1.44% and matched-control masses of 1.70% and 1.53%. Every peak location was outside the tumor for 324 of 355 (91.3%) correct compact predictions and 321 of 350 (91.7%) correct MobileNet predictions. Low total mass and higher density than the area reference can coexist. The MobileNet grid especially limits spatial precision.

## Frozen prediction retention under two replacement values

Tumor pixels and matched non-tumor regions were replaced either by zero in normalized intensity space or by the mean of strictly positive pixels in the original slice. The latter value was calculated once per slice and reused for tumor and control images. Each control was an integer translation of the tumor mask, preserving shape and area while avoiding overlap with the tumor. Its fraction of strictly positive pixels had to be within 0.10 of the tumor region's fraction. A seeded search of up to 256 translation candidates found five controls for every slice. The same regions and original intensities were used for both networks and replacement operations.

For a patient, the predicted label was the argmax of the mean three-class probabilities across their slices. The control ensemble averaged the five control probability vectors for each slice before aggregating across the patient's slices. Label retention measures agreement with the original patient prediction, including any originally incorrect label. Correctness measures agreement with the reference diagnosis.

Table: Patient decisions under the four perturbation conditions for each model.

| Model | Fill | Original correct | Tumor correct | Tumor retained | Control correct | Control retained |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Compact CNN | Zero | 31 | 31 | 35 / 35 | 31 | 35 / 35 |
| Compact CNN | Mean | 31 | 31 | 35 / 35 | 31 | 35 / 35 |
| ImageNet MobileNet | Zero | 29 | 25 | 31 / 35 | 29 | 32 / 35 |
| ImageNet MobileNet | Mean | 29 | 27 | 31 / 35 | 30 | 34 / 35 |

![Patient label retention with tumor and matched-control occlusion.](latex/assets/appendix-d-occlusion_patient_retention.png){width=90%}

Compact tumor masking preserved all 35 patient labels and 406 of 420 slice labels under zero fill, and 418 slice labels under mean fill. MobileNet retained 379 and 381 slice labels, respectively. With one fixed control per slice, compact patient labels again remained unchanged, and MobileNet retained 32 of 35 under each fill. The patient aggregation can preserve a decision despite changes on individual slices.

For each patient, let the true-class probability drop be the original probability minus the perturbed probability. The paired contrast is the tumor drop minus the mean matched-control drop, so a positive contrast represents a larger score reduction after tumor masking. Its sign is reversed relative to the tumor-minus-control probability-change convention in Section 12.6 of the preceding report. The following percentile intervals resample entire paired patient observations 2,000 times with seed 42.

Table: Patient-weighted changes in annotated-class probability, in percentage points.

| Model | Fill | Tumor drop | Control ensemble drop | Paired difference and 95% interval |
| --- | --- | ---: | ---: | --- |
| Compact CNN | Zero | +1.26 | −0.11 | +1.37 [+0.42, +2.55] |
| Compact CNN | Mean | +0.98 | −0.07 | +1.05 [+0.18, +2.02] |
| ImageNet MobileNet | Zero | +4.26 | +1.75 | +2.51 [−0.59, +6.26] |
| ImageNet MobileNet | Mean | +2.40 | +0.39 | +2.00 [−1.26, +5.21] |

![Paired changes in annotated-class probability for the two replacement operations. Bars represent patient-bootstrap 95% intervals.](latex/assets/appendix-d-occlusion_paired_differences.png){width=90%}

The compact model showed a modest positive contrast under both replacement values, with both intervals above zero. MobileNet showed larger estimated contrasts, with substantial uncertainty and intervals spanning zero. Persistence of the compact patient decisions therefore coexists with measurable changes in its tumor-class scores.

## Grad-CAM target selection on incorrect predictions

For a correctly classified slice, the predicted and annotated target class coincide. When a classifier makes an error, the two logits define different derivatives and can highlight different regions. The extension computed a second map using the annotated-class logit on all 65 compact errors and all 70 MobileNet errors. A paired comparison retained only slices with positive total mass for both maps and averaged the valid paired observations within each patient.

Table: Predicted-class and annotated-class Grad-CAM mass on jointly valid, incorrectly classified slices.

| Model | Slices / patients | Predicted mass (%) | Annotated mass (%) | Difference and 95% CI (pp) |
| --- | ---: | ---: | ---: | --- |
| Compact CNN | 65 / 14 | 0.84 | 1.90 | +1.06 [+0.36, +1.86] |
| ImageNet MobileNet | 61 / 16 | 2.43 | 2.73 | +0.31 [−0.71, +1.36] |

![Positive activation inside the annotated tumor for the two target classes. Mask area is the corresponding uniform-map reference. The paired MobileNet sample excludes nine zero-mass annotated-class maps.](latex/assets/appendix-d-cam_target_comparison.png){width=90%}

Nine MobileNet annotated-class maps had zero positive mass and were excluded from the paired estimate. The paired mask-area references were 1.24% for compact and 1.28% for MobileNet. The compact model had more mass concentrated inside the lesion for the annotated class than for the incorrect predicted class. This is evidence of a target-dependent attribution pattern. The underlying class competition and the spatial distribution of positive activation are complementary aspects of the error.

The intervention results concern two fixed checkpoints on a single internal cohort. Zero and mean replacement both create artificial regions and retain the lesion's outline, adjacent anatomy and potential preparation cues. The matched controls account for shape, area and foreground coverage, while tissue characteristics and anatomical positions can still differ. The bootstrap intervals cover patient resampling conditional on the fitted models and the available cohort. A distinct external population, independently defined evaluation and realistic alternative perturbations would strengthen generalization claims. The original companion experiment's results remain applicable to its own development and independent-test partitions.

**Evidence and reproduction.** The standalone program `enhance_attribution.py` reads the local checkpoints `runs/final/full.pt` and `runs/transfer/full_imagenet.pt`. The directory `runs/enhancements/attribution/` contains the experiment protocol in `summary.json`, four complete slice- and patient-level prediction CSVs, and the accompanying figures. Running `python enhance_attribution.py` regenerates the analysis from the prepared data and saved checkpoints.

# Validation-fitted patient-level probability calibration

Temperature scaling adjusts the confidence of a model's class probabilities. We applied this idea to the local archived compact-CNN outputs at the patient level. For each input variant, a single positive temperature T was selected to minimize negative log-likelihood on its 35 validation patients, after aggregation of slice probabilities. The transformation was softmax(log(p) / T), with fixed bounds $T \in [0.1,10]$. We evaluated the fitted temperatures using the archived 35 test patients' probabilities. In addition to log-likelihood, we report the multiclass Brier score (mean summed squared probability error) and top-label expected calibration error (ECE) using five fixed equal-width confidence bins. [Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html)

Table: Confidence calibration on the same 35 test patients. Metric pairs report before / after scaling.

| Input | T | Val. NLL | Test NLL | Test Brier | Test ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full slice | 1.446 | 0.6094 / 0.5700 | 0.3990 / 0.4138 | 0.2159 / 0.2246 | 0.0445 / 0.0877 |
| Expert crop | 0.100 | 0.2538 / 0.0095 | 0.3570 / 0.7152 | 0.1983 / 0.1379 | 0.1470 / 0.0691 |

![Reliability plots showing empirical correctness and mean confidence for occupied test bins. Larger points represent more patients.](latex/assets/appendix-d-reliability.png){width=78%}

The crop checkpoint correctly classified all 35 validation patients, and the temperature fit reached the lower bound. Its mean test confidence increased from 0.767 to 0.983, while test NLL almost doubled. Its Brier score and five-bin ECE nevertheless improved. The full-slice model's three probability metrics worsened on test after recalibration. All patient labels remained fixed (31/35 full, 32/35 crop). These outcomes demonstrate how different probability metrics can respond differently to sharpening and how validation-selected confidence adjustments can transfer poorly. The calibration cohort had also been used for checkpoint selection, and a five-bin estimate with 35 patient predictions has limited resolution.

# Development difficulties, lessons and evidence

The original report already documents the issues encountered in the initial project. The additional work raised several new implementation and experimental problems.

Table: Additional development incidents and their resolutions.

| Difficulty | Action and verification |
| --- | --- |
| Network resolution and missing historical split manifest | Retrieved the public Git repository through an authorized local clone. The original approved partition was unavailable, so the extension used the checked local manifest with 163/35/35 patient assignments. The original and supplementary results have separate provenance. |
| Limited local CPU resources | Used the CPU PyTorch installation, fixed short training budgets and matched input shapes within each experiment. Saved progress and checkpoint weights after each fit. |
| Original occlusion exports emphasized probabilities rather than decisions | Saved all three class probabilities and recomputed patient-level label retention under both fill values and five controls. Original checkpoint predictions were replayed and checked. |
| Crop temperature fitted at the lower bound | Used fixed positive bounds and fitted on validation. The test NLL worsened despite improved Brier and ECE, showing the limits of fitting confidence on 35 validation patients. |

The extension accounts for twelve additional transfer and regularization fits plus four visible/hidden reference-architecture fits, with 100 completed training epochs. The original local compact study is a separate pair of 16-epoch baseline fits underpinning the frozen-model investigations. The original report's experimental ledger in Appendix A remains applicable to its separate campaign.

The new analysis shows that the compact classifier's patient decisions can persist after tumor replacement even when its true-class probabilities change. Training separate networks on hidden tumor intensities also produced 29 correct patients in every examined branch. The geometric baseline establishes that expert annotation descriptors and image selection carry predictive information in this dataset. The augmentation and dropout results illustrate why changes to training policy must be validated experimentally before selection. These observations help answer H1–H5 in the original report with complementary local evidence, while the prior five-fold comparison remains the stronger assessment of localization and pooling within its own protocol.

We would begin a future experiment by freezing patient assignments, preserving the complete predictions, selecting a matched baseline and defining the interpretation measures before opening the independent test data. Multiple training seeds, reserved new patients, automatic localization and more anatomically realistic occlusion would strengthen the remaining uncertainty. This extension used one shared local test set that had already been evaluated, one deep-learning seed and limited CPU budgets. It constitutes exploratory supplementary evidence.

## Reproduction record

The addition uses the student project's prepared manifest and recorded run outputs. The code and documentation were prepared with implementation and drafting assistance. The original study and its authors' contributions remain attributed.

Table: Local evidence for the additional experiments.

| Entry point | Saved evidence relative to the project root |
| --- | --- |
| `transfer_learning.py` | `runs/transfer/metrics.json`, checkpoint weights and probabilities |
| `regularization.py` | `runs/enhancements/regularization/`, 8 checkpoints, histories and bootstrap results |
| `shortcut_baseline.py` | `runs/enhancements/shortcut_baseline/`, baseline metrics and development CV |
| `context_ablation.py` | `runs/enhancements/context_ablation/`, 4 checkpoints and predictions |
| `enhance_attribution.py` | `runs/enhancements/attribution/`, per-slice and patient condition probabilities |
| `calibration.py` | `runs/enhancements/calibration/`, fitted temperature and reliability plots |
| `verify_enhancements.py` | `runs/enhancements/audit.json`, independently recomputed scores and file digests |

The executed notebook `mon_projet/02_extended_experiments.ipynb` contains the additional result tables and figures. The verification program checks the full patient coverage, probability vectors, classification metrics, paired comparison intervals, retention and calibration scores from the archived numbers.

## Supplementary references

- N. Srivastava et al. Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR 15, 1929–1958 (2014). [Article](https://www.jmlr.org/papers/v15/srivastava14a.html).
- C. Shorten and T. M. Khoshgoftaar. A survey on image data augmentation for deep learning. Journal of Big Data 6, 60 (2019). [Article](https://doi.org/10.1186/s40537-019-0197-0).
- A. Howard et al. Searching for MobileNetV3. ICCV (2019). [Article](https://arxiv.org/abs/1905.02244).
- C. Guo et al. On Calibration of Modern Neural Networks. ICML (2017). [Article](https://proceedings.mlr.press/v70/guo17a.html).
- R. M. Tejani et al. Checklist for Artificial Intelligence in Medical Imaging: 2024 Update. Radiology: Artificial Intelligence (2024). [Article](https://doi.org/10.1148/ryai.240300).
