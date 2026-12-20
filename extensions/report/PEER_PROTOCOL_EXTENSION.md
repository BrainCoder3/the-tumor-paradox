# Recovery of the reference study's patient partition

The supplementary experiments in this appendix follow the original *The Tumor Paradox* cohort partitioning protocol. The publicly available source was checked out at commit `d5f78fa23fb979fa6ba0c45da445d6675b79c539`. Its executed splitting notebook specifies a hierarchical mixed-integer program and exports the reviewed patient and slice manifests. The public checkout omits those exported files and the dataset integrity baseline. The original report gives the accepted cohort sizes and exact artifact fingerprints on printed pages 15, 54 and 58. We used those values and the local complete 3,064-slice inventory to assess which parts of the original partition could be recovered. [Pinned reference splitting notebook](https://github.com/OUSSAMA-444444/the-tumor-paradox/blob/d5f78fa23fb979fa6ba0c45da445d6675b79c539/notbooks/03_dataset_splitting.ipynb)

The metadata inventory was reconstructed with the original relative paths, patient identifiers, class strings and native image dimensions. Its byte-level SHA-256 digest is `606c8ed89cacfa38875811dba31d056bbd1c3a0a2bfeefdac646b9296361096a`, identical to the original published metadata fingerprint. Partition recovery used only these metadata records.

The reconstructed archive inventory was subsequently verified independently of the model scores. Combining each cached MATLAB source SHA-256 with its uncompressed ZIP member size and canonical relative path yielded the source study's published full content digest, `5aa7dfce802eeead68878fe6fd2bec7824652bcb1a9c5209789ec5d0b29e9d01`. This confirms that all 3,064 source files match the accepted original content inventory. The development and test caches contain 2,445 and 619 slices respectively, with disjoint patient memberships.

**Stage A.** The development/test assignment was recovered uniquely from the published optimum class counts and the verified integer tie objective, 45,941. The reference procedure orders patient identifiers as text and assigns within each group of equal class and slice count in nondecreasing partition order. Therefore, for any such group, the test assignment must contain a suffix of its sorted patients. A dynamic program enumerated the number of patients allocated to test from each group, preserving the exact published patient and slice counts for each class. With the seed-42 permutation of integer tie costs defined by the source notebook, the all-development cost is 55,201 and the optimal class-specific changes are −2,739, −3,793 and −2,728. Each class has exactly one minimizing allocation, giving a unique total cost of 45,941. The notebook records this same verified integer cost for its historical Stage A. The patient contributing the 15 native 256 × 256 images is recovered in the test set, as reported in the source notebook.

Table: Exactly recovered development and test membership, summarized by class.

| Class | Development patients / slices | Test patients / slices |
| --- | ---: | ---: |
| Meningioma | 65 / 565 | 17 / 143 |
| Glioma | 71 / 1,138 | 18 / 288 |
| Pituitary tumor | 50 / 742 | 12 / 188 |
| Total | 186 / 2,445 | 47 / 619 |

The original report provides digests for the complete manifests including fold assignments. The Stage A recovery is established by the exact inventory hash, the published aggregate counts, and the unique matching optimum. A separate independent audit recalculated these conditions from the saved allocation.

Earlier work in Appendix D used a different 163/35/35-patient split of the same release. Of the 47 recovered test patients, 33 had been allocated to training, ten to validation and four to testing in that earlier partition. The new models in this appendix are initialized independently and use only the 186 reconstructed development patients for training and budget selection. The prior exploratory work nevertheless limits any claim that the 47 recovered patients constitute a wholly unseen research cohort.

**Stage B.** The original five-fold optimizer's final objectives were time-limited, so the recorded fold assignments depended on the incumbent obtained in that execution. We attempted to reproduce the published integer tie score of 51,403 while satisfying the exact class-by-fold counts. This feasibility run reached its time limit without a candidate. The subsequent count-constrained solve reproduced every original published fold size, patient-class count and slice-class count. It respects the same patient separation and ordering constraints as the original notebook and therefore reproduces all three reported scientific balance objective values (3.113736, 0.107527 and 1.027956). Its integer tie cost was 87,623, and its patient and slice SHA-256 digests differ from the historical digests. Individual patient assignments within the five local development folds may therefore differ from the historical assignments.

Table: Local development folds, matching the reference's published class and slice counts.

| Validation fold | Patients | Meningioma slices | Glioma slices | Pituitary slices | Total slices |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 38 | 116 | 233 | 151 | 500 |
| 2 | 37 | 112 | 227 | 147 | 486 |
| 3 | 37 | 113 | 226 | 148 | 487 |
| 4 | 37 | 112 | 226 | 148 | 486 |
| 5 | 37 | 112 | 226 | 148 | 486 |

We additionally reran the source notebook's four optimization priorities with the original time limits and locally capped solver threads. The local SciPy version was 1.16.3, compared with 1.18.1 in the original run. This rerun reached the same scientific balance objective values, but its time-limited tie incumbent had cost 52,740 and its historical manifest hash checks also differed. Its attained slice allocation exchanges the fold-2 and fold-5 class-count pattern from Table E.2. Both reconstructions therefore preserve the original study's development/test separation and scientific balancing objectives. The count-constrained manifest was frozen for the supplementary training so that every compared arm uses identical patient assignments.

# Annotation geometry and slice-selection baseline within the recovered partition

This control investigates whether information related to tumor shape, position and slice selection is predictive without image texture measurements. Four slice-level features are extracted from the existing binary expert masks on the local 128 × 128 grid. They are tumor area fraction, normalized centroid row and column, and the logarithm of bounding-box width-to-height ratio. The corresponding patient features are medians over all released slices for that patient. The fifth possible feature is log(1 + slice count). Four rules were evaluated: the training-majority class, slice count alone, geometry alone, and geometry combined with slice count. The logistic models use a fixed L2 penalty (C = 1) and a standard scaler fitted within the same training fold as the classifier.

Using the reconstructed five-fold partition, the procedure generates one out-of-fold prediction for each of the 186 development patients. The four corresponding final predictors were fitted on the complete development cohort before extracting features from the 47 recovered test patients. The fixed feature definitions and hyperparameters were used in all folds. No test-based model selection was performed during this experiment.

Table: Patient-level geometry and slice-selection prediction.

| Predictor | Pooled OOF macro F1 (186) | Test correct (47) | Test macro F1 | Test 95% interval |
| --- | ---:| ---: | ---: | ---: |
| Majority class | 0.1842 | 18/47 | 0.1846 | [0.1846, 0.1846] |
| Slice count | 0.3605 | 22/47 | 0.3627 | [0.2659, 0.4500] |
| Expert mask geometry | 0.6031 | 22/47 | 0.4617 | [0.3332, 0.5914] |
| Geometry and slice count | 0.7081 | 28/47 | 0.6014 | [0.4645, 0.7306] |

![Pooled out-of-fold and held-out test macro F1 for the four patient-level baseline predictors.](runs/peer_protocol/baseline/baseline_comparison.png){width=84%}

The combined classifier gains 41.67 percentage points in patient macro F1 relative to the training-majority rule on the 47 recovered test patients (paired 95% interval +27.99 to +54.60). The intervals use 5,000 class-stratified patient bootstrap replicates with seed 42, following the uncertainty procedure of the source report. The majority score is constant under these class-stratified draws. The combined rule's individual development-fold F1 values are 0.6668, 0.7070, 0.6952, 0.7648 and 0.7016. These results establish class information in the measured annotation geometry and representative-slice counts within the recovered cohort. The geometry incorporates expert-localized anatomical information, and selected slice counts can encode acquisition or curation practices. Further controlled experiments are required to determine which of these associations influence a particular CNN.

# Native preprocessing and repeated CNN development

The local adapter reads the four original MRI archives using the upstream MATLAB loader. Native dimensions and patient and diagnostic labels are verified against the reconstructed slice manifest. For each development slice, normalization is performed on the positive-valued foreground with background values held at zero. Training uses the reference augmentation code with a maximum rotation of 10 degrees in either direction, contrast and Gaussian noise sampled according to the saved configuration. The image and tumor mask share the geometric transform. Horizontal flips require anatomical eligibility, which was unavailable in this release. The whole view preserves the native image, while the ROI view uses the expert's rectangular bounding box expanded by 20% per side, clipped at the source image boundary.

Both models share the upstream four-block convolutional backbone with GroupNorm and ReLU. In the repeated development comparison A1 receives the whole slice and B1 receives the expert-defined ROI; both summarize the final spatial map by global average pooling. The training order follows the original canonical relative-path sequence before applying the upstream seed derivation and shuffle. AdamW begins at 0.0003, convolution and linear weights have decay 0.01, and normalization weights and biases have zero decay. Cosine annealing approaches 0.00001. Up to four neighboring equally shaped slices form a physical batch. Gradient accumulation uses an effective window of 16 slices including a correctly weighted final partial window. Cross-entropy is calculated per slice and validation macro F1 per patient after averaging probabilities across slices.

The exact reference training schedule included longer training and early stopping using its original development folds. The new comparison is a shorter, native-resolution experiment on the reconstructed folds. Each seed and model combination is evaluated on the same patient partition, and the earliest validation-F1 maximizing epoch is selected. Any final training duration is chosen only from completed development fits. Every evaluation of the 47 recovered test patients is separate from these choices. The source implementation and saved patient manifests provide traceable provenance for this adaptation.

The reference A1 architecture was first run for three native-resolution epochs on fold 1 to establish that the pipeline could train on the recovered cohort. Its learning losses were 0.922, 0.611 and 0.439, with patient-level validation macro F1 of 0.730, 0.800 and 0.774. The selected checkpoint was epoch 2. This pilot was retained separately. Because the measured native training cost was substantially higher than expected, the subsequent repeated experiment focused on the B1 configuration, which was the original report's best patient-level model, with a fixed one-epoch budget per fold for seeds 42 and 43. The shortened screening experiment measures seed and fold variability. The original model-selection campaign used a substantially longer 20–30-epoch schedule.

Table: Ten complete native B1 fits on five patient-disjoint validation folds and two seeds.

| Validation fold | Patients | Macro F1, seed 42 | Macro F1, seed 43 |
| --- | ---: | ---: | ---: |
| 1 | 38 | 0.8838 | 0.8903 |
| 2 | 37 | 0.6387 | 0.7579 |
| 3 | 37 | 0.9410 | 0.9147 |
| 4 | 37 | 0.9449 | 0.9203 |
| 5 | 37 | 0.5898 | 0.8853 |
| Pooled OOF | 186 | 0.8093 | 0.8771 |
| Correct patients (OOF) | 186 | 151 | 164 |

![The five native B1 validation scores for each seed, with the pooled patient-level score marked by a diamond.](runs/peer_protocol/figures/five_fold_results.png){width=85%}

Seed 42 produced a pooled out-of-fold macro F1 of 0.8093, and seed 43 produced 0.8771. The mean of the two pooled scores was 0.8432 and their sample standard deviation was 0.0479. Two seeds give a limited measure of training variability, and the same development patients appear in both repeats. The fold-level results make clear that a single short fit can give an optimistic or pessimistic impression. The common final duration is one epoch, determined by the fixed development budget, and the original reference seed 42 is retained for final fits.

# Fully trainable MobileNet initialization comparison

The four-arm transfer experiment in Appendix D froze early feature modules for both random and pretrained MobileNet. A randomly initialized frozen encoder is a deliberately limited comparator. The new paired pilot compares two MobileNetV3 Small models with all 1,520,931 parameters trainable. One starts from its default random initialization, and the other loads the official ImageNet-1K weights. The three-class classification head has the same seeded initialization in both. The native expert-guided ROI is extracted before resizing to 128 × 128 for this separate architecture. Its normalized intensities are clipped to [−3, 3], mapped to [0, 1] and standardized after replication into three input channels. Both models share fold 1, the same training inputs, initial learning rate of 0.0003, AdamW, and one epoch of training. The short pilot follows the use of fold 1 for feasibility and hyperparameter checks in the original study.

Table: One-epoch fully trainable MobileNet pilot on the 38-patient validation fold.

| Initialization | Train loss | Validation loss | Correct patients | Validation macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Random | 0.6440 | 1.0884 | 15/38 | 0.1887 |
| ImageNet | 0.4535 | 0.6871 | 32/38 | 0.8487 |

The random classifier's one-epoch checkpoint was retained from the interrupted two-epoch pilot, before its later epochs were discarded. The optimizer's first-epoch update sequence, seed, and learning rate are identical in a one-epoch schedule. The pretrained arm completed the same one-epoch budget under the optimized loader. This large validation difference supports useful initialization at this short update budget. It leaves open whether the randomly initialized architecture catches up after more training. No ImageNet or random test score was available while defining this revised pilot budget.

Both initializations were subsequently trained from scratch or from the specified pretrained weights on all 186 development patients, with the duration fixed at one epoch. The resulting checkpoints were fingerprinted before evaluating the 619 slices from the 47 recovered test patients. Test inference used CPU and training used CUDA. Patient probabilities were averaged across the available slices, as in the reference study.

Table: Independent internal test of the fully trainable MobileNet initializations.

| Initialization | Correct patients | Patient macro F1 | Correct slices | Slice macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Random | 12/47 | 0.1356 | 188/619 | 0.1553 |
| ImageNet | 30/47 | 0.6104 | 440/619 | 0.6740 |

![Patient macro F1 on the 38-patient pilot validation fold and the 47-patient internal test.](runs/peer_protocol/figures/fully_trainable_transfer.png){width=84%}

The random model predicts pituitary tumor for every test patient after only one epoch. ImageNet initialization improves the test macro F1 by 47.48 percentage points. The pretrained model correctly classifies all 18 glioma patients, seven of 17 meningioma patients and five of 12 pituitary-tumor patients. The improvements are conditional on the one-epoch budget and the relatively small 128-pixel input of this transfer experiment. They justify investigating a longer fine-tuning schedule in a future development study.

# Frozen native CNN evaluation and attribution

We used the four reference model configurations to examine the effect of both image view and pooling. A1 and A2 receive complete MRI slices. B1 and B2 receive the expert-defined native ROI. A1 and B1 use global average pooling to obtain a 128-component feature vector. A2 and B2 concatenate the global average and four 2 × 2 spatial averages, yielding 640 features for the linear classifier. This lets the second pooling strategy retain coarse spatial information. The four models otherwise share the same convolutional blocks, preprocessing and optimization settings.

For the new fixed-budget comparison we retain the reference seed 42, train each configuration for one epoch on all 2,445 slices from the 186 development patients, and freeze the resulting checkpoint before evaluating the 47 recovered test patients. The one-epoch decision follows the completed B1 development campaign and hardware budget. It provides a common training exposure across all four configurations. The original report used longer development-selected schedules and its unavailable historical weights, so the results of the short experiment must be interpreted alongside that distinction.

Table: The four completed native training runs on the full development partition.

| Model | Input | Pooling | Training loss | Epoch time (s) |
| --- | --- | --- | ---: | ---: |
| A1 | Whole slice | Global | 0.8269 | 236.7 |
| A2 | Whole slice | Spatial pyramid | 0.8112 | 189.4 |
| B1 | Expert ROI | Global | 0.6833 | 229.8 |
| B2 | Expert ROI | Spatial pyramid | 0.5005 | 157.5 |

Here the training loss reflects the image-level cross-entropy averaged over the development slices. It is informative about optimization progress; the patient-level test measures below provide the separate evaluation of generalization.

Table: Classification on the recovered 47-patient, 619-slice test cohort.

| Model | Patient correct | Patient macro F1 | Patient 95% interval | Slice correct | Slice macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 44/47 | 0.9385 | [0.8612, 1.0000] | 546/619 | 0.8913 |
| A2 | 42/47 | 0.8929 | [0.8031, 0.9771] | 531/619 | 0.8701 |
| B1 | 42/47 | 0.8746 | [0.7629, 0.9531] | 501/619 | 0.7757 |
| B2 | 37/47 | 0.7093 | [0.5763, 0.8371] | 474/619 | 0.7105 |

![Patient-level confusion matrices of the four frozen native models.](runs/peer_protocol/figures/final_confusion.png){width=98%}

With the limited training duration, A1 has the highest observed test macro F1. The class errors are instructive. Both crop models classify all 18 glioma patients correctly, yet B1 and B2 correctly identify just eight and three of the 12 pituitary patients, respectively. Both whole-image models correctly identify all 12 pituitary patients. The B1 versus A1 difference in patient macro F1 is −6.39 percentage points, with a paired 95% interval of [−19.31, +5.27] points. The B2 versus A2 difference is −18.36 points, with a paired interval of [−33.87, −3.30]. The intervals are derived from 5,000 class-stratified paired patient bootstrap draws and describe uncertainty conditional on these fitted models.

These results qualify the original study's benefit from tumor-localized inputs. The original campaign selected configurations over a much longer schedule. In the new fixed one-epoch experiment, the complete MRI can be very informative before the ROI models have converged, particularly for pituitary location. A1's observed score is exploratory because only B1 received the complete repeated development screening here. The test was evaluated after all four checkpoints were frozen, and we do not use these test results to choose another training duration or a replacement final model.

**Patient probability calibration.** To check the reliability of B1's confidence scores, we collected the 186 out-of-fold patient probability vectors from seed 42. We transformed each class probability by raising it to the power 1/T and renormalizing across the three classes. The temperature T was fitted by minimizing the development negative log likelihood and was equal to 0.7907. This value was then applied unchanged to the previously frozen B1 final fit on the 47 test patients. The class ordering is preserved for positive temperatures, and the 42 correct test predictions remain the same.

Table: B1 patient probability calibration before and after applying the development-fitted temperature.

| Patients | Condition | Log loss | Brier score | ECE (5 bins) | Mean confidence |
| --- | --- | ---: | ---: | ---: | ---: |
| Development (186) | Original | 0.5310 | 0.3009 | 0.0670 | 0.7449 |
| Development (186) | Calibrated | 0.5179 | 0.2972 | 0.0296 | 0.7974 |
| Test (47) | Original | 0.4518 | 0.2285 | 0.2036 | 0.6900 |
| Test (47) | Calibrated | 0.3877 | 0.1940 | 0.1470 | 0.7466 |

![Reliability plot for B1 on the recovered 47-patient test set, before and after fitting the temperature on development out-of-fold predictions. Marker size reflects bin sample size.](runs/peer_protocol/calibration/reliability.png){width=75%}

The calibrated probabilities show lower log loss, Brier score and estimated calibration error on the observed test patients. This is consistent with B1's relatively low original confidence under the short training budget. The five confidence bins contain relatively few held-out observations, and the temperature is estimated from a mixture of fold-specific models. A larger independent calibration evaluation would be needed before using confidence thresholds for clinical decisions.

**Attribution and perturbation controls.** Grad-CAM is computed at the final post-ReLU convolutional block for the true-class logit and the predicted-class logit. Maps are interpolated onto the model's native visible input domain. We normalize the positive values to unit mass and measure how much mass falls inside the expert tumor mask. We also record the tumor area fraction, the ratio of mass to area and whether the maximum falls inside the annotation. Averaging first within each patient gives patients with many released slices the same weight as patients with few. Maps without positive activation are counted separately because mass and enrichment are undefined for them. A crop necessarily has a larger relative tumor area than its complete MRI and its localization mass needs to be read with that geometric baseline.

Grad-CAM is an attribution measure. To test sensitivity to changes in the actual input, we extend the whole-image occlusion analysis with three matched-control protocols on A1 and A2. The first uses the nearest admissible integer translation of the tumor footprint within the nonzero MRI foreground, disjoint from the tumor. Both regions are filled with zero after foreground normalization. The second adopts a stricter geometry proxy, eroding the foreground by 1.5% of the smaller native dimension and excluding an equally large lesion halo. Up to two same-shape control positions are selected by surrounding mean and standard deviation, alongside a distance term. The third protocol fills each region using its own surrounding foreground mean instead of the global mean. This offers a simple check of sensitivity to the artificial constant intensity introduced by zero occlusion. Expert anatomical segmentations of these control locations are unavailable.

For each protocol, the original, tumor-occluded and control-occluded predictions use exactly the same eligible slices. Patient probabilities are formed by averaging all eligible slice probabilities. We record the change in the annotated-class probability and the proportion of original patient predictions retained after occlusion. Positive paired differences indicate a larger annotated-class probability reduction after tumor occlusion than after matched control occlusion. The paired 95% intervals use 5,000 class-stratified resamples of the eligible patients.

The A1 result illustrates the original question particularly clearly. Its patient macro F1 is 0.9385, yet the patient-weighted predicted-class Grad-CAM mass inside the tumor averages 1.16%, compared with an annotation area of 1.47%. Only 1.13% of the patient-weighted slice-level peak locations fall inside the tumor. In all three occlusion protocols, the original predicted class is retained for all 47 patients, including the 44 originally classified correctly. The local-intensity fill yields a positive paired probability reduction of 0.21 percentage points (95% interval +0.09 to +0.34); its magnitude is small. These complementary measurements support the conclusion that a strong classification score can coexist with a limited sensitivity to removal of the annotated lesion pixels in this particular setting. Surrounding anatomy, acquisition differences and other image features remain plausible sources of information.

![A1 cases chosen by a fixed hash ordering within each true class and slice-correctness group. From left to right, the original image and tumor outline, true-class CAM, predicted-class CAM, tumor occlusion and a matched interior control with local-intensity fill.](runs/peer_protocol/explanations/examples-A1.png){width=86%}

A2 shows the same retention of all 47 original patient predictions under each of the three perturbation protocols. Its predicted-class localization mass is even smaller, 0.58% of total positive mass. None of the three A2 comparisons shows evidence of a positive additional reduction in the tumor's annotated-class probability. Both whole-image models are therefore insensitive in terms of patient-class decisions to these particular tumor-replacement interventions. Some individual slice probabilities do change, and alternative lesions or removal methods may produce different results.

Table: Paired whole-image occlusion analysis. Probability differences are in percentage points; a positive value favors the tumor-specific reduction. All 619 slices and 47 patients were eligible for each comparison.

| Model | Control / fill | Tumor drop | Control drop | Paired difference (95% interval) | Tumor prediction retained |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | Nearest / zero | +0.05 | +0.15 | −0.10 [−0.23, +0.01] | 47/47 |
| A1 | Interior / zero | +0.05 | −0.02 | +0.06 [−0.03, +0.16] | 47/47 |
| A1 | Interior / local | +0.31 | +0.10 | +0.21 [+0.09, +0.34] | 47/47 |
| A2 | Nearest / zero | −0.11 | +0.02 | −0.12 [−0.27, +0.01] | 47/47 |
| A2 | Interior / zero | −0.11 | +0.07 | −0.18 [−0.34, −0.01] | 47/47 |
| A2 | Interior / local | −0.05 | +0.07 | −0.12 [−0.24, +0.00] | 47/47 |

![Additional reduction in the annotated-class probability compared with matched control occlusion, and retained original patient predictions for the six paired analyses.](runs/peer_protocol/explanations/occlusion-summary.png){width=98%}

Table: Grad-CAM localization of the four native models, with patient-weighted mass and predicted-class localization measures.

| Model | True-class mass (%) | Predicted mass (%) | Tumor area (%) | Predicted enrichment | Predicted peak hit (%) | Valid maps (true / predicted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 1.34 | 1.16 | 1.47 | 0.79 | 1.13 | 619 / 619 |
| A2 | 0.54 | 0.58 | 1.47 | 0.50 | 0.77 | 619 / 619 |
| B1 | 58.34 | 58.38 | 36.29 | 1.61 | 85.47 | 614 / 619 |
| B2 | 58.97 | 64.59 | 36.29 | 1.78 | 90.52 | 605 / 619 |

![Patient-weighted Grad-CAM mass in the annotation for the true and predicted class, with the tumor area as the uniform-map reference.](runs/peer_protocol/explanations/gradcam-summary.png){width=88%}

The crop models show considerably more activation in the annotation, even after accounting for its larger fraction of the input image. Their mean predicted-class enrichment is 1.61 and 1.78, compared with 0.79 and 0.50 for the whole-image models. The B1 and B2 true-class maps have five and 14 invalid slices, respectively, excluded from the corresponding localization means. All four models have valid predicted-class maps on all 619 slices. The combined evidence shows that better apparent localization and better classification need not move together under a short training budget. It also demonstrates why examining only a few heatmaps without the reference-mask area and a controlled input intervention can be misleading.

# Independent external pituitary sensitivity

The Cheng release contains three tumor diagnoses, but a verified public external cohort with all three diagnoses, patient identifiers and corresponding contrast-enhanced T1 masks was unavailable for this study. We instead examined a one-class external sensitivity sample from the independent Queen Square / University College London cohort, collected between 2021 and 2023. Its source publication and dataset are [Scientific Data](https://doi.org/10.1038/s41597-024-04218-8) and [Figshare](https://doi.org/10.6084/m9.figshare.27894084.v1). The external preview dataset was retrieved at the pinned public [mirror revision](https://huggingface.co/datasets/MedOtter/Pituitary_tumor/tree/a1c133e54ebed240b0b0ea45f6d165689294bb5b), with the verified 31,145,695-byte Parquet archive. It provides one maximum-tumor-area grayscale PNG per patient and a lossless paired mask. The tumor-gland annotation was decoded by its RGB palette, excluding the carotid labels.

The first 20 of 136 patients under the predeclared SHA-256 ordering of `external-v1:` followed by the patient identifier were selected before evaluating either model. This avoids choosing cases based on model predictions. Source files and the subset manifest are fingerprinted. The images were normalized using the original foreground z-score, and the MobileNet inputs were identically cropped with the expert 20% ROI and resized to 128 × 128. The comparison uses the frozen, fully trainable final MobileNet checkpoints from the reconstructed Cheng development cohort. The external images were used only for inference.

![Four examples from the fixed external subset, with the tumor-gland annotation overlaid.](runs/peer_protocol/external/subset_examples.png){width=90%}

Table: Pituitary-only sensitivity of the two frozen MobileNet classifiers on 20 external patients.

| Initialization | Predicted pituitary | Sensitivity | Wilson 95% interval | Mean pituitary probability |
| --- | ---: | ---: | ---: | ---: |
| Random | 20/20 | 100% | [83.9%, 100%] | 0.375 |
| ImageNet | 17/20 | 85% | [64.0%, 94.8%] | 0.646 |

![External pituitary-only sensitivity and Wilson confidence intervals for the two frozen MobileNet models.](runs/peer_protocol/external/transfer_sensitivity.png){width=88%}

The randomly initialized model assigned the pituitary class to every external case, with a mean pituitary probability of only 0.375. The pretrained model classified 17 cases as pituitary and the other three as glioma. A constant predictor of the single available class has perfect recall by construction. The patient-level probabilities and the original three-class test are needed to interpret discrimination. The external subset cannot estimate specificity or three-class macro F1. Differences in acquisition site, maximum-lesion slice selection, preview intensity rendering, field of view and the tumor-gland mask further limit generalization claims.

The four frozen native CNNs were also evaluated on the same 20 external patients. They used their original whole-image or native ROI view without MobileNet's 128-pixel resizing.

Table: External pituitary sensitivity of the native reference CNNs under the short training budget.

| Model | Correct pituitary | Sensitivity | Wilson 95% interval | Mean pituitary probability |
| --- | ---: | ---: | ---: | ---: |
| A1 | 19/20 | 95% | [76.4%, 99.1%] | 0.745 |
| A2 | 20/20 | 100% | [83.9%, 100%] | 0.693 |
| B1 | 4/20 | 20% | [8.1%, 41.6%] | 0.253 |
| B2 | 1/20 | 5% | [0.9%, 23.6%] | 0.172 |

![Pituitary sensitivity and Wilson intervals of the four frozen native models on the fixed 20-patient external sample.](runs/peer_protocol/external/evaluation/sensitivity.png){width=86%}

On the recovered internal test, the whole-image models correctly identify all 12 pituitary patients. Their higher observed sensitivity on the external sample is consistent with this class-specific pattern. Conversely, B1 and B2 assign the external cases much lower mean pituitary probabilities and frequently predict glioma or meningioma. This small single-diagnosis sample raises questions about transfer of the crop models under a short training schedule. It does not separate the effects of training duration, anatomical coverage and differences in sampling or acquisition.

# Practical difficulties and lessons from the replication

The first difficulty was gaining access to usable images. The source archive contains four ZIP files, each holding MATLAB files, and successive slices frequently belong to the same patient. We opened individual files with `h5py`, decoded the patient identifier, checked the label and mask, and inspected the images with their contours overlaid. Working through the exploratory notebook revealed a missing mask variable and an incorrectly activated Python environment. The corrected notebook, English figures and journal retain evidence of those steps. This stage made it clear that the number of images alone was insufficient to describe the independent sample available for evaluation.

The largest reproducibility obstacle was the absence of the accepted split manifests and original checkpoint files. Recovering the exact raw content and the development/test allocation made it possible to repeat evaluations on the original held-out patients. The time-limited fold assignments remained a source of variation. We recorded the new manifest and every checkpoint fingerprint, so another researcher can work with the same local assignments without repeating the optimization.

**Training time, hardware and interrupted runs.** Training was one of the most demanding parts of the project. Our initial Windows Python environment had CPU-only PyTorch, so the early experiments ran on the CPU. We then verified CUDA support in our Kali Linux environment under WSL and moved the native-resolution CNN experiments to the NVIDIA T500, which has 4 GB of graphics memory. The native images have variable spatial dimensions and the larger slices need substantial memory for the intermediate convolutional activations. We used physical batches of up to four equally shaped slices and gradient accumulation to retain an effective batch size of 16. This let us preserve the original image resolution within the available graphics memory.

GPU availability alone did not resolve the training-time problem. The first epoch of the native A1 pilot took approximately 503 seconds (8 min 23 s) while the loader read files on the Windows filesystem from WSL. After copying the cache to the Linux filesystem, verifying the files by SHA-256 and improving ordered loading, the same epoch took 164 seconds (2 min 44 s) and reproduced the same loss and validation F1. This reduced its measured duration by approximately 67%. We also verified all seven files used for the held-out test after copying the cache.

During the fifth B1 development fit, progress became unusually slow. Its completed rerun still took 327 seconds, compared with 108–181 seconds for the other recorded B1 validation fits. We checked the running process, memory and GPU activity, stopped the affected execution, retained the completed checkpoints and resumed with sequential data preparation and progress reporting every 512 slices. Saving metrics and checkpoint fingerprints at the end of each fit let us recover without starting all five folds again. The ten B1 development fits were eventually completed.

Table: Recorded cumulative computation time for selected completed local experiments. Times are rounded to the nearest second and include validation or explanation computation where applicable.

| Experiment | Completed work | Recorded duration |
| --- | --- | ---: |
| Regularization grid (CPU, Appendix D) | 8 fits, 64 epochs | 16 min 12 s |
| Visible/hidden reference models (CPU, Appendix D) | 4 fits, 20 epochs | 8 min 18 s |
| Native A1 development pilot | 3 epochs | 8 min 57 s |
| Native B1 repeated development | 10 fits, 10 epochs | 26 min 29 s |
| Four native final CNNs | 4 fits, 4 epochs | 13 min 33 s |
| Fully trainable MobileNet | 2 pilot and 2 final fits | 14 min 33 s |
| Native Grad-CAM and occlusion | 4 models, 619 slices each | 6 min 50 s |
| Recorded cumulative time | Selected completed work | 1 h 34 min 52 s |

These measurements sum only the recorded successful computational stages. The actual project took longer because of the first interrupted or discarded attempts, dependency setup, dataset integrity checks, cache preparation, split optimization, separate test evaluation, and time spent investigating errors. The original campaign recorded 602 epochs. Even using an illustrative average of three minutes per epoch on our hardware would amount to about 30 hours of epoch computation. That estimate is a planning calculation rather than an observed training time. We consequently used a one-epoch common budget for the four native final fits, a three-epoch A1 pilot, and the ten B1 development fits on five folds and two seeds. The shorter budget leaves convergence and longer-schedule comparisons open, especially for randomly initialized models. PyTorch also reported that adaptive pooling backward on CUDA lacks a deterministic implementation. Seeds and checkpoint fingerprints are preserved, while bitwise training determinism cannot be guaranteed.

**What we learned about regularization.** During the dropout experiment, we saw that a lower validation loss can coexist with a lower patient classification score. With the compact CNN and eight-epoch budget, the baseline was selected on validation for both complete images and crops. On the separate 35-patient test, crop Macro F1 fell from 84.82% to 69.34% after adding dropout at a rate of 0.2. This taught us to inspect training and validation curves before deciding whether a model needs more regularization. In a future project, we would start with a simple baseline, use dropout when there is evidence of overfitting, compare the validation results at different dropout rates and keep the variant that generalizes best. The effect depends on the architecture, dataset and training schedule, so each proposed technique deserves an experiment of its own.

If we began a similar project again, we would first verify the archive inventory and patient identifiers, inspect a few annotations, freeze patient-level splits, and establish a small representative training run with time and memory measurements. A majority classifier and simple geometric features would provide early reference points. We would then select the image preprocessing, model and training budget on development patients alone, save the model weights with the corresponding split manifest, and finally compare classification metrics with perturbation and localization evidence. The exercises with whole scans, crops, external samples and a pretrained backbone demonstrate how different aspects of the data can influence a classification score. The geometry-only results in particular encourage caution when interpreting performance as evidence that a model has learned tumor appearance.

The reproducibility evidence includes the frozen patient manifest at `runs/peer_protocol/splits/local_manifest.csv`, the training, transfer and baseline metric files in `runs/peer_protocol/`, and the external cohort manifest in its `external/` subdirectory. The scripts `peer_protocol_train.py`, `peer_protocol_transfer.py`, `peer_protocol_explain.py`, `peer_protocol_calibration.py` and `peer_protocol_results.py` use the pinned architecture and saved manifests. Appendix D and the original chapters retain their own experimental histories and evaluation cohorts.
