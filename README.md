# The Tumor Paradox

Can a brain tumor classifier be accurate while paying very little attention to the tumor itself?

I wanted to understand what happens when a model gets the classification right for reasons we haven't measured. I took the [original study by Oussama](https://github.com/OUSSAMA-444444/the-tumor-paradox) as a starting point and extended its experiments to examine attribution, shortcut learning, transfer learning, calibration, and robustness under controlled changes to the MRI.

The original implementation is preserved in this repository. My experimental work is in [`extensions/`](extensions/), with the methods, results and limitations documented in Appendices D and E of the report.

[Read the final report (73 pages)](extensions/report/Tumor_Paradox_Final_73p.pdf) · [Verified results](extensions/report/results_73.json) · [My experiments and how to run them](extensions/README.md) · [Report source and reproduction](extensions/report/README.md)

## What I found

The result that surprised me most came from the one-epoch A1 experiment. The model classified 44 of 47 patients correctly, with a patient-level macro F1 of **93.85%**. Its predicted-class Grad-CAM maps placed just **1.16%** of their positive mass inside the expert tumor annotations, compared with an average tumor area of 1.47%. Under each of three matched tumor-occlusion protocols, all 47 original patient predictions were retained, including the 44 correct ones.

These observations raise a question about what information the classifier uses. The surrounding anatomy, acquisition differences and other features may all contribute. The evidence shows limited sensitivity to these particular interventions, while the role of specific shortcuts and residual tumor information remains open.

| Experiment | Result | Evaluation setting |
| --- | --- | --- |
| Whole-slice A1, one epoch | 93.85% macro F1, 44/47 correct | Recovered internal cohort, D.7 |
| A1 tumor occlusion | 47/47 predictions retained in each protocol | Same 47 patients, D.7 |
| Geometry and slice count only | 60.14% macro F1, 28/47 correct | Same 47 patients, D.3 |
| ImageNet-initialized MobileNetV3 ROI, partially fine-tuned | 96.91% macro F1, 34/35 correct | Separate local partition, Appendix D |
| B1 probability calibration | Log loss 0.4518 to 0.3877 after temperature scaling | Recovered cohort, D.6 |

The MobileNet experiment used a different patient split and training budget, so its score belongs to a separate comparison. For the original whole-slice architecture, annotations and the number of available slices also carried class information without image intensities. That makes them useful controls when investigating possible shortcuts.

![Paired probabilities and patient prediction retention for the whole-slice models.](extensions/report/latex/assets/appendix-e-occlusion-summary.png)

*[Attribution and occlusion results](extensions/report/PEER_PROTOCOL_EXTENSION.md#frozen-native-cnn-evaluation-and-attribution). Probability changes are measured against same-area controls, with uncertainty estimated at patient level.*

[View the six selected MRI cases, Grad-CAM maps and matched occlusions](extensions/report/latex/assets/appendix-e-examples-A1.png). The cases were selected by a fixed ordering within each class and slice-correctness group, including correct and incorrect predictions.

## Dataset and study design

The [Cheng brain tumor dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) contains 3,064 contrast-enhanced T1 MRI slices from 233 patients, in three classes: meningioma, glioma and pituitary tumor. Every experiment splits the data by patient and aggregates their slice probabilities before calculating patient-level metrics.

![Examples of the three MRI tumor classes.](assets/mri-examples.png)

The original study compares four configurations of the same four-block CNN. A1 and A2 receive the whole slice, B1 and B2 receive an expert-defined region of interest (ROI). A1/B1 use global average pooling, while A2/B2 also retain a coarse 2 × 2 spatial grid. A crop assumes that expert localization is available at inference time.

### My extensions

- **Appendix D.1–D.6:** I trained models on a separate 163/35/35-patient partition, evaluated transfer learning and regularization, and tested whether shape, location and slice counts could predict the class. I then compared whole-image models under matched visible and hidden tumor conditions. [Detailed experimental record](extensions/report/PEER_EXTENSION.md)
- **Appendix D.7–D.9:** I recovered the original 186/47 development/test membership, verified it against the published inventory fingerprints, reconstructed balanced five-fold development splits and trained fresh models at native resolution. I also extended the attribution, calibration and external sensitivity experiments. [Detailed native study](extensions/report/PEER_PROTOCOL_EXTENSION.md)
- **Appendix E:** The glossary and reproduction guide describe the terms and main scripts in the submitted report.

The recovered development/test membership is exact, but the reconstructed development folds can differ from the historical folds. In the earlier Appendix D exploration, 43 of the 47 recovered test patients had been used for training or validation. Later training was restricted to the recovered development cohort, but earlier exposure limits the independence of these experiments at the study level.

## Original study results

For context, the reference study reported the following patient macro F1 values after its longer development and training campaign. These are the original project's results.

| Model | Input | Pooling | Development (186 patients) | Test (47 patients) |
| --- | --- | --- | ---: | ---: |
| A1 | Whole slice | Global average | 90.57% | 96.19% |
| A2 | Whole slice | Spatial pyramid | 89.53% | 96.19% |
| B1 | Tumor ROI | Global average | 96.64% | 97.66% |
| B2 | Tumor ROI | Spatial pyramid | 94.98% | 95.68% |

B1 classified one more test patient correctly than A1. The paired 95% bootstrap interval for its macro F1 advantage runs from −5.02 to +9.09 percentage points, so the benefit of cropping on held-out patients remains uncertain.

## Try the code

The fastest way to check the model and evaluation code is to run a small CPU check with synthetic inputs. It needs neither the MRI dataset nor pretrained checkpoints.

```bash
python -m venv .venv
source .venv/bin/activate                 # Linux / WSL
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r extensions/requirements.txt
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python scripts/smoke_check.py
```

The [experiment guide](extensions/README.md) covers the dataset archives, preserved manifests, training, attribution, calibration and external evaluation. Raw MRI files, model checkpoints and patient-level prediction exports are not included. The original trained weights are unavailable.

## Repository guide

| Contents | Where to look |
| --- | --- |
| Complete report and figures | [73-page PDF](extensions/report/Tumor_Paradox_Final_73p.pdf), [report guide](extensions/report/README.md), [earlier 94-page edition](extensions/report/final_report_extended.pdf) |
| Experimental extensions | [Extension guide](extensions/README.md), [verified aggregate results](extensions/report/results_73.json), [local detailed experiments](extensions/report/PEER_EXTENSION.md), [native detailed study](extensions/report/PEER_PROTOCOL_EXTENSION.md) |
| Model architecture and training | [Reference CNNs](src/models.py), [original training](src/training/), [new native training](extensions/peer_protocol_train.py), [transfer learning](extensions/peer_protocol_transfer.py) |
| Patient splits and preprocessing | [Original notebooks](notbooks/), [recovered manifests](extensions/runs/peer_protocol/splits/), [native data adapter](extensions/peer_protocol_data.py) |
| Evaluation and reliability | [Patient aggregation](src/evaluation/aggregation.py), [bootstrap analysis](src/evaluation/statistics.py), [new occlusion analysis](extensions/peer_protocol_explain.py), [calibration](extensions/peer_protocol_calibration.py) |

## Limits

The experiments are research on small, retrospective cohorts. The external preview contains only 20 pituitary tumor patients, so it measures sensitivity for that class. A multicenter, independent evaluation would be necessary to determine whether the findings generalize. The models are not clinically validated.

## Sources and acknowledgments

The reference implementation and original results come from [OUSSAMA-444444/the-tumor-paradox](https://github.com/OUSSAMA-444444/the-tumor-paradox/tree/d5f78fa23fb979fa6ba0c45da445d6675b79c539), pinned at commit `d5f78fa23fb979fa6ba0c45da445d6675b79c539`. The supplementary experiments and report appendices describe my contributions. MRI examples and annotations come from the [Cheng dataset (CC BY 4.0)](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427).
