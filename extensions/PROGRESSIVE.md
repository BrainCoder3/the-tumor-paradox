# Progressive fine-tuning on expert crops

We asked whether warming up the classifier before updating the deeper features would change which patients MobileNetV3-Small classified correctly. The earlier ImageNet ROI run already adapted the last feature blocks. This experiment adds a separate head-only stage, different learning rates and validation-based stopping. The two runs produced the same class labels for all 35 test patients.

## Reproduce the experiment

Use the [environment and data setup](report/README.md) from `extensions/`. Run `python data.py` once in a fresh checkout and place the [official MobileNetV3-Small weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) in `.venv/weights/`. The script verifies the ImageNet file digest before training. These commands use a new output directory and preserve the previous experiment.

```bash
python progressive_tuning.py --threads 3
python verify_progressive.py
```

If you have also run `python transfer_learning.py`, use `python verify_progressive.py --compare runs/transfer` to check paired patient labels against the previous four-arm experiment. For another run, pass the same fresh `--run` path to both progressive scripts.

## Protocol

The compact split contains 163 training patients (2,150 slices), 35 validation patients (494 slices), and 35 test patients (420 slices). Each annotated tumor is cropped to a square with a 20% margin on each side of the larger bounding-box dimension, then resized to 128 × 128. This input requires an expert annotation. The three input channels receive the same gray image, scaled to [0, 1] and normalized with the ImageNet channel means and standard deviations. The network predicts meningioma, glioma or pituitary tumor in that order.

| Stage | Updated parameters | AdamW learning rate | Epoch budget | Selected epoch | Validation patient macro F1 |
| --- | ---: | --- | ---: | ---: | ---: |
| Linear head | 1,731 | 0.003 | 2 | 2 | 0.941 |
| Late feature blocks and head | 738,219 | 0.0005 for the backbone, 0.001 for the head | 6 | 4 | 0.974 |

The first nine feature modules keep their ImageNet parameters and fixed BatchNorm statistics throughout. Their outputs are cached for training and validation. During the first stage the remaining feature modules are also frozen. We restore the best head, release feature modules from index 9 onward, and start a fresh AdamW optimizer. Both phases use slice cross-entropy, batches of 32, seed 42 and weight decay 0.01. We select the earliest maximum validation patient macro F1 in each stage. The patience threshold is three consecutive epochs without a strict improvement. The second phase reached its full six-epoch budget with a tie at epochs four, five and six.

## What the result means

Each patient contributes one prediction. We average slice probabilities before choosing the class. The progressive run classified 34 of 35 patients correctly, giving accuracy **97.14%** and patient macro F1 **96.91%**. One meningioma was predicted as a pituitary tumor. This is the same error as in the earlier partial fine-tune. The longer schedule therefore provided no observed improvement in patient classification on this previously explored split. The result describes a single seed, a small internal cohort and an expert-assisted crop. The native 47-patient study uses a separate partition and training schedule.

The [aggregate training record](progressive_results.json) contains the training curves, anonymized cohort totals, checkpoint fingerprint and confusion matrix. On the local machine, `runs/progressive/` also contains a private manifest, patient prediction CSV and `roi_imagenet.pt`. The verification script loads this checkpoint, replays all 420 test slices directly from the prepared pixels, checks the patient probabilities and recomputes the reported scores. Hardware and library differences can affect a fresh training run.
