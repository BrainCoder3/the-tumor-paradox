# How to check the three classifiers

The comparison uses the compact partition of the Cheng data. The input unit is a
slice. The statistical unit is a patient. Each classifier averages the three
softmax probabilities over all the slices from one patient and then takes
the largest component. Each patient therefore counts once.

| Classifier | Input | Correct patients | Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| Compact CNN, baseline | Whole slice | 31/35 | 88.57% | 89.25% |
| Compact CNN, crop | Expert region | 32/35 | 91.43% | 91.33% |
| MobileNetV3-Small, progressive fine-tuning | Expert region | 34/35 | 97.14% | 96.91% |

The original four-epoch ImageNet crop run and the new [progressive experiment](extensions/PROGRESSIVE.md)
chose the same classes for all 35 people. Their probability vectors can differ.
The ROI models need an expert mask at inference time. Comparing the first two
rows changes the input. Comparing the last two changes the architecture,
initialization and training schedule together. The other transfer arms provide
an initialization control. All these comparisons are exploratory because the
small internal test cohort had already been evaluated.

## Fresh checkout

The first three commands require Python 3.11+ and Node.js 22+ only. Run them
from the repository root before downloading data.

```bash
python scripts/check_submission.py
python -m unittest discover -s scripts -p test_comparison.py -v
node web/engine/check.mjs
node web/engine/check-comparison.mjs
```

The Python checks independently derive the patient counts, accuracies and
macro F1 scores from the three aggregate confusion matrices. They compare
the split digests, model identities, label order and validation selection.
The JavaScript check verifies the exported files and runs nine cases with
three classifiers on both original and masked inputs. Those 54 slice-level
predictions are software test cases. They do not estimate accuracy.
The comparison check selects one classifier, selects all three, interrupts a
model download, retries and tests paired changes in the score for the same
reference label. For each input the heatmap target is the current prediction,
which can change after masking.

The [comparison notebook](extensions/mon_projet/03_model_comparison.ipynb)
recomputes this table and the two validation checkpoint choices from the
released aggregates. It needs NumPy, Matplotlib and pandas.

For the complete public checks, install the [CPU environment](extensions/report/README.md#setup)
and run the following from the repository root. This adds native and compact
CNN forward passes, a training step, ROI preparation, patient aggregation and
negative tests for leakage, label changes, non-finite probabilities and missing cases.

```bash
python scripts/verify_release.py
```

## Train or replay

Follow the [reproduction guide](extensions/report/README.md) for a fresh fit.
Use `python restore_splits.py` from `extensions/` to recover the native partition
from the locally prepared inventory. The three restored CSVs must reproduce
their recorded SHA-256 fingerprints. The fold plan contains one digit per
sorted patient, with zero reserved for the test group. This preserves the
supplementary fold assignments and keeps patient tables out of the public tree.

Use the following commands from the repository root if the original archive
with `data/`, `runs/` and `upstream_reference/` is available. The replay reads
the existing model files, manifests and archived evidence. It fails on an
unexpected score, label, split or fingerprint. Temporary audit files are
written separately.

```bash
python scripts/check_submission.py --archive /path/to/archive --paired
python scripts/verify_release.py --archive /path/to/archive
python scripts/verify_release.py --archive /path/to/archive --native
```

To reproduce the pixel-by-pixel Grad-CAM comparison, follow the [export guide](web/engine/README.md)
and pass the temporary file to `python scripts/verify_release.py --maps cam-check.bin`.
The release includes three browser-ready weight files and nine credited example
slices. The training archives, patient identifiers and per-patient tables are
local inputs to the optional replay.

## Evidence and limits

- Compact CNNs: [checkpoint replay](extensions/verify_results.py) includes Grad-CAM and occlusion on all 420 test slices.
- Controls: [16 fitted variants](extensions/controls_replay.json) cover dropout, augmentation, hidden-tumor training and both transfer initializations. The [replay](extensions/verify_controls.py) compares validation and test outputs to saved evidence.
- Fine-tuning: [stage histories and confusion matrix](extensions/progressive_results.json), [replay and comparison](extensions/verify_progressive.py).
- Native one-epoch CNNs: the optional [checkpoint replay](extensions/verify_native_checkpoints.py) compares all 619 native test slices, 47 test patients and 20 external cases per classifier to the frozen records. The CPU replay matched all 2,744 class decisions across A1, A2, B1 and B2. The external cohort only contains pituitary tumors.
- Appendix D: [aggregate audit](extensions/report/results_73.json) and [recomputation](extensions/verify_report_73.py). This audit covers the supplementary protocol and its archived runtime evidence. The original 15-epoch historical checkpoints were unavailable for local replay.

The compact test cohort contains 420 slices from 35 people. The one-epoch
native replication uses 619 slices from 47 people. Four of the 47 patients
also appear in the compact test, 33 in compact training and 10 in compact
validation. The protocols should be reported separately. Twenty external
pituitary cases provide class sensitivity only. These models are research
classifiers for three tumor types and have no healthy class.
