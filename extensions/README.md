# Supplementary experiments for The Tumor Paradox

The [73-page final report](report/Tumor_Paradox_Final_73p.pdf) presents the original MRI classification study and nine supplementary sections on transfer learning, regularization, annotation-only baselines, Grad-CAM, occlusion, calibration, and native-resolution replication. The [aggregate numerical audit](report/results_73.json) records the verified supplementary results. The [reproduction guide](report/README.md) provides the complete experimental commands, dependencies and report compilation steps.

## Dataset

The [Cheng Brain Tumor Dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) includes 3,064 contrast-enhanced T1 MRI slices from 233 patients and is distributed under CC BY 4.0. Download the four original archives into `data/raw/`.

| Slices | Archive | Published MD5 |
| --- | --- | --- |
| 1–766 | [ZIP](https://ndownloader.figshare.com/files/3381290) | `74b949ad33f042e6e103523091cd1428` |
| 767–1532 | [ZIP](https://ndownloader.figshare.com/files/3381296) | `7e8a875500d2c8a346f270538e29890e` |
| 1533–2298 | [ZIP](https://ndownloader.figshare.com/files/3381293) | `8227bf6080cb71f15a88be8d25c79ae7` |
| 2299–3064 | [ZIP](https://ndownloader.figshare.com/files/3381302) | `b378a80d6174e5317d59eb28430c6652` |

## Supplementary results

| Experiment | Evaluation | Patient Macro F1 |
| --- | --- | ---: |
| Original B1 native CNN | 47-patient holdout, historical campaign | 97.66% |
| Partially fine-tuned ImageNet MobileNet, ROI | 35-patient local holdout | 96.91% |
| Compact ROI CNN without dropout | 35-patient local holdout, eight-epoch budget | 84.82% |
| Compact ROI CNN with dropout 0.2 | 35-patient local holdout, eight-epoch budget | 69.34% |
| Native A1, one epoch | Recovered 47-patient holdout | 93.85% |
| Native A2, one epoch | Recovered 47-patient holdout | 89.29% |
| Native B1, one epoch | Recovered 47-patient holdout | 87.46% |
| Native B2, one epoch | Recovered 47-patient holdout | 70.93% |
| Geometry and slice-count baseline | Recovered 47-patient holdout | 60.14% |
| Fully trainable ImageNet MobileNet, one epoch | Recovered 47-patient holdout | 61.04% |

The supplementary studies use different cohorts and training budgets. The recovered 47-patient holdout matches the historical cohort, and the reconstructed development folds match published aggregate counts. Of its 47 patients, 33 had been in the compact training set, 10 in validation and 4 in test. The historical checkpoints are unavailable locally. The audit independently recomputes the local experiments from their saved records and checks their checkpoint identities. The external sample measures pituitary sensitivity only.

## Code and materials

- [Compare three trained models in a notebook](mon_projet/03_model_comparison.ipynb). The comparison runs from aggregate data on a fresh checkout.

- [Three-model comparison and automated checks](../VALIDATION.md), including a [CPU replay of 16 controls](verify_controls.py)
- [Progressive unfreezing](PROGRESSIVE.md) and its [aggregate record](progressive_results.json). The original D.1 transfer experiment used a single training stage. The new two-stage run agreed on all 35 patient labels with that partly frozen ImageNet crop model.

- [Dataset exploration](mon_projet/01_explorer.ipynb) and [supplementary experiments notebook](mon_projet/02_extended_experiments.ipynb)
- Data and compact CNNs in `data.py`, `train.py`, `transfer_learning.py` and `regularization.py`
- Predictive controls in `shortcut_baseline.py`, `context_ablation.py` and `peer_protocol_baseline.py`
- Native training and evaluation in `peer_protocol_*.py`
- Result checks in `verify_results.py`, `verify_enhancements.py`, `peer_protocol_results.py` and `verify_report_73.py`
- [Compact report source](report/final_75p/) and [earlier reflowed LaTeX manuscript](report/latex/)
- Detailed records of the [local experiments](report/PEER_EXTENSION.md) and [native experiments](report/PEER_PROTOCOL_EXTENSION.md)

From the repository root, `python scripts/smoke_check.py` checks models, crops, evaluation and the saved split using synthetic inputs. It needs neither MRI data nor a pretrained checkpoint.

Run experiment commands from `extensions/` with the [reproduction guide](report/README.md). The repository includes aggregate results, a frozen fold plan and three inference exports. Use `python restore_splits.py` after preparing the inventory to reconstruct the native CSVs locally. Training checkpoints, patient tables, full MRI archives and caches stay in the local workspace. Fresh training can produce different scores on different hardware.
