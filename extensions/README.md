# Supplementary experiments for The Tumor Paradox

These experiments extend the original whole-image and tumor-ROI study through transfer learning, regularization, patient-level baselines, attribution and occlusion, and calibration. The original implementation remains available in this repository. The native-resolution extensions use the reference architecture at commit `d5f78fa23fb979fa6ba0c45da445d6675b79c539`.

The [final report](report/final_report_extended.pdf) contains the complete original study and Appendices D and E, including the experimental results, interpretation, difficulties and limitations. The [LaTeX manuscript](report/latex/main.tex) and [compilation guide](report/latex/README.md) provide the whole report as a self-contained XeLaTeX project. The [exploration notebook](mon_projet/01_explorer.ipynb) shows the initial data inspection. The [extended notebook](mon_projet/02_extended_experiments.ipynb) reads experiment outputs and displays results after they have been generated locally.

## Main results

The original and local experiments use different training schedules and, for Appendix D, different patient partitions. Their scores should be interpreted within each experiment.

| Experiment | Evaluation | Patient Macro F1 |
| --- | --- | ---: |
| Original B1 native model | 47 patients, original training campaign | 97.66% |
| Partially fine-tuned MobileNet ROI | 35-patient local holdout | 96.91% |
| Compact ROI CNN without dropout | 35-patient local holdout | 84.82% |
| Compact ROI CNN with 0.2 dropout | 35-patient local holdout | 69.34% |
| New native A1, one epoch | Recovered 47-patient holdout | 93.85% |
| New native B1, one epoch | Recovered 47-patient holdout | 87.46% |
| Fully trainable ImageNet MobileNet, one epoch | Recovered 47-patient holdout | 61.04% |

The original holdout was recovered exactly; the local development folds match the published aggregate counts and can differ in individual membership. The original checkpoints are unavailable. In the new native experiment, A1 retained all 47 patient decisions after tumor occlusion despite assigning only 1.16% of its predicted-class Grad-CAM mass inside the tumor. Dropout did not improve validation performance in our compact CNN and the simpler baseline was retained. The external sample contains only pituitary tumors, so it evaluates sensitivity for that class.

## Installation

Run the following commands from `extensions/`.

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / WSL
# On Windows PowerShell, use .venv\Scripts\Activate.ps1 instead.
python -m pip install -r requirements.txt
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
```

For GPU training, use a PyTorch and TorchVision build compatible with the installed CUDA driver. The reported native experiments used CUDA on an NVIDIA T500. Install `jupyter` if you want to open the notebooks locally and `pyarrow` if you want to prepare the external Parquet sample.

Several experiments use the original reference code with a verified Git revision. Set up the pinned checkout once:

```bash
git clone https://github.com/OUSSAMA-444444/the-tumor-paradox.git upstream_reference
git -C upstream_reference checkout --detach d5f78fa23fb979fa6ba0c45da445d6675b79c539
```

Download the four original MRI ZIP archives from the [Cheng Figshare release](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) and put them in `data/raw/`. The script accepts the original filenames. The dataset is distributed by Figshare under CC BY 4.0. The original source images and derived cache arrays are downloaded or generated locally.

## Compact CNN and exploratory extensions

```bash
python data.py
python train.py
python explain.py
python regularization.py
python context_ablation.py
python shortcut_baseline.py
python calibration.py
python enhance_attribution.py
```

The original compact CNN is implemented in `train.py`; `data.py` checks the annotations and creates the patient-disjoint split. The scripts generate results in `runs/`. The augmentation and dropout configurations, train/validation selection criteria, and cohort differences are explained in the report.

## Native-resolution study and transfer learning

The frozen split files in `runs/peer_protocol/splits/` contain the released dataset's derived patient and slice assignments. They serve as inputs for reproducing the reported reconstructed split without rerunning the time-limited optimization. Alternatively, `peer_protocol_split.py` reconstructs a count-matched split from the prepared inventory.

```bash
python peer_protocol_data.py --split development
python peer_protocol_train.py --stage development --models B1 --seeds 42 43 --epochs 1 --device cuda --threads 2 --prefetch 0
python peer_protocol_train.py --stage final --models A1 A2 B1 B2 --seeds 42 43 --epochs 1 --device cuda --threads 2 --prefetch 0
python peer_protocol_data.py --split test
python peer_protocol_train.py --stage test --models A1 A2 B1 B2 --seeds 42 43 --epochs 1 --device cuda --threads 2 --prefetch 0
python peer_protocol_explain.py --device cuda --batch-size 4 --threads 2
python peer_protocol_calibration.py
python peer_protocol_results.py
```

Set `--device cpu` when CUDA is unavailable. Under WSL, copying the checked development and test caches to the Linux filesystem can substantially reduce data-loading time. Pass the cache folder explicitly using `--dev-cache`, `--test-cache`, or `--cache` as applicable.

The official pretrained MobileNetV3 Small weights are available from [TorchVision](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth). Store the file at `.venv/weights/mobilenet_v3_small-047dcff4.pth` for both transfer experiments. The scripts verify the weight digest. The native-study transfer run uses `peer_protocol_transfer.py` with `--stage development`, `--stage final`, then `--stage test`, each with `--folds fold_1 --epochs 1 --size 128 --view roi --micro-batch 8 --effective-batch 16`.

The external data source and fixed 20-patient selection are documented in `peer_protocol_external.py` and Appendix E. This experiment requires preparing the external archive with that script before running `--stage evaluate` or `peer_protocol_external_transfer.py`.

## Code and report files

| Component | Location |
| --- | --- |
| Data inspection and preparation | `mon_projet/`, `data.py`, `peer_protocol_data.py` |
| CNN training and transfer learning | `train.py`, `transfer_learning.py`, `peer_protocol_train.py`, `peer_protocol_transfer.py` |
| Regularization and simple predictive controls | `regularization.py`, `shortcut_baseline.py`, `peer_protocol_baseline.py` |
| Attribution and perturbation | `explain.py`, `enhance_attribution.py`, `context_ablation.py`, `peer_protocol_explain.py` |
| Calibration and external evaluation | `calibration.py`, `peer_protocol_calibration.py`, `peer_protocol_external*.py` |
| Result verification | `verify_results.py`, `verify_enhancements.py`, `peer_protocol_results.py` |
| Report PDF and editable sources | `report/` |

Model weights, patient-level prediction exports, raw data and large generated caches are kept in the local experimental workspace. The published report gives the recorded numerical results. To run the verification scripts or reproduce the figures, execute the corresponding training and evaluation stages to generate the required artifacts first. Training time and hardware can affect reproduced results, and the CUDA pooling operation is not bitwise deterministic.
