# Supplementary experiments

This folder contains my extension of the [original study](https://github.com/OUSSAMA-444444/the-tumor-paradox/tree/d5f78fa23fb979fa6ba0c45da445d6675b79c539). I started by training compact classifiers and studying their errors, then worked with the original four CNN configurations at native resolution to investigate what remains predictive after tumor pixels are obscured.

[Appendix D: local experiments](report/PEER_EXTENSION.md) · [Appendix E: reconstructed protocol](report/PEER_PROTOCOL_EXTENSION.md) · [Complete report](report/final_report_extended.pdf)

## Results at a glance

| Model or control | Cohort | Patient macro F1 |
| --- | --- | ---: |
| Compact ROI CNN, no dropout | 35 patients (Appendix D) | 84.82% |
| Compact ROI CNN, dropout 0.2 | Same 35 patients | 69.34% |
| Partially fine-tuned ImageNet MobileNet, ROI | Same 35 patients | 96.91% |
| Native A1, one epoch | 47 recovered patients (Appendix E) | 93.85% |
| Native A2, one epoch | Same 47 patients | 89.29% |
| Native B1, one epoch | Same 47 patients | 87.46% |
| Native B2, one epoch | Same 47 patients | 70.93% |
| Geometry and slice-count baseline | Same 47 patients | 60.14% |

I used two patient partitions to investigate different questions. The Appendix D scores belong to the initial local experiments. The Appendix E scores come from shorter training runs on the recovered original development/test membership. The original weights and individual historical development-fold assignments are unavailable. The new fold manifests match the published class and slice counts. Prior exploration in Appendix D included 43 of the 47 recovered test patients in its training or validation partition. The external preview evaluates pituitary sensitivity only. These differences matter when interpreting the scores.

## Setup

The experiments were run with Python 3.14, PyTorch 2.10 and TorchVision 0.25. Use Linux/WSL or Windows with compatible packages. For the native GPU study I used CUDA on an NVIDIA T500; the compact experiments can run on CPU.

From this `extensions/` directory:

```bash
python -m venv .venv
source .venv/bin/activate                    # Linux / WSL
# On Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
```

Install an appropriate CUDA wheel instead of the CPU wheels for GPU training. Install `jupyter` for the notebooks and `pyarrow` for external Parquet preparation. From the repository root, `python scripts/smoke_check.py` checks models, crops, evaluation and the saved split without downloading any MRI files.

Clone the pinned companion implementation for the context and native-resolution experiments:

```bash
git clone https://github.com/OUSSAMA-444444/the-tumor-paradox.git upstream_reference
git -C upstream_reference checkout --detach d5f78fa23fb979fa6ba0c45da445d6675b79c539
```

Place the four MRI archives from the [Cheng Figshare release](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) in `extensions/data/raw/` with their original names:

```text
brainTumorDataPublic_1-766.zip
brainTumorDataPublic_767-1532.zip
brainTumorDataPublic_1533-2298.zip
brainTumorDataPublic_2299-3064.zip
```

The release is distributed under CC BY 4.0. The native data adapter checks the inventory, shape, class, patient and content fingerprints against the [published local manifests](runs/peer_protocol/splits/). The images are read from their original archives. The preprocessed arrays remain local.

## Appendix D: compact models and controls

Run the following from `extensions/` in a fresh checkout with the data and dependencies above. Use the default outputs on the first run or choose fresh output paths and pass them consistently to subsequent scripts.

```bash
python data.py
python train.py --device cpu
python explain.py --run runs/final --device cpu
```

Download the official [MobileNetV3 Small ImageNet weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) into `.venv/weights/mobilenet_v3_small-047dcff4.pth`. The transfer script verifies their SHA-256 digest. Then run the transfer experiment and the subsequent controls:

```bash
python transfer_learning.py --device cpu
python regularization.py --device cpu
python context_ablation.py
python shortcut_baseline.py --reference-run runs/final
python shortcut_baseline.py --development-cv-only
python calibration.py
python enhance_attribution.py --device cpu
python verify_results.py
python verify_enhancements.py
```

The default `runs/final` and `runs/transfer` checkpoints are prerequisites for the attribution extension. The compact model comparison, regularization, geometry controls, matched occlusion and calibration are described in [Appendix D](report/PEER_EXTENSION.md). The transfer controls use frozen early modules and a four-epoch budget; an ImageNet initialization comparison under this policy is different from unrestricted training from random initialization.

## Appendix E: recovered partition and native models

The `runs/peer_protocol/splits/` directory contains the versioned patient/slice manifests and content checks for the reconstructed study. On the first run, keep these files in place and generate the remaining outputs alongside them. A new output directory must contain a copy of the published `splits/` directory before running result verification.

The following reproduces the short native-resolution schedule. Run `python data.py` first if the compact prepared dataset from Appendix D has not yet been generated, because the geometry baseline reads it. Change `--device cuda` to `--device cpu` if necessary, and expect longer training on CPU. Keep test data preparation and evaluation after development and final training.

```bash
python peer_protocol_data.py --split development
python peer_protocol_train.py --stage development --models B1 --seeds 42 43 --epochs 1 --device cuda --threads 2 --prefetch 0
python peer_protocol_train.py --stage final --models A1 A2 B1 B2 --seeds 42 43 --epochs 1 --device cuda --threads 2 --prefetch 0
python peer_protocol_data.py --split test
python peer_protocol_train.py --stage test --models A1 A2 B1 B2 --seeds 42 43 --epochs 1 --device cuda --threads 2 --prefetch 0
python peer_protocol_baseline.py
python peer_protocol_explain.py --device cuda --batch-size 4 --threads 2
python peer_protocol_calibration.py
```

Copying a verified cache to the Linux filesystem under WSL reduced data-loading overhead in the recorded experiment. To repeat that arrangement, use `--dev-cache`, `--test-cache` or `--cache` as applicable. Keep the source and copied cache fingerprints consistent.

The fully trainable transfer comparison uses the same official MobileNetV3 Small checkpoint as Appendix D. Run all three stages with the recorded one-epoch budget:

```bash
python peer_protocol_transfer.py --stage development --folds fold_1 --epochs 1 --size 128 --view roi --micro-batch 8 --effective-batch 16 --device cuda
python peer_protocol_transfer.py --stage final --folds fold_1 --epochs 1 --size 128 --view roi --micro-batch 8 --effective-batch 16 --device cuda
python peer_protocol_transfer.py --stage test --folds fold_1 --epochs 1 --size 128 --view roi --micro-batch 8 --effective-batch 16 --device cuda
python peer_protocol_results.py
```

### External pituitary preview

The external experiment uses a fixed public 2D MRI preview rather than the complete UK volume archive. The [data source and fixed revision](peer_protocol_external.py) are recorded with the expected size and SHA-256. Download the pinned Parquet file from the [MedOtter dataset preview](https://huggingface.co/datasets/MedOtter/Pituitary_tumor/resolve/a1c133e54ebed240b0b0ea45f6d165689294bb5b/preview/train-00000-of-00001.parquet) as `runs/peer_protocol/external/source_preview.parquet`, then run:

```bash
python -m pip install pyarrow
python peer_protocol_external.py --stage prepare
python peer_protocol_external.py --stage evaluate --device cuda
python peer_protocol_external_transfer.py --threads 2
```

These 20 external patients all have pituitary tumors. The reported correct fraction estimates sensitivity for that class, and its uncertainty is given by a Wilson interval. See [Appendix E](report/PEER_PROTOCOL_EXTENSION.md) for the cohort selection, protocol and limitations.

## Code and evidence

| Area | Entry points |
| --- | --- |
| Exploration | [Exploratory notebook](mon_projet/01_explorer.ipynb), [extended notebook](mon_projet/02_extended_experiments.ipynb) |
| Data preparation | [Compact data](data.py), [native data](peer_protocol_data.py), [split reconstruction](peer_protocol_split.py) |
| Training | [Compact CNN](train.py), [transfer](transfer_learning.py), [native CNNs](peer_protocol_train.py), [native transfer](peer_protocol_transfer.py) |
| Model inspection | [Context ablation](context_ablation.py), [geometry baseline](shortcut_baseline.py), [native geometry baseline](peer_protocol_baseline.py) |
| Explanation and confidence | [Attribution](enhance_attribution.py), [native attribution](peer_protocol_explain.py), [native calibration](peer_protocol_calibration.py) |
| Published results | [Appendix D](report/PEER_EXTENSION.md), [Appendix E](report/PEER_PROTOCOL_EXTENSION.md), [full report](report/final_report_extended.pdf) |

The versioned report contains the recorded numerical results and plots. Model checkpoints, prediction exports, caches and runtime logs are generated in the local `runs/` and `data/` directories. Commands above can reproduce the procedure after installing its prerequisites. They do not guarantee identical training outputs, especially across hardware and CUDA builds.
