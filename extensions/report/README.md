# The Tumor Paradox — report and reproduction

The [77-page submission](Tumor_Paradox.pdf) includes the three-model patient comparison, progressive fine-tuning and a walkthrough for the [interactive MRI lab](https://tumor-paradox-lab.vercel.app/) in Appendix F. Appendix D contains the supplementary experiments and Appendix E gives the glossary and reproduction guide. The [73-page source edition](Tumor_Paradox_Final_73p.pdf), the [94-page extended report](final_report_extended.pdf) and the [103-page LaTeX edition](LaTeX_Report.pdf) preserve earlier versions. See the [aggregate audit](results_73.json) for Appendix D and the [training record](../progressive_results.json) for Appendix F.

## Experimental scope

| Study | Development | Test | Training |
| --- | ---: | ---: | --- |
| Historical reference (Chapters 1–15) | 186 | 47 | Original five-fold campaign; 15 final epochs |
| Local compact experiments (D.1–D.6) | 163 train + 35 validation | 35 | 4–16 epochs according to experiment |
| Native supplementary study (D.1, D.3, D.6, D.7) | 186 | 47 | One epoch; B1 repeated on five folds, seeds 42 and 43 |

The 47 historical test patients were recovered exactly from the published partition constraints. The reconstructed development folds match published class/slice counts, but individual assignments differ from the unavailable historical manifests. The historical fifteen-epoch checkpoints were also unavailable locally. The supplementary results are from newly trained models, with their own checkpoint identities. All three-class CNN metrics in the report use patient-level averaging of slice probabilities unless marked as slice-level results.

Of the recovered 47 patients, 33 were in the compact training set, 10 in its validation set and four in its test set. The native fits exclude these 47 patients from development, but the earlier exposure limits study-level independence.

## Selected figures and evidence

| Experiment | Published material |
| --- | --- |
| Split and preparation | [Split check](figures/patient_split_check.png), [manifests](../runs/peer_protocol/splits/) |
| Compact transfer learning | [Validation and test comparison](latex/assets/appendix-d-peer_transfer_results.png) |
| Geometry and slice-count controls | [Native baselines](latex/assets/appendix-e-baseline_comparison.png) |
| Native classification | [Patient confusion matrices](latex/assets/appendix-e-final_confusion.png) |
| Tumor attribution | [A1 examples](latex/assets/appendix-e-examples-A1.png), [Grad-CAM summary](latex/assets/appendix-e-gradcam-summary.png) |
| Matched tumor occlusion | [Probability and retention summary](latex/assets/appendix-e-occlusion-summary.png) |
| Confidence calibration | [Reliability plot](latex/assets/appendix-e-reliability.png) |
| External pituitary sensitivity | [External sample](latex/assets/appendix-e-subset_examples.png), [sensitivity](latex/assets/appendix-e-sensitivity.png) |

## Setup

Run the following from the project root (`extensions/` in the public GitHub checkout). Use a fresh working copy to reproduce the experiment folders without replacing archived results.

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
```

Use the compatible CUDA build of PyTorch and TorchVision for native GPU training. The recorded compact CNN used PyTorch 2.10.0+cpu. The native run records PyTorch 2.14.1+cu126, CUDA 12.6, Kali Linux under WSL and an NVIDIA T500. Install `jupyter` to run notebooks and `pyarrow` to prepare the independent external Parquet sample. The four original Figshare archives belong in `data/raw/`; see the [dataset download table](../README.md). The pinned upstream source is required for the reference CNNs and its preprocessing. An LF checkout also preserves the original configuration file identities.

```bash
git -c core.autocrlf=false clone https://github.com/OUSSAMA-444444/the-tumor-paradox.git upstream_reference
git -C upstream_reference checkout --detach d5f78fa23fb979fa6ba0c45da445d6675b79c539
```

For both transfer experiments, place the [official MobileNetV3 Small checkpoint](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) at `.venv/weights/mobilenet_v3_small-047dcff4.pth`. The loader verifies its SHA-256.

## Appendix D.1–D.6: compact study and controls

These commands use the paths expected by the notebooks and verification scripts. Their output folders must be new for a fresh reproduction.

```bash
python data.py
python train.py --epochs 16 --batch-size 32 --seed 42 --device cpu
python explain.py --run runs/final --device cpu --seed 42
python transfer_learning.py --epochs 4 --batch-size 32 --seed 42 --threads 4 --device cpu
python progressive_tuning.py --threads 3
python verify_progressive.py --compare runs/transfer
python regularization.py --epochs 8 --batch-size 32 --seed 42 --threads 4 --device cpu
python shortcut_baseline.py --reference-run runs/final
python shortcut_baseline.py --development-cv-only
python context_ablation.py --epochs 5 --size 64 --batch-size 32 --threads 2 --seed 42
python enhance_attribution.py --device cpu
python calibration.py
python report/make_enhancement_figures.py
```

The four transfer arms in Table D.1 use the same partly frozen MobileNet architecture. The D.2 factorial comparison uses a separate eight-epoch budget; its checkpoints are selected by validation Macro F1. D.3 fits logistic-regression controls on annotation geometry and slice count. D.4 uses the pinned reference A1/A2 architecture on 64-pixel visible and hidden inputs. D.5 uses frozen compact and MobileNet checkpoints, and D.6 fits temperature on development probabilities. The compact test had already been evaluated, so these are secondary exploratory comparisons.

## Appendix D.7: native short-budget study

Run `python restore_splits.py` after preparing the compact inventory. This restores the recorded native partition and the five reconstructed folds from [the frozen assignment plan](../protocol_folds.txt) without publishing a patient list. It verifies the inventory, published aggregate counts and all three CSV digests before writing. `peer_protocol_split.py` is the separate count-matched reconstruction experiment. A solver rerun may choose a different admissible allocation.

Run `python data.py` first if `data/prepared/` is missing. The annotation baseline needs the prepared masks. Keep the original ZIPs in `data/raw/` for the native cache. Fit B1 on five folds with seeds 42 and 43, then fit the four final native CNNs with seed 42. The fully trainable MobileNet comparison uses fold 1 for development and all 186 development patients for its final fits. Freeze all final classifiers before preparing the test cache.

```bash
python restore_splits.py
python peer_protocol_data.py --split development
python peer_protocol_train.py --stage development --models B1 --seeds 42 43 --epochs 1 --device cuda --threads 2 --prefetch 0
python peer_protocol_train.py --stage final --models A1 A2 B1 B2 --seeds 42 --epochs 1 --device cuda --threads 2 --prefetch 0
python peer_protocol_transfer.py --stage development --folds fold_1 --seed 42 --epochs 1 --view roi --size 128 --micro-batch 8 --effective-batch 16 --device cuda --threads 2
python peer_protocol_transfer.py --stage final --folds fold_1 --seed 42 --epochs 1 --view roi --size 128 --micro-batch 8 --effective-batch 16 --device cuda --threads 2
python peer_protocol_data.py --split test
python peer_protocol_train.py --stage test --models A1 A2 B1 B2 --seeds 42 --epochs 1 --device cuda --threads 2 --prefetch 0
python peer_protocol_transfer.py --stage test --folds fold_1 --seed 42 --epochs 1 --view roi --size 128 --micro-batch 8 --effective-batch 16 --device cpu --threads 2
python peer_protocol_baseline.py
python peer_protocol_calibration.py --seed 42
python peer_protocol_explain.py --device cuda --batch-size 4 --threads 2
```

Calibration uses B1's five-fold out-of-fold probabilities for seed 42. Attribution uses the four frozen native CNNs. Use `--device cpu` when CUDA is unavailable. Use the same explicit cache folder (`--dev-cache`, `--test-cache`, or `--cache` as applicable) if copying the verified cache to a Linux filesystem under WSL. Hardware and software variation can change freshly trained weights and scores.

The external evaluation uses a fixed 20-patient, pituitary-only sample. The preparation script checks the pinned Parquet preview's size (31,145,695 bytes) and SHA-256 before selecting 20 of its 136 cases. Use the same subset for all four native CNNs and both MobileNet initializations.

```bash
python -m pip install pyarrow
python -c "from pathlib import Path; from urllib.request import urlretrieve; from peer_protocol_external import SOURCE_URL; p=Path('runs/peer_protocol/external/source_preview.parquet'); p.parent.mkdir(parents=True,exist_ok=True); urlretrieve(SOURCE_URL,p)"
python peer_protocol_external.py --stage prepare
python peer_protocol_external.py --stage evaluate --device cuda --threads 2
python peer_protocol_external_transfer.py --threads 2
python peer_protocol_results.py
```

Compare `runs/peer_protocol/external/evaluation/sensitivity.json` with `runs/peer_protocol/external/transfer_metrics.json`. All external cases have the same diagnosis, so the reported measure is pituitary sensitivity with Wilson intervals. The MobileNet control runs on CPU.

## Verify saved results

The original local experiment archive contains the saved checkpoints, patient/slice prediction records and generated caches. Run these commands against that archive to independently recompute classification and explanation metrics and check artifact identity.

```bash
python verify_results.py
python verify_enhancements.py
python verify_controls.py
python verify_progressive.py --compare runs/transfer
python peer_protocol_results.py
python verify_native_checkpoints.py
python verify_report_73.py
```

`verify_report_73.py` checks the saved records against Appendix D. Use `--output runs/checked_73.json` to export a separate copy. The public repository includes the aggregated evidence, the compact fold plan and three fitted web classifiers. The [progressive MobileNet run](../PROGRESSIVE.md) is an additional experiment, distinct from the historical four-epoch D.1 protocol. The original archive includes saved timing diagnostics and an interrupted pilot, so a new training run will have different artifact fingerprints and runtimes. See the [verification guide](../../VALIDATION.md) for checks that work without these files.

The notebooks [01_explorer.ipynb](../mon_projet/01_explorer.ipynb) and [02_extended_experiments.ipynb](../mon_projet/02_extended_experiments.ipynb) present the data workflow and numerical results. Use the scripts above to generate their inputs on a fresh checkout.

## Report sources

The submission's abstract, conclusion and appendices E and F are in `submission/`. Appendix D stays in `final_75p/`. The assembly script combines the compiled files with the verified body of the 73-page PDF and checks its page count, page labels, clickable contents and original chapters.

Install XeLaTeX with Latin Modern and the packages listed in the TeX preambles, then install PyMuPDF. From `extensions/`, run the following commands to rebuild the submission into a separate PDF.

```bash
python -m pip install pymupdf
cd report/submission
xelatex -interaction=nonstopmode -halt-on-error abs.tex
xelatex -interaction=nonstopmode -halt-on-error concl.tex
xelatex -interaction=nonstopmode -halt-on-error app.tex
xelatex -interaction=nonstopmode -halt-on-error app.tex
cd ../..
python report/assemble_submission.py --base report/Tumor_Paradox_Final_73p.pdf --original report/final_report_extended.pdf --build report/submission --output report/Tumor_Paradox_rebuilt.pdf
```

The published figures are included. To regenerate the two Appendix F figures, install `numpy`, `pillow` and `reportlab`, then run `python report/submission/figures.py` with Node.js 22 or later available on your PATH. The website URL and source repository links are configured in `submission/links.tex`.

To rebuild the older 73-page edition, run the same XeLaTeX commands from `report/final_75p/` and use the following assembly step from `extensions/`.

```bash
python report/merge_report_73.py --base report/Tumor_Paradox_Final_73p.pdf --original report/final_report_extended.pdf --build report/final_75p --output report/Tumor_Paradox_rebuilt.pdf
```

Run the merge command from the project root. The assembler verifies unchanged historical pages, restores internal navigation, and regenerates the supplementary contents and figure/table entries.

The earlier full LaTeX manuscript can still be compiled by running `xelatex main.tex` twice from `report/latex/`. Its [compilation guide](latex/README.md) lists the required packages, and its figure assets are included. The [earlier standalone report source](REPORT.md) and the detailed original extension records are preserved with their figures.
