# Beyond the Diagnosis

The [extended reference report](final_report_extended.pdf) keeps the original companion report's 65-page structure, with the abstract and general conclusion updated to synthesize the subsequent experiments. It appends the supplementary experiments, figures, evidence and limitations in Appendix D and the reference-protocol extensions in Appendix E. The original contents and lists of figures and tables have clickable additions. The printed page numbering of the appendices begins at 59 and 72. Their editable sources are [Appendix D](PEER_EXTENSION.md), [Appendix E](PEER_PROTOCOL_EXTENSION.md), the corresponding [D](peer_extension.tex) and [E](peer_protocol_appendix.tex) LaTeX files, and the [revised abstract and conclusion](summary_conclusion.tex).

The earlier [standalone report](Beyond_the_Diagnosis.pdf) and its [editable source](REPORT.md) remain available. The previous standalone edition is preserved in [previous_edition](previous_edition/).

The [complete LaTeX manuscript](latex/main.tex), [chapter sources and assets](latex/) and [compilation guide](latex/README.md) form a self-contained XeLaTeX project. The original chapter prose was recovered from the author's PDF, with key tables and equations transcribed and the remaining historical visual regions preserved as vector PDF assets. Appendices D and E and the revised abstract and conclusion use their editable sources directly. The [compiled LaTeX edition](LaTeX_Report.pdf) contains 103 pages because the source manuscript is reflowed. The verified 94-page PDF retains the original layout.

To rebuild the merged version from the project root, compile `report/peer_extension.tex` twice with XeLaTeX into `.venv/report-build/`, then run `python report/merge_peer_report.py --original <path-to-original-final_report.pdf>`. This command verifies the original page content, index additions and retained outline before producing the merged report.

| Work | Entry point | Saved evidence |
| --- | --- | --- |
| Explore the archives, visualize the annotations and debug a CNN | [Exploratory notebook](../mon_projet/01_explorer.ipynb) | [Executed notebook captures](../mon_projet/captures/english) |
| Prepare paired full slices and crops and split by patient | [data.py](../data.py) | [Dataset summary](../data/prepared/dataset_summary.json) |
| Train two matched custom CNNs | [train.py](../train.py) | [Primary metrics](../runs/final/metrics.json) |
| Measure Grad-CAM overlap and matched occlusion on test | [explain.py](../explain.py) | [Explanation summary](../runs/final/explanations/summary.json) |
| Compare random and ImageNet initialization of the same MobileNet | [transfer_learning.py](../transfer_learning.py) | [Transfer metrics](../runs/transfer/metrics.json) |
| Verify the stored patient scores and explanation results | [verify_results.py](../verify_results.py) | Printed audit from the saved checkpoints |
| Recreate the English plots | [make_figures.py](make_figures.py) | [Figure files](figures) |
| Inspect the new experiments interactively | [Extended notebook](../mon_projet/02_extended_experiments.ipynb) | Saved outputs from each enhancement |
| Test dropout and intensity augmentation | [regularization.py](../regularization.py) | [Regularization grid](../runs/enhancements/regularization/metrics.json) |
| Train the reference CNN on visible and tumor-hidden views | [context_ablation.py](../context_ablation.py) | [Paired context results](../runs/enhancements/context_ablation/summary.json) |
| Test geometry-only classification and repeated development CV | [shortcut_baseline.py](../shortcut_baseline.py) | [Metrics](../runs/enhancements/shortcut_baseline/metrics.json), [development CV](../runs/enhancements/shortcut_baseline/development_cv.json) |
| Compare frozen predictions after masking and CAM class targets | [enhance_attribution.py](../enhance_attribution.py) | [Attribution extension](../runs/enhancements/attribution/summary.json) |
| Recalibrate patient probabilities on validation | [calibration.py](../calibration.py) | [Calibration metrics](../runs/enhancements/calibration/metrics.json) |

## Reference repository

The companion project [The Tumor Paradox](https://github.com/OUSSAMA-444444/the-tumor-paradox) was cloned into `upstream_reference/` at commit `d5f78fa23fb979fa6ba0c45da445d6675b79c539`. No software license is included in the upstream checkout. Its source remains attributed and separate; the local context adapter imports the original model factory in place. Its original split manifests, integrity baseline, and MRI data are omitted from the public repository. The reference report's historical scores and the local experiments are reported with their own protocols and patient counts.

## Reproduce the models

Run these commands from the project root using an activated Python environment. The reported runs used Python 3.14, PyTorch 2.10.0 and TorchVision 0.25.0 with CPU wheels. The [project README](../README.md) lists the four original Figshare ZIPs and their official checksums. Place the ZIPs in `data/raw/` before preparing a new copy of the data.

```text
python -m pip install -r requirements.txt
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python data.py --output data/reproduction
python train.py --prepared data/reproduction --epochs 16 --device cpu --run runs/reproduction
python explain.py --prepared data/reproduction --device cpu --run runs/reproduction
```

The fine-tuning experiment requires the [official MobileNetV3 Small weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth). Save the file to a weights directory and provide its path with `--weights`. The script checks its SHA-256 digest.

```text
python transfer_learning.py --prepared data/reproduction --weights .venv/weights/mobilenet_v3_small-047dcff4.pth --run runs/transfer_reproduction
```

The saved run directories contain the checkpoints and prediction tables for both studies. The following commands verify the primary results and regenerate the figures used in the report.

```text
python verify_results.py
python report/make_figures.py
```

## Reproduce the extensions

From the project root, use new run directories whenever a script saves checkpoints or a new experiment. These CPU experiments can take several minutes each. The notebook reads the existing saved outputs without retraining.

```text
python shortcut_baseline.py --reference-run runs/final --run runs/reproduction_shortcut
python shortcut_baseline.py --development-cv-only --run runs/reproduction_shortcut
python regularization.py --run runs/reproduction_regularization --epochs 8
python context_ablation.py --run runs/reproduction_context --epochs 5 --threads 2
python enhance_attribution.py --output runs/reproduction_attribution --device cpu
python calibration.py --run runs/reproduction_calibration
python report/make_enhancement_figures.py
python verify_enhancements.py
```

Run `git clone https://github.com/OUSSAMA-444444/the-tumor-paradox.git upstream_reference` and check out the pinned commit if the reference folder must be recreated. The context adapter checks the commit before importing the original model definitions. The enhancement figures read the archived directories by default.

## Reference-protocol experiment (Appendix E)

The saved [local slice manifest](../runs/peer_protocol/splits/local_manifest.csv) reconstructs the reference's 186 development and 47 test patients exactly. Its five local validation folds reproduce the published class and slice counts, but their individual assignments may differ from the unavailable original fold manifest. The source files match the published content fingerprint in [the integrity check](../runs/peer_protocol/splits/dataset_content_check.json). The [reference-protocol training summary](../runs/peer_protocol/summary.json), [transfer summary](../runs/peer_protocol/transfer/summary.json), [baseline metrics](../runs/peer_protocol/baseline/metrics.json), and [external sensitivity metrics](../runs/peer_protocol/external/transfer_metrics.json) contain the saved predictions and evaluation summaries.

The native models were trained using Kali Linux in WSL with Python from `~/asr-env`, CUDA 12.6 and an NVIDIA T500. To reproduce the short development study in that environment, use the original archives and the saved manifest. The commands below assume that `python` refers to the activated environment, and that no files already exist in the chosen reproduction run directories.

```text
python peer_protocol_data.py --split development
python peer_protocol_train.py --stage development --models B1 --seeds 42 43 --epochs 1 --device cuda --threads 2 --prefetch 0 --run runs/peer_protocol_reproduction
python peer_protocol_train.py --stage final --models A1 A2 B1 B2 --seeds 42 43 --epochs 1 --device cuda --threads 2 --prefetch 0 --run runs/peer_protocol_reproduction
python peer_protocol_data.py --split test
python peer_protocol_train.py --stage test --models A1 A2 B1 B2 --seeds 42 43 --epochs 1 --device cuda --threads 2 --prefetch 0 --run runs/peer_protocol_reproduction
```

The recorded cache was copied to a Linux filesystem, with source and destination SHA-256 checks, to reduce WSL I/O time. Use `--dev-cache` and `--test-cache` to specify that copy if you make one. The `peer_protocol_transfer.py` development, final and test stages use `--folds fold_1 --epochs 1 --size 128 --view roi --micro-batch 8 --effective-batch 16`. Their architecture and short budget are documented separately in Appendix E. The [attribution results](../runs/peer_protocol/explanations/summary.json), [attribution audit](../runs/peer_protocol/explanations/result_audit.json), [calibration metrics](../runs/peer_protocol/calibration/metrics.json) and [external CNN evaluation](../runs/peer_protocol/external/evaluation/sensitivity.json) are also saved. The last four sections of the [extended notebook](../mon_projet/02_extended_experiments.ipynb) display the executed native-study checks and plots.

To generate Appendix E, run `python report/build_peer_protocol_appendix.py` from the project root and compile `report/peer_protocol_appendix.tex` twice with XeLaTeX into `.venv/report-build`. The merger accepts the archived 78-page D edition as `--base`, the compiled E PDF as `--appendix` and a new output path. It verifies original page renders, links, named destinations, page numbering and bookmarks before writing the merged report.

After merging Appendix E, compile `report/summary_conclusion.tex` with pdfLaTeX into `.venv/report-build/`. Run `python report/refresh_summary_conclusion.py --source <merged-report.pdf> --replacement .venv/report-build/summary_conclusion.pdf --output <revised-report.pdf>`. This updates the two body texts on their original pages and verifies that other pages, bookmarks, page labels and links are preserved.

## Build the report PDF

The Markdown is rendered with ReportLab. From the project root, install the rendering packages and run the builder.

```text
python -m pip install mistune PyYAML reportlab
python report/build_report.py --output report/Beyond_the_Diagnosis.pdf
```
