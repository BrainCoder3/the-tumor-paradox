# Beyond the Diagnosis

The research report documents the reference study and my supplementary experiments, including the reasons for each experiment, the implementation, patient-level results and the limits of the evidence.

## Read the report

- [Complete extended report (94 pages)](final_report_extended.pdf) preserves the original layout and adds Appendices D and E, with an updated abstract and conclusion.
- [Compiled LaTeX edition (103 pages)](LaTeX_Report.pdf) is the reflowed edition of the same study.
- [Appendix D](PEER_EXTENSION.md) covers the initial local experiments, including transfer learning, regularization, geometry baselines, ablation and calibration.
- [Appendix E](PEER_PROTOCOL_EXTENSION.md) covers the recovered partition, native models, attribution, calibration and external pituitary sensitivity.
- [Earlier standalone report source](REPORT.md) contains the initial investigation, with its original plots and notebook evidence.

The printed page numbers of Appendices D and E in the extended reference edition are 59 and 72 respectively. The chapter and appendix sources are also available as a [self-contained LaTeX project](latex/README.md).

## Selected figures and evidence

| Experiment | Published material | Implementation |
| --- | --- | --- |
| Patient-level split and data preparation | [Split check](figures/patient_split_check.png), [published manifests](../runs/peer_protocol/splits/) | [Compact data](../data.py), [native adapter](../peer_protocol_data.py) |
| Compact transfer learning | [Validation and test comparison](latex/assets/appendix-d-peer_transfer_results.png) | [Transfer code](../transfer_learning.py) |
| Geometry and slice-count controls | [Recovered cohort baselines](latex/assets/appendix-e-baseline_comparison.png) | [Native baseline](../peer_protocol_baseline.py) |
| New native model results | [Patient confusion matrices](latex/assets/appendix-e-final_confusion.png) | [Native training](../peer_protocol_train.py) |
| Tumor attribution | [A1 examples](latex/assets/appendix-e-examples-A1.png), [Grad-CAM summary](latex/assets/appendix-e-gradcam-summary.png) | [Attribution](../peer_protocol_explain.py) |
| Matched tumor occlusion | [Probability and retention summary](latex/assets/appendix-e-occlusion-summary.png) | [Occlusion code](../peer_protocol_explain.py) |
| Confidence calibration | [Reliability plot](latex/assets/appendix-e-reliability.png) | [Calibration](../peer_protocol_calibration.py) |
| External pituitary sensitivity | [External sample](latex/assets/appendix-e-subset_examples.png), [sensitivity](latex/assets/appendix-e-sensitivity.png) | [External experiment](../peer_protocol_external.py) |

The tables in the two appendices provide the recorded aggregate results. The training and evaluation commands in the [experiment guide](../README.md) generate local metrics, patient predictions, checkpoints, and verification outputs in `runs/`. The public repository includes the reconstructed split manifests and report evidence, rather than the full experimental workspace.

The Markdown, PNG assets and compiled PDFs cover the same recorded experiments. The images in the `latex/assets/` directory are the figures used in the full LaTeX edition.

## Editing and building

The easiest way to compile the full report is from the `latex/` directory:

```bash
xelatex main.tex
xelatex main.tex
```

See the [compilation guide](latex/README.md) for the required LaTeX packages. The full manuscript includes the original chapters, their historical figures, appendices and references.

To render the earlier standalone Markdown report, run from `extensions/` in an environment with the experiment dependencies and ReportLab packages:

```bash
python -m pip install mistune PyYAML reportlab
python report/build_report.py --output report/Beyond_the_Diagnosis.pdf
```

The report figures are included so the source can be read and rendered without restoring the experiment caches. For new experiments, `make_figures.py` and `make_enhancement_figures.py` regenerate plots from the local run outputs. Check your input and output paths before regenerating figures, especially when comparing an archived run with a new run.

The individual appendix sources [D](peer_extension.tex) and [E](peer_protocol_appendix.tex) use the archived figure assets. Compile them from `extensions/` with XeLaTeX. The historical PDF merge utilities (`merge_peer_report.py`, `merge_peer_protocol.py`, `refresh_summary_conclusion.py`) additionally require PyMuPDF and pypdf and the appropriate earlier PDF editions. For a clean checkout, the self-contained LaTeX manuscript is the simplest complete build.

## Reference and provenance

The reference code is [Oussama's The Tumor Paradox](https://github.com/OUSSAMA-444444/the-tumor-paradox/tree/d5f78fa23fb979fa6ba0c45da445d6675b79c539) at commit `d5f78fa23fb979fa6ba0c45da445d6675b79c539`. Its original results remain credited in the report. Appendices D and E describe my further experiments with separate cohorts, training schedules and limitations. MRI data and expert annotations are from the [Cheng dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427), under CC BY 4.0.
