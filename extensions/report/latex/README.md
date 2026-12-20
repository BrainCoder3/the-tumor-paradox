# The Tumor Paradox — complete LaTeX manuscript

Open `main.tex` as the main document. This project is self-contained and includes the 15 original chapters, bibliography, Appendices A–E, the updated abstract and conclusion, and the figures used in the full study.

The original companion report was available as a typeset PDF. Its chapter text and captions have been recovered into separate editable `.tex` files. The principal classification tables, convolution, pooling, Grad-CAM, patient-aggregation and attribution equations are transcribed directly in LaTeX. Other historical tables, diagrams and complex mathematical regions are kept as vector PDF assets copied from the original pages, so the recorded results and visual evidence are preserved. The two supplementary appendices use their editable LaTeX sources and original experiment figures. The original cover is preserved as a PDF asset.

The `reference_assets.json` file records the original page and clip coordinates of historical visual material. The report published in `../final_report_extended.pdf` is the verified 94-page reference edition; the LaTeX manuscript recomposes the chapter text and generates a unified table of contents, list of figures and list of tables, so its pagination may differ.

## Compile locally

From this directory, run XeLaTeX twice:

```bash
xelatex main.tex
xelatex main.tex
```

Use a conventional TeX Live or MiKTeX installation with Latin Modern, fontspec, graphicx, booktabs, longtable, caption, titlesec, fancyhdr and hyperref. The resulting file is `main.pdf`.

## Edit on Overleaf

Upload the entire source directory (or its ZIP archive) as a new project, select **XeLaTeX** as the compiler, and set `main.tex` as the main document. The `chapters/` directory contains the manuscript text, including the revised abstract and conclusion, and `assets/` contains all the images needed to compile.

The original study and its authors' contributions remain attributed in the report and repository history. The reconstruction documents the original results alongside the additional experiments, with their separate protocols and limitations.
