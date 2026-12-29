# Interactive MRI lab

[Open the public lab](https://tumor-paradox-lab.vercel.app/) · [Read the report](../extensions/report/Tumor_Paradox.pdf)

The lab runs the three fitted classifiers described in Appendix F. Choose one of nine annotated examples from the Cheng release to see the predictions, all class scores and the paired masking scores. **Analysis tools** is visible next to the image. To repeat Table F.2, [open Case 06](https://tumor-paradox-lab.vercel.app/?experiment=case-06). The crop CNN's glioma score rises from 40.53% to 92.84%. Select **Masked** to see how the predicted class changes on the masked input. The scores compare the same class in both conditions. The Results tab displays Table F.1's patient-level metrics for 35 patients and 420 slices.

## Images you import

Use opaque, grayscale PNG or JPEG exports without identifying text. Each side must be 128–4096 pixels and the file must be at most 12 MiB. Rectangular exports are padded for the whole-slice input. Import displays a preview and starts the crop estimator and all three classifiers. **Reanalyze MRI** repeats inference with the current crop. The baseline sees the whole slice. A small CNN estimates a region for both crop models. If the estimator fails to produce a region, they use a central crop and the interface labels that fallback. The outline and masking tool use the estimated ellipse. You can adjust it by drawing or entering coordinates. The lab's test summary and Table F.1 use expert crops. Imported images have no reference label in the lab and are excluded from study metrics.

If you do not have a file, download the original JPEG from the [AFIP glioblastoma MRI page on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:AFIP-00405558-Glioblastoma-Radiology.jpg). This slice comes from outside the Cheng dataset. The built-in gallery instead groups the nine annotated Cheng study examples by reference class.

Rejected files show the reason next to the import control you used. The file checks cover format, grayscale, transparency, size, dimensions and usable contrast. The lab cannot verify that a compatible file contains a brain MRI.

File decoding, pixel preparation and inference run locally. The application makes ordinary read-only requests for its static files. It has no upload endpoint, analytics, or saved patient images. Removal of a slice releases its local object URL. The lab is a research illustration for three tumor classes and has no healthy class or clinical validation.

## Local build

Use Node.js 22 or newer. The application has no package install or build-time web requests. The build exposes the checked inference files and the report under `web/dist/`. It omits the numerical reference fixture used in tests.

```bash
node web/build.mjs
python -m http.server 8000 --bind 127.0.0.1 --directory web/dist
```

Open http://127.0.0.1:8000. The deployment uses stronger headers defined in `vercel.json`. The Playwright local test serves these same headers.

## Frontend modules

- `public/app.js` manages navigation, import state and prediction runs.
- `public/lab-copy.js` contains the English and French text. `public/lab-view.js` renders the lab layout, and `public/predictions-view.js` renders the score cards and their explanations.
- `public/viewer.js` draws the MRI, its contour and Grad-CAM, and converts pointer positions to coordinates on the source image.
- `public/import.js` validates and prepares imported images. `public/engine/` loads and runs the exported models. `public/study.js` renders the study results and method.

## Test an installation

```bash
node web/engine/check.mjs
node web/engine/check-comparison.mjs
npm install --prefix ../lab-qa playwright-core
node web/engine/check-site.mjs ../lab-qa
node web/engine/check-site.mjs ../lab-qa https://tumor-paradox-lab.vercel.app/
node web/engine/check-import.mjs ../lab-qa
```

The browser checks use Edge by default. Set `BROWSER_EXE` if you use another installed Chromium. The import test also needs the [Python experiment dependencies](../extensions/report/README.md#setup) and optionally takes a Python interpreter path as its second argument after the Playwright directory. It creates its own fixtures and checks the image preparation without using medical records. The [numerical verification guide](../VALIDATION.md) explains artifact integrity and the model replay.

The crop estimator was trained on the existing 163 training patients' downsampled masks. Its checkpoint and response threshold were chosen by validation Dice on 35 separate patients. The browser picks the connected response with the greatest total score above that threshold. On 420 internal test slices from 35 patients, 330 proposed boxes contained the center of the expert box, median box intersection over union was 0.416, and 19 slices used the central fallback. These are localization measurements on Cheng. The external AFIP example is a functional import check. To refit or audit the export using the prepared arrays from the compact protocol, run these commands from the repository root:

```bash
python web/engine/train_localizer.py --data /path/to/prepared --epochs 24
node web/engine/check-localizer.mjs /path/to/prepared
```

## Deployment

The Vercel project is `tumor-paradox-lab` on Soulama’s account. It builds from the GitHub publication branch `feat/interactive-mri-platform` in `BrainCoder3/the-tumor-paradox`. The development branch of the same name in the [shared repository](https://github.com/OUSSAMA-444444/the-tumor-paradox/tree/feat/interactive-mri-platform) is the source of the published code. The Git repository owns the build command and output settings in `vercel.json`. To release a change, verify the shared branch, update the publication branch and check the Vercel deployment's Git commit before testing the public URL.

MRI images and annotations are derived from [Jun Cheng, Brain tumor dataset v8](https://doi.org/10.6084/m9.figshare.1512427.v8), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Distributed examples are intensity-normalized, resized or cropped where indicated. The included fonts have their licenses in `public/fonts/`.
