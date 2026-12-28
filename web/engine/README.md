# Browser inference and numerical checks

The public lab runs a forward pass on a selected MRI slice. It downloads the three
models' parameters on demand and uses a local JavaScript worker for inference.
The application uses the same static assets even on a nested GitHub Pages path.
If a browser cannot start a worker, the same math runs on the main thread.
No API key, image upload, Python server or third-party runtime is required.

## Reproduce the assets

Use the [extension environment and four original archives](../../extensions/README.md)
and prepare `data/prepared` with `data.py`. From the repository root, supply an
experiment directory containing `data/raw`, `data/prepared`, `runs/final` and
`runs/progressive`. After training, regenerate the bundle:

```sh
python web/engine/export_models.py --root extensions --reference-maps cam-validation.bin
node web/engine/check.mjs cam-validation.bin
```

The optional map file is temporary. Keep it outside the public directory. The
export expects `runs/final/full.pt`, `runs/final/roi.pt`, and
`runs/progressive/roi_imagenet.pt` with the exact prepared manifest in each
experiment. Exported parameters are little-endian float32 tensors with batch
normalization folded into convolutions. The model descriptions include the
SHA-256 fingerprints of the source checkpoints and the patient partition.
The exporter checks the CNN checkpoints against
`runs/enhancements/calibration/metrics.json` (run `calibration.py` first)
and the progressive model against `runs/progressive/metrics.json`. It refuses
diverging manifests, hashes, class orders, patient confusion matrices and
macro F1 scores. A missing progressive model stops the export.
The test-set metrics are recomputed from 420 slices for 35 patients using
the arithmetic mean of slice probabilities per patient.

## Check the published application

Run `node web/engine/check.mjs` from the repository root with Node.js 22 or
newer. This offline check loads the actual bundled parameters and inputs and
compares 54 inferences with values computed independently by PyTorch. It checks
the SHA-256 digests of the exported parameters and images, failed asset
downloads, incomplete weights and retries. The browser also checks the binary
digests when the Web Crypto API is available in a secure context. The test compares
each class score to an absolute tolerance of 0.0001 and requires the predicted
class to match for all nine examples, all three models and both occlusion states.
With the optional reference maps, all 884,736 output heatmap pixels must agree
within one gray level on a 0–255 scale. The public application never reads
`reference.json`; this file is a test fixture.

## Compare one model or all three

In a browser module served under the same origin as `web/public/`:

```js
import { loadLab } from './engine/index.js';
import { comparisonLab } from './comparison.js';

const lab = await loadLab();
const study = comparisonLab(lab);
try {
  const [first] = await study.compare('case-09', ['finetuned']);
  console.log(first.original.probabilities, first.masked.probabilities);
  const rows = await study.compare('case-09');
  console.table(rows.map(({ modelId, change }) => ({ modelId, ...change })));
} finally {
  lab.dispose();
}
```

Run `node web/engine/check-comparison.mjs` in the repository root. The comparison
uses the original image and its occluded counterpart for every model. The
reference delta is masked minus visible score for the annotated class. Multiply
it by 100 for percentage points. The original-class delta uses the class that
won before masking as the fixed target, even when the classifier changes its
decision. The nine cases illustrate individual slices. Reported test scores
are computed separately by pooling all slices for each of the 35 patients.

### Chromium worker check

For a browser integration check, install `playwright-core` in a temporary
directory outside the checkout. The default executable is Microsoft Edge;
set `BROWSER_EXE` to another installed Chromium executable if needed.

```sh
npm install --prefix ../lab-qa playwright-core@1.66.1
node web/engine/check-browser.mjs ../lab-qa
```

The script starts a temporary, loopback-only HTTP server and a fresh headless
browser context. It submits all three models together for each original and
masked slice, rejects weight downloads from the main thread, checks that a
single module worker loads each model once, and verifies all 54 predictions
and heatmap means against PyTorch. The reference values stay in the test
process; the HTTP server denies access to the reference file.

## Images and scope

Jun Cheng, [Brain tumor dataset, v8](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427/8),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The nine sample slices
and masks are derived from the public research dataset. For each of the 35
patients in the compact test split, we selected the slice with the largest
annotated area at 128 × 128. Within each class, we retained representatives at
the approximate median, lower quartile and upper quartile of those areas. All
nine belong to distinct patients. Selection uses the annotation, independent of
model scores. No source patient ID or original file metadata is included.

The native previews use the 1st and 99th foreground intensity percentiles.
The input images are the prepared 128 × 128 grayscale whole slices and expert
crops. Each crop uses an expert mask, a square boundary and a 20% margin per
side. The full-slice mask preserves any positive annotation in each downsampling
cell; the ROI mask is cropped at native resolution and resized by nearest
neighbor. Occlusion replaces the annotated pixels with zero before normalization.
The original annotation still determines the crop. A change in score only
measures sensitivity to this intervention; contextual anatomy, the mask
outline and crop geometry can all carry class information.

Each classifier ends in global average pooling and a linear layer. For a class
logit its gradient in feature channel `c` is exactly the corresponding head
weight divided by the number of spatial positions. This permits direct Grad-CAM
computation in JavaScript. The positive map is bilinearly resized to 128 × 128
and scaled to its own peak, with a zero map for no positive response. The two
compact maps start at 16 × 16 and the fine-tuned map at 4 × 4. An overlay
highlights evidence for the current predicted class. Different classes and
different images can have different scales. The three displayed probabilities
are uncalibrated softmax scores for one slice. The task addresses only the
three tumor classes of this educational study.
