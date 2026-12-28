// Execute the same entry point used by the public app against PyTorch vectors.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { loadLab } from '../public/engine/index.js';

const assets = new URL('../public/engine/', import.meta.url);
globalThis.fetch = async url => {
  assert.ok(url.href.startsWith(assets.href), 'Inference must use same-origin local assets');
  return new Response(await readFile(url));
};

const bundledFetch = globalThis.fetch;
const info = JSON.parse(await readFile(new URL('models.json', assets), 'utf8'));
assert.equal(info.training, 'progressive');
for (const { id, weightsSha256, checkpointSha256 } of info.models) {
  const binary = await readFile(new URL(`${id}.bin`, assets));
  assert.equal(createHash('sha256').update(binary).digest('hex'), weightsSha256);
  assert.match(checkpointSha256, /^[a-f0-9]{64}$/);
}
const samples = await readFile(new URL('cases.bin', assets));
assert.equal(createHash('sha256').update(samples).digest('hex'), info.casesSha256);

// Missing assets, corruption and truncation must fail explicitly. A later
// request with intact weights should recover, including after a failed load.
globalThis.fetch = async () => new Response('', { status: 404 });
await assert.rejects(loadLab(), /404/);
globalThis.fetch = async url => url.pathname.endsWith('cases.bin')
  ? new Response(samples.subarray(1)) : bundledFetch(url);
await assert.rejects(loadLab(), /changed|Invalid example/);
globalThis.fetch = bundledFetch;
const lab = await loadLab();
globalThis.fetch = async () => new Response(new Uint8Array(4));
await assert.rejects(lab.predict('case-01', 'baseline'), /Incomplete/);
if (globalThis.crypto?.subtle) {
  const modified = await readFile(new URL('baseline.bin', assets));
  modified[0] ^= 1;
  globalThis.fetch = async () => new Response(modified);
  await assert.rejects(lab.predict('case-01', 'baseline'), /changed/);
}
globalThis.fetch = bundledFetch;
const references = JSON.parse(await readFile(new URL('reference.json', assets), 'utf8'));
const maps = process.argv[2] ? await readFile(process.argv[2]) : null;
const pixels = 128 * 128;
assert.equal(lab.cases.length, 9);
assert.equal(lab.models.length, 3);
assert.deepEqual(lab.classes, ['Méningiome', 'Gliome', 'Tumeur hypophysaire']);
if (maps) assert.equal(maps.length, references.length * pixels);
const visited = new Set();
let maxProbabilityError = 0;
let maxMapError = 0;
let maxMapMeanError = 0;
const started = performance.now();

for (const [i, expected] of references.entries()) {
  const { caseId, modelId, masked } = expected;
  const key = [caseId, modelId, masked].join('/');
  assert.ok(!visited.has(key), key);
  visited.add(key);
  const example = lab.cases.find(item => item.id === caseId);
  const model = lab.models.find(item => item.id === modelId);
  const mask = model.view === 'full' ? example.fullMask : example.roiMask;
  assert.ok(mask.includes(1) && mask.includes(0));
  assert.equal(expected.grid, model.grid);
  const actual = await lab.predict(caseId, modelId, masked);
  assert.equal(actual.predicted, expected.predicted, key);
  assert.equal(actual.heatmap.length, pixels);
  assert.equal(actual.pixels.length, pixels);
  for (let k = 0; k < 3; k++) {
    const delta = Math.abs(actual.probabilities[k] - expected.probabilities[k]);
    maxProbabilityError = Math.max(maxProbabilityError, delta);
    assert.ok(delta < 1e-4, `${key}: probability error ${delta}`);
  }
  let sum = 0;
  for (let p = 0; p < pixels; p++) {
    assert.equal(actual.pixels[p], masked && mask[p] ? 0 : example[model.view][p]);
    sum += actual.heatmap[p];
    if (maps) maxMapError = Math.max(maxMapError, Math.abs(maps[i * pixels + p] - actual.heatmap[p]));
  }
  maxMapMeanError = Math.max(maxMapMeanError, Math.abs(sum / pixels - expected.heatmapMean));
}

assert.equal(visited.size, lab.cases.length * lab.models.length * 2);
assert.ok(maxMapMeanError < 0.1, `CAM mean error ${maxMapMeanError}`);
assert.ok(maxMapError <= 1, `CAM pixel error ${maxMapError}`);
await assert.rejects(lab.predict('unknown', 'crop'), RangeError);
await assert.rejects(lab.predict('case-01', 'unknown'), RangeError);
lab.dispose();
console.log({
  predictions: visited.size, maxProbabilityError, maxMapMeanError,
  maxMapError: maps ? maxMapError : 'skipped (provide a map file for pixel validation)',
  milliseconds: Math.round(performance.now() - started),
});
