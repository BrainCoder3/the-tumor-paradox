// Browser-level test; no deployed host, patient uploads or existing profile.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';

const require = createRequire(resolve(process.argv[2] || '.', 'package.json'));
const { chromium } = require('playwright-core');
const assets = new URL('../public/engine/', import.meta.url);
const prefix = '/the-tumor-paradox/engine/';
const references = JSON.parse(await readFile(new URL('reference.json', assets), 'utf8'));
const counts = new Map();
const server = createServer(async (req, res) => {
  const path = req.url;
  if (path === '/') {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end('<!doctype html><html lang="en"><title>Inference test</title></html>');
    return;
  }
  const name = path.slice(prefix.length);
  if (!path.startsWith(prefix) || !/^[a-z]+\.(js|bin|json)$/.test(name) || name === 'reference.json') {
    res.writeHead(404).end();
    return;
  }
  try {
    const bytes = await readFile(new URL(name, assets));
    const mime = { js: 'text/javascript', json: 'application/json', bin: 'application/octet-stream' };
    counts.set(name, (counts.get(name) ?? 0) + 1);
    res.writeHead(200, { 'Content-Type': mime[name.split('.')[1]], 'Cache-Control': 'no-store' });
    res.end(bytes);
  } catch {
    res.writeHead(500).end();
  }
});

await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const origin = `http://127.0.0.1:${server.address().port}`;
const executable = process.env.BROWSER_EXE;
let browser;
try {
  browser = await chromium.launch({
    headless: true,
    ...(executable ? { executablePath: executable } : { channel: 'msedge' }),
  });
  const context = await browser.newContext({ serviceWorkers: 'block' });
  await context.route('**/*', route => new URL(route.request().url()).origin === origin
    ? route.continue() : route.abort());
  const page = await context.newPage();
  const errors = [];
  const workers = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('worker', worker => workers.push(worker.url()));
  await page.goto(origin);
  const result = await page.evaluate(async path => {
    // The fallback would request the model files from this window. Reject
    // that path to require successful inference inside the real module worker.
    const original = window.fetch.bind(window);
    window.fetch = async (url, options) => {
      if (String(url).endsWith('.bin') && !String(url).endsWith('cases.bin')) {
        throw new Error('Weights must be fetched by the worker.');
      }
      return original(url, options);
    };
    const { loadLab } = await import(path + 'index.js');
    const lab = await loadLab();
    try {
      const started = performance.now();
      const rows = [];
      for (const item of lab.cases) {
        for (const masked of [false, true]) {
          const predictions = await Promise.all(lab.models.map(async model => {
            const result = await lab.predict(item.id, model.id, masked);
            const mask = model.view === 'full' ? item.fullMask : item.roiMask;
            const pixels = item[model.view];
            if (result.pixels.length !== 16384 || result.heatmap.length !== 16384) {
              throw new Error('Wrong model input or Grad-CAM dimensions');
            }
            let heat = 0;
            for (let p = 0; p < pixels.length; p++) {
              if (result.pixels[p] !== (masked && mask[p] ? 0 : pixels[p])) {
                throw new Error('Occlusion pixels differ from the requested intervention');
              }
              heat += result.heatmap[p];
            }
            return {
              key: [item.id, model.id, masked].join('/'),
              predicted: result.predicted,
              probabilities: result.probabilities,
              heatmapMean: heat / result.heatmap.length,
            };
          }));
          rows.push(...predictions);
        }
      }
      return { rows, milliseconds: Math.round(performance.now() - started) };
    } finally {
      lab.dispose();
    }
  }, prefix);

  assert.deepEqual(errors, []);
  assert.deepEqual(workers, [origin + prefix + 'worker.js']);
  for (const id of ['baseline', 'crop', 'finetuned']) assert.equal(counts.get(id + '.bin'), 1);
  assert.equal(references.length, 54);
  const actual = new Map(result.rows.map(entry => [entry.key, entry]));
  assert.equal(actual.size, references.length);
  let maxProbabilityError = 0;
  let maxHeatmapMeanError = 0;
  for (const row of references) {
    const key = [row.caseId, row.modelId, row.masked].join('/');
    const prediction = actual.get(key);
    assert.equal(prediction.predicted, row.predicted, key);
    assert.equal(prediction.probabilities.length, 3);
    for (let i = 0; i < 3; i++) {
      const error = Math.abs(row.probabilities[i] - prediction.probabilities[i]);
      assert.ok(error < 1e-4, `${key}: probability error ${error}`);
      maxProbabilityError = Math.max(maxProbabilityError, error);
    }
    const delta = Math.abs(row.heatmapMean - prediction.heatmapMean);
    assert.ok(delta < 0.1, `${key}: CAM mean error ${delta}`);
    maxHeatmapMeanError = Math.max(maxHeatmapMeanError, delta);
  }
  console.log({
    chromium: browser.version(), worker: workers.length, predictions: actual.size,
    maxProbabilityError, maxHeatmapMeanError, milliseconds: result.milliseconds,
  });
} finally {
  await browser?.close();
  server.close();
}
