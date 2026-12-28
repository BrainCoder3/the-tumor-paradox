// Exercise the real browser decoder against the project's Python preprocessing.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(resolve(process.argv[2] || '.', 'package.json'));
const { chromium } = require('playwright-core');
const python = process.argv[3] ? resolve(process.argv[3]) : 'python';
const fixtures = spawnSync(python, ['-B', '-c', String.raw`
import base64, io, json, math
import numpy as np
from PIL import Image, PngImagePlugin
from data import prepare_images
from examples import crop_box

def b64(data):
    return base64.b64encode(data).decode('ascii')

def example(width, height, bounds, fmt):
    y, x = np.indices((height, width))
    image = ((x * 17 + y * 23 + (x * y) % 67) % 245 + 5).astype(np.uint8)
    image[((x / width - .5) ** 2 + (y / height - .5) ** 2) > .23] = 0
    data = io.BytesIO()
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Comment", "TEST-PRIVATE-METADATA")
    Image.fromarray(image).save(data, fmt, pnginfo=meta)
    decoded = np.asarray(Image.open(data), dtype=np.float32)
    x0, y0, x1, y1 = np.array(bounds) * [width, height, width, height]
    mask = ((2*x+1-x0-x1)/(x1-x0)) ** 2 + ((2*y+1-y0-y1)/(y1-y0)) ** 2 <= 1
    left, top, side = crop_box(mask)
    # Square inputs exercise the unmodified training path directly. Rectangular
    # images use centered zero padding for full view, then an expert ROI taken
    # from the native domain before padding.
    size = max(width, height)
    dy, dx = (size-height)//2, (size-width)//2
    padding = ((dy, size-height-dy), (dx, size-width-dx))
    full, _, full_mask = prepare_images(np.pad(decoded, padding), np.pad(mask, padding))
    if width == height:
        a, b = left, top
        _, roi, _ = prepare_images(decoded, mask)
    else:
        yy, xx = np.where(mask)
        w, h = int(np.ptp(xx)) + 1, int(np.ptp(yy)) + 1
        side = min(width, height, math.ceil(1.4 * max(w, h)))
        a = int(np.clip(xx.min() - (side - w) // 2, 0, width - side))
        b = int(np.clip(yy.min() - (side - h) // 2, 0, height - side))
        foreground = decoded != 0
        low, high = np.percentile(decoded[foreground], (1, 99))
        normal = np.clip((decoded-low)/(high-low), 0, 1)
        normal[~foreground] = 0
        crop = Image.fromarray(np.rint(normal*255).astype('uint8')[b:b+side, a:a+side])
        roi = crop.resize((128, 128), Image.Resampling.BILINEAR)
    roi_mask = Image.fromarray(mask[b:b+side, a:a+side]).resize((128,128), Image.Resampling.NEAREST)
    arrays = [np.asarray(val, dtype=np.uint8) for val in [full, roi, full_mask, roi_mask]]
    return dict(width=width, height=height, bounds=bounds, type='image/'+fmt.lower(),
                file=b64(data.getvalue()), box=[a/width,b/height,side/width,side/height],
                content=[dx/size,dy/size,width/size,height/size],
                expected=[b64(val.tobytes()) for val in arrays])

print(json.dumps([
    example(256, 256, [.13, .39, .44, .77], 'PNG'),
    example(257, 257, [.04, .48, .35, .99], 'PNG'),
    example(128, 128, [.46, .19, .70, .48], 'PNG'),
    example(320, 192, [.58, .29, .98, .86], 'PNG'),
    example(191, 319, [.16, .19, .8, .64], 'PNG'),
    example(256, 256, [.2, .2, .8, .8], 'JPEG'),
]))
`], {
  cwd: fileURLToPath(new URL('.', import.meta.url)),
  env: { ...process.env, PYTHONPATH: fileURLToPath(new URL('../../extensions/', import.meta.url)) },
  maxBuffer: 8 * 1024 * 1024, encoding: 'utf8',
});
assert.equal(fixtures.status, 0, fixtures.stderr || fixtures.error?.message);
const examples = JSON.parse(fixtures.stdout);
const js = await readFile(new URL('../public/import.js', import.meta.url));
const server = createServer((req, res) => {
  if (req.url === '/') res.writeHead(200, { 'Content-Type': 'text/html' }).end('<title>Local import test</title>');
  else if (req.url === '/import.js') res.writeHead(200, { 'Content-Type': 'text/javascript' }).end(js);
  else res.writeHead(404).end();
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const origin = `http://127.0.0.1:${server.address().port}`;
let browser;
try {
  browser = await chromium.launch({
    headless: true,
    ...(process.env.BROWSER_EXE ? { executablePath: process.env.BROWSER_EXE } : { channel: 'msedge' }),
  });
  const context = await browser.newContext({ serviceWorkers: 'block' });
  const unexpectedRequests = [];
  await context.route('**/*', route => {
    const request = route.request();
    if (request.method() === 'GET' && [origin + '/', origin + '/import.js'].includes(request.url())) {
      return route.continue();
    }
    unexpectedRequests.push(request.method());
    return route.abort();
  });
  const page = await context.newPage();
  await page.goto(origin);
  const results = await page.evaluate(async samples => {
    const { importSlice, annotateSlice, releaseSlice } = await import('/import.js');
    const bytes = encoded => Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    const need = (condition, message) => { if (!condition) throw new Error(message); };
    const rejected = async (operation, expected) => {
      try {
        await operation();
      } catch (error) {
        need(error.code === expected, `Expected ${expected}, received ${error.code}`);
        return;
      }
      throw new Error('Invalid input accepted: ' + expected);
    };
    const results = [];
    for (const row of samples) {
      const file = new File([bytes(row.file)], 'TEST-FILE-NAME', { type: row.type });
      const original = await importSlice(file);
      need(original.label === null && original.id === 'local', 'Unexpected label or ID');
      need(original.width === row.width && original.height === row.height, 'Preview dimensions');
      need(!original.box && !original.roi && !original.fullMask && !original.roiMask, 'Unexpected annotation');
      const preview = new Image();
      preview.src = original.preview;
      await preview.decode();
      need(preview.naturalWidth === row.width && preview.naturalHeight === row.height, 'Native shape');
      const display = await (await fetch(original.preview)).arrayBuffer();
      need(!new TextDecoder().decode(display).includes('TEST-PRIVATE-METADATA'), 'Private metadata in preview');
      need(!JSON.stringify(original).includes('TEST-FILE-NAME'), 'Local filename exposed');
      const item = annotateSlice(original, row.bounds);
      for (const field of ['box', 'content']) {
        need(item[field].every((value, i) => Math.abs(value - row[field][i]) < 1e-12),
          [field, 'geometry differs', row.width, row.height, item[field], row[field]].join(' '));
      }
      const errors = ['full', 'roi', 'fullMask', 'roiMask'].map((field, index) => {
        const expected = bytes(row.expected[index]);
        const actual = item[field];
        need(actual.length === expected.length && actual.length === 16384, 'Wrong input size');
        let max = 0, count = 0;
        for (let i = 0; i < actual.length; i++) {
          if (actual[i] !== expected[i]) count++;
          max = Math.max(max, Math.abs(actual[i] - expected[i]));
        }
        return { max, count };
      });
      results.push({ format: row.type, width: row.width, height: row.height, errors });
      need(annotateSlice(item, null) === original, 'Undo annotation');
      for (const bounds of [[0,0,0,0], [0,NaN,1,1], [-1,0,1,1], [2,5], [1,1,0,0]]) {
        await rejected(() => annotateSlice(item, bounds), 'REGION');
      }
      releaseSlice(item);
      releaseSlice(original);
      need(item.full.every(x => !x) && item.roi.every(x => !x), 'Inputs not released');
      await rejected(() => annotateSlice(original, row.bounds), 'RELEASED');
      const revoked = new Image();
      revoked.src = item.preview;
      await revoked.decode().then(() => { throw new Error('Preview URL still live'); }, () => {});
    }
    const image = bytes(samples[0].file);
    const large = image.slice();
    new DataView(large.buffer).setUint32(16, 4097);
    const tiny = image.slice();
    new DataView(tiny.buffer).setUint32(20, 127);
    const invalid = [
      [null, 'FORMAT'], [new Blob(), 'EMPTY'], [new Blob([new Uint8Array(12 * 1024 * 1024 + 1)]), 'SIZE'],
      [new Blob(['<svg>hello</svg>']), 'FORMAT'], [new Blob([image], { type: 'image/jpeg' }), 'FORMAT'],
      [new Blob([image.subarray(0, 96)]), 'DECODE'], [new Blob([large]), 'DIMENSIONS'],
      [new Blob([tiny]), 'DIMENSIONS'], [new Blob([bytes(samples.at(-1).file).slice(0, -2)]), 'DECODE'],
    ];
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 256;
    const ctx = canvas.getContext('2d');
    for (const [color, code] of [['transparent','GRAYSCALE'],['red','GRAYSCALE'],['black','EMPTY'],['silver','EMPTY']]) {
      ctx.fillStyle = color;
      ctx.fillRect(0, 0, 256, 256);
      invalid.push([await new Promise(resolve => canvas.toBlob(resolve)), code]);
    }
    for (const [blob, code] of invalid) await rejected(() => importSlice(blob), code);
    need(localStorage.length === 0 && sessionStorage.length === 0, 'Unexpected persisted data');
    return { results, rejected: invalid.length };
  }, examples);
  assert.deepEqual(unexpectedRequests, []);
  console.log(JSON.stringify(results));
  for (const sample of results.results) {
    const [whole, crop, mask, cropMask] = sample.errors;
    assert.equal(mask.max + cropMask.max, 0, 'Annotation pixels differ from Python');
    const tolerance = sample.format === 'image/png' ? 0 : 3;
    assert.ok(whole.max <= tolerance && crop.max <= tolerance, 'Input differs from the Python pipeline.');
  }
} finally {
  await browser?.close();
  server.close();
}
