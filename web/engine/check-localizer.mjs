import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { localizationMap } from '../public/engine/inference.js';
import { centralRegion, proposeRegion } from '../public/engine/localizer.js';

const directory = process.argv[2];
if (!directory) throw new Error('Usage: node check-localizer.mjs <prepared data folder>');
const assets = new URL('../public/engine/', import.meta.url);
const model = JSON.parse(await readFile(new URL('localizer.json', assets), 'utf8'));
const packed = await readFile(new URL('localizer.bin', assets));
const bytes = await readFile(join(directory, 'manifest.csv'));
const digest = value => createHash('sha256').update(value).digest('hex');
assert.equal(digest(packed), model.weightsSha256);
assert.equal(digest(bytes), model.manifestSha256);
const weights = new Float32Array(Uint8Array.from(packed).buffer);
const side = 128;
const area = side ** 2;

async function readUint8Images(name) {
  const file = await readFile(join(directory, name));
  assert.equal(file.toString('ascii', 1, 6), 'NUMPY');
  assert.equal(file[6], 1);
  const offset = 10 + file.readUInt16LE(8);
  const header = file.toString('ascii', 10, offset);
  assert.match(header, /'descr': '\|u1', 'fortran_order': False, 'shape': \(\d+, 128, 128\)/);
  assert.equal((file.length - offset) % area, 0);
  return file.subarray(offset);
}

function annotationBox(mask) {
  let left = side, top = side, right = -1, bottom = -1;
  for (let p = 0; p < mask.length; p++) {
    if (!mask[p]) continue;
    const x = p % side, y = Math.floor(p / side);
    left = Math.min(left, x);
    top = Math.min(top, y);
    right = Math.max(right, x);
    bottom = Math.max(bottom, y);
  }
  assert.ok(right >= left && bottom >= top);
  return [left / side, top / side, (right + 1) / side, (bottom + 1) / side];
}

const full = await readUint8Images('full.npy');
const masks = await readUint8Images('masks.npy');
const test = bytes.toString('utf8').trim().split(/\r?\n/).slice(1).map(line => line.split(','))
  .filter(([, , , , split]) => split === 'test');
const patients = new Set(test.map(([, , patient]) => patient));
const overlaps = [];
let fallback = 0;
let centersInside = 0;
for (const [index] of test) {
  const start = Number(index) * area;
  const map = localizationMap(full.subarray(start, start + area), model, weights);
  const proposal = proposeRegion(map, [0, 0, 1, 1], model.threshold);
  if (!proposal) fallback++;
  const [l, t, r, b] = proposal ?? centralRegion(side, side);
  const [x0, y0, x1, y1] = annotationBox(masks.subarray(start, start + area));
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  if (cx >= l && cx <= r && cy >= t && cy <= b) centersInside++;
  const intersection = Math.max(0, Math.min(r, x1) - Math.max(l, x0)) * Math.max(0, Math.min(b, y1) - Math.max(t, y0));
  overlaps.push(intersection / ((r - l) * (b - t) + (x1 - x0) * (y1 - y0) - intersection));
}
overlaps.sort((a, b) => a - b);
const median = (overlaps[Math.floor((overlaps.length - 1) / 2)] + overlaps[Math.ceil((overlaps.length - 1) / 2)]) / 2;
console.log(JSON.stringify({ testSlices: test.length, testPatients: patients.size, fallback,
  centersInside, medianBoxIoU: Number(median.toFixed(4)) }, null, 2));
