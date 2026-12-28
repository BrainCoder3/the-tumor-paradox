import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { comparisonLab, summarizeChange } from '../public/comparison.js';
import { loadLab } from '../public/engine/index.js';

const folder = new URL('../public/engine/', import.meta.url);
globalThis.fetch = async url => {
  assert.ok(url.href.startsWith(folder.href));
  return new Response(await readFile(url));
};

// A switch from a wrong answer to another wrong answer can still change the
// reference class score. Use a fixed target when measuring the intervention.
const before = { predicted: 0, probabilities: [0.8, 0.1, 0.1] };
const after = { predicted: 1, probabilities: [0.05, 0.55, 0.4] };
const difference = summarizeChange(before, after, 2);
assert.equal(difference.changed, true);
assert.equal(difference.correctBefore, false);
assert.equal(difference.correctAfter, false);
assert.ok(Math.abs(difference.referenceDelta - 0.3) < 1e-12);
assert.equal(difference.originalClassDelta, -0.75);

const lab = await loadLab();
const reference = JSON.parse(await readFile(new URL('reference.json', folder), 'utf8'));
const ids = lab.models.map(model => model.id);
const results = new Map(reference.map(row => [[row.caseId, row.modelId, row.masked].join('/'), row]));
let attempts = 0;
const experiment = comparisonLab({
  ...lab,
  async predict(...args) {
    attempts += 1;
    if (attempts === 1) throw new Error('Interrupted download');
    return lab.predict(...args);
  },
});
try {
  const first = lab.cases[0].id;
  await assert.rejects(experiment.run(first, ids[0]), /Interrupted/);
  await assert.rejects(experiment.compare(first, []), RangeError);
  await assert.rejects(experiment.compare(first, ['crop', 'crop']), RangeError);
  await assert.rejects(experiment.compare(first, ['unknown']), RangeError);
  await assert.rejects(experiment.compare('unknown'), RangeError);
  assert.throws(() => experiment.run(first, ids[0], 'false'), TypeError);
  for (const example of lab.cases) {
    const [rows, single] = await Promise.all([
      experiment.compare(example.id), experiment.compare(example.id, ['finetuned']),
    ]);
    assert.deepEqual(rows.map(row => row.modelId), ids);
    assert.equal(single.length, 1);
    assert.strictEqual(rows.find(row => row.modelId === 'finetuned').original, single[0].original);
    for (const row of rows) {
      const key = [row.caseId, row.modelId].join('/');
      const real = results.get(key + '/false');
      const hidden = results.get(key + '/true');
      const expected = hidden.probabilities[example.label] - real.probabilities[example.label];
      assert.ok(Math.abs(row.change.referenceDelta - expected) < 2e-4, key);
      assert.equal(row.change.changed, real.predicted !== hidden.predicted, key);
      assert.equal(row.change.correctBefore, real.predicted === example.label, key);
      assert.equal(row.change.correctAfter, hidden.predicted === example.label, key);
    }
  }
  assert.equal(attempts, 55);
  console.log('PASS  27 paired occlusions, single-model and comparison modes, retry and cache.');
} finally {
  lab.dispose();
}
