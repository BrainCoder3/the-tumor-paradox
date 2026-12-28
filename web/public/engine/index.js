import { classify, localizationMap } from './inference.js';
import { proposeRegion } from './localizer.js';

const asset = file => new URL(file, import.meta.url);

async function resource(file, kind) {
  const response = await fetch(asset(file));
  if (!response.ok) throw new Error(`Could not load ${file} (${response.status}).`);
  return response[kind]();
}

async function verifyDigest(buffer, expected) {
  if (!expected) throw new Error('Missing export fingerprint.');
  if (globalThis.crypto?.subtle) {
    const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', buffer));
    const actual = Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('');
    if (actual !== expected) throw new Error('Model assets changed. Please refresh this page.');
  }
}

function unpackCases(examples, buffer, size) {
  const area = size ** 2;
  if (buffer.byteLength !== examples.length * area * 4) throw new Error('Invalid example bundle.');
  return examples.map((example, i) => {
    const view = n => new Uint8Array(buffer, (i * 4 + n) * area, area);
    return {
      ...example,
      preview: asset(`${example.id}.png`).href,
      full: view(0),
      roi: view(1),
      fullMask: view(2),
      roiMask: view(3),
    };
  });
}

// A failed download can be retried. Subsequent predictions reuse the loaded
// parameters, but the input and masking intervention are recomputed each time.
export function classifier(model, inference = classify) {
  let weights;
  return async pixels => {
    if (!weights) {
      weights = resource(`${model.id}.bin`, 'arrayBuffer')
        .then(async buffer => {
          if (buffer.byteLength !== model.floats * 4) throw new Error('Incomplete model weights.');
          await verifyDigest(buffer, model.weightsSha256);
          return new Float32Array(buffer);
        })
        .catch(error => {
          weights = null;
          throw error;
        });
    }
    return inference(pixels, model, await weights);
  };
}

// Keep the UI responsive while convolutions run. A single worker owns the
// parameters for all three models so the weights never cross the UI boundary.
function predictor(models) {
  const local = new Map(models.map(model => [model.id, classifier(model)]));
  if (typeof Worker === 'undefined') {
    return { run: (id, pixels) => local.get(id)(pixels), close() {} };
  }
  let worker;
  try {
    worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  } catch {
    return { run: (id, pixels) => local.get(id)(pixels), close() {} };
  }
  const pending = new Map();
  let sequence = 0;
  const close = () => {
    worker?.terminate();
    worker = null;
    for (const job of pending.values()) job.reject(new Error('Inference worker stopped.'));
    pending.clear();
  };
  worker.onerror = close;
  worker.onmessageerror = close;
  worker.onmessage = ({ data: { id, result, error } }) => {
    const job = pending.get(id);
    pending.delete(id);
    if (error) job.reject(new Error(error));
    else job.resolve(result);
  };
  worker.postMessage({ models });
  function run(modelId, pixels) {
    if (!worker) return local.get(modelId)(pixels);
    const id = ++sequence;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      worker.postMessage({ id, modelId, pixels }, [pixels.buffer]);
    });
  }
  return { run, close };
}

export async function loadLab() {
  const [metadata, examples, buffer] = await Promise.all([
    resource('models.json', 'json'),
    resource('cases.json', 'json'),
    resource('cases.bin', 'arrayBuffer'),
  ]);
  if (metadata.version !== 1 || metadata.training !== 'progressive') throw new Error('Incompatible model export.');
  await verifyDigest(buffer, metadata.casesSha256);
  const { classes, models, size, training } = metadata;
  const cases = unpackCases(examples, buffer, size);
  const runtime = predictor(models);
  let localization;

  async function locateInput(item) {
    const pixels = item.full.slice();
    localization ??= resource('localizer.json', 'json').then(model => {
      if (model.manifestSha256 !== metadata.manifestSha256) throw new Error('Incompatible crop proposer.');
      return { predict: classifier(model, localizationMap), threshold: model.threshold };
    }).catch(error => {
      localization = null;
      throw error;
    });
    const { predict, threshold } = await localization;
    return proposeRegion(await predict(pixels), item.content, threshold);
  }

  async function predictInput(item, modelId, masked = false) {
    const model = models.find(entry => entry.id === modelId);
    if (!item || !model) throw new RangeError('Unknown example or model.');
    if (typeof masked !== 'boolean') throw new TypeError('Expected a boolean occlusion flag.');
    if (!(item[model.view] instanceof Uint8Array) || item[model.view].length !== size * size) {
      throw new RangeError('Select a region before running a crop classifier.');
    }
    const pixels = item[model.view].slice();
    if (masked) {
      const mask = model.view === 'full' ? item.fullMask : item.roiMask;
      if (!(mask instanceof Uint8Array) || mask.length !== pixels.length || !mask.includes(1)) {
        throw new RangeError('Select a region to mask.');
      }
      for (let i = 0; i < mask.length; i++) if (mask[i]) pixels[i] = 0;
    }
    return runtime.run(modelId, pixels);
  }

  async function predict(caseId, modelId, masked = false) {
    return predictInput(cases.find(entry => entry.id === caseId), modelId, masked);
  }

  return { classes, models, cases, size, training, predict, predictInput, locateInput, dispose: runtime.close };
}
