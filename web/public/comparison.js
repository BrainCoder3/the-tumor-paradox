export const MODEL_IDS = Object.freeze(['baseline', 'crop', 'finetuned']);

// Scores for one image are kept separate from the patient-level comparison.
export function summarizeChange(original, masked, label) {
  const labeled = Number.isInteger(label) && label >= 0 && label < original.probabilities.length;
  return {
    correctBefore: labeled ? original.predicted === label : null,
    correctAfter: labeled ? masked.predicted === label : null,
    changed: original.predicted !== masked.predicted,
    referenceDelta: labeled ? masked.probabilities[label] - original.probabilities[label] : null,
    originalClassDelta: masked.probabilities[original.predicted] - original.probabilities[original.predicted],
  };
}

// Each case has a distinct cache key. A stale request cannot populate another
// case, and a failed resource load can be retried without recomputing its peers.
export function comparisonLab(lab) {
  const cache = new Map();

  function run(caseId, modelId, masked = false) {
    if (typeof masked !== 'boolean') throw new TypeError('Masking must be true or false.');
    const key = JSON.stringify([caseId, modelId, masked]);
    if (!cache.has(key)) {
      const job = lab.predict(caseId, modelId, masked).catch(error => {
        cache.delete(key);
        throw error;
      });
      cache.set(key, job);
    }
    return cache.get(key);
  }

  async function compare(caseId, selected = lab.models.map(model => model.id)) {
    const example = lab.cases.find(item => item.id === caseId);
    if (!example || !Array.isArray(selected) || !selected.length || new Set(selected).size !== selected.length ||
        selected.some(id => !lab.models.some(model => model.id === id))) {
      throw new RangeError('Select a case and distinct classifiers from the exported study.');
    }
    return Promise.all(selected.map(async modelId => {
      const [original, masked] = await Promise.all([run(caseId, modelId), run(caseId, modelId, true)]);
      const change = summarizeChange(original, masked, example.label);
      return { caseId, modelId, original, masked, change };
    }));
  }

  return { run, compare };
}
