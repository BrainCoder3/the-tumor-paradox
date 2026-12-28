import { classifier } from './index.js';

let classifiers;
self.onmessage = async ({ data }) => {
  if (data.models) {
    classifiers = new Map(data.models.map(model => [model.id, classifier(model)]));
    return;
  }
  const { id, modelId, pixels } = data;
  try {
    const result = await classifiers.get(modelId)(pixels);
    self.postMessage({ id, result }, [result.pixels.buffer, result.heatmap.buffer]);
  } catch (error) {
    self.postMessage({ id, error: error.message });
  }
};
