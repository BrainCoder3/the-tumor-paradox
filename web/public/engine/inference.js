// A small CHW inference runtime for the exported CNNs and MobileNetV3-Small.
// We keep all tensors square, with channels stored as contiguous image planes.

function average({ data, side }) {
  const area = side * side;
  const result = new Float32Array(data.length / area);
  for (let c = 0; c < result.length; c++) {
    let sum = 0;
    for (let i = c * area; i < (c + 1) * area; i++) sum += data[i];
    result[c] = sum / area;
  }
  return result;
}

function dense(input, layer, weights) {
  const result = new Float32Array(layer.out);
  let offset = layer.w;
  for (let out = 0; out < layer.out; out++) {
    let value = weights[layer.b + out];
    for (let i = 0; i < input.length; i++) value += input[i] * weights[offset++];
    result[out] = value;
  }
  return result;
}

function excite(tensor, layer, weights) {
  const hidden = dense(average(tensor), layer.reduce, weights);
  for (let i = 0; i < hidden.length; i++) hidden[i] = Math.max(0, hidden[i]);
  const gates = dense(hidden, layer.expand, weights);
  const area = tensor.side ** 2;
  for (let c = 0; c < gates.length; c++) {
    const scale = Math.max(0, Math.min(6, gates[c] + 3)) / 6;
    for (let i = c * area; i < (c + 1) * area; i++) tensor.data[i] *= scale;
  }
}

function maxPool({ side, data }) {
  const output = new Float32Array(data.length / 4);
  let pos = 0;
  for (let row = 0; row < data.length; row += 2 * side) {
    for (let i = row; i < row + side; i += 2) {
      output[pos++] = Math.max(data[i], data[i + 1], data[i + side], data[i + side + 1]);
    }
  }
  return { data: output, side: side / 2 };
}

// The MobileNet projections are pointwise convolutions. Accumulate entire
// contiguous planes to avoid the general nested kernel loops on this hot path.
function project({ side, data }, layer, weights) {
  const area = side * side;
  const output = new Float32Array(area * layer.out);
  let offset = layer.w;
  for (let out = 0; out < layer.out; out++) {
    const start = out * area;
    output.fill(weights[layer.b + out], start, start + area);
    for (let c = 0; c < data.length; c += area) {
      const value = weights[offset++];
      for (let i = 0; i < area; i++) output[start + i] += value * data[c + i];
    }
  }
  return { data: output, side };
}

function spatial({ side, data }, layer, weights) {
  const { kernel, depthwise, stride, out } = layer;
  const pad = kernel >> 1;
  const size = Math.ceil(side / stride);
  const plane = side * side;
  const channels = depthwise ? 1 : data.length / plane;
  const output = new Float32Array(size * size * out);
  let pos = 0;
  for (let c = 0; c < out; c++) {
    const start = layer.w + c * channels * kernel * kernel;
    const first = depthwise ? c * plane : 0;
    for (let y = -pad; y + pad < side; y += stride) {
      const y0 = Math.max(0, -y);
      const y1 = Math.min(kernel, side - y);
      for (let x = -pad; x + pad < side; x += stride) {
        const x0 = Math.max(0, -x);
        const x1 = Math.min(kernel, side - x);
        let value = weights[layer.b + c];
        for (let k = 0; k < channels; k++) {
          const src = first + k * plane + y * side + x;
          const param = start + k * kernel * kernel;
          for (let dy = y0; dy < y1; dy++) {
            const row = src + dy * side;
            const filter = param + dy * kernel;
            for (let dx = x0; dx < x1; dx++) value += data[row + dx] * weights[filter + dx];
          }
        }
        output[pos++] = value;
      }
    }
  }
  return { data: output, side: size };
}

function convolve(tensor, layer, weights) {
  const result = layer.kernel === 1 ? project(tensor, layer, weights) : spatial(tensor, layer, weights);
  const data = result.data;
  if (layer.activation === 'ReLU') {
    for (let i = 0; i < data.length; i++) data[i] = Math.max(0, data[i]);
  } else if (layer.activation === 'Hardswish') {
    for (let i = 0; i < data.length; i++) data[i] *= Math.min(6, Math.max(0, data[i] + 3)) / 6;
  }
  return result;
}

function normalize(pixels, model) {
  const data = new Float32Array(pixels.length * model.mean.length);
  for (let c = 0; c < model.mean.length; c++) {
    for (let i = 0; i < pixels.length; i++) {
      data[c * pixels.length + i] = (pixels[i] / 255 - model.mean[c]) / model.std[c];
    }
  }
  return { data, side: Math.sqrt(pixels.length) };
}

function bilinear(map, side, size) {
  const output = new Uint8Array(size * size);
  const resized = new Float32Array(output.length);
  let peak = 0;
  for (let y = 0; y < size; y++) {
    const sy = Math.max(0, Math.min(side - 1, (y + 0.5) * side / size - 0.5));
    const top = Math.floor(sy);
    const bottom = Math.min(side - 1, top + 1);
    const fy = sy - top;
    for (let x = 0; x < size; x++) {
      const sx = Math.max(0, Math.min(side - 1, (x + 0.5) * side / size - 0.5));
      const left = Math.floor(sx);
      const right = Math.min(side - 1, left + 1);
      const fx = sx - left;
      const a = map[top * side + left] * (1 - fx) + map[top * side + right] * fx;
      const b = map[bottom * side + left] * (1 - fx) + map[bottom * side + right] * fx;
      const value = a * (1 - fy) + b * fy;
      resized[y * size + x] = value;
      peak = Math.max(peak, value);
    }
  }
  if (peak > 0) {
    for (let i = 0; i < output.length; i++) output[i] = Math.round(255 * resized[i] / peak);
  }
  return output;
}

function gradCam({ data, side }, head, weights, target, size) {
  // With global average pooling and a linear head the exact logit gradients
  // are constant within each channel: weight[c] / (side * side).
  const area = side * side;
  const map = new Float32Array(area);
  const offset = head.w + target * (data.length / area);
  for (let i = 0; i < data.length; i += area) {
    const gradient = weights[offset + i / area] / area;
    for (let p = 0; p < area; p++) map[p] += gradient * data[i + p];
  }
  for (let i = 0; i < area; i++) map[i] = Math.max(0, map[i]);
  return bilinear(map, side, size);
}

export function classify(pixels, model, weights) {
  let tensor = normalize(pixels, model);
  let residual;
  for (const layer of model.layers) {
    switch (layer.op) {
      case 'conv':
        tensor = convolve(tensor, layer, weights);
        break;
      case 'pool':
        tensor = maxPool(tensor);
        break;
      case 'se':
        excite(tensor, layer, weights);
        break;
      case 'save':
        residual = tensor.data;
        break;
      case 'add':
        for (let i = 0; i < residual.length; i++) tensor.data[i] += residual[i];
        break;
      default:
        throw new Error('Unsupported model operation.');
    }
  }
  const logits = Array.from(dense(average(tensor), model.head, weights));
  if (!logits.every(Number.isFinite)) throw new Error('Invalid model output.');
  const peak = Math.max(...logits);
  const predicted = logits.indexOf(peak);
  const exp = logits.map(value => Math.exp(value - peak));
  const sum = exp.reduce((a, b) => a + b, 0);
  const probabilities = exp.map(value => value / sum);
  const heatmap = gradCam(tensor, model.head, weights, predicted, Math.sqrt(pixels.length));
  return { probabilities, predicted, heatmap, pixels };
}

export function localizationMap(pixels, model, weights) {
  let tensor = normalize(pixels, model);
  for (const layer of model.layers) tensor = convolve(tensor, layer, weights);
  return tensor;
}
