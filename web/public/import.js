// Local-only preparation for an educational, already windowed grayscale slice.
// The native pixels stay private to this module and never enter the case metadata.
const INPUT = 128;
const MAX_SIDE = 4096;
const MAX_BYTES = 12 * 1024 * 1024;
const originals = new WeakMap();

function fail(code, message) {
  const error = new Error(message);
  error.code = code;
  throw error;
}

function dimensions(width, height) {
  if (Math.min(width, height) < INPUT || Math.max(width, height) > MAX_SIDE) {
    fail('DIMENSIONS', 'Each side must measure between 128 and 4096 pixels.');
  }
  return { width, height };
}

// Check declared dimensions before calling an image decoder. A small compressed
// file can otherwise expand into a very large canvas or a many-frame animation.
function inspect(bytes, type) {
  const view = new DataView(bytes);
  const invalid = () => fail('DECODE', 'This image is incomplete or damaged.');
  if (view.byteLength < 12) invalid();
  if (view.getUint32(0) === 0x89504e47 && view.getUint32(4) === 0x0d0a1a0a) {
    if (type && type !== 'image/png') fail('FORMAT', 'The file type and PNG content disagree.');
    if (view.byteLength < 45 || view.getUint32(8) !== 13 || view.getUint32(12) !== 0x49484452) invalid();
    const shape = dimensions(view.getUint32(16), view.getUint32(20));
    let image = false;
    for (let pos = 8; pos + 12 <= view.byteLength;) {
      const length = view.getUint32(pos);
      const chunk = view.getUint32(pos + 4);
      pos += 12 + length;
      if (pos > view.byteLength) invalid();
      if (chunk === 0x6163544c) fail('FORMAT', 'Choose a single, still image.');
      if (chunk === 0x49444154 && length) image = true;
      if (chunk === 0x49454e44 && length === 0 && image && pos === view.byteLength) return shape;
    }
    invalid();
  }
  if (view.getUint16(0) !== 0xffd8) fail('FORMAT', 'Choose a grayscale PNG or JPEG image.');
  if (type && type !== 'image/jpeg') fail('FORMAT', 'The file type and JPEG content disagree.');
  if (view.getUint16(view.byteLength - 2) !== 0xffd9) invalid();
  let shape;
  let pos = 2;
  while (pos + 4 <= view.byteLength) {
    if (view.getUint8(pos++) !== 0xff) invalid();
    while (pos < view.byteLength && view.getUint8(pos) === 0xff) pos++;
    if (pos + 3 > view.byteLength) invalid();
    const marker = view.getUint8(pos++);
    const length = view.getUint16(pos);
    if (length < 2 || pos + length > view.byteLength) invalid();
    if (marker >= 0xc0 && marker <= 0xc2) {
      if (shape || length < 8) invalid();
      shape = dimensions(view.getUint16(pos + 5), view.getUint16(pos + 3));
    }
    if (marker === 0xda && shape) return shape;
    pos += length;
  }
  invalid();
}

function quantile(histogram, count, fraction) {
  const rank = fraction * (count - 1);
  let seen = 0;
  let low;
  for (let value = 1; value < histogram.length; value++) {
    seen += histogram[value];
    if (seen > Math.floor(rank) && low === undefined) low = value;
    if (seen > Math.ceil(rank)) return low + (value - low) * (rank - Math.floor(rank));
  }
  fail('EMPTY', 'The image contains no foreground.');
}

function normalize(gray, histogram) {
  const count = gray.length - histogram[0];
  if (count < INPUT) fail('EMPTY', 'There is too little visible foreground.');
  let low = quantile(histogram, count, 0.01);
  let high = quantile(histogram, count, 0.99);
  if (high <= low) {
    low = histogram.findIndex(n => n > 0);
    high = histogram.findLastIndex(n => n > 0);
  }
  if (high <= low) fail('EMPTY', 'The image has no intensity variation.');
  const table = new Uint8Array(256);
  for (let i = 1; i < 256; i++) {
    const value = Math.min(1, Math.max(0, (i - low) / (high - low))) * 255;
    // Match NumPy's round-to-nearest-even at exact half-steps.
    table[i] = value % 1 === 0.5 ? Math.round(value / 2) * 2 : Math.round(value);
  }
  for (let i = 0; i < gray.length; i++) gray[i] = table[gray[i]];
}

async function decode(blob, expected) {
  let bitmap, canvas;
  try {
    bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none' });
    const { width, height } = bitmap;
    dimensions(width, height);
    if (width * height !== expected.width * expected.height) fail('DECODE', 'Inconsistent image size.');
    canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    bitmap = null;
    const gray = new Uint8Array(width * height);
    const histogram = new Uint32Array(256);
    // Read short strips to bound the additional RGBA memory even for 4096² images.
    for (let y = 0; y < height; y += 64) {
      const rgba = ctx.getImageData(0, y, width, Math.min(64, height - y)).data;
      for (let p = 0, i = y * width; p < rgba.length; p += 4, i++) {
        const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
        if (rgba[p + 3] !== 255 || Math.max(r, g, b) - Math.min(r, g, b) > 1) {
          fail('GRAYSCALE', 'Choose an opaque grayscale image without a color overlay.');
        }
        gray[i] = g;
        histogram[g]++;
      }
    }
    normalize(gray, histogram);
    // A fresh PNG keeps source metadata, EXIF and local filenames out of the preview.
    const preview = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
    if (!preview) fail('DECODE', 'The local preview could not be prepared.');
    return { gray, width, height, preview };
  } catch (error) {
    if (typeof error.code === 'string') throw error;
    fail('DECODE', 'The browser could not read this image. Try a grayscale PNG or JPEG.');
  } finally {
    bitmap?.close();
    if (canvas) canvas.width = canvas.height = 0;
  }
}

// Pillow's two-pass bilinear resize widens the triangular filter when reducing
// resolution. Canvas drawImage uses browser-dependent interpolation instead.
function filters(side) {
  const scale = side / INPUT;
  const radius = Math.max(1, scale);
  return Array.from({ length: INPUT }, (_, i) => {
    const center = (i + 0.5) * scale;
    const start = Math.max(0, Math.floor(center - radius + 0.5));
    const end = Math.min(side, Math.floor(center + radius + 0.5));
    const weights = [];
    let sum = 0;
    for (let j = start; j < end; j++) {
      const weight = Math.max(0, 1 - Math.abs((j + 0.5 - center) / radius));
      weights.push(weight);
      sum += weight;
    }
    return { start, weights: weights.map(w => Math.round(w * (1 << 22) / sum)) };
  });
}

function resize(pixels, width, height, [left, top, side]) {
  const taps = filters(side);
  const middle = new Uint8Array(side * INPUT);
  const result = new Uint8Array(INPUT * INPUT);
  for (let y = 0; y < side; y++) {
    if (y + top < 0 || y + top >= height) continue;
    for (let x = 0; x < INPUT; x++) {
      const { start, weights } = taps[x];
      const first = left + start;
      const row = (y + top) * width + first;
      let value = 1 << 21;
      for (let k = Math.max(0, -first); k < Math.min(weights.length, width - first); k++) {
        value += weights[k] * pixels[row + k];
      }
      middle[y * INPUT + x] = value >> 22;
    }
  }
  for (let y = 0; y < INPUT; y++) {
    const { start, weights } = taps[y];
    for (let x = 0; x < INPUT; x++) {
      let value = 1 << 21;
      for (let k = 0; k < weights.length; k++) value += weights[k] * middle[(start + k) * INPUT + x];
      result[y * INPUT + x] = value >> 22;
    }
  }
  return result;
}

function ellipse(bounds, width, height) {
  const invalid = () => fail('REGION', 'Draw a larger ellipse inside the image.');
  if (!Array.isArray(bounds) || bounds.length !== 4 ||
    !bounds.every(x => Number.isFinite(x) && x >= 0 && x <= 1)) invalid();
  const [x0, y0, x1, y1] = bounds.map((value, i) => value * (i % 2 ? height : width));
  if (x1 - x0 < 2 || y1 - y0 < 2) invalid();
  const mask = new Uint8Array(width * height);
  let left = width, top = height, right = -1, bottom = -1;
  for (let y = Math.floor(y0); y < y1; y++) {
    const v = (2 * y + 1 - y0 - y1) / (y1 - y0);
    for (let x = Math.floor(x0); x < x1; x++) {
      const u = (2 * x + 1 - x0 - x1) / (x1 - x0);
      if (u * u + v * v > 1) continue;
      mask[y * width + x] = 1;
      left = Math.min(left, x);
      top = Math.min(top, y);
      right = Math.max(right, x);
      bottom = Math.max(bottom, y);
    }
  }
  const w = right - left + 1, h = bottom - top + 1;
  if (Math.min(w, h) < 2 || Math.max(w, h) > Math.min(width, height)) invalid();
  const side = Math.min(width, height, Math.ceil(Math.max(w, h) * 1.4));
  left = Math.min(width - side, Math.max(0, left - Math.floor((side - w) / 2)));
  top = Math.min(height - side, Math.max(0, top - Math.floor((side - h) / 2)));
  return { mask, crop: [left, top, side] };
}

function resizeMask(mask, width, [left, top, side], whole) {
  const result = new Uint8Array(INPUT ** 2);
  const factor = side / INPUT;
  if (whole && Number.isInteger(factor)) {
    for (let p = 0; p < mask.length; p++) {
      if (!mask[p]) continue;
      const x = Math.floor((p % width - left) / factor);
      const y = Math.floor((Math.floor(p / width) - top) / factor);
      result[y * INPUT + x] = 1;
    }
  } else {
    const height = mask.length / width;
    for (let y = 0; y < INPUT; y++) {
      const sourceY = top + Math.floor((y + 0.5) * factor);
      if (sourceY < 0 || sourceY >= height) continue;
      for (let x = 0; x < INPUT; x++) {
        const sourceX = left + Math.floor((x + 0.5) * factor);
        if (sourceX >= 0 && sourceX < width) result[y * INPUT + x] = mask[sourceY * width + sourceX];
      }
    }
  }
  if (!result.includes(1)) fail('REGION', 'This ellipse disappears at model resolution. Enlarge it.');
  return result;
}

export async function importSlice(file) {
  if (!(file instanceof Blob)) fail('FORMAT', 'Choose one PNG or JPEG file.');
  if (file.size === 0) fail('EMPTY', 'The selected file is empty.');
  if (file.size > MAX_BYTES) fail('SIZE', 'Choose a file of 12 MiB or less.');
  if (file.type && file.type !== 'image/png' && file.type !== 'image/jpeg') {
    fail('FORMAT', 'Choose a grayscale PNG or JPEG image.');
  }
  const bytes = await file.arrayBuffer().catch(() => fail('DECODE', 'The file could not be read.'));
  const shape = inspect(bytes, file.type);
  const { gray, width, height, preview } = await decode(file, shape);
  const side = Math.max(width, height);
  const left = -Math.floor((side - width) / 2), top = -Math.floor((side - height) / 2);
  const whole = [left, top, side];
  const item = {
    id: 'local', label: null, width, height, preview: URL.createObjectURL(preview),
    content: [-left / side, -top / side, width / side, height / side],
    full: resize(gray, width, height, whole),
    roi: null, fullMask: null, roiMask: null, box: null,
  };
  originals.set(item, { gray, whole, item });
  return item;
}

export function annotateSlice(item, bounds) {
  const source = originals.get(item);
  if (!source?.gray) fail('RELEASED', 'Load the example again to change its annotation.');
  if (bounds === null) return source.item;
  const { width, height } = source.item;
  const { mask, crop } = ellipse(bounds, width, height);
  const [left, top, side] = crop;
  const annotated = {
    ...source.item,
    fullMask: resizeMask(mask, width, source.whole, true),
    roiMask: resizeMask(mask, width, crop, false),
    roi: resize(source.gray, width, height, crop),
    box: [left / width, top / height, side / width, side / height],
  };
  originals.set(annotated, source);
  return annotated;
}

export function releaseSlice(item) {
  const source = originals.get(item);
  if (!source?.gray) return;
  URL.revokeObjectURL(source.item.preview);
  source.gray.fill(0);
  source.item.full.fill(0);
  source.gray = null;
  source.item = null;
  for (const field of ['roi', 'roiMask', 'fullMask']) item[field]?.fill(0);
}
