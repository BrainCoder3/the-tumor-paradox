const outlineColor = '#b9d8ff';

function paintPixels(ctx, pixels, size, rectangle, heatmap) {
  const image = new ImageData(size, size);
  for (let i = 0; i < pixels.length; i++) {
    const value = pixels[i];
    const opacity = heatmap ? heatmap[i] / 255 * .72 : 0;
    image.data[4 * i] = value * (1 - opacity) + 53 * opacity;
    image.data[4 * i + 1] = value * (1 - opacity) + 123 * opacity;
    image.data[4 * i + 2] = value * (1 - opacity) + 228 * opacity;
    image.data[4 * i + 3] = 255;
  }
  const buffer = document.createElement('canvas');
  buffer.width = buffer.height = size;
  buffer.getContext('2d').putImageData(image, 0, 0);
  ctx.drawImage(buffer, ...rectangle);
}

function drawOutline(ctx, mask, size, [x, y, width, height]) {
  if (!mask) return;
  const xStep = width / size;
  const yStep = height / size;
  ctx.beginPath();
  for (let row = 0; row < size; row++) {
    for (let col = 0; col < size; col++) {
      const index = row * size + col;
      if (!mask[index]) continue;
      const left = x + col * xStep;
      const top = y + row * yStep;
      if (!row || !mask[index - size]) {
        ctx.moveTo(left, top);
        ctx.lineTo(left + xStep, top);
      }
      if (row === size - 1 || !mask[index + size]) {
        ctx.moveTo(left, top + yStep);
        ctx.lineTo(left + xStep, top + yStep);
      }
      if (!col || !mask[index - 1]) {
        ctx.moveTo(left, top);
        ctx.lineTo(left, top + yStep);
      }
      if (col === size - 1 || !mask[index + 1]) {
        ctx.moveTo(left + xStep, top);
        ctx.lineTo(left + xStep, top + yStep);
      }
    }
  }
  ctx.lineWidth = 2;
  ctx.strokeStyle = outlineColor;
  ctx.stroke();
}

function fitted(slice, dimension) {
  const width = slice.width || dimension;
  const height = slice.height || dimension;
  const scale = dimension / Math.max(width, height);
  return [(dimension - width * scale) / 2, (dimension - height * scale) / 2, width * scale, height * scale];
}

export function dragBounds({ start, end }) {
  return [Math.min(start[0], end[0]), Math.min(start[1], end[1]),
    Math.max(start[0], end[0]), Math.max(start[1], end[1])];
}

function drawEllipse(ctx, drag, [x, y, width, height]) {
  const [left, top, right, bottom] = dragBounds(drag);
  ctx.beginPath();
  ctx.ellipse(x + (left + right) / 2 * width, y + (top + bottom) / 2 * height,
    (right - left) / 2 * width, (bottom - top) / 2 * height, 0, 0, 2 * Math.PI);
  ctx.strokeStyle = outlineColor;
  ctx.lineWidth = 3;
  ctx.stroke();
}

export function createViewer(root, onPreviewLoad) {
  const previews = new Map();

  function preview(source) {
    if (!previews.has(source)) {
      const image = new Image();
      image.onload = () => onPreviewLoad(source);
      image.src = source;
      previews.set(source, image);
    }
    return previews.get(source);
  }

  function draw({ slice, size, mode, masked, showOutline, drawing, drag, heat, heatView, heatLabel, t }) {
    const canvas = root.querySelector('#mri');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const dimension = canvas.width;
    const square = [0, 0, dimension, dimension];
    ctx.fillStyle = '#101722';
    ctx.fillRect(...square);

    const stageLabel = root.querySelector('#stage-label');
    const caption = root.querySelector('#caption');
    stageLabel.hidden = !slice;
    if (!slice) {
      caption.textContent = t.noImage;
      return;
    }

    const cropped = slice.roi && (mode === 'crop' || (mode === 'heat' && heatView === 'roi'));
    const mask = cropped ? slice.roiMask : slice.fullMask;
    const label = mode === 'heat' ? heatLabel : cropped ? t.crop : t.whole;
    stageLabel.textContent = `${label} · ${masked ? t.hidden : t.visible}`;

    if (mode === 'heat' && heat) {
      paintPixels(ctx, heat.pixels, size, square, heat.heatmap);
      if (showOutline) drawOutline(ctx, mask, size, square);
      caption.textContent = t.heatNote;
    } else if (cropped || masked) {
      const image = cropped ? slice.roi : slice.full;
      const pixels = masked && mask ? image.map((value, i) => mask[i] ? 0 : value) : image;
      paintPixels(ctx, pixels, size, square);
      if (showOutline) drawOutline(ctx, mask, size, square);
      caption.textContent = t.inputNote;
    } else {
      const image = preview(slice.preview);
      const rectangle = fitted(slice, dimension);
      if (image.complete && image.naturalWidth) ctx.drawImage(image, ...rectangle);
      else paintPixels(ctx, slice.full, size, square);
      if (!drawing && showOutline) drawOutline(ctx, slice.fullMask, size, square);
      if (drawing && drag) drawEllipse(ctx, drag, rectangle);
      caption.textContent = slice.label == null ? t.localNote : t.originalNote;
    }
  }

  function sourcePoint(event, slice) {
    const rect = root.querySelector('#mri').getBoundingClientRect();
    const [x, y, width, height] = fitted(slice, rect.width);
    const clamp = value => Math.max(0, Math.min(1, value));
    return [clamp((event.clientX - rect.left - x) / width), clamp((event.clientY - rect.top - y) / height)];
  }

  function forget(source) {
    const image = previews.get(source);
    if (image) image.onload = null;
    previews.delete(source);
  }

  return { draw, sourcePoint, forget };
}
