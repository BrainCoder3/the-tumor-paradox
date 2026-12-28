// Find the strongest connected response inside the unpadded image.
export function proposeRegion({ data, side }, content, threshold) {
  const [imageX, imageY, width, height] = content;
  const x0 = Math.max(0, Math.ceil(imageX * side - 0.5));
  const y0 = Math.max(0, Math.ceil(imageY * side - 0.5));
  const x1 = Math.min(side, Math.ceil((imageX + width) * side - 0.5));
  const y1 = Math.min(side, Math.ceil((imageY + height) * side - 0.5));
  const cutoff = Math.log(threshold / (1 - threshold));
  const seen = new Uint8Array(side * side);
  let best = null;
  let bestScore = 0;

  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    const start = y * side + x;
    if (seen[start] || !(data[start] >= cutoff)) continue;
    const queue = [start];
    seen[start] = 1;
    let score = 0;
    let left = x, right = x, top = y, bottom = y;
    for (let i = 0; i < queue.length; i++) {
      const pos = queue[i];
      const col = pos % side, row = Math.floor(pos / side);
      left = Math.min(left, col);
      right = Math.max(right, col);
      top = Math.min(top, row);
      bottom = Math.max(bottom, row);
      score += 1 / (1 + Math.exp(-data[pos])) - threshold;
      for (const [nx, ny] of [[col - 1, row], [col + 1, row], [col, row - 1], [col, row + 1]]) {
        if (nx < x0 || nx >= x1 || ny < y0 || ny >= y1) continue;
        const next = ny * side + nx;
        if (seen[next] || !(data[next] >= cutoff)) continue;
        seen[next] = 1;
        queue.push(next);
      }
    }
    if (queue.length >= 3 && score > bestScore) {
      bestScore = score;
      best = [left / side, top / side, (right + 1) / side, (bottom + 1) / side];
    }
  }
  if (!best) return null;

  // Convert model coordinates to the unpadded source and keep the ellipse viable.
  const [left, top, right, bottom] = best;
  const centerX = (left + right) / 2;
  const centerY = (top + bottom) / 2;
  const maximum = Math.min(width, height) * 0.9;
  const spanX = Math.min(maximum, Math.max(Math.min(0.11, maximum), right - left));
  const spanY = Math.min(maximum, Math.max(Math.min(0.11, maximum), bottom - top));
  const x = Math.max(imageX, Math.min(imageX + width - spanX, centerX - spanX / 2));
  const y = Math.max(imageY, Math.min(imageY + height - spanY, centerY - spanY / 2));
  return [(x - imageX) / width, (y - imageY) / height,
    Math.min(1, (x + spanX - imageX) / width), Math.min(1, (y + spanY - imageY) / height)];
}

export function centralRegion(width, height) {
  const size = 0.72 * Math.min(width, height);
  const halfWidth = size / (2 * width), halfHeight = size / (2 * height);
  return [0.5 - halfWidth, 0.5 - halfHeight, 0.5 + halfWidth, 0.5 + halfHeight];
}
