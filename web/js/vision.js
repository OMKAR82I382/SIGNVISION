// Turns a camera frame plus hand landmarks into the 100x100 image the model
// expects. This mirrors hand_crop() in src/common.py step by step: grey image,
// MediaPipe skeleton, padded crop, then OpenCV's INTER_AREA resize. The model
// only works well if both versions produce the same picture.

export const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9],
  [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const LINE_GREY = 224; // MediaPipe's white (224, 224, 224)
const DOT_GREY = 76; // MediaPipe's red (255, 0, 0) in greyscale

// Pixels OpenCV fills for circles of radius 3 and 2 with thickness 2.
const stencil = (rows) => rows.flatMap((row, y) => [...row].flatMap(
  (c, x) => (c === '#' ? [[x - 4, y - 4]] : [])));
const RING = stencil([
  '..#####..', '..######.', '#########', '###...###', '###...###',
  '###...###', '#########', '.#######.', '..#####..',
]);
const DOT = stencil([
  '.........', '...###...', '..#####..', '.#######.', '.#######.',
  '.#######.', '..#####..', '...###...', '.........',
]);

export function toGrey(rgba, width, height) {
  const grey = new Uint8Array(width * height);
  for (let i = 0, p = 0; i < grey.length; i++, p += 4) {
    grey[i] = (rgba[p] * 4899 + rgba[p + 1] * 9617 + rgba[p + 2] * 1868 + 8192) >> 14;
  }
  return grey;
}

// OpenCV's thickness-2 line: a thin rectangle in 16.16 fixed point, outlined
// and then filled row by row. Copied closely so the pixels come out the same.
// (OpenCV's rounded ends are skipped: every end is covered by a dot anyway.)
const ONE = 65536;
const px = (v) => Math.floor(v / ONE);

function outline(put, a, b) {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const m = Math.abs(dx) > Math.abs(dy) ? 0 : 1; // the axis that moves 1px a step
  const [from, to] = (m === 0 ? dx : dy) < 0 ? [b, a] : [a, b];
  const run = to[m] - from[m];
  const slope = Math.trunc(((to[1 - m] - from[1 - m]) * ONE) / (run % 2 ? run : run + 1));
  put(px(to[0] + ONE / 2), px(to[1] + ONE / 2));
  let main = px(from[m] + ONE / 2);
  let side = from[1 - m] + ONE / 2;
  for (let n = px(run); n >= 0; n--) {
    if (m === 0) put(main, px(side)); else put(px(side), main);
    main++;
    side += slope;
  }
}

function drawLine(img, w, h, [x0, y0], [x1, y1]) {
  const length = Math.hypot(x0 - x1, y1 - y0);
  if (!length) return;
  const put = (x, y) => { if (x >= 0 && y >= 0 && x < w && y < h) img[y * w + x] = LINE_GREY; };
  const ox = Math.round(((y1 - y0) * ONE) / length);
  const oy = Math.round(((x0 - x1) * ONE) / length);
  const v = [
    [x0 * ONE + ox, y0 * ONE + oy], [x0 * ONE - ox, y0 * ONE - oy],
    [x1 * ONE - ox, y1 * ONE - oy], [x1 * ONE + ox, y1 * ONE + oy],
  ];
  v.forEach((p, i) => outline(put, v[(i + 3) % 4], p));

  const row = (i) => px(v[i][1] + ONE / 2);
  let start = 0;
  v.forEach((p, i) => { if (p[1] < v[start][1]) start = i; });
  let y = row(start);
  const bottom = Math.min(Math.max(row(0), row(1), row(2), row(3)), h - 1);
  const sides = [1, 3].map((dir) => ({ dir, at: start, end: y, x: -ONE, dx: 0 }));
  let left = 4;
  for (; y <= bottom; y++) {
    for (const s of sides) {
      if (y < s.end) continue;
      let prev = s.at;
      let next = (prev + s.dir) % 4;
      while (left-- > 0) {
        const end = row(next);
        if (end > y) {
          const n = end - y;
          s.end = end;
          s.dx = Math.trunc(((v[next][0] - v[prev][0]) * 2 + n) / (2 * n));
          s.x = v[prev][0];
          s.at = next;
          break;
        }
        prev = next;
        next = (next + s.dir) % 4;
      }
    }
    if (left < 0) break;
    const from = px(Math.min(sides[0].x, sides[1].x) + ONE / 2);
    const to = px(Math.max(sides[0].x, sides[1].x) + ONE / 2);
    for (let x = from; x <= to; x++) put(x, y);
    for (const s of sides) s.x += s.dx;
  }
}
function stamp(img, w, h, [cx, cy], shape, value) {
  for (const [ox, oy] of shape) {
    const x = cx + ox;
    const y = cy + oy;
    if (x >= 0 && y >= 0 && x < w && y < h) img[y * w + x] = value;
  }
}

export function drawSkeleton(img, w, h, hand) {
  const pts = hand.map(({ x, y }) => (x >= 0 && x <= 1 && y >= 0 && y <= 1
    ? [Math.min(Math.floor(x * w), w - 1), Math.min(Math.floor(y * h), h - 1)]
    : null));
  for (const [a, b] of CONNECTIONS) {
    if (pts[a] && pts[b]) drawLine(img, w, h, pts[a], pts[b]);
  }
  for (const p of pts) {
    if (!p) continue;
    stamp(img, w, h, p, RING, LINE_GREY);
    stamp(img, w, h, p, DOT, DOT_GREY);
  }
}

// For each output pixel: which source pixels contribute, and how much.
function resizeTable(src, dst, shrinkBoth) {
  const scale = src / dst;
  const table = [];
  for (let d = 0; d < dst; d++) {
    const parts = [];
    if (shrinkBoth) {
      const from = d * scale;
      const to = from + scale;
      const cell = Math.min(scale, src - from);
      const last = Math.min(Math.floor(to), src - 1);
      const first = Math.min(Math.ceil(from), last);
      if (first - from > 1e-3) parts.push([first - 1, (first - from) / cell]);
      for (let s = first; s < last; s++) parts.push([s, 1 / cell]);
      if (to - last > 1e-3) parts.push([last, Math.min(to - last, 1, cell) / cell]);
    } else {
      const s = Math.floor(d * scale);
      let f = (d + 1) - (s + 1) / scale;
      f = f <= 0 ? 0 : f - Math.floor(f);
      parts.push([Math.min(s, src - 1), 1 - f], [Math.min(s + 1, src - 1), f]);
    }
    table.push(parts);
  }
  return table;
}

export function resizeArea(src, sw, sh, size) {
  const shrinkBoth = sw >= size && sh >= size;
  const xs = resizeTable(sw, size, shrinkBoth);
  const ys = resizeTable(sh, size, shrinkBoth);
  const rows = new Float64Array(size * sh);
  for (let y = 0; y < sh; y++) {
    for (let d = 0; d < size; d++) {
      let sum = 0;
      for (const [s, k] of xs[d]) sum += src[y * sw + s] * k;
      rows[y * size + d] = sum;
    }
  }
  const out = new Uint8Array(size * size);
  for (let d = 0; d < size; d++) {
    for (let x = 0; x < size; x++) {
      let sum = 0;
      for (const [s, k] of ys[d]) sum += rows[s * size + x] * k;
      out[d * size + x] = Math.max(0, Math.min(255, Math.round(sum)));
    }
  }
  return out;
}

// hands: array of 21-point arrays with x and y from 0 to 1.
export function handCrop(rgba, w, h, hands, padding, size) {
  if (!hands.length) return null;
  const grey = toGrey(rgba, w, h);
  for (const hand of hands) drawSkeleton(grey, w, h, hand);
  const xs = hands.flat().map((p) => p.x * w);
  const ys = hands.flat().map((p) => p.y * h);
  const left = Math.trunc(Math.min(...xs)) - padding;
  const top = Math.trunc(Math.min(...ys)) - padding;
  const right = Math.trunc(Math.max(...xs)) + padding;
  const bottom = Math.trunc(Math.max(...ys)) + padding;
  const box = [Math.max(0, left), Math.max(0, top), Math.min(w, right), Math.min(h, bottom)];
  if (box[2] <= box[0] || box[3] <= box[1]) return null;
  const cw = right - left;
  const ch = bottom - top;
  const crop = new Uint8Array(cw * ch); // parts outside the frame stay black
  for (let y = box[1]; y < box[3]; y++) {
    crop.set(grey.subarray(y * w + box[0], y * w + box[2]), (y - top) * cw + box[0] - left);
  }
  return { image: resizeArea(crop, cw, ch, size), box };
}
