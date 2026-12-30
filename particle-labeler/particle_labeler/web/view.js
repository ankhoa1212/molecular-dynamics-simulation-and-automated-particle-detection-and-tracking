// The canvas: the frame at the chosen contrast, with its labels on top.

import { $, changed, currentDoubt, editable, onChange, sizeOf, state } from "./core.js";

const canvas = $("canvas");
const context = canvas.getContext("2d", { alpha: false });
const picture = document.createElement("canvas"); // the whole frame in screen greys
const PARTICLE = "#35c8ff";
const PICKED = "#ffd23f";
const DOUBT = "#ff5ad1";
export const HANDLE = 8; // side of a resize handle, in screen pixels

let ratio = 1;
let fitted = true; // keep fitting while the window changes, until the user zooms or pans

export function toImage(x, y) {
  const { view } = state;
  return [(x - view.x) / view.scale, (y - view.y) / view.scale];
}

export function toScreen(x, y) {
  const { view } = state;
  return [x * view.scale + view.x, y * view.scale + view.y];
}

export function fit() {
  if (!state.image) return;
  const { width, height } = state.image;
  const scale = Math.min(canvas.clientWidth / width, canvas.clientHeight / height) * 0.98;
  state.view = {
    scale,
    x: (canvas.clientWidth - width * scale) / 2,
    y: (canvas.clientHeight - height * scale) / 2,
  };
  fitted = true;
  changed();
}

export function zoom(factor, x = canvas.clientWidth / 2, y = canvas.clientHeight / 2) {
  const { view } = state;
  const scale = Math.min(40, Math.max(0.05, view.scale * factor));
  const [ix, iy] = toImage(x, y);
  state.view = { scale, x: x - ix * scale, y: y - iy * scale };
  fitted = false;
  changed();
}

export function pan(dx, dy) {
  state.view = { ...state.view, x: state.view.x + dx, y: state.view.y + dy };
  fitted = false;
  changed();
}

/** Put an image position in the middle, showing about `across` image pixels around it. */
export function centerOn(x, y, across) {
  const scale = Math.min(canvas.clientWidth, canvas.clientHeight) / across;
  state.view = { scale, x: canvas.clientWidth / 2 - x * scale, y: canvas.clientHeight / 2 - y * scale };
  fitted = false;
  changed();
}

/** The original picture's range: what LodeSTAR crops, training images and detectors use. */
function originalRange({ data, least, most }) {
  return data instanceof Uint8Array ? { low: 0, high: 255 } : { low: least, high: Math.max(least + 1, most) };
}

/** A stronger contrast to start from: leaves out the most extreme 0.3% of values at each end. */
function strongerRange({ data }) {
  const counts = new Uint32Array(65536);
  const step = Math.max(1, Math.floor(data.length / 500000));
  let total = 0;
  for (let i = 0; i < data.length; i += step, total++) counts[data[i]]++;
  const at = (share) => {
    let seen = 0;
    for (let value = 0; value < 65536; value++) {
      seen += counts[value];
      if (seen > total * share) return value;
    }
    return 65535;
  };
  const low = at(0.003);
  return { low, high: Math.max(low + 1, at(0.997)) };
}

/** Show the original picture, or the user's own contrast, which stays the same in every frame. */
export function showContrast(on) {
  state.changed = on;
  if (!state.image) return;
  if (on) state.contrast ??= strongerRange(state.image);
  Object.assign(state, on ? state.contrast : originalRange(state.image));
  paint();
}

/** Turn the frame's values into screen greys. Needed after a new frame or contrast. */
function paint() {
  const { data, width, height } = state.image;
  const shades = new Uint32Array(65536);
  const spread = Math.max(1, state.high - state.low);
  for (let value = 0; value < 65536; value++) {
    const grey = Math.round(Math.min(1, Math.max(0, (value - state.low) / spread)) * 255);
    shades[value] = 0xff000000 | (grey << 16) | (grey << 8) | grey;
  }
  if (picture.width !== width || picture.height !== height) {
    picture.width = width;
    picture.height = height;
  }
  const target = picture.getContext("2d");
  const pixels = target.createImageData(width, height);
  const colours = new Uint32Array(pixels.data.buffer);
  for (let i = 0; i < data.length; i++) colours[i] = shades[data[i]];
  target.putImageData(pixels, 0, 0);
  changed();
}

function drawParticles(labels, colour) {
  const { scale } = state.view;
  const boxes = state.show === "boxes" || state.show === "both";
  const dots = state.show === "dots" || state.show === "both";
  const right = canvas.clientWidth;
  const bottom = canvas.clientHeight;
  const boxPath = new Path2D();
  const dotPath = new Path2D();
  const radius = Math.min(4, Math.max(1.5, scale * 6));
  for (const label of labels) {
    const [x, y] = toScreen(label[1], label[2]);
    const [w, h] = sizeOf(label);
    const halfW = (w * scale) / 2;
    const halfH = (h * scale) / 2;
    if (x + halfW < 0 || y + halfH < 0 || x - halfW > right || y - halfH > bottom) continue;
    if (boxes) boxPath.rect(x - halfW, y - halfH, halfW * 2, halfH * 2);
    if (dots) {
      dotPath.moveTo(x + radius, y);
      dotPath.arc(x, y, radius, 0, Math.PI * 2);
    }
  }
  context.strokeStyle = colour;
  context.lineWidth = scale < 0.5 ? 1 : 1.5;
  context.stroke(boxPath);
  if (radius > 2) {
    context.strokeStyle = "#000a";
    context.lineWidth = 2;
    context.stroke(dotPath);
  }
  context.fillStyle = colour;
  context.fill(dotPath);
}

function outline(x0, y0, x1, y1, colour, dashed = false) {
  const [left, top] = toScreen(Math.min(x0, x1), Math.min(y0, y1));
  const { scale } = state.view;
  context.strokeStyle = colour;
  context.lineWidth = 1.5;
  context.setLineDash(dashed ? [5, 4] : []);
  context.strokeRect(left, top, Math.abs(x1 - x0) * scale, Math.abs(y1 - y0) * scale);
  context.setLineDash([]);
}

/** The labels as they should look now, with a particle that is being dragged at its new place. */
function currentLabels() {
  const { drag, frame } = state;
  if (drag?.kind === "move") {
    return frame.labels.map((label) =>
      drag.ids.has(label[0])
        ? [label[0], label[1] + drag.dx, label[2] + drag.dy, label[3], label[4]]
        : label,
    );
  }
  if (drag?.kind === "corner") {
    return frame.labels.map((label) =>
      label[0] === drag.id ? [drag.id, drag.x, drag.y, drag.w, drag.h] : label,
    );
  }
  return frame.labels;
}

/** The four corners of the selected box, if it can be resized with the mouse. */
export function handles() {
  if (state.tool !== "select" || state.selected.size !== 1 || !editable()) return [];
  if (state.show !== "boxes" && state.show !== "both") return [];
  const label = currentLabels().find(([id]) => state.selected.has(id));
  if (!label) return [];
  const [w, h] = sizeOf(label);
  // On a small box the handles would cover the middle, and a move would become a resize.
  if (Math.min(w, h) * state.view.scale < 5 * HANDLE) return [];
  return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([sx, sy]) => {
    const [x, y] = toScreen(label[1] + (sx * w) / 2, label[2] + (sy * h) / 2);
    return { x, y, sx, sy, label };
  });
}

/** Whether a doubtful particle has a ring: always the current one, and the ones still to judge. */
export function hasRing({ key, judgement }) {
  if (key === state.doubt && currentDoubt()) return true;
  return state.show !== "none" && (!judgement || judgement === "unsure");
}

/** How far a doubtful particle's ring is from its center, in screen pixels. */
export const ringSize = () => Math.max(11, state.set.box_size * 0.85 * state.view.scale);

function drawDoubts() {
  const current = currentDoubt();
  for (const doubt of (state.frame.doubtful ?? []).filter(hasRing)) {
    const [x, y] = toScreen(doubt.x, doubt.y);
    context.beginPath();
    context.arc(x, y, ringSize(), 0, Math.PI * 2);
    context.strokeStyle = DOUBT;
    context.lineWidth = doubt === current ? 3 : 1.5;
    context.setLineDash(doubt.judgement === "unsure" && doubt !== current ? [3, 4] : []);
    context.stroke();
  }
  context.setLineDash([]);
}

function draw() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.fillStyle = "#111";
  context.fillRect(0, 0, width, height);
  canvas.dataset.tool = state.tool;
  canvas.dataset.blocked = !editable();
  if (!state.image) return;
  const { view } = state;
  context.imageSmoothingEnabled = view.scale * ratio < 3; // show real pixels when zoomed in
  context.drawImage(picture, view.x, view.y, state.image.width * view.scale, state.image.height * view.scale);
  if (!state.frame) return;

  const labels = currentLabels();
  if (state.show !== "none") {
    drawParticles(labels.filter(([id]) => !state.selected.has(id)), PARTICLE);
    drawParticles(labels.filter(([id]) => state.selected.has(id)), PICKED);
  }
  for (const { x, y } of handles()) {
    context.fillStyle = PICKED;
    context.fillRect(x - HANDLE / 2, y - HANDLE / 2, HANDLE, HANDLE);
  }
  if (state.tool === "crop") {
    for (const crop of state.frame.crops ?? []) {
      outline(crop.x, crop.y, crop.x + crop.w, crop.y + crop.h, PICKED);
    }
  }
  drawDoubts();
  const { drag } = state;
  if (drag?.kind === "box") outline(drag.x0, drag.y0, drag.x1, drag.y1, PARTICLE);
  if (drag?.kind === "crop") outline(drag.x0, drag.y0, drag.x1, drag.y1, PICKED);
  if (drag?.kind === "rectangle") outline(drag.x0, drag.y0, drag.x1, drag.y1, "#fff", true);
}

new ResizeObserver(() => {
  ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(canvas.clientWidth * ratio);
  canvas.height = Math.round(canvas.clientHeight * ratio);
  if (fitted) fit();
  // Resizing clears the canvas, so draw now and not at the next refresh, which would flash black.
  draw();
}).observe(canvas);

onChange(draw);
export { canvas };
