// The mouse: adding, selecting, moving and resizing particles, and cutting patches.

import { $, changed, currentDoubt, dragging, editable, notify, onChange, sizeOf, state } from "./core.js";
import { pickDoubt } from "./doubts.js";
import { act, crop } from "./frames.js";
import { HANDLE, canvas, handles, pan, toImage, zoom } from "./view.js";

const CLICK = 5; // a press that moves less than this many screen pixels is a click

/** The particle whose center is closest to an image position, if the position is on that particle. */
function particleAt(x, y) {
  let best = null;
  let least = Infinity;
  for (const label of state.frame.labels) {
    const distance = Math.hypot(label[1] - x, label[2] - y);
    const reach = Math.max(10 / state.view.scale, Math.min(...sizeOf(label)) / 2);
    if (distance <= reach && distance < least) [best, least] = [label, distance];
  }
  return best;
}

/** In Add, the selected particle that a drag from this image position would move. */
function grabbedAt(x, y) {
  if (state.tool !== "add" || !editable()) return null;
  // Only the middle counts, so that a box for the particle next to it can still be drawn.
  let least = Math.max(state.set.box_size / 4, CLICK / state.view.scale);
  let best = null;
  for (const label of state.frame.labels) {
    const distance = Math.hypot(label[1] - x, label[2] - y);
    if (state.selected.has(label[0]) && distance <= least) [best, least] = [label, distance];
  }
  return best;
}

function start(event) {
  const x = event.offsetX;
  const y = event.offsetY;
  if (event.button === 1 || event.button === 2) return { kind: "pan", x, y };
  if (event.button !== 0 || !editable()) return null;
  const [ix, iy] = toImage(x, y);
  const press = { x, y, x0: ix, y0: iy, x1: ix, y1: iy, shift: event.shiftKey, moved: false };
  if (state.tool === "crop") return { ...press, kind: "crop" };
  if (event.shiftKey) return { ...press, kind: "rectangle" };
  if (state.tool === "add") {
    const grabbed = grabbedAt(ix, iy);
    if (grabbed) return { ...press, ...move(grabbed[0]), adding: true };
    return { ...press, kind: "box" };
  }
  const handle = handles().find((h) => Math.max(Math.abs(h.x - x), Math.abs(h.y - y)) <= HANDLE);
  if (handle) {
    const [id, cx, cy] = handle.label;
    const [w, h] = sizeOf(handle.label);
    const far = [cx - (handle.sx * w) / 2, cy - (handle.sy * h) / 2];
    return { ...press, kind: "corner", id, far, handle, x: cx, y: cy, w, h, px: x, py: y };
  }
  const particle = particleAt(ix, iy);
  if (!particle) return { ...press, kind: "rectangle" };
  return { ...press, ...move(particle[0]) };
}

/** A drag of a particle, along with the rest of the selection if it is part of that. */
function move(particle) {
  // Kept in the drag, because the answer to an earlier edit may still change the selection.
  const ids = new Set(state.selected.has(particle) ? state.selected : [particle]);
  return { kind: "move", ids, dx: 0, dy: 0 };
}

function follow(drag, event) {
  const [ix, iy] = toImage(event.offsetX, event.offsetY);
  const [px, py] = [drag.px ?? drag.x, drag.py ?? drag.y];
  if (!drag.moved) {
    drag.moved = Math.hypot(event.offsetX - px, event.offsetY - py) >= CLICK;
    if (!drag.moved) return;
    if (drag.kind === "move") state.selected = new Set(drag.ids);
  }
  drag.x1 = ix;
  drag.y1 = iy;
  if (drag.kind === "crop") {
    const side = Math.max(Math.abs(ix - drag.x0), Math.abs(iy - drag.y0));
    drag.x1 = drag.x0 + side * (ix < drag.x0 ? -1 : 1);
    drag.y1 = drag.y0 + side * (iy < drag.y0 ? -1 : 1);
  } else if (drag.kind === "move") {
    drag.dx = ix - drag.x0;
    drag.dy = iy - drag.y0;
  } else if (drag.kind === "corner") {
    // The opposite corner stays where it is, and the box can't turn inside out.
    const [fx, fy] = drag.far;
    drag.w = Math.max(2, (ix - fx) * drag.handle.sx);
    drag.h = Math.max(2, (iy - fy) * drag.handle.sy);
    drag.x = fx + (drag.handle.sx * drag.w) / 2;
    drag.y = fy + (drag.handle.sy * drag.h) / 2;
  }
}

async function addParticle(x, y, w, h) {
  const { width, height } = state.image;
  if (x < 0 || y < 0 || x > width || y > height) return;
  const before = state.frame.labels.length;
  const answer = await act({ type: "add", x, y, w, h });
  if (answer && answer.labels.length === before) notify("There is already a particle here, so it was selected.");
}

/** Do what the finished press means. The drag stays on screen until the server has answered. */
async function finish(drag) {
  const { x0, y0, x1, y1, moved } = drag;
  const middle = [(x0 + x1) / 2, (y0 + y1) / 2];
  if (!moved && drag.kind !== "crop") pickDoubt(x0, y0);
  if (drag.kind === "box" || (drag.adding && !moved)) {
    const own = state.ownSize ? Number($("own-size").value) || undefined : undefined;
    if (!moved) await addParticle(x0, y0, own, own);
    else await addParticle(...middle, Math.max(2, Math.abs(x1 - x0)), Math.max(2, Math.abs(y1 - y0)));
  } else if (drag.kind === "crop") {
    const side = moved ? Math.abs(x1 - x0) : state.cropSide;
    const [x, y] = moved ? [Math.min(x0, x1), Math.min(y0, y1)] : [x0 - side / 2, y0 - side / 2];
    const answer = await crop("", { x, y, side });
    if (answer) notify(`Saved ${answer.saved}`);
  } else if (drag.kind === "corner") {
    if (moved) await act({ type: "reshape", id: drag.id, x: drag.x, y: drag.y, w: drag.w, h: drag.h });
  } else if (drag.kind === "move" && moved) {
    await act({ type: "move", ids: [...drag.ids], dx: drag.dx, dy: drag.dy });
  } else if (drag.kind === "rectangle" && moved) {
    const [left, right] = [Math.min(x0, x1), Math.max(x0, x1)];
    const [top, bottom] = [Math.min(y0, y1), Math.max(y0, y1)];
    state.selected = new Set(
      state.frame.labels
        .filter(([, x, y]) => x >= left && x <= right && y >= top && y <= bottom)
        .map(([id]) => id),
    );
  } else {
    const particle = particleAt(x0, y0)?.[0];
    if (drag.shift && particle !== undefined) {
      const picked = new Set(state.selected);
      if (!picked.delete(particle)) picked.add(particle);
      state.selected = picked;
    } else if (!drag.shift) state.selected = new Set(particle === undefined ? [] : [particle]);
  }
  if (state.selected.size && !currentDoubt()) state.doubt = null;
}

export function cancelDrag() {
  state.drag = null;
  changed();
}

canvas.addEventListener("pointerdown", (event) => {
  // A finished drag stays on screen until it is saved, but must not hold up the next click.
  if (dragging()) return;
  document.activeElement?.blur(); // so that a key such as Delete acts on the particles
  state.drag = start(event);
  if (state.drag) canvas.setPointerCapture(event.pointerId);
  changed();
});

canvas.addEventListener("pointermove", (event) => {
  const { drag } = state;
  if (drag && !drag.done) {
    if (drag.kind === "pan") {
      pan(event.offsetX - drag.x, event.offsetY - drag.y);
      [drag.x, drag.y] = [event.offsetX, event.offsetY];
    } else follow(drag, event);
  }
  state.pointer = toImage(event.offsetX, event.offsetY);
  changed();
});

canvas.addEventListener("pointerup", async (event) => {
  const { drag } = state;
  if (!drag || drag.done) return;
  if (drag.kind !== "pan") {
    follow(drag, event);
    drag.done = true;
    await finish(drag);
  }
  if (state.drag === drag) cancelDrag();
});

onChange(() => {
  const { drag, pointer } = state;
  const moving = drag?.adding && !drag.done;
  canvas.dataset.grab = Boolean(moving || (!drag && pointer && grabbedAt(...pointer)));
});

canvas.addEventListener("pointercancel", cancelDrag);
canvas.addEventListener("pointerleave", () => {
  state.pointer = null;
  changed();
});
canvas.addEventListener("contextmenu", (event) => event.preventDefault());
canvas.addEventListener(
  "wheel",
  (event) => {
    event.preventDefault();
    if (dragging() && state.drag.kind !== "pan") return;
    // A mouse wheel sends big steps and a touchpad small ones, so follow the distance.
    const distance = event.deltaMode === 1 ? event.deltaY * 33 : event.deltaY;
    zoom(Math.exp(-Math.max(-200, Math.min(200, distance)) * 0.0018), event.offsetX, event.offsetY);
  },
  { passive: false },
);
