// The slider under the picture: every frame of the set, with marks for the work done.

import { $, changed, onChange, state } from "./core.js";
import { goTo, heading } from "./frames.js";

const slider = $("time");
const marks = $("marks");
const THUMB = 16; // the slider's knob, which stops half its width before each end
const COLOURS = { Problem: "#ff8f7d", Done: "#7ddc9a", Edited: "#ffd23f" };

const stateOf = ({ error, reviewed, edited }) =>
  error ? "Problem" : reviewed ? "Done" : edited ? "Edited" : "";

const describe = (frame) => [frame.name, stateOf(frame)].filter(Boolean).join(", ");

function drawMarks() {
  const { frames } = state.set;
  const ratio = window.devicePixelRatio || 1;
  const width = marks.clientWidth;
  marks.width = Math.round(width * ratio);
  marks.height = Math.round(marks.clientHeight * ratio);
  const context = marks.getContext("2d");
  context.scale(ratio, ratio);
  const step = (width - THUMB) / Math.max(1, frames.length - 1);
  // A mark is as wide as its frame's share of the slider, but always wide enough to see.
  const size = Math.min(THUMB, Math.max(2, step));
  frames.forEach((frame, index) => {
    const kind = stateOf(frame);
    if (!kind) return;
    context.fillStyle = COLOURS[kind];
    context.fillRect(THUMB / 2 + index * step - size / 2, 0, size, marks.clientHeight);
  });
}

onChange(() => {
  if (!state.set) return;
  const { frames } = state.set;
  const index = Math.max(0, heading());
  slider.max = frames.length - 1;
  slider.value = index;
  slider.disabled = frames.length < 2;
  slider.setAttribute("aria-valuetext", describe(frames[index]));
  const done = frames.filter(({ reviewed }) => reviewed).length;
  $("progress").textContent = `${done} of ${frames.length} done`;
  drawMarks();
});

slider.addEventListener("input", () => goTo(Number(slider.value)));

slider.addEventListener("pointermove", (event) => {
  const { frames } = state.set;
  const { left, width } = slider.getBoundingClientRect();
  const share = (event.clientX - left - THUMB / 2) / (width - THUMB);
  const index = Math.round(Math.min(1, Math.max(0, share)) * (frames.length - 1));
  $("hint").textContent = describe(frames[index]);
  $("hint").style.left = `${THUMB / 2 + (index / Math.max(1, frames.length - 1)) * (width - THUMB)}px`;
  $("hint").hidden = false;
});
for (const end of ["pointerleave", "pointercancel"]) {
  slider.addEventListener(end, () => ($("hint").hidden = true));
}

new ResizeObserver(changed).observe(marks);
