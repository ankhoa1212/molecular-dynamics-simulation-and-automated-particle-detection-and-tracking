// The slider under the picture: every frame of the set, with marks for the frames to check and the
// work done.

import { $, changed, onChange, state, toCheck } from "./core.js";
import { checkEvery, goTo, heading } from "./frames.js";

const slider = $("time");
const marks = $("marks");
const THUMB = 16; // the slider's knob, which stops half its width before each end
const COLOURS = { Problem: "#ff8f7d", Done: "#7ddc9a", Edited: "#ffd23f", "To check": "#ececea" };
const STEPS = [1, 2, 5, 10, 20, 50, 100];
const ENDINGS = { one: "st", two: "nd", few: "rd", other: "th" };
const ordinal = new Intl.PluralRules("en", { type: "ordinal" });

const stateOf = ({ error, reviewed, edited }) =>
  error ? "Problem" : reviewed ? "Done" : edited ? "Edited" : "";

/** Whether a frame stands out as one to check. If all of them are, none does. */
const standsOut = (index) => state.every > 1 && toCheck(index);

function describe(index) {
  const frame = state.set.frames[index];
  const waiting = standsOut(index) && !frame.reviewed;
  return [frame.name, stateOf(frame), waiting && "To check"].filter(Boolean).join(", ");
}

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
    const kind = stateOf(frame) || (standsOut(index) && "To check");
    if (!kind) return;
    // The frames to check are taller, whatever was already done in them.
    const top = state.every === 1 || standsOut(index) ? 0 : marks.clientHeight / 2;
    context.fillStyle = COLOURS[kind];
    context.fillRect(THUMB / 2 + index * step - size / 2, top, size, marks.clientHeight - top);
  });
}

/** Fill the list of frames to check: every one, every 2nd and so on. */
function offerSteps() {
  const { frames, check_every: usual } = state.set;
  const steps = new Set([...STEPS.filter((step) => step === 1 || step < frames.length), usual, state.every]);
  const options = [...steps].sort((a, b) => a - b).map((step) => {
    const text = step === 1 ? "Every frame" : `Every ${step}${ENDINGS[ordinal.select(step)]} frame`;
    return new Option(text, step, false, step === state.every);
  });
  const now = [...$("every").options].map(({ value }) => value).join();
  // Replacing the choices would close the list while the user has it open.
  if (options.map(({ value }) => value).join() !== now) $("every").replaceChildren(...options);
  $("every").value = state.every;
}

onChange(() => {
  if (!state.set) return;
  const { frames } = state.set;
  const index = Math.max(0, heading());
  slider.max = frames.length - 1;
  slider.value = index;
  slider.disabled = frames.length < 2;
  slider.setAttribute("aria-valuetext", describe(index));
  const chosen = frames.filter((_, i) => toCheck(i));
  const done = chosen.filter(({ reviewed }) => reviewed).length;
  $("progress").textContent = `${done} of ${chosen.length} done`;
  offerSteps();
  drawMarks();
});

$("every").addEventListener("change", ({ target }) => {
  checkEvery(Number(target.value));
  target.blur(); // so that the arrow keys change frames again
});

slider.addEventListener("input", () => goTo(Number(slider.value)));

slider.addEventListener("pointermove", (event) => {
  const { frames } = state.set;
  const { left, width } = slider.getBoundingClientRect();
  const share = (event.clientX - left - THUMB / 2) / (width - THUMB);
  const index = Math.round(Math.min(1, Math.max(0, share)) * (frames.length - 1));
  $("hint").textContent = describe(index);
  $("hint").style.left = `${THUMB / 2 + (index / Math.max(1, frames.length - 1)) * (width - THUMB)}px`;
  $("hint").hidden = false;
});
for (const end of ["pointerleave", "pointercancel"]) {
  slider.addEventListener(end, () => ($("hint").hidden = true));
}

new ResizeObserver(changed).observe(marks);
