// Stepping through a list of doubtful beads and judging each one.

import { $, changed, notify, onChange, state } from "./core.js";
import { act, goTo, heading } from "./frames.js";
import { centreOn } from "./view.js";

const ACROSS = 320; // image pixels shown around a point, enough to compare it with other beads

export async function showPoint(position) {
  const point = state.set.points[position];
  if (!point) return;
  state.point = position;
  // After an undo in another frame, the page is already on its way there but hasn't arrived.
  if (heading() !== point.frame || state.index !== point.frame) await goTo(point.frame);
  // The user may have moved on while the frame loaded.
  if (state.point === position && state.index === point.frame) {
    centreOn(point.x, point.y, ACROSS);
    state.selected = new Set();
  }
  changed();
}

/** The next point without a judgement, looking past the end and round to the start. */
function nextUnjudged(from) {
  const { points } = state.set;
  for (let ahead = 0; ahead < points.length; ahead++) {
    const position = (from + ahead) % points.length;
    if (!points[position].judgement) return position;
  }
  return -1;
}

export function startPoints() {
  const position = nextUnjudged(0);
  return showPoint(Math.max(0, position));
}

export const stepPoint = (by) => showPoint(state.point + by);

let judging = false;

export async function judge(judgement) {
  const position = state.point;
  const point = state.set?.points[position];
  // A second key press must not judge the next point before the user has seen it.
  if (!point || judging || state.loading || point.frame !== state.index) return;
  judging = true;
  try {
    const answer = await act({ type: "judge", point: point.key, judgement });
    if (!answer) return;
    const next = nextUnjudged(position + 1);
    if (next < 0) notify("Every point is judged.");
    else await showPoint(next);
  } finally {
    judging = false;
  }
}

/** After an undo, go back to the point whose judgement changed. */
export async function followUndo(undo) {
  const before = state.set.points.map(({ judgement }) => judgement);
  await undo();
  if (state.point === null) return;
  const position = state.set.points.findIndex(({ judgement }, i) => judgement !== before[i]);
  if (position >= 0) await showPoint(position);
}

onChange(() => {
  const points = state.set?.points ?? [];
  $("point-panel").hidden = !points.length;
  if (!points.length) return;
  const judged = points.filter(({ judgement }) => judgement).length;
  const point = points[state.point];
  $("point-start").hidden = Boolean(point);
  $("point-start").textContent = judged ? "Continue" : "Start";
  $("point-controls").hidden = !point;
  let text = `${judged} of ${points.length} judged.`;
  if (point) {
    text = `Point ${state.point + 1} of ${points.length}${point.kind && `, ${point.kind}`}. ${text}`;
    const there = state.frame?.labels.some(
      ([, x, y]) => Math.hypot(x - point.x, y - point.y) <= state.set.same_bead,
    );
    if (point.frame === state.index && !there && point.judgement !== "not a bead") text += " No label here.";
  }
  $("point-text").textContent = text;
  for (const button of document.querySelectorAll("[data-judgement]")) {
    button.setAttribute("aria-pressed", point?.judgement === button.dataset.judgement);
    button.disabled = !point || state.loading || state.offline;
  }
  $("point-previous").disabled = !state.point;
  $("point-next").disabled = state.point === points.length - 1;
});

for (const button of document.querySelectorAll("[data-judgement]")) {
  button.addEventListener("click", () => judge(button.dataset.judgement));
}
$("point-start").addEventListener("click", startPoints);
$("point-previous").addEventListener("click", () => stepPoint(-1));
$("point-next").addEventListener("click", () => stepPoint(1));
$("point-stop").addEventListener("click", () => {
  state.point = null;
  changed();
});
