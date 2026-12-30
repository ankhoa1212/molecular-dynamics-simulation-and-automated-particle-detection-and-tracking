// The doubtful particles of the frame on screen: ringed in the picture, and judged one by one.

import { $, changed, editable, notify, onChange, state } from "./core.js";
import { act, step } from "./frames.js";
import { centreOn, fit, hasRing, ringSize } from "./view.js";

const ACROSS = 320; // image pixels shown around a particle, enough to compare it with others

const doubts = () => state.frame?.doubtful ?? [];
const current = () => doubts().find(({ key }) => key === state.doubt);

export const unjudged = (list) => (list ?? []).filter(({ judgement }) => !judgement);

function show(doubt) {
  Object.assign(state, { doubt: doubt.key, selected: new Set() });
  centreOn(doubt.x, doubt.y, ACROSS);
}

/** The next one without a judgement after a place in the list, or from the top again. */
function nextUnjudged(after) {
  const list = doubts();
  return unjudged([...list.slice(after + 1), ...list.slice(0, after + 1)])[0];
}

/** Go to the next or previous one. The first step goes to one that isn't judged. */
export function stepDoubt(by) {
  const list = doubts();
  if (!list.length || !editable()) return;
  const at = list.indexOf(current());
  show(at < 0 ? nextUnjudged(-1) ?? list[0] : list[(at + by + list.length) % list.length]);
}

/** The particle that a judgement is about: the doubtful one, or any other that is selected. */
function subject() {
  if (current()) return { doubt: state.doubt };
  return state.selected.size === 1 ? { id: [...state.selected][0] } : null;
}

/** Make the ringed particle at an image position the current one, or none if there is none. */
export function pickDoubt(x, y) {
  let least = ringSize() / state.view.scale;
  state.doubt = null;
  for (const doubt of doubts()) {
    const distance = Math.hypot(doubt.x - x, doubt.y - y);
    if (distance <= least && hasRing(doubt)) [state.doubt, least] = [doubt.key, distance];
  }
  changed();
}

let judging = false;

export async function judge(judgement) {
  const { index, doubt } = state;
  const particle = subject();
  // A second key press must not judge the next particle before the user has seen it.
  if (!particle || judging) return;
  judging = true;
  try {
    const answer = await act({ type: "judge", ...particle, judgement });
    if (particle.id !== undefined) return; // not on a walk through the list, so stay here
    // The user may have gone elsewhere while it was saved.
    if (!answer || state.index !== index || state.loading || state.doubt !== doubt) return;
    const next = nextUnjudged(doubts().indexOf(current()));
    if (next) return show(next);
    state.doubt = null;
    fit();
    const then = answer.reviewed ? "" : " Look for particles without a label, then mark the frame as done.";
    notify(`Every doubtful particle here is checked.${then}`);
  } finally {
    judging = false;
  }
}

/** Undo or redo, and show the particle whose judgement that changed. */
export async function followUndo(kind) {
  const doubt = await step(kind);
  if (doubt && !state.loading && doubts().some(({ key }) => key === doubt.key)) show(doubt);
}

onChange(() => {
  const list = doubts();
  const left = unjudged(list).length;
  const doubt = current();
  $("doubt-panel").hidden = !state.frame?.doubtful;
  $("doubt-title").textContent = `${list.length || "No"} doubtful particle${list.length === 1 ? "" : "s"}`;
  let text = "Hardly brighter than the background.";
  if (!list.length) text = "Look for particles without a label, then mark the frame as done.";
  else if (doubt) text = `Number ${list.indexOf(doubt) + 1}. ${left} left to check.`;
  else if (!left) text = "All checked.";
  else if (left < list.length) text += ` ${left} left to check.`;
  $("doubt-text").textContent = text;
  $("doubt-start").hidden = !list.length || Boolean(doubt);
  $("doubt-start").textContent = !left ? "Look again" : left < list.length ? "Continue" : "Check them";
  $("doubt-start").disabled = !editable();
  $("doubt-controls").hidden = !doubt;
  for (const button of document.querySelectorAll("[data-judgement]")) {
    button.setAttribute("aria-pressed", doubt?.judgement === button.dataset.judgement);
    button.disabled = !editable();
  }
});

for (const button of document.querySelectorAll("[data-judgement]")) {
  button.addEventListener("click", () => judge(button.dataset.judgement));
}
$("doubt-start").addEventListener("click", () => stepDoubt(1));
$("doubt-previous").addEventListener("click", () => stepDoubt(-1));
$("doubt-next").addEventListener("click", () => stepDoubt(1));
