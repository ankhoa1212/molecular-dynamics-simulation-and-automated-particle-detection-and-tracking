// Start-up, the panels around the picture, and the keyboard.

import { $, changed, dragging, editable, notify, onChange, request, state } from "./core.js";
import { act, crop, goTo, goToNext, goToNumber, heading, leave, openSet, resolve } from "./frames.js";
import { cancelDrag } from "./edit.js";
import { followUndo, judge, stepDoubt, unjudged } from "./doubts.js";
import { fit, showContrast, zoom } from "./view.js";
import "./crops.js";
import "./timeline.js";

const SHOWS = ["dots", "boxes", "both", "none"];
const KINDS = {
  verified: "Human-verified videos",
  training: "Auto-labelled training videos",
  folder: "Opened from a folder",
};

// Choosing a set

/** The deepest folder that holds all of the given folders. */
function commonFolder(folders) {
  const [first = "", ...rest] = folders;
  const parts = first.split("/");
  while (parts.length && !rest.every((folder) => `${folder}/`.startsWith(`${parts.join("/")}/`))) parts.pop();
  return parts.join("/") || "/";
}

function showHome() {
  const parts = [];
  for (const [kind, title] of Object.entries(KINDS)) {
    const sets = state.sets.filter((set) => set.kind === kind);
    if (!sets.length) continue;
    const heading = document.createElement("h2");
    heading.textContent = title;
    parts.push(heading);
    for (const { id, name, problem, folder, testing_only } of sets) {
      const button = document.createElement("button");
      button.textContent = name;
      button.title = folder ?? "";
      button.disabled = Boolean(problem);
      if (problem) {
        const reason = document.createElement("small");
        reason.textContent = problem;
        button.append(reason);
      } else if (testing_only && kind !== "verified") {
        const note = document.createElement("small");
        note.className = "note";
        note.textContent = "This video is for testing detectors, so it is never exported for training.";
        button.append(note);
      }
      button.addEventListener("click", () => {
        // After a set couldn't be opened, its address is still there and wouldn't change.
        if (location.hash === `#${id}`) route();
        else location.hash = `#${id}`;
      });
      parts.push(button);
    }
  }
  $("set-list").replaceChildren(...parts);
  // Sets opened by path can be anywhere, so they say nothing about the data folder.
  const folders = state.sets.filter(({ kind, folder }) => kind !== "folder" && folder).map(({ folder }) => folder);
  $("data-folder").textContent = commonFolder(folders);
  $("data-note").hidden = !folders.length;
  $("unused").hidden = !state.unused.length;
  $("unused-folders").replaceChildren(...state.unused.map((folder) => {
    const row = document.createElement("li");
    row.textContent = folder;
    return row;
  }));
  $("editor").hidden = true;
  $("home").hidden = false;
  document.title = "Particle labeler";
}

function route() {
  let id;
  let frame;
  try {
    [id, frame] = location.hash.slice(1).split("/").map(decodeURIComponent);
  } catch {
    id = location.hash; // not an address of this page, so there is no such set
  }
  if (state.set?.id !== id || state.opening) return open(id, frame);
  const index = state.set.frames.findIndex(({ name }) => name === frame);
  return index >= 0 && index !== heading() ? goTo(index) : undefined;
}

/** Show the start page, or a set if ``id`` names one. ``again`` keeps how the user looks at it. */
async function open(id, frame, again = false) {
  const latest = leave();
  try {
    const { sets, unused } = await request("/api/sets");
    if (!latest()) return;
    Object.assign(state, { sets, unused });
    if (!id) {
      showHome();
      return;
    }
    const known = state.sets.find((set) => set.id === id);
    if (!known) throw new Error("There is no such label set.");
    $("home").hidden = true;
    $("editor").hidden = false;
    $("set-name").textContent = known.name;
    document.title = `${known.name} - Particle labeler`;
    await openSet(id, frame, latest, again);
    if (latest()) $("corrections").textContent = state.set.corrections;
  } catch (problem) {
    if (!latest()) return;
    leave();
    showHome();
    const message = document.createElement("p");
    message.setAttribute("role", "alert");
    message.textContent = problem.message;
    $("set-list").prepend(message);
  }
}

// Panels

/** Set a field's value, unless the user is typing in it. */
function fill(field, value) {
  if (document.activeElement !== field) field.value = value;
}

const tidy = (value) => String(Math.round(value * 100) / 100);

function renderSelection() {
  const labels = state.frame?.labels.filter(([id]) => state.selected.has(id)) ?? [];
  $("selection-title").textContent = labels.length
    ? `${labels.length.toLocaleString("en")} particle${labels.length > 1 ? "s" : ""} selected`
    : "Nothing selected";
  $("selection-controls").hidden = !labels.length;
  for (const [field, at] of [[$("selected-w"), 3], [$("selected-h"), 4]]) {
    const sizes = new Set(labels.map((label) => tidy(label[at] ?? state.set.box_size)));
    fill(field, sizes.size === 1 ? [...sizes][0] : "");
    field.placeholder = sizes.size > 1 ? "Mixed" : "";
  }
}

function renderContrast() {
  const { image } = state;
  $("contrast-title").textContent = state.changed ? "Contrast: changed" : "Contrast: original";
  $("contrast-title").classList.toggle("warn", state.changed);
  $("contrast-note").hidden = !state.changed;
  $("contrast").textContent = state.changed ? "Back to original" : "Use stronger contrast";
  $("contrast").disabled = !image;
  for (const [name, value] of [["low", state.low], ["high", state.high]]) {
    $(name).disabled = !image;
    if (image) {
      $(name).min = Math.min(image.least, state.low);
      $(name).max = Math.max(image.most, state.high);
    }
    $(name).value = value;
    $(`${name}-value`).textContent = value;
  }
}

function pointerText() {
  const { image, pointer } = state;
  if (!image || !pointer) return "";
  const [x, y] = pointer.map(Math.floor);
  if (x < 0 || y < 0 || x >= image.width || y >= image.height) return "";
  return `x ${x}, y ${y}, value ${image.data[y * image.width + x]}`;
}

onChange(() => {
  $("editor").classList.toggle("opening", state.opening);
  $("undo").disabled = $("redo").disabled = true;
  if (!state.set) return;
  const { frame } = state;
  const can = editable();
  renderSelection();
  renderContrast();

  for (const tool of ["add", "select", "crop"]) {
    $(`tool-${tool}`).setAttribute("aria-pressed", state.tool === tool);
  }
  for (const button of document.querySelectorAll("[data-show]")) {
    button.setAttribute("aria-pressed", state.show === button.dataset.show);
  }
  $("particle-panel").hidden = $("selection-panel").hidden = state.tool === "crop";
  $("default-size").textContent = state.set.box_size;
  $("size-default").checked = !state.ownSize;
  $("size-own").checked = state.ownSize;

  const still = state.opening || state.offline;
  $("undo").disabled = still || (state.tool !== "crop" && !frame?.can_undo);
  $("redo").disabled = still || (state.tool !== "crop" && !frame?.can_redo);
  $("reviewed").disabled = !can;
  $("reviewed").setAttribute("aria-pressed", Boolean(frame?.reviewed));
  $("reviewed").textContent = frame?.reviewed ? "Done" : "Mark as done";
  $("previous").disabled = heading() <= 0;
  $("next").disabled = heading() >= state.set.frames.length - 1;
  for (const id of ["selected-w", "selected-h", "selected-default", "selected-delete"]) $(id).disabled = !can;
  $("center").textContent = state.selected.size ? "Center the selected" : "Center all labels";
  $("center").disabled = !can || !frame.labels.length;
  $("selected-unsure").disabled = !can || state.selected.size !== 1;

  $("frame-name").textContent = frame?.name ?? "";
  fill($("go-to"), frame?.name.match(/\d+$/)?.[0].replace(/^0+(?=\d)/, "") ?? "");
  const count = frame?.labels.length ?? 0;
  $("count").textContent = frame && !frame.error ? `${count.toLocaleString("en")} particle${count === 1 ? "" : "s"}` : "";
  $("pointer").textContent = pointerText();
  $("zoom").textContent = `${Math.round(state.view.scale * 100)}%`;

  $("problem").hidden = !frame?.error;
  $("problem-text").textContent = frame?.error ?? "";
  $("problem-actions").hidden = !frame?.choices?.length;
  $("keep").hidden = !frame?.choices?.includes("keep");
  $("keep").disabled = $("restart").disabled = state.saving > 0;
  $("other-pictures").hidden = state.opening || !state.set.other_pictures;
  $("notes").hidden = !state.set.notes.length;
  $("notes").textContent = state.set.notes.join("\n");

  const [text, kind] = state.offline
    ? [state.failed ? "Not saved: the particle labeler isn't running" : "The particle labeler isn't running", "failed"]
    : state.opening ? ["Loading", "busy"]
    : state.failed ? ["Not saved", "failed"]
    : state.centering ? ["Centering", "busy"]
    : state.saving ? ["Saving", "busy"]
    : state.loading ? ["Loading", "busy"]
    : ["Saved", "saved"];
  $("saved").textContent = text;
  $("saved").dataset.state = kind;
});

// Controls

function useTool(tool) {
  cancelDrag();
  state.tool = tool;
  if (tool === "crop") state.selected = new Set();
  changed();
}

function setShow(show) {
  state.show = show;
  changed();
}

function setOwnSize(own) {
  state.ownSize = own;
  changed();
}

const undoStep = (kind) => (state.tool === "crop" ? stepCrop(kind) : followUndo(kind));

async function stepCrop(kind) {
  const answer = await crop(`/${kind}`, {});
  if (answer) notify(answer.stepped ? `${kind === "undo" ? "Undid" : "Redid"} ${answer.stepped}` : `Nothing to ${kind}.`);
}

function deleteSelected() {
  if (state.selected.size) act({ type: "delete", ids: [...state.selected] });
}

async function center() {
  if (!state.frame?.labels.length || dragging()) return;
  let answer;
  try {
    const saved = act({ type: "center", ids: [...state.selected] });
    state.centering = true; // only now, because it stops every edit, this one too
    answer = await saved;
  } finally {
    state.centering = false;
    changed();
  }
  if (!answer) return;
  const count = (n) => `${n.toLocaleString("en")} label${n === 1 ? "" : "s"}`;
  const moved = answer.centered ? `Moved ${count(answer.centered)} to the center.` : "Nothing had to move.";
  const left = answer.left && ` Left ${count(answer.left)} alone: crowded, doubtful, unsure, unclear or at the edge.`;
  notify(moved + (left || ""));
}

function resizeSelected() {
  const values = [$("selected-w"), $("selected-h")].map(({ value }) => Number(value));
  // With mixed sizes one field is still empty after the first is typed: use it for both.
  const [w, h] = [values[0] || values[1], values[1] || values[0]];
  if (w >= 2 && h >= 2) act({ type: "resize", ids: [...state.selected], w, h });
  else notify("A particle must be at least 2 px wide and high.");
}

async function toggleReviewed() {
  const answer = await act({ type: "review", reviewed: !state.frame?.reviewed });
  const left = unjudged(answer?.doubtful).length;
  if (answer?.reviewed && left) {
    notify(`Marked as done, but ${left} doubtful particle${left > 1 ? "s are" : " is"} not checked yet.`);
  }
}

const click = (id, action) => $(id).addEventListener("click", action);
click("back", () => (location.hash = ""));
for (const tool of ["add", "select", "crop"]) click(`tool-${tool}`, () => useTool(tool));
for (const button of document.querySelectorAll("[data-show]")) {
  button.addEventListener("click", () => setShow(button.dataset.show));
}
click("undo", () => undoStep("undo"));
click("redo", () => undoStep("redo"));
click("previous", () => goTo(heading() - 1));
click("next", () => goTo(heading() + 1));
click("next-to-do", goToNext);
click("reviewed", toggleReviewed);
click("keep", () => resolve(true));
click("restart", () => resolve(false));
click("selected-delete", deleteSelected);
click("center", center);
click("selected-unsure", () => judge("unsure"));
click("selected-default", () => act({ type: "resize", ids: [...state.selected], w: null, h: null }));
click("size-default", () => setOwnSize(false));
click("size-own", () => setOwnSize(true));
click("zoom-in", () => zoom(1.25));
click("zoom-out", () => zoom(0.8));
click("fit", fit);
click("contrast", () => showContrast(!state.changed));
click("help-button", () => $("help").showModal());
$("own-size").addEventListener("focus", () => setOwnSize(true));
$("selected-w").addEventListener("change", resizeSelected);
$("selected-h").addEventListener("change", resizeSelected);
$("go-to").addEventListener("change", (event) => goToNumber(event.target.value));
for (const name of ["low", "high"]) {
  $(name).addEventListener("input", (event) => {
    const range = { low: state.low, high: state.high, [name]: Number(event.target.value) };
    if (name === "low") range.low = Math.min(range.low, range.high - 1);
    else range.high = Math.max(range.high, range.low + 1);
    state.contrast = range;
    showContrast(true);
  });
}

const KEYS = {
  ArrowLeft: () => goTo(heading() - 1),
  ArrowRight: () => goTo(heading() + 1),
  n: goToNext,
  m: toggleReviewed,
  e: () => useTool(state.tool === "add" ? "select" : "add"),
  c: () => useTool(state.tool === "crop" ? "add" : "crop"),
  f: () => setOwnSize(!state.ownSize),
  y: () => setShow(SHOWS[(SHOWS.indexOf(state.show) + 1) % SHOWS.length]),
  r: fit,
  o: () => showContrast(!state.changed),
  "+": () => zoom(1.25),
  "=": () => zoom(1.25),
  "-": () => zoom(0.8),
  a: center,
  Delete: deleteSelected,
  Backspace: deleteSelected,
  Escape: () => {
    cancelDrag();
    Object.assign(state, { selected: new Set(), doubt: null });
  },
  1: () => judge("bead"),
  2: () => judge("not a bead"),
  3: () => judge("unsure"),
  "[": () => stepDoubt(-1),
  "]": () => stepDoubt(1),
  "?": () => $("help").showModal(),
};

document.addEventListener("keydown", (event) => {
  if ($("editor").hidden || state.opening || document.querySelector("dialog[open]")) return;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  const field = event.target.closest("input");
  const slides = field?.type === "range" && /^(Arrow|Home|End|Page)/.test(key);
  const typing = slides || (field && !["radio", "checkbox", "range"].includes(field.type));
  if (typing && key === "Enter") return field.blur();
  if (typing) return undefined;
  if ((event.ctrlKey || event.metaKey) && !event.altKey && (key === "z" || key === "y")) {
    event.preventDefault();
    return undoStep(key === "y" || event.shiftKey ? "redo" : "undo");
  }
  if (event.ctrlKey || event.metaKey || event.altKey || !KEYS[key]) return undefined;
  event.preventDefault();
  // Holding one of these down must not judge the next particles or switch back and forth.
  if (event.repeat && "123amecfyo".includes(key)) return undefined;
  KEYS[key]();
  return changed();
});

// After a slider was moved with the mouse, the arrow keys go back to changing frames.
document.addEventListener("pointerup", ({ target }) => {
  if (target.type === "range") target.blur();
});

window.addEventListener("hashchange", route);
window.addEventListener("reopen", ({ detail }) => open(state.set.id, detail, true));
window.addEventListener("beforeunload", (event) => {
  if (state.saving) event.preventDefault();
});

window.labeler = state; // for the browser tests, and for a look in the developer tools
route();
