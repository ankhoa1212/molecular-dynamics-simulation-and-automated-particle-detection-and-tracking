// Opening sets, moving between frames, and sending edits, one at a time and in order.

import {
  $, Offline, Refused, changed, editable, fetchOk, framePath, notify, request, setPath, state, toCheck,
} from "./core.js";
import { fit, showContrast } from "./view.js";

const KEPT = 4; // frames of pixels to remember; a raw frame is 14 MB
const pixels = new Map();
let target = null; // the frame to show next
let walking = null; // the loop that loads frames, while it runs
let lastEdit = Promise.resolve();
let keepView = false; // the set was opened again, so the user's zoom and place stay
let choice = 0; // raised when the user goes to another set or the start page
let round = 0; // raised when an edit fails, so that edits waiting behind it are dropped

function loadPixels(index) {
  const path = `${framePath(index)}/pixels`;
  const known = pixels.get(path);
  pixels.delete(path);
  const loading =
    known ??
    (async () => {
      const answer = await fetchOk(path);
      const buffer = await answer.arrayBuffer().catch(() => {
        throw new Offline("The particle labeler stopped while answering.");
      });
      const data = answer.headers.get("X-Bits") === "16" ? new Uint16Array(buffer) : new Uint8Array(buffer);
      let least = Infinity;
      let most = 0;
      // Counting through is several times faster than for...of on 7 million values.
      for (let i = 0; i < data.length; i++) {
        if (data[i] < least) least = data[i];
        if (data[i] > most) most = data[i];
      }
      const [width, height] = ["X-Width", "X-Height"].map((name) => Number(answer.headers.get(name)));
      return { data, width, height, least, most };
    })();
  pixels.set(path, loading); // last in the map means used last
  loading.catch(() => pixels.delete(path));
  for (const old of pixels.keys()) {
    if (pixels.size <= KEPT) break;
    pixels.delete(old);
  }
  return loading;
}

/** Take over the server's view of a frame. */
function accept(answer) {
  const { frame: index } = answer;
  const sameFrame = index === state.index;
  if (sameFrame) {
    state.frame = { ...answer, crops: answer.crops ?? state.frame?.crops ?? [] };
    const there = new Set(answer.labels.map(([id]) => id));
    const wanted = answer.selected?.length ? answer.selected : [...state.selected];
    state.selected = new Set(wanted.filter((id) => there.has(id)));
  }
  Object.assign(state.set.frames[index], {
    reviewed: answer.reviewed,
    edited: answer.edited,
    error: Boolean(answer.error),
  });
  if (!sameFrame && state.frame) {
    // The version and the undo history belong to the whole set.
    const { version, can_undo, can_redo } = answer;
    Object.assign(state.frame, { version, can_undo, can_redo });
  }
  changed();
  return sameFrame;
}

/** Whether the tool was started again since this set was opened. Its files may have changed since. */
const restarted = ({ version }) => version.split(".")[0] !== state.set.version.split(".")[0];

/** Have the set opened again, at the frame the page shows or was about to show. */
function reopen(index) {
  window.dispatchEvent(new CustomEvent("reopen", { detail: state.set.frames[index]?.name }));
}

/** Show a frame. Calling it again before it has loaded only changes where the page ends up. */
export function goTo(index) {
  if (!state.set || state.opening || index < 0 || index >= state.set.frames.length) return walking;
  target = index;
  state.loading = true;
  state.drag = null;
  changed();
  walking ??= walk().finally(() => (walking = null));
  return walking;
}

/** The frame the page shows, or is about to show. */
export const heading = () => target ?? state.index;

async function walk() {
  while (target !== null) {
    await lastEdit;
    const index = target;
    let answer;
    let image;
    try {
      [answer, image] = await Promise.all([
        request(framePath(index)),
        loadPixels(index).catch((problem) => problem),
      ]);
      if (image instanceof Offline) throw image;
    } catch (problem) {
      target = null;
      state.loading = false;
      failed(problem);
      return;
    }
    if (state.opening || restarted(answer)) {
      target = null;
      state.loading = false;
      if (!state.opening) reopen(index);
      return;
    }
    // The picture and its labels change together, never one before the other.
    const first = !state.image;
    if (index !== state.index) Object.assign(state, { selected: new Set(), doubt: null });
    state.index = index;
    state.frame = null;
    state.image = image instanceof Error ? null : image;
    if (image instanceof Error) answer = { ...answer, labels: [], error: answer.error ?? image.message };
    accept(answer);
    if (state.image) {
      showContrast(state.changed);
      if (first && !keepView) fit();
      keepView = false;
    }
    if (target === index) target = null;
    history.replaceState(null, "", `#${state.set.id}/${encodeURIComponent(answer.name)}`);
  }
  state.loading = false;
  changed();
  // Have the pictures ready that the user is most likely to ask for next.
  for (const index of new Set([state.index + 1, nextToDo()])) {
    if (index in state.set.frames && index !== state.index) loadPixels(index).catch(() => {});
  }
}

/** Nothing can be edited until this is answered. */
function askAboutPictures() {
  const dialog = $("pictures");
  dialog.returnValue = ""; // Escape leaves it empty, and means going back
  dialog.showModal();
  dialog.onclose = () => {
    if (dialog.open) return undefined; // an earlier set's question was closed, and this one is still open
    if (dialog.returnValue !== "continue") return (location.hash = "");
    state.unsure = false;
    return changed();
  };
}

/**
 * Stop working on the open set, because the user chose another place. Returns a function that says
 * whether that is still their latest choice.
 */
export function leave() {
  $("pictures").onclose = null; // its question needs no answer any more
  $("pictures").close();
  const mine = ++choice;
  target = null;
  state.opening = true;
  changed();
  return () => mine === choice;
}

const stepKey = (set) => `check-every/${set.id}`;

/** The user's own choice of frames to check in this set, or else the set's. */
function chosenStep(set) {
  const own = Number(localStorage.getItem(stepKey(set)));
  return Number.isInteger(own) && own > 0 ? own : set.check_every;
}

export function checkEvery(step) {
  state.every = step;
  if (step === state.set.check_every) localStorage.removeItem(stepKey(state.set));
  else localStorage.setItem(stepKey(state.set), step);
  changed();
}

/** Open a set after leave(), unless the user chooses something else meanwhile. */
export async function openSet(id, frameName, latest, again = false) {
  await walking;
  await lastEdit;
  const set = await request(`/api/sets/${encodeURIComponent(id)}`);
  if (!latest()) return;
  pixels.clear();
  Object.assign(state, {
    set, index: -1, frame: null, image: null, selected: new Set(), doubt: null, drag: null,
    opening: false, unsure: set.other_pictures, every: chosenStep(set),
  });
  if (!again) Object.assign(state, { failed: false, contrast: null, changed: false });
  keepView = again;
  if (state.unsure) askAboutPictures();
  const named = set.frames.findIndex(({ name }) => name === frameName);
  await goTo(Math.max(0, named));
}

function failed(problem) {
  if (problem instanceof Offline) {
    if (!state.offline) {
      state.offline = true;
      setTimeout(reconnect, 1500);
    }
  } else {
    if (!(problem instanceof Refused)) console.error(problem);
    notify(problem.message);
  }
  changed();
}

async function reconnect() {
  try {
    await request("/api/sets");
  } catch {
    setTimeout(reconnect, 1500);
    return;
  }
  state.offline = false;
  changed();
  if (state.opening) return; // the start page, or another set on its way
  // It stays marked as not saved until something else is, because nobody can tell from here.
  if (state.failed) notify("Connected again. Check your last edit: it may not have been saved.");
  reopen(Math.max(0, heading()));
}

/** Send something that changes files, after everything sent before it. */
function send(job) {
  const { set, opening, offline, loading, unsure } = state;
  if (!set || opening || offline || loading || unsure) return Promise.resolve(null);
  const mine = round;
  state.saving++;
  changed();
  const result = lastEdit.then(async () => {
    try {
      if (mine !== round) return null;
      const answer = await job();
      state.failed = false;
      return answer;
    } catch (problem) {
      round++;
      state.failed = true;
      failed(problem);
      if (problem instanceof Refused && problem.status === 409) {
        notify(`${problem.message} This frame was loaded again, and your last edit was not saved.`);
        state.failed = false;
      }
      // Whatever went wrong, show what is really saved.
      if (problem instanceof Refused) goTo(state.index);
      return null;
    } finally {
      state.saving--;
      changed();
    }
  });
  lastEdit = result;
  return result;
}

/** Make one edit in the current frame. Resolves to the server's answer, or null. */
export function act(action) {
  if (!editable()) return Promise.resolve(null);
  const { index } = state;
  return send(async () => {
    const answer = await request(`${framePath(index)}/act`, { version: state.frame.version, action });
    accept(answer);
    return answer;
  });
}

/**
 * Take back or repeat the last edit, going to the frame it was in. Resolves to the doubtful particle
 * whose judgement changed, if there is one in the frame on screen.
 */
export function step(kind) {
  return send(async () => {
    const answer = await request(`${setPath()}/${kind}`, { version: state.frame.version });
    const before = new Map(state.frame.doubtful?.map(({ key, judgement }) => [key, judgement]));
    if (answer.frame === null) {
      notify(kind === "undo" ? "Nothing to undo." : "Nothing to redo.");
      return null;
    }
    if (!accept(answer)) {
      notify(`The edit was in ${answer.name}.`);
      goTo(answer.frame);
      return null;
    }
    // One that wasn't there before only moved along with its label.
    return answer.doubtful?.find(({ key, judgement }) => before.has(key) && judgement !== before.get(key)) ?? null;
  });
}

/** Save, delete, undo or redo a training patch. */
export function crop(path, body, method) {
  const { index } = state;
  return send(async () => {
    const { version } = state.frame;
    const answer = await request(`${framePath(index)}/crops${path}`, { ...body, version }, method);
    accept(answer);
    return answer;
  });
}

export function resolve(keep) {
  const { index } = state;
  return send(async () => {
    accept(await request(`${framePath(index)}/resolve`, { version: state.frame.version, keep }));
  });
}

/** The next frame to check that isn't done, looking past the end and round to the start. */
function nextToDo() {
  const { frames } = state.set;
  for (let ahead = 1; ahead <= frames.length; ahead++) {
    const index = (heading() + ahead) % frames.length;
    if (toCheck(index) && !frames[index].reviewed) return index;
  }
  return -1;
}

export function goToNext() {
  const index = nextToDo();
  if (index < 0) return notify(state.every === 1 ? "Every frame is done." : "Every frame to check is done.");
  return index === heading() ? notify("This is the last frame to do.") : goTo(index);
}

export function goToNumber(text) {
  const { frames } = state.set;
  const wanted = Number(text);
  // A frame's own number is at the end of its name, such as 275 in frame_00275.
  const index = frames.findIndex(({ name }) => /\d+$/.test(name) && Number(name.match(/\d+$/)[0]) === wanted);
  if (text.trim() === "" || index < 0) notify(`There is no frame ${text.trim()} in this set.`);
  else goTo(index);
  $("go-to").blur();
}
