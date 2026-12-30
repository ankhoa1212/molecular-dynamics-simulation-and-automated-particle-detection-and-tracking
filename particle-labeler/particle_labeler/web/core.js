// What the page knows, and how it talks to the server. The server owns the labels: this copy is
// only for drawing, and is replaced by the server's answer after every edit.

export const state = {
  sets: [],
  unused: [], // folders with corrections that belong to none of the sets
  set: null, // the open set, with its frames
  every: 1, // which frames are to be checked: 10 means every 10th
  index: -1,
  frame: null, // labels, version, error and crops of the frame on screen
  image: null, // its pixels
  opening: false, // another set was chosen and isn't here yet, so the old one takes no more edits
  loading: false,
  offline: false,
  unsure: false, // the set was corrected on other pictures, and the user hasn't chosen to continue
  saving: 0,
  centering: false, // labels are being centered, so a drag now would start from the wrong places
  failed: false, // the last edit was not saved
  tool: "add",
  show: "both",
  ownSize: false,
  cropSide: 64,
  selected: new Set(),
  drag: null, // what the mouse is doing now
  doubt: null, // the key of the doubtful particle that is being judged
  view: { scale: 1, x: 0, y: 0 },
  contrast: null, // the user's own { low, high }, kept while the original is shown
  changed: false, // whether that contrast is on; if not, the original is shown
  low: 0,
  high: 255,
};

export const $ = (id) => document.getElementById(id);

const listeners = [];
let queued = false;

export function onChange(listener) {
  listeners.push(listener);
}

/** Redraw everything before the next screen refresh, once, however often this is called. */
export function changed() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    for (const listener of listeners) listener();
  });
}

let noticeTimer;

export function notify(text) {
  $("notice").textContent = text;
  $("notice").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => ($("notice").hidden = true), 6000);
}

/** The server couldn't be reached. */
export class Offline extends Error {}

/** The server answered, but refused. */
export class Refused extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

export async function fetchOk(path, options) {
  let answer;
  try {
    answer = await fetch(path, options);
  } catch {
    throw new Offline("The particle labeler isn't running.");
  }
  if (answer.ok) return answer;
  const body = await answer.json().catch(() => ({}));
  throw new Refused(body.error ?? `The particle labeler answered with error ${answer.status}.`, answer.status);
}

export async function request(path, body, method = "POST") {
  const options = body && {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const answer = await fetchOk(path, options);
  try {
    return await answer.json();
  } catch {
    throw new Offline("The particle labeler stopped while answering.");
  }
}

export const setPath = () => `/api/sets/${encodeURIComponent(state.set.id)}`;
export const framePath = (index) => `${setPath()}/frames/${index}`;

/** Whether an edit can be made now. */
export function editable() {
  const { frame, image, opening, loading, offline, unsure, centering } = state;
  return Boolean(frame && !frame.error && image && !opening && !loading && !offline && !unsure && !centering);
}

/** Whether the mouse is still doing something, not only waiting for it to be saved. */
export const dragging = () => Boolean(state.drag && !state.drag.done);

/** The doubtful particle to judge, unless the user has selected something else since. */
export function currentDoubt() {
  const doubt = state.frame?.doubtful?.find(({ key }) => key === state.doubt);
  if (!doubt || !state.selected.size) return doubt;
  if (state.selected.size > 1) return undefined;
  const [, x, y] = state.frame.labels.find(([id]) => state.selected.has(id)) ?? [];
  return Math.hypot(doubt.x - x, doubt.y - y) <= state.set.box_size / 4 ? doubt : undefined;
}

/** Whether a frame is one of those to check. */
export const toCheck = (index) => index % state.every === 0;

/** The width and height a label is drawn with. */
export function sizeOf([, , , w, h]) {
  return [w ?? state.set.box_size, h ?? state.set.box_size];
}
