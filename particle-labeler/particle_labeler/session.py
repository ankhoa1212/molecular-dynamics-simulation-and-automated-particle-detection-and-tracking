"""An open label set: its current labels, its undo history, and saving after every edit."""

from __future__ import annotations

import hashlib
import math
import secrets
import threading
from dataclasses import asdict, dataclass
from itertools import count

import numpy as np

from particle_labeler import labels as edits
from particle_labeler.center import centered
from particle_labeler.crops import Crops
from particle_labeler.doubt import Doubt, doubts, faint, follow
from particle_labeler.errors import ActionError, ConflictError, FrameError
from particle_labeler.labels import Change, Frame, Label
from particle_labeler.sets import OpenSet, SetSpec, open_set
from particle_labeler.store import Saved, Store

# What the page may ask for, and the arguments each edit takes.
EDITS = {
    "move": (edits.move, ("ids", "dx", "dy")),
    "resize": (edits.resize, ("ids", "w", "h")),
    "reshape": (edits.reshape, ("id", "x", "y", "w", "h")),
    "delete": (edits.delete, ("ids",)),
    "review": (edits.review, ("reviewed",)),
}


@dataclass
class Loaded:
    """A frame in memory, with the source labels it started from."""

    frame: Frame
    source: list[Label]
    fingerprint: str | None

    def is_edited(self) -> bool:
        """Whether any label differs from the source."""
        return self.frame.labels != dict(enumerate(self.source))


class Outdated(FrameError):
    """The corrections were made from other source labels or on another picture than those here."""

    def __init__(self, reasons: list[str], can_keep: bool):
        super().__init__(" ".join(reasons))
        self.choices = ["keep", "restart"] if can_keep else ["restart"]


def listed(names: list[str]) -> str:
    """The first few of ``names``, and how many more there are."""
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return ", ".join(names[:3]) + more


def check_every(frames: int) -> int:
    """The step that picks at most 30 of so many frames, as a round number."""
    steps = (digit * 10**zeros for zeros in count() for digit in (1, 2, 5))
    return next(step for step in steps if frames <= 30 * step)


def _fingerprint(pixels: np.ndarray) -> str:
    """Tells pictures apart by their pixels, so a copy saved again without loss is the same."""
    digest = hashlib.sha256(f"{pixels.shape} {pixels.dtype.name}".encode())
    digest.update(np.ascontiguousarray(pixels))
    return digest.hexdigest()


class Session:
    """One set, open for labelling. Safe to use from several threads."""

    def __init__(self, spec: SetSpec):
        self.set: OpenSet = open_set(spec)
        self.spec = spec
        self.store = Store(spec.corrections)
        self.crops = Crops(self.set.frames.crops_dir(spec.corrections / "crops"))
        self.lock = threading.RLock()
        self._pictures: dict[int, str] = {}  # fingerprints of the frames read so far
        # For the same frames, the fingerprint of their source labels and which of those are faint.
        self._faint: dict[int, tuple[str | None, frozenset[int]]] = {}
        self._shown: dict[int, tuple] = {}  # state of the label files when a frame was last shown
        self._done: list[tuple[int, Change]] = []
        self._undone: list[tuple[int, Change]] = []
        self._token, self._count = secrets.token_hex(4), 0

    @property
    def version(self) -> str:
        """Changes with every edit. A page must name the version its labels came from."""
        return f"{self._token}.{self._count}"

    def check(self, version) -> None:
        """Refuse an edit made on labels that have since changed."""
        if version != self.version:
            raise ConflictError("The labels changed in another tab.")

    def _changed_outside(self, index: int, loaded: Loaded) -> bool:
        """Whether the label files of a frame just loaded differ from what was last shown.

        Label numbers may then mean other particles, so its undo steps go and pages must load it
        again.
        """
        now = (loaded.fingerprint, self.store.seen(self.set.frames.name(index)))
        changed = self._shown.get(index, now) != now
        self._shown[index] = now
        if changed:
            self._forget_steps(index)
        return changed

    def _forget_steps(self, index: int) -> None:
        self._done = [step for step in self._done if step[0] != index]
        self._undone = [step for step in self._undone if step[0] != index]
        self._count += 1

    def _load_to_edit(self, index: int) -> Loaded:
        loaded = self.load(index)
        if self._changed_outside(index, loaded):
            name = self.set.frames.name(index)
            raise ConflictError(f"The label files of {name} were changed outside this page.")
        return loaded

    def _index(self, index: int) -> int:
        if not 0 <= index < len(self.set.frames):
            raise ActionError(f"There is no frame {index}.")
        return index

    def _source(self, index: int) -> tuple[tuple[int, int], list[Label], str | None]:
        size = self.set.frames.size(index)
        labels, fingerprint = self.set.labels.load(index, self.set.frames.name(index), size)
        return size, labels, fingerprint

    def load(self, index: int) -> Loaded:
        """Frame ``index`` with its corrections. Refused if any part of it can't be read."""
        name = self.set.frames.name(self._index(index))
        size, source, fingerprint = self._source(index)
        saved = self.store.load(name)
        if saved is None:
            return Loaded(Frame.from_source(size, source), source, fingerprint)
        problem = self._outdated(index, saved, size, fingerprint)
        if problem:
            raise problem
        return Loaded(saved.frame, source, fingerprint)

    def _picture(self, index: int) -> str:
        """The fingerprint of frame ``index`` as it is on this PC."""
        if index not in self._pictures:
            self.read_pixels(index)
        return self._pictures[index]

    def _outdated(self, index: int, saved: Saved, size, fingerprint) -> Outdated | None:
        """Why corrections may not fit the source labels and the picture on this PC."""
        name, reasons = self.set.frames.name(index), []
        if saved.source != fingerprint:
            reasons.append(f"The source labels of {name} changed after it was corrected.")
        same_size = saved.frame.size == size
        if not same_size:
            width, height = saved.frame.size
            reasons.append(
                f"{name} was corrected on a picture of another size, {width} x {height} px, "
                "so the corrections can't be used here."
            )
        elif saved.picture and saved.picture != self._picture(index):
            reasons.append(
                f"{name} was corrected on a different picture, so its particles may be in the wrong "
                "places here."
            )
        return Outdated(reasons, can_keep=same_size) if reasons else None

    def _save(self, index: int, loaded: Loaded) -> None:
        name, picture = self.set.frames.name(index), self._picture(index)
        self.store.save(name, loaded.frame, loaded.fingerprint, picture, loaded.is_edited())

    def _change(self, index: int, loaded: Loaded, change: Change) -> Loaded:
        """Make a change and save it. If saving fails, nothing has changed."""
        after = Loaded(edits.apply(loaded.frame, change), loaded.source, loaded.fingerprint)
        self._save(index, after)
        self._shown[index] = (after.fingerprint, self.store.seen(self.set.frames.name(index)))
        self._count += 1
        return after

    def act(self, index: int, version, action: dict) -> dict:
        """Make one edit, save it and remember it for undo. Returns what the page must redraw."""
        with self.lock:
            self.check(version)
            loaded = self._load_to_edit(index)
            change, told = self._plan(index, loaded, action)
            if change:
                loaded = self._change(index, loaded, change)
                self._done.append((index, change))
                self._undone.clear()
            return {**self.describe(index, loaded), **told}

    def _plan(self, index: int, loaded: Loaded, action: dict) -> tuple[Change, dict]:
        """The change that an edit makes, and what to tell the page about it."""
        frame, kind = loaded.frame, action.get("type")
        if kind == "add":
            x, y, w, h = (action.get(name) for name in "xywh")
            change = edits.add(frame, x, y, w, h)
            # A second click on the same particle selects it instead of labelling it twice.
            there = edits.nearest(frame, x, y, self.spec.same_particle)
            if there is not None:
                return Change(), {"selected": [there]}
            return change, {"selected": list(change.labels)}
        if kind == "judge":
            label, judgement = action.get("id"), action.get("judgement")
            doubt = self._doubt(index, loaded, action.get("doubt"), label)
            at, near = (doubt.x, doubt.y), self.spec.same_particle
            return edits.judge(frame, doubt.key, at, judgement, loaded.source, near, label), {}
        if kind == "center":
            return self._center(index, loaded, action.get("ids"))
        if kind not in EDITS:
            raise ActionError("Unknown edit.")
        edit, names = EDITS[kind]
        change = edit(frame, *(action.get(name) for name in names))
        change = follow(frame, change, self.spec.same_particle)
        there = [key for key, (_, after) in change.labels.items() if after is not None]
        return change, {"selected": there}

    def _center(self, index: int, loaded: Loaded, ids) -> tuple[Change, dict]:
        """Put labels on the center of their particle: those in ``ids``, or all if it is empty."""
        labels = loaded.frame.labels
        if not isinstance(ids, list) or any(key not in labels for key in ids):
            raise ActionError("A selected particle is no longer in this frame.")
        ids = ids or [*labels]
        # What isn't a particle has no center, and moving it would make it look checked.
        doubted = [
            (doubt.x, doubt.y)
            for doubt in self._doubts(index, loaded) or []
            if doubt.judgement in (None, "unsure")
        ]
        near = self.spec.same_particle
        sure = [
            k for k in ids if all(math.dist((labels[k].x, labels[k].y), d) > near for d in doubted)
        ]
        places = centered(self.read_pixels(index), labels, sure, self.spec.box_size)
        change = follow(loaded.frame, edits.place(loaded.frame, places), near)
        return change, {"centered": len(change.labels), "left": len(ids) - len(places)}

    def _doubts(self, index: int, loaded: Loaded) -> list[Doubt] | None:
        """The doubtful particles of a frame, or ``None`` if there is nothing to check them with."""
        if not loaded.source and not loaded.frame.judgements:
            return None
        if self._faint.get(index, ("",))[0] != loaded.fingerprint:
            try:
                self.read_pixels(index)
            except FrameError:
                return None  # the page says so itself when it asks for the picture
        fingerprint, ids = self._faint.get(index, (None, frozenset()))
        if fingerprint != loaded.fingerprint:  # the label file changed while the picture was read
            ids = frozenset()
        return doubts(loaded.frame, loaded.source, ids, self.spec.same_particle)

    def _doubt(self, index: int, loaded: Loaded, key, label) -> Doubt:
        """The doubtful particle that ``key`` names, or any particle by its ``label`` number."""
        found, frame = self._doubts(index, loaded) or [], loaded.frame
        if label is None:
            for doubt in found:
                if doubt.key == key:
                    return doubt
        elif isinstance(label, int) and label in frame.labels:
            particle, near = frame.labels[label], self.spec.same_particle

            def away(doubt: Doubt) -> float:
                return math.dist((particle.x, particle.y), (doubt.x, doubt.y))

            # A doubt beside this label may be about another label that is closer to it.
            own = [
                doubt
                for doubt in found
                if away(doubt) <= near and edits.nearest(frame, doubt.x, doubt.y, near) == label
            ]
            return min(own, key=away, default=Doubt(particle.x, particle.y))
        raise ActionError("That particle is no longer in this frame.")

    def undo(self, version) -> int | None:
        """Take back the last edit in this set. Returns its frame, or ``None``."""
        return self._step(version, self._done, self._undone, forward=False)

    def redo(self, version) -> int | None:
        """Repeat the last undone edit. Returns its frame, or ``None``."""
        return self._step(version, self._undone, self._done, forward=True)

    def _step(self, version, source: list, target: list, forward: bool) -> int | None:
        with self.lock:
            self.check(version)
            if not source:
                return None
            index, change = source[-1]
            loaded = self._load_to_edit(index)
            self._change(index, loaded, change if forward else change.inverse())
            target.append(source.pop())
            return index

    def resolve(self, index: int, version, keep: bool) -> None:
        """Keep corrections that may not fit any more, or start again from the source labels."""
        with self.lock:
            self.check(version)
            name = self.set.frames.name(self._index(index))
            size, source, fingerprint = self._source(index)
            saved = self.store.load(name)
            problem = saved and self._outdated(index, saved, size, fingerprint)
            if not problem:
                raise ActionError("This frame's corrections still fit it.")
            if not keep:
                self.store.set_aside(name)
            elif "keep" in problem.choices:
                self._save(index, Loaded(saved.frame, source, fingerprint))
            else:
                raise problem
            self._shown.pop(index, None)
            self._forget_steps(index)  # they may no longer fit

    def describe(self, index: int, loaded: Loaded | None = None) -> dict:
        """Everything the page needs to draw frame ``index``, or the reason it can't be edited.

        Pass ``loaded`` if the frame was just read or saved, to avoid reading it again.
        """
        with self.lock:
            index, error = self._index(index), None
            try:
                loaded = loaded or self.load(index)
                self._changed_outside(index, loaded)
            except FrameError as exc:
                error = exc
            answer = {
                "frame": index,
                "name": self.set.frames.name(index),
                "version": self.version,
                "can_undo": bool(self._done),
                "can_redo": bool(self._undone),
                "labels": [],
                "reviewed": False,
                "edited": False,
                "doubtful": None,
                "error": None,
                "choices": [],
            }
            if error:
                answer.update(error=str(error), choices=getattr(error, "choices", []))
                return answer
            frame, found = loaded.frame, self._doubts(index, loaded)
            answer.update(
                labels=[[key, b.x, b.y, b.w, b.h] for key, b in frame.labels.items()],
                reviewed=frame.reviewed,
                edited=loaded.is_edited(),
                doubtful=found and [{"key": doubt.key, **asdict(doubt)} for doubt in found],
            )
            return answer

    def _made_elsewhere(self, summaries: dict[int, dict]) -> bool:
        """Whether corrections were made on other pictures, from a look at three of them."""
        known = [i for i, summary in summaries.items() if summary.get("picture")] or [*summaries]
        for index in sorted({known[0], known[len(known) // 2], known[-1]}) if known else ():
            summary = summaries[index]
            try:
                if tuple(summary["size"]) != self.set.frames.size(index):
                    return True
                if summary.get("picture") not in (None, self._picture(index)):
                    return True
            except FrameError:
                pass  # the frame says so itself when it is opened
        return False

    def unmatched(self) -> list[str]:
        """The names of corrected frames that this set doesn't have on this PC."""
        here = {self.set.frames.name(index) for index in range(len(self.set.frames))}
        return [name for name in self.store.names() if name not in here]

    def _notes(self) -> list[str]:
        """What is missing here, for the person labelling."""
        notes, unmatched = [], self.unmatched()
        if unmatched:
            notes.append(f"Corrected, but not in this set on this PC: {listed(unmatched)}.")
        return notes

    def overview(self) -> dict:
        """The set's frames, their progress, and how many of them to check."""
        with self.lock:
            frames, summaries = [], {}
            for index in range(len(self.set.frames)):
                name = self.set.frames.name(index)
                state = {"name": name, "reviewed": False, "edited": False, "error": False}
                try:
                    summary = self.store.summary(name)
                except FrameError:
                    state["error"] = True
                else:
                    if summary:
                        state.update(reviewed=summary["reviewed"], edited=summary["edited"])
                        summaries[index] = summary
                frames.append(state)
            return {
                "id": self.spec.id,
                "box_size": self.spec.box_size,
                "corrections": str(self.spec.corrections),
                "version": self.version,
                "frames": frames,
                "check_every": self.spec.check_every or check_every(len(frames)),
                "other_pictures": self._made_elsewhere(summaries),
                "notes": self._notes(),
            }

    def read_pixels(self, index: int) -> np.ndarray:
        """Frame ``index`` as stored in its file."""
        pixels = self.set.frames.read(self._index(index))
        self._pictures[index] = _fingerprint(pixels)
        try:
            _, source, fingerprint = self._source(index)
        except FrameError:
            return pixels  # the labels can't be read, and the frame says so when it is opened
        self._faint[index] = (fingerprint, faint(pixels, source, self.spec.box_size))
        return pixels

    def save_crop(self, index: int, version, x, y, side) -> str:
        """Save one training patch of frame ``index`` and return its file name."""
        with self.lock:
            self.check(version)
            pixels = self.read_pixels(index)
            return self.crops.save(self.set.frames.name(index), pixels, x, y, side)

    def delete_crop(self, index: int, version, file) -> None:
        """Delete one training patch of frame ``index``."""
        with self.lock:
            self.check(version)
            self.crops.delete(self.set.frames.name(self._index(index)), file)

    def step_crops(self, step: str, version) -> str | None:
        """Undo or redo the last saved or deleted patch and return its file name."""
        with self.lock:
            self.check(version)
            return self.crops.undo() if step == "undo" else self.crops.redo()
