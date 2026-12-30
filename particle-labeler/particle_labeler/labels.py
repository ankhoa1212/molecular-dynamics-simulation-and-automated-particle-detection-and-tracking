"""One frame's labels, and edits that can be undone.

A label is a particle's center in image pixels with an optional size. A label without a size takes
its set's default when it is exported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from particle_labeler.errors import ActionError

MIN_SIZE_PX = 2.0
MIN_SHIFT_PX = 0.5
# As written in the saved corrections. The page says "particle" for "bead".
JUDGEMENTS = ("bead", "not a bead", "unsure")


@dataclass(frozen=True)
class Label:
    """A particle: center and, if one was set, width and height, all in image pixels."""

    x: float
    y: float
    w: float | None = None
    h: float | None = None


@dataclass
class Frame:
    """The current labels of one frame. ``size`` is the image's (width, height)."""

    size: tuple[int, int]
    labels: dict[int, Label] = field(default_factory=dict)
    next_id: int = 0
    reviewed: bool = False  # the page calls this "done"
    judgements: dict[str, str] = field(default_factory=dict)  # position -> judgement

    @classmethod
    def from_source(cls, size: tuple[int, int], labels: list[Label]) -> Frame:
        """A frame holding exactly the source's labels."""
        return cls(size=size, labels=dict(enumerate(labels)), next_id=len(labels))


@dataclass(frozen=True)
class Change:
    """What one action altered, before and after. ``None`` for a label means it isn't there."""

    labels: dict[int, tuple[Label | None, Label | None]] = field(default_factory=dict)
    reviewed: tuple[bool, bool] | None = None
    judgements: dict[str, tuple[str | None, str | None]] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.labels or self.reviewed or self.judgements)

    def inverse(self) -> Change:
        """The change that takes this one back."""
        return Change(
            labels={key: (after, before) for key, (before, after) in self.labels.items()},
            reviewed=self.reviewed and self.reviewed[::-1],
            judgements={key: (after, before) for key, (before, after) in self.judgements.items()},
        )


def apply(frame: Frame, change: Change) -> Frame:
    """A new frame with ``change`` made. ``frame`` itself is left as it was."""
    labels, judgements = dict(frame.labels), dict(frame.judgements)
    for target, values in ((labels, change.labels), (judgements, change.judgements)):
        for key, (before, after) in values.items():
            if target.get(key) != before:
                raise ActionError("That edit no longer fits the frame.")
            if after is None:
                target.pop(key, None)
            else:
                target[key] = after
    next_id = max([frame.next_id, *(key + 1 for key in change.labels)])
    reviewed = change.reviewed[1] if change.reviewed else frame.reviewed
    return replace(frame, labels=labels, judgements=judgements, next_id=next_id, reviewed=reviewed)


def number(value, what: str) -> float:
    """``value`` as a float. Refused if it is anything but a finite number."""
    try:
        if not isinstance(value, bool) and isinstance(value, (int, float)):
            if math.isfinite(value):
                return float(value)
    except OverflowError:  # a whole number too big for a float
        pass
    raise ActionError(f"The {what} must be a number.")


def _size(value, what: str) -> float:
    size = number(value, what)
    if size < MIN_SIZE_PX:
        raise ActionError(f"The {what} must be at least {MIN_SIZE_PX:g} px.")
    return size


def _chosen(frame: Frame, ids) -> list[int]:
    if not isinstance(ids, list) or not ids:
        raise ActionError("No particle is selected.")
    if any(key not in frame.labels for key in ids):
        raise ActionError("A selected particle is no longer in this frame.")
    return list(dict.fromkeys(ids))


def nearest(frame: Frame, x: float, y: float, within: float) -> int | None:
    """The label whose center is closest to (x, y), if it is no further than ``within`` px."""
    best, best_distance = None, within
    for key, label in frame.labels.items():
        distance = math.hypot(label.x - x, label.y - y)
        if distance <= best_distance:
            best, best_distance = key, distance
    return best


def add(frame: Frame, x, y, w=None, h=None) -> Change:
    """Add a particle at (x, y), without a size unless one is given."""
    x, y = number(x, "position"), number(y, "position")
    width, height = frame.size
    if not (0 <= x <= width and 0 <= y <= height):
        raise ActionError("That position is outside the image.")
    if (w is None) != (h is None):
        raise ActionError("A size needs both a width and a height.")
    if w is not None:
        w, h = _size(w, "width"), _size(h, "height")
    return Change(labels={frame.next_id: (None, Label(x, y, w, h))})


def move(frame: Frame, ids, dx, dy) -> Change:
    """Move particles together. The shift is shortened so that no center leaves the image."""
    chosen = _chosen(frame, ids)
    dx, dy = number(dx, "shift"), number(dy, "shift")
    xs = [frame.labels[key].x for key in chosen]
    ys = [frame.labels[key].y for key in chosen]
    # A source label's center may already be just outside, so 0 must stay a possible shift.
    dx = min(max(dx, min(0.0, -min(xs))), max(0.0, frame.size[0] - max(xs)))
    dy = min(max(dy, min(0.0, -min(ys))), max(0.0, frame.size[1] - max(ys)))
    if dx == 0 and dy == 0:
        return Change()
    return Change(
        labels={
            key: (label, replace(label, x=label.x + dx, y=label.y + dy))
            for key in chosen
            for label in (frame.labels[key],)
        }
    )


def place(frame: Frame, places: dict[int, tuple[float, float]]) -> Change:
    """Put particles at new places. Shifts too small to see are left out."""
    changed = {}
    for key, (x, y) in places.items():
        label = frame.labels[key]
        if math.hypot(x - label.x, y - label.y) >= MIN_SHIFT_PX:
            changed[key] = (label, replace(label, x=round(x, 2), y=round(y, 2)))
    return Change(labels=changed)


def resize(frame: Frame, ids, w, h) -> Change:
    """Set the size of particles, or with ``None`` go back to the set's default size."""
    chosen = _chosen(frame, ids)
    if (w is None) != (h is None):
        raise ActionError("A size needs both a width and a height.")
    if w is not None:
        w, h = _size(w, "width"), _size(h, "height")
    changed = {}
    for key in chosen:
        label = frame.labels[key]
        if (label.w, label.h) != (w, h):
            changed[key] = (label, replace(label, w=w, h=h))
    return Change(labels=changed)


def reshape(frame: Frame, key, x, y, w, h) -> Change:
    """Give one particle a new box, as when one of its corners is dragged."""
    (key,) = _chosen(frame, [key])
    x, y = number(x, "position"), number(y, "position")
    if not (0 <= x <= frame.size[0] and 0 <= y <= frame.size[1]):
        raise ActionError("That position is outside the image.")
    after = Label(x, y, _size(w, "width"), _size(h, "height"))
    before = frame.labels[key]
    return Change(labels={key: (before, after)}) if after != before else Change()


def delete(frame: Frame, ids) -> Change:
    """Remove particles."""
    return Change(labels={key: (frame.labels[key], None) for key in _chosen(frame, ids)})


def review(frame: Frame, reviewed) -> Change:
    """Mark the frame as reviewed, or take the mark away."""
    if not isinstance(reviewed, bool):
        raise ActionError("The reviewed mark must be true or false.")
    return Change(reviewed=(frame.reviewed, reviewed)) if reviewed != frame.reviewed else Change()


def judge(
    frame: Frame,
    key: str,
    at: tuple[float, float],
    judgement,
    source: list[Label],
    within: float,
    label: int | None = None,
) -> Change:
    """Record a judgement on the particle at ``at``, which ``key`` names.

    "Not a particle" also removes ``label``, or else the one within ``within`` px of ``at``. Changing
    that to another judgement brings a label back there, but not a size that it was given by hand.
    """
    if judgement not in JUDGEMENTS:
        raise ActionError(f"A judgement must be one of: {', '.join(JUDGEMENTS)}.")
    before = frame.judgements.get(key)
    labels: dict[int, tuple[Label | None, Label | None]] = {}
    here = nearest(frame, *at, within) if label is None else label
    if judgement == "not a bead":
        # Said again of the same position, it doesn't mean a label that was added there since.
        if here is not None and (label is not None or before != judgement):
            labels[here] = (frame.labels[here], None)
    elif before == "not a bead" and here is None:
        number_there = nearest(Frame.from_source(frame.size, source), *at, within)
        if number_there is not None and number_there not in frame.labels:
            labels[number_there] = (None, replace(source[number_there], x=at[0], y=at[1]))
        else:
            labels[frame.next_id] = (None, Label(*at))
    judgements = {key: (before, judgement)} if before != judgement else {}
    return Change(labels=labels, judgements=judgements)
