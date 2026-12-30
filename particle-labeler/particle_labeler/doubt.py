"""Finds labels that may not be particles: their center is hardly brighter than the background."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from particle_labeler.labels import Change, Frame, Label

# A center with less than this share of the brightness of a typical particle in the same frame is
# doubtful. On the human-verified 100% video this finds 93% of the labels that were removed by
# hand. It also points at 1% of the labels that were kept, many of which lie on plain background.
FAINT = 0.2
CENTER = 1 / 8  # radius of the part that is measured, as a share of the particle size


@dataclass(frozen=True)
class Doubt:
    """A position to check, with its judgement if there is one."""

    x: float
    y: float
    judgement: str | None = None

    @property
    def key(self) -> str:
        """Names the position within its frame, in the saved corrections."""
        return f"{self.x!r},{self.y!r}"


def place(key: str) -> tuple[float, float]:
    """The position that ``key`` names."""
    x, y = map(float, key.split(","))
    return x, y


def faint(pixels: np.ndarray, labels: list[Label], box_size: float) -> frozenset[int]:
    """Which of ``labels`` have a center that is hardly brighter than the background."""
    if not labels:
        return frozenset()
    height, width = pixels.shape
    reach = max(1, round(box_size * CENTER))
    dy, dx = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    disc = np.hypot(dx, dy) <= reach
    centers = np.array([(label.x, label.y) for label in labels])
    xs = np.floor(centers[:, :1]).astype(int) + dx[disc]
    ys = np.floor(centers[:, 1:]).astype(int) + dy[disc]
    # At the edge of the picture, its outermost pixels count more than once.
    inside = pixels[ys.clip(0, height - 1), xs.clip(0, width - 1)]
    # Every fifth pixel is enough for the background, and 25 times faster.
    brightness = inside.mean(axis=1) - np.median(pixels[::5, ::5])
    typical = np.median(brightness)
    if typical <= 0:
        return frozenset()  # these are not bright particles, so brightness says nothing about them
    return frozenset(np.flatnonzero(brightness < FAINT * typical).tolist())


def follow(frame: Frame, change: Change, near: float) -> Change:
    """``change`` with the judgements of its labels: moved along, or dropped with a deleted one."""
    ended = {
        key: after
        for key, (before, after) in change.labels.items()
        if before and (after is None or (after.x, after.y) != (before.x, before.y))
    }
    if not ended or not frame.judgements:
        return change
    ids = [*frame.labels]
    here = np.array([(label.x, label.y) for label in frame.labels.values()])
    judgements, moved = dict(frame.judgements), {}
    for name, judgement in frame.judgements.items():
        away = np.hypot(*(here - place(name)).T)
        label = ids[away.argmin()]
        # "Not a particle" is about the position, where there is no label any more.
        if judgement == "not a bead" or away.min() > near or label not in ended:
            continue
        del judgements[name]
        if ended[label]:
            moved[Doubt(ended[label].x, ended[label].y).key] = judgement
    judgements.update(moved)
    pairs = {
        name: (frame.judgements.get(name), judgements.get(name))
        for name in {**frame.judgements, **judgements}
    }
    changed = {name: pair for name, pair in pairs.items() if pair[0] != pair[1]}
    return replace(change, judgements=changed)


def doubts(frame: Frame, source: list[Label], ids: frozenset[int], near: float) -> list[Doubt]:
    """The positions to check in ``frame``, from top to bottom: judged ones and those in ``ids``.

    A source label that was moved, resized or deleted has been looked at, so it is left out. So is
    a judged particle that was deleted later.
    """
    here = np.array([(label.x, label.y) for label in frame.labels.values()]).reshape(-1, 2)
    judged = [Doubt(*place(key), judgement) for key, judgement in frame.judgements.items()]
    found = [
        doubt
        for doubt in judged
        if doubt.judgement == "not a bead"
        or (np.hypot(*(here - (doubt.x, doubt.y)).T) <= near).any()
    ]
    # Where a label was deleted, a second one on the same spot still has to be judged.
    settled = [(doubt.x, doubt.y) for doubt in judged if doubt.judgement != "not a bead"]
    places = np.array(settled).reshape(-1, 2)
    for key in ids:
        label = source[key]
        if frame.labels.get(key) == label:
            if not (np.hypot(*(places - (label.x, label.y)).T) <= near).any():
                found.append(Doubt(label.x, label.y))
    return sorted(found, key=lambda doubt: (doubt.y, doubt.x))
