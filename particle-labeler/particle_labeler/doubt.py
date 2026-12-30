"""Finds labels that may not be particles: their centre is hardly brighter than the background."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from particle_labeler.labels import Frame, Label

# A centre with less than this share of the brightness of a typical particle in the same frame is
# doubtful. On the human-verified 100% video this finds 93% of the labels that were removed by
# hand. It also points at 1% of the labels that were kept, many of which lie on plain background.
FAINT = 0.2
CENTRE = 1 / 8  # radius of the part that is measured, as a share of the particle size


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
    """Which of ``labels`` have a centre that is hardly brighter than the background."""
    if not labels:
        return frozenset()
    height, width = pixels.shape
    reach = max(1, round(box_size * CENTRE))
    dy, dx = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    disc = np.hypot(dx, dy) <= reach
    centres = np.array([(label.x, label.y) for label in labels])
    xs = np.floor(centres[:, :1]).astype(int) + dx[disc]
    ys = np.floor(centres[:, 1:]).astype(int) + dy[disc]
    # At the edge of the picture, its outermost pixels count more than once.
    inside = pixels[ys.clip(0, height - 1), xs.clip(0, width - 1)]
    # Every fifth pixel is enough for the background, and 25 times faster.
    brightness = inside.mean(axis=1) - np.median(pixels[::5, ::5])
    typical = np.median(brightness)
    if typical <= 0:
        return frozenset()  # these are not bright particles, so brightness says nothing about them
    return frozenset(np.flatnonzero(brightness < FAINT * typical).tolist())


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
