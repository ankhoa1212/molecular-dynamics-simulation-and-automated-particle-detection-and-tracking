"""Finds the true centre of a particle from the picture, starting from a label near it."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from particle_labeler.labels import Label

# Measured on hand-corrected labels that were shifted by 4 to 12 px: 83% were centred again, half of
# them within 0.5 px and all but 0.2% within 5 px.
ALONE = 0.85  # a label with another one closer than this many particle sizes is left alone
REACH = 0.4  # how far a label may move, and what is looked at around it, in particle sizes
AGREE = 1.0  # px between the centres found from four sides, or else the centre is not clear
STEPS = 8
BATCH = 256
BLUR = np.array([1, 4, 6, 4, 1]) / 16


def _blurred(windows: np.ndarray) -> np.ndarray:
    """Each window without its noise, 2 px smaller on every side."""
    rows = sum(share * windows[:, i : i - 4 or None] for i, share in enumerate(BLUR))
    return sum(share * rows[:, :, i : i - 4 or None] for i, share in enumerate(BLUR))


def _offsets(windows: np.ndarray) -> np.ndarray:
    """From the middle of each window to the centre of what is in it.

    Brightness changes towards or away from the middle of anything round, so the centre is where
    the lines along the brightness gradients meet. That holds for a bright blob and for a grey
    disc with a dark border, where the brightest spot would not do.
    """
    dy, dx = np.gradient(windows, axis=(1, 2))
    reach = windows.shape[1] // 2
    y, x = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    strength = dx**2 + dy**2
    inside = np.hypot(x, y) <= reach
    # The least squares crossing point of those lines, the steepest ones counting most.
    xx = ((strength - dx**2) * inside).sum(axis=(1, 2))
    xy = (-dx * dy * inside).sum(axis=(1, 2))
    yy = ((strength - dy**2) * inside).sum(axis=(1, 2))
    right = (((strength - dx**2) * x - dx * dy * y) * inside).sum(axis=(1, 2))
    down = (((strength - dy**2) * y - dx * dy * x) * inside).sum(axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        size = xx * yy - xy**2
        return np.stack([yy * right - xy * down, xx * down - xy * right], axis=1) / size[:, None]


def _settle(pixels: np.ndarray, starts: np.ndarray, reach: int) -> np.ndarray:
    """The centre reached from each start, or NaN if it leads too far away or off the picture."""
    height, width = pixels.shape
    margin = reach + 2
    dy, dx = np.mgrid[-margin : margin + 1, -margin : margin + 1]
    found = starts.astype(float)
    for _ in range(STEPS):
        lost = np.hypot(*(found - starts).T) > 2 * reach
        lost |= ((found < margin) | (found >= np.array([width, height]) - margin - 1)).any(axis=1)
        found[lost] = np.nan
        going = np.flatnonzero(~np.isnan(found).any(axis=1))
        middle = np.rint(found[going]).astype(int)
        windows = pixels[middle[:, 1, None, None] + dy, middle[:, 0, None, None] + dx]
        found[going] = middle + _offsets(_blurred(windows.astype(float)))
    return found


def centred(
    pixels: np.ndarray, labels: dict[int, Label], ids: Iterable[int], particle_size: float
) -> dict[int, tuple[float, float]]:
    """Where the labels ``ids`` belong. Those whose particle has no clear centre are left out.

    ``labels`` are all labels of the frame. Where they crowd together it isn't clear which particle
    belongs to which label, so those are left out too.
    """
    reach = round(particle_size * REACH)
    places = np.array([(label.x, label.y) for label in labels.values()]).reshape(-1, 2)
    alone = []
    for key in ids:
        apart = np.hypot(*(places - (labels[key].x, labels[key].y)).T)
        if (apart < ALONE * particle_size).sum() == 1:  # only itself
            alone.append(key)
    answer = {}
    sides = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]) * particle_size / 8
    for first in range(0, len(alone), BATCH):
        batch = alone[first : first + BATCH]
        starts = np.array([(labels[key].x, labels[key].y) for key in batch])
        ends = _settle(pixels, starts, reach)
        again = np.stack([_settle(pixels, ends + side, reach) for side in sides])
        with np.errstate(invalid="ignore"):
            clear = (np.linalg.norm(again - ends, axis=2) <= AGREE).all(axis=0)
            clear &= np.linalg.norm(ends - starts, axis=1) <= reach
        for key, start, end, ok in zip(batch, starts, ends, clear):
            # Another label that is nearer to this centre has the better claim to it.
            if ok and np.hypot(*(places - end).T).min() >= np.hypot(*(start - end)):
                answer[key] = tuple(end.tolist())
    return answer
