"""Toy brightfield beads with known properties, for tests."""

from __future__ import annotations

import numpy as np

RADIUS = 1.0 / 0.045  # px, the shipped config's bead radius
BACKGROUND = 1500.0
NOISE = 24.0


def bead_contrast(
    shape: tuple[int, int],
    centre: tuple[float, float],
    core: float,
    ring: float,
    spot: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Contrast (I - B) / B of one bead: a Gaussian core and an opposite-sign ring.

    The real isolated bright bead has core contrast about +1 out to r ~ 10 px, crossing
    zero near 17 px, with a ring minimum near 24 px. ``spot`` shifts the core only, as
    off-axis illumination shifts the bright spot while the ring stays put.
    """
    yy, xx = np.mgrid[: shape[0], : shape[1]].astype(np.float64)
    r_core = np.hypot(xx - centre[0] - spot[0], yy - centre[1] - spot[1])
    r_ring = np.hypot(xx - centre[0], yy - centre[1])
    return core * np.exp(-(r_core**2) / (2 * (0.42 * RADIUS) ** 2)) + ring * np.exp(
        -((r_ring - 1.08 * RADIUS) ** 2) / (2 * (0.2 * RADIUS) ** 2)
    )


def frame(
    shape: tuple[int, int],
    beads: list[dict],
    seed: int = 0,
    noise: float = NOISE,
    background: float | np.ndarray = BACKGROUND,
) -> np.ndarray:
    """ADU frame: background x (1 + sum of bead contrasts) plus white Gaussian noise."""
    contrast = np.zeros(shape)
    for bead in beads:
        contrast += bead_contrast(shape, **bead)
    rng = np.random.default_rng(seed)
    return (background * (1 + contrast) + rng.normal(0, noise, shape)).astype(np.float32)


def bright(centre, spot=(0.0, 0.0)):
    return {"centre": centre, "core": 1.0, "ring": -0.3, "spot": spot}


def dark(centre):
    return {"centre": centre, "core": -0.4, "ring": 0.1}


def faint(centre):
    return {"centre": centre, "core": 0.01, "ring": -0.01}
