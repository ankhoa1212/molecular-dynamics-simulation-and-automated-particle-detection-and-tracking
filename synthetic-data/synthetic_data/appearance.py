"""One label-free description of bead appearance, shared by real and synthetic frames.

Measurement (U2), frame composition (U7) and pilot scoring (U11) all call these
functions on a frame in camera units (ADU), so a "faint" bead means the same thing
everywhere:

- ``local_background``: a heavy Gaussian blur, so contrast is relative to the local
  mean and comparable across frames, videos and illumination levels.
- ``noise_sigma``: Immerkaer's Laplacian-difference estimator, made robust with a median;
  it ignores smooth structure, so beads barely bias it.
- ``find_beads``: trackpy's ``locate`` run twice on the contrast map, once for bright
  cores and once (inverted) for dark-centred beads, merged. On the verified 80% crops it
  finds 89% of the reviewers' beads within half a diameter, about LodeSTAR's coverage.
  A bright-pass candidate must stand above a dip on every side (faint ones inside a closed
  dark ring) and a dark-pass one must be evenly darker in the core, which rejects the
  empty background, gaps and plateaus between beads.
  Detections that stand out less than ``min_visibility`` from noise are dropped.
- ``measure_beads``: per bead, the centre contrast (mean over r < R/3), the visibility
  (peak |I - B| over noise sigma, after a 1 px blur) and the appearance class.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import trackpy as tp
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

tp.quiet()

BRIGHT, FAINT, DARK = "bright", "faint", "dark"

# Immerkaer (1996) mask: cancels constant and linear structure; its squared norm is 36.
_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


@dataclass(frozen=True)
class AppearanceRule:
    """Thresholds of the class rule, read from config ``appearance``."""

    bead_radius_px: float
    background_sigma_diameters: float = 3.0
    centre_contrast_threshold: float = 0.02
    faint_visibility: float = 3.0
    min_visibility: float = 2.0
    min_side_dip: float = 0.04

    @classmethod
    def from_config(cls, cfg: dict) -> "AppearanceRule":
        radius_px = cfg["optics"]["bead_radius_um"] / cfg["scale"]["pixel_um"]
        section = cfg.get("appearance", {})
        return cls(bead_radius_px=radius_px, **section)

    @property
    def diameter_px(self) -> float:
        return 2.0 * self.bead_radius_px


def local_background(frame: np.ndarray, rule: AppearanceRule) -> np.ndarray:
    """Gaussian blur of ``background_sigma_diameters`` bead diameters.

    The blur is wide (about 130 px), so it runs on a copy downsampled until sigma is
    about 8 px and is interpolated back; the result differs from a full-resolution blur
    by well under 0.1% of the background.
    """
    frame = frame.astype(np.float32)
    sigma = rule.background_sigma_diameters * rule.diameter_px
    factor = max(1, int(sigma // 8))
    if factor == 1:
        return ndi.gaussian_filter(frame, sigma, mode="reflect")
    h, w = frame.shape
    small = cv2.resize(
        frame, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA
    )
    small = ndi.gaussian_filter(small, sigma / factor, mode="reflect")
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def noise_sigma(frame: np.ndarray) -> float:
    """Robust white-noise sigma (ADU) from the Immerkaer Laplacian difference."""
    response = ndi.convolve(frame.astype(np.float32), _IMMERKAER, mode="reflect")[1:-1, 1:-1]
    mad = np.median(np.abs(response - np.median(response)))
    return float(1.4826 * mad / 6.0)


def _locate(image: np.ndarray, rule: AppearanceRule) -> np.ndarray:
    # Sizes in bead diameters, tuned on the verified 80% crops (44.4 px beads):
    # feature diameter 41 px, separation 33 px.
    diameter = int(round(0.92 * rule.diameter_px)) | 1
    separation = 0.75 * rule.diameter_px
    found = tp.locate(image - image.min(), diameter, separation=separation, minmass=0)
    return found[["x", "y"]].to_numpy(dtype=np.float64)


def find_beads(
    frame: np.ndarray,
    rule: AppearanceRule,
    noise: float | None = None,
    background: np.ndarray | None = None,
) -> np.ndarray:
    """Label-free bead centres ``(x, y)`` in px, shape (N, 2)."""
    frame = frame.astype(np.float32)
    noise = noise_sigma(frame) if noise is None else noise
    background = local_background(frame, rule) if background is None else background
    contrast = frame / background - 1.0
    radius = rule.bead_radius_px
    bright = _locate(contrast, rule)
    # Keep bright-centred candidates that stand above a dip on every side, and weaker ones
    # only inside a closed dark ring (faint beads). Centre contrast alone is not enough:
    # dark rings pull the local background down, so bare background near beads sits 2-10%
    # above it. The dip is relative to the centre, not to the background, because in dense
    # packing the gap between two beads can be brighter than the background.
    if len(bright):
        centre = measure_beads(frame, bright, rule, noise, background).centre_contrast
        keep = [
            (
                centre[i] >= rule.centre_contrast_threshold
                and _smallest_side_dip(contrast, c, radius) > rule.min_side_dip
            )
            or _has_closed_dark_ring(contrast, c, radius, noise / float(np.median(background)))
            for i, c in enumerate(bright)
        ]
        bright = bright[np.array(keep, dtype=bool)].reshape(-1, 2)
    dark = _locate(-contrast, rule)
    dark = dark[
        [_is_round_dark_bead(contrast, c, radius, rule.min_side_dip) for c in dark]
    ].reshape(-1, 2)
    if len(bright) and len(dark):
        # A dark-centred bead's bright halo shows up as bright-pass fragments on its ring,
        # within half a diameter; real neighbours can't sit that close, so drop them.
        distance, _ = cKDTree(dark).query(bright)
        bright = bright[distance > 0.5 * rule.diameter_px]
    if len(bright) and len(dark):
        distance, _ = cKDTree(bright).query(dark)
        dark = dark[distance > 0.8 * rule.diameter_px]
    centres = np.vstack([bright, dark]) if len(dark) else bright
    if not len(centres):
        return centres.reshape(0, 2)
    visibility = measure_beads(frame, centres, rule, noise, background).visibility
    return centres[visibility >= rule.min_visibility]


def _sector_means(
    contrast: np.ndarray, centre: np.ndarray, r_in: float, r_out: float, sectors: int = 8
) -> np.ndarray:
    """Mean contrast per angular sector of an annulus; NaN for sectors mostly off-frame."""
    h, w = contrast.shape
    r = int(np.ceil(r_out))
    x0, y0 = int(round(centre[0])), int(round(centre[1]))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    rr = np.hypot(xx, yy)
    ring = (rr >= r_in) & (rr <= r_out)
    sector = ((np.arctan2(yy, xx) + np.pi) / (2 * np.pi) * sectors).astype(int) % sectors
    ys, xs = yy + y0, xx + x0
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    values = np.zeros_like(rr)
    values[inside] = contrast[ys[inside], xs[inside]]
    out = np.full(sectors, np.nan)
    for k in range(sectors):
        sel = ring & (sector == k)
        usable = sel & inside
        if usable.sum() >= 0.5 * sel.sum():
            out[k] = values[usable].mean()
    return out


def _smallest_side_dip(contrast: np.ndarray, centre: np.ndarray, radius: float) -> float:
    """How far the contrast falls from a candidate's centre to the darkest band near its
    edge, on the side where it falls least.

    Eight sides, each with bands 3 px wide between 0.6 and 1.4 radii: a bead's dark outline
    is thin near focus and wide away from it, and sits at different radii. A bead falls off
    on every side; empty background beside beads falls off only toward them. At the frame
    edge only the in-frame sides count, and at least four are needed.
    """
    core = _sector_means(contrast, centre, 0.0, radius / 3.0, sectors=1)[0]
    starts = np.arange(0.6 * radius, 1.4 * radius - 3.0, 3.0)
    bands = np.array([_sector_means(contrast, centre, r, r + 3.0) for r in starts])
    bands = bands[:, np.all(np.isfinite(bands), axis=0)]
    if not np.isfinite(core) or bands.shape[1] < 4:
        return 0.0
    return float(core - bands.min(axis=0).max())


def _has_closed_dark_ring(
    contrast: np.ndarray, centre: np.ndarray, radius: float, noise_rel: float = 0.0
) -> bool:
    """True if a bright-pass candidate is ringed by darker contrast in every direction.

    Bright-centred and faint beads both sit inside a closed dark ring near one radius.
    The plateau between two separated beads, which trackpy also reports, sees dark ring
    arcs only toward its neighbours. At the frame edge only the in-frame sectors count,
    and at least four are needed. ``noise_rel`` (noise sigma over background) sets how
    deep the ring must be to count: each sector averages about 200 pixels, so its noise
    is ``noise_rel / 14``; the ring must clear four times that on average.
    """
    means = _sector_means(contrast, centre, 0.8 * radius, 1.3 * radius)
    depth = -means[np.isfinite(means)]
    if len(depth) < 4:
        return False
    sector_noise = _ring_sector_noise(radius, noise_rel)
    return bool(
        depth.min() > 0 and depth.min() > 0.3 * depth.mean() and depth.mean() > 4 * sector_noise
    )


def _ring_sector_noise(radius: float, noise_rel: float) -> float:
    """Noise of one of eight sector means over the 0.8-1.3 radius annulus."""
    return noise_rel / np.sqrt(np.pi * (1.3**2 - 0.8**2) * radius**2 / 8)


def dark_all_around(
    frame: np.ndarray,
    centres: np.ndarray,
    rule: AppearanceRule,
    noise: float | None = None,
    background: np.ndarray | None = None,
) -> np.ndarray:
    """Per centre: is every sector of its ring (0.8-1.3 radii) darker than the background?

    Each in-frame sector of eight must sit more than two sector-noise sigmas below the local
    background, and at least six must be in frame. This is stricter than ``find_beads``'s
    plateau checks, for deciding which unlabeled detections become training labels. The
    plateau beside a bright bead, and the hollow between two, are dark only toward their
    neighbours; debris and smudges have no ring. Beads in focus and faint defocused beads
    both pass. On the verified 80% crops, 93% of the detections that pass are reviewer-
    labeled beads (164 of 176), against 70% of all unlabeled detections.
    """
    frame = frame.astype(np.float32)
    noise = noise_sigma(frame) if noise is None else noise
    background = local_background(frame, rule) if background is None else background
    contrast = frame / background - 1.0
    radius = rule.bead_radius_px
    limit = 2.0 * _ring_sector_noise(radius, noise / float(np.median(background)))
    out = np.zeros(len(centres), dtype=bool)
    for i, centre in enumerate(np.asarray(centres, dtype=float).reshape(-1, 2)):
        means = _sector_means(contrast, centre, 0.8 * radius, 1.3 * radius)
        depth = -means[np.isfinite(means)]
        out[i] = len(depth) >= 6 and bool(depth.min() > limit)
    return out


def _is_round_dark_bead(
    contrast: np.ndarray, centre: np.ndarray, radius: float, min_depth: float
) -> bool:
    """True if a dark-pass candidate looks like a dark-centred bead, not a gap between beads.

    A dark-centred bead is darker in its core than around it, evenly in every direction.
    The dark gap between bright beads is surrounded unevenly: its inner annulus crosses
    neighbouring beads' rings in some directions and not others. ``min_depth`` keeps out
    noise on flat background.
    """
    core = _sector_means(contrast, centre, 0.0, radius / 3.0, sectors=1)[0]
    means = _sector_means(contrast, centre, 0.5 * radius, 0.9 * radius)
    means = means[np.isfinite(means)]
    if not np.isfinite(core) or len(means) < 4:
        return False
    depth = means.mean() - core
    return bool(depth > min_depth and means.std() < 0.5 * depth)


def _disk_offsets(radius: float) -> tuple[np.ndarray, np.ndarray]:
    r = int(np.ceil(radius))
    dy, dx = np.mgrid[-r : r + 1, -r : r + 1]
    keep = dx**2 + dy**2 <= radius**2
    return dx[keep], dy[keep]


def core_offsets(rule: AppearanceRule) -> tuple[np.ndarray, np.ndarray]:
    """Pixel offsets of the bead core (r <= R/3) whose mean is the centre contrast; the
    one definition real, synthetic and library beads share."""
    return _disk_offsets(rule.bead_radius_px / 3.0)


@dataclass(frozen=True)
class BeadMeasurement:
    centres: np.ndarray  # (N, 2) x, y in px
    centre_contrast: np.ndarray  # (N,) mean (I - B) / B over r < R/3
    visibility: np.ndarray  # (N,) peak |I - B| / noise sigma over r < R
    classes: np.ndarray  # (N,) BRIGHT, FAINT or DARK
    noise: float  # ADU
    background_level: float  # median local background, ADU


def classify(
    centre_contrast: np.ndarray, visibility: np.ndarray, rule: AppearanceRule
) -> np.ndarray:
    """Bright or dark by the sign of centre contrast; faint if weak in either sense."""
    classes = np.where(centre_contrast >= 0, BRIGHT, DARK).astype(object)
    weak = (np.abs(centre_contrast) < rule.centre_contrast_threshold) | (
        visibility < rule.faint_visibility
    )
    classes[weak] = FAINT
    return classes


def measure_beads(
    frame: np.ndarray,
    centres: np.ndarray,
    rule: AppearanceRule,
    noise: float | None = None,
    background: np.ndarray | None = None,
) -> BeadMeasurement:
    """Centre contrast, visibility and class at given centres (true or detected)."""
    frame = frame.astype(np.float32)
    noise = noise_sigma(frame) if noise is None else noise
    noise = max(noise, 1e-6)  # noise-free test frames
    background = local_background(frame, rule) if background is None else background
    residual = frame - background
    smoothed = ndi.gaussian_filter(residual, 1.0)
    h, w = frame.shape
    radius = rule.bead_radius_px
    core_dx, core_dy = core_offsets(rule)
    bead_dx, bead_dy = _disk_offsets(radius)
    contrast = np.zeros(len(centres))
    visibility = np.zeros(len(centres))
    for i, (x, y) in enumerate(np.asarray(centres, dtype=float)):
        cx, cy = int(round(x)), int(round(y))
        xs, ys = cx + core_dx, cy + core_dy
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if ok.any():
            contrast[i] = float((residual[ys[ok], xs[ok]] / background[ys[ok], xs[ok]]).mean())
        xs, ys = cx + bead_dx, cy + bead_dy
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if ok.any():
            visibility[i] = float(np.abs(smoothed[ys[ok], xs[ok]]).max() / noise)
    return BeadMeasurement(
        centres=np.asarray(centres, dtype=float).reshape(-1, 2),
        centre_contrast=contrast,
        visibility=visibility,
        classes=classify(contrast, visibility, rule),
        noise=noise,
        background_level=float(np.median(background)),
    )


def radial_profile(
    residual_over_background: np.ndarray, centre: tuple[float, float], rmax: int
) -> np.ndarray:
    """Azimuthal mean of a contrast map around ``centre``, for r = 0 .. rmax - 1 px."""
    x0, y0 = centre
    r0 = int(np.ceil(rmax))
    h, w = residual_over_background.shape
    y_lo, y_hi = max(0, int(y0) - r0), min(h, int(y0) + r0 + 1)
    x_lo, x_hi = max(0, int(x0) - r0), min(w, int(x0) + r0 + 1)
    patch = residual_over_background[y_lo:y_hi, x_lo:x_hi]
    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    rr = np.hypot(xx - x0, yy - y0).astype(int).ravel()
    keep = rr < rmax
    sums = np.bincount(rr[keep], patch.ravel()[keep], minlength=rmax)
    counts = np.bincount(rr[keep], minlength=rmax)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums / counts


def light_ring(profile: np.ndarray, radius_px: float) -> float:
    """Height (contrast) of the light ring around a bead: the peak of its radial ``profile``
    beyond the bead's edge, as a 3 px running mean so one noisy bin can't set it. Zero or
    below when the bead has only a dark ring."""
    outside = profile[int(np.ceil(radius_px)) :]
    return float(np.convolve(outside, np.ones(3) / 3.0, mode="valid").max())
