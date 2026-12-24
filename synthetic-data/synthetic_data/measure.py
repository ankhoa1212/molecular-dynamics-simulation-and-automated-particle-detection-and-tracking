"""Label-free statistics of the real videos that the generator is tuned to (U2).

Everything here reads raw 16-bit frames (12-bit camera values) and no labels. The
driver ``run_measurements`` visits training and validation videos only, never the
test split or the verified evaluation videos (R18), and writes each value with its
provenance to ``calibration/real-2um.yaml``.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from synthetic_data.appearance import (
    BRIGHT,
    DARK,
    FAINT,
    AppearanceRule,
    find_beads,
    light_ring,
    local_background,
    measure_beads,
    noise_sigma,
    radial_profile,
)
from synthetic_data.config import ConfigError, get, resolve_path
from synthetic_data.files import atomic_write_text
from synthetic_data.realdata import (
    check_allowed,
    experiment_splits,
    find_video,
    matching_experiment,
    page_count,
    read_page,
    excluded_experiments,
)

CLASSES = (BRIGHT, FAINT, DARK)


# --- Per-frame statistics -------------------------------------------------------------


def bead_free_mask(shape: tuple[int, int], centres: np.ndarray, radius_px: float) -> np.ndarray:
    """Pixels farther than 1.2 bead diameters from every detected bead."""
    mask = np.ones(shape, dtype=bool)
    for x, y in np.rint(centres).astype(int):
        if 0 <= x < shape[1] and 0 <= y < shape[0]:
            mask[y, x] = False
    distance = ndi.distance_transform_edt(mask)
    return distance > 2.4 * radius_px


def lag1_autocorrelation(frame: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean horizontal and vertical lag-1 autocorrelation of the 3 px high-pass residual.

    The 3 px high-pass keeps pixel-scale noise and drops scene structure (out-of-focus
    debris, illumination drift), which in real frame differences sits on larger scales and
    would otherwise dominate. It biases perfectly white noise to about -0.02, so compare
    values measured this same way: real camera noise gives about -0.01, i.e. white.
    """
    residual = frame.astype(np.float64) - ndi.gaussian_filter(frame.astype(np.float64), 3.0)
    mask = np.ones(frame.shape, dtype=bool) if mask is None else mask
    values = []
    for a, b, m in (
        (residual[:, :-1], residual[:, 1:], mask[:, :-1] & mask[:, 1:]),
        (residual[:-1, :], residual[1:, :], mask[:-1, :] & mask[1:, :]),
    ):
        if m.sum() > 100:
            values.append(np.corrcoef(a[m], b[m])[0, 1])
    return float(np.mean(values)) if values else float("nan")


def isolated(centres: np.ndarray, min_spacing_px: float) -> np.ndarray:
    """Boolean mask of beads whose nearest neighbour is farther than ``min_spacing_px``."""
    if len(centres) < 2:
        return np.ones(len(centres), dtype=bool)
    distance, _ = cKDTree(centres).query(centres, k=2)
    return distance[:, 1] > min_spacing_px


def nearest_neighbour_px(centres: np.ndarray) -> np.ndarray:
    if len(centres) < 2:
        return np.zeros(0)
    distance, _ = cKDTree(centres).query(centres, k=2)
    return distance[:, 1]


def ring_centre(
    contrast: np.ndarray, centre: tuple[float, float], radius_px: float, iterations: int = 3
) -> tuple[float, float] | None:
    """Centre of a bead's dark ring, from a circle fit to the ring's outer edge.

    Along each of 32 rays from the current centre, find the smoothed contrast minimum
    between 0.7 R and 1.6 R (the ring), then the first radius beyond it where contrast
    recovers half the ring depth. A least-squares circle through those outer-edge points
    gives the centre, and the fit repeats from it. The outer edge lies beyond the bright
    core's tail, so a shifted spot barely moves it; the minimum itself would move.
    """
    h, w = contrast.shape
    smooth = ndi.gaussian_filter(contrast.astype(np.float64), 1.5)
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    radii = np.arange(0.7 * radius_px, 1.9 * radius_px, 0.25)
    in_ring = radii <= 1.6 * radius_px
    cx, cy = float(centre[0]), float(centre[1])
    rows = np.arange(len(angles))
    for _ in range(iterations):
        xs = cx + np.outer(np.cos(angles), radii)
        ys = cy + np.outer(np.sin(angles), radii)
        if xs.min() < 0 or ys.min() < 0 or xs.max() > w - 1 or ys.max() > h - 1:
            return None
        values = ndi.map_coordinates(smooth, [ys.ravel(), xs.ravel()], order=1).reshape(xs.shape)
        i_min = np.where(in_ring, values, np.inf).argmin(axis=1)
        depth = values[rows, i_min]
        if np.any(depth >= 0):
            return None  # no dark ring all around
        beyond = (np.arange(len(radii))[None, :] > i_min[:, None]) & (
            values >= 0.5 * depth[:, None]
        )
        if not beyond.any(axis=1).all():
            return None
        i_edge = beyond.argmax(axis=1)
        # Interpolate the half-depth crossing between the sample before and at i_edge.
        v0, v1 = values[rows, i_edge - 1], values[rows, i_edge]
        frac = np.clip((0.5 * depth - v0) / np.where(v1 != v0, v1 - v0, 1.0), 0.0, 1.0)
        r_edge = radii[i_edge - 1] + frac * (radii[i_edge] - radii[i_edge - 1])
        px, py = cx + np.cos(angles) * r_edge, cy + np.sin(angles) * r_edge
        # Kasa circle fit: x^2 + y^2 = 2 a x + 2 b y + c.
        design = np.column_stack([2 * px, 2 * py, np.ones_like(px)])
        (a, b, _), *_ = np.linalg.lstsq(design, px**2 + py**2, rcond=None)
        cx, cy = float(a), float(b)
    return cx, cy


def spot_offset(
    contrast: np.ndarray, centre: tuple[float, float], radius_px: float
) -> tuple[float, float] | None:
    """Bright-spot offset ``(dx, dy)`` px from the bead's ring centre (isolated beads).

    Spot: maximum of the 2 px-smoothed contrast within 0.6 R of the ring centre,
    refined to sub-pixel by a parabola through its neighbours along each axis.
    """
    found = ring_centre(contrast, centre, radius_px)
    if found is None:
        return None
    cx, cy = found
    h, w = contrast.shape
    pad = int(np.ceil(0.6 * radius_px)) + 2
    x0, y0 = int(round(cx)), int(round(cy))
    if x0 - pad < 0 or y0 - pad < 0 or x0 + pad >= w or y0 + pad >= h:
        return None
    patch = ndi.gaussian_filter(
        contrast[y0 - pad - 4 : y0 + pad + 5, x0 - pad - 4 : x0 + pad + 5].astype(np.float64), 2.0
    )[4:-4, 4:-4]
    yy, xx = np.mgrid[-pad : pad + 1, -pad : pad + 1] + np.array([y0, x0])[:, None, None]
    near = (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.6 * radius_px) ** 2
    masked = np.where(near, patch, -np.inf)
    iy, ix = np.unravel_index(np.argmax(masked), masked.shape)
    iy, ix = int(np.clip(iy, 1, patch.shape[0] - 2)), int(np.clip(ix, 1, patch.shape[1] - 2))

    def vertex(m1: float, m0: float, p1: float) -> float:
        denom = m1 - 2 * m0 + p1
        return 0.0 if denom >= 0 else 0.5 * (m1 - p1) / denom

    sx = xx[iy, ix] + vertex(patch[iy, ix - 1], patch[iy, ix], patch[iy, ix + 1])
    sy = yy[iy, ix] + vertex(patch[iy - 1, ix], patch[iy, ix], patch[iy + 1, ix])
    return float(sx - cx), float(sy - cy)


def match_displacements(a: np.ndarray, b: np.ndarray, max_px: float) -> np.ndarray:
    """Displacements of beads matched as mutual nearest neighbours within ``max_px``."""
    if not len(a) or not len(b):
        return np.zeros((0, 2))
    d_ab, i_ab = cKDTree(b).query(a)
    _, i_ba = cKDTree(a).query(b)
    mutual = (i_ba[i_ab] == np.arange(len(a))) & (d_ab < max_px)
    return b[i_ab[mutual]] - a[mutual]


def elongation(residual: np.ndarray, centre: tuple[float, float], radius_px: float) -> float | None:
    """Ratio of major to minor axis of the |residual| second moments within R."""
    h, w = residual.shape
    r = int(np.ceil(radius_px))
    x0, y0 = int(round(centre[0])), int(round(centre[1]))
    if x0 - r < 0 or y0 - r < 0 or x0 + r >= w or y0 + r >= h:
        return None
    patch = np.abs(residual[y0 - r : y0 + r + 1, x0 - r : x0 + r + 1]).astype(np.float64)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    weight = patch * (xx**2 + yy**2 <= radius_px**2)
    total = weight.sum()
    if total <= 0:
        return None
    mx, my = (weight * xx).sum() / total, (weight * yy).sum() / total
    cov = (
        np.array(
            [
                [(weight * (xx - mx) ** 2).sum(), (weight * (xx - mx) * (yy - my)).sum()],
                [(weight * (xx - mx) * (yy - my)).sum(), (weight * (yy - my) ** 2).sum()],
            ]
        )
        / total
    )
    evals = np.linalg.eigvalsh(cov)
    return float(np.sqrt(evals[1] / max(evals[0], 1e-12)))


@dataclass
class FrameStats:
    """Everything measured on one frame (plus its successor for motion)."""

    noise: float
    background_level: float
    bead_free_level: float
    saturated_fraction: float
    lag1: float
    n_beads: int
    class_counts: dict
    centre_contrast: np.ndarray
    visibility: np.ndarray
    nn_px: np.ndarray
    profiles: dict = field(default_factory=dict)  # class -> list of radial profiles
    offsets: list = field(default_factory=list)  # (dx, dy, class) per isolated bead
    displacements: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    elongations: list = field(default_factory=list)  # (elongation, displacement px)


def frame_statistics(
    frame: np.ndarray,
    rule: AppearanceRule,
    saturation_adu: float,
    next_frame: np.ndarray | None = None,
    profile_rmax: int | None = None,
) -> FrameStats:
    frame = frame.astype(np.float32)
    radius = rule.bead_radius_px
    noise = noise_sigma(frame)
    background = local_background(frame, rule)
    centres = find_beads(frame, rule, noise, background)
    meas = measure_beads(frame, centres, rule, noise, background)
    free = bead_free_mask(frame.shape, centres, radius)
    contrast = frame / background - 1.0
    residual = frame - background
    alone = isolated(centres, 2.0 * rule.diameter_px)
    # Out to 1.5 diameters: an isolated bead's neighbours are at least 2 diameters away, so
    # their discs start beyond this, and the outer fringe (if any) is inside it.
    rmax = profile_rmax or int(np.ceil(1.5 * rule.diameter_px))
    profiles: dict = {c: [] for c in CLASSES}
    offsets = []
    for (x, y), cls in zip(centres[alone], meas.classes[alone]):
        prof = radial_profile(contrast, (x, y), rmax)
        if np.all(np.isfinite(prof)):
            profiles[cls].append(prof)
        offset = spot_offset(contrast, (x, y), radius)
        if offset is not None:
            offsets.append((offset[0], offset[1], cls))
    displacements = np.zeros((0, 2))
    elongations = []
    lag1 = float("nan")
    if next_frame is not None:
        following = find_beads(next_frame.astype(np.float32), rule)
        # Noise correlation from the difference of consecutive frames, in pixels bead-free
        # in both: static structure (dust, illumination, undetected out-of-focus beads)
        # cancels and only the camera noise remains. Dense frames have too few such pixels.
        both = free & bead_free_mask(frame.shape, following, radius)
        if both.sum() >= 20000:
            lag1 = lag1_autocorrelation(frame - next_frame.astype(np.float32), both)
        a = centres[alone]
        displacements = match_displacements(a, following, 0.6 * rule.diameter_px)
        d_ab, i_ab = cKDTree(following).query(a) if len(following) else (np.array([]), None)
        for k, (x, y) in enumerate(a):
            if len(following) and d_ab[k] < 0.6 * rule.diameter_px:
                e = elongation(residual, (x, y), radius)
                if e is not None:
                    elongations.append((e, float(d_ab[k])))
    return FrameStats(
        noise=noise,
        background_level=meas.background_level,
        bead_free_level=float(np.median(frame[free])) if free.any() else float("nan"),
        saturated_fraction=float(np.mean(frame >= saturation_adu)),
        lag1=lag1,
        n_beads=len(centres),
        class_counts={c: int(np.sum(meas.classes == c)) for c in CLASSES},
        centre_contrast=meas.centre_contrast,
        visibility=meas.visibility,
        nn_px=nearest_neighbour_px(centres),
        profiles=profiles,
        offsets=offsets,
        displacements=displacements,
        elongations=elongations,
    )


# --- Aggregation and provenance -------------------------------------------------------


def _entry(value, unit: str, method: str, sources: list[str]) -> dict:
    return {
        "value": value,
        "unit": unit,
        "method": method,
        "sources": sources,
        "date": dt.date.today().isoformat(),
    }


def _pct(values: np.ndarray, qs=(5, 25, 50, 75, 95)) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {}
    return {f"p{q}": round(float(np.percentile(values, q)), 4) for q in qs}


# Centre-contrast edges between the groups ``typical_light_rings`` averages, inside the
# class rule's faint band: dim to very bright beads.
RING_CONTRAST_EDGES = (0.28, 0.5, 0.8, 1.1)
MIN_RING_BEADS = 20


def typical_light_rings(profiles: np.ndarray, rule: AppearanceRule) -> dict:
    """The light ring beads of similar centre contrast share: the ring of their median radial
    profile, per centre-contrast group. A single bead's ring peak is lifted by noise, which
    the median profile averages out."""
    core = max(1, round(rule.bead_radius_px / 3.0))
    area = 2.0 * np.arange(core) + 1.0  # pixels per 1 px radius bin, up to a constant
    centre = profiles[:, :core] @ area / area.sum()
    t = rule.centre_contrast_threshold
    group = np.digitize(centre, (-t, t, *RING_CONTRAST_EDGES))
    out = {"n": [], "centre_contrast": [], "height": []}
    for g in np.unique(group):
        mine = group == g
        if mine.sum() < MIN_RING_BEADS:
            continue
        height = light_ring(np.median(profiles[mine], axis=0), rule.bead_radius_px)
        out["n"].append(int(mine.sum()))
        out["centre_contrast"].append(round(float(np.median(centre[mine])), 4))
        out["height"].append(round(max(height, 0.0), 4))
    return out


def light_ring_entry(stats: list[FrameStats], rule: AppearanceRule, sources: list[str]) -> dict:
    """Light-ring height (``appearance.light_ring``) of the isolated beads. By class: the
    bright p90 limits which depths synthetic bright beads may use (``compose``). ``typical``,
    by centre contrast: the height synthetic beads' rings are lowered to (``library``)."""
    value = {}
    for cls in CLASSES:
        rings = [light_ring(p, rule.bead_radius_px) for s in stats for p in s.profiles[cls]]
        if rings:
            value[cls] = {"n": len(rings), **_pct(rings, qs=(5, 25, 50, 75, 90, 95, 99))}
    profiles = [p for s in stats for cls in CLASSES for p in s.profiles[cls]]
    if profiles:
        value["typical"] = typical_light_rings(np.array(profiles), rule)
    return _entry(
        value,
        "contrast (I - B) / B",
        "peak of each isolated bead's radial profile (3 px running mean) from the bead's edge "
        "to 1.5 diameters, by class; typical: the same for the median profile of beads of "
        "similar centre contrast",
        sources,
    )


def aggregate(stats: list[FrameStats], rule: AppearanceRule, sources: list[str]) -> dict:
    """Combine per-frame statistics into the calibration record."""
    diameter = rule.diameter_px
    nn = np.concatenate([s.nn_px for s in stats]) / diameter
    offsets = [o for s in stats for o in s.offsets]
    out: dict = {}
    out["background_adu"] = _entry(
        _pct([s.bead_free_level for s in stats]),
        "ADU",
        "median of pixels farther than 1.2 diameters from any bead, per frame; percentiles",
        sources,
    )
    out["local_background_adu"] = _entry(
        _pct([s.background_level for s in stats]),
        "ADU",
        "median of the 3-diameter Gaussian local background, per frame; percentiles",
        sources,
    )
    out["noise_sigma_adu"] = _entry(
        _pct([s.noise for s in stats]),
        "ADU",
        "Immerkaer Laplacian estimator with median absolute deviation, per frame",
        sources,
    )
    levels = np.array(
        [s.bead_free_level if np.isfinite(s.bead_free_level) else s.background_level for s in stats]
    )
    variances = np.array([s.noise for s in stats]) ** 2
    fit = {}
    if len(stats) >= 3 and np.ptp(levels) > 0:
        gain, read_var = np.polyfit(levels, variances, 1)
        fit = {
            "read_noise_adu": round(float(np.sqrt(max(read_var, 0.0))), 3),
            "gain_adu_per_count": round(float(max(gain, 0.0)), 5),
            "levels_adu": _pct(levels),
        }
    out["noise_model"] = _entry(
        fit,
        "variance = read_noise^2 + gain x level (ADU)",
        "least-squares line through per-frame (background level, noise variance)",
        sources,
    )
    out["noise_lag1_autocorrelation"] = _entry(
        _pct([s.lag1 for s in stats]),
        "",
        "lag-1 autocorrelation of the difference of consecutive frames (3 px high-pass; "
        "white noise gives about -0.02), "
        "in pixels bead-free in both",
        sources,
    )
    out["saturated_fraction"] = _entry(
        _pct([s.saturated_fraction for s in stats], qs=(50, 95, 100)),
        "",
        "fraction of pixels at the 12-bit ceiling (>= 4095 ADU), per frame",
        sources,
    )
    out["beads_per_frame"] = _entry(
        _pct([s.n_beads for s in stats]),
        "beads",
        "label-free detections (appearance.find_beads) per frame",
        sources,
    )
    totals = {c: sum(s.class_counts[c] for s in stats) for c in CLASSES}
    n_total = max(1, sum(totals.values()))
    out["class_fractions"] = _entry(
        {c: round(totals[c] / n_total, 4) for c in CLASSES},
        "",
        "appearance.classify on every detection",
        sources,
    )
    out["centre_contrast"] = _entry(
        _pct(np.concatenate([s.centre_contrast for s in stats]), qs=(1, 5, 25, 50, 75, 95, 99)),
        "",
        "mean (I - B) / B within R/3 of each detection",
        sources,
    )
    out["visibility"] = _entry(
        _pct(np.concatenate([s.visibility for s in stats]), qs=(1, 5, 25, 50, 75, 95, 99)),
        "noise sigmas",
        "peak |I - B| within R after a 1 px blur, over noise sigma",
        sources,
    )
    out["nearest_neighbour_diameters"] = _entry(
        _pct(nn, qs=(1, 5, 25, 50, 75, 95)),
        "bead diameters",
        f"nearest label-free detection, in units of the {diameter:.1f} px bead diameter",
        sources,
    )
    profiles = {}
    for cls in CLASSES:
        stack = [p for s in stats for p in s.profiles[cls]]
        if stack:
            arr = np.array(stack)
            profiles[cls] = {
                "n": len(stack),
                "mean": [round(float(v), 4) for v in arr.mean(0)],
                "p10": [round(float(v), 4) for v in np.percentile(arr, 10, 0)],
                "p90": [round(float(v), 4) for v in np.percentile(arr, 90, 0)],
            }
    out["isolated_radial_profile"] = _entry(
        profiles,
        "contrast (I - B) / B per 1 px radius bin",
        "azimuthal mean around beads with no neighbour within 2 diameters, by class",
        sources,
    )
    out["light_ring"] = light_ring_entry(stats, rule, sources)
    by_class = {}
    for cls in CLASSES:
        vec = np.array([(dx, dy) for dx, dy, c in offsets if c == cls])
        if len(vec):
            mag = np.hypot(vec[:, 0], vec[:, 1])
            unit = vec / np.maximum(mag[:, None], 1e-9)
            mean_dir = unit.mean(0)
            by_class[cls] = {
                "n": len(vec),
                "magnitude_px": _pct(mag, qs=(10, 25, 50, 75, 90)),
                "direction_deg": round(float(np.degrees(np.arctan2(mean_dir[1], mean_dir[0]))), 1),
                "direction_consistency": round(float(np.hypot(*mean_dir)), 3),
            }
    out["spot_offset"] = _entry(
        by_class,
        "px (x right, y down)",
        "isolated beads: smoothed-maximum spot minus dark-ring centroid, by class",
        sources,
    )
    disp = np.concatenate([s.displacements for s in stats]) if stats else np.zeros((0, 2))
    out["frame_displacement_px"] = _entry(
        _pct(np.hypot(disp[:, 0], disp[:, 1]) if len(disp) else []),
        "px per frame",
        "isolated beads matched as mutual nearest neighbours in the next frame (< 0.6 diameter)",
        sources,
    )
    pairs = np.array([p for s in stats for p in s.elongations])
    blur = {}
    if len(pairs) > 2:
        blur = {
            "elongation": _pct(pairs[:, 0], qs=(25, 50, 75, 95)),
            "correlation_with_displacement": round(
                float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1]), 3
            ),
            "n": int(len(pairs)),
        }
    out["motion_blur"] = _entry(
        blur,
        "major/minor axis ratio",
        "|I - B| second moments of isolated beads vs their next-frame displacement",
        sources,
    )
    return out


def measurement_videos(cfg: dict) -> list[str]:
    """Training and validation experiments minus the test split and verified videos."""
    splits = experiment_splits(cfg)
    excluded = excluded_experiments(cfg)
    return [e for e in splits["train"] + splits["val"] if not matching_experiment(e, excluded)]


def run_measurements(cfg: dict, experiments: list[str] | None = None, log=print) -> dict:
    """Measure the given (default: all allowed) videos and return the calibration record."""
    rule = AppearanceRule.from_config(cfg)
    section = get(cfg, "measure")
    saturation = 2 ** get(cfg, "frame.bit_depth") - 1
    experiments = measurement_videos(cfg) if experiments is None else experiments
    stats: list[FrameStats] = []
    sources = []
    for experiment in experiments:
        check_allowed(cfg, experiment)
        path = find_video(cfg, experiment)
        n_pages = page_count(path)
        pages = np.linspace(0, n_pages - 2, section["frames_per_video"]).astype(int)
        for page in pages:
            frame = read_page(path, page)
            following = read_page(path, page + 1)
            stats.append(frame_statistics(frame, rule, saturation, following))
        sources.append(f"{path.name} pages {pages.tolist()}")
        log(
            f"{experiment}: {len(pages)} frames, "
            f"{sum(s.n_beads for s in stats[-len(pages):])} beads"
        )
    record = aggregate(stats, rule, sources)
    record["_rule"] = {
        "bead_radius_px": round(rule.bead_radius_px, 3),
        "background_sigma_diameters": rule.background_sigma_diameters,
        "centre_contrast_threshold": rule.centre_contrast_threshold,
        "faint_visibility": rule.faint_visibility,
        "min_visibility": rule.min_visibility,
        "min_side_dip": rule.min_side_dip,
    }
    return record


def load_calibration(cfg: dict) -> dict:
    """The calibration file ``write_calibration`` wrote (``measure.calibration_file``)."""
    path = resolve_path(cfg, "measure.calibration_file")
    if not path.exists():
        raise ConfigError(f"{path} is missing; run `python -m synthetic_data.cli measure`")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# Calibration records other commands add (pilot-calibrate); a new measurement keeps them.
KEPT_RECORDS = ("visibility_threshold",)
CALIBRATION_HEADER = (
    "# Label-free measurements of the real 2 um videos (synthetic_data/measure.py), plus the\n"
    "# records pilot-calibrate adds. Written by synthetic_data.cli; do not edit by hand.\n"
)


def _read_calibration(path: Path) -> dict:
    return (yaml.safe_load(path.read_text()) if path.exists() else None) or {}


def _write_calibration_file(path: Path, record: dict) -> None:
    atomic_write_text(path, CALIBRATION_HEADER + yaml.safe_dump(record, sort_keys=False, width=100))


def write_calibration(record: dict, path: Path) -> None:
    """Write a new measurement, keeping the records other commands added (KEPT_RECORDS)."""
    previous = _read_calibration(path)
    record = dict(record)
    for key in KEPT_RECORDS:
        if key in previous and key not in record:
            record[key] = previous[key]
    _write_calibration_file(path, record)


def update_calibration(path: Path, key: str, value) -> None:
    """Set one record (e.g. pilot-calibrate's ``visibility_threshold``), keeping the rest."""
    record = _read_calibration(path)
    record[key] = value
    _write_calibration_file(path, record)
