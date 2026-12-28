"""Render one synthetic frame from a scene, the bead library and the configured ranges (U7).

Per frame: condenser NA, illumination offset and direction, background level and a gentle
illumination gradient. Per bead: an appearance class (by the configured mix) and a depth
among the library depths that give that class. Bright depths and the offset follow
``fit_bright_mix``, so pooled spot shifts and centre contrasts match the real ones.

Each bead's library image is rotated so its bright spot points along the frame's
offset direction, shifted so the bead is seen at its sub-pixel scene position (which is
also its label), and its contrast (image - 1) is added to the canvas. The frame is
background x (1 + canvas), with Poisson-like shot noise and read noise in 12-bit ADU,
clipped at the camera ceiling, then min-max stretched to 8 bits exactly as
``data-setup/extract_frames.py`` does for the real frames.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import nnls

from synthetic_data.appearance import (
    BRIGHT,
    DARK,
    FAINT,
    AppearanceRule,
    core_offsets,
    measure_beads,
)
from synthetic_data.config import ConfigError, get, resolve_path
from synthetic_data.geometry import Scene
from synthetic_data.library import Library, radial_profile_of
from synthetic_data.measure import load_calibration

CLASSES = (BRIGHT, FAINT, DARK)


@dataclass(frozen=True)
class FrameParams:
    condenser_na: float
    offset_na: float
    direction_deg: float  # image coordinates: 0 = +x, 90 = +y (down)
    background_adu: float
    gradient: tuple[float, float]  # fractional illumination change across the frame in x, y
    read_noise_adu: float
    gain_adu_per_count: float


@dataclass
class Frame:
    adu: np.ndarray  # uint16, 12-bit camera values
    png: np.ndarray  # uint8, per-frame min-max stretch
    params: FrameParams
    beads: dict = field(default_factory=dict)  # column -> array, one row per scene bead


def centre_contrasts(library: Library, rule: AppearanceRule) -> np.ndarray:
    """Noise-free centre contrast of every library entry (n_depths, n_nac, n_offsets): mean
    contrast within R/3 of the centre, as ``appearance.measure_beads`` takes it."""
    c = library.images.shape[-1] // 2
    dx, dy = core_offsets(rule)
    return library.images[..., c + dy, c + dx].mean(axis=-1) - 1.0


def optical_classes(
    library: Library, rule: AppearanceRule, max_centre_contrast: float
) -> np.ndarray:
    """Noise-free class of every library entry (n_depths, n_nac, n_offsets), or "" if unusable.

    Uses the same centre-contrast rule as real beads. Bright entries whose centre is more
    than ``max_centre_contrast`` above background (the ball-lens caustic at low condenser
    NA) are excluded, since real beads never get that bright.
    """
    centre = centre_contrasts(library, rule)
    t = rule.centre_contrast_threshold
    out = np.where(centre >= t, BRIGHT, np.where(centre <= -t, DARK, FAINT)).astype(object)
    out[centre > max_centre_contrast] = ""
    return out


def _percentile_points(quantiles: dict) -> tuple[np.ndarray, np.ndarray]:
    """``{p10: v, ...}`` as (probabilities, values), sorted."""
    qs = sorted((float(k[1:]) / 100.0, float(v)) for k, v in quantiles.items())
    return np.array([q for q, _ in qs]), np.array([v for _, v in qs])


def _simplex_nnls(rows: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Non-negative least squares for ``rows @ w = target`` with ``sum(w) = 1``."""
    big = 100.0  # weight of the sum-to-one row
    a = np.vstack([rows, np.full(rows.shape[1], big)])
    w, _ = nnls(a, np.append(target, big))
    return w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))


@dataclass(frozen=True)
class BrightTargets:
    """Measured statistics of real bright beads that ``fit_bright_mix`` reproduces."""

    spot_offset_px: dict  # percentiles {p10: px, ...} of the bright-spot offset magnitude
    centre_contrast: dict  # percentiles of the centre contrast
    profile: np.ndarray  # mean contrast of isolated bright beads per 1 px radius bin from 0
    light_ring_max: float  # strongest light ring a depth may give (config, not measured)


# Real centre-contrast percentiles used as targets. The lowest sit at the cut
# ``appearance.locate_beads`` makes, not at a property of the beads, so the fit starts at p25.
CONTRAST_PERCENTILES = ("p25", "p50", "p75", "p95")


def real_bright_targets(cfg: dict) -> BrightTargets:
    """Targets from the calibration file ``measure`` writes (no copies in config to drift)."""
    record = load_calibration(cfg)
    try:
        contrast = record["centre_contrast"]["value"]
        return BrightTargets(
            spot_offset_px=record["spot_offset"]["value"]["magnitude_px"],
            centre_contrast={k: contrast[k] for k in CONTRAST_PERCENTILES},
            profile=np.array(record["isolated_radial_profile"]["value"]["mean"]),
            light_ring_max=get(cfg, "compose.max_light_ring"),
        )
    except KeyError as error:
        raise ConfigError(
            f"calibration file lacks {error}; rerun `python -m synthetic_data.cli measure`"
        ) from error


def typical_light_ring(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Real beads' typical light-ring height by centre contrast, as (centre contrasts,
    heights), from the calibration file; ``Library.prepared`` lowers the model's rings to it.

    Beads dimmer than ``locate_min_contrast`` aren't measured. Real rings shrink with the
    centre contrast, so below the dimmest measured group the height falls to 0 at contrast 0
    rather than staying at that group's height, which would ring grey-centred beads visibly.
    """
    try:
        typical = load_calibration(cfg)["light_ring"]["value"]["typical"]
        return np.array([0.0, *typical["centre_contrast"]]), np.array([0.0, *typical["height"]])
    except KeyError as error:
        raise ConfigError(
            f"calibration file lacks {error} (typical light_ring); rerun "
            "`python -m synthetic_data.cli measure`"
        ) from error


@dataclass(frozen=True)
class BrightMix:
    """How bright-centred beads are drawn at one condenser NA."""

    depth_weights: np.ndarray  # (n_depths,) probability per library depth; 0 off the support
    offset_weights: np.ndarray  # (n_offsets,) probability of each illumination offset per frame
    usable: np.ndarray  # (n_depths,) bool: bright at every offset, light ring within the limit


def library_profiles(library: Library, nac_index: int, n: int) -> np.ndarray:
    """Radial contrast profile of every entry at one condenser NA, (n_depths, n_offsets, n)."""
    images = library.images[:, nac_index]
    out = np.empty(images.shape[:2] + (n,))
    for i, b in np.ndindex(*images.shape[:2]):
        out[i, b] = radial_profile_of(images[i, b].astype(np.float64), n) - 1.0
    return out


PROFILE_STEP_PX = 3  # profile radii used by the fit: every 3 px, as the profile is smooth


def usable_bright_depths(
    classes: np.ndarray, rings: np.ndarray, nac_index: int, light_ring_max: float
) -> np.ndarray:
    """Mask (n_depths,) of the depths bright beads may use at one condenser NA: bright, and
    with a light ring no stronger than ``light_ring_max``, at every offset. ``rings``:
    ``Library.light_ring``, the heights the optics gave, before they are lowered.

    From about 0 to +0.3 um the model gives a dim centre inside a light ring of 0.08-0.19.
    Real dim beads have no such ring, nor the sharp dark edge inside it, which lowering the
    ring leaves. The pooled statistics barely register a minority of such beads, so the fit
    would use these depths to supply its dim beads.
    """
    bright = np.all(classes[:, nac_index, :] == BRIGHT, axis=1)
    if not bright.any():
        raise ConfigError("no library depth is bright-centred at every offset")
    usable = bright & np.all(rings[:, nac_index, :] <= light_ring_max, axis=1)
    if not usable.any():
        raise ConfigError(
            f"no bright library depth has a light ring within {light_ring_max} "
            "(compose.max_light_ring)"
        )
    return usable


def _mix_terms(
    usable: np.ndarray,
    centres: np.ndarray,
    shifts: np.ndarray,
    profiles: np.ndarray,
    nac_index: int,
    targets: BrightTargets,
    caps: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]:
    """Support depths and, per statistic, (K, Z, B) terms whose p(z) p(b)-weighted sums must
    equal the (K,) target. Every statistic is a mean over the pooled beads, so each term is
    linear in p(z) for fixed p(b) and vice versa. ``caps``: the camera ceiling as contrast
    over the frames' backgrounds (``clip_caps``); contrast and profile are then averaged
    over those clips, as the real ones were measured on clipped frames."""
    support = np.flatnonzero(usable)
    s = np.abs(shifts[support, nac_index, :])  # (Z, B)
    measurable = np.isfinite(s)
    sp, sx = _percentile_points(targets.spot_offset_px)
    cp, cx = _percentile_points(targets.centre_contrast)
    # Shift: only beads with a measurable spot count, as in the real measurement:
    # sum p(z) p(b) [1(shift <= x) - q] measurable = 0.
    shift_terms = (
        (measurable & (np.nan_to_num(s, nan=np.inf) <= sx[:, None, None])) - sp[:, None, None]
    ) * measurable
    n = min(len(targets.profile), profiles.shape[-1])
    radii = np.arange(0, n, PROFILE_STEP_PX)
    centre = centres[support, nac_index, :][None]  # (1, Z, B)
    profile = np.moveaxis(profiles[support][:, :, radii], 2, 0)[None]  # (1, R, Z, B)
    if caps is not None:
        centre = np.minimum(centre, caps[:, None, None])
        profile = np.minimum(profile, caps[:, None, None, None])
    contrast_terms = (centre[None] <= cx[:, None, None, None]).mean(axis=1)
    profile_terms = profile.mean(axis=0)
    return support, [
        ("spot_offset_cdf", shift_terms, np.zeros(len(sx))),
        ("centre_contrast_cdf", contrast_terms, cp),
        ("profile", profile_terms, targets.profile[radii]),
    ]


def fit_bright_mix(
    usable: np.ndarray,
    centres: np.ndarray,
    shifts: np.ndarray,
    profiles: np.ndarray,
    nac_index: int,
    targets: BrightTargets,
    caps: np.ndarray | None = None,
    iterations: int = 100,
) -> BrightMix:
    """Depth and offset weights for bright beads so that, pooled over frames, their spot
    offset and centre contrast distributions and their mean radial profile match the real
    ones (``targets``).

    Uniform depths do not: a bead's spot shift, brightness and outer fringe depend strongly
    on its depth (at 0.6-0.8 um any offset moves the spot 5-7 px; at 2.5 um under 3 px, but
    with a light fringe one diameter out that real beads lack), and real beads sediment, so
    their depths cluster. ``usable`` is ``usable_bright_depths``, judged at every offset, so
    a bead's depth never depends on the frame's offset. Depth is per bead and offset per frame, so
    each pooled statistic is bilinear; with one factor fixed it is linear in the other, and
    alternating simplex-constrained NNLS solves it. ``centres``, ``shifts``: (n_depths,
    n_nac, n_offsets); ``profiles``: (n_depths, n_offsets, n) at ``nac_index``; ``caps``:
    see ``_mix_terms``.
    """
    support, terms = _mix_terms(usable, centres, shifts, profiles, nac_index, targets, caps)
    target = np.concatenate([t for _, _, t in terms])
    stacked = np.concatenate([x for _, x, _ in terms])  # (K, Z, B)
    pz = np.full(len(support), 1.0 / len(support))
    pb = np.full(stacked.shape[2], 1.0 / stacked.shape[2])
    for _ in range(iterations):
        pz = _simplex_nnls(stacked @ pb, target)
        pb = _simplex_nnls(np.einsum("kzb,z->kb", stacked, pz), target)
    depth_weights = np.zeros(len(usable))
    depth_weights[support] = pz
    return BrightMix(depth_weights=depth_weights, offset_weights=pb, usable=usable)


def mix_residuals(
    mix: BrightMix,
    usable: np.ndarray,
    centres: np.ndarray,
    shifts: np.ndarray,
    profiles: np.ndarray,
    nac_index: int,
    targets: BrightTargets,
    caps: np.ndarray | None = None,
) -> dict:
    """How far the mix's pooled statistics are from the targets: the largest CDF error at
    the measured percentiles (shift, contrast) and the profile RMS."""
    support, terms = _mix_terms(usable, centres, shifts, profiles, nac_index, targets, caps)
    w = mix.depth_weights[support][:, None] * mix.offset_weights[None, :]
    out = {}
    for name, x, t in terms:
        got = np.einsum("kzb,zb->k", x, w)
        if name == "spot_offset_cdf":
            # The terms are (1(shift <= x) - q) x measurable, so got / measurable mass is the
            # pooled CDF minus its target.
            mass = (w * np.isfinite(shifts[support, nac_index, :])).sum()
            out[name] = float(np.max(np.abs(got / max(mass, 1e-12))))
        elif name == "profile":
            out["profile_rms"] = float(np.sqrt(np.mean((got - t) ** 2)))
        else:
            out[name] = float(np.max(np.abs(got - t)))
    return out


def clip_caps(cfg: dict, n: int = 16) -> np.ndarray:
    """The camera ceiling as contrast, ceiling / background - 1, over ``n`` backgrounds
    spread evenly across ``compose.background_adu`` (as frames draw it)."""
    ceiling = 2 ** get(cfg, "frame.bit_depth") - 1
    lo, hi = get(cfg, "compose.background_adu")
    return ceiling / np.linspace(lo, hi, n) - 1.0


_MIX_CACHE: "weakref.WeakKeyDictionary[Library, dict]" = weakref.WeakKeyDictionary()


def bright_mix(cfg: dict, library: Library, classes: np.ndarray, nac_index: int) -> BrightMix:
    """``fit_bright_mix`` against the calibration file, computed once per library and NA."""
    if library.spot_shift_px is None or library.light_ring is None:
        raise ConfigError("library has no spot-shift or light-ring sweep; use Library.prepared")
    rule = AppearanceRule.from_config(cfg)
    path = resolve_path(cfg, "measure.calibration_file")
    key = (
        nac_index,
        str(path),
        path.stat().st_mtime_ns if path.exists() else None,
        rule,
        get(cfg, "compose.max_centre_contrast"),
        get(cfg, "compose.max_light_ring"),
        tuple(clip_caps(cfg)),
    )
    cache = _MIX_CACHE.setdefault(library, {})
    if key not in cache:
        targets = real_bright_targets(cfg)
        cache[key] = fit_bright_mix(
            usable_bright_depths(classes, library.light_ring, nac_index, targets.light_ring_max),
            centre_contrasts(library, rule),
            library.spot_shift_px,
            library_profiles(library, nac_index, len(targets.profile)),
            nac_index,
            targets,
            clip_caps(cfg),
        )
    return cache[key]


def draw_frame_params(
    cfg: dict, library: Library, rng: np.random.Generator, classes: np.ndarray | None = None
) -> FrameParams:
    comp = get(cfg, "compose")
    if classes is None:
        classes = optical_classes(
            library, AppearanceRule.from_config(cfg), comp["max_centre_contrast"]
        )
    lo, hi = comp["condenser_na"]
    candidates = [v for v in library.spec.condenser_nas if lo - 1e-9 <= v <= hi + 1e-9]
    if not candidates:
        raise ConfigError(
            f"compose.condenser_na {comp['condenser_na']} contains no library value "
            f"{library.spec.condenser_nas}"
        )
    nac = float(rng.choice(candidates))
    a = library.spec.condenser_nas.index(nac)
    weights = bright_mix(cfg, library, classes, a).offset_weights
    g = comp["illumination_gradient"]
    return FrameParams(
        condenser_na=nac,
        offset_na=float(library.spec.offsets_na[rng.choice(len(weights), p=weights)]),
        direction_deg=float(rng.uniform(0.0, 360.0)),
        background_adu=float(rng.uniform(*comp["background_adu"])),
        gradient=(float(rng.uniform(-g, g)), float(rng.uniform(-g, g))),
        read_noise_adu=float(comp["read_noise_adu"]),
        gain_adu_per_count=float(comp["gain_adu_per_count"]),
    )


def faint_intervals(centre: np.ndarray, column: np.ndarray, threshold: float) -> np.ndarray:
    """Depth ranges, as (start, end) in bins, where a bead's centre contrast is faint.

    ``centre``: centre contrast per depth bin; ``column``: the bins' classes. ``lookup``
    interpolates images linearly in depth, so contrast is linear between two bins and the
    range within ``threshold`` of zero is exact. It is narrower than a bin (contrast rises
    steeply through focus), so picking whole faint bins can find none. Ranges beside an
    unusable bin ("") are left out.
    """
    out = []
    for i in range(len(centre) - 1):
        if "" in (column[i], column[i + 1]):
            continue
        c0, slope = centre[i], centre[i + 1] - centre[i]
        if slope == 0:
            ends = (0.0, 1.0) if abs(c0) < threshold else (0.0, 0.0)
        else:
            ends = np.clip(sorted(((-threshold - c0) / slope, (threshold - c0) / slope)), 0, 1)
        if ends[1] > ends[0]:
            out.append((i + ends[0], i + ends[1]))
    return np.array(out).reshape(-1, 2)


def draw_depths(
    classes: np.ndarray,
    library: Library,
    rule: AppearanceRule,
    nac_index: int,
    offset_index: int,
    mix: dict,
    n: int,
    rng: np.random.Generator,
    bright: BrightMix | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per bead: optical class by ``mix``, then a depth that gives that class: bright by
    the fitted ``bright`` mix when given (only its usable depths), dark uniformly over its
    bins, faint uniformly over ``faint_intervals``. A class in ``mix`` that no depth gives
    is an error; leaving it out would quietly change the mix."""
    depths = np.asarray(library.spec.depths_um)
    step = depths[1] - depths[0] if len(depths) > 1 else 0.0
    column = classes[:, nac_index, offset_index]
    wanted = [c for c in CLASSES if mix.get(c, 0) > 0]
    if not wanted:
        raise ConfigError("compose.class_mix has no class with a positive share")
    centre = centre_contrasts(library, rule)[:, nac_index, offset_index]
    faint = faint_intervals(centre, column, rule.centre_contrast_threshold)
    allowed = {c: column == c for c in CLASSES}
    if bright is not None:
        allowed[BRIGHT] = allowed[BRIGHT] & bright.usable
    missing = [c for c in wanted if not (len(faint) if c == FAINT else np.any(allowed[c]))]
    if missing:
        raise ConfigError(
            f"compose.class_mix asks for {', '.join(missing)} beads, but no usable library "
            f"depth gives them at condenser NA {library.spec.condenser_nas[nac_index]}, "
            f"offset {library.spec.offsets_na[offset_index]}"
        )
    weights = np.array([mix[c] for c in wanted], dtype=float)
    chosen = rng.choice(len(wanted), size=n, p=weights / weights.sum())
    out = np.empty(n)
    for k, cls in enumerate(wanted):
        sel = chosen == k
        if cls == FAINT:
            width = faint[:, 1] - faint[:, 0]
            pick = rng.choice(len(faint), size=sel.sum(), p=width / width.sum())
            position = rng.uniform(faint[pick, 0], faint[pick, 1])
            out[sel] = np.interp(position, np.arange(len(depths)), depths)
            continue
        same = allowed[cls]
        idx = np.flatnonzero(same)
        p = None
        if cls == BRIGHT and bright is not None and bright.depth_weights[idx].sum() > 0:
            p = bright.depth_weights[idx] / bright.depth_weights[idx].sum()
        bins = rng.choice(idx, size=sel.sum(), p=p)
        # Jitter within half a step, but only toward a neighbouring bin the class may use:
        # lookup interpolates linearly in depth, so blending toward another class (or an
        # excluded caustic or ringed bin) would give an appearance the draw didn't choose.
        down = np.where((bins > 0) & same[np.maximum(bins - 1, 0)], -0.5 * step, 0.0)
        up = np.where(
            (bins < len(depths) - 1) & same[np.minimum(bins + 1, len(depths) - 1)], 0.5 * step, 0.0
        )
        out[sel] = depths[bins] + rng.uniform(down, up)
    return out, np.array([wanted[k] for k in chosen], dtype=object)


def place_bead(
    canvas: np.ndarray, contrast: np.ndarray, x: float, y: float, angle_deg: float
) -> None:
    """Rotate ``contrast`` about its centre by ``angle_deg`` (image coordinates, so +x turns
    toward +y), shift it to sub-pixel ``(x, y)``, and add it to ``canvas`` in place."""
    size = contrast.shape[0]
    c = size // 2
    ix, iy = int(math.floor(x)), int(math.floor(y))
    fx, fy = x - ix, y - iy
    # cv2's positive angle turns +x toward -y in image coordinates, hence the minus sign.
    matrix = cv2.getRotationMatrix2D((float(c), float(c)), -angle_deg, 1.0)
    matrix[:, 2] += (fx, fy)
    placed = cv2.warpAffine(
        contrast.astype(np.float32),
        matrix,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    h, w = canvas.shape
    x0, y0 = ix - c, iy - c
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x0 + size, w), min(y0 + size, h)
    if xa >= xb or ya >= yb:
        return
    canvas[ya:yb, xa:xb] += placed[ya - y0 : yb - y0, xa - x0 : xb - x0]


def stretch_to_uint8(frame: np.ndarray) -> np.ndarray:
    """Per-frame min-max to 0-255, as ``data-setup/extract_frames.py`` (cv2.NORM_MINMAX)."""
    return cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def render_frame(
    cfg: dict,
    library: Library,
    scene: Scene,
    rng: np.random.Generator,
    params: FrameParams | None = None,
    depths: np.ndarray | None = None,
    classes: np.ndarray | None = None,
) -> Frame:
    """Render ``scene``. ``params``/``depths`` override the random draws (sequence mode)."""
    comp = get(cfg, "compose")
    rule = AppearanceRule.from_config(cfg)
    w, h = get(cfg, "frame.width_px"), get(cfg, "frame.height_px")
    ceiling = 2 ** get(cfg, "frame.bit_depth") - 1
    if classes is None:
        classes = optical_classes(library, rule, comp["max_centre_contrast"])
    params = draw_frame_params(cfg, library, rng, classes) if params is None else params
    a = library.spec.condenser_nas.index(params.condenser_na)
    b = library.spec.offsets_na.index(params.offset_na)
    if depths is None:
        mix = bright_mix(cfg, library, classes, a)
        depths, _ = draw_depths(
            classes, library, rule, a, b, comp["class_mix"], len(scene.xy), rng, mix
        )
    canvas = np.zeros((h, w), dtype=np.float32)
    for (x, y), z in zip(scene.xy, depths):
        image = library.lookup(float(z), params.condenser_na, params.offset_na)
        place_bead(canvas, image - 1.0, float(x), float(y), params.direction_deg)
    gx, gy = params.gradient
    xs = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
    ys = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
    background = params.background_adu * (1.0 + gx * xs + gy * ys)
    clean = np.clip(background * (1.0 + canvas), 0.0, None)
    sigma = np.sqrt(params.read_noise_adu**2 + params.gain_adu_per_count * clean)
    noisy = clean + rng.standard_normal(clean.shape, dtype=np.float32) * sigma
    adu = np.clip(np.rint(noisy), 0, ceiling).astype(np.uint16)
    measured = measure_beads(adu.astype(np.float32), scene.xy, rule)
    return Frame(
        adu=adu,
        png=stretch_to_uint8(adu),
        params=params,
        beads={
            "id": scene.ids,
            "x": scene.xy[:, 0],
            "y": scene.xy[:, 1],
            "depth_um": np.asarray(depths, dtype=float),
            "visibility": measured.visibility,
            "class": measured.classes,
            "in_frame": scene.in_frame,
            "near_edge": scene.near_edge,
        },
    )
