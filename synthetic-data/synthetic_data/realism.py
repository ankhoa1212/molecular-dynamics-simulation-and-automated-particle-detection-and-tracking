"""Realism report: the generator against real frames and the old renderer (U10).

Every comparison uses the label-free measurements of ``measure.py`` applied the same way
to real, generated and old-renderer frames. Synthetic frames are rendered at the real
appearance-class mix (``at_real_class_mix``), not the training oversampling:

- PSD similarity per band (``psd_similarity``, copied from
  ``verification/compare_renders.py``'s ``compute_psd_similarity``; a test pins the copy to
  the original), each synthetic frame against the real training frame nearest in bead count;
- RMS between the isolated bright bead's mean radial profile and the real one;
- the median and interquartile range of bright beads' centre contrast (appearance spread);
- the bright-spot offset distribution, nearest-neighbour spacing and appearance-class mix.

Numbers are reported as mean and spread over seeds; "beats" requires the gap to exceed the
spread (R4). The old renderer (``verification/render.py``, ``brightfield_fast``) runs in
``verification/.venv`` as a subprocess at the real scale: 0.045 um/px, 1 um bead radius.
"""

from __future__ import annotations

import copy
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from synthetic_data.appearance import BRIGHT, AppearanceRule, find_beads
from synthetic_data.compose import BrightTargets, real_bright_targets, render_frame
from synthetic_data.config import ConfigError, get, resolve_path
from synthetic_data.geometry import random_scene
from synthetic_data.library import Library
from synthetic_data.measure import (
    CLASSES,
    aggregate,
    frame_statistics,
    load_calibration,
    measurement_videos,
)
from synthetic_data.realdata import find_video, page_count, read_page

PSD_BANDS = ((0.0, 0.1), (0.1, 0.5), (0.5, 1.0))


# --- PSD similarity (copy of verification/compare_renders.py) -------------------------


def _psd_radial_profile(power_2d: np.ndarray) -> np.ndarray:
    """Radially averaged 1-D profile of a 2-D rfft2 power spectrum."""
    h, w = power_2d.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(2 * (w - 1))[None, :]
    freq = np.sqrt(fy**2 + fx**2)
    n_bins = min(h, w)
    edges = np.linspace(0.0, 0.5 * np.sqrt(2), n_bins + 1)
    index = np.clip(np.digitize(freq, edges) - 1, 0, n_bins - 1)
    inside = freq < edges[-1]
    sums = np.bincount(index[inside], power_2d[inside], minlength=n_bins)
    counts = np.bincount(index[inside], minlength=n_bins)
    return np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)


def _band_slice(profile: np.ndarray, lo: float, hi: float) -> np.ndarray:
    n = len(profile)
    i0 = max(0, min(int(np.floor(lo * 2 * n)), n - 1))
    i1 = max(i0 + 1, min(int(np.ceil(hi * 2 * n)), n))
    return profile[i0:i1]


def psd_similarity(synth: np.ndarray, real: np.ndarray) -> tuple[float, float, float]:
    """Correlation of radially averaged power spectra in the low, mid and high bands."""

    def norm(a):
        a = a.astype(np.float64)
        return (a - a.min()) / max(a.max() - a.min(), 1e-9)

    prof_s = _psd_radial_profile(np.abs(np.fft.rfft2(norm(synth))) ** 2)
    prof_r = _psd_radial_profile(np.abs(np.fft.rfft2(norm(real))) ** 2)
    out = []
    for lo, hi in PSD_BANDS:
        bs, br = _band_slice(prof_s, lo, hi), _band_slice(prof_r, lo, hi)
        if len(bs) < 2 or len(br) < 2 or bs.std() < 1e-12 or br.std() < 1e-12:
            out.append(float("nan"))
        else:
            out.append(float(np.corrcoef(bs, br)[0, 1]))
    return tuple(out)


# --- Frame sets ------------------------------------------------------------------------


@dataclass
class FrameSet:
    name: str
    adu: list[np.ndarray]  # camera-unit frames, for the label-free statistics
    png: list[np.ndarray]  # 8-bit frames, as the detectors see them
    counts: list[int]  # label-free bead count per frame


def _stretch(frame: np.ndarray) -> np.ndarray:
    return cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def real_frames(cfg: dict, per_video: int) -> FrameSet:
    rule = AppearanceRule.from_config(cfg)
    adu, png, counts = [], [], []
    for experiment in measurement_videos(cfg):
        path = find_video(cfg, experiment)
        for page in np.linspace(0, page_count(path) - 1, per_video).astype(int):
            frame = read_page(path, int(page))
            adu.append(frame)
            png.append(_stretch(frame))
            counts.append(len(find_beads(frame, rule)))
    return FrameSet("real", adu, png, counts)


def generated_frames(cfg: dict, library: Library, seed: int, n: int) -> FrameSet:
    rule = AppearanceRule.from_config(cfg)
    adu, png, counts = [], [], []
    for i in range(n):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 7_919, i]))
        scene = random_scene(cfg, rng, library.spec.crop_px / 2)
        frame = render_frame(cfg, library, scene, rng)
        adu.append(frame.adu.astype(np.float32))
        png.append(frame.png)
        counts.append(len(find_beads(frame.adu.astype(np.float32), rule)))
    return FrameSet(f"generator seed {seed}", adu, png, counts)


def old_renderer_frames(cfg: dict, dump: Path, n: int, out_dir: Path, seed: int) -> FrameSet:
    """Render ``n`` frames of ``dump`` with ``verification/render.py`` (brightfield_fast) at
    the real scale, in ``verification/.venv``. Raises if that venv or script is missing."""
    dump = Path(dump).resolve()  # the renderer runs in verification/, not the caller's cwd
    repo = resolve_path(cfg, "paths.lammps_parser_dir").parent
    verification = repo / "verification"
    python = verification / ".venv" / "bin" / "python"
    if not python.exists():
        raise ConfigError(
            f"old-renderer comparison needs {python}; run `uv sync` in verification/ "
            "(or symlink it from the main checkout in a worktree)"
        )
    with open(verification / "config.yaml", encoding="utf-8") as fh:
        vcfg = yaml.safe_load(fh)
    rule = AppearanceRule.from_config(cfg)
    scale_m = get(cfg, "scale.pixel_um") * 1e-6
    lines = open(dump, encoding="utf-8").read().split("ITEM: BOX BOUNDS", 1)[1].splitlines()[1:3]
    box = [float(b) - float(a) for a, b in (line.split()[:2] for line in lines)]
    px_per_sigma = rule.diameter_px
    synth = vcfg["synthetic"]
    synth.update(
        {
            "render_strategy": "brightfield_fast",
            "image_width": int(round(box[0] * px_per_sigma)),
            "image_height": int(round(box[1] * px_per_sigma)),
            "output_dir": str(out_dir / "frames"),
        }
    )
    bf = synth["brightfield"]
    old_res = float(bf["resolution"])
    bf["resolution"] = scale_m
    # Keep the old defocus range physically the same: z is in px of the voxel grid.
    for key in ("z_min_px", "z_max_px"):
        bf[key] = float(bf[key]) * old_res / scale_m
    bf["radius_min"] = bf["radius_max"] = get(cfg, "optics.bead_radius_um") * 1e-6
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / "old_renderer_config.yaml"
    config_path.write_text(yaml.safe_dump(vcfg, sort_keys=False))
    subprocess.run(
        [
            str(python),
            "render.py",
            "--config",
            str(config_path),
            "--lammps",
            str(dump),
            "--frames",
            str(n),
            "--seed",
            str(seed),
        ],
        cwd=verification,
        check=True,
    )
    pngs = sorted((out_dir / "frames").glob("frame_*.png"))[:n]
    if not pngs:
        raise ConfigError(f"old renderer wrote no frames to {out_dir / 'frames'}")
    png = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in pngs]
    # Its PNGs are already 8-bit; contrast statistics work on them directly.
    adu = [p.astype(np.float32) for p in png]
    return FrameSet("old renderer", adu, png, [len(find_beads(a, rule)) for a in adu])


# --- Metrics ---------------------------------------------------------------------------


def _crop_to(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return a[: shape[0], : shape[1]]


def psd_against_real(frames: FrameSet, real: FrameSet) -> np.ndarray:
    """PSD similarity of each frame against the real frame nearest in bead count."""
    out = []
    real_counts = np.asarray(real.counts)
    for png, count in zip(frames.png, frames.counts):
        ref = real.png[int(np.argmin(np.abs(real_counts - count)))]
        shape = (min(png.shape[0], ref.shape[0]), min(png.shape[1], ref.shape[1]))
        out.append(psd_similarity(_crop_to(png, shape), _crop_to(ref, shape)))
    return np.array(out)


def summarize_set(cfg: dict, frames: FrameSet, real_profile: np.ndarray | None) -> dict:
    """Label-free statistics of one frame set, in the calibration file's terms."""
    rule = AppearanceRule.from_config(cfg)
    saturation = 2 ** get(cfg, "frame.bit_depth") - 1
    stats = [frame_statistics(a, rule, saturation) for a in frames.adu]
    record = aggregate(stats, rule, [frames.name])
    out = {
        "class_fractions": record["class_fractions"]["value"],
        "nn_median_diameters": record["nearest_neighbour_diameters"]["value"].get("p50"),
        "spot_offset_median_px": record["spot_offset"]["value"]
        .get("bright", {})
        .get("magnitude_px", {})
        .get("p50"),
        "beads_per_frame": float(np.mean([s.n_beads for s in stats])),
    }
    # Spread of bright-bead appearance: real bright beads span a range of centre contrasts
    # (depth and illumination), and matching only the mean profile can hide a wrong spread.
    contrast = np.concatenate([s.centre_contrast for s in stats])
    bright = contrast[contrast >= rule.centre_contrast_threshold]
    if len(bright):
        q25, q50, q75 = np.percentile(bright, [25, 50, 75])
        out["bright_centre_contrast_median"] = float(q50)
        out["bright_centre_contrast_iqr"] = float(q75 - q25)
    profile = record["isolated_radial_profile"]["value"].get("bright")
    if profile and real_profile is not None:
        n = min(len(profile["mean"]), len(real_profile))
        out["profile_rms"] = float(
            np.sqrt(np.mean((np.array(profile["mean"][:n]) - real_profile[:n]) ** 2))
        )
        out["bright_profile"] = profile["mean"]
    return out


def compare(groups: dict[str, list[dict]], key: str) -> dict:
    """Mean and seed spread of ``key`` per group."""
    out = {}
    for name, runs in groups.items():
        values = np.array([r[key] for r in runs if r.get(key) is not None], dtype=float)
        if len(values):
            out[name] = {
                "mean": float(values.mean()),
                "spread": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
            }
    return out


def beats(a: dict, b: dict, higher_is_better: bool) -> bool | None:
    """True if ``a`` beats ``b`` by more than the larger seed spread; None if unknown."""
    spreads = [v for v in (a["spread"], b["spread"]) if np.isfinite(v)]
    if not spreads:
        return None
    spread = max(spreads)
    gap = (a["mean"] - b["mean"]) if higher_is_better else (b["mean"] - a["mean"])
    return bool(gap > spread)


def fit_appearance(
    library: Library,
    blurs: list[float],
    condenser_nas: list[float],
    rule: AppearanceRule,
    max_centre_contrast: float,
    targets: BrightTargets,
    caps: np.ndarray | None = None,
    top: int = 10,
) -> list[dict]:
    """Rank (blur, condenser NA) by how well the fitted bright mix (``fit_bright_mix``)
    reproduces the real bright beads: spot offset and centre contrast distributions and the
    isolated mean radial profile (label-free, R17). The score is the sum of the three
    residuals (largest CDF errors and profile RMS, all on a 0-1 scale)."""
    from synthetic_data.compose import (
        centre_contrasts,
        fit_bright_mix,
        library_profiles,
        mix_residuals,
        optical_classes,
    )

    rows = []
    for blur in blurs:
        lib = library.blurred(blur) if blur > 0 else library
        classes = optical_classes(lib, rule, max_centre_contrast)
        centres = centre_contrasts(lib, rule)
        for nac in condenser_nas:
            a = lib.spec.condenser_nas.index(nac)
            profiles = library_profiles(lib, a, len(targets.profile))
            try:
                mix = fit_bright_mix(
                    classes, centres, lib.spot_shift_px, profiles, a, targets, caps
                )
            except ConfigError:
                continue  # no depth is bright at every offset here
            res = mix_residuals(
                mix, classes, centres, lib.spot_shift_px, profiles, a, targets, caps
            )
            z = np.asarray(lib.spec.depths_um)
            rows.append(
                {
                    "score": sum(res.values()),
                    **res,
                    "blur_px": blur,
                    "condenser_na": nac,
                    "depths_um": {
                        f"{z[i]:.1f}": round(float(w), 3)
                        for i, w in enumerate(mix.depth_weights)
                        if w > 0.02
                    },
                    "offsets_na": {
                        f"{o:g}": round(float(w), 3)
                        for o, w in zip(lib.spec.offsets_na, mix.offset_weights)
                        if w > 0.02
                    },
                }
            )
    rows.sort(key=lambda r: r["score"])
    return rows[:top]


def real_bright_profile(cfg: dict) -> np.ndarray:
    return real_bright_targets(cfg).profile


def at_real_class_mix(cfg: dict) -> dict:
    """``cfg`` with ``compose.class_mix`` set to the measured real class fractions.

    Training oversamples faint and dark beads (``compose.class_mix``); real frames are about
    98% bright. Realism is judged at the real mix, so the comparison measures the optics and
    scenes, not that deliberate oversampling (whose defocus halos real frames rarely show).
    """
    try:
        fractions = load_calibration(cfg)["class_fractions"]["value"]
    except KeyError as error:
        raise ConfigError("calibration file has no class fractions") from error
    out = copy.deepcopy(cfg)
    out["compose"]["class_mix"] = {c: float(fractions[c]) for c in CLASSES}
    return out


def write_report(out: Path, result: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "realism.json").write_text(json.dumps(result, indent=2, default=float))
    lines = ["# Realism report", ""]
    lines.append("| metric | " + " | ".join(result["groups"]) + " |")
    lines.append("|---|" + "---|" * len(result["groups"]))
    for metric, by_group in result["metrics"].items():
        cells = []
        for g in result["groups"]:
            v = by_group.get(g)
            cells.append("-" if v is None else f"{v['mean']:.3f} ± {v['spread']:.3f}")
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    lines += ["", "Real reference: " + json.dumps(result["real"]), ""]
    for line in result["verdicts"]:
        lines.append(f"- {line}")
    path = out / "realism.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def run_report(
    cfg: dict,
    library: Library,
    seeds: list[int],
    frames_per_seed: int,
    real_per_video: int,
    old_dump: Path | None,
    log=print,
) -> Path:
    out = resolve_path(cfg, "output_dir") / "realism"
    profile = real_bright_profile(cfg)
    real = real_frames(cfg, real_per_video)
    log(f"real: {len(real.png)} frames")
    groups: dict[str, list[dict]] = {"generator": [], "old renderer": []}
    generator_cfg = at_real_class_mix(cfg)
    log(f"generator class mix (real): {generator_cfg['compose']['class_mix']}")
    for seed in seeds:
        gen = generated_frames(generator_cfg, library, seed, frames_per_seed)
        summary = summarize_set(cfg, gen, profile)
        psd = psd_against_real(gen, real)
        summary.update(
            {"psd_mid": float(np.nanmean(psd[:, 1])), "psd_high": float(np.nanmean(psd[:, 2]))}
        )
        groups["generator"].append(summary)
        log(f"generator seed {seed}: psd_mid {summary['psd_mid']:.3f}")
        if old_dump is not None:
            old = old_renderer_frames(cfg, old_dump, frames_per_seed, out / f"old_seed{seed}", seed)
            summary = summarize_set(cfg, old, profile)
            psd = psd_against_real(old, real)
            summary.update(
                {"psd_mid": float(np.nanmean(psd[:, 1])), "psd_high": float(np.nanmean(psd[:, 2]))}
            )
            groups["old renderer"].append(summary)
            log(f"old renderer seed {seed}: psd_mid {summary['psd_mid']:.3f}")
    groups = {k: v for k, v in groups.items() if v}
    metrics = {
        key: compare(groups, key)
        for key in (
            "psd_mid",
            "psd_high",
            "profile_rms",
            "nn_median_diameters",
            "spot_offset_median_px",
            "bright_centre_contrast_median",
            "bright_centre_contrast_iqr",
        )
    }
    verdicts = []
    gen_psd = metrics["psd_mid"].get("generator")
    if gen_psd:
        verdicts.append(
            f"PSD mid-band {gen_psd['mean']:.3f} vs the 0.85 bar: {'met' if gen_psd['mean'] >= 0.85 else 'not met'}"
        )
    if "old renderer" in groups:
        for metric, higher in (("psd_mid", True), ("profile_rms", False)):
            a, b = metrics[metric].get("generator"), metrics[metric].get("old renderer")
            if a and b:
                verdicts.append(
                    f"{metric}: generator beats the old renderer beyond seed spread: {beats(a, b, higher)}"
                )
    real_summary = summarize_set(cfg, real, profile)
    result = {
        "groups": list(groups),
        "metrics": metrics,
        "class_fractions": {g: [r["class_fractions"] for r in runs] for g, runs in groups.items()},
        "real": {k: v for k, v in real_summary.items() if k != "bright_profile"},
        "real_bright_profile": profile.tolist(),
        "generator_bright_profiles": [r.get("bright_profile") for r in groups["generator"]],
        "verdicts": verdicts,
    }
    write_side_by_side(real, groups, out, generator_cfg, library, seeds[0])
    return write_report(out, result)


def write_side_by_side(
    real: FrameSet, groups: dict, out: Path, cfg: dict, library: Library, seed: int
) -> None:
    """A 600 px crop of a real frame next to a generated one at similar density."""
    gen = generated_frames(cfg, library, seed, 1)
    ref = real.png[int(np.argmin(np.abs(np.asarray(real.counts) - gen.counts[0])))]
    size = 600
    tiles = [ref[:size, :size], gen.png[0][:size, :size]]
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "side_by_side.png"), np.hstack(tiles))
