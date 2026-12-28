"""Tracked sequences with persistent IDs and true trajectories (U9).

A sequence is consecutive frames of one U12 LAMMPS run seen through one fixed window,
with one illumination setup (condenser NA, spot offset and direction, background drawn
once). Every ``stride`` dumps make one camera frame; the stride makes isolated beads move
the measured median displacement per frame. Each bead's depth follows a reflected random
walk, so its centre can drift from bright to grey while its track continues (AE4).

Output under ``<output_dir>/sequences/<run>/``, in the formats ``verification/render.py``
writes for ``verification/benchmark.py``:

- ``frames/frame_<i>.png``;
- ``ground_truth.json``: per frame ``frame``, ``timestep``, ``n_particles``, ``positions``;
- ``ground_truth_tracks.csv``: ``frame, particle_id, x, y``;
- ``trajectories.csv``: every bead in every frame, labeled or not, with its LAMMPS atom id,
  track id, depth, visibility and class;
- ``params.json``.

Ground truth holds the labeled beads (in frame, visibility at or above the threshold),
the same policy as the training labels. A bead that leaves the window gets a new track
id if it comes back (its periodic image re-enters elsewhere), so tracks never jump.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from synthetic_data.appearance import BRIGHT, AppearanceRule
from synthetic_data.compose import (
    bright_mix,
    draw_depths,
    draw_frame_params,
    optical_classes,
    render_frame,
)
from synthetic_data.config import ConfigError, get, resolve_path
from synthetic_data.export import labeled_mask
from synthetic_data.files import atomic_write_text, run_entropy
from synthetic_data.geometry import Trajectory, current_scenes, lammps_window, load_trajectory
from synthetic_data.lammps_runs import check_scene
from synthetic_data.library import Library

# Written after the frames, params.json last: its presence marks a complete sequence.
SEQUENCE_FILES = ("ground_truth.json", "ground_truth_tracks.csv", "trajectories.csv", "params.json")


def isolated_displacement_px(cfg: dict, traj: Trajectory, stride: int, frames: int = 50) -> float:
    """Median per-step displacement (px) of beads with no neighbour within 2 diameters."""
    px_per_sigma = 2.0 * get(cfg, "optics.bead_radius_um") / get(cfg, "scale.pixel_um")
    box = np.asarray(traj.box)
    steps = []
    last = min(len(traj.positions) - stride, frames * stride)
    for f in range(0, max(last, 0), stride):
        p = traj.positions[f]
        d, _ = cKDTree(p, boxsize=traj.box).query(p, k=2)
        alone = d[:, 1] > 2.0
        step = traj.positions[f + stride][alone] - p[alone]
        step -= box * np.round(step / box)
        steps.append(np.hypot(step[:, 0], step[:, 1]))
    if not steps:
        raise ConfigError("trajectory too short to measure displacement")
    steps = np.concatenate(steps)
    if not len(steps):
        raise ConfigError("trajectory has no isolated beads to measure displacement on")
    return float(np.median(steps) * px_per_sigma)


def choose_stride(cfg: dict, traj: Trajectory, target_px: float) -> int:
    """Dumps per camera frame so isolated beads move ``target_px`` per frame.

    Brownian displacement grows as the square root of time, so the stride scales as the
    squared ratio of target to one-dump displacement.
    """
    one = isolated_displacement_px(cfg, traj, 1)
    return max(1, int(round((target_px / one) ** 2)))


def reflect(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Fold values back into [lo, hi] (mirror at both ends)."""
    span = hi - lo
    folded = np.mod(values - lo, 2 * span)
    return lo + np.where(folded > span, 2 * span - folded, folded)


def depth_walk(
    start: np.ndarray, n_frames: int, step_um: float, lo: float, hi: float, rng: np.random.Generator
) -> np.ndarray:
    """Reflected Gaussian random walk per bead, shape (n_frames, n_beads)."""
    out = np.empty((n_frames, len(start)))
    out[0] = reflect(start, lo, hi)
    for t in range(1, n_frames):
        out[t] = reflect(out[t - 1] + rng.normal(0.0, step_um, len(start)), lo, hi)
    return out


def vertical_step_um(cfg: dict) -> float:
    """Per-frame RMS depth step: per-axis Brownian step implied by the measured lateral
    median displacement, times ``sequence.vertical_diffusion_fraction`` (wall hindrance)."""
    median_um = get(cfg, "lammps.frame_displacement_px") * get(cfg, "scale.pixel_um")
    d_t = median_um**2 / (4 * math.log(2))  # D t per frame, from the 2D median step
    return math.sqrt(2 * d_t * get(cfg, "sequence.vertical_diffusion_fraction"))


def assign_track_ids(present: np.ndarray) -> np.ndarray:
    """Track id per (frame, bead): a new id each time a bead (re)appears in the window.

    ``present``: bool (n_frames, n_beads). Returns int ids, -1 where absent.
    """
    ids = np.full(present.shape, -1, dtype=int)
    next_id = 1
    for b in range(present.shape[1]):
        current = -1
        for t in range(present.shape[0]):
            if present[t, b]:
                if t == 0 or not present[t - 1, b]:
                    current = next_id
                    next_id += 1
                ids[t, b] = current
    return ids


def start_depths(
    cfg: dict,
    library: Library,
    classes: np.ndarray,
    nac_index: int,
    offset_index: int,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Each bead's first depth: a training frame's bright beads, but only from library bins
    inside ``sequence.depth_um``. Out-of-range mass (much of the fitted bright mix sits at
    2.5-3 um) is renormalized rather than piled onto the range's bound. Every bead starts
    bright (99.5% are in a training frame); the depth walk brings the grey centres."""
    lo, hi = get(cfg, "sequence.depth_um")
    z = np.asarray(library.spec.depths_um)
    in_range = classes.copy()
    in_range[(z < lo - 1e-9) | (z > hi + 1e-9)] = ""
    depths, _ = draw_depths(
        in_range,
        library,
        AppearanceRule.from_config(cfg),
        nac_index,
        offset_index,
        {BRIGHT: 1.0},
        n,
        rng,
        bright_mix(cfg, library, classes, nac_index),
    )
    return reflect(depths, lo, hi)  # jitter can step half a bin past the range


def write_sequence(
    cfg: dict,
    library: Library,
    run: str,
    n_frames: int,
    dump: Path | None = None,
    log=print,
) -> Path:
    rng = np.random.default_rng(
        np.random.SeedSequence([get(cfg, "seed"), 1_000_003, n_frames, run_entropy(run)])
    )
    if dump is None:
        # The densest scenes hold no isolated bead, so their motion can't be matched to the
        # real isolated beads'.
        densest = get(cfg, "sequence.max_area_fraction")
        dumps = [d for d in current_scenes(cfg) if check_scene(cfg, d).area_fraction <= densest]
        if not dumps:
            raise ConfigError(f"no LAMMPS scene at or below sequence.max_area_fraction {densest}")
        dump = dumps[rng.integers(len(dumps))]
    dump = Path(dump)
    traj = load_trajectory(str(dump), str(resolve_path(cfg, "paths.lammps_parser_dir")))
    stride = choose_stride(cfg, traj, get(cfg, "lammps.frame_displacement_px"))
    start = int(rng.integers(0, max(1, len(traj.positions) - stride * (n_frames - 1))))
    if start + stride * (n_frames - 1) >= len(traj.positions):
        raise ConfigError(f"{dump.name} has too few frames for {n_frames} at stride {stride}")
    origin = (rng.uniform(0, traj.box[0]), rng.uniform(0, traj.box[1]))
    margin = library.spec.crop_px / 2
    rule = AppearanceRule.from_config(cfg)
    classes = optical_classes(library, rule, get(cfg, "compose.max_centre_contrast"))
    params = draw_frame_params(cfg, library, rng, classes)
    a = library.spec.condenser_nas.index(params.condenser_na)
    b = library.spec.offsets_na.index(params.offset_na)
    lo, hi = get(cfg, "sequence.depth_um")
    start_depth = start_depths(cfg, library, classes, a, b, len(traj.ids), rng)
    depths = depth_walk(start_depth, n_frames, vertical_step_um(cfg), lo, hi, rng)
    index_of = {atom: k for k, atom in enumerate(traj.ids)}

    out = resolve_path(cfg, "output_dir") / "sequences" / run
    (out / "frames").mkdir(parents=True, exist_ok=True)
    # A sequence is always rendered whole. Clear the previous run's frames and ground truth
    # first, so a crash mid-render never leaves new frames beside old labels; params.json is
    # written last and marks a complete sequence.
    for stale in (out / "frames").glob("frame_*.png"):
        stale.unlink()
    for name in SEQUENCE_FILES:
        (out / name).unlink(missing_ok=True)
    scenes = [lammps_window(cfg, traj, start + t * stride, origin, margin) for t in range(n_frames)]
    present = np.zeros((n_frames, len(traj.ids)), bool)
    for t, scene in enumerate(scenes):
        present[t, [index_of[i] for i in scene.ids[scene.in_frame]]] = True
    track_ids = assign_track_ids(present)

    ground_truth, track_rows, all_rows = [], [], []
    for t, scene in enumerate(scenes):
        cols = np.array([index_of[i] for i in scene.ids])
        frame = render_frame(
            cfg, library, scene, rng, params=params, depths=depths[t, cols], classes=classes
        )
        png = out / "frames" / f"frame_{t:05d}.png"
        if not cv2.imwrite(str(png), frame.png):
            raise OSError(f"could not write {png}")
        labeled = labeled_mask(cfg, frame.beads)
        positions = []
        for k, col in enumerate(cols):
            x, y = float(frame.beads["x"][k]), float(frame.beads["y"][k])
            track = int(track_ids[t, col])
            all_rows.append(
                [
                    t,
                    int(traj.ids[col]),
                    track,
                    round(x, 3),
                    round(y, 3),
                    round(float(depths[t, col]), 4),
                    round(float(frame.beads["visibility"][k]), 3),
                    frame.beads["class"][k],
                    bool(frame.beads["in_frame"][k]),
                    bool(labeled[k]),
                ]
            )
            if labeled[k]:
                positions.append([x, y])
                track_rows.append({"frame": t, "particle_id": track, "x": x, "y": y})
        ground_truth.append(
            {
                "frame": t,
                "timestep": int(start + t * stride),
                "n_particles": len(positions),
                "positions": positions,
            }
        )
        if t % 10 == 0:
            log(f"  frame {t}: {len(positions)} labeled beads")
    atomic_write_text(out / "ground_truth.json", json.dumps(ground_truth))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=["frame", "particle_id", "x", "y"])
    writer.writeheader()
    writer.writerows(track_rows)
    atomic_write_text(out / "ground_truth_tracks.csv", buf.getvalue())
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(
        [
            "frame",
            "atom_id",
            "track_id",
            "x",
            "y",
            "depth_um",
            "visibility",
            "class",
            "in_frame",
            "labeled",
        ]
    )
    writer.writerows(all_rows)
    atomic_write_text(out / "trajectories.csv", buf.getvalue())
    atomic_write_text(
        out / "params.json",
        json.dumps(
            {
                "dump": str(dump),
                "stride": stride,
                "start_dump_frame": start,
                "window_origin_sigma": origin,
                "frame_params": asdict(params),
                "vertical_step_um": vertical_step_um(cfg),
            },
            indent=2,
        ),
    )
    return out
