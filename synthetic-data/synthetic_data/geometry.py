"""Scene geometry: where beads sit in a real-size frame, at one pixel scale (U6).

Lengths come in bead diameters (LAMMPS sigma = 2 um) or um and become px through
``scale.pixel_um`` alone, so bead size and spacing move together (AE2).

Two sources:
- ``lammps``: a frame of a U12 run; a 3200x2200 px window placed anywhere in the
  periodic box (periodic images fill it across the box seam).
- ``seeded``: random sequential addition with centres at least one diameter apart, at a
  target area fraction (RSA jams near 0.55; denser scenes come from LAMMPS).

Beads whose image overlaps the frame are returned, including ones centred just
outside it; ``in_frame`` and ``near_edge`` let labeling follow the edge policy.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from synthetic_data.config import ConfigError, get, resolve_path
from synthetic_data.files import atomic_savez
from synthetic_data.lammps_runs import SCENES_COMMAND, check_scene

RSA_JAMMING = 0.547


@dataclass(frozen=True)
class Scene:
    xy: np.ndarray  # (N, 2) bead centres, px, frame coordinates (x right, y down)
    ids: np.ndarray  # (N,) persistent bead ids (LAMMPS atom ids, or 1..N when seeded)
    in_frame: np.ndarray  # (N,) centre inside the frame
    near_edge: np.ndarray  # (N,) centre within half a diameter of the frame edge
    source: str


def diameter_px(cfg: dict) -> float:
    return 2.0 * get(cfg, "optics.bead_radius_um") / get(cfg, "scale.pixel_um")


def frame_size_px(cfg: dict) -> tuple[int, int]:
    return get(cfg, "frame.width_px"), get(cfg, "frame.height_px")


def make_scene(
    cfg: dict, xy_px: np.ndarray, ids: np.ndarray, source: str, margin_px: float
) -> Scene:
    """Keep beads within ``margin_px`` of the frame and flag frame and edge membership."""
    w, h = frame_size_px(cfg)
    x, y = xy_px[:, 0], xy_px[:, 1]
    keep = (x >= -margin_px) & (x < w + margin_px) & (y >= -margin_px) & (y < h + margin_px)
    xy_px, ids = xy_px[keep], ids[keep]
    x, y = xy_px[:, 0], xy_px[:, 1]
    in_frame = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    half = 0.5 * diameter_px(cfg)
    near = in_frame & ((x < half) | (x >= w - half) | (y < half) | (y >= h - half))
    return Scene(xy=xy_px, ids=ids, in_frame=in_frame, near_edge=near, source=source)


# --- LAMMPS ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Trajectory:
    ids: np.ndarray  # (N,)
    positions: np.ndarray  # (frames, N, 2) in bead diameters, wrapped into [0, box)
    box: tuple[float, float]


@lru_cache(maxsize=8)
def load_trajectory(path: str, parser_dir: str) -> Trajectory:
    """Parse a LAMMPS dump once (cached as ``<dump>.npz``), atoms sorted by id."""
    dump = Path(path)
    cache = dump.with_suffix(".npz")
    if cache.exists() and cache.stat().st_mtime >= dump.stat().st_mtime:
        with np.load(cache) as data:
            return Trajectory(data["ids"], data["positions"], tuple(data["box"]))
    if parser_dir not in sys.path:
        sys.path.insert(0, parser_dir)
    from lammps_parser import parse_lammps_dump  # noqa: E402 - lammps-scripts on sys.path

    frames, ids, box = [], None, None
    for frame in parse_lammps_dump(str(dump)):
        header = frame["atom_header"].split()[2:]
        col = {name: i for i, name in enumerate(header)}
        rows = np.array([line.split() for line in frame["atoms"]], dtype=float)
        rows = rows[np.argsort(rows[:, col["id"]])]
        if ids is None:
            ids = rows[:, col["id"]].astype(int)
            lo_hi = [list(map(float, line.split()[:2])) for line in frame["box_bounds"][:2]]
            box = (lo_hi[0][1] - lo_hi[0][0], lo_hi[1][1] - lo_hi[1][0])
            origin = np.array([lo_hi[0][0], lo_hi[1][0]])
        wrapped = np.mod(rows[:, [col["x"], col["y"]]] - origin, box)
        # np.mod returns exactly ``box`` for tiny negative inputs; keep [0, box).
        frames.append(np.where(wrapped >= box, wrapped - box, wrapped))
    if ids is None:
        raise ConfigError(f"LAMMPS dump {dump} has no frames")
    traj = Trajectory(ids, np.array(frames), box)
    # Atomic: spawned workers may parse the same dump at once, and a truncated cache newer
    # than its dump would be trusted.
    atomic_savez(cache, ids=traj.ids, positions=traj.positions, box=np.array(traj.box))
    return traj


def lammps_window(
    cfg: dict,
    traj: Trajectory,
    frame_index: int,
    origin_sigma: tuple[float, float],
    margin_px: float,
) -> Scene:
    """Beads of one LAMMPS frame in a frame-size window starting at ``origin_sigma``.

    The window may cross the periodic box's edges; periodic images fill it.
    """
    diameter_um = 2.0 * get(cfg, "optics.bead_radius_um")
    px_per_sigma = diameter_um / get(cfg, "scale.pixel_um")
    w, h = frame_size_px(cfg)
    bx, by = traj.box
    if w / px_per_sigma > bx or h / px_per_sigma > by:
        raise ConfigError(
            f"frame window {w / px_per_sigma:.1f}x{h / px_per_sigma:.1f} diameters is larger "
            f"than the LAMMPS box {bx:.1f}x{by:.1f}"
        )
    rel = np.mod(traj.positions[frame_index] - np.asarray(origin_sigma), (bx, by))
    # Images shifted by one box length cover windows that wrap, and the margin.
    tiles = [rel + np.array([i * bx, j * by]) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    xy = np.concatenate(tiles) * px_per_sigma
    ids = np.tile(traj.ids, 9)
    scene = make_scene(cfg, xy, ids, "lammps", margin_px)
    if len(np.unique(scene.ids)) != len(scene.ids):
        raise ConfigError("window plus margin wraps onto itself; enlarge the LAMMPS box")
    return scene


def lammps_dumps(cfg: dict) -> list[Path]:
    pattern = get(cfg, "geometry.lammps_glob")
    base = resolve_path(cfg, "output_dir")
    return sorted(base.glob(pattern))


def current_scenes(cfg: dict) -> list[Path]:
    """Every LAMMPS dump, refused unless they are the scenes the config describes: each made
    with its settings (``check_scene``), and one or more per ``lammps.area_fractions``."""
    dumps = lammps_dumps(cfg)
    if not dumps:
        raise ConfigError(
            f"no LAMMPS dumps match geometry.lammps_glob under {resolve_path(cfg, 'output_dir')}; "
            f"run {SCENES_COMMAND} first"
        )
    found = {check_scene(cfg, d).area_fraction for d in dumps}
    wanted = set(get(cfg, "lammps.area_fractions"))
    if found != wanted:
        raise ConfigError(
            f"LAMMPS scenes cover area fractions {sorted(found)}, but lammps.area_fractions is "
            f"{sorted(wanted)}; rerun {SCENES_COMMAND} or remove the extra scenes"
        )
    return dumps


def random_lammps_scene(cfg: dict, rng: np.random.Generator, margin_px: float) -> Scene:
    dumps = current_scenes(cfg)
    dump = dumps[rng.integers(len(dumps))]
    traj = load_trajectory(str(dump), str(resolve_path(cfg, "paths.lammps_parser_dir")))
    frame = int(rng.integers(len(traj.positions)))
    origin = (rng.uniform(0, traj.box[0]), rng.uniform(0, traj.box[1]))
    return lammps_window(cfg, traj, frame, origin, margin_px)


# --- Seeded placement -----------------------------------------------------------------


def seeded_positions(
    width_px: float,
    height_px: float,
    diameter: float,
    area_fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Random sequential addition: centres at least one diameter apart, up to the target.

    Placement runs over the frame plus a one-diameter margin so edge density matches the
    interior; it stops early if the area is jammed.
    """
    if not 0 < area_fraction < RSA_JAMMING:
        raise ConfigError(
            f"seeded area fraction {area_fraction} must be in (0, {RSA_JAMMING}); "
            "denser scenes come from LAMMPS"
        )
    lo = -diameter
    w, h = width_px + 2 * diameter, height_px + 2 * diameter
    target = int(round(area_fraction * w * h / (math.pi * diameter**2 / 4)))
    cell = diameter
    grid: dict[tuple[int, int], list[int]] = {}
    pts = np.zeros((target, 2))
    n = 0
    failures = 0
    while n < target and failures < 50 * target:
        p = rng.uniform((lo, lo), (lo + w, lo + h))
        gx, gy = int((p[0] - lo) // cell), int((p[1] - lo) // cell)
        ok = True
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for k in grid.get((gx + i, gy + j), ()):
                    if (pts[k, 0] - p[0]) ** 2 + (pts[k, 1] - p[1]) ** 2 < diameter**2:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            pts[n] = p
            grid.setdefault((gx, gy), []).append(n)
            n += 1
        else:
            failures += 1
    return pts[:n]


def random_seeded_scene(cfg: dict, rng: np.random.Generator, margin_px: float) -> Scene:
    lo, hi = get(cfg, "geometry.seeded_area_fraction")
    fraction = rng.uniform(lo, hi)
    w, h = frame_size_px(cfg)
    xy = seeded_positions(w, h, diameter_px(cfg), fraction, rng)
    return make_scene(cfg, xy, np.arange(1, len(xy) + 1), "seeded", margin_px)


def random_scene(cfg: dict, rng: np.random.Generator, margin_px: float) -> Scene:
    """A scene from the configured source(s): ``lammps``, ``seeded`` or ``both``."""
    source = get(cfg, "geometry.source")
    if source == "both":
        source = "lammps" if rng.random() < get(cfg, "geometry.lammps_share") else "seeded"
    if source == "lammps":
        return random_lammps_scene(cfg, rng, margin_px)
    if source == "seeded":
        return random_seeded_scene(cfg, rng, margin_px)
    raise ConfigError(f"geometry.source must be lammps, seeded or both, got {source!r}")
