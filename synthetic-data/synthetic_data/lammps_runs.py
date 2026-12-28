"""Dedicated LAMMPS runs that give real-size scenes their bead positions (U12).

No existing run fills a real frame: a 3200x2200 px frame at 0.045 um/px is a
72x50 bead-diameter window holding up to about 3,500 beads late in a recording.
``lammps/scene.in`` simulates overdamped Brownian beads in a periodic box a bit
larger than that window, at a chosen area fraction, with no pull force.

Time: one dump is one camera frame. Real sparse beads move a median ``d`` px per
321 ms frame; for 2D Brownian motion the median step is sqrt(4 D t ln 2), so one
frame is ``D t = d^2 / (4 ln 2)`` in bead diameters squared. With ``fix brownian``
D = kT / gamma in simulation units, which fixes the steps per frame.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from synthetic_data.config import ConfigError, get
from synthetic_data.files import atomic_write_text

SCENES_COMMAND = "`python -m synthetic_data.cli lammps-scenes`"
SCENE_INPUT = Path(__file__).resolve().parent.parent / "lammps" / "scene.in"


@dataclass(frozen=True)
class SceneRun:
    """Every variable ``scene.in`` takes, plus the derived quantities for provenance."""

    filename: str
    seed: int
    lattice_spacing: float
    nx: int
    ny: int
    delete_fraction: float
    epsilon: float
    pair_sigma: float
    pair_cutoff: float
    temperature: float
    gamma: float
    dt_equil: float
    equil_steps: int
    dt: float
    dump_every: int
    frames: int
    # Derived, recorded only.
    area_fraction: float
    n_beads: int
    box_sigma: tuple[float, float]
    frame_tau: float

    def lammps_vars(self) -> dict[str, str]:
        keys = [
            "filename",
            "seed",
            "lattice_spacing",
            "nx",
            "ny",
            "delete_fraction",
            "epsilon",
            "pair_sigma",
            "pair_cutoff",
            "temperature",
            "gamma",
            "dt_equil",
            "equil_steps",
            "dt",
            "dump_every",
            "frames",
        ]
        return {k: str(getattr(self, k)) for k in keys}


def window_sigma(cfg: dict) -> tuple[float, float]:
    """The real frame's size in bead diameters."""
    diameter_um = 2.0 * get(cfg, "optics.bead_radius_um")
    scale = get(cfg, "scale.pixel_um")
    return (
        get(cfg, "frame.width_px") * scale / diameter_um,
        get(cfg, "frame.height_px") * scale / diameter_um,
    )


def frame_tau(cfg: dict) -> float:
    """Simulation time per camera frame, from the median per-frame displacement."""
    lam = get(cfg, "lammps")
    diameter_um = 2.0 * get(cfg, "optics.bead_radius_um")
    step_sigma = lam["frame_displacement_px"] * get(cfg, "scale.pixel_um") / diameter_um
    d_t = step_sigma**2 / (4.0 * math.log(2.0))  # D * t per frame, in diameters^2
    diffusion = lam["temperature"] / lam["gamma"]
    return d_t / diffusion


def plan_scene(cfg: dict, area_fraction: float, seed: int, frames: int, name: str) -> SceneRun:
    """Work out box, bead count and timing for one run at ``area_fraction``."""
    lam = get(cfg, "lammps")
    spacing = lam["lattice_spacing"]
    max_fraction = (math.pi / 4.0) / (math.sqrt(3.0) / 2.0 * spacing**2)
    if not 0.0 < area_fraction <= max_fraction:
        raise ConfigError(
            f"area fraction {area_fraction} must be in (0, {max_fraction:.3f}], "
            f"the hex packing at lattice_spacing {spacing}"
        )
    win_w, win_h = window_sigma(cfg)
    margin = lam["box_margin_sigma"]
    nx = math.ceil((win_w + margin) / spacing)
    ny = math.ceil((win_h + margin) / (spacing * math.sqrt(3.0)))
    box = (nx * spacing, ny * spacing * math.sqrt(3.0))
    lattice_beads = 2 * nx * ny
    n_beads = round(area_fraction * box[0] * box[1] / (math.pi / 4.0))
    n_beads = min(n_beads, lattice_beads)
    tau = frame_tau(cfg)
    dump_every = max(1, round(tau / lam["dt"]))
    diffusion = lam["temperature"] / lam["gamma"]
    equil_steps = math.ceil(lam["equil_diffusion_sigma2"] / diffusion / lam["dt_equil"])
    return SceneRun(
        filename=name,
        seed=int(seed),
        lattice_spacing=spacing,
        nx=nx,
        ny=ny,
        delete_fraction=round(1.0 - n_beads / lattice_beads, 9),
        epsilon=lam["epsilon"],
        pair_sigma=lam["pair_sigma"],
        pair_cutoff=lam["pair_cutoff"],
        temperature=lam["temperature"],
        gamma=lam["gamma"],
        dt_equil=lam["dt_equil"],
        equil_steps=equil_steps,
        dt=lam["dt"],
        dump_every=dump_every,
        frames=int(frames),
        area_fraction=area_fraction,
        n_beads=n_beads,
        box_sigma=box,
        frame_tau=tau,
    )


def lammps_binary(cfg: dict) -> str | None:
    """Configured binary, else ``$LAMMPS_BINARY``, else ``lmp`` on PATH; None if absent."""
    configured = get(cfg, "lammps").get("binary") or os.environ.get("LAMMPS_BINARY")
    if configured:
        return configured if Path(configured).exists() else None
    return shutil.which("lmp")


def run_scene(cfg: dict, run: SceneRun, out_dir: Path, ranks: int = 1) -> Path:
    """Run ``scene.in`` for ``run`` in ``out_dir``; return the dump path.

    Writes ``<name>.json`` (every parameter) and ``<name>.log`` next to the dump.
    """
    binary = lammps_binary(cfg)
    if binary is None:
        raise FileNotFoundError(
            "no LAMMPS binary: set lammps.binary in config or $LAMMPS_BINARY, or put lmp on PATH"
        )
    if ranks > 1 and shutil.which("mpirun") is None:
        raise FileNotFoundError(f"--ranks {ranks} needs mpirun on PATH")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dump = out_dir / f"{run.filename}.lammpstrj"
    # LAMMPS writes under a name the scene glob never matches; only a complete dump is
    # renamed into place, so a hard kill (SIGKILL, OOM, closed terminal) leaves no dump
    # that a later generate run would trust.
    partial = out_dir / f"{run.filename}.lammpstrj.partial"
    log = out_dir / f"{run.filename}.log"
    record = out_dir / f"{run.filename}.json"
    # A previous complete dump stays until this run replaces it, so a failed rerun costs
    # nothing. Its own .json still says which settings made it.
    for stale in (partial, log):
        stale.unlink(missing_ok=True)
    cmd = [binary, "-in", str(SCENE_INPUT), "-log", log.name, "-screen", "none"]
    for key, value in run.lammps_vars().items():
        cmd += ["-var", key, value]
    cmd += ["-var", "dump_file", partial.name]
    if ranks > 1:
        cmd = ["mpirun", "-np", str(ranks)] + cmd
    try:
        result = subprocess.run(cmd, cwd=out_dir)
    except BaseException:
        partial.unlink(missing_ok=True)  # interrupted (e.g. Ctrl-C): never leave a partial dump
        raise
    snapshots = dump_snapshots(partial)
    if result.returncode != 0 or snapshots != run.frames + 1:
        partial.unlink(missing_ok=True)
        tail = log.read_text(errors="replace").splitlines()[-15:] if log.exists() else []
        raise RuntimeError(
            f"LAMMPS run {run.filename} failed (exit {result.returncode}, {snapshots} of "
            f"{run.frames + 1} snapshots); last log lines:\n" + "\n".join(tail)
        )
    # Record last: a dump without one is refused, so a kill in between can't pair the new
    # dump with old settings or an old parsed-trajectory cache.
    record.unlink(missing_ok=True)
    dump.with_suffix(".npz").unlink(missing_ok=True)
    os.replace(partial, dump)
    atomic_write_text(record, json.dumps(asdict(run), indent=2))
    return dump


def check_scene(cfg: dict, dump: Path) -> SceneRun:
    """The settings ``dump`` was simulated with, refused if the config now gives others."""
    record = Path(dump).with_suffix(".json")
    if not record.exists():
        raise ConfigError(f"{dump} has no {record.name}; rerun {SCENES_COMMAND}")
    made = json.loads(record.read_text())
    run = plan_scene(cfg, made["area_fraction"], made["seed"], made["frames"], made["filename"])
    planned = json.loads(json.dumps(asdict(run)))
    changed = [k for k in planned if planned[k] != made.get(k)]
    if changed:
        raise ConfigError(
            f"{Path(dump).name} was simulated with other settings than the config gives now: "
            + ", ".join(f"{k} {made.get(k)} (now {planned[k]})" for k in changed)
            + f"; rerun {SCENES_COMMAND}"
        )
    return run


def dump_snapshots(dump: Path) -> int:
    """Snapshots in a LAMMPS dump (0 if missing); a complete scene run holds frames + 1."""
    if not dump.exists():
        return 0
    with open(dump, encoding="utf-8", errors="replace") as fh:
        return sum(1 for line in fh if line.startswith("ITEM: TIMESTEP"))
