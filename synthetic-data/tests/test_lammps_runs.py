import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from synthetic_data.config import ConfigError, load_config
from synthetic_data.lammps_runs import (
    SCENE_INPUT,
    frame_tau,
    lammps_binary,
    plan_scene,
    run_scene,
    window_sigma,
)

sys.path.insert(0, str(SCENE_INPUT.parent.parent.parent / "lammps-scripts"))
from lammps_parser import parse_lammps_dump  # noqa: E402


@pytest.fixture
def cfg():
    return load_config()


def test_window_is_the_real_frame_in_bead_diameters(cfg):
    w, h = window_sigma(cfg)
    assert w == pytest.approx(72.0) and h == pytest.approx(49.5)


def test_bead_count_follows_area_fraction(cfg):
    run = plan_scene(cfg, 0.4, seed=1, frames=5, name="t")
    area = run.box_sigma[0] * run.box_sigma[1]
    assert run.n_beads == round(0.4 * area / (math.pi / 4))
    lattice = 2 * run.nx * run.ny
    assert run.delete_fraction == pytest.approx(1 - run.n_beads / lattice)


def test_box_covers_window_plus_margin(cfg):
    run = plan_scene(cfg, 0.2, seed=1, frames=5, name="t")
    w, h = window_sigma(cfg)
    margin = cfg["lammps"]["box_margin_sigma"]
    assert run.box_sigma[0] >= w + margin and run.box_sigma[1] >= h + margin


def test_area_fraction_above_hex_packing_is_rejected(cfg):
    with pytest.raises(ConfigError, match="hex packing"):
        plan_scene(cfg, 0.8, seed=1, frames=5, name="t")


def test_frame_time_reproduces_the_median_displacement(cfg):
    # Median 2D Brownian step is sqrt(4 D t ln 2); invert it back to px.
    d_t = frame_tau(cfg) * cfg["lammps"]["temperature"] / cfg["lammps"]["gamma"]
    step_px = math.sqrt(4 * d_t * math.log(2)) * 2.0 / cfg["scale"]["pixel_um"]
    assert step_px == pytest.approx(cfg["lammps"]["frame_displacement_px"])


def test_scene_input_has_no_pull_or_added_force():
    text = SCENE_INPUT.read_text()
    commands = [line.split("#")[0] for line in text.splitlines()]
    joined = "\n".join(commands)
    assert not re.search(r"\b(addforce|setforce|efield|pull)\b", joined)
    assert re.search(r"fix\s+\S+\s+all\s+brownian", joined)
    assert re.search(r"boundary\s+p p p", joined)


def test_a_truncated_dump_fails_loudly_and_is_removed(cfg, tmp_path):
    # A run that exits 0 but leaves too few snapshots must not be left for the scene glob.
    fake = tmp_path / "fake_lmp"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        "name = args[args.index('dump_file') + 1]\n"
        "open(name, 'w').write('ITEM: TIMESTEP\\n0\\n' * 2)\n"
        "open(args[args.index('-log') + 1], 'w').write('ERROR: lost atoms\\n')\n"
    )
    fake.chmod(0o755)
    cfg["lammps"]["binary"] = str(fake)
    run = plan_scene(cfg, 0.05, seed=3, frames=40, name="trunc")
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="(?s)2 of 41 snapshots.*lost atoms"):
        run_scene(cfg, run, out)
    assert not (out / "trunc.lammpstrj").exists()
    assert not (out / "trunc.lammpstrj.partial").exists()


def test_an_interrupted_rerun_keeps_the_previous_scene_and_leaves_no_partial_dump(
    cfg, tmp_path, monkeypatch
):
    from synthetic_data import lammps_runs

    fake = tmp_path / "fake_lmp"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    cfg["lammps"]["binary"] = str(fake)
    run = plan_scene(cfg, 0.05, seed=3, frames=40, name="cut")
    out = tmp_path / "out"
    out.mkdir()
    scene = ("cut.json", "cut.lammpstrj", "cut.npz")
    for name in (*scene, "cut.lammpstrj.partial", "cut.log"):
        (out / name).write_text("old")  # a previous run's outputs
    seen = {}

    def interrupted(cmd, cwd):
        seen["stale"] = sorted(p.name for p in out.iterdir())
        (out / "cut.lammpstrj.partial").write_text("ITEM: TIMESTEP\n0\n")  # partial dump
        raise KeyboardInterrupt

    monkeypatch.setattr(lammps_runs.subprocess, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_scene(cfg, run, out)
    assert seen["stale"] == list(scene)  # old partial dump and log cleared before the run
    assert all((out / name).read_text() == "old" for name in scene)
    assert not (out / "cut.lammpstrj.partial").exists()


def test_a_running_scene_is_invisible_to_the_scene_glob(cfg, tmp_path, monkeypatch):
    # A hard kill (SIGKILL, OOM) skips run_scene's cleanup, so whatever LAMMPS has written
    # mid-run must already sit under a name the scene glob never matches.
    from synthetic_data import lammps_runs
    from synthetic_data.geometry import lammps_dumps

    fake = tmp_path / "fake_lmp"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    cfg["lammps"]["binary"] = str(fake)
    cfg["output_dir"] = str(tmp_path)
    run = plan_scene(cfg, 0.05, seed=3, frames=1, name="scene_mid")
    seen = {}

    def lammps(cmd, cwd):
        dump_file = cmd[cmd.index("dump_file") + 1]
        (Path(cwd) / dump_file).write_text("ITEM: TIMESTEP\n0\n")  # first snapshot only
        seen["mid_run"] = lammps_dumps(cfg)
        (Path(cwd) / dump_file).write_text("ITEM: TIMESTEP\n0\n" * 2)  # run completes
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(lammps_runs.subprocess, "run", lammps)
    dump = run_scene(cfg, run, tmp_path / "lammps")
    assert seen["mid_run"] == []
    assert lammps_dumps(cfg) == [dump]
    assert not dump.with_name(dump.name + ".partial").exists()


def test_more_than_one_rank_needs_mpirun(cfg, tmp_path, monkeypatch):
    from synthetic_data import lammps_runs

    fake = tmp_path / "fake_lmp"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    cfg["lammps"]["binary"] = str(fake)
    monkeypatch.setattr(lammps_runs.shutil, "which", lambda name: None)
    run = plan_scene(cfg, 0.05, seed=3, frames=40, name="mpi")
    with pytest.raises(FileNotFoundError, match="mpirun"):
        run_scene(cfg, run, tmp_path / "out", ranks=2)


@pytest.fixture
def short_run(cfg, tmp_path):
    if lammps_binary(cfg) is None:
        pytest.skip("no LAMMPS binary configured")
    cfg["lammps"]["equil_diffusion_sigma2"] = 0.5
    run = plan_scene(cfg, 0.05, seed=3, frames=40, name="short")
    dump = run_scene(cfg, run, tmp_path)
    return run, dump, tmp_path


def _positions(frame):
    rows = np.array([line.split() for line in frame["atoms"]], dtype=float)
    rows = rows[np.argsort(rows[:, 0])]
    return rows[:, 2:4]


def test_short_run_dump_is_readable_and_inside_the_box(short_run):
    run, dump, out = short_run
    frames = list(parse_lammps_dump(str(dump)))
    assert len(frames) == run.frames + 1  # step 0 plus one dump per frame
    assert frames[0]["num_atoms"] == run.n_beads
    pos = _positions(frames[-1])
    # LAMMPS wraps atoms into the periodic box only when it rebuilds neighbour lists, so a
    # dumped atom can sit up to half the 0.3 neighbour skin outside; geometry wraps them.
    skin = 0.3
    assert np.all(pos >= -skin)
    assert np.all(pos[:, 0] <= run.box_sigma[0] + skin)
    assert np.all(pos[:, 1] <= run.box_sigma[1] + skin)
    recorded = json.loads((out / "short.json").read_text())
    assert recorded["n_beads"] == run.n_beads and recorded["dump_every"] == run.dump_every


def test_short_run_diffuses_without_drift(short_run):
    run, dump, _ = short_run
    frames = [_positions(f) for f in parse_lammps_dump(str(dump))]
    box = np.array(run.box_sigma)
    steps = np.diff(np.array(frames), axis=0)
    steps -= box * np.round(steps / box)  # unwrap periodic jumps
    paths = np.cumsum(steps, axis=0)
    msd = (paths**2).sum(axis=2).mean(axis=1)
    lags = np.arange(1, len(msd) + 1)
    slope = np.polyfit(lags, msd, 1)[0]
    # Sparse beads diffuse freely: MSD = 4 D t, with D t per frame from config.
    expected = 4 * run.frame_tau * run.temperature / run.gamma
    assert slope == pytest.approx(expected, rel=0.25)
    # No net drift of the whole system.
    assert np.abs(paths[-1].mean(axis=0)).max() < 0.1


def _fake_scene(cfg, monkeypatch, fraction, name, **settings):
    """A complete scene from a stand-in LAMMPS, simulated with ``settings`` in ``lammps``."""
    from synthetic_data import lammps_runs

    made_with = {**cfg, "lammps": {**cfg["lammps"], **settings}}

    def lammps(cmd, cwd):
        (Path(cwd) / cmd[cmd.index("dump_file") + 1]).write_text("ITEM: TIMESTEP\n0\n" * 2)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(lammps_runs.subprocess, "run", lammps)
    monkeypatch.setattr(lammps_runs, "lammps_binary", lambda cfg: "lmp")
    run = plan_scene(made_with, fraction, seed=1, frames=1, name=name)
    return run_scene(made_with, run, Path(cfg["output_dir"]) / "lammps")


def test_scenes_that_do_not_match_the_config_are_refused(cfg, tmp_path, monkeypatch):
    from synthetic_data.geometry import current_scenes

    cfg["output_dir"] = str(tmp_path)
    cfg["lammps"]["area_fractions"] = [0.1, 0.2]
    a = _fake_scene(cfg, monkeypatch, 0.1, "scene_a")
    with pytest.raises(ConfigError, match=r"cover area fractions \[0.1\].*lammps-scenes"):
        current_scenes(cfg)  # an interrupted lammps-scenes left one density out
    b = _fake_scene(cfg, monkeypatch, 0.2, "scene_b")
    assert current_scenes(cfg) == [a, b]
    _fake_scene(cfg, monkeypatch, 0.2, "scene_b", epsilon=0.5, frame_displacement_px=3.0)
    with pytest.raises(ConfigError, match="scene_b.*epsilon 0.5.*dump_every.*lammps-scenes"):
        current_scenes(cfg)
    b.with_suffix(".json").unlink()
    with pytest.raises(ConfigError, match="has no scene_b.json"):
        current_scenes(cfg)


def test_a_new_dump_drops_the_old_parsed_trajectory(cfg, tmp_path, monkeypatch):
    cfg["output_dir"] = str(tmp_path)
    dump = _fake_scene(cfg, monkeypatch, 0.1, "scene_a")
    dump.with_suffix(".npz").write_text("parsed from the old dump")
    _fake_scene(cfg, monkeypatch, 0.1, "scene_a")
    assert not dump.with_suffix(".npz").exists()
