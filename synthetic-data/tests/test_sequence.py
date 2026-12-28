import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from synthetic_data.config import ConfigError, load_config
from synthetic_data.geometry import Trajectory
from synthetic_data.sequence import (
    assign_track_ids,
    choose_stride,
    depth_walk,
    reflect,
    start_depths,
    vertical_step_um,
    write_sequence,
)


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config()
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["frame"]["width_px"], cfg["frame"]["height_px"] = 400, 300
    cfg["compose"]["condenser_na"] = [0.7, 0.7]
    cfg["compose"]["background_adu"] = [1100, 1200]
    return cfg


def _write_dump(path, positions, box):
    with open(path, "w") as fh:
        for t, frame in enumerate(positions):
            fh.write(f"ITEM: TIMESTEP\n{t}\nITEM: NUMBER OF ATOMS\n{len(frame)}\n")
            fh.write(f"ITEM: BOX BOUNDS pp pp pp\n0 {box[0]}\n0 {box[1]}\n-0.5 0.5\n")
            fh.write("ITEM: ATOMS id type x y\n")
            for k, (x, y) in enumerate(frame):
                fh.write(f"{k + 1} 1 {x % box[0]} {y % box[1]}\n")


def test_reflected_walk_stays_in_range_with_the_configured_step():
    rng = np.random.default_rng(0)
    walk = depth_walk(np.zeros(2000), 50, 0.1, -1.0, 1.0, rng)
    assert walk.min() >= -1.0 and walk.max() <= 1.0
    steps = np.diff(walk[:5], axis=0).ravel()  # early steps, before reflections matter
    assert np.std(steps) == pytest.approx(0.1, rel=0.05)
    np.testing.assert_allclose(reflect(np.array([1.2, -1.3, 3.5]), -1, 1), [0.8, -0.7, -0.5])


def test_vertical_step_follows_measured_lateral_motion(cfg):
    median_um = cfg["lammps"]["frame_displacement_px"] * cfg["scale"]["pixel_um"]
    per_axis = math.sqrt(2 * median_um**2 / (4 * math.log(2)))
    expected = per_axis * math.sqrt(cfg["sequence"]["vertical_diffusion_fraction"])
    assert vertical_step_um(cfg) == pytest.approx(expected)


def test_stride_reproduces_target_displacement(cfg):
    rng = np.random.default_rng(1)
    n, frames, box = 60, 400, (60.0, 60.0)
    grid = np.stack(np.meshgrid(np.arange(6) * 9.0 + 2, np.arange(10) * 6.0 + 2), -1).reshape(
        -1, 2
    )[:n]
    walk = np.cumsum(rng.normal(0, 0.05, (frames, n, 2)), axis=0) + grid
    traj = Trajectory(np.arange(1, n + 1), np.mod(walk, box), box)
    one = 0.05 * math.sqrt(2 * math.log(2)) * 44.444  # median 2D step (Rayleigh), px
    stride = choose_stride(cfg, traj, target_px=2 * one)
    assert stride == 4  # displacement grows as sqrt(stride)


def test_reentering_beads_get_new_track_ids():
    present = np.array([[1, 1], [1, 0], [0, 0], [1, 1]], bool)
    ids = assign_track_ids(present)
    assert ids[0, 0] == ids[1, 0] != ids[3, 0]
    assert ids[0, 1] != ids[3, 1] and ids[2, 0] == -1


def test_start_depths_stay_spread_inside_the_range_not_piled_on_a_bound(cfg, small_library):
    from synthetic_data.appearance import AppearanceRule
    from synthetic_data.compose import optical_classes

    rule = AppearanceRule.from_config(cfg)
    classes = optical_classes(small_library, rule, cfg["compose"]["max_centre_contrast"])
    # Bounds between the library's 0.5 um bins: only clipping could put a draw exactly on one.
    cfg["sequence"]["depth_um"] = [-0.75, 0.75]
    d = start_depths(cfg, small_library, classes, 0, 0, 4000, np.random.default_rng(0))
    assert d.min() >= -0.75 and d.max() <= 0.75
    on_bound = np.isclose(d, -0.75) | np.isclose(d, 0.75)
    assert on_bound.mean() < 0.01  # clipping would pile all out-of-range mass here


def test_sequence_keeps_ids_while_appearance_changes(cfg, small_library, tmp_path):
    # Covers AE4: depth drift changes a bead's class, its track continues.
    rng = np.random.default_rng(2)
    box = (14.0, 12.0)
    start = np.stack(np.meshgrid(np.arange(4) * 2.2 + 1.5, np.arange(3) * 2.0 + 1.5), -1).reshape(
        -1, 2
    )
    walk = start + np.cumsum(rng.normal(0, 0.03, (40, len(start), 2)), axis=0)
    dump = tmp_path / "toy.lammpstrj"
    _write_dump(dump, walk, box)
    cfg["sequence"]["depth_um"] = [-1.5, 1.5]
    cfg["lammps"]["frame_displacement_px"] = 1.0  # stride 1 for this slow toy walk
    cfg["sequence"]["vertical_diffusion_fraction"] = 300.0  # ~0.7 um depth steps: classes change
    out = write_sequence(cfg, small_library, "toy", 12, dump=dump, log=lambda m: None)
    rows = list(csv.DictReader(open(out / "trajectories.csv")))
    by_atom = {}
    for r in rows:
        if r["in_frame"] == "True":
            by_atom.setdefault(r["atom_id"], []).append(r)
    changed = [
        a for a, rs in by_atom.items() if len({r["class"] for r in rs}) > 1 and len(rs) == 12
    ]
    assert changed, "no bead changed class over the sequence"
    for atom in changed:
        assert len({r["track_id"] for r in by_atom[atom]}) == 1
        xs = np.array([[float(r["x"]), float(r["y"])] for r in by_atom[atom]])
        assert np.hypot(*np.diff(xs, axis=0).T).max() < 20  # continuous trajectory
    gt = json.loads((out / "ground_truth.json").read_text())
    assert [g["frame"] for g in gt] == list(range(12))
    assert set(gt[0]) == {"frame", "timestep", "n_particles", "positions"}
    tracks = list(csv.DictReader(open(out / "ground_truth_tracks.csv")))
    assert set(tracks[0]) == {"frame", "particle_id", "x", "y"}
    assert sum(g["n_particles"] for g in gt) == len(tracks)
    assert len(list((out / "frames").glob("frame_*.png"))) == 12


def test_a_crashed_rerun_leaves_no_old_ground_truth_beside_new_frames(
    cfg, small_library, tmp_path, monkeypatch
):
    from synthetic_data import sequence

    box = (14.0, 12.0)
    start = np.stack(np.meshgrid(np.arange(4) * 2.2 + 1.5, np.arange(3) * 2.0 + 1.5), -1).reshape(
        -1, 2
    )
    walk = start + np.cumsum(np.random.default_rng(5).normal(0, 0.03, (10, len(start), 2)), axis=0)
    dump = tmp_path / "walk.lammpstrj"
    _write_dump(dump, walk, box)
    cfg["lammps"]["frame_displacement_px"] = 1.0
    out = write_sequence(cfg, small_library, "rerun", 4, dump=dump, log=lambda m: None)
    assert all((out / name).exists() for name in sequence.SEQUENCE_FILES)

    real_render = sequence.render_frame
    calls = {"n": 0}

    def crash_on_third_frame(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("killed mid-render")
        return real_render(*args, **kwargs)

    monkeypatch.setattr(sequence, "render_frame", crash_on_third_frame)
    with pytest.raises(RuntimeError, match="mid-render"):
        write_sequence(cfg, small_library, "rerun", 4, dump=dump, log=lambda m: None)
    assert not any((out / name).exists() for name in sequence.SEQUENCE_FILES)
    assert len(list((out / "frames").glob("frame_*.png"))) == 2


def test_a_scene_without_isolated_beads_is_an_error_not_a_nan(cfg):
    grid = np.stack(np.meshgrid(np.arange(10.0), np.arange(10.0)), -1).reshape(-1, 2)
    traj = Trajectory(np.arange(100), np.repeat(grid[None], 5, axis=0), (10.0, 10.0))
    with pytest.raises(ConfigError, match="no isolated beads"):
        choose_stride(cfg, traj, target_px=7.7)


def test_the_default_scene_is_never_one_too_dense_to_time(cfg, small_library, monkeypatch):
    from types import SimpleNamespace

    from synthetic_data import sequence

    fractions = {"a.lammpstrj": 0.3, "b.lammpstrj": 0.6}
    monkeypatch.setattr(sequence, "current_scenes", lambda cfg: [Path(n) for n in fractions])
    monkeypatch.setattr(
        sequence, "check_scene", lambda cfg, d: SimpleNamespace(area_fraction=fractions[d.name])
    )
    picked = []

    def load(path, parser_dir):
        picked.append(path)
        raise RuntimeError("picked")

    monkeypatch.setattr(sequence, "load_trajectory", load)
    for n_frames in range(2, 12):
        with pytest.raises(RuntimeError, match="picked"):
            write_sequence(cfg, small_library, "run", n_frames)
    assert set(picked) == {"a.lammpstrj"}
    cfg["sequence"]["max_area_fraction"] = 0.1
    with pytest.raises(ConfigError, match="max_area_fraction"):
        write_sequence(cfg, small_library, "run", 5)
