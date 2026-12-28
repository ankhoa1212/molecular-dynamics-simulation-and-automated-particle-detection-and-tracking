import copy

import numpy as np
import pytest
from scipy.spatial import cKDTree

from synthetic_data.config import ConfigError, load_config
from synthetic_data.geometry import (
    Trajectory,
    diameter_px,
    lammps_window,
    make_scene,
    random_seeded_scene,
    seeded_positions,
)


@pytest.fixture
def cfg():
    return load_config()


def _trajectory(positions, box=(80.0, 60.0)):
    positions = np.asarray(positions, dtype=float)
    return Trajectory(np.arange(1, len(positions) + 1), positions[None], box)


def test_bead_diameter_follows_pixel_scale(cfg):
    # Covers AE2: halving the pixel scale doubles bead size and spacing in px.
    assert diameter_px(cfg) == pytest.approx(44.44, abs=0.01)
    traj = _trajectory([[10.0, 10.0], [11.0, 10.0]])
    near = lammps_window(cfg, traj, 0, (0.0, 0.0), margin_px=0)
    gap = np.diff(near.xy[:, 0])[0]
    half = copy.deepcopy(cfg)
    half["scale"]["pixel_um"] = cfg["scale"]["pixel_um"] / 2
    half["frame"]["width_px"] //= 2
    half["frame"]["height_px"] //= 2
    far = lammps_window(half, traj, 0, (0.0, 0.0), margin_px=0)
    assert diameter_px(half) == pytest.approx(2 * diameter_px(cfg))
    assert np.diff(far.xy[:, 0])[0] == pytest.approx(2 * gap)


def test_touching_lammps_beads_land_one_diameter_apart(cfg):
    # Covers AE3: two beads at 1 sigma keep their own centres, 44.4 px apart.
    traj = _trajectory([[20.0, 20.0], [21.0, 20.0]])
    scene = lammps_window(cfg, traj, 0, (0.0, 0.0), margin_px=0)
    assert len(scene.xy) == 2
    assert np.hypot(*(scene.xy[1] - scene.xy[0])) == pytest.approx(44.44, abs=0.01)
    np.testing.assert_allclose(scene.xy[0], [20 * 44.444, 20 * 44.444], rtol=1e-4)


def test_window_wraps_across_the_periodic_box(cfg):
    traj = _trajectory([[1.0, 5.0], [79.0, 5.0]])
    scene = lammps_window(cfg, traj, 0, (78.0, 0.0), margin_px=0)
    # Window starts at x = 78 sigma: bead at 79 lands at 1 sigma, bead at 1 at 3 sigma.
    xs = np.sort(scene.xy[:, 0]) / diameter_px(cfg)
    np.testing.assert_allclose(xs, [1.0, 3.0], atol=1e-6)


def test_window_larger_than_box_is_rejected(cfg):
    traj = _trajectory([[1.0, 1.0]], box=(50.0, 40.0))
    with pytest.raises(ConfigError, match="larger than the LAMMPS box"):
        lammps_window(cfg, traj, 0, (0.0, 0.0), margin_px=0)


def test_seeded_centres_never_closer_than_one_diameter():
    rng = np.random.default_rng(0)
    pts = seeded_positions(1000, 800, 44.44, 0.4, rng)
    d, _ = cKDTree(pts).query(pts, k=2)
    assert d[:, 1].min() >= 44.44 - 1e-9
    assert len(pts) > 0.8 * 0.4 * (1000 + 88.9) * (800 + 88.9) / (np.pi * 44.44**2 / 4)


def test_seeded_fraction_above_jamming_is_rejected():
    with pytest.raises(ConfigError, match="denser scenes come from LAMMPS"):
        seeded_positions(500, 500, 44.44, 0.6, np.random.default_rng(0))


def test_edge_beads_are_kept_and_flagged(cfg):
    d = diameter_px(cfg)
    xy = np.array([[5.0, 1000.0], [1600.0, 1100.0], [-10.0, 500.0], [-200.0, 500.0]])
    scene = make_scene(cfg, xy, np.arange(4), "test", margin_px=d)
    assert len(scene.xy) == 3  # the bead 200 px outside is dropped
    np.testing.assert_array_equal(scene.in_frame, [True, True, False])
    np.testing.assert_array_equal(scene.near_edge, [True, False, False])


def test_seeded_scene_spacing_in_real_range(cfg):
    cfg["frame"]["width_px"], cfg["frame"]["height_px"] = 1200, 900
    cfg["geometry"]["seeded_area_fraction"] = [0.45, 0.45]
    scene = random_seeded_scene(cfg, np.random.default_rng(1), margin_px=0)
    d, _ = cKDTree(scene.xy).query(scene.xy, k=2)
    median = np.median(d[:, 1]) / diameter_px(cfg)
    assert 1.05 <= median <= 1.6
