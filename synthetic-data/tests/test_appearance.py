import numpy as np
import pytest
from scipy.spatial import cKDTree

from synthetic_data.appearance import (
    BRIGHT,
    DARK,
    FAINT,
    AppearanceRule,
    dark_all_around,
    find_beads,
    measure_beads,
    noise_sigma,
)
from synthetic_data.config import load_config

from beads import NOISE, bright, dark, faint, frame

SHAPE = (400, 600)
CENTRES = [(100.0, 100.0), (300.0, 110.0), (500.0, 120.0), (150.0, 300.0), (420.0, 290.0)]


@pytest.fixture
def rule():
    return AppearanceRule.from_config(load_config())


def _scene():
    kinds = [bright, dark, faint, bright, dark]
    expected = [BRIGHT, DARK, FAINT, BRIGHT, DARK]
    return [k(c) for k, c in zip(kinds, CENTRES)], expected


def test_rule_reads_config_and_bead_size(rule):
    assert rule.diameter_px == pytest.approx(44.44, abs=0.01)
    assert rule.faint_visibility == load_config()["appearance"]["faint_visibility"]


def test_known_contrast_beads_classify_correctly(rule):
    beads, expected = _scene()
    image = frame(SHAPE, beads)
    meas = measure_beads(image, np.array(CENTRES), rule)
    assert list(meas.classes) == expected
    assert meas.visibility[2] < rule.faint_visibility < meas.visibility[0]


def test_noise_estimate_ignores_beads():
    beads, _ = _scene()
    assert noise_sigma(frame(SHAPE, [])) == pytest.approx(NOISE, rel=0.05)
    assert noise_sigma(frame(SHAPE, beads)) == pytest.approx(NOISE, rel=0.1)


def test_find_beads_recovers_bright_and_dark_beads(rule):
    beads, expected = _scene()
    found = find_beads(frame(SHAPE, beads), rule)
    visible = np.array([c for c, e in zip(CENTRES, expected) if e != FAINT])
    distance, _ = cKDTree(found).query(visible)
    assert np.all(distance < 0.5 * rule.diameter_px)
    assert len(found) <= len(CENTRES)


def test_pure_noise_yields_no_beads(rule):
    assert len(find_beads(frame(SHAPE, [], seed=3), rule)) == 0


def test_no_spurious_beads_at_the_frame_corner(rule):
    image = frame((400, 500), [bright((120.0, 150.0)), bright((360.0, 260.0))], seed=1)
    assert len(find_beads(image, rule)) == 2


def test_background_ramp_does_not_change_classes(rule):
    beads, expected = _scene()
    ramp = 1500.0 + np.linspace(0, 100, SHAPE[1])[None, :] * np.ones((SHAPE[0], 1))
    meas = measure_beads(frame(SHAPE, beads, background=ramp), np.array(CENTRES), rule)
    assert list(meas.classes) == expected


def test_dark_all_around_passes_ringed_beads_not_the_plateau_beside_one(rule):
    defocused = {"centre": (300.0, 150.0), "core": 0.02, "ring": -0.04}  # faint but ringed
    image = frame((300, 450), [bright((100.0, 150.0)), defocused], seed=4)
    centres = np.array(
        [
            (100.0, 150.0),  # bright bead
            (300.0, 150.0),  # faint defocused bead
            (145.0, 150.0),  # plateau one diameter beside the bright bead: dark one way only
            (380.0, 60.0),  # empty background
        ]
    )
    assert list(dark_all_around(image, centres, rule)) == [True, True, False, False]
