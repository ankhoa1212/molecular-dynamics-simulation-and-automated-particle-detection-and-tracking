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


def _found_and_missed(image, centres, rule):
    found = find_beads(image, rule)
    near = cKDTree(np.array(centres)).query(found)[0] < 0.5 * rule.diameter_px
    missed = cKDTree(found).query(np.array(centres))[0] >= 0.5 * rule.diameter_px
    return found[~near], np.array(centres)[missed]


@pytest.mark.parametrize("step, ring", [(110, -0.5), (160, -0.6)])
def test_empty_background_beside_beads_is_not_a_bead(rule, step, ring):
    # Dark rings pull the local background down, so bare background near beads sits a few
    # percent above it, as bright as a dim bead's centre (step 110). Noise on it is not a
    # dark-centred bead either (step 160).
    centres = [(x, y) for x in range(100, 900, step) for y in range(100, 700, step)]
    beads = [{"centre": c, "core": 0.8, "ring": ring} for c in centres]
    empty, missed = _found_and_missed(frame((760, 960), beads, seed=4), centres, rule)
    assert len(empty) == 0
    assert len(missed) == 0


def test_dim_beads_in_dense_packing_are_found(rule):
    # A near-focus bead is a pale disc whose thin dark outline touches its neighbours'.
    step = 1.05 * rule.diameter_px
    centres = [(100 + step * i, 100 + step * j) for i in range(9) for j in range(8)]
    beads = [{"centre": c, "core": 0.15, "ring": -0.08} for c in centres]
    empty, missed = _found_and_missed(frame((560, 620), beads, seed=5), centres, rule)
    assert len(empty) == 0
    assert len(missed) == 0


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
