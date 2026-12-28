import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import ndimage as ndi

from synthetic_data.appearance import AppearanceRule, light_ring, local_background
from synthetic_data.config import ConfigError, load_config
from synthetic_data.measure import (
    FrameStats,
    aggregate,
    frame_statistics,
    lag1_autocorrelation,
    load_calibration,
    match_displacements,
    measurement_videos,
    run_measurements,
    spot_offset,
    write_calibration,
)
from synthetic_data.realdata import ExcludedVideoError, check_allowed, experiment_splits

from beads import RADIUS, bright, frame


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def rule(cfg):
    return AppearanceRule.from_config(cfg)


def test_spot_offset_recovers_a_known_shift(rule):
    shift = 4.0
    angle = math.radians(30)
    spot = (shift * math.cos(angle), shift * math.sin(angle))
    image = frame((200, 200), [bright((100.0, 100.0), spot=spot)], seed=1)
    contrast = image / local_background(image, rule) - 1
    dx, dy = spot_offset(contrast, (100.0, 100.0), RADIUS)
    assert math.hypot(dx, dy) == pytest.approx(shift, abs=0.5)
    assert math.degrees(math.atan2(dy, dx)) == pytest.approx(30, abs=5)


def test_white_noise_has_no_lag1_correlation_and_blurred_noise_does():
    rng = np.random.default_rng(0)
    white = rng.normal(0, 10, (300, 300))
    assert abs(lag1_autocorrelation(white)) < 0.05
    assert lag1_autocorrelation(ndi.gaussian_filter(white, 1.0)) > 0.3


def test_drifting_beads_give_their_displacement(rule):
    centres = np.array([[100.0 + 120 * i, 100.0 + 90 * j] for i in range(4) for j in range(3)])
    drift = np.array([9.0 * math.cos(0.3), 9.0 * math.sin(0.3)])
    before = frame((400, 600), [bright(tuple(c)) for c in centres], seed=1)
    after = frame((400, 600), [bright(tuple(c + drift)) for c in centres], seed=2)
    stats = frame_statistics(before, rule, 4095, next_frame=after)
    step = np.hypot(*stats.displacements.T)
    assert len(step) >= 10
    assert np.median(step) == pytest.approx(9.0, abs=1.0)


def test_mutual_matching_ignores_far_beads():
    a = np.array([[0.0, 0.0], [100.0, 0.0]])
    b = np.array([[3.0, 4.0], [200.0, 0.0]])
    np.testing.assert_allclose(match_displacements(a, b, 20.0), [[3.0, 4.0]])


def test_test_split_and_verified_videos_are_refused(cfg):
    with pytest.raises(ExcludedVideoError, match="test-split"):
        check_allowed(cfg, experiment_splits(cfg)["test"][0])
    with pytest.raises(ExcludedVideoError, match="verified-evaluation"):
        check_allowed(cfg, cfg["verified"]["evaluation_experiments"][0])
    with pytest.raises(ExcludedVideoError):
        run_measurements(cfg, experiments=[experiment_splits(cfg)["test"][1]])


def test_a_short_name_cannot_reach_an_excluded_video(cfg, monkeypatch):
    # A substring of an excluded video's name doesn't contain the experiment string, so the
    # check must run on the file find_video resolves (R18).
    from synthetic_data import realdata

    test_exp = experiment_splits(cfg)["test"][0]
    eval_exp = cfg["verified"]["evaluation_experiments"][0]
    names = [f"prefix {test_exp}_MMStack.ome.tif", f"prefix {eval_exp} x_MMStack.ome.tif"]
    monkeypatch.setattr(realdata, "raw_videos", lambda cfg: [Path(n) for n in names])
    short_test, short_eval = test_exp[-12:], eval_exp[-10:]
    check_allowed(cfg, short_test)  # the bare substring alone slips past the name check
    with pytest.raises(ExcludedVideoError, match="test-split"):
        realdata.find_video(cfg, short_test)
    with pytest.raises(ExcludedVideoError, match="test-split"):
        realdata.find_video(cfg, short_test, allow_evaluation=True)
    with pytest.raises(ExcludedVideoError, match="verified-evaluation"):
        realdata.find_video(cfg, short_eval)
    assert realdata.find_video(cfg, short_eval, allow_evaluation=True).name == names[1]


def test_measurement_videos_exclude_test_and_verified(cfg):
    videos = measurement_videos(cfg)
    for excluded in experiment_splits(cfg)["test"] + cfg["verified"]["evaluation_experiments"]:
        assert excluded not in videos
    assert "Trial 1 80% Light Intensity_5" in videos


def test_light_ring_is_the_peak_outside_the_bead_and_not_its_bright_core():
    r = np.arange(3 * math.ceil(RADIUS), dtype=float)
    core = np.exp(-((r / 8.0) ** 2)) - 0.3 * np.exp(-(((r - RADIUS) / 5.0) ** 2))
    ringed = core + 0.12 * np.exp(-(((r - 1.6 * RADIUS) / 6.0) ** 2))
    assert light_ring(core, RADIUS) < 0.005  # a bright core and a dark ring: no light ring
    assert light_ring(ringed, RADIUS) == pytest.approx(0.12, abs=0.015)


def test_light_rings_are_aggregated_over_frames(rule):
    r = np.arange(3 * math.ceil(RADIUS), dtype=float)
    stats = [_stats(1000.0, 30.0), _stats(1000.0, 30.0)]
    heights = np.linspace(0.0, 0.1, 21)
    for k, height in enumerate(heights):
        stats[k % 2].profiles.append(height * np.exp(-(((r - 1.6 * RADIUS) / 8.0) ** 2)))
    entry = aggregate(stats, rule, ["toy"])["light_ring"]
    assert entry["value"]["n"] == 21
    assert entry["value"]["p50"] == pytest.approx(0.05, abs=0.003)
    assert entry["value"]["p95"] == pytest.approx(0.095, abs=0.003)
    assert entry["sources"] == ["toy"]


def test_typical_light_ring_averages_noise_out_and_follows_brightness(rule):
    # A single bead's ring peak is lifted by noise; the typical ring is that of the median
    # profile of many beads of similar centre contrast.
    r = np.arange(3 * math.ceil(RADIUS), dtype=float)
    rng = np.random.default_rng(0)
    stats = [_stats(1000.0, 30.0)]
    for centre, height in ((0.2, 0.005), (0.4, 0.01), (1.3, 0.03)):
        clean = centre * np.exp(-((r / 8.0) ** 2))
        clean = clean + height * np.exp(-(((r - 1.8 * RADIUS) / 12.0) ** 2))
        for _ in range(200):
            stats[0].profiles.append(clean + rng.normal(0, 0.01, len(r)))
    value = aggregate(stats, rule, ["toy"])["light_ring"]["value"]
    assert value["p50"] > 0.015  # noise lifts it above the true median, 0.01
    typical = value["typical"]
    assert typical["n"] == [200, 200, 200]
    assert typical["centre_contrast"] == sorted(typical["centre_contrast"])
    np.testing.assert_allclose(typical["height"], [0.005, 0.01, 0.03], atol=0.003)


def test_calibration_file_records_provenance(tmp_path, rule):
    image = frame((300, 300), [bright((150.0, 150.0))], seed=4)
    record = aggregate([frame_statistics(image, rule, 4095)], rule, ["toy.tif pages [0]"])
    path = tmp_path / "cal.yaml"
    write_calibration(record, path)
    loaded = yaml.safe_load(path.read_text())
    for key in ("noise_sigma_adu", "spot_offset", "beads_per_frame"):
        entry = loaded[key]
        assert entry["sources"] == ["toy.tif pages [0]"]
        assert entry["method"] and entry["date"] and "value" in entry
    assert path.read_text().startswith("# Label-free measurements")


def _stats(level: float, noise: float, elongations=()) -> FrameStats:
    return FrameStats(
        noise=noise,
        background_level=level,
        bead_free_level=level,
        saturated_fraction=0.0,
        lag1=0.0,
        n_beads=0,
        centre_contrast=np.zeros(0),
        visibility=np.zeros(0),
        nn_px=np.zeros(0),
        elongations=list(elongations),
    )


def test_noise_model_recovers_read_noise_and_gain(rule):
    # variance = read_noise^2 + gain x level, sampled at four background levels
    read_noise, gain = 3.0, 0.5
    levels = [1000.0, 1500.0, 2000.0, 2500.0]
    stats = [_stats(lv, math.sqrt(read_noise**2 + gain * lv)) for lv in levels]
    fit = aggregate(stats, rule, ["toy"])["noise_model"]["value"]
    assert fit["read_noise_adu"] == pytest.approx(read_noise, abs=1e-3)
    assert fit["gain_adu_per_count"] == pytest.approx(gain, abs=1e-5)
    # Too few frames, or one background level, can't fix a line: no model, not a bad one.
    assert aggregate(stats[:2], rule, ["toy"])["noise_model"]["value"] == {}
    flat = [_stats(1000.0, 30.0) for _ in range(4)]
    assert aggregate(flat, rule, ["toy"])["noise_model"]["value"] == {}


def test_motion_blur_reports_elongation_against_displacement(rule):
    pairs = [(1.0 + 0.1 * d, float(d)) for d in range(5)]  # elongation grows with motion
    stats = [_stats(1000.0, 30.0, pairs[:3]), _stats(1000.0, 30.0, pairs[3:])]
    blur = aggregate(stats, rule, ["toy"])["motion_blur"]["value"]
    assert blur["n"] == 5
    assert blur["correlation_with_displacement"] == pytest.approx(1.0)
    assert blur["elongation"]["p50"] == pytest.approx(1.2)
    assert aggregate([_stats(1000.0, 30.0, pairs[:2])], rule, ["toy"])["motion_blur"]["value"] == {}


def test_a_calibration_measured_with_other_appearance_settings_is_refused(cfg, tmp_path):
    record = load_calibration(cfg)  # the shipped file matches the shipped settings
    path = tmp_path / "calibration.yaml"
    path.write_text(yaml.safe_dump(record))
    cfg["measure"]["calibration_file"] = str(path)
    assert load_calibration(cfg) == record
    cfg["appearance"]["locate_min_contrast"] = 0.08
    with pytest.raises(ConfigError, match=r"\(locate_min_contrast\).*measure"):
        load_calibration(cfg)
    del record["_rule"]
    path.write_text(yaml.safe_dump(record))
    with pytest.raises(ConfigError, match="other appearance settings"):
        load_calibration(cfg)


def test_a_verified_video_missing_from_the_evaluation_list_is_still_excluded(cfg):
    named = [cfg["verified"]["full_frames"]["experiment"]]
    named += [crop["experiment"] for crop in cfg["verified"]["crops"]]
    cfg["verified"]["evaluation_experiments"] = ["some other video"]
    for experiment in named:
        with pytest.raises(ExcludedVideoError, match="verified-evaluation"):
            check_allowed(cfg, experiment)
