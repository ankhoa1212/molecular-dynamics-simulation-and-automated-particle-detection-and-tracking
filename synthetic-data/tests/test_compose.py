import math
from dataclasses import replace

import cv2
import numpy as np
import pytest
import yaml
from scipy import ndimage as ndi

from synthetic_data.appearance import (
    BRIGHT,
    DARK,
    FAINT,
    AppearanceRule,
    light_ring,
    locate_beads,
    radial_profile,
)
from synthetic_data.compose import (
    FrameParams,
    optical_classes,
    BrightMix,
    BrightTargets,
    bright_mix,
    centre_contrasts,
    draw_depths,
    draw_frame_params,
    fit_bright_mix,
    library_profiles,
    mix_residuals,
    place_bead,
    real_bright_targets,
    render_frame,
    stretch_to_uint8,
    typical_light_ring,
    usable_bright_depths,
)
from synthetic_data.config import ConfigError, load_config
from synthetic_data.geometry import make_scene
from synthetic_data.library import Library, radial_profile_of
from synthetic_data.measure import lag1_autocorrelation, load_calibration, spot_offset

W, H = 480, 320


@pytest.fixture
def cfg():
    cfg = load_config()
    cfg["frame"]["width_px"], cfg["frame"]["height_px"] = W, H
    cfg["compose"]["condenser_na"] = [0.7, 0.7]
    return cfg


def _scene(cfg, xy):
    xy = np.asarray(xy, dtype=float)
    return make_scene(cfg, xy, np.arange(1, len(xy) + 1), "test", margin_px=60)


def _params(offset_na=0.0, direction=0.0, noise=True):
    return FrameParams(
        condenser_na=0.7,
        offset_na=offset_na,
        direction_deg=direction,
        background_adu=1200.0,  # bright cores (+1.9) stay under the 4095 ceiling
        gradient=(0.0, 0.0),
        read_noise_adu=5.0 if noise else 0.0,
        gain_adu_per_count=0.38 if noise else 0.0,
    )


BRIGHT_DEPTH = 1.0


def test_touching_beads_stay_two_blobs(cfg, small_library):
    # Covers AE3: two beads one diameter apart keep separate maxima at their centres.
    d = 2 / 0.045
    xy = [(W / 2 - d / 2, H / 2), (W / 2 + d / 2, H / 2)]
    frame = render_frame(
        cfg,
        small_library,
        _scene(cfg, xy),
        np.random.default_rng(0),
        _params(noise=False),
        depths=np.array([BRIGHT_DEPTH, BRIGHT_DEPTH]),
    )
    row = ndi.gaussian_filter(frame.adu.astype(float), 2)[int(H / 2)]
    for x, _ in xy:
        window = row[int(x) - 8 : int(x) + 9]
        assert window.max() > row[int(W / 2)] * 1.05  # each centre beats the contact point
        assert abs(int(np.argmax(window)) - 8) <= 3


def test_same_seed_gives_identical_frames(cfg, small_library):
    scene = _scene(cfg, [(120.0, 100.0), (300.0, 200.0)])
    a = render_frame(cfg, small_library, scene, np.random.default_rng(7))
    b = render_frame(cfg, small_library, scene, np.random.default_rng(7))
    np.testing.assert_array_equal(a.png, b.png)
    np.testing.assert_array_equal(a.adu, b.adu)
    assert a.params == b.params


def test_noise_only_frame_is_spatially_white(cfg, small_library):
    frame = render_frame(
        cfg, small_library, _scene(cfg, np.zeros((0, 2))), np.random.default_rng(1), _params()
    )
    # The method biases white noise to about -0.02; real camera noise measures about -0.01
    # the same way (calibration file), so synthetic noise must land there too.
    assert lag1_autocorrelation(frame.adu.astype(float)) == pytest.approx(-0.015, abs=0.015)
    assert frame.adu.std() == pytest.approx(math.sqrt(25 + 0.38 * 1200), rel=0.05)


def test_bright_cores_saturate_at_the_camera_ceiling(cfg, small_library):
    params = _params(noise=False)
    params = FrameParams(**{**params.__dict__, "background_adu": 2000.0})
    frame = render_frame(
        cfg,
        small_library,
        _scene(cfg, [(W / 2, H / 2)]),
        np.random.default_rng(0),
        params,
        depths=np.array([BRIGHT_DEPTH]),
    )
    assert frame.adu.max() == 4095


@pytest.mark.parametrize("direction", [0.0, 90.0, 210.0])
def test_offset_direction_moves_the_spot_toward_it(cfg, small_library, direction):
    frame = render_frame(
        cfg,
        small_library,
        _scene(cfg, [(W / 2, H / 2)]),
        np.random.default_rng(2),
        _params(offset_na=0.2, direction=direction, noise=False),
        depths=np.array([BRIGHT_DEPTH]),
    )
    contrast = frame.adu.astype(float) / 1200.0 - 1
    dx, dy = spot_offset(contrast, (W / 2, H / 2), 1 / 0.045)
    assert math.hypot(dx, dy) > 1.0
    angle = math.degrees(math.atan2(dy, dx)) % 360
    assert min(abs(angle - direction), 360 - abs(angle - direction)) < 15


@pytest.mark.parametrize("direction", [0.0, 90.0, 210.0])
def test_label_sits_on_the_visible_bead_under_off_axis_light(cfg, raw_library, direction):
    # Off-axis light displaces a defocused bead's whole image, dark ring included, by about
    # depth x tan(tilt): 5 px here. Real labels mark the bead as seen, so ours must too.
    xy = np.array([(120.3, 160.6), (240.8, 90.1), (360.5, 220.4)])
    frame = render_frame(
        cfg,
        raw_library.prepared(5.0),
        _scene(cfg, xy),
        np.random.default_rng(0),
        _params(offset_na=0.2, direction=direction, noise=False),
        depths=np.full(3, 1.5),
    )
    found = locate_beads(frame.adu, AppearanceRule.from_config(cfg))
    nearest = np.linalg.norm(found[None] - xy[:, None], axis=2).min(axis=1)
    assert np.all(nearest < 1.5)  # trackpy's centroid leans toward the bright spot
    np.testing.assert_allclose(np.column_stack([frame.beads["x"], frame.beads["y"]]), xy)


def test_place_bead_rotates_plus_x_toward_plus_y():
    spot = np.zeros((21, 21), dtype=np.float32)
    spot[10, 15] = 1.0  # 5 px along +x
    canvas = np.zeros((41, 41), dtype=np.float32)
    place_bead(canvas, spot, 20.0, 20.0, 90.0)
    y, x = np.unravel_index(np.argmax(canvas), canvas.shape)
    assert (x, y) == (20, 25)


def test_eight_bit_output_matches_the_real_conversion():
    rng = np.random.default_rng(3)
    raw = rng.integers(900, 4096, size=(50, 60)).astype(np.uint16)
    expected = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    out = stretch_to_uint8(raw)
    np.testing.assert_array_equal(out, expected)
    assert out.min() == 0 and out.max() == 255


def test_depth_outside_library_raises(cfg, small_library):
    with pytest.raises(ValueError, match="outside the library range"):
        render_frame(
            cfg,
            small_library,
            _scene(cfg, [(100.0, 100.0)]),
            np.random.default_rng(0),
            _params(),
            depths=np.array([2.0]),
        )


def test_frame_holds_all_classes_and_records_metadata(cfg, small_library):
    xy = [(60.0 + 70 * i, 80.0 + 120 * j) for i in range(6) for j in range(2)]
    cfg["compose"]["class_mix"] = {"bright": 1, "faint": 1, "dark": 1}
    frame = render_frame(cfg, small_library, _scene(cfg, xy), np.random.default_rng(5))
    beads = frame.beads
    assert len(beads["id"]) == len(xy)
    for key in ("depth_um", "visibility", "class", "in_frame", "near_edge"):
        assert len(beads[key]) == len(xy)
    assert {"bright", "dark"} <= set(beads["class"])


def test_the_config_draws_no_dark_centred_beads(small_library):
    # No real bead looks like the model's dark-centred ones (decided 2026-12-23).
    cfg = load_config()
    assert cfg["compose"]["class_mix"]["dark"] == 0
    # Sequence depths walk over their whole range, so it must stop short of the dark side.
    rule = AppearanceRule.from_config(cfg)
    centre = centre_contrasts(small_library, rule)[:, 0, :].min(axis=1)
    lowest = np.interp(cfg["sequence"]["depth_um"][0], small_library.depths, centre)
    assert lowest > -rule.centre_contrast_threshold


def test_optical_classes_exclude_the_caustic(small_library):
    rule = AppearanceRule.from_config(load_config())
    classes = optical_classes(small_library, rule, max_centre_contrast=0.5)
    c = small_library.images.shape[-1] // 2
    too_bright = small_library.images[:, :, :, c, c] - 1 > 1.0
    assert np.all(classes[too_bright] == "")


def _known_mix_case(caps=None):
    """6 depths (the last dark, off the support) x 3 offsets, with shifts (one unmeasurable),
    centre contrasts and radial profiles that differ by depth and offset, and the targets a
    known mix produces."""
    shifts = np.array(
        [[0.2, 1.0, 2.0], [0.5, 4.0, 7.0], [0.1, 0.6, np.nan], [0.3, 2.5, 5.0], [0.0, 1.5, 3.5]]
    )
    centres = np.array(
        [[0.3, 0.3, 0.3], [1.2, 1.1, 1.0], [1.6, 1.5, 1.5], [0.6, 0.6, 0.5], [0.9, 0.9, 0.8]]
    )
    r = np.arange(12.0)
    profiles = np.array(
        [
            [c * np.exp(-r / (3 + z)) - 0.1 * b * r / 12 for b, c in enumerate(row)]
            for z, row in enumerate(centres)
        ]
    )
    usable = np.arange(6) < 5
    shifts6 = np.vstack([shifts, np.full((1, 3), np.nan)])[:, None, :]
    centres6 = np.vstack([centres, np.full((1, 3), -0.4)])[:, None, :]
    profiles6 = np.vstack([profiles, np.zeros((1, 3, 12))])
    w = np.array([0.1, 0.2, 0.3, 0.15, 0.25])[:, None] * np.array([0.5, 0.3, 0.2])[None, :]
    ok = np.isfinite(shifts)
    xs, xc = np.array([0.4, 1.2, 3.0]), np.array([0.5, 0.95, 1.3])
    ts = [(w * (ok & (np.nan_to_num(shifts, nan=np.inf) <= x))).sum() / (w * ok).sum() for x in xs]
    caps_ = np.array([np.inf]) if caps is None else np.asarray(caps)
    tc = [np.mean([(w * (np.minimum(centres, cap) <= x)).sum() for cap in caps_]) for x in xc]
    targets = BrightTargets(
        spot_offset_px={f"p{100 * q:.6g}": x for q, x in zip(ts, xs)},
        centre_contrast={f"p{100 * q:.6g}": x for q, x in zip(tc, xc)},
        profile=np.mean(
            [np.einsum("zbr,zb->r", np.minimum(profiles, cap), w) for cap in caps_], axis=0
        ),
        light_ring_max=np.inf,
    )
    return usable, centres6, shifts6, profiles6, targets


def test_fit_bright_mix_reproduces_the_statistics_of_a_known_mix():
    usable, centres, shifts, profiles, targets = _known_mix_case()
    mix = fit_bright_mix(usable, centres, shifts, profiles, 0, targets)
    assert mix.depth_weights[5] == 0.0  # off the support: never bright
    assert mix.depth_weights.sum() == pytest.approx(1.0)
    assert mix.offset_weights.sum() == pytest.approx(1.0)
    assert np.all(mix.depth_weights >= 0) and np.all(mix.offset_weights >= 0)
    res = mix_residuals(mix, usable, centres, shifts, profiles, 0, targets)
    assert res["spot_offset_cdf"] < 0.01 and res["centre_contrast_cdf"] < 0.01
    assert res["profile_rms"] < 0.005


def test_fit_models_the_camera_clip_the_real_targets_were_measured_under():
    caps = np.array([0.8, 1.2])  # ceiling / background - 1 for two backgrounds
    usable, centres, shifts, profiles, targets = _known_mix_case(caps)
    clipped = fit_bright_mix(usable, centres, shifts, profiles, 0, targets, caps)
    res = mix_residuals(clipped, usable, centres, shifts, profiles, 0, targets, caps)
    assert res["centre_contrast_cdf"] < 0.01 and res["profile_rms"] < 0.005
    # Ignoring the clip, the same targets can't be met as well.
    unclipped = fit_bright_mix(usable, centres, shifts, profiles, 0, targets)
    res_u = mix_residuals(unclipped, usable, centres, shifts, profiles, 0, targets, caps)
    assert (
        res_u["centre_contrast_cdf"] + res_u["profile_rms"]
        > res["centre_contrast_cdf"] + res["profile_rms"]
    )


def test_mix_residuals_flag_a_wrong_mix():
    usable, centres, shifts, profiles, targets = _known_mix_case()
    wrong = BrightMix(
        depth_weights=np.array([0, 0, 1.0, 0, 0, 0]),
        offset_weights=np.array([0, 0, 1.0]),
        usable=np.arange(6) < 5,
    )
    res = mix_residuals(wrong, usable, centres, shifts, profiles, 0, targets)
    assert res["centre_contrast_cdf"] > 0.3 and res["profile_rms"] > 0.1


def test_bright_depths_follow_the_weights_and_other_classes_stay_uniform(small_library):
    rule = AppearanceRule.from_config(load_config())
    classes = optical_classes(small_library, rule, max_centre_contrast=10.0)
    column = classes[:, 0, 0]
    bright, dark = np.flatnonzero(column == BRIGHT), np.flatnonzero(column == DARK)
    assert len(bright) >= 2 and len(dark) >= 2
    weights = np.zeros(len(column))
    weights[bright[0]] = 1.0  # all bright beads at one depth
    depths, drawn = draw_depths(
        classes,
        small_library,
        rule,
        0,
        0,
        {BRIGHT: 0.5, DARK: 0.5},
        2000,
        np.random.default_rng(0),
        BrightMix(weights, np.ones(1), usable=column == BRIGHT),
    )
    z = np.asarray(small_library.spec.depths_um)
    step = z[1] - z[0]
    assert np.all(np.abs(depths[drawn == BRIGHT] - z[bright[0]]) <= 0.5 * step + 1e-9)
    nearest = np.abs(depths[drawn == DARK][:, None] - z[dark][None, :]).argmin(axis=1)
    assert len(np.unique(nearest)) == len(dark)  # dark depths: spread over every dark bin


def test_depth_jitter_never_blends_into_another_class_or_the_caustic(small_library):
    # lookup interpolates between the two bins around a depth; both must be of the drawn
    # class, or the bead takes an appearance (e.g. the excluded caustic) never chosen.
    rule = AppearanceRule.from_config(load_config())
    classes = optical_classes(small_library, rule, max_centre_contrast=0.5)
    column = classes[:, 0, 0]
    assert np.any(column == "")  # this cap excludes some bright (caustic) bins
    z = np.asarray(small_library.spec.depths_um)
    mix = {BRIGHT: 0.6, DARK: 0.4}
    depths, drawn = draw_depths(
        classes, small_library, rule, 0, 0, mix, 5000, np.random.default_rng(1)
    )
    lo = np.clip(np.searchsorted(z, depths, side="right") - 1, 0, len(z) - 1)
    hi = np.clip(lo + 1, 0, len(z) - 1)
    on_bin = np.isclose(depths, z[lo])
    assert np.all(column[lo] == drawn)  # the bin at or below each depth
    assert np.all(on_bin | (column[hi] == drawn))  # and the bin above, unless exactly on a bin


def test_every_class_in_the_mix_is_drawn_at_its_share(small_library):
    # Centre contrast can cross the faint band (+-0.02) between two depth bins, as in the
    # shipped library at condenser NA 0.32. Without a faint bin, faint depths must still be
    # found between the bins, not silently left out.
    rule = AppearanceRule.from_config(load_config())
    keep = optical_classes(small_library, rule, max_centre_contrast=0.5)[:, 0, 0] != FAINT
    assert not np.all(keep)
    depths_um = tuple(np.asarray(small_library.spec.depths_um)[keep])
    library = Library(replace(small_library.spec, depths_um=depths_um), small_library.images[keep])
    classes = optical_classes(library, rule, max_centre_contrast=0.5)
    assert not np.any(classes[:, 0, 0] == FAINT)
    mix = {BRIGHT: 0.6, FAINT: 0.3, DARK: 0.1}
    depths, drawn = draw_depths(classes, library, rule, 0, 0, mix, 5000, np.random.default_rng(0))
    assert np.mean(drawn == FAINT) == pytest.approx(0.3, abs=0.03)
    centres = centre_contrasts(library, rule)[:, 0, 0]
    contrast = np.interp(depths[drawn == FAINT], depths_um, centres)
    assert np.all(np.abs(contrast) <= rule.centre_contrast_threshold + 1e-9)


def test_a_class_no_depth_can_give_is_an_error_not_dropped(small_library):
    rule = AppearanceRule.from_config(load_config())
    classes = optical_classes(small_library, rule, max_centre_contrast=0.5)
    classes[classes == DARK] = ""
    mix = {BRIGHT: 0.9, DARK: 0.1}
    with pytest.raises(ConfigError, match="dark"):
        draw_depths(classes, small_library, rule, 0, 0, mix, 10, np.random.default_rng(0))


def _ring_limited(small_library, limit):
    """Fit of the real bright targets with the light-ring limit set to ``limit``."""
    rule = AppearanceRule.from_config(load_config())
    classes = optical_classes(small_library, rule, max_centre_contrast=10.0)
    targets = replace(real_bright_targets(load_config()), light_ring_max=limit)
    profiles = library_profiles(small_library, 0, len(targets.profile))
    centres = centre_contrasts(small_library, rule)
    usable = usable_bright_depths(classes, small_library.light_ring, 0, targets.light_ring_max)
    mix = fit_bright_mix(usable, centres, small_library.spot_shift_px, profiles, 0, targets)
    return rule, classes, mix


def test_bright_beads_are_never_drawn_with_a_stronger_light_ring_than_the_limit(small_library):
    # Just above focus the model gives a dim centre inside a light ring, which real dim
    # beads lack. Here 0.5 um has a ring of 0.055 and 1.0-1.5 um under 0.03.
    limit = 0.045
    rule, classes, mix = _ring_limited(small_library, limit)
    depths, drawn = draw_depths(
        classes, small_library, rule, 0, 0, {BRIGHT: 1.0}, 200, np.random.default_rng(0), mix
    )
    rings = [
        light_ring(
            radial_profile_of(small_library.lookup(z, 0.7, 0.0), 60) - 1, rule.bead_radius_px
        )
        for z in depths
    ]
    assert max(rings) <= limit
    # Even with all the weight on the excluded side, jitter must not blend toward it.
    edge = np.flatnonzero(mix.usable)[0]
    at_edge = replace(mix, depth_weights=np.eye(len(mix.usable))[edge])
    depths, _ = draw_depths(
        classes, small_library, rule, 0, 0, {BRIGHT: 1.0}, 200, np.random.default_rng(0), at_edge
    )
    assert depths.min() >= small_library.spec.depths_um[edge] - 1e-9


def test_the_light_ring_limit_leaves_faint_depths_alone(small_library):
    # Faint depths lie between dark ones and the excluded ringed ones.
    rule, classes, mix = _ring_limited(small_library, 0.045)
    _, drawn = draw_depths(
        classes,
        small_library,
        rule,
        0,
        0,
        {BRIGHT: 0.5, FAINT: 0.5},
        1000,
        np.random.default_rng(0),
        mix,
    )
    assert np.mean(drawn == FAINT) == pytest.approx(0.5, abs=0.06)


def test_a_light_ring_limit_no_bright_depth_meets_is_an_error(small_library):
    with pytest.raises(ConfigError, match="light ring"):
        _ring_limited(small_library, -1.0)


def test_calibration_without_a_light_ring_asks_for_a_new_measurement(cfg, tmp_path):
    record = load_calibration(cfg)
    del record["light_ring"]
    path = tmp_path / "old.yaml"
    path.write_text(yaml.safe_dump(record))
    cfg["measure"]["calibration_file"] = str(path)
    with pytest.raises(ConfigError, match="light_ring.*measure"):
        typical_light_ring(cfg)


def test_depths_are_refused_for_the_ring_the_optics_gave_not_the_lowered_one(raw_library):
    rule = AppearanceRule.from_config(load_config())
    lowered = raw_library.prepared(0.0, (np.array([0.0]), np.array([0.001])))
    classes = optical_classes(lowered, rule, max_centre_contrast=10.0)
    usable = usable_bright_depths(classes, lowered.light_ring, 0, 0.045)
    assert not usable[raw_library.spec.depths_um.index(0.5)]  # its own ring is 0.055
    assert usable[raw_library.spec.depths_um.index(1.0)]


@pytest.mark.parametrize("depth", [-1.0, 1.0])
def test_no_light_ring_shows_around_a_rendered_bead(cfg, raw_library, depth):
    # End to end: one bead on a plain background, dark-centred and bright-centred.
    library = raw_library.prepared(5.0, typical_light_ring(cfg))
    frame = render_frame(
        cfg,
        library,
        _scene(cfg, np.array([(240.0, 160.0)])),
        np.random.default_rng(0),
        _params(noise=False),
        depths=np.array([depth]),
    )
    adu = frame.adu.astype(float)
    background = np.median(adu)
    profile = radial_profile(adu / background - 1.0, (240.0, 160.0), 58)
    assert light_ring(profile, AppearanceRule.from_config(cfg).bead_radius_px) < 0.025


def test_drawn_offsets_follow_the_fitted_weights_and_the_fit_is_cached(cfg, small_library):
    rule = AppearanceRule.from_config(cfg)
    classes = optical_classes(small_library, rule, cfg["compose"]["max_centre_contrast"])
    a = small_library.spec.condenser_nas.index(0.7)
    mix = bright_mix(cfg, small_library, classes, a)
    assert bright_mix(cfg, small_library, classes, a) is mix
    rng = np.random.default_rng(0)
    drawn = [draw_frame_params(cfg, small_library, rng, classes).offset_na for _ in range(2000)]
    freq = [np.mean(np.isclose(drawn, o)) for o in small_library.spec.offsets_na]
    np.testing.assert_allclose(freq, mix.offset_weights, atol=0.04)


def test_bright_mix_applies_the_configured_light_ring_limit(cfg, small_library):
    # 0.5 um is bright-centred with a ring of 0.055: over a limit of 0.045, inside one of 0.5.
    cfg["compose"]["max_centre_contrast"] = 10.0
    classes = optical_classes(small_library, AppearanceRule.from_config(cfg), 10.0)
    half = small_library.spec.depths_um.index(0.5)
    usable = {}
    for limit in (0.045, 0.5):
        cfg["compose"]["max_light_ring"] = limit
        usable[limit] = bright_mix(cfg, small_library, classes, 0).usable[half]
    assert usable == {0.045: False, 0.5: True}


def test_grey_centred_beads_get_almost_no_light_ring(cfg):
    # They are too dim to be measured; the dimmest measured group's height is too much for them.
    contrast, height = typical_light_ring(cfg)
    assert np.interp(0.0, contrast, height) == 0.0
    assert np.interp(0.02, contrast, height) < 0.25 * height[1]
    assert (np.diff(contrast) > 0).all()
