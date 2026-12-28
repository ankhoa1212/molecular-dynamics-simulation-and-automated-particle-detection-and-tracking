import dataclasses
import math

import numpy as np
import pytest

from synthetic_data.config import ConfigError, load_config
from synthetic_data.library import (
    Library,
    LibrarySpec,
    build,
    disk_weight,
    radial_profile_of,
    tilt_grid,
    visible_centre_px,
)

from conftest import SMALL  # noqa: E402

BRIGHT_DEPTH = 1.0  # bright-centred at this condenser NA (exploratory sweep)


@pytest.fixture
def small(small_library):
    return small_library


def _index(values, value):
    return int(np.argmin(np.abs(np.asarray(values) - value)))


def test_config_spec_matches_the_measured_optics():
    spec = LibrarySpec.from_config(load_config())
    assert spec.pixel_um == 0.045
    assert spec.collection_na == pytest.approx(0.98 * 1.33)
    assert spec.depths_um[0] == -2.5 and spec.depths_um[-1] == pytest.approx(4.0)
    assert spec.crop_px % 2 == 1


def test_offsets_must_lie_on_the_direction_grid():
    cfg = load_config()
    cfg["library"]["offsets_na"] = [0.0, 0.07]
    with pytest.raises(ConfigError, match="multiple of tilt_spacing_na"):
        LibrarySpec.from_config(cfg)


def test_disk_weight_ramps_across_the_edge():
    d = np.array([0.0, 0.675, 0.7, 0.725, 0.8])
    np.testing.assert_allclose(disk_weight(d, 0.7, 0.05), [1.0, 1.0, 0.5, 0.0, 0.0])
    np.testing.assert_allclose(disk_weight(d, 0.0, 0.05), [1.0, 0, 0, 0, 0])


def test_direction_grid_contains_each_offset_centre():
    grid = tilt_grid(SMALL)
    for o in SMALL.offsets_na:
        assert np.min(np.hypot(grid[:, 0] - o, grid[:, 1])) < 1e-9


def test_on_axis_illumination_gives_round_beads(small):
    # Rotating by 90 degrees compares the image with itself pixel for pixel, so the check
    # isn't polluted by radial binning on the steep core.
    for i in range(len(SMALL.depths_um)):
        image = small.images[i, 0, 0].astype(float)
        contrast = np.abs(image - 1).mean()
        assert np.abs(image - np.rot90(image)).mean() < 0.01 * contrast
        np.testing.assert_allclose(image, image[:, ::-1], atol=1e-6)


def test_off_axis_illumination_moves_the_spot_toward_plus_x(small):
    # At a depth with a centred bright spot, any off-axis tilt along +x moves it toward +x.
    # The shift is not monotonic in offset or depth (ring-like maxima near focus make the
    # "spot" ill-defined, as for real beads); composition maps px to NA through this sweep.
    shift = small.spot_shift_px[_index(SMALL.depths_um, BRIGHT_DEPTH), 0]
    assert abs(shift[0]) < 0.5
    assert shift[1] > 1.0 and shift[2] > 1.0


def test_bright_depth_has_core_and_one_trough(small):
    profile = radial_profile_of(small.lookup(BRIGHT_DEPTH, 0.7, 0.0)) - 1
    core = profile[0]
    assert core > 0.3
    trough = int(np.argmin(profile))
    assert profile[trough] < 0
    # No second bright ring beyond the trough above 5% of the core's excess.
    assert profile[trough:].max() < 0.05 * core + 1e-9 or profile[trough:].max() < 0.05


def test_depth_sweep_spans_bright_and_dark_centres(small):
    c = SMALL.crop_px // 2
    centres = small.images[:, 0, 0, c, c] - 1
    assert centres.max() > 0.3 and centres.min() < -0.1


def test_lookup_interpolates_linearly_in_depth(small):
    a, b = small.lookup(0.5, 0.7, 0.1), small.lookup(1.0, 0.7, 0.1)
    np.testing.assert_allclose(small.lookup(0.75, 0.7, 0.1), 0.5 * (a + b), rtol=1e-6)


def test_lookup_outside_depth_range_raises(small):
    with pytest.raises(ValueError, match="outside the library range"):
        small.lookup(1.6, 0.7, 0.0)
    with pytest.raises(ValueError, match="illumination offset"):
        small.lookup(0.0, 0.7, 0.5)


def test_save_load_round_trip_and_mismatch(small, tmp_path):
    path = tmp_path / "lib.npz"
    small.save(path)
    loaded = Library.load(path, expected=SMALL)
    np.testing.assert_array_equal(loaded.images, small.images)
    other = dataclasses.replace(SMALL, pixel_um=0.108)
    with pytest.raises(ConfigError, match="pixel_um"):
        Library.load(path, expected=other)
    other = dataclasses.replace(SMALL, bead_radius_um=2.5)
    with pytest.raises(ConfigError, match="bead_radius_um"):
        Library.load(path, expected=other)


def test_canvas_padding_keeps_truncation_under_two_percent():
    spec = dataclasses.replace(
        SMALL,
        depths_um=(-2.5, 0.0, 2.5),
        condenser_nas=(0.8,),
        offsets_na=(0.0,),
        tilt_spacing_na=0.4,
        crop_px=177,
        canvas_px=768,
    )
    base = build(spec)
    doubled = build(dataclasses.replace(spec, canvas_px=1536))
    rms = np.sqrt(((base - doubled) ** 2).mean(axis=(-1, -2)))
    contrast = np.sqrt(((doubled - 1) ** 2).mean(axis=(-1, -2)))
    assert np.all(rms / contrast < 0.02)


@pytest.mark.parametrize("canvas_px", [384, 385])
def test_bead_sits_on_the_crop_centre_for_either_canvas_parity(canvas_px):
    # An on-axis bead is point-symmetric about its centre, so the crop must be too; a bead
    # one pixel off the centre pixel breaks the symmetry.
    spec = dataclasses.replace(
        SMALL, depths_um=(BRIGHT_DEPTH,), offsets_na=(0.0,), canvas_px=canvas_px
    )
    image = build(spec)[0, 0, 0]
    assert np.abs(image - image[::-1, ::-1]).max() < 1e-6 * np.abs(image - 1).max()


def test_light_beyond_the_bead_is_lowered_to_the_typical_ring_and_nothing_else_changes(small):
    # The model's rings are far stronger than real ones, worst around dark-centred beads.
    # Heights by centre contrast: 0.005 when dark, 0.02 when bright.
    natural = small.prepared(5.0)
    limited = small.prepared(5.0, (np.array([-0.1, 0.5]), np.array([0.005, 0.02])))
    radius = SMALL.bead_radius_um / SMALL.pixel_um
    c = SMALL.crop_px // 2
    y, x = np.ogrid[-c : c + 1, -c : c + 1]
    on_bead = np.hypot(x, y) <= radius
    np.testing.assert_array_equal(limited.images[..., on_bead], natural.images[..., on_bead])
    darker = natural.images <= 1.0  # dark rings stay as they are, wherever they reach
    np.testing.assert_array_equal(limited.images[darker], natural.images[darker])

    far = np.hypot(x, y) > 1.3 * radius
    dark, bright = _index(SMALL.depths_um, -1.0), _index(SMALL.depths_um, BRIGHT_DEPTH)
    assert natural.images[dark, 0, 0][far].max() > 1.05
    assert limited.images[dark, 0, 0][far].max() <= 1.005 + 1e-6
    assert limited.images[bright, 0, 0][far].max() <= 1.02 + 1e-6
    # What the optics gave is kept, so the depths with the worst rings can still be refused.
    np.testing.assert_allclose(limited.light_ring, natural.light_ring)
    assert natural.light_ring[dark, 0, 0] > 0.05
    np.testing.assert_array_equal(limited.spot_shift_px, natural.spot_shift_px)


def test_blur_softens_edges_and_keeps_background(small):
    blurred = small.prepared(5.0)
    original = small.lookup(BRIGHT_DEPTH, 0.7, 0.0)
    soft = blurred.lookup(BRIGHT_DEPTH, 0.7, 0.0)
    assert np.abs(np.diff(soft, axis=1)).max() < 0.5 * np.abs(np.diff(original, axis=1)).max()
    assert soft[0, 0] == pytest.approx(1.0, abs=1e-3)  # far field stays at background
    assert blurred.spot_shift_px.shape == small.spot_shift_px.shape


def test_saved_libraries_hold_only_images_and_an_unreadable_file_names_the_fix(small, tmp_path):
    path = tmp_path / "lib.npz"
    small.save(path)
    with np.load(path) as data:
        assert sorted(data.files) == ["images", "metadata"]
    assert [p.name for p in tmp_path.iterdir()] == ["lib.npz"]  # no temporary file left
    path.write_bytes(path.read_bytes()[:1000])  # cut short, as a crash mid-write would
    with pytest.raises(ConfigError, match="build-library"):
        Library.load(path)


def test_visible_centre_follows_the_dark_ring_beyond_the_geometric_shift():
    spec = dataclasses.replace(SMALL, depths_um=(1.0,), offsets_na=(0.1,))
    c, radius = spec.crop_px // 2, spec.bead_radius_um / spec.pixel_um
    tilt = math.asin(0.1 / spec.n_medium)
    geometric = 1.0 * math.tan(tilt) / spec.pixel_um
    yy, xx = np.mgrid[: spec.crop_px, : spec.crop_px]
    r = np.hypot(xx - (c + geometric + 3.0), yy - c)
    ringed = 1.0 - 0.3 * np.exp(-(((r - 1.1 * radius) / 3.0) ** 2))
    images = ringed.astype(np.float32)[None, None, None]
    assert visible_centre_px(spec, images)[0, 0, 0] == pytest.approx(geometric + 3.0, abs=0.3)
    # Without a ring to fit, the geometric position stands.
    flat = np.ones_like(images)
    assert visible_centre_px(spec, flat)[0, 0, 0] == pytest.approx(geometric)
