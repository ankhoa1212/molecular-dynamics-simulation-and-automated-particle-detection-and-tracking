import copy

import pytest
import yaml

from synthetic_data.config import DEFAULT_CONFIG, ConfigError, load_config, resolve_path, validate


@pytest.fixture
def shipped():
    with open(DEFAULT_CONFIG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_shipped_config_has_measured_scale_and_real_frame_size():
    cfg = load_config()
    assert cfg["scale"]["pixel_um"] == 0.045
    assert (cfg["frame"]["width_px"], cfg["frame"]["height_px"]) == (3200, 2200)


def test_range_with_min_above_max_is_rejected_naming_the_key(shipped):
    bad = copy.deepcopy(shipped)
    bad["optics"]["wavelength_band_um"] = [0.7, 0.5]
    with pytest.raises(ConfigError, match="optics.wavelength_band_um"):
        validate(bad)


def test_malformed_range_is_rejected(shipped):
    bad = copy.deepcopy(shipped)
    bad["optics"]["wavelength_band_um"] = [0.5]
    with pytest.raises(ConfigError, match=r"\[min, max\]"):
        validate(bad)


def test_missing_required_key_is_rejected(shipped):
    bad = copy.deepcopy(shipped)
    del bad["scale"]["pixel_um"]
    with pytest.raises(ConfigError, match="missing required config key 'scale.pixel_um'"):
        validate(bad)


def test_non_positive_scale_is_rejected(shipped):
    bad = copy.deepcopy(shipped)
    bad["scale"]["pixel_um"] = 0
    with pytest.raises(ConfigError, match="scale.pixel_um"):
        validate(bad)


def test_relative_paths_resolve_against_config_directory(tmp_path, shipped):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(shipped))
    cfg = load_config(path)
    assert resolve_path(cfg, "output_dir") == (tmp_path / "output").resolve()
