"""Load and validate the generator's YAML config.

Validation is schema-driven: ``SCHEMA`` maps dotted keys to the kind of value they
hold. Every listed key is required; ``range`` values must be ``[min, max]`` with
``min <= max``. Keys not in the schema pass through untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"

SCHEMA: dict[str, str] = {
    "scale.pixel_um": "positive",
    "frame.width_px": "int",
    "frame.height_px": "int",
    "frame.bit_depth": "int",
    "optics.objective_na": "positive",
    "optics.n_particle": "positive",
    "optics.n_medium": "positive",
    "optics.bead_radius_um": "positive",
    "optics.collection_na_fraction": "positive",
    "optics.wavelength_band_um": "range",
    "optics.wavelength_samples": "int",
    "optics.aberration_blur_px": "number",
    "labels.box_px": "positive",
    "labels.visibility_threshold": "number",
    "library.depth_um": "range",
    "library.depth_step_um": "positive",
    "library.condenser_na": "list",
    "library.offsets_na": "list",
    "library.tilt_spacing_na": "positive",
    "library.canvas_px": "int",
    "library.crop_px": "int",
    "library.file": "str",
    "compose.condenser_na": "range",
    "compose.max_centre_contrast": "positive",
    "compose.max_light_ring": "positive",
    "compose.background_adu": "range",
    "compose.illumination_gradient": "number",
    "compose.read_noise_adu": "number",
    "compose.gain_adu_per_count": "number",
    "sequence.depth_um": "range",
    "sequence.vertical_diffusion_fraction": "positive",
    "geometry.source": "str",
    "geometry.lammps_share": "number",
    "geometry.lammps_glob": "str",
    "geometry.seeded_area_fraction": "range",
    "appearance.background_sigma_diameters": "positive",
    "appearance.centre_contrast_threshold": "number",
    "appearance.faint_visibility": "number",
    "appearance.locate_min_contrast": "positive",
    "measure.frames_per_video": "int",
    "measure.calibration_file": "str",
    "verified.dir": "str",
    "verified.evaluation_experiments": "list",
    "paths.raw_video_dirs": "list",
    "verified.full_frames.csv": "str",
    "verified.full_frames.experiment": "str",
    "verified.crops": "list",
    "pilot.output_dir": "str",
    "pilot.match_distance_diameters": "positive",
    "pilot.synthetic_run": "str",
    "pilot.synthetic_frames": "int",
    "pilot.seeds": "list",
    "lammps.lattice_spacing": "positive",
    "lammps.pair_sigma": "positive",
    "lammps.pair_cutoff": "positive",
    "lammps.epsilon": "number",
    "lammps.temperature": "positive",
    "lammps.gamma": "positive",
    "lammps.box_margin_sigma": "number",
    "lammps.dt_equil": "positive",
    "lammps.equil_diffusion_sigma2": "positive",
    "lammps.dt": "positive",
    "lammps.frame_displacement_px": "positive",
    "lammps.area_fractions": "list",
    "sequence.max_area_fraction": "positive",
    "paths.coco_annotations": "str",
    "paths.rf_detr_config": "str",
    "paths.lammps_parser_dir": "str",
    "output_dir": "str",
    "seed": "int",
}


class ConfigError(ValueError):
    """A config value is missing or malformed; the message names the key."""


def get(cfg: dict, dotted: str) -> Any:
    """Return ``cfg`` at a dotted key, raising ConfigError naming the key if absent."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"missing required config key '{dotted}'")
        node = node[part]
    return node


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check(dotted: str, kind: str, value: Any) -> None:
    if kind == "range":
        if not (isinstance(value, list) and len(value) == 2 and all(map(_is_number, value))):
            raise ConfigError(f"'{dotted}' must be a [min, max] pair of numbers, got {value!r}")
        if value[0] > value[1]:
            raise ConfigError(f"'{dotted}' has min {value[0]} > max {value[1]}")
    elif kind == "int":
        if not (isinstance(value, int) and not isinstance(value, bool)):
            raise ConfigError(f"'{dotted}' must be an integer, got {value!r}")
    elif kind == "number":
        if not _is_number(value):
            raise ConfigError(f"'{dotted}' must be a number, got {value!r}")
    elif kind == "positive":
        if not _is_number(value) or value <= 0:
            raise ConfigError(f"'{dotted}' must be a positive number, got {value!r}")
    elif kind == "list":
        if not isinstance(value, list) or not value:
            raise ConfigError(f"'{dotted}' must be a non-empty list, got {value!r}")
    elif kind == "str":
        if not isinstance(value, str) or not value:
            raise ConfigError(f"'{dotted}' must be a non-empty string, got {value!r}")
    else:  # pragma: no cover - schema typo
        raise AssertionError(f"unknown schema kind {kind!r} for {dotted}")


def validate(cfg: dict) -> dict:
    """Check every schema key; return ``cfg`` unchanged so calls can chain."""
    if not isinstance(cfg, dict):
        raise ConfigError("config must be a mapping at the top level")
    for dotted, kind in SCHEMA.items():
        _check(dotted, kind, get(cfg, dotted))
    return cfg


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Read, validate and return the config, with ``_config_dir`` set for path resolution."""
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    validate(cfg)
    cfg["_config_dir"] = str(path.parent)
    return cfg


def resolve_path(cfg: dict, dotted: str) -> Path:
    """Resolve a path-valued key against the config file's directory."""
    value = Path(get(cfg, dotted))
    if value.is_absolute():
        return value
    return (Path(cfg.get("_config_dir", ".")) / value).resolve()
