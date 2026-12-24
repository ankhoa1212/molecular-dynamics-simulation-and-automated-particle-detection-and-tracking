"""Access to the real recordings: experiment splits, raw TIFF pages, and the R18 guard.

Training PNGs in ``data/2um-coco-merged`` are named ``<video stem>_frame_<page>.png``,
where ``<page>`` is the page of the raw Micro-Manager TIFF ``<video stem>.tif``.
Experiments are matched by substring, the way ``rf-detr/dataset.py``'s
``split_by_experiment`` matches them.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile
import yaml

from synthetic_data.config import ConfigError, get, resolve_path

PNG_NAME = re.compile(r"^(?P<stem>.+)_frame_(?P<page>\d+)\.png$")


class ExcludedVideoError(ValueError):
    """A test-split or verified-evaluation video was passed to a tuning step (R18)."""


def experiment_splits(cfg: dict) -> dict[str, list[str]]:
    """The train/val/test experiment substrings from ``rf-detr/config.yaml``."""
    with open(resolve_path(cfg, "paths.rf_detr_config"), encoding="utf-8") as fh:
        dataset = yaml.safe_load(fh)["dataset"]
    return {
        "train": list(dataset["train_experiments"]),
        "val": list(dataset["val_experiments"]),
        "test": list(dataset["test_experiments"]),
    }


def evaluation_experiments(cfg: dict) -> list[str]:
    return list(get(cfg, "verified.evaluation_experiments"))


def excluded_experiments(cfg: dict) -> list[str]:
    """Experiments no measurement or training group may use: test split plus verified."""
    return experiment_splits(cfg)["test"] + evaluation_experiments(cfg)


def matching_experiment(name: str, experiments: list[str]) -> str | None:
    for experiment in experiments:
        if experiment in name:
            return experiment
    return None


def check_allowed(cfg: dict, name: str, allow_evaluation: bool = False) -> None:
    """Raise ExcludedVideoError if ``name`` belongs to the test split or (unless
    ``allow_evaluation``) a verified video. ``name`` should be a full video or frame file
    name: a short substring of an excluded name does not contain the experiment string, so
    ``find_video`` re-checks the file it resolves."""
    splits = experiment_splits(cfg)
    hit = matching_experiment(name, splits["test"])
    if hit:
        raise ExcludedVideoError(
            f"'{name}' is test-split experiment '{hit}'; test videos are never used for "
            "tuning or training (R18)"
        )
    if allow_evaluation:
        return
    hit = matching_experiment(name, evaluation_experiments(cfg))
    if hit:
        raise ExcludedVideoError(
            f"'{name}' is verified-evaluation experiment '{hit}'; evaluation videos are never "
            "used for tuning or training (R18)"
        )


def training_experiments(cfg: dict) -> list[str]:
    """Training-split experiments minus the verified evaluation videos."""
    evaluation = evaluation_experiments(cfg)
    return [e for e in experiment_splits(cfg)["train"] if not matching_experiment(e, evaluation)]


@lru_cache(maxsize=None)
def _video_index(dirs: tuple[str, ...]) -> tuple[Path, ...]:
    found: list[Path] = []
    for directory in dirs:
        found.extend(sorted(Path(directory).glob("*.tif")))
    return tuple(found)


def raw_videos(cfg: dict) -> list[Path]:
    dirs = tuple(
        str((Path(cfg["_config_dir"]) / d).resolve()) for d in get(cfg, "paths.raw_video_dirs")
    )
    return list(_video_index(dirs))


def find_video(cfg: dict, experiment: str, allow_evaluation: bool = False) -> Path:
    """The one raw TIFF whose name contains ``experiment``.

    The resolved file is checked against the test split and the verified videos (R18), so a
    short substring can't reach them; only the pilot's evaluation readers pass
    ``allow_evaluation``. Test-split videos are never returned.
    """
    hits = [p for p in raw_videos(cfg) if experiment in p.name]
    if len(hits) != 1:
        raise ConfigError(
            f"expected one raw video matching '{experiment}', found {len(hits)}: "
            f"{[p.name for p in hits]}"
        )
    check_allowed(cfg, hits[0].name, allow_evaluation)
    return hits[0]


def png_to_page(cfg: dict, file_name: str) -> tuple[Path, int]:
    """Map a training PNG name to its raw TIFF and page index."""
    match = PNG_NAME.match(Path(file_name).name)
    if not match:
        raise ValueError(f"'{file_name}' is not a <video>_frame_<page>.png name")
    stem, page = match["stem"], int(match["page"])
    hits = [p for p in raw_videos(cfg) if p.name == f"{stem}.tif"]
    if len(hits) != 1:
        raise ConfigError(f"expected one raw video named '{stem}.tif', found {len(hits)}")
    return hits[0], page


def read_page(path: Path, page: int) -> np.ndarray:
    """One raw frame as float32 ADU."""
    with tifffile.TiffFile(path) as tif:
        return tif.pages[page].asarray().astype(np.float32)


def page_count(path: Path) -> int:
    with tifffile.TiffFile(path) as tif:
        return len(tif.pages)
