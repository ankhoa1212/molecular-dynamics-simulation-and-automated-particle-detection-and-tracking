"""The human-verified labels (2026-11-25), as bead centres in full-frame px (U11).

Two parts, both from training videos that are therefore held out of every pilot group:
- the higher-concentration 100% Redo video: centre points for all 300 full frames
  (detector output corrected by hand), used to score the pilot;
- the higher-concentration 80% video: two hand-boxed crops, every 10th frame, used to
  set the faint-bead visibility threshold (the reviewers' rule, R19).

Crop CSVs give centres inside the crop; ``origin_px`` (found by matching the crop TIFFs
against the raw recording) maps them to the full frame, and crop slice ``k`` is video
frame ``k * frame_stride``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from synthetic_data.config import get


@dataclass(frozen=True)
class Crop:
    csv: Path
    experiment: str
    origin_px: tuple[int, int]
    size_px: tuple[int, int]
    frame_stride: int


def _root(cfg: dict) -> Path:
    return (Path(cfg["_config_dir"]) / get(cfg, "verified.dir")).resolve()


def crops(cfg: dict) -> list[Crop]:
    return [
        Crop(
            csv=_root(cfg) / c["csv"],
            experiment=c["experiment"],
            origin_px=tuple(c["origin_px"]),
            size_px=tuple(c["size_px"]),
            frame_stride=int(c["frame_stride"]),
        )
        for c in get(cfg, "verified.crops")
    ]


def crop_centres(crop: Crop) -> pd.DataFrame:
    """Columns ``frame`` (video frame), ``x``, ``y`` (full-frame px)."""
    table = pd.read_csv(crop.csv)
    return pd.DataFrame(
        {
            "frame": table["frame"].astype(int) * crop.frame_stride,
            "x": table["center_x"].astype(float) + crop.origin_px[0],
            "y": table["center_y"].astype(float) + crop.origin_px[1],
        }
    )


def in_crop(crop: Crop, xy: np.ndarray, inset_px: float = 0.0) -> np.ndarray:
    x0, y0 = crop.origin_px
    w, h = crop.size_px
    return (
        (xy[:, 0] >= x0 + inset_px)
        & (xy[:, 0] < x0 + w - inset_px)
        & (xy[:, 1] >= y0 + inset_px)
        & (xy[:, 1] < y0 + h - inset_px)
    )


def full_frame_experiment(cfg: dict) -> str:
    return get(cfg, "verified.full_frames.experiment")


def full_frames_path(cfg: dict) -> Path:
    return _root(cfg) / get(cfg, "verified.full_frames.csv")


def full_frame_centres(cfg: dict) -> pd.DataFrame:
    """The 100% Redo truth: columns ``frame``, ``x``, ``y`` (full-frame px)."""
    table = pd.read_csv(full_frames_path(cfg))
    return table[["frame", "x", "y"]].astype({"frame": int, "x": float, "y": float})
