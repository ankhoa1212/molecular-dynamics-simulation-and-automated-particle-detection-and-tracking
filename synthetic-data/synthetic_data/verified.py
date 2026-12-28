"""The human-verified 100% Redo labels (2026-11-25), as bead centres in full-frame px (U11).

Centre points for all 300 full frames (detector output corrected by hand), used to score the
pilot. The other verified video, the higher-concentration 80% one, has two hand-boxed crops
that nothing reads yet; both videos stay out of training (``realdata.evaluation_experiments``).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from synthetic_data.config import get


def _root(cfg: dict) -> Path:
    return (Path(cfg["_config_dir"]) / get(cfg, "verified.dir")).resolve()


def full_frame_experiment(cfg: dict) -> str:
    return get(cfg, "verified.full_frames.experiment")


def full_frames_path(cfg: dict) -> Path:
    return _root(cfg) / get(cfg, "verified.full_frames.csv")


def full_frame_centres(cfg: dict) -> pd.DataFrame:
    """The 100% Redo truth: columns ``frame``, ``x``, ``y`` (full-frame px)."""
    table = pd.read_csv(full_frames_path(cfg))
    return table[["frame", "x", "y"]].astype({"frame": int, "x": float, "y": float})
