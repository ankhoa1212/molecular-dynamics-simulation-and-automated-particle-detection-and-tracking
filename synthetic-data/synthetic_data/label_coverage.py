"""How many real beads of each appearance class carry a LodeSTAR label (U3).

Separates "the training set lacks these appearances" from "it has them but they're
unlabeled": on sampled training-split frames, label-free beads (``appearance``) are
matched one-to-one to LodeSTAR boxes within half a diameter, and coverage is reported
per class, along with labels that have no bead under them.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from synthetic_data.appearance import BRIGHT, DARK, FAINT, AppearanceRule, find_beads, measure_beads
from synthetic_data.config import resolve_path
from synthetic_data.pilot import lodestar_centres, match, match_radius_px
from synthetic_data.realdata import (
    check_allowed,
    matching_experiment,
    png_to_page,
    read_page,
    training_experiments,
)

CLASSES = (BRIGHT, FAINT, DARK)


def coverage_for_frame(
    frame: np.ndarray, labels: np.ndarray, rule: AppearanceRule, radius: float
) -> tuple[pd.DataFrame, int]:
    """Per label-free bead: class, visibility and whether a label covers it; plus the
    number of labels with no bead under them."""
    beads = find_beads(frame, rule)
    meas = measure_beads(frame, beads, rule)
    pi, li = match(beads, labels, radius)
    covered = np.zeros(len(beads), bool)
    covered[pi] = True
    table = pd.DataFrame(
        {
            "x": beads[:, 0] if len(beads) else [],
            "y": beads[:, 1] if len(beads) else [],
            "cls": meas.classes,
            "visibility": meas.visibility,
            "labeled": covered,
        }
    )
    return table, int(len(labels) - len(li))


def summarize(table: pd.DataFrame, unmatched_labels: int) -> pd.DataFrame:
    rows = []
    for cls in CLASSES + ("all",):
        sel = table if cls == "all" else table[table["cls"] == cls]
        rows.append(
            {
                "class": cls,
                "beads": len(sel),
                "labeled": int(sel["labeled"].sum()),
                "coverage": round(float(sel["labeled"].mean()), 4) if len(sel) else float("nan"),
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["unmatched_labels"] = unmatched_labels
    return out


def markdown_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def run_coverage(cfg: dict, frames_per_video: int, out_dir: Path, log=print) -> pd.DataFrame:
    """Coverage over ``frames_per_video`` labeled frames of each training video."""
    with open(resolve_path(cfg, "paths.coco_annotations"), encoding="utf-8") as fh:
        coco = json.load(fh)
    rule = AppearanceRule.from_config(cfg)
    radius = match_radius_px(cfg)
    labels = lodestar_centres(coco)
    experiments = training_experiments(cfg)
    tables, unmatched = [], 0
    for experiment in experiments:
        check_allowed(cfg, experiment)
        images = sorted(
            (im for im in coco["images"] if matching_experiment(im["file_name"], [experiment])),
            key=lambda im: im["file_name"],
        )
        for im in images:
            check_allowed(cfg, im["file_name"])  # full names: no substring overlap (R18)
        if not images:
            warnings.warn(
                f"no annotated frames for '{experiment}'; skipped", UserWarning, stacklevel=2
            )
            continue
        pick = np.linspace(0, len(images) - 1, min(frames_per_video, len(images))).astype(int)
        for image in [images[i] for i in pick]:
            try:
                path, page = png_to_page(cfg, image["file_name"])
            except Exception as error:  # a frame missing from the raw videos
                warnings.warn(f"{image['file_name']}: {error}; skipped", UserWarning, stacklevel=2)
                continue
            table, missing = coverage_for_frame(
                read_page(path, page), labels.get(image["id"], np.zeros((0, 2))), rule, radius
            )
            tables.append(table.assign(file_name=image["file_name"], experiment=experiment))
            unmatched += missing
        log(f"{experiment}: {len(pick)} frames")
    beads = pd.concat(tables, ignore_index=True)
    summary = summarize(beads, unmatched)
    out_dir.mkdir(parents=True, exist_ok=True)
    beads.to_csv(out_dir / "label_coverage_beads.csv", index=False)
    summary.to_csv(out_dir / "label_coverage.csv", index=False)
    (out_dir / "label_coverage.md").write_text(
        "# LodeSTAR label coverage by appearance class\n\n"
        f"Training-split videos (verified videos excluded), {frames_per_video} frames each; "
        f"a bead counts as labeled when a LodeSTAR box centre lies within {radius:.1f} px.\n\n"
        + markdown_table(summary)
        + f"\n\nLabels with no label-free bead under them: {unmatched}.\n"
    )
    return summary
