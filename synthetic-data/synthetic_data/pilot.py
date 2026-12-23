"""Pilot kit: build, score and judge the synthetic-data pilot (U11).

Four training groups share the same real videos (the training split minus both
verified videos) so every comparison changes one thing:

- ``R``: original LodeSTAR labels (the baseline; the existing models trained on the
  verified videos, so they can't be scored on them);
- ``A``: R plus photometric augmentation (an RF-DETR ``aug_config`` override);
- ``L``: A plus a box for every label-free bead at or above the visibility threshold with
  no LodeSTAR box within half a diameter and a dark ring all the way round (corrected
  faint-bead labels, R19);
- ``S``: L's real frames plus synthetic frames, so faint beads never get contradictory
  supervision, with the same augmentation. S trains for proportionally fewer epochs, so
  every group gets the same number of optimizer steps: R and A were still improving at
  the epoch cap, so extra steps alone would otherwise count as a gain from the synthetic
  frames.

L and S pick their best checkpoint against validation frames that carry L's added
labels too; corrected validation labels are part of the label-fix treatment.

Scoring matches predictions on the 100% Redo frames to the verified centres within
half a diameter and reports recall per appearance class (the same label-free rule as
everywhere else), precision and F1, as mean and spread over seeds. The visibility
threshold comes from the 80% crops only, and nothing is fitted to the 100% Redo frames
(R18). They aren't fully unseen, though: group L's ring test (``dark_all_around``) was
added after a check of the first pilot's false positives on them.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from detectors_common.tiling import tile_starts

from synthetic_data.appearance import (
    BRIGHT,
    DARK,
    FAINT,
    AppearanceRule,
    BeadMeasurement,
    dark_all_around,
    find_beads,
    measure_beads,
)
from synthetic_data.config import ConfigError, get, resolve_path
from synthetic_data.files import atomic_write_text, file_identity, fingerprint
from synthetic_data.labels import coco_box, coco_document, yolo_label_text
from synthetic_data.realdata import (
    ExcludedVideoError,
    experiment_splits,
    find_video,
    matching_experiment,
    png_to_page,
    read_page,
    excluded_experiments,
    training_experiments,
)
from synthetic_data import verified

GROUPS = ("R", "A", "L", "S")
PREDICTION_FILE = re.compile(rf"^({'|'.join(map(re.escape, GROUPS))})_seed(\d+)\.csv$", re.I)
CLASSES = (BRIGHT, FAINT, DARK)
EVALUATION_SET = "verified-100-redo"
# Bumped whenever which detections group L adds changes, so cached additions recompute.
ADDITION_RULE = "visible, unlabeled, dark all around (v2)"


def pilot_dir(cfg: dict) -> Path:
    return resolve_path(cfg, "pilot.output_dir")


def match_radius_px(cfg: dict) -> float:
    rule = AppearanceRule.from_config(cfg)
    return get(cfg, "pilot.match_distance_diameters") * rule.diameter_px


# --- Matching -------------------------------------------------------------------------


def match(
    pred: np.ndarray, truth: np.ndarray, max_distance: float
) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matches within ``max_distance`` minimizing total distance.

    Returns index arrays ``(pred_idx, truth_idx)`` of matched pairs.
    """
    if not len(pred) or not len(truth):
        return np.zeros(0, int), np.zeros(0, int)
    tree = cKDTree(truth)
    pairs = tree.query_ball_point(pred, max_distance)
    rows, cols, dist = [], [], []
    for i, js in enumerate(pairs):
        for j in js:
            rows.append(i)
            cols.append(j)
            dist.append(np.hypot(*(pred[i] - truth[j])))
    if not rows:
        return np.zeros(0, int), np.zeros(0, int)
    pred_ids, row = np.unique(rows, return_inverse=True)
    truth_ids, col = np.unique(cols, return_inverse=True)
    big = max_distance * 1e3
    cost = np.full((len(pred_ids), len(truth_ids)), big)
    cost[row, col] = dist
    r, c = linear_sum_assignment(cost)
    ok = cost[r, c] < big
    return pred_ids[r[ok]], truth_ids[c[ok]]


# --- Threshold calibration on the verified 80% crops ----------------------------------


def crop_video(cfg: dict, crop: verified.Crop) -> Path:
    """The raw video of a verified crop, which tunes the threshold, so it must never be the
    scoring video (R18). Checked on the resolved file, as a short configured name can
    resolve to it."""
    path = find_video(cfg, crop.experiment, allow_evaluation=True)
    if matching_experiment(path.name, [verified.full_frame_experiment(cfg)]):
        raise ExcludedVideoError(
            f"crop '{crop.experiment}' resolves to the scoring video {path.name}; the scoring "
            "video must not set the threshold (R18)"
        )
    return path


def calibrate_threshold(cfg: dict, log=print) -> dict:
    """Visibility threshold that best reproduces which beads the reviewers labeled.

    Positives: verified crop beads (visibility measured at their centres). Negatives:
    label-free detections inside the crop with no verified bead within the match radius.
    The threshold maximizes F1 of "visibility >= t means labeled".
    """
    rule = AppearanceRule.from_config(cfg)
    radius = match_radius_px(cfg)
    pos, neg, sources = [], [], []
    for crop in verified.crops(cfg):
        path = crop_video(cfg, crop)
        centres = verified.crop_centres(crop)
        frames = sorted(centres["frame"].unique())
        for frame_index in frames:
            frame = read_page(path, int(frame_index))
            truth = centres[centres["frame"] == frame_index][["x", "y"]].to_numpy()
            found = find_beads(frame, rule)
            found = found[verified.in_crop(crop, found, inset_px=4)]
            pos.extend(measure_beads(frame, truth, rule).visibility)
            matched, _ = match(found, truth, radius)
            unmatched = np.setdiff1d(np.arange(len(found)), matched)
            if len(unmatched):
                neg.extend(measure_beads(frame, found[unmatched], rule).visibility)
        sources.append(f"{crop.csv.parent.name}: {path.name} frames {frames[0]}-{frames[-1]}")
        log(f"{crop.csv.parent.name}: {len(frames)} frames")
    pos, neg = np.asarray(pos), np.asarray(neg)
    fit = threshold_from_visibilities(pos, neg, AppearanceRule.from_config(cfg).min_visibility)
    return {
        **fit,
        "group_l_additions": additions_precision(cfg, log),
        "reviewer_labeled": {
            "n": int(len(pos)),
            "visibility": {f"p{q}": round(float(np.percentile(pos, q)), 3) for q in (1, 5, 25, 50)},
        },
        "unlabeled_detections": {"n": int(len(neg))},
        "method": "F1-optimal visibility cut between verified crop beads and unmatched detections",
        "sources": sources,
    }


def additions_precision(cfg: dict, log=print) -> dict:
    """How many of group L's added boxes are real beads, measured on the verified crops.

    In crop frames that also carry LodeSTAR labels, group L adds the detections
    ``additions`` picks; one counts as real when a reviewer-verified bead lies within the
    match radius.
    """
    with open(resolve_path(cfg, "paths.coco_annotations"), encoding="utf-8") as fh:
        coco = json.load(fh)
    rule = AppearanceRule.from_config(cfg)
    radius = match_radius_px(cfg)
    threshold = get(cfg, "labels.visibility_threshold")
    labels = lodestar_centres(coco)
    added = {c: [0, 0] for c in CLASSES}
    verified_total = missed_by_lodestar = 0
    for crop in verified.crops(cfg):
        path = crop_video(cfg, crop)
        ids = {}
        for im in coco["images"]:
            if matching_experiment(im["file_name"], [crop.experiment]):
                ids[int(im["file_name"].rsplit("_", 1)[1].split(".")[0])] = im["id"]
        centres = verified.crop_centres(crop)
        for frame_index in sorted(set(centres["frame"]) & set(ids)):
            frame = read_page(path, int(frame_index))
            truth = centres[centres["frame"] == frame_index][["x", "y"]].to_numpy()
            found = find_beads(frame, rule)
            found = found[verified.in_crop(crop, found, inset_px=4)]
            lodestar = labels.get(ids[frame_index], np.zeros((0, 2)))
            add, meas = additions(cfg, frame, found, lodestar, threshold)
            real = cKDTree(truth).query(found)[0] <= radius if len(found) else np.zeros(0, bool)
            for c in CLASSES:
                sel = add & (meas.classes == c)
                added[c][0] += int(sel.sum())
                added[c][1] += int((sel & real).sum())
            verified_total += len(truth)
            if len(lodestar):
                missed_by_lodestar += int((cKDTree(lodestar).query(truth)[0] > radius).sum())
            else:
                missed_by_lodestar += len(truth)
    total = sum(v[0] for v in added.values())
    real_total = sum(v[1] for v in added.values())
    log(f"group L additions on the crops: {total}, {real_total} real beads")
    return {
        "added": total,
        "real": real_total,
        "precision": round(real_total / total, 4) if total else None,
        "by_class": {c: {"added": v[0], "real": v[1]} for c, v in added.items()},
        "verified_beads": verified_total,
        "verified_beads_lodestar_missed": missed_by_lodestar,
        "method": f"group L's additions ({ADDITION_RULE}) checked against verified crop "
        "beads, in crop frames LodeSTAR labeled",
    }


def threshold_from_visibilities(pos: np.ndarray, neg: np.ndarray, floor: float) -> dict:
    """F1-optimal cut between labeled (``pos``) and unlabeled (``neg``) bead visibilities.

    Thresholds scoring within 0.002 of the best F1 fit equally well. If that plateau
    reaches down to the detection ``floor``, the data hold no faint beads the reviewers
    skipped, so they don't identify the rule and the threshold is reported as None.
    """
    candidates = np.unique(np.concatenate([pos, neg, [0.0]]))
    f1 = np.array(
        [
            2 * np.sum(pos >= t) / max(2 * np.sum(pos >= t) + np.sum(neg >= t) + np.sum(pos < t), 1)
            for t in candidates
        ]
    )
    best = int(np.argmax(f1))
    plateau = candidates[f1 >= f1[best] - 0.002]
    identified = bool(plateau.min() > floor)
    return {
        "visibility_threshold": round(float(candidates[best]), 3) if identified else None,
        "identified": identified,
        "f1": round(float(f1[best]), 4),
        "equally_good_range": [round(float(plateau.min()), 3), round(float(plateau.max()), 3)],
    }


# --- Group L: missed beads ------------------------------------------------------------


def lodestar_centres(coco: dict) -> dict[int, np.ndarray]:
    out: dict[int, list] = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        out.setdefault(a["image_id"], []).append((x + w / 2, y + h / 2))
    return {k: np.array(v) for k, v in out.items()}


def additions(
    cfg: dict, frame: np.ndarray, found: np.ndarray, lodestar: np.ndarray, threshold: float
) -> tuple[np.ndarray, BeadMeasurement]:
    """Which label-free detections ``found`` group L adds as labels, and their measurement.

    A detection is added when it is visible at or above ``threshold``, has no LodeSTAR box
    within the match radius, and is dark all the way round (``dark_all_around``). The ring
    test keeps the boxes off the plateaus and hollows beside bright beads, debris and
    smudges, which made up most additions in the sparse training videos.
    """
    rule = AppearanceRule.from_config(cfg)
    meas = measure_beads(frame, found, rule)
    add = meas.visibility >= threshold
    if len(lodestar) and len(found):
        add &= cKDTree(lodestar).query(found)[0] > match_radius_px(cfg)
    if add.any():
        add[add] = dark_all_around(frame, found[add], rule)
    return add, meas


def missed_beads(
    cfg: dict, file_name: str, lodestar: np.ndarray, threshold: float
) -> list[tuple[float, float, float]]:
    """Group L's added beads in one training frame (``additions``): ``(x, y, visibility)``."""
    rule = AppearanceRule.from_config(cfg)
    path, page = png_to_page(cfg, file_name)
    frame = read_page(path, page)
    found = find_beads(frame, rule)
    w, h = get(cfg, "frame.width_px"), get(cfg, "frame.height_px")
    inside = (found[:, 0] >= 0) & (found[:, 0] < w) & (found[:, 1] >= 0) & (found[:, 1] < h)
    found = found[inside]
    if not len(found):
        return []
    keep, meas = additions(cfg, frame, found, lodestar, threshold)
    vis = meas.visibility
    return [(float(x), float(y), float(v)) for (x, y), v in zip(found[keep], vis[keep])]


_WORKER: dict = {}


def _init_worker(cfg: dict) -> None:
    _WORKER["cfg"] = cfg


def _worker_missed(args: tuple) -> tuple[str, list]:
    file_name, lodestar, threshold, cache, key = args
    added = missed_beads(_WORKER["cfg"], file_name, np.asarray(lodestar).reshape(-1, 2), threshold)
    atomic_write_text(Path(cache), json.dumps({"key": key, "added": added}))
    return file_name, added


def _added_key(cfg: dict, threshold: float, lodestar: list) -> str:
    """Everything one image's missed-bead result depends on, besides the raw frame."""
    return fingerprint(
        {
            "threshold": threshold,
            "addition_rule": ADDITION_RULE,
            "rule": asdict(AppearanceRule.from_config(cfg)),
            "match_radius_px": match_radius_px(cfg),
            "frame": [get(cfg, "frame.width_px"), get(cfg, "frame.height_px")],
            "lodestar": lodestar,
        }
    )


def added_labels(
    cfg: dict, coco: dict, images: list[dict], threshold: float, workers: int, log=print
) -> dict:
    """Missed beads for every image, cached per image under ``<pilot>/added/``."""
    cache_dir = pilot_dir(cfg) / "added"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lodestar = lodestar_centres(coco)
    result, todo = {}, []
    for image in images:
        cache = cache_dir / (Path(image["file_name"]).stem + ".json")
        boxes = lodestar.get(image["id"], np.zeros((0, 2))).tolist()
        key = _added_key(cfg, threshold, boxes)
        if cache.exists():
            data = json.loads(cache.read_text())
            if data.get("key") == key:
                result[image["file_name"]] = data["added"]
                continue
        todo.append((image["file_name"], boxes, threshold, str(cache), key))
    log(f"missed-bead search: {len(result)} cached, {len(todo)} to compute")
    if todo:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max(1, workers), mp_context=context, initializer=_init_worker, initargs=(cfg,)
        ) as pool:
            for k, (name, added) in enumerate(pool.map(_worker_missed, todo)):
                result[name] = added
                if k % 50 == 0:
                    log(f"  {k + 1}/{len(todo)}")
    return result


# --- Building groups ------------------------------------------------------------------


def group_experiments(cfg: dict) -> dict[str, list[str]]:
    """Training and validation experiments for every group (verified videos removed)."""
    splits = experiment_splits(cfg)
    excluded = excluded_experiments(cfg)
    val = [e for e in splits["val"] if not matching_experiment(e, excluded)]
    return {"train": training_experiments(cfg), "val": val}


def check_group_inputs(cfg: dict, file_names: list[str]) -> None:
    excluded = excluded_experiments(cfg)
    for name in file_names:
        hit = matching_experiment(name, excluded)
        if hit:
            raise ExcludedVideoError(
                f"'{name}' belongs to excluded experiment '{hit}' (test split or verified "
                "evaluation); it can't enter a pilot training group (R18)"
            )


def write_group(
    cfg: dict,
    group: str,
    entries: list[tuple[Path, str, list[list[float]]]],
    experiments: dict[str, list[str]],
    extra_training: dict | None = None,
) -> Path:
    """Write one group as merged COCO plus a YOLO split.

    ``entries``: (source image path, output file name, boxes [x, y, w, h]) per image.
    """
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}")
    check_group_inputs(cfg, [name for _, name, _ in entries])
    root = pilot_dir(cfg) / group
    coco_dir = root / "coco"
    # Rebuild from scratch: these trees hold only links and label files written here, and a
    # file left from an earlier build would still be trained on by YOLO's directory scan.
    for tree in (coco_dir / "images", root / "yolo"):
        shutil.rmtree(tree, ignore_errors=True)
    (coco_dir / "images").mkdir(parents=True, exist_ok=True)
    images = []
    w, h = get(cfg, "frame.width_px"), get(cfg, "frame.height_px")
    split_of = {}
    for split_name in ("train", "val"):
        for e in experiments[split_name]:
            split_of[e] = split_name
    yolo = {s: root / "yolo" / s for s in ("train", "valid")}
    for d in yolo.values():
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "labels").mkdir(parents=True, exist_ok=True)
    for image_id, (source, name, boxes) in enumerate(entries, start=1):
        link = coco_dir / "images" / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path(source).resolve())
        images.append({"id": image_id, "file_name": name, "width": w, "height": h})
        hit = matching_experiment(name, list(split_of))
        if hit is None:
            raise ConfigError(f"'{name}' matches no train/val experiment of group {group}")
        split_dir = yolo["train" if split_of[hit] == "train" else "valid"]
        img = split_dir / "images" / name
        if img.is_symlink() or img.exists():
            img.unlink()
        img.symlink_to(Path(source).resolve())
        centred = [(b[0] + b[2] / 2, b[1] + b[3] / 2, b[2], b[3]) for b in boxes]
        (split_dir / "labels" / f"{Path(name).stem}.txt").write_text(yolo_label_text(centred, w, h))
    coco = coco_document(f"pilot group {group}", images, [boxes for _, _, boxes in entries])
    (coco_dir / "annotations.json").write_text(json.dumps(coco))
    (root / "yolo" / "data.yaml").write_text(
        f"path: {(root / 'yolo').resolve()}\n"
        "train: train/images\nval: valid/images\n\nnames:\n  0: particle\n"
    )
    overrides = {
        "dataset": {
            "path": str(coco_dir.resolve()),
            "train_experiments": experiments["train"],
            "val_experiments": experiments["val"],
            "test_experiments": [],
        }
    }
    if extra_training:
        overrides["training"] = extra_training
    (root / "rf_detr_overrides.yaml").write_text(yaml.safe_dump(overrides, sort_keys=False))
    write_rf_detr_configs(cfg, group, root, overrides)
    return root


def rf_detr_base_config(cfg: dict) -> dict:
    with open(resolve_path(cfg, "paths.rf_detr_config"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def step_matched_training(cfg: dict, real_train_images: int, group_train_images: int) -> dict:
    """Epochs and early-stopping patience that give a group with ``group_train_images``
    training images as many optimizer steps as the real-only groups.

    RF-DETR's learning rate is constant over the pilot's epochs (step drop at epoch 100, no
    warmup), so scaling epochs alone matches the steps.
    """
    training = rf_detr_base_config(cfg)["training"]
    scale = real_train_images / group_train_images
    return {
        "epochs": max(1, round(training["epochs"] * scale)),
        "early_stopping_patience": max(1, round(training["early_stopping_patience"] * scale)),
    }


def write_rf_detr_configs(cfg: dict, group: str, root: Path, overrides: dict) -> list[Path]:
    """One complete ``rf-detr/config.yaml`` copy per seed, with this group's overrides.

    Run from ``rf-detr/``: ``uv run python train.py --config <path>``.
    """
    base = rf_detr_base_config(cfg)
    paths = []
    for seed in get(cfg, "pilot.seeds"):
        merged = json.loads(json.dumps(base))
        merged["dataset"].update(overrides["dataset"])
        merged["training"].update(overrides.get("training", {}))
        merged["training"]["seed"] = int(seed)
        merged["training"]["checkpoint_dir"] = str((root / "checkpoints" / f"seed{seed}").resolve())
        merged.setdefault("mlflow", {})["experiment_name"] = f"rf-detr-pilot-{group}"
        path = root / f"rf_detr_config_seed{seed}.yaml"
        path.write_text(yaml.safe_dump(merged, sort_keys=False))
        paths.append(path)
    return paths


def synthetic_entries(cfg: dict, out: Path, run: str) -> list:
    """Group S's synthetic frames: the first ``pilot.synthetic_frames`` frames of ``run``.

    The run must have been generated from the current inputs (its ``run.json`` fingerprint):
    otherwise its labels could follow another visibility threshold or bead appearance than
    the one the pilot reports.
    """
    from synthetic_data.export import run_fingerprint

    record = out / "run.json"
    if not record.exists() or json.loads(record.read_text())["fingerprint"] != run_fingerprint(cfg):
        raise ConfigError(
            f"synthetic run '{run}' at {out} was not generated from the current config, "
            "library, calibration and LAMMPS scenes; regenerate it under a new run name"
        )
    with open(out / "annotations.json", encoding="utf-8") as fh:
        syn = json.load(fh)
    n = get(cfg, "pilot.synthetic_frames")
    images = sorted(syn["images"], key=lambda im: im["id"])
    if len(images) < n:
        raise ConfigError(
            f"synthetic run '{run}' holds {len(images)} frames; pilot.synthetic_frames is {n}"
        )
    boxes: dict[int, list] = {}
    for a in syn["annotations"]:
        boxes.setdefault(a["image_id"], []).append(a["bbox"])
    return [
        (out / "images" / im["file_name"], im["file_name"], boxes.get(im["id"], []))
        for im in images[:n]
    ]


def build_groups(
    cfg: dict, threshold: float, synthetic_run: str | None, workers: int = 1, log=print
) -> dict:
    """Write all four groups; returns counts per group.

    Every refusal happens before any group is written, so a refused build never leaves
    one group rebuilt beside another built from older labels.
    """
    from synthetic_data.export import experiment_name, run_dir

    if synthetic_run:
        synthetic = synthetic_entries(cfg, run_dir(cfg, synthetic_run), synthetic_run)
    elif (pilot_dir(cfg) / "S").exists():
        raise ConfigError(
            f"group S exists at {pilot_dir(cfg) / 'S'} from an earlier build; rebuilding R, A "
            "and L without it would leave S on older labels. Rebuild with group S, or move "
            "that folder away first"
        )
    with open(resolve_path(cfg, "paths.coco_annotations"), encoding="utf-8") as fh:
        coco = json.load(fh)
    images_dir = resolve_path(cfg, "paths.coco_annotations").parent / "images"
    experiments = group_experiments(cfg)
    wanted = experiments["train"] + experiments["val"]
    images = [im for im in coco["images"] if matching_experiment(im["file_name"], wanted)]
    check_group_inputs(cfg, [im["file_name"] for im in images])
    by_image: dict[int, list] = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a["bbox"])
    box = get(cfg, "labels.box_px")
    real_r = [
        (images_dir / im["file_name"], im["file_name"], by_image.get(im["id"], [])) for im in images
    ]
    added = added_labels(cfg, coco, images, threshold, workers, log)
    real_l = [
        (src, name, boxes + [coco_box(x, y, box) for x, y, _ in added.get(name, [])])
        for src, name, boxes in real_r
    ]
    counts = {}
    augmented = {"aug_config": get(cfg, "pilot.augmentation")}
    write_group(cfg, "R", real_r, experiments)
    write_group(cfg, "A", real_r, experiments, augmented)
    write_group(cfg, "L", real_l, experiments, augmented)
    counts.update(
        R=sum(len(b) for _, _, b in real_r),
        L=sum(len(b) for _, _, b in real_l),
        added=sum(len(v) for v in added.values()),
        images=len(real_r),
    )
    counts["A"] = counts["R"]
    if synthetic_run:
        exp_s = {
            "train": experiments["train"] + [experiment_name(synthetic_run)],
            "val": experiments["val"],
        }
        real_train = sum(1 for _, name, _ in real_l if matching_experiment(name, exp_s["train"]))
        s_training = step_matched_training(cfg, real_train, real_train + len(synthetic))
        write_group(cfg, "S", real_l + synthetic, exp_s, {**augmented, **s_training})
        counts.update(
            S=counts["L"] + sum(len(b) for _, _, b in synthetic),
            synthetic_images=len(synthetic),
            S_training=s_training,
        )
    write_overlays(cfg, real_l, added, pilot_dir(cfg) / "L" / "overlays")
    return counts


def write_overlays(
    cfg: dict, entries: list, added: dict, out: Path, n: int = 6, size: int = 600
) -> None:
    """A few crops of group L frames: LodeSTAR boxes green, added boxes red."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(get(cfg, "seed"))
    candidates = [e for e in entries if added.get(e[1])]
    for src, name, boxes in [candidates[i] for i in rng.permutation(len(candidates))[:n]]:
        image = cv2.cvtColor(cv2.imread(str(src), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
        x, y, _ = added[name][0]
        x0 = int(np.clip(x - size / 2, 0, image.shape[1] - size))
        y0 = int(np.clip(y - size / 2, 0, image.shape[0] - size))
        n_original = len(boxes) - len(added[name])
        for k, (bx, by, bw, bh) in enumerate(boxes):
            colour = (0, 200, 0) if k < n_original else (0, 0, 255)
            cv2.rectangle(image, (int(bx), int(by)), (int(bx + bw), int(by + bh)), colour, 1)
        crop = image[y0 : y0 + size, x0 : x0 + size]
        cv2.imwrite(str(out / f"{Path(name).stem}.png"), cv2.resize(crop, None, fx=1.5, fy=1.5))


# --- Scoring --------------------------------------------------------------------------


def verified_truth(cfg: dict, log=print) -> pd.DataFrame:
    """The 100% Redo centres with each bead's appearance class, cached with a key of the
    appearance rule and its inputs (a changed rule or verified file recomputes it)."""
    cache = pilot_dir(cfg) / "verified_truth.csv"
    key_file = cache.with_suffix(".key.json")
    rule = AppearanceRule.from_config(cfg)
    path = find_video(cfg, verified.full_frame_experiment(cfg), allow_evaluation=True)
    key = fingerprint(
        {
            "rule": asdict(rule),
            "video": file_identity(path),
            "centres": file_identity(verified.full_frames_path(cfg)),
        }
    )
    if cache.exists() and key_file.exists() and json.loads(key_file.read_text()) == key:
        return pd.read_csv(cache)
    truth = verified.full_frame_centres(cfg)
    classes = np.empty(len(truth), dtype=object)
    for frame_index, rows in truth.groupby("frame"):
        frame = read_page(path, int(frame_index))
        classes[rows.index] = measure_beads(frame, rows[["x", "y"]].to_numpy(), rule).classes
        if frame_index % 50 == 0:
            log(f"  classified verified frame {frame_index}")
    truth = truth.assign(cls=classes)
    atomic_write_text(cache, truth.to_csv(index=False))
    atomic_write_text(key_file, json.dumps(key))
    return truth


def score(predictions: pd.DataFrame, truth: pd.DataFrame, max_distance: float) -> dict:
    """Recall per class, precision and F1 over every frame of ``truth``.

    A truth frame with no predictions counts all its beads as missed (a model that skips
    frames must not look better), and predictions on frames without truth are ignored.
    """
    frames = sorted(set(truth["frame"]))
    without = len(set(frames) - set(predictions["frame"]))
    tp_class = {c: 0 for c in CLASSES}
    n_class = {c: 0 for c in CLASSES}
    tp = fp = fn = 0
    for f in frames:
        p = predictions[predictions["frame"] == f][["x", "y"]].to_numpy(dtype=float)
        t_rows = truth[truth["frame"] == f]
        t = t_rows[["x", "y"]].to_numpy(dtype=float)
        _, ti = match(p, t, max_distance)
        hit = np.zeros(len(t), bool)
        hit[ti] = True
        for c in CLASSES:
            sel = (t_rows["cls"] == c).to_numpy()
            n_class[c] += int(sel.sum())
            tp_class[c] += int((hit & sel).sum())
        tp += int(hit.sum())
        fn += int((~hit).sum())
        fp += len(p) - int(hit.sum())
    recall = {c: (tp_class[c] / n_class[c] if n_class[c] else float("nan")) for c in CLASSES}
    rare_n = n_class[FAINT] + n_class[DARK]
    return {
        "frames": len(frames),
        "frames_without_predictions": without,
        "n_truth": n_class,
        "recall": recall,
        "rare_recall": (tp_class[FAINT] + tp_class[DARK]) / rare_n if rare_n else float("nan"),
        "recall_overall": tp / max(tp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
    }


def score_against_verified(
    cfg: dict, predictions: pd.DataFrame, evaluation_set: str, log=print
) -> dict:
    """Score predictions on the verified 100% Redo frames; refuses any other set."""
    if evaluation_set != EVALUATION_SET:
        raise ValueError(
            f"pilot verdicts run only on the human-verified set '{EVALUATION_SET}', "
            f"not '{evaluation_set}' (R16)"
        )
    return score(predictions, verified_truth(cfg, log), match_radius_px(cfg))


# Above this share of verified beads in overfull tiles, scores measure the detector's limit.
MAX_CAPPED_SHARE = 0.01


def tile_load(
    truth: pd.DataFrame,
    frame_size: tuple[int, int],
    tile_size: int,
    overlap: int,
    max_detections: int,
) -> dict:
    """How far the verified beads overfill a detector that returns at most
    ``max_detections`` per tile, on the tiles ``track.py`` cuts (``detect_with_tiling``).

    ``capped_share`` is the share of beads in at least one tile holding more verified beads
    than that. Such a tile's surplus beads are missed whatever the training data, so the
    groups' scores converge on the limit. ``frame_size``: (width, height).
    """
    if not 0 <= overlap < tile_size:
        raise ConfigError(f"tile overlap {overlap} must be from 0 to below tile size {tile_size}")
    if max_detections < 1:
        raise ConfigError(f"max detections per tile must be at least 1, got {max_detections}")
    starts_x, starts_y = (tile_starts(n, tile_size, tile_size - overlap) for n in frame_size)
    tiles = over = fullest = capped = 0
    for _, rows in truth.groupby("frame"):
        x, y = rows["x"].to_numpy(), rows["y"].to_numpy()
        in_overfull = np.zeros(len(rows), dtype=bool)
        for y0 in starts_y:
            for x0 in starts_x:
                inside = (x >= x0) & (x < x0 + tile_size) & (y >= y0) & (y < y0 + tile_size)
                n = int(inside.sum())
                tiles += 1
                fullest = max(fullest, n)
                if n > max_detections:
                    over += 1
                    in_overfull |= inside
        capped += int(in_overfull.sum())
    return {
        "tile_size": tile_size,
        "overlap": overlap,
        "max_detections": max_detections,
        "fullest_tile_beads": fullest,
        "overfull_tile_share": over / max(tiles, 1),
        "capped_share": capped / max(len(truth), 1),
    }


def verified_tile_load(
    cfg: dict, tile_size: int, overlap: int, max_detections: int, log=print
) -> dict:
    """``tile_load`` of the verified frames the pilot is scored on."""
    size = (get(cfg, "frame.width_px"), get(cfg, "frame.height_px"))
    return tile_load(verified_truth(cfg, log), size, tile_size, overlap, max_detections)


def _summary(runs: list[dict], key: str) -> tuple[float, float]:
    values = np.array([r[key] for r in runs], dtype=float)
    return float(np.nanmean(values)), (
        float(np.nanstd(values, ddof=1)) if len(values) > 1 else float("nan")
    )


Stats = dict[str, tuple[float, float]]


def _beats(stats: Stats, a: str, b: str) -> bool:
    """Group ``a``'s mean exceeds ``b``'s by more than the larger seed spread."""
    (ma, sa), (mb, sb) = stats[a], stats[b]
    spreads = [v for v in (sa, sb) if np.isfinite(v)]
    return bool(spreads and ma - mb > max(spreads))


def _outcome(stats: Stats) -> str:
    def beats(a: str, b: str) -> bool:
        return _beats(stats, a, b)

    def ties(a: str, b: str) -> bool:
        return not beats(a, b) and not beats(b, a)

    if not all(np.isfinite(stats[g][1]) for g in ("S", "L", "A")):
        # Every outcome compares all three groups, and a group without a seed spread would
        # make any tie with it vacuous.
        return (
            "undetermined: gaps count only beyond seed spread; train at least two seeds of "
            "A, L and S"
        )
    if beats("S", "L") and beats("S", "A"):
        return "S > L, A: synthetic frames add more than label fixes or augmentation"
    if beats("S", "L") and beats("A", "S"):
        return "S > L but A > S: synthetic frames help over label fixes; augmentation more"
    if beats("S", "L") and ties("S", "A"):
        return "S > L, S = A: synthetic frames help over label fixes, as much as augmentation"
    if ties("S", "L") and beats("A", "L") and beats("A", "S"):
        return "A > S = L: augmentation helps; synthetic frames add nothing over label fixes"
    if ties("S", "L") and beats("L", "A") and beats("S", "A"):
        return "S = L > A: the gain comes from fixing labels; prioritize label correction"
    if beats("L", "S"):
        return "S < L: synthetic frames hurt; check the realism report for the gap"
    if ties("S", "L") and ties("L", "A") and ties("S", "A"):
        return "S = L = A: nothing helped beyond seed spread"
    return "mixed: see per-group numbers"


def prediction_files(directory: Path) -> list[tuple[str, int, Path]]:
    """``(group, seed, path)`` for each ``<group>_seed<k>.csv`` in ``directory``, by group
    and seed.

    Any other CSV (any case of ``.csv``) is refused, not skipped or guessed at, and so is a
    second file for one group and seed: a kept backup such as ``S_seed1_old.csv`` or a copy
    such as ``S_seed01.csv`` would otherwise count as another seed and shrink the seed
    spread the verdict judges gaps by.
    """
    directory = Path(directory)
    csvs = (
        sorted(p for p in directory.iterdir() if p.suffix.lower() == ".csv")
        if directory.is_dir()
        else []
    )
    if not csvs:
        raise ConfigError(f"no <group>_seed<k>.csv prediction files in {directory}")
    other = [p.name for p in csvs if not PREDICTION_FILE.match(p.name)]
    if other:
        raise ConfigError(
            f"{directory} holds CSVs that aren't <group>_seed<k>.csv for a group in "
            f"{', '.join(GROUPS)}: {', '.join(other)}; move or rename them"
        )
    found: dict[tuple[str, int], Path] = {}
    for p in csvs:
        m = PREDICTION_FILE.match(p.name)
        key = (m.group(1).upper(), int(m.group(2)))
        if key in found:
            raise ConfigError(
                f"{found[key].name} and {p.name} are both group {key[0]} seed {key[1]}; " "keep one"
            )
        found[key] = p
    return [(g, k, p) for (g, k), p in sorted(found.items(), key=lambda kv: (kv[0][0], kv[0][1]))]


def _gate(rare: Stats, f1: Stats) -> dict:
    """The go/no-go rule (R22 plus the success criteria): S beats A on faint + dark recall
    beyond seed spread, and S's F1 is not below A's beyond seed spread."""
    if not all(np.isfinite(s[g][1]) for s in (rare, f1) for g in ("S", "A")):
        return {
            "go": None,
            "outcome": "undetermined: gaps count only beyond seed spread; train at least two "
            "seeds of A and S",
        }
    rare_ok = _beats(rare, "S", "A")
    f1_ok = not _beats(f1, "A", "S")
    if rare_ok and f1_ok:
        outcome = "go: S beats A on faint + dark recall without losing F1; continue (#65, #69)"
    elif rare_ok:
        outcome = "no-go: S beats A on faint + dark recall but loses F1"
    else:
        outcome = "no-go: S doesn't beat A on faint + dark recall"
    return {
        "go": rare_ok and f1_ok,
        "rare_recall_beats_A": rare_ok,
        "f1_not_below_A": f1_ok,
        "outcome": outcome,
    }


def verdict(results: dict[str, list[dict]], tiles: dict) -> dict:
    """Compare groups; a gap counts only beyond seed spread.

    The go/no-go gate (``gate``, and ``outcome``) is R22: S must beat A on faint + dark
    ("rare") recall, where synthetic frames should help most, and must not lose F1 to A.
    Real faint and dark beads are under 2% of beads, so their sample size is reported with
    it. ``f1`` and ``rare_recall`` each describe the full S, L, A ordering, which tells
    whether a gain comes from the synthetic frames or from L's label fixes.

    ``tiles`` (``tile_load``) says how the predictions were tiled. When more than
    ``MAX_CAPPED_SHARE`` of the verified beads sat in tiles too full for the detector, every
    outcome is "undetermined": the group scores are still reported, but they compare the
    detector's limit rather than its training data.
    """
    missing = [g for g in ("A", "L", "S") if g not in results]
    if missing:
        raise ValueError(f"verdict needs groups A, L and S; missing {missing}")
    out = {}
    stats_by_key = {}
    for key in ("f1", "rare_recall"):
        stats = stats_by_key[key] = {g: _summary(runs, key) for g, runs in results.items()}
        out[key] = {
            "by_group": {
                g: {"mean": m, "spread": s, "seeds": len(results[g])} for g, (m, s) in stats.items()
            },
            "outcome": _outcome(stats),
        }
    first = next(iter(results["S"]), {})
    n_truth = first.get("n_truth", {})
    out["rare_beads_scored"] = int(n_truth.get(FAINT, 0) + n_truth.get(DARK, 0))
    out["gate"] = _gate(stats_by_key["rare_recall"], stats_by_key["f1"])
    if tiles["capped_share"] > MAX_CAPPED_SHARE:
        reason = (
            f"undetermined: {tiles['capped_share']:.0%} of the verified beads sit in "
            f"{tiles['tile_size']} px tiles holding more than the {tiles['max_detections']} "
            f"beads the detector can return (up to {tiles['fullest_tile_beads']}); rerun the "
            "models on smaller tiles"
        )
        out["gate"] = {"go": None, "outcome": reason}
        for key in stats_by_key:
            out[key]["outcome"] = reason
    out["outcome"] = out["gate"]["outcome"]
    return out
