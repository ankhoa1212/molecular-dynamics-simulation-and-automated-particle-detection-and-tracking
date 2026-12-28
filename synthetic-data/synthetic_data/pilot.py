"""Pilot kit: build, score and judge the synthetic-data pilot (U11).

Three training groups share the same real videos (the training split minus both
verified videos) and the same LodeSTAR labels, so every comparison changes one thing:

- ``R``: the real frames (the baseline; the existing models trained on the verified
  videos, so they can't be scored on them);
- ``A``: R plus photometric augmentation (an RF-DETR ``aug_config`` override);
- ``S``: A plus synthetic frames. S trains for proportionally fewer epochs, so every
  group gets the same number of optimizer steps: R and A were still improving at the epoch
  cap, so extra steps alone would otherwise count as a gain from the synthetic frames.

Scoring matches predictions on the 100% Redo frames to the verified centres within
half a diameter and reports recall per appearance class (the same rule as everywhere
else), precision and F1, as mean and spread over seeds. Nothing is fitted to the 100% Redo
frames (R18).
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from detectors_common.tiling import tile_starts

from synthetic_data.appearance import BRIGHT, DARK, FAINT, AppearanceRule, measure_beads
from synthetic_data.config import ConfigError, get, resolve_path
from synthetic_data.files import atomic_write_text, file_identity, fingerprint
from synthetic_data.labels import coco_document, yolo_label_text
from synthetic_data.realdata import (
    ExcludedVideoError,
    experiment_splits,
    find_video,
    matching_experiment,
    read_page,
    excluded_experiments,
    training_experiments,
)
from synthetic_data import verified

GROUPS = ("R", "A", "S")
PREDICTION_FILE = re.compile(rf"^({'|'.join(map(re.escape, GROUPS))})_seed(\d+)\.csv$", re.I)
CLASSES = (BRIGHT, FAINT, DARK)
EVALUATION_SET = "verified-100-redo"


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


def build_groups(cfg: dict, synthetic_run: str | None) -> dict:
    """Write the groups (S only with a ``synthetic_run``); returns counts per group.

    Every refusal happens before any group is written, so a refused build never leaves
    one group rebuilt beside another built from older labels.
    """
    from synthetic_data.export import experiment_name, run_dir

    if synthetic_run:
        synthetic = synthetic_entries(cfg, run_dir(cfg, synthetic_run), synthetic_run)
    elif (pilot_dir(cfg) / "S").exists():
        raise ConfigError(
            f"group S exists at {pilot_dir(cfg) / 'S'} from an earlier build; rebuilding R "
            "and A without it would leave S on older labels. Rebuild with group S, or move "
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
    real = [
        (images_dir / im["file_name"], im["file_name"], by_image.get(im["id"], [])) for im in images
    ]
    boxes = sum(len(b) for _, _, b in real)
    counts = {"R": boxes, "A": boxes, "images": len(real)}
    augmented = {"aug_config": get(cfg, "pilot.augmentation")}
    write_group(cfg, "R", real, experiments)
    write_group(cfg, "A", real, experiments, augmented)
    if synthetic_run:
        exp_s = {
            "train": experiments["train"] + [experiment_name(synthetic_run)],
            "val": experiments["val"],
        }
        real_train = sum(1 for _, name, _ in real if matching_experiment(name, exp_s["train"]))
        s_training = step_matched_training(cfg, real_train, real_train + len(synthetic))
        write_group(cfg, "S", real + synthetic, exp_s, {**augmented, **s_training})
        counts.update(
            S=boxes + sum(len(b) for _, _, b in synthetic),
            synthetic_images=len(synthetic),
            S_training=s_training,
        )
    return counts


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
UNDETERMINED = (
    "undetermined: gaps count only beyond seed spread; train at least two seeds of A and S"
)


def _beats(stats: Stats, a: str, b: str) -> bool:
    """Group ``a``'s mean exceeds ``b``'s by more than the larger seed spread."""
    (ma, sa), (mb, sb) = stats[a], stats[b]
    spreads = [v for v in (sa, sb) if np.isfinite(v)]
    return bool(spreads and ma - mb > max(spreads))


def _outcome(stats: Stats) -> str:
    """How S, the group with synthetic frames, compares with A, the same without them."""
    if not all(np.isfinite(stats[g][1]) for g in ("S", "A")):
        return UNDETERMINED
    if _beats(stats, "S", "A"):
        return "S > A: synthetic frames help"
    if _beats(stats, "A", "S"):
        return "S < A: synthetic frames hurt; check the realism report for the gap"
    return "S = A: no gap beyond seed spread"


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
        return {"go": None, "outcome": UNDETERMINED}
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
    it. ``f1`` and ``rare_recall`` each also say how S compares with A on that score.

    ``tiles`` (``tile_load``) says how the predictions were tiled. When more than
    ``MAX_CAPPED_SHARE`` of the verified beads sat in tiles too full for the detector, every
    outcome is "undetermined": the group scores are still reported, but they compare the
    detector's limit rather than its training data.
    """
    missing = [g for g in ("A", "S") if g not in results]
    if missing:
        raise ValueError(f"verdict needs groups A and S; missing {missing}")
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
