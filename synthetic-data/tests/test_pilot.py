import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from synthetic_data.config import ConfigError, load_config
from synthetic_data.export import run_fingerprint
from synthetic_data.pilot import (
    EVALUATION_SET,
    check_group_inputs,
    group_experiments,
    match,
    missed_beads,
    score,
    score_against_verified,
    threshold_from_visibilities,
    tile_load,
    write_group,
)
from synthetic_data.realdata import ExcludedVideoError, experiment_splits
from synthetic_data import pilot as pilot_module, verified


def verdict(results, capped_share=0.0):
    """The pilot's verdict, on tiles the detector can hold unless ``capped_share`` says not."""
    tiles = {
        "tile_size": 1024,
        "max_detections": 300,
        "fullest_tile_beads": 500 if capped_share else 200,
        "capped_share": capped_share,
    }
    return pilot_module.verdict(results, tiles)


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config()
    cfg["pilot"]["output_dir"] = str(tmp_path / "pilot")
    return cfg


def test_crop_boxes_map_to_full_frame_centres(cfg, tmp_path):
    csv = tmp_path / "gt.csv"
    pd.DataFrame(
        {
            "frame": [3],
            "center_x": [10.0],
            "center_y": [20.0],
            "box_x": [0],
            "box_y": [0],
            "box_w": [40],
            "box_h": [40],
        }
    ).to_csv(csv, index=False)
    crop = verified.Crop(csv, "x", (1216, 339), (590, 398), 10)
    centres = verified.crop_centres(crop)
    assert centres.iloc[0].tolist() == [30, 1226.0, 359.0]  # slice 3 is video frame 30


def test_shipped_crop_config_points_at_the_80_percent_video(cfg):
    crops = verified.crops(cfg)
    assert [c.origin_px for c in crops] == [(0, 1384), (1216, 339)]
    assert all(c.experiment == "2um PS + Au Cit + NaCl 80%" for c in crops)


def test_matching_is_one_to_one_within_radius():
    pred = np.array([[0.0, 0.0], [5.0, 0.0], [100.0, 0.0]])
    truth = np.array([[1.0, 0.0], [30.0, 0.0]])
    p, t = match(pred, truth, 22.0)
    assert sorted(zip(p.tolist(), t.tolist())) == [(0, 0)]


def test_per_class_recall_matches_hand_count():
    truth = pd.DataFrame(
        {
            "frame": [0, 0, 0, 0, 1],
            "x": [0.0, 100.0, 200.0, 300.0, 0.0],
            "y": [0.0, 0.0, 0.0, 0.0, 0.0],
            "cls": ["bright", "bright", "faint", "dark", "faint"],
        }
    )
    pred = pd.DataFrame(
        {"frame": [0, 0, 0, 1], "x": [2.0, 201.0, 500.0, 3.0], "y": [0.0, 1.0, 0.0, 0.0]}
    )
    s = score(pred, truth, 22.0)
    assert s["recall"] == {"bright": 0.5, "faint": 1.0, "dark": 0.0}
    assert s["rare_recall"] == pytest.approx(2 / 3)
    assert s["precision"] == pytest.approx(3 / 4)
    assert s["f1"] == pytest.approx(2 * 3 / (2 * 3 + 1 + 2))


def test_frames_without_predictions_count_their_beads_as_missed():
    truth = pd.DataFrame(
        {"frame": [0, 1, 1], "x": [0.0, 0.0, 100.0], "y": [0.0] * 3, "cls": ["bright"] * 3}
    )
    # Frame 1 has no predictions; frame 9 has no truth (ignored, not a false positive).
    pred = pd.DataFrame({"frame": [0, 9], "x": [1.0, 50.0], "y": [0.0, 0.0]})
    s = score(pred, truth, 22.0)
    assert s["frames"] == 2 and s["frames_without_predictions"] == 1
    assert s["recall_overall"] == pytest.approx(1 / 3) and s["precision"] == 1.0


def test_threshold_recovers_a_known_cut():
    rng = np.random.default_rng(0)
    pos = rng.uniform(5.0, 50.0, 500)
    neg = rng.uniform(1.6, 4.9, 300)
    fit = threshold_from_visibilities(pos, neg, floor=1.5)
    assert fit["identified"] and neg.max() < fit["visibility_threshold"] <= pos.min() + 1e-3


def test_calibrate_threshold_separates_labeled_beads_from_a_skipped_dimmer_one(
    cfg, tmp_path, monkeypatch
):
    from synthetic_data import pilot

    from beads import bright, frame

    centres = [(100.0, 100.0), (300.0, 120.0), (200.0, 260.0)]
    image = frame(
        (360, 420),
        [bright(centres[0]), bright(centres[1]), dict(bright(centres[2]), core=0.15, ring=-0.05)],
        seed=3,
    )
    crop = verified.Crop(tmp_path / "c" / "gt.csv", "toy-80", (0, 0), (420, 360), 1)
    monkeypatch.setattr(verified, "crops", lambda cfg: [crop])
    monkeypatch.setattr(  # the reviewers labeled the two bright beads only
        verified,
        "crop_centres",
        lambda c: pd.DataFrame({"frame": [0, 0], "x": [100.0, 300.0], "y": [100.0, 120.0]}),
    )
    scoring = verified.full_frame_experiment(cfg)
    videos = {"toy-80": "toy-80 video.tif", "Au Cit 100%": f"{scoring} Redo_1.tif"}
    monkeypatch.setattr(  # resolves names the way realdata.find_video does
        pilot, "find_video", lambda cfg, e, allow_evaluation=False: Path(videos.get(e, f"{e}.tif"))
    )
    monkeypatch.setattr(pilot, "read_page", lambda path, page: image)
    monkeypatch.setattr(pilot, "additions_precision", lambda cfg, log: {})
    out = pilot.calibrate_threshold(cfg, log=lambda m: None)
    assert out["reviewer_labeled"]["n"] == 2 and out["unlabeled_detections"]["n"] == 1
    assert out["identified"]
    rule = pilot.AppearanceRule.from_config(cfg)
    vis = pilot.measure_beads(image, np.array(centres), rule).visibility
    assert vis[2] < out["visibility_threshold"] <= min(vis[0], vis[1]) + 1e-3  # 3 decimals
    # The scoring video must never set the threshold (R18), even under a short name that
    # only resolves to it.
    for name in (scoring, "Au Cit 100%"):
        monkeypatch.setattr(
            verified,
            "crops",
            lambda cfg, n=name: [verified.Crop(crop.csv, n, (0, 0), (420, 360), 1)],
        )
        with pytest.raises(ExcludedVideoError, match="scoring video"):
            pilot.calibrate_threshold(cfg, log=lambda m: None)
        with pytest.raises(ExcludedVideoError, match="scoring video"):  # additions_precision
            pilot.crop_video(cfg, verified.crops(cfg)[0])


def test_threshold_is_unidentified_when_nothing_was_skipped():
    rng = np.random.default_rng(0)
    pos = rng.uniform(22.0, 80.0, 500)
    neg = rng.uniform(20.0, 80.0, 30)  # false detections, as visible as real beads
    fit = threshold_from_visibilities(pos, neg, floor=1.5)
    assert fit["identified"] is False and fit["visibility_threshold"] is None
    assert fit["equally_good_range"][0] <= 1.5


def test_groups_exclude_verified_and_test_videos(cfg):
    experiments = group_experiments(cfg)
    banned = experiment_splits(cfg)["test"] + cfg["verified"]["evaluation_experiments"]
    for e in experiments["train"] + experiments["val"]:
        assert not any(b in e or e in b for b in banned)
    assert len(experiments["train"]) == 9
    with pytest.raises(ExcludedVideoError, match="can't enter a pilot training group"):
        check_group_inputs(
            cfg, ["NaCl + 2um PS + Au Cit 100% Light Intensity Trial 1 Redo_1_frame_00000.png"]
        )


def test_write_group_keeps_every_image_once_with_unique_ids(cfg, tmp_path):
    src = tmp_path / "a.png"
    src.write_bytes(b"png")
    exp = group_experiments(cfg)
    real = f"{exp['train'][0]} video_frame_00000.png"
    val = f"{exp['val'][0]} video_frame_00005.png"
    syn = "synthetic-pilot_frame_00000.png"
    entries = [
        (src, real, [[0, 0, 40, 40]]),
        (src, val, []),
        (src, syn, [[10, 10, 40, 40], [100, 100, 40, 40]]),
    ]
    root = write_group(
        cfg, "S", entries, {"train": exp["train"] + ["synthetic-pilot"], "val": exp["val"]}
    )
    coco = json.loads((root / "coco" / "annotations.json").read_text())
    assert [im["file_name"] for im in coco["images"]] == [real, val, syn]
    assert len({im["id"] for im in coco["images"]}) == 3
    assert len({a["id"] for a in coco["annotations"]}) == 3
    assert coco["categories"] == [{"id": 1, "name": "particle", "supercategory": "none"}]
    assert (root / "yolo" / "train" / "labels" / f"{Path(syn).stem}.txt").read_text().count(
        "\n"
    ) == 2
    assert (root / "yolo" / "valid" / "images" / val).is_symlink()
    overrides = yaml.safe_load((root / "rf_detr_overrides.yaml").read_text())
    assert "synthetic-pilot" in overrides["dataset"]["train_experiments"]
    for seed in cfg["pilot"]["seeds"]:
        full = yaml.safe_load((root / f"rf_detr_config_seed{seed}.yaml").read_text())
        assert full["training"]["seed"] == seed
        assert full["dataset"]["train_experiments"] == overrides["dataset"]["train_experiments"]
        assert full["training"]["checkpoint_dir"].endswith(f"S/checkpoints/seed{seed}")
        assert full["model"]["variant"]  # the rest of rf-detr/config.yaml is kept
    # A rebuild without the synthetic frame leaves none of its files behind for YOLO.
    root = write_group(cfg, "S", entries[:2], {"train": exp["train"], "val": exp["val"]})
    assert not (root / "yolo" / "train" / "images" / syn).exists()
    assert not (root / "yolo" / "train" / "labels" / f"{Path(syn).stem}.txt").exists()
    assert not (root / "coco" / "images" / syn).exists()


def test_build_groups_keeps_excluded_videos_out_and_adds_one_thing_per_group(
    cfg, tmp_path, monkeypatch
):
    from synthetic_data import pilot

    splits = experiment_splits(cfg)
    exp = group_experiments(cfg)
    names = {
        "train": f"pre {exp['train'][0]} x_frame_00010.png",
        "val": f"pre {exp['val'][0]} x_frame_00020.png",
        "test": f"pre {splits['test'][0]} x_frame_00030.png",
        "verified": f"pre {cfg['verified']['evaluation_experiments'][0]} x_frame_00040.png",
    }
    coco = {
        "images": [{"id": i + 1, "file_name": n} for i, n in enumerate(names.values())],
        "annotations": [
            {"id": i + 1, "image_id": i + 1, "bbox": [10.0, 10.0, 40, 40]} for i in range(4)
        ],
    }
    real = tmp_path / "coco" / "annotations.json"
    real.parent.mkdir()
    real.write_text(json.dumps(coco))
    cfg["paths"]["coco_annotations"] = str(real)
    cfg["output_dir"] = str(tmp_path / "out")
    run = tmp_path / "out" / "synthetic" / "toy"
    run.mkdir(parents=True)
    syn = "synthetic-toy_frame_00000.png"
    (run / "annotations.json").write_text(
        json.dumps(
            {  # two frames; pilot.synthetic_frames takes the first
                "images": [
                    {"id": 2, "file_name": "synthetic-toy_frame_00001.png"},
                    {"id": 1, "file_name": syn},
                ],
                "annotations": [
                    {"id": k, "image_id": 1, "bbox": [k * 50.0, 0.0, 40, 40]} for k in (1, 2, 3)
                ]
                + [{"id": 4, "image_id": 2, "bbox": [0.0, 0.0, 40, 40]}],
            }
        )
    )
    cfg["pilot"]["synthetic_frames"] = 1
    (run / "run.json").write_text(json.dumps({"fingerprint": run_fingerprint(cfg)}))
    monkeypatch.setattr(
        pilot,
        "added_labels",
        lambda cfg, coco, images, t, workers, log: {names["train"]: [(300.0, 300.0, 9.0)]},
    )
    monkeypatch.setattr(pilot, "write_overlays", lambda *a, **k: None)

    counts = pilot.build_groups(cfg, 3.0, "toy", log=lambda m: None)

    assert counts == {
        "R": 2,
        "A": 2,
        "L": 3,
        "added": 1,
        "images": 2,
        "S": 6,
        "synthetic_images": 1,
        "S_training": counts["S_training"],
    }
    group = {}
    for g in ("R", "A", "L", "S"):
        group[g] = json.loads((pilot.pilot_dir(cfg) / g / "coco" / "annotations.json").read_text())
        files = [im["file_name"] for im in group[g]["images"]]
        assert names["test"] not in files and names["verified"] not in files
    assert [im["file_name"] for im in group["S"]["images"]] == [
        names["train"],
        names["val"],
        syn,
    ]
    for key in ("images", "annotations"):  # A differs only in its training config
        assert group["A"][key] == group["R"][key]
    for g in ("R", "A", "L", "S"):  # every group but R trains with augmentation
        over = yaml.safe_load((pilot.pilot_dir(cfg) / g / "rf_detr_overrides.yaml").read_text())
        want = None if g == "R" else cfg["pilot"]["augmentation"]
        assert over.get("training", {}).get("aug_config") == want, g

    # S trains on 2 images (1 real, 1 synthetic) to the others' 1, so it gets half the
    # epochs and patience: the same number of optimizer steps.
    base = pilot.rf_detr_base_config(cfg)["training"]
    matched = {
        "epochs": round(base["epochs"] / 2),
        "early_stopping_patience": round(base["early_stopping_patience"] / 2),
    }
    assert counts["S_training"] == matched
    for g, want in (("R", base), ("L", base), ("S", matched)):
        seed_cfg = yaml.safe_load(
            (pilot.pilot_dir(cfg) / g / "rf_detr_config_seed1.yaml").read_text()
        )
        for key in ("epochs", "early_stopping_patience"):
            assert seed_cfg["training"][key] == want[key], (g, key)

    # Group S never takes frames labeled under other inputs, or fewer frames than configured;
    # a refused build writes nothing, so L is never rebuilt beside a stale S.
    l_labels = pilot.pilot_dir(cfg) / "L" / "coco" / "annotations.json"
    built = l_labels.stat().st_mtime_ns
    cfg["labels"]["visibility_threshold"] += 1.0
    with pytest.raises(ConfigError, match="not generated from the current config"):
        pilot.build_groups(cfg, 3.0, "toy", log=lambda m: None)
    assert l_labels.stat().st_mtime_ns == built
    with pytest.raises(ConfigError, match="group S exists"):
        pilot.build_groups(cfg, 3.0, None, log=lambda m: None)
    assert l_labels.stat().st_mtime_ns == built
    cfg["labels"]["visibility_threshold"] -= 1.0
    cfg["pilot"]["synthetic_frames"] = 3
    with pytest.raises(ConfigError, match="holds 2 frames"):
        pilot.build_groups(cfg, 3.0, "toy", log=lambda m: None)


def test_missed_beads_adds_only_unlabeled_visible_beads(cfg, monkeypatch):
    from beads import bright, faint, frame

    image = frame(
        (300, 400), [bright((80.0, 80.0)), bright((250.0, 150.0)), faint((330.0, 240.0))], seed=2
    )
    monkeypatch.setattr("synthetic_data.pilot.png_to_page", lambda cfg, name: (Path("x"), 0))
    monkeypatch.setattr("synthetic_data.pilot.read_page", lambda path, page: image)
    lodestar = np.array([[81.0, 79.0]])  # first bead already labeled
    added = missed_beads(cfg, "v_frame_00000.png", lodestar, threshold=3.0)
    assert len(added) == 1
    x, y, vis = added[0]
    assert abs(x - 250) < 11 and abs(y - 150) < 11 and vis >= 3.0


class _InProcessPool:
    """ProcessPoolExecutor stand-in that runs the initializer and map in this process."""

    def __init__(self, workers, mp_context=None, initializer=None, initargs=()):
        if initializer:
            initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, items):
        return [fn(item) for item in items]


def test_added_labels_reuse_the_cache_only_for_identical_inputs(cfg, monkeypatch):
    from synthetic_data import pilot

    calls = []
    monkeypatch.setattr(pilot, "ProcessPoolExecutor", _InProcessPool)
    monkeypatch.setattr(
        pilot, "missed_beads", lambda cfg, name, lodestar, t: calls.append(name) or [(1, 2, 9)]
    )
    coco = {"annotations": [{"image_id": 1, "bbox": [0, 0, 40, 40]}]}
    images = [{"id": 1, "file_name": "a_frame_00001.png"}]
    first = pilot.added_labels(cfg, coco, images, 3.0, workers=2, log=lambda m: None)
    again = pilot.added_labels(cfg, coco, images, 3.0, workers=2, log=lambda m: None)
    assert len(calls) == 1  # identical inputs: served from the cache
    for result in (first, again):
        assert [list(b) for b in result["a_frame_00001.png"]] == [[1, 2, 9]]
    cfg["pilot"]["match_distance_diameters"] *= 2  # a different match radius: recomputed
    pilot.added_labels(cfg, coco, images, 3.0, workers=2, log=lambda m: None)
    assert len(calls) == 2


def test_verdict_needs_the_verified_set(cfg):
    with pytest.raises(ValueError, match="human-verified"):
        score_against_verified(cfg, pd.DataFrame(columns=["frame", "x", "y"]), "val-split")
    assert EVALUATION_SET == "verified-100-redo"


def _runs(values, rare=None):
    rare = values if rare is None else rare
    return [
        {"f1": v, "rare_recall": r, "n_truth": {"bright": 100, "faint": 3, "dark": 2}}
        for v, r in zip(values, rare)
    ]


def test_verdict_outcomes_on_f1():
    out = verdict(
        {
            "A": _runs([0.40, 0.41, 0.42]),
            "L": _runs([0.50, 0.51, 0.52]),
            "S": _runs([0.70, 0.71, 0.72]),
        }
    )
    assert out["f1"]["outcome"].startswith("S > L, A") and out["rare_beads_scored"] == 5
    assert verdict(
        {
            "A": _runs([0.40, 0.41, 0.42]),
            "L": _runs([0.60, 0.62, 0.64]),
            "S": _runs([0.61, 0.63, 0.65]),
        }
    )["f1"]["outcome"].startswith("S = L > A")
    assert verdict(
        {"A": _runs([0.5, 0.6, 0.7]), "L": _runs([0.5, 0.6, 0.7]), "S": _runs([0.55, 0.65, 0.75])}
    )["f1"]["outcome"].startswith("S = L = A")
    assert verdict(
        {
            "A": _runs([0.70, 0.71, 0.72]),
            "L": _runs([0.70, 0.71, 0.72]),
            "S": _runs([0.40, 0.41, 0.42]),
        }
    )["f1"]["outcome"].startswith("S < L")
    assert verdict(
        {
            "A": _runs([0.80, 0.81, 0.82]),
            "L": _runs([0.40, 0.41, 0.42]),
            "S": _runs([0.60, 0.61, 0.62]),
        }
    )["f1"]["outcome"].startswith("S > L but A > S")
    with pytest.raises(ValueError, match="missing"):
        verdict({"A": _runs([0.1])})


def test_s_equals_l_over_a_needs_s_to_beat_a():
    # S ties L and L beats A, but S's wide spread ties it with A too: not "S = L > A".
    out = verdict(
        {
            "A": _runs([0.40, 0.41, 0.42]),
            "L": _runs([0.60, 0.61, 0.62]),
            "S": _runs([0.30, 0.60, 0.90]),
        }
    )
    assert out["f1"]["outcome"].startswith("mixed")


def _beads(n, box, frame=0):
    """``n`` beads spread over ``box`` = (x0, y0, x1, y1)."""
    rng = np.random.default_rng(n)
    x0, y0, x1, y1 = box
    return pd.DataFrame({"frame": frame, "x": rng.uniform(x0, x1, n), "y": rng.uniform(y0, y1, n)})


def test_tile_load_counts_beads_in_tiles_past_the_detection_limit():
    # 400 beads fill the left tile past the limit of 300; the right one holds 100.
    truth = pd.concat([_beads(400, (0, 0, 90, 100)), _beads(100, (110, 0, 200, 100))])
    load = tile_load(truth, (200, 100), 100, 0, 300)
    assert load["fullest_tile_beads"] == 400
    assert load["overfull_tile_share"] == 0.5
    assert load["capped_share"] == pytest.approx(0.8)
    # Exactly at the limit is fine, and smaller tiles spread the same beads out.
    assert tile_load(truth, (200, 100), 100, 0, 400)["capped_share"] == 0.0
    assert tile_load(truth, (200, 100), 50, 0, 300)["capped_share"] == 0.0
    # A frame that fits in one tile is one tile, as detect_with_tiling treats it.
    assert tile_load(truth, (200, 100), 200, 0, 300)["fullest_tile_beads"] == 500


def test_tile_load_counts_each_frame_alone_and_refuses_impossible_tiles():
    truth = pd.concat([_beads(200, (0, 0, 100, 100), f) for f in (0, 1)])
    assert tile_load(truth, (100, 100), 100, 0, 300)["capped_share"] == 0.0
    with pytest.raises(ConfigError, match="overlap"):
        tile_load(truth, (100, 100), 100, 100, 300)


def test_verdict_is_withheld_when_tiles_overflow_the_detector():
    runs = {
        "A": _runs([0.60, 0.61, 0.62], rare=[0.10, 0.11, 0.12]),
        "L": _runs([0.60, 0.61, 0.62], rare=[0.10, 0.11, 0.12]),
        "S": _runs([0.60, 0.61, 0.62], rare=[0.50, 0.51, 0.52]),
    }
    assert verdict(runs)["gate"]["go"] is True
    assert verdict(runs, capped_share=0.01)["gate"]["go"] is True  # a stray dense spot
    out = verdict(runs, capped_share=0.87)
    assert out["gate"]["go"] is None
    for outcome in (out["outcome"], out["f1"]["outcome"], out["rare_recall"]["outcome"]):
        assert outcome.startswith("undetermined: 87%") and "300" in outcome
    assert out["f1"]["by_group"]["S"]["mean"] == pytest.approx(0.61)  # scores still reported


def test_gate_needs_rare_recall_over_a_without_losing_f1():
    def gate(f1_a, f1_s, rare_a, rare_s):
        l_runs = _runs([0.5, 0.51, 0.52], rare=[0.1, 0.11, 0.12])
        return verdict({"A": _runs(f1_a, rare=rare_a), "L": l_runs, "S": _runs(f1_s, rare=rare_s)})

    same = [0.60, 0.61, 0.62]
    low, high = [0.10, 0.11, 0.12], [0.50, 0.51, 0.52]
    # S wins on faint + dark recall and keeps F1: go, whatever F1 alone would say.
    out = gate(same, same, low, high)
    assert out["gate"]["go"] is True and out["outcome"].startswith("go")
    assert out["f1"]["outcome"].startswith("S > L, S = A")
    # S wins on F1 alone: no-go, since R22 gates on faint + dark recall.
    out = gate(low, high, same, same)
    assert out["gate"]["go"] is False and out["outcome"].startswith("no-go: S doesn't beat A")
    # S wins on faint + dark recall but loses F1 beyond spread: no-go.
    out = gate(high, low, low, high)
    assert out["gate"] == {
        "go": False,
        "rare_recall_beats_A": True,
        "f1_not_below_A": False,
        "outcome": out["outcome"],
    }
    assert out["outcome"].startswith("no-go: S beats A on faint + dark recall but loses F1")


def test_clean_orderings_never_read_as_mixed():
    # A beats both, S ties L: augmentation helps, synthetic frames add nothing.
    assert verdict(
        {
            "A": _runs([0.80, 0.81, 0.82]),
            "L": _runs([0.60, 0.61, 0.62]),
            "S": _runs([0.60, 0.61, 0.62]),
        }
    )["f1"]["outcome"].startswith("A > S = L")
    # S beats L and ties A: synthetic frames help over label fixes, as much as augmentation.
    assert verdict(
        {
            "A": _runs([0.70, 0.71, 0.72]),
            "L": _runs([0.50, 0.51, 0.52]),
            "S": _runs([0.70, 0.71, 0.72]),
        }
    )["f1"]["outcome"].startswith("S > L, S = A")


def test_prediction_files_take_only_group_seed_csvs(tmp_path):
    from synthetic_data.pilot import prediction_files

    for name in ("R_seed1.csv", "S_seed12.csv", "notes.txt"):
        (tmp_path / name).write_text("frame,x,y\n")
    assert [(g, k, p.name) for g, k, p in prediction_files(tmp_path)] == [
        ("R", 1, "R_seed1.csv"),
        ("S", 12, "S_seed12.csv"),
    ]
    for stray in ("S_seed1_old.csv", "X_seed1.csv", "tracks.csv"):
        (tmp_path / stray).write_text("frame,x,y\n")
        with pytest.raises(ConfigError, match=re.escape(stray)):
            prediction_files(tmp_path)
        (tmp_path / stray).unlink()
    with pytest.raises(ConfigError, match="no <group>_seed<k>.csv"):
        prediction_files(tmp_path / "missing")
    # An upper-case extension is read, not skipped; seeds sort numerically.
    (tmp_path / "S_seed2.CSV").write_text("frame,x,y\n")
    assert [(g, k) for g, k, _ in prediction_files(tmp_path)] == [("R", 1), ("S", 2), ("S", 12)]
    # A zero-padded copy of a seed is refused, not scored twice.
    (tmp_path / "S_seed01.csv").write_text("frame,x,y\n")
    (tmp_path / "S_seed1.csv").write_text("frame,x,y\n")
    with pytest.raises(ConfigError, match="both group S seed 1"):
        prediction_files(tmp_path)


def test_a_group_without_seed_spread_leaves_the_verdict_undetermined():
    # A has seeds, but L and S one each: S = L would be a tie nobody measured.
    out = verdict({"A": _runs([0.80, 0.81, 0.82]), "L": _runs([0.40]), "S": _runs([0.90])})
    assert out["outcome"].startswith("undetermined")


def test_one_seed_per_group_leaves_the_verdict_undetermined():
    # No seed spread, so no gap can be judged, however large it looks.
    out = verdict({"A": _runs([0.1]), "L": _runs([0.2]), "S": _runs([0.9])})
    assert out["outcome"].startswith("undetermined")


def test_verdict_reports_rare_recall_separately():
    out = verdict(
        {
            "A": _runs([0.60, 0.61, 0.62], rare=[0.1, 0.12, 0.11]),
            "L": _runs([0.60, 0.61, 0.62], rare=[0.1, 0.11, 0.12]),
            "S": _runs([0.60, 0.61, 0.62], rare=[0.5, 0.52, 0.51]),
        }
    )
    assert out["f1"]["outcome"].startswith("S = L = A")
    assert out["rare_recall"]["outcome"].startswith("S > L, A")


def test_additions_precision_counts_added_boxes_against_verified_beads(cfg, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from synthetic_data import pilot

    cfg["labels"]["visibility_threshold"] = 5.0
    # LodeSTAR labeled one bead in frame 0 and nothing in frame 5; frame 10 has no labels file.
    coco = {
        "images": [
            {"id": 1, "file_name": "toy-80 video_frame_00000.png"},
            {"id": 2, "file_name": "toy-80 video_frame_00005.png"},
            {"id": 3, "file_name": "other video_frame_00000.png"},
        ],
        "annotations": [{"id": 1, "image_id": 1, "bbox": [80.0, 80.0, 40, 40]}],
    }
    real = tmp_path / "coco" / "annotations.json"
    real.parent.mkdir()
    real.write_text(json.dumps(coco))
    cfg["paths"]["coco_annotations"] = str(real)
    crop = verified.Crop(tmp_path / "gt.csv", "toy-80", (0, 0), (420, 360), 1)
    monkeypatch.setattr(verified, "crops", lambda cfg: [crop])
    monkeypatch.setattr(  # reviewer-verified beads; frame 10 has no LodeSTAR image
        verified,
        "crop_centres",
        lambda c: pd.DataFrame(
            {
                "frame": [0, 0, 5, 10],
                "x": [100.0, 300.0, 200.0, 50.0],
                "y": [100.0, 120.0, 200.0, 50.0],
            }
        ),
    )
    monkeypatch.setattr(pilot, "crop_video", lambda cfg, c: Path("toy.tif"))
    monkeypatch.setattr(pilot, "read_page", lambda path, page: np.full((1, 1), page))
    # Label-free detections per frame: (x, y, visibility, class).
    found = {
        0: [
            (100.0, 100.0, 10.0, "bright"),  # LodeSTAR already has it: not added
            (300.0, 120.0, 10.0, "faint"),  # added, a verified bead
            (50.0, 250.0, 10.0, "dark"),  # added, no verified bead: a false addition
            (380.0, 300.0, 1.0, "bright"),  # below the labeling threshold: not added
            (200.0, 330.0, 10.0, "bright"),  # no closed dark ring: not added
        ],
        5: [(200.0, 200.0, 10.0, "bright")],  # no LodeSTAR boxes in this frame: added, real
    }
    monkeypatch.setattr(
        pilot,
        "find_beads",
        lambda frame, rule: np.array([b[:2] for b in found[int(frame[0, 0])]]),
    )

    def measure(frame, centres, rule):
        rows = {b[:2]: b for b in found[int(frame[0, 0])]}
        hits = [rows[tuple(c)] for c in centres]
        return SimpleNamespace(
            visibility=np.array([b[2] for b in hits]), classes=np.array([b[3] for b in hits])
        )

    monkeypatch.setattr(pilot, "measure_beads", measure)
    monkeypatch.setattr(
        pilot,
        "dark_all_around",
        lambda frame, xy, rule: np.array([tuple(c) != (200.0, 330.0) for c in xy]),
    )

    out = pilot.additions_precision(cfg, log=lambda m: None)

    assert out["added"] == 3 and out["real"] == 2
    assert out["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["by_class"] == {
        "bright": {"added": 1, "real": 1},
        "faint": {"added": 1, "real": 1},
        "dark": {"added": 1, "real": 0},
    }
    assert out["verified_beads"] == 3  # frame 10 is skipped: LodeSTAR never labeled it
    assert out["verified_beads_lodestar_missed"] == 2  # (300, 120) in frame 0, all of frame 5
