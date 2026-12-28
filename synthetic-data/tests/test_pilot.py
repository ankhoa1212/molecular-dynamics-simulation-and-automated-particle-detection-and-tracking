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
    score,
    score_against_verified,
    tile_load,
    write_group,
)
from synthetic_data.realdata import ExcludedVideoError, experiment_splits
from synthetic_data import pilot as pilot_module, verified

from beads import bright, frame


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

    counts = pilot.build_groups(cfg, "toy")

    assert counts == {
        "R": 2,
        "A": 2,
        "images": 2,
        "S": 5,
        "synthetic_images": 1,
        "S_training": counts["S_training"],
    }
    group = {}
    for g in ("R", "A", "S"):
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
    real = [a["bbox"] for a in group["S"]["annotations"] if a["image_id"] <= 2]
    assert real == [a["bbox"] for a in group["A"]["annotations"]]  # S keeps A's real labels
    for g in ("R", "A", "S"):  # every group but R trains with augmentation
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
    for g, want in (("R", base), ("A", base), ("S", matched)):
        seed_cfg = yaml.safe_load(
            (pilot.pilot_dir(cfg) / g / "rf_detr_config_seed1.yaml").read_text()
        )
        for key in ("epochs", "early_stopping_patience"):
            assert seed_cfg["training"][key] == want[key], (g, key)

    # Group S never takes frames labeled under other inputs, or fewer frames than configured;
    # a refused build writes nothing, so A is never rebuilt beside a stale S.
    a_labels = pilot.pilot_dir(cfg) / "A" / "coco" / "annotations.json"
    built = a_labels.stat().st_mtime_ns
    cfg["labels"]["visibility_threshold"] += 1.0
    with pytest.raises(ConfigError, match="not generated from the current config"):
        pilot.build_groups(cfg, "toy")
    assert a_labels.stat().st_mtime_ns == built
    with pytest.raises(ConfigError, match="group S exists"):
        pilot.build_groups(cfg, None)
    assert a_labels.stat().st_mtime_ns == built
    cfg["labels"]["visibility_threshold"] -= 1.0
    cfg["pilot"]["synthetic_frames"] = 3
    with pytest.raises(ConfigError, match="holds 2 frames"):
        pilot.build_groups(cfg, "toy")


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


@pytest.mark.parametrize(
    "a, s, outcome",
    [
        ([0.40, 0.41, 0.42], [0.70, 0.71, 0.72], "S > A"),
        ([0.70, 0.71, 0.72], [0.40, 0.41, 0.42], "S < A"),
        ([0.50, 0.60, 0.70], [0.55, 0.65, 0.75], "S = A"),
        ([0.40, 0.41, 0.42], [0.30, 0.60, 0.90], "S = A"),  # S's own spread covers the gap
    ],
)
def test_verdict_outcomes_on_f1(a, s, outcome):
    out = verdict({"A": _runs(a), "S": _runs(s)})
    assert out["f1"]["outcome"].startswith(outcome)
    assert out["rare_beads_scored"] == 5


def test_verdict_needs_groups_a_and_s():
    for results in ({"A": _runs([0.1])}, {"R": _runs([0.1]), "S": _runs([0.1])}):
        with pytest.raises(ValueError, match="missing"):
            verdict(results)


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


def test_tile_load_overlap_adds_tiles_and_finds_a_cluster_between_them():
    # 400 beads around x = 100 split evenly between two 100 px tiles, but fill the one an
    # overlap of 50 px adds between them.
    truth = _beads(400, (51, 0, 149, 100))
    apart = tile_load(truth, (200, 100), 100, 0, 300)
    assert apart["fullest_tile_beads"] < 300 and apart["capped_share"] == 0.0
    overlapping = tile_load(truth, (200, 100), 100, 50, 300)
    assert overlapping["fullest_tile_beads"] == 400 and overlapping["capped_share"] == 1.0


def test_verified_tile_load_cuts_the_configured_frame_width_by_height(cfg, monkeypatch):
    cfg["frame"]["width_px"], cfg["frame"]["height_px"] = 200, 100
    truth = _beads(400, (110, 0, 190, 100))
    monkeypatch.setattr(pilot_module, "verified_truth", lambda cfg, log: truth)
    load = pilot_module.verified_tile_load(cfg, 100, 0, 300)
    assert load["capped_share"] == 1.0  # swapped sides would never look past x = 100
    assert load["overfull_tile_share"] == 0.5


def test_verdict_is_withheld_when_tiles_overflow_the_detector():
    runs = {
        "A": _runs([0.60, 0.61, 0.62], rare=[0.10, 0.11, 0.12]),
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
        return verdict({"A": _runs(f1_a, rare=rare_a), "S": _runs(f1_s, rare=rare_s)})

    same = [0.60, 0.61, 0.62]
    low, high = [0.10, 0.11, 0.12], [0.50, 0.51, 0.52]
    # S wins on faint + dark recall and keeps F1: go, whatever F1 alone would say.
    out = gate(same, same, low, high)
    assert out["gate"]["go"] is True and out["outcome"].startswith("go")
    assert out["f1"]["outcome"].startswith("S = A")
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


def test_prediction_files_take_only_group_seed_csvs(tmp_path):
    from synthetic_data.pilot import prediction_files

    for name in ("R_seed1.csv", "S_seed12.csv", "notes.txt"):
        (tmp_path / name).write_text("frame,x,y\n")
    assert [(g, k, p.name) for g, k, p in prediction_files(tmp_path)] == [
        ("R", 1, "R_seed1.csv"),
        ("S", 12, "S_seed12.csv"),
    ]
    for stray in ("S_seed1_old.csv", "L_seed1.csv", "X_seed1.csv", "tracks.csv"):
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


@pytest.mark.parametrize("a", [[0.1], [0.10, 0.11, 0.12]])
def test_a_group_with_one_seed_leaves_the_verdict_undetermined(a):
    # No seed spread for S, so no gap can be judged, however large it looks.
    out = verdict({"A": _runs(a), "S": _runs([0.9])})
    assert out["gate"]["go"] is None
    for outcome in (out["outcome"], out["f1"]["outcome"], out["rare_recall"]["outcome"]):
        assert outcome.startswith("undetermined")


def test_verdict_reports_rare_recall_separately():
    out = verdict(
        {
            "A": _runs([0.60, 0.61, 0.62], rare=[0.1, 0.12, 0.11]),
            "S": _runs([0.60, 0.61, 0.62], rare=[0.5, 0.52, 0.51]),
        }
    )
    assert out["f1"]["outcome"].startswith("S = A")
    assert out["rare_recall"]["outcome"].startswith("S > A")


def test_write_group_refuses_an_evaluation_frame_before_writing(cfg, tmp_path):
    src = tmp_path / "a.png"
    src.write_bytes(b"png")
    name = f"{cfg['verified']['evaluation_experiments'][0]} video_frame_00000.png"
    with pytest.raises(ExcludedVideoError, match="can't enter a pilot training group"):
        write_group(cfg, "S", [(src, name, [])], {"train": [name], "val": []})
    assert not (tmp_path / "pilot" / "S").exists()


def test_verified_truth_classes_each_bead_on_its_own_frame_and_caches_by_rule(cfg, monkeypatch):
    # Frame 0 has the bright bead on the left, frame 2 on the right, in shuffled row order.
    left, right = (80.0, 100.0), (220.0, 100.0)
    dim = {"core": -0.3, "ring": -0.3}
    pages = {
        0: frame((200, 300), [bright(left), {"centre": right, **dim}]),
        2: frame((200, 300), [{"centre": left, **dim}, bright(right)]),
    }
    truth = pd.DataFrame(
        [(2, *left), (0, *right), (2, *right), (0, *left)], columns=["frame", "x", "y"]
    )
    reads = []
    monkeypatch.setattr(pilot_module, "find_video", lambda *a, **k: Path("absent.tif"))
    monkeypatch.setattr(pilot_module, "file_identity", str)
    monkeypatch.setattr(verified, "full_frame_centres", lambda cfg: truth)
    monkeypatch.setattr(pilot_module, "read_page", lambda path, i: reads.append(i) or pages[i])
    first = pilot_module.verified_truth(cfg, log=lambda m: None)
    assert list(first["cls"]) == ["dark", "dark", "bright", "bright"]
    assert list(pilot_module.verified_truth(cfg, log=lambda m: None)["cls"]) == list(first["cls"])
    assert reads == [0, 2]  # the second call read the cache
    cfg["appearance"]["centre_contrast_threshold"] = 0.03
    pilot_module.verified_truth(cfg, log=lambda m: None)
    assert reads == [0, 2, 0, 2]  # a changed rule classes the beads again
