import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from synthetic_data.compose import Frame, FrameParams, typical_light_ring
from synthetic_data.config import load_config
from synthetic_data.export import (
    experiment_name,
    export_run,
    frame_paths,
    load_library,
    measured_class_shares,
    run_dir,
    run_fingerprint,
    write_annotations,
    write_frame,
)
from synthetic_data.library import LibrarySpec
from synthetic_data.measure import load_calibration

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config()
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["frame"]["width_px"], cfg["frame"]["height_px"] = 400, 300
    cfg["compose"]["condenser_na"] = [0.7, 0.7]
    cfg["compose"]["background_adu"] = [1100, 1300]
    cfg["geometry"]["source"] = "seeded"
    cfg["geometry"]["seeded_area_fraction"] = [0.15, 0.15]
    return cfg


def _frame(beads):
    n = len(beads["x"])
    full = {
        "id": np.arange(1, n + 1),
        "depth_um": np.zeros(n),
        "class": np.array(["bright"] * n, dtype=object),
        "near_edge": np.zeros(n, bool),
        **{k: np.asarray(v) for k, v in beads.items()},
    }
    params = FrameParams(0.7, 0.0, 0.0, 1200.0, (0.0, 0.0), 5.0, 0.38)
    return Frame(
        adu=np.zeros((300, 400), np.uint16),
        png=np.zeros((300, 400), np.uint8),
        params=params,
        beads=full,
    )


def _coco(cfg, out, run, n):
    return json.loads(write_annotations(cfg, out, run, range(n)).read_text())


def test_faint_bead_is_unlabeled_but_kept_in_metadata(cfg):
    # Covers AE1.
    out = run_dir(cfg, "t")
    frame = _frame(
        {
            "x": [100.0, 250.0],
            "y": [100.0, 150.0],
            "visibility": [50.0, 1.0],
            "in_frame": [True, True],
        }
    )
    write_frame(cfg, frame, out, "t", 0)
    coco = _coco(cfg, out, "t", 1)
    assert len(coco["annotations"]) == 1
    yolo = frame_paths(out, "t", 0)["yolo_label"].read_text().splitlines()
    assert len(yolo) == 1
    meta = json.loads(frame_paths(out, "t", 0)["metadata"].read_text())
    faint = meta["beads"][1]
    assert faint["labeled"] is False and faint["visibility"] == 1.0 and "depth_um" in faint


def test_boxes_are_centred_and_unclipped_at_the_edge(cfg):
    out = run_dir(cfg, "t")
    frame = _frame(
        {
            "x": [5.0, 200.0, -3.0],
            "y": [150.0, 10.0, 100.0],
            "visibility": [50.0] * 3,
            "in_frame": [True, True, False],
        }
    )
    write_frame(cfg, frame, out, "t", 0)
    boxes = [a["bbox"] for a in _coco(cfg, out, "t", 1)["annotations"]]
    assert boxes == [[-15.0, 130.0, 40, 40], [180.0, -10.0, 40, 40]]  # centre-outside bead dropped


def test_yolo_and_coco_agree(cfg, small_library):
    export_run(cfg, "agree", 2, library=small_library, log=lambda m: None)
    out = run_dir(cfg, "agree")
    coco = _coco(cfg, out, "agree", 2)
    for image in coco["images"]:
        i = image["id"] - 1
        rows = [
            list(map(float, line.split()))
            for line in frame_paths(out, "agree", i)["yolo_label"].read_text().splitlines()
        ]
        anns = [a for a in coco["annotations"] if a["image_id"] == image["id"]]
        assert len(rows) == len(anns)
        yolo_centres = sorted((r[1] * 400, r[2] * 300) for r in rows)
        coco_centres = sorted((a["bbox"][0] + 20, a["bbox"][1] + 20) for a in anns)
        np.testing.assert_allclose(yolo_centres, coco_centres, atol=1e-2)


def test_rerun_skips_finished_frames_and_is_deterministic(cfg, small_library):
    export_run(cfg, "det", 2, library=small_library, log=lambda m: None)
    out = run_dir(cfg, "det")
    first = frame_paths(out, "det", 1)["coco_image"].read_bytes()
    frame_paths(out, "det", 1)["metadata"].unlink()  # frame 1 now unfinished
    mtime0 = frame_paths(out, "det", 0)["coco_image"].stat().st_mtime_ns
    messages = []
    export_run(cfg, "det", 2, library=small_library, log=messages.append)
    assert "1 frames already done, 1 to render" in messages[0]
    assert frame_paths(out, "det", 0)["coco_image"].stat().st_mtime_ns == mtime0
    assert frame_paths(out, "det", 1)["coco_image"].read_bytes() == first


def test_rerun_refuses_changed_inputs_and_stale_extra_frames(cfg, small_library):
    from synthetic_data.config import ConfigError

    export_run(cfg, "fp", 2, library=small_library, log=lambda m: None)
    changed = {**cfg, "labels": {**cfg["labels"], "visibility_threshold": 9.0}}
    with pytest.raises(ConfigError, match="different config"):
        export_run(changed, "fp", 2, library=small_library, log=lambda m: None)
    with pytest.raises(ConfigError, match="beyond 1"):
        export_run(cfg, "fp", 1, library=small_library, log=lambda m: None)
    # The same inputs resume, and may extend the run.
    export_run(cfg, "fp", 3, library=small_library, log=lambda m: None)
    assert len(_coco(cfg, run_dir(cfg, "fp"), "fp", 3)["images"]) == 3


def test_run_reports_the_class_shares_measured_in_its_frames(cfg, small_library):
    lines = []
    out = export_run(cfg, "t", 2, library=small_library, log=lines.append).parent
    beads = [
        b
        for path in (out / "metadata").glob("*.json")
        for b in json.loads(path.read_text())["beads"]
        if b["in_frame"]
    ]
    shares = measured_class_shares(out, "t", range(2))
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares["dark"] == sum(b["class"] == "dark" for b in beads) / len(beads)
    assert "measured" in lines[-1] and f"dark {shares['dark']:.2%}" in lines[-1]


def test_run_fingerprint_follows_the_library_file_and_lammps_dumps(cfg, tmp_path):
    library = tmp_path / "lib.npz"
    library.write_text("v1")
    cfg["library"]["file"] = str(library)
    base = run_fingerprint(cfg)
    library.write_text("v2, a rebuilt library")
    assert run_fingerprint(cfg) != base
    cfg["geometry"]["source"] = "lammps"
    dump = tmp_path / "out" / "lammps" / "scene_phi0.10_seed1.lammpstrj"
    dump.parent.mkdir(parents=True)
    dump.write_text("one")
    with_dump = run_fingerprint(cfg)
    dump.write_text("a rerun scene")
    assert run_fingerprint(cfg) != with_dump


def test_rf_detr_split_selects_synthetic_frames_by_prefix(cfg, small_library, tmp_path):
    spec = importlib.util.spec_from_file_location("rfdetr_dataset", REPO / "rf-detr" / "dataset.py")
    dataset = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dataset)
    export_run(cfg, "split", 2, library=small_library, log=lambda m: None)
    out = run_dir(cfg, "split")
    listed = dataset.split_by_experiment(
        out, [experiment_name("split")], [], [], split_dir=tmp_path / "a"
    )
    assert len(list(listed.train_dir.glob("*.png"))) == 2
    assert not list(listed.valid_dir.glob("*.png")) and not list(listed.test_dir.glob("*.png"))
    with pytest.warns(UserWarning, match="did not match any experiment"):
        unlisted = dataset.split_by_experiment(out, ["other"], [], [], split_dir=tmp_path / "b")
    assert not list(unlisted.train_dir.glob("*.png"))


def _calibration_copy(cfg, tmp_path):
    """A calibration file of the test's own, so it can be changed."""
    record = load_calibration(cfg)
    path = tmp_path / "calibration.yaml"
    path.write_text(yaml.safe_dump(record))
    cfg["measure"]["calibration_file"] = str(path)
    return record, path


def test_run_fingerprint_follows_the_typical_light_ring(cfg, tmp_path):
    record, path = _calibration_copy(cfg, tmp_path)
    base = run_fingerprint(cfg)
    heights = record["light_ring"]["value"]["typical"]["height"]
    record["light_ring"]["value"]["typical"]["height"] = [2 * h for h in heights]
    path.write_text(yaml.safe_dump(record))
    assert run_fingerprint(cfg) != base


def test_load_library_lowers_the_light_rings_to_the_real_beads(cfg, raw_library, tmp_path):
    path = tmp_path / "lib.npz"
    raw_library.save(path)
    cfg["library"]["file"] = str(path)
    blur = cfg["optics"]["aberration_blur_px"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(LibrarySpec, "from_config", lambda cfg: raw_library.spec)
        loaded = load_library(cfg)
    lowered = raw_library.prepared(blur, typical_light_ring(cfg))
    np.testing.assert_array_equal(loaded.images, lowered.images)
    assert not np.array_equal(loaded.images, raw_library.prepared(blur).images)


def test_a_missing_input_stops_the_run_before_it_claims_the_directory(cfg, tmp_path):
    cfg["library"]["file"] = str(tmp_path / "absent.npz")
    with pytest.raises(FileNotFoundError):
        export_run(cfg, "early", 1, log=lambda m: None)
    assert not run_dir(cfg, "early").exists()


def test_a_run_without_frames_accepts_new_inputs(cfg, small_library):
    # run.json from an attempt that made nothing must not lock the run name.
    out = run_dir(cfg, "empty")
    out.mkdir(parents=True)
    (out / "run.json").write_text(json.dumps({"fingerprint": "other inputs"}))
    export_run(cfg, "empty", 1, library=small_library, log=lambda m: None)
    assert frame_paths(out, "empty", 0)["metadata"].exists()


def test_runs_with_different_names_hold_different_frames(cfg, small_library):
    images = {}
    for run in ("train", "check"):
        export_run(cfg, run, 1, library=small_library, log=lambda m: None)
        images[run] = frame_paths(run_dir(cfg, run), run, 0)["coco_image"].read_bytes()
    assert images["train"] != images["check"]
