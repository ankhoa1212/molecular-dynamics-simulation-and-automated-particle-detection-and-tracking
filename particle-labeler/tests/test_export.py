import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from conftest import do, write_png

from particle_labeler.__main__ import main
from particle_labeler.export import ExportError, export
from particle_labeler.session import Session

DATA_SETUP = Path(__file__).resolve().parents[2] / "data-setup"
VIDEO = "Video 20% A_1_MMStack_Default.ome"


def rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def boxes(path, size=(320, 220)):
    """Pixel boxes (x, y, w, h) with the corner first, from a YOLO file."""
    found = []
    for line in path.read_text().splitlines():
        x, y, w, h = map(float, line.split()[1:])
        w, h = w * size[0], h * size[1]
        found.append((x * size[0] - w / 2, y * size[1] - h / 2, w, h))
    return found


def edit(session):
    """Clear frame 1, and give frame 0 a plain dot, a drawn box and a moved bead."""
    do(session, 1, "delete", ids=[0, 1, 2, 3])
    do(session, 0, "add", x=250.3, y=100.7)
    do(session, 0, "add", x=280, y=30, w=60, h=52)
    do(session, 0, "move", ids=[0], dx=3.25, dy=1.5)


def test_without_corrections_the_labels_are_the_sources_own(tmp_path, training, labels_dir):
    counts = export([training.spec], tmp_path / "out", "training")
    labels = tmp_path / "out" / f"{VIDEO}_dataset" / "labels"
    assert {p.name: p.read_bytes() for p in labels.iterdir()} == {
        p.name: p.read_bytes() for p in labels_dir.iterdir()
    }
    count = counts[training.spec.id]
    # The fourth frame has no label file, so nobody has said that it is empty.
    assert (count.untouched, count.left_out, count.labels, count.own_size) == (3, 1, 8, 0)


def test_both_detectors_get_the_same_corrected_labels(tmp_path, training):
    """Runs the repo's two converters on one export."""
    edit(training)
    out = tmp_path / "out"
    count = export([training.spec], out, "training")[training.spec.id]
    assert (count.edited, count.untouched, count.own_size) == (2, 1, 1)

    config = tmp_path / "config.yaml"
    names = {"train_experiments": ["Video"], "val_experiments": [], "test_experiments": []}
    config.write_text(yaml.safe_dump({"dataset": names}))
    for script, extra in (
        ("yolo_split.py", ["--experiments-config", str(config)]),
        ("yolo_to_coco.py", []),
    ):
        command = [sys.executable, script, "--input", str(out), "--output", str(tmp_path / script)]
        subprocess.run([*command, *extra], cwd=DATA_SETUP, check=True, capture_output=True)

    yolo = tmp_path / "yolo_split.py" / "train"
    coco = json.loads((tmp_path / "yolo_to_coco.py" / "annotations.json").read_text())
    names = {image["id"]: image["file_name"] for image in coco["images"]}
    assert set(names.values()) == {p.name for p in (yolo / "images").iterdir()}
    assert len(names) == 3
    for image_id, name in names.items():
        wanted = boxes(yolo / "labels" / f"{Path(name).stem}.txt")
        found = [a["bbox"] for a in coco["annotations"] if a["image_id"] == image_id]
        assert len(wanted) == len(found)
        for one, other in zip(wanted, found):
            assert one == pytest.approx(other, abs=0.02)
        if name.endswith("00005.png"):
            assert found == []  # the cleared frame is there, with no beads
        if name.endswith("00000.png"):
            assert found[4] == pytest.approx([230.3, 80.7, 40, 40], abs=0.02)
            assert found[5] == pytest.approx([250, 4, 60, 52], abs=0.02)
            assert found[0] == pytest.approx([33.25, 41.5, 40, 40], abs=0.02)


def test_verified_sets_never_become_training_data(tmp_path, verified, training):
    for specs in ([verified.spec], [training.spec, verified.spec]):
        with pytest.raises(ExportError, match="testing only"):
            export(specs, tmp_path / "out", "training")
    assert not (tmp_path / "out").exists()


def test_images_of_a_verified_video_are_left_out_of_training(data, tmp_path, capsys):
    path = data / "tool" / "label_sets.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["verified"][0]["cut_from"] = "../raw/high/Video 20% A*.tif"
    path.write_text(yaml.safe_dump(settings))
    write_png(data / "raw" / "Other_dataset" / "images" / "a.png")
    (data / "raw" / "Other_dataset" / "labels").mkdir()
    (data / "raw" / "Other_dataset" / "labels" / "a.txt").write_text("")
    command = ["--config", str(path), "export", "training"]
    assert main([*command, str(tmp_path / "named"), "Video-20-A-1"]) == 1
    assert "human-verified" in capsys.readouterr().err
    assert main([*command, str(tmp_path / "all")]) == 0
    assert "Video-20-A-1: left out" in capsys.readouterr().out
    assert [p.name for p in (tmp_path / "all").iterdir()] == ["Other_dataset"]


def test_corrected_frames_that_are_not_here_stop_the_export(tmp_path, training, labels_dir):
    do(training, 1, "delete", ids=[0])
    (labels_dir.parent / "images" / "frame_00005.png").unlink()
    session = Session(training.spec)
    assert "frame_00005" in session.overview()["notes"][0]
    with pytest.raises(ExportError, match="frame_00005"):
        export([session.spec], tmp_path / "out", "training")
    assert not (tmp_path / "out").exists()


def test_unsure_marks_survive_a_missing_list_of_points(data, tmp_path, verified):
    do(verified, 0, "judge", point="100.0,0.0", judgement="unsure")
    (data / "verified" / "points.csv").unlink()
    session = Session(verified.spec)
    assert "points.csv" in session.overview()["notes"][0]
    export([session.spec], tmp_path / "out", "csv")
    exported = rows(tmp_path / "out" / "verified.csv")
    assert [r["x"] for r in exported if r["judgement"] == "unsure"] == ["100"]


def test_an_export_into_a_training_folder_is_refused(data, capsys):
    """The tool would find it there and refuse to start, because two sets have the same name."""
    config = ["--config", str(data / "tool" / "label_sets.yaml")]
    assert main([*config, "export", "training", str(data / "raw" / "new")]) == 1
    assert "already in use" in capsys.readouterr().err
    assert main([*config, "sets"]) == 0


def test_verified_csv_without_edits_equals_the_source(data, tmp_path, verified):
    export([verified.spec], tmp_path / "out", "csv")
    exported = rows(tmp_path / "out" / "verified.csv")
    source = rows(data / "verified" / "truth.csv")
    assert [list(map(float, (r["frame"], r["x"], r["y"]))) for r in exported] == [
        list(map(float, r.values())) for r in source
    ]
    assert {r["judgement"] for r in exported} == {""}


def test_unsure_beads_are_marked_even_after_a_nudge(tmp_path, verified):
    do(verified, 0, "judge", point="100.0,0.0", judgement="unsure")
    do(verified, 2, "judge", point="170.0,80.0", judgement="not a bead")
    do(verified, 0, "move", ids=[1], dx=2, dy=3)
    export([verified.spec], tmp_path / "out", "csv")
    exported = rows(tmp_path / "out" / "verified.csv")
    assert [(r["frame"], r["x"], r["judgement"]) for r in exported] == [
        ("0", "50", ""),
        ("0", "102", "unsure"),
        ("1", "30.5", ""),
        ("2", "70", ""),
    ]


def test_hand_drawn_boxes_keep_the_sources_columns(data, tmp_path, registry):
    header = "frame,center_x,center_y,box_x,box_y,box_w,box_h"
    text = header + "\n0,151.0,62.0,89.0,0.0,124.0,124.0\n"
    (data / "verified" / "truth.csv").write_text(text)
    (data / "verified" / "points.csv").unlink()
    session = Session(registry.specs["verified"])
    do(session, 0, "add", x=30, y=40)
    export([session.spec], tmp_path / "out", "csv")
    first, second = rows(tmp_path / "out" / "verified.csv")
    assert [float(first[c]) for c in header.split(",")] == [0, 151, 62, 89, 0, 124, 124]
    assert [float(second[c]) for c in header.split(",")] == [0, 30, 40, 10, 20, 40, 40]


def test_a_folder_labelled_from_scratch_exports_only_finished_frames(tmp_path, registry):
    for name in ("a", "b", "c"):
        write_png(tmp_path / "test crops" / f"{name}.png")
    session = Session(registry.add_path(tmp_path / "test crops"))
    for frame in (0, 1):
        do(session, frame, "add", x=50, y=50)
    with pytest.raises(ExportError, match="no frames marked as done"):
        export([session.spec], tmp_path / "out", "training")
    do(session, 1, "review", reviewed=True)
    do(session, 2, "review", reviewed=True)
    export([session.spec], tmp_path / "out", "training")
    labels = tmp_path / "out" / "test crops_dataset" / "labels"
    assert sorted(p.name for p in labels.iterdir()) == ["b.txt", "c.txt"]
    assert (labels / "c.txt").read_text() == ""
    export([session.spec], tmp_path / "out csv", "csv")
    (row,) = rows(tmp_path / "out csv" / f"{session.spec.id}.csv")
    assert (row["image"], row["center_x"], row["box_w"]) == ("b", "50", "40")


def test_a_changed_source_stops_the_export_and_leaves_nothing(tmp_path, training, labels_dir):
    do(training, 1, "delete", ids=[0])
    (labels_dir / "frame_00005.txt").write_text("")
    with pytest.raises(ExportError, match="frame_00005"):
        export([training.spec], tmp_path / "out", "training")
    assert not list(tmp_path.glob("out*"))


def test_an_export_never_lands_on_existing_files(data, tmp_path, training, verified, labels_dir):
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("")
    for spec, out, kind in (
        (training.spec, tmp_path / "full", "training"),
        (training.spec, labels_dir.parent / "new", "training"),
        (training.spec, training.spec.corrections / "new", "training"),
        (verified.spec, data / "verified" / "new", "csv"),
    ):
        with pytest.raises(ExportError):
            export([spec], out, kind)
        assert out == tmp_path / "full" or not out.exists()


def test_command_line_exports_and_reports(data, tmp_path, capsys):
    config = ["--config", str(data / "tool" / "label_sets.yaml")]
    assert main([*config, "export", "training", str(tmp_path / "out")]) == 0
    printed = capsys.readouterr().out
    assert "3 untouched, 1 left out; 8 labels" in printed and "yolo_split.py" in printed
    assert main([*config, "export", "training", str(tmp_path / "out")]) == 1
    assert "already holds something" in capsys.readouterr().err
    assert main([*config, "export", "csv", str(tmp_path / "truth")]) == 0
    assert (tmp_path / "truth" / "verified.csv").is_file()
