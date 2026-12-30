import numpy as np
import pytest

from particle_labeler.errors import FrameError, SetError
from particle_labeler.sources import CsvLabels, YoloLabels, parse_yolo

SIZE = (3200, 2200)


def csv_labels(tmp_path, text, frames=3, size=(320, 220)):
    path = tmp_path / "labels.csv"
    path.write_text(text)
    return CsvLabels(path, frames, size, margin=40)


def test_box_partly_outside_the_image_keeps_its_exact_place():
    (particle,) = parse_yolo(b"0 0.073531 0.003640 0.012500 0.018182\n", "a.txt", SIZE)
    assert (particle.x, particle.y) == pytest.approx((235.2992, 8.008))
    assert (particle.w, particle.h) == pytest.approx((40, 40), abs=0.001)


@pytest.mark.parametrize(
    "line", ["0 0.5 bad 0.0125 0.018", "0 0.5 0.5 0.01", "0 nan 0.5 0.1 0.1", "0 0.5 0.5 0 0.1"]
)
def test_damaged_line_is_refused_by_file_and_line(line):
    lines = ["0 0.5 0.5 0.0125 0.018182"] * 200
    lines[100] = line
    with pytest.raises(FrameError, match=r"frame_1\.txt is damaged at line 101"):
        parse_yolo("\n".join(lines).encode(), "frame_1.txt", SIZE)


def test_another_class_is_refused_because_saving_would_lose_it():
    with pytest.raises(FrameError, match="class 2"):
        parse_yolo(b"2 0.5 0.5 0.1 0.1", "a.txt", SIZE)


def test_empty_and_missing_label_files_are_told_apart(tmp_path):
    (tmp_path / "empty.txt").write_text("")
    source = YoloLabels(tmp_path)
    labels, fingerprint = source.load(0, "empty", SIZE)
    assert labels == [] and fingerprint is not None
    assert source.load(0, "missing", SIZE) == ([], None)


def test_centers_have_no_size_and_boxes_keep_their_own(tmp_path):
    centers = csv_labels(tmp_path, "frame,x,y\n1,30.5,40.25\n")
    (particle,), _ = centers.load(1, "", (0, 0))
    assert (particle.x, particle.y, particle.w, particle.h) == (30.5, 40.25, None, None)
    assert centers.load(0, "", (0, 0))[0] == []

    header = "frame,center_x,center_y,box_x,box_y,box_w,box_h\n"
    boxes = csv_labels(tmp_path, header + "0,151.0,62.0,89,0,124,124\n")
    (particle,), _ = boxes.load(0, "", (0, 0))
    assert (particle.x, particle.y, particle.w, particle.h) == (151, 62, 124, 124)


def test_changing_one_frame_of_a_csv_leaves_other_fingerprints_alone(tmp_path):
    before = csv_labels(tmp_path, "frame,x,y\n0,1,1\n1,2,2\n")
    after = csv_labels(tmp_path, "frame,x,y\n0,1,1\n1,2,3\n")
    prints = [[labels.load(i, "", (0, 0))[1] for i in range(2)] for labels in (before, after)]
    assert prints[0][0] == prints[1][0]
    assert prints[0][1] != prints[1][1]


@pytest.mark.parametrize(
    "text, message",
    [
        ("frame,x\n0,1\n", "no column y"),
        ("frame,x,y\n0,1,1\n0,oops,1\n", "damaged at line 3"),
        ("frame,x,y\n0,1\n", "damaged at line 2"),
        ("frame,x,y\n0.5,1,1\n", "damaged at line 2"),
        ("frame,x,y\n", "holds no labels"),
        ("frame,x,y\n3,1,1\n", "frame 3, but the video has 3 frames"),
        ("frame,x,y\n0,3199,10\n", "1 labels outside the 320x220 px image"),
    ],
)
def test_unusable_csv_is_refused_with_the_reason(tmp_path, text, message):
    with pytest.raises(SetError, match=message):
        csv_labels(tmp_path, text)


def test_rows_keep_their_order_when_frames_are_mixed(tmp_path):
    labels = csv_labels(tmp_path, "frame,x,y\n1,9,9\n0,5,5\n1,3,3\n0,1,1\n")
    assert [b.x for b in labels.load(1, "", (0, 0))[0]] == [9, 3]
    assert np.isclose([b.x for b in labels.load(0, "", (0, 0))[0]], [5, 1]).all()
