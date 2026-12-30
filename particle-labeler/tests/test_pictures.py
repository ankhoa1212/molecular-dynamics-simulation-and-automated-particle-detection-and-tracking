"""Corrections remember which picture they were made on."""

import json

import numpy as np
import pytest
import tifffile
from conftest import HEIGHT, do, positions, write_png
from PIL import Image

from particle_labeler.errors import ActionError, FrameError
from particle_labeler.export import ExportError, export
from particle_labeler.session import Session


def image(labels_dir, number):
    """An image file of the training video."""
    return labels_dir.parent / "images" / f"frame_{number:05d}.png"


def video(data):
    """The verified video's file."""
    return data / "verified" / "video one.tif"


def summary(session, name="frame_00000"):
    return json.loads(session.store.path(name).read_text().splitlines()[0])


def reopened(session):
    """The set as someone else, or a later start of the tool, sees it."""
    return Session(session.spec)


def test_an_edit_records_the_picture_and_looking_writes_nothing(training):
    training.describe(0)
    training.read_pixels(0)
    training.overview()
    assert not training.store.folder.exists()
    do(training, 0, "delete", ids=[0])
    assert len(summary(training)["picture"]) == 64
    assert not reopened(training).overview()["other_pictures"]


@pytest.mark.parametrize("compression", [None, "zlib"])
def test_a_video_saved_again_without_loss_is_the_same(data, verified, compression):
    do(verified, 1, "add", x=100, y=100)
    pages = tifffile.imread(video(data))
    options = {"photometric": "minisblack", "compression": compression, "byteorder": ">"}
    tifffile.imwrite(video(data), pages, **options)
    again = reopened(verified)
    assert not again.overview()["other_pictures"]
    assert again.describe(1)["error"] is None


@pytest.mark.parametrize(
    "change",
    # The labels need a picture for each of their frames, so the video always keeps three.
    [lambda v: v[:, 10:], lambda v: np.concatenate([v[1:], v[:1]]), lambda v: v + 1],
    ids=["cropped", "first frame missing", "brighter"],
)
def test_another_video_under_the_same_name_is_noticed(data, verified, change):
    do(verified, 0, "add", x=100, y=100)
    pages = change(tifffile.imread(video(data)))
    tifffile.imwrite(video(data), pages, photometric="minisblack")
    assert reopened(verified).overview()["other_pictures"]


def test_frames_added_at_the_end_are_no_other_video(data, verified, training, labels_dir):
    do(verified, 2, "add", x=100, y=100)
    pages = tifffile.imread(video(data))
    longer = np.concatenate([pages, pages[:1]])
    tifffile.imwrite(video(data), longer, photometric="minisblack")
    assert not reopened(verified).overview()["other_pictures"]

    do(training, 3, "add", x=100, y=100)
    write_png(image(labels_dir, 20), seed=9)
    assert not reopened(training).overview()["other_pictures"]


def test_a_frame_made_on_another_picture_asks_and_can_be_kept(training, labels_dir):
    do(training, 0, "delete", ids=[0])
    before = summary(training)["picture"]
    write_png(image(labels_dir, 0), seed=50)
    again = reopened(training)
    answer = again.describe(0)
    assert "different picture" in answer["error"]
    assert answer["choices"] == ["keep", "restart"] and answer["labels"] == []
    with pytest.raises(FrameError):
        do(again, 0, "delete", ids=[1])

    again.resolve(0, again.version, keep=True)
    assert set(positions(again, 0)) == {1, 2, 3}
    assert summary(again)["picture"] != before
    assert not reopened(again).overview()["other_pictures"]
    with pytest.raises(ActionError):
        again.resolve(0, again.version, keep=False)


def test_a_picture_of_another_size_only_allows_starting_again(training, labels_dir):
    do(training, 0, "delete", ids=[0])
    write_png(image(labels_dir, 0), shape=(HEIGHT - 20, 300))
    again = reopened(training)
    answer = again.describe(0)
    assert "320 x 220 px" in answer["error"] and answer["choices"] == ["restart"]
    with pytest.raises(FrameError):
        again.resolve(0, again.version, keep=True)
    again.resolve(0, again.version, keep=False)
    assert set(positions(again, 0)) == {0, 1, 2, 3}
    assert len(list((again.store.folder / "backups").iterdir())) == 1


def test_older_corrections_open_as_before_and_record_the_picture_when_edited(training):
    do(training, 0, "delete", ids=[0])
    path = training.store.path("frame_00000")
    first, second = path.read_text().splitlines()
    old = json.loads(first)
    del old["picture"]
    path.write_text(json.dumps(old) + "\n" + second + "\n")
    again = reopened(training)
    assert not again.overview()["other_pictures"]
    assert set(positions(again, 0)) == {1, 2, 3}
    do(again, 0, "delete", ids=[1])
    assert len(summary(again)["picture"]) == 64


def test_an_unreadable_picture_does_not_stop_the_set_from_opening(training, labels_dir):
    do(training, 0, "delete", ids=[0])
    image(labels_dir, 0).write_bytes(b"not a picture")
    answer = reopened(training).overview()
    assert not answer["other_pictures"]


def test_an_export_stops_at_a_frame_made_on_another_picture(tmp_path, training, labels_dir):
    do(training, 0, "delete", ids=[0])
    pixels = np.asarray(Image.open(image(labels_dir, 0))) + 1
    Image.fromarray(pixels).save(image(labels_dir, 0))
    with pytest.raises(ExportError, match="frame_00000 was corrected on a different picture"):
        export([training.spec], tmp_path / "out", "training")
    assert not (tmp_path / "out").exists()
