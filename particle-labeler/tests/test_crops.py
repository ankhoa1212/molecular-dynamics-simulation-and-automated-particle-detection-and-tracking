import re

import numpy as np
import pytest
from PIL import Image

from particle_labeler.crops import as_8_bit
from particle_labeler.errors import ActionError


def cut(session, index, x, y, side):
    pixels = session.set.frames.read(index)
    return session.crops.save(session.set.frames.name(index), pixels, x, y, side)


def test_a_square_saves_one_patch_beside_the_images_and_no_label(training, labels_dir):
    before = sorted(p.name for p in labels_dir.iterdir())
    name = cut(training, 1, 30, 7, 64)
    # train_lodestar.py and people find patches by this name.
    assert re.fullmatch(r"crop_(.+)_y(\d+)_x(\d+)(?:_\d+)?\.png", name)
    assert name == "crop_frame_00005_y0007_x0030.png"
    folder = labels_dir.parent / "images" / "crops"
    assert [p.name for p in folder.iterdir()] == [name]
    assert sorted(p.name for p in labels_dir.iterdir()) == before
    assert not training.store.folder.exists()


def test_patch_pixels_match_the_old_tool(training, verified):
    """The old tool cropped 8-bit frames as they are and stretched 16-bit ones to 0-255."""
    name = cut(training, 0, 30, 7, 64)
    patch = np.asarray(Image.open(training.crops.folder / name))
    whole = np.asarray(Image.open(training.set.frames.path(0)).convert("RGB"))
    assert (patch == whole[7:71, 30:94]).all()

    page = verified.set.frames.read(0).astype(float)
    spread = page.max() - page.min()
    expected = ((page - page.min()) / spread * 255).astype("uint8")
    assert (as_8_bit(verified.set.frames.read(0)) == expected).all()


def test_patches_from_a_video_stay_away_from_the_raw_data(data, verified):
    cut(verified, 0, 10, 10, 30)
    assert verified.crops.folder == data / "corrections" / "verified" / "crops"


def test_listing_shows_existing_patches_of_this_frame_only(training):
    names = [cut(training, 0, 10, 10, 40), cut(training, 0, 10, 10, 40)]
    cut(training, 1, 10, 10, 40)
    assert names[1].endswith("_1.png")
    listed = training.crops.listing("frame_00000")
    assert [c["file"] for c in listed] == names
    assert {k: listed[0][k] for k in "xywh"} == {"x": 10, "y": 10, "w": 40, "h": 40}


def test_a_damaged_patch_is_listed_and_can_be_deleted(training):
    name = cut(training, 0, 10, 10, 40)
    (training.crops.folder / name).write_bytes(b"")
    (listed,) = training.crops.listing("frame_00000")
    assert (listed["file"], listed["w"], listed["h"]) == (name, 0, 0)
    training.crops.delete("frame_00000", name)
    assert training.crops.listing("frame_00000") == []


def test_undo_and_redo_bring_back_the_same_file(training):
    name = cut(training, 0, 10, 10, 40)
    path = training.crops.folder / name
    contents = path.read_bytes()
    training.crops.delete("frame_00000", name)
    assert not path.exists()
    assert training.crops.undo() == name and path.read_bytes() == contents
    assert training.crops.undo() == name and not path.exists()
    assert training.crops.undo() is None
    training.crops.redo()
    assert path.read_bytes() == contents


def test_a_patch_is_trimmed_at_the_edge_and_tiny_ones_are_refused(training):
    name = cut(training, 0, -10, -10, 40)
    assert Image.open(training.crops.folder / name).size == (30, 30)
    for square in ((5, 5, 3), (318, 5, 40), (5, 5, float("nan")), ("5", 5, 40)):
        with pytest.raises(ActionError):
            cut(training, 0, *square)


def test_only_this_frames_patches_can_be_deleted(training):
    name = cut(training, 0, 10, 10, 40)
    for frame, file in (("frame_00005", name), ("frame_00000", "../frame_00000.png")):
        with pytest.raises(ActionError):
            training.crops.delete(frame, file)


def test_a_patch_file_of_absurd_size_is_listed_as_damaged(training, monkeypatch):
    name = cut(training, 0, 30, 7, 64)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    assert [patch["w"] for patch in training.crops.listing("frame_00000")] == [0], name
