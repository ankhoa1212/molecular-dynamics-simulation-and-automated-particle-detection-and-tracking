import numpy as np
import pytest
import tifffile
from PIL import Image

from particle_labeler.errors import FrameError, SetError
from particle_labeler.frames import FolderFrames, VideoFrames


def test_video_pages_keep_their_exact_16_bit_values(tmp_path):
    pages = np.random.default_rng(0).integers(0, 65535, (3, 30, 50), dtype=np.uint16)
    tifffile.imwrite(tmp_path / "v.tif", pages, photometric="minisblack")
    video = VideoFrames(tmp_path / "v.tif")
    assert len(video) == 3 and video.size(2) == (50, 30) and video.name(2) == "frame_00002"
    assert video.read(2).dtype == np.uint16
    assert (video.read(2) == pages[2]).all()


def test_images_of_every_common_kind_read_as_grey(tmp_path):
    grey = np.random.default_rng(0).integers(0, 255, (30, 50), dtype=np.uint8)
    Image.fromarray(grey).save(tmp_path / "a.png")
    Image.fromarray(np.dstack([grey] * 3)).save(tmp_path / "b.png")
    Image.fromarray(np.dstack([grey] * 3)).convert("P").save(tmp_path / "c.png")
    deep = grey.astype(np.uint16) * 100
    Image.fromarray(deep).save(tmp_path / "d.png")
    tifffile.imwrite(tmp_path / "e.tif", deep)
    frames = FolderFrames(tmp_path)
    assert (frames.read(0) == grey).all()
    assert (frames.read(1) == grey).all()
    assert frames.read(2).shape == (30, 50)
    assert (frames.read(3) == deep).all() and frames.read(3).dtype == np.uint16
    assert (frames.read(4) == deep).all()


def test_unreadable_image_is_named(tmp_path):
    (tmp_path / "bad.png").write_bytes(b"not a png")
    frames = FolderFrames(tmp_path)
    for read in (frames.read, frames.size):
        with pytest.raises(FrameError, match="bad.png"):
            read(0)


def test_cut_off_image_is_refused_not_shown_half_empty(tmp_path):
    noise = np.random.default_rng(0).integers(0, 255, (300, 300), dtype=np.uint8)
    Image.fromarray(noise).save(tmp_path / "a.png")
    whole = (tmp_path / "a.png").read_bytes()
    (tmp_path / "a.png").write_bytes(whole[: len(whole) // 2])
    with pytest.raises(FrameError, match="a.png"):
        FolderFrames(tmp_path).read(0)


def test_video_inside_an_image_folder_is_refused_not_cut_to_one_page(tmp_path):
    tifffile.imwrite(tmp_path / "v.tif", np.zeros((3, 30, 50), np.uint16), photometric="minisblack")
    with pytest.raises(FrameError, match="video with 3 frames"):
        FolderFrames(tmp_path).read(0)


def test_two_images_sharing_a_label_file_are_refused(tmp_path):
    for name in ("a.png", "a.jpg"):
        Image.new("L", (10, 10)).save(tmp_path / name)
    with pytest.raises(SetError, match="share one label file"):
        FolderFrames(tmp_path)


def test_missing_or_empty_folder_and_broken_video_are_refused(tmp_path):
    (tmp_path / "v.tif").write_bytes(b"not a tiff")
    (tmp_path / "empty").mkdir()
    for make in (
        lambda: FolderFrames(tmp_path / "none"),
        lambda: FolderFrames(tmp_path / "empty"),
        lambda: VideoFrames(tmp_path / "v.tif"),
    ):
        with pytest.raises(SetError):
            make()
