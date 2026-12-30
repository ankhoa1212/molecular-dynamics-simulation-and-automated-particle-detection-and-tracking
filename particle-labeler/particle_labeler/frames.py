"""Frames of a video or of a folder of images, read one at a time as 2-D arrays."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from particle_labeler.errors import FrameError, SetError

VIDEO_SUFFIXES = {".tif", ".tiff"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"} | VIDEO_SUFFIXES


def _as_grey(pixels: np.ndarray, what: str) -> np.ndarray:
    """``pixels`` as a 2-D uint8 or uint16 array. Those two types keep their exact values."""
    if pixels.ndim == 3 and pixels.shape[2] in (3, 4):
        rgb = pixels[..., :3]
        same = (rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 0] == rgb[..., 2]).all()
        grey = rgb[..., 0] if same else (rgb @ np.array([0.299, 0.587, 0.114])).round()
        pixels = grey.astype(pixels.dtype)
    if pixels.ndim != 2:
        raise FrameError(f"{what} is not a grey or colour image (shape {pixels.shape}).")
    if pixels.dtype in (np.uint8, np.uint16):
        return pixels
    low, high = float(pixels.min()), float(pixels.max())
    if not np.isfinite([low, high]).all():
        raise FrameError(f"{what} holds values that are not numbers.")
    scaled = (pixels.astype(np.float64) - low) / ((high - low) or 1.0) * 65535
    return scaled.astype(np.uint16)


class VideoFrames:
    """The pages of one TIFF video. Only the page asked for is read."""

    def __init__(self, path: Path):
        self.path = path
        try:
            self._tif = tifffile.TiffFile(path)
            self._count = len(self._tif.pages)
            height, width = self._tif.pages[0].shape[:2]
        except Exception as exc:  # tifffile raises many types for damaged files
            raise SetError(f"Can't open the video {path.name}: {exc}") from exc
        self._size = (int(width), int(height))
        self._lock = threading.Lock()  # one file handle, several server threads

    def __len__(self) -> int:
        return self._count

    def name(self, index: int) -> str:
        """The frame's name, the same as the autolabeler gives it."""
        return f"frame_{index:05d}"

    def size(self, _index: int) -> tuple[int, int]:
        """(width, height) in pixels."""
        return self._size

    def read(self, index: int) -> np.ndarray:
        """Frame ``index`` as stored in the video."""
        what = f"Frame {index} of {self.path.name}"
        try:
            with self._lock:
                pixels = self._tif.pages[index].asarray()
        except Exception as exc:
            raise FrameError(f"{what} can't be read: {exc}") from exc
        grey = _as_grey(pixels, what)
        if grey.shape != self._size[::-1]:
            raise FrameError(f"{what} has a different size from the first frame.")
        return grey

    def crops_dir(self, fallback: Path) -> Path:
        """Where LodeSTAR crops are saved: ``fallback``, away from the raw video."""
        return fallback


class FolderFrames:
    """The images directly inside one folder, in name order."""

    def __init__(self, folder: Path):
        self.folder = folder
        if not folder.is_dir():
            raise SetError(f"There is no image folder {folder}.")
        self._paths = sorted(
            p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()
        )
        if not self._paths:
            raise SetError(f"There are no images in {folder}.")
        seen: dict[str, str] = {}
        for path in self._paths:
            if path.stem in seen:
                raise SetError(
                    f"{seen[path.stem]} and {path.name} would share one label file. "
                    "Rename one of them."
                )
            seen[path.stem] = path.name

    def __len__(self) -> int:
        return len(self._paths)

    def path(self, index: int) -> Path:
        """The image file of frame ``index``."""
        return self._paths[index]

    def name(self, index: int) -> str:
        """The image's file name without its ending. Label files use the same name."""
        return self._paths[index].stem

    def size(self, index: int) -> tuple[int, int]:
        """(width, height) in pixels, without reading the whole image."""
        path = self._paths[index]
        try:
            with Image.open(path) as image:
                return image.size
        except Exception as exc:
            raise FrameError(f"{path.name} can't be read as an image: {exc}") from exc

    def read(self, index: int) -> np.ndarray:
        """Frame ``index`` as stored in its file."""
        path = self._paths[index]
        try:
            if path.suffix.lower() in VIDEO_SUFFIXES:
                with tifffile.TiffFile(path) as tif:
                    if len(tif.pages) > 1:
                        raise FrameError(
                            f"{path.name} is a video with {len(tif.pages)} frames. "
                            "Open the video itself instead of its folder."
                        )
                    pixels = tif.pages[0].asarray()
            else:
                with Image.open(path) as image:
                    if image.mode in ("P", "LA", "PA", "1"):
                        image = image.convert("RGB")
                    pixels = np.asarray(image)
        except FrameError:
            raise
        except Exception as exc:
            raise FrameError(f"{path.name} can't be read as an image: {exc}") from exc
        return _as_grey(pixels, path.name)

    def crops_dir(self, _fallback: Path) -> Path:
        """Where LodeSTAR crops are saved: beside the images, where training looks for them."""
        return self.folder / "crops"
