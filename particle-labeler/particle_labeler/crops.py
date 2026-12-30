"""LodeSTAR crops: square PNG patches for training it. Labels are never touched here."""

from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
from PIL import Image

from particle_labeler.errors import ActionError
from particle_labeler.files import atomic_write
from particle_labeler.labels import number

MIN_CROP_PX = 5


def as_8_bit(pixels: np.ndarray) -> np.ndarray:
    """The frame as 8-bit, stretched from its darkest to its brightest pixel if it was 16-bit."""
    if pixels.dtype == np.uint8:
        return pixels
    values = pixels.astype(float)
    low, spread = values.min(), values.max() - values.min()
    return ((values - low) / (spread or 1) * 255).astype(np.uint8)


class Crops:
    """The patches in one folder, with undo for saving and deleting them."""

    def __init__(self, folder: Path):
        self.folder = folder
        self._done: list[tuple[str, bytes, bool]] = []  # file name, contents, was it saved?
        self._undone: list[tuple[str, bytes, bool]] = []

    def listing(self, name: str) -> list[dict]:
        """The patches cut from the frame called ``name``: file, corner and side in pixels.

        A damaged patch has a side of 0, so that it can still be found and deleted.
        """
        if not self.folder.is_dir():
            return []
        pattern = re.compile(rf"crop_{re.escape(name)}_y(\d+)_x(\d+)(?:_\d+)?\.png")
        found = []
        for path in sorted(self.folder.iterdir()):
            match = pattern.fullmatch(path.name)
            if match:
                try:
                    with Image.open(path) as image:
                        width, height = image.size
                except (OSError, Image.DecompressionBombError):
                    width = height = 0
                y, x = int(match[1]), int(match[2])
                found.append({"file": path.name, "x": x, "y": y, "w": width, "h": height})
        return found

    def save(self, name: str, pixels: np.ndarray, x, y, side) -> str:
        """Cut a square with its corner at (x, y), trimmed at the image's edges."""
        x, y, side = (number(value, "corner and side of a crop") for value in (x, y, side))
        height, width = pixels.shape
        left, top = max(0, round(x)), max(0, round(y))
        right, bottom = min(width, round(x + side)), min(height, round(y + side))
        if right - left < MIN_CROP_PX or bottom - top < MIN_CROP_PX:
            raise ActionError(f"A crop must be at least {MIN_CROP_PX} px on each side.")
        patch = as_8_bit(pixels)[top:bottom, left:right]
        buffer = io.BytesIO()
        Image.fromarray(patch).convert("RGB").save(buffer, "PNG")
        base = f"crop_{name}_y{top:04d}_x{left:04d}"
        path, copy = self.folder / f"{base}.png", 1
        while path.exists():
            path, copy = self.folder / f"{base}_{copy}.png", copy + 1
        self._record(path.name, buffer.getvalue(), saved=True)
        return path.name

    def delete(self, name: str, file: str) -> None:
        """Delete one of the frame's own patches."""
        if file not in {crop["file"] for crop in self.listing(name)}:
            raise ActionError("That crop is not in this frame.")
        self._record(file, (self.folder / file).read_bytes(), saved=False)

    def _record(self, file: str, data: bytes, saved: bool) -> None:
        self._put(file, data, saved)
        self._done.append((file, data, saved))
        self._undone.clear()

    def _put(self, file: str, data: bytes, present: bool) -> None:
        path = self.folder / file
        if present:
            if path.exists():
                raise ActionError(f"{file} exists again, so it was left alone.")
            atomic_write(path, data)
        else:
            path.unlink(missing_ok=True)

    def undo(self) -> str | None:
        """Take back the last saved or deleted patch and return its file name."""
        return self._step(self._done, self._undone, forward=False)

    def redo(self) -> str | None:
        """Repeat the last undone step and return its file name."""
        return self._step(self._undone, self._done, forward=True)

    def _step(self, source: list, target: list, forward: bool) -> str | None:
        if not source:
            return None
        file, data, saved = source[-1]
        self._put(file, data, saved == forward)
        target.append(source.pop())
        return file
