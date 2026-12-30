"""Read existing label files. Nothing here writes, and a damaged file is refused, not skipped."""

from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path

import numpy as np

from particle_labeler.errors import FrameError, SetError
from particle_labeler.labels import Label

CENTER_COLUMNS = ("frame", "x", "y")
BOX_COLUMNS = ("frame", "center_x", "center_y", "box_x", "box_y", "box_w", "box_h")


class YoloLabels:
    """A folder of YOLO text files, one per image, named like the image."""

    def __init__(self, folder: Path):
        self.folder = folder
        if not folder.is_dir():
            raise SetError(f"There is no label folder {folder}.")

    def path(self, name: str) -> Path:
        """The label file of the frame called ``name``, whether or not it exists."""
        return self.folder / f"{name}.txt"

    def load(self, _index: int, name: str, size: tuple[int, int]) -> tuple[list[Label], str | None]:
        """The labels and a fingerprint of the file. (``[], None``) if the frame has no file."""
        path = self.path(name)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return [], None
        except OSError as exc:
            raise FrameError(f"{path.name} can't be read: {exc}") from exc
        return parse_yolo(data, path.name, size), hashlib.sha256(data).hexdigest()


def parse_yolo(data: bytes, what: str, size: tuple[int, int]) -> list[Label]:
    """Labels from YOLO text: class, center x, center y, width, height, as image fractions."""
    labels = []
    for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        try:
            kind, values = int(parts[0]), [float(part) for part in parts[1:5]]
            readable = len(values) == 4 and all(math.isfinite(value) for value in values)
        except ValueError:
            readable = False
        if not readable or values[2] <= 0 or values[3] <= 0:
            raise FrameError(f"{what} is damaged at line {number}: {line.strip()[:60]!r}.")
        if kind != 0:
            raise FrameError(f"{what} line {number} has class {kind}. Only class 0 is supported.")
        x, y, w, h = values
        labels.append(Label(x * size[0], y * size[1], w * size[0], h * size[1]))
    return labels


class CsvLabels:
    """One CSV for a whole video: particle centers (``frame,x,y``) or hand-drawn boxes."""

    def __init__(self, path: Path, frame_count: int, size: tuple[int, int], margin: float):
        self.path = path
        try:
            with open(path, newline="", encoding="utf-8-sig") as file:
                self.has_boxes, rows = self._read(csv.reader(file))
        except (OSError, UnicodeDecodeError) as exc:
            raise SetError(f"{path.name} can't be read: {exc}") from exc
        table = np.array(rows, dtype=np.float64).reshape(len(rows), 7 if self.has_boxes else 3)
        self._check(table, frame_count, size, margin)
        # Keep the file's row order inside each frame.
        order = np.argsort(table[:, 0], kind="stable")
        table = table[order]
        edges = np.searchsorted(table[:, 0], np.arange(frame_count + 1))
        self._frames = [table[a:b, 1:] for a, b in zip(edges[:-1], edges[1:])]

    def _read(self, reader) -> tuple[bool, list[list[float]]]:
        header = [name.strip() for name in next(reader, [])]
        has_boxes = all(name in header for name in BOX_COLUMNS)
        wanted = BOX_COLUMNS if has_boxes else CENTER_COLUMNS
        missing = [name for name in wanted if name not in header]
        if missing:
            raise SetError(f"{self.path.name} has no column {', '.join(missing)}.")
        columns = [header.index(name) for name in wanted]
        rows = []
        for row in reader:
            if not row:
                continue
            try:
                values = [float(row[column]) for column in columns]
                readable = all(map(math.isfinite, values)) and values[0] == int(values[0])
            except (ValueError, IndexError):
                readable = False
            if not readable or (has_boxes and min(values[5:]) <= 0):
                raise SetError(f"{self.path.name} is damaged at line {reader.line_num}.")
            rows.append(values)
        return has_boxes, rows

    def _check(self, table, frame_count, size, margin) -> None:
        if not len(table):
            raise SetError(f"{self.path.name} holds no labels.")
        frames, x, y = table[:, 0], table[:, 1], table[:, 2]
        if frames.min() < 0 or frames.max() >= frame_count:
            raise SetError(
                f"{self.path.name} has labels for frame {int(frames.max())}, "
                f"but the video has {frame_count} frames. Is it the right video?"
            )
        outside = (x < -margin) | (y < -margin) | (x > size[0] + margin) | (y > size[1] + margin)
        if outside.any():
            raise SetError(
                f"{self.path.name} has {int(outside.sum())} labels outside the "
                f"{size[0]}x{size[1]} px image. Is it the right video?"
            )

    def load(self, index: int, _name: str, _size: tuple[int, int]) -> tuple[list[Label], str]:
        """The labels of frame ``index`` and a fingerprint of that frame's rows."""
        rows = self._frames[index]
        fingerprint = hashlib.sha256(rows.tobytes()).hexdigest()
        if self.has_boxes:
            # The file's own center is kept. In both verified files it is the box's middle.
            return [Label(r[0], r[1], r[4], r[5]) for r in rows.tolist()], fingerprint
        return [Label(x, y) for x, y in rows.tolist()], fingerprint


class NoLabels:
    """For frames labelled from scratch."""

    def load(self, _index: int, _name: str, _size: tuple[int, int]) -> tuple[list[Label], None]:
        """Always no labels, and no fingerprint because there is no file."""
        return [], None
