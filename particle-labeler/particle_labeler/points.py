"""A list of doubtful points to judge one by one."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from particle_labeler.errors import SetError


@dataclass(frozen=True)
class Point:
    """A listed position in frame ``index``. ``kind`` is free text such as "faint"."""

    index: int
    x: float
    y: float
    kind: str = ""

    @property
    def key(self) -> str:
        """Names the point within its frame, in the saved corrections."""
        return f"{self.x!r},{self.y!r}"


def place(key: str) -> tuple[float, float]:
    """The position of the point that ``key`` names."""
    x, y = map(float, key.split(","))
    return x, y


def read_points(path: Path, frame_count: int) -> list[Point]:
    """Points from a CSV with ``frame``, ``x``, ``y`` and optionally ``cls`` columns."""
    points: list[Point] = []
    try:
        with open(path, newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            missing = [c for c in ("frame", "x", "y") if c not in (reader.fieldnames or [])]
            if missing:
                raise SetError(f"The point list {path.name} has no column {', '.join(missing)}.")
            for row in reader:
                try:
                    point = Point(
                        int(row["frame"]), float(row["x"]), float(row["y"]), row.get("cls") or ""
                    )
                    readable = math.isfinite(point.x) and math.isfinite(point.y)
                except (TypeError, ValueError):
                    readable = False
                if not readable:
                    raise SetError(
                        f"The point list {path.name} is damaged at line {reader.line_num}."
                    )
                if not 0 <= point.index < frame_count:
                    raise SetError(
                        f"The point list {path.name} names frame {point.index}, "
                        f"but there are {frame_count} frames."
                    )
                points.append(point)
    except (OSError, UnicodeDecodeError) as exc:
        raise SetError(f"The point list {path.name} can't be read: {exc}") from exc
    if len({(p.index, p.key) for p in points}) != len(points):
        raise SetError(f"The point list {path.name} names a point twice.")
    return sorted(points, key=lambda point: point.index)
