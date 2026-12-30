"""Corrected labels, one file per edited frame, away from the source labels.

A file has two lines of JSON: a short summary, then the labels. Listing a set reads only the
summaries. Positions are image pixels at full precision, so saving never moves a particle.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

from particle_labeler.errors import ActionError, ConflictError, FrameError
from particle_labeler.files import atomic_write
from particle_labeler.labels import JUDGEMENTS, Frame, Label, number
from particle_labeler.doubt import place

FORMAT = 1


@dataclass(frozen=True)
class Saved:
    """A frame's corrections as read from disk."""

    frame: Frame
    source: str | None  # fingerprint of the source labels they were made from
    picture: str | None  # fingerprint of the picture they were made on, if it was recorded


# What reading a file that was damaged or changed by hand can raise.
DAMAGE = (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError, ActionError)


def _whole(value, least: int = 0) -> bool:
    return type(value) is int and value >= least


def _parse_summary(line: str) -> dict:
    """The first line of a file, with every value checked, because people exchange these files."""
    summary = json.loads(line)
    if summary["format"] != FORMAT:
        raise ValueError(f"unknown format {summary['format']}")
    size, judgements = summary["size"], summary["judgements"]
    checks = {
        "size": isinstance(size, list) and len(size) == 2 and all(_whole(side, 1) for side in size),
        "source": isinstance(summary["source"], (str, type(None))),
        "picture": isinstance(summary.get("picture"), (str, type(None))),
        "labels": _whole(summary["labels"]),
        "next_id": _whole(summary["next_id"]),
        "reviewed": isinstance(summary["reviewed"], bool),
        "edited": isinstance(summary["edited"], bool),
        "judgements": isinstance(judgements, dict)
        and all(math.isfinite(value) for key in judgements for value in place(key))
        and all(isinstance(value, str) and value in JUDGEMENTS for value in judgements.values()),
    }
    wrong = [name for name, right in checks.items() if not right]
    if wrong:
        raise ValueError(f"unusable {', '.join(wrong)}")
    return summary


def _parse_labels(line: str, summary: dict) -> dict[int, Label]:
    """The second line of a file."""
    labels = {}
    for key, x, y, w, h in json.loads(line):
        if not _whole(key) or key >= summary["next_id"] or key in labels:
            raise ValueError(f"unusable label number {key}")
        if w is not None or h is not None:
            w, h = number(w, f"width of label {key}"), number(h, f"height of label {key}")
            if w <= 0 or h <= 0:
                raise ValueError(f"label {key} has no size")
        x, y = number(x, f"position of label {key}"), number(y, f"position of label {key}")
        labels[key] = Label(x, y, w, h)
    if len(labels) != summary["labels"]:
        raise ValueError(f"{len(labels)} labels, but {summary['labels']} were saved")
    return labels


class Store:
    """The corrections of one label set."""

    def __init__(self, folder: Path):
        self.folder = folder
        self._seen: dict[str, tuple[int, int] | None] = {}  # file state when last read or saved

    def path(self, name: str) -> Path:
        """The corrections file of the frame called ``name``, whether or not it exists."""
        return self.folder / "frames" / f"{name}.jsonl"

    def names(self) -> list[str]:
        """The frames that have corrections, whether or not the set has such a frame."""
        return sorted(path.stem for path in (self.folder / "frames").glob("*.jsonl"))

    def seen(self, name: str) -> tuple[int, int] | None:
        """How a frame's file looked when it was last read or saved, ``None`` if there was none."""
        return self._seen.get(name)

    def _state(self, name: str) -> tuple[int, int] | None:
        try:
            stat = self.path(name).stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def summary(self, name: str) -> dict | None:
        """The first line of a frame's file, or ``None`` if the frame has no corrections."""
        try:
            with open(self.path(name), encoding="utf-8") as file:
                return _parse_summary(file.readline())
        except FileNotFoundError:
            return None
        except DAMAGE as exc:
            raise FrameError(f"The corrections {self.path(name)} can't be read: {exc}") from exc

    def load(self, name: str) -> Saved | None:
        """A frame's corrections, or ``None`` if it has none."""
        path = self.path(name)
        state = self._state(name)
        self._seen[name] = state
        if state is None:
            return None
        try:
            first, second = path.read_text(encoding="utf-8").splitlines()
            summary = _parse_summary(first)
            frame = Frame(
                size=tuple(summary["size"]),
                labels=_parse_labels(second, summary),
                next_id=summary["next_id"],
                reviewed=summary["reviewed"],
                judgements=summary["judgements"],
            )
        except DAMAGE as exc:
            raise FrameError(f"The corrections {path} can't be read: {exc}") from exc
        return Saved(frame, summary["source"], summary.get("picture"))

    def save(self, name: str, frame: Frame, source: str | None, picture: str, edited: bool) -> None:
        """Save a frame at once. Refused if another copy of the tool saved it meanwhile."""
        if self._state(name) != self._seen.get(name):
            raise ConflictError("Another copy of the particle labeler has changed this frame.")
        summary = {
            "format": FORMAT,
            "size": list(frame.size),
            "source": source,
            "picture": picture,
            "labels": len(frame.labels),
            "next_id": frame.next_id,
            "reviewed": frame.reviewed,
            "edited": edited,
            "judgements": frame.judgements,
        }
        rows = [[key, label.x, label.y, label.w, label.h] for key, label in frame.labels.items()]
        text = json.dumps(summary) + "\n" + json.dumps(rows, separators=(",", ":")) + "\n"
        atomic_write(self.path(name), text.encode("utf-8"))
        self._seen[name] = self._state(name)

    def set_aside(self, name: str) -> Path:
        """Move a frame's corrections to the backups folder and return where they went."""
        path = self.path(name)
        backup = self.folder / "backups" / f"{name}.{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        backup.parent.mkdir(parents=True, exist_ok=True)
        number = 1
        while backup.exists():
            backup = backup.with_name(
                f"{path.stem}.{time.strftime('%Y%m%d-%H%M%S')}-{number}.jsonl"
            )
            number += 1
        path.rename(backup)
        self._seen[name] = None
        return backup
