"""Build corrected label sets in a new folder. Sources and corrections are only read."""

from __future__ import annotations

import csv
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from particle_labeler.crops import as_8_bit
from particle_labeler.errors import LabelerError, FrameError
from particle_labeler.frames import FolderFrames
from particle_labeler.labels import Frame, nearest
from particle_labeler.points import place
from particle_labeler.session import Loaded, Session, listed
from particle_labeler.sets import DATASET_SUFFIX, SetSpec
from particle_labeler.sources import BOX_COLUMNS, CENTRE_COLUMNS


@dataclass
class Counts:
    """What went into one exported set."""

    reviewed: int = 0
    edited: int = 0  # edited, but not marked as done
    untouched: int = 0
    left_out: int = 0
    labels: int = 0
    own_size: int = 0  # labels whose size isn't the set's default

    def __str__(self) -> str:
        text = (
            f"{self.reviewed} frames done, {self.edited} edited only, "
            f"{self.untouched} untouched, {self.left_out} left out; "
            f"{self.labels} labels, {self.own_size} with their own size"
        )
        return text


class ExportError(LabelerError):
    """An export that must not or can't be made."""


def export(
    specs: list[SetSpec], out: Path, kind: str, keep_out: Iterable[Path] = ()
) -> dict[str, Counts]:
    """Write ``specs`` to the new folder ``out`` as a "training" set or as "csv" files.

    The folder appears only once it is complete, so a failed export leaves nothing behind. It may
    not be inside any of the ``keep_out`` folders.
    """
    out = out.expanduser().resolve()
    _check_target(specs, out, keep_out)
    if not specs:
        raise ExportError("There is nothing to export.")
    if kind == "training":
        verified = [spec.id for spec in specs if spec.testing_only]
        if verified:
            raise ExportError(
                f"{', '.join(verified)}: this video is human-verified. Such videos are for testing "
                "only and can't become training data. Export the verified set as csv."
            )
    write = _write_dataset if kind == "training" else _write_csv
    partial = out.with_name(f"{out.name}.partial")
    if partial.exists():
        raise ExportError(f"{partial} is left from an export that stopped. Delete it first.")
    partial.mkdir(parents=True)
    try:
        counts = {spec.id: write(Session(spec), partial) for spec in specs}
        if out.exists():
            out.rmdir()  # empty, as checked above
        partial.rename(out)
    except BaseException:
        shutil.rmtree(partial)  # holds only links and files written by this call
        raise
    return counts


def _check_target(specs: list[SetSpec], out: Path, keep_out: Iterable[Path]) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ExportError(f"{out} already holds something. Choose a new folder.")
    used = [*keep_out]
    for spec in specs:
        used.append(spec.corrections)
        if spec.images:
            # images/ and labels/ are read together, so their shared folder is off limits too.
            used.append(spec.images.parent if spec.images.name == "images" else spec.images)
        if spec.video:
            used.append(Path(spec.video).parent)
        if spec.labels:
            used.append(Path(spec.labels).parent)
    for folder in used:
        if out.is_relative_to(folder.resolve()):
            raise ExportError(f"{out} is inside {folder}, which holds labels already in use.")


def _frames(session: Session, counts: Counts):
    """(index, name, loaded frame) of every frame to export."""
    unmatched = session.unmatched()
    if unmatched:
        raise ExportError(
            f"Stopped at {session.spec.name}: {listed(unmatched)} in {session.store.folder} "
            "were corrected, but the set has no such frames here. Get the missing pictures, or "
            "move those files away."
        )
    for index in range(len(session.set.frames)):
        name = session.set.frames.name(index)
        try:
            loaded = session.load(index)
        except FrameError as exc:
            raise ExportError(f"Stopped at {session.spec.name}, {name}: {exc}") from exc
        # Without a finished source, a frame's missing beads would teach a detector to miss them.
        # A frame of a labelled set that has no label file is in the same position.
        if not loaded.frame.reviewed and loaded.fingerprint is None:
            counts.left_out += 1
            continue
        if loaded.frame.reviewed:
            counts.reviewed += 1
        elif loaded.is_edited():
            counts.edited += 1
        else:
            counts.untouched += 1
        box = session.spec.box_size
        for label in loaded.frame.labels.values():
            counts.labels += 1
            # Text label files round sizes, so a hundredth of a pixel isn't a difference.
            own = label.w is not None and max(abs(label.w - box), abs(label.h - box)) > 0.01
            counts.own_size += own
        yield index, name, loaded


def yolo_text(frame: Frame, box_size: float) -> str:
    """A frame's labels as YOLO text, exact to about a millionth of a pixel."""
    width, height = frame.size
    return "".join(
        f"0 {b.x / width:.10f} {b.y / height:.10f} "
        f"{(b.w or box_size) / width:.10f} {(b.h or box_size) / height:.10f}\n"
        for b in frame.labels.values()
    )


def _write_dataset(session: Session, out: Path) -> Counts:
    """``<video>_dataset/images`` and ``labels``, which both converters in data-setup/ read."""
    counts = Counts()
    folder = out / f"{session.spec.video_name}{DATASET_SUFFIX}"
    if folder.exists():
        raise ExportError(f"Two sets would both be exported as {folder.name}.")
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir()
    frames = session.set.frames
    for index, name, loaded in _frames(session, counts):
        if isinstance(frames, FolderFrames):
            image = frames.path(index)
            (folder / "images" / image.name).symlink_to(image.resolve())
        else:
            pixels = as_8_bit(frames.read(index))
            Image.fromarray(pixels).save(folder / "images" / f"{name}.png")
        target = folder / "labels" / f"{name}.txt"
        if loaded.fingerprint is not None and not loaded.is_edited():
            shutil.copyfile(session.set.labels.path(name), target)
        else:
            target.write_text(yolo_text(loaded.frame, session.spec.box_size), encoding="utf-8")
    if not counts.reviewed + counts.edited + counts.untouched:
        raise ExportError(f"{session.spec.name} has no frames marked as done yet.")
    return counts


def _number(value: float) -> str:
    return repr(value).removesuffix(".0")


def _write_csv(session: Session, out: Path) -> Counts:
    """One CSV with the source file's columns. Doubtful beads are marked "unsure"."""
    counts = Counts()
    spec = session.spec
    boxes = getattr(session.set.labels, "has_boxes", True)
    # Frames of an image folder are found by name, because adding an image shifts the numbers.
    named = isinstance(session.set.frames, FolderFrames)
    columns = list(BOX_COLUMNS if boxes else CENTRE_COLUMNS)
    columns += ["image"] * named + ["judgement"] * (spec.points is not None)
    with open(out / f"{spec.id}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        for index, name, loaded in _frames(session, counts):
            unsure = _unsure(session, loaded)
            for key, b in loaded.frame.labels.items():
                row = [index, _number(b.x), _number(b.y)]
                if boxes:
                    w, h = b.w or spec.box_size, b.h or spec.box_size
                    row += [_number(v) for v in (b.x - w / 2, b.y - h / 2, w, h)]
                row += [name] * named
                row += ["unsure" if key in unsure else ""] * (spec.points is not None)
                writer.writerow(row)
    return counts


def _unsure(session: Session, loaded: Loaded) -> set[int]:
    """The labels that were judged "unsure", found even if the list of points is missing here."""
    found = set()
    for point, judgement in loaded.frame.judgements.items():
        if judgement == "unsure":
            found.add(nearest(loaded.frame, *place(point), session.spec.same_bead))
    return found - {None}
