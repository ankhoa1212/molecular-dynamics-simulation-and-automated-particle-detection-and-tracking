"""The label sets on offer, each pairing frames with the labels that belong to them."""

from __future__ import annotations

import fnmatch
import glob
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from particle_labeler.errors import SetError
from particle_labeler.frames import VIDEO_SUFFIXES, FolderFrames, VideoFrames
from particle_labeler.sources import CsvLabels, NoLabels, YoloLabels

DATASET_SUFFIX = "_dataset"
CONFIG = Path(__file__).resolve().parent.parent / "label_sets.yaml"


@dataclass(frozen=True)
class SetSpec:
    """Where a set's files are. Nothing is opened until the set is."""

    id: str
    name: str
    kind: str  # "verified", "training" or "folder"
    box_size: float
    corrections: Path
    video: str | None = None
    images: Path | None = None
    labels: str | None = None
    check_every: int | None = None  # which frames to check; worked out from their number if None
    video_name: str | None = None  # names the exported dataset folder
    testing_only: bool = False  # a video that detectors are tested on, whichever labels it has here

    @property
    def folder(self) -> Path:
        """The folder that holds the set's video or images."""
        return Path(self.video).parent if self.video else self.images

    @property
    def same_particle(self) -> float:
        """Two positions this close, in pixels, mean the same particle."""
        return self.box_size / 4


@dataclass
class OpenSet:
    """A set that is open for labelling."""

    spec: SetSpec
    frames: VideoFrames | FolderFrames
    labels: YoloLabels | CsvLabels | NoLabels


def _matches(pattern: str) -> list[Path]:
    """The files that ``pattern`` names."""
    # A name can itself hold characters like [ ], so an exact match comes first.
    if Path(pattern).is_file():
        return [Path(pattern)]
    return [Path(p) for p in glob.glob(pattern) if Path(p).is_file()]


def _one_file(pattern: str, what: str) -> Path:
    found = _matches(pattern)
    if len(found) != 1:
        problem = "was not found" if not found else f"matches {len(found)} files"
        raise SetError(f"The {what} {pattern} {problem}.")
    return found[0]


def open_set(spec: SetSpec) -> OpenSet:
    """Open a set's frames and labels, checking that they fit together."""
    if spec.video:
        frames = VideoFrames(_one_file(spec.video, "video"))
    else:
        frames = FolderFrames(spec.images)
    if spec.labels is None:
        labels = NoLabels()
    elif spec.kind == "verified":
        path = _one_file(spec.labels, "label file")
        labels = CsvLabels(path, len(frames), frames.size(0), margin=spec.box_size)
    else:
        labels = YoloLabels(Path(spec.labels))
    return OpenSet(spec, frames, labels)


def problem_with(spec: SetSpec) -> str | None:
    """Why a set can't be offered, found without opening its files."""
    try:
        if spec.video:
            _one_file(spec.video, "video")
        elif not spec.images.is_dir():
            raise SetError(f"There is no image folder {spec.images}.")
        if spec.labels and spec.kind == "verified":
            _one_file(spec.labels, "label file")
    except SetError as exc:
        return str(exc)
    return None


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")


class Registry:
    """All sets, from the config file and from anything named on the command line."""

    def __init__(self, config: Path = CONFIG):
        self._base = config.resolve().parent
        try:
            settings = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
            self._corrections = self._path(settings["corrections_dir"])
            self._box_size = float(settings["box_size_px"])
            verified, training = settings.get("verified") or [], settings.get("training") or []
            testing = settings.get("testing") or []
            if not isinstance(testing, list) or not all(isinstance(name, str) for name in testing):
                raise ValueError("testing must be a list of video names")
            self._testing = [name for entry in verified for name in self._video_names(entry)]
            self._testing += testing
            self.training_roots = [self._path(root) for root in training]
            specs = [self._verified(entry) for entry in verified]
            for root in self.training_roots:
                specs += self._training(root)
        except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as exc:
            raise SetError(f"{config} can't be used: {type(exc).__name__}: {exc}") from exc
        if not self._box_size > 0:
            raise SetError(f"{config}: box_size_px must be above 0.")
        self.specs: dict[str, SetSpec] = {}
        for spec in specs:
            self._add(spec)

    def _path(self, text: str) -> Path:
        # The base has no links left in it, so dropping `..` can't change where this leads.
        return Path(os.path.normpath(self._base / text))

    def _add(self, spec: SetSpec) -> SetSpec:
        if spec.id in self.specs:
            folders = f"{self.specs[spec.id].folder} and {spec.folder}"
            raise SetError(f"Two label sets are called {spec.id}: {folders}. Rename one of them.")
        self.specs[spec.id] = spec
        return spec

    def _video_names(self, entry: dict) -> list[str]:
        """Patterns for the name of a verified video, and of the one it was cut from."""
        names = []
        for pattern in (entry["video"], entry.get("cut_from")):
            if pattern:
                pattern = str(self._path(pattern))
                # A video that isn't on this PC may still have its training images here.
                found = [glob.escape(path.stem) for path in _matches(pattern)]
                names += found or [Path(pattern).stem]
        return names

    def _for_testing(self, video: str) -> bool:
        return any(fnmatch.fnmatchcase(video, name) for name in self._testing)

    def unused_corrections(self) -> list[Path]:
        """Folders with corrected frames that belong to none of the sets on offer."""
        known = {spec.corrections for spec in self.specs.values()}
        found = {path.parent.parent for path in self._corrections.glob("*/frames/*.jsonl")}
        return sorted(found - known)

    def _verified(self, entry: dict) -> SetSpec:
        if _slug(entry["id"]) != entry["id"]:
            raise SetError(f"The id {entry['id']!r} may use only letters, digits and dashes.")
        step = entry.get("check_every")
        if step is not None and (not isinstance(step, int) or step < 1):
            raise SetError(f"{entry['id']}: check_every must be a whole number above 0.")
        return SetSpec(
            id=entry["id"],
            name=entry["name"],
            kind="verified",
            box_size=float(entry.get("box_size_px", self._box_size)),
            corrections=self._corrections / entry["id"],
            video=str(self._path(entry["video"])),
            labels=str(self._path(entry["labels"])),
            check_every=step,
            testing_only=True,
        )

    def _training(self, root: Path) -> list[SetSpec]:
        if not root.is_dir():
            # Listed with the reason, because a set that is simply missing goes unnoticed.
            ident = _slug(root.name)
            return [
                SetSpec(
                    id=ident,
                    name=root.name,
                    kind="training",
                    box_size=self._box_size,
                    corrections=self._corrections / ident,
                    images=root,
                )
            ]
        specs = []
        for folder in sorted(root.glob(f"**/*{DATASET_SUFFIX}")):
            if not (folder / "images").is_dir() or not (folder / "labels").is_dir():
                continue
            video = folder.name.removesuffix(DATASET_SUFFIX)
            # The microscope adds the same ending to every video, which only hides the name.
            short = re.sub(r"(_MMStack_Default)?(\.ome)?$", "", video)
            specs.append(
                SetSpec(
                    id=_slug(short),
                    name=short,
                    kind="training",
                    box_size=self._box_size,
                    corrections=self._corrections / _slug(short),
                    images=folder / "images",
                    labels=str(folder / "labels"),
                    video_name=video,
                    testing_only=self._for_testing(video),
                )
            )
        return specs

    def add_path(self, path: Path) -> SetSpec:
        """Offer a folder of images, or a video, that isn't in the config file."""
        path = path.expanduser().resolve()
        for spec in self.specs.values():
            if spec.images and path in (spec.images.resolve(), spec.images.resolve().parent):
                return spec
            if spec.video and path in [found.resolve() for found in _matches(spec.video)]:
                return spec
        if not path.exists():
            raise SetError(f"There is no {path}.")
        is_video = path.is_file()
        if is_video and path.suffix.lower() not in VIDEO_SUFFIXES:
            raise SetError(f"{path.name} is not a TIFF video or a folder of images.")
        if not is_video and (path / "images").is_dir():
            path = path / "images"
        named = path.parent if path.name == "images" else path
        name = named.stem if is_video else named.name
        # The hash keeps two folders with the same name apart.
        ident = f"{_slug(name)}-{hashlib.sha256(str(path).encode()).hexdigest()[:8]}"
        labels = None
        if not is_video:
            beside = path.parent / "labels" if path.name == "images" else path / "labels"
            labels = str(beside) if beside.is_dir() else None
        return self._add(
            SetSpec(
                id=ident,
                name=name,
                kind="folder",
                box_size=self._box_size,
                corrections=self._corrections / ident,
                video=glob.escape(str(path)) if is_video else None,
                images=None if is_video else path,
                labels=labels,
                video_name=name.removesuffix(DATASET_SUFFIX),
                testing_only=self._for_testing(name.removesuffix(DATASET_SUFFIX)),
            )
        )
