"""Independent frames with labels and metadata the detectors' training code reads (U8).

One run writes, under ``<output_dir>/synthetic/<run>/``:

- ``images/synthetic-<run>_frame_<i>.png`` plus ``annotations.json``: the merged-COCO
  layout of ``data/2um-coco-merged``, so ``rf-detr/dataset.py``'s ``split_by_experiment``
  selects these frames when ``synthetic-<run>`` is in an experiment list;
- ``synthetic-<run>_dataset/{images,labels}/frame_<i>.{png,txt}``: the per-video YOLO
  layout ``data-setup/yolo_split.py`` discovers and splits by the same substring;
- ``metadata/frame_<i>.json``: frame parameters and every bead's id, position, depth,
  visibility, class and whether it is labeled.

Labeling policy (R19): a bead is labeled when its centre is inside the frame and its
visibility is at or above ``labels.visibility_threshold``. Boxes are ``labels.box_px``
squares on the true centre, unclipped at the frame edge, as in the real labels.

Every frame has its own seed (from the config seed, the run name and the frame index), so
runs with different names hold different frames. A rerun regenerates identical frames, and skips
any whose image, label and metadata files already exist.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from synthetic_data.compose import (
    CLASSES,
    Frame,
    real_bright_targets,
    render_frame,
    typical_light_ring,
)
from synthetic_data.config import ConfigError, get, resolve_path
from synthetic_data.files import atomic_write_text, file_identity, fingerprint, run_entropy
from synthetic_data.geometry import current_scenes, lammps_dumps, random_scene
from synthetic_data.labels import coco_box, coco_document, yolo_label_text
from synthetic_data.library import Library, LibrarySpec


def run_dir(cfg: dict, run: str) -> Path:
    return resolve_path(cfg, "output_dir") / "synthetic" / run


def experiment_name(run: str) -> str:
    return f"synthetic-{run}"


def frame_rng(cfg: dict, run: str, frame_index: int) -> np.random.Generator:
    entropy = [get(cfg, "seed"), run_entropy(run), frame_index]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def uses_lammps(cfg: dict) -> bool:
    return get(cfg, "geometry.source") in ("lammps", "both")


def labeled_mask(cfg: dict, beads: dict) -> np.ndarray:
    threshold = get(cfg, "labels.visibility_threshold")
    return np.asarray(beads["in_frame"], bool) & (np.asarray(beads["visibility"]) >= threshold)


def frame_paths(out: Path, run: str, i: int) -> dict[str, Path]:
    yolo = out / f"{experiment_name(run)}_dataset"
    return {
        "coco_image": out / "images" / f"{experiment_name(run)}_frame_{i:05d}.png",
        "yolo_image": yolo / "images" / f"frame_{i:05d}.png",
        "yolo_label": yolo / "labels" / f"frame_{i:05d}.txt",
        "metadata": out / "metadata" / f"frame_{i:05d}.json",
    }


# Config sections that shape a run's frames or labels (paths, pilot, measure and sequence
# settings don't).
FRAME_SECTIONS = (
    "scale",
    "frame",
    "optics",
    "labels",
    "library",
    "compose",
    "geometry",
    "appearance",
    "lammps",
    "seed",
)


def run_fingerprint(cfg: dict) -> str:
    """Hash of everything a run's frames depend on: the frame-shaping config sections, the
    library file, the real bright-bead targets the composition fits, and the LAMMPS dumps."""
    try:
        targets = real_bright_targets(cfg)
        bright = {
            "spot_offset_px": targets.spot_offset_px,
            "centre_contrast": targets.centre_contrast,
            "profile": targets.profile.round(6).tolist(),
            "light_ring_max": targets.light_ring_max,
            "typical_light_ring": [a.tolist() for a in typical_light_ring(cfg)],
        }
    except ConfigError:
        bright = None
    return fingerprint(
        {
            "config": {k: cfg[k] for k in FRAME_SECTIONS},
            "library": file_identity(resolve_path(cfg, "library.file")),
            "bright_targets": bright,
            "dumps": [file_identity(d) for d in lammps_dumps(cfg)] if uses_lammps(cfg) else [],
        }
    )


def check_run(cfg: dict, out: Path, run: str, n_frames: int) -> None:
    """Refuse to add to a run made from different inputs, or one holding frames beyond
    ``n_frames``: either would mix stale frames or labels into the training set."""
    record = out / "run.json"
    current = run_fingerprint(cfg)
    has_frames = any((out / "metadata").glob("frame_*.json"))
    if record.exists() and has_frames:
        previous = json.loads(record.read_text())["fingerprint"]
        if previous != current:
            raise ConfigError(
                f"run '{run}' at {out} was generated from a different config, library, "
                "calibration or LAMMPS scenes; use a new run name or delete that directory"
            )
    extra = sorted(
        int(p.stem.split("_")[-1])
        for p in (out / "metadata").glob("frame_*.json")
        if int(p.stem.split("_")[-1]) >= n_frames
    )
    if extra:
        raise ConfigError(
            f"run '{run}' at {out} already holds {len(extra)} frames beyond {n_frames} "
            f"(from frame {extra[0]}); use a new run name or delete that directory"
        )
    atomic_write_text(record, json.dumps({"fingerprint": current}))


def write_frame(cfg: dict, frame: Frame, out: Path, run: str, i: int) -> None:
    paths = frame_paths(out, run, i)
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(paths["coco_image"]), frame.png):
        raise OSError(f"could not write {paths['coco_image']}")
    # The YOLO copy is a hard link when possible, so both layouts cost one file.
    if paths["yolo_image"].exists():
        paths["yolo_image"].unlink()
    try:
        os.link(paths["coco_image"], paths["yolo_image"])
    except OSError:
        if not cv2.imwrite(str(paths["yolo_image"]), frame.png):
            raise OSError(f"could not write {paths['yolo_image']}")
    labeled = labeled_mask(cfg, frame.beads)
    w, h = get(cfg, "frame.width_px"), get(cfg, "frame.height_px")
    box = get(cfg, "labels.box_px")
    centres = zip(frame.beads["x"][labeled], frame.beads["y"][labeled])
    atomic_write_text(
        paths["yolo_label"], yolo_label_text([(x, y, box, box) for x, y in centres], w, h)
    )
    beads = []
    for k in range(len(frame.beads["id"])):
        beads.append(
            {
                "id": int(frame.beads["id"][k]),
                "x": round(float(frame.beads["x"][k]), 3),
                "y": round(float(frame.beads["y"][k]), 3),
                "depth_um": round(float(frame.beads["depth_um"][k]), 4),
                "visibility": round(float(frame.beads["visibility"][k]), 3),
                "class": str(frame.beads["class"][k]),
                "in_frame": bool(frame.beads["in_frame"][k]),
                "near_edge": bool(frame.beads["near_edge"][k]),
                "labeled": bool(labeled[k]),
            }
        )
    meta = {
        "frame": i,
        "file_name": paths["coco_image"].name,
        "width": w,
        "height": h,
        "params": {k: v for k, v in frame.params.__dict__.items()},
        "beads": beads,
    }
    # Metadata last, written atomically: its presence marks the frame complete.
    atomic_write_text(paths["metadata"], json.dumps(meta))


def frame_done(out: Path, run: str, i: int) -> bool:
    return all(p.exists() for p in frame_paths(out, run, i).values())


_WORKER: dict = {}


def _init_worker(cfg: dict) -> None:
    _WORKER["cfg"] = cfg
    _WORKER["library"] = load_library(cfg)


def check_inputs(cfg: dict) -> None:
    """Raise for a missing or outdated library, calibration file or LAMMPS scene. Quick, so
    a run can stop before it writes anything or starts workers."""
    Library.read_spec(resolve_path(cfg, "library.file"), expected=LibrarySpec.from_config(cfg))
    real_bright_targets(cfg)
    typical_light_ring(cfg)
    if uses_lammps(cfg):
        current_scenes(cfg)


def load_library(cfg: dict) -> Library:
    """The configured library, prepared for composition (``Library.prepared``)."""
    library = Library.load(resolve_path(cfg, "library.file"), expected=LibrarySpec.from_config(cfg))
    return library.prepared(get(cfg, "optics.aberration_blur_px"), typical_light_ring(cfg))


def generate_one(cfg: dict, library: Library, out: Path, run: str, i: int) -> None:
    rng = frame_rng(cfg, run, i)
    margin = library.spec.crop_px / 2
    scene = random_scene(cfg, rng, margin)
    write_frame(cfg, render_frame(cfg, library, scene, rng), out, run, i)


def _worker_generate(args: tuple[str, int, str]) -> int:
    out, i, run = args
    generate_one(_WORKER["cfg"], _WORKER["library"], Path(out), run, i)
    return i


def write_annotations(cfg: dict, out: Path, run: str, frames: range) -> Path:
    """Assemble ``annotations.json`` from per-frame metadata (image id = frame + 1)."""
    box = get(cfg, "labels.box_px")
    images, boxes = [], []
    for i in frames:
        meta = json.loads(frame_paths(out, run, i)["metadata"].read_text())
        images.append(
            {
                "id": i + 1,
                "file_name": meta["file_name"],
                "width": meta["width"],
                "height": meta["height"],
            }
        )
        boxes.append([coco_box(b["x"], b["y"], box) for b in meta["beads"] if b["labeled"]])
    coco = coco_document(f"synthetic brightfield run {run}", images, boxes)
    path = out / "annotations.json"
    atomic_write_text(path, json.dumps(coco))
    return path


def measured_class_shares(out: Path, run: str, frames: range) -> dict[str, float]:
    """Share of each appearance class among the run's in-frame beads, as measured in the
    finished frames. It differs from ``compose.class_mix``, the shares beads are drawn at:
    in dense scenes neighbours' light changes how a faint bead looks."""
    counts = dict.fromkeys(CLASSES, 0)
    for i in frames:
        meta = json.loads(frame_paths(out, run, i)["metadata"].read_text())
        for bead in meta["beads"]:
            counts[bead["class"]] += bead["in_frame"]
    total = max(sum(counts.values()), 1)
    return {c: n / total for c, n in counts.items()}


def export_run(
    cfg: dict, run: str, n_frames: int, workers: int = 1, library: Library | None = None, log=print
) -> Path:
    """Generate ``n_frames`` frames (skipping finished ones) and write the COCO file.

    Rerunning resumes a crashed or shorter run; ``check_run`` refuses runs from other inputs.
    """
    out = run_dir(cfg, run)
    if library is None:
        check_inputs(cfg)
    check_run(cfg, out, run, n_frames)
    todo = [i for i in range(n_frames) if not frame_done(out, run, i)]
    log(f"{run}: {n_frames - len(todo)} frames already done, {len(todo)} to render")
    if workers <= 1 or len(todo) <= 1:
        library = load_library(cfg) if library is None else library
        for i in todo:
            generate_one(cfg, library, out, run, i)
    else:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            workers, mp_context=context, initializer=_init_worker, initargs=(cfg,)
        ) as pool:
            for done, i in enumerate(
                pool.map(_worker_generate, [(str(out), i, run) for i in todo])
            ):
                if done % 25 == 0:
                    log(f"  frame {i} done ({done + 1}/{len(todo)})")
    path = write_annotations(cfg, out, run, range(n_frames))
    shares = measured_class_shares(out, run, range(n_frames))
    mix = get(cfg, "compose.class_mix")
    log(
        f"{run}: beads as measured in the frames (as drawn): "
        + ", ".join(f"{c} {shares[c]:.2%} ({mix.get(c, 0):.2%})" for c in CLASSES)
    )
    return path
