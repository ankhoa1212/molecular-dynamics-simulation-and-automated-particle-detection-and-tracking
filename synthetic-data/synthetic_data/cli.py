"""Command-line entry point: ``uv run python -m synthetic_data.cli <command> [options]``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from synthetic_data.config import DEFAULT_CONFIG, ConfigError, get, load_config, resolve_path
from synthetic_data.files import atomic_write_text
from synthetic_data.realdata import ExcludedVideoError


def _cmd_check_config(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    shown = {k: v for k, v in cfg.items() if not k.startswith("_")}
    print(json.dumps(shown, indent=2))
    return 0


def _cmd_lammps_scenes(args: argparse.Namespace) -> int:
    from synthetic_data.lammps_runs import plan_scene, run_scene

    cfg = load_config(args.config)
    fractions = args.area_fractions or cfg["lammps"]["area_fractions"]
    out_dir = resolve_path(cfg, "output_dir") / "lammps"
    for fraction in fractions:
        name = f"scene_phi{fraction:.2f}_seed{args.seed}"
        run = plan_scene(cfg, fraction, seed=args.seed, frames=args.frames, name=name)
        print(f"{name}: {run.n_beads} beads, {run.dump_every} steps per frame", flush=True)
        print(f"  -> {run_scene(cfg, run, out_dir, ranks=args.ranks)}", flush=True)
    return 0


def _cmd_measure(args: argparse.Namespace) -> int:
    from synthetic_data.measure import run_measurements, write_calibration

    cfg = load_config(args.config)
    if args.frames_per_video:
        cfg["measure"]["frames_per_video"] = args.frames_per_video
    record = run_measurements(cfg, experiments=args.experiments)
    out = resolve_path(cfg, "measure.calibration_file") if args.out is None else Path(args.out)
    write_calibration(record, out)
    print(f"wrote {out}")
    return 0


def _cmd_build_library(args: argparse.Namespace) -> int:
    import time

    from synthetic_data.library import Library, LibrarySpec, build, tilt_grid

    cfg = load_config(args.config)
    spec = LibrarySpec.from_config(cfg)
    out = resolve_path(cfg, "library.file")
    print(f"{len(tilt_grid(spec))} directions x {len(spec.wavelengths_um)} wavelengths -> {out}")
    start = time.time()
    images = build(spec, log=lambda m: print(f"[{time.time() - start:7.0f}s] {m}", flush=True))
    Library(spec, images).save(out)
    print(f"done in {time.time() - start:.0f}s")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from synthetic_data.export import export_run

    cfg = load_config(args.config)
    path = export_run(cfg, args.run, args.frames, workers=args.workers)
    print(f"wrote {path}")
    return 0


def _progress(message: str) -> None:
    """Progress from library calls: stderr, so a command's stdout stays JSON only."""
    print(message, file=sys.stderr)


def _cmd_pilot_calibrate(args: argparse.Namespace) -> int:
    from synthetic_data.measure import update_calibration
    from synthetic_data.pilot import calibrate_threshold

    cfg = load_config(args.config)
    result = calibrate_threshold(cfg, log=_progress)
    path = resolve_path(cfg, "measure.calibration_file")
    update_calibration(path, "visibility_threshold", result)
    print(json.dumps(result, indent=2))  # stdout holds only JSON; notes go to stderr
    if result["identified"]:
        print(f"recorded in {path}; set labels.visibility_threshold to use it", file=sys.stderr)
    else:
        print(
            f"recorded in {path}; the crops don't constrain the threshold (every value in "
            f"{result['equally_good_range']} fits); keep the configured stand-in",
            file=sys.stderr,
        )
    return 0


def _cmd_pilot_build(args: argparse.Namespace) -> int:
    from synthetic_data.pilot import build_groups

    cfg = load_config(args.config)
    threshold = cfg["labels"]["visibility_threshold"]
    run = None if args.no_synthetic else cfg["pilot"]["synthetic_run"]
    counts = build_groups(cfg, threshold, run, workers=args.workers, log=_progress)
    print(json.dumps(counts, indent=2))
    return 0


def _cmd_pilot_score(args: argparse.Namespace) -> int:
    import pandas as pd

    from synthetic_data.pilot import (
        EVALUATION_SET,
        pilot_dir,
        prediction_files,
        score_against_verified,
        verdict,
        verified_tile_load,
    )

    cfg = load_config(args.config)
    results: dict[str, list[dict]] = {}
    for group, seed, csv in prediction_files(Path(args.predictions)):
        scored = score_against_verified(cfg, pd.read_csv(csv), EVALUATION_SET, log=_progress)
        results.setdefault(group, []).append({"file": csv.name, "seed": seed, **scored})
    tiles = verified_tile_load(
        cfg, args.tile_size, args.tile_overlap, args.max_detections, log=_progress
    )
    report = {"tiles": tiles, "runs": results}
    if all(g in results for g in ("A", "L", "S")):
        report["verdict"] = verdict(results, tiles)
    else:
        print(f"no verdict: it needs groups A, L and S, got {sorted(results)}", file=sys.stderr)
    out = pilot_dir(cfg) / "verdict.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))  # stdout holds only JSON
    print(f"wrote {out}", file=sys.stderr)
    return 0


def _cmd_label_coverage(args: argparse.Namespace) -> int:
    from synthetic_data.label_coverage import markdown_table, run_coverage

    cfg = load_config(args.config)
    out = resolve_path(cfg, "output_dir") / "label_coverage"
    summary = run_coverage(cfg, args.frames_per_video, out)
    print(markdown_table(summary))
    print(f"labels with no bead under them: {summary.attrs['unmatched_labels']}; wrote {out}")
    return 0


def _cmd_sequence(args: argparse.Namespace) -> int:
    from synthetic_data.export import load_library
    from synthetic_data.sequence import write_sequence

    cfg = load_config(args.config)
    out = write_sequence(
        cfg, load_library(cfg), args.run, args.frames, Path(args.dump) if args.dump else None
    )
    print(f"wrote {out}")
    return 0


def _cmd_realism(args: argparse.Namespace) -> int:
    from synthetic_data.export import load_library
    from synthetic_data.realism import run_report

    cfg = load_config(args.config)
    path = run_report(
        cfg,
        load_library(cfg),
        seeds=args.seeds,
        frames_per_seed=args.frames,
        real_per_video=args.real_per_video,
        old_dump=Path(args.old_renderer_dump) if args.old_renderer_dump else None,
    )
    print(path.read_text())
    return 0


def _cmd_fit_appearance(args: argparse.Namespace) -> int:
    from synthetic_data.appearance import AppearanceRule
    from synthetic_data.compose import clip_caps, real_bright_targets, typical_light_ring
    from synthetic_data.library import Library, LibrarySpec
    from synthetic_data.realism import fit_appearance

    cfg = load_config(args.config)
    library = Library.load(resolve_path(cfg, "library.file"), expected=LibrarySpec.from_config(cfg))
    rows = fit_appearance(
        library,
        args.blurs,
        args.condenser_nas or list(library.spec.condenser_nas),
        AppearanceRule.from_config(cfg),
        get(cfg, "compose.max_centre_contrast"),
        real_bright_targets(cfg),
        clip_caps(cfg),
        args.top,
        typical_light_ring(cfg),
    )
    for row in rows:
        print(json.dumps(row))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="synthetic_data", description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="generator config YAML")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-config", help="validate the config and print it").set_defaults(
        func=_cmd_check_config
    )

    scenes = sub.add_parser("lammps-scenes", help="simulate bead positions for real-size scenes")
    scenes.add_argument("--area-fractions", type=float, nargs="+", help="default: config")
    scenes.add_argument("--frames", type=int, default=300, help="camera frames per run")
    scenes.add_argument("--seed", type=int, default=1)
    scenes.add_argument("--ranks", type=int, default=1, help="MPI ranks (mpirun -np)")
    scenes.set_defaults(func=_cmd_lammps_scenes)

    sub.add_parser("build-library", help="build the partially coherent bead library").set_defaults(
        func=_cmd_build_library
    )

    generate = sub.add_parser("generate", help="render independent labeled frames")
    generate.add_argument("--run", required=True, help="run name; frames are synthetic-<run>_*")
    generate.add_argument("--frames", type=int, required=True)
    generate.add_argument("--workers", type=int, default=1)
    generate.set_defaults(func=_cmd_generate)

    sub.add_parser(
        "pilot-calibrate", help="set the visibility threshold from the verified 80%% crops"
    ).set_defaults(func=_cmd_pilot_calibrate)
    pbuild = sub.add_parser("pilot-build", help="write pilot groups R, A, L, S")
    pbuild.add_argument("--workers", type=int, default=1)
    pbuild.add_argument(
        "--no-synthetic",
        action="store_true",
        help="skip group S (refused while an earlier group S exists)",
    )
    pbuild.set_defaults(func=_cmd_pilot_build)
    pscore = sub.add_parser("pilot-score", help="score predictions on the verified frames")
    pscore.add_argument(
        "--predictions", required=True, help="dir of <group>_seed<k>.csv files (frame,x,y)"
    )
    # Required, not defaulted: tracks.csv doesn't record the tiling, and scores from overfull
    # tiles look like any others.
    pscore.add_argument(
        "--tile-size",
        type=int,
        required=True,
        help="tile edge (px) the predictions were made with; the frame width if untiled",
    )
    pscore.add_argument("--tile-overlap", type=int, default=100, help="as track.py's default")
    pscore.add_argument(
        "--max-detections", type=int, default=300, help="most beads per tile (RF-DETR: 300)"
    )
    pscore.set_defaults(func=_cmd_pilot_score)

    coverage = sub.add_parser("label-coverage", help="LodeSTAR label coverage per class")
    coverage.add_argument("--frames-per-video", type=int, default=6)
    coverage.set_defaults(func=_cmd_label_coverage)

    seq = sub.add_parser("sequence", help="render a tracked sequence with ground truth")
    seq.add_argument("--run", required=True)
    seq.add_argument("--frames", type=int, required=True)
    seq.add_argument("--dump", help="LAMMPS dump (default: a random lammps-scenes dump)")
    seq.set_defaults(func=_cmd_sequence)

    realism = sub.add_parser("realism-report", help="compare generated frames with real ones")
    realism.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    realism.add_argument("--frames", type=int, default=4, help="frames per seed")
    realism.add_argument("--real-per-video", type=int, default=2)
    realism.add_argument(
        "--old-renderer-dump", help="LAMMPS dump for the verification/ renderer comparison"
    )
    realism.set_defaults(func=_cmd_realism)

    fit = sub.add_parser(
        "fit-appearance",
        help="rank blur and condenser NA by how well the fitted bead mix matches real beads",
    )
    fit.add_argument("--blurs", type=float, nargs="+", default=[3, 4, 5, 6, 7])
    fit.add_argument("--condenser-nas", type=float, nargs="+", help="default: library grid")
    fit.add_argument("--top", type=int, default=15)
    fit.set_defaults(func=_cmd_fit_appearance)

    measure = sub.add_parser("measure", help="label-free statistics of the real videos")
    measure.add_argument("--experiments", nargs="+", help="default: train + val, minus excluded")
    measure.add_argument("--frames-per-video", type=int)
    measure.add_argument("--out", help="default: config measure.calibration_file")
    measure.set_defaults(func=_cmd_measure)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a command. Input problems (bad config, missing inputs, a refused video) exit 2
    with a one-line message; anything else is a bug and keeps its traceback."""
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, ExcludedVideoError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
