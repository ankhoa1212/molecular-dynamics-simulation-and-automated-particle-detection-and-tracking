"""Command line: open the tool in the browser, or export corrected labels."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from particle_labeler.errors import LabelerError
from particle_labeler.export import export
from particle_labeler.server import start
from particle_labeler.sets import CONFIG, Registry

DEFAULT_PORT = 8765


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="particle-labeler", description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG, help="label sets file")
    commands = parser.add_subparsers(dest="command", required=True)

    opening = commands.add_parser("open", help="open the tool in the browser")
    opening.add_argument(
        "path", type=Path, nargs="?", help="a folder of images or a TIFF video to open"
    )
    opening.add_argument("--port", type=int, default=DEFAULT_PORT)
    opening.add_argument("--no-browser", action="store_true", help="only print the address")

    exporting = commands.add_parser(
        "export", help="write corrected labels to a new folder", description=export.__doc__
    )
    exporting.add_argument("kind", choices=["training", "csv"])
    exporting.add_argument("out", type=Path, help="a folder that doesn't exist yet")
    exporting.add_argument(
        "sets",
        nargs="*",
        help="set ids or paths; without any, every training set, or every verified set for csv",
    )

    commands.add_parser("sets", help="list the label sets and their ids")
    return parser


def _open_browser(address: str) -> None:
    # In WSL the browser is a Windows program, which Python's own launcher doesn't find.
    explorer = shutil.which("explorer.exe")
    if explorer:
        subprocess.run([explorer, address], check=False, stderr=subprocess.DEVNULL)
    else:
        webbrowser.open(address)


def _open(registry: Registry, args) -> None:
    opened = registry.add_path(args.path).id if args.path else ""
    server = start(registry, args.port)
    address = f"http://localhost:{server.server_port}/" + (f"#{opened}" if opened else "")
    print(f"Particle labeler: {address}\nEvery edit is saved at once. Press Ctrl+C here to close.")
    sys.stdout.flush()
    if not args.no_browser:
        threading.Thread(target=_open_browser, args=(address,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nClosed.")
    finally:
        server.server_close()


def _export(registry: Registry, args) -> None:
    if args.sets:
        specs = [registry.specs.get(name) or registry.add_path(Path(name)) for name in args.sets]
    else:
        kind = "training" if args.kind == "training" else "verified"
        specs = [spec for spec in registry.specs.values() if spec.kind == kind]
        if args.kind == "training":
            for spec in specs:
                if spec.testing_only:
                    print(f"{spec.id}: left out, because this video is for testing only")
            specs = [spec for spec in specs if not spec.testing_only]
    counts = export(specs, args.out, args.kind, keep_out=registry.training_roots)
    for name, count in counts.items():
        print(f"{name}: {count}")
    out = args.out.expanduser().resolve()
    print(f"\nWrote {out}")
    if args.kind == "training":
        print(
            "Next, from data-setup/, build the two training sets:\n"
            f'  uv run python yolo_split.py --input "{out}" --output "{out}-yolo"\n'
            f'  uv run python yolo_to_coco.py --input "{out}" --output "{out}-coco"'
        )


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return its exit code."""
    argv = sys.argv[1:] if argv is None else argv
    args = _parser().parse_args(argv or ["open"])
    try:
        registry = Registry(args.config)
        if args.command == "open":
            _open(registry, args)
        elif args.command == "export":
            _export(registry, args)
        else:
            for spec in registry.specs.values():
                print(f"{spec.id}  ({spec.kind})  {spec.name}")
        if args.command != "open":  # the page says it itself
            for folder in registry.unused_corrections():
                note = f"Note: {folder} holds corrections that belong to no set here."
                print(note, file=sys.stderr)
    except (LabelerError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
