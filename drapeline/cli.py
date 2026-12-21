"""`drapeline run`: open a FashionCraft project, simulate until still, export, and exit with a code.

Exit codes:
  0  settled: still by the stated measure, no seam open past the limit
  2  not settled within --max-s (or seams still open past --max-open-mm)
  3  the window didn't come up (it exited, the project didn't load, another window is open)
  4  FashionCraft refused a step (the reason is in result.json and the log)
  5  the whole run passed --timeout and was stopped
Every run writes result.json in --out, whatever the code.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .settle import Settings, settle
from .window import LaunchError, Window

SETTLED, NOT_SETTLED, LAUNCH_FAILED, REFUSED, TIMED_OUT = 0, 2, 3, 4, 5


def default_app_dir() -> Path | None:
    value = os.environ.get("FASHIONCRAFT_DIR")
    return Path(value) if value else None


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="drapeline", description="Run FashionCraft drapes unattended.")
    p.add_argument("--version", action="version", version=f"drapeline {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="open a project, simulate until still, export")
    run.add_argument("project", nargs="?", type=Path, help="a FashionCraft project (.json or .fcraft); omit with --spec")
    run.add_argument("--fashioncraft", type=Path, default=default_app_dir(),
                     help="folder with fashioncraft and fashioncraft-cli (default: $FASHIONCRAFT_DIR)")
    run.add_argument("--out", type=Path, required=True, help="folder for result.json, the log and exports")
    run.add_argument("--spec", help="no project: build FashionCraft's own garment from this garment_spec JSON")
    run.add_argument("--avatar", help="a library avatar preset to switch to first, e.g. man-medium")
    run.add_argument("--chunk-s", type=float, default=Settings.chunk_s)
    run.add_argument("--still-cm-s", type=float, default=Settings.still_cm_s)
    run.add_argument("--min-s", type=float, default=Settings.min_s)
    run.add_argument("--max-s", type=float, default=Settings.max_s)
    run.add_argument("--max-open-mm", type=float, default=Settings.max_open_mm)
    run.add_argument("--render", action="store_true", help="also render the settled garment (window only)")
    run.add_argument("--start-timeout", type=float, default=120, help="seconds for the window to come up")
    run.add_argument("--timeout", type=float, default=1800, help="seconds for the whole run before it is stopped")
    args = p.parse_args(argv)
    if args.fashioncraft is None:
        p.error("give --fashioncraft or set FASHIONCRAFT_DIR")
    if args.project is None and args.spec is None:
        p.error("give a project or --spec")
    return args


def run(args: argparse.Namespace) -> int:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "drapeline.log", "a", encoding="utf-8")
    result = {"drapeline": __version__, "project": str(args.project) if args.project else None,
              "spec": args.spec, "avatar": args.avatar, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    window: Window | None = None

    def log(text: str) -> None:
        log_file.write(text + "\n")
        log_file.flush()

    def finish(code: int, **fields) -> int:
        result.update(fields, exit_code=code, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
        (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        log(f"exit {code}")
        return code

    def stop_on_timeout() -> None:
        log(f"timeout after {args.timeout:.0f} s: stopping the window")
        finish(TIMED_OUT, error=f"the run passed --timeout ({args.timeout:.0f} s)")
        if window:
            window.proc.kill()
        os._exit(TIMED_OUT)

    timer = threading.Timer(args.timeout, stop_on_timeout)
    timer.daemon = True
    timer.start()
    try:
        try:
            window = Window(args.fashioncraft, out / "session", args.project, args.start_timeout, log)
        except LaunchError as e:
            return finish(LAUNCH_FAILED, error=str(e))
        for tool, arguments in ((("set_avatar", {"preset": args.avatar}),) if args.avatar else ()) + \
                ((("garment_spec", {**json.loads(args.spec), "mode": "replace"}),) if args.spec else ()):
            if window.call(tool, **arguments).is_error:
                return finish(REFUSED, error=f"{tool} was refused (see drapeline.log)")
        settings = Settings(args.chunk_s, args.still_cm_s, args.min_s, args.max_s, args.max_open_mm)
        name = f"drapeline-{os.getpid()}"
        outcome = settle(window.call, name, settings)
        result["settle"] = asdict(outcome)
        if outcome.error:
            return finish(REFUSED, error=outcome.error)
        if outcome.last_export:
            shutil.copy(outcome.last_export, out / "garment.glb")
            # The settle loop's two working exports sit in FashionCraft's own folder: remove them
            for tag in ("a", "b"):
                Path(outcome.last_export).with_name(f"{name}-{tag}.glb").unlink(missing_ok=True)
        (out / "check.json").write_text(window.call("check_garment", details=True).text, encoding="utf-8")
        if args.render:
            rendered = window.call("render", name=f"{name}-render", seconds=120)
            result["render"] = rendered.text[:500]
            saved = re.search(r"saved (.+?\.png)", rendered.text)
            if saved and Path(saved.group(1)).is_file():
                shutil.move(saved.group(1), out / "render.png")
        return finish(SETTLED if outcome.settled else NOT_SETTLED)
    finally:
        timer.cancel()
        if window:
            window.close()
        log_file.close()


def main(argv: list[str] | None = None) -> int:
    args = parse(sys.argv[1:] if argv is None else argv)
    return run(args)
