"""FashionCraft's window, started for one unattended run and driven over MCP.

The window simulates on the GPU and can render; `fashioncraft-cli mcp --headless` simulates on the
CPU only and refuses `render`. So a run starts the normal window (on a virtual display where there
is no screen: see docker/), with the project on its command line, and talks to it through
`fashioncraft-cli mcp`.

Each run gets its own session folder through `FASHIONCRAFT_DATA_DIR`, with a `preferences.json`
that lets AI agents drive the window and turns off update checks (an update prompt would stop an
unattended window). The user's own FashionCraft settings are not touched.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from .mcp import Client

PREFERENCES = {
    "ai": {"agents_allowed": True, "picture_after_simulating": False},
    "updates": {"check_automatically": False, "skipped_version": None},
}


class LaunchError(RuntimeError):
    """The window didn't come up: it exited, or the project wasn't loaded within the time limit."""


def executables(app_dir: Path) -> tuple[Path, Path]:
    """The window's and the CLI's executables in a FashionCraft folder (portable or installed)."""
    suffix = ".exe" if os.name == "nt" else ""
    window, cli = app_dir / f"fashioncraft{suffix}", app_dir / f"fashioncraft-cli{suffix}"
    for path in (window, cli):
        if not path.is_file():
            raise LaunchError(f"{path.name} is not in {app_dir}")
    return window, cli


def window_running() -> bool:
    """Whether a FashionCraft window is already open on this machine (MCP would reach that one)."""
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq fashioncraft.exe"], capture_output=True, text=True).stdout
        return "fashioncraft.exe" in out.lower()
    return subprocess.run(["pgrep", "-x", "fashioncraft"], capture_output=True).returncode == 0


def prepare_session(session_dir: Path) -> Path:
    """A session folder for this run, with preferences that suit an unattended window."""
    (session_dir / "session").mkdir(parents=True, exist_ok=True)
    (session_dir / "session" / "preferences.json").write_text(json.dumps(PREFERENCES, indent=1), encoding="utf-8")
    return session_dir


class Window:
    def __init__(self, app_dir: Path, session_dir: Path, project: Path | None = None,
                 start_timeout_s: float = 120, log=None):
        window, cli = executables(app_dir)
        if window_running():
            raise LaunchError("a FashionCraft window is already open: close it first (MCP would drive that one)")
        self.env = {"FASHIONCRAFT_DATA_DIR": str(prepare_session(session_dir))}
        self.log = log
        args = [str(window)] + ([str(project)] if project else [])
        self.proc = subprocess.Popen(args, cwd=str(app_dir), env={**os.environ, **self.env},
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.client: Client | None = None
        started = time.time()
        time.sleep(5)
        last = ""
        while True:
            if self.proc.poll() is not None:
                raise LaunchError(f"FashionCraft exited with code {self.proc.returncode} while starting")
            try:
                self.client = Client(cli, env=self.env)
                summary = self.client.call("scene_summary")
                last = summary.text[:300]
                if not summary.is_error and (project is None or '"pieces"' in summary.text):
                    break
                self.client.close()
                self.client = None
            except (ConnectionError, ValueError, OSError) as e:
                last = str(e)
            if time.time() - started > start_timeout_s:
                self.close()
                raise LaunchError(f"FashionCraft did not come up within {start_timeout_s:.0f} s: {last}")
            time.sleep(3)
        self.note(f"window up in {time.time() - started:.0f} s")

    def note(self, text: str) -> None:
        if self.log:
            self.log(text)

    def call(self, tool: str, **arguments):
        assert self.client is not None
        started = time.time()
        result = self.client.call(tool, **arguments)
        self.note(f"[{time.time() - started:5.1f} s] {'REFUSED ' if result.is_error else ''}{tool} "
                  f"{json.dumps(arguments)[:160]} -> {result.text[:300]}")
        return result

    def close(self) -> None:
        try:
            if self.client:
                self.client.close()
        finally:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(20)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
