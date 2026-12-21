"""Simulate until the garment is still, by a measure the caller states.

`simulate` is called in fixed chunks with `until_settled: false`, and the garment is exported
after each chunk. A piece's speed is the median distance its vertices moved over the chunk; the
garment's is its fastest piece's. The run stops once that is under `still_cm_s`, after at least
`min_s` and at most `max_s` of simulated time. A garment at rest isn't necessarily assembled, so
while any seam is still more than `max_open_mm` open it carries on (up to `max_s`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .glb import piece_positions


@dataclass
class Settings:
    chunk_s: float = 5.0
    still_cm_s: float = 0.5
    min_s: float = 15.0
    max_s: float = 240.0
    max_open_mm: float = 30.0


@dataclass
class Outcome:
    settled: bool = False
    simulated_s: float = 0.0
    speeds_cm_s: list[float] = field(default_factory=list)
    open_seams_mm: dict[str, float] = field(default_factory=dict)
    last_export: str | None = None
    error: str | None = None


def speed_cm_s(before: list[np.ndarray], after: list[np.ndarray], seconds: float) -> float:
    """The fastest piece's median vertex speed between two exports, in cm/s."""
    if len(before) != len(after):
        raise ValueError(f"piece count changed between exports ({len(before)} -> {len(after)})")
    medians = [float(np.median(np.linalg.norm(b - a, axis=1))) for a, b in zip(before, after) if len(a) == len(b)]
    return max(medians, default=0.0) / seconds * 100


def open_seams(check: dict) -> dict[str, float]:
    """Seams `check_garment` reports open, with their gaps in mm."""
    return {o.get("seam", "?"): float(o.get("gap_mm", 0)) for o in (check.get("seams") or {}).get("open") or []}


def export_path(text: str) -> Path:
    match = re.search(r"Exported (.+?\.glb)", text)
    if not match:
        raise RuntimeError(f"export_garment did not export a .glb: {text[:300]}")
    return Path(match.group(1))


def settle(call: Callable, name: str, settings: Settings = Settings(), positions=piece_positions) -> Outcome:
    """`call(tool, **arguments)` returns an mcp.Result. Exports go where FashionCraft puts them,
    named `<name>-a` and `<name>-b` in turn."""
    out = Outcome()

    def export(tag: str):
        result = call("export_garment", format="glb", name=f"{name}-{tag}")
        if result.is_error:
            raise RuntimeError(f"export_garment refused: {result.text[:300]}")
        path = export_path(result.text)
        out.last_export = str(path)
        return positions(path)

    try:
        before = export("a")
        while True:
            result = call("simulate", seconds=settings.chunk_s, until_settled=False)
            if result.is_error:
                raise RuntimeError(f"simulate refused: {result.text[:300]}")
            out.simulated_s += settings.chunk_s
            after = export("b" if len(out.speeds_cm_s) % 2 == 0 else "a")
            out.speeds_cm_s.append(round(speed_cm_s(before, after, settings.chunk_s), 3))
            before = after
            still = out.speeds_cm_s[-1] < settings.still_cm_s
            if out.simulated_s >= settings.min_s and still:
                check = call("check_garment", details=True).json()
                out.open_seams_mm = open_seams(check)
                if not any(gap > settings.max_open_mm for gap in out.open_seams_mm.values()):
                    out.settled = True
                    return out
            if out.simulated_s >= settings.max_s:
                out.open_seams_mm = open_seams(call("check_garment", details=True).json())
                return out
    except (RuntimeError, ValueError, OSError) as e:
        out.error = str(e)
        return out
