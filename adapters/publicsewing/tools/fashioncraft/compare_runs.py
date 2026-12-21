"""Compare two sets of runs by their summaries, design by design: verdict, per-stage p95 pressure,
open seams and the worst hotspot. For a FashionCraft upgrade, run the reference garments on both
versions (remote.py --fc) and compare:

    python tools/fashioncraft/compare_runs.py cb-r- cb-r028- blazer coat shirt vest top dress cape

Each prefix plus a name is a label in out/fashioncraft/ (<label>-summary.json). A missing summary is
reported, not skipped. Prints a Markdown table.
"""
import json, sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "out" / "fashioncraft"


def load(label):
    p = OUT / f"{label}-summary.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def cell(s):
    if s is None:
        return "no summary"
    v = s.get("verdict") or {}
    parts = []
    for st in s.get("stages", []):
        if st.get("error"):
            parts.append(f"{st['stage']}: error")
            continue
        seams = st.get("open_seams_mm") or []
        worst = max((x[-1] if isinstance(x, (list, tuple)) else x.get("mm", 0) if isinstance(x, dict) else x
                     for x in seams), default=None)
        hot = (st.get("hotspots") or [{}])[0]
        parts.append(f"{st['stage']}: {st.get('peak_p95_kpa')} kPa"
                     + (f", seam {worst} mm" if worst is not None else "")
                     + (f", {hot.get('piece')}/{hot.get('zone')}" if hot else ""))
    verdict = "pass" if v.get("pass") else "fail: " + "; ".join(v.get("why", []))[:120]
    return "<br>".join([verdict] + parts)


def main(a, b, names):
    print(f"| Design | {a} | {b} |\n|---|---|---|")
    for n in names:
        print(f"| {n} | {cell(load(a + n))} | {cell(load(b + n))} |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
