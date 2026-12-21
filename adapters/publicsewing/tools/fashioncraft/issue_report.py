"""Summarize a FashionCraft issue capture (Mark issue > Export report in the window).

The folder holds report.json, project.clothcraft.json and README.txt (see FashionCraft's
docs/issue-capture-and-quick-tools.md). This prints, by piece: where the marked (painted) faces
are and how fast they move, the most stretched and most compressed faces, open seams and
fastenings over 6 mm, and the solver's last-step numbers.

    python issue_report.py FASHIONCRAFT_DIR/output/diagnostics/issue-XXXX [--json out.json]
"""
import collections, json, sys
from pathlib import Path
import numpy as np


def faces(group):
    """Per piece: count, height range (cm), median and max speed (cm/s), worst stretch (%)."""
    out = {}
    for p in sorted({f["panel"] for f in group}):
        fs = [f for f in group if f["panel"] == p]
        pos = np.array([np.mean(f["positions_m"], 0) for f in fs])
        spd = np.array([np.linalg.norm(np.mean(f["velocities_m_s"], 0)) for f in fs]) * 100
        out[p] = {"faces": len(fs), "height_cm": [round(float(pos[:, 1].min()) * 100, 1), round(float(pos[:, 1].max()) * 100, 1)],
                  "speed_cm_s_median": round(float(np.median(spd)), 1), "speed_cm_s_max": round(float(spd.max()), 1),
                  "stretch_max_pct": round(max(f["positive_extension_percent"] for f in fs), 1),
                  "area_ratio_min": round(min(f["area_to_rest_ratio"] for f in fs), 3)}
    return out


def summarize(folder):
    d = json.load(open(Path(folder) / "report.json", encoding="utf-8"))
    a, m = d["analysis"], d.get("last_step_metrics", {})
    return {
        "folder": str(folder), "version": d.get("application_version"), "backend": d.get("backend"),
        "description": d.get("description") or (d.get("note") if isinstance(d.get("note"), str) else None),
        "sim_time_s": round(a.get("time_s", 0), 2), "vertices": a.get("vertices"), "triangles": a.get("triangles"),
        "extension_p95_max_pct": [round(x, 1) for x in a.get("extension_p95_and_max_percent", [])],
        "contact_probe_error": a.get("contact_probe_error"),
        "marked": faces(a.get("marked_faces", [])),
        "most_stretched": faces(a.get("highest_extension_faces", [])),
        "most_compressed": faces(a.get("most_compressed_faces", [])),
        "open_over_6mm": {s["id"]: round(s["max_gap_m"] * 1000) for s in a.get("seams", []) if s["max_gap_m"] > 0.006},
        "solver": {k: v for k, v in m.items() if not isinstance(v, (dict, list))},
    }


if __name__ == "__main__":
    s = summarize(sys.argv[1])
    if "--json" in sys.argv:
        json.dump(s, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
    for k, v in s.items():
        if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
            print(f"{k}:")
            for p, row in v.items():
                print(f"  {p}: {row}")
        else:
            print(f"{k}: {v}")
