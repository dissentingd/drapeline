"""Run a set of generated recipes on another machine (remote.py), one after another, and write a report.

    python tools/fashioncraft/sample.py OUTDIR design [design ...]

Each design: convert here (pipeline.py), assemble and drape in the container (remote.py), then one
row per design from its summary: verdict, per-stage pressure and open seams, the collar, and the
path-traced render's file. Labels are cb-s-<design>. A design with no renders/final/<design>.png gets the
presentation render on a pass, saved there with its garment-only render and a note of the run.
"""
import json, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "out" / "fashioncraft"


FINAL = REPO / "renders" / "final"


def save_final(name, label, summary):
    """A passing run's presentation render (and the garment alone) into renders/final/, for a design
    that has none yet, with a note of the run it came from. Returns the saved file's name or None."""
    if not (summary.get("verdict") or {}).get("pass"):
        return None
    src = OUT / f"{label}-render-final.png"
    if not src.exists() or src.stat().st_size == 0:
        return None
    FINAL.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, FINAL / f"{name}.png")
    g = OUT / f"{label}-render-final-garment.png"
    if g.exists() and g.stat().st_size:
        shutil.copy2(g, FINAL / f"{name}-garment.png")
    R = summary.get("recipe") or {}
    note = {"design": name, "label": label, "date": time.strftime("%Y-%m-%d"), "set": R.get("set"),
            "measure": R.get("measure"), "fabric": (R.get("fabric") or {}).get("preset"),
            "stages": [{"stage": r["stage"], "p95_kpa": r.get("peak_p95_kpa")} for r in summary.get("stages", [])]}
    json.dump(note, open(FINAL / f"{name}.json", "w", encoding="utf-8"), indent=1)
    return f"{name}.png"


def run(design, log):
    """design: a generated recipe's name, or ref:<name> for a reference garment
    (recipes/reference/<name>.json: FashionCraft's own, no conversion)."""
    ref = design.startswith("ref:")
    name = design[4:] if ref else design
    recipe = HERE / "recipes" / ("reference" if ref else "generated") / f"{name}.json"
    label = f"cb-r-{name}" if ref else f"cb-s-{design}"
    t0 = time.time()
    # no final render saved for this design yet: make one if it passes (renders/final/, kept in git)
    want_final = not ref and not (FINAL / f"{name}.png").exists()
    cmds = [[sys.executable, str(HERE / "remote.py"), str(recipe), "--label", label] + (["--final-if-pass"] if want_final else [])]
    if not ref:
        cmds.insert(0, [sys.executable, str(HERE / "pipeline.py"), str(recipe), "convert", "--label", label])
    for cmd in cmds:
        p = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        if p.returncode:
            return {"design": design, "error": f"{Path(cmd[1]).name} exited {p.returncode}", "minutes": round((time.time() - t0) / 60, 1)}
    s = json.load(open(OUT / f"{label}-summary.json", encoding="utf-8"))
    saved = save_final(name, label, s) if want_final else None
    return {"design": design, "label": label, "minutes": round((time.time() - t0) / 60, 1), "verdict": s.get("verdict"),
            "stages": [{"stage": r["stage"], "p95": r.get("peak_p95_kpa"), "open": r.get("open_seams_mm", [])[:3],
                        "collar": r.get("collar"), "error": (r.get("error") or "")[:160],
                        "hot": [(h["piece"], h["p95_kpa"], h.get("zone")) for h in (r.get("hotspots") or [])[:2]]} for r in s["stages"]],
            "render": f"{label}-render.png" if (OUT / f"{label}-render.png").exists() else None, "final_saved": saved}


def main(outdir, designs):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(outdir / "run.log", "a", encoding="utf-8") as log:
        for d in designs:
            print(f"== {d}", flush=True)
            r = run(d, log)
            rows.append(r)
            json.dump(rows, open(outdir / "results.json", "w"), indent=1)
            print(json.dumps({k: r.get(k) for k in ("design", "minutes", "verdict", "error")}), flush=True)
    lines = ["| Design | Minutes | Verdict | Arms out p95 (kPa) | Arms down p95 | Open seams (last stage) | Render |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("error"):
            lines.append(f"| {r['design']} | {r['minutes']} | error: {r['error']} | | | | |"); continue
        st = r["stages"]
        out_p = [x["p95"] for x in st if "arms-down" not in x["stage"]]
        down = [x for x in st if "arms-down" in x["stage"]]
        v = r["verdict"] or {}
        lines.append(f"| {r['design']} | {r['minutes']} | {'pass' if v.get('pass') else '; '.join(v.get('why', []))} | "
                     f"{max([p for p in out_p if p is not None], default='')} | {down[0]['p95'] if down else ''} | "
                     f"{st[-1]['open'] if st else ''} | {r['render'] or ''} |")
    open(outdir / "report.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
