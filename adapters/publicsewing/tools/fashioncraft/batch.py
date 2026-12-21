"""Generate recipes for PublicSewing designs and run the pipeline on each, one after another.

    python tools\\fashioncraft\\batch.py [--designs a,b,c] [--generate] [--run] [--limit-min 75] [--out DIR]

--generate writes recipes/generated/<design>.json for every design (make_recipe.py), or those named;
--run drapes every generated recipe that is not a skip (convert, assemble, drape; label gen-<design>),
one FashionCraft window at a time, each within --limit-min minutes. A design already in the run's
results is not run again (resume after a stop). Results go to out/fashioncraft/batch/<run>/:
results.json (one row per design) and report.md.
"""
import json, os, subprocess, sys, time
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GEN = HERE / "recipes" / "generated"
W = Path(os.environ.get("FC_WORK", REPO / "out" / "fashioncraft"))
sys.path.insert(0, str(HERE))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def all_designs():
    root = Path(os.environ.get("PUBLICSEWING_DIR", REPO.parents[2] / "publicsewing")) / "designs"
    return sorted(p.name for p in root.iterdir() if (p / "spec.yaml").exists() and (p / "src" / "index.mjs").exists())


def generate(designs):
    import make_recipe as m
    GEN.mkdir(parents=True, exist_ok=True)
    for d in designs:
        try:
            r = m.generate(d)
        except Exception as e:
            r = {"design": d, "skip": f"generator error: {type(e).__name__}: {str(e)[:200]}"}
        json.dump(r, open(GEN / f"{d}.json", "w", encoding="utf-8"), indent=1)
        print(f"{d}\t" + (f"SKIP\t{r['skip']}" if "skip" in r else
              f"OK\t{len(r['pieces'])} pieces, {len(r['seams'])} seams, {len(r['sleeves'])} sleeves, collar {'y' if r['collar'] else 'n'}"), flush=True)


def kill_windows():
    subprocess.run(["taskkill", "/F", "/IM", "fashioncraft.exe"], capture_output=True)


def run(designs, out, limit_min):
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.json"
    results = json.load(open(res_path)) if res_path.exists() else {}
    for d in designs:
        rp = GEN / f"{d}.json"
        if not rp.exists() or d in results:
            continue
        R = json.load(open(rp, encoding="utf-8"))
        if "skip" in R:
            results[d] = {"status": "skipped", "why": R["skip"]}
            json.dump(results, open(res_path, "w"), indent=1); continue
        label = f"gen-{d}"
        kill_windows()
        t0 = time.time()
        log = open(out / f"{d}.out", "w", encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-u", str(HERE / "pipeline.py"), str(rp), "convert", "assemble", "drape", "--label", label],
                               stdout=log, stderr=subprocess.STDOUT, timeout=limit_min * 60, cwd=REPO)
            code = p.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
        log.close()
        kill_windows()
        row = {"status": "ran", "exit": code, "minutes": round((time.time() - t0) / 60, 1), "notes": R.get("notes", []),
               "not_modelled": R.get("not_modelled", [])}
        sp = W / f"{label}-summary.json"
        if sp.exists() and sp.stat().st_mtime > t0:
            s = json.load(open(sp))
            row["verdict"] = s.get("verdict")
            row["stages"] = [{k: st.get(k) for k in ("stage", "peak_p95_kpa", "open_seams_mm", "collar", "error")} for st in s["stages"]]
        else:
            tail = open(out / f"{d}.out", encoding="utf-8", errors="replace").read()[-1500:]
            row["error"] = tail.strip().splitlines()[-1] if tail.strip() else "no output"
        results[d] = row
        json.dump(results, open(res_path, "w"), indent=1)
        print(d, json.dumps({k: row.get(k) for k in ("exit", "minutes", "verdict", "error")}), flush=True)
        report(results, out)
    report(results, out)


def report(results, out):
    rows = ["| Design | Result | Arms out p95 (kPa) | Arms down p95 | Worst open seam at the end | Collar (cb below neck) |", "|---|---|---|---|---|---|"]
    for d, r in sorted(results.items()):
        if r["status"] == "skipped":
            continue
        st = r.get("stages") or []
        if not st:
            rows.append(f"| {d} | failed: {(r.get('error') or '')[:90]} | | | | |"); continue
        out_ = [s for s in st if not s["stage"].startswith("4")]
        down = [s for s in st if s["stage"].startswith("4")]
        last = st[-1]
        worst = max([g for _, g in last.get("open_seams_mm") or []] or [0])
        err = next((s["error"] for s in st if s.get("error")), None)
        res = "pass" if (r.get("verdict") or {}).get("pass") else ("stopped: " + err[:60] if err else "review")
        col = (last.get("collar") or {}).get("cb_outer_above_neck_cm")
        rows.append(f"| {d} | {res} | {out_[-1]['peak_p95_kpa'] if out_ else ''} | {down[-1]['peak_p95_kpa'] if down else ''} | {worst} mm | {'' if col is None else col} |")
    skipped = {}
    for d, r in results.items():
        if r["status"] == "skipped":
            why = r["why"].split(":")[0].split("(")[0].strip()
            skipped.setdefault(why, []).append(d)
    text = ["# Batch drape", "", f"{sum(1 for r in results.values() if r['status'] == 'ran')} designs ran, "
            f"{sum(1 for r in results.values() if r['status'] == 'skipped')} skipped.", "", *rows, "", "## Skipped", ""]
    for why, ds in sorted(skipped.items(), key=lambda t: -len(t[1])):
        text.append(f"- **{why}** ({len(ds)}): {', '.join(sorted(ds))}")
    open(out / "report.md", "w", encoding="utf-8").write("\n".join(text) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    designs = a[a.index("--designs") + 1].split(",") if "--designs" in a else all_designs()
    out = Path(a[a.index("--out") + 1]) if "--out" in a else W / "batch" / date.today().isoformat()
    if "--generate" in a:
        generate(designs)
    if "--run" in a:
        run(designs, out, int(a[a.index("--limit-min") + 1]) if "--limit-min" in a else 75)
