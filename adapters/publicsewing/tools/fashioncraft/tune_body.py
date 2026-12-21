"""Tune an avatar_maker body to the body measurements the pattern was drafted from.

Each try makes a body headless (avatar_maker with local measures, then set_avatar's reshape),
saves the project (which keeps the body as an OBJ) and measures it with body_measure.py. Each setting is paired with the measurement it
moves most; every round moves all settings together by a secant step on their own error.
Writes the best settings to tools/fashioncraft/body-<set>.json.

    python tune_body.py [rounds] [--set cisFemaleAdult36] [--sex female] [--resume]
    (default cisMaleAdult38, male; --resume starts from the saved best settings; the targets are the
    set's own measurements, read from the PublicSewing checkout beside this repo)
"""
import json, os, re, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fcmcp import FC
import subprocess
from body_measure import Body, load_avatar, TARGET

WORK = Path(os.environ.get("FC_WORK", HERE.parents[1] / "out" / "fashioncraft"))
SET = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "cisMaleAdult38"
SEX = sys.argv[sys.argv.index("--sex") + 1] if "--sex" in sys.argv else "male"
OUT = HERE / f"body-{SET}.json"
if SET != "cisMaleAdult38":
    # the set's measurements (mm), from PublicSewing's own measurement sets
    js = ("import('file:///' + process.argv[1] + '/designs/tools/render.mjs').then(m => "
          "console.log(JSON.stringify(m.measurementSet(process.argv[2]))))")
    ms = json.loads(subprocess.run(["node", "-e", js, str(Path(os.environ.get("PUBLICSEWING_DIR", HERE.parents[4] / "publicsewing"))).replace("\\", "/"), SET],
                                   capture_output=True, text=True, check=True).stdout)
    TARGET = {k: ms[k] / 10 for k in TARGET if k in ms}
    TARGET["shoulderSlope_deg"] = ms.get("shoulderSlope", 13)
T = dict(TARGET, hpsHeight=TARGET["waistToFloor"] + TARGET["hpsToWaistBack"],
         shoulderToShoulder=TARGET["shoulderToShoulder"] - 1.5)   # straight across; the tape over the back is ~1.5 cm longer

# setting -> (measurement it is tuned on, start, lower, upper, finite-difference step)
KNOBS = {
    "height_cm":         ("hpsHeight", 188.0 if SEX == "male" else 178.0, 140, 210, 2.0),
    "napetowaist-dist":  ("hpsToWaistBack", 0.0, -1, 1, 0.3),
    "neck-circ":         ("neck", -0.3, -1, 1, 0.3),
    "shoulder-dist":     ("shoulderToShoulder", 0.0, -1, 1, 0.3),
    "upperarm-circ":     ("biceps", 0.3, -1, 1, 0.3),
    "wrist-circ":        ("wrist", 0.5, -1, 1, 0.3),
    "bust":              ("chest", 96.0, 70, 130, 2.0),
    "waist":             ("waist", 81.0, 65, 100, 2.0),
    "hip":               ("seat", 104.0, 80, 130, 2.0),
    "arm":               ("shoulderToWrist", 61.0, 50, 75, 2.0),
    "inseam":            ("inseam", 78.0, 65, 90, 2.0),
}
MAKER_MEASURES = ("napetowaist-dist", "neck-circ", "shoulder-dist", "upperarm-circ", "wrist-circ")
RESHAPE = ("bust", "waist", "hip", "arm", "inseam")

docs = Path(tempfile.mkdtemp(prefix="tune-body-"))
fc = FC("--project", str(next(WORK.glob("*.meta.json")).with_name(next(WORK.glob("*.meta.json")).name.replace(".meta.json", ".json"))
        if not (WORK / "chore-coat.json").exists() else WORK / "chore-coat.json"), "--documents", str(docs))
n_try = 0


def text(tool, **a):
    return "\n".join(fc.call(tool, **a).get("text", []))


def evaluate(s):
    global n_try
    n_try += 1
    text("avatar_maker", sex=SEX, height_cm=s["height_cm"], measures={k: s[k] for k in MAKER_MEASURES}, make=True)
    text("set_avatar", measurements_cm={"height": s["height_cm"], **{k: s[k] for k in RESHAPE}})
    # a headless export leaves the avatar out; a saved project keeps it as an OBJ
    t = text("save_project", name=f"tune-{n_try}", overwrite=True)
    path = next((docs / f"tune-{n_try}.json.assets").glob("avatar-*.obj"))
    m = Body(*load_avatar(path)).measure()
    m["hpsHeight"] = round(m["waistToFloor"] + m["hpsToWaistBack"], 1)
    return m


def error(m):
    keys = {v[0] for v in KNOBS.values()}
    return sum(abs(m[k] - T[k]) / T[k] for k in keys) / len(keys) * 100


def clamp(k, v):
    _, _, lo, hi, _ = KNOBS[k]
    return max(lo, min(hi, v))


def main(rounds):
    s = {k: v[1] for k, v in KNOBS.items()}
    if "--resume" in sys.argv and OUT.exists():
        s.update(json.load(open(OUT))["settings"])
    m = evaluate(s)
    # each setting's effect on its own measurement, by a finite difference
    gain = {}
    for k, (meas, _, _, _, h) in KNOBS.items():
        s2 = dict(s, **{k: clamp(k, s[k] + h)})
        m2 = evaluate(s2)
        g = (m2[meas] - m[meas]) / (s2[k] - s[k])
        gain[k] = g if abs(g) > 1e-3 else None
        print(f"gain {k} -> {meas}: {g:.3f}", flush=True)
    best = (error(m), dict(s), m)
    print(f"start error {best[0]:.2f}%", json.dumps(m), flush=True)
    for r in range(rounds):
        for k, (meas, *_rest) in KNOBS.items():
            if gain[k]:
                s[k] = round(clamp(k, s[k] + 0.8 * (T[meas] - m[meas]) / gain[k]), 3)
        m = evaluate(s)
        e = error(m)
        print(f"round {r + 1}: error {e:.2f}%", json.dumps({k: [m[v[0]], T[v[0]]] for k, v in KNOBS.items()}), flush=True)
        if e < best[0]:
            best = (e, dict(s), m)
    json.dump({"set": SET, "sex": SEX, "settings": best[1], "measured": best[2], "target": T, "mean_error_percent": round(best[0], 2)},
              open(OUT, "w"), indent=1)
    print("best", round(best[0], 2), json.dumps(best[1]))
    fc.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 6)
