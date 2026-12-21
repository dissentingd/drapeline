"""Convert a publicsewing-resolved-pattern/1 chore-coat export into a FashionCraft
(ClothCraft template v2) project: full pieces, cubic edges kept, chains merged where set_sleeve
needs one edge per armhole / cap half. Writes chore-coat.json and prints merge errors."""
import json, sys, copy
import os, shutil
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
FC_DIR = Path(os.environ.get("FASHIONCRAFT_DIR", "fashioncraft"))   # unpacked portable release
WORK = Path(os.environ.get("FC_WORK", REPO / "out" / "fashioncraft"))                   # gitignored
import numpy as np

SRC = Path(sys.argv[sys.argv.index("--src") + 1]).resolve() if "--src" in sys.argv else \
      REPO / "pilot" / "chore-coat" / "cisMaleAdult38-source-pattern.json"
WORK.mkdir(parents=True, exist_ok=True)
OUT = str(WORK / "chore-coat.json")
d = json.load(open(SRC, encoding="utf-8"))
P = d["pieces"]

from geom import pt, ops_to_edges, bez, split, sample_chain, fit_one, mirror, rev, line

report = []
def merged(name, chain):
    e, err = fit_one(chain); report.append(f"{name}: {len(chain)} curves -> 1, max deviation {err:.2f} mm"); return e

# ---- back (cut on fold at x=0): unfold
B = ops_to_edges(P["back"]["sewingPath"])
b_arm = merged("back armhole", [B[6], B[7], B[8]])
right = [("hem-r", B[2]), ("side-r", line(B[3]["p0"], B[5]["p3"])), ("armhole-r", b_arm),
         ("shoulder-r", B[9]), ("neck-r", B[10])]
left = [(n.replace("-r", "-l"), mirror(e)) for n, e in reversed(right)]
back = right + left

# ---- front (as drafted) and its mirror
F = ops_to_edges(P["front"]["sewingPath"])
f_arm = merged("front armhole", [F[7], F[8], F[9]])
frontA = [("edge", F[1]), ("corner", F[2]), ("hem", F[3]), ("side", line(F[4]["p0"], F[6]["p3"])),
          ("armhole", f_arm), ("shoulder", F[10]), ("neck", F[11]), ("neck-lap", F[12])]
frontB = [(n, mirror(e)) for n, e in reversed(frontA)]

# ---- collar (cut on fold at x=0): unfold
C = ops_to_edges(P["collar"]["sewingPath"])
c_right = [("outer-r", C[1]), ("end-r", C[2]), ("neck-r", C[3])]
c_left = [(n.replace("-r", "-l"), mirror(e)) for n, e in reversed(c_right)]
collar = c_right + c_left

# ---- collar split at the roll line into stand + fall (FashionCraft's shirt-collar construction)
STAND = 35.0   # mm of stand at centre back; the rest (60 mm) is fall
ne, ee = C[3], C[2]                     # neck-r (218.9,0)->(0,26.5); end-r (245.5,95)->(218.9,0)
x_end = ee["p3"][0] + (ee["p0"][0] - ee["p3"][0]) * STAND / (ee["p0"][1] - ee["p3"][1])
k = x_end / ne["p0"][0]
T = lambda v: np.array([v[0] * k, v[1] + STAND])
roll_r = {"p0": T(ne["p0"]), "c1": T(ne["c1"]), "c2": T(ne["c2"]), "p3": T(ne["p3"])}   # (x_end,35)->(0,61.5)
top_end = ne["p0"]; roll_end = roll_r["p0"]; out_end = ee["p0"]
m = lambda v: v * np.array([-1, 1])
stand = [("end-r", line(top_end, roll_end)), ("roll-r", roll_r), ("roll-l", mirror(roll_r)),
         ("end-l", line(m(roll_end), m(top_end))), ("neck-l", rev(mirror(ne))), ("neck-r", rev(ne))]
fall = [("end-r", line(roll_end, out_end)), ("outer-r", rev(C[1])), ("outer-l", rev(mirror(C[1]))),
        ("end-l", line(m(out_end), m(roll_end))), ("roll-l", rev(mirror(roll_r))), ("roll-r", rev(roll_r))]

# ---- sleeve: split the top curve at its highest point, merge each cap half
S = ops_to_edges(P["sleeve"]["sewingPath"])
ts = np.linspace(0, 1, 4001); top_t = ts[np.argmin(bez(S[5], ts)[:, 1])]
s5a, s5b = split(S[5], top_t)
cap_f = merged("sleeve cap front half", [S[3], S[4], s5a])
cap_b = merged("sleeve cap back half", [s5b, S[6], S[7]])
sleeveA = [("hem", S[1]), ("underarm-f", S[2]), ("cap-f", cap_f), ("cap-b", cap_b), ("underarm-b", S[8])]
sleeveB = [(n, mirror(e)) for n, e in reversed(sleeveA)]

# ---- pockets: the finished outlines drawn on the front (top, side, V, V, side)
def pocket_edges(path_name, mirrored=False):
    pts = [pt(op["to"]) for op in P["front"]["paths"][path_name] if "to" in op]   # TR, TL, BL, V, BR
    assert len(pts) == 5, pts
    names = ["top", "side-l", "v-l", "v-r", "side-r"]
    es = [(n, line(pts[i], pts[(i+1) % 5])) for i, n in enumerate(names)]
    return [(n, mirror(e)) for n, e in reversed(es)] if mirrored else es
breastP = pocket_edges("breastPocket")
lowerPA = pocket_edges("lowerPocket")
lowerPB = pocket_edges("lowerPocket", mirrored=True)

def panel(pid, name, edges, grain=90.0):
    # check closure
    for (n1, e1), (n2, e2) in zip(edges, edges[1:] + edges[:1]):
        assert np.allclose(e1["p3"], e2["p0"], atol=1e-6), (pid, n1, n2, e1["p3"], e2["p0"])
    pts = np.array([e["p0"] for _, e in edges])
    # orientation: the probe's shirt runs clockwise on screen (y down) => positive shoelace in y-down
    area = 0.5*np.sum(pts[:,0]*np.roll(pts[:,1],-1) - np.roll(pts[:,0],-1)*pts[:,1])
    if area < 0:
        edges = [(n, rev(e)) for n, e in reversed(edges)]
        pts = np.array([e["p0"] for _, e in edges])
    mn = pts.min(0)
    sh = lambda v: ((v - mn)/1000.0).tolist()
    curves = {n: [sh(e["c1"]), sh(e["c2"])] for n, e in edges if e["c1"] is not None}
    size = (pts.max(0) - mn)/1000.0
    return {"id": pid, "name": name, "pattern": {"width": float(size[0]), "height": float(size[1]), "nx": 1, "ny": 1},
            "polygon": {"points": [sh(p) for p in pts], "edges": [n for n, _ in edges], "subdivisions": 2,
                        "meshing": {"target_edge_m": 0.025, "anisotropy": 1.0, "axis_degrees": 0.0,
                                    "min_angle_degrees": 25.0, "max_vertices": 20000},
                        "curves": curves},
            "fabric": "woven-reference", "grain_degrees": grain,
            "placement": {"translation": [0.0, 1.0, 0.6], "rotation_degrees": [0.0, 0.0, 0.0]}, "pins": [],
            "_offset_mm": mn.tolist()}

panels = [panel("back", "back", back), panel("front-a", "front (as drafted)", frontA),
          panel("front-b", "front (mirrored)", frontB), panel("collar", "collar", collar),
          panel("sleeve-a", "sleeve (as drafted)", sleeveA), panel("sleeve-b", "sleeve (mirrored)", sleeveB),
          panel("pocket-breast", "breast pocket", breastP), panel("pocket-lower-a", "lower pocket (left)", lowerPA),
          panel("pocket-lower-b", "lower pocket (right)", lowerPB),
          panel("collar-stand", "collar stand", stand), panel("collar-fall", "collar fall", fall)]

base = json.load(open(HERE / "project-base.json", encoding="utf-8"))
proj = {k: v for k, v in base.items() if k != "fabrics"}
# FashionCraft's bundled MakeHuman mannequin (CC0); the drape script swaps in the library avatar
assets = WORK / "chore-coat.json.assets"; assets.mkdir(exist_ok=True)
shutil.copyfile(FC_DIR / "assets" / "makehuman" / "mannequin.obj", assets / "mannequin.obj")
proj["avatar_path"] = "chore-coat.json.assets/mannequin.obj"
# Flat start, as FashionCraft's own drafted shirt on this avatar: front plane z 0.38, back -0.15,
# top (high shoulder point) at y 1.498; board x = world x (the avatar's left).
# TOP is the board's top edge in metres: just below where the avatar's neck meets its shoulders.
# 1.411 suits man-slim (168 cm); the 178 cm avatar_maker body needs about 1.496 (--top 1.496).
TOP = float(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 1.411
place = {"back": [-0.300, TOP, -0.15],
         "front-a": [-0.042, TOP, 0.43],     # left front, outer layer: CF at x 0; 6 cm clear of front-b,
                                             # which it overlaps at the lap
         "front-b": [-0.300, TOP, 0.37],     # right front: CF at x 0
         "collar": [-0.2455, TOP + 0.045, -0.18],
         "sleeve-a": [0.9, 1.2, 0.0], "sleeve-b": [-1.4, 1.2, 0.0],
         "collar-stand": [-0.2455, TOP + 0.10, -0.40], "collar-fall": [-0.2455, TOP + 0.10, -0.45]}   # parked; set_sleeve places them
offs = {p["id"]: np.array(p["_offset_mm"]) for p in panels}
def on_front(front, pocket, dz):
    t = np.array(place[front]); d = (offs[pocket] - offs[front]) / 1000.0
    return [float(t[0] + d[0]), float(t[1] - d[1]), float(t[2] + dz)]
place["pocket-breast"] = on_front("front-a", "pocket-breast", 0.02)
place["pocket-lower-a"] = on_front("front-a", "pocket-lower-a", 0.02)
place["pocket-lower-b"] = on_front("front-b", "pocket-lower-b", 0.03)
for p in panels:
    p["placement"] = {"translation": place[p["id"]], "rotation_degrees": [0.0, 0.0, 0.0]}
# --collar-mesh M: mesh the collar at M metres (FashionCraft meshes its tailored collars at 0.012)
if "--collar-mesh" in sys.argv:
    for p in panels:
        if p["id"].startswith("collar"):
            p["polygon"]["meshing"]["target_edge_m"] = float(sys.argv[sys.argv.index("--collar-mesh") + 1])
proj["template"] = {"format": "clothcraft-template", "version": 2, "name": "PublicSewing chore coat, cisMaleAdult38",
                    "fabrics": base["fabrics"],
                    "panels": [{k: v for k, v in p.items() if not k.startswith("_")} for p in panels], "seams": []}
json.dump(proj, open(OUT, "w", encoding="utf-8"), indent=1)
json.dump({p["id"]: p["_offset_mm"] for p in panels}, open(OUT.replace(".json", "-offsets.json"), "w"))
print("\n".join(report)); print("wrote", OUT, [ (p["id"], len(p["polygon"]["edges"])) for p in panels])
