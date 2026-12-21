"""How far a draped collar has turned down, from a FashionCraft .glb export.

Each piece is a primitive of the `garment` mesh; TEXCOORD_0 is the piece's own board position
along its grain, in metres: (y, -x) for these pieces, whose grain runs along the board's y. For the collar (a 49.1 x 12.2 cm piece) this finds the vertices nearest its
centre-back neck point (24.6, 2.7 cm) and centre-back outer point (24.6, 12.2 cm) and reports
the outer point's height above the neck point. Standing, it is about +6 to +9.5 cm; turned down
over a 3.5 cm stand, about -2.5 cm.

    python collar_turn.py path\\to\\export.glb
"""
import json, struct, sys
import numpy as np

def uv(x, y):
    """Board position (x right, y down, metres) to TEXCOORD_0."""
    return (y, -x)


CB_NECK, CB_OUTER = uv(0.246, 0.027), uv(0.246, 0.122)
TIPS = {"tip_l": (uv(0.0, 0.095), uv(0.027, 0.0)), "tip_r": (uv(0.491, 0.095), uv(0.464, 0.0))}


def load(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    off = 20 + n
    blob = b[off + 8:off + 8 + struct.unpack("<I", b[off:off + 4])[0]]

    def acc(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(blob, dt, a["count"] * k, o).reshape(-1, k) if k > 1 else np.frombuffer(blob, dt, a["count"], o)

    mesh = [m for m in j["meshes"] if m.get("name") == "garment"] or j["meshes"][:1]
    for p in mesh[0]["primitives"]:
        idx = np.unique(acc(p["indices"]))
        yield acc(p["attributes"]["POSITION"])[idx], acc(p["attributes"]["TEXCOORD_0"])[idx]


def collar_points(project):
    """The collar's landmarks from a FashionCraft project or converted template: board metres of the
    centre-back outer and neck points and each end's tip and neck end (points 0, 3, 1, 2, 5, 4 of
    the outline outer-l, end-l, neck-l, neck-r, end-r, outer-r), plus its size."""
    d = json.load(open(project, encoding="utf-8"))
    pn = [p for p in d.get("template", d)["panels"] if p["id"] == "collar"][0]
    pts = pn["polygon"]["points"]
    # a fabric texture puts the exported coordinates in its repeats, not metres (width along the warp,
    # the board's y; height along the weft): the scale to try besides 1
    tex = ((d.get("template", d).get("fabric_appearance") or {}).get(pn.get("fabric"), {}) or {}).get("texture")
    scale = (1000.0 / tex["width_mm"], 1000.0 / tex["height_mm"]) if tex else None
    return {"cb_outer": pts[0], "cb_neck": pts[3], "tip_l": pts[1], "neck_l": pts[2], "tip_r": pts[5], "neck_r": pts[4],
            "size": [pn["pattern"]["width"], pn["pattern"]["height"]], "scale": scale}


def collar_turn(path, project=None):
    """With project (the coat's .json), the collar's landmarks come from its outline; without, the
    original 49.1 x 12.2 cm chore-coat collar is assumed."""
    global CB_NECK, CB_OUTER, TIPS
    want = (0.122, 0.491)
    if project:
        c = collar_points(project)
        CB_NECK, CB_OUTER = uv(*c["cb_neck"]), uv(*c["cb_outer"])
        TIPS = {"tip_l": (uv(*c["tip_l"]), uv(*c["neck_l"])), "tip_r": (uv(*c["tip_r"]), uv(*c["neck_r"]))}
        want = (c["size"][1], c["size"][0])
    scales = [(1.0, 1.0)]
    if project and c.get("scale"):
        scales += [c["scale"], c["scale"][::-1]]
    for P, U in load(path):
        size = U.max(0) - U.min(0)
        k = next((k for k in scales if abs(size[0] - want[0] * k[0]) < 0.01 * k[0] and abs(size[1] - want[1] * k[1]) < 0.01 * k[1]), None)
        if k:
            U = U / np.array(k)
            at = lambda uv: P[np.argmin(np.linalg.norm(U - np.array(uv), axis=1))]
            out = {"cb_outer_above_neck_cm": round(float(at(CB_OUTER)[1] - at(CB_NECK)[1]) * 100, 1)}
            for k, (tip, neck) in TIPS.items():
                out[k + "_above_neck_end_cm"] = round(float(at(tip)[1] - at(neck)[1]) * 100, 1)
            return out
    return {"error": "no collar-sized piece in " + path}


if __name__ == "__main__":
    print(json.dumps(collar_turn(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)))
