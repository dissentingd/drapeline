"""Measure a FashionCraft avatar from a .glb export, in FreeSewing's terms (cm).

The avatar is the `avatar` mesh, metres, y up, x to its left, z to its front, standing in the
A-pose. Girths are tape measures: the convex hull of the body's cross-section in a plane,
the torso's loop (or the arm's) picked out by following the cut along shared mesh edges.
Lengths are straight distances between landmarks found from the shape, so they approximate a
tape laid over the body (FreeSewing's hpsToWaistBack and shoulderToShoulder follow the back's
surface, about 1 cm longer here).

    python body_measure.py path\\to\\avatar.obj

The OBJ is the one a saved project keeps in its .assets folder; the arm and shoulder use the
joint positions in the .measurements.json beside it.
"""
import json, struct, sys
import numpy as np


def load_obj(path):
    """The avatar OBJ a saved project keeps in its .assets folder."""
    V, F = [], []
    for line in open(path, encoding="utf-8"):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            F += [[idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1)]
    return np.array(V), np.array(F)


def load_avatar(path):
    """(vertices, faces, joints) from a saved project's avatar OBJ and its .measurements.json."""
    if str(path).lower().endswith(".obj"):
        V, F = load_obj(path)
        joints = json.load(open(str(path)[:-4] + ".measurements.json"))["landmarks"]
        return V, F, joints
    raise SystemExit("needs the avatar OBJ of a saved project: the joints come from its .measurements.json")
    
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
        arr = np.frombuffer(blob, dt, a["count"] * k, o)
        return arr.reshape(-1, k) if k > 1 else arr

    m = [m for m in j["meshes"] if m.get("name") == "avatar"][0]
    p = m["primitives"][0]
    return acc(p["attributes"]["POSITION"]).astype(float), acc(p["indices"]).reshape(-1, 3)


def hull_perimeter(pts):
    pts = sorted(map(tuple, np.round(pts, 6)))
    if len(pts) < 3:
        return 0.0
    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h
    hull = np.array(half(pts)[:-1] + half(pts[::-1])[:-1])
    return float(np.linalg.norm(hull - np.roll(hull, -1, 0), axis=1).sum())


class Body:
    def __init__(self, V, F, joints):
        self.V, self.F = V, F
        self.joints = {k: np.array(v, float) for k, v in joints.items()}
        self.height = float(V[:, 1].max() - V[:, 1].min())
        self.floor = float(V[:, 1].min())

    def loops(self, point, normal):
        """Cross-section loops of the plane: list of (3D points)."""
        n = np.array(normal, float); n /= np.linalg.norm(n)
        d = (self.V - point) @ n
        s = np.sign(d[self.F]); s[s == 0] = 1
        tris = self.F[(s.min(1) < 0) & (s.max(1) > 0)]
        parent = {}
        def find(a):
            while parent.setdefault(a, a) != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        pts = {}
        for t in tris:
            keys = []
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                if (d[a] < 0) != (d[b] < 0):
                    k = (min(a, b), max(a, b))
                    if k not in pts:
                        w = d[a] / (d[a] - d[b])
                        pts[k] = self.V[a] + w * (self.V[b] - self.V[a])
                    keys.append(k)
            for k in keys[1:]:
                parent[find(keys[0])] = find(k)
        groups = {}
        for k, p in pts.items():
            groups.setdefault(find(k), []).append(p)
        return [np.array(g) for g in groups.values()]

    def girth(self, point, normal, pick):
        """Tape girth of the loop that `pick(loop points)` scores highest."""
        n = np.array(normal, float); n /= np.linalg.norm(n)
        ls = self.loops(np.asarray(point, float), n)
        if not ls:
            return None, None
        best = max(ls, key=pick)
        u = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
        u /= np.linalg.norm(u); w = np.cross(n, u)
        return hull_perimeter(np.c_[best @ u, best @ w]), best

    def torso_girth(self, y):
        """Girth of the loop round the body's middle (x near 0) at height y."""
        return self.girth([0, y, 0], [0, 1, 0], lambda L: (L[:, 0].min() < 0 < L[:, 0].max(), np.ptp(L[:, 0]) * np.ptp(L[:, 2])))

    def measure(self):
        V, H, y0 = self.V, self.height, self.floor
        ys = lambda a, b, step=0.005: np.arange(y0 + a * H, y0 + b * H, step)
        def torso(y):
            g, L = self.torso_girth(y); return (g or 0.0), L
        # crotch: highest level where the middle is not inside one loop
        crotch = max(y for y in ys(0.35, 0.60) if not any(L[:, 0].min() < 0 < L[:, 0].max() for L in self.loops([0, y, 0], [0, 1, 0])))
        waist_y = min(ys(0.56, 0.70), key=lambda y: torso(y)[0])
        seat_y = max(np.arange(crotch + 0.03, waist_y, 0.005), key=lambda y: torso(y)[0])
        # armpit: lowest level where the torso loop takes in the arms (its width jumps)
        width = lambda y: np.ptp(torso(y)[1][:, 0])
        lv = ys(0.66, 0.80)
        jump = [y for a, y in zip(lv, lv[1:]) if width(y) > width(a) + 0.08]
        armpit = jump[0] if jump else y0 + 0.72 * H
        chest_y = max(np.arange(armpit - 0.10, armpit - 0.005, 0.005), key=lambda y: torso(y)[0])
        neck_y = min(ys(0.80, 0.88), key=lambda y: torso(y)[0] or 9)
        neck, NL = torso(neck_y)
        r_neck = np.ptp(NL[:, 0]) / 2
        # top of the shoulders, beside the neck: profile of the highest point by x, below the neck slice
        def top_at(x):
            m = (np.abs(V[:, 0] - x) < 0.005) & (V[:, 1] < neck_y) & (V[:, 1] > armpit - 0.10)
            return float(V[m, 1].max()) if m.any() else None
        xs = np.arange(r_neck + 0.01, r_neck + 0.30, 0.01)
        top = np.array([top_at(x) for x in xs])
        hps_y = float(top[0])
        J = self.joints
        sh, el, wr = J["joint-l-shoulder"], J["joint-l-elbow"], J["joint-l-hand"]
        # shoulder point: over the shoulder joint, where the gentle shoulder line turns down the arm
        # (over 35 degrees across 4 cm), searched from 3 cm inside the joint to 6 cm outside it
        slope = np.degrees(np.arctan2(top[:-4] - top[4:], 0.04))
        steep = [i for i in range(len(slope)) if sh[0] - 0.03 <= xs[i] <= sh[0] + 0.06 and slope[i] > 35]
        i = steep[0] if steep else int(np.argmin(np.abs(xs - (sh[0] + 0.025))))
        acromion = np.array([xs[i], top[i]])
        sts = 2 * float(acromion[0])
        shoulder_slope = float(np.degrees(np.arctan2(hps_y - acromion[1], acromion[0] - r_neck)))
        # left arm, on its joints: biceps across the upper arm, wrist across the forearm at the wrist joint
        def arm_g(p, axis):
            g, _ = self.girth(p, axis, lambda P: (P[:, 0].min() > 0.6 * sh[0], -np.linalg.norm(P.mean(0) - p)))
            return g or 0.0
        up, fore = el - sh, wr - el
        biceps = max(arm_g(sh + t * up, up) for t in np.linspace(0.3, 0.7, 9))
        wrist = min(arm_g(el + t * fore, fore) for t in np.linspace(0.85, 1.0, 7))
        a3 = np.array([acromion[0], acromion[1], sh[2]])
        stw = float(np.linalg.norm(a3 - el) + np.linalg.norm(fore))
        out = {
            "height": H, "neck": neck, "chest": torso(chest_y)[0], "waist": torso(waist_y)[0], "seat": torso(seat_y)[0],
            "waistToFloor": waist_y - y0, "hpsToWaistBack": hps_y - waist_y, "shoulderToShoulder": sts,
            "shoulderSlope_deg": shoulder_slope, "biceps": biceps, "wrist": wrist,
            "shoulderToWrist": stw, "inseam": crotch - y0,
        }
        return {k: round(v * (1 if k.endswith("_deg") else 100), 1) for k, v in out.items()}


# The body measurements the pattern was drafted from (FreeSewing's cisMaleAdult38 set, as in the
# export's "measurements"), not the pattern's own dimensions.
TARGET = {"neck": 38, "chest": 100, "waist": 81, "seat": 102, "waistToFloor": 116, "hpsToWaistBack": 47,
          "shoulderToShoulder": 45, "shoulderSlope_deg": 13, "biceps": 35, "wrist": 17.5,
          "shoulderToWrist": 63, "inseam": 78}   # cisMaleAdult38, cm


if __name__ == "__main__":
    m = Body(*load_avatar(sys.argv[1])).measure()
    print(json.dumps({k: [v, TARGET.get(k)] for k, v in m.items()}))
