"""Cubic-edge geometry shared by convert.py and pipeline.py (millimetres, x right, y down)."""
import numpy as np

def pt(o): return np.array([o["x"], o["y"]], float)

def ops_to_edges(path):
    """Edges as dicts {p0, p3, c1, c2 (None for lines)} indexed by the op index that ends them."""
    edges, cur = {}, None
    for i, op in enumerate(path):
        if op["type"] == "move": cur = pt(op["to"]); continue
        if op["type"] == "close": continue
        e = {"p0": cur, "p3": pt(op["to"]), "c1": None, "c2": None}
        if op["type"] == "curve": e["c1"], e["c2"] = pt(op["cp1"]), pt(op["cp2"])
        edges[i] = e; cur = e["p3"]
    return edges

def bez(e, t):
    t = np.asarray(t)[:, None]
    if e["c1"] is None: return e["p0"] * (1 - t) + e["p3"] * t
    return ((1-t)**3)*e["p0"] + 3*((1-t)**2)*t*e["c1"] + 3*(1-t)*t*t*e["c2"] + (t**3)*e["p3"]

def split(e, t):
    """De Casteljau split of a cubic at t."""
    p0, p1, p2, p3 = e["p0"], e["c1"], e["c2"], e["p3"]
    a, b, c = p0+(p1-p0)*t, p1+(p2-p1)*t, p2+(p3-p2)*t
    ab, bc = a+(b-a)*t, b+(c-b)*t
    m = ab+(bc-ab)*t
    return {"p0": p0, "c1": a, "c2": ab, "p3": m}, {"p0": m, "c1": bc, "c2": c, "p3": p3}

def sample_chain(chain, n=60):
    return np.vstack([bez(e, np.linspace(0, 1, n)) for e in chain])

def fit_one(chain):
    """One cubic through the chain's ends, keeping its end tangents; least squares on handle lengths."""
    pts = sample_chain(chain)
    p0, p3 = chain[0]["p0"], chain[-1]["p3"]
    def first_dir(e, start):
        cands = ([e["c1"], e["c2"], e["p3"]] if start else [e["c2"], e["c1"], e["p0"]])
        o = e["p0"] if start else e["p3"]
        for c in cands:
            if c is not None and np.linalg.norm(c - o) > 1e-6: return c - o
    t0, t1 = first_dir(chain[0], True), first_dir(chain[-1], False)
    t0, t1 = t0/np.linalg.norm(t0), t1/np.linalg.norm(t1)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]; u = seg/seg[-1]
    for _ in range(8):  # alternate: solve handles, reparameterise by nearest point
        B1, B2 = 3*((1-u)**2)*u, 3*(1-u)*u*u
        base = np.outer((1-u)**3 + 3*((1-u)**2)*u, p0) + np.outer(3*(1-u)*u*u + u**3, p3)
        A = np.stack([ (B1[:,None]*t0).ravel(), (B2[:,None]*t1).ravel() ], 1)
        a, b = np.linalg.lstsq(A, (pts-base).ravel(), rcond=None)[0]
        e = {"p0": p0, "c1": p0+a*t0, "c2": p3+b*t1, "p3": p3}
        dense_t = np.linspace(0, 1, 2000); dense = bez(e, dense_t)
        idx = np.argmin(((pts[:,None,:]-dense[None,:,:])**2).sum(-1), axis=1); u = dense_t[idx]
    dense = bez(e, np.linspace(0, 1, 4000))
    err = np.sqrt(((pts[:,None,:]-dense[None,:,:])**2).sum(-1)).min(1).max()
    return e, err

def mirror(e):  # x -> -x, direction reversed
    f = lambda v: None if v is None else v*np.array([-1, 1])
    return {"p0": f(e["p3"]), "c1": f(e["c2"]), "c2": f(e["c1"]), "p3": f(e["p0"])}
def rev(e): return {"p0": e["p3"], "c1": e["c2"], "c2": e["c1"], "p3": e["p0"]}
def line(a, b): return {"p0": np.array(a, float), "c1": None, "c2": None, "p3": np.array(b, float)}


def split_path(path, splits):
    """A sewing path with some of its curves split: splits is [[op index, t], ...] in the original
    numbering (several t on one op allowed). The result numbers ops afresh, in order, so a recipe
    that splits names the pieces of a split op by their new indices. Lines split linearly."""
    by = {}
    for i, t in splits or []:
        by.setdefault(int(i), []).append(float(t))
    # a closing segment with length becomes a line op of its own (it takes the next index), so a seam
    # or a fold along it can be named; ops before it keep their numbers
    path = list(path)
    if path and path[-1]["type"] == "close" and path[0]["type"] == "move":
        last = next((op for op in reversed(path) if "to" in op), None)
        if last is not None and np.linalg.norm(pt(last["to"]) - pt(path[0]["to"])) > 1e-6:
            path = path[:-1] + [{"type": "line", "to": path[0]["to"]}, path[-1]]
    out, cur = [], None
    for i, op in enumerate(path):
        if op["type"] == "move":
            cur = pt(op["to"]); out.append(op); continue
        if op["type"] == "close" or i not in by:
            if "to" in op: cur = pt(op["to"])
            out.append(op); continue
        e = {"p0": cur, "p3": pt(op["to"]), "c1": pt(op["cp1"]) if op["type"] == "curve" else None,
             "c2": pt(op["cp2"]) if op["type"] == "curve" else None}
        done = 0.0
        for t in sorted(by[i]):
            u = (t - done) / (1 - done)          # t along what is left of the op
            if e["c1"] is None:
                m = e["p0"] + (e["p3"] - e["p0"]) * u
                a, e = {"p0": e["p0"], "p3": m, "c1": None, "c2": None}, {"p0": m, "p3": e["p3"], "c1": None, "c2": None}
            else:
                a, e = split(e, u)
            out.append(_op(a)); done = t
        out.append(_op(e)); cur = e["p3"]
    return out


def _op(e):
    xy = lambda v: {"x": float(v[0]), "y": float(v[1])}
    if e["c1"] is None:
        return {"type": "line", "to": xy(e["p3"])}
    return {"type": "curve", "to": xy(e["p3"]), "cp1": xy(e["c1"]), "cp2": xy(e["c2"])}
