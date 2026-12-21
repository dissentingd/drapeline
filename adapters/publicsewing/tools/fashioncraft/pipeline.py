"""PublicSewing design -> FashionCraft drape and render, driven by a construction recipe.

    python tools\\fashioncraft\\pipeline.py RECIPE [steps] [--label NAME] [--option k=v ...] [--src EXPORT]

RECIPE is a file in tools/fashioncraft/recipes/ (or its name, e.g. pantry-jacket). Steps, in order
(default: all four):

  export    draft the design with PublicSewing's code (export-publicsewing.mjs) at the recipe's
            measurement set, measurement overrides and options (--option adds or overrides one)
  convert   build a FashionCraft project from the export: pieces unfolded, mirrored or joined,
            edges named, a flat start layout round the tuned body
  assemble  launch FashionCraft with that project, sew it (seams, sleeves, collar, folds, buttons),
            save it and bake FashionCraft's seam stiffness ratios into the saved file; close
  drape     launch FashionCraft with the bake, fasten, settle in the recipe's stages, check each
            stage, lower the arms, render; close. Writes <label>-summary.json.

Each launch opens the project from FashionCraft's command line (fashioncraft.exe PROJECT) and drives
the window over MCP: "Let AI agents use FashionCraft" must already be on (it persists). Only one
FashionCraft window may run at a time. The work folder is out/fashioncraft (FC_WORK).
"""
import base64, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from geom import pt, ops_to_edges, bez, split, sample_chain, fit_one, mirror, rev, line, split_path
from collar_turn import load as load_glb, collar_turn

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # FashionCraft's replies hold arrows and dashes
except Exception:
    pass
FC_DIR = Path(os.environ.get("FASHIONCRAFT_DIR", "fashioncraft"))
W = Path(os.environ.get("FC_WORK", REPO / "out" / "fashioncraft"))
W.mkdir(parents=True, exist_ok=True)
SEAM_K = 50000.0                      # FashionCraft's default seam stiffness, N/m^2
CHUNK_S, STILL_CM_S, MIN_S, MAX_S = 5.0, 0.5, 15.0, 240.0


# ------------------------------------------------------------------ recipe and export

def load_recipe(name):
    p = Path(name)
    if not p.exists():
        p = HERE / "recipes" / (name if name.endswith(".json") else name + ".json")
    return json.load(open(p, encoding="utf-8"))


def export_tag(R):
    return "".join(f"-{k}{v}" for k, v in {**R.get("measure", {}), **R.get("options", {})}.items())


def export_path(R):
    return REPO / "pilot" / R["design"] / f"{R['set']}{export_tag(R)}-source-pattern.json"


def export(R, out=None):
    cmd = ["node", str(REPO / "tools" / "export-publicsewing.mjs"), "--design", R["design"], "--set", R["set"],
           "--publicsewing", str(Path(os.environ.get("PUBLICSEWING_DIR", REPO.parents[2] / "publicsewing")))]
    for k, v in R.get("measure", {}).items():
        cmd += ["--measure", f"{k}={v}"]
    for k, v in R.get("options", {}).items():
        cmd += ["--option", f"{k}={json.dumps(v)}"]
    cmd += ["--out", str(out or export_path(R))]
    print(" ".join(cmd)); subprocess.run(cmd, check=True, cwd=REPO)


SLEEVE_CLEAR_MM = 40


def render_sleeves(R):
    """Render-only: draft the sleeves to end clear of the hand. Drafted to the wrist (shoulderToWrist,
    plus the design's sleeveLengthBonus), a cuff catches the hand as the arms come down and the forearm
    passes through the sleeve (frock coat: 1,443-18,049 kPa; with the cuff 4 cm above the wrist,
    2.8 kPa and every seam closed). The design as published is unchanged: this overrides the
    measurement for the drape only, so that shoulderToWrist x (1 + sleeveLengthBonus) is the body's
    shoulderToWrist less recipe["render"]["sleeve_clear_mm"] (default 40; 0 turns it off). Sets
    R["measure"]["shoulderToWrist"] and R["render_adjusted"], which the drape's summary reports.
    A possible pattern change, for review."""
    clear = (R.get("render") or {}).get("sleeve_clear_mm", SLEEVE_CLEAR_MM)
    if not R.get("sleeves") or not clear or "shoulderToWrist" in R.get("measure", {}):
        return R
    probe = W / f"{R['design']}-sleeve-probe.json"
    export(R, probe)
    d = json.load(open(probe, encoding="utf-8"))
    stw = d["measurements"]["shoulderToWrist"]
    bonus = float((d.get("resolvedOptions") or {}).get("sleeveLengthBonus") or 0.0)
    if stw * (1 + bonus) <= stw - clear:
        # already clear of the wrist (a short sleeve: the t-shirt's bonus is negative, and dividing by
        # it drafted shoulderToWrist 1,475 mm, a full-length sleeve that caught the hand)
        print(f"render only: sleeves already {stw * -bonus:.0f} mm clear of the wrist (sleeveLengthBonus {bonus}); unchanged")
        # marked done, so the container (no node to export with) does not probe again
        return dict(R, render=dict(R.get("render") or {}, sleeve_clear_mm=0))
    to = round((stw - clear) / (1 + bonus))
    print(f"render only: sleeves {clear} mm clear of the wrist, shoulderToWrist {stw} -> {to} mm (sleeveLengthBonus {bonus})")
    return dict(R, measure=dict(R.get("measure", {}), shoulderToWrist=to),
                render_adjusted={"shoulderToWrist_mm": [stw, to], "sleeveLengthBonus": bonus, "sleeve_clear_mm": clear})


# ------------------------------------------------------------------ convert

def kabsch(src, dst):
    """Rigid 2D transform (rotation + translation) taking src points onto dst, least squares."""
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
    Rm = Vt.T @ D @ U.T
    return Rm, cd - Rm @ cs


def resample(pts, n=200):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    u = np.linspace(0, s[-1], n)
    return np.c_[np.interp(u, s, pts[:, 0]), np.interp(u, s, pts[:, 1])]


def split_any(e, t):
    if e["c1"] is None:
        m = e["p0"] + (e["p3"] - e["p0"]) * t
        return line(e["p0"], m), line(m, e["p3"])
    return split(e, t)


def split_chain_half(chain):
    """Split a chain of edges at half its length: (first part, second part)."""
    lens = [float(np.sum(np.linalg.norm(np.diff(bez(e, np.linspace(0, 1, 200)), axis=0), axis=1))) for e in chain]
    half, acc = sum(lens) / 2, 0.0
    for k, (e, L) in enumerate(zip(chain, lens)):
        if acc + L >= half:
            ts = np.linspace(0, 1, 2001); pts = bez(e, ts)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            t = float(ts[np.searchsorted(s, half - acc)])
            x, y = split_any(e, t)
            return chain[:k] + [x], [y] + chain[k + 1:]
        acc += L


def placed(chain_b, seam_b, seam_a, fit, label, report):
    """Mirror a part of the second piece and move it rigidly so seam_b meets seam_a (fit 'ends': their
    ends meet; otherwise least squares). Returns the transformed edges, traversed the other way round."""
    sa = resample(sample_chain(seam_a)); M = np.diag([-1.0, 1.0])
    sb = resample(sample_chain(seam_b)) @ M.T
    if fit == "ends":
        Rm, t = kabsch(sb[[0, -1]], sa[[0, -1]])
    elif fit == "top":
        # the seam's top (cap) ends meet; the rotation about that point is a least-squares fit, so the
        # cap keeps its draft and what the elbow cannot hold opens at the wrist
        ia = 0 if sa[0, 1] < sa[-1, 1] else -1; ib = 0 if sb[0, 1] < sb[-1, 1] else -1
        H = (sb - sb[ib]).T @ (sa - sa[ia]); U, _, Vt = np.linalg.svd(H)
        Rm = Vt.T @ np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        t = sa[ia] - Rm @ sb[ib]
    else:
        Rm, t = kabsch(sb, sa)
    T = lambda v: None if v is None else Rm @ (M @ v) + t
    resid = np.linalg.norm(sb @ Rm.T + t - sa, axis=1)
    report.append(f"{label}: seam mismatch max {resid.max():.1f} mm (ends {resid[0]:.1f}, {resid[-1]:.1f})")
    return [rev({k: T(v) for k, v in e.items()}) for e in reversed(chain_b)]


def two_piece_sleeve(P, spec, report):
    """A two-piece sleeve made one, as a one-piece sleeve is cut: the undersleeve split down its middle
    (cap to hem), each half mirrored and joined to the topsleeve along its own seam (forearm, hind-arm).
    The cap's top stays in the middle and the sleeve closes under the arm, as set_sleeve wraps it. The
    seams' bend at the elbow cannot stay in one flat piece: the mismatch is reported."""
    J = spec["two_piece"]
    A = src_edges(P, spec["source"], spec); B = src_edges(P, J["under"], spec)
    a = {k: [A[i] for i in v] for k, v in J["a"].items()}; b = {k: [B[i] for i in v] for k, v in J["b"].items()}
    # a piece whose outline runs the other way round: each stretch reversed, so the hind-arm seam runs
    # wrist to top, the cap hind to forearm, the forearm seam top to wrist, the hem forearm to hind
    for key, part in (("a", a), ("b", b)):
        if key in J.get("reversed", []):
            for k in part:
                part[k] = [rev(e) for e in reversed(part[k])]
    cap_h, cap_f = split_chain_half(b["cap"])        # hind half of the under cap, forearm half
    hem_f, hem_h = split_chain_half(b["hem"])        # the under hem runs forearm -> hind
    cut_top, cut_bot = cap_h[-1]["p3"], hem_f[-1]["p3"]
    # undersleeve outline: hind (wrist -> top), cap (hind -> forearm), forearm (top -> wrist), hem (forearm -> hind)
    half_h = hem_h + b["hind"] + cap_h + [line(cut_top, cut_bot)]
    half_f = cap_f + b["forearm"] + hem_f + [line(cut_bot, cut_top)]
    fit = J.get("fit", "ends"); fit = fit if isinstance(fit, dict) else {"hind": fit, "forearm": fit}
    H = placed(half_h, b["hind"], a["hind"], fit["hind"], "undersleeve hind half to topsleeve", report)
    F = placed(half_f, b["forearm"], a["forearm"], fit["forearm"], "undersleeve forearm half to topsleeve", report)
    # reversed: H = [cut(bot->top), cap_h..., hind (dropped), hem_h...]; F likewise
    nh, nf = len(hem_h), len(cap_f)
    H_cut, H_cap, H_hem = H[0], H[1:1 + len(cap_h)], H[1 + len(cap_h) + len(b["hind"]):]
    F_cut, F_hem, F_cap = F[0], F[1:1 + len(hem_f)], F[1 + len(hem_f) + len(b["forearm"]):]
    def j(p, q, name):
        g = float(np.linalg.norm(q - p)); report.append(f"sleeve join gap at {name}: {g:.1f} mm")
        return [line(p, q)] if g >= 3.0 else []    # a shorter edge meshes into slivers: snap it instead
    def snap(chain):
        for e1, e2 in zip(chain, chain[1:]):
            d = e1["p3"] - e2["p0"]
            if np.linalg.norm(d) > 1e-9:
                e2["p0"] = e2["p0"] + d
                if e2["c1"] is not None: e2["c1"] = e2["c1"] + d
        return chain
    ti = J.get("top_index", 1)          # how many of the topsleeve's cap ops come before its top
    groups = [
        ("cap-b", H_cap + j(H_cap[-1]["p3"], a["cap"][0]["p0"], "hind top") + a["cap"][:ti], True),
        ("cap-f", a["cap"][ti:], True),
        ("cap-u", j(a["cap"][-1]["p3"], F_cap[0]["p0"], "forearm top") + F_cap, True),
        ("underarm-f", [F_cut], False),
        ("hem", F_hem + j(F_hem[-1]["p3"], a["hem"][0]["p0"], "forearm wrist") + a["hem"]
                + j(a["hem"][-1]["p3"], H_hem[0]["p0"], "hind wrist") + H_hem, False),
        ("underarm-b", [H_cut], False),
    ]
    flat = snap([e for _, ch, _ in groups for e in ch])
    assert np.linalg.norm(flat[-1]["p3"] - flat[0]["p0"]) < 1e-6, "two-piece sleeve outline does not close"
    return groups


MERGE_MAX_MM = 12.0    # a group merged into one cubic only when it stays this close to the draft


def group_edges(name, chain, merge, report, label):
    if merge and len(chain) > 1:
        e, err = fit_one(chain)
        if err <= MERGE_MAX_MM:
            report.append(f"{label} {name}: {len(chain)} curves -> 1, max deviation {err:.2f} mm")
            return [(name, e)]
        # one cubic cannot follow it (the dolman cape's shoulder-to-hem seam over the arm: 162 mm
        # off; the suit jacket's body seams: 22-27 mm): kept as its curves, sewn in order
        report.append(f"{label} {name}: {len(chain)} curves kept (one would be {err:.0f} mm off)")
    if len(chain) == 1:
        return [(name, chain[0])]
    return [(f"{name}-{k + 1}", e) for k, e in enumerate(chain)]   # FashionCraft refuses "~" in edge names


def mark_ops(P, source, spec):
    """A pocket's outline as path ops in its host's draft frame, top edge first: a drawn mark
    (spec["path"]: a patch pocket), or a welt's band built from its mouth line (spec["welt"], a level
    line; spec["welt_height_mm"] high, standing above it)."""
    if spec.get("welt"):
        (x0, y0), (x1, y1) = [(o["to"]["x"], o["to"]["y"]) for o in P[source]["paths"][spec["welt"]] if "to" in o][:2]
        if x0 > x1:
            x0, x1 = x1, x0
        y, h = (y0 + y1) / 2, spec.get("welt_height_mm", 25.0)
        to = lambda x, y_: {"x": x, "y": y_}
        return [{"type": "move", "to": to(x1, y - h)}, {"type": "line", "to": to(x0, y - h)},
                {"type": "line", "to": to(x0, y)}, {"type": "line", "to": to(x1, y)}, {"type": "close"}]
    return P[source]["paths"][spec["path"]]


def src_edges(P, name, spec):
    """A source piece's edges by op index, after the recipe's splits of it (spec["splits"][name]).
    spec["path"]: the outline is one of the piece's drawn paths instead (a patch pocket's placement
    mark on the front), whose "close" back to its start is an edge too."""
    if spec.get("path") or spec.get("welt"):
        path = [dict(op) for op in mark_ops(P, name, spec)]
        start = next(op["to"] for op in path if op["type"] == "move")
        last = [op["to"] for op in path if op["type"] in ("line", "curve")][-1]
        if path[-1]["type"] == "close" and (abs(last["x"] - start["x"]) > 1e-6 or abs(last["y"] - start["y"]) > 1e-6):
            path.insert(len(path) - 1, {"type": "line", "to": dict(start)})
        return ops_to_edges(path)
    return ops_to_edges(split_path(P[name]["sewingPath"], (spec.get("splits") or {}).get(name)))


def outline(P, spec, report):
    """The piece's edges in outline order, as [(edge name, group, edge)]."""
    if "two_piece" in spec:
        groups = two_piece_sleeve(P, spec, report)
    else:
        E = src_edges(P, spec["source"], spec)
        groups = [(g[0], [E[i] for i in g[1]], len(g) > 2 and g[2] == "merge") for g in spec["edges"]]
        # dart legs drawn straight, tip to base (make_recipe's "chord")
        groups = [(n, [line(ch[0]["p0"], ch[-1]["p3"])], False) if n in spec.get("chord", []) else (n, ch, m)
                  for n, ch, m in groups]
    out = []
    for name, chain, merge in groups:
        out += [(n, name, e) for n, e in group_edges(name, chain, merge, report, spec["source"])]
    return out


def copies(pid, spec, edges):
    """[(copy id, mirrored, [(edge name, group, edge)])]"""
    if spec["make"] == "unfold":
        assert abs(edges[0][2]["p0"][0]) < 1e-6 and abs(edges[-1][2]["p3"][0]) < 1e-6, f"{pid}: outline must start and end on the fold"
        # the half's side goes on the group's name, before any sub-edge number: side-r-1
        sfx = lambda n, g, s: g + s + n[len(g):]
        right = [(sfx(n, g, "-r"), g + "-r", e) for n, g, e in edges]
        left = [(sfx(n, g, "-l"), g + "-l", mirror(e)) for n, g, e in reversed(edges)]
        return [(pid, False, right + left)]
    if spec["make"] == "pair":
        return [(f"{pid}-a", False, edges), (f"{pid}-b", True, [(n, g, mirror(e)) for n, g, e in reversed(edges)])]
    return [(pid, False, edges)]


def crossings(edges, n=24):
    """Pairs of edges whose sampled curves cross (FashionCraft refuses a self-intersecting outline)."""
    segs = [bez(e, np.linspace(0, 1, n)) for _, _, e in edges]
    def cross(p, q, r, s):
        d = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return d(p, q, r) * d(p, q, s) < 0 and d(r, s, p) * d(r, s, q) < 0
    out = []
    m = len(segs)
    for i in range(m):
        for j in range(i + 1, m):
            A, B = segs[i], segs[j]
            hit = any(cross(A[k], A[k + 1], B[l], B[l + 1]) for k in range(n - 1) for l in range(n - 1)
                      if not ((j == i + 1 and k == n - 2 and l == 0) or (i == 0 and j == m - 1 and k == 0 and l == n - 2)))
            if hit:
                out.append((edges[i][0], edges[j][0]))
    return out


def straighten_loops(cid, edges, report):
    """A free edge whose curve comes back within 1 mm of itself (a near-cusp in the draft) makes
    FashionCraft refuse the outline as self-intersecting: draw it as its chord."""
    out = []
    for n, g, e in edges:
        if e["c1"] is not None and g.startswith("edge"):
            s_ = bez(e, np.linspace(0, 1, 80))
            D = np.linalg.norm(s_[:, None] - s_[None], axis=2)
            k = np.arange(80); D[np.abs(k[:, None] - k[None]) < 8] = 9
            if D.min() < 1.0:
                report.append(f"{cid} {n}: its curve folds back on itself ({D.min():.2f} mm); drawn straight")
                e = line(e["p0"], e["p3"])
        out.append((n, g, e))
    return out


def near_touch(edges, tol=1.0):
    """The closest approach (mm) of two parts of the outline that are not neighbours along it."""
    P_ = np.vstack([bez(e, np.linspace(0, 1, 40))[:-1] for _, _, e in edges])
    n = len(P_); D = np.linalg.norm(P_[:, None] - P_[None], axis=2)
    k = np.arange(n); far = np.abs(k[:, None] - k[None]) % n; far = np.minimum(far, n - far)
    D[far < 6] = 9e9
    i = np.unravel_index(np.argmin(D), D.shape)
    return float(D[i]), edges[i[0] // 39][0], edges[i[1] // 39][0]


FINAL_EDGES = {}
DART_PAIRS = {}    # copy id -> its internal darts, each two rims to sew (hole_of)
DART_HALF = 4      # straight segments from a dart's tip to its widest point, each side (holes are straight)


def dart_rims(ops, half=DART_HALF):
    """An internal dart (a closed path inside the piece, draft mm) as its two sides, each from one tip
    to the other through its widest point, in 2 x half straight segments of equal length on both
    sides: (rim1, rim2), arrays of 2 x half + 1 points sharing their ends."""
    pts, cur = [], None
    for op in ops:
        if op["type"] in ("move", "line"):
            cur = pt(op["to"]); pts.append(cur)
        elif op["type"] == "curve":
            e = {"p0": cur, "c1": pt(op["cp1"]), "c2": pt(op["cp2"]), "p3": pt(op["to"])}
            pts += list(bez(e, np.linspace(0, 1, 60))[1:]); cur = e["p3"]
    Q = np.array(pts)
    if np.linalg.norm(Q[0] - Q[-1]) < 0.5:
        Q = Q[:-1]
    D = np.linalg.norm(Q[:, None] - Q[None], axis=2)
    i, j = np.unravel_index(np.argmax(D), D.shape)
    i, j = min(i, j), max(i, j)
    r1, r2 = Q[i:j + 1], np.vstack([Q[i::-1], Q[:j - 1:-1]])          # both from tip i to tip j
    ax = (Q[j] - Q[i]) / np.linalg.norm(Q[j] - Q[i])
    def resample(r):
        off = np.abs(ax[0] * (r[:, 1] - Q[i][1]) - ax[1] * (r[:, 0] - Q[i][0]))
        w = int(np.argmax(off))
        out = []
        for seg in (r[:w + 1], r[w:]):
            L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))])
            t = np.linspace(0, L[-1], half + 1)
            out.append(np.column_stack([np.interp(t, L, seg[:, 0]), np.interp(t, L, seg[:, 1])]))
        return np.vstack([out[0], out[1][1:]])
    return resample(r1), resample(r2)


def hole_of(name, r1, r2, outline_area):
    """A hole for FashionCraft from a dart's rims: its points and edge names (wound against the
    outline), and the dart to sew: each rim as a chain of edges from one tip to the other, with
    whether each rim's edges run against that way in the hole (sewn reversed)."""
    n = len(r1) - 1
    pts = list(r1) + list(r2[-2:0:-1])
    names = [f"{name}-a{k}" for k in range(1, n + 1)] + [f"{name}-b{k}" for k in range(n, 0, -1)]
    P_ = np.array(pts)
    area = 0.5 * np.sum(P_[:, 0] * np.roll(P_[:, 1], -1) - np.roll(P_[:, 0], -1) * P_[:, 1])
    if (area > 0) == (outline_area > 0):
        # reversed: the edge from point i to i+1 becomes the one from m-1-i to m-2-i
        m = len(pts)
        names = [names[(m - 2 - k) % m] for k in range(m)]
        pts = pts[::-1]
        flipped = True
    else:
        flipped = False
    # as drawn (not flipped), rim a's edges run tip to tip and rim b's back
    return pts, names, {"a": [f"{name}-a{k}" for k in range(1, n + 1)], "b": [f"{name}-b{k}" for k in range(1, n + 1)],
                        "a_reversed": flipped, "b_reversed": not flipped}


def make_panel(cid, edges, report=None, darts=()):
    edges = straighten_loops(cid, edges, report if report is not None else [])
    d_, e1, e2 = near_touch(edges)
    assert d_ >= 0.8, f"{cid}: outline touches itself ({d_:.2f} mm, {e1} and {e2}); FashionCraft would refuse it"
    bad = crossings(edges)
    assert not bad, f"{cid}: outline crosses itself at {bad}"
    for (n1, _, e1), (n2, _, e2) in zip(edges, edges[1:] + edges[:1]):
        assert np.allclose(e1["p3"], e2["p0"], atol=1e-6), (cid, n1, n2, e1["p3"], e2["p0"])
    pts = np.array([e["p0"] for _, _, e in edges])
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if area < 0:   # FashionCraft's outlines run clockwise on screen (y down)
        edges = [(n, g, rev(e)) for n, g, e in reversed(edges)]
        pts = np.array([e["p0"] for _, _, e in edges])
        area = -area
    holes, dart_pairs = [], []
    for name, r1, r2 in darts:
        hp, hn, dart = hole_of(name, r1, r2, area)
        holes.append((hp, hn)); dart_pairs.append(dart)
    # each edge as the panel has it, in the copy's draft mm: facings are sewn where edges coincide
    FINAL_EDGES[cid] = {n: [None if e[k] is None else np.asarray(e[k]).tolist() for k in ("p0", "c1", "c2", "p3")] for n, _, e in edges}
    mn = pts.min(0)
    sh = lambda v: ((v - mn) / 1000.0).tolist()
    size = (pts.max(0) - mn) / 1000.0
    groups = {}
    for n, g, _ in edges:
        groups.setdefault(g, []).append(n)
    panel = {"id": cid, "name": cid, "pattern": {"width": float(size[0]), "height": float(size[1]), "nx": 1, "ny": 1},
             "polygon": {"points": [sh(p) for p in pts], "edges": [n for n, _, _ in edges], "subdivisions": 2,
                         "meshing": {"target_edge_m": 0.025, "anisotropy": 1.0, "axis_degrees": 0.0,
                                     "min_angle_degrees": 25.0, "max_vertices": 20000},
                         "curves": {n: [sh(e["c1"]), sh(e["c2"])] for n, _, e in edges if e["c1"] is not None}},
             "fabric": "woven-reference", "grain_degrees": 90.0, "pins": []}
    if holes:
        panel["polygon"]["holes"] = [{"points": [sh(np.asarray(p)) for p in hp], "edges": hn} for hp, hn in holes]
    DART_PAIRS[cid] = dart_pairs
    return panel, mn, groups, size


def convert(R, src, top, label):
    d = json.load(open(src, encoding="utf-8"))
    P = d["pieces"]
    report, panels, meta = [], [], {"source": str(src), "top": top, "pieces": {}}
    if R.get("shoulder_point"):          # [piece, named point]: where a sleeve's cap top should start, in height
        pc, pnm = R["shoulder_point"]
        meta["shoulder_y"] = top - d["pieces"][pc]["namedPoints"][pnm]["y"] / 1000.0
    elif R.get("shoulder_drop_mm") is not None:
        meta["shoulder_y"] = top - R["shoulder_drop_mm"] / 1000.0
    for pid, spec in R["pieces"].items():
        rims = [(pn, *dart_rims(P[spec["source"]]["paths"][pn])) for pn in spec.get("darts", [])]
        for cid, mirrored, edges in copies(pid, spec, outline(P, spec, report)):
            fx = lambda r: r * np.array([-1.0, 1.0])
            if spec["make"] == "unfold":       # both halves in one panel
                darts = [(f"{pn}-r", r1, r2) for pn, r1, r2 in rims] + [(f"{pn}-l", fx(r1), fx(r2)) for pn, r1, r2 in rims]
            else:
                darts = [(pn, fx(r1) if mirrored else r1, fx(r2) if mirrored else r2) for pn, r1, r2 in rims]
            panel, mn, groups, size = make_panel(cid, edges, report, darts)
            if spec.get("mesh_mm"):
                # a finer mesh for one piece (a dart's point on a 25 mm mesh closes as a pinch)
                panel["polygon"]["meshing"]["target_edge_m"] = spec["mesh_mm"] / 1000.0
                report.append(f"{cid}: meshed at {spec['mesh_mm']} mm")
            if darts:
                report.append(f"{cid}: {len(darts)} dart(s) cut out as holes, {sum(len(x['a']) for x in DART_PAIRS[cid])} segments a side")
            sx = -1 if mirrored else 1
            plane = spec.get("plane", "parked")
            # shift_mm: the draft point that goes to the centre line (x) and the high shoulder point's
            # height (y), for drafts in other frames than Brian's (centre at x 0, hps at y 0)
            shx, shy = spec.get("shift_mm", [0.0, 0.0])
            x, y = (mn[0] - sx * shx) / 1000.0, top - (mn[1] - shy) / 1000.0
            if plane == "front":
                # outer front 6 cm clear of the inner one; a single front (cut on the fold) between
                z = 0.40 if spec.get("make") != "pair" else (0.43 if cid.endswith("-a") == (spec.get("outer", "a") == "a") else 0.37)
                tr = [x, y, z]
            elif plane == "back":
                tr = [x, y, -0.15 if spec.get("make") != "pair" or cid.endswith("-a") else -0.17]
            elif plane == "side":
                # edge on at the side of the torso, between it and the slanting arm, its top at the
                # armpit: started behind the back, a side body's top lay behind the upper arm and the
                # side seams closed round the arm, leaving it outside the armhole. Turned a quarter
                # about the vertical so the board's front edge points forward.
                xo = spec.get("side_x_m", 0.24) * (-1 if mirrored else 1)
                rot = [0.0, -90.0 if not mirrored else 90.0, 0.0]
                zf = -size[0] / 2 if not mirrored else size[0] / 2
                # 3 cm under the armpit: level with it, the top corners started touching the body
                panel["placement"] = {"translation": [float(xo), float(y - spec.get("side_drop_m", 0.03)), float(zf)], "rotation_degrees": rot}
                tr = None
            elif plane == "collar" or cid.startswith("collar"):
                tr = [-size[0] / 2, top + 0.045, -0.18]
            else:                                              # parked: set_sleeve places it
                tr = [0.9, 1.2, 0.0] if not mirrored else [-1.4, 1.2, 0.0]
            if spec.get("on"):
                # a patch pocket cut from its host's mark, or a facing: the same draft frame, so the
                # host's start put 6 mm outside it (a facing: inside)
                host = spec["on"] if spec.get("make") != "pair" else f"{spec['on']}-{cid[-1]}"
                hp = meta["pieces"][host]["placement"]["translation"]
                out = (0.006 if hp[2] >= 0 else -0.006) * (-1 if spec.get("inside") else 1)
                tr = [x, y, hp[2] + out]
            if tr is not None:
                if plane in ("front", "back") and spec.get("offset_out_m"):
                    tr[2] += spec["offset_out_m"] * (1 if plane == "front" else -1)
                panel["placement"] = {"translation": [float(v) for v in tr], "rotation_degrees": [0.0, 0.0, 0.0]}
            panels.append(panel)
            src_name = spec["source"]
            meta["pieces"][cid] = {"source": src_name, "mirrored": mirrored, "offset_mm": mn.tolist(), "groups": groups,
                                   "size_m": size.tolist(), "placement": panel["placement"]}
            meta["pieces"][cid]["edges_mm"] = FINAL_EDGES.get(cid, {})
            if DART_PAIRS.get(cid):
                meta["pieces"][cid]["darts"] = DART_PAIRS[cid]
            if spec.get("on") and (spec.get("path") or spec.get("welt")):
                meta["pieces"][cid]["pocket"] = {"on": host, "piece": pid, **{k: spec[k] for k in ("path", "welt", "welt_height_mm") if k in spec}}
            elif spec.get("on") and spec.get("inside"):
                meta["pieces"][cid]["facing"] = {"on": host, "piece": pid}
    base = json.load(open(HERE / "project-base.json", encoding="utf-8"))
    proj = {k: v for k, v in base.items() if k != "fabrics"}
    out = W / f"{label}.json"
    assets = W / (out.name + ".assets"); assets.mkdir(exist_ok=True)
    shutil.copyfile(FC_DIR / "assets" / "makehuman" / "mannequin.obj", assets / "mannequin.obj")
    proj["avatar_path"] = f"{out.name}.assets/mannequin.obj"
    proj["template"] = {"format": "clothcraft-template", "version": 2, "name": f"PublicSewing {R['design']}, {R['set']}",
                        "fabrics": base["fabrics"], "panels": panels, "seams": []}
    json.dump(proj, open(out, "w", encoding="utf-8"), indent=1)
    json.dump(meta, open(W / f"{label}.meta.json", "w", encoding="utf-8"), indent=1)
    print("\n".join(report)); print("wrote", out, [(p["id"], len(p["polygon"]["edges"])) for p in panels])
    return out


def board_cm(meta, cid, x_mm, y_mm):
    """A draft point of a piece's source to the copy's board, in cm (x right, y down from the board's top)."""
    m = meta["pieces"][cid]
    x = -x_mm if m["mirrored"] else x_mm
    return [round((x - m["offset_mm"][0]) / 10, 3), round((y_mm - m["offset_mm"][1]) / 10, 3)]


# ------------------------------------------------------------------ the window

class Window:
    """FashionCraft's window, launched with a project on its command line and driven over MCP."""

    def __init__(self, project, log_name):
        from fcmcp import FC
        if os.name == "nt":
            running = "fashioncraft.exe" in subprocess.run(["tasklist", "/FI", "IMAGENAME eq fashioncraft.exe"], capture_output=True, text=True).stdout
        else:   # drapeline's container (docker/), on its virtual display
            running = subprocess.run(["pgrep", "-x", "fashioncraft"], capture_output=True).returncode == 0
        if running:
            raise SystemExit("A FashionCraft window is already open: close it first (one window at a time).")
        self.log = open(W / f"{log_name}.log", "a", encoding="utf-8")
        self.project = Path(project)
        self.proc = subprocess.Popen([str(FC_DIR / ("fashioncraft.exe" if os.name == "nt" else "fashioncraft")), str(project)], cwd=FC_DIR)
        t0 = time.time()
        time.sleep(10)
        while True:
            if self.proc.poll() is not None:
                raise SystemExit(f"FashionCraft exited ({self.proc.returncode}) while opening {project}: run it by hand to see why")
            try:
                self.fc = FC(headless=False)
                r = self.fc.call("scene_summary", full=True)
                txt = "\n".join(r.get("text", []))
                if not r.get("isError") and ('"panels"' in txt or '"pieces"' in txt):
                    break
                self.fc.close()
            except Exception as e:
                txt = str(e)
            if time.time() - t0 > 120:
                self.proc.kill(); raise SystemExit(f"FashionCraft did not come up with {project}: {txt[:300]}")
            time.sleep(3)
        self.note(f"launched with {project} in {time.time() - t0:.0f} s")

    def note(self, s):
        print(s, flush=True); self.log.write(s + "\n"); self.log.flush()

    def call(self, tool, **a):
        t0 = time.time(); r = self.fc.call(tool, **a); dt = time.time() - t0
        txt = "\n".join(r.get("text", [])) if "text" in r else json.dumps(r)
        bad = r.get("isError") or "error" in r
        self.note(f"[{dt:5.1f}s] {'ERR ' if bad else ''}{tool} {json.dumps(a)[:200]}\n    -> {txt[:400]}")
        return r, txt

    def save(self, name):
        _, txt = self.call("save_project", name=name, overwrite=True)
        return Path(re.search(r"Saved a copy at (.+?\.json)", txt).group(1))

    def template(self, name):
        return json.load(open(self.save(name), encoding="utf-8"))["template"]

    def seam_ids(self):
        return [x["id"] for x in json.loads(self.call("scene_summary", full=True)[1]).get("seams", [])]

    def detail(self, piece):
        return json.loads(self.call("piece_detail", piece=piece)[1])

    def pose(self, joints, reset=False):
        for _ in range(10):
            _, txt = self.call("pose_joints", joints=joints, reset=reset)
            if "Wait" not in txt:
                return
            time.sleep(3)

    def shot(self, label, stage, view):
        r = self.fc.call("camera", view=view, frame=True, screenshot=True)
        for im in r.get("images", []):
            open(W / f"{label}-{stage}-{view}.png", "wb").write(base64.b64decode(im["data"]))

    def close(self):
        try:
            self.fc.close()
        finally:
            self.proc.terminate()
            try: self.proc.wait(20)
            except Exception: self.proc.kill()
        self.note("window closed")


# ------------------------------------------------------------------ assembly

def seam_side(meta, refs):
    """One side of a recipe seam, its groups put in the order that follows on: a side split into
    runs round a dart is listed in draft order, but conversion turns a whole outline round when it
    winds the wrong way (the shell top's front: its right half's side seam ran dart to hem, then
    jumped back to the armhole, and sewed twisted). Each edge keeps its own direction."""
    if len(refs) < 2:
        return list(refs)
    def ends(r):
        m = meta["pieces"][r[0]]; names = m["groups"][r[1]]
        return np.asarray(m["edges_mm"][names[0]][0], float), np.asarray(m["edges_mm"][names[-1]][3], float)
    def jumps(order):
        E = [ends(r) for r in order]
        return sum(np.linalg.norm(E[i][1] - E[i + 1][0]) for i in range(len(E) - 1)
                   if order[i][0] == order[i + 1][0])
    return list(refs) if jumps(refs) <= jumps(refs[::-1]) + 0.5 else list(refs[::-1])


def segs(meta, refs):
    """[[copy id, group], ...] -> sew's chain of segments, each group expanded to its edges in order."""
    out = []
    for cid, g in refs:
        out += [{"piece": cid, "segment": n} for n in meta["pieces"][cid]["groups"][g]]
    return out


def one(meta, cid, g):
    names = meta["pieces"][cid]["groups"][g]
    assert len(names) == 1, f"{cid} {g} must be one edge (merge it in the recipe): {names}"
    return names[0]


def set_avatar(w, R):
    BJ = json.load(open(HERE / R["body"], encoding="utf-8")); B = BJ["settings"]
    w.call("avatar_maker", sex=BJ.get("sex", "male"), height_cm=B["height_cm"], make=True,
           measures={k: B[k] for k in ("napetowaist-dist", "neck-circ", "shoulder-dist", "upperarm-circ", "wrist-circ")})
    w.call("set_avatar", measurements_cm={"height": B["height_cm"], **{k: B[k] for k in ("bust", "waist", "hip", "arm", "inseam")}})


USED = {}     # sleeve -> "set_sleeve" or "place", as assemble set it (kept in the bake's build notes)


def set_sleeves(w, R, meta, taper, sew=True, widen=(1.2, 1.35)):
    """Each sleeve by set_sleeve, or (method "place") placed on its upper-arm anchor and sewn here.
    set_sleeve refuses a sleeve it cannot start clear of the arm, which a fitted sleeve on this body
    can be; place_piece's arm anchors start it 2 cm off the skin, half wrapped over the arm."""
    for s in R["sleeves"]:
        sl = s["sleeve"]
        if s.get("method") == "auto":
            # set_sleeve when it will take the sleeve; otherwise placed on the arm and sewn here
            cap = [one(meta, sl, "cap-f"), one(meta, sl, "cap-b")]
            arm = segs(meta, s["armhole"])
            ok = False
            if sew and len(arm) <= 4:
                before = set(w.seam_ids())
                r, txt = w.call("set_sleeve", sleeve=sl, side=s["side"], cap=cap, armhole=arm,
                                underarm=[one(meta, sl, "underarm-f"), one(meta, sl, "underarm-b")])
                ok = not (r.get("isError") or "error" in r)
                widened = None
                if not ok and "arm" in s and "start clear" in txt:
                    # too fitted for set_sleeve to start clear of the arm: widen it for the placement,
                    # then back to its own width (it keeps set_sleeve's start round the arm)
                    cur = 1.0
                    for k in widen:
                        # from the width a refused scale-back left it at
                        w.call("edit", op="ScalePanel", fields={"panel": sl, "scale": [k / cur, 1.0]})
                        # no underarm here: scaled, its two edges differ by a fraction of a mm and
                        # set_sleeve refuses the seam; it is sewn below
                        r, txt = w.call("set_sleeve", sleeve=sl, side=s["side"], cap=cap, armhole=arm)
                        cur = scale_back(w, sl, k, s["side"])
                        if not (r.get("isError") or "error" in r) and (cur == 1.0 or k == widen[-1]):
                            ok, widened = True, k
                            w.note(f"{sl}: placed by set_sleeve widened {k}x, then back to its width"
                                   if cur == 1.0 else f"{sl}: placed by set_sleeve widened {k}x; still {cur}x wide")
                            if cur != 1.0:
                                USED.setdefault("still_wide", {})[sl] = cur
                            # its live start is a tube round the arm; neither the saved bake nor an
                            # Arrange re-wrap reproduces it (reopened, it starts a nearly flat panel
                            # beside the arm, whatever the wrap), so the drape sets it again
                            break
                if ok and "arm" in s and (widened or len(s["armhole"]) > 2 or len(s.get("cap", [])) > 2):
                    # set_sleeve places the sleeve well round the arm, but with more pieces round the
                    # armhole than a front and a back (a yoke, a side body) it paired the cap out of
                    # order and the cap stayed ~13 cm open: keep its placement and underarm, sew the
                    # cap again round the armhole in order
                    new = [x for x in w.seam_ids() if x not in before]
                    caps = {one(meta, sl, g) for g in ("cap-f", "cap-b", "cap-u") if g in meta["pieces"][sl]["groups"]}
                    tp = w.template("sleeve-seams")
                    # by their edges: set_sleeve reuses the ids of seams it replaces
                    cap_seams = [sm["id"] for sm in tp["seams"] if
                                 any(ref_.get("panel") == sl and ref_.get("edge") in caps
                                     for ref_ in [sm["a"], sm["b"]] + sm.get("a_tail", []) + sm.get("b_tail", []))]
                    if cap_seams:
                        w.call("edit", op="RemoveSeams", fields={"seams": cap_seams})
                        sew_sleeve_loop(w, meta, s, underarm=bool(widened))
            if ok:
                USED[sl] = "set_sleeve widened" if widened else "set_sleeve"
                continue
            if not sew and USED.get(sl) != "place":
                continue
            USED[sl] = "place"
            s = dict(s, method="place", wrap_full=True)
        if s.get("method") == "place":
            c0 = s.get("clearance_cm", 2.0)
            # Refused now and then with an intersection elsewhere in the scene (the same faces at any
            # clearance); a moment's simulation and a reset clear it. Then more clearance, as FashionCraft asks.
            for k, clearance in enumerate((c0, c0, c0 + 0.5, c0 + 1.0)):
                if k == 1:
                    w.call("simulate", seconds=0.1, until_settled=False); w.call("command_run", key="simulation.reset")
                r, txt = w.call("place_piece", piece=sl, anchor=f"upper-arm-{s['side']}-outer", clearance_cm=clearance)
                if not (r.get("isError") or "error" in r):
                    break
            if r.get("isError") or "error" in r:
                raise RuntimeError(f"place_piece refused {sl}: {txt[:300]}")
            if s.get("wrap_full"):
                wrap_round_top(w, meta, sl, s["side"], meta.get("shoulder_y"), s.get("wrap_radius_m", 0.075))
            if sew:
                (sew_sleeve_loop if "arm" in s else sew_sleeve)(w, meta, s)
            continue
        cap = [n for g in s.get("cap", ["cap-f", "cap-b"]) for n in meta["pieces"][sl]["groups"][g]]
        r, txt = w.call("set_sleeve", sleeve=sl, side=s["side"], cap=cap,
                        armhole=segs(meta, s["armhole"]), underarm=[one(meta, sl, "underarm-f"), one(meta, sl, "underarm-b")])
        if r.get("isError") or "error" in r:
            raise RuntimeError(f"set_sleeve refused {sl}: {txt[:300]}")
    if taper:
        retaper(w, taper)


def scale_back(w, sl, k, side):
    """Scale a sleeve widened k times back to its own width; returns how wide it is left (1.0 when
    done). Shrinking can be refused when the cap's lower edge would end inside the armpit (the frock
    coat's right sleeve stayed 1.35x wide, its cap 65.8 cm in a 54.9 cm armhole). Then in steps, and
    between them the sleeve moved 1.5 cm down its arm (transform_piece moves it as placed; an
    Arrange would start it flat), up to three times; if it is still refused, the caller places it
    again at the next width. (A moment's run to let the cap move off the body instead dropped the
    sleeve before its underarm was sewn: 70 mm open. Placed again at 1.2x, its underarm stayed
    60 mm open.)"""
    cur, down = k, None
    for attempt in range(4):
        if attempt:
            if down is None:
                lm = json.load(open(next(Path(str(w.save("arm-dir")) + ".assets").glob("*measurements.json"))))["landmarks"]
                lr = "l" if side == "left" else "r"
                down = np.array(lm[f"joint-{lr}-elbow"]) - np.array(lm[f"joint-{lr}-shoulder"])
                down = down / np.linalg.norm(down)
            r, _ = w.call("transform_piece", piece=sl, space="3d", move_cm=(down * 1.5).round(2).tolist())
            if r.get("isError") or "error" in r:
                break
        for target in ((1.0,) if attempt == 0 else (round((cur + 1.0) / 2, 3), 1.0)):
            if target >= cur:
                continue
            r, _ = w.call("edit", op="ScalePanel", fields={"panel": sl, "scale": [target / cur, 1.0]})
            if r.get("isError") or "error" in r:
                break
            cur = target
        if cur == 1.0:
            if attempt:
                w.note(f"{sl}: back to its width after moving {1.5 * attempt} cm down the arm")
            return 1.0
    w.note(f"{sl}: scaling back refused, left {cur}x wide")
    return cur


def wrap_round_top(w, meta, sl, side, cap_top_y=None, tight_r=None):
    """place_piece wraps a sleeve about its board's centre line, and only its middle: a joined two-piece
    sleeve's cap top is not at the centre, so its underarm edges started unevenly and the tube closed
    behind the arm. Re-wrap it about the cap's top (where cap-b meets cap-f), its whole width on the same
    circle, moving the placement along the board's x direction (read from an exported mesh) so the wrap's
    line stays where place_piece put it."""
    tp = w.template("sleeve-wrap")
    pn = [p for p in tp["panels"] if p["id"] == sl][0]; wrap = tp["panel_wraps"][sl]
    dd = w.detail(sl)
    seg = {g["id"]: g for g in dd["segments"]}; pts = {q["index"]: (q["x"], q["y"]) for q in dd["points"]}
    cb, cf = seg[one(meta, sl, "cap-b")], seg[one(meta, sl, "cap-f")]
    top = ({cb["from_point"], cb["to_point"]} & {cf["from_point"], cf["to_point"]}).pop()
    top_x = pts[top][0] / 100.0
    ax = wrap["axis_x_m"]
    W_, H_ = pn["pattern"]["width"], pn["pattern"]["height"]
    # the board's x direction in the world, at the wrap's line: two vertices along the board's top row
    at = board_points(w, sl, side, W_, H_)
    d = at(ax + 0.02, 0.05) - at(ax - 0.02, 0.05)
    d = d / np.linalg.norm(d)
    tr = (np.array(pn["placement"]["translation"]) + d * (ax - top_x)).tolist()
    half = max(top_x, W_ - top_x)
    wrap = dict(wrap, axis_x_m=top_x, half_width_m=half, max_angle_degrees=min(180.0, float(np.degrees(half / wrap["radius_m"]))))
    w.note(f"{sl}: cap top at {top_x:.3f} m on the board (wrap centre was {ax:.3f}); board x in the world {np.round(d, 3).tolist()}")
    w.call("edit", op="Arrange", fields={"panel": sl, "placement": dict(pn["placement"], translation=tr), "wrap": wrap})
    if cap_top_y is not None:
        # place_piece starts the cap's top about at neck height; slide the sleeve down its arm until the
        # top is level with the bodice's shoulder point
        at = board_points(w, sl, side, W_, H_)
        top3 = at(top_x, 0.0); a = at(top_x, 0.20) - at(top_x, 0.05); a = a / np.linalg.norm(a)
        if a[1] < -0.1 and top3[1] > cap_top_y:
            move = a * ((top3[1] - cap_top_y) / -a[1])
            tr = (np.array(tr) + move).tolist()
            w.note(f"{sl}: cap top {top3[1]:.3f} m up, slid {np.linalg.norm(move):.3f} m down the arm to {cap_top_y:.3f} m")
            w.call("edit", op="Arrange", fields={"panel": sl, "placement": dict(pn["placement"], translation=tr), "wrap": wrap})
    if tight_r and tight_r < wrap["radius_m"]:
        # the anchor's circle (about 11 cm) wraps the sleeve only ~100 degrees each way, its underarm
        # edges at the sides of the arm, and the cap's lower part never got round under it (~10 cm
        # open). Tighten the circle about the same centre: move the sleeve inwards by the difference
        # (inwards: towards the middle of a chord across the top) and wrap it further round.
        at = board_points(w, sl, side, W_, H_)
        p_top = at(top_x, 0.05); mid = (at(top_x - 0.05, 0.05) + at(top_x + 0.05, 0.05)) / 2
        inward = (mid - p_top) / np.linalg.norm(mid - p_top)
        tr = (np.array(tr) + inward * (wrap["radius_m"] - tight_r)).tolist()
        wrap = dict(wrap, radius_m=tight_r, max_angle_degrees=min(180.0, float(np.degrees(half / tight_r))))
        w.note(f"{sl}: wrap tightened to {tight_r} m, {wrap['max_angle_degrees']:.0f} degrees each way")
        w.call("edit", op="Arrange", fields={"panel": sl, "placement": dict(pn["placement"], translation=tr), "wrap": wrap})


def board_points(w, sl, side, W_, H_):
    """World position of a board point (metres, x right, y down) of a placed piece, from an exported mesh;
    the piece is found by its board size and, for a pair, the side of the body it is on."""
    _, txt = w.call("export_garment", format="glb", name=f"wrap-{sl}")
    path = re.search(r"Exported (.+?\.glb)", txt).group(1)
    best = None
    for P, U in load_glb(path):
        size = U.max(0) - U.min(0)
        if abs(size[0] - H_) < 0.01 and abs(size[1] - W_) < 0.01 and (P[:, 0].mean() > 0) == (side == "left"):
            best = (P, U)
    P, U = best
    return lambda bx, by: P[np.argmin(np.linalg.norm(U - np.array([U.min(0)[0] + by, U.max(0)[1] - bx]), axis=1))]


def sew_sleeve_loop(w, meta, s, underarm=True):
    """The cap sewn into an armhole of any number of pieces, as one eased chain, and the underarm
    closed. s["arm"]: the armhole's segments in order round the arm, each [piece, group, neighbour
    group, "end"] (traversed to the point it shares with the neighbour); the shoulder point lies
    before s["arm"][s["shoulder_after"]]. s["cap"] likewise from the underarm's back edge over the top,
    which lies before s["cap"][s["top_after"]]. The armhole chain starts where the cap's top then meets
    the shoulder, in proportion."""
    cache, sl = {}, s["sleeve"]
    # each group may be several edges (oriented_chain); the shoulder and top split between groups
    armg = [[(pc, *x) for x in oriented_chain(w, meta, cache, pc, g, nb, wh)] for pc, g, nb, wh in s["arm"]]
    capg = [[(pc, *x) for x in oriented_chain(w, meta, cache, pc, g, nb, wh)] for pc, g, nb, wh in s["cap"]]
    S = sum(L for gr in armg[:s["shoulder_after"]] for _, _, L, _ in gr)
    T = sum(L for gr in capg[:s["top_after"]] for _, _, L, _ in gr)
    arm = [x for gr in armg for x in gr]; cap = [x for gr in capg for x in gr]
    La = [L for _, _, L, _ in arm]; Lc = [L for _, _, L, _ in cap]
    s0 = (S - T * sum(La) / sum(Lc)) % sum(La)
    def part(pc, e, L, r, a, b):
        lo, hi = (L - b, L - a) if r else (a, b)
        return ref(pc, e, lo, hi, L, rev=r)
    # the element holding s0, then round the loop, ending with that element's first part
    acc, k = 0.0, 0
    while acc + La[k] <= s0 and k < len(arm) - 1:
        acc += La[k]; k += 1
    cut = s0 - acc
    pc, e, L, r = arm[k]
    b_chain = [part(pc, e, L, r, cut, L)] if L - cut > 0.3 else []
    for m in list(range(k + 1, len(arm))) + list(range(0, k)):
        pm_, em, Lm, rm = arm[m]; b_chain.append(ref(pm_, em, rev=rm))
    if cut > 0.3:
        b_chain.append(part(pc, e, L, r, 0.0, cut))
    a_chain = [ref(pc_, e_, rev=r_) for pc_, e_, _, r_ in cap]
    w.note(f"{sl}: cap {sum(Lc):.1f} cm into armhole {sum(La):.1f} cm, starting {cut:.1f} cm along {e} of {pc}")
    call_clear(w, "edit", op="SewChain", fields={"a": a_chain, "b": b_chain, "reverse": False, "ease": True})
    if underarm:
        call_clear(w, "sew", a=[{"piece": sl, "segment": one(meta, sl, "underarm-f")}], b=[{"piece": sl, "segment": one(meta, sl, "underarm-b")}])


def sew_sleeve(w, meta, s):
    """The cap sewn into the armhole as one eased chain, and the underarm closed. The cap runs from the
    closing seam's hind side over the top to its forearm side (cap-b, cap-f, cap-u); the armhole is
    traversed the same way round, starting where the cap's top then meets the shoulder seam: the point
    on the armhole as far behind the shoulder, in proportion, as the closing seam is behind the top."""
    sl, cache = s["sleeve"], {}
    side_p, side_g, side_to_back = s["armhole_side"]          # e.g. ["side-a", "armhole", "back"]
    back_p, back_g, back_sh = s["armhole_back"]               # ["back", "armhole-r", "shoulder-r"]
    front_p, front_g, front_sh = s["armhole_front"]           # ["front-a", "armhole", "shoulder"]
    se, sL, sr = oriented(w, meta, cache, side_p, side_g, side_to_back, "end")      # front end -> back end
    be, bL, br = oriented(w, meta, cache, back_p, back_g, back_sh, "end")           # side -> shoulder
    fe, fL, fr = oriented(w, meta, cache, front_p, front_g, front_sh, "start")      # shoulder -> side
    ce = [oriented(w, meta, cache, sl, "cap-b", "underarm-b", "start"),
          oriented(w, meta, cache, sl, "cap-f", "cap-b", "start"),
          oriented(w, meta, cache, sl, "cap-u", "underarm-f", "end")]
    cap_total = sum(L for _, L, _ in ce); arm_total = sL + bL + fL
    behind = ce[0][1] / cap_total * arm_total                 # armhole length from the start point to the shoulder
    on_side = behind - bL                                     # how far along the side's armhole, from its back end
    if not 0 < on_side < sL:
        raise RuntimeError(f"{sl}: the cap's top cannot meet the shoulder within the side body's armhole ({on_side:.1f} of {sL:.1f} cm)")
    cut = sL - on_side                                        # along the side armhole's traversal (front -> back)
    def part(pc, e, L, r, a, b):
        lo, hi = (L - b, L - a) if r else (a, b)
        return ref(pc, e, lo, hi, L, rev=r)
    b_chain = [part(side_p, se, sL, sr, cut, sL), ref(back_p, be, rev=br), ref(front_p, fe, rev=fr), part(side_p, se, sL, sr, 0.0, cut)]
    a_chain = [ref(sl, e, rev=r) for e, L, r in ce]
    w.note(f"{sl}: cap {cap_total:.1f} cm into armhole {arm_total:.1f} cm; closing seam {on_side:.1f} cm along the side body's armhole from its back end")
    call_clear(w, "edit", op="SewChain", fields={"a": a_chain, "b": b_chain, "reverse": False, "ease": True})
    call_clear(w, "sew", a=[{"piece": sl, "segment": one(meta, sl, "underarm-f")}], b=[{"piece": sl, "segment": one(meta, sl, "underarm-b")}])


def retaper(w, taper):
    # set_sleeve wraps a sleeve as a cylinder; FashionCraft's own long sleeves start as a cone, so the
    # forearm stays inside the narrowing sleeve. Re-wrap each, keeping set_sleeve's placement.
    tp = w.template("wraps")
    for p in tp["panels"]:
        wrap = (tp.get("panel_wraps") or {}).get(p["id"])
        # (not a joined two-piece sleeve, "topsleeve-a": an Arrange starts it flat, not as set_sleeve left it)
        if p["id"].startswith("sleeve") and wrap:
            w.call("edit", op="Arrange", fields={"panel": p["id"], "placement": p["placement"], "wrap": dict(wrap, taper_per_m=taper)})


def ref(panel, edge, f=0.0, t=None, L=None, rev=False):
    rng = [0.0, 1.0] if t is None else [round(f / L, 6), round(t / L, 6)]
    return {"panel": panel, "side": "top", "edge": edge, "range": rng, "reversed": rev}


def oriented(w, meta, cache, piece, group, neighbour, where):
    """A segment traversed so that it starts (or ends) at the point it shares with its neighbour."""
    dd = cache.setdefault(piece, w.detail(piece))
    seg = {g["id"]: g for g in dd["segments"]}
    e, nb = one(meta, piece, group), meta["pieces"][piece]["groups"][neighbour]
    f, t, L = seg[e]["from_point"], seg[e]["to_point"], seg[e]["cm"]
    nbp = {seg[n]["from_point"] for n in nb} | {seg[n]["to_point"] for n in nb}
    p = ({f, t} & nbp).pop()
    r = (t != p) if where == "end" else (f != p)
    return e, L, r


def oriented_chain(w, meta, cache, piece, group, neighbour, where):
    """oriented() for a group kept as several curves (MERGE_MAX_MM: the shirtwaist dress's armholes,
    one cubic 31 mm off): its edges, in outline order, traversed so the whole run starts (or ends) at
    the point it shares with its neighbour. [(edge, cm, reversed), ...] in traversal order."""
    names = meta["pieces"][piece]["groups"][group]
    if len(names) == 1:
        return [oriented(w, meta, cache, piece, group, neighbour, where)]
    dd = cache.setdefault(piece, w.detail(piece))
    seg = {g["id"]: g for g in dd["segments"]}
    nb = meta["pieces"][piece]["groups"][neighbour]
    nbp = {seg[n]["from_point"] for n in nb} | {seg[n]["to_point"] for n in nb}
    at_end = seg[names[-1]]["to_point"] in nbp        # else the run's start is the shared point
    rev = at_end != (where == "end")
    order = names[::-1] if rev else names
    return [(e, seg[e]["cm"], rev) for e in order]


def sew_collar(w, R, meta):
    C, cache = R["collar"], {}
    nl = [(pc, *oriented(w, meta, cache, pc, g, nb, wh)) for pc, g, nb, wh in C["neckline"]]
    cn = [(pc, *oriented(w, meta, cache, pc, g, nb, wh)) for pc, g, nb, wh in C["collar_neck"]]
    b_chain = [ref(pc, e, rev=r) for pc, e, L, r in nl]
    nb = [L for _, _, L, _ in nl]
    A = sum(L for _, _, L, _ in cn)
    cut = [A * sum(nb[:k]) / sum(nb) for k in range(len(nb) + 1)]
    if C.get("map") == "from_cb":
        # length for length out from the centre back, any surplus of the collar's neck edge left at
        # its ends, not eased along the whole neckline
        B_ = sum(nb); off = (A - B_) / 2
        cut = [min(max(off + sum(nb[:k]), 0.0), A) for k in range(len(nb) + 1)]

    def collar_span(u, v):      # [u, v] cm along the collar's neck traversal -> its edges' own ranges
        out, start = [], 0.0
        for pc, e, L, r in cn:
            a, b = max(u, start) - start, min(v, start + L) - start
            if b > a + 1e-6:
                lo, hi = (L - b, L - a) if r else (a, b)
                out.append(ref(pc, e, lo, hi, L, rev=r))
            start += L
        return out

    ids = {}
    for name, (i, j) in C["stages"].items():
        before = set(w.seam_ids())
        w.call("edit", op="SewChain", fields={"a": collar_span(cut[i], cut[j]), "b": b_chain[i:j], "reverse": False, "ease": True})
        ids[name] = [s for s in w.seam_ids() if s not in before][0]
    return ids


def cb_neck_y(d, src, default):
    """The y of a piece's centre-back neck point: its cbNeck, or the lowest outline point on the
    centre line (x 0) near the top, or default."""
    pc = d["pieces"][src]
    if "cbNeck" in pc["namedPoints"]:
        return pc["namedPoints"]["cbNeck"]["y"]
    ys = [op["to"]["y"] for op in pc["sewingPath"] if "to" in op and abs(op["to"]["x"]) < 0.5]
    if ys and default is None:
        return min(ys)
    return default if default is not None else 0.0


def collar_ring(w, R, meta, d):
    """Start the collar upright, as FashionCraft's own collars start: neck edge along the neckline,
    outer edge up (place_piece starts it upside down). Its centre-back neck point goes 1 cm over the
    back's centre-back neckline."""
    cid = R["collar"]["piece"]
    tp = w.template("collar-ring")
    pl = [p for p in tp["panels"] if p["id"] == cid][0]["placement"]
    # the back piece the collar's neck runs along (the first neckline segment on a back piece)
    bid = next((e[0] for e in R["collar"].get("neckline", []) if "back" in e[0].lower()), "back")
    back_pl = [p for p in tp["panels"] if p["id"] == bid][0]["placement"]["translation"]
    back_y = back_pl[1]
    bsrc = meta["pieces"][bid]["source"]
    back_cb = cb_neck_y(d, bsrc, 20.0) - meta["pieces"][bid]["offset_mm"][1]
    cb_v = (cb_neck_y(d, meta["pieces"][cid]["source"], None) - meta["pieces"][cid]["offset_mm"][1]) / 1000
    # ring_lift_cm: start it higher, clear of the shoulder seams (a longer collar's ring reaches round
    # over them, and closing, they pinched it against the neck)
    y = back_y - back_cb / 1000 + 0.01 + R["collar"].get("ring_lift_cm", 0) / 100 - cb_v
    wrap = (tp.get("panel_wraps") or {}).get(cid)
    if not wrap:
        w.note(f"collar {cid} has no wrap to turn over; left as placed"); return
    w.call("edit", op="Arrange", fields={"panel": cid, "placement": {"translation": [pl["translation"][0], y, pl["translation"][2]],
                                                                      "rotation_degrees": [180.0, 0.0, 0.0]},
                                         "wrap": dict(wrap, radius_m=-wrap["radius_m"])})


def fold_line(w, piece, pts_cm, fold):
    w.call("add_internal_line", piece=piece, points_cm=[[round(x, 2), round(y, 2)] for x, y in pts_cm])
    lid = [l["id"] for l in w.detail(piece)["internal_lines"]][-1]
    w.call("edit", op="SetLineFold", fields={"panel": piece, "line": lid, "fold": {"panel": piece, "line": lid, **fold}})
    return lid


def collar_roll(R, meta, d):
    """The collar's roll line: its neck edge raised by the stand, ends drawn in 1.1 cm, in board cm."""
    C = R["collar"]; cid = C["piece"]; src = meta["pieces"][cid]["source"]
    E = ops_to_edges(d["pieces"][src]["sewingPath"])
    # the drafted neck edge (right half) and its mirror: the op ending at the centre-back neck point
    cb = np.array([0.0, cb_neck_y(d, src, None)])
    ne = min(E.values(), key=lambda e: np.linalg.norm(e["p3"] - cb))
    half = bez(ne, np.linspace(0, 1, 12))
    neck = np.vstack([half, (half * [-1, 1])[::-1][1:]])
    neck = neck[np.argsort(neck[:, 0])]
    roll = neck + [0, C["stand_cm"] * 10]
    inset = C.get("roll_inset_cm", 1.1) * 10      # how far short of the collar's ends the roll stops
    roll[0, 0] += inset; roll[-1, 0] -= inset
    return [board_cm(meta, cid, x, y) for x, y in roll[::2]]


def inside(poly, p):
    x, y = p; n = len(poly); c = False
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            c = not c
    return c


def lapel_line(R, meta, d, cid):
    """The draft's roll line, clipped to the piece and drawn in 4 mm from the outline, in board cm."""
    src = meta["pieces"][cid]["source"]; Pc = d["pieces"][src]
    a, b = [pt(o["to"]) for o in Pc["paths"][R["lapels"]["path"]] if "to" in o][:2]
    poly = sample_chain(list(ops_to_edges(Pc["sewingPath"]).values()), 30)
    L = np.linalg.norm(b - a); u = (b - a) / L
    s = np.arange(4.0, L, 1.0)
    ok = [inside(poly, a + u * k) for k in s]
    end = s[ok.index(False) - 1] - 4 if False in ok else L - 4
    return [board_cm(meta, cid, *(a + u * k)) for k in np.linspace(4.0, end, 6)]


def place_collar(w, R, meta, d, C):
    """Place the collar round the back of the neck, with more clearance if refused. False if it cannot
    be placed (then the collar goes to the archive: unsewn, it would fall for ever)."""
    c0 = C.get("clearance_cm", 1.5)
    for c in (c0, c0 + 1.0, c0 + 2.5):
        r, txt = w.call("place_piece", piece=C["piece"], anchor="neck-back", clearance_cm=c)
        if not (r.get("isError") or "error" in r or txt.startswith("Not placed")):
            break
    else:
        w.call("edit", op="ArchivePanels", fields={"panels": [C["piece"]]})
        w.note(f"collar {C['piece']} could not be placed; left off")
        return False
    if C.get("ring"):
        collar_ring(w, R, meta, d)
    return True


def assemble(R, project, label):
    meta = json.load(open(W / f"{label}.meta.json", encoding="utf-8"))
    d = json.load(open(meta["source"], encoding="utf-8"))
    w = Window(project, f"{label}-assemble")
    try:
        set_avatar(w, R)
        w.call("set_fabric", preset=R["fabric"]["preset"]); w.call("set_color", rgb=R["fabric"]["rgb"])
        if R["fabric"].get("parameters"):
            # the preset's mechanics changed (FashionCraft's wool is a light suiting: a coat's open
            # fronts slid back off the body in it), on the fabric every piece is cut from
            r, t = w.call("set_fabric_parameters", piece=next(iter(meta["pieces"])), **R["fabric"]["parameters"])
            if r.get("isError") or "error" in r:
                w.note(f"fabric parameters refused: {t[:200]}")
        staged = {}      # seam{n} -> its id, for recipe seams that wait for a stage (on_stage)
        for n_s, s in enumerate(R["seams"]):
            sa, sb = seam_side(meta, s["a"]), seam_side(meta, s["b"])
            before = set(w.seam_ids()) if s.get("on_stage") else None
            r, t = w.call("sew", a=segs(meta, sa), b=segs(meta, sb))
            if (r.get("isError") or "error" in r) and "unequal lengths" in t:
                # make_recipe pairs edges only when they match within ease, so a refusal here is
                # drafted ease (a back shoulder 13 mm longer, eased in) or hundredths of a mm (side
                # seams 368.82 / 368.88): sew again eased, and keep the difference in the notes
                w.call("sew", a=segs(meta, sa), b=segs(meta, sb), ease=True)
                USED.setdefault("eased", []).append(f"{s.get('role', '?')}: {re.search(r'lengths \(([^)]*)\)', t).group(1)}")
            if before is not None:
                new = [x for x in w.seam_ids() if x not in before]
                if new:
                    staged[f"seam{n_s}"] = new[0]
        for cid, m in meta["pieces"].items():
            # internal darts: the hole's two rims sewn shut as one chain, tip to tip (sew knows only
            # outline segments; SewChain takes hole edges). Eased: the rims match to hundredths
            for dt in m.get("darts", []):
                a_chain = [ref(cid, e, rev=dt["a_reversed"]) for e in dt["a"]]
                b_chain = [ref(cid, e, rev=dt["b_reversed"]) for e in dt["b"]]
                w.call("edit", op="SewChain", fields={"a": a_chain, "b": b_chain, "reverse": False, "ease": True})
        set_sleeves(w, R, meta, R.get("sleeve_taper", 0))
        if R.get("sleeve_taper"):
            # a tapered cuff can start inside the hand, and then place_piece refuses everything after
            # (the collar); loosen it here, then go back to the start
            USED["taper"] = clear_cuffs(w, R["sleeve_taper"])
            w.call("command_run", key="simulation.reset")
        for pid, spec in R["pieces"].items():
            for half, layer in spec.get("layers", {}).items():
                w.call("edit", op="SetLayer", fields={"panels": [f"{pid}-{half}"], "layer": layer})
            if spec.get("flip_normals"):
                # refused for a pair (its copies are pid-a and pid-b): left so, as fourteen designs'
                # paired backs have always drawn and draped right unflipped
                w.call("edit", op="FlipNormals", fields={"panels": [pid]})
        add_pockets(w, R, meta, d)
        add_facings(w, R, meta)
        cape_clasp(w, R, meta)
        # pocket stitching as a picture: visual only, so in assembly, before any cloth is inside the
        # body (at the end of the drape every edit, a picture too, was refused for the armpit)
        pocket_stitch_graphics(w, meta, d)
        if (R.get("render") or {}).get("pocket_topstitch"):
            # opt-in: in 3 of 3 runs with it the drape went wrong (0 of 2 without); see the doc
            pocket_trims(w, meta, d)
        # collar
        C = R.get("collar")
        collar_seams = {}
        if C and not place_collar(w, R, meta, d, C):
            C = None
            USED["collar"] = "left off: place_piece refused it"
        if C:
            collar_seams = sew_collar(w, R, meta)
            if C.get("fold"):
                fold_line(w, C["piece"], collar_roll(R, meta, d), C["fold"])
            w.call("edit", op="SetLayer", fields={"panels": [C["piece"]], "layer": C.get("layer", 3)})
        # lapels
        for cid in (R.get("lapels") or {}).get("pieces", []):
            fold_line(w, cid, lapel_line(R, meta, d, cid), R["lapels"]["fold"])
        # buttons, all placed now; fastened in the drape step
        Bt = R.get("buttons") or {"points": []}; pairs = []
        for p in Bt["points"]:
            q = d["pieces"][meta["pieces"][Bt["holes_on"]]["source"]]["namedPoints"][p]
            if Bt.get("fasten") == "tacks":
                # FashionCraft's coats: a 10 mm line across each button and buttonhole, so the mesh has
                # vertices where the fastening holds; the drape step tacks the lines' ends together
                for pc in (hole_side(meta, Bt["holes_on"]), Bt["buttons_on"]):
                    w.call("add_internal_line", piece=pc, points_cm=[board_cm(meta, pc, q["x"] - 5, q["y"]), board_cm(meta, pc, q["x"] + 5, q["y"])])
            _, th = w.call("add_buttons", piece=Bt["holes_on"], kind="buttonhole", count=1, at_cm=board_cm(meta, Bt["holes_on"], q["x"], q["y"]))
            _, tb = w.call("add_buttons", piece=Bt["buttons_on"], kind="button", count=1, size_cm=Bt["size_cm"],
                           at_cm=board_cm(meta, Bt["buttons_on"], q["x"], q["y"]))
            ids = [re.findall(r"trim_\d+", th), re.findall(r"trim_\d+", tb)]
            if ids[0] and ids[1]:
                pairs.append({"point": p, "trims": [ids[0][0], ids[1][0]]})
            else:
                w.note(f"button {p}: not placed ({th[:120]} / {tb[:120]})")
        for v in ("front", "three_quarter_left", "back"):
            w.shot(label, "assembled", v)
        bake(w, R, label, {**collar_seams, **staged}, pairs)
    finally:
        w.close()


def add_pockets(w, R, meta, d):
    """Patch pockets, as FashionCraft's add_detail makes them but in the draft's shape (a V bottom):
    the pocket's placement mark drawn on its host as an internal line round the stitched sides (all
    but the mark's first edge, the open top), and the pocket's stitched edges sewn to it as one
    chain, the pocket a layer above its host. Before the first drape: an internal line remeshes the
    host."""
    for cid, m in meta["pieces"].items():
        pk = m.get("pocket")
        if not pk:
            continue
        host, hm = pk["on"], meta["pieces"][pk["on"]]
        path = mark_ops(d["pieces"], hm["source"], pk)
        pts = [op["to"] for op in path if op["type"] in ("move", "line", "curve")]
        stitched = pts[1:] + [pts[0]]
        line_pts = [board_cm(meta, host, q["x"], q["y"]) for q in stitched]
        # the line runs the way the pocket's chain does: make_panel may have turned the outline round
        # (the chore coat's left pockets list stitch-4 ... stitch-1, the mirrored one stitch-1 ... 4)
        names = m["groups"]["stitch"]
        if len(names) > 1 and names[0].rsplit("-", 1)[-1] != "1":
            line_pts = line_pts[::-1]
        _, t = w.call("add_internal_line", piece=host, points_cm=line_pts)
        lid = re.search(r"Internal line (\S+) on", t)
        if not lid:
            w.note(f"{cid}: no line on {host}, pocket left loose ({t[:200]})"); continue
        a_chain = [ref(cid, n) for n in m["groups"]["stitch"]]
        # ease on: the line and the pocket's edges differ by thousandths of a mm (a welt: 201.077 / 201.080
        # refused; unsewn, the welts fell for ever and the camera followed them below the floor)
        r, t = w.call("edit", op="SewChain", fields={"a": a_chain, "b": [ref(host, lid.group(1))], "reverse": False, "ease": True})
        if r.get("isError") or "error" in r:
            w.note(f"{cid}: not sewn to {host} ({t[:200]})"); continue
        hpid = host.rsplit("-", 1)[0] if host.rsplit("-", 1)[-1] in ("a", "b") else host
        layer = ((R["pieces"].get(hpid) or {}).get("layers") or {}).get(host.rsplit("-", 1)[-1], 1)
        w.call("edit", op="SetLayer", fields={"panels": [cid], "layer": layer + 1})
        w.note(f"{cid}: patch pocket on {host} along {lid.group(1)}, layer {layer + 1}")


def edge_samples(e, n=40):
    """Points along an edge [p0, c1, c2, p3] (draft mm) and their arclength fractions."""
    E = {"p0": np.array(e[0]), "c1": None if e[1] is None else np.array(e[1]),
         "c2": None if e[2] is None else np.array(e[2]), "p3": np.array(e[3])}
    pts = bez(E, np.linspace(0, 1, n))
    L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return pts, L / max(L[-1], 1e-9), L[-1]


def final_render(w, R, label):
    """With recipe["render"]["final"] (pipeline.py or remote.py --final): a presentation render after
    the drape's own, the whole figure in a portrait frame (1200 x 1800), up to 2,048 samples and 8
    bounces, refined for FashionCraft's longest render, 120 s; saved as <label>-render-final.png.
    --final-rgb R,G,B colours the cloth from the start (main); a garment-only render follows."""
    if not (R.get("render") or {}).get("final"):
        return
    w.call("render_settings", width=1200, height=1800, samples=2048, bounces=8, high_quality=True,
           style="textured_thick", depth_of_field=False, floor=True)
    w.call("camera", view="three_quarter_left", frame=True)
    r, t = w.call("render", name=f"{label}-render-final", seconds=120)
    if r.get("isError"):
        time.sleep(20); r, t = w.call("render", name=f"{label}-render-final", seconds=120)
    wait_png(w, t)
    # the garment alone: the avatar hidden in the 3D view (display.avatar toggles it), which the
    # render takes its scene from; shown again after
    w.call("command_run", key="display.avatar")
    r, t = w.call("render", name=f"{label}-render-final-garment", seconds=120)
    wait_png(w, t)
    w.call("command_run", key="display.avatar")


def wait_png(w, reply):
    """FashionCraft writes a render's PNG from its render thread after it answers: closing the window
    at once left a 1200 x 1800 image empty (0 bytes). Wait for it to be written and stop growing."""
    m = re.search(r"saved (.+?\.png)", reply)
    if m:
        f, last = Path(m.group(1)), -1
        for _ in range(60):
            n = f.stat().st_size if f.exists() else 0
            if n > 0 and n == last:
                break
            last = n; time.sleep(1)
        w.note(f"final render {f.name}: {f.stat().st_size if f.exists() else 0} bytes")


def cape_clasp(w, R, meta):
    """An open cape's fronts tacked to each other at the throat: clasp_mm below the neckline at the
    top of their front edges, 10 mm in (FashionCraft sews its open capes' fronts 3 cm down from the
    neck; unfastened, a cape slid back off the shoulders)."""
    c = R.get("cape") or {}
    if not c.get("clasp_mm"):
        return
    fronts = [cid for cid, m in meta["pieces"].items() if re.search("front", cid, re.I) and cid.endswith("-a")]
    neck = {cid: g for cid, g, *_ in ((R.get("collar") or {}).get("neckline") or [])}
    for fa in fronts:
        fb = fa[:-2] + "-b"
        if fb not in meta["pieces"]:
            continue
        m = meta["pieces"][fa]
        g = neck.get(fa) or next((g for g in m["groups"] if "neck" in g), None)
        if not g:
            w.note(f"cape clasp: no neckline on {fa}"); continue
        names = m["groups"][g]
        ends = [m["edges_mm"][names[0]][0], m["edges_mm"][names[-1]][3]]
        x, y = min(ends, key=lambda p: abs(p[0]))          # the neckline's end at the front edge
        x_in = x + (10 if x >= 0 else -10)
        y_dn = y + c["clasp_mm"]
        for k, dx in enumerate((0, 15)):
            a = [v / 100 for v in board_cm(meta, fa, x_in + dx, y_dn)]
            b = [v / 100 for v in board_cm(meta, fb, x_in + dx, y_dn)]
            w.call("edit", op="AddTack", fields={"tack": {"id": f"cape-clasp-{k}", "a": {"panel": fa, "uv": a},
                                                           "b": {"panel": fb, "uv": b}}})
    USED["clasp"] = c["clasp_mm"]


def hole_side(meta, holes_on):
    """What a buttonhole's tacks hold on the outer front: its facing when it has one. The facing lies
    between the two fronts at the overlap, so tacks from the front itself to the inner front pulled
    the front through its facing (the chore coat's outer front crumpled inside out)."""
    return next((c for c, m in meta["pieces"].items() if (m.get("facing") or {}).get("on") == holes_on), holes_on)


def add_facings(w, R, meta, tol_mm=1.5):
    """A facing lies inside its host, drafted in the host's frame: sewn to it wherever their edges
    coincide (the front edge, its corner, the hem's first stretch, the top), its inner edge free.
    Not along the neckline: the collar is sewn there next, and SewChain replaces a seam on the same
    stretch (the collar's seam replaced the facing's, and the collar step found no new seam)."""
    neck = {e[1] for e in ((R.get("collar") or {}).get("neckline") or [])}
    for cid, m in meta["pieces"].items():
        fc = m.get("facing")
        if not fc:
            continue
        host = fc["on"]
        H = {n: e for n, e in meta["pieces"][host]["edges_mm"].items()
             if not any(n == g or n.startswith(g + "-") for g in neck)}
        hs = {n: edge_samples(e, 120) for n, e in H.items()}
        sewn = []
        for fn, fe in m["edges_mm"].items():
            fp, _, flen = edge_samples(fe, 16)
            if flen < 3:
                continue
            for hn, (hp, hf, hlen) in hs.items():
                # distance to the host edge's polyline (its segments, not its sample points: 120
                # samples on an 83 cm front edge are 7 mm apart)
                a_, b_ = hp[:-1], hp[1:]
                ab = b_ - a_; l2 = np.maximum((ab * ab).sum(1), 1e-12)
                tt = np.clip(((fp[:, None, :] - a_[None]) * ab[None]).sum(2) / l2[None], 0, 1)
                dd = np.linalg.norm(fp[:, None, :] - (a_[None] + tt[..., None] * ab[None]), axis=2)
                if dd.min(axis=1).max() > tol_mm:
                    continue
                pos = lambda i: float(hf[dd[i].argmin()] + tt[i, dd[i].argmin()] * (hf[dd[i].argmin() + 1] - hf[dd[i].argmin()]))
                s0, s1 = pos(0), pos(-1)
                rev_ = bool(s0 > s1)
                b = {"panel": host, "side": "top", "edge": hn, "range": [round(min(s0, s1), 6), round(max(s0, s1), 6)], "reversed": rev_}
                # ease on: coincident edges differ by hundredths of a mm (38.000 / 38.000 refused)
                r, t = w.call("edit", op="SewChain", fields={"a": [ref(cid, fn)], "b": [b], "reverse": False, "ease": True})
                if not (r.get("isError") or "error" in r):
                    sewn.append(f"{fn}->{hn}")
                break
        w.note(f"{cid}: facing sewn to {host} along {', '.join(sewn) or 'nothing'}")


def pocket_trims(w, meta, d):
    """Topstitching on the patch pockets, so they read at thumbnail size (same cloth, same colour): two
    rows round the stitched sides 6 mm in, one across the top hem 2 cm down. In assembly, before the
    first drape: an edit later leaves the next run checked as a fresh start, so added after the arms-out
    stages (even with a second's run after it) the arms-down stage was refused for the few points of
    the back inside the armpit, and added at the end every trim was refused."""
    for cid, m in meta["pieces"].items():
        pk = m.get("pocket")
        if not pk:
            continue
        path = mark_ops(d["pieces"], meta["pieces"][pk["on"]]["source"], pk)
        pts = [op["to"] for op in path if op["type"] in ("move", "line", "curve")]
        poly = np.array([board_cm(meta, cid, q["x"], q["y"]) for q in pts])
        ins = inset(poly, 0.6)
        run = [ins[k % len(ins)].round(2).tolist() for k in range(1, len(ins) + 1)]
        w.call("add_trim", piece=cid, kind="topstitch", path_cm=run, rows=2, row_spacing_cm=0.6)
        top_y = min(poly[0][1], poly[1][1]) + 2.0
        xs = sorted([ins[0][0], ins[1][0]])
        w.call("add_trim", piece=cid, kind="topstitch", path_cm=[[round(xs[0], 2), round(top_y, 2)], [round(xs[1], 2), round(top_y, 2)]], rows=1)


def write_png(path, rgba):
    """An RGBA uint8 array (rows top down) as a PNG, with the standard library only."""
    import zlib, struct
    h, w_ = rgba.shape[:2]
    raw = b"".join(b"\x00" + rgba[r].tobytes() for r in range(h))
    def chunk(t, data):
        c = struct.pack(">I", len(data)) + t + data
        return c + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w_, h, 8, 6, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)


def stitch_image(poly, rows, px_cm=24, thread=(226, 218, 196), dash_cm=(0.4, 0.25), width_cm=0.09):
    """A transparent picture of a pocket (its board outline poly, cm) with dashed stitch lines: rows,
    each a list of [x, y] cm points along one run."""
    W, H = poly[:, 0].max(), poly[:, 1].max()
    img = np.zeros((int(np.ceil(H * px_cm)) + 1, int(np.ceil(W * px_cm)) + 1, 4), np.uint8)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    for run in rows:
        run = np.asarray(run, float)
        seg_start = 0.0
        for p0, p1 in zip(run[:-1], run[1:]):
            L = float(np.linalg.norm(p1 - p0))
            if L < 1e-6:
                continue
            t = np.arange(0.0, L, 1.0 / (px_cm * 2))
            on = ((seg_start + t) % sum(dash_cm)) < dash_cm[0]
            pts = (p0 + np.outer(t[on] / L, p1 - p0)) * px_cm
            r = max(1.0, width_cm * px_cm / 2)
            for x, y in pts:
                m = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
                img[m] = (*thread, 255)
            seg_start += L
    return img, W, H


def pocket_stitch_graphics(w, meta, d):
    """Topstitching on the patch pockets as a printed picture (place_graphic): two dashed rows round the
    stitched sides 6 and 12 mm in, one across the top hem 2 cm down. A graphic is a visual-only update
    that keeps the drape (FashionCraft's graphic-placement notes); topstitch trims are not (with them
    the drape went wrong in 3 of 3 runs, and mid-drape they reset the start check)."""
    docs = Path.home() / "Documents" / "FashionCraft"
    docs.mkdir(parents=True, exist_ok=True)
    for cid, m in meta["pieces"].items():
        pk = m.get("pocket")
        if not pk:
            continue
        path = mark_ops(d["pieces"], meta["pieces"][pk["on"]]["source"], pk)
        pts = [op["to"] for op in path if op["type"] in ("move", "line", "curve")]
        poly = np.array([board_cm(meta, cid, q["x"], q["y"]) for q in pts])
        rows = []
        # a patch pocket: two rows and its top hem; a welt: one row close to its sewn edges
        for dd in ((0.25,) if pk.get("welt") else (0.6, 1.2)):
            ins = inset(poly, dd)
            rows.append([ins[k % len(ins)] for k in range(1, len(ins) + 1)])
        if not pk.get("welt"):
            ins = inset(poly, 0.6)
            top_y = min(poly[0][1], poly[1][1]) + 2.0
            rows.append([[min(ins[0][0], ins[1][0]), top_y], [max(ins[0][0], ins[1][0]), top_y]])
        img, W, H = stitch_image(poly, rows)
        name = f"stitch-{cid}.png"
        write_png(docs / name, img)
        r, t = w.call("place_graphic", piece=cid, file=name, at_cm=[round(W / 2, 2), round(H / 2, 2)],
                      width_cm=round(W, 2), height_cm=round(H, 2), side="front", opacity=1.0)
        if r.get("isError") or "error" in r:
            w.note(f"{cid}: stitching picture refused ({t[:200]})")


def inset(poly, d):
    """A convex polygon's corners moved in by d: each edge offset inward, neighbours intersected."""
    n, c = len(poly), poly.mean(0)
    lines = []
    for k in range(n):
        p, q = poly[k], poly[(k + 1) % n]
        t = (q - p) / np.linalg.norm(q - p); nrm = np.array([-t[1], t[0]])
        if np.dot(c - p, nrm) < 0:
            nrm = -nrm
        lines.append((p + nrm * d, t))
    out = []
    for k in range(n):
        (p1, t1), (p2, t2) = lines[k - 1], lines[k]
        A = np.array([t1, -t2]).T
        s_ = np.linalg.solve(A, p2 - p1) if abs(np.linalg.det(A)) > 1e-9 else np.array([0.0, 0.0])
        out.append(p1 + t1 * s_[0])
    return np.array(out)


def bake(w, R, label, collar_seams, pairs):
    """Save the assembled garment with FashionCraft's seam stiffness ratios (its garment compiler: collar
    8x, shoulders 4x, the rest 2x), which only a project file can set, and no drape state."""
    src = w.save(f"{label}-assembled")
    proj = json.load(open(src, encoding="utf-8"))
    t = proj["template"]
    collar = (R.get("collar") or {}).get("piece", "")
    for sm in t["seams"]:
        rs = [sm["a"], sm["b"]] + sm.get("a_tail", []) + sm.get("b_tail", [])
        edges, panels = [r.get("edge") or "" for r in rs], {r["panel"] for r in rs}
        k = 8 if collar in panels else 4 if any("shoulder" in e for e in edges) else 2
        sm["stiffness"] = SEAM_K * k
    for key in ("state", "mesh_signature"):
        proj.pop(key, None)
    # how the cloth looks (never its mechanics: FashionCraft's appearance is optics only): a weave
    # along the grain, matte, and drawn with thickness so folded edges read (its coats: 1.8-2.8 mm)
    A = (R.get("fabric") or {}).get("appearance")
    if A:
        fa = t.setdefault("fabric_appearance", {})
        for fab in t.get("fabrics", []):
            e = dict(fa.get(fab["id"]) or {"color_srgb": list(R["fabric"]["rgb"]), "roughness": 0.8})
            e["roughness"] = A.get("roughness", e["roughness"])
            if A.get("weave"):
                e["weave"] = {"kind": A["weave"], "spacing_mm": A.get("spacing_mm", 1.0), "contrast": A.get("contrast", 0.35)}
            if A.get("render_thickness_mm"):
                e["render_thickness_mm"] = A["render_thickness_mm"]
            fa[fab["id"]] = e
    out = W / f"{label}-baked.json"
    assets_dst = W / (out.name + ".assets")
    if assets_dst.exists():
        shutil.rmtree(assets_dst)
    shutil.copytree(src.parent / (src.name + ".assets"), assets_dst)
    if A and A.get("stripes"):
        # a stripe repeat tiled along the grain (stripes run with the warp: the colour changes along
        # the weft, the image's height); FashionCraft tints a texture by the cloth colour, so white
        St = A["stripes"]
        px = 8
        rows = []
        for w_mm, rgb in zip(St["widths_mm"], St["rgb"]):
            rows += [rgb] * max(1, int(round(w_mm * px)))
        img = np.zeros((len(rows), 16, 4), np.uint8)
        img[..., 3] = 255
        img[..., :3] = np.array(rows, np.uint8)[:, None, :]
        write_png(assets_dst / "stripes.png", img)
        proj.setdefault("image_assets", []).append({"id": "image_stripes", "path": f"{out.name}.assets/stripes.png"})
        for fab in t.get("fabrics", []):
            e = t["fabric_appearance"][fab["id"]]
            e["color_srgb"] = [255, 255, 255]
            e["texture"] = {"asset_id": "image_stripes", "width_mm": 2.0, "height_mm": float(sum(St["widths_mm"]))}
    # every reference into the copied assets: the avatar, and graphics' images (pocket stitching)
    txt = json.dumps(proj, indent=1).replace(src.name + ".assets", out.name + ".assets")
    open(out, "w", encoding="utf-8").write(txt)
    json.dump({"collar_seams": collar_seams, "buttons": pairs, "sleeves_used": USED, "stiffness": {s["id"]: s["stiffness"] / SEAM_K for s in t["seams"]}},
              open(W / f"{label}-baked.build.json", "w"), indent=1)
    w.note(f"baked {out}")


# ------------------------------------------------------------------ drape

def pieces_glb(w, label, tag):
    _, txt = w.call("export_garment", format="glb", name=f"{label}-{tag}")
    m = re.search(r"Exported (.+?\.glb)", txt)
    if not m:
        raise RuntimeError(txt[:400])
    return m.group(1), list(load_glb(m.group(1)))


def settle(w, R, label, stage, summary, project):
    elapsed, still, err, path = 0.0, [], None, None
    try:
        _, prev = pieces_glb(w, label, "a")
    except RuntimeError as e:
        err = str(e)
    while not err:
        _, t = w.call("simulate", seconds=CHUNK_S, until_settled=False)
        elapsed += CHUNK_S
        if '"error"' in t:
            err = t[:400]; break
        try:
            path, cur = pieces_glb(w, label, "b" if len(still) % 2 == 0 else "a")
        except RuntimeError as e:
            err = str(e); break
        still.append(round(max(float(np.median(np.linalg.norm(b[0] - a[0], axis=1))) / CHUNK_S * 100 for a, b in zip(prev, cur)), 2))
        prev = cur
        if elapsed >= MAX_S:
            break
        if elapsed >= MIN_S and still[-1] < STILL_CM_S:
            # at rest is not assembled: keep going while a seam is still far open
            _, ct = w.call("check_garment", details=True)
            far = [o for o in ((json.loads(ct).get("seams") or {}).get("open") or []) if o["gap_mm"] > 30] if ct.startswith("{") else []
            if not far:
                break
    _, dt = w.call("check_garment", details=True)
    open(W / f"{label}-check-{stage}.json", "w", encoding="utf-8").write(dt)
    dd = json.loads(dt) if dt.startswith("{") else {}
    open_seams = [(o["seam"], o["gap_mm"]) for o in (dd.get("seams") or {}).get("open", [])]
    hot = [{k: h.get(k) for k in ("piece", "zone", "cause", "p95_kpa", "peak_kpa", "area_cm2")}
           for h in (dd.get("comfort") or {}).get("hotspots", [])[:6]]
    # each piece's centre as it ends the stage (export primitives follow the pieces' order): the
    # verdict fails a piece that leaves where it settled (the frock coat's fronts slid off past the
    # sides while pressure stayed low and every seam closed)
    centres = None
    try:
        centres = [np.round(P_.mean(0), 4).tolist() for P_, _ in (prev if not err else [])]
    except Exception:
        pass
    row = {"stage": stage, "settle_s": elapsed, "piece_median_cm_s": still, "still": bool(still) and still[-1] < STILL_CM_S,
           "centres_m": centres,
           "error": err, "peak_p95_kpa": (dd.get("comfort") or {}).get("peak_p95_kpa"), "open_seams_mm": open_seams,
           "far_open": [o for o in open_seams if o[1] > 30], "hotspots": hot}
    if R.get("checks", {}).get("collar") and not err and path:
        row["collar"] = collar_turn(path, str(project))
    summary.append(row)
    w.note("STAGE " + json.dumps({k: row.get(k) for k in ("stage", "settle_s", "still", "peak_p95_kpa", "open_seams_mm", "collar", "error")}))
    for v in ("front", "three_quarter_left"):
        w.shot(label, stage, v)
    return row


def call_clear(w, tool, **kw):
    """A sleeve's sewing call, retried when FashionCraft refuses it for a sleeve starting inside a
    body piece (the suit jacket's, placed again in the drape, its underarm inside the side body at
    the armpit): that piece moved 2 cm down each time, up to three times (the sleeve, a tube round
    the arm, cannot move out without pressing into it)."""
    up = {}
    for k in range(4):
        r, t = w.call(tool, **kw)
        if k == 3 or "initial intersection" not in t:
            return r, t
        m = re.search(r"initial intersection.*?(\S+) \(at[^)]*\)[^;]*? touches (?!the avatar)(\S+)", t)
        hand = re.search(r"initial intersection.*?(\S*sleeve\S*) \(at[^)]*\)[^;]*? touches the avatar", t)
        body = next((p for p in (m.group(1), m.group(2)) if "sleeve" not in p), None) if m else None
        if body:
            w.call("transform_piece", piece=body, space="3d", move_cm=[0.0, -2.0, 0.0])
            w.note(f"{tool} refused, a sleeve inside {body}: {body} moved 2 cm down ({k + 1})")
        elif hand:
            # a sleeve narrowed back after set_sleeve took it wide: its cuff closes into the hand.
            # Slid 1.5 cm up its arm (the cap seam pulls it back down as it settles)
            sl = hand.group(1)
            if sl not in up:
                lm = json.load(open(next(Path(str(w.save("arm-dir")) + ".assets").glob("*measurements.json"))))["landmarks"]
                lr = "l" if sl.endswith("-a") else "r"
                v = np.array(lm[f"joint-{lr}-shoulder"]) - np.array(lm[f"joint-{lr}-elbow"])
                up[sl] = v / np.linalg.norm(v)
            w.call("transform_piece", piece=sl, space="3d", move_cm=(up[sl] * 1.5).round(2).tolist())
            w.note(f"{tool} refused, {sl} inside the avatar: slid 1.5 cm up its arm ({k + 1})")
        else:
            return r, t
    return r, t


def clear_cuffs(w, taper):
    """Opened from a bake, a narrow cuff can start touching a hand, and FashionCraft refuses to simulate:
    loosen both sleeves' taper until a short run is accepted."""
    moved = 0
    while True:
        _, t = w.call("simulate", seconds=0.5, until_settled=False)
        # a sleeve starting inside another piece (the suit jacket's, placed again in the drape, in its
        # side body at the armpit): move it 1 cm out from the body, up to three times
        other = re.search(r"initial intersection.*?(\S*sleeve\S*) \(at[^)]*\)[^;]*? touches (?!the avatar)(\S+)|"
                          r"initial intersection.*?(\S+) \(at[^)]*\)[^;]*? touches (\S*sleeve\S*)", t)
        if other and moved < 3:
            sl, body = other.group(1) or other.group(4), other.group(2) or other.group(3)
            moved += 1
            if "sleeve" not in body:
                # the body piece moves, 2 cm down: the sleeve is a tube round the arm, and moved out it
                # pressed its inner side into the forearm (the suit jacket's, then "touches the avatar"
                # 105 cm up); a side body starts beside the torso and its seams pull it back up
                w.call("transform_piece", piece=body, space="3d", move_cm=[0.0, -2.0, 0.0])
                w.note(f"{sl} started inside {body}: {body} moved 2 cm down ({moved})")
            else:
                side_x = 1 if sl.endswith("-a") else -1
                w.call("transform_piece", piece=sl, space="3d", move_cm=[1.0 * side_x, 0.0, 0.0])
                w.note(f"{sl} started inside {body}: moved 1 cm out ({moved})")
            continue
        hit = ("initial intersection" in t and re.search(r"sleeve[^)]*\)?[^;]*touches the avatar", t)) or \
              ("touching/coplanar" in t)
        if not hit:
            return taper
        if taper <= 0.0:
            # still at the hand with no taper (a reopened bake's hand sits a little differently): slide
            # every sleeve 1.5 cm up its arm, up to three times; the cap seam pulls it back down
            slid = getattr(clear_cuffs, "slid", 0)
            if slid >= 3:
                return taper
            clear_cuffs.slid = slid + 1
            saved = w.save("cuff-slide")
            tp = json.load(open(saved, encoding="utf-8"))["template"]
            # the avatar's joints from the saved copy's assets: the project being assembled (a
            # converted one, never saved by FashionCraft) has no .assets folder (norfolk jacket)
            lm = json.load(open(next(Path(str(saved) + ".assets").glob("*measurements.json"))))["landmarks"]
            for pn in tp["panels"]:
                if "sleeve" not in pn["id"]:
                    continue
                wrap = (tp.get("panel_wraps") or {}).get(pn["id"]) or {}
                # up the arm, from the avatar's joints the saved project keeps (an export is refused
                # while cloth intersects)
                lr = "l" if pn["placement"]["translation"][0] > 0 else "r"
                up = np.array(lm[f"joint-{lr}-shoulder"]) - np.array(lm[f"joint-{lr}-elbow"]); up = up / np.linalg.norm(up)
                tr = (np.array(pn["placement"]["translation"]) + up * 0.015).tolist()
                w.call("edit", op="Arrange", fields={"panel": pn["id"], "placement": dict(pn["placement"], translation=tr), "wrap": wrap})
            w.note(f"a cuff still touched a hand: sleeves slid 1.5 cm up their arms ({clear_cuffs.slid})")
            continue
        # down to a plain cylinder: a loose sleeve's corner can still catch the hand at 0.3
        taper = max(0.0, round(taper - (0.05 if taper > 0.3 else 0.1), 2))
        retaper(w, taper)
        w.note(f"a cuff touched a hand: taper loosened to {taper}")


def drape(R, label):
    meta = json.load(open(W / f"{label}.meta.json", encoding="utf-8"))
    project = W / f"{label}-baked.json"
    B = json.load(open(W / f"{label}-baked.build.json", encoding="utf-8"))
    w = Window(project, f"{label}-drape")
    summary, cs = [], B["collar_seams"]
    out = {"recipe": R, "label": label, "export": meta["source"], "stages": summary,
           "render_adjusted": R.get("render_adjusted")}
    try:
        # the same body the bake used; opened from the file, the avatar's hands sit differently, so the
        # sleeves are set again round it (their seams return to default stiffness: a known cost)
        set_avatar(w, R)
        USED.update(B.get("sleeves_used", {}))
        reset = [s for s in R["sleeves"] if s.get("method") not in ("place", "auto")
                 or s.get("method") == "auto" and USED.get(s["sleeve"]) in ("set_sleeve", "set_sleeve widened")]
        widened = {s["sleeve"] for s in reset if USED.get(s["sleeve"]) == "set_sleeve widened"}
        if widened:
            # a widened sleeve reopens as a nearly flat panel beside the arm (cap and underarm ~10 cm
            # open, its cuff corner in the hip): take out its baked seams and place it again, live
            tp = w.template("widened")
            gone = [sm["id"] for sm in tp["seams"] if any(r_.get("panel") in widened for r_ in
                    [sm["a"], sm["b"]] + sm.get("a_tail", []) + sm.get("b_tail", []))]
            if gone:
                w.call("edit", op="RemoveSeams", fields={"seams": gone})
        if reset:
            # opened from the bake, a set_sleeve cuff starts inside a hand: set those sleeves again round
            # this body (their seams return to default stiffness: a known cost)
            # widest first: reopened, the avatar's hand sits a little differently from assembly's and a
            # 1.2x start's cuff reached the knuckles (the contact faces in issue-MbbzAy)
            set_sleeves(w, dict(R, sleeves=reset), meta, USED.get("taper", R.get("sleeve_taper", 0)), widen=(1.35, 1.2))
        # placed sleeves start as the bake left them (placing them again here started them askew)
        Bt = R.get("buttons") or {}
        src_pts = json.load(open(meta["source"], encoding="utf-8"))["pieces"]
        if Bt.get("fasten") == "tacks":
            # two tacks per button, across: the fronts overlap, so the hole side's end toward its edge
            # (draft x - 5 mm) meets the button side's end toward its side seam (x + 5 mm), and back
            for k, p in enumerate(Bt["points"]):
                if p in Bt.get("undone", []):
                    continue
                q = src_pts[meta["pieces"][Bt["holes_on"]]["source"]]["namedPoints"][p]
                for m, (dh, db) in enumerate(((-5, 5), (5, -5))):
                    hs = hole_side(meta, Bt["holes_on"])
                    a = [v / 100 for v in board_cm(meta, hs, q["x"] + dh, q["y"])]
                    b = [v / 100 for v in board_cm(meta, Bt["buttons_on"], q["x"] + db, q["y"])]
                    w.call("edit", op="AddTack", fields={"tack": {"id": f"fasten-{k}-{m}", "a": {"panel": hs, "uv": a},
                                                                   "b": {"panel": Bt["buttons_on"], "uv": b}}})
        elif Bt:
            w.call("command_run", key="trim.fasten")
        undone = [p["trims"] for p in B["buttons"] if p["point"] in (R.get("buttons") or {}).get("undone", [])] if Bt.get("fasten") != "tacks" else []
        if undone:
            doc = open(w.save(f"{label}-fastenings"), encoding="utf-8").read()
            ids = sorted({m for m in re.findall(r'"id":\s*"([^"]*fasten[^"]*)"', doc) for tr in undone if all(t in m for t in tr)})
            if ids:
                w.call("edit", op="RemoveTacks", fields={"ids": ids})
        first = set(R["stages"][0].get("collar_on", []))
        off = [cs[k] for k in cs if k not in first]
        if off:
            w.call("edit", op="SetSeamsActive", fields={"seams": off, "active": False})
        out["taper_used"] = None
        if (R.get("cape") or {}).get("start_pose") == "Arms down":
            # a cape: the arms lowered before anything settles, weightless, so its long side seams
            # close outside them (arms out, they closed round the forearms and stayed 9 cm open)
            w.call("simulation_settings", gravity_m_s2=0.0)
            w.pose({"upper_arm.L": [0, 0, -27.5], "upper_arm.R": [0, 0, 27.5]})
            w.call("simulate", seconds=3, until_settled=False)
        for i, st in enumerate(R["stages"]):
            if "gravity" in st:
                w.call("simulation_settings", gravity_m_s2=st["gravity"])
            if i and st.get("collar_on") and all(k in cs for k in st["collar_on"]):
                w.call("edit", op="SetSeamsActive", fields={"seams": [cs[k] for k in st["collar_on"]], "active": True})
            # recipe seams that wait for this stage (on_stage: the princess dress's side panels after
            # its centre panels hang from the shoulders)
            later = [cs[f"seam{n_s}"] for n_s, s_ in enumerate(R["seams"]) if s_.get("on_stage") == st["name"] and f"seam{n_s}" in cs]
            if i and later:
                w.call("edit", op="SetSeamsActive", fields={"seams": later, "active": True})
            if st.get("pose") == "Arms down" and st.get("pose_steps"):
                # the preset turns each upper arm 27.5 degrees down at once (the drape follows, but the
                # cuffs ended up to 2.5 cm inside the forearms, 5,000-18,000 kPa); in steps instead
                n = int(st["pose_steps"])
                for i in range(1, n + 1):
                    a = round(27.5 * i / n, 2)
                    w.pose({"upper_arm.L": [0, 0, -a], "upper_arm.R": [0, 0, a]})
                    w.call("simulate", seconds=st.get("pose_step_s", 4), until_settled=False)
                    _, ct = w.call("check_garment", details=True)
                    if ct.startswith("{"):
                        cd = json.loads(ct); hs = ((cd.get("comfort") or {}).get("hotspots") or [{}])[0]
                        w.note(f"arms {a} degrees down: inside {[(x['piece'], x['points'], x['deepest_cm'], x['where'].get('height_cm')) for x in cd.get('inside_body') or []]}; "
                               f"hottest {hs.get('piece')} {hs.get('p95_kpa')} kPa at {hs.get('height_cm')} cm, {(hs.get('where') or {}).get('at_cm')} near {((hs.get('where') or {}).get('near') or {}).get('segment')}")
                if st.get("arm_spread"):
                    w.pose({"upperarm01.L": [0, 0, st["arm_spread"]], "upperarm01.R": [0, 0, -st["arm_spread"]]})
            elif st.get("pose"):
                w.call("set_pose", pose=st["pose"])
                if st.get("arm_spread"):
                    w.call("simulate", seconds=5, until_settled=False)
                    w.pose({"upperarm01.L": [0, 0, st["arm_spread"]], "upperarm01.R": [0, 0, -st["arm_spread"]]})
            if i == 0:
                out["taper_used"] = clear_cuffs(w, USED.get("taper", R.get("sleeve_taper", 0.55)))
            row = settle(w, R, label, st["name"], summary, project)
            json.dump(out, open(W / f"{label}-summary.json", "w"), indent=1)
            if row.get("error"):
                w.note(f"stopped at {st['name']}: {row['error'][:300]}")
                break
        w.call("export_garment", format="glb", name=f"{label}-final")
        w.call("camera", view="three_quarter_left", frame=True)
        r, _ = w.call("render", name=f"{label}-render", seconds=40)
        if r.get("isError"):
            time.sleep(20); w.call("render", name=f"{label}-render", seconds=25)
        out["verdict"] = verdict(R, summary, meta)
        if USED.get("still_wide"):
            out["verdict"] = {"pass": False, "why": out["verdict"]["why"] + [f"{k} left {v}x its width" for k, v in USED["still_wide"].items()]}
        # the presentation render: asked for, or (render.final_if_pass, sample.py's when the design
        # has none saved yet) on a pass
        Rr = R.get("render") or {}
        if Rr.get("final") or (Rr.get("final_if_pass") and out["verdict"].get("pass")):
            final_render(w, dict(R, render=dict(Rr, final=True)), label)
        json.dump(out, open(W / f"{label}-summary.json", "w"), indent=1)
        w.note("VERDICT " + json.dumps(out["verdict"]))
    finally:
        w.close()


def fc_asset(rel):
    """One of FashionCraft's bundled assets: the Windows release keeps them beside the program, the
    Linux one under share/fashioncraft."""
    for base in (FC_DIR / "assets", FC_DIR.parent / "share" / "fashioncraft" / "assets"):
        if (base / rel).exists():
            return base / rel
    raise FileNotFoundError(rel)


def reference_project(label):
    """A project to open for a reference garment: the mannequin and one 10 cm placeholder piece far
    off to the side (garment_spec with mode replace removes it)."""
    base = json.load(open(HERE / "project-base.json", encoding="utf-8"))
    proj = {k: v for k, v in base.items() if k != "fabrics"}
    out = W / f"{label}.json"
    assets = W / (out.name + ".assets"); assets.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fc_asset(Path("makehuman") / "mannequin.obj"), assets / "mannequin.obj")
    proj["avatar_path"] = f"{out.name}.assets/mannequin.obj"
    fab = base["fabrics"][0]["id"]
    sq = {"id": "placeholder", "name": "placeholder", "pattern": {"width": 0.1, "height": 0.1, "nx": 1, "ny": 1},
          "polygon": {"points": [[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]], "edges": ["e1", "e2", "e3", "e4"], "subdivisions": 2},
          "fabric": fab, "grain_degrees": 90.0, "pins": [], "placement": {"translation": [2.0, 1.0, 0.0], "rotation_degrees": [0.0, 0.0, 0.0]}}
    proj["template"] = {"format": "clothcraft-template", "version": 2, "name": label, "fabrics": base["fabrics"], "panels": [sq], "seams": []}
    json.dump(proj, open(out, "w", encoding="utf-8"), indent=1)
    return out


def reference_drape(R, label):
    """FashionCraft's own garment (R["reference"]: garment_spec's fields) on the recipe's body, through
    the recipe's stages and the same verdict: a control for a garment class. When a design fails and
    its class's reference passes, the fault is ours (conversion or draft); when both fail, it is the
    avatar, pose or solver."""
    project = reference_project(label)
    w = Window(project, f"{label}-drape")
    summary = []
    out = {"recipe": R, "label": label, "stages": summary, "reference": True}
    try:
        set_avatar(w, R)
        _, t = w.call("garment_spec", mode="replace", **R["reference"])
        out["built"] = t[:800]
        sm = json.loads(w.call("scene_summary", full=True)[1])
        ids = [p.get("id") for p in (sm.get("panels") or sm.get("pieces") or [])]
        meta = {"pieces": {i: {} for i in ids}}
        out["pieces"] = ids
        for st in R["stages"]:
            if "gravity" in st:
                w.call("simulation_settings", gravity_m_s2=st["gravity"])
            if st.get("pose"):
                w.call("set_pose", pose=st["pose"])
                if st.get("arm_spread"):
                    w.call("simulate", seconds=5, until_settled=False)
                    w.pose({"upperarm01.L": [0, 0, st["arm_spread"]], "upperarm01.R": [0, 0, -st["arm_spread"]]})
            row = settle(w, R, label, st["name"], summary, project)
            json.dump(out, open(W / f"{label}-summary.json", "w"), indent=1)
            if row.get("error"):
                break
        w.call("export_garment", format="glb", name=f"{label}-final")
        w.call("camera", view="three_quarter_left", frame=True)
        r, _ = w.call("render", name=f"{label}-render", seconds=40)
        out["verdict"] = verdict(R, summary, meta)
        json.dump(out, open(W / f"{label}-summary.json", "w"), indent=1)
        w.note("VERDICT " + json.dumps(out["verdict"]))
    finally:
        w.close()


def verdict(R, summary, meta=None):
    """Pass, or why not. Arms out: settled, every seam within max_seam_mm (6), pressure within
    max_p95_kpa (50) everywhere. Arms down: seams within max_seam_arms_down_mm (12; FashionCraft's
    own blazer had one at 7), pressure at the armpit within max_axilla_arms_down_kpa (800: FashionCraft's own coat 623, its
    blazer gives 228 there, our good coats 140-445) and within max_p95_kpa elsewhere (a cuff
    pressing the hand fails). In every stage, no piece but a sleeve more than max_drift_cm (12)
    from where it ended the first stage. A turned-down collar (checks.collar) turned down at the end."""
    c = R.get("checks", {})
    rows = [s for s in summary if not s.get("error")]
    if not rows:
        return {"pass": False, "why": ["no stage ran"]}
    arms_out = [s for s in rows if not s["stage"].startswith("4")]
    down = [s for s in rows if s["stage"].startswith("4")]
    why = []
    if arms_out and not arms_out[-1].get("still"):
        why.append(f"never settled with the arms out ({arms_out[-1]['stage']})")
    if all(not (s.get("peak_p95_kpa") or 0) for s in rows):
        why.append("no pressure anywhere: the cloth is not on the body")
    if len(rows) < len(summary):
        why.append(f"stopped at {summary[len(rows)]['stage']}")
    for st, lim in ([(arms_out[-1], c.get("max_seam_mm", 6))] if arms_out else []) + [(s, c.get("max_seam_arms_down_mm", 12)) for s in down]:
        worst = max([g for _, g in st["open_seams_mm"]] or [0])
        if worst > lim:
            why.append(f"seam {worst} mm open at {st['stage']} (limit {lim})")
    lim = c.get("max_p95_kpa", 50)
    if arms_out and (arms_out[-1].get("peak_p95_kpa") or 0) > lim:
        why.append(f"peak pressure {arms_out[-1]['peak_p95_kpa']} kPa, arms out")
    for s in down:
        hs = s.get("hotspots") or []
        ax = max([h.get("p95_kpa") or 0 for h in hs if h.get("zone") == "axilla"] or [0])
        other = max([h.get("p95_kpa") or 0 for h in hs if h.get("zone") != "axilla"] or [0])
        if ax > c.get("max_axilla_arms_down_kpa", 800):
            why.append(f"armpit pressure {ax} kPa at {s['stage']}")
        if other > lim:
            worst = max((h for h in hs if h.get("zone") != "axilla"), key=lambda h: h.get("p95_kpa") or 0)
            why.append(f"pressure {other} kPa at {s['stage']} ({worst.get('piece')}, {worst.get('zone')})")
    # a turned-down collar (checks.collar): the centre back at least 1 cm below its neck seam and both
    # points below their neck ends, at the last stage (the bar vest's stood 0.7 cm above, crumpled)
    if c.get("collar"):
        col = rows[-1].get("collar") or {}
        if "error" in col or not col:
            why.append(f"collar not measured at {rows[-1]['stage']}")
        else:
            if col.get("cb_outer_above_neck_cm", 0) > -1.0:
                why.append(f"collar not turned down: centre back {col['cb_outer_above_neck_cm']} cm from its seam")
            # a point within 5 mm of level with its neck end counts as down (the overcoat's, 0.3 cm)
            up = [k for k in ("tip_l_above_neck_end_cm", "tip_r_above_neck_end_cm") if (col.get(k) or 0) > 0.5]
            if up:
                why.append("collar point up: " + ", ".join(f"{k[4]} {col[k]} cm" for k in up))
    # pieces that left where they settled
    first = next((s.get("centres_m") for s in rows if s.get("centres_m")), None)
    names = list((meta or {}).get("pieces", {}))
    if first:
        for s in rows[1:]:
            cur = s.get("centres_m")
            if not cur or len(cur) != len(first):
                continue
            for k, (a, b) in enumerate(zip(first, cur)):
                name = names[k] if len(names) == len(first) else f"piece {k}"
                if "sleeve" in name:
                    continue
                d = float(np.linalg.norm(np.array(a) - np.array(b))) * 100
                if d > c.get("max_drift_cm", 12):
                    why.append(f"{name} moved {d:.0f} cm from where it settled, by {s['stage']}")
    return {"pass": not why, "why": list(dict.fromkeys(why))}


# ------------------------------------------------------------------ main

if __name__ == "__main__":
    args = sys.argv[1:]
    R = load_recipe(args[0])
    for i, a in enumerate(args):
        if a == "--option":
            k, v = args[i + 1].split("="); R.setdefault("options", {})[k] = json.loads(v)
    if "--final" in args:          # a presentation render after the drape (final_render)
        R.setdefault("render", {})["final"] = True
    if "--final-rgb" in args:      # its colour, for the pictures only: --final-rgb 40,44,72
        # set as the cloth's colour from the start (colour is not mechanics): set after the drape, it
        # is an edit, and FashionCraft then refused to render a settled back touching the avatar
        R.setdefault("render", {})["final_rgb"] = [int(v) for v in args[args.index("--final-rgb") + 1].split(",")]
        R["fabric"] = dict(R["fabric"], rgb=R["render"]["final_rgb"])
    label = args[args.index("--label") + 1] if "--label" in args else R["design"] + export_tag(R)
    steps = [s for s in ("export", "convert", "assemble", "drape") if s in args] or ["export", "convert", "assemble", "drape"]
    if R.get("reference"):
        # FashionCraft's own garment: nothing to export, convert or assemble
        reference_drape(R, label)
        sys.exit(0)
    if "--src" not in args:
        R = render_sleeves(R)
        if R.get("render_adjusted") and "export" not in steps and "convert" in steps and not export_path(R).exists():
            steps.insert(0, "export")      # the render-only draft has its own file
    BJ = json.load(open(HERE / R["body"], encoding="utf-8"))
    # the board's top at the body's high shoulder point, a centimetre under it
    top = BJ.get("top") or (round(BJ["measured"]["hpsHeight"] / 100 - 0.01, 3) if "hpsHeight" in BJ.get("measured", {}) else 1.619)
    src = Path(args[args.index("--src") + 1]) if "--src" in args else export_path(R)
    if "export" in steps:
        export(R)
    if "convert" in steps:
        convert(R, src, top, label)
    if "assemble" in steps:
        assemble(R, W / f"{label}.json", label)
    if "drape" in steps:
        drape(R, label)
