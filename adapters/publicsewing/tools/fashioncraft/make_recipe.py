"""Write a construction recipe for pipeline.py from a PublicSewing design's own data.

    python tools\\fashioncraft\\make_recipe.py DESIGN [--set SET] [--out recipes\\DESIGN.json]

It exports the design (export-publicsewing.mjs, with the body's overrides: shoulder slope, and the
neck widened 8 cm for a turned-down collar), then reads the export's pattern map: every code is
resolved to spans of the pieces' outlines (between two named points, on the side of the outline
where the code's mark sits, or along a named path). A code whose spans split into two sides of
equal length (within ease; more when the code gathers) is a seam; others (hems, edge finishes,
placements) are left out. From the seams it names each piece's edge groups, and recognises:

- the armhole (spans on a sleeve and on the body): the sleeve's cap split at its top into front and
  back halves, the body's armhole as a loop with the shoulder point in it;
- the sleeve's underarm (two spans on the sleeve);
- the neckline and collar or band (spans on a collar piece and on the body);
- buttons (buttonhole points on the fronts).

First run (2026-12-12): facings, linings, pockets, welts, plackets, cuffs, belts and lapel folds
are left out; raglan and kimono sleeves are not handled; two-piece sleeves keep a hand-written
recipe (the pantry jacket's). What is left out is listed in the recipe's "not_modelled" and
"notes"; a design the generator cannot map gets "skip" with the reason.
"""
import itertools, json, os, re, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from geom import pt, ops_to_edges, bez, split_path

SKIP_PIECE = re.compile(r"facing|lining|pocket|welt|bag|flap|placket|cuff|sleeveband|belt|tab|loop|strap|testsquare|"
                        r"interfac|patch|binding|vent|hood|gusset|frill|ruffle|bow|tie|epaulet|lapel", re.I)
COLLAR = re.compile(r"collar|neckband|stand", re.I)
SLEEVE = re.compile(r"sleeve", re.I)
EXCLUDE = {"balmacaan", "harrington-jacket", "mantle", "kimono-dress", "kimono-jacket"}
SETS = {"male": "cisMaleAdult38", "female": "cisFemaleAdult36"}
SLOPE = {"male": 24, "female": 23}


def node_json(js, *args):
    r = subprocess.run(["node", "--input-type=module", "-e", js, *args], capture_output=True, text=True, encoding="utf-8", cwd=REPO)
    if r.returncode:
        raise RuntimeError(r.stderr[-600:])
    return json.loads(r.stdout)


def design_info(design):
    """Category, preview set and measurement set of a design, through its extends chain."""
    root = (Path(os.environ.get("PUBLICSEWING_DIR", REPO.parents[2] / "publicsewing")) / "designs").as_posix()
    js = ("const [root, d] = process.argv.slice(1); const fs = await import('node:fs');"
          "let cur = d, cat = null, prev = null;"
          "for (let i = 0; i < 8 && cur; i++) { const p = `${root}/${cur}/spec.yaml`;"
          "  if (!fs.existsSync(p)) { const t = `${root}/${cur}`; if (!fs.existsSync(t)) break;"
          "    const y = fs.readFileSync(t, 'utf8'); cur = null; continue }"
          "  const y = fs.readFileSync(p, 'utf8');"
          "  cat = cat ?? (y.match(/^\\s+category:\\s*(\\S+)/m) || [])[1] ?? null;"
          "  prev = prev ?? (y.match(/^\\s+preview:\\s*(\\S+)/m) || [])[1] ?? null;"
          "  const m = y.match(/^extends:\\s*\\.\\.\\/([^/]+)\\/spec\\.yaml/m); cur = m ? m[1] : null }"
          "console.log(JSON.stringify({ category: cat, preview: prev }))")
    return node_json(js, root, design)


def export(design, set_, measure):
    out = REPO / "pilot" / design / f"{set_}{''.join(f'-{k}{v}' for k, v in measure.items())}-source-pattern.json"
    cmd = ["node", "tools/export-publicsewing.mjs", "--design", design, "--set", set_, "--out", str(out)]
    for k, v in measure.items():
        cmd += ["--measure", f"{k}={v}"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=REPO)
    if r.returncode:
        raise RuntimeError(r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "export failed")
    return out


# ------------------------------------------------------------------ outline geometry

class Outline:
    """A piece's outline: its edges in order (op indices of the split sewing path)."""

    def __init__(self, path):
        path = split_path(path, [])          # the closing segment as an op of its own
        self.path = path
        self.E = ops_to_edges(path)
        self.order = sorted(self.E)
        self.samples = {i: bez(e, np.linspace(0, 1, 60)) for i, e in self.E.items()}
        self.length = {i: float(np.sum(np.linalg.norm(np.diff(s, axis=0), axis=1))) for i, s in self.samples.items()}

    def locate(self, p):
        """(op index, t, distance) of the outline point nearest p."""
        best = (None, 0.0, 1e9)
        p = np.asarray(p, float)
        for i, s in self.samples.items():
            d = np.linalg.norm(s - p, axis=1); k = int(np.argmin(d))
            if d[k] < best[2]:
                best = (i, k / 59, float(d[k]))
        return best

    SNAPPED = []      # (point, mm): anchors taken to the nearest vertex, for the notes

    def vertex(self, p, tol=1.5, snap=8.0):
        """The index in self.order of the op starting at p (a vertex), or None. A point no vertex is
        within tol of goes to the nearest within snap (the fitted dress's cbWaist is 6.9 mm from
        the outline's corner, where its centre back curve ends)."""
        d = [float(np.linalg.norm(self.E[i]["p0"] - p)) for i in self.order]
        k = int(np.argmin(d))
        if d[k] < tol:
            return k
        if d[k] < snap:
            Outline.SNAPPED.append((tuple(float(v) for v in np.round(p, 1)), round(d[k], 1)))
            return k
        return None

    def arcs(self, ka, kb):
        """The two runs of ops between vertices ka and kb (indices into self.order)."""
        n = len(self.order)
        a = [self.order[(ka + j) % n] for j in range((kb - ka) % n)]
        b = [self.order[(kb + j) % n] for j in range((ka - kb) % n)]
        return a, b

    def span_len(self, ops):
        return sum(self.length[i] for i in ops)


def needed_splits(ol, points, tol=3.0):
    """Split requests [(op, t)] so each point lands on a vertex."""
    out = []
    for p in points:
        i, t, d = ol.locate(p)
        if d < tol and 0.02 < t < 0.98:
            out.append((i, t))
    return out


def outline_dart(o, mark, tol=3.0):
    """(i, j, leg lengths, angle) of the two neighbouring outline edges that make a dart: meeting
    sharply (under 60 degrees) at the tip, about as long as each other, the mark on one of them."""
    n_ = len(o.order)
    for kk, i in enumerate(o.order):
        j = o.order[(kk + 1) % n_]
        # on the leg's curve or its chord (the front's mark is midway along the chord, 2 mm off the
        # curve; the legs are drawn straight in any case)
        chord = lambda e: {"p0": e["p0"], "c1": None, "c2": None, "p3": e["p3"]}
        on = lambda e: min(float(np.min(np.linalg.norm(bez(x, np.linspace(0, 1, 60)) - mark, axis=1)))
                           for x in (e, chord(e))) <= tol
        if not (on(o.E[i]) or on(o.E[j])):
            continue
        apex = o.E[i]["p3"]
        L1, L2 = o.length[i], o.length[j]
        u, v = o.E[i]["p0"] - apex, o.E[j]["p3"] - apex
        ang = float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1))))
        if min(L1, L2) >= 20 and max(L1, L2) / min(L1, L2) <= 1.15 and ang <= 60:
            return i, j, L1, L2, ang
    return None


DART_MESH_MM = 12     # mesh of a piece with a closed dart (FashionCraft meshes its collars at 12 mm)


def inside_dart(piece, name, clear_mm=3.0):
    """A dart path drawn as a closed shape lying inside the piece's sewing line, at least clear_mm
    from it (the shell top's waist darts; a dart folded shut at a seam is drawn open, as a V)."""
    ops = piece["paths"][name]
    to = [pt(op["to"]) for op in ops if "to" in op]
    closed = any(op["type"] == "close" for op in ops) or (len(to) > 2 and np.linalg.norm(to[0] - to[-1]) < 0.5)
    if not closed or len(to) < 3:
        return False
    D = sample_ops(ops)
    O = sample_ops(piece["sewingPath"])
    def inside(p):
        x, y = O[:, 0], O[:, 1]; x2, y2 = np.roll(x, -1), np.roll(y, -1)
        c = ((y > p[1]) != (y2 > p[1])) & (p[0] < (x2 - x) * (p[1] - y) / (y2 - y + 1e-12) + x)
        return bool(np.count_nonzero(c) % 2)
    def dist(p):
        a, b_ = O, np.roll(O, -1, axis=0); ab = b_ - a
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
        return float(np.min(np.linalg.norm(p - (a + t[:, None] * ab), axis=1)))
    return all(inside(p) for p in D) and min(dist(p) for p in D) >= clear_mm


def sample_ops(ops, n=24):
    """A path's points, curves sampled n to a curve (draft mm)."""
    out, cur = [], None
    for op in ops:
        if op["type"] in ("move", "line"):
            cur = pt(op["to"]); out.append(cur)
        elif op["type"] == "curve":
            e = {"p0": cur, "c1": pt(op["cp1"]), "c2": pt(op["cp2"]), "p3": pt(op["to"])}
            out += list(bez(e, np.linspace(0, 1, n))[1:]); cur = e["p3"]
    return np.array(out)


def path_points(P, piece, name):
    ops = P[piece]["paths"].get(name)
    if not ops:
        return None
    pts, cur = [], None
    for op in ops:
        if op["type"] == "move":
            cur = pt(op["to"]); continue
        if op["type"] == "close" or "to" not in op:
            continue
        e = {"p0": cur, "p3": pt(op["to"]), "c1": pt(op["cp1"]) if op["type"] == "curve" else None,
             "c2": pt(op["cp2"]) if op["type"] == "curve" else None}
        pts.append(bez(e, np.linspace(0, 1, 30))); cur = e["p3"]
    return np.vstack(pts) if pts else None


def four_piece(sp, ol, name):
    """Two pairs of sides for a code along two fronts and two backs, or None; each side is a piece's
    runs (more than one either side of a dart). A level seam (a waist or yoke: every run along its
    piece's top or bottom) pairs front with front and back with back, up to 25 % apart (the norfolk
    jacket's middle pieces carry a 60 mm pleat into the yoke and the lower pieces); a side seam pairs
    pieces whose names match once front/back is taken out (norfolk: frontMiddle with backMiddle; the
    fitted dress: front with back, skirtFront with skirtBack); any other (a princess seam) front with
    front. Pairs must be within 12 % (60 % for gathers or pleats)."""
    by = {}
    for s_ in sp:
        by.setdefault(s_[0], []).append(s_)
    fr = [v for n, v in by.items() if re.search("front", n, re.I)]; bk = [v for n, v in by.items() if re.search("back", n, re.I)]
    if len(fr) != 2 or len(bk) != 2:
        return None
    lim = 0.6 if re.search(r"gather|pleat|ease", name) else 0.12
    L = lambda side: sum(x[2] for x in side)
    off = lambda p, q: abs(L(p) - L(q)) / max(L(p), L(q))
    levels = [level_of(ol[s_[0]], s_[1]) for s_ in sp]
    if None not in levels and set(levels) == {"top", "bottom"}:
        pairs = [(fr[0], fr[1]), (bk[0], bk[1])]
        return pairs if max(off(*p) for p in pairs) <= max(lim, 0.25) else None
    key = lambda side: re.sub("front|back", "", side[0][0], flags=re.I).lower()
    by_name = [(f_, b_) for f_ in fr for b_ in bk if key(f_) == key(b_)]
    # a side or shoulder seam joins a front to a back (every span along a top edge is a shoulder: the
    # princess dress's four, which the waist rule above had sewn front to front)
    if (re.search(r"\b(side|shoulder)\b", name) or set(levels) == {"top"}) and len(by_name) == 2 \
            and max(off(*p) for p in by_name) <= max(lim, 0.12):
        return by_name
    pairs = [(fr[0], fr[1]), (bk[0], bk[1])]
    return pairs if max(off(*p) for p in pairs) <= lim else None


def level_of(o, ops):
    """"top" or "bottom" when a span runs level along its piece's top or bottom edge, else None."""
    sp = np.vstack([o.samples[i] for i in ops]); al = np.vstack([o.samples[i] for i in o.order])
    lo, hi = al[:, 1].min(), al[:, 1].max()
    if np.ptp(sp[:, 1]) > 0.25 * max(np.ptp(sp[:, 0]), 1e-9):
        return None
    f = (sp[:, 1].mean() - lo) / max(hi - lo, 1e-9)
    return "top" if f < 0.2 else "bottom" if f > 0.8 else None


TURNED_BY_SPEC = [False]   # generate(): a turn-down collar the map calls a band
STAND_ONLY = False   # generate(): the collar is a stand whose fall is not modelled
MARK_FLIPS = []    # notes: spans moved off a mark that lay on another seam
GORGE_SUBS = []    # notes: anchors moved to the gorge


def anchor_ends(P, a):
    """The two end points of an anchor's stretch, and its mark (or None)."""
    pc = P[a["piece"]]
    mark = np.array([a["mark"]["x"], a["mark"]["y"]]) if a.get("mark") else None
    if a.get("between"):
        try:
            e0, e1 = pt(pc["namedPoints"][a["between"][0]]), pt(pc["namedPoints"][a["between"][1]])
        except KeyError:
            return None
        # a lapelled front's neckline mapped to a point off the outline (the norfolk jacket's
        # hps-edgeNeck: edgeNeck lies 32 mm inside the lapel): the sewn neckline ends at the gorge
        if "gorge" in pc["namedPoints"]:
            o, g = Outline(pc["sewingPath"]), pt(pc["namedPoints"]["gorge"])
            if o.locate(g)[2] < 1.5:
                fixed = [g if o.locate(e)[2] > 8.0 else e for e in (e0, e1)]
                if any(f is g for f in fixed):
                    GORGE_SUBS.append(f"{a['piece']} {'-'.join(a['between'])}: end off the outline taken to the gorge")
                    # its mark sits between the old ends (on the lapel): the shorter run instead
                    return fixed[0], fixed[1], None
        return e0, e1, mark
    if a.get("path"):
        pp = path_points(P, a["piece"], a["path"])
        return None if pp is None else (pp[0], pp[-1], mark if mark is not None else pp[len(pp) // 2])
    return None


def span_of(ol, a0, a1, mark):
    """The run of ops between a0 and a1 (vertices) on the side of the mark (or the shorter)."""
    ka, kb = ol.vertex(a0), ol.vertex(a1)
    if ka is None or kb is None or ka == kb:
        return None
    x, y = ol.arcs(ka, kb)
    if mark is not None:
        i, _, d = ol.locate(mark)
        if d < 6:
            return x if i in x else y
    return x if ol.span_len(x) <= ol.span_len(y) else y


def along_path(o, pp, tol=2.5):
    """The longest run of outline ops lying along a path (most of each op within tol of it), for a
    path anchor whose path only partly follows the outline."""
    if pp is None:
        return None
    near = []
    for i in o.order:
        d = np.min(np.linalg.norm(o.samples[i][:, None, :] - pp[None, :, :], axis=2), axis=1)
        near.append(np.mean(d < tol) > 0.8)
    n = len(near); best, cur = [], []
    for k in list(range(n)) * 2:
        if near[k] and o.order[k] not in cur:
            cur.append(o.order[k])
        else:
            if len(cur) > len(best): best = cur
            cur = []
        if len(cur) == n: best = cur; break
    return best or None


# ------------------------------------------------------------------ the generator

def spec_text(design):
    """The design's illustration spec in PublicSewing's site/illustrations/PROMPTS.md (empty if none)."""
    try:
        pm = open(Path(os.environ.get("PUBLICSEWING_DIR", REPO.parents[2] / "publicsewing")) / "site" / "illustrations" / "PROMPTS.md", encoding="utf-8").read()
    except OSError:
        return ""
    m_ = re.search(r"^### " + re.escape(design) + r":.*?(?=^### |\Z)", pm, re.S | re.M)
    return m_.group(0) if m_ else ""


STANDING = re.compile(r"\b(stand(ing)?(-up)? collar|standing|mandarin|band collar|neckband|band)\b", re.I)
COLOURS = [(r"white", [236, 234, 226]), (r"cream|ivory|ecru|off-white", [232, 224, 204]), (r"black", [34, 34, 38]),
           (r"navy", [44, 50, 78]), (r"grey|gray|charcoal", [92, 94, 98]), (r"brown|tobacco|chocolate", [96, 70, 50]),
           (r"khaki|tan|camel|fawn|beige|sand", [176, 156, 120]), (r"olive", [96, 100, 64]), (r"green", [54, 92, 64]),
           (r"teal", [36, 104, 108]), (r"blue|indigo", [52, 80, 128]), (r"red|scarlet|crimson", [150, 40, 44]),
           (r"burgundy|wine|maroon", [104, 36, 48]), (r"yellow|mustard", [204, 168, 64])]


def standing_collar(design):
    """The spec describes a collar that stands (a band, a stand-up or mandarin collar), not one that
    turns down: a dress shirt's "collar on a stand ... with a pointed turn-down" turns down."""
    t = spec_text(design).split("Leave out")[0]
    return bool(STANDING.search(t)) and not re.search(r"turn(ed|s)?[- ]?down|\bfall\b|lapel", t, re.I)


def spec_colour(txt):
    """The first colour word in the spec's description (its first paragraph), as sRGB; None if none."""
    first = txt.split("Leave out")[0]
    hits = [(m.start(), rgb) for pat, rgb in COLOURS for m in [re.search(r"\b(" + pat + r")\b", first, re.I)] if m]
    return min(hits)[1] if hits else None


def generate(design, set_=None):
    notes, not_modelled = [], []
    Outline.SNAPPED.clear(); GORGE_SUBS.clear(); MARK_FLIPS.clear(); TURNED_BY_SPEC[0] = False
    if design in EXCLUDE:
        return {"design": design, "skip": "raglan or kimono sleeves: left for the second run"}
    info = design_info(design)
    sex = "female" if (set_ or info.get("preview") or "").startswith(("cisFemale", "usdaGirl")) or design.startswith("womens") else "male"
    if (info.get("preview") or "").startswith(("usda", "cs151")) and not set_:
        return {"design": design, "skip": f"children's sizes ({info['preview']}): no tuned body yet"}
    if info.get("category") in ("trousers", "skirts", "hats", "swim"):
        return {"design": design, "skip": f"{info['category']}: the pipeline drapes upper-body garments only so far"}
    set_ = set_ or SETS[sex]
    # draft once to see whether a turned-down collar is there, then with the overrides
    measure = {"shoulderSlope": SLOPE[sex]}
    try:
        src = export(design, set_, measure)
    except RuntimeError as e:
        return {"design": design, "skip": f"export failed: {e}"}
    d = json.load(open(src, encoding="utf-8"))
    P, pm = d["pieces"], d.get("patternMap")
    if not pm:
        return {"design": design, "skip": "no pattern map"}
    collar_codes = [c for c in pm["codes"].values() if c["kind"] == "seam" and any(COLLAR.search(a["piece"]) for a in c["at"])]
    turned = any("collar" in a["piece"].lower() for c in collar_codes for a in c["at"]) and \
        not any(re.search(r"band", c["name"], re.I) for c in collar_codes)
    # a band collar sits on the neck, not round its base: drafted at the bare neck measurement it
    # gripped the nightshirt's neck (3,800-7,300 kPa, riding up to the chin); 4 cm of room
    # the spec's "turn-down collar" on a piece named collar, where the map names the seam a band (the
    # shirtwaist dress's "neckline and band"): drafted and draped as a band, it stood up and strained
    # (3,000 kPa over 850 cm2)
    if not turned and any("collar" in a["piece"].lower() for c in collar_codes for a in c["at"]) and \
            re.search(r"turn(ed|s)?[- ]?down", spec_text(design).split("Leave out")[0], re.I):
        turned = True
        TURNED_BY_SPEC[0] = True
    if turned and standing_collar(design):
        turned = False      # the spec's collar stands (the bar vest's "low standing collar")
    # a stand whose fall no seam joins (the dress shirt's collarFall): only the stand is modelled, so
    # it stands; folded down as a turned collar, it dragged the neckline and the fronts askew
    falls = [n for n in P if re.search(r"fall", n, re.I)]
    global STAND_ONLY
    STAND_ONLY = stand_only = turned and bool(falls) and not any(a["piece"] in falls for c in pm["codes"].values()
                                                     if c["kind"] == "seam" for a in c["at"])
    if stand_only:
        turned = False
        notes.append(f"collar: {', '.join(falls)} joined by no seam; the stand modelled alone, standing")
    band = bool(collar_codes) and not turned
    if turned or band:
        extra = 80 if turned else 40
        measure["neck"] = d["measurements"]["neck"] + extra
        try:
            src = export(design, set_, measure)
        except RuntimeError as e:
            return {"design": design, "skip": f"export failed with the neck widened: {e}"}
        d = json.load(open(src, encoding="utf-8")); P, pm = d["pieces"], d["patternMap"]
        notes.append(f"neck drafted at {measure['neck']} mm (+{extra}) for the {'turned-down' if turned else 'band'} collar")
    if any(re.search(r"raglan|kimono", n, re.I) for n in P):
        return {"design": design, "skip": "raglan or kimono sleeves: left for the second run"}

    # pieces kept for the first run
    keep = {}
    for n, pc in P.items():
        mats = pc["cut"]["materials"]
        fab = mats.get("fabric") or next((v for k, v in mats.items() if k not in ("lining", "interfacing")), None)
        if SKIP_PIECE.search(n) and not COLLAR.search(n) or not fab:
            not_modelled.append(n); continue
        if not re.search(r"front|back|side|yoke|sleeve|collar|band|stand|body", n, re.I):
            not_modelled.append(n); continue
        cut = fab[0]
        fold = pc["cut"].get("foldLine")
        if fold and abs(fold[0]["x"]) > 1 or fold and abs(fold[1]["x"]) > 1:
            notes.append(f"{n}: its fold is not at x 0; left out"); not_modelled.append(n); continue
        keep[n] = {"make": "unfold" if fold else ("pair" if cut["cut"] >= 2 else "single")}
        if cut.get("onFold") and not fold:
            # cut on the fold with no fold line (the shell top's back, whose centre edge slants
            # 7 mm): two halves joined at the centre instead
            keep[n] = {"make": "pair", "centre_seam": True}
        elif keep[n]["make"] == "pair" and re.search(r"front", n, re.I) and \
                not any(k.startswith("buttonhole") for k in pc["namedPoints"]) and \
                min(o["to"]["x"] for o in pc["sewingPath"] if "to" in o) > -1.0 and \
                np.ptp([o["to"]["y"] for o in pc["sewingPath"] if "to" in o and abs(o["to"]["x"]) < 1.0] or [0]) > 150:
            # a front cut in two with no opening: no buttons and no overlap past the centre front (the
            # t-shirt's, whose map has no centre seam: draped as two loose halves, an open front)
            keep[n] = {"make": "pair", "centre_seam": True}
            notes.append(f"{n}: cut in two with no opening (no buttons, its edge on the centre front); halves joined at the centre")
    if not any(re.search(r"front", n, re.I) for n in keep) or not any(re.search(r"back", n, re.I) for n in keep):
        return {"design": design, "skip": f"no front and back body pieces among {list(keep)}"}

    # --- where the codes' ends fall on the outlines: split curves there so each is a vertex; then the
    # spans. A second round splits each sleeve's cap at its top, once the cap is known.
    codes = {k: c for k, c in pm["codes"].items() if c["kind"] == "seam"}
    extra = {n: [] for n in keep}
    for _round in range(2):
        ol0 = {n: Outline(P[n]["sewingPath"]) for n in keep}
        splits = {n: [] for n in keep}
        for c in codes.values():
            for a in c["at"]:
                if a["piece"] in keep and a.get("drafted"):
                    ends = anchor_ends(P, a)
                    if ends:
                        splits[a["piece"]] += needed_splits(ol0[a["piece"]], ends[:2])
        for n in keep:
            splits[n] += needed_splits(ol0[n], extra[n])
            # one split per place
            uniq = []
            for i, t in sorted(splits[n]):
                if not any(i == j and abs(t - u) < 0.02 for j, u in uniq):
                    uniq.append((i, t))
            splits[n] = uniq
        ol = {n: Outline(split_path(P[n]["sewingPath"], splits[n])) for n in keep}
        spans = {}            # code -> [(piece, ops, length)]
        alts = {}             # (code, piece, ops) -> the other way round, for anchors with a mark
        for k, c in codes.items():
            out = []
            for a in c["at"]:
                if a["piece"] not in keep or not a.get("drafted"):
                    continue
                ends = anchor_ends(P, a)
                if not ends:
                    continue
                sp = span_of(ol[a["piece"]], *ends)
                if not sp and a.get("path"):
                    sp = along_path(ol[a["piece"]], path_points(P, a["piece"], a["path"]))
                if sp:
                    out.append((a["piece"], sp, ol[a["piece"]].span_len(sp)))
                    if a.get("between") and ends[2] is not None:
                        ka_, kb_ = ol[a["piece"]].vertex(ends[0]), ol[a["piece"]].vertex(ends[1])
                        x_, y_ = ol[a["piece"]].arcs(ka_, kb_)
                        alts[(k, a["piece"], tuple(sp))] = y_ if sp == x_ else x_
            if out:
                spans[k] = out
        # a span its mark put over another code's span on the same piece, where the other way round
        # is clear: the other way (the princess dress's side front: its princess seam's mark lies on
        # the side seam, so the seam took the side seam and armhole and the piece was left out)
        for (k, pc_, sp_), alt in alts.items():
            others = {i for k2, sps in spans.items() if k2 != k for p2, ops2, _ in sps if p2 == pc_ for i in ops2}
            if set(sp_) & others and not set(alt) & others:
                spans[k] = [(p2, alt, ol[pc_].span_len(alt)) if (p2 == pc_ and tuple(ops2) == sp_) else (p2, ops2, l2)
                            for p2, ops2, l2 in spans[k]]
                MARK_FLIPS.append(f"{pc_}: code {k}'s mark lies on another seam; the other way round taken")
        more = False
        for k, sp in spans.items():
            sl = [x for x in sp if SLEEVE.search(x[0])]
            if sl and any(not SLEEVE.search(x[0]) and not COLLAR.search(x[0]) for x in sp):
                sl.sort(key=lambda x: float(np.vstack([ol[x[0]].samples[i] for i in x[1]])[:, 1].min()))
                n, ops, _ = sl[0]
                allp = np.vstack([ol[n].samples[i] for i in ops]); top = allp[np.argmin(allp[:, 1])]
                if ol[n].vertex(top, tol=1.5) is None and not any(np.linalg.norm(np.array(q) - top) < 2 for q in extra[n]):
                    extra[n].append(top.tolist()); more = True
        if not more:
            break

    # point anchors (a side body's armhole marked by one point): the run of edges round the point
    # that no other code claims
    claimed0 = {(p, i) for sp in spans.values() for p, ops, _ in sp for i in ops}
    for k, c in codes.items():
        for a in c["at"]:
            if not a.get("point") or a["piece"] not in keep or not a.get("drafted"):
                continue
            q = P[a["piece"]]["namedPoints"].get(a["point"])
            if not q:
                continue
            o = ol[a["piece"]]; i, t, dd = o.locate(pt(q))
            if dd > 3 or (a["piece"], i) in claimed0:
                continue
            n_ = len(o.order); kk = o.order.index(i); run = [i]
            for step in (-1, 1):
                m = kk
                for _ in range(n_):
                    m += step; op = o.order[m % n_]
                    if (a["piece"], op) in claimed0 or op in run: break
                    run.insert(0, op) if step < 0 else run.append(op)
            spans.setdefault(k, []).append((a["piece"], run, o.span_len(run)))
            claimed0 |= {(a["piece"], op) for op in run}

    # an armhole's body spans run on over edges no other code claims (a draft's armhole path may stop
    # at the pitch point), until they meet another seam
    claimed = {}
    for k, sp in spans.items():
        for p, ops, _ in sp:
            for i in ops:
                claimed.setdefault((p, i), set()).add(k)
    for k, sp in spans.items():
        if not (any(SLEEVE.search(x[0]) for x in sp) and any(not SLEEVE.search(x[0]) and not COLLAR.search(x[0]) for x in sp)):
            continue
        grown = []
        for p, ops, L in sp:
            if SLEEVE.search(p) or COLLAR.search(p):
                grown.append((p, ops, L)); continue
            o = ol[p]; n_ = len(o.order); ks = [o.order.index(i) for i in ops]
            lo, hi = ks[0], ks[-1]
            ops2 = list(ops)
            for _ in range(n_):
                prev = o.order[(lo - 1) % n_]
                if (p, prev) in claimed or prev in ops2: break
                ops2.insert(0, prev); lo -= 1
            for _ in range(n_):
                nxt = o.order[(hi + 1) % n_]
                if (p, nxt) in claimed or nxt in ops2: break
                ops2.append(nxt); hi += 1
            grown.append((p, ops2, o.span_len(ops2)))
        spans[k] = grown

    # --- darts in an outline: the pattern map's dart codes give each dart's drawn path; where two
    # consecutive outline edges of like length meet at a sharp angle with their outer ends on the
    # path (the dart drawn folded shut at the seam) or their shared point on it,
    # the legs are sewn to each other and left out of every other span (the shell top's side seam
    # ran through its bust dart's legs and never balanced against the back's)
    dart_joins, dart_ops, inner_darts, chord_ops = [], {}, {}, {}
    for k, c in pm["codes"].items():          # (codes holds the seam codes only)
        if c.get("kind") != "dart":
            continue
        for a in c["at"]:
            pc, pn = a["piece"], a.get("path")
            if pc in keep and not pn and a.get("point") in (P[pc].get("namedPoints") or {}):
                # a dart cut into the outline, marked by a point on a leg (the fitted dress's
                # waist darts): two neighbouring edges meeting sharply at its tip, the mark on one
                hit = outline_dart(ol[pc], pt(P[pc]["namedPoints"][a["point"]]))
                if hit:
                    i, j, L1, L2, ang = hit
                    dart_ops.setdefault(pc, set()).update({i, j})
                    # drawn straight: curved legs that leave the tip side by side came within
                    # 0.27 mm of each other (FashionCraft refuses an outline that touches itself)
                    chord_ops.setdefault(pc, set()).update({i, j})
                    dart_joins.append({"code": k, "name": f"{c['name']} ({pc})", "kind": "dart", "a": [(pc, [i], L1)], "b": [(pc, [j], L2)]})
                    notes.append(f"{pc}: dart at {a['point']} closed (legs {L1:.0f} / {L2:.0f} mm, {ang:.0f} degrees, drawn straight)")
                else:
                    notes.append(f"{pc}: dart at {a['point']} not found in the outline")
                continue
            if pc not in keep or not pn or pn not in (P[pc].get("paths") or {}):
                continue
            o = ol[pc]; n_ = len(o.order)
            pts = [pt(op["to"]) for op in P[pc]["paths"][pn] if "to" in op]
            if inside_dart(P[pc], pn):
                # a dart drawn as a closed shape inside the piece (a waist dart's diamond): the
                # pipeline cuts it out as a hole and sews its two sides together
                inner_darts.setdefault(pc, []).append(pn)
                notes.append(f"{pc}: {pn} inside the piece, closed as a sewn hole")
                continue
            for kk, i in enumerate(o.order):
                j = o.order[(kk + 1) % n_]
                apex = o.E[i]["p3"]
                # the drawn path is the dart folded shut at the seam: its ends are the legs' bases
                near = lambda p_: min(np.linalg.norm(p_ - q) for q in pts) <= 3.0
                if not (near(o.E[i]["p0"]) and near(o.E[j]["p3"])) and not near(apex):
                    continue
                L1, L2 = o.length[i], o.length[j]
                u, v = o.E[i]["p0"] - apex, o.E[j]["p3"] - apex
                ang = float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1))))
                if min(L1, L2) < 20 or max(L1, L2) / min(L1, L2) > 1.15 or ang > 60:
                    continue
                dart_ops.setdefault(pc, set()).update({i, j})
                dart_joins.append({"code": k, "name": f"{c['name']} ({pc})", "kind": "dart", "a": [(pc, [i], L1)], "b": [(pc, [j], L2)]})
                notes.append(f"{pc}: dart closed (legs {L1:.0f} / {L2:.0f} mm, {ang:.0f} degrees)")
                break
    if dart_ops:
        for k in list(spans):
            if k not in codes:
                del spans[k]; continue
            out_ = []
            for p, ops, _ in spans[k]:
                # a span the dart's legs ran through splits into the runs either side of it, in
                # outline order (the shoulder-to-hip side seam above and below the bust dart): sewn
                # as one chain, each run its own group
                run, o = [], ol[p]
                for i in ops:
                    if i in dart_ops.get(p, ()):
                        if run: out_.append((p, run)); run = []
                        continue
                    if run and o.order[(o.order.index(run[-1]) + 1) % len(o.order)] != i:
                        out_.append((p, run)); run = []
                    run.append(i)
                if run: out_.append((p, run))
            spans[k] = [(p, ops, ol[p].span_len(ops)) for p, ops in out_]

    # pieces cut on the fold with no fold line: their halves joined along the edges at the centre
    for n, k_ in keep.items():
        if not k_.get("centre_seam"):
            continue
        # a hem or edge finish does not claim an edge (the t-shirt's hemBase path ran up its centre front)
        o = ol[n]; claimed_ = {i for k_c, sp in spans.items() for p, ops, _ in sp if p == n for i in ops
                               if k_c not in codes or not re.search(r"\bhem|edge finish|facing|binding", codes[k_c]["name"], re.I)}
        cb = [i for i in o.order if abs(o.E[i]["p0"][0]) < 10 and abs(o.E[i]["p3"][0]) < 10 and i not in claimed_]
        if cb:
            dart_joins.append({"code": "CB", "name": f"centre seam ({n})", "kind": "cross", "a": [(n, cb, o.span_len(cb))], "b": [(n, cb, o.span_len(cb))]})
            notes.append(f"{n}: cut on the fold with no fold line; two halves joined at the centre")

    # --- which codes are seams, and their two sides
    joins = list(dart_joins)
    for k, sp in spans.items():
        name = codes[k]["name"].lower()
        kind = None
        # a seam to a piece left out joins the others to that piece, not to each other (the cowl
        # top's "cowl to neckline": with the cowl left out it sewed the front neckline to the back's)
        gone = sorted({a["piece"] for a in codes[k]["at"] if a["piece"] in not_modelled and a["piece"] not in keep})
        kept_ = {a["piece"] for a in codes[k]["at"] if a["piece"] in keep}
        if gone and not re.search(r"armhole|sleeve", name) and not any(COLLAR.search(p_) or SLEEVE.search(p_) for p_ in kept_):
            notes.append(f"code {k} ({codes[k]['name']}): joins {', '.join(gone)}, not modelled; not sewn")
            continue
        if re.search(r"\bhem|outer edge|edge finish|facing|faced|lining|topstitch|casing|bound|binding|worked|finish", name) \
                and not re.search(r"seam|set into", name):
            continue
        sl = [s for s in sp if SLEEVE.search(s[0])]
        co = [s for s in sp if COLLAR.search(s[0])]
        body = [s for s in sp if not SLEEVE.search(s[0]) and not COLLAR.search(s[0])]
        if sl and body and len({s[0] for s in sl}) <= 2:
            kind, A, B = "armhole", body, sl
        elif co and body:
            kind, A, B = "collar", body, co
        elif len(sp) == 2 and all(SLEEVE.search(x[0]) for x in sp) and sp[0][0] != sp[1][0] and \
                re.search(r"topsleeve|undersleeve", sp[0][0] + sp[1][0], re.I) and re.search(r"front|fore|back|hind|elbow", name):
            kind, A, B = ("forearm" if re.search(r"front|fore", name) else "hind"), [sp[0]], [sp[1]]
        elif sl and not body and not co and re.search(r"cap|armhole", name):
            kind, A, B = "cap-only", [], sl
        elif len(sp) == 2 and sp[0][0] == sp[1][0]:
            kind, A, B = ("underarm" if SLEEVE.search(sp[0][0]) else "self"), [sp[0]], [sp[1]]
        elif len(sp) == 1 and keep[sp[0][0]]["make"] == "pair" and re.search(r"cent(re|er)", name):
            kind, A, B = "cross", sp, sp
        elif not sl and re.fullmatch(r"\s*armhole\s*", name):
            # an armhole no sleeve joins is an edge (the sleeveless princess dress's, sewn front to
            # back it twisted 178 mm)
            notes.append(f"code {k} ({codes[k]['name']}): no sleeve; an edge, not sewn")
            continue
        elif len({s_[0] for s_ in sp}) == 4 and four_piece(sp, ol, name):
            # four pieces, two fronts and two backs, along one code (four_piece: a level seam front to
            # front and back to back, pleats or gathers allowed; a side seam front to back by name;
            # a piece's runs either side of a dart go together: the fitted dress's side and waist)
            for a_, b_ in four_piece(sp, ol, name):
                joins.append({"code": k, "name": codes[k]["name"], "kind": "seam", "a": a_, "b": b_})
            continue
        else:
            if len(sp) < 2 or len(sp) > 8:
                continue
            best = None
            # "skirt to bodice": the pieces named after the first word go on one side only (with the
            # fitted dress's skirt waists cut short by an incomplete map, the back bodice and front
            # skirt balanced the front bodice and back skirt within 7 %)
            to = re.match(r"\s*(\w+) to (\w+)", name)
            named = (lambda pc: to.group(1).lower() in pc.lower()) if to else None
            if named and not any(named(s[0]) for s in sp):
                named = None
            # a level seam (each span along its piece's top or bottom: a waist): bottoms on one side,
            # tops on the other (the shirtwaist dress's waist "yoke seam" balanced front bodice + front
            # skirt against back bodice + back skirt, sewing the front to the back)
            lev = {j: level_of(ol[s[0]], s[1]) for j, s in enumerate(sp)}
            if not (None not in lev.values() and len(set(lev.values())) == 2):
                lev = None
            for mask in range(1, 2 ** len(sp) - 1):
                a = [s for j, s in enumerate(sp) if mask >> j & 1]; b = [s for j, s in enumerate(sp) if not mask >> j & 1]
                if {s[0] for s in a} & {s[0] for s in b}:
                    continue
                if lev and len({lev[j] for j in range(len(sp)) if mask >> j & 1}) != 1:
                    continue
                if named and not (all(named(s[0]) for s in a) and not any(named(s[0]) for s in b)) \
                        and not (all(named(s[0]) for s in b) and not any(named(s[0]) for s in a)):
                    continue
                la, lb = sum(s[2] for s in a), sum(s[2] for s in b)
                r = abs(la - lb) / max(la, lb)
                if best is None or r < best[0]:
                    best = (r, a, b)
            lim = 0.6 if re.search(r"gather|pleat|ease", name) else 0.12
            if not best or best[0] > lim:
                notes.append(f"code {k} ({codes[k]['name']}): no balanced sides, not sewn "
                             f"(spans {', '.join(f'{p_} {l_:.0f} mm' for p_, _, l_ in sp)}"
                             + (f"; best {best[0] * 100:.0f} % apart" if best else "") + ")")
                continue
            kind, A, B = "seam", best[1], best[2]
            # a level seam with a front and a back piece each side: sewn front to front and back to
            # back (one chain would run both pieces centre to side, doubling back across the body:
            # the shirtwaist dress's, anorak's and nightgown's yoke seams, 100-218 mm open)
            fb = lambda side: {w_: [s_ for s_ in side if re.search(w_, s_[0], re.I)] for w_ in ("front", "back")}
            fa_, fb_ = fb(A), fb(B)
            if lev and len(A) == 2 and len(B) == 2 and all(len(x[w_]) == 1 for x in (fa_, fb_) for w_ in ("front", "back")):
                for w_ in ("front", "back"):
                    joins.append({"code": k, "name": codes[k]["name"], "kind": kind, "a": fa_[w_], "b": fb_[w_]})
                continue
        joins.append({"code": k, "name": codes[k]["name"], "kind": kind, "a": A, "b": B})
    # a map that keeps the sleeve's cap and the body's armhole in separate codes: join them
    cap_only = [j for j in joins if j["kind"] == "cap-only"]
    if cap_only and not any(j["kind"] == "armhole" for j in joins):
        body_arm = next((j for j in joins if j["kind"] == "seam" and re.search(r"armhole", j["name"], re.I)
                         and not any(SLEEVE.search(p) for p, _, _ in j["a"] + j["b"])), None)
        if body_arm:
            joins.remove(body_arm)
            cap_only[0].update(kind="armhole", a=body_arm["a"] + body_arm["b"], name=body_arm["name"] + " / " + cap_only[0]["name"])
        else:
            inferred = infer_armhole(keep, spans, joins, ol, sum(x[2] for x in cap_only[0]["b"]), notes)
            if inferred:
                cap_only[0].update(kind="armhole", a=inferred, name=cap_only[0]["name"] + " (body armhole inferred)")
    joins = [j for j in joins if j["kind"] != "cap-only"]

    # --- edge groups per piece: each span a group named after its code
    def slug(s):
        return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:18]
    group_of = {n: {} for n in keep}       # piece -> {tuple(ops): group name}
    shoulder_code = next((j for j in joins if j["kind"] == "seam" and "shoulder" in j["name"].lower()), None)
    for j in joins:
        for side in ("a", "b"):
            for piece, ops, _ in j[side]:
                key = tuple(ops)
                if key in group_of[piece]:
                    continue
                base = f"{j['code'].lower()}-{slug(j['name'])}"
                if "shoulder" in j["name"].lower():
                    base = "shoulder"
                n_same = sum(1 for g in group_of[piece].values() if g.startswith(base))
                group_of[piece][key] = base + (f"{n_same + 1}" if n_same else "")
    pieces = {}
    for n, k in keep.items():
        o = ol[n]
        assigned = {}
        for ops, g in group_of[n].items():
            for i in ops:
                assigned[i] = g
        # loop order; for an unfolded piece, start after the op along the fold
        order = list(o.order)
        if k["make"] == "unfold":
            fold = [i for i in order if abs(o.E[i]["p0"][0]) < 1 and abs(o.E[i]["p3"][0]) < 1]
            fl = P[n]["cut"].get("foldLine")
            if fl and fold:
                # the fold is the edge whose ends are the draft's fold line (a front may have other short
                # edges on the centre line); others on it stay in the outline
                ends = {(round(q["x"]), round(q["y"])) for q in fl}
                exact = [i for i in fold if {(round(o.E[i]["p0"][0]), round(o.E[i]["p0"][1])),
                                              (round(o.E[i]["p3"][0]), round(o.E[i]["p3"][1]))} == ends]
                fold = exact or sorted(fold, key=lambda i: -o.length[i])
            if fold:
                # the fold and any edges on the centre line next to it (a slit below a fold): all of them
                # become the fold, so the unfolded piece does not touch itself (the slit is closed)
                f = order.index(fold[0]); N_ = len(order); on = lambda i: abs(o.E[i]["p0"][0]) < 1 and abs(o.E[i]["p3"][0]) < 1
                lo, hi = f, f
                while on(order[(lo - 1) % N_]) and (hi - lo) < N_ - 1: lo -= 1
                while on(order[(hi + 1) % N_]) and (hi - lo) < N_ - 1: hi += 1
                if hi > lo:
                    notes.append(f"{n}: {hi - lo} more edge(s) on its centre line joined to the fold (a slit, closed)")
                fold = [order[k % N_] for k in range(lo, hi + 1)]
                order = [order[(hi + 1 + k) % N_] for k in range(N_ - (hi - lo + 1))]
                if any(i in ops for i in fold for ops in group_of[n]):
                    notes.append(f"{n}: a seam runs along its fold; left out"); not_modelled.append(n); continue
            elif not (abs(o.E[order[0]]["p0"][0]) < 1 and abs(o.E[order[-1]]["p3"][0]) < 1):
                notes.append(f"{n}: no edge along the fold; left out"); not_modelled.append(n); continue
            # (otherwise the path's closing segment is the fold, and the outline already runs from it)
        groups, free = [], 0
        for i in order:
            g = assigned.get(i)
            if g is None:
                if groups and groups[-1][0].startswith("edge") and groups[-1][2] is None:
                    groups[-1][1].append(i); continue
                free += 1; groups.append([f"edge{free}", [i], None]); continue
            if groups and groups[-1][0] == g:
                groups[-1][1].append(i)
            else:
                groups.append([g, [i], "merge"])
        # a span split across the loop's start comes out as two groups of the same name: rotate
        if len(groups) > 1 and groups[0][0] == groups[-1][0] and k["make"] != "unfold":
            groups[-1][1] += groups[0][1]; groups = groups[1:]
        names = [g[0] for g in groups]
        if len(set(names)) != len(names):
            notes.append(f"{n}: group {names} repeats; left out"); not_modelled.append(n); continue
        pieces[n] = {"source": n, "make": k["make"], "edges": [[g[0], g[1]] + (["merge"] if g[2] else []) for g in groups]}
        if splits[n]:
            pieces[n]["splits"] = {n: [[int(i), round(float(t), 4)] for i, t in splits[n]]}
        if inner_darts.get(n):
            pieces[n]["darts"] = inner_darts[n]
        chords = [g[0] for g in groups if set(g[1]) <= chord_ops.get(n, set())]
        if chords:
            pieces[n]["chord"] = chords
        if inner_darts.get(n) or dart_ops.get(n):
            # a dart's point on the 25 mm mesh closed as a pinch (the shell top: 243-269 kPa over
            # 1-2 cm2); at 12 mm, 52 kPa spread along the dart, the drape ~10 % slower
            pieces[n]["mesh_mm"] = DART_MESH_MM
    if "topsleeve" in pieces and "undersleeve" in pieces:
        tp = two_piece(pieces, joins, ol, splits, notes)
        if tp:
            pieces["topsleeve"] = tp; pieces.pop("undersleeve")
        else:
            for n in ("topsleeve", "undersleeve"):
                pieces.pop(n, None); not_modelled.append(n)
    for p_, d_ in sorted(set(Outline.SNAPPED)):
        notes.append(f"anchor {p_} not on the outline: taken to the nearest corner, {d_} mm off")
    notes += sorted(set(GORGE_SUBS)) + sorted(set(MARK_FLIPS))
    return finish(design, set_, sex, measure, d, P, pieces, joins, group_of, keep, notes, not_modelled, ol)


def infer_armhole(keep, spans, joins, ol, cap_len, notes):
    """The body's armhole when the map marks only the sleeve's cap: on each body piece, the run of
    edges no code claims that starts at its shoulder seam, or on a panel with no shoulder, its highest
    unclaimed run. Kept only if their length is within 15% of the cap's."""
    claimed = {(p, i) for sp in spans.values() for p, ops, _ in sp for i in ops}
    shoulder = {}
    for j in joins:
        if "shoulder" in j["name"].lower():
            for p, ops, _ in j["a"] + j["b"]:
                shoulder[p] = ops
    out = []
    for n in keep:
        if SLEEVE.search(n) or COLLAR.search(n):
            continue
        o = ol[n]; N = len(o.order)
        runs, cur = [], []
        for k in range(N * 2):
            i = o.order[k % N]
            if (n, i) not in claimed and i not in cur:
                cur.append(i)
            else:
                if cur: runs.append(cur)
                cur = []
        runs = [r for r in {tuple(r): r for r in runs}.values() if len(r) < N]
        if not runs:
            continue
        pick = None
        if n in shoulder:
            ends = [o.E[shoulder[n][0]]["p0"], o.E[shoulder[n][-1]]["p3"]]
            for r in runs:
                a, b = o.E[r[0]]["p0"], o.E[r[-1]]["p3"]
                # the shoulder's outer end (the one away from the neck: larger |x|) meets the run
                outer = max(ends, key=lambda v: abs(v[0]))
                if np.linalg.norm(a - outer) < 1.5 or np.linalg.norm(b - outer) < 1.5:
                    pick = r
        elif re.search(r"side|under|panel", n, re.I):
            pick = min(runs, key=lambda r: float(np.vstack([o.samples[i] for i in r])[:, 1].mean()))
        if pick:
            out.append((n, pick, o.span_len(pick)))
    total = sum(x[2] for x in out)
    if not out or abs(total - cap_len) / cap_len > 0.15:
        notes.append(f"armhole inferred from unclaimed edges: {total:.0f} mm against the cap's {cap_len:.0f} mm; not used")
        return None
    return out


def two_piece(pieces, joins, ol, splits, notes):
    """The pipeline's two_piece spec for a topsleeve and undersleeve (the library two-part sleeve):
    on each, the hind-arm seam (wrist to top), the cap (hind to forearm), the forearm seam (top to
    wrist) and the hem, in outline order; and how many cap ops come before the topsleeve's top."""
    fj = next((j for j in joins if j["kind"] == "forearm"), None)
    hj = next((j for j in joins if j["kind"] == "hind"), None)
    if not fj or not hj:
        notes.append("two-piece sleeve: its forearm and hind-arm seams were not both found; sleeves left out"); return None
    spec = {}
    for key, n in (("a", "topsleeve"), ("b", "undersleeve")):
        o = ol[n]; order = o.order; N = len(order)
        hind = next(ops for p, ops, _ in hj["a"] + hj["b"] if p == n)
        fore = next(ops for p, ops, _ in fj["a"] + fj["b"] if p == n)
        k_h_end = (order.index(hind[-1]) + 1) % N; k_f_start = order.index(fore[0])
        k_f_end = (order.index(fore[-1]) + 1) % N; k_h_start = order.index(hind[0])
        arc1 = [order[(k_h_end + m) % N] for m in range((k_f_start - k_h_end) % N)]     # after hind, before forearm
        arc2 = [order[(k_f_end + m) % N] for m in range((k_h_start - k_f_end) % N)]     # after forearm, before hind
        my = lambda ops: float(np.vstack([o.samples[i] for i in ops])[:, 1].mean()) if ops else 1e9
        if not arc1 or not arc2:
            notes.append(f"two-piece sleeve: {n}'s cap or hem is missing between its seams; sleeves left out"); return None
        rev_w = my(arc1) > my(arc2)            # the outline runs the other way round: cap after the forearm seam
        cap, hem = (arc2, arc1) if rev_w else (arc1, arc2)
        up = o.E[hind[-1]]["p3"][1] < o.E[hind[0]]["p0"][1]       # hind runs wrist -> top in outline order
        if up == rev_w:
            notes.append(f"two-piece sleeve: {n}'s seams and cap are not in sleeve order; sleeves left out"); return None
        spec[key] = {"hind": hind, "cap": cap, "forearm": fore, "hem": hem}
        if rev_w:
            spec.setdefault("reversed", []).append(key)
        if key == "a":
            seq = cap[::-1] if rev_w else cap         # the cap from the hind seam towards the forearm
            allp = [(i, o.E[i]["p0" if rev_w else "p3"]) for i in seq[:-1]]
            ti = 1 + min(range(len(allp)), key=lambda m: allp[m][1][1]) if allp else 1
            spec["top_index"] = ti
    return {"source": "topsleeve", "make": "pair", "plane": "parked", "edges": [],
            "two_piece": {"under": "undersleeve", "fit": {"hind": "top", "forearm": "ends"}, "a": spec["a"], "b": spec["b"],
                          "top_index": spec["top_index"], "reversed": spec.get("reversed", [])},
            "splits": {n: [[int(i), round(float(t), 4)] for i, t in splits[n]] for n in ("topsleeve", "undersleeve") if splits[n]}}


def armhole_loop(body, joins, group_of, ol):
    """The armhole's spans in order round the arm, each traversed to the vertex it shares with the
    next span's piece: [(piece, ops, the group beside that vertex on its own piece)], and the index of
    the first span after the shoulder. Spans link where a seam joins the groups beside their ends."""
    def ends(p, ops):
        o = ol[p]; return o.E[ops[0]]["p0"], o.E[ops[-1]]["p3"]
    def touching(p, v, own):
        """Groups of piece p (other than its span `own`) with an end at vertex v."""
        out = []
        for g_ops, g in group_of[p].items():
            if g_ops == tuple(own):
                continue
            a, b = ends(p, list(g_ops))
            if np.linalg.norm(a - v) < 1.5 or np.linalg.norm(b - v) < 1.5:
                out.append((g_ops, g))
        return out
    partners = {}
    for j in joins:
        if j["kind"] not in ("seam", "cross"):
            continue
        for s1, s2 in (("a", "b"), ("b", "a")):
            for p, ops, _ in j[s1]:
                partners.setdefault((p, tuple(ops)), []).extend((q, tuple(o2), "shoulder" in j["name"].lower()) for q, o2, _ in j[s2])
    nodes = [(p, ops) for p, ops, _ in body]
    if len(nodes) == 1:
        return None
    link = {}   # (span index, end 0/1) -> (span index, end, via shoulder, own group at that end)
    for i, (p, ops) in enumerate(nodes):
        for e, v in enumerate(ends(p, ops)):
            for g_ops, g in touching(p, v, ops):
                for q, q_ops, sh in partners.get((p, g_ops), []):
                    for k, (p2, ops2) in enumerate(nodes):
                        if k == i or p2 != q:
                            continue
                        for e2, v2 in enumerate(ends(p2, ops2)):
                            if any(gg_ops == q_ops for gg_ops, _ in touching(p2, v2, ops2)):
                                link[(i, e)] = (k, e2, sh, g)
    # ends still unlinked: two pieces on the same side of one seam, meeting at it (the shirtwaist
    # dress's bodices: its armhole is all on them, and they meet only where both join the skirt)
    loose = [(i, e) for i in range(len(nodes)) for e in (0, 1) if (i, e) not in link]
    for i, e in loose:
        gi = {g for _, g in touching(nodes[i][0], ends(*nodes[i])[e], nodes[i][1])}
        for k, e2 in loose:
            if k != i and (i, e) not in link and (k, e2) not in link and nodes[k][0] != nodes[i][0]:
                gk = {g for _, g in touching(nodes[k][0], ends(*nodes[k])[e2], nodes[k][1])}
                same = gi & gk
                # the same code's group at both ends, each piece on the same side of its seam
                side_of = lambda pc: {(j["code"], sd) for j in joins if j["kind"] == "seam" for sd in ("a", "b")
                                      if any(p == pc for p, _, _ in j[sd])}
                if same and side_of(nodes[i][0]) & side_of(nodes[k][0]):
                    g = sorted(same)[0]
                    link[(i, e)] = (k, e2, False, g); link[(k, e2)] = (i, e, False, g)
    # walk: start at a span end linked through the shoulder (leave by it later), go the other way
    start = next(((i, e) for (i, e), (_, _, sh, _) in link.items() if sh and re.search("back", nodes[i][0], re.I)), None)
    if start is None:
        start = next(((i, e) for (i, e), (_, _, sh, _) in link.items() if sh), None)
    if start is None:
        return None
    i, e_out = start                    # this span ends at the shoulder: traverse it towards end e_out
    order, k_sh, seen = [], None, set()
    while i not in seen:
        seen.add(i)
        nb = link.get((i, e_out))
        if nb is None:
            return None
        k, e2, sh, g = nb
        order.append((nodes[i][0], nodes[i][1], g))
        if sh:
            k_sh = len(order)
        i, e_out = k, 1 - e2
    if len(order) != len(nodes) or k_sh is None:
        return None
    k_sh %= len(order)
    return order, k_sh


def finish(design, set_, sex, measure, d, P, pieces, joins, group_of, keep, notes, not_modelled, ol):
    """Sides, placement, seams, sleeves, collar, buttons, stages."""
    def xs(piece, ops):
        return float(np.mean(np.vstack([ol[piece].samples[i] for i in ops])[:, 0]))
    # which copy of a pair, and which half of an unfolded piece, is the avatar's left: the drafted one
    # when the piece's armhole or side lies at +x
    left_drafted = {}
    for n in pieces:
        o = ol[n]; allx = np.vstack(list(o.samples.values()))[:, 0]
        ref = [(p, ops) for j in joins if j["kind"] in ("armhole", "seam") for side in ("a", "b") for p, ops, _ in j[side] if p == n]
        if SLEEVE.search(n):
            fr = [v["x"] for k, v in P[n]["namedPoints"].items() if "front" in k.lower() and "cp" not in k.lower()]
            left_drafted[n] = bool(fr) and np.mean(fr) < 0     # front drafted on -x: the drafted sleeve is the left one
            continue
        if pieces[n]["make"] == "unfold":
            left_drafted[n] = allx.mean() >= 0
        elif allx.min() > -5 or allx.max() < 5:
            left_drafted[n] = allx.mean() > 0            # drafted wholly on one side of the centre line
        else:
            left_drafted[n] = (np.mean([xs(p, ops) for p, ops in ref]) if ref else allx.mean()) >= (allx.min() + allx.max()) / 2
    def copy(n, side):
        """(copy id, group suffix) for a side (L or R) of piece n."""
        mk = pieces[n]["make"]
        if mk == "pair":
            return f"{n}-{'a' if (side == 'L') == left_drafted[n] else 'b'}", ""
        if mk == "unfold":
            return n, "-r" if (side == "L") == left_drafted[n] else "-l"
        return n, ""
    def ref_(n, ops, side):
        cid, sfx = copy(n, side); return [cid, group_of[n][tuple(ops)] + sfx]

    seams, sleeves, collar = [], [], None
    shoulder_code = next((j for j in joins if j["kind"] == "seam" and "shoulder" in j["name"].lower()), None)
    for j in joins:
        if j["kind"] in ("armhole", "collar", "underarm", "forearm", "hind"):   # the sleeve and collar steps sew these
            continue
        if any(p not in pieces for side in ("a", "b") for p, _, _ in j[side]):
            notes.append(f"code {j['code']} ({j['name']}): a piece is left out, not sewn"); continue
        if j["kind"] == "cross":
            n, ops, _ = j["a"][0]
            seams.append({"a": [[f"{n}-a", group_of[n][tuple(ops)]]], "b": [[f"{n}-b", group_of[n][tuple(ops)]]], "role": j["name"]})
            continue
        if j["kind"] in ("armhole", "collar", "underarm", "forearm", "hind"):   # the sleeve and collar steps sew these
            continue
        for side in ("L", "R"):
            a = [ref_(p, ops, side) for p, ops, _ in j["a"]]; b = [ref_(p, ops, side) for p, ops, _ in j["b"]]
            if a == b:
                continue
            item = {"a": a, "b": b, "role": j["name"]}
            if item not in seams:
                seams.append(item)

    # sleeves: cap halves at the top, underarm by side
    arm = [j for j in joins if j["kind"] == "armhole"]
    under = {j["a"][0][0]: j for j in joins if j["kind"] == "underarm"}
    shoulder_groups = {}
    for j in joins:
        if "shoulder" in j["name"].lower() and j["kind"] == "seam":
            for side in ("a", "b"):
                for p, ops, _ in j[side]:
                    shoulder_groups[p] = group_of[p][tuple(ops)]
    for j in arm:
        if "topsleeve" in pieces and pieces["topsleeve"].get("two_piece") and any(p in ("topsleeve", "undersleeve") for p, _, _ in j["b"]):
            if any(p not in pieces for p, _, _ in j["a"]):
                notes.append(f"armhole: {[p for p, _, _ in j['a'] if p not in pieces]} left out; sleeves not set"); continue
            lp = armhole_loop(j["a"], joins, group_of, ol)
            if lp is None:
                notes.append(f"armhole: could not chain its {len(j['a'])} pieces round the arm; sleeves not set"); continue
            elems, k_sh = lp
            for side in ("L", "R"):
                loop = [[ref_(p, ops, side)[0], ref_(p, ops, side)[1], nb + copy(p, side)[1], "end"] for p, ops, nb in elems]
                sc = copy("topsleeve", side)[0]
                sleeves.append({"sleeve": sc, "side": "left" if side == "L" else "right", "method": "auto",
                                "arm": loop, "shoulder_after": k_sh, "top_after": 1, "armhole": [[c, g] for c, g, _, _ in loop],
                                "cap": [[sc, "cap-b", "underarm-b", "start"], [sc, "cap-f", "cap-b", "start"], [sc, "cap-u", "cap-f", "start"]]})
            continue
        sl, cap_ops, _ = j["b"][0]
        if any(p not in pieces for p, _, _ in j["a"]):
            notes.append(f"armhole: {[p for p, _, _ in j['a'] if p not in pieces]} left out; sleeves not set"); continue
        if sl not in pieces or sl not in under:
            notes.append(f"{sl}: no underarm seam found; sleeves not set"); continue
        u = under[sl]
        ua, ub = u["a"][0][1], u["b"][0][1]
        # cap halves: split the cap group at its highest point (smallest y)
        o = ol[sl]; pts = [(i, o.samples[i]) for i in cap_ops]
        allp = np.vstack([s for _, s in pts]); top = allp[np.argmin(allp[:, 1])]
        k_top = o.vertex(top, tol=4.0)
        if k_top is None:
            notes.append(f"{sl}: the cap's top is inside a curve; split needed, sleeves not set"); continue
        top_op = o.order[k_top]
        first = cap_ops[:cap_ops.index(top_op)] if top_op in cap_ops else None
        if not first or len(first) == len(cap_ops):
            notes.append(f"{sl}: the cap's top is at its end; sleeves not set"); continue
        second = cap_ops[len(first):]
        fx = [v["x"] for k, v in P[sl]["namedPoints"].items() if "front" in k.lower() and "cp" not in k.lower()]
        front_neg = bool(fx) and np.mean(fx) < 0
        half_f, half_b = (first, second) if (xs(sl, first) < xs(sl, second)) == front_neg else (second, first)
        uf, ubk = (ua, ub) if (xs(sl, ua) < xs(sl, ub)) == front_neg else (ub, ua)
        # rename the sleeve's groups
        gl = pieces[sl]["edges"]; cap_g = group_of[sl][tuple(cap_ops)]
        new = []
        for g in gl:
            if g[0] == cap_g:
                parts = [("cap-f", half_f), ("cap-b", half_b)]
                parts.sort(key=lambda t: g[1].index(t[1][0]))
                new += [[nm, ops, "merge"] for nm, ops in parts]
            elif tuple(g[1]) == tuple(uf):
                new.append(["underarm-f", g[1], "merge"])
            elif tuple(g[1]) == tuple(ubk):
                new.append(["underarm-b", g[1], "merge"])
            else:
                new.append(g)
        pieces[sl]["edges"] = new
        pieces[sl]["plane"] = "parked"
        # the body's armhole loop, by how its pieces join: from the back, over the shoulder, to the front
        loop_by_side = armhole_loop(j["a"], joins, group_of, ol)
        if loop_by_side is None:
            notes.append(f"armhole: could not chain its {len(j['a'])} pieces round the arm; sleeves not set"); continue
        elems, k_sh = loop_by_side
        for side in ("L", "R"):
            loop = [[ref_(p, ops, side)[0], ref_(p, ops, side)[1], nb + copy(p, side)[1], "end"] for p, ops, nb in elems]
            sc = copy(sl, side)[0]
            sleeves.append({"sleeve": sc, "side": "left" if side == "L" else "right", "method": "auto",
                            "arm": loop, "shoulder_after": k_sh,
                            "cap": [[sc, "cap-b", "underarm-b", "start"], [sc, "cap-f", "cap-b", "start"]], "top_after": 1,
                            "armhole": [[c, g] for c, g, _, _ in loop]})
    # collar or band
    cj = next((j for j in joins if j["kind"] == "collar"), None)
    if cj and not all(p in pieces for p, _, _ in cj["a"] + cj["b"]):
        notes.append("collar: a piece it joins is left out; collar left off")
    if cj and all(p in pieces for p, _, _ in cj["a"] + cj["b"]):
        cp, cops, _ = cj["b"][0]
        if pieces[cp]["make"] != "unfold":
            notes.append(f"{cp}: a collar not cut on the fold; collar left off"); not_modelled.append(cp)
            pieces.pop(cp)
        else:
            gname = group_of[cp][tuple(cops)]
            el = [g[0] for g in pieces[cp]["edges"]]
            k = el.index(gname)
            # the collar edge next to its neck edge at the front end (the outline runs away from the fold)
            end_g = el[k - 1] if k > 0 else el[k + 1]
            def nl(side):
                fr = [s for s in cj["a"] if re.search(r"front", s[0], re.I)]
                bk = [s for s in cj["a"] if not re.search(r"front", s[0], re.I)]
                f = [ref_(p, ops, side) + [shoulder_groups.get(p, "") + copy(p, side)[1]] for p, ops, _ in fr]
                b = [ref_(p, ops, side) + [shoulder_groups.get(p, "") + copy(p, side)[1]] for p, ops, _ in bk]
                return f, b
            fR, bR = nl("R"); fL, bL = nl("L")
            neck = [[c, g, nb, "end"] for c, g, nb in fR] + [[c, g, nb, "start"] for c, g, nb in bR] + \
                   [[c, g, nb, "end"] for c, g, nb in bL] + [[c, g, nb, "start"] for c, g, nb in fL]
            if any(not x[2] or x[2] in ("-r", "-l") for x in neck):
                notes.append("neckline: a neck span has no shoulder beside it; collar left off"); not_modelled.append(cp); pieces.pop(cp)
            else:
                nfr, nb_ = len(fR), len(bR) + len(bL)
                is_band = not re.search(r"collar", cp, re.I) or (bool(re.search(r"band", cj["name"], re.I)) and not TURNED_BY_SPEC[0]) \
                    or standing_collar(design) or STAND_ONLY
                collar = {"piece": cp, "neckline": neck,
                          "collar_neck": [[cp, gname + "-l", end_g + "-l", "start"], [cp, gname + "-r", end_g + "-r", "end"]],
                          "stages": {"fb": [0, nfr], "back": [nfr, nfr + nb_], "fa": [nfr + nb_, len(neck)]},
                          "ring": not is_band, "ring_lift_cm": 4, "clearance_cm": 2.5, "stand_cm": 3.0,
                          "fold": None if is_band else {"angle": 330, "strength": 16}}
                # (tried 2026-12-17 as the default: "map": "from_cb", the collar sewn length for length
                # from the centre back; over 17 designs no better than the spread, see the doc)
                pieces[cp]["plane"] = "collar"
    # buttons: buttonhole points on the fronts; holes on the left front for men, the right for women
    buttons = None
    fronts = [n for n in pieces if re.search(r"front", n, re.I) and pieces[n]["make"] == "pair"]
    if fronts:
        fn = fronts[0]
        pts = sorted([k for k in P[fn]["namedPoints"] if re.match(r"buttonhole", k)], key=lambda k: P[fn]["namedPoints"][k]["y"])
        if pts:
            hl, bt = copy(fn, "L" if sex == "male" else "R")[0], copy(fn, "R" if sex == "male" else "L")[0]
            # fastened as FashionCraft's coats are (tacks across each button); the top one left open
            # under a collar (tacked shut at the neckline, the chore coat's collar stood 8 cm up)
            # (a lapelled front, with a roll line, rolls above its top button, which stays fastened)
            buttons = {"holes_on": hl, "buttons_on": bt, "points": pts, "size_cm": 1.8, "fasten": "tacks",
                       "undone": pts[:1] if collar and "roll" not in (P[fn].get("paths") or {}) else []}
    # placement
    for n, pc in pieces.items():
        if pc.get("plane"):
            continue
        pc["plane"] = "front" if re.search(r"front", n, re.I) else "back" if re.search(r"back", n, re.I) else \
            "side" if re.search(r"side", n, re.I) else "front"
        if pc["make"] == "pair" and pc["plane"] == "front":
            outer = ("a" if buttons["holes_on"].endswith("-a") else "b") if buttons else "a"
            pc["outer"] = outer
            # buttoned fronts overlap: on layers. Unbuttoned, nothing holds an overlap, and the outer
            # front on layer 2 strained at its side seam (smoking jacket, ulster, box overcoat:
            # 4,000-5,800 kPa membrane; 1-6 kPa with no layers, 2026-12-16)
            # (tried: layering fronts held closed only by a band, the nightgown's yokes: 4,338 kPa
            # against 50 without; not kept)
            if buttons:
                pc["layers"] = {outer: 2, "b" if outer == "a" else "a": 1}
        if pc["plane"] == "back":
            pc["flip_normals"] = True
    # heights: shift so the high shoulder point is at y 0 on pieces with a shoulder; others hang from
    # the piece they join at their top
    shift = {}
    for n in pieces:
        if n in shoulder_groups:
            ops = next(o for o, g in group_of[n].items() if g == shoulder_groups[n])
            shift[n] = float(np.vstack([ol[n].samples[i] for i in ops])[:, 1].min())
    depth = {n: 0 for n in shift}
    for _ in range(4):
        for j in joins:
            if j["kind"] != "seam":
                continue
            for p, ops, _ in j["a"]:
                for q, ops2, _ in j["b"]:
                    for x, xo, y, yo in ((p, ops, q, ops2), (q, ops2, p, ops)):
                        if x in shift and y not in shift and y in pieces:
                            tx = np.vstack([ol[x].samples[i] for i in xo])[:, 1].min() - shift[x]
                            shift[y] = float(np.vstack([ol[y].samples[i] for i in yo])[:, 1].min() - tx)
                            depth[y] = depth[x] + 1
    for n, pc in pieces.items():
        if shift.get(n):
            pc["shift_mm"] = [0.0, round(shift[n], 2)]
        if n in shift and n not in shoulder_groups:
            # hung from the piece it joins at its top: 15 mm lower and 1.5 cm further out, so the two
            # seam edges do not start touching in one plane; 1.5 cm more for each piece further down
            # (the norfolk jacket's lower pieces, hung from its middles, started coplanar with them)
            pc["shift_mm"] = [0.0, round(shift[n] - 15.0 * depth.get(n, 1), 2)]
            pc["offset_out_m"] = round(0.015 * depth.get(n, 1), 3)
    # pieces in one plane whose drafts overlap (the princess dress's side panels are drafted over its
    # centre panels): the one further from the centre line 1.5 cm further out, so they do not start
    # touching
    for plane in ("front", "back"):
        ns = [n for n, pc in pieces.items() if pc.get("plane") == plane and not COLLAR.search(n) and not SLEEVE.search(n)
              and not re.search("fall", n, re.I)]
        box = {}
        for n in ns:
            al = np.vstack([ol[n].samples[i] for i in ol[n].order])
            box[n] = (al[:, 0].min(), al[:, 0].max(), al[:, 1].min() - shift.get(n, 0.0), al[:, 1].max() - shift.get(n, 0.0))
        for a_ in ns:
            for b_ in ns:
                A, B = box[a_], box[b_]
                if a_ < b_ and min(A[1], B[1]) - max(A[0], B[0]) > 10 and min(A[3], B[3]) - max(A[2], B[2]) > 10:
                    outer_ = a_ if (A[0] + A[1]) > (B[0] + B[1]) else b_
                    other_ = b_ if outer_ == a_ else a_
                    pieces[outer_]["offset_out_m"] = round(max(pieces[outer_].get("offset_out_m", 0.0),
                                                               pieces[other_].get("offset_out_m", 0.0) + 0.015), 3)
                    notes.append(f"{outer_} drafted over {other_}: placed 1.5 cm further out")
    # what the sleeves' caps start level with: the back's shoulder point below its hps
    drop = None
    if shoulder_code:
        p, ops, _ = next(((p, ops, l) for p, ops, l in shoulder_code["a"] + shoulder_code["b"] if re.search("back", p, re.I)), (None, None, None))
        if p:
            yy = np.vstack([ol[p].samples[i] for i in ops])[:, 1]
            drop = float(yy.max() - shift.get(p, 0.0))
    # a cape: no sleeves, its shoulder seam running on down the side (the dolman cape). Draped with
    # the arms down from the start (arms out, the seam closed round the forearms and snagged, 9 cm
    # open, as FashionCraft's own capes did) and clasped at the throat (open, it slid off)
    cape = None
    if not sleeves and shoulder_code:
        yy = np.concatenate([np.vstack([ol[p].samples[i] for i in ops])[:, 1] for p, ops, _ in shoulder_code["a"] + shoulder_code["b"]])
        if yy.max() - yy.min() > 300:
            cape = {"start_pose": "Arms down", "clasp_mm": 30}
            notes.append(f"a cape (its shoulder seam drops {yy.max() - yy.min():.0f} mm): draped with the arms down from the start, clasped at the throat")
            # clasped fronts overlap like buttoned ones: on layers (without, the cape's front slid 38 cm)
            for pc in pieces.values():
                if pc.get("outer") and not pc.get("layers"):
                    pc["layers"] = {pc["outer"]: 2, "b" if pc["outer"] == "a" else "a": 1}
    stages = ([{"name": "B1-body-collar-back", "gravity": 4.9, "collar_on": ["back"]}, {"name": "B2-collar-to-fronts", "collar_on": ["fb", "fa"]}]
              if collar else [{"name": "B1-body", "gravity": 4.9}]) + \
             [{"name": "B3-full-gravity", "gravity": 9.81}, {"name": "4-arms-down", "pose": "Arms down", "arm_spread": 8}]
    # a piece nothing is sewn to falls for ever: leave it out
    def base(cid):
        return re.sub(r"-[ab]$", "", cid)
    sewn = {base(c) for sm in seams for side in ("a", "b") for c, _ in sm[side]}
    sewn |= {base(sv["sleeve"]) for sv in sleeves} | {base(c) for sv in sleeves for c, _, _, _ in sv["arm"]}
    if collar:
        sewn |= {collar["piece"]} | {base(e[0]) for e in collar["neckline"]}
    for n in list(pieces):
        if n not in sewn:
            notes.append(f"{n}: nothing is sewn to it; left out"); not_modelled.append(n); pieces.pop(n)
    # patch pockets: the draft places a pocket on a piece at a drawn mark (construction.placement);
    # cut from the mark (the finished pocket) and sewn to it round all but its top
    for pl in ((d.get("construction") or {}).get("placement") or []):
        pk, onto, mark, side = pl.get("piece"), pl.get("onto"), pl.get("markPath"), pl.get("side")
        if not (pk and onto in pieces and mark in (P[onto].get("paths") or {})):
            continue
        path = P[onto]["paths"][mark]
        pts = [np.array([op["to"]["x"], op["to"]["y"]]) for op in path if op["type"] in ("move", "line", "curve")]
        ops = [i for i, op in enumerate(path) if op["type"] in ("line", "curve")]
        if path[-1]["type"] == "close" and np.linalg.norm(pts[-1] - pts[0]) > 1e-6:
            ops.append(len(path) - 1)
            pts.append(pts[0])
        mids = [(pts[k] + pts[k + 1]) / 2 for k in range(len(pts) - 1)]
        dx, dy = abs(pts[1] - pts[0])
        if len(ops) < 3 or dy > 0.2 * dx or mids[0][1] > min(m[1] for m in mids[1:]) + 1.0:
            notes.append(f"{pk}: its mark's first edge is not its top; pocket left off"); continue
        spec = {"source": onto, "path": mark, "edges": [["top", ops[:1]], ["stitch", ops[1:]]], "plane": "parked"}
        if side == "both" and pieces[onto]["make"] == "pair":
            pieces[pk] = dict(spec, make="pair", on=onto)
        elif side == "left" and pieces[onto]["make"] == "pair" and copy(onto, "L")[0].endswith("-a"):
            pieces[pk] = dict(spec, make="single", on=copy(onto, "L")[0])
        else:
            notes.append(f"{pk}: on the {side} of {onto} ({pieces[onto]['make']}), not handled; pocket left off"); continue
        not_modelled = [x for x in not_modelled if x != pk]
    # welt pockets: a level line on a front named ...Welt is the pocket's mouth; the welt is a band
    # standing above it (half the height of the draft's welt piece, folded), sewn round its ends and
    # bottom like a patch pocket
    for host in [n for n in pieces if re.search(r"front", n, re.I) and pieces[n]["make"] == "pair"]:
        for pn, path in (P[host].get("paths") or {}).items():
            if not re.search(r"welt$", pn, re.I) or pn.startswith("__"):
                continue
            tos = [op["to"] for op in path if "to" in op]
            if len(tos) != 2 or abs(tos[0]["y"] - tos[1]["y"]) > 0.15 * abs(tos[0]["x"] - tos[1]["x"]):
                notes.append(f"{pn}: not a level line; welt left off"); continue
            h = 25.0
            if pn in P:
                ys = [op["to"]["y"] for op in P[pn]["sewingPath"] if "to" in op]
                h = round((max(ys) - min(ys)) / 2, 1)
            pieces[pn] = {"source": host, "welt": pn, "welt_height_mm": h, "make": "pair", "on": host,
                          "edges": [["top", [1]], ["stitch", [2, 3, 4]]], "plane": "parked"}
            not_modelled = [x for x in not_modelled if x != pn]
    # facings: a piece the draft says faces another's edge (otherCorrespondences "facing-to-..."),
    # drafted in its frame; started inside it and sewn where their edges coincide. Layers nest at
    # the overlap: outer front, its facing, inner front, its facing
    # opt-in (FACINGS=1): the chore coat with facings failed from its first stage (2026-12-13)
    for oc in ((d.get("construction") or {}).get("otherCorrespondences") or []) if os.environ.get("FACINGS") else []:
        if not re.search(r"facing", oc.get("id", ""), re.I):
            continue
        fs = [p for p in oc.get("pieces", []) if re.search(r"facing", p, re.I) and p in P]
        hs = [p for p in oc.get("pieces", []) if p in pieces and not re.search(r"facing", p, re.I)]
        if not fs or not hs:
            continue
        f, h = fs[0], hs[0]
        if pieces[h]["make"] != "pair" or "outer" not in pieces[h]:
            notes.append(f"{f}: faces {h} ({pieces[h]['make']}), not handled; facing left off"); continue
        ops = [i for i, op in enumerate(P[f]["sewingPath"]) if op["type"] in ("line", "curve")]
        outer = pieces[h]["outer"]; inner = "b" if outer == "a" else "a"
        pieces[f] = {"source": f, "make": "pair", "on": h, "inside": True, "edges": [["f", ops]], "plane": "parked",
                     "layers": {outer: 2, inner: 0}}
        pieces[h]["layers"] = {outer: 3, inner: 1}
        if collar:
            collar["layer"] = 4
        not_modelled = [x for x in not_modelled if x != f]
    used = {n for n in pieces}
    # a first run drapes only whole upper-body garments: sleeves set where the design has them, and
    # a shoulder seam (lower-body garments need the waist held up, not yet done)
    if not shoulder_code:
        return {"design": design, "skip": "no shoulder seam: a lower-body or wrapped garment, not yet handled", "notes": notes}
    has_sleeves = any(SLEEVE.search(n) and not SKIP_PIECE.search(n) for n in P)
    if has_sleeves and not sleeves:
        why = next((x for x in notes if "sleeve" in x or "armhole" in x), "no armhole seam found")
        return {"design": design, "skip": f"sleeves not set: {why}", "notes": notes}
    # lapels: a front with a roll line folds along it (the pantry jacket's notched lapels)
    lapels = None
    rollers = [f"{n}-{c}" for n in pieces if pieces[n]["make"] == "pair" and re.search(r"front", n, re.I)
               and "roll" in (P[n].get("paths") or {}) for c in ("a", "b")]
    if rollers:
        lapels = {"pieces": rollers, "path": "roll", "fold": {"angle": 330, "strength": 16}}
    # the design's illustration spec (PublicSewing's site/illustrations/PROMPTS.md): stripes when it
    # says striped (a navy and cream work stripe, 2 and 3 mm)
    spec_txt = spec_text(design)
    rgb = spec_colour(spec_txt) or [70, 72, 88]
    stripes = {"widths_mm": [2.0, 3.0], "rgb": [[52, 60, 92], [232, 226, 210]]} if re.search(r"\bstriped\b", spec_txt, re.I) else None
    # the cloth the spec names: its preset and weave (drill, denim and wool twills, cotton and linen
    # plain, silk satin); otherwise by the body, as before
    preset, weave = ("denim", "twill") if sex == "male" else ("cotton", "plain")
    # jersey first: the t-shirt's "cotton jersey" is drafted for stretch (its band and short sleeves
    # close round the neck and arm with negative ease); as woven cotton its underarms stayed 43-61 mm open
    for pat, pr, wv in ((r"jersey|knit|knitted|interlock|rib-knit", "jersey", "plain"), (r"denim|drill|canvas|duck", "denim", "twill"), (r"wool|tweed|flannel|serge|melton|gabardine", "wool", "twill"),
                        (r"linen", "linen", "plain"), (r"silk|satin", "silk", "satin"), (r"cotton|poplin|muslin|calico", "cotton", "plain")):
        if re.search(r"\b(" + pat + r")\b", spec_txt, re.I):
            preset, weave = pr, wv
            break
    # a wool coat or jacket is a coating (melton, broadcloth), heavy and firm: FashionCraft's wool
    # preset is a light suiting that bends half as stiffly as its denim, and the frock coat's open
    # fronts slid back off the body in it. About three times the preset's bending
    parameters = None
    if preset == "wool" and re.search(r"\b(jacket|coat|blazer|overcoat|frock|tailcoat|surtout)\b", spec_txt, re.I):
        parameters = {"bending_warp_n_m": 0.0006, "bending_weft_n_m": 0.0004}
    if preset == "cotton" and re.search(r"\b(jacket|coat|blazer|overcoat)\b", spec_txt, re.I):
        # a cotton jacket or coat is cut from a heavier cotton (drill, ticking) than shirting: the
        # cotton preset left the pantry jacket's collar too limp to turn down; denim's weight did,
        # keeping the spec's weave and stripes
        preset = "denim"
    if parameters and collar and collar.get("fold"):
        # a coating's turned collar needs a firmer fold: at strength 16 the overcoat's points stood
        # 1-2.6 cm up; at 32 they lay down (0.3-0.5 cm), 2026-12-17
        collar["fold"] = dict(collar["fold"], strength=32)
    return {"design": design, "generated": "make_recipe.py", "set": set_, "measure": measure, "options": {}, "lapels": lapels,
            "body": f"body-{set_}.json", "fabric": {"preset": preset, "rgb": rgb, **({"parameters": parameters} if parameters else {}),
                       # matte, drawn 2 mm thick
                       "appearance": {"weave": weave, "spacing_mm": 1.0, "contrast": 0.35,
                                      "roughness": 0.9, "render_thickness_mm": 2.0, **({"stripes": stripes} if stripes else {})}},
            "pieces": pieces, "seams": seams, "sleeves": sleeves, "sleeve_taper": 0.55 if sleeves else 0,
            "shoulder_drop_mm": drop, "collar": collar, "buttons": buttons, "stages": stages,
            **({"cape": cape} if cape else {}),
            "checks": {"collar": bool(collar and collar.get("fold")), "max_seam_mm": 6, "max_p95_kpa": 50},
            "not_modelled": sorted(set(not_modelled) | (set(P) - used)), "notes": notes}


if __name__ == "__main__":
    args = sys.argv[1:]
    design = args[0]
    set_ = args[args.index("--set") + 1] if "--set" in args else None
    r = generate(design, set_)
    out = Path(args[args.index("--out") + 1]) if "--out" in args else HERE / "recipes" / "generated" / f"{design}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(out, "w", encoding="utf-8"), indent=1)
    print(out, "SKIP: " + r["skip"] if "skip" in r else f"{len(r['pieces'])} pieces, {len(r['seams'])} seams, "
          f"{len(r['sleeves'])} sleeves, collar {'yes' if r['collar'] else 'no'}, notes {r['notes']}")
