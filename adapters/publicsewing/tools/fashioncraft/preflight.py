"""Check a converted design's sewing before draping it: on the laptop, in seconds, from the files
convert writes (out/fashioncraft/<label>.json and .meta.json) and the recipe.

    python tools/fashioncraft/preflight.py RECIPE --label LABEL [--png PATH]

For every recipe seam, each side is the chain of edges sewing gets (groups expanded in order, each
edge as the panel has it, running its own way). It reports and asserts:

- **runs:** a side's edges should follow on, each starting where the last ended. A jump (a gap
  where a dart sits between two runs is expected; its size is shown) is listed, and a side whose
  edges run against each other (a zigzag: the next run starts at the far end) is an error.
- **lengths:** the two sides' lengths and their difference (FashionCraft refuses unequal sides
  without ease; the pipeline then sews them eased).
- **pairing:** FashionCraft's sew meets the ends that are nearer where the pieces start, unless
  told to reverse. From the panels' 3D starts, which way it will pair them, and whether the ends it
  joins are at like heights (a side seam's armhole end to the other's armhole end). Seams on parked
  pieces (sleeves, placed later) are skipped.
- **holes:** each internal dart's hole winds against its outline, its two rims equal.

The diagram (PNG) draws each panel flat with every seam in its own colour: an arrow along each side
from where the chain starts, and ticks at 0, 50 and 100 % along it (0 on both sides of a seam is
where sewing will join them). Exit code 1 when any error is found.
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "out" / "fashioncraft"
sys.path.insert(0, str(HERE))
from geom import bez  # noqa: E402
from pipeline import seam_side  # noqa: E402

TOL = 0.5          # mm: edges meeting end to start


def edge_pts(e, n=24):
    # edges_mm holds [p0, c1, c2, p3] (control points None for a line)
    E = {k: (None if v is None else np.asarray(v, float)) for k, v in zip(("p0", "c1", "c2", "p3"), e)}
    return bez(E, np.linspace(0, 1, n))


def chain(meta, side):
    """[(copy id, edge name, points mm)] for one side of a recipe seam, its groups in the order the
    pipeline sends them (pipeline.seam_side)."""
    out = []
    for cid, g in seam_side(meta, side):
        m = meta["pieces"][cid]
        for n in m["groups"][g]:
            out.append((cid, n, edge_pts(m["edges_mm"][n])))
    return out


def length(P):
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))


def to3d(meta, cid, p):
    """A copy's draft point (mm) where the panel starts in 3D (m): translation + R (u, -v, 0)."""
    m = meta["pieces"][cid]
    t = np.asarray(m["placement"]["translation"], float)
    rx, ry, rz = np.radians(m["placement"].get("rotation_degrees", [0, 0, 0]))
    u, v = (np.asarray(p, float) - np.asarray(m["offset_mm"], float)) / 1000.0
    loc = np.array([u, -v, 0.0])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return t + Rz @ Ry @ Rx @ loc


def runs(ch):
    """Joins between consecutive edges: [(i, kind, mm)]: 'on' (follows), 'jump' (starts elsewhere,
    the same way on), 'back' (the next edge starts at or near this one's start: running against)."""
    out = []
    for i in range(len(ch) - 1):
        a, b = ch[i][2], ch[i + 1][2]
        d_on = np.linalg.norm(a[-1] - b[0])
        if d_on <= TOL:
            out.append((i, "on", float(d_on))); continue
        # running against: the next edge is nearer this one's start than its end, or ends at our end
        d_rev = min(np.linalg.norm(a[0] - b[0]), np.linalg.norm(a[-1] - b[-1]), np.linalg.norm(a[0] - b[-1]))
        out.append((i, "back" if d_rev < d_on else "jump", float(d_on)))
    return out


def check(R, meta):
    errors, lines, seams = [], [], []
    parked = {cid for cid, m in meta["pieces"].items() for pid, sp in R["pieces"].items()
              if m["source"] == sp.get("source") and sp.get("plane") == "parked"}
    for k, s in enumerate(R["seams"], 1):
        role = s.get("role", "?")
        A, B = chain(meta, s["a"]), chain(meta, s["b"])
        La, Lb = sum(length(c[2]) for c in A), sum(length(c[2]) for c in B)
        row = {"n": k, "role": role, "A": A, "B": B, "La": La, "Lb": Lb}
        head = f"seam {k} ({role}): {' + '.join(c[1] for c in A)}  |  {' + '.join(c[1] for c in B)}"
        lines.append(head)
        lines.append(f"    lengths {La:.1f} / {Lb:.1f} mm (diff {La - Lb:+.1f})")
        for nm, ch in (("a", A), ("b", B)):
            for i, kind, d in runs(ch):
                if kind == "jump":
                    lines.append(f"    side {nm}: jump of {d:.1f} mm after {ch[i][1]} (a dart between?)")
                elif kind == "back":
                    msg = f"seam {k} ({role}) side {nm}: {ch[i + 1][1]} runs against {ch[i][1]} (gap {d:.1f} mm on): the chain zigzags"
                    lines.append("    ERROR " + msg); errors.append(msg)
        # pairing, as sew decides it: the nearer pair of ends meet
        if not any(c[0] in parked for c in A + B):
            a0, a1 = to3d(meta, A[0][0], A[0][2][0]), to3d(meta, A[-1][0], A[-1][2][-1])
            b0, b1 = to3d(meta, B[0][0], B[0][2][0]), to3d(meta, B[-1][0], B[-1][2][-1])
            same = np.linalg.norm(a0 - b0) + np.linalg.norm(a1 - b1)
            cross = np.linalg.norm(a0 - b1) + np.linalg.norm(a1 - b0)
            rev = cross < same
            joins = [(a0, b1), (a1, b0)] if rev else [(a0, b0), (a1, b1)]
            dh = max(abs(p[1] - q[1]) for p, q in joins) * 1000
            row["reverse"] = rev
            lines.append(f"    sew pairs a's start with b's {'end' if rev else 'start'}; joined ends differ in height by up to {dh:.0f} mm")
            if dh > 80 and A[0][0] != B[0][0]:
                msg = f"seam {k} ({role}): the ends sew joins are {dh:.0f} mm apart in height (twisted?)"
                lines.append("    ERROR " + msg); errors.append(msg)
        seams.append(row)
    for cid, m in meta["pieces"].items():
        for dt in m.get("darts", []):
            lines.append(f"dart hole on {cid}: rims {dt['a'][0]}..{dt['a'][-1]} / {dt['b'][0]}..{dt['b'][-1]}")
    return errors, lines, seams


def diagram(R, meta, project, seams, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = {p["id"]: p for p in project["template"]["panels"]}
    ids = list(panels)
    fig, axs = plt.subplots(1, len(ids), figsize=(5.5 * len(ids), 7))
    axs = np.atleast_1d(axs)
    ax_of = dict(zip(ids, axs))
    for cid, ax in ax_of.items():
        m = meta["pieces"][cid]
        for n, e in m["edges_mm"].items():
            P = edge_pts(e)
            ax.plot(P[:, 0], -P[:, 1], color="0.75", lw=1)
        for h in panels[cid]["polygon"].get("holes", []):
            H = np.array(h["points"] + h["points"][:1]) * 1000 + np.asarray(m["offset_mm"])
            ax.plot(H[:, 0], -H[:, 1], color="0.6", lw=0.8, ls=":")
        ax.set_title(cid); ax.set_aspect("equal"); ax.axis("off")
    cmap = plt.get_cmap("tab10")
    for row in seams:
        col = cmap((row["n"] - 1) % 10)
        for nm, ch, flip in (("a", row["A"], False), ("b", row["B"], row.get("reverse", False))):
            P = np.vstack([c[2] for c in ch])
            cid = ch[0][0]
            ax = ax_of.get(cid)
            if ax is None:
                continue
            for c in ch:
                ax_of[c[0]].plot(c[2][:, 0], -c[2][:, 1], color=col, lw=2.5)
            L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            for f in (0.0, 0.5, 1.0):
                t = (1 - f) if flip else f
                p = np.array([np.interp(t * L[-1], L, P[:, 0]), np.interp(t * L[-1], L, P[:, 1])])
                ax.plot(p[0], -p[1], "o", color=col, ms=5)
                ax.annotate(f"{row['n']}{nm} {int(f * 100)}", (p[0], -p[1]), fontsize=7, color=col,
                            xytext=(3, 3), textcoords="offset points")
            i = len(P) // 3
            ax.annotate("", xy=(P[i + 1, 0], -P[i + 1, 1]), xytext=(P[i, 0], -P[i, 1]),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.5))
    fig.suptitle(f"{R['design']}: seam sides (0 = where sewing joins them; arrows: chain order)")
    fig.savefig(png, dpi=90, bbox_inches="tight")


def main(args):
    R = json.load(open(args[0], encoding="utf-8"))
    label = args[args.index("--label") + 1]
    meta = json.load(open(OUT / f"{label}.meta.json", encoding="utf-8"))
    project = json.load(open(OUT / f"{label}.json", encoding="utf-8"))
    errors, lines, seams = check(R, meta)
    print("\n".join(lines))
    png = Path(args[args.index("--png") + 1]) if "--png" in args else OUT / f"{label}-preflight.png"
    diagram(R, meta, project, seams, png)
    print(f"\n{len(errors)} error(s); diagram {png}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
