"""Run the pipeline's assemble and drape steps on another machine, in drapeline's container
(docker/): FashionCraft's window on a virtual display with the GPU, and the pipeline beside it.
Set DRAPELINE_HOST (user@host for ssh), and DRAPELINE_BASE and DRAPELINE_CONTAINER if they
differ from the defaults: the folder mounted as /work, and the container's name.

    python tools/fashioncraft/remote.py RECIPE --label LABEL [assemble] [drape] [--fc 028] [--final | --final-if-pass]

Export and convert run here first (pipeline.py ... export convert); this sends the converted project,
its meta and source pattern, the recipe and the tools, runs the steps in the container, and copies the
run's files (logs, checks, summary, pictures, the bake) back to out/fashioncraft/. One window per
container: run designs one after another.
"""
import json, subprocess, sys
from pathlib import Path

import os

HOST = os.environ.get("DRAPELINE_HOST") or sys.exit("Set DRAPELINE_HOST=user@host: the machine running the container")
BASE = os.environ.get("DRAPELINE_BASE", "/opt/drapeline")      # its work/ is mounted as /work in the container
CONTAINER = os.environ.get("DRAPELINE_CONTAINER", "drapeline")


def use_version(tag):
    """--fc 028: the second container beside the default one (docker/compose.yaml), its own folder."""
    global BASE, CONTAINER
    BASE, CONTAINER = f"/opt/fashioncraft-{tag}", f"fashioncraft-{tag}"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "out" / "fashioncraft"


def sh(*cmd, **kw):
    print("+", " ".join(cmd)[:200], flush=True)
    return subprocess.run(cmd, check=True, **kw)


def ssh(cmd, **kw):
    return sh("ssh", HOST, cmd, **kw)


def main(args):
    if "--fc" in args:
        i = args.index("--fc")
        use_version(args[i + 1])
        del args[i:i + 2]
    final = "--final" in args
    if final:
        args.remove("--final")
    final_if_pass = "--final-if-pass" in args      # the presentation render only on a pass
    if final_if_pass:
        args.remove("--final-if-pass")
    recipe = Path(args[0])
    label = args[args.index("--label") + 1]
    steps = [s for s in ("assemble", "drape") if s in args] or ["assemble", "drape"]
    if json.load(open(recipe, encoding="utf-8")).get("reference"):
        return reference(recipe, label)
    meta = json.load(open(OUT / f"{label}.meta.json", encoding="utf-8"))
    src = Path(meta["source"])
    rel_src = src.relative_to(REPO).as_posix()
    # the container's paths: REPO is /work (HERE.parents[1] of /work/tools/fashioncraft), W is /work/out
    meta["source"] = f"/work/{rel_src}"
    tmp_meta = OUT / f"{label}.meta.remote.json"
    json.dump(meta, open(tmp_meta, "w", encoding="utf-8"), indent=1)
    ssh(f"mkdir -p {BASE}/work/out {BASE}/work/tools/fashioncraft {BASE}/work/{Path(rel_src).parent.as_posix()} {BASE}/work/recipes")
    files = [str(p) for p in HERE.glob("*.py")] + [str(p) for p in HERE.glob("*.json")]
    sh("scp", "-q", *files, f"{HOST}:{BASE}/work/tools/fashioncraft/")
    # render-only changes need the draft (node, PublicSewing): applied here, so the container's
    # pipeline finds shoulderToWrist already set and leaves it
    sys.path.insert(0, str(HERE))
    import pipeline
    R = pipeline.render_sleeves(pipeline.load_recipe(str(recipe)))
    if final:                       # a presentation render after the drape (pipeline.final_render)
        R.setdefault("render", {})["final"] = True
    if final_if_pass:
        R.setdefault("render", {})["final_if_pass"] = True
    tmp_recipe = OUT / f"{label}.recipe.remote.json"
    json.dump(R, open(tmp_recipe, "w", encoding="utf-8"), indent=1)
    sh("scp", "-q", str(tmp_recipe), f"{HOST}:{BASE}/work/recipes/{label}.recipe.json")
    tmp_recipe.unlink()
    sh("scp", "-q", str(src), f"{HOST}:{BASE}/work/{rel_src}")
    sh("scp", "-q", str(tmp_meta), f"{HOST}:{BASE}/work/out/{label}.meta.json")
    send = [OUT / f"{label}.json"]
    if "assemble" not in steps:
        send += [OUT / f"{label}-baked.json", OUT / f"{label}-baked.build.json"]
    sh("scp", "-q", *map(str, send), f"{HOST}:{BASE}/work/out/")
    for d in [OUT / f"{label}.json.assets"] + ([OUT / f"{label}-baked.json.assets"] if "assemble" not in steps else []):
        sh("scp", "-q", "-r", str(d), f"{HOST}:{BASE}/work/out/")
    run = (f"docker exec -e FC_WORK=/work/out {CONTAINER} python3 -u /work/tools/fashioncraft/pipeline.py "
           f"/work/recipes/{label}.recipe.json {' '.join(steps)} --label {label}")
    try:
        ssh(run)
    finally:
        # everything the run wrote under its label (not the inputs sent above)
        listing = subprocess.run(["ssh", HOST, f"cd {BASE}/work/out && ls -d {label}-* 2>/dev/null"],
                                 capture_output=True, text=True).stdout.split()
        back = [f"{HOST}:{BASE}/work/out/{n}" for n in listing if not n.endswith(".meta.json")]
        if back:
            sh("scp", "-q", "-r", *back, str(OUT))
        # the path-traced render, which FashionCraft saves among its own documents
        renders = subprocess.run(["ssh", HOST, f"cd {BASE}/exports && ls {label}-render*.png 2>/dev/null"],
                                 capture_output=True, text=True).stdout.split()
        if renders:
            sh("scp", "-q", *[f"{HOST}:{BASE}/exports/{n}" for n in renders], str(OUT))
        tmp_meta.unlink(missing_ok=True)


def fetch(label):
    """Everything the run wrote under its label, and its path-traced render."""
    listing = subprocess.run(["ssh", HOST, f"cd {BASE}/work/out && ls -d {label}-* 2>/dev/null"],
                             capture_output=True, text=True).stdout.split()
    back = [f"{HOST}:{BASE}/work/out/{n}" for n in listing if not n.endswith(".meta.json")]
    if back:
        sh("scp", "-q", "-r", *back, str(OUT))
    renders = subprocess.run(["ssh", HOST, f"cd {BASE}/exports && ls {label}-render*.png 2>/dev/null"],
                             capture_output=True, text=True).stdout.split()
    if renders:
        sh("scp", "-q", *[f"{HOST}:{BASE}/exports/{n}" for n in renders], str(OUT))


def reference(recipe, label):
    """A reference garment (FashionCraft's own, from the recipe's garment_spec fields): only the tools
    and the recipe go over; the pipeline builds it in the container's window."""
    ssh(f"mkdir -p {BASE}/work/out {BASE}/work/tools/fashioncraft {BASE}/work/recipes")
    files = [str(p) for p in HERE.glob("*.py")] + [str(p) for p in HERE.glob("*.json")]
    sh("scp", "-q", *files, f"{HOST}:{BASE}/work/tools/fashioncraft/")
    sh("scp", "-q", str(recipe), f"{HOST}:{BASE}/work/recipes/{label}.recipe.json")
    try:
        ssh(f"docker exec -e FC_WORK=/work/out {CONTAINER} python3 -u /work/tools/fashioncraft/pipeline.py /work/recipes/{label}.recipe.json drape --label {label}")
    finally:
        fetch(label)


if __name__ == "__main__":
    main(sys.argv[1:])
