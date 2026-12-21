# PublicSewing to FashionCraft

Drapes [PublicSewing](https://github.com/dissentingd/publicsewing)'s made-to-measure patterns in
[FashionCraft](https://github.com/opopina/fashioncraft): it drafts a design with PublicSewing's
own code, converts the pieces to a FashionCraft project, sews them from a construction recipe,
drapes them in stages and judges the result. This folder is exported from a working copy that
isn't public, so it is updated in whole releases.

Needs: a PublicSewing checkout beside the drapeline repository (or set `PUBLICSEWING_DIR`), with
its `designs/` dependencies installed (Node 22), Python 3.10+ with numpy, and FashionCraft 0.2.8 or newer with
"Let AI agents use FashionCraft" on (set `FASHIONCRAFT_DIR` to its folder). Run from this folder.

## Steps

1. **Recipes:** `python tools/fashioncraft/make_recipe.py DESIGN --out
   tools/fashioncraft/recipes/generated/DESIGN.json` writes one design's construction recipe;
   `python tools/fashioncraft/batch.py --generate` writes them all to `recipes/generated/`
   (generated, not shipped: they follow the PublicSewing checkout). `recipes/reference/` holds FashionCraft's own garments, run through the
   same stages as controls.
2. **Check before draping:** `python tools/fashioncraft/preflight.py RECIPE --label LABEL`, after
   `pipeline.py RECIPE export convert --label LABEL`: every seam's sides, lengths and joining ends,
   with a picture; exit code 1 on an error. No FashionCraft window needed.
3. **Drape:** `python tools/fashioncraft/pipeline.py RECIPE export convert assemble drape --label LABEL`
   in FashionCraft's window on this machine, or `remote.py` (same steps, in drapeline's container on
   another machine: set `DRAPELINE_HOST`). `batch.py` runs many recipes; `sample.py` runs a set
   remotely and writes a report.

On Windows in Git Bash, a setting that looks like a Unix path (`DRAPELINE_BASE=/opt/...`) reaches
Python rewritten as a Windows path. Set it in PowerShell or cmd instead, or exclude it:
`export MSYS2_ENV_CONV_EXCL=DRAPELINE_BASE`.

Results go to `out/fashioncraft/` (`<label>-summary.json` with the verdict, checks per stage,
pictures, the `.glb`).

## Licences

The code here is MIT, like the rest of drapeline. Recipes you generate are drawn from PublicSewing's
designs and carry PublicSewing's content terms (CC BY 4.0 terms with its Additional Term: no
commercial AI training).
