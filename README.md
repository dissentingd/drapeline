# drapeline

Run [FashionCraft](https://github.com/opopina/fashioncraft) drapes unattended: open a project,
simulate until the garment is still, export, and exit with a code a batch script can act on.

drapeline is a separate project. It is not part of FashionCraft or endorsed by its authors; it
drives FashionCraft through its own MCP tools (`fashioncraft-cli mcp`).

## Why the window, not headless

`fashioncraft-cli mcp --headless` runs without a window, but it simulates on the CPU only and
refuses `render`. drapeline starts FashionCraft's normal window instead, with the project on its
command line, and talks to it over MCP. Where there is no screen, the window runs on a virtual
display ([docker/](docker/): Xvfb plus the GPU through the NVIDIA runtime).

Each run gets its own session folder (`FASHIONCRAFT_DATA_DIR`), with preferences that let the
tools drive the window and turn off update checks. Your own FashionCraft settings are left alone.

## Settling, measured

`simulate` is called in chunks (`until_settled: false`) and the garment is exported after each
one. A piece's speed is the median distance its vertices moved over the chunk; the garment's is
its fastest piece's. The run is settled once that is under `--still-cm-s` (0.5 cm/s), after at
least `--min-s` (15 s) and at most `--max-s` (240 s) of simulated time, with no seam more than
`--max-open-mm` (30 mm) open: a garment at rest isn't necessarily assembled.

## Install

Python 3.10 or newer, and FashionCraft 0.2.8 or newer (the portable release is enough).

```sh
pip install .
```

## Run

```sh
drapeline run coat.json --fashioncraft /path/to/fashioncraft --out runs/coat
drapeline run --spec '{"kind": "blazer"}' --avatar man-medium --fashioncraft /path/to/fashioncraft --out runs/blazer
```

`--fashioncraft` is the folder with `fashioncraft` and `fashioncraft-cli` (or set
`FASHIONCRAFT_DIR`). `--spec` builds one of FashionCraft's own garments instead of opening a
project (handy for checking a setup). `--render` also renders the settled garment.
`--timeout` (default 1800 s) stops the whole run, window included.

Every run writes to `--out`: `result.json` (the outcome, settle speeds, open seams, the error if
any), `drapeline.log` (every tool call and its answer), and when it got that far `garment.glb`,
`check.json` (FashionCraft's `check_garment` with details) and `render.png`.

| Exit code | Meaning |
|---|---|
| 0 | settled |
| 2 | not settled within `--max-s`, or a seam still open past `--max-open-mm` |
| 3 | the window didn't come up (it exited, the project didn't load, or another FashionCraft window is open) |
| 4 | FashionCraft refused a step; its reason is in `result.json` |
| 5 | the run passed `--timeout` and was stopped |

One FashionCraft window at a time per machine (or container): `fashioncraft-cli mcp` connects to
the open window, so run garments one after another.

## Docker

```sh
docker compose -f docker/compose.yaml up -d --build
docker compose -f docker/compose.yaml exec drapeline drapeline run /work/coat.json --out /work/runs/coat
```

The image installs the official FashionCraft Linux release (`FC_VERSION`, checked against its
`SHA256SUMS.txt`) and drapeline, and keeps a virtual display up. It needs an NVIDIA GPU and the
NVIDIA Container Toolkit on the host. `docker/work` is `/work` in the container; FashionCraft's
own saves go to `docker/exports`.

## PublicSewing patterns

[adapters/publicsewing/](adapters/publicsewing/) drapes [PublicSewing](https://github.com/dissentingd/publicsewing)'s
made-to-measure patterns in FashionCraft: draft with PublicSewing's own code, convert, sew from a
construction recipe, drape in stages, and judge the result. See its README.

## Tests

```sh
python -m unittest discover -s tests
```

They cover the settle loop (against a stand-in for FashionCraft) and the `.glb` reader, and need
no FashionCraft.

## License

MIT. See [LICENSE](LICENSE).
