"""Every call FashionCraft refused, across runs, grouped by what it said: a batch's first report.

    python tools/fashioncraft/census.py [LABEL_PREFIX ...] [--all-launches] [--md PATH]

Reads out/fashioncraft/<label>-assemble.log and -drape.log for every label starting with one of the
prefixes (default cb-s-, the sample's). A log is appended to on every launch, so only its last
launch counts unless --all-launches. Each refusal's message is normalised (numbers, quoted names and
piece ids become placeholders) and grouped: the count, the tool, the designs, one example.

Refusals the pipeline expects and handles are marked "handled" (a seam refused for unequal lengths
is sewn again eased; FlipNormals on a paired back is left). Anything else is worth a look.
"""
import re, sys
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "out" / "fashioncraft"
HANDLED = [
    (r"has unequal lengths .*set allow_ease", "sewn again eased"),
    (r"FlipNormals was refused: Cannot flip <name>: panel not found", "paired back: left unflipped"),
]


def last_launch(text):
    i = text.rfind("launched with")
    return text[i:] if i >= 0 else text


def refusals(text):
    """[(tool, call, message)] for each ERR line and the reply under it."""
    lines = text.splitlines()
    out = []
    for i, ln in enumerate(lines):
        m = re.match(r"\[\s*[\d.]+s\] ERR (\S+) (.*)", ln)
        if not m:
            continue
        reply = lines[i + 1].strip() if i + 1 < len(lines) else ""
        out.append((m.group(1), m.group(2), reply[3:] if reply.startswith("->") else reply))
    return out


def normalise(msg):
    s = re.sub(r"Its segments are: .*", "Its segments are: ...", msg)
    s = re.sub(r"'[^']*'", "'<name>'", s)
    s = re.sub(r"(?<=\s)(seam_\d+|[a-z][\w-]*-[ab]\b)", "<id>", s)
    s = re.sub(r"Cannot flip \S+:", "Cannot flip <name>:", s)
    s = re.sub(r"-?\d+(\.\d+)?", "N", s)
    return s[:220]


def main(args):
    every = "--all-launches" in args
    md = Path(args[args.index("--md") + 1]) if "--md" in args else None
    prefixes = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--md")] or ["cb-s-"]
    groups = defaultdict(lambda: {"n": 0, "tool": "", "designs": set(), "example": ""})
    logs = sorted(p for pre in prefixes for p in OUT.glob(f"{pre}*-assemble.log")) + \
        sorted(p for pre in prefixes for p in OUT.glob(f"{pre}*-drape.log"))
    for p in logs:
        text = p.read_text(encoding="utf-8", errors="replace")
        text = text if every else last_launch(text)
        step = "assemble" if p.name.endswith("-assemble.log") else "drape"
        label = p.name[: -len(f"-{step}.log")]
        for tool, call, msg in refusals(text):
            g = groups[(step, tool, normalise(msg))]
            g["n"] += 1; g["tool"] = tool; g["designs"].add(label)
            g["example"] = g["example"] or f"{call[:160]} -> {msg[:200]}"
    rows = sorted(groups.items(), key=lambda kv: -kv[1]["n"])
    out = [f"{len(logs)} logs ({'every launch' if every else 'last launch of each'}), {sum(g['n'] for _, g in rows)} refusals in {len(rows)} kinds", "",
           "| Count | Step | Tool | Refusal | Handled | Designs |", "|---|---|---|---|---|---|"]
    for (step, tool, msg), g in rows:
        h = next((why for pat, why in HANDLED if re.search(pat, msg)), "")
        out.append(f"| {g['n']} | {step} | {tool} | {msg.replace('|', '/')} | {h} | {', '.join(sorted(g['designs']))} |")
    text = "\n".join(out)
    print(text)
    if md:
        md.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
