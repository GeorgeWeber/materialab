"""What every report's figures.py shares: results, figure style, and writing into its pages."""

import argparse
import difflib
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#c9c9c9", "#191919", "#666666"


def style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GREY,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#ececec",
            "axes.axisbelow": True,
            "lines.linewidth": 2,
            "lines.markersize": 7,
            "legend.frameon": False,
            # Text as outlines and no dates, so that a figure only changes when its data does
            "svg.fonttype": "path",
            "svg.hashsalt": "materialab",
        }
    )


def save(figure, path):
    figure.savefig(path, metadata={"Date": None, "Creator": None}, bbox_inches="tight")
    plt.close(figure)


def table(head, rows, align="--:"):
    lines = [head, ["---"] + [align] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def bound(value):
    """An upper bound on a small difference, like 2×10⁻⁶."""
    if value == 0:
        return "0"
    power = int(np.floor(np.log10(value)))
    lead = int(np.ceil(value / 10.0**power - 1.0e-9))
    if lead == 10:
        lead, power = 1, power + 1
    superscripts = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{lead}×10{str(power).translate(superscripts)}"


def test_counts(source, what):
    """Run pytest on one exported branch and count the outcomes."""
    environment = dict(os.environ, PYTHONPATH=source)
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", what]
    output = subprocess.run(
        command, cwd=source, env=environment, capture_output=True, text=True
    ).stdout.strip()
    summary = output.splitlines()[-1]
    found = re.findall(r"(\d+) (passed|failed|skipped|error)", summary)
    counts = {word: int(n) for n, word in found}
    return {k: counts.get(k, 0) for k in ("passed", "failed", "error", "skipped")}


def describe(counts):
    words = {"error": "errors" if counts["error"] > 1 else "error"}
    return ", ".join(f"{v} {words.get(k, k)}" for k, v in counts.items() if v)


def line_changes(before, after):
    """Lines added and removed in materialite/ between two exported branches."""
    before, after = Path(before), Path(after)
    names = {
        p.relative_to(root)
        for root in (before, after)
        for p in root.glob("materialite/**/*.py")
    }
    added = removed = 0
    for name in names:
        old, new = (
            (root / name).read_text().splitlines() if (root / name).exists() else []
            for root in (before, after)
        )
        for line in difflib.unified_diff(old, new, n=0, lineterm=""):
            added += line.startswith("+") and not line.startswith("+++")
            removed += line.startswith("-") and not line.startswith("---")
    return {"added": added, "removed": removed}


def fill(folder, blocks, values):
    """Replace the generated blocks and numbers in a report's pages.

    Fails if a block or number has no place on any page.
    """
    patterns = {
        **{
            (rf"(<!-- auto:{n} -->\n).*?(\n<!-- /auto -->)", n): f"\n{c}\n"
            for n, c in blocks.items()
        },
        **{(rf"(<!--v:{n}-->).*?(<!--/v-->)", n): str(v) for n, v in values.items()},
    }
    missing = {name for _, name in patterns}
    for page in sorted(Path(folder).glob("*.md")):
        text = page.read_text()
        for (pattern, name), content in patterns.items():
            text, count = re.subn(
                pattern, lambda m: m[1] + content + m[2], text, flags=re.S
            )
            if count:
                missing.discard(name)
        page.write_text(text)
    if missing:
        raise ValueError(f"no place in {folder} for {sorted(missing)}")


def run_examples(page):
    """Run each Python block that follows <!-- run -->, so that a page can't go stale."""
    blocks = re.findall(r"<!-- run -->\n```python\n(.*?)```", page.read_text(), re.S)
    scope = {}
    for code in blocks:
        with tempfile.NamedTemporaryFile("w", suffix=".py") as file:
            file.write(code)
            file.flush()
            scope = runpy.run_path(file.name, init_globals=scope)
    return len(blocks)


def main(folder, experiments, draw):
    """Run the experiments that were asked for, keep their results, then redraw everything."""
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", choices=[[], *experiments])
    parser.add_argument("--draw", action="store_true")
    args = parser.parse_args()
    path = Path(folder, "results.json")
    results = json.loads(path.read_text()) if path.exists() else {}
    if not args.draw:
        commits = json.loads(os.environ["COMMITS"])
        for name in args.names or experiments:
            print(f"running {name} ...", flush=True)
            results[name] = {"commits": commits, **experiments[name]()}
            path.write_text(json.dumps(results, indent=1) + "\n")
        pages = sorted(Path(folder).glob("*.md"))
        print(f"ran {sum(run_examples(p) for p in pages)} example(s)")
    style()
    draw(results)
