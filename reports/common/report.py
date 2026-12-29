"""What every report's figures.py shares: results, figure style, and writing into the README."""

import argparse
import json
import os
import re
import runpy
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt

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


def fill(readme, blocks, values):
    """Replace the generated blocks and numbers of a README. Fails if one has no place."""
    text = readme.read_text()
    for name, content in blocks.items():
        pattern = rf"(<!-- auto:{name} -->\n).*?(\n<!-- /auto -->)"
        text, count = re.subn(
            pattern, lambda m: m[1] + "\n" + content + "\n" + m[2], text, flags=re.S
        )
        if count == 0:
            raise ValueError(f"{readme} has no block called {name}")
    for name, value in values.items():
        pattern = rf"(<!--v:{name}-->).*?(<!--/v-->)"
        text, count = re.subn(pattern, lambda m: m[1] + str(value) + m[2], text)
        if count == 0:
            raise ValueError(f"{readme} has no number called {name}")
    readme.write_text(text)


def run_readme_examples(readme):
    """Run each Python block that follows <!-- run -->, so that the README can't go stale."""
    blocks = re.findall(r"<!-- run -->\n```python\n(.*?)```", readme.read_text(), re.S)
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
        print(f"ran {run_readme_examples(Path(folder, 'README.md'))} README example(s)")
    style()
    draw(results)
