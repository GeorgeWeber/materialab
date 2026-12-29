"""Rebuild the figures, tables and numbers of a report.

    python reports/build.py provenance             run every experiment again
    python reports/build.py provenance curve cost  run only these, then redraw everything
    python reports/build.py provenance --draw      redraw from results.json, run nothing

Each report folder has a report.json that names the branches it was measured on. Their code is
exported to a temporary folder, so your own checkout is never touched. You need the packages that
materialite depends on, and pytest and pytest-mock.
"""

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPORTS = Path(__file__).resolve().parent
ROOT = REPORTS.parent


def git(*args, check=True):
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=check, capture_output=True
    )


def resolve(branch):
    for name in (f"origin/{branch}", branch):
        found = git(
            "rev-parse", "--verify", "--quiet", f"{name}^{{commit}}", check=False
        )
        if found.returncode == 0:
            return found.stdout.decode().strip()
    raise SystemExit(f"Branch {branch} not found. Try: git fetch origin {branch}")


def export(commit, folder):
    data = git("archive", commit, "materialite", "tests").stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(folder, filter="data")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("report", help="name of a report folder")
    parser.add_argument(
        "experiments", nargs="*", help="experiments to run (default: all)"
    )
    parser.add_argument("--draw", action="store_true", help="only redraw")
    args = parser.parse_args()
    folder = REPORTS / args.report
    branches = json.loads((folder / "report.json").read_text())["branches"]

    with tempfile.TemporaryDirectory() as temporary:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
        # One thread each, so that timings and parallel runs don't fight over cores
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        commits = {}
        for role, branch in branches.items():
            commits[role] = resolve(branch)
            source = Path(temporary, role)
            source.mkdir()
            export(commits[role], source)
            env[f"SOURCE_{role.upper()}"] = str(source)
        env["COMMITS"] = json.dumps({role: c[:7] for role, c in commits.items()})
        env["PYTHONPATH"] = os.pathsep.join(
            [env["SOURCE_FEATURE"], str(REPORTS / "common")]
        )
        command = [sys.executable, str(folder / "figures.py"), *args.experiments]
        subprocess.run(command + (["--draw"] if args.draw else []), env=env, check=True)


if __name__ == "__main__":
    main()
