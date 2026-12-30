# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""Runs as the screen sees them: one second process that calculates, and one folder per run.

runs/2026-12-22 14.05.33 Pull test/
    recipe.json  script.py  result.json  log.txt  arrays/
"""

import json
import multiprocessing
import re
import shutil
import stat
import time
from pathlib import Path

from .recipe import Recipe, RecipeError
from .worker import RESULT, main, write_json


class Worker:
    """Starts, watches and stops the calculating process."""

    def __init__(self):
        self._context = multiprocessing.get_context("spawn")
        self.process, self.pipe = None, None
        self.ready, self.busy = False, None  # busy: folder of the run
        self.start()

    def start(self):
        self.pipe, other = self._context.Pipe()
        self.process = self._context.Process(target=main, args=(other,), daemon=True, name="shop-floor-worker")  # fmt: skip
        self.process.start()
        other.close()
        self.ready, self.busy = False, None

    def run(self, recipe, folder):
        if self.busy:
            raise RuntimeError("another recipe is running")
        self.pipe.send(("run", recipe.to_dict(), str(folder)))
        self.busy = Path(folder)

    def poll(self):
        """Messages since the last call, without waiting. ("done", "crashed") if the process is gone."""
        out = []
        try:
            while self.pipe.poll():
                message = self.pipe.recv()
                if message[0] == "ready":
                    self.ready = True
                if message[0] == "done":
                    self.busy = None
                out.append(message)
        except (EOFError, OSError):
            pass
        if self.process.exitcode is not None:
            folder, code = self.busy, self.process.exitcode
            self.start()
            if folder is not None:
                close(folder, "crashed", f"The calculation ended without a word (code {code}). This happens when a model runs out of memory or crashes in compiled code. The interface itself is not affected.")  # fmt: skip
                out.append(("done", "crashed"))
        return out

    def stop(self):
        """Ends the run at once, whatever it is doing, and starts a fresh process."""
        folder = self.busy
        self._end()
        if folder is not None:
            close(folder, "stopped", "Stopped by you.")
        self.start()

    def _end(self):
        if self.process.exitcode is None:
            self.process.kill()
        self.process.join(10)
        self.pipe.close()

    def leave(self):
        self._end()


def close(folder, status, text):
    """Notes in the result of a run that it did not end by itself."""
    try:
        result = json.loads((folder / RESULT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = {"started": time.time(), "seconds": 0.0, "steps": []}
    result.update(status=status, problem=dict(step=len(result["steps"]), text=text, details=_end_of_log(folder)))  # fmt: skip
    result["seconds"] = max(result["seconds"], time.time() - result["started"])
    write_json(folder / RESULT, result)


def _is_link(path):
    """Whether this leads to another place: a symbolic link, or a junction of Windows."""
    # `Path.is_junction` needs Python 3.12. Other marks of this kind are harmless, such as those of OneDrive.
    junction = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
    return path.is_symlink() or getattr(path.lstat(), "st_reparse_tag", 0) == junction


def _end_of_log(folder):
    try:
        return (folder / "log.txt").read_text(encoding="utf-8", errors="replace")[-4000:]  # fmt: skip
    except OSError:
        return ""


# --------------------------------------------------------------------------------- folders of the runs


class Runs:
    """The folder with all runs."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def new(self, recipe):
        """Makes the folder for a run, with the recipe and its script in it."""
        self.folder.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^\w\- ]", "", recipe.name).strip()[:60] or "Recipe"
        base = f"{time.strftime('%Y-%m-%d %H.%M.%S')} {name}"
        for n in range(1, 100):
            path = self.folder / (base if n == 1 else f"{base} ({n})")
            try:
                path.mkdir()
                break
            except FileExistsError:
                continue
        recipe.save(path / "recipe.json")
        (path / "script.py").write_text(recipe.script(), encoding="utf-8")
        return path

    def list(self):
        """Newest first: [{name, title, status, seconds, started}]. Folders that are no runs are left out."""
        out = []
        if not self.folder.is_dir():
            return out
        for path in sorted(self.folder.iterdir(), reverse=True):
            if _is_link(path):
                continue
            if (path / RESULT).is_file() and (path / "recipe.json").is_file():
                try:
                    r = json.loads((path / RESULT).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                out.append(dict(name=path.name, status=r["status"], seconds=r["seconds"], started=r["started"], steps=len(r["steps"])))  # fmt: skip
        return out

    def path(self, name):
        """Only a folder that is listed under exactly this name: Windows takes "run." and "run " for "run"."""
        for path in self.folder.iterdir():
            if path.name == name and not _is_link(path) and path.is_dir():
                return path
        raise FileNotFoundError(name)

    def result(self, name):
        return json.loads((self.path(name) / RESULT).read_text(encoding="utf-8"))

    def recipe(self, name):
        try:
            return Recipe.load(self.path(name) / "recipe.json")
        except (RecipeError, FileNotFoundError):
            return None

    def log(self, name):
        return _end_of_log(self.path(name))

    def delete(self, name):
        """Only what a run has written; anything else in the folder stays."""
        path = self.path(name)
        for part in ("recipe.json", "script.py", RESULT, "log.txt"):
            (path / part).unlink(missing_ok=True)
        shutil.rmtree(path / "arrays", ignore_errors=True)
        try:
            path.rmdir()
        except OSError:
            pass  # there is a file of the user in it
