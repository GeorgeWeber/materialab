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

"""The process that calculates. It gets recipes through a pipe, writes results into folders, and says how far it is.

Messages to the screen: ("machine", dict), ("ready",), ("step", n, how), ("progress", n, share or None, text),
("log", text), ("saved", n), ("done", status). Results are read from the folder, never from the pipe.
"""

import ctypes
import io
import json
import os
import re
import sys
import threading
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

RESULT = "result.json"


def write_json(path, data):
    """Complete or not at all: the reader never sees half a file."""
    path = Path(path)
    beside = path.with_name(path.name + ".part")
    beside.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    for n in range(20):
        try:
            return os.replace(beside, path)
        except PermissionError:  # Windows: somebody is just reading it
            time.sleep(0.05 * (n + 1))
    os.replace(beside, path)


# ------------------------------------------------------------------------------------- what is there


def machine():
    """Graphics card and free memory, as plain data for `checks.Machine`."""
    out = dict(gpu=False, gpu_name="", gpu_problem="", gpu_free=None, memory_free=None)
    out["memory_free"] = free_memory()
    if os.environ.get("SHOP_FLOOR_NO_GPU"):
        out["gpu_problem"] = "switched off by SHOP_FLOOR_NO_GPU"
        return out
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() < 1:
            out["gpu_problem"] = "none found"
            return out
        cupy.arange(3).sum().item()  # the driver may be there and still not work
        name = cupy.cuda.runtime.getDeviceProperties(0)["name"]
        out.update(gpu=True, gpu_name=name.decode() if isinstance(name, bytes) else str(name))  # fmt: skip
        out["gpu_free"] = int(cupy.cuda.runtime.memGetInfo()[0])
        cupy.get_default_memory_pool().free_all_blocks()
    except ImportError:
        out["gpu_problem"] = "the package cupy is not installed"
    except Exception as problem:  # cupy has many ways to fail without a card
        out["gpu_problem"] = str(problem).split("\n")[0][:200] or type(problem).__name__
    return out


def free_memory():
    """In bytes, or None if this computer does not say."""
    try:
        if sys.platform == "win32":
            state = _WindowsMemory(length=ctypes.sizeof(_WindowsMemory))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
                return int(state.free)
        elif sys.platform.startswith("linux"):
            text = Path("/proc/meminfo").read_text()
            return 1024 * int(re.search(r"MemAvailable:\s*(\d+) kB", text)[1])
    except (OSError, TypeError, AttributeError):
        pass
    return None


class _WindowsMemory(ctypes.Structure):
    """MEMORYSTATUSEX"""

    _fields_ = [
        ("length", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        ("total", ctypes.c_uint64),
        ("free", ctypes.c_uint64),
        ("others", ctypes.c_uint64 * 5),
    ]


def free_gpu():
    """Gives the memory of the graphics card back to other programs."""
    cupy = sys.modules.get("cupy")
    if cupy is not None:
        try:
            cupy.get_default_memory_pool().free_all_blocks()
            cupy.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass


# ------------------------------------------------------------------------------------------- output

BAR = re.compile(r"(\d+)%\|")


class Listener(io.TextIOBase):
    """Stands in for stdout and stderr: keeps the text, and finds out from it how far a model is."""

    def __init__(self, say, log):
        self.say, self.log = say, log
        self.step, self.settings, self.kind = 0, {}, None
        self._last, self._line = 0.0, ""

    encoding = "utf-8"

    def writable(self):
        return True

    def isatty(self):
        return False

    def write(self, text):
        for piece in re.split(r"([\r\n])", text):
            if piece in ("\r", "\n"):
                self._finished(self._line, piece == "\n")
                self._line = ""
            else:
                self._line += piece
        bar = BAR.search(self._line)
        if bar:
            self.progress(int(bar[1]) / 100.0)
        return len(text)

    def _finished(self, line, keep):
        if not line.strip():
            return
        bar = BAR.search(line)
        if bar:
            self.progress(int(bar[1]) / 100.0)
            keep = keep and int(bar[1]) == 100
        if self.kind is not None and self.kind.progress is not None:
            share = self.kind.progress(self.settings, line)
            if share is not None:
                self.progress(share)
        if keep:
            self.log.write(line.rstrip() + "\n")
            self.log.flush()
            self.say("log", line.rstrip()[:2000])

    def progress(self, share, text=""):
        now = time.monotonic()
        if now - self._last > 0.2 or share >= 1.0:
            self._last = now
            self.say("progress", self.step, max(0.0, min(1.0, share)), text)


# ----------------------------------------------------------------------------------------- one recipe

QUIET = (DeprecationWarning, PendingDeprecationWarning, FutureWarning, ImportWarning, ResourceWarning)  # fmt: skip


def _count_times(source, end, tell):
    """Lets a source of temperatures tell the share of the time that has passed. What it gives stays the same."""
    give = source.get_temperatures

    def counted(*args, **kwargs):
        first = None
        for time_now, temperature in give(*args, **kwargs):
            first = time_now if first is None else first
            if end > first:
                tell(float((time_now - first) / (end - first)))
            yield time_now, temperature

    source.get_temperatures = counted


class Calculator:
    """Runs recipes and remembers the materials of the last one, so that unchanged steps are not run again."""

    def __init__(self, say):
        self.say, self.kept = say, {}

    def run(self, data, folder):
        from . import checks
        from .recipe import Recipe

        recipe, folder = Recipe.from_dict(data), Path(folder)
        self.states = checks.walk(recipe)
        result = {"status": "running", "started": time.time(), "seconds": 0.0, "steps": [], "problem": None}  # fmt: skip
        write_json(folder / RESULT, result)
        begun, kept, material = time.perf_counter(), {}, None
        here = os.getcwd()
        with open(folder / "log.txt", "a", encoding="utf-8") as log:
            self.listener = listener = Listener(self.say, log)
            undo = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = listener
            stop_logging = _listen_to_models(listener)
            os.chdir(folder)  # steps that write a file write it here
            try:
                calls = recipe.calls()
                for n, s in enumerate(recipe.steps):
                    key = _key(data, n)
                    listener.step, listener.settings, listener.kind = n, s.settings, s.step  # fmt: skip
                    old = self.kept.get(key)
                    self.say("step", n, "kept" if old else "running")
                    if old:
                        row, material = dict(old[0], kept=True), old[1]
                        _copy_arrays(row, old[2], folder)
                    else:
                        listener.write(f"--- {n + 1}. {s.step.title}\n")
                        row, material = self._step(n, s, calls, material, folder)  # fmt: skip
                    kept[key] = row, material, folder
                    result["steps"].append(row)
                    result["seconds"] = time.perf_counter() - begun
                    write_json(folder / RESULT, result)
                    self.say("saved", n)
                result["status"] = "done"
            except BaseException as problem:
                details = traceback.format_exc()
                result["status"] = "failed"
                result["problem"] = dict(step=listener.step, text=explain(problem), details=_shorter(details))  # fmt: skip
                listener.write(details)
                if not isinstance(problem, Exception):
                    raise
            finally:
                os.chdir(here)
                stop_logging()
                sys.stdout, sys.stderr = undo
                self.kept = kept
                result["seconds"] = time.perf_counter() - begun
                write_json(folder / RESULT, result)
                free_gpu()
        return result["status"]

    def _watch(self, s):
        """What to do with the named values of a step while it runs, to show how far it is."""
        if s.step.ends is None:
            return None
        listener = self.listener

        def watch(name, names):
            if name == "temperature":
                try:
                    end = s.step.ends(s.settings, names)
                except Exception:  # a model has changed: the run goes on and only the time is shown
                    end = None
                if end is not None:
                    _count_times(names[name], end, listener.progress)

        return watch

    def _step(self, n, s, calls, material, folder):
        from . import bridge

        begun = time.perf_counter()
        with warnings.catch_warnings(record=True) as heard:
            warnings.simplefilter("always")
            names = calls.run_section(n, material, self._watch(s))
        seconds = time.perf_counter() - begun
        material = names["material"]
        voxel = float(material.spacing[0]) * 1e6
        said = []
        for w in heard:
            text = _in_our_words(s.step, " ".join(str(w.message).split()), voxel)
            if not issubclass(w.category, QUIET) and "NumbaPerformance" not in w.category.__name__ and text not in said:  # fmt: skip
                said.append(text)
        row = dict(id=s.id, kind=s.kind, title=s.step.title, seconds=seconds, kept=False, warnings=said[:8])  # fmt: skip
        row["curves"], row["numbers"] = _results(s, names)
        row["material"] = bridge.snapshot(material, folder / "arrays", self.states[n].fields)  # fmt: skip
        row["texture"] = _texture(s, material)
        return row, material


def _texture(s, material):
    """Pole figures, if the step has left orientations. They are extra, so a failure costs no result."""
    from . import texture

    if "orientation" not in material.get_fields():
        return None
    try:
        froze = s.step.froze
        where = np.isfinite(np.asarray(material.extract(froze), float)) if froze else None  # fmt: skip
        out = texture.look(material.extract("orientation"), where)
    except Exception:
        print("The pole figures could not be made:\n" + traceback.format_exc())
        return None
    return out and dict(out, of="the metal that melted" if froze else "the whole block")


def _in_our_words(step, text, voxel):
    for pattern, ours in step.hears:
        found = re.search(pattern, text)
        if found:
            return ours(voxel, *found.groups()) if callable(ours) else ours.format(*found.groups())  # fmt: skip
    return text


def _key(data, n):
    """Steps that start alike give the same material. A changed file on disk makes a difference too."""
    from .registry import STEPS

    steps = data["steps"][: n + 1]
    # Only files that were checked when the recipe was opened: another text could be a path to another computer
    given = [v for s in steps for k, v in s["settings"].items() if STEPS[s["step"]].setting(k).kind == "file"]  # fmt: skip
    files = [f for f in given if f and os.path.isfile(f)]
    stamps = [(f, os.stat(f).st_mtime_ns, os.stat(f).st_size) for f in files]
    return json.dumps([steps, stamps], sort_keys=True)


def _copy_arrays(row, old, folder):
    """Results of an earlier run stay complete when that run is deleted: link the arrays, or copy them."""
    import shutil

    (folder / "arrays").mkdir(exist_ok=True)
    if old == folder:
        return
    for f in row["material"]["fields"]:
        for part in f["parts"]:
            new = folder / "arrays" / part["file"]
            if not new.exists():
                try:
                    os.link(old / "arrays" / part["file"], new)
                except OSError:
                    shutil.copyfile(old / "arrays" / part["file"], new)


def _results(s, names):
    from .registry import Curve
    from .units import convert

    curves, numbers = [], []
    for r in s.step.results(s.settings):
        if isinstance(r, Curve):
            axes = []
            there = np.isfinite(np.asarray(names[r.x[0]], float) + np.asarray(names[r.y[0]], float))  # fmt: skip
            for name, label, unit in (r.x, r.y):
                values = np.asarray(names[name], float)[there]
                axes.append(dict(label=label, unit=unit, values=(values * (100.0 if unit == "%" else 1.0)).tolist()))  # fmt: skip
            curves.append(dict(title=r.title, series=r.series, x=axes[0], y=axes[1]))
        else:
            value = float(names[r.name])
            shown = r.shown if r.shown is not None else r.unit
            numbers.append(dict(label=r.label, value=convert(value, r.unit, shown), unit=shown))  # fmt: skip
    return curves, numbers


# -------------------------------------------------------------------------- what else is worth knowing


def _listen_to_models(listener):
    """Models that report through `logging` do it at a level that is off by default."""
    import logging

    handler = logging.StreamHandler(listener)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger("SmallStrainFFT")
    before = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)

    def stop():
        logger.removeHandler(handler)
        logger.level, logger.propagate = before

    return stop


# --------------------------------------------------------------------------------------- if it fails


def explain(problem):
    """What went wrong, in a sentence for people. The traceback is kept next to it."""
    name, text = type(problem).__name__, " ".join(str(problem).split())
    if name == "OutOfMemoryError":
        return "The graphics card has not enough free memory. Use fewer voxels, or close other programs that use it."  # fmt: skip
    if isinstance(problem, MemoryError):
        return "There is not enough memory for this. Use fewer voxels."
    if isinstance(problem, ImportError) and ("cupy" in text or "cuda" in text.lower()):
        return "This step needs a graphics card with cupy, and that could not be loaded."  # fmt: skip
    if name in ("LinAlgError",) or "converge" in text.lower():
        return f"The calculation did not settle ({text}). Try more points on the curve, less strain, or other settings of the metal."  # fmt: skip
    if isinstance(problem, FileNotFoundError):
        return f"A file was not found: {problem.filename or text}."
    if isinstance(problem, PermissionError):
        return f"A file could not be written or read: {problem.filename or text}."
    if isinstance(problem, (ValueError, RuntimeError, NotImplementedError)) and text:
        return f"The model says: {text}"
    if isinstance(problem, KeyError):
        return f"The model did not find {text}."
    return f"The model stopped with an error it does not explain ({name}: {text})."


def _shorter(details):
    return details if len(details) < 8000 else details[:2000] + "\n ...\n" + details[-6000:]  # fmt: skip


# ------------------------------------------------------------------------------------------ the loop


def _leave_with_parent():
    """Ends this process when the one that started it is gone, however that ended."""
    from multiprocessing import parent_process
    from multiprocessing.connection import wait

    def watch():
        wait([parent_process().sentinel])
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def main(pipe):
    """Entry point of the process."""
    _leave_with_parent()

    def say(*message):
        try:
            pipe.send(message)
        except (OSError, ValueError):
            os._exit(1)

    say("machine", machine())
    calculator = Calculator(say)
    try:
        import materialite.models  # noqa: F401  so that the first run starts at once
    except Exception:
        say("log", traceback.format_exc())
    say("ready")
    while True:
        try:
            order = pipe.recv()
        except (EOFError, OSError):
            return
        if order[0] == "run":
            try:
                status = calculator.run(order[1], order[2])
            except (
                Exception
            ) as problem:  # not from a model: a mistake in this file, or a full disk
                say("log", traceback.format_exc())
                _failed(order[2], explain(problem), traceback.format_exc())
                status = "failed"
            say("machine", machine())
            say("done", status)
        elif order[0] == "leave":
            return


def _failed(folder, text, details):
    try:
        write_json(Path(folder) / RESULT, {"status": "failed", "started": time.time(), "seconds": 0.0, "steps": [],
                                           "problem": {"step": None, "text": text, "details": details}})  # fmt: skip
    except OSError:
        pass
