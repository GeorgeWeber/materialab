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

"""Runs of the graphical interface: exported scripts, the calculating process and the screen without a browser."""

import json
import os
import runpy
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from materialite import Material, Orientation, Scalar
from materialite.shop_floor import bridge, checks, view
from materialite.shop_floor.app import App
from materialite.shop_floor.jobs import Runs, Worker
from materialite.shop_floor.recipe import Recipe
from materialite.shop_floor.registry import STEPS
from materialite.shop_floor.worker import _count_times, machine

try:
    import cupy

    gpu = bool(cupy.is_available())
except Exception:
    gpu = False

needs_gpu = pytest.mark.skipif(not gpu, reason="needs a GPU")
HERE = Path(__file__).resolve().parent
DREAM3D = "DataContainers/SyntheticVolumeDataContainer/"
SMALL = ("block", {"size": [8, 8, 8]})
GRAINS = ("voronoi", {"grains": 6})
PULL = ("pull", {"points": 3})
FLAT = ("block", {"size": [30, 24, 12], "voxel": 10.0})
PLATE = ("voronoi", {"grains": 60, "periodic": False})


def recipe(*steps, name="Test"):
    out = Recipe(name)
    for kind, settings in steps:
        out.add(kind, **settings)
    return out


# ------------------------------------------------------------ the exported script gives the same fields

ON_ANY_COMPUTER = {
    "pull": (SMALL, GRAINS, PULL),
    "elastic": (SMALL, GRAINS, ("feature", {"radius": 10.0}), ("pull", {"behaviour": "elastic", "pores": "pore", "points": 1})),
    "estimates": (SMALL, GRAINS, ("taylor", {}), ("decoupled", {})),
    "coarsening": (SMALL, ("random_grains", {}), ("coarsening", {"attempts": 20000}), ("orientations", {}), ("ipf", {})),
    "rosenthal": (("block", {"size": [16, 24, 10], "voxel": 10.0}), ("random_grains", {"grains": 500}), ("rosenthal", {}), ("crop", {"low": [0.0, 0.0, 50.0]})),
    "dream3d": (("dream3d", {"file": str(HERE / "Cylinder_Synthetic.dream3d"), "geometry": DREAM3D + "_SIMPL_GEOMETRY",
                             "grains": DREAM3D + "CellData/FeatureIds", "angles": DREAM3D + "CellData/EulerAngles"}), ("scale", {"factor": 2.0})),
    "evpfft": (("evpfft", {"file": str(HERE / "small_model_fields.txt")}), ("uniform", {"value": 1.0})),
    "hot swap": (FLAT, PLATE, ("hot_swap", {"layers": 2})),
    "hot swap, automaton": (FLAT, PLATE, ("hot_swap", {"growing": "automaton", "sites": 1e5, "coarsening": "none", "law": "power"})),
    "hot swap, convolution": (FLAT, PLATE, ("hot_swap", {"heat": "convolution", "layers": 2})),
    "hot swap, ring and keyhole": (FLAT, PLATE, ("hot_swap", {"form": "ring", "keyhole": 60.0})),
    "hot swap, convolution and keyhole": (FLAT, PLATE, ("hot_swap", {"heat": "convolution", "form": "ring", "keyhole": 60.0})),
    "hot swap, Rosenthal": (FLAT, PLATE, ("hot_swap", {"heat": "rosenthal", "layers": 2})),
    "thermal map": (("part", {"width": 1.0, "depth": 0.5, "height": 0.08, "wall": 0.5}), ("thermal_map", {})),
    "thermal map, ellipse and keyhole": (("part", {"shape": "block", "width": 0.4, "depth": 0.4, "height": 0.08}), ("thermal_map", {"form": "ellipse", "keyhole": 60.0, "beam_turn": 30.0})),
    "thermal map, shelf": (("part", {"shape": "shelf", "width": 0.6, "depth": 0.4, "height": 0.08, "wall": 0.3}), ("thermal_map", {"above": 1})),
    "hot swap, no laser": (SMALL, GRAINS, ("hot_swap", {"heat": "directional"})),
}  # fmt: skip
ON_A_GPU = {
    "laser": (("block", {"size": [40, 24, 12], "voxel": 10.0}), ("spins", {}), ("laser_grains", {})),
    "heat": (("block", {"size": [40, 24, 12], "voxel": 10.0}), ("laser_heat", {"device": "gpu"})),
    "hot swap": (FLAT, PLATE, ("hot_swap", {"device": "gpu"})),
    "hot swap, convolution": (FLAT, PLATE, ("hot_swap", {"heat": "convolution", "device": "gpu"})),
}  # fmt: skip
CASES = [pytest.param(v, id=k) for k, v in ON_ANY_COMPUTER.items()]
CASES += [pytest.param(v, id=k, marks=needs_gpu) for k, v in ON_A_GPU.items()]


def numbers(field):
    for name in ("components", "rotation_matrix"):
        if hasattr(field, name):
            return np.asarray(getattr(field, name))
    return np.asarray(field)


@pytest.mark.parametrize("steps", CASES)
def test_script_gives_the_same_fields_as_the_run(steps, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = recipe(*steps)
    (tmp_path / "script.py").write_text(r.script(), encoding="utf-8")
    ran = r.calls().run()["material"]
    scripted = runpy.run_path(str(tmp_path / "script.py"))["material"]
    names = list(ran.get_fields().columns)
    assert names == list(scripted.get_fields().columns) and len(names) > 3
    for name in names:
        a, b = numbers(ran.extract(name)), numbers(scripted.extract(name))
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), name
    last = r.steps[-1]
    shape = checks.walk(r)[-1].shape  # None if the step cannot know it before it runs
    assert shape is None or shape.dimensions == tuple(ran.dimensions)
    for f in last.step.makes(last.settings):  # what the form promises is there
        assert f.name in names


def test_spparks_dump_in_any_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sites = [(1 + n, 7 + n % 3, n % 4, n // 4 % 3, n // 12) for n in range(24)]
    np.random.default_rng(1).shuffle(sites)
    lines = ["ITEM:"] * 9 + [" ".join(map(str, s)) for s in sites]
    (tmp_path / "grains.dump").write_text("\n".join(lines))
    r = recipe(("spparks", {"file": str(tmp_path / "grains.dump"), "voxel": 2.0}))
    assert checks.walk(r)[0].shape.dimensions == (4, 3, 2)
    assert [p for p in checks.look(r) if p.level == "error"] == []
    (tmp_path / "script.py").write_text(r.script(), encoding="utf-8")
    ran = r.calls().run()["material"]
    scripted = runpy.run_path(str(tmp_path / "script.py"))["material"]
    assert ran.get_fields().equals(scripted.get_fields())
    assert list(ran.dimensions) == [4, 3, 2] and ran.spacing[0] == pytest.approx(2e-6)
    assert ran.get_fields()["grain"].isin([7, 8, 9]).all()


# ------------------------------------------------------------------------------ the only reader of Material


def test_snapshot_keeps_the_order_of_the_voxels(tmp_path):
    material = Material(dimensions=[2, 3, 4], spacing=[1e-6, 1e-6, 2e-6])
    material = material.create_fields({
        "height": Scalar(material.get_fields()["z"].to_numpy(), dims="p"),
        "grain": np.arange(24),
        "orientation": Orientation.random(24, rng=np.random.default_rng(1)),
    })  # fmt: skip
    row = bridge.snapshot(material, tmp_path, {})
    fields = {f["name"]: f for f in row["fields"]}
    assert row["dimensions"] == [2, 3, 4]
    assert fields["grain"]["kind"] == "label" and fields["height"]["kind"] == "number"
    assert fields["orientation"]["kind"] == "rgb"
    height = bridge.load(tmp_path, fields["height"]["parts"][0]["file"]).reshape(2, 3, 4)  # fmt: skip
    assert np.allclose(height, 2e-6 * np.arange(4)[None, None, :])

    import pyvista as pv

    view.save_vti(row, tmp_path, tmp_path / "a.vti")
    grid = pv.read(tmp_path / "a.vti")
    assert grid.n_cells == 24 and grid.spacing == pytest.approx((1e-6, 1e-6, 2e-6))
    assert np.allclose(grid.cell_data["height"], grid.cell_centers().points[:, 2])


# ------------------------------------------------------------------------------------ the other process


def wait(tick, until, seconds=60):
    """Calls tick until `until()` holds."""
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "took too long"
        tick()
        time.sleep(0.02)


@pytest.fixture(scope="module")
def worker():
    made = Worker()
    yield made
    made.leave()


def calculate(worker, runs, r):
    folder, said = runs.new(r), []
    wait(worker.poll, lambda: worker.ready)
    worker.run(r, folder)
    wait(lambda: said.extend(worker.poll()), lambda: not worker.busy)
    return runs.result(folder.name), said


def test_run_keeps_results_and_unchanged_steps(worker, tmp_path):
    runs, r = Runs(tmp_path / "runs"), recipe(SMALL, GRAINS, PULL, name='Pull: "1"')
    result, said = calculate(worker, runs, r)
    assert result["status"] == "done" and result["problem"] is None
    assert [s["kept"] for s in result["steps"]] == [False, False, False]
    assert any(m[0] == "progress" for m in said)
    curve = result["steps"][-1]["curves"][0]
    assert len(curve["x"]["values"]) == len(curve["y"]["values"]) == 4
    folder = runs.path(runs.list()[0]["name"])
    assert {"recipe.json", "script.py", "result.json", "log.txt", "arrays"} <= {p.name for p in folder.iterdir()}  # fmt: skip
    assert Recipe.load(folder / "recipe.json").to_dict() == r.to_dict()

    r.steps[-1].settings["strain"] = 0.5
    result, _ = calculate(worker, runs, r)
    assert [s["kept"] for s in result["steps"]] == [True, True, False]
    assert len(runs.list()) == 2 and list(tmp_path.iterdir()) == [tmp_path / "runs"]


def test_texture_is_that_of_the_melted_metal(worker, tmp_path):
    runs = Runs(tmp_path)
    result, _ = calculate(worker, runs, recipe(FLAT, PLATE, ("hot_swap", {})))
    block, plate, melted = result["steps"]
    assert block["texture"] is None and plate["texture"]["grains"] == 60
    assert melted["texture"]["of"] == "the metal that melted"
    count = next(n["value"] for n in melted["numbers"] if n["label"].startswith("Grains"))  # fmt: skip
    assert melted["texture"]["grains"] == count < 60


HALF = {"low": [0.0, 0.0, 50.0]}
MOVED = {"offset": [500.0, -300.0, 70.0]}


@pytest.mark.parametrize("kind, settings", [("hot_swap", {}), ("hot_swap", {"heat": "rosenthal"}), ("rosenthal", {})])
def test_laser_follows_a_block_that_was_cropped_or_moved(kind, settings):
    """The same block gets the same temperatures wherever it is."""

    def run(*steps):
        names = recipe(*steps, (kind, settings)).calls().run()
        return names["material"].extract("grain"), names.get("melted_share")

    whole = ("block", {"size": [30, 24, 20], "voxel": 10.0})
    there, share = run(whole, PLATE)
    before = recipe(whole, PLATE).calls().run()["material"].extract("grain")
    assert np.mean(there != before) > 0.02
    moved, moved_share = run(whole, PLATE, ("scale", MOVED))
    assert np.mean(moved != there) < 0.01 and moved_share == pytest.approx(share)

    before = recipe(whole, PLATE, ("crop", HALF)).calls().run()["material"].extract("grain")
    cropped, _ = run(whole, PLATE, ("crop", HALF))
    assert np.mean(cropped != before) > 0.04


def test_a_warning_of_the_model_gives_lengths_as_the_form_does(worker, tmp_path):
    settings = {"heat": "convolution", "power": 285.0, "keyhole": 60.0, "window": 100.0}
    block = ("block", {"size": [40, 24, 30], "voxel": 10.0})
    r = recipe(block, PLATE, ("hot_swap", settings))
    result, _ = calculate(worker, Runs(tmp_path), r)
    said = [t for t in result["steps"][-1]["warnings"] if "heat is followed" in t]
    # The model asks for 21 voxels
    assert len(said) == 1 and "to 210 µm or more" in said[0]


def test_failing_model_is_explained(worker, tmp_path):
    (tmp_path / "wrong.txt").write_text("this is no table\n")
    r = recipe(("evpfft", {"file": str(tmp_path / "wrong.txt")}))
    result, _ = calculate(worker, Runs(tmp_path / "runs"), r)
    assert result["status"] == "failed" and result["steps"] == []
    assert "Traceback" not in result["problem"]["text"]
    assert "Traceback" in result["problem"]["details"]
    result, _ = calculate(worker, Runs(tmp_path / "runs"), recipe(SMALL))
    assert result["status"] == "done"


def test_stop_and_crash_leave_a_working_process(worker, tmp_path):
    runs = Runs(tmp_path)
    long = recipe(SMALL, ("random_grains", {}), ("coarsening", {"attempts": 10**10}))
    for how in ("stopped", "crashed"):
        folder, said = runs.new(long), []
        wait(worker.poll, lambda: worker.ready)
        worker.run(long, folder)
        wait(lambda: said.extend(worker.poll()), lambda: ("step", 2, "running") in [m[:3] for m in said])  # fmt: skip
        old, begin = worker.process, time.monotonic()
        if how == "stopped":
            worker.stop()
        else:
            old.kill()
            wait(worker.poll, lambda: not worker.busy)
        assert time.monotonic() - begin < 5 and not old.is_alive()
        result = runs.result(folder.name)
        assert result["status"] == how and len(result["steps"]) == 2
    wait(worker.poll, lambda: worker.ready)
    assert worker.process.is_alive()


def this_copy():
    """The environment for a program in another folder, so that it finds the package that is tested and no other one."""
    root = str(Path(bridge.__file__).resolve().parents[2])
    return os.environ | {"PYTHONPATH": os.pathsep.join([root, os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}  # fmt: skip


PARENT = """
import os, time
from materialite.shop_floor.jobs import Worker
if __name__ == "__main__":
    worker = Worker()
    while not worker.ready:
        worker.poll()
        time.sleep(0.05)
    print(worker.process.sentinel and worker.process.pid, flush=True)
    os._exit(1)
"""


def test_calculating_process_ends_with_the_program(tmp_path):
    """Also when the program is killed, which leaves it no time to clean up."""
    (tmp_path / "parent.py").write_text(PARENT)
    # The calculating process has the same output, so this waits for the end of both
    done = subprocess.run([sys.executable, "-W", "ignore", str(tmp_path / "parent.py")], capture_output=True, text=True, timeout=60, env=this_copy())  # fmt: skip
    assert done.stdout.strip().isdigit(), done.stderr


STUCK = """
import ctypes, os
from ctypes import wintypes
from materialite.shop_floor.jobs import Worker
if __name__ == "__main__":
    worker = Worker()
    ctypes.WinDLL("ntdll").NtSuspendProcess(wintypes.HANDLE(worker.process.sentinel))
    print(worker.process.pid, flush=True)
    os._exit(1)
"""


@pytest.mark.skipif(sys.platform != "win32", reason="a process gets stuck like this on Windows only")
def test_stuck_calculating_process_ends_with_the_program(tmp_path):
    """One that can do nothing itself any more."""
    (tmp_path / "parent.py").write_text(STUCK)
    parent = subprocess.Popen([sys.executable, "-W", "ignore", str(tmp_path / "parent.py")], stdout=subprocess.PIPE, text=True, env=this_copy())  # fmt: skip
    pid = int(parent.stdout.readline())
    try:
        # The process has the same output: it closes when both are gone
        parent.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        os.kill(pid, signal.SIGTERM)
        pytest.fail("the calculating process stays behind")


@pytest.mark.parametrize("heat", ["differences", "convolution", "rosenthal"])
def test_laser_tells_how_far_it_is(heat):
    """And the grains are those of a run that tells nothing."""
    calls = recipe(FLAT, PLATE, ("hot_swap", {"heat": heat})).calls()
    block = calls.run_section(1, calls.run_section(0)["material"])["material"]
    settings, shares = {"heat": heat}, []

    def watch(name, names):
        if name == "temperature":
            end = STEPS["hot_swap"].ends(settings, names)
            _count_times(names[name], end, shares.append)

    told = calls.run_section(2, block, watch)["material"]
    assert len(shares) > 10 and shares == sorted(shares)
    assert shares[0] == 0 and 0.95 < shares[-1] < 1 + 1e-9
    quiet = calls.run_section(2, block)["material"]
    assert np.array_equal(told.extract("grain"), quiet.extract("grain"))


def test_run_goes_on_when_the_end_is_not_known(monkeypatch, tmp_path):
    from materialite.shop_floor.worker import Calculator

    def unknown(settings, names):
        raise AttributeError("changed")

    told = []
    monkeypatch.setitem(STEPS, "hot_swap", replace(STEPS["hot_swap"], ends=unknown))
    folder = Runs(tmp_path).new(recipe(FLAT, PLATE, ("hot_swap", {})))
    Calculator(lambda *said: told.append(said)).run(recipe(FLAT, PLATE, ("hot_swap", {})).to_dict(), folder)
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "done" and not [t for t in told if t[0] == "progress"]


def test_gpu_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("SHOP_FLOOR_NO_GPU", "1")
    found = machine()
    assert found["gpu"] is False and found["gpu_problem"]


# ------------------------------------------------------------------------- the screen without a browser


@pytest.fixture(scope="module")
def app(worker, tmp_path_factory):
    from trame_client.widgets import core

    made, begin = [], core.AbstractElement.__init__

    def remember(self, *args, **kwargs):
        begin(self, *args, **kwargs)
        made.append((self, args[0], set(kwargs)))

    core.AbstractElement.__init__ = remember
    try:
        from materialite.shop_floor.screen import build

        app = App(tmp_path_factory.mktemp("runs"), worker=worker)
        app.page = build(app)
    finally:
        core.AbstractElement.__init__ = begin
    app.widgets = made
    return app


def press_run(app):
    wait(app.tick, lambda: app.worker.ready)
    app.state.can_run = True
    app.run()
    assert app.state.active, app.state.problems
    wait(app.tick, lambda: not app.state.active)


def test_no_attribute_is_dropped(app):
    """trame leaves out what it does not know without a word."""
    dropped = set()
    for w, element, given in app.widgets:
        known = {n if isinstance(n, str) else n[0] for n in w._attr_names + w._event_names}  # fmt: skip
        known |= {"raw_attrs", "__properties", "__events", "trame_server", "children", "ctx_name"}  # fmt: skip
        dropped |= {(element, k) for k in given - known}
    assert {d for d in dropped if d[0] != "vtk-remote-view"} == set()


def test_the_menu_starts_with_the_main_models():
    groups = {group["name"]: [r["kind"] for r in group["rows"]] for group in App._catalogue()}
    assert groups["Process models"] == ["hot_swap", "thermal_map", "coarsening"]
    assert groups["All-in-one laser models"] == ["laser_grains", "laser_heat", "rosenthal"]


def test_page_loads_nothing_from_elsewhere(app):
    assert "http://" not in app.page.html and "https://" not in app.page.html


def test_example_from_start_to_script(app, monkeypatch, tmp_path):
    # Runs of other tests are not in the list, and a block of this size is in no other test: nothing is kept
    monkeypatch.setattr(app, "runs", Runs(tmp_path / "runs"))
    app.refresh_runs()
    app.use_template("pull")
    app.set_value(app.recipe.steps[0].id, "size", "8", 0)
    app.set_value(app.recipe.steps[0].id, "size", "8", 1)
    app.set_value(app.recipe.steps[0].id, "size", "9", 2)
    pull = app.recipe.steps[-1]
    app.set_value(pull.id, "points", "3")
    press_run(app)
    shown = app.state.shown
    assert shown["status"] == "done" and shown["changed"] == ""
    assert "<svg" in shown["chart"]
    assert len(shown["texture"]["figures"]) == 3 and "whole block" in shown["texture"]["words"]
    assert app.state.field == "stress" and app.state.key["unit"] == "MPa"
    assert [s["status"] for s in app.state.steps] == ["done"] * 3
    app.show_script()
    assert app.state.dialog == "script" and "SmallStrainFFT(" in app.state.script

    app.set_value(pull.id, "strain", "0.5")
    assert "changed" in app.state.shown["changed"]
    press_run(app)
    assert [s["status"] for s in app.state.steps] == ["kept", "kept", "done"]
    app.compare_with(app.state.run_list[1]["name"])
    assert any("Strain" in d for d in app.state.differences)
    assert app.state.key["both"] and len(app.state.shown["legend"]) == 2
    app.stop_comparing()
    app.delete_run(app.state.run_list[1]["name"])
    assert len(app.state.run_list) == 1


def test_wrong_input_does_not_run(app):
    app.use_template("pull")
    pull = app.recipe.steps[-1]
    app.set_value(pull.id, "strain", "1,5")
    assert app.state.verdict_tone == "bad" and pull.settings["strain"] == 1.0
    app.state.can_run = True
    app.run()
    assert not app.state.active and app.state.dialog == "problems"
    app.set_value(pull.id, "strain", "1.5")
    assert app.state.verdict_tone != "bad" and pull.settings["strain"] == 1.5
    app.undo()
    assert app.recipe.steps[-1].settings["strain"] == 1.0


@pytest.mark.parametrize("name", ["voxel", "layer"])
def test_zero_in_a_part_is_called_too_low(app, name):
    app.use_template("core_sample")
    part = app.recipe.steps[0]
    assert part.kind == "part"
    app.set_value(part.id, name, "0")
    said = [p["text"] for p in app.state.problems if p["level"] == "error"]
    assert len(said) == 1 and "0 µm is too low; the lowest is 1 µm" in said[0]
    app.set_value(part.id, name, "50")
    assert not [p for p in app.state.problems if p["level"] == "error"]


def test_steps_are_added_and_problems_mended(app):
    app._new_recipe(Recipe())
    app.add_step("block")
    app.add_step("pull")
    problem = next(p for p in app.state.problems if p["level"] == "error")
    assert problem["fixes"]
    app.apply_fix(problem["index"], 0)
    assert [s.kind for s in app.recipe.steps][0::2] == ["block", "pull"]
    assert app.state.verdict_tone != "bad"
    app.remove_step(app.recipe.steps[1].id)
    assert app.state.verdict_tone == "bad"


def test_recipe_and_script_are_saved_and_opened(app, tmp_path):
    app.use_template("coarsening")
    app.choose_file("save")
    app.browse_to(str(tmp_path))
    app.browse_done("mine")
    assert json.loads((tmp_path / "mine.json").read_text("utf-8"))["steps"]
    app.choose_file("save")
    app.browse_done("mine.json")
    assert app.state.browse["ask"] and app.state.dialog == "browse"
    app.choose_file("script")
    app.browse_done("mine.py")
    assert "GrainCoarseningModel(" in (tmp_path / "mine.py").read_text("utf-8")
    app.start_empty()
    app.choose_file("recipe")
    app.browse_to(str(tmp_path / "mine.json"))
    assert [s.kind for s in app.recipe.steps] == ["block", "random_grains", "coarsening"]  # fmt: skip
    (tmp_path / "wrong.json").write_text("[]")
    app.choose_file("recipe")
    app.browse_done(str(tmp_path / "wrong.json"))
    assert "not a recipe" in app.state.browse["message"] and len(app.recipe.steps) == 3


def test_program_listens_on_this_computer_only(monkeypatch, tmp_path):
    """The start, up to the point where the server would run."""
    from materialite.shop_floor import __main__ as program

    class Quiet:
        ready, busy = False, None

        def leave(self):
            self.left = True

    given, quiet = {}, Quiet()
    monkeypatch.setattr("materialite.shop_floor.app.Worker", lambda: quiet)
    monkeypatch.setattr("trame_server.core.Server.start", lambda self, **k: given.update(k))  # fmt: skip
    program.main(["--no-browser", "--folder", str(tmp_path / "runs")])
    assert given["host"] == "127.0.0.1" and given["open_browser"] is False
    assert quiet.left and not os.path.exists(tmp_path / "runs")


def test_program_makes_a_key_and_refuses_a_weak_one(monkeypatch, tmp_path):
    from materialite.shop_floor import __main__ as program

    class Quiet:
        ready, busy, leave = False, None, lambda self: None

    keys = []
    monkeypatch.setattr("materialite.shop_floor.app.Worker", Quiet)
    monkeypatch.setattr("trame_server.core.Server.start", lambda self, **k: keys.append(self.cli.get_default("authKey")))  # fmt: skip
    monkeypatch.delenv("SHOP_FLOOR_KEY", raising=False)
    given = ["--no-browser", "--folder", str(tmp_path / "runs")]
    program.main(given)
    program.main(given)
    assert len(keys) == 2 and len(set(keys)) == 2 and min(map(len, keys)) >= 16
    monkeypatch.setenv("SHOP_FLOOR_KEY", "short")
    with pytest.raises(SystemExit):
        program.main(given)
    assert len(keys) == 2


def test_other_sites_get_no_answer(monkeypatch, tmp_path):
    """The program itself puts the filter in place, when trame has made its server and before that starts."""
    import asyncio
    from types import SimpleNamespace

    from aiohttp import test_utils, web

    from materialite.shop_floor import __main__ as program

    class Quiet:
        ready, busy, leave = False, None, lambda self: None

    web_app, here = web.Application(), SimpleNamespace(port=0)

    def start(self, **k):
        self.controller.on_server_bind(SimpleNamespace(app=web_app))

    monkeypatch.setattr("materialite.shop_floor.app.Worker", Quiet)
    monkeypatch.setattr("trame_server.core.Server.start", start)
    monkeypatch.setattr("trame_server.core.Server.port", property(lambda self: here.port))  # fmt: skip
    monkeypatch.delenv("SHOP_FLOOR_KEY", raising=False)
    program.main(["--no-browser", "--folder", str(tmp_path / "runs")])

    async def ask():
        async def hello(request):
            return web.Response(text="hello")

        web_app.router.add_get("/", hello)
        async with test_utils.TestClient(test_utils.TestServer(web_app)) as client:
            here.port = client.port
            mine = f"127.0.0.1:{client.port}"
            asked = [{}, {"Origin": f"http://{mine}"}, {"Origin": "http://evil.example"}, {"Origin": "null"},
                     {"Host": f"evil.example:{client.port}"}, {"Host": "127.0.0.1:1"}]  # fmt: skip
            return [(await client.get("/", headers={"Host": mine, **h})).status for h in asked]  # fmt: skip

    assert asyncio.run(ask()) == [200, 200, 403, 403, 403, 403]


def test_runs_are_only_looked_for_in_their_folder(tmp_path):
    runs = Runs(tmp_path / "runs")
    (tmp_path / "runs" / "one").mkdir(parents=True)
    (tmp_path / "other").mkdir()
    assert runs.path("one").is_dir()
    wrong = ["../other", "..", ".", "", " ", "...", ".. ", "one.", "one ", "one/", "gone", str(tmp_path / "other")]  # fmt: skip
    for name in wrong:
        with pytest.raises(FileNotFoundError):
            runs.delete(name)
    assert runs.path("one").is_dir() and (tmp_path / "other").is_dir()


def test_links_in_the_folder_of_the_runs_are_left_alone(tmp_path):
    """Deleting one must not delete what it leads to."""
    runs, target = Runs(tmp_path / "runs"), tmp_path / "target"
    folder = runs.new(recipe(SMALL))
    (folder / "result.json").write_text('{"status": "done", "seconds": 1, "started": 1, "steps": []}')  # fmt: skip
    shutil.copytree(folder, target)
    link = runs.folder / "link"
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)
    assert (link / "result.json").is_file()
    assert [r["name"] for r in runs.list()] == [folder.name]
    with pytest.raises(FileNotFoundError):
        runs.delete("link")
    assert (target / "result.json").is_file() and (target / "recipe.json").is_file()


ELSEWHERE = r"\\host.invalid\share\x.dream3d"


def looked_at(monkeypatch, do):
    """The paths on another computer that something looks at while `do` runs."""
    seen = []
    with monkeypatch.context() as watched:
        for where, names in ((os, ("stat", "lstat", "listdir", "scandir", "open")), (os.path, ("isfile", "isdir", "exists")), (Path, ("is_file", "is_dir", "exists", "stat", "iterdir"))):  # fmt: skip
            for name in names:

                def look(path=".", *more, _real=getattr(where, name), **k):
                    if "host.invalid" in str(path):
                        seen.append(str(path))
                        raise FileNotFoundError(str(path))
                    return _real(path, *more, **k)

                watched.setattr(where, name, look)
        do()
    return seen


def test_file_dialog_does_not_contact_another_computer(app, monkeypatch):
    for purpose in ("recipe", "save"):
        app.choose_file(purpose)
        # The last form, and off Windows the first two, are not absolute: they must not be put behind the folder
        for typed in (ELSEWHERE, f'"{ELSEWHERE}"', ELSEWHERE.replace("\\", "/"), r"\??\UNC" + ELSEWHERE[1:]):  # fmt: skip
            for do in (app.browse_to, app.browse_done):
                app.state.browse = dict(app.state.browse, message="")
                assert looked_at(monkeypatch, lambda: do(typed)) == []
                assert "another computer" in app.state.browse["message"]
    app.state.dialog = ""


def test_run_looks_only_at_files_that_were_checked(monkeypatch, tmp_path):
    from materialite.shop_floor.worker import _key

    file = tmp_path / "x.dream3d"
    file.write_text("one")
    data = recipe(("dream3d", {"file": str(file), "geometry": ELSEWHERE})).to_dict()
    keys = []
    assert looked_at(monkeypatch, lambda: keys.append(_key(data, 0))) == []
    file.write_text("two and more")
    assert _key(data, 0) != keys[0]


def test_a_voxel_without_a_number_leaves_a_hole_in_the_picture():
    from materialite.shop_floor.view import visible_faces

    there = np.ones((3, 4, 5), bool)
    values = np.arange(60.0).reshape(there.shape)
    whole = visible_faces(there, values, (2.0, 2.0, 2.0), (0, 0, 0))
    assert whole.n_cells == 2 * (12 + 15 + 20) and whole.bounds == pytest.approx((0, 6, 0, 8, 0, 10))  # fmt: skip
    there[1, 1, 4] = False  # at the top: the lid goes, a floor and four walls come
    pit = visible_faces(there, values, (2.0, 2.0, 2.0), (0, 0, 0))
    assert pit.n_cells == whole.n_cells + 4
    assert values[1, 1, 4] not in pit.cell_data["shown"]
    centres = pit.cell_centers().points
    floor = np.all(np.isclose(centres, (3.0, 3.0, 8.0)), axis=1)
    assert pit.cell_data["shown"][floor] == [values[1, 1, 3]]
