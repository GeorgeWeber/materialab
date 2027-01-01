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

"""The recipe under the graphical interface: registry, units, files, checks and the exported script. No browser."""

import ast
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from materialite import Material
from materialite.core_sample import ThermalMap
from materialite.hot_swap import FiniteDifferenceTemperature
from materialite.models import (
    Beam,
    BeamShape,
    LaserPath,
    Metal,
    convolution_checks,
    keyhole,
)
from materialite.shop_floor import checks, files, signatures, units
from materialite.shop_floor.recipe import Recipe, RecipeError
from materialite.shop_floor.registry import LEFT_OUT, STEPS, split
from materialite.shop_floor.templates import TEMPLATES
from materialite.shop_floor.worker import _in_our_words

GPU = checks.Machine(gpu=True, gpu_free=8 * 2**30, memory_free=16 * 2**30)
NO_GPU = checks.Machine(gpu=False, memory_free=16 * 2**30)


def recipe(*steps, name="Test"):
    out = Recipe(name)
    for kind, settings in steps:
        out.add(kind, **settings)
    return out


# ------------------------------------------------------------------------- registry and the package


@pytest.mark.parametrize("kind", STEPS)
def test_settings_exist_in_the_classes(kind):
    step = STEPS[kind]
    for setting in step.settings:
        for arg in (*setting.args, *setting.fed):
            target, parameter, _ = split(arg)
            assert parameter in signatures.parameters(step.targets[target]), arg
    defaults = step.defaults()
    assert set(defaults) == {s.name for s in step.settings}


@pytest.mark.parametrize("kind", STEPS)
def test_steps_are_described(kind):
    step = STEPS[kind]
    assert step.title and step.purpose.endswith(".")
    for setting in step.settings:
        assert setting.label
        assert setting.unit == "" or setting.unit in units.UNITS


def test_names_that_shop_floor_uses_are_still_there():
    public = signatures.public_names()
    covered = {name for s in STEPS.values() for name in s.covers}
    assert sorted((covered | set(LEFT_OUT)) - public) == []
    assert all(LEFT_OUT.values()) and not covered & set(LEFT_OUT)
    new = sorted(public - covered - set(LEFT_OUT))
    if new:  # nobody has to think of Shop Floor when they add something
        warnings.warn(f"Shop Floor has no step yet for: {', '.join(new)}")


def test_public_names_are_found():
    names = signatures.public_names()
    assert {"Material.run", "import_dream3d", "hot_swap.HotSwap"} <= names


# --------------------------------------------------------------------------------------------- units


def test_units():
    assert units.convert(5.0, "um", "m") == 5e-6
    assert units.convert(1000.0, "mm/s", "m/s") == 1.0
    assert units.convert(0.0, "degC", "K") == 273.15
    assert units.convert(243.3, "GPa", "MPa") == 243300.0
    assert units.convert(210.0, "kJ/kg", "J/kg") == 210000.0
    assert units.convert(285.0, "kJ/mol", "J/mol") == 285000.0
    assert units.convert(1.0, "1/mm3", "1/m3") == 1e9
    assert units.text(434.14, "MPa") == "434.1 MPa"
    assert units.plain(2_000_000) == "2 000 000"
    assert units.plain(5e-6) == "5e-06"


def test_models_get_the_units_they_take():
    """The numbers in the script, for units that only a factor tells apart."""
    pull = recipe(("block", {}), ("voronoi", {}), ("pull", {"C11": 200.0})).script()
    assert re.search(r"C11=200000(\.0)?\b", pull)
    melt = recipe(("block", {}), ("voronoi", {}), ("hot_swap", {"fusion": 200.0, "density": 8000.0}))  # fmt: skip
    assert re.search(r"heat_of_fusion=1600000000(\.0)?\b", melt.script())


# --------------------------------------------------------------------------------------------- files


ELSEWHERE = [
    r"\\host\share\x.dream3d", "//host/share/x.dream3d", r"\/host/share/x.dream3d", r" \\host\share\x",
    r"\\?\UNC\host\share\x", r"\\.\UNC\host\share\x", r"\??\UNC\host\share\x",
]  # fmt: skip


@pytest.mark.parametrize("path", ELSEWHERE)
def test_recipe_cannot_make_this_computer_contact_another_one(path, monkeypatch):
    data = [recipe((k, {})).to_dict() for k in ("dream3d", "evpfft", "spparks", "part")]
    data[-1]["steps"][0]["settings"]["shape"] = "file"
    for d in data:
        d["steps"][0]["settings"]["file"] = path
        looked, said = [], ""
        with monkeypatch.context() as watched:  # pytest itself needs these to report a failure
            for name in ("is_file", "stat", "exists", "open"):
                watched.setattr(Path, name, lambda *a, n=name, **k: looked.append(n))
            try:
                checks.look(Recipe.from_dict(d))
            except RecipeError as problem:
                said = str(problem)
        assert looked == [] and "another computer" in said


@pytest.mark.parametrize("value", [0, -1, 1e-320, 1e308])
@pytest.mark.parametrize("kind", STEPS)
def test_wrong_number_is_reported_and_stops_nothing(kind, value):
    """Whatever is typed, the checks answer. They run after every change of a form."""
    for setting in STEPS[kind].settings:
        if setting.kind not in ("number", "integer"):
            continue
        given = recipe(*([] if STEPS[kind].starts else [("block", {}), ("voronoi", {})]), (kind, {}))  # fmt: skip
        s = given.steps[-1]
        s.settings[setting.name] = int(value) if setting.kind == "integer" else value
        problems = checks.look(given)
        said = [p.text for p in problems if p.setting == setting.name]
        if any(p.setting == "file" for p in problems):
            continue  # a file that is missing is asked for first
        number = s.settings[setting.name]
        if setting.active(s.settings) and setting.low is not None and number < setting.low:  # fmt: skip
            assert any("too low" in text for text in said), setting.name


def test_heading_longer_than_the_file_is_not_counted(tmp_path, monkeypatch):
    """pandas makes a list as long as the heading: a slip in this number would fill the memory."""
    import pandas

    file = tmp_path / "x.dump"
    file.write_text("1 1 0 0 0\n2 1 1 0 0\n")
    assert files.spparks_shape(str(file), 0) == (2, 1, 1)
    monkeypatch.setattr(pandas, "read_csv", lambda *a, **k: pytest.fail("read"))
    assert files.spparks_shape(str(file), 10**9) is None


def test_files_here_are_not_refused():
    for path in (r"C:\data\x.dream3d", r"Z:\share\x.dream3d", "/home/me/x.dream3d", "x.dream3d", ""):
        assert not files.is_elsewhere(path)
        assert recipe(("dream3d", {"file": path})).steps[0].settings["file"] == path


@pytest.mark.parametrize("name", [r"..\..\evil.bat", "../evil.bat", "/evil", "C:evil", "..", " ", ""])
def test_recipe_cannot_write_outside_the_folder_of_the_run(name):
    data = recipe(("block", {}), ("to_evpfft", {})).to_dict()
    data["steps"][1]["settings"]["file"] = name
    with pytest.raises(RecipeError, match="plain file name"):
        Recipe.from_dict(data)


def test_strange_characters_in_a_name_do_no_harm(tmp_path):
    data = recipe(("block", {})).to_dict()
    data.update(name="a\0b\ud800c\rd", about="one\ntwo\0\udfff")
    r = Recipe.from_dict(data)
    assert (r.name, r.about) == ("abcd", "one\ntwo")
    r.save(tmp_path / "r.json")
    ast.parse(r.script().encode("utf-8").decode("utf-8"))
    data["name"] = "\0"
    assert Recipe.from_dict(data).name == "Recipe"


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda t: t.key)
def test_recipes_survive_saving(template, tmp_path):
    first = template.recipe()
    first.save(tmp_path / "recipe.json")
    second = Recipe.load(tmp_path / "recipe.json")
    assert second.to_dict() == first.to_dict()
    assert [p.name for p in tmp_path.iterdir()] == ["recipe.json"]


def test_file_says_its_units_and_takes_others():
    data = recipe(("block", {"voxel": 5.0})).to_dict()
    assert data["steps"][0]["settings"]["voxel"] == [5.0, "um"]
    data["steps"][0]["settings"]["voxel"] = [0.002, "mm"]
    assert Recipe.from_dict(data).steps[0].settings["voxel"] == 2.0


def broken(**changes):
    return {**recipe(("block", {})).to_dict(), **changes}


@pytest.mark.parametrize(
    "data, words",
    [
        ([], "not a recipe"),
        (broken(format="other"), "not a recipe"),
        (broken(version=99), "newer version"),
        (broken(steps="os.system"), "no list of steps"),
        (broken(steps=[{"step": "os.system"}]), "does not know"),
        (broken(steps=[{"step": ["block"]}]), "does not know"),
        (broken(steps=[{"step": "block", "settings": {"no": 1}}]), "no setting 'no'"),
        (broken(steps=[{"step": "block", "settings": {"voxel": 5}}]), "its unit"),
        (broken(steps=[{"step": "block", "settings": {"voxel": [5, "MPa"]}}]), "fit"),
        (broken(steps=[{"step": "block", "settings": {"voxel": ["5+1", "um"]}}]), "number"),
        (broken(steps=[{"step": "voronoi", "settings": {"grains": 2.5}}]), "whole"),
    ],
)  # fmt: skip
def test_files_that_are_no_recipes_are_refused(data, words):
    with pytest.raises(RecipeError, match=words):
        Recipe.from_dict(data)


def test_unreadable_files_are_refused_in_plain_words(tmp_path):
    (tmp_path / "a.json").write_bytes(b"\xff\xfe\x00\x01")
    (tmp_path / "b.json").write_text("import os")
    for name in ("a.json", "b.json", "missing.json"):
        with pytest.raises(RecipeError):
            Recipe.load(tmp_path / name)


# -------------------------------------------------------------------------------------------- script


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda t: t.key)
def test_scripts_are_python(template):
    text = template.recipe().script()
    code = ast.parse(text)
    assert ast.get_docstring(code)
    assert "**{" not in text


def test_script_shows_plain_calls():
    text = recipe(("block", {"size": [8, 8, 8], "voxel": 5.0}), ("voronoi", {"grains": 10})).script()  # fmt: skip
    assert "from materialite import Material" in text
    assert "spacing=[5e-06, 5e-06, 5e-06],  # 5 µm each" in text
    assert "material.create_voronoi(" in text


def test_texts_in_a_recipe_stay_texts_in_the_script():
    nasty = '"""\nimport os\nos.system("x")\n"""'
    harmless = recipe(("block", {}), ("uniform", {"name": "phase"}))
    r = recipe(("block", {}), ("uniform", {"name": nasty.replace("\n", "'")}))
    r.name, r.about = nasty, nasty + "\\"

    def shape(text):
        return [type(n).__name__ for n in ast.walk(ast.parse(text))]

    assert shape(r.script()) == shape(harmless.script())


# -------------------------------------------------------------------------------------------- checks


def errors(r, machine=GPU):
    return [p for p in checks.look(r, machine) if p.level == "error"]


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda t: t.key)
def test_templates_can_run_at_once(template):
    found = errors(template.recipe())
    if template.key == "file":
        assert [p.setting for p in found] == ["file"]
    else:
        assert found == []


def test_without_gpu():
    for template in TEMPLATES:
        found = errors(template.recipe(), NO_GPU)
        assert any("graphics card" in p.text for p in found) == template.gpu


def test_missing_field_is_explained_and_can_be_mended():
    r = recipe(("block", {}), ("pull", {}))
    problem = errors(r)[0]
    assert "orientation" in problem.text and problem.step == r.steps[1].id
    kinds = {f.add for f in problem.fixes}
    assert "voronoi" in kinds
    r.add("voronoi", position=1)
    assert errors(r) == []


def test_order_of_steps():
    assert "starts with" in errors(recipe(("voronoi", {})))[0].text
    twice = recipe(("block", {}), ("block", {}))
    assert "throw away" in errors(twice)[0].text
    assert "empty" in errors(Recipe())[0].text


def test_values_out_of_range():
    r = recipe(("block", {}), ("voronoi", {}), ("pull", {}))
    r.steps[2].settings["strain"] = 20.0
    assert any(p.setting == "strain" and "unusual" in p.text for p in checks.look(r, GPU))  # fmt: skip
    r.steps[0].settings["voxel"] = -1.0
    assert errors(r)[0].setting == "voxel"


def test_too_much_memory():
    r = recipe(("block", {"size": [900, 900, 900]}), ("voronoi", {}), ("pull", {}))
    assert any("memory" in p.text for p in errors(r))


def test_memory_is_counted_from_the_first_step():
    size = {"size": [1024, 1024, 1024]}
    for steps in ([("block", size)], [("block", size), ("voronoi", {})]):
        assert any("memory" in p.text for p in checks.look(recipe(*steps), GPU))


def test_free_memory_is_known_without_more_packages(monkeypatch):
    from materialite.shop_floor.worker import free_memory

    monkeypatch.setitem(sys.modules, "psutil", None)
    if sys.platform == "win32" or sys.platform.startswith("linux"):
        assert 2**20 < free_memory() < 2**50


def test_temperature_that_coarsening_cannot_read_is_told_before():
    r = recipe(("block", {}), ("voronoi", {}), ("rosenthal", {}), ("coarsening", {}))
    (problem,) = errors(r)
    assert "'temperature'" in problem.text and problem.step == r.steps[3].id
    (fix,) = problem.fixes
    r.add(fix.add, position=3, **dict(fix.change))
    assert errors(r) == []


@pytest.mark.parametrize(
    "settings, name",
    [
        ({"law": "power", "growth": 0.0}, "growth"),
        ({"law": "power", "growth_power": 0.0}, "growth_power"),
        ({"activation": 0.0}, "activation"),
        ({"K_MC": 1e-20}, "activation"),
    ],
)
def test_hot_swap_refuses_values_with_which_it_would_fail_or_never_end(settings, name):
    r = recipe(("block", {}), ("voronoi", {}), ("hot_swap", settings))
    assert name in [p.setting for p in errors(r)]


def test_thermal_map_needs_a_pause_between_layers():
    r = recipe(("part", {}), ("thermal_map", {"layer_pause": 0.0}))
    assert [p.setting for p in errors(r)] == ["layer_pause"]


def test_only_the_file_is_asked_for_while_there_is_none(tmp_path):
    r = recipe(("dream3d", {}), ("pull", {}))
    assert len(errors(r)) == 1
    r.steps[0].settings["file"] = str(tmp_path / "gone.dream3d")
    assert len(errors(r)) == 1


# ------------------------------------------------------------------------------------------- imports


def test_package_and_recipe_do_not_load_the_interface():
    code = (
        "import sys, json; import materialite; from materialite.shop_floor.recipe import Recipe; "
        "print(json.dumps([m for m in ('trame', 'cupy', 'pyvista.trame') if m in sys.modules]))"
    )
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=60)  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().split("\n")[-1]) == []


def test_a_few_extreme_voxels_do_not_take_all_the_colours():
    pytest.importorskip("trame")
    from materialite.shop_floor.app import _colour_ends

    even = dict(low=0.0, high=1.0, most=[0.01, 0.99])
    peaked = dict(low=0.0, high=50.0, most=[0.0, 1.0])
    same = dict(low=2.0, high=3.0, most=[2.0, 2.0])
    assert _colour_ends(even) == (0.0, 1.0)
    assert _colour_ends(peaked) == (0.0, 1.0)
    assert _colour_ends(same) == (2.0, 3.0)
    assert _colour_ends(dict(low=0.0, high=1.0)) == (0.0, 1.0)


def test_hot_swap_offers_every_part():
    r = recipe(("block", {"size": [30, 24, 12], "voxel": 10.0}), ("voronoi", {}))
    s = r.add("hot_swap")
    for heat, name in {
        "differences": "FiniteDifferenceTemperature(",
        "convolution": "ConvolutionTemperature(",
        "rosenthal": "RosenthalTemperature(",
        "directional": "DirectionalTemperature(",
    }.items():
        s.settings["heat"] = heat
        assert name in r.script()
    assert "PottsCoarsening(" in r.script() and "RodgersSolidification(" in r.script()
    s.settings.update(growing="automaton", coarsening="none")
    assert "AutomatonSolidification(" in r.script() and "Potts" not in r.script()


def test_the_beam_has_a_shape_and_a_keyhole():
    r = recipe(("part", {}), ("thermal_map", {}))
    s = r.steps[-1]
    plain = r.script()
    assert "BeamShape" not in plain and "column_share" not in plain
    for form, call in {
        "flat": r"flat_top\(\s*8e-05",
        "ring": r"ring\(\s*4e-05,.*\n\s*8e-05",
        "ellipse": r"elliptical\(\s*8e-05,.*\n\s*4e-05,.*\n\s*angle=0",
    }.items():
        s.settings["form"] = form
        assert re.search(call, r.script()) and "beam_radius" not in r.script()
    s.settings.update(form="ring", hole=80.0, keyhole=60.0)
    assert "column_share=0.6" in r.script()
    assert [p.setting for p in errors(r)] == ["hole"]


def test_what_belongs_to_a_shape_shows_only_with_it():
    step = STEPS["hot_swap"]
    settings = {**step.defaults(), "form": "ring"}
    assert step.setting("hole").active(settings)
    assert not step.setting("beam_y").active(settings)
    # The convolution model has round beams only, whatever was chosen before
    settings["heat"] = "convolution"
    assert not step.setting("form").active(settings)
    assert not step.setting("hole").active(settings)
    assert step.setting("keyhole").active(settings)


@pytest.mark.parametrize("heat", ["differences", "convolution"])
def test_hot_swap_passes_on_the_depth_of_the_beam_and_the_keyhole(heat):
    r = recipe(("block", {}), ("voronoi", {}), ("hot_swap", {"heat": heat}))
    s = r.steps[-1]
    s.settings["beam_depth"] = 37.0
    depth = "beam_depth" if heat == "differences" else "beam_z_radius"
    assert re.search(rf"\b{depth}=3\.7e-05", r.script())
    assert "column_share" not in r.script()
    s.settings["keyhole"] = 60.0
    assert "column_share=0.6" in r.script()


@pytest.mark.parametrize(
    "steps",
    [
        (("part", {}), ("thermal_map", {})),
        (("block", {"voxel": 10.0}), ("voronoi", {}), ("hot_swap", {})),
    ],
)
def test_a_beam_that_the_models_refuse_is_an_error_of_the_form(steps):
    r = recipe(*steps)
    s = r.steps[-1]
    plain = dict(s.settings)
    slimmest = 10 if s.step.kind == "thermal_map" else 100
    for beam, wrong in [
        ({"form": "gaussian", "beam": 2e5}, []),
        ({"form": "flat", "beam": 2e5}, ["beam"]),
        ({"form": "ring", "beam": 80.0, "hole": 80.0}, ["hole"]),
        ({"form": "ring", "beam": 2e5}, ["beam"]),
        ({"form": "ellipse", "beam": 1e5, "beam_y": 2e5}, ["beam_y"]),
        ({"form": "ellipse", "beam": 40.0 * slimmest, "beam_y": 40.0}, []),
        ({"form": "ellipse", "beam": 40.0, "beam_y": 40.0 * slimmest}, []),
        ({"form": "ellipse", "beam": 41.0 * slimmest, "beam_y": 40.0}, ["beam_y"]),
        ({"form": "ellipse", "beam": 40.0, "beam_y": 41.0 * slimmest}, ["beam_y"]),
    ]:
        s.settings.clear()
        s.settings.update({**plain, **beam})
        assert [p.setting for p in errors(r)] == wrong, beam


@pytest.mark.parametrize(
    "beam_y, turn, times",
    [(40.0, 0.0, None), (20.0, 0.0, 4), (8.0, 90.0, 10), (8.0, 45.0, 20)],
)
def test_a_slim_ellipse_is_said_to_take_long_before_the_run(beam_y, turn, times):
    settings = {"form": "ellipse", "beam_y": beam_y, "beam_turn": turn}
    r = recipe(("part", {}), ("thermal_map", settings))
    said = [p for p in checks.look(r, GPU) if "roughly" in p.text]
    if times is None:
        assert said == []
    else:
        (warning,) = said
        assert warning.level == "warning" and f"roughly {times} times" in warning.text
        assert warning.setting == "beam_y"


def test_a_plate_that_is_liquid_from_the_start_is_an_error():
    r = recipe(("part", {}), ("thermal_map", {"start_temperature": 1609.0}))
    assert [p.setting for p in errors(r)] == ["start_temperature"]


@pytest.mark.parametrize("kind", ["laser_heat", "laser_grains"])
@pytest.mark.parametrize(
    "metal, wrong",
    [
        ({}, []),
        ({"boiling": 1928.0}, ["boiling"]),
        # A heat of boiling that starts below melting bends the enthalpy curve back
        ({"boiling": 1933.0}, ["boil_range"]),
        ({"boiling": 1937.9}, ["boil_range"]),
        ({"boiling": 1938.0}, []),
        ({"boil_range": 1072.5}, ["boil_range"]),
        ({"boil_range": 1072.0}, []),
        ({"boiling": 1933.0, "boil_range": 5.0}, []),
        ({"boiling": 1933.0, "boil_range": 30.0}, ["boil_range"]),
        # Without a heat of boiling the curve gives the same temperatures either way
        ({"boiling": 1933.0, "boil_range": 30.0, "vapour": 0.0}, []),
        ({"boiling": 1933.0, "boil_range": 30.0, "latent": False}, []),
    ],
)
def test_boiling_that_starts_below_melting_is_an_error(kind, metal, wrong):
    block = {"size": [40, 24, 12], "voxel": 10.0}
    start = [("block", block), ("spins", {})][: 1 + (kind == "laser_grains")]
    r = recipe(*start, (kind, metal))
    found = errors(r)
    assert [p.setting for p in found] == wrong
    if wrong == ["boil_range"]:
        assert "Boiling would start below melting" in found[0].text


def say(call):
    """The warnings of a call, in the words of Hot Swap and of the thermal map."""
    with pytest.warns(UserWarning) as caught:
        call()
    texts = [str(warning.message) for warning in caught]
    ours = [
        [_in_our_words(STEPS[k], t, 5.0) for t in texts] for k in ("hot_swap", "thermal_map")
    ]
    assert ours[0] == ours[1]
    for text in ours[0]:
        assert not re.search("column_share|beam_shape|beam_depth", text), text
    return ours[0]


@pytest.mark.parametrize("shaped", [False, True])
def test_the_beam_is_told_in_the_words_of_the_form(shaped):
    tracks = [285.0], [0.96]
    metal = 34e-6, 25.0, 8190 * 635.0, 1309.0
    depths = keyhole.get_column_depths
    (missing,) = say(lambda: depths(*tracks, 0.0, 34e-6, *metal, is_round=not shaped))
    assert "Depth of the heat source" in missing
    # The model does not advise a keyhole for a beam for which its depth is not known
    assert ("Share of the heat down a keyhole" in missing) is not shaped
    assert ("round beam" in missing) is shaped


def test_a_keyhole_with_a_shape_is_told_in_the_words_of_the_form():
    path = LaserPath.single_line_scan([0, 0, 0], [1e-3, 0, 0], 0.96, 285.0)
    metal = Metal(25.0, 8190 * 635.0, liquidus_temperature=1609.0)
    beam = Beam(0.4, shape=BeamShape.ring(39e-6, 40e-6), column_share=0.6)
    (deep,) = say(lambda: ThermalMap(path, metal=metal, beam=beam))
    assert "do not trust the depth" in deep and "round beam with a radius of 56 µm" in deep
    metal = Metal(25.0, 8190 * 635.0, liquidus_temperature=1609.0, heat_of_fusion=0)
    beam = Beam(0.4, shape=beam.shape)
    source = FiniteDifferenceTemperature(path, 1e-5, metal=metal, beam=beam)
    (coarse,) = say(lambda: source._check_spacing(1e-5))
    assert "too coarse" in coarse and "voxels of" in coarse


def test_a_map_that_takes_long_says_so_in_the_words_of_the_form():
    settings = {"form": "ellipse", "beam_y": 8.0, "beam_turn": 45.0}
    r = recipe(("part", {}), ("thermal_map", settings))
    names = {}
    exec(r.script().split("material = material.run(model)")[0], names)  # noqa: S102
    model, spacing = names["model"], np.array(names["material"].spacing)
    source = np.array([model.beam_shape.detail, model.beam_depth / 2])
    parts = model._divide(source, spacing, 1.0, model.beam_shape.details)
    (long,) = say(lambda: model._check_time(*parts, spacing, 1.0))
    assert re.search(r"The map takes very roughly \d+ times as long", long)


@pytest.mark.parametrize("voxels, more", [(60, False), (20, True)])
def test_a_shallow_window_for_a_keyhole_is_told_in_the_words_of_the_form(voxels, more):
    material = Material(dimensions=[4, 4, voxels], spacing=[5e-6] * 3)
    top = material.sizes[2]
    laser = SimpleNamespace(z_pos=np.array([top, top]), beam_z_radius=3e-5)
    depths = np.array([2e-4, 2e-4])
    with pytest.warns(UserWarning) as caught:
        convolution_checks._warn_if_a_column_is_deep(material, laser, 10, 0.0, depths)
    model = str(caught[0].message)
    text = _in_our_words(STEPS["hot_swap"], model, 5.0)
    # The form asks for a length and the model counts voxels, here of 5 um
    needed = int(re.search(r"z_range >= (\d+)", model)[1])
    assert f"'Depth in which heat is followed' to {5 * needed} µm or more" in text
    assert "z_range" not in text and "voxels" not in text
    assert ("µm higher" in text) is more
    if more:
        missing = int(re.search(r"(\d+) more voxels", model)[1])
        assert f"make the block {5 * missing} µm higher" in text


def test_hot_swap_refuses_what_cannot_work():
    r = recipe(("block", {"size": [30, 24, 12], "voxel": 10.0}), ("voronoi", {}))
    s = r.add("hot_swap")
    for setting, value in [("edge", 120.0), ("layers", 9), ("solidus", 1700.0)]:
        before = s.settings[setting]
        s.settings[setting] = value
        found = [p.setting for p in checks.look(r) if p.level == "error"]
        assert found == [setting]
        s.settings[setting] = before
    assert not [p for p in checks.look(r) if p.level == "error"]


@pytest.mark.parametrize("thickness, fits", [(32.5, False), (95 / 3, True)])
def test_the_first_layer_of_hot_swap_has_to_reach_the_lowest_points(thickness, fits):
    """They are 95 um below the top of a block that is 20 points of 5 um high."""
    r = recipe(("block", {"size": [50, 40, 20], "voxel": 5.0}), ("voronoi", {}))
    r.add("hot_swap").settings.update(layers=4, thickness=thickness)
    found = [p.setting for p in checks.look(r) if p.level == "error"]
    assert found == ([] if fits else ["layers"])
    # As the check says, so it is in the run
    names = {}
    script = r.script().split("material = material.run(")[0]
    exec(script, names)  # noqa: S102
    heights = names["path"].start_positions[:, 2]
    lowest = names["material"].extract("z").min()
    assert (heights.min() >= lowest - 1e-12) == fits


@pytest.mark.parametrize(
    "value, as_text, as_short",
    [
        (9999.4, "9999 MPa", "9999"),
        (9999.5, "10 000 MPa", "10000"),
        (9999.7, "10 000 MPa", "10000"),
        (-9999.7, "-10 000 MPa", "-10000"),
        (10000.2, "10 000 MPa", "10000"),
        (999.96, "1000 MPa", "1000"),
        (1234.5678, "1235 MPa", "1235"),
        (0.0012345, "0.001234 MPa", "0.001234"),
    ],
)
def test_a_number_that_rounds_to_ten_thousand_is_shown_without_an_exponent(
    value, as_text, as_short
):
    assert units.text(value, "MPa") == as_text
    assert units.short(value) == as_short


HUGE = "1" + "0" * 400  # a whole number that no float can hold


@pytest.mark.parametrize(
    "settings, label",
    [
        ('{"size": [16, 16, %s]}' % HUGE, "Voxels in x, y, z"),
        ('{"voxel": [%s, "um"]}' % HUGE, None),  # in the unit of the setting
        ('{"voxel": [%s, "mm"]}' % HUGE, None),  # in another unit
        ('{"voxel": [-%s, "mm"]}' % HUGE, None),
    ],
    ids=["whole numbers", "own unit", "other unit", "negative"],
)
def test_a_number_too_long_for_a_float_is_refused_in_plain_words(
    tmp_path, settings, label
):
    text = (
        '{"format": "materialite recipe", "version": 1, "name": "big", "steps": '
        '[{"step": "block", "settings": %s}]}' % settings
    )
    (tmp_path / "big.json").write_text(text)

    with pytest.raises(RecipeError, match="a finite number is expected") as refused:
        Recipe.load(tmp_path / "big.json")

    assert str(refused.value).startswith("Step 1, Block of voxels, " + (label or ""))


def test_a_number_too_long_for_a_float_is_refused_when_typed():
    with pytest.raises(ValueError, match="a finite number is expected"):
        Recipe().add("block", size=[16, 16, int(HUGE)])
