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
import subprocess
import sys

import pytest

from materialite.shop_floor import checks, signatures, units
from materialite.shop_floor.recipe import Recipe, RecipeError
from materialite.shop_floor.registry import LEFT_OUT, STEPS, split
from materialite.shop_floor.templates import TEMPLATES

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


def test_everything_public_is_registered_or_left_out_with_a_reason():
    public = signatures.public_names()
    covered = {name for s in STEPS.values() for name in s.covers}
    known = covered | set(LEFT_OUT)
    missing = sorted(public - known)
    assert missing == []
    assert sorted((covered | set(LEFT_OUT)) - public) == []
    assert all(LEFT_OUT.values()) and not covered & set(LEFT_OUT)


def test_public_names_are_found():
    names = signatures.public_names()
    assert {"Material.run", "import_dream3d", "hot_swap.HotSwap"} <= names


# --------------------------------------------------------------------------------------------- units


def test_units():
    assert units.convert(5.0, "um", "m") == 5e-6
    assert units.convert(1000.0, "mm/s", "m/s") == 1.0
    assert units.convert(0.0, "degC", "K") == 273.15
    assert units.text(434.14, "MPa") == "434.1 MPa"
    assert units.plain(2_000_000) == "2 000 000"
    assert units.plain(5e-6) == "5e-06"


# --------------------------------------------------------------------------------------------- files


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
