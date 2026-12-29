# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this
# file except in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from materialite import load_sheet
from materialite.properties import ORIGINS, UNITS, Curve, Record

DATA = Path(__file__).parent.parent / "materialite" / "data"
SHIPPED = sorted(p.stem for p in DATA.glob("*.json"))


class Model:
    """Keeps what it is given, as the models of the package do."""

    def __init__(self, **settings):
        self.__dict__.update(settings)


def write_sheet(folder, properties, sources=None):
    sources = sources or {
        "book": {"citation": "A. Author, A Book (2000)", "opened": True}
    }
    contents = {"material": "Testium", "sources": sources, "properties": properties}
    path = folder / "testium.json"
    path.write_text(json.dumps(contents))
    return path


@pytest.fixture
def sheet(tmp_path):
    properties = {
        "liquidus_temperature": {
            "value": 1000.0,
            "units": "K",
            "origin": "measured",
            "source": "book",
            "uncertainty": 5.0,
        },
        "thermal_conductivity": {
            "temperatures": [300.0, 500.0, 900.0],
            "values": [10.0, 20.0, 24.0],
            "units": "W/(m K)",
            "origin": "measured",
            "source": "book",
        },
        "dendrite_growth_speed": {
            "coefficients": [0.0, 0.0, 1.0e-4],
            "argument": "undercooling",
            "valid": [0.0, 20.0],
            "units": "m/s",
            "origin": "fitted",
            "source": "book",
            "applies_to": ["SolidificationModel.tip_speed"],
        },
        "absorptivity": {
            "value": 0.5,
            "units": "-",
            "origin": "placeholder",
            "note": "Nobody measured it.",
        },
    }
    return load_sheet(write_sheet(tmp_path, properties))


@pytest.mark.parametrize("name", SHIPPED)
def test_shipped_sheet_is_complete(name):
    sheet = load_sheet(name)
    assert name == sheet.material.lower()
    for label in sheet:
        record = sheet.record(label)
        assert record.origin in ORIGINS
        assert record.units == UNITS.get(label, record.units)
        if record.source is not None:
            assert record.citation
            # A value may only be in a shipped sheet if its source was read
            assert record.opened is True


def test_in718_has_its_melting_range_and_growth_law():
    in718 = load_sheet("IN718")
    assert in718["solidus_temperature"] < in718["liquidus_temperature"] == 1609.0
    speed = in718.law("dendrite_growth_speed")
    undercoolings = np.array([0.0, 10.0, 30.0])
    expected = (
        1.77e-5 * undercoolings
        + 1.58e-5 * undercoolings**2
        + 2.29e-6 * undercoolings**3
    )
    np.testing.assert_allclose(speed(undercoolings), expected)
    assert np.all(np.diff(speed(np.linspace(0.0, 200.0, 50))) > 0.0)
    assert in718.record("coarsening_K_0").origin == "assumed"
    assert in718.record("coarsening_K_0").citation is None
    activation_energy = in718.record("coarsening_activation_energy")
    assert activation_energy.origin == "assumed"
    assert "Wei" in activation_energy.citation


def test_sheet_is_found_whatever_the_case_and_missing_one_is_named():
    assert load_sheet("in718").material == "IN718"
    with pytest.raises(FileNotFoundError, match="IN718"):
        load_sheet("unobtainium")


def test_constant_is_a_plain_float(sheet):
    assert type(sheet["liquidus_temperature"]) is float
    assert sheet.record("liquidus_temperature").uncertainty == 5.0
    with pytest.raises(ValueError, match="depends on temperature"):
        sheet["thermal_conductivity"]
    with pytest.raises(KeyError, match="has no 'viscosity'"):
        sheet["viscosity"]


def test_table_is_interpolated(sheet):
    assert sheet.at("thermal_conductivity", 400.0) == pytest.approx(15.0)
    np.testing.assert_allclose(
        sheet.at("thermal_conductivity", np.array([300.0, 700.0])), [10.0, 22.0]
    )


def test_mean_is_exact_for_tables_and_polynomials(sheet):
    # Areas under the two straight pieces, over the whole range
    expected = (15.0 * 200.0 + 22.0 * 400.0) / 600.0
    assert sheet.mean("thermal_conductivity", 300.0, 900.0) == pytest.approx(expected)
    assert sheet.mean("thermal_conductivity", 400.0, 400.0) == pytest.approx(15.0)
    # Mean of 1e-4 x^2 from 0 to 12 is 1e-4 * 12^2 / 3
    assert sheet.mean("dendrite_growth_speed", 0.0, 12.0) == pytest.approx(4.8e-3)
    assert sheet.mean("liquidus_temperature", 0.0, 50.0) == 1000.0


def test_outside_the_range_the_edge_value_is_held_with_a_warning(sheet):
    speed = sheet.law("dendrite_growth_speed")
    undercoolings = np.array([-1.0, 10.0, 30.0, np.nan])
    with pytest.warns(UserWarning, match="2 of 4 values outside 0 to 20 K"):
        speeds = speed(undercoolings)
    np.testing.assert_allclose(speeds, [0.0, 1.0e-2, 4.0e-2, np.nan])
    # Later ones are counted, not warned about
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert speed(25.0) == pytest.approx(4.0e-2)
    assert (speed.num_outside, speed.num_asked) == (3, 5)
    assert "3 of 5 values outside" in str(sheet.report())


def test_table_outside_the_range_warns(sheet):
    with pytest.warns(UserWarning, match="outside 300 to 900 K"):
        assert sheet.at("thermal_conductivity", 1000.0) == 24.0


def test_mean_outside_the_range_holds_the_edge(sheet):
    with pytest.warns(UserWarning, match="outside 300 to 900 K"):
        mean = sheet.mean("thermal_conductivity", 900.0, 1100.0)
    assert mean == pytest.approx(24.0)


@pytest.mark.parametrize("outside", ["error", "nan"])
def test_outside_can_stop_or_mark(outside):
    record = Record(
        "speed",
        "Testium",
        "m/s",
        "assumed",
        coefficients=(0.0, 1.0),
        valid=(0.0, 1.0),
        outside=outside,
        note="For this test.",
    )
    curve = Curve(record)
    np.testing.assert_allclose(curve(np.array([0.2, 0.4])), [0.2, 0.4])
    if outside == "error":
        with pytest.raises(ValueError, match="1 of 2 values outside 0 to 1 K"):
            curve(np.array([0.5, 2.0]))
    else:
        with pytest.warns(UserWarning, match="They are NaN"):
            np.testing.assert_allclose(curve(np.array([0.5, 2.0])), [0.5, np.nan])


def test_placeholder_warns_once_when_read(sheet):
    with pytest.warns(UserWarning, match="placeholder, not a real value. Nobody"):
        assert sheet["absorptivity"] == 0.5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sheet["absorptivity"]
    assert "absorptivity is placeholder" in str(sheet.report())


def test_replace_gives_a_new_sheet(sheet):
    changed = sheet.replace("liquidus_temperature", 990.0, note="Our own heat.")
    assert changed["liquidus_temperature"] == 990.0
    assert sheet["liquidus_temperature"] == 1000.0
    record = changed.record("liquidus_temperature")
    assert (record.origin, record.units, record.citation) == ("assumed", "K", None)
    with pytest.raises(ValueError, match="needs a note"):
        sheet.replace("liquidus_temperature", 990.0, note="")


def test_report_says_what_was_read_and_where_it_went(sheet):
    assert sheet.report().rows == []
    speed = sheet.law("dendrite_growth_speed")
    conductivity = sheet.mean("thermal_conductivity", 300.0, 900.0)
    model = Model(
        liquidus_temperature=sheet["liquidus_temperature"],
        properties={"conductivity": conductivity, "diffusivity": 5.0e-6},
        tip_speed=speed,
        scaled=1.1 * sheet["liquidus_temperature"],
        progress_bar=True,
    )
    report = sheet.report(model)
    rows = {row["name"]: row for row in report.rows}
    assert rows["liquidus_temperature"]["used_as"] == ["Model.liquidus_temperature"]
    assert rows["liquidus_temperature"]["uncertainty"] == "5 K"
    assert rows["thermal_conductivity"]["used_as"] == [
        "Model.properties['conductivity']"
    ]
    assert rows["thermal_conductivity"]["how"] == "mean 300 to 900 K"
    assert rows["dendrite_growth_speed"]["used_as"] == ["Model.tip_speed"]
    assert rows["dendrite_growth_speed"]["source"] == "A. Author, A Book (2000)"
    # Numbers that did not come from the sheet, or were changed on the way
    assert report.no_record == [
        ("Model.properties['diffusivity']", 5.0e-6),
        ("Model.scaled", pytest.approx(1100.0)),
    ]
    assert any(
        "is for SolidificationModel.tip_speed, and is used in Model" in n
        for n in report.notes
    )
    text = str(report)
    assert "Values read from the sheet of Testium" in text
    assert "book: A. Author, A Book (2000)" in text


def test_report_marks_a_source_that_was_not_opened(tmp_path):
    properties = {
        "density": {
            "value": 1.0,
            "units": "kg/m3",
            "origin": "measured",
            "source": "book",
        }
    }
    sources = {"book": {"citation": "A. Author, A Book (2000)", "opened": False}}
    sheet = load_sheet(write_sheet(tmp_path, properties, sources))
    sheet["density"]
    assert "A Book (2000) (not opened)" in str(sheet.report())


@pytest.mark.parametrize(
    "change, message",
    [
        ({"units": "W/(m K)"}, "must be in 'K'"),
        ({"units": ""}, "has no units"),
        ({"origin": "guessed"}, "must be one of"),
        ({"source": None}, "needs a source"),
        ({"source": "paper"}, "needs a source"),
        ({"origin": "assumed", "source": None}, "needs a note"),
        ({"origin": "fitted"}, "applies_to must name the model"),
        ({"values": [1.0, 2.0]}, "exactly one of"),
        ({"value": None}, "exactly one of"),
        ({"valid": [5.0, 1.0]}, "valid as"),
        ({"outside": "ignore"}, "must be one of"),
        ({"colour": "red"}, "unknown entries"),
        (
            {"value": None, "temperatures": [1.0, 2.0], "values": [1.0]},
            "as many temperatures",
        ),
        ({"value": None, "temperatures": [2.0, 1.0], "values": [1.0, 2.0]}, "increase"),
    ],
)
def test_incomplete_record_is_refused(tmp_path, change, message):
    entry = {"value": 1000.0, "units": "K", "origin": "measured", "source": "book"}
    entry = {k: v for k, v in (entry | change).items() if v is not None}
    with pytest.raises(ValueError, match=message):
        load_sheet(write_sheet(tmp_path, {"liquidus_temperature": entry}))


def test_curve_takes_cupy_arrays(sheet):
    cupy = pytest.importorskip("cupy")
    undercoolings = cupy.asarray([5.0, 10.0, 30.0])
    with pytest.warns(UserWarning, match="1 of 3 values outside"):
        speeds = sheet.law("dendrite_growth_speed")(undercoolings)
    np.testing.assert_allclose(cupy.asnumpy(speeds), [2.5e-3, 1.0e-2, 4.0e-2])
    temperatures = cupy.asarray([400.0, 700.0])
    np.testing.assert_allclose(
        cupy.asnumpy(sheet.at("thermal_conductivity", temperatures)), [15.0, 22.0]
    )
    # A constant is a plain float, which CuPy takes where it refuses a float subclass
    assert float((temperatures * sheet["liquidus_temperature"])[0]) == 4.0e5
