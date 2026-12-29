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
    assert np.all(np.diff(speed(np.linspace(0.0, 33.0, 50))) > 0.0)
    # Beyond the range that the paper plots, the speed is held and a warning says so
    with pytest.warns(UserWarning, match="outside 0 to 33 K"):
        assert speed(200.0) == speed(33.0)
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


def test_report_says_what_was_read_and_what_equals_it(sheet):
    assert sheet.report().rows == []
    speed = sheet.law("dendrite_growth_speed")
    conductivity = sheet.mean("thermal_conductivity", 300.0, 900.0)
    model = Model(
        liquidus_temperature=sheet["liquidus_temperature"],
        properties={"conductivity": conductivity, "diffusivity": 5.0e-6},
        tip_speed=speed,
        scaled=1.1 * sheet["liquidus_temperature"],
        progress_bar=True,
        label="grain",
    )
    report = sheet.report(model)
    rows = {row["name"]: row for row in report.rows}
    assert rows["liquidus_temperature"]["equal_to"] == ["Model.liquidus_temperature"]
    assert rows["liquidus_temperature"]["uncertainty"] == "5 K"
    assert rows["thermal_conductivity"]["equal_to"] == [
        "Model.properties['conductivity']"
    ]
    assert rows["thermal_conductivity"]["how"] == "mean 300 to 900 K"
    assert rows["dendrite_growth_speed"]["equal_to"] == ["Model.tip_speed"]
    assert rows["dendrite_growth_speed"]["source"] == "A. Author, A Book (2000)"
    # Numbers that did not come from the sheet, or were changed on the way
    assert report.no_record == [
        ("Model.properties['diffusivity']", 5.0e-6),
        ("Model.scaled", pytest.approx(1100.0)),
    ]
    assert report.not_checked == []
    note = "is for SolidificationModel.tip_speed, and a setting of Model is equal to it"
    assert any(note in n for n in report.notes)
    text = str(report)
    assert "Values read from the sheet of Testium" in text
    assert "equal to" in text and "used as" not in text
    assert "book: A. Author, A Book (2000)" in text


def test_report_lists_what_it_cannot_check(sheet):
    liquidus = sheet["liquidus_temperature"]

    class Slotted:
        __slots__ = ("liquidus_temperature", "unset")

        def __init__(self):
            self.liquidus_temperature = liquidus

    model = Model(
        in_list=[liquidus, 3.0],
        in_nested_dict={"thermal": {"liquidus": liquidus}},
        in_tuple=(2.0,),
        array=np.array([liquidus]),
        sub_model=Model(liquidus_temperature=liquidus),
        function=lambda undercooling: liquidus * undercooling,
        nothing=None,
    )
    report = sheet.report(model, Slotted())
    assert report.rows[0]["equal_to"] == [
        "Model.in_list[0]",
        "Model.in_nested_dict['thermal']['liquidus']",
        "Slotted.liquidus_temperature",
    ]
    assert report.no_record == [("Model.in_list[1]", 3.0), ("Model.in_tuple[0]", 2.0)]
    assert report.not_checked == [
        ("Model.array", "ndarray"),
        ("Model.sub_model", "Model"),
        ("Model.function", "function"),
    ]
    text = str(report)
    assert "Not checked (not plain numbers)" in text
    assert "Model.sub_model: Model" in text


def test_report_flags_a_setting_equal_to_two_values_and_does_not_claim_use(tmp_path):
    properties = {
        name: {"value": 435.0, "units": units, "origin": "measured", "source": "book"}
        for name, units in [("specific_heat", "J/(kg K)"), ("laser_power", "W")]
    }
    sheet = load_sheet(write_sheet(tmp_path, properties))
    sheet["specific_heat"]
    report = sheet.report(Model(power=435.0))
    # Equal by chance: the report says equal, not used
    assert report.rows[0]["equal_to"] == ["Model.power"]
    assert not any("more than one" in n for n in report.notes)
    sheet["laser_power"]
    report = sheet.report(Model(power=435.0))
    assert any(
        "Model.power is equal to more than one value read: specific_heat, laser_power"
        in n
        for n in report.notes
    )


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
        ({"source": "paper"}, "does not list"),
        ({"origin": "assumed", "note": "Why.", "source": "paper"}, "does not list"),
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


def test_every_value_of_the_in718_sheet_is_pinned():
    in718 = load_sheet("IN718")
    constants = {
        "liquidus_temperature": (1609.0, "K"),
        "solidus_temperature": (1533.0, "K"),
        "heat_of_fusion": (210000.0, "J/kg"),
        "density": (8190.0, "kg/m3"),
        "specific_heat": (435.0, "J/(kg K)"),
        "liquid_specific_heat": (720.0, "J/(kg K)"),
        "liquid_thermal_conductivity": (29.6, "W/(m K)"),
        "coarsening_activation_energy": (285000.0, "J/mol"),
        "coarsening_K_0": (0.2994, "m2/s"),
        "coarsening_K_MC": (0.27695, "-"),
    }
    assert set(in718) == set(constants) | {"dendrite_growth_speed"}
    for name, (value, units) in constants.items():
        record = in718.record(name)
        assert (record.value, record.units) == (value, units), name
    growth = in718.record("dendrite_growth_speed")
    assert growth.coefficients == (0.0, 1.77e-5, 1.58e-5, 2.29e-6)
    assert (growth.valid, growth.units, growth.argument) == (
        (0.0, 33.0),
        "m/s",
        "undercooling",
    )
    assert in718.record("liquid_thermal_conductivity").valid == (1609.0, 1873.0)
    origins = {name: in718.record(name).origin for name in in718}
    assert origins.pop("dendrite_growth_speed") == "calculated"
    assert {n for n, o in origins.items() if o == "assumed"} == {
        "coarsening_activation_energy",
        "coarsening_K_0",
        "coarsening_K_MC",
    }
    assert set(origins.values()) == {"assumed", "recommended"}
    sources = {name: in718.record(name).source for name in in718}
    assert sources["coarsening_activation_energy"] == "wei2019"
    assert sources["coarsening_K_0"] is None and sources["coarsening_K_MC"] is None
    assert sources["dendrite_growth_speed"] == "lian2019"
    assert {
        s for n, s in sources.items() if not n.startswith(("coarsening", "dendrite"))
    } == {"valencia2008"}


def test_edges_of_the_range_are_inside(sheet):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        speed = sheet.law("dendrite_growth_speed")
        np.testing.assert_allclose(speed(np.array([0.0, 20.0])), [0.0, 4.0e-2])
        assert sheet.at("thermal_conductivity", 300.0) == 10.0
        assert sheet.at("thermal_conductivity", 900.0) == 24.0
        assert sheet.mean("thermal_conductivity", 300.0, 900.0) > 0.0
    assert speed.num_outside == 0


def test_mean_refuses_reversed_limits(sheet):
    with pytest.raises(ValueError, match="Give the lower end first"):
        sheet.mean("thermal_conductivity", 900.0, 300.0)


def test_mean_inside_part_of_a_table(sheet):
    # From 400 to 700 K: 15 to 20 over 100 K, then 20 to 22 over 200 K
    expected = (17.5 * 100.0 + 21.0 * 200.0) / 300.0
    assert sheet.mean("thermal_conductivity", 400.0, 700.0) == pytest.approx(expected)


def test_at_takes_lists_and_gives_arrays(sheet):
    result = sheet.at("thermal_conductivity", [400.0, 700.0])
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, [15.0, 22.0])


def make_nan_sheet(tmp_path, outside):
    properties = {
        "k": {
            "temperatures": [300.0, 500.0],
            "values": [10.0, 20.0],
            "units": "W/(m K)",
            "origin": "measured",
            "source": "book",
            "outside": outside,
        }
    }
    return load_sheet(write_sheet(tmp_path, properties))


def test_outside_nan_gives_nan_for_one_number_arrays_and_means(tmp_path):
    sheet = make_nan_sheet(tmp_path, "nan")
    with pytest.warns(UserWarning, match="They are NaN"):
        assert np.isnan(sheet.at("k", 3.0))
    np.testing.assert_allclose(sheet.at("k", [400.0, 600.0]), [15.0, np.nan])
    assert np.isnan(sheet.mean("k", 400.0, 600.0))
    assert np.isnan(sheet.mean("k", 600.0, 600.0))
    assert sheet.mean("k", 300.0, 500.0) == pytest.approx(15.0)
    text = str(sheet.report())
    assert "at 3 K, NaN" in text and "mean 400 to 600 K, NaN" in text
    # Never more outside than asked
    curve = sheet._curves["k"]
    assert (curve.num_outside, curve.num_asked) == (4, 6)


def test_outside_error_stops_at_and_mean(tmp_path):
    sheet = make_nan_sheet(tmp_path, "error")
    with pytest.raises(ValueError, match="1 of 1 values outside 300 to 500 K"):
        sheet.at("k", 600.0)
    with pytest.raises(ValueError, match="outside 300 to 500 K"):
        sheet.mean("k", 400.0, 600.0)


def test_report_marks_values_held_at_the_edge(sheet):
    with pytest.warns(UserWarning):
        sheet.at("thermal_conductivity", 1000.0)
        sheet.mean("thermal_conductivity", 800.0, 1000.0)
    sheet.at("thermal_conductivity", 400.0)
    hows = [row["how"] for row in sheet.report().rows]
    assert hows == [
        "at 1000 K, held at the edge",
        "mean 800 to 1000 K, held at the edge",
        "at 400 K",
    ]
    assert "2 of 3 values outside 300 to 900 K" in str(sheet.report())


def test_replace_takes_a_citation_and_units(sheet):
    changed = sheet.replace(
        "liquidus_temperature",
        995.0,
        origin="measured",
        citation="Our lab, heat 7 (2026)",
    )
    record = changed.record("liquidus_temperature")
    assert (record.origin, record.citation, record.opened) == (
        "measured",
        "Our lab, heat 7 (2026)",
        True,
    )
    changed["liquidus_temperature"]
    assert "Our lab, heat 7 (2026)" in str(changed.report())
    with pytest.raises(ValueError, match="needs a source"):
        sheet.replace("liquidus_temperature", 995.0, origin="measured")
    new = sheet.replace("viscosity", 5.0e-3, note="A guess.", units="Pa s")
    assert new.record("viscosity").units == "Pa s"
    with pytest.raises(ValueError, match="must be in 'K'"):
        sheet.replace("liquidus_temperature", 995.0, note="A guess.", units="C")
    with pytest.raises(ValueError, match="needs a number"):
        sheet.replace("liquidus_temperature", "995", note="A guess.")


def test_relative_uncertainty_is_shown_in_percent(tmp_path):
    properties = {
        "density": {
            "value": 8000.0,
            "units": "kg/m3",
            "origin": "measured",
            "source": "book",
            "relative_uncertainty": 0.02,
        }
    }
    sheet = load_sheet(write_sheet(tmp_path, properties))
    sheet["density"]
    assert sheet.report().rows[0]["uncertainty"] == "2 %"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"value": float("nan")}, "needs a number as its value"),
        ({"value": "1609"}, "needs a number as its value"),
        ({"value": True}, "needs a number as its value"),
        ({"value": None, "coefficients": []}, "list of numbers for coefficients"),
        (
            {"value": None, "coefficients": [1.0, "a"]},
            "list of numbers for coefficients",
        ),
        ({"valid": ["a", "b"]}, "list of numbers for valid"),
        ({"valid": 5.0}, "list of numbers for valid"),
        ({"uncertainty": -1.0}, "not negative for uncertainty"),
        ({"relative_uncertainty": "5 %"}, "not negative for relative_uncertainty"),
        ({"note": 5}, "needs text for note"),
        ({"applies_to": "SolidificationModel"}, "list of names for applies_to"),
        ({"temperatures": [1.0, 2.0]}, "needs values for them"),
        (
            {"value": None, "temperatures": [1.0, float("inf")], "values": [1.0, 2.0]},
            "list of numbers for temperatures",
        ),
    ],
)
def test_bad_numbers_are_refused(tmp_path, change, message):
    entry = {"value": 1000.0, "units": "K", "origin": "measured", "source": "book"}
    entry = {k: v for k, v in (entry | change).items() if v is not None or k == "value"}
    if entry["value"] is None:
        del entry["value"]
    with pytest.raises(ValueError, match=message):
        load_sheet(write_sheet(tmp_path, {"liquidus_temperature": entry}))


@pytest.mark.parametrize(
    "contents, message",
    [
        ({"properties": {}}, "needs a 'material'"),
        ({"material": "Testium"}, "needs 'properties'"),
        ({"material": "Testium", "properties": []}, "needs 'properties'"),
        (
            {"material": "Testium", "properties": {"density": 8000.0}},
            "must be a record",
        ),
        (
            {
                "material": "Testium",
                "properties": {},
                "sources": {"book": {"opened": True}},
            },
            "needs a citation",
        ),
        ([1, 2], "needs a 'material'"),
    ],
)
def test_incomplete_sheet_is_refused(tmp_path, contents, message):
    path = tmp_path / "testium.json"
    path.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match=message):
        load_sheet(path)


def test_reads_that_look_alike_are_all_kept(sheet, tmp_path):
    first = sheet.at("thermal_conductivity", 400.00001)
    second = sheet.at("thermal_conductivity", 400.00002)
    assert first != second
    sheet.at("thermal_conductivity", 400.00002)
    report = sheet.report(Model(conductivity=second))
    assert [row["value"] for row in report.rows] == [first, second]
    assert report.rows[1]["equal_to"] == ["Model.conductivity"]
    assert report.no_record == []
    # A NaN is one read, however often it is asked
    nan_sheet = make_nan_sheet(tmp_path, "nan")
    with pytest.warns(UserWarning):
        nan_sheet.at("k", 600.0)
    nan_sheet.at("k", 600.0)
    assert len(nan_sheet.report().rows) == 1


def test_mean_of_a_polynomial_across_the_edge_of_its_range(sheet):
    # 1e-4 x^2 from 10 to 20, then held at 0.04 from 20 to 30
    expected = (1.0e-4 * (20.0**3 - 10.0**3) / 3.0 + 0.04 * 10.0) / 20.0
    with pytest.warns(UserWarning, match="outside 0 to 20 K"):
        mean = sheet.mean("dendrite_growth_speed", 10.0, 30.0)
    assert mean == pytest.approx(expected, rel=1.0e-12)


def test_report_prints_the_notes_of_what_was_read():
    in718 = load_sheet("IN718")
    in718["liquidus_temperature"]
    text = str(in718.report())
    assert "liquidus_temperature: Not checked against the printed table." in text


def test_replace_takes_fitted_values_and_numpy_numbers(sheet):
    changed = sheet.replace(
        "liquidus_temperature",
        np.float32(990.0),
        origin="fitted",
        citation="Our lab, heat 7 (2026)",
        applies_to=["SolidificationConditions"],
    )
    assert type(changed["liquidus_temperature"]) is float
    assert changed.record("liquidus_temperature").applies_to == (
        "SolidificationConditions",
    )
    assert (
        sheet.replace("liquidus_temperature", np.int64(990), note="A guess.")[
            "liquidus_temperature"
        ]
        == 990.0
    )
    with pytest.raises(ValueError, match="applies_to must name"):
        sheet.replace(
            "liquidus_temperature", 990.0, origin="fitted", citation="A paper"
        )


def test_report_does_not_look_into_long_lists_or_loops(sheet):
    liquidus = sheet["liquidus_temperature"]
    loop = {"liquidus": liquidus}
    loop["itself"] = loop
    model = Model(history=[liquidus] * 5000, loop=loop, short=[liquidus])
    report = sheet.report(model)
    assert report.rows[0]["equal_to"] == ["Model.loop['liquidus']", "Model.short[0]"]
    assert report.not_checked == [
        ("Model.history", "list of 5000"),
        ("Model.loop['itself']", "dict that contains itself"),
    ]
    assert len(str(report).splitlines()) < 30
