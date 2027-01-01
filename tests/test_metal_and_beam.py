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

import inspect
import pickle
import sys
import warnings
from dataclasses import replace

import numpy as np
import pytest
from cupy_stand_in import load_gpu_model
from materialite.core_sample import ThermalMap
from materialite.hot_swap import (
    ConvolutionTemperature,
    FiniteDifferenceTemperature,
    HotSwap,
    RodgersSolidification,
)
from materialite.models import Beam, BeamShape, LaserPath, Metal, RosenthalTemperature
from materialite.models.convolution_model import ConvolutionModel

from materialite import Material, load_sheet

METAL = Metal(
    conductivity=26.0,
    volumetric_specific_heat=5.6e6,
    liquidus_temperature=1609.0,
    solidus_temperature=1533.0,
    heat_of_fusion=1.7e9,
)
BEAM = Beam(absorptivity=0.4, radius=80e-6, depth=60e-6)
PATH = LaserPath.single_line_scan(
    [1e-4, 2.5e-4, 1.6e-4], [6e-4, 2.5e-4, 1.6e-4], 1.0, 200.0
)
SHAPE = BeamShape.flat_top(80e-6)
FEW = dict(plate_margin=0.0, plate_thickness=1e-3, end_time=0.002)


def make_block():
    return Material([14, 10, 4], origin=[25e-6, 25e-6, 20e-6], spacing=[5e-5, 5e-5, 4e-5])


def test_rosenthal_is_the_same_as_with_its_own_arguments():
    old = RosenthalTemperature(
        PATH, 1e-5, conductivity=26.0, diffusivity=26.0 / 5.6e6, absorptivity=0.4
    )
    new = RosenthalTemperature(PATH, 1e-5, metal=METAL, beam=BEAM)
    assert vars(old) == vars(new)
    pairs = zip(old.get_temperatures(make_block()), new.get_temperatures(make_block()))
    for (_, a), (_, b) in pairs:
        np.testing.assert_array_equal(a, b)


def test_thermal_map_is_the_same_as_with_its_own_arguments():
    old = ThermalMap(PATH, 1609.0, 26.0, 5.6e6, 0.4, 80e-6, 60e-6, **FEW)
    new = ThermalMap(PATH, metal=METAL, beam=BEAM, **FEW)
    assert vars(old) == vars(new)
    old, new = make_block().run(old), make_block().run(new)
    assert np.any(old.extract("melt_count") > 0)
    for name in ("melt_count", "last_cooling_rate", "front_speed", "preheat"):
        np.testing.assert_array_equal(old.extract(name), new.extract(name))


def test_finite_differences_are_the_same_as_with_their_own_arguments():
    beam = replace(BEAM, column_share=0.6)
    old = FiniteDifferenceTemperature(
        PATH, 1e-5, 80e-6, 60e-6, 26.0, 5.6e6, 0.4, 300.0, 1.7e9, 1533.0, 1609.0,
        column_share=0.6,
    )  # fmt: skip
    new = FiniteDifferenceTemperature(PATH, 1e-5, metal=METAL, beam=beam)
    assert vars(old) == vars(new)
    beam = Beam(absorptivity=0.4, shape=SHAPE)
    new = FiniteDifferenceTemperature(PATH, 1e-5, metal=METAL, beam=beam)
    assert new.beam_shape is SHAPE and new.beam_radius == SHAPE.radius


def test_finite_differences_need_to_know_the_latent_heat():
    metal = replace(METAL, heat_of_fusion=None)
    with pytest.raises(ValueError, match="give it a heat_of_fusion of 0"):
        FiniteDifferenceTemperature(PATH, 1e-5, metal=metal, beam=BEAM)
    metal = replace(METAL, heat_of_fusion=0.0, solidus_temperature=None)
    source = FiniteDifferenceTemperature(PATH, 1e-5, metal=metal, beam=BEAM)
    assert source.heat_of_fusion == 0.0


def test_every_setting_of_a_beam_arrives():
    beam = Beam(absorptivity=0.4, shape=SHAPE)
    model = ThermalMap(PATH, metal=METAL, beam=beam)
    assert model.beam_shape is SHAPE and model.beam_radius == SHAPE.radius
    model = ThermalMap(PATH, metal=METAL, beam=replace(BEAM, column_share=0.6))
    assert model.column_share == 0.6


def test_a_metal_or_a_beam_can_come_alone():
    source = RosenthalTemperature(PATH, 1e-5, metal=METAL, absorptivity=0.3)
    assert (source.conductivity, source.absorptivity) == (26.0, 0.3)
    source = RosenthalTemperature(PATH, 1e-5, beam=BEAM)
    assert (source.conductivity, source.absorptivity) == (10.0, 0.4)
    # What nobody gives is still missed
    with pytest.raises(TypeError, match="liquidus_temperature"):
        ThermalMap(PATH, beam=BEAM)


def test_the_arguments_can_be_looked_up():
    names = list(inspect.signature(ThermalMap).parameters)
    assert names[:2] == ["laser_path", "liquidus_temperature"]
    assert names[-2:] == ["metal", "beam"]


def test_a_value_given_twice_is_an_error():
    # Also when it is the default, or given by its place
    with pytest.raises(ValueError, match="either a metal or conductivity, not both"):
        RosenthalTemperature(PATH, 1e-5, conductivity=10.0, metal=METAL)
    with pytest.raises(ValueError, match="either a metal or liquidus_temperature, not"):
        ThermalMap(PATH, 1609.0, metal=METAL, beam=BEAM)
    with pytest.raises(ValueError, match="either a beam or column_share, not both"):
        ThermalMap(PATH, metal=METAL, beam=BEAM, column_share=0.5)


def test_the_wrong_thing_is_an_error():
    with pytest.raises(ValueError, match="The metal must be a Metal"):
        RosenthalTemperature(PATH, 1e-5, metal=load_sheet("IN718"))
    with pytest.raises(ValueError, match="The beam must be a Beam"):
        ThermalMap(PATH, metal=METAL, beam=80e-6)
    for beam in (Beam(0.4, shape=SHAPE), Beam(0.4, 4e-5, column_share=0.5)):
        with pytest.raises(ValueError, match="RosenthalTemperature cannot use the"):
            RosenthalTemperature(PATH, 1e-5, beam=beam)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"conductivity": 0.0}, "conductivity"),
        ({"liquidus_temperature": np.nan}, "liquidus_temperature"),
        ({"solidus_temperature": 1700.0}, "solidus_temperature"),
        ({"heat_of_fusion": -1.0}, "heat_of_fusion"),
        ({"heat_of_fusion": 210000.0}, r"J/m\^3.*looks like one in J/kg"),
        ({"volumetric_specific_heat": 635.0}, r"m\^3 K.*looks like one in J/\(kg K\)"),
    ],
)
def test_a_metal_that_cannot_be_is_an_error(changes, message):
    with pytest.raises(ValueError, match=message):
        replace(METAL, **changes)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"absorptivity": 40.0}, "fraction"),
        ({"radius": 0.0}, "radius"),
        ({"radius": 40.0}, "in m"),
        ({"depth": -1e-6}, "depth"),
        ({"shape": SHAPE}, "either a radius or a shape"),
        ({"radius": None, "shape": "ring"}, "BeamShape"),
        ({"column_share": 60.0}, "column_share"),
    ],
)
def test_a_beam_that_cannot_be_is_an_error(changes, message):
    with pytest.raises(ValueError, match=message):
        replace(BEAM, **changes)


def test_a_property_that_is_no_number_is_an_error():
    with pytest.raises(TypeError, match="conductivity must be one number, not a function"):
        replace(METAL, conductivity=lambda temperature: 10.0 + 0.01 * temperature)
    with pytest.raises(TypeError, match="heat_of_fusion must be one number"):
        replace(METAL, heat_of_fusion="210000")
    with pytest.raises(TypeError, match="absorptivity must be one number"):
        Beam(None)
    # Those of NumPy are numbers
    replace(METAL, conductivity=np.float32(26.0), liquidus_temperature=np.int64(1609))


def test_beams_with_equal_shapes_are_equal():
    first, second = [Beam(0.4, shape=BeamShape.ring(3e-5, 5e-5)) for _ in range(2)]
    assert first == second and hash(first) == hash(second)
    assert pickle.loads(pickle.dumps(first)) == first
    others = [
        BeamShape.flat_top(5e-5), BeamShape.ring(3e-5, 6e-5), BeamShape.ring(4e-5, 5e-5)
    ]  # fmt: skip
    assert all(first.shape != other for other in others)
    assert first.shape != "ring"
    assert "BeamShape with a radius of 50 um" in repr(
        Beam(0.4, shape=BeamShape.flat_top(5e-5))
    )


def test_the_least_heats_of_real_metals_pass():
    # Cesium: 240 J/(kg K), 15.7 kJ/kg and 1930 kg/m^3
    Metal(36.0, 1930.0 * 240.0, 301.6, heat_of_fusion=1930.0 * 15.7e3)
    assert replace(METAL, heat_of_fusion=0.0).heat_of_fusion == 0.0


def warned_here(caught):
    assert [w.filename for w in caught] == [__file__] * len(caught)
    return [str(w.message) for w in caught]


def test_a_heat_per_kg_in_the_own_arguments_gives_a_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ThermalMap(PATH, 1609.0, 26.0, 635.0, 0.4, 80e-6)
        FiniteDifferenceTemperature(
            PATH, 1e-5, 80e-6, 60e-6, 26.0, 635.0, 0.4, 300.0, 210000.0, 1533.0, 1609.0
        )
        FiniteDifferenceTemperature(PATH, 1e-5, 80e-6)
    units = [message.split("looks like one in ")[1] for message in warned_here(caught)]
    assert [unit[:6] for unit in units] == ["J/(kg ", "J/(kg ", "J/kg. "]


def test_the_column_warning_of_a_shape_names_the_line_of_the_user():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        beam = Beam(0.4, shape=SHAPE, column_share=0.5)
        ThermalMap(PATH, metal=METAL, beam=beam)
        FiniteDifferenceTemperature(PATH, 1e-5, metal=METAL, beam=beam)
    messages = warned_here(caught)
    assert ["round Gaussian beams only" in message for message in messages] == [True] * 2


@pytest.mark.parametrize("fusion, warns", [(210000.0, True), (1.7e9, False), (0.0, False)])
def test_convolution_source_warns_of_a_latent_heat_per_kg(fusion, warns):
    # The model says so when it is made, and the source does not say it again
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = ConvolutionModel(
            z_range=5,
            thermophysical_props={
                "thermal_diffusivity": 5e-6,
                "melt_temperature": 1609.0,
                "volumetric_specific_heat": 5.2e6,
                "power_absorptivity": 0.4,
            },
            enthalpy_props={
                "vapor_temperature": 3200.0,
                "heat_of_fusion": fusion,
                "heat_of_vapor": 4.0e10,
                "melt_range": 70.0,
                "vapor_range": 10.0,
            },
        )
        ConvolutionTemperature(model, laser=None)
    assert ["looks like one in J/kg" in m for m in warned_here(caught)] == [True] * warns


def test_a_sheet_gives_its_metal_per_volume():
    sheet = load_sheet("IN718")
    metal = sheet.metal(at=1350)
    density = sheet["density"]
    assert metal == Metal(
        conductivity=sheet.at("thermal_conductivity", 1350),
        volumetric_specific_heat=sheet.at("specific_heat", 1350) * density,
        liquidus_temperature=1609.0,
        solidus_temperature=1533.0,
        heat_of_fusion=210000.0 * density,
    )
    with pytest.warns(UserWarning, match="outside"):
        load_sheet("IN718").metal(at=1500)


def test_a_report_finds_what_the_metal_of_a_sheet_worked_out():
    sheet = load_sheet("IN718")
    metal = sheet.metal(at=1350)
    source = RosenthalTemperature(PATH, 1e-5, metal=metal, beam=BEAM)
    report = sheet.report(source, ThermalMap(PATH, metal=metal, beam=BEAM))
    found = {(row["units"], place) for row in report.rows for place in row["equal_to"]}
    assert found == {
        ("W/(m K)", "RosenthalTemperature.conductivity"),
        ("W/(m K)", "ThermalMap.conductivity"),
        ("m2/s", "RosenthalTemperature.diffusivity"),
        ("J/(m3 K)", "ThermalMap.heat_capacity"),
        ("K", "ThermalMap.liquidus_temperature"),
    }
    rows = {row["name"]: row for row in report.rows}
    # What is worked out says from what, and does not borrow the errors of one part of it
    row = rows["volumetric_heat_of_fusion"]
    assert row["how"] == "heat_of_fusion times density"
    assert (row["origin"], row["uncertainty"]) == ("worked out", None)
    assert rows["heat_of_fusion"]["uncertainty"] == "20000 J/kg"
    assert rows["thermal_diffusivity"]["equal_to"] == ["RosenthalTemperature.diffusivity"]
    assert "specific_heat times density" in str(report)


def test_a_report_says_that_a_worked_out_value_was_held_at_the_edge():
    sheet = load_sheet("IN718")
    with pytest.warns(UserWarning, match="outside"):
        # Above the measured range of the specific heat, and in that of the conductivity
        sheet.metal(at=1370)
    held = {row["name"] for row in sheet.report().rows if "held at the edge" in row["how"]}
    assert held == {"specific_heat", "volumetric_specific_heat", "thermal_diffusivity"}


def test_a_sheet_without_latent_heat_gives_a_metal_without():
    sheet = load_sheet("IN718")
    names = ("solidus_temperature", "heat_of_fusion")
    for name in names:
        del sheet._records[name]
    metal = sheet.metal(at=1350)
    assert (metal.solidus_temperature, metal.heat_of_fusion) == (None, None)


SLAB = dict(dimensions=[50, 21, 20], spacing=[5e-6] * 3)
SMALL = Beam(absorptivity=0.4, radius=40e-6)


def make_slab_path(heights=(95e-6,), start_time=0.0, pause=1e-4):
    """One track on each height."""
    starts = start_time + np.arange(len(heights)) * (1.7e-4 + pause)
    return LaserPath(
        [[4e-5, 5e-5, z] for z in heights],
        [[2.1e-4, 5e-5, z] for z in heights],
        starts,
        starts + 1.7e-4,
        [150.0] * len(heights),
    )


def get_hottest(source, material):
    return np.maximum.reduce([t for _, t in source.get_temperatures(material)]).reshape(
        material.dimensions
    )


def find_edge(values):
    """How many points from the first one on are liquid, with a part of the last."""
    inside = np.flatnonzero(values >= METAL.liquidus_temperature)[-1]
    drop = values[inside] - values[inside + 1]
    return inside + (values[inside] - METAL.liquidus_temperature) / drop


@pytest.mark.parametrize(
    "fusion, share, depth",
    [(0.0, 0.0, None), (1.7e9, 0.0, None), (0.0, 0.6, None), (0.0, 0.0, 6e-5)],
)
def test_convolution_from_a_path_melts_as_the_finite_differences(fusion, share, depth):
    metal = replace(METAL, heat_of_fusion=fusion)
    # Slow enough for a keyhole where there is a column
    material = Material(dimensions=[50, 21, 40], spacing=[5e-6] * 3)
    top = 39 * 5e-6
    path = LaserPath.single_line_scan([4e-5, 5e-5, top], [2.1e-4, 5e-5, top], 1.0, 150.0)
    beam = Beam(0.4, 30e-6, depth, column_share=share)
    convolution = ConvolutionTemperature.from_path(
        path, 4e-6, metal, beam, cooling_time=1e-4
    )
    differences = FiniteDifferenceTemperature(
        path, 4e-6, metal=metal, beam=beam, cooling_time=1e-4
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours, theirs = [get_hottest(s, material)[25] for s in (convolution, differences)]
    # The surface of the convolution model is half a point above its highest points
    depths = find_edge(ours[10, ::-1]) + 0.5, find_edge(theirs[10, ::-1])
    widths = find_edge(ours[10:, -1]), find_edge(theirs[10:, -1])
    assert depths[0] == pytest.approx(depths[1], rel=0.04)
    assert widths[0] == pytest.approx(widths[1], rel=0.03)


def test_convolution_from_a_path_keeps_its_clock_and_its_layers():
    material = Material(**SLAB)
    path = make_slab_path([75e-6, 95e-6], start_time=0.5)
    source = ConvolutionTemperature.from_path(path, 1e-5, METAL, SMALL, cooling_time=2e-4)
    times, there = [], []
    for time, temperature in source.get_temperatures(material):
        times.append(time)
        there.append(np.isfinite(temperature.reshape(material.dimensions)[0, 0]).sum())
    times, there = np.array(times), np.array(there)
    assert times[0] == 0.5 and times[-1] == pytest.approx(path.end_times[-1] + 2e-4)
    assert np.all(np.diff(times) > 0) and np.diff(times).max() <= 1.001e-5
    # At 1 m/s, steps of half a point
    is_on = (times > 0.5) & (times < path.end_times[0] + 1e-12)
    np.testing.assert_allclose(np.diff(times[: is_on.sum() + 1]), 2.5e-6, rtol=1e-6)
    for time in (*path.start_times, *path.end_times):
        assert np.abs(times - time).min() < 1e-12
    # As in the other sources, the points at the height of the laser are there
    np.testing.assert_array_equal(
        there, np.where(times > path.start_times[1] + 1e-12, 20, 16)
    )


@pytest.mark.parametrize("radius, depth", [(1e-5, 2e-5), (2e-5, 1e-5)])
def test_convolution_from_a_path_takes_short_steps_for_a_small_beam(radius, depth):
    """Slow enough that the way of the laser does not limit the steps."""
    path = LaserPath.single_line_scan(
        [1e-4, 5e-5, 95e-6], [1.05e-4, 5e-5, 95e-6], 0.05, 5.0
    )
    beam = Beam(0.4, radius, depth)
    source = ConvolutionTemperature.from_path(path, 1e-4, METAL, beam)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        times = [time for time, _ in source.get_temperatures(Material(**SLAB))]
    # Heat spreads by a third of the smaller size in a step
    spread = np.sqrt(2 * METAL.diffusivity * np.diff(times))
    assert 0.9 * 1e-5 / 3 < spread.min() and spread.max() < 1e-5 / 3


@pytest.mark.parametrize("points_above", [5, 30])
def test_convolution_from_a_path_above_the_material_heats_its_top(points_above):
    material = Material(**SLAB)
    hottest = [
        get_hottest(
            ConvolutionTemperature.from_path(make_slab_path([z]), 1e-5, METAL, SMALL),
            material,
        )
        for z in (95e-6, 95e-6 + points_above * 5e-6)
    ]
    np.testing.assert_array_equal(*hottest)


@pytest.mark.parametrize("heights", [[-1e-5], [-1e-5, 95e-6]])
def test_convolution_from_a_path_below_the_material_is_an_error(heights):
    source = ConvolutionTemperature.from_path(make_slab_path(heights), 1e-5, METAL, SMALL)
    with pytest.raises(ValueError, match="below the Material"):
        next(source.get_temperatures(Material(**SLAB)))


def test_convolution_from_a_path_runs_in_hot_swap_and_can_be_used_again():
    material = Material(**SLAB).create_voronoi(
        num_regions=60, label="grain", rng=np.random.default_rng(1)
    )
    material = material.assign_random_orientations("grain", rng=np.random.default_rng(2))
    source = ConvolutionTemperature.from_path(
        make_slab_path(), 1e-5, METAL, SMALL, cooling_time=3e-4
    )
    assert source.liquidus_temperature == METAL.liquidus_temperature
    simulate = HotSwap(
        source, 1609.0, RodgersSolidification(lambda dT: 1.09e-10 * dT**5.23)
    )
    first, second = simulate(material), simulate(material)
    assert np.isfinite(first.extract("capture_time")).sum() > 500
    np.testing.assert_array_equal(first.extract("grain"), second.extract("grain"))


def test_convolution_from_a_path_on_a_gpu_is_that_of_the_cpu(monkeypatch):
    import materialite.models

    module = load_gpu_model("convolution_gpu_model")
    monkeypatch.setitem(sys.modules, "materialite.models.convolution_gpu_model", module)
    monkeypatch.setattr(materialite.models, "convolution_gpu_model", module, raising=False)
    path, material = make_slab_path(), Material(**SLAB)
    cpu, gpu = [
        ConvolutionTemperature.from_path(path, 1e-5, METAL, SMALL, device=device)
        for device in ("cpu", "gpu")
    ]
    assert type(gpu.model).__name__ == "ConvolutionGPUModel"
    pairs = zip(cpu.get_temperatures(material), gpu.get_temperatures(material))
    for (_, one), (_, other) in pairs:
        other = other.get() if hasattr(other, "get") else other
        np.testing.assert_allclose(np.asarray(other), one, rtol=1e-6)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"metal": replace(METAL, heat_of_fusion=None)}, "give it a heat_of_fusion of 0"),
        ({"metal": replace(METAL, solidus_temperature=None)}, "needs a solidus"),
        ({"metal": 26.0}, "must be a Metal"),
        ({"beam": Beam(0.4)}, "needs a radius"),
        ({"beam": Beam(0.4, shape=SHAPE)}, "cannot use the shape"),
        ({"time_step": 0.0}, "time_step"),
        ({"margin": -1.0}, "margin"),
        ({"z_range": 0}, "z_range"),
        ({"z_range": -3}, "z_range"),
        ({"device": "tpu"}, "device"),
        ({"laser_path": make_slab_path([95e-6, 75e-6])}, "must not move down"),
    ],
)
def test_convolution_from_a_path_that_cannot_be_is_an_error(changes, message):
    settings = dict(laser_path=make_slab_path(), time_step=1e-5, metal=METAL, beam=SMALL)
    with pytest.raises(ValueError, match=message):
        ConvolutionTemperature.from_path(**{**settings, **changes})
