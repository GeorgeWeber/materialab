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

"""The column of heat for keyholes in the three convolution models."""

import re
import warnings

import numpy as np
import pytest
from cupy_stand_in import load_gpu_model
from materialite.hot_swap import ConvolutionTemperature, FiniteDifferenceTemperature
from materialite.models import LaserPath, convolution_model
from materialite.models.convolution_checks import get_columns_of_path
from materialite.models.keyhole import get_keyhole_depth

from materialite import Material, Orientation

MODULES = [
    convolution_model,
    load_gpu_model("convolution_gpu_model"),
    load_gpu_model("convolution_microstructure_model"),
]
NAMES = ["ConvolutionModel", "ConvolutionGPUModel", "ConvolutionMicrostructureGPUModel"]
DX, RADIUS = 8e-6, 33.5e-6
CONDUCTIVITY, HEAT_CAPACITY, MELT = 25.0, 8190.0 * 635.0, 1609.0
ABSORPTIVITY, INITIAL = 0.7, 298.0
METAL = CONDUCTIVITY, HEAT_CAPACITY, MELT - INITIAL
LATENT_HEAT = {
    "vapor_temperature": 3000,
    "heat_of_fusion": 1.7e9,
    "heat_of_vapor": 0,
    "melt_range": 76,
    "vapor_range": 0,
}


def get_model(module, share=0.6, z_range=60, **changes):
    settings = dict(
        auto_assign_fields=True,
        save_history=False,
        z_range=z_range,
        time_steps=10**6,
        initial_temperature=INITIAL,
        thermophysical_props={
            "thermal_diffusivity": CONDUCTIVITY / HEAT_CAPACITY,
            "melt_temperature": MELT,
            "volumetric_specific_heat": HEAT_CAPACITY,
            "power_absorptivity": ABSORPTIVITY,
        },
        progress_bar=False,
        column_share=share,
    )
    model = getattr(module, NAMES[MODULES.index(module)])
    return model(**{**settings, **changes})


def get_laser(module, material, scans, radius=RADIUS, wait=5):
    """Scans along x, each with its start and end, y, power and speed, on the top layer
    but one, with a wait after each."""
    laser = module.LaserBeam(
        material, beam_x_radius=radius, beam_y_radius=radius, beam_z_radius=radius
    )
    points, time = [], 0.0
    top = (material.dimensions[2] - 1) * DX
    for number, (start, end, y, power, speed) in enumerate(scans):
        step = 0.7 * DX / speed
        for x in np.arange(start, end, speed * step):
            time += step
            points.append([x, y, top, time, power, number, 0])
        for _ in range(wait):
            time += step
            points.append([x, y, top, time, 0.0, number, 0])
    laser.import_beam_path(*np.array(points).T)
    return laser


def get_block(dimensions):
    return Material(dimensions, origin=[0, 0, 0], spacing=[DX] * 3)


def catch(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function()
    return [str(each.message) for each in caught]


@pytest.mark.parametrize("module", MODULES, ids=["cpu", "gpu", "microstructure"])
def test_heat_of_a_column_is_that_of_two_exponentials(module):
    material = get_block([12, 10, 30])
    laser = get_laser(module, material, [(4e-5, 5e-5, 4e-5, 285.0, 1.0)])
    x, y, z = (material.extract(a).reshape(material.dimensions) for a in "xyz")
    across = (x - laser.x_pos[0]) ** 2 + (y - laser.y_pos[0]) ** 2
    expected = 0
    for share, depth in ((0.4, RADIUS), (0.6, 1.2e-4)):
        shape = np.exp(
            -2 * across / RADIUS**2 - 2 * (z - laser.z_pos[0]) ** 2 / depth**2
        )
        expected = expected + share * 285.0 * shape / (shape.sum() * DX**3)
    to_device = getattr(module, "cp", np).asarray
    heat = laser.heat_input(*map(to_device, (x, y, z)), column=(0.6, 1.2e-4))
    if hasattr(module, "cp"):
        heat = module.cp.asnumpy(heat)
    np.testing.assert_allclose(heat, expected, rtol=1e-12)
    assert heat.sum() * DX**3 == pytest.approx(285.0)


def test_each_scan_of_the_path_has_the_depth_of_the_law():
    """Not mixed up by the jumps and waits between them, nor by a scan without power."""
    material = get_block([60, 20, 50])
    scans = [
        (0.0, 4e-4, 4e-5, 285.0, 0.96),
        (0.0, 4e-4, 8e-5, 0.0, 0.96),
        (4e-5, 2e-4, 1.2e-4, 200.0, 0.8),
    ]
    laser = get_laser(convolution_model, material, scans)
    depths = get_columns_of_path(get_model(convolution_model), laser)
    assert depths.shape == laser.x_pos.shape
    for number, (_, _, _, power, speed) in enumerate(scans):
        expected = RADIUS
        if power > 0:
            expected = get_keyhole_depth(ABSORPTIVITY * power, speed, RADIUS, *METAL)
        np.testing.assert_allclose(
            depths[laser.scan_number == number], expected, atol=1e-9
        )


def test_a_laser_that_rests_and_hops_has_its_speed_overall():
    material = get_block([60, 20, 50])
    # Three points at each place
    laser = get_laser(convolution_model, material, [(0.0, 4e-4, 4e-5, 285.0, 0.96)])
    on = laser.beam_power > 0
    laser.x_pos = np.where(on, laser.x_pos[np.arange(len(on)) // 3 * 3], 0.0)
    depths = get_columns_of_path(get_model(convolution_model), laser)
    expected = get_keyhole_depth(ABSORPTIVITY * 285.0, 0.96, RADIUS, *METAL)
    np.testing.assert_allclose(depths, expected, rtol=0.03)


@pytest.mark.parametrize("latent", [False, True], ids=["", "latent heat"])
@pytest.mark.parametrize("module", MODULES[1:], ids=["gpu", "microstructure"])
def test_the_gpu_models_give_the_temperature_of_the_cpu_model(module, latent):
    material = get_block([24, 14, 40])
    grains = np.random.default_rng(0).integers(1, 20, material.num_points)
    material = material.create_fields({"grain": grains})
    scans = [(2e-5, 1.5e-4, 5e-5, 200.0, 1.0), (2e-5, 1.5e-4, 6e-5, 100.0, 0.8)]
    results = []
    for each in (convolution_model, module):
        laser = get_laser(each, material, scans)
        labels = ("T", "grain") if each is MODULES[2] else ("T",)
        changes = {"seed": 0, "orientations": Orientation.random(20)}
        changes = changes if each is MODULES[2] else {}
        if latent:
            changes["enthalpy_props"] = LATENT_HEAT
        new = get_model(each, z_range=39, **changes).run(material, laser, *labels)
        results.append(new.extract("T").reshape(24, 14, 40)[:, :, :39])
    assert results[0].max() > 1000
    np.testing.assert_allclose(results[1], results[0], rtol=1e-6)


def heat_input_before(self, x, y, z, voxel_volume=None, column=None):
    """LaserBeam.heat_input as it was before there were columns."""
    assert column is None
    along_x, along_y, along_z = self._get_beam_profiles(x, y, z)
    in_x, in_y, in_z = along_x.sum(), along_y.sum(), along_z.sum()
    power_density = self.beam_power[self.time_step] / voxel_volume
    along_yz = (along_y / in_y) * (along_z / in_z)
    return power_density * (along_x / in_x) * along_yz


@pytest.mark.parametrize("latent", [False, True], ids=["", "latent heat"])
@pytest.mark.parametrize("module", MODULES, ids=["cpu", "gpu", "microstructure"])
def test_with_the_column_off_nothing_warns_and_nothing_changes(
    module, latent, monkeypatch
):
    """By default, for scans that would make a keyhole and for a laser that rests."""
    material = get_block([24, 14, 40])
    grains = np.random.default_rng(0).integers(1, 20, material.num_points)
    material = material.create_fields({"grain": grains})
    scans = [(2e-5, 1.5e-4, 5e-5, 285.0, 0.96), (2e-5, 1.5e-4, 6e-5, 200.0, 0.8)]
    labels = ("T", "grain") if module is MODULES[2] else ("T",)
    changes = {"seed": 0, "orientations": Orientation.random(20)}
    changes = changes if module is MODULES[2] else {}
    if latent:
        changes["enthalpy_props"] = LATENT_HEAT
    default = get_model(module, z_range=39, **changes)
    default.column_share = type(default)().column_share
    results = []

    def run_all():
        for rests in (False, True):
            laser = get_laser(module, material, scans)
            if rests:
                laser.x_pos = np.full_like(laser.x_pos, 8e-5)
            results.append(default.run(material, laser, *labels))

    # These short runs end with a melt pool, of which the model with grains warns
    messages = [each for each in catch(run_all) if "had not solidified" not in each]
    assert messages == []
    monkeypatch.setattr(module.LaserBeam, "heat_input", heat_input_before)
    run_all()
    for now, before in zip(results[:2], results[2:]):
        for label in ("T", "phase", "grain"):
            np.testing.assert_array_equal(now.extract(label), before.extract(label))


def test_without_a_keyhole_all_is_as_without_a_column():
    material = get_block([24, 14, 20])
    last = []
    for share in (0.0, 0.6):
        laser = get_laser(
            convolution_model, material, [(2e-5, 1.5e-4, 5e-5, 25.0, 1.0)]
        )
        source = ConvolutionTemperature(
            get_model(convolution_model, share, z_range=19), laser
        )
        *_, (_, each) = source.get_temperatures(material)
        last.append(each)
    np.testing.assert_array_equal(*last)


@pytest.mark.parametrize(
    "power, speed, diameter, depth, width",
    [
        (285.0, 0.96, 67e-6, 139.7e-6, 136.3e-6),
        (285.0, 0.96, 82e-6, 102.4e-6, 141.7e-6),
        (285.0, 0.8, 67e-6, 176.5e-6, 156.1e-6),
    ],
)
def test_melt_pools_are_those_of_the_finite_differences(
    power, speed, diameter, depth, width
):
    """On tracks of NIST's AMB2022-03 on bare In718, and near the measured ones."""
    radius, middle, last = diameter / 2, 20, 62
    material = get_block([150, 41, last + 1])
    scan = (3e-5, 1.1e-3, middle * DX, power, speed)
    laser = get_laser(convolution_model, material, [scan], radius, wait=30)
    source = ConvolutionTemperature(
        get_model(convolution_model, z_range=last), laser
    )
    hottest = -np.inf
    for _, temperature in source.get_temperatures(material):
        each = temperature.reshape(material.dimensions)[80, middle:, last - 1 :: -1]
        hottest = np.maximum(hottest, each)

    slab = Material(
        [3, 21, 40], origin=[80 * DX, 0, -39 * DX], spacing=[DX] * 3
    )
    path = LaserPath.single_line_scan([3e-5, 0, 0], [1.1e-3, 0, 0], speed, power)
    other = FiniteDifferenceTemperature(
        path, 8e-6, radius, conductivity=CONDUCTIVITY, absorptivity=ABSORPTIVITY,
        volumetric_specific_heat=HEAT_CAPACITY, initial_temperature=INITIAL,
        liquidus_temperature=MELT, column_share=0.6, cooling_time=1e-4,
    )  # fmt: skip
    reference = -np.inf
    for _, temperature in other.get_temperatures(slab):
        each = temperature.reshape(3, 21, 40)[1][:, ::-1]
        reference = np.maximum(reference, each)

    def find_edge(values):
        inside = np.flatnonzero(values >= MELT)[-1]
        over = (values[inside] - MELT) / (values[inside] - values[inside + 1])
        return (inside + over) * DX

    # The surface of the convolution model is half a point above its highest points
    depths = find_edge(hottest[0]) + DX / 2, find_edge(reference[0])
    widths = 2 * find_edge(hottest[:, 0]), 2 * find_edge(reference[:, 0])
    assert depths[0] == pytest.approx(depths[1], rel=0.06)
    assert widths[0] == pytest.approx(widths[1], rel=0.04)
    assert depths[0] == pytest.approx(depth, rel=0.24)
    assert widths[0] == pytest.approx(width, rel=0.12)


@pytest.mark.parametrize("module", MODULES, ids=["cpu", "gpu", "microstructure"])
def test_warns_when_the_window_is_too_shallow_for_the_column(module):
    material = get_block([24, 14, 90])

    def get_messages(z_range, share=0.6, material=material, power=285.0):
        laser = get_laser(module, material, [(2e-5, 1.5e-4, 5e-5, power, 0.96)])
        model = get_model(module, share, z_range=z_range)
        return catch(
            lambda: model._initiate_temperature_simulation(material, laser, "T")
        )

    (message,) = get_messages(30)
    assert "240 um deep in a layer" in message and "goes 281 um deep" in message
    needed = int(re.search(r"z_range >= (\d+)", message)[1])
    # 1.4 times the depth of the column, and a little for the heat that spreads
    assert needed * DX == pytest.approx(1.42 * 281e-6, rel=0.03)
    assert get_messages(needed) == []
    assert "z_range" in get_messages(needed - 1)[0]
    # The beam alone reaches the bottom of neither window
    assert not [each for each in get_messages(30, power=25.0) if "z_range" in each]
    # A window down to the bottom of a thin block keeps the heat in just the same
    (message,) = get_messages(60, material=get_block([24, 14, 31]))
    assert "and a Material with 21 more voxels" in message


def test_warns_when_a_lower_layer_has_too_little_metal_below_it():
    """The window under the highest layer is deep enough."""
    material = get_block([24, 14, 91])
    scan = (2e-5, 1.5e-4, 5e-5, 285.0, 0.96)
    laser = get_laser(convolution_model, material, [scan, scan])
    laser.layer_number = laser.scan_number.copy()
    laser.z_pos = np.where(laser.layer_number == 0, 20, 90) * DX

    def get_messages():
        model = get_model(convolution_model, z_range=60)
        return catch(
            lambda: model._initiate_temperature_simulation(material, laser, "T")
        )

    (message,) = get_messages()
    assert "160 um deep in a layer" in message
    assert "more voxels at its bottom" in message
    # Not if that layer makes no keyhole
    laser.beam_power = np.where(laser.layer_number == 0, 20.0, laser.beam_power)
    assert not [each for each in get_messages() if "z_range" in each]


@pytest.mark.parametrize("module", MODULES, ids=["cpu", "gpu", "microstructure"])
def test_warns_about_a_column_under_a_beam_that_is_not_round(module):
    material = get_block([24, 14, 90])
    laser = get_laser(module, material, [(2e-5, 1.5e-4, 5e-5, 285.0, 0.96)])

    def get_messages(y_radius, share=0.6):
        laser.beam_x_radius, laser.beam_y_radius = 40e-6, y_radius
        model = get_model(module, share, z_range=89)
        return catch(
            lambda: model._initiate_temperature_simulation(material, laser, "T")
        )

    for radius in (22.5e-6, 71.2e-6):  # sqrt(40 * 22.5) = 30 and sqrt(40 * 71.2) = 53
        said = [each for each in get_messages(radius) if "round Gaussian" in each]
        assert len(said) == 1
        assert f"radius of {30 if radius < 40e-6 else 53} um" in said[0]
        assert get_messages(radius, share=0.0) == []
    # Two radii that differ by rounding alone make a round beam
    assert get_messages(40e-6 * (1 + 1e-12)) == []


def test_refuses_a_column_that_makes_no_sense():
    material = get_block([12, 10, 60])
    for share in (-0.1, 1.1, np.nan):
        with pytest.raises(ValueError, match="column_share is a fraction"):
            get_model(convolution_model, share)
    still = get_laser(convolution_model, material, [(4e-5, 8e-5, 4e-5, 285.0, 1.0)])
    still.x_pos = np.full_like(still.x_pos, 4e-5)
    with pytest.raises(ValueError, match="stands still.*beam_z_radius"):
        get_columns_of_path(get_model(convolution_model), still)
    with pytest.raises(ValueError, match="melt_temperature above"):
        get_columns_of_path(
            get_model(convolution_model, initial_temperature=2000.0), still
        )
