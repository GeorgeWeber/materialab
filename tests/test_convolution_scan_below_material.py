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

"""A laser scan that lies below the Material, in the three convolution models."""

import importlib
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from materialite import Material
from materialite.models.convolution_checks import warn_if_laser_is_below
from materialite.tensor import Orientation
from numpy.testing import assert_array_equal

try:
    import cupy

    # should return False but actually raises an error if there is no device available
    cupy_available = cupy.is_available()
except Exception:
    cupy_available = False

needs_gpu = pytest.mark.skipif(not cupy_available, reason="cupy is not available")
MODELS = [
    pytest.param(("convolution_model", "ConvolutionModel"), id="cpu"),
    pytest.param(
        ("convolution_gpu_model", "ConvolutionGPUModel"), id="gpu", marks=needs_gpu
    ),
    pytest.param(
        ("convolution_microstructure_model", "ConvolutionMicrostructureGPUModel"),
        id="microstructure",
        marks=needs_gpu,
    ),
]
SPACING = 5e-6
POINTS = [30, 21, 12]
NUM_SPINS = 50


def block():
    material = Material(dimensions=POINTS, spacing=[SPACING] * 3)
    orientations = Orientation.random(NUM_SPINS, rng=np.random.default_rng(1))
    spins = pd.DataFrame({"spin": np.arange(NUM_SPINS), "orientation": orientations})
    return (
        material.create_uniform_field("temperature", 300.0)
        .create_random_integer_field("spin", low=1, high=NUM_SPINS)
        .create_regional_fields(region_label="spin", regional_fields=spins)
    )


def temperature_after_two_scans(
    names, first_height, first_power, enthalpy=False, watch=None
):
    """
    Two scans along x, with a change of layer between them. The first is at the given
    height in points, the second on the top of the block with 120 W.
    """
    module_name, class_name = names
    module = importlib.import_module("materialite.models." + module_name)
    material = block()
    time = np.arange(61) * 2.5e-6
    late = time > 7.5e-5
    x = 2e-5 + np.where(late, time - 7.5e-5, time)
    y = np.full(time.size, 5e-5)
    z = np.where(late, POINTS[2], first_height) * SPACING
    power = np.where(late, 120.0, first_power)
    laser = module.LaserBeam(material, 3e-5, 3e-5, 3e-5)
    laser.import_beam_path(x, y, z, time, power, 1 * late, 1 * late)
    laser.dt_step = np.diff(time, prepend=0.0)
    options = dict(time_steps=time.size - 2, z_range=POINTS[2])
    if enthalpy:
        options["enthalpy_props"] = {
            "vapor_temperature": 3000.0,
            "heat_of_fusion": 1.5e9,
            "heat_of_vapor": 4.0e10,
            "melt_range": 25.0,
            "vapor_range": 10.0,
        }
    labels = dict(temperature_label="temperature")
    if "microstructure" in module_name:
        options["orientations"] = Orientation.random(
            NUM_SPINS, rng=np.random.default_rng(1)
        )
        options["seed"] = 0
        labels["spin_label"] = "spin"
    model = getattr(module, class_name)(**options)
    if watch is not None:
        watch(model)
    ran = material.run(model, laser=laser, **labels)
    return np.asarray(ran.extract("temperature")).reshape(POINTS)


@pytest.mark.parametrize("enthalpy", [False, True], ids=["plain", "enthalpy"])
@pytest.mark.parametrize("names", MODELS)
def test_a_scan_below_the_material_does_not_heat_it(names, enthalpy):
    with_scan_below = temperature_after_two_scans(names, -4, 120.0, enthalpy)
    without_its_power = temperature_after_two_scans(names, -4, 0.0, enthalpy)

    assert_array_equal(with_scan_below, without_its_power)
    # the second scan, on the top, has heated the block as usual
    assert with_scan_below[:, :, -1].max() > 2500.0
    assert with_scan_below[:, :, -1].max() > with_scan_below[:, :, 0].max()


@pytest.mark.parametrize("names", MODELS)
def test_a_scan_inside_the_material_still_heats_it(names):
    with_scan_inside = temperature_after_two_scans(names, 6, 120.0)
    without_its_power = temperature_after_two_scans(names, 6, 0.0)

    assert (with_scan_inside - without_its_power).max() > 100.0


@pytest.mark.parametrize("names", MODELS)
@pytest.mark.parametrize(
    "z_lower, z_upper, expected",
    [
        (-24, -4, [0, 0]),  # below the Material: nothing
        (-20, 0, [0, 0]),
        (-19, 1, [0, 1]),
        (-8, 12, [0, 12]),  # inside
        (0, 20, [0, 20]),  # on its top
        (10, 30, [10, 20]),  # above it, and still in reach
        (40, 60, [40, 20]),  # too far above it: an empty range, as before
    ],
)
def test_range_of_layers_that_the_laser_reaches(names, z_lower, z_upper, expected):
    module = importlib.import_module("materialite.models." + names[0])
    domain = object.__new__(module.Domain)
    domain.super_dimensions = np.array([30, 21, 20])
    domain.sub_dimensions = np.array([30, 21, 20])

    domain._set_sub_z_range(z_lower, z_upper)

    assert domain.z_sub_adjustment == expected
    assert domain.sub_dimensions[2] == expected[1] - expected[0]
    assert np.zeros(20)[expected[0] : expected[1]].size == max(domain.sub_dimensions[2], 0)


@needs_gpu
@pytest.mark.parametrize("enthalpy", [False, True], ids=["plain", "enthalpy"])
def test_the_grains_are_left_alone_while_the_laser_is_below(enthalpy):
    sizes = {"_update_liquid_and_mushy_sites": [], "_take_microstructure_time_step": []}

    def watch(model):
        for name, seen in sizes.items():

            def step(inner=getattr(model, name), seen=seen):
                seen.append(model._temperature.sub_set.size)
                return inner()

            setattr(model, name, step)

    names = ("convolution_microstructure_model", "ConvolutionMicrostructureGPUModel")
    temperature_after_two_scans(names, -4, 120.0, enthalpy, watch)

    for name, seen in sizes.items():
        # the steps of the second scan, and none of the first
        assert 0 < len(seen) < 59, name
        assert min(seen) > 0, name


BELOW = "at or below the lowest points of the Material"


@pytest.mark.parametrize("names", MODELS)
def test_a_run_with_a_scan_below_the_material_says_so_once(names):
    with pytest.warns(UserWarning, match=BELOW) as caught:
        temperature_after_two_scans(names, -4, 120.0)

    said = [str(w.message) for w in caught if BELOW in str(w.message)]
    assert len(said) == 1
    assert "1 of the 2 layers" in said[0]
    assert "first at point 0 of the path, where z is -2e-05 m" in said[0]


@pytest.mark.parametrize("names", MODELS)
def test_a_run_with_its_scans_in_the_material_does_not_warn_of_one_below(names):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        temperature_after_two_scans(names, 6, 120.0)

    assert not [w for w in caught if BELOW in str(w.message)]


def test_only_the_starts_of_the_layers_of_the_run_count():
    # heights in points, for a Material that starts at z = 1 mm
    heights = np.array([5, 5, -3, 5, 0, 0, 5, 5, -2, -2])
    layers = np.array([0, 0, 0, 1, 2, 2, 3, 3, 4, 4])
    laser = SimpleNamespace(z_pos=1e-3 + heights * SPACING, layer_number=layers)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # a dip inside a layer does not move the window, so it is not named
        warn_if_laser_is_below(laser, 1e-3, SPACING, 4)
    with pytest.warns(UserWarning, match="1 of the 3 layers.*first at point 4"):
        warn_if_laser_is_below(laser, 1e-3, SPACING, 6)
    with pytest.warns(UserWarning, match="2 of the 5 layers.*first at point 4"):
        warn_if_laser_is_below(laser, 1e-3, SPACING, 10)
