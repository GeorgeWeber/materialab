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

import warnings

import numpy as np
import pytest

from materialite import Material
from materialite.core_sample import (
    GrownPart,
    ThermalMap,
    grow_part,
    scan_layers,
    simulate_heat,
)
from materialite.models import SolidificationModel

SPACING = np.array([50e-6, 50e-6, 40e-6])
SHAPE = 6, 6, 3
THERMAL = dict(
    liquidus_temperature=1609.0,
    conductivity=26.0,
    heat_capacity=5.6e6,
    absorptivity=0.5,
    beam_radius=50e-6,
    beam_depth=60e-6,
    plate_margin=0.0,
    plate_thickness=1e-3,
    end_time=0.02,
    layers_above=4,
)


def growth_law(undercooling):
    return 2e-6 * np.maximum(undercooling, 0) ** 2


def make_part(shape=SHAPE, origin=SPACING / 2, **thermal):
    """A block with a slot at one side, and its thermal model."""
    part = Material(dimensions=shape, spacing=SPACING, origin=origin)
    solid = np.ones(shape, dtype=int)
    solid[-2, :2] = 0
    part = part.create_fields({"solid": solid.ravel()})
    # The short turns leave some metal liquid until the next pass has started
    path = scan_layers(part, power=200.0, speed=1.0, hatch_spacing=1e-4, turn_time=1e-4)
    return part, ThermalMap(path, **{**THERMAL, **thermal})


def grow(part, thermal_map, folder, **options):
    model = SolidificationModel(
        growth_law, site_density=3e14, nucleation_undercooling=5.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return grow_part(part, thermal_map, model, folder, **options)


@pytest.fixture(scope="module")
def grown(tmp_path_factory):
    part, thermal_map = make_part()
    folder = tmp_path_factory.mktemp("grown") / "new" / "folder"
    return part, thermal_map, folder, grow(part, thermal_map, folder, spacing=5e-6)


def test_grains_are_those_of_one_box_around_the_part(grown):
    part, thermal_map, _, result = grown
    model = SolidificationModel(
        growth_law, site_density=3e14, nucleation_undercooling=5.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spot = part.sizes[:2] / 2 + SPACING[:2] / 2
        box = simulate_heat(
            part, thermal_map, [[*spot, 6e-5]], 3e-4, (0, 3, 0), spacing=5e-6
        )[0]
        whole = box.grow(model)
    shape = box.metal.shape
    assert result.grain.shape == shape
    np.testing.assert_allclose(result.origin, box.origin, atol=1e-12)
    solid = whole.extract("solid").reshape(shape) > 0
    np.testing.assert_array_equal(result.grain >= 0, solid)
    np.testing.assert_array_equal(result.layer, whole.extract("layer").reshape(shape))
    assert np.sum(result.layer == 2) > 1000
    expected = whole.extract("orientation").rotation_matrix[solid.ravel()]
    rotations = result.rotations[result.grain[solid]]
    is_other = np.abs(rotations - expected).max(axis=(1, 2)) > 1e-9
    # Rounding decides where two grains reach a point together
    assert is_other.mean() < 1e-3
    # There are new grains in the part, not only those of the plate
    assert len(np.unique(result.grain[:, :, -8:])) > 50


def test_the_powder_has_no_grains_and_no_grain_has_powder(grown):
    _, _, _, result = grown
    assert result.spacing == pytest.approx(5e-6)
    assert result.bottom == pytest.approx(0, abs=1e-12)
    part = result.grain[:, :, -24:]
    # The slot, but for its edge
    assert np.all(part[41:49, :19] == -1)
    assert np.mean(part[:39] >= 0) > 0.99
    assert np.all(result.grain[:, :, :-24] >= 0)
    assert np.all(result.layer[:, :, 0] == -1)


def test_volumes_add_up_to_the_metal_of_the_part(grown):
    _, _, _, result = grown
    volumes = result.get_volumes()
    assert len(volumes) == len(result.rotations)
    metal = np.sum(result.grain[:, :, -24:] >= 0)
    assert volumes.sum() == pytest.approx(metal * 5e-6**3)
    number = result.grain[5, 5, -1]
    count = np.sum(result.grain[:, :, -24:] == number)
    assert volumes[number] == pytest.approx(count * 5e-6**3)


def test_a_block_has_the_points_of_its_place(grown):
    _, _, _, result = grown
    block = result.cut([1e-4, None, 4e-5], [1.5e-4, 5e-5, 8e-5])
    np.testing.assert_array_equal(block.dimensions, [10, 10, 8])
    np.testing.assert_allclose(block.origin, [1.025e-4, 2.5e-6, 4.25e-5])
    window = slice(20, 30), slice(0, 10), slice(-16, -8)
    np.testing.assert_array_equal(
        block.extract("grain"), result.grain[window].ravel(order="C")
    )
    np.testing.assert_array_equal(
        block.extract("layer"), result.layer[window].ravel(order="C")
    )
    rotations = block.extract("orientation").rotation_matrix
    np.testing.assert_allclose(
        rotations, result.rotations[result.grain[window].ravel()], atol=1e-12
    )


def test_by_default_a_block_is_the_part_without_the_plate(grown):
    part, _, _, result = grown
    block = result.cut()
    np.testing.assert_array_equal(block.dimensions, [60, 60, 24])
    np.testing.assert_allclose(block.origin, [2.5e-6] * 3, atol=1e-12)
    solid = block.extract("solid")
    np.testing.assert_array_equal(solid > 0, block.extract("grain") >= 0)
    assert 0 < np.sum(solid == 0) < 0.2 * len(solid)
    with pytest.raises(ValueError, match="no points"):
        result.cut([1e-3, None, None])
    with_plate = result.cut([None, None, -1e-3], [5e-5, 5e-5, None])
    assert with_plate.dimensions[2] == result.grain.shape[2]


def test_a_block_of_powder_can_be_cut(grown):
    _, _, _, result = grown
    block = result.cut([2.1e-4, 1e-5, 1e-5], [2.4e-4, 8e-5, None])
    assert np.all(block.extract("grain") == -1)
    assert np.all(block.extract("solid") == 0)


def test_the_result_can_be_opened_again_but_not_written_over(grown):
    part, thermal_map, folder, result = grown
    again = GrownPart(folder)
    np.testing.assert_array_equal(again.grain, result.grain)
    np.testing.assert_array_equal(again.rotations, result.rotations)
    assert again.spacing == result.spacing
    with pytest.raises(FileExistsError, match="grain.npy"):
        grow(part, thermal_map, folder, spacing=5e-6)
    np.testing.assert_array_equal(GrownPart(folder).grain, result.grain)


def test_the_place_of_the_part_and_an_uneven_spacing(tmp_path):
    away = np.array([1e-3, -2e-3, 3e-3])
    part, thermal_map = make_part((3, 4, 2), SPACING / 2 + away)
    result = grow(part, thermal_map, tmp_path, spacing=7.5e-6)
    # Six points in a layer
    assert result.spacing == pytest.approx(40e-6 / 6)
    assert result.bottom == pytest.approx(3e-3)
    block = result.cut()
    np.testing.assert_array_equal(block.dimensions, [22, 30, 12])
    middle = np.asarray(block.origin) + (block.dimensions - 1) / 2 * result.spacing
    np.testing.assert_allclose(middle, away + [7.5e-5, 1e-4, 4e-5], atol=1e-9)
    assert np.mean(block.extract("solid")) > 0.5


def test_melt_below_the_grid_is_an_error(tmp_path):
    part, thermal_map = make_part((4, 4, 2), absorptivity=1.0, layers_above=1)
    with pytest.raises(ValueError, match="more layers_above"):
        grow(part, thermal_map, tmp_path, spacing=10e-6)


@pytest.mark.parametrize("spacing", [0.0, -1e-6, 41e-6, np.nan])
def test_a_spacing_that_cannot_be_is_refused(tmp_path, spacing):
    part, thermal_map = make_part()
    with pytest.raises(ValueError, match="spacing"):
        grow(part, thermal_map, tmp_path, spacing=spacing)
    assert not list(tmp_path.iterdir())
