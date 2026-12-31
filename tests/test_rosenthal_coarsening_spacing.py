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

"""The coarsening sweeps of RosenthalSolidificationModel and the spacing of the Material."""

import materialite.models.rosenthal_solidification_model as module
import numpy as np
import pytest
from materialite import Material
from materialite.models import LaserPath, RosenthalSolidificationModel
from materialite.tensor import Scalar


@pytest.fixture
def model():
    path = LaserPath.single_line_scan(
        start=[0, 0, 0.009], end=[0.02, 0, 0.009], velocity=1.0, power=50
    )
    return RosenthalSolidificationModel(
        laser_path=path,
        thermophysical_properties={
            "diffusivity": 5.0e-6,
            "conductivity": 10.0,
            "absorptivity": 0.5,
            "melt_temperature": 1500.0,
        },
        time_steps=10,
        time_step_duration=0.001,
    )


def count_coarsening_attempts(model, mocker, num_solid, num_steps, spacing):
    counts = []

    def counting_flips(grain_ids, voxel_status, neighbors, mobility, selected):
        counts.append(len(selected))
        return grain_ids

    mocker.patch.object(module, "_potts_monte_carlo_flips", counting_flips)
    num_points = 2 * num_solid
    solid = np.arange(num_points) < num_solid
    model._flip_attempts_carried = 0.0
    model._spacing = spacing
    for _ in range(num_steps):
        model._coarsen_microstructure(
            np.where(solid, 3, 1),
            np.arange(num_points),
            Scalar(np.full(num_points, 1000.0), dims="p"),
            np.full((num_points, 1), -1),
            solid,
        )
    return counts


@pytest.mark.parametrize("spacing", [2.5e-6, 5.0e-6, 10.0e-6, 20.0e-6])
def test_coarsening_attempts_follow_the_spacing(model, mocker, spacing):
    # One sweep takes dx^2 * K_MC / K_0 * exp(Q / (R * T_melt)) of real time
    sweeps_per_second = (
        0.2994 / (spacing**2 * 0.27695) * np.exp(-285000 / 8.314 / 1500.0)
    )
    expected = 500 * 400 * 0.001 * sweeps_per_second

    counts = count_coarsening_attempts(model, mocker, 500, 400, spacing=spacing)

    assert expected > 30  # enough for the count to mean something
    assert sum(counts) == pytest.approx(expected, abs=1.0)


def test_run_counts_coarsening_attempts_by_the_spacing_of_the_material(mocker):
    def attempts(spacing):
        selected = []

        def counting_flips(grain_ids, voxel_status, neighbors, mobility, chosen):
            selected.append(len(chosen))
            return grain_ids

        mocker.patch.object(module, "_potts_monte_carlo_flips", counting_flips)
        material = Material(
            dimensions=[8, 8, 8], spacing=[spacing] * 3
        ).create_random_integer_field("grain", low=0, high=50)
        path = LaserPath.single_line_scan(
            start=[0, 4 * spacing, 8 * spacing],
            end=[8 * spacing, 4 * spacing, 8 * spacing],
            velocity=8 * spacing / 0.25,  # on for all 200 steps
            power=1.0e-9,  # nothing melts
        )
        model = RosenthalSolidificationModel(
            laser_path=path,
            time_steps=200,
            time_step_duration=0.001,
            smoothing_steps=0,
        )
        material.run(model)
        return sum(selected)

    at_5_um, at_10_um = attempts(5.0e-6), attempts(10.0e-6)
    # dx = 5 um, as the model counted for every Material before
    sweeps_per_second = (
        0.2994 / (5.0e-6**2 * 0.27695) * np.exp(-285000 / 8.314 / 1500.0)
    )
    assert at_5_um == pytest.approx(512 * 200 * 0.001 * sweeps_per_second, abs=1.0)
    assert at_10_um == pytest.approx(at_5_um / 4, abs=1.0)
