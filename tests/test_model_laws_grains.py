# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""check_model on the grain models whose random numbers are keyed to place."""

import numpy as np
from materialite.model_laws import check_model
from materialite.models import GrainCoarseningModel, VoronoiGrains

from materialite import Material


def test_grain_size_in_points_breaks_only_the_grid_law():
    report = check_model(VoronoiGrains(grain_size=4), Material([12, 12, 12]))
    assert report.failures == {"grid"}, "\n" + str(report)


def test_keyed_grain_growth_is_compared_on_average():
    rng = np.random.default_rng(1)
    material = Material([12, 12, 12]).create_voronoi(
        num_regions=30, rng=rng, label="grain"
    )
    model = GrainCoarseningModel(sweeps=5, keyed=True)
    report = check_model(model, material, skip=["grid"])  # one sweep is per point
    assert not report.failures, "\n" + str(report)
    assert report["size"].detail.startswith("on average")
