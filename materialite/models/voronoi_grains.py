# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

import numpy as np
from materialite.keyed_random import KeyedRandom
from materialite.models import Model


class VoronoiGrains(Model):
    """
    Voronoi grains that continue forever in every direction.

    Every point of the grid has the same small chance of holding a nucleus, and
    each point joins the nearest nucleus. Because the luck is keyed to place, two
    materials that overlap get the same grains where they overlap, except near
    their edges, where the nearest nucleus may be outside (see ``find_border``).

    Grain IDs are large integers that belong to the nucleus, so the same grain has
    the same ID in every material.

    Parameters
    ----------
    grain_size : float
        Cube root of the average grain volume, in points.
    seed : int, optional
        Set different seeds to get different grains from the same field of seeds.
    """

    def __init__(self, grain_size, seed=None):
        self.grain_size = grain_size
        self.seed = seed

    def run(self, material, grain_label="grain", seed_label="seed"):
        rng = KeyedRandom.from_material(
            material, ("Voronoi grains", self.seed), seed_label=seed_label
        )
        is_nucleus = rng.random() < self.grain_size**-3.0
        if not np.any(is_nucleus):
            raise ValueError(
                f"There is no nucleus in a material of {material.dimensions} points. Use a larger material or a smaller grain_size."
            )
        grain_ids = rng.integers(2**53)[is_nucleus]
        # Move nuclei off the grid so that no point is equally close to two of them
        offsets = (rng.random((material.num_points, 3)) - 0.5) * material.spacing
        nuclei = (material.extract(["x", "y", "z"]) + offsets)[is_nucleus]
        regions = material.create_voronoi(seeds=nuclei).extract("region")
        return material.create_fields({grain_label: grain_ids[regions]})
