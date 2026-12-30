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

"""Recipes that run as they are, in seconds. The first page shows them."""

from dataclasses import dataclass

from .recipe import Recipe


@dataclass(frozen=True)
class Template:
    key: str
    title: str
    text: str  # what it does, in one or two sentences
    gives: str  # what one gets to see
    icon: str
    steps: tuple  # ((kind, settings), ...)
    gpu: bool = False
    seconds: int = 0  # on a laptop, for orientation

    def recipe(self):
        out = Recipe(self.title, self.text)
        for kind, settings in self.steps:
            out.add(kind, **settings)
        return out


TEMPLATES = (
    Template(
        "hot_swap",
        "Laser tracks to grains",
        "A laser melts three lines into a plate of IN718, and the melt freezes into new grains. Choose the heat, the solidification and the coarsening one by one.",
        "Grains in orientation colours, cut open across the lines",
        "mdi-swap-horizontal-bold",
        (
            ("block", {"size": [80, 56, 24], "voxel": 5.0}),
            ("voronoi", {"grains": 1500, "periodic": False}),
            ("hot_swap", {}),
        ),
        seconds=5,
    ),
    Template(
        "core_sample",
        "Thermal map of a part",
        "Scans every layer of a small part with a thin wall, and shows which places cooled faster, stayed hotter or melted more often.",
        "Cooling rate, thermal gradient and preheat at every place",
        "mdi-home-thermometer-outline",
        (("part", {}), ("thermal_map", {})),
        seconds=20,
    ),
    Template(
        "laser",
        "Laser tracks, convolution model",
        "A laser melts two lines into a metal plate. The melt freezes into new, elongated grains.",
        "Grains in orientation colours, temperature at the end",
        "mdi-laser-pointer",
        (
            ("block", {"size": [120, 40, 30], "voxel": 5.0}),
            ("spins", {"grains": 500}),
            ("laser_grains", {"pause": 3.0}),
        ),
        gpu=True,
        seconds=5,
    ),
    Template(
        "laser_simple",
        "Laser tracks, Rosenthal model",
        "The same idea with a simple heat formula. Needs no graphics card.",
        "Grains in orientation colours",
        "mdi-laser-pointer",
        (
            ("block", {"size": [40, 60, 24], "voxel": 5.0}),
            ("voronoi", {"grains": 300, "periodic": False, "turned": False}),
            ("rosenthal", {}),
            ("orientations", {}),
        ),
        seconds=5,
    ),
    Template(
        "coarsening",
        "Grain coarsening",
        "Grains grow in a block with random numbers, as in a heat treatment.",
        "Grains, and how the grain boundary energy falls",
        "mdi-circle-multiple-outline",
        (("block", {"size": [40, 40, 40]}), ("random_grains", {}), ("coarsening", {})),
        seconds=2,
    ),
    Template(
        "pull",
        "Pull test on a polycrystal",
        "Thirty grains with random orientations are pulled to 1 % strain with crystal plasticity.",
        "Stress-strain curve, stress in every voxel",
        "mdi-arrow-expand-vertical",
        (("block", {"size": [16, 16, 16]}), ("voronoi", {"grains": 30}), ("pull", {})),
        seconds=4,
    ),
    Template(
        "chain",
        "From the laser to the strength",
        "A laser scan makes the grains, the melted part is cut out, and a pull test gives its strength.",
        "Grains, then the stress-strain curve of what the laser made",
        "mdi-link-variant",
        (
            ("block", {"size": [64, 40, 24], "voxel": 5.0}),
            ("spins", {"grains": 300}),
            ("laser_grains", {"pause": 3.0, "inset": 0.0}),
            ("crop", {"low": [25.0, 20.0, 60.0], "high": [75.0, 80.0, 100.0]}),
            ("pull", {"direction": "z", "points": 8}),
        ),
        gpu=True,
        seconds=12,
    ),
    Template(
        "file",
        "Pull test on grains from a file",
        "Opens a DREAM.3D file with grains and Euler angles, and pulls the block.",
        "Grains, stress-strain curve",
        "mdi-file-import-outline",
        (("dream3d", {}), ("pull", {})),
    ),
)


def find(key):
    return next(t for t in TEMPLATES if t.key == key)
