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

"""
Core Sample: the conditions of solidification at every place of a printed part.

A part has far too many points for a simulation of its grains, and most of them have
seen nearly the same laser. The first question is which places differ, and how. Core
Sample answers it with the heat alone: from the shape of the part and the path of the
laser over all of its layers, ``ThermalMap`` gives each point the thermal gradient and
the speed of the front when it last solidified, how hot it was before that, and how
often it got hot again under the layers above.

The shape is a Material with the field "solid", the path is a ``LaserPath``, and the
result is a Material again::

    part = read_shape("bracket.stl", spacing=[50e-6, 50e-6, 40e-6])
    path = scan_layers(part, power=285.0, speed=0.96, hatch_spacing=110e-6)
    part = part.run(ThermalMap(path, liquidus_temperature=1609.0, ...))
    part.export_to_vtk("bracket.vtk")

``GrainEstimates`` then puts these conditions into formulas, for a first idea of the grains:
columnar or equiaxed, the spacing of the dendrites, and how far the grains coarsen.

For the grains themselves, ``simulate_heat`` follows the heat in small boxes at a few spots,
``measure_grains`` grows the grains in them, and ``GrainMaps`` learns from these boxes how
wide, how long and how textured the grains are at all other points::

    thermal_map = ThermalMap(path, liquidus_temperature=1609.0, ...)
    part = part.run(thermal_map)
    boxes = simulate_heat(part, thermal_map, pick_spots(part, 6))
    grains = measure_grains(boxes, SolidificationModel(...), [1.2e14, 2.65e14, 6e14])
    part = part.run(GrainMaps(grains, site_density=2.65e14))

In a part of about a cubic millimeter, ``grow_part`` grows every grain, with the heat of the
same map. That can take hours, and the grains go to a folder on disk::

    grown = grow_part(part, thermal_map, SolidificationModel(...), "grains")
    block = grown.cut(low=[0, 0, 2e-4], high=[2e-4, 2e-4, 4e-4])
"""

from .boxes import GrainBox, get_conditions, pick_spots, simulate_heat
from .grain_estimates import GrainEstimates, get_likely_texture, get_spacings
from .grain_maps import GrainMaps, measure_grains
from .scan import scan_layers
from .shape import read_shape
from .thermal_map import ThermalMap
from .whole_part import GrownPart, grow_part
