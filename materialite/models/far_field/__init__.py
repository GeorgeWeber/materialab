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

"""Far-field high-energy X-ray diffraction, both ways.

The sample turns about z while a single-wavelength beam passes along x, and a flat detector
stands at x = distance. A crystal with orientation Q and elastic strain E has reciprocal
lattice vectors g = (I + E)^-1 Q h, where h are those of the reference crystal. It diffracts
when the turn R(omega) brings g to

    X . R g = -wavelength |g|^2 / 2,

and the diffracted ray then runs along X + wavelength R g from wherever the crystal has been
turned to. FarFieldDiffraction reads this forward, from a Material to spots. FindGrains reads
it backward, from spots to grains. PlaceGrains puts a table of grains into a Material, and reads
the tables that MIDAS and hexrd write.
"""

from .diffraction import FarFieldDiffraction
from .find_grains import FindGrains
from .place_grains import PlaceGrains
from .reflections import Reflections
