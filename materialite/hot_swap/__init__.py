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
Hot Swap: simulate laser melting from parts that can be exchanged one by one.

Pick a temperature, a solidification rule and a coarsening rule, in any combination.
See ``HotSwap``. What it takes from ``materialite.models`` can be imported from here too.
"""

from materialite.models import (
    Beam,
    BeamShape,
    FieldTemperature,
    LaserPath,
    Metal,
    RosenthalTemperature,
    SolidificationModel,
)

from .automaton import AutomatonSolidification
from .driver import HotSwap, Rule, State, Step
from .finite_difference import FiniteDifferenceTemperature
from .heat_treatment import HeatTreatment
from .potts import PottsCoarsening
from .powder_and_pores import KeyholePores, MaterialState
from .rodgers import RodgersSolidification
from .stress import TemperatureForStress
from .temperature import (
    ConvolutionTemperature,
    DirectionalTemperature,
    UniformTemperature,
)
