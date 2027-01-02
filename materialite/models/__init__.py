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

from materialite.models.model import Model

from .beam_shape import BeamShape
from .boundary_migration_model import BoundaryMigrationModel
from .decoupled_crystal_elasticity import DecoupledCrystalElasticity
from .far_field import FarFieldDiffraction, FindGrains, PlaceGrains, Reflections
from .front_morphology import FrontMorphology
from .grain_coarsening_model import GrainCoarseningModel
from .laser_path import LaserPath
from .memory import forget
from .metal_and_beam import Beam, Metal
from .cycle_jump import CycleJump
from .nucleation_model import NucleationModel
from .recovery_model import RecoveryModel
from .rosenthal_solidification_model import RosenthalSolidificationModel
from .place_orientations import PlaceOrientations
from .taylor_model import TaylorModel
from .registration import Registration, SolidStrain
from .crop import Crop
from .solidification_conditions import (
    FieldTemperature,
    RosenthalTemperature,
    SolidificationConditions,
)
from .solidification_model import SolidificationModel
from .coupled import Coupled
from .damage import Damage
from .field import FieldModel, solve_field
from .heat_conduction import HeatConduction
from .recorded_temperature import RecordedTemperature
