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

from copy import copy

import numpy as np
from materialite.tensor import Order2SymmetricTensor, Vector

FACES = ("x-", "x+", "y-", "y+", "z-", "z+")


class LoadSchedule:
    """
    What is done to a Material over time.

    ``strain_increment``, ``stress_increment``, ``stress`` and ``stress_mask``
    describe the average load: see the ``from_...`` constructors. A solver with
    free surfaces (``SmallStrainFEM``) applies it to the faces of the Material:
    strain-controlled components move the faces and stress-controlled ones pull
    on them. ``with_face``, ``with_grips`` and ``with_periodic`` say more about
    the faces; each returns a new LoadSchedule.

    Parameters
    ----------
    faces : list, optional
        What ``with_face`` adds, in the order it was added.
    periodic : str, optional
        The directions in which the Material repeats. By default, the solver's
        own: all of them for ``SmallStrainFFT``, none for ``SmallStrainFEM``.
    """

    def __init__(
        self,
        strain_increment,
        stress_increment,
        stress,
        stress_mask,
        faces=(),
        periodic=None,
    ):
        self.faces = tuple(faces)
        self.periodic = periodic
        self.strain_increment = strain_increment
        self.stress_increment = stress_increment
        self.stress = stress
        self.stress_mask = stress_mask
        if np.any(np.logical_and(stress_mask != 1, stress_mask != 0)):
            raise ValueError("stress mask can only have zeros and ones")

    def with_face(self, face, displacement=None, traction=None, components=None):
        """
        Say what happens to one face of the Material.

        What is given here replaces what the average load says about that face.

        Parameters
        ----------
        face : {"x-", "x+", "y-", "y+", "z-", "z+"}
            The face at the low or high end of a direction.
        displacement : Vector or callable, optional
            Where the face is held: a Vector, the same everywhere, or
            ``displacement(points, time)``, where ``points`` is a Vector of the
            positions on the face, which returns a Vector for each of them.
        traction : Vector or callable, optional
            The force per area on the face, given like ``displacement``. It
            applies in the directions that are not held.
        components : str, optional
            The directions in which ``displacement`` holds the face, e.g. "z".
            By default, all three.

        Returns
        -------
        LoadSchedule
            A new schedule; this one is unchanged.

        Examples
        --------
        A tensile test with one end clamped::

            load_schedule = LoadSchedule.from_constant_uniaxial_strain_rate(
                1.0, "z"
            ).with_face("z-", displacement=Vector.zero())

        A bending test::

            def bend(points, time):
                return time * (points * Vector.Y) * Vector.X

            load_schedule = LoadSchedule.from_free_faces().with_face(
                "x+", displacement=bend, components="x"
            )
        """
        if face not in FACES:
            raise ValueError(f"face must be one of {FACES}, got {face!r}")
        if displacement is None and traction is None:
            raise ValueError("give a displacement or a traction for the face")
        if displacement is None:
            if components is not None:
                raise ValueError("components says where a displacement holds")
            components = ""
        elif components is None:
            components = "xyz"
        if not set(components) <= set("xyz"):
            raise ValueError(f"components must be made of x, y, z, got {components!r}")
        load_schedule = copy(self)
        load_schedule.faces = self.faces + (
            (face, displacement, traction, components),
        )
        return load_schedule

    def with_grips(self, direction="z"):
        """
        Grip the two faces at the ends of a direction, so that they don't slide.

        The average load still moves or pulls the faces along ``direction``.
        """
        sideways = "xyz".replace(direction, "")
        load_schedule = self
        for side in "-+":
            load_schedule = load_schedule.with_face(
                direction + side, displacement=Vector.zero(), components=sideways
            )
        return load_schedule

    def with_periodic(self, directions):
        """
        Make the Material repeat in the given directions, e.g. "xy" for a film.
        """
        if not set(directions) <= set("xyz"):
            raise ValueError(f"directions must be made of x, y, z, got {directions!r}")
        load_schedule = copy(self)
        load_schedule.periodic = directions
        return load_schedule

    @classmethod
    def from_free_faces(cls):
        """
        No average load, and every face free: a start for ``with_face``.
        """
        zero = Order2SymmetricTensor.zero()
        return cls.from_constant_rates(zero, zero, np.ones(6))

    @staticmethod
    def apply_stress_mask(strain, stress, stress_mask):
        return Order2SymmetricTensor(
            strain.components * (1 - stress_mask)
        ), Order2SymmetricTensor(stress.components * stress_mask)

    @classmethod
    def from_constant_rates(cls, strain_rate, stress_rate, stress_mask, start_time=0):
        strain_rate, stress_rate = cls.apply_stress_mask(
            strain_rate, stress_rate, stress_mask
        )
        f_dstrain = lambda t, dt: strain_rate * dt
        f_dstress = lambda t, dt: stress_rate * dt
        f_stress = lambda t, dt: stress_rate * (t + dt - start_time)
        return cls(f_dstrain, f_dstress, f_stress, stress_mask)

    @classmethod
    def from_constant_uniaxial_strain_rate(
        cls,
        magnitude=1.0,
        direction="z",
        start_time=0,
    ):
        strain_rates = {
            "x": [magnitude, 0, 0],
            "y": [0, magnitude, 0],
            "z": [0, 0, magnitude],
        }
        stress_masks = {"x": [0, 1, 1], "y": [1, 0, 1], "z": [1, 1, 0]}
        stress_mask = np.concatenate([stress_masks[direction], np.ones(3)])
        strain_rate = Order2SymmetricTensor(
            np.concatenate([strain_rates[direction], np.zeros(3)])
        )
        return cls.from_constant_rates(
            strain_rate, Order2SymmetricTensor.zero(), stress_mask, start_time
        )

    @classmethod
    def from_ramp(cls, times, strains, stresses, stress_mask):
        start_time = times[0]
        time_change = times[1] - start_time
        strains, stresses = cls.apply_stress_mask(strains, stresses, stress_mask)
        strain_rate = (strains[1] - strains[0]) / time_change
        stress_rate = (stresses[1] - stresses[0]) / time_change

        f_dstrain = lambda t, dt: strain_rate * dt
        f_dstress = lambda t, dt: stress_rate * dt
        f_stress = lambda t, dt: stress_rate * (t + dt - start_time) + stresses[0]

        return cls(f_dstrain, f_dstress, f_stress, stress_mask)

    @classmethod
    def from_cyclic_stress(
        cls,
        stress_amplitude,
        frequency,
        stress_mask=np.ones(6),
        start_time=0,
        ramp_rate=0,
    ):
        stress_amplitude = Order2SymmetricTensor(
            stress_amplitude.components * stress_mask
        )
        amplitude_function = (
            lambda t: stress_amplitude
            * (1 + ramp_rate * (t - start_time))
            * np.sin(2 * np.pi * frequency * (t - start_time))
        )
        f_dstrain = lambda t, dt: Order2SymmetricTensor.zero()
        f_dstress = lambda t, dt: amplitude_function(t + dt) - amplitude_function(t)
        f_stress = lambda t, dt: amplitude_function(t + dt)
        return cls(f_dstrain, f_dstress, f_stress, stress_mask)

    @classmethod
    def from_cyclic_strain(
        cls,
        strain_amplitude,
        frequency,
        stress_mask,
        start_time=0,
        ramp_rate=0,
    ):
        strain_amplitude = Order2SymmetricTensor(
            strain_amplitude.components * (1 - stress_mask)
        )
        amplitude_function = (
            lambda t: strain_amplitude
            * (1 + ramp_rate * (t - start_time))
            * np.sin(2 * np.pi * frequency * (t - start_time))
        )
        f_dstrain = lambda t, dt: amplitude_function(t + dt) - amplitude_function(t)
        f_dstress = lambda t, dt: Order2SymmetricTensor.zero()
        f_stress = lambda t, dt: Order2SymmetricTensor.zero()
        return cls(f_dstrain, f_dstress, f_stress, stress_mask)
