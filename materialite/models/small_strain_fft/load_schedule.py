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

import numpy as np
from materialite.tensor import Order2SymmetricTensor, Order4SymmetricTensor, Vector


class LoadSchedule:
    """
    The average strain and stress of a Material over time.

    The average strain is prescribed along the tensors in ``strain_along``, and the
    average stress in everything perpendicular to them. So each direction has either
    a strain or a stress, never both. With one tensor A and no stress given, the
    stress is a multiple of A: A = n(x)n is uniaxial stress along n. Note that
    ``strain_along=a * xx + b * yy`` keeps the two stresses in the ratio a : b, while
    ``strain_along=[xx, yy]`` prescribes the two strains each by itself.

    The constructors take a strain, a stress or both. With a strain alone, all of the
    strain is prescribed. With a stress alone, all of the stress is. With
    ``strain_along``, the strain must lie along it, and the part of the stress along
    it is ignored, being whatever the strain needs.

    ``stress_mask`` says the same for directions along the axes: one for each
    component, in the order xx, yy, zz, yz, xz, xy, that is 1 if its stress is given.

    Examples
    --------
    With ``outer = Order2SymmetricTensor.from_tensor_product``::

        # Pull along (1, 1, 1), the sides free
        LoadSchedule.from_constant_uniaxial_strain_rate(1e-3, Vector([1, 1, 1]))

        # Shear with all six strains prescribed, or with the other stresses free
        shear = 1e-3 * outer(Vector.X, Vector.Y)
        LoadSchedule.from_constant_rates(shear)
        LoadSchedule.from_constant_rates(shear, strain_along=shear)

        # Two axes strained, the rest free
        xx, yy = outer(Vector.X, Vector.X), outer(Vector.Y, Vector.Y)
        LoadSchedule.from_constant_rates(1e-3 * xx + 5e-4 * yy, strain_along=[xx, yy])

        # Unload to zero stress, after a run with remember=True
        LoadSchedule.from_ramp(
            [0.0, 1.0],
            stresses=[material.extract("stress").mean(), Order2SymmetricTensor.zero()],
        )

        # A fixed stress state, here of triaxiality 1: the stresses stay 5 : 2 : 2
        state = 5 * outer(Vector.X, Vector.X) + 2 * outer(Vector.Y, Vector.Y)
        state = state + 2 * outer(Vector.Z, Vector.Z)
        LoadSchedule.from_constant_rates(2e-4 * state, strain_along=state)

        # Hold a stress for a hundred units of time
        stress = 100.0 * outer(Vector.X, Vector.X)
        LoadSchedule.from_ramp([0.0, 100.0], stresses=[stress, stress])
    """

    def __init__(
        self,
        strain_increment,
        stress_increment,
        stress,
        stress_mask=None,
        *,
        strain_along=None,
    ):
        self.strain_increment = strain_increment
        self.stress_increment = stress_increment
        self.stress = stress
        self.stress_mask = None if stress_mask is None else np.asarray(stress_mask)
        self.strain_along = strain_along
        self._get_stress_basis(self.stress_mask, strain_along)  # refuse it here

    @property
    def stress_basis(self):
        """Orthonormal columns that span the directions whose stress is given."""
        return self._get_stress_basis(self.stress_mask, self.strain_along)

    @property
    def stress_projector(self):
        """Takes a tensor to its part in the directions whose stress is given."""
        basis = self.stress_basis
        return Order4SymmetricTensor(basis @ basis.T)

    @staticmethod
    def _get_stress_basis(stress_mask, strain_along):
        if (stress_mask is None) == (strain_along is None):
            raise ValueError("give either stress_mask or strain_along")
        if strain_along is None:
            stress_mask = np.asarray(stress_mask)
            if stress_mask.shape != (6,) or not np.isin(stress_mask, (0, 1)).all():
                raise ValueError("stress mask has six entries, each zero or one")
            return np.eye(6)[:, np.flatnonzero(stress_mask)]
        if not isinstance(strain_along, (list, tuple)):
            strain_along = [strain_along]
        if not all(
            isinstance(a, Order2SymmetricTensor)
            and not a.dims_str
            and np.isfinite(a.components).all()
            and np.any(a.components)
            for a in strain_along
        ):
            raise ValueError(
                "strain_along takes an Order2SymmetricTensor that is not zero, or a list "
                "of them"
            )
        spanning = np.reshape([a.components for a in strain_along], (-1, 6)).T
        directions, sizes, _ = np.linalg.svd(spanning)
        rank = np.sum(sizes > 1.0e-10 * sizes.max(initial=0.0))
        return directions[:, rank:]

    @staticmethod
    def apply_stress_mask(strain, stress, stress_mask):
        """The parts of a strain and a stress that are prescribed. stress_mask is six
        zeros and ones, or the projector onto the directions whose stress is given."""
        if np.ndim(stress_mask) == 1:
            stress_mask = np.diag(stress_mask)
        return Order2SymmetricTensor(
            strain.components - strain.components @ stress_mask
        ), Order2SymmetricTensor(stress.components @ stress_mask)

    @classmethod
    def _control(cls, strain, stress, stress_mask, strain_along):
        """The parts of a constructor's strain and stress that are prescribed (either
        may be None, for zero), and the arguments that say how the load is controlled.
        """
        if stress_mask is None and strain_along is None:
            if (strain is None) == (stress is None):
                raise ValueError(
                    "say along which tensors the strain is prescribed, with "
                    "strain_along"
                )
            stress_mask = np.zeros(6) if stress is None else np.ones(6)
        basis = cls._get_stress_basis(stress_mask, strain_along)
        projector = basis @ basis.T
        strain = Order2SymmetricTensor.zero() if strain is None else strain
        stress = Order2SymmetricTensor.zero() if stress is None else stress
        if strain_along is not None:
            outside = np.abs(strain.components @ projector).max()
            if outside > 1.0e-8 * np.abs(strain.components).max():
                raise ValueError(
                    "the strain has a part outside strain_along, where the stress is "
                    "prescribed instead"
                )
            # Part of a stress may go, as of a pressure, but not all of it
            left = np.abs(stress.components @ projector).max()
            if (
                np.any(stress.components)
                and left <= 1.0e-12 * np.abs(stress.components).max()
            ):
                raise ValueError(
                    "the stress lies along strain_along, where the strain is "
                    "prescribed, so none of it would act"
                )
        strain, stress = cls.apply_stress_mask(strain, stress, projector)
        return strain, stress, dict(stress_mask=stress_mask, strain_along=strain_along)

    @classmethod
    def from_constant_rates(
        cls,
        strain_rate=None,
        stress_rate=None,
        stress_mask=None,
        start_time=0,
        *,
        strain_along=None,
    ):
        """Strain and stress that grow from zero at constant rates."""
        strain_rate, stress_rate, control = cls._control(
            strain_rate, stress_rate, stress_mask, strain_along
        )
        f_dstrain = lambda t, dt: strain_rate * dt
        f_dstress = lambda t, dt: stress_rate * dt
        f_stress = lambda t, dt: stress_rate * (t + dt - start_time)
        return cls(f_dstrain, f_dstress, f_stress, **control)

    @classmethod
    def from_constant_uniaxial_strain_rate(
        cls,
        magnitude=1.0,
        direction="z",
        start_time=0,
    ):
        """
        Strain at a constant rate along one direction, without stress in any other.

        Parameters
        ----------
        magnitude : float
            The strain rate along the direction.
        direction : {"x", "y", "z"} or Vector
            An axis, or any other direction as a Vector of any length.
        """
        if not isinstance(direction, str):
            n = Vector(direction)
            if n.dims_str or not np.any(n.components):
                raise ValueError("direction must be one vector that is not zero")
            along = Order2SymmetricTensor.from_tensor_product(n.unit, n.unit)
            return cls.from_constant_rates(
                magnitude * along, start_time=start_time, strain_along=along
            )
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
    def from_ramp(
        cls, times, strains=None, stresses=None, stress_mask=None, *, strain_along=None
    ):
        """
        Strain and stress that change at constant rates between two times.

        strains and stresses give the values at the two times, each as a list of two
        tensors or one tensor with two rows. Only the change of a strain counts; the
        stresses are the values themselves.
        """
        start_time = times[0]
        time_change = times[1] - start_time
        given = [
            None if ends is None else cls._join_ends(ends)
            for ends in (strains, stresses)
        ]
        strains, stresses, control = cls._control(*given, stress_mask, strain_along)
        # Either was None: zero at both ends
        strains, stresses = [
            x if x.dims_str else x.repeat(2) for x in (strains, stresses)
        ]
        strain_rate = (strains[1] - strains[0]) / time_change
        stress_rate = (stresses[1] - stresses[0]) / time_change

        f_dstrain = lambda t, dt: strain_rate * dt
        f_dstress = lambda t, dt: stress_rate * dt
        f_stress = lambda t, dt: stress_rate * (t + dt - start_time) + stresses[0]

        return cls(f_dstrain, f_dstress, f_stress, **control)

    @staticmethod
    def _join_ends(ends):
        """The two ends of a ramp as one tensor with two rows."""
        if isinstance(ends, Order2SymmetricTensor) and ends.shape == (2,):
            return ends
        if (
            isinstance(ends, (list, tuple))
            and len(ends) == 2
            and all(
                isinstance(end, Order2SymmetricTensor) and not end.dims_str
                for end in ends
            )
        ):
            return Order2SymmetricTensor(np.stack([end.components for end in ends]))
        raise ValueError(
            "give a ramp its value at both times, each one tensor. The average stress "
            'of a run is material.extract("stress").mean("p"), with [-1] after it if '
            "the run had output_times"
        )

    @classmethod
    def from_cyclic_stress(
        cls,
        stress_amplitude,
        frequency,
        stress_mask=None,
        start_time=0,
        ramp_rate=0,
        *,
        strain_along=None,
    ):
        """A stress that swings as a sine, with an amplitude that may grow."""
        _, stress_amplitude, control = cls._control(
            None, stress_amplitude, stress_mask, strain_along
        )
        amplitude_function = (
            lambda t: stress_amplitude
            * (1 + ramp_rate * (t - start_time))
            * np.sin(2 * np.pi * frequency * (t - start_time))
        )
        f_dstrain = lambda t, dt: Order2SymmetricTensor.zero()
        f_dstress = lambda t, dt: amplitude_function(t + dt) - amplitude_function(t)
        f_stress = lambda t, dt: amplitude_function(t + dt)
        return cls(f_dstrain, f_dstress, f_stress, **control)

    @classmethod
    def from_cyclic_strain(
        cls,
        strain_amplitude,
        frequency,
        stress_mask=None,
        start_time=0,
        ramp_rate=0,
        *,
        strain_along=None,
    ):
        """A strain that swings as a sine, with an amplitude that may grow. Stresses
        that are prescribed stay at zero."""
        strain_amplitude, _, control = cls._control(
            strain_amplitude, None, stress_mask, strain_along
        )
        amplitude_function = (
            lambda t: strain_amplitude
            * (1 + ramp_rate * (t - start_time))
            * np.sin(2 * np.pi * frequency * (t - start_time))
        )
        f_dstrain = lambda t, dt: amplitude_function(t + dt) - amplitude_function(t)
        f_dstress = lambda t, dt: Order2SymmetricTensor.zero()
        f_stress = lambda t, dt: Order2SymmetricTensor.zero()
        return cls(f_dstrain, f_dstress, f_stress, **control)
