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

"""
Fields with their own equation, such as temperature, damage or a solute, on the grid of
a Material.

A field u is stored, moves and is made. For every part of the body, the change of what
it holds is what is made in it less what flows out of it, so that at every point

    capacity du/dt + div q = source
    q = -K (grad u + u grad U)

with a symmetric, positive semidefinite K (the conductivity: a number or a second order
tensor) and a potential U, the energy of one unit of the field divided by kT. Because

    grad u + u grad U = exp(-U) grad(exp(U) u),

nothing moves where u is proportional to exp(-U), and the equation for a = exp(U) u is
symmetric: conjugate gradients solve it, whatever K and U. Each load step is implicit
(backward Euler).

On the grid, the flow between neighboring points is that of the two half points in series,
fitted to the exponential of the potential [1], so that on any grid the rest state above
and the total of the field are kept to the tolerance of the solve. The off-diagonal
components of K act through the gradients of each point, averaged over its two sides.
Where they jump, at a boundary between grains or beside a pore, they converge with first
order only, and strong anisotropy can leave small values of the wrong sign.

[1]: D.L. Scharfetter, H.K. Gummel. Large-signal analysis of a silicon Read diode oscillator. IEEE Trans. Electron Devices, 1969, 16:64-77. doi: 10.1109/T-ED.1969.16566
"""

import warnings

import numpy as np
from materialite.models.coupled import Coupled
from materialite.models.model import Model
from materialite.tensor import Order2SymmetricTensor, Scalar
from scipy.fft import irfftn, rfftn


class FieldModel(Model):
    """
    A field with an equation that you write, such as temperature, a solute or a phase.

        capacity du/dt + div q = source,   q = -conductivity (grad u + u grad potential)

    Use it with material.run, or in Coupled with a stress solver and other fields.
    There are no derivatives to write.

    conductivity, capacity, source and potential are each a number, the label of a field
    of the Material, or a function ``f(fields)``. There ``fields[label]`` is a field of
    another model in Coupled, as it is now, or else of the Material, and
    ``fields[name]`` is this field. A function acts on each point by itself. The grid is
    periodic. The field "solid" is not looked at: to keep a field out of pores, make its
    conductivity zero there, such as ``lambda fields: 2.0 * fields["solid"]``.

    Parameters
    ----------
    name : str
        Label of the field.
    conductivity : number, Order2SymmetricTensor, str or function
        How readily it flows. A tensor, given here or returned by a function, is a
        property of the crystal, like a stiffness: it is turned with the field
        "orientation" of the Material, if it has one. A tensor field of the Material,
        named by its label, is used as it is.
    capacity : number, str or function, default 1.0
        Held per unit of the field and volume. 0 for a field that is at rest in every
        load step, such as damage. A capacity that depends on the field itself keeps
        the total only as well as the load steps are short.
    source : number, str or function, default 0.0
        Made per volume and time.
    potential : number, str or function, default 0.0
        Energy of one unit of the field, divided by kT. With nothing else going on, the
        field settles to be proportional to exp(-potential).
    initial : number or str, optional
        Value at the start. By default the field of the Material with this name, if it
        has one, or 0.
    bounds : pair of float, optional
        Smallest and largest value. What goes beyond is cut off, which does not keep
        the total. A source that removes faster the less there is can take a field
        below zero: bound a concentration with (0, np.inf).
    tolerance : float, optional
        In Coupled, the field is settled when what is left to change is expected to be
        below this. By default, one part in a million of the largest change in the load
        step.
    max_change : float, optional
        Largest change of the field at any point in one load step. A step that changes
        it more is redone shorter.
    end_time, initial_time_increment : float
        Used when the model runs alone. In Coupled, those of Coupled are used.

    Examples
    --------
    Hydrogen that gathers where a polycrystal is stretched, while it is pulled. Stress is
    in MPa, the partial molar volume of hydrogen in mm^3/mol and the gas constant in
    N mm/(mol K)::

        def pull(fields):
            return -2000.0 * fields["stress"].trace / 3 / (8314.0 * 300.0)

        hydrogen = FieldModel("hydrogen", diffusivity, potential=pull, initial=1.0)
        solver = SmallStrainFFT(load_schedule, constitutive_model=Elastic(stiffness))
        material = material.run(Coupled([solver, hydrogen], end_time=0.004))

    Conduction that changes with temperature::

        FieldModel("temperature", lambda fields: 10.0 + 0.01 * fields["temperature"])
    """

    # Largest remainder of each linear solve, relative to its source
    solver_tolerance = 1.0e-8
    # Solves in a load step when the equation depends on the field itself
    max_iterations = 50

    def __init__(
        self,
        name,
        conductivity,
        capacity=1.0,
        source=0.0,
        potential=0.0,
        initial=None,
        bounds=(-np.inf, np.inf),
        tolerance=None,
        max_change=None,
        end_time=1.0,
        initial_time_increment=None,
    ):
        self.name = name
        self.conductivity = conductivity
        self.capacity = capacity
        self.source = source
        self.potential = potential
        self.initial = initial
        self.bounds = bounds
        self.tolerance = tolerance
        self.max_changes = {} if max_change is None else {name: max_change}
        self.end_time = end_time
        self.initial_time_increment = initial_time_increment

    def run(self, material, **kwargs):
        """Run alone. The keyword arguments are those of Coupled.run."""
        alone = Coupled(
            [self],
            end_time=self.end_time,
            initial_time_increment=self.initial_time_increment,
        )
        return alone.run(material, **kwargs)

    def start(self, material):
        # The Material's fields don't change in a run, so each is extracted once
        self._of_material = fields_of(material)
        self._dimensions = material.dimensions
        self._spacing = material.spacing
        initial = self.initial
        if initial is None:
            initial = self.name if self.name in self._of_material else 0.0
        values = field_values(material, initial)
        self._field = Scalar(values.copy(), "p")
        return {self.name: self._field}

    def begin_step(self, time, time_increment, fields):
        self._kept = fields[self.name].components
        self._time_increment = time_increment
        self._changes = []  # from turn to turn, in this step

    def iterate(self, fields, settled):
        given = u = fields[self.name].components
        # those of the other models come before those of the Material
        fields = {**self._of_material, **fields}
        parameters = (self.conductivity, self.capacity, self.source, self.potential)
        # Without functions the equation is linear, and one solve is enough
        functions = any(callable(p) for p in parameters)
        for iteration in range(self.max_iterations):
            fields[self.name] = Scalar(u, "p")
            conductivity = self._value(self.conductivity, fields)
            if not isinstance(conductivity, Order2SymmetricTensor):
                conductivity = self._points(conductivity)
            elif not isinstance(self.conductivity, str) and "orientation" in fields:
                conductivity = conductivity.rotate(fields["orientation"])
            capacity = self._points(self._value(self.capacity, fields))
            stored = capacity / self._time_increment
            source = self._points(self._value(self.source, fields))
            potential = self._value(self.potential, fields)
            if not (np.isscalar(potential) and potential == 0):
                potential = self._points(potential)
            else:
                potential = None
            # How a source or a potential changes with the field: with nothing stored,
            # the source alone fixes the field. One that holds only rounding errors
            # must not be nudged by less than them
            largest = np.abs(u).max()
            if largest < 1.0e-12 and not np.any(stored):
                largest = 1.0
            nudge = 1.0e-7 * (np.abs(u) + 1.0e-7 * (largest or 1.0))
            # A potential that rises with the field holds it back. Taken only as it
            # was, a steep one would send each solve further past the solution
            stabilization = None
            if callable(self.potential) and potential is not None:
                fields[self.name] = Scalar(u + nudge, "p")
                rise = (self._points(self.potential(fields)) - potential) / nudge
                if np.any(rise > 0):
                    stabilization = np.maximum(rise, 0.0) * np.maximum(u, 0.0)
            # What the source loses as the field grows is taken implicitly
            loss = 0.0
            if callable(self.source):
                fields[self.name] = Scalar(u + nudge, "p")
                nudged = self._points(self.source(fields))
                loss = np.maximum((source - nudged) / nudge, 0.0)
                source = source + loss * u
            reaction, right_side = stored + loss, stored * self._kept + source
            if not np.all(np.isfinite(reaction) & np.isfinite(right_side)):
                raise ValueError(
                    f"the equation of {self.name!r} has values that are not numbers"
                )
            if not np.any(reaction):
                raise ValueError(
                    f"nothing fixes {self.name!r}: with capacity 0, its source has to "
                    "fall somewhere as it grows"
                )
            try:
                new = solve_field(
                    reaction,
                    conductivity,
                    right_side,
                    self._dimensions,
                    self._spacing,
                    guess=u,
                    tolerance=self.solver_tolerance,
                    potential=potential,
                    reference=self._kept,
                    stabilization=stabilization,
                )
            except RuntimeError as error:
                warnings.warn(f"{self.name!r}: {error}")
                return None
            change = np.abs(new - u).max()
            u = new
            # small next to what the load step changes, not next to the field itself
            # With a potential of its own, a field is found only as well as that is
            floor = 1.0e-14 if stabilization is None else 1.0e-9
            small = 1.0e-6 * np.abs(u - self._kept).max() + floor * np.abs(u).max()
            if not functions or (iteration and change <= small):
                break
        else:
            return None
        u = np.clip(u, *self.bounds)
        self._field = Scalar(u, "p")
        self._rounding = 1.0e-14 if stabilization is None else 1.0e-8
        return {self.name: self._field}, self._held(u, given)

    def _held(self, u, given):
        """
        Whether what is left to change from turn to turn is expected to be small. Fields
        that depend strongly on each other creep towards their values: each change is
        small long before what is left of them all is.
        """
        change = np.abs(u - given).max()
        self._changes.append(change)
        moved = np.abs(u - self._kept).max()
        if change <= 1.0e-9 * moved + self._rounding * np.abs(u).max():
            return True
        turns = min(len(self._changes) - 1, 3)
        if not turns:
            return False
        ratio = (change / max(self._changes[-1 - turns], 1.0e-300)) ** (1.0 / turns)
        limit = self.tolerance
        if limit is None:
            limit = 1.0e-6 * np.abs(u - self._kept).max()
        return change / (1.0 - min(ratio, 0.9999)) <= limit

    def accept(self):
        return np.inf

    def outputs(self, output_variables, final):
        return {self.name: self._field}

    @staticmethod
    def _value(parameter, fields):
        if callable(parameter):
            return parameter(fields)
        if isinstance(parameter, str):
            return fields[parameter]
        return parameter

    def _points(self, value):
        """One number for each point."""
        value = getattr(value, "components", value)
        return np.broadcast_to(np.asarray(value, dtype=float), self._field.shape)


def fields_of(material):
    """The fields of a Material, as the functions of models get them. A field with
    several times gives its last one."""
    fields = dict()
    for label in material.get_fields():
        value = material.extract(label)
        if "t" in getattr(value, "dims_str", ""):
            value = value[:, -1]
        fields[label] = value
    return fields


def field_values(material, value):
    """One value for each point, from a number or the label of a field of the Material.
    A field with several times gives its last one."""
    if isinstance(value, str):
        value = material.extract(value)
        value = getattr(value, "components", value)
        if np.ndim(value) == 2:
            value = value[:, -1]
    return np.broadcast_to(np.asarray(value, dtype=float), material.num_points)


def solve_field(
    reaction,
    diffusion,
    source,
    dimensions,
    spacing,
    guess=None,
    tolerance=1.0e-8,
    potential=None,
    reference=None,
    stabilization=None,
):
    """
    Solve ``reaction * u - div(diffusion (grad u + u grad potential)) = source`` on a
    periodic grid.

    Finite differences between neighboring points, as in the "staggered" scheme of
    SmallStrainFFT. Between two points the diffusion is the harmonic mean of theirs, so
    nothing flows into a point without diffusion, such as a pore.

    Parameters
    ----------
    reaction, source : float or array
        One number, or one for each point. reaction can't be negative, and has to be
        positive somewhere.
    diffusion : float, array or Order2SymmetricTensor
        One number, one for each point, or a positive semidefinite tensor (in the axes
        of the grid), for all points or for each.
    dimensions, spacing : array
        Those of the Material.
    guess : array, optional
        A first guess of u, such as the last solution.
    tolerance : float, default 1.0e-8
        Largest remainder of the equation, relative to the source.
    potential : array, optional
        One number for each point. Without source and reaction, u would be
        proportional to exp(-potential). It can't vary by more than 40 (times kT), and
        u is resolved to about the tolerance times its largest value.
    reference : array, optional
        A u that the solution is close to, such as that at the start of a load step.
        The remainder is then also small next to that of reference, so that a small
        change of a large value is not lost.
    stabilization : array, optional
        One number for each point, at least 0, that multiplies the diffusion of the
        change from guess (of u exp(potential)) and of nothing else. It damps an
        iteration on the potential, and does nothing where guess is the solution.

    Returns
    -------
    u : array
        One value for each point.

    Examples
    --------
    Smooth a field over a length, to give a model a length scale::

        smooth = solve_field(1.0, length**2, values, material.dimensions, material.spacing)
    """
    grid = tuple(int(n) for n in dimensions)
    num_points = int(np.prod(grid))
    reaction, source = (
        np.broadcast_to(np.asarray(v, dtype=float), num_points).reshape(grid)
        for v in (reaction, source)
    )
    if isinstance(diffusion, Order2SymmetricTensor):
        tensor = np.broadcast_to(diffusion.cartesian, (num_points, 3, 3))
        smallest = np.linalg.eigvalsh(tensor).min()
        if smallest < -1.0e-12 * np.abs(tensor).max():
            raise ValueError("diffusion can't have negative eigenvalues")
        tensor = tensor.reshape(grid + (3, 3))
        normal = [np.maximum(tensor[..., a, a], 0.0) for a in range(3)]
    else:
        tensor = None
        diffusion = np.broadcast_to(np.asarray(diffusion, dtype=float), num_points)
        normal = [diffusion.reshape(grid)] * 3
    if np.any(reaction < 0) or any(np.any(k < 0) for k in normal):
        raise ValueError("reaction and diffusion can't be negative")
    if not np.any(reaction):
        raise ValueError("reaction has to be positive somewhere")

    # With a potential, solve for a = u / weight, whose equation is symmetric
    weight = 1.0
    if potential is not None:
        potential = np.asarray(potential, dtype=float).reshape(grid)
        potential = potential - potential.min()
        if not potential.max() <= 40.0:
            raise ValueError("the potential can't vary by more than 40 (times kT)")
        weight = np.exp(-potential)

    axes = [a for a in range(3) if grid[a] > 1]
    coupled = tensor is not None and any(
        np.any(tensor[..., a, b]) for a in axes for b in axes if a != b
    )
    # The flow between each point and the next one along each axis, and for the
    # off-diagonal components, how the gradient splits between the two
    faces, shares = dict(), dict()
    for axis in axes:
        here = normal[axis]
        there = np.roll(here, -1, axis)
        total = np.where(here + there > 0, here + there, 1.0)
        mean = 2.0 * here * there / total
        fit, ahead, behind = 1.0, 1.0, 1.0
        if potential is not None:
            step = np.roll(potential, -1, axis) - potential
            ahead, behind = _bernoulli(step), _bernoulli(-step)
            fit = weight * ahead
        faces[axis] = mean * fit / spacing[axis] ** 2
        if coupled:
            shares[axis] = (
                2.0 * there / total * np.sqrt(ahead),
                np.roll(2.0 * here / total * np.sqrt(behind), 1, axis),
            )
    if coupled:
        weighted = tensor * np.asarray(weight)[..., None, None]
    reaction = reaction * weight
    damping = dict()
    if stabilization is not None:
        stabilization = np.asarray(stabilization, dtype=float).reshape(grid)
        for axis in axes:
            between = 0.5 * (stabilization + np.roll(stabilization, -1, axis))
            damping[axis] = faces[axis] * between
            faces[axis] = faces[axis] + damping[axis]

    def matvec(a):
        a = a.reshape(grid)
        result = reaction * a
        for axis, face in faces.items():
            flow = face * (a - np.roll(a, -1, axis))
            result += flow - np.roll(flow, 1, axis)
        if coupled:
            # the gradient at each point, from its two sides
            gradient = dict()
            for axis, (ahead, behind) in shares.items():
                difference = (np.roll(a, -1, axis) - a) / spacing[axis]
                gradient[axis] = 0.5 * (
                    ahead * difference + behind * np.roll(difference, 1, axis)
                )
            for axis, (ahead, behind) in shares.items():
                flux = sum(
                    weighted[..., axis, b] * gradient[b] for b in axes if b != axis
                )
                flux = 0.5 * flux / spacing[axis]
                result += np.roll(ahead * flux, 1, axis) - ahead * flux
                result += behind * flux - np.roll(behind * flux, -1, axis)
        return result.ravel()

    # Preconditioner: the same equation with average coefficients, solved by FFT.
    # With a potential, for u / sqrt(weight), whose coefficients don't vary with it
    scale = np.broadcast_to(np.sqrt(weight), grid)
    angles = np.meshgrid(
        2.0 * np.pi * np.fft.fftfreq(grid[0]),
        2.0 * np.pi * np.fft.fftfreq(grid[1]),
        2.0 * np.pi * np.fft.rfftfreq(grid[2]),
        indexing="ij",
    )
    symbol = (reaction / scale**2).mean() + sum(
        (face / (scale * np.roll(scale, -1, axis))).mean()
        * (2.0 - 2.0 * np.cos(angles[axis]))
        for axis, face in faces.items()
    )
    if coupled:
        cross = sum(
            tensor[..., a, b].mean()
            * np.sin(angles[a])
            * np.sin(angles[b])
            / (spacing[a] * spacing[b])
            for a in axes
            for b in axes
            if a != b
        )
        symbol = np.maximum(symbol + cross, 0.1 * symbol)

    def precondition(r):
        r = r.reshape(grid) / scale
        return (irfftn(rfftn(r) / symbol, grid, axes=(0, 1, 2)) / scale).ravel()

    weight = np.broadcast_to(weight, grid).ravel()
    start = None
    if guess is not None:
        start = np.asarray(guess, dtype=float).ravel() / weight
    source = source.ravel()
    if damping and start is not None:
        # The damping acts on the change alone, so the guess has it on both sides
        before = start.reshape(grid)
        for axis, face in damping.items():
            flow = face * (before - np.roll(before, -1, axis))
            source = source + (flow - np.roll(flow, 1, axis)).ravel()
    limit = None
    if reference is not None:
        size = np.linalg.norm(source)
        left = np.linalg.norm(source - matvec(np.asarray(reference) / weight))
        # not below what rounding leaves of the equation
        limit = max(min(tolerance * size, 1.0e-6 * left), 1.0e-13 * size)
    solution = conjugate_gradient(
        matvec, precondition, source, tolerance, start, limit=limit
    )
    return solution * weight


def _bernoulli(x):
    """x / (exp(x) - 1), which is 1 at x = 0."""
    return np.divide(x, np.expm1(x), out=np.ones_like(x), where=x != 0)


def conjugate_gradient(
    matvec, precondition, b, tolerance, guess=None, max_iterations=5000, limit=None
):
    """
    Preconditioned conjugate gradients for a symmetric positive definite operator.
    Stops when the remainder is below tolerance times the norm of b, or below limit.
    """
    if not np.any(b):
        return np.zeros_like(b)
    x = np.zeros_like(b) if guess is None else guess.copy()
    r = b - matvec(x) if guess is not None else b.copy()
    if limit is None:
        limit = tolerance * np.linalg.norm(b)
    if not np.isfinite(limit):  # any guess would pass
        raise RuntimeError("conjugate gradients: the numbers overflow")
    z = precondition(r)
    p = z
    rz = r @ z
    for _ in range(max_iterations):
        if np.linalg.norm(r) <= limit:
            return x
        Ap = matvec(p)
        curvature = p @ Ap
        if not curvature > 0:  # not positive definite, or not a number
            break
        step = rz / curvature
        x += step * p
        r -= step * Ap
        z = precondition(r)
        rz, previous = r @ z, rz
        p = z + (rz / previous) * p
    raise RuntimeError("conjugate gradients did not converge")
