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

"""Fields with their own equation, such as damage or temperature, on the grid of a Material."""

import numpy as np
from scipy.fft import irfftn, rfftn


def field_values(material, value):
    """One value for each point, from a number or the label of a field of the Material."""
    if isinstance(value, str):
        value = material.extract(value)
        value = getattr(value, "components", value)
    return np.broadcast_to(np.asarray(value, dtype=float), material.num_points)


def solve_field(
    reaction,
    diffusion,
    source,
    dimensions,
    spacing,
    guess=None,
    tolerance=1.0e-8,
):
    """
    Solve ``reaction * u - div(diffusion * grad u) = source`` on a periodic grid.

    Finite differences between neighboring points, as in the "staggered" scheme of
    SmallStrainFFT. Between two points the diffusion is the harmonic mean of theirs, so
    nothing flows into a point without diffusion, such as a pore.

    Parameters
    ----------
    reaction, diffusion, source : float or array
        One number, or one for each point. reaction and diffusion can't be negative,
        and reaction has to be positive somewhere.
    dimensions, spacing : array
        Those of the Material.
    guess : array, optional
        A first guess of u, such as the last solution.
    tolerance : float, default 1.0e-8
        Largest remainder of the equation, relative to the source.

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
    reaction, diffusion, source = (
        np.broadcast_to(np.asarray(v, dtype=float), np.prod(grid)).reshape(grid)
        for v in (reaction, diffusion, source)
    )
    if np.any(reaction < 0) or np.any(diffusion < 0) or not np.any(reaction):
        raise ValueError(
            "reaction and diffusion can't be negative, and reaction has to be positive somewhere"
        )
    # The diffusion between each point and the next one along each axis
    faces = dict()
    for axis in (a for a in range(3) if grid[a] > 1):
        neighbor = np.roll(diffusion, -1, axis)
        total = diffusion + neighbor
        faces[axis] = (
            np.where(
                total > 0, 2.0 * diffusion * neighbor / np.where(total > 0, total, 1), 0
            )
            / spacing[axis] ** 2
        )

    def matvec(u):
        u = u.reshape(grid)
        result = reaction * u
        for axis, face in faces.items():
            flow = face * (u - np.roll(u, -1, axis))
            result += flow - np.roll(flow, 1, axis)
        return result.ravel()

    # Preconditioner: the same equation with average coefficients, solved by FFT
    frequencies = np.meshgrid(
        np.fft.fftfreq(grid[0]),
        np.fft.fftfreq(grid[1]),
        np.fft.rfftfreq(grid[2]),
        indexing="ij",
    )
    symbol = reaction.mean() + sum(
        face.mean() * (2.0 - 2.0 * np.cos(2.0 * np.pi * frequencies[axis]))
        for axis, face in faces.items()
    )

    def precondition(r):
        return irfftn(rfftn(r.reshape(grid)) / symbol, grid, axes=(0, 1, 2)).ravel()

    start = None if guess is None else np.asarray(guess, dtype=float).ravel()
    return conjugate_gradient(matvec, precondition, source.ravel(), tolerance, start)


def conjugate_gradient(
    matvec, precondition, b, tolerance, guess=None, max_iterations=5000
):
    """
    Preconditioned conjugate gradients for a symmetric positive definite operator.
    Stops when the remainder is below tolerance times the norm of b.
    """
    if not np.any(b):
        return np.zeros_like(b)
    x = np.zeros_like(b) if guess is None else guess.copy()
    r = b - matvec(x) if guess is not None else b.copy()
    limit = tolerance * np.linalg.norm(b)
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
