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


"""The discrete Gaussian kernel, which conducts heat on a grid by the right amount.

A Gaussian sampled at the grid points spreads heat too little when its standard
deviation is under about one grid point: at 0.49 of a point it has 84 % of the
variance it should have. The discrete Gaussian of Lindeberg (IEEE Trans. Pattern
Anal. Mach. Intell. 12, 1990, p. 234) is the solution of the heat equation that
is continuous in time and discrete in space. Its variance is exactly the one
asked for, however small, and smoothing twice by half a step is the same as
smoothing once by a whole step.
"""

import numba
import numpy as np
from materialite.models.convolution_steps import threads_for
from scipy.special import ive

# Points of a row that stay in the fast memory of the CPU
_PIECE = 512

_cache = {}


def discrete_gaussian_weights(variance, tail=1e-12):
    """Weights at the grid points -radius to radius, which add up to one.

    Parameters
    ----------
    variance : float
        The variance of the kernel in grid points squared. For heat conduction
        over a time step dt it is 2 * diffusivity * dt / spacing**2.
    tail : float
        The weights beyond the radius, which are left out, add up to less than
        this. The others are scaled to add up to one, so no heat is lost.
    """
    variance = float(variance)
    if not np.isfinite(variance) or variance < 0:
        raise ValueError(f"The variance of the kernel is {variance}, but it is >= 0.")
    key = (variance, tail)
    if key not in _cache:
        if len(_cache) > 1000:
            _cache.clear()
        # ive(n, t) = exp(-t) * I_n(t) is the weight at n, and all of them add up
        # to one. Widen until what is left out is below the tail
        radius = int(np.ceil(4 * np.sqrt(variance))) + 1
        while True:
            weights = ive(np.abs(np.arange(-radius, radius + 1)), variance)
            if not np.all(np.isfinite(weights)):
                # ive gives no number above a variance of about 1e9
                raise ValueError(
                    f"The variance of the kernel is {variance:.3g} grid points "
                    "squared, which is too large to work out its weights. Heat "
                    "would spread over thousands of grid points in one time step."
                )
            if 1.0 - weights.sum() < tail:
                break
            radius *= 2
        weights = weights / weights.sum()
        weights.setflags(write=False)  # the same array is given out each time
        _cache[key] = weights
    return _cache[key]


def smooth_window(values, weights, outside, out=None):
    """Smooth a 3D array along each axis with symmetric weights, on a CPU.

    This is ``scipy.ndimage.correlate1d`` along x, y and z, with the same result and
    several times faster. It runs on as many threads as Numba is set to use, or fewer for
    a small window, and the result does not depend on how many.

    Parameters
    ----------
    values : array, shape (nx, ny, nz)
    weights : array
        An odd number of weights, the same from both ends.
    outside : float
        The value beyond the sides along x and y. The ends along z reflect.
    out : array, optional
        Where to put the result, not the memory of ``values``. On a fine grid a new
        array at every call takes a good part of the time.
    """
    values = np.ascontiguousarray(values, dtype=float)
    outside = float(outside)
    nx, ny, nz = values.shape
    if values.size == 0:
        # Nothing to smooth, as for a laser below the Material
        return np.empty_like(values) if out is None else out
    radius = len(weights) // 2
    x, y, z = (np.arange(-radius, n + radius) for n in values.shape)
    # The point that each place along an axis stands for, or -1 for the outside
    x[(x < 0) | (x >= nx)] = -1
    y[(y < 0) | (y >= ny)] = -1
    z %= 2 * nz
    z = np.minimum(z, 2 * nz - 1 - z)

    smooth = np.empty_like(values) if out is None else out
    rows, smooth_rows = (a.reshape(nx, ny * nz) for a in (values, smooth))
    with threads_for(values.size):
        _smooth_pieces(rows, weights, x, outside, smooth_rows)
        _smooth_planes(smooth, weights, y, z, outside)
    return smooth


@numba.njit(cache=True, parallel=True)
def _smooth_pieces(rows, weights, places, outside, smooth):
    """Smooth along the first axis, with pieces of the rows shared out to threads."""
    width = rows.shape[1]
    for piece in numba.prange((width + _PIECE - 1) // _PIECE):
        start = piece * _PIECE
        end = min(start + _PIECE, width)
        _smooth_rows(rows, weights, places, outside, smooth, start, end)


@numba.njit(cache=True, parallel=True)
def _smooth_planes(values, weights, y, z, outside):
    """Smooth along the second and third axis, in place."""
    num_planes, ny, nz = values.shape
    for i in numba.prange(num_planes):
        plane = np.empty((ny, nz))
        # Turned around, so that whole rows are added up along z too
        turned, smooth = np.empty((nz, ny)), np.empty((nz, ny))
        _smooth_rows(values[i], weights, y, outside, plane, 0, nz)
        for j in range(ny):
            for k in range(nz):
                turned[k, j] = plane[j, k]
        _smooth_rows(turned, weights, z, outside, smooth, 0, ny)
        for j in range(ny):
            for k in range(nz):
                values[i, j, k] = smooth[k, j]


@numba.njit(cache=True)
def _smooth_rows(rows, weights, places, outside, smooth, first, last):
    """Smooth along the first axis: each new row is a weighted sum of rows.

    Only the points ``first`` to ``last`` of the rows, without the last.

    The terms are added in the order of SciPy, from the ends of the kernel to its
    middle, so that the rounding is the same too.
    """
    num_rows = len(rows)
    radius = len(weights) // 2
    beyond = np.full(_PIECE, outside)
    for start in range(first, last, _PIECE):
        end = min(start + _PIECE, last)
        n = end - start
        for i in range(num_rows):
            new = smooth[i, start:end]
            here, w0 = rows[places[i + radius], start:end], weights[radius]
            for k in range(n):
                new[k] = here[k] * w0
            # The places of the pairs, from the ends of the kernel to its middle.
            # They are looked up here: a function for it makes this twice as slow
            m, m_after = i, i + 2 * radius
            # Four pairs at once, so that the sums are loaded and stored less often
            while m + 4 <= i + radius:
                pa, pb = places[m], places[m_after]
                a0 = rows[pa, start:end] if pa >= 0 else beyond[:n]
                b0 = rows[pb, start:end] if pb >= 0 else beyond[:n]
                pa, pb = places[m + 1], places[m_after - 1]
                a1 = rows[pa, start:end] if pa >= 0 else beyond[:n]
                b1 = rows[pb, start:end] if pb >= 0 else beyond[:n]
                pa, pb = places[m + 2], places[m_after - 2]
                a2 = rows[pa, start:end] if pa >= 0 else beyond[:n]
                b2 = rows[pb, start:end] if pb >= 0 else beyond[:n]
                pa, pb = places[m + 3], places[m_after - 3]
                a3 = rows[pa, start:end] if pa >= 0 else beyond[:n]
                b3 = rows[pb, start:end] if pb >= 0 else beyond[:n]
                w0, w1 = weights[m - i], weights[m - i + 1]
                w2, w3 = weights[m - i + 2], weights[m - i + 3]
                for k in range(n):
                    total = new[k] + (a0[k] + b0[k]) * w0
                    total = total + (a1[k] + b1[k]) * w1
                    total = total + (a2[k] + b2[k]) * w2
                    new[k] = total + (a3[k] + b3[k]) * w3
                m, m_after = m + 4, m_after - 4
            while m < i + radius:
                pa, pb, w0 = places[m], places[m_after], weights[m - i]
                a0 = rows[pa, start:end] if pa >= 0 else beyond[:n]
                b0 = rows[pb, start:end] if pb >= 0 else beyond[:n]
                for k in range(n):
                    new[k] += (a0[k] + b0[k]) * w0
                m, m_after = m + 1, m_after - 1
