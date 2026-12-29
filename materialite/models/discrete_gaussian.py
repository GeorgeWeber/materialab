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

import numpy as np
from scipy.special import ive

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
