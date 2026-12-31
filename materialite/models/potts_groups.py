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
Grain coarsening with the Potts model, many points at a time, on a CPU or a GPU.

The rule is that of ``GrainCoarseningModel``: a point tries to take the grain of a
random neighbor. The points of a group are four apart along x, y and z, which gives 64
groups in 3D and 16 in 2D. No two points of a group are neighbors, so they can try at
the same time without seeing each other.

Only the order of the tries differs from a model that picks one point at a time, and
that order sets how fast grains grow. If every point tries once per sweep, grains grow
1.5 to 1.9 times faster than with points picked at random. The factor depends on the
mobility, so a constant can't correct it. Here each group is drawn at random, and may
come again before others had a turn. Then grains grow as fast as with random points, to
about 1 %.

Groups of points two apart are enough to keep neighbors out, and run about twice as
fast. But then so many points share the luck of the draw that runs scatter more, and
grains grow about 3 % slower.
"""

import numpy as np
from materialite.models.solidification_gpu import get_cupy
from numba import njit, prange, uint32, uint64

# Distance between the points of a group along x, y and z. With 1 they would touch
_APART = 4
_BLOCK = 256
_CODE = r"""
// Two random numbers that depend only on the point, the draw and the seed: Philox
// 2x32 with 10 rounds (Salmon et al. 2011), as in _get_luck
__device__ inline void get_luck(unsigned &a, unsigned &b, unsigned key) {
    for (int i = 0; i < 10; i++) {
        const unsigned high = __umulhi(0xD256D193u, a), low = 0xD256D193u * a;
        a = high ^ key ^ b;
        b = low;
        key += 0x9E3779B9u;
    }
}

extern "C" __global__ void try_group(
    int *grid, const float *mobility, const double *factors, const double share,
    const int ox, const int oy, const int oz, const int nx, const int ny, const int nz,
    const unsigned seed, const unsigned draw
) {
    // Points of the group along x, y and z
    const long long hx = (nx - ox + APART - 1) / APART;
    const long long hy = (ny - oy + APART - 1) / APART;
    const long long hz = (nz - oz + APART - 1) / APART;
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= hx * hy * hz) return;
    const long long x = APART * (at / (hy * hz)) + ox, y = APART * (at / hz % hy) + oy;
    const long long z = APART * (at % hz) + oz, point = (x * ny + y) * nz + z;
    const long long sy = nz + 2, sx = (ny + 2) * sy;
    const long long c = (x + 1) * sx + (y + 1) * sy + z + 1;
    const int own = grid[c];
    if (own < 0) return;

    unsigned a = (unsigned)point, b = draw;
    get_luck(a, b, seed);
    const double luck = a * (1.0 / 4294967296.0);
    const double chance = share * (double)mobility[point];
    if (luck >= chance) return;

    int around[26], count = 0;
    for (int i = -1; i <= 1; i++)
        for (int j = -1; j <= 1; j++)
            for (int k = -1; k <= 1; k++) {
                const int grain = grid[c + i * sx + j * sy + k];
                if (grain >= 0 && (i || j || k)) around[count++] = grain;
            }
    if (count == 0) return;
    const int other = around[((unsigned long long)b * count) >> 32];
    if (other == own) return;
    int added = 0;
    for (int i = 0; i < count; i++) added += (around[i] == own) - (around[i] == other);
    if (added <= 0 || luck < chance * factors[added]) grid[c] = other;
}
"""


def coarsen_in_groups(
    grains, sweeps, *, seed=None, mobility=None, solid=None, kbTs=0.0, use_gpu=False
):
    """
    Let grains coarsen for a number of sweeps.

    The grains are the same on a CPU and a GPU for the same seed. On a CPU, Numba
    spreads the work over its threads, and their number does not change the grains.

    Parameters
    ----------
    grains : array of int, shape (x, y, z)
        Grain of each point of a regular grid, zero or above.
    sweeps : float
        Tries per point with a mobility of 1. ``GrainCoarseningModel`` makes
        ``num_flip_attempts / num_points`` sweeps.
    seed : int, optional
        Seed of the random numbers.
    mobility : array of float, shape (x, y, z), optional
        Chance from 0 to 1 that a try of a point goes ahead. 1 if left out.
    solid : array of bool, shape (x, y, z), optional
        Points outside the solid keep their grain, and no grain grows through them.
        All points are solid if left out.
    kbTs : float
        Potts temperature. A try that adds boundary goes ahead with a chance of
        ``exp(-added / (2 * kbTs))``, where ``added`` is the number of neighbors of
        another grain that the point gains. With 0, it never does.
    use_gpu : bool
        Run on a GPU, which needs CuPy.

    Returns
    -------
    array of int, shape (x, y, z)
        The new grains. The array that was passed in stays as it is.
    """
    grains = np.asarray(grains)
    shape = grains.shape
    if len(shape) != 3 or grains.size == 0:
        raise ValueError(f"grains must have the shape (x, y, z), not {shape}.")
    if not np.issubdtype(grains.dtype, np.integer):
        raise ValueError(f"grains must hold integers, not {grains.dtype}.")
    if grains.min() < 0 or grains.max() > np.iinfo(np.int32).max:
        raise ValueError("The numbers of the grains must be from 0 to 2**31 - 1.")
    if grains.size >= 2**32:
        raise ValueError(f"{grains.size} points are too many. The limit is 2**32 - 1.")
    if not (np.isfinite(sweeps) and sweeps >= 0):
        raise ValueError(f"sweeps must be zero or above, not {sweeps}.")
    if not kbTs >= 0:
        raise ValueError(f"kbTs must be zero or above, not {kbTs}.")
    if mobility is None:
        mobility = np.ones(shape, dtype=np.float32)
    mobility = _check_shape(mobility, shape, "mobility").astype(np.float32)
    if not np.all((mobility >= 0) & (mobility <= 1)):
        raise ValueError("mobility must be from 0 to 1.")

    # A rim of -1 stands for no neighbor, as does each point that is not solid
    grid = np.full([n + 2 for n in shape], -1, dtype=np.int32)
    inside = (slice(1, -1),) * 3
    grid[inside] = grains
    if solid is not None:
        solid = _check_shape(solid, shape, "solid").astype(bool)
        grid[inside][~solid] = -1

    # From a table, since exp may differ in the last digit between a CPU and a GPU
    factors = np.zeros(27)
    if kbTs > 0:
        factors = np.exp(-0.5 * np.arange(27) / kbTs)
    rng = np.random.default_rng(seed)
    key = int(rng.integers(2**32))
    groups, share = _draw_groups(shape, sweeps, rng)

    if use_gpu:
        grid = _run_on_gpu(grid, mobility, factors, share, groups, key)
    else:
        for draw, group in enumerate(groups):
            _try_group(grid, mobility, factors, share, *group, key, draw, _APART)

    new_grains = grid[inside].astype(grains.dtype)
    return new_grains if solid is None else np.where(solid, new_grains, grains)


def _check_shape(values, shape, name):
    values = np.asarray(values)
    if values.shape != shape:
        raise ValueError(f"{name} has the shape {values.shape}, but grains {shape}.")
    return values


def _draw_groups(shape, sweeps, rng):
    """The groups in the order they try, and the share of their points that does."""
    # A group is named by the x, y and z number of its first point
    all_groups = np.array(list(np.ndindex(*np.minimum(shape, _APART))))
    draws = sweeps * len(all_groups)
    num_draws = int(np.ceil(draws))
    groups = all_groups[rng.integers(len(all_groups), size=num_draws)]
    return groups, draws / max(num_draws, 1)


def _run_on_gpu(grid, mobility, factors, share, groups, key):
    cp = get_cupy()
    shape = mobility.shape
    code = f"#define APART {_APART}\n" + _CODE
    try_group = cp.RawModule(code=code).get_function("try_group")
    grid, mobility, factors = map(cp.asarray, (grid, mobility, factors))
    for draw, group in enumerate(groups):
        size = int(np.prod((np.array(shape) - group + _APART - 1) // _APART))
        try_group(
            ((size + _BLOCK - 1) // _BLOCK,),
            (_BLOCK,),
            (grid, mobility, factors, np.float64(share))
            + tuple(np.int32(n) for n in (*group, *shape))
            + (np.uint32(key), np.uint32(draw)),
        )
    return cp.asnumpy(grid)


@njit(inline="always")
def _get_luck(a, b, key):
    for _ in range(10):
        product = uint64(0xD256D193) * uint64(a)
        a = uint32(uint32(product >> uint64(32)) ^ key ^ b)
        b = uint32(product & uint64(0xFFFFFFFF))
        key = uint32(key + uint32(0x9E3779B9))
    return a, b


@njit(parallel=True)
def _try_group(grid, mobility, factors, share, ox, oy, oz, key, draw, apart):
    # What the GPU code does, for each point of the group
    nx, ny, nz = mobility.shape
    for row in prange((nx - ox + apart - 1) // apart):
        x = apart * row + ox
        for y in range(oy, ny, apart):
            for z in range(oz, nz, apart):
                own = grid[x + 1, y + 1, z + 1]
                if own < 0:
                    continue
                a, b = _get_luck(
                    uint32((x * ny + y) * nz + z), uint32(draw), uint32(key)
                )
                luck = a * (1.0 / 4294967296.0)
                chance = share * mobility[x, y, z]
                if luck >= chance:
                    continue
                around = grid[x : x + 3, y : y + 3, z : z + 3]
                other = _pick_other(around, b)
                if other < 0 or other == own:
                    continue
                added = -1  # the point itself is no neighbor
                for i in range(3):
                    for j in range(3):
                        for k in range(3):
                            added += around[i, j, k] == own
                            added -= around[i, j, k] == other
                if added <= 0 or luck < chance * factors[added]:
                    grid[x + 1, y + 1, z + 1] = other


@njit(inline="always")
def _pick_other(around, luck):
    """The grain of one of the neighbors, or -1 if there is none."""
    count = -1  # the point itself is no neighbor
    for i in range(3):
        for j in range(3):
            for k in range(3):
                count += around[i, j, k] >= 0
    left = (uint64(luck) * uint64(count)) >> uint64(32) if count > 0 else uint64(0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                if around[i, j, k] < 0 or (i == 1 and j == 1 and k == 1):
                    continue
                if left == 0:
                    return around[i, j, k]
                left -= uint64(1)
    return -1
