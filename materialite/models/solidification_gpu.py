# Copyright 2026 Brodan Richter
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
The loops over the front of ``SolidificationModel`` on a GPU, with the same grains.

The CPU code lets each envelope of the front look for the liquid points it has
reached, and then lets each of those points choose between the envelopes. Here every
point decides for itself instead. In each time step

- every point of the front finds how far ahead its tips are and which neighbors its
  corners have entered, and lists its liquid neighbors: the thin film of liquid next
  to the solid, which is all that can change in the step;
- every point of the film looks at the points of the front among its 26 neighbors.
  Whether the envelope of one of them covers it is a sum of three dot products, of
  the vector from the centre of the envelope with the <100> axes of the crystal,
  compared with the size of the envelope. It drops the envelopes that are held
  back, chooses between the others by the rule of the CPU code, and takes over its
  own envelope.

No point writes to another, so the order in which the device treats the points,
which is not fixed, changes nothing. The numbers are those of the CPU code: the same
operations in the same order, in double precision, without fused multiply-add. The
growth law is evaluated on the CPU, since a power or an exponential on the device
may differ from NumPy in the last digit.
"""

import warnings

import numpy as np

# Mean number of points in the front below which the CPU code is likely the faster
_SMALL_FRONT = 20000
_THREADS = 128
# Bytes that the device holds for each point of the grid and of the melt
_BYTES_PER_POINT, _BYTES_PER_MELTED = 259, 32

_CODE = r"""
typedef unsigned long long u64;
enum { SOLID = 0, LIQUID = 1, FRONT = 2 };
struct Grid { int nx, ny, nz, unused; double sx, sy, sz; long long ox, oy, oz; };

#define AT(list) \
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x; \
    if (at >= count) return; \
    const long long c = list[at]; \
    const int id[3] = {(int)(c / ((long long)g.nz * g.ny)), \
                       (int)((c / g.nz) % g.ny), (int)(c % g.nz)}; \
    const int dims[3] = {g.nx, g.ny, g.nz}; \
    const double sp[3] = {g.sx, g.sy, g.sz};

// For each neighbor n of the point c that is inside the grid, at the offset i, j, k
#define NEIGHBORS(...) \
    for (int i = -1; i <= 1; i++) \
    for (int j = -1; j <= 1; j++) \
    for (int k = -1; k <= 1; k++) { \
        if (!(i || j || k)) continue; \
        if (id[0] + i < 0 || id[0] + i >= g.nx || id[1] + j < 0 \
            || id[1] + j >= g.ny || id[2] + k < 0 || id[2] + k >= g.nz) continue; \
        const long long n = c + ((long long)i * g.ny + j) * g.nz + k; \
        __VA_ARGS__ \
    }

// As max and min of two numbers in Python
__device__ inline double larger(double a, double b) { return b > a ? b : a; }
__device__ inline double smaller(double a, double b) { return b < a ? b : a; }

// A vector along the axes of the Material, in those of a crystal
__device__ inline void turn(const double* R, double x, double y, double z, double* out)
{
    out[0] = R[0] * x + R[3] * y + R[6] * z;
    out[1] = R[1] * x + R[4] * y + R[7] * z;
    out[2] = R[2] * x + R[5] * y + R[8] * z;
}

// One round of the number that tells equal envelopes apart, as _mix of the CPU code
__device__ inline u64 mix(u64 mixed, long long number)
{
    u64 z = mixed + (u64)number;
    z = z * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Whether this thread is the first to mark a point in this pass
__device__ inline bool claim(int* mark, long long n, int token)
{
    const int old = mark[n];
    return old != token && atomicCAS(&mark[n], old, token) == old;
}

// Points that have reached the liquidus, or the undercooling at which a seed
// starts, begin to grow if nothing has grown into them. A point that is both at
// the edge of the melt and a seed, and due as both, starts as the seed
extern "C" __global__ void start(
    const long long* list, long long count, const signed char* state,
    long long* crystal, double* centers, double* sizes, const double* edge_time,
    const long long* edge_parent, const double* seed_time,
    const double* seed_undercooling, double* capture_time,
    double* capture_undercooling, int* mark, int token, long long* fresh,
    int* num_fresh, Grid g, double limit)
{
    AT(list)
    if (state[c] != LIQUID || !claim(mark, c, token)) return;
    if (seed_time[c] <= limit) {
        crystal[c] = c;
        capture_time[c] = seed_time[c];
        capture_undercooling[c] = seed_undercooling[c];
    } else if (edge_time[c] <= limit) {
        crystal[c] = edge_parent[c];
        capture_time[c] = edge_time[c];
        capture_undercooling[c] = 0.0;
    } else return;
    for (int q = 0; q < 3; q++) centers[3 * c + q] = id[q] * sp[q];
    sizes[c] = 0.0;
    fresh[atomicAdd(num_fresh, 1)] = c;
}

extern "C" __global__ void join(
    const long long* list, long long count, signed char* state)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at < count) state[list[at]] = FRONT;
}

// Whether each envelope of the front has neighbors to reach, and the liquidus time
// at its corner that is furthest ahead
extern "C" __global__ void prepare(
    const long long* list, long long count, const long long* crystal,
    const double* centers, const double* sizes, const double* rotations,
    const double* tl, const double* slopes, const double* rate, signed char* grows,
    double* corner_time, double* corner_rate, Grid g, double reach)
{
    AT(list)
    grows[at] = 0; corner_rate[at] = 0.0; corner_time[at] = 0.0;
    const double x = centers[3 * c] - id[0] * sp[0];
    const double y = centers[3 * c + 1] - id[1] * sp[1];
    const double z = centers[3 * c + 2] - id[2] * sp[2];
    if (!(sizes[c] < sqrt(3.0) * (reach + sqrt(x * x + y * y + z * z)))) return;
    const double* slope = slopes + 3 * c;
    const double later = slope[0] * x + slope[1] * y + slope[2] * z;
    double along[3];
    turn(rotations + 9 * crystal[c], slope[0], slope[1], slope[2], along);
    const double steepest =
        larger(larger(fabs(along[0]), fabs(along[1])), fabs(along[2]));
    corner_time[at] = tl[c] + (later + sizes[c] * steepest);
    corner_rate[at] = rate[c];
    grows[at] = 1;
}

extern "C" __global__ void grow(
    const long long* list, long long count, const signed char* grows,
    const double* growth, double* sizes)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at < count && grows[at]) sizes[list[at]] += growth[at];
}

// For each point of the front: its tip time, the neighbors that its level corners
// have entered, and its liquid neighbors, which join the film
extern "C" __global__ void tips(
    const long long* list, long long count, signed char* state,
    const long long* crystal, const double* centers, const double* sizes,
    const double* rotations, const double* tl, const double* slopes,
    const double* slowness, double* tip_time, signed char* target,
    double* level_time, signed char* corner, int* mark, int token, long long* film,
    int* num_film, signed char* stays, Grid g, double time, double soon)
{
    AT(list)
    for (int a = 0; a < 3; a++) target[3 * c + a] = -1;
    const double size = sizes[c], slow = slowness[c];
    const double* R = rotations + 9 * crystal[c];
    const double* slope = slopes + 3 * c;
    const double later = slope[0] * (centers[3 * c] - id[0] * sp[0])
        + slope[1] * (centers[3 * c + 1] - id[1] * sp[1])
        + slope[2] * (centers[3 * c + 2] - id[2] * sp[2]);
    double along[3];
    turn(R, slope[0], slope[1], slope[2], along);
    // The axes from the largest of the three to the smallest
    const double x = fabs(along[0]), y = fabs(along[1]), z = fabs(along[2]);
    int axes[3];
    if (x >= y) {
        if (y >= z) { axes[0] = 0; axes[1] = 1; axes[2] = 2; }
        else if (x >= z) { axes[0] = 0; axes[1] = 2; axes[2] = 1; }
        else { axes[0] = 2; axes[1] = 0; axes[2] = 1; }
    } else {
        if (x >= z) { axes[0] = 1; axes[1] = 0; axes[2] = 2; }
        else if (y >= z) { axes[0] = 1; axes[1] = 2; axes[2] = 0; }
        else { axes[0] = 2; axes[1] = 1; axes[2] = 0; }
    }
    const double tip = tl[c] + (later + size * fabs(along[axes[0]]));
    tip_time[c] = tip;
    bool beside = false;
    NEIGHBORS(
        if (state[n] == LIQUID) {
            beside = true;
            if (claim(mark, n, token)) film[atomicAdd(num_film, 1)] = n;
        }
    )
    const long long strides[3] = {(long long)g.ny * g.nz, g.nz, 1};
    for (int a = 0; a < 3; a++) {
        // A crystal with two or three corners level leads with each of them
        const int axis = axes[a];
        const double level = tl[c] + (later + size * fabs(along[axis]));
        if (slow == 0 || level < tip - larger(1.0e-9 * slow * size, soon)) break;
        // An envelope of no size has no corners yet
        double sign = 0.0;
        if (size > 0) sign = along[axis] > 0 ? 1.0 : (along[axis] < 0 ? -1.0 : 0.0);
        long long neighbor = c;
        bool moved = false, exists = true;
        int code = 0;
        for (int i = 0; i < 3; i++) {
            const double tip_place = R[3 * i + axis] * (sign * size);
            const double place = centers[3 * c + i] + tip_place;
            // Toward the tip, if it is further than the next point
            int step = (int)rint(place / sp[i]) - id[i];
            step = step < -1 ? -1 : (step > 1 ? 1 : step);
            moved |= step != 0;
            exists &= 0 <= id[i] + step && id[i] + step < dims[i];
            neighbor += step * strides[i];
            code = code * 3 + (step + 1);
        }
        if (!(moved && exists) || state[neighbor] != LIQUID) continue;
        const double passed = level - tl[neighbor];
        if (passed < -soon || tl[neighbor] > time + soon) continue;
        target[3 * c + a] = (signed char)code;
        level_time[3 * c + a] = level;
        corner[3 * c + a] = (signed char)((int)sign * (axis + 1));
    }
    // A point with no liquid left around it has done its growing
    stays[at] = beside;
    if (!beside) state[c] = SOLID;
}

// For each point of the film: the envelope that it joins, if any reaches it
extern "C" __global__ void capture(
    const long long* list, long long count, const signed char* state,
    long long* crystal, double* centers, double* sizes, const double* rotations,
    const long long* kinds, const double* tl, const double* rate,
    const double* slowness, const double* tip_time, const signed char* target,
    const double* level_time, const signed char* corner, double* next_liquidus,
    double* capture_time, double* capture_undercooling, long long* fresh,
    int* num_fresh, Grid g, double time, double soon, double reach, double nearly,
    double tie, double sharing)
{
    AT(list)
    next_liquidus[at] = 1.0 / 0.0;
    if (tl[c] > time + soon) { next_liquidus[at] = tl[c]; return; }
    const double pos[3] = {id[0] * sp[0], id[1] * sp[1], id[2] * sp[2]};
    // Room for each neighbor with its side and its three corners
    double depth[104], cover[104];
    long long captor[104], mixed[104];
    signed char entered[104];
    int num = 0;
    NEIGHBORS(
        if (state[n] == FRONT) {
            const double* R = rotations + 9 * crystal[n];
            const double size = sizes[n], slow = slowness[n];
            double local[3];
            turn(R, pos[0] - centers[3 * n], pos[1] - centers[3 * n + 1],
                 pos[2] - centers[3 * n + 2], local);
            const double inside =
                size - (fabs(local[0]) + fabs(local[1]) + fabs(local[2]));
            // This point, as the neighbor sees it
            const int code = ((1 - i) * 3 + (1 - j)) * 3 + (1 - k);
            u64 m = 0;
            m = mix(m, id[0] + i + g.ox);
            m = mix(m, id[1] + j + g.oy);
            m = mix(m, id[2] + k + g.oz);
            m = mix(m, id[0] + g.ox);
            m = mix(m, id[1] + g.oy);
            m = mix(m, id[2] + g.oz);
            const long long mixed_here = (long long)(m >> 11);
            const int first = num;
            // A tip that has entered this point
            for (int a = 0; a < 3; a++) {
                if (target[3 * n + a] != code) continue;
                depth[num] = (level_time[3 * n + a] - tl[c]) / slow;
                cover[num] = inside;
                entered[num] = corner[3 * n + a];
                captor[num] = n; mixed[num] = mixed_here; num++;
            }
            // The side of the envelope covers this point. In a thermal gradient,
            // the envelope whose tip is furthest ahead wins
            if (inside > 0) {
                depth[num] = slow > 0 ? (tip_time[n] - tl[c]) / slow : inside;
                cover[num] = inside;
                entered[num] = 0;
                captor[num] = n; mixed[num] = mixed_here; num++;
            }
            // A grain that trails does not take a point by the side of an envelope
            // while a grain whose tips are further ahead lies next to that point.
            // A corner without a sign, on an axis perpendicular to the liquidus
            // slope, counts as the side of the envelope
            bool by_side = false;
            for (int r = first; r < num; r++) by_side |= entered[r] == 0;
            if (by_side && slow != 0) {
                double own = tip_time[n], leading = tip_time[n];
                const long long kind = kinds[crystal[n]];
                for (int i2 = -1; i2 <= 1; i2++)
                for (int j2 = -1; j2 <= 1; j2++)
                for (int k2 = -1; k2 <= 1; k2++) {
                    if (!(i2 || j2 || k2)) continue;
                    if (id[0] + i2 < 0 || id[0] + i2 >= g.nx || id[1] + j2 < 0
                        || id[1] + j2 >= g.ny || id[2] + k2 < 0
                        || id[2] + k2 >= g.nz) continue;
                    const long long other =
                        c + ((long long)i2 * g.ny + j2) * g.nz + k2;
                    if (state[other] == FRONT && tip_time[other] > own) {
                        leading = larger(leading, tip_time[other]);
                        if (kinds[crystal[other]] == kind) own = tip_time[other];
                    }
                }
                // One that trails by no more than the sharing distance is not
                // held back: the time in which the liquidus moves on by it
                if (own < leading - larger(soon, sharing * slow)) {
                    int kept = first;
                    for (int r = first; r < num; r++) {
                        if (entered[r] == 0) continue;
                        depth[kept] = depth[r]; cover[kept] = cover[r];
                        entered[kept] = entered[r]; captor[kept] = captor[r];
                        mixed[kept] = mixed[r]; kept++;
                    }
                    num = kept;
                }
            }
        }
    )
    if (num == 0) return;
    // The deepest, of those the best covered, and of those the smallest number
    // With a sharing distance, envelopes within it of the deepest are equally deep
    const double margin = larger(nearly, sharing);
    double best = -1.0 / 0.0;
    for (int r = 0; r < num; r++) best = larger(best, depth[r]);
    double best_cover = -1.0 / 0.0;
    for (int r = 0; r < num; r++)
        if (depth[r] >= best - margin) best_cover = larger(best_cover, cover[r]);
    int chosen = -1;
    for (int r = 0; r < num; r++) {
        if (!(depth[r] >= best - margin) || !(cover[r] >= best_cover - nearly))
            continue;
        if (chosen < 0 || mixed[r] < mixed[chosen]) chosen = r;
    }
    // The new envelope shares the corner of the old one that is nearest to this
    // point, or the tip that entered it
    const long long n = captor[chosen];
    const double* R = rotations + 9 * crystal[n];
    const double size = sizes[n];
    double local[3];
    turn(R, pos[0] - centers[3 * n], pos[1] - centers[3 * n + 1],
         pos[2] - centers[3 * n + 2], local);
    const double x = fabs(local[0]), y = fabs(local[1]), z = fabs(local[2]);
    const double folded[3] = {x, y, z};
    double on_face[3];
    for (int q = 0; q < 3; q++) on_face[q] = folded[q] + (size - (x + y + z)) / 3;
    double largest = on_face[0];
    for (int q = 1; q < 3; q++) if (on_face[q] > largest) largest = on_face[q];
    const double near = largest - tie * reach;
    int nearest = 0;
    while (on_face[nearest] < near) nearest++;
    double sign = local[nearest] < 0 ? -1.0 : 1.0;
    if (entered[chosen] != 0) {
        nearest = (entered[chosen] < 0 ? -entered[chosen] : entered[chosen]) - 1;
        sign = entered[chosen] < 0 ? -1.0 : 1.0;
    }
    const double edge = sqrt(2.0) * size;
    double new_edge = 0.0;
    for (int shift = 1; shift <= 2; shift++) {
        const int other = (nearest + shift) % 3;
        double part = (on_face[other] - on_face[nearest] + size) / (2 * size);
        part = smaller(larger(part, 0.0), 1.0);
        const double to_nearest = part * edge, to_other = (1 - part) * edge;
        const double half =
            0.5 * (smaller(to_nearest, reach) + smaller(to_other, reach));
        new_edge = larger(new_edge, 2 * half);
    }
    const double new_size = new_edge / sqrt(2.0);
    double moved[3] = {0.0, 0.0, 0.0};
    moved[nearest] = sign * (size - new_size);
    for (int q = 0; q < 3; q++)
        centers[3 * c + q] = centers[3 * n + q]
            + (R[3 * q] * moved[0] + R[3 * q + 1] * moved[1]
               + R[3 * q + 2] * moved[2]);
    sizes[c] = new_size;
    crystal[c] = crystal[n];
    capture_time[c] = time;
    capture_undercooling[c] = larger(rate[c] * (time - tl[c]), 0.0);
    fresh[atomicAdd(num_fresh, 1)] = c;
}
"""

_GRID = np.dtype(
    [
        ("nx", "i4"),
        ("ny", "i4"),
        ("nz", "i4"),
        ("unused", "i4"),
        ("sx", "f8"),
        ("sy", "f8"),
        ("sz", "f8"),
        ("ox", "i8"),
        ("oy", "i8"),
        ("oz", "i8"),
    ]
)
_compiled = {}


def get_cupy():
    """CuPy with a device to run on, or an error that says what is missing."""
    try:
        import cupy
    except ImportError as error:
        raise ImportError(
            "use_gpu=True needs CuPy, which is not installed. Install the build of "
            "CuPy for your version of CUDA, or leave use_gpu off to run on the CPU."
        ) from error
    try:
        cupy.cuda.Device().use()
    except Exception as error:
        raise RuntimeError(
            "use_gpu=True needs a CUDA GPU, and CuPy found none that it can use "
            f"({error}). Leave use_gpu off to run on the CPU."
        ) from error
    return cupy


def _get_kernels(cp):
    if not _compiled:
        # Without fused multiply-add, which would round sums of products in another
        # way than the CPU code
        module = cp.RawModule(code=_CODE, options=("--fmad=false",))
        for name in ("start", "join", "prepare", "grow", "tips", "capture"):
            _compiled[name] = module.get_function(name)
        _compiled["largest"] = cp.ReductionKernel(
            "float64 rate, float64 start, float64 time",
            "float64 largest",
            "rate * (time - start)",
            "max(a, b)",
            "largest = a",
            "0.0",
            "largest_undercooling",
        )
    return _compiled


def _blocks(count):
    return ((int(count) + _THREADS - 1) // _THREADS,)


def grow_front(
    dimensions,
    spacing,
    origin,
    state,
    crystal,
    liquidus_time,
    cooling_rate,
    slopes,
    slowness,
    rotations,
    kinds,
    starters,
    parents,
    start_times,
    start_undercoolings,
    tip_speed,
    trial_speed,
    step_fraction,
    soon,
    sharing_distance=0.0,
):
    """
    The time steps of ``grow_grains`` on a GPU, from what it has set up.

    The arguments are the arrays of ``grow_grains`` before its first time step, with
    the points that start to grow in the order of their start times. Returns what
    ``grow_grains`` returns, with the same numbers.
    """
    from materialite.models import solidification_model as cpu

    assert (cpu._SOLID, cpu._LIQUID, cpu._FRONT) == (0, 1, 2)
    cp = get_cupy()
    num_points = len(state)
    num_melted = int(np.sum(state == cpu._LIQUID))
    try:
        return _grow_front(
            cp,
            cpu,
            dimensions,
            spacing,
            origin,
            state,
            crystal,
            liquidus_time,
            cooling_rate,
            slopes,
            slowness,
            rotations,
            kinds,
            starters,
            parents,
            start_times,
            start_undercoolings,
            tip_speed,
            trial_speed,
            step_fraction,
            soon,
            sharing_distance,
        )
    except cp.cuda.memory.OutOfMemoryError as error:
        needed = num_points * _BYTES_PER_POINT + num_melted * _BYTES_PER_MELTED
        free = cp.cuda.Device().mem_info[0]
        raise MemoryError(
            f"The GPU ran out of memory. Grain growth with use_gpu=True needs about "
            f"{needed / 2**30:.1f} GiB on the device for {num_points} points, of "
            f"which {num_melted} melted, and {free / 2**30:.1f} GiB are free. Use "
            "a smaller Material, free memory on the GPU, or leave use_gpu off."
        ) from error


def _grow_front(
    cp,
    cpu,
    dimensions,
    spacing,
    origin,
    state,
    crystal,
    liquidus_time,
    cooling_rate,
    slopes,
    slowness,
    rotations,
    kinds,
    starters,
    parents,
    start_times,
    start_undercoolings,
    tip_speed,
    trial_speed,
    step_fraction,
    soon,
    sharing_distance=0.0,
):
    kernels = _get_kernels(cp)
    num_points = len(state)
    smallest = np.min(spacing)
    reach = np.linalg.norm(spacing)
    num_melted = max(int(np.sum(state == cpu._LIQUID)), 1)

    # For each point, when it starts as a point at the edge of the melt, with the
    # crystal of which neighbor, and when as a seed
    is_seed = parents == starters
    edge, seeds = starters[~is_seed], starters[is_seed]
    edge_time = np.full(num_points, np.inf)
    edge_parent = np.zeros(num_points, dtype=np.int64)
    edge_time[edge], edge_parent[edge] = start_times[~is_seed], parents[~is_seed]
    seed_time = np.full(num_points, np.inf)
    seed_undercooling = np.zeros(num_points)
    seed_time[seeds] = start_times[is_seed]
    seed_undercooling[seeds] = start_undercoolings[is_seed]
    # The starters by liquidus time, to find those that may be below the liquidus
    by_liquidus = np.argsort(liquidus_time[starters], kind="stable")
    waiting_liquidus = liquidus_time[starters][by_liquidus]
    waiting = cp.asarray(starters[by_liquidus])
    waiting_start = cp.asarray(start_times[by_liquidus])

    grid = np.zeros((), dtype=_GRID)
    grid["nx"], grid["ny"], grid["nz"] = dimensions
    grid["sx"], grid["sy"], grid["sz"] = spacing
    grid["ox"], grid["oy"], grid["oz"] = origin
    state = cp.asarray(state)
    crystal = cp.asarray(crystal.astype(np.int64))
    centers, sizes = cp.zeros(3 * num_points), cp.zeros(num_points)
    rotations = cp.asarray(rotations.reshape(-1))
    kinds = cp.asarray(kinds)
    liquidus = cp.asarray(liquidus_time)
    rate = cp.asarray(cooling_rate)
    slopes, slowness = cp.asarray(slopes.reshape(-1)), cp.asarray(slowness)
    tip_time = cp.zeros(num_points)
    # For each of the three corners of a point of the front: the neighbor that it
    # has entered, when the liquidus was at the corner, and which corner it is
    target = cp.zeros(3 * num_points, dtype=cp.int8)
    level_time = cp.zeros(3 * num_points)
    corner = cp.zeros(3 * num_points, dtype=cp.int8)
    capture_time = cp.full(num_points, np.nan)
    capture_undercooling = cp.full(num_points, np.nan)
    edge_time, edge_parent = cp.asarray(edge_time), cp.asarray(edge_parent)
    seed_time = cp.asarray(seed_time)
    seed_undercooling = cp.asarray(seed_undercooling)
    starters = cp.asarray(starters)
    # Lists that the kernels fill, each with a count, and a mark for each point by
    # which a point enters a list once
    mark, token = cp.zeros(num_points, dtype=cp.int32), 0
    fresh, num_fresh = cp.zeros(num_melted, dtype=cp.int64), cp.zeros(1, cp.int32)
    film, num_film = cp.zeros(num_melted, dtype=cp.int64), cp.zeros(1, cp.int32)
    film_liquidus = cp.zeros(num_melted)
    front = cp.zeros(0, dtype=cp.int64)
    room = 0

    def run(name, count, *arguments):
        kernels[name](_blocks(count), (_THREADS,), arguments)

    def join(front):
        new = int(num_fresh[0])
        if new == 0:
            return front
        run("join", new, fresh, np.int64(new), state)
        return cp.concatenate([front, fresh[:new]])

    time = np.nanmin(liquidus_time) if np.any(np.isfinite(liquidus_time)) else 0.0
    step = stride = np.inf
    next_liquidus = np.inf
    num_started = num_steps = sum_of_fronts = 0
    law_so_far = cpu._LawSoFar()
    while True:
        # As the loop of grow_grains, step by step
        end = int(np.searchsorted(start_times, time + soon, side="right"))
        if end > num_started:
            token += 1
            num_fresh[0] = 0
            count = np.int64(end - num_started)
            run(
                "start",
                count,
                starters[num_started:end],
                count,
                state,
                crystal,
                centers,
                sizes,
                edge_time,
                edge_parent,
                seed_time,
                seed_undercooling,
                capture_time,
                capture_undercooling,
                mark,
                np.int32(token),
                fresh,
                num_fresh,
                grid,
                np.float64(time + soon),
            )
            front = join(front)
        num_started = end

        num_front = len(front)
        if num_front == 0:
            if num_started == len(start_times):
                break
            time = start_times[num_started]
            continue
        count = np.int64(num_front)
        if num_front > room:
            room = int(1.5 * num_front)
            grows, stays = cp.zeros(room, dtype=cp.int8), cp.zeros(room, dtype=cp.int8)
            corner_time, corner_rate = cp.zeros(room), cp.zeros(room)
        run(
            "prepare",
            count,
            front,
            count,
            crystal,
            centers,
            sizes,
            rotations,
            liquidus,
            slopes,
            rate,
            grows,
            corner_time,
            corner_rate,
            grid,
            np.float64(reach),
        )
        num_growing = int(cp.count_nonzero(grows[:num_front]))
        growing_rates, corner_times = corner_rate[:num_front], corner_time[:num_front]
        # The starters that are still liquid and can be below the liquidus within
        # the longest step from here, which is twice the last one. With no step
        # yet, all of them. A row that does not count has a rate of zero
        horizon = time + 2 * stride if np.isfinite(stride) else np.inf
        last = int(np.searchsorted(waiting_liquidus, horizon, side="right"))
        if last:
            cells = waiting[:last]
            waits = (state[cells] == cpu._LIQUID) & (waiting_start[:last] > time + soon)
            waiting_rates = cp.where(waits, rate[cells], 0.0)
            waiting_times = cp.where(waits, liquidus[cells], 0.0)

        def fastest(time):
            largest = float(kernels["largest"](growing_rates, corner_times, time))
            if last:
                waiting_largest = kernels["largest"](waiting_rates, waiting_times, time)
                largest = max(largest, float(waiting_largest))
            speed = np.max(trial_speed(np.array([largest])))
            law_so_far.add(largest, speed)
            return speed

        any_waiting = True
        if num_growing == 0:
            unstarted = starters[num_started:]
            any_waiting = bool(cp.any(state[unstarted] == cpu._LIQUID))
        if num_growing == 0 and not any_waiting:
            time = max(next_liquidus, np.nextafter(time, np.inf))
            step = stride = np.inf
        else:
            step = (
                2 * stride
                if np.isfinite(stride)
                else cpu._first_step(fastest, time, smallest * step_fraction)
            )
            step = cpu._shorten_step(
                fastest, time, step, smallest * step_fraction, law_so_far
            )
            stride = step
            if num_started < len(start_times):
                next_start = start_times[num_started]
                step = min(step, max(next_start - time, 0.0) + 0.5 * step)
            if num_growing == 0 and next_liquidus > time:
                step = min(step, next_liquidus - time)
            # The growth law on the CPU, for the envelopes that grow, so that it
            # gives the numbers of the CPU code
            rows = cp.asnumpy(grows[:num_front]) != 0
            rates = cp.asnumpy(growing_rates)[rows]
            times = cp.asnumpy(corner_times)[rows]
            speed_before = tip_speed(np.maximum(rates * (time - times), 0.0))
            undercoolings = np.maximum(rates * (time + step - times), 0.0)
            speed_after = tip_speed(undercoolings)
            speed = 0.5 * (speed_before + speed_after)
            law_so_far.add_front(undercoolings, speed_after)
            if num_growing:
                growth = np.zeros(num_front)
                growth[rows] = speed * step
                run("grow", count, front, count, grows, cp.asarray(growth), sizes)
            time = time + step

        token += 1
        num_film[0] = 0
        run(
            "tips",
            count,
            front,
            count,
            state,
            crystal,
            centers,
            sizes,
            rotations,
            liquidus,
            slopes,
            slowness,
            tip_time,
            target,
            level_time,
            corner,
            mark,
            np.int32(token),
            film,
            num_film,
            stays,
            grid,
            np.float64(time),
            np.float64(soon),
        )
        num_steps += 1
        sum_of_fronts += num_front
        front = front[cp.nonzero(stays[:num_front])[0]]
        next_liquidus = np.inf
        count = np.int64(int(num_film[0]))
        if count == 0:
            continue
        num_fresh[0] = 0
        run(
            "capture",
            count,
            film,
            count,
            state,
            crystal,
            centers,
            sizes,
            rotations,
            kinds,
            liquidus,
            rate,
            slowness,
            tip_time,
            target,
            level_time,
            corner,
            film_liquidus,
            capture_time,
            capture_undercooling,
            fresh,
            num_fresh,
            grid,
            np.float64(time),
            np.float64(soon),
            np.float64(reach),
            np.float64(cpu._TIE * smallest),
            np.float64(cpu._TIE),
            np.float64(sharing_distance),
        )
        next_liquidus = float(cp.min(film_liquidus[: int(count)]))
        front = join(front)

    if num_steps and sum_of_fronts / num_steps < _SMALL_FRONT:
        warnings.warn(
            f"The front had {sum_of_fronts / num_steps:.0f} points on average. Below "
            f"about {_SMALL_FRONT} points the CPU is likely faster than the GPU for "
            "grain growth: consider use_gpu=False for this Material. The grains are "
            "the same either way."
        )
    return (
        cp.asnumpy(crystal),
        cp.asnumpy(capture_time),
        cp.asnumpy(capture_undercooling),
    )
