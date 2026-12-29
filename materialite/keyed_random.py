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

import copy
import zlib

import numpy as np
from numba import njit, prange, uint64
from scipy.special import ndtri


class KeyedRandom:
    """
    Random numbers that depend on a seed, a place, and a step, and on nothing else.

    An ordinary generator hands out numbers in the order they are asked for, so
    cutting a material into pieces, or visiting its points in another order,
    changes every number. Here the number is computed from its own address
    instead. The same point of the same part always gets the same luck, in any
    box, in any order, and on any number of threads.

    The methods follow ``numpy.random.Generator``, so a ``KeyedRandom`` can be
    given to any Materialite function that takes ``rng``, as long as that function
    asks for one row of numbers per place. As with a ``Generator``, each call
    returns new numbers.

    Parameters
    ----------
    seed : int or array of int, shape (n,)
        The seed at each place.
    places : array of int, shape (n,) or (n, 1 to 3)
        The address of each place, such as grid indices or grain IDs.
    stream : str, int, or tuple, optional
        Name for what the numbers are used for. Two models that share a seed
        should use different streams, so that they do not share their luck.
    step : int, default 0
        Step of the calculation, such as a time step or a sweep.

    Notes
    -----
    The numbers come from the Philox-4x64-10 function of Salmon et al., "Parallel
    random numbers: as easy as 1, 2, 3", SC11 (2011), which NumPy also provides as
    ``numpy.random.Philox``. The place and step are the counter, and the seed and
    stream are the key. For a given key the function is one-to-one, so two
    addresses never share a block of numbers.

    Examples
    --------
    >>> material = Material([8, 8, 8]).create_uniform_field("seed", 1)
    >>> rng = KeyedRandom.from_material(material, stream="powder")
    >>> material = material.create_random_integer_field("grain", 0, 10, rng=rng)
    """

    def __init__(self, seed, places, stream=0, step=0):
        places = np.asarray(places)
        places = places[:, np.newaxis] if places.ndim == 1 else places
        self.places = np.zeros((len(places), 3), dtype=np.int64)
        self.places[:, : places.shape[1]] = places
        self.seeds = np.broadcast_to(np.asarray(seed, np.int64), len(places)).copy()
        self.stream = zlib.crc32(repr(stream).encode())
        self.step = step
        self._num_draws = 0

    @classmethod
    def from_material(cls, material, stream=0, step=0, seed_label="seed"):
        """One place per point of a material, which must have a field of seeds."""
        return cls(material.extract(seed_label), get_places(material), stream, step)

    @classmethod
    def from_regions(cls, material, region_label, stream=0, seed=0):
        """
        One place per region, such as a grain, in the order that ``Material`` uses.

        A region with the same ID gets the same luck in every material.

        Examples
        --------
        >>> material = material.run(VoronoiGrains(grain_size=5))
        >>> rng = KeyedRandom.from_regions(material, "grain")
        >>> material = material.assign_random_orientations("grain", rng=rng)
        """
        return cls(seed, material.get_fields()[region_label].unique(), stream)

    def at(self, step, points=slice(None)):
        """The same luck at another step, optionally for only some of the places."""
        other = copy.copy(self)
        other.places, other.seeds = self.places[points], self.seeds[points]
        other.step, other._num_draws = step, 0
        return other

    def random(self, size=None):
        """Uniform numbers in [0, 1)."""
        return (self._bits(size) >> np.uint64(11)) * 2.0**-53

    def integers(self, low, high=None, size=None):
        """Uniform integers from low (inclusive) to high (exclusive)."""
        low, high = (0, low) if high is None else (low, high)
        return low + _high_product(self._bits(size), high - low).astype(np.int64)

    def normal(self, loc=0.0, scale=1.0, size=None):
        """Normally distributed numbers."""
        return loc + scale * ndtri((self._bits(size) + 0.5) * 2.0**-64)

    def events(self, rate):
        """
        Random events that happen `rate` times per place, on average, in this step.

        Every place has its own clock (a Poisson process), so the events in a box
        do not depend on what is outside it. Given the total number of events, this
        is the same as picking that many places one after another at random.

        Returns
        -------
        points : array of int, shape (e,)
            Index of the place of each event, in the order the events happen.
        chances : array of float, shape (e, 2)
            Two uniform numbers in [0, 1) for each event.
        """
        address = (self.places, self.seeds, self.stream, self.step)
        counts = _count_events(*address, rate)
        points, times, chances = _draw_events(*address, counts)
        order = np.argsort(times, kind="stable")
        return points[order], chances[order]

    def _bits(self, size):
        num_places = len(self.places)
        shape = (num_places,) if size is None else tuple(np.atleast_1d(size))
        if shape[0] != num_places:
            raise ValueError(
                f"size must start with the number of places, {num_places}, but is {size}"
            )
        num_draws = int(np.prod(shape[1:]))
        bits = _draw_bits(
            self.places, self.seeds, self.stream, self.step, self._num_draws, num_draws
        )
        self._num_draws += num_draws
        return bits.reshape(shape)


def get_places(material):
    """
    Address of each point on the grid that the material was cut from.

    The grid passes through the coordinates (0, 0, 0) and continues in every
    direction, so a point keeps its address when the material is cropped.
    """
    spacing = np.where(material.spacing == 0, 1, material.spacing)
    first = np.floor(material.origin / spacing + 1.0e-6).astype(np.int64)
    return first + material.extract(["x_id", "y_id", "z_id"]).astype(np.int64)


@njit(inline="always")
def _multiply(a, b):
    # High and low halves of the 128-bit product
    mask, half = uint64(0xFFFFFFFF), uint64(32)
    a0, a1, b0, b1 = a & mask, a >> half, b & mask, b >> half
    low, mid1, mid2 = a0 * b0, a1 * b0, a0 * b1
    carry = ((low >> half) + (mid1 & mask) + (mid2 & mask)) >> half
    return a1 * b1 + (mid1 >> half) + (mid2 >> half) + carry, a * b


@njit(inline="always")
def philox(place, step, seed, stream, block):
    """Four 64-bit random numbers for one address. For use in compiled models."""
    c0, c1, c2 = uint64(place[0]), uint64(place[1]), uint64(place[2])
    c3 = uint64(step)
    k0, k1 = uint64(seed), (uint64(stream) << uint64(32)) | uint64(block)
    for _ in range(10):
        high0, low0 = _multiply(uint64(0xD2E7470EE14C6C93), c0)
        high1, low1 = _multiply(uint64(0xCA5A826395121157), c2)
        c0, c1, c2, c3 = high1 ^ c1 ^ k0, low1, high0 ^ c3 ^ k1, low0
        k0 += uint64(0x9E3779B97F4A7C15)
        k1 += uint64(0xBB67AE8584CAA73B)
    return c0, c1, c2, c3


@njit(inline="always")
def _to_uniform(bits):
    return (bits >> uint64(11)) * 2.0**-53


@njit(parallel=True)
def _draw_bits(places, seeds, stream, step, first, num_draws):
    bits = np.empty((len(places), num_draws), dtype=np.uint64)
    for i in prange(len(places)):
        block = -1
        for j in range(num_draws):
            if (first + j) // 4 != block:
                block = (first + j) // 4
                words = philox(places[i], step, seeds[i], stream, block)
            bits[i, j] = words[(first + j) % 4]
    return bits


@njit
def _high_product(bits, factor):
    result = np.empty_like(bits)
    for i in range(bits.size):
        result.flat[i] = _multiply(bits.flat[i], uint64(factor))[0]
    return result


@njit(parallel=True)
def _count_events(places, seeds, stream, step, rate):
    counts = np.empty(len(places), dtype=np.int64)
    for i in prange(len(places)):
        # Invert the cumulative Poisson distribution
        u = _to_uniform(philox(places[i], step, seeds[i], stream, 0)[0])
        count, term = 0, np.exp(-rate)
        while u >= term and term > 0.0:
            u -= term
            count += 1
            term *= rate / count
        counts[i] = count
    return counts


@njit(parallel=True)
def _draw_events(places, seeds, stream, step, counts):
    ends = np.cumsum(counts)
    num_events = ends[-1] if len(ends) else 0
    points = np.empty(num_events, dtype=np.int64)
    times = np.empty(num_events)
    chances = np.empty((num_events, 2))
    for i in prange(len(places)):
        for j in range(counts[i]):
            event = ends[i] - counts[i] + j
            words = philox(places[i], step, seeds[i], stream, j + 1)
            points[event] = i
            times[event] = _to_uniform(words[0])
            chances[event, 0] = _to_uniform(words[1])
            chances[event, 1] = _to_uniform(words[2])
    return points, times, chances
