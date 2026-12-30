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

"""Laser beams that are not round Gaussians."""

import warnings
from pathlib import Path

import numpy as np
from numba import njit


class BeamShape:
    """
    How the intensity of a laser beam is spread out over the surface.

    ``FiniteDifferenceTemperature`` and ``ThermalMap`` take one as their ``beam_shape`` in
    place of a ``beam_radius``. Without one they have a round Gaussian beam. Make a shape
    with ``flat_top``, ``ring``, ``elliptical`` or ``from_file``, or from an array of
    intensities.

    Parameters
    ----------
    intensity : array_like
        Intensity in each pixel, in any unit, laid out as a picture on a screen: columns
        go along x, and rows go down from the highest y. Only the ratios count, because
        the power comes from the laser path.
    pixel_size : float
        Distance between two pixels on the surface of the metal, in m.
    background : float, default 0
        What a camera shows without the beam. It is subtracted, and what falls below zero
        then is set to zero. There is a warning if the border of the picture is not dark:
        the many pixels around a beam together can hold more heat than the beam.

    Attributes
    ----------
    radius : float
        In m. Twice the standard deviation of the intensity, which for a round Gaussian is
        the radius at 1/e^2 and for a flat top its own radius. If the beam is not equally
        wide in all directions, the geometric mean of the widest and narrowest.
    width : float
        Standard deviation in m along the direction in which the beam is widest.
    detail : float
        In m, the standard deviation of a Gaussian that is about as fine as the finest
        parts of the beam, but at least a tenth of the radius. The models choose their time
        steps by it, and ``ThermalMap`` also its fine grids.
    extent : float
        How far from its middle the beam goes along x or y, in m.

    Notes
    -----
    The laser path gives the position of the center of the heat, not of the brightest
    pixel. The beam keeps its direction in x and y when the laser turns, as behind the
    mirrors of a scanner. Below the surface the heat still goes in as half a Gaussian, with
    the ``beam_depth`` of the model.

    Each pixel spreads its heat evenly over its square, and every point of the metal gets
    what falls on its own area, so no heat is lost between points. The points must be
    close enough to show the shape: a few of them across a ring or the narrow side.

    ``RosenthalTemperature`` and ``RosenthalSolidificationModel`` cannot take a shape,
    because their laser is a point without a size. The convolution models have their own
    ``LaserBeam``, which is Gaussian.

    Examples
    --------
    >>> from materialite.models import BeamShape
    >>> beam = BeamShape.flat_top(50e-6)
    >>> round(beam.radius * 1e6, 1)
    50.0

    A ring with a third of the power in a flat middle, as some lasers give:

    >>> import numpy as np
    >>> x = (np.arange(200) - 99.5) * 1e-6
    >>> distance = np.hypot(*np.meshgrid(x, x))
    >>> middle, ring = distance < 30e-6, (distance > 50e-6) & (distance < 80e-6)
    >>> beam = BeamShape(middle / middle.sum() / 3 + ring / ring.sum() * 2 / 3, 1e-6)
    """

    def __init__(self, intensity, pixel_size, background=0.0):
        intensity = np.asarray(intensity, dtype=float)
        if intensity.ndim != 2 or intensity.size == 0:
            raise ValueError("The intensity must be a table with rows and columns.")
        if not (np.all(np.isfinite(intensity)) and np.isfinite(background)):
            raise ValueError("The intensity and background must be numbers.")
        if not 0 < pixel_size < np.inf:
            raise ValueError("The pixel size must be a number above zero.")
        if background == 0 and intensity.min() < 0:
            raise ValueError(
                "There are intensities below zero. Give the background of the picture."
            )
        intensity = np.maximum(intensity - background, 0)
        if not intensity.any():
            raise ValueError("There is no intensity above the background.")
        border = [intensity[0], intensity[-1], intensity[:, 0], intensity[:, -1]]
        border = np.concatenate(border).mean() / intensity.max()
        if border > 0.01:
            warnings.warn(
                f"The border of the beam profile has {border:.0%} of the highest "
                "intensity. Either the picture cuts off the beam, or a background is "
                "left that heats the metal far from the beam: subtract it with "
                "background. If the beam does end there, add a border of zeros.",
                stacklevel=2,
            )
        # From here on x comes first and y goes up
        shares = intensity[::-1].T
        rows, columns = [np.flatnonzero(shares.any(axis=axis)) for axis in (1, 0)]
        shares = shares[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
        shares = shares / shares.sum()
        self.pixel_size = float(pixel_size)

        x, y = [(np.arange(n) + 0.5) * self.pixel_size for n in shares.shape]
        middle = np.array([shares.sum(axis=1) @ x, shares.sum(axis=0) @ y])
        x, y = x - middle[0], y - middle[1]
        # The second term is the width of a pixel
        spread = np.diag([shares.sum(axis=1) @ x**2, shares.sum(axis=0) @ y**2])
        spread += np.eye(2) * self.pixel_size**2 / 12
        spread[0, 1] = spread[1, 0] = x @ shares @ y
        narrow, wide = np.sqrt(np.linalg.eigvalsh(spread))
        self.radius = float(2 * np.sqrt(narrow * wide))
        self.width = float(wide)
        # Finer parts than a tenth of the beam are gone before the metal melts
        detail = max(_find_detail(shares, self.pixel_size), self.radius / 10)
        self.detail = min(detail, float(narrow))
        size = np.array(shares.shape) * self.pixel_size
        self.extent = float(max(middle.max(), (size - middle).max()))
        self._low = -middle
        #: Share of the heat at lower x and y than each corner of the pixels
        self._below = np.zeros(np.array(shares.shape) + 1)
        self._below[1:, 1:] = shares.cumsum(axis=0).cumsum(axis=1)

    @classmethod
    def flat_top(cls, radius):
        """A round beam with the same intensity everywhere. The radius is in m."""
        return cls.ring(0.0, radius)

    @classmethod
    def ring(cls, inner_radius, outer_radius):
        """The same intensity everywhere between two radii in m, and none in the middle."""
        if not 0 <= inner_radius < outer_radius < np.inf:
            raise ValueError(
                "The outer radius must be a number above the inner one, and the inner one "
                "must not be negative."
            )
        # Enough pixels for a thin ring
        pixel = min(outer_radius / 100, (outer_radius - inner_radius) / 10)
        number = int(np.ceil(outer_radius / pixel)) + 1

        def is_inside(x, y):
            distance = np.hypot(x, y)
            return (distance >= inner_radius) & (distance < outer_radius)

        return cls(_draw(is_inside, number, number, pixel), pixel)

    @classmethod
    def elliptical(cls, radius_x, radius_y, angle=0.0):
        """
        A Gaussian that is wider in one direction than in the other.

        The radii in m are those at which the intensity is 1/e^2 of that in the middle.
        The angle in degrees turns the ellipse counterclockwise, as seen from above.
        """
        if not (0 < radius_x < np.inf and 0 < radius_y < np.inf and np.isfinite(angle)):
            raise ValueError("The radii must be numbers above zero, and the angle finite.")
        pixel = min(radius_x, radius_y) / 25
        turn = np.deg2rad(angle)
        cos, sin = np.cos(turn), np.sin(turn)
        # At 2.5 radii only 4e-6 of the intensity in the middle is left
        reach = 2.5 * np.hypot([radius_x * cos, radius_x * sin], [radius_y * sin, radius_y * cos])  # fmt: skip
        numbers = np.ceil(reach / pixel).astype(int) + 1

        def get_intensity(x, y):
            along, across = x * cos + y * sin, y * cos - x * sin
            square = (along / radius_x) ** 2 + (across / radius_y) ** 2
            return np.where(square < 2.5**2, np.exp(-2 * square), 0)

        return cls(_draw(get_intensity, *numbers, pixel), pixel)

    @classmethod
    def from_file(cls, path, pixel_size, background=0.0):
        """
        A measured beam from a table or a picture.

        A table is a text file with one row of numbers for each row of pixels, separated
        by commas, semicolons, tabs or spaces, or an array saved by NumPy (".npy").
        Pictures are any that Matplotlib reads, in shades of gray. A PNG has values from 0
        to 1, whatever the camera gave, and so has its background. The camera must not be
        saturated, and its values must be proportional to the intensity.
        """
        path = Path(path)
        kind = path.suffix.lower()
        if kind == ".npy":
            intensity = np.load(path)
        elif kind in (".csv", ".txt", ".tsv", ".dat"):
            text = path.read_text(encoding="utf-8-sig")
            for mark in ",;":
                text = text.replace(mark, " ")
            intensity = np.loadtxt(text.splitlines(), ndmin=2)
        else:
            from matplotlib.image import imread

            intensity = np.asarray(imread(path), dtype=float)
            if intensity.ndim == 3:
                colors = intensity[..., :3] if intensity.shape[2] > 2 else intensity[..., :1]  # fmt: skip
                if np.any(colors != colors[..., :1]):
                    raise ValueError(
                        "The picture has colors, and they do not say how strong the beam "
                        "is. Save the profile in shades of gray or as a table."
                    )
                intensity = colors[..., 0]
        return cls(intensity, pixel_size, background)

    def get_shares(self, edges_x, edges_y):
        """
        The share of the heat that falls into each box of a grid.

        The edges of the boxes are in m from the middle of the beam, from low to high. The
        first axis of the result is x and the second is y. With one more axis in front the
        edges are those of several grids, and so is the result.
        """
        edges_x, edges_y = [np.asarray(e, dtype=float) for e in (edges_x, edges_y)]
        shares = _get_shares(
            self._below, self._low, self.pixel_size,
            np.atleast_2d(edges_x), np.atleast_2d(edges_y),
        )  # fmt: skip
        return shares[0] if edges_x.ndim == 1 else shares


def get_beam_radius(beam_radius, beam_shape):
    """The radius of a beam that has either a radius or a shape."""
    if (beam_radius is None) == (beam_shape is None):
        raise ValueError("Give either a beam_radius or a beam_shape.")
    if beam_shape is None:
        return beam_radius
    if not isinstance(beam_shape, BeamShape):
        raise ValueError("The beam_shape must be a BeamShape.")
    return beam_shape.radius


def check_column_of_shape(column_share, beam_shape, stacklevel=2):
    """Warn if the depth of a keyhole is asked for, for a beam that is no Gaussian."""
    if column_share > 0 and beam_shape is not None:
        warnings.warn(
            "The depth of the column comes from a law that was measured with round "
            "Gaussian beams only. For this beam_shape it is that of a round Gaussian with "
            f"a radius of {beam_shape.radius * 1e6:.0f} um, so do not trust the depth of "
            "the melt pool. Without a measurement of this beam, use column_share=0.",
            stacklevel=stacklevel + 1,
        )


def _draw(get_intensity, number_x, number_y, pixel, parts=8):
    """A picture of a beam around its middle, with this many pixels on each side of it. Each
    pixel is the mean over some places in it."""
    x, y = [
        (np.arange(2 * n * parts) + 0.5) * pixel / parts - n * pixel
        for n in (number_x, number_y)
    ]
    rows = [
        get_intensity(x, y[n : n + parts, None]).reshape(parts, -1, parts).mean((0, 2))
        for n in range(0, len(y), parts)
    ]
    return np.array(rows)[::-1]


def _find_detail(shares, pixel):
    """
    How fine a beam is: the square root of the integral of its intensity squared over that
    of its slope squared, in the direction in which the slopes are largest. For a Gaussian
    that is the standard deviation.

    A sharp edge or noise would have it go to zero, and heat flow wipes both out at once.
    So it is taken after a blur by a quarter of itself.
    """
    # Room for the blur, or a beam would touch itself beyond the border
    size = [n + n // 2 + 2 for n in shares.shape]
    power = np.abs(np.fft.rfft2(shares, size)) ** 2
    # All but the first and the middle column stand for two
    power[:, 1 : (size[1] + 1) // 2] *= 2
    waves_x = 2 * np.pi * np.fft.fftfreq(size[0], pixel)
    waves_y = 2 * np.pi * np.fft.rfftfreq(size[1], pixel)
    low, high = 0.0, max(size) * pixel
    for _ in range(12):
        detail = (low + high) / 2
        blur_x, blur_y = [np.exp(-((w * detail / 4) ** 2)) for w in (waves_x, waves_y)]
        part = power * blur_x[:, None] * blur_y
        slopes = np.empty((2, 2))
        slopes[0, 0] = waves_x**2 @ part.sum(axis=1)
        slopes[1, 1] = part.sum(axis=0) @ waves_y**2
        slopes[0, 1] = slopes[1, 0] = waves_x @ part @ waves_y
        found = np.sqrt(part.sum() / (2 * np.linalg.eigvalsh(slopes)[-1]))
        if found > detail:
            low = detail
        else:
            high = detail
    return float(low + high) / 2


@njit(cache=True, nogil=True)
def _get_shares(below, low, pixel, edges_x, edges_y):
    number, num_x, num_y = len(edges_x), edges_x.shape[1], edges_y.shape[1]
    shares = np.empty((number, num_x - 1, num_y - 1))
    before, here = np.empty(num_y), np.empty(num_y)
    for n in range(number):
        for i in range(num_x):
            a, part_a = _find_place(edges_x[n, i], low[0], pixel, below.shape[0])
            for j in range(num_y):
                b, part_b = _find_place(edges_y[n, j], low[1], pixel, below.shape[1])
                # Heat is even within a pixel, so between corners this is exact
                here[j] = (1 - part_a) * (
                    (1 - part_b) * below[a, b] + part_b * below[a, b + 1]
                ) + part_a * (
                    (1 - part_b) * below[a + 1, b] + part_b * below[a + 1, b + 1]
                )
            if i > 0:
                for j in range(num_y - 1):
                    share = here[j + 1] - here[j] - before[j + 1] + before[j]
                    shares[n, i - 1, j] = max(share, 0.0)
            before, here = here, before
    return shares


@njit(cache=True)
def _find_place(x, low, pixel, corners):
    """The corner before a place, and how far it is from there to the next."""
    place = min(max((x - low) / pixel, 0.0), corners - 1.0)
    first = min(int(place), corners - 2)
    return first, place - first
