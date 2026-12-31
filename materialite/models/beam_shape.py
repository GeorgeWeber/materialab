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

import re
import warnings
from pathlib import Path

import numpy as np
from numba import njit

# In m. A laser beam that is wider than this is one in other units
_LARGEST = 0.1
# What is between two numbers of a table
_MARK = re.compile(r" *[,;\t] *| +")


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
        then is set to zero. That leaves the upper half of the noise of a camera, which the
        many pixels around a beam can add up to more heat than that of the beam. So crop
        the picture to about 2.5 radii on each side, and give a background that is higher
        than the mean one by the standard deviation of the noise. Not much more: 2 % of the
        highest intensity too much makes a Gaussian 9 % narrower. There is a warning if the
        border of the picture holds too much.

    Attributes
    ----------
    radius : float
        In m. Twice the standard deviation of the intensity, or half of the diameter that is
        called D4sigma. For a round Gaussian it is the radius at 1/e^2, for a flat top its
        own radius. For a ring it is more than the outer radius: 58 um for one from 30 to
        50 um. If the beam is not equally wide in all directions, it is the geometric mean of
        the widest and narrowest. The models take it as their ``beam_depth`` if none is
        given, so give one for a ring.
    width : float
        Standard deviation in m along the direction in which the beam is widest.
    finest : float
        In m, the standard deviation of a Gaussian that is about as fine as the finest
        parts of the beam: a little less than half of the thickness of a ring.
    detail : float
        The same, but at least a sixth of the radius. The models choose their time steps by
        it.
    details : tuple of float
        The detail along x and along y, by which ``ThermalMap`` chooses its fine grids. Both
        are ``detail``, but for a beam from ``elliptical``: that has no fine parts along its
        wide side, and gets a coarser grid that way.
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
        if np.ma.is_masked(intensity):
            raise ValueError("The intensity has masked pixels. Fill them in first.")
        intensity = np.asarray(intensity, dtype=float)
        if intensity.ndim != 2 or intensity.size == 0:
            raise ValueError("The intensity must be a table with rows and columns.")
        if not (np.all(np.isfinite(intensity)) and np.isfinite(background)):
            raise ValueError("The intensity and background must be numbers.")
        if np.ndim(pixel_size) != 0:
            raise ValueError("The pixel size must be one number: pixels are square.")
        if not 0 < pixel_size < np.inf:
            raise ValueError("The pixel size must be a number above zero.")
        if pixel_size > _LARGEST / 100:
            raise ValueError(f"The pixel size is in m, and {pixel_size:g} m is too large.")
        if background == 0 and intensity.min() < 0:
            raise ValueError(
                "There are intensities below zero. Give the background of the picture."
            )
        intensity = np.maximum(intensity - background, 0)
        if not intensity.any():
            raise ValueError("There is no intensity above the background.")
        border = [intensity[0], intensity[-1], intensity[:, 0], intensity[:, -1]]
        border = np.concatenate(border).mean()
        frame = np.array(intensity.shape) * float(pixel_size)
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
        # Of an even glow over the whole picture that is as bright as its border: the share
        # of the heat, and of the squared width of the beam
        glow = border * intensity.size / intensity.sum()
        wider = glow * np.sum(frame**2) / 12 / np.trace(spread)
        if glow > 0.01 or wider > 0.1:
            warnings.warn(
                "The border of the beam profile is not dark. If all of the picture is as "
                f"bright as its border, that is {glow:.1%} of the heat, and it makes the "
                f"beam wider: its radius comes out as {self.radius * 1e6:.3g} um. Noise "
                "of a camera does this too, because it is cut off at zero. Crop the "
                "picture to about 2.5 radii around the beam, and give a slightly higher "
                "background. If the picture cuts off the beam, take a larger one. If the "
                "beam does end there, add a border of zeros.",
                stacklevel=2,
            )
        finest = _find_detail(shares, self.pixel_size, self.radius)
        self.finest = min(finest, float(narrow))
        # Finer parts than this are mostly gone before the metal melts
        self.detail = min(max(self.finest, self.radius / 6), float(narrow))
        # A weak part of a picture may be fine along one axis only and hardly show in any
        # number for the whole beam, so both axes get the finest
        self.details = self.detail, self.detail
        size = np.array(shares.shape) * self.pixel_size
        self.extent = float(max(middle.max(), (size - middle).max()))
        self._low = -middle
        #: Share of the heat at lower x and y than each corner of the pixels
        self._below = np.zeros(np.array(shares.shape) + 1)
        self._below[1:, 1:] = shares.cumsum(axis=0).cumsum(axis=1)

    def __repr__(self):
        columns, rows = np.array(self._below.shape) - 1
        return (
            f"<BeamShape with a radius of {self.radius * 1e6:.3g} um, "
            f"{columns} by {rows} pixels of {self.pixel_size * 1e6:.3g} um>"
        )

    def __eq__(self, other):
        """Whether the heat is spread out in the same way, on the same pixels."""
        if not isinstance(other, BeamShape):
            return NotImplemented
        return (
            self.pixel_size == other.pixel_size
            and np.array_equal(self._low, other._low)
            and np.array_equal(self._below, other._below)
        )

    def __hash__(self):
        return hash((self.pixel_size, self.radius, self._below.shape))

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
        _check_size(outer_radius)
        pixel = outer_radius / 250
        x = (np.arange(-251, 251) + 0.5) * pixel
        distance = np.hypot(x, x[:, None])
        # How much of each pixel is inside of the edge, as if that were straight there
        outer, inner = [
            np.clip((radius - distance) / pixel + 0.5, 0, 1)
            for radius in (outer_radius, inner_radius)
        ]
        return cls(outer - inner if inner_radius > 0 else outer, pixel)

    @classmethod
    def elliptical(cls, radius_x, radius_y, angle=0.0):
        """
        A Gaussian that is wider in one direction than in the other.

        The radii in m are those at which the intensity is 1/e^2 of that in the middle.
        The angle in degrees turns the ellipse counterclockwise, as seen from above.
        """
        if not (0 < radius_x < np.inf and 0 < radius_y < np.inf and np.isfinite(angle)):
            raise ValueError("The radii must be numbers above zero, and the angle finite.")
        _check_size(max(radius_x, radius_y))
        narrow, wide = sorted([radius_x, radius_y])
        # 100 * 1e-6 is a little less than 100e-6, so the limit itself needs some room
        if wide > 100 * narrow * (1 + 1e-12):
            raise ValueError("One radius must not be more than 100 times the other.")
        turn = np.deg2rad(angle)
        cos, sin = np.cos(turn), np.sin(turn)
        # At 2.5 radii only 4e-6 of the intensity in the middle is left
        reach = 2.5 * np.hypot([radius_x * cos, radius_x * sin], [radius_y * sin, radius_y * cos])  # fmt: skip
        pixel = max(narrow / 20, reach.max() / 1000)
        x, y = [(np.arange(-n, n) + 0.5) * pixel for n in np.ceil(reach / pixel) + 1]
        along, across = x * cos + y[:, None] * sin, y[:, None] * cos - x * sin
        # The pixels, whose heat is even, make the beam wider by as much as this takes away
        square = along**2 / (radius_x**2 - pixel**2 / 3)
        square += across**2 / (radius_y**2 - pixel**2 / 3)
        intensity = np.where(square < 2.5**2, np.exp(-2 * square), 0)
        beam = cls(intensity[::-1], pixel)
        # How fast a turned Gaussian falls off along x and along y
        details = 0.5 / np.hypot([cos / radius_x, sin / radius_x], [sin / radius_y, cos / radius_y])  # fmt: skip
        beam.details = tuple(float(max(each, beam.detail)) for each in details)
        return beam

    @classmethod
    def from_file(cls, path, pixel_size, background=0.0):
        """
        A measured beam from a table or a picture.

        A table is a text file with one row of numbers for each row of pixels and nothing
        else, so no names and no positions. They have decimal points, and are separated by
        commas, semicolons, tabs or spaces, one kind of these in the whole file. Or it is
        an array saved by NumPy (".npy").
        Pictures are any that Matplotlib reads, in shades of gray. A PNG has values from 0
        to 1, whatever the camera gave, and so has its background. The camera must not be
        saturated, and its values must be proportional to the intensity.
        """
        path = Path(path)
        kind = path.suffix.lower()
        if kind == ".npy":
            intensity = np.load(path)
        elif kind in (".csv", ".txt", ".tsv", ".dat"):
            intensity = _read_table(path.read_text(encoding="utf-8-sig"))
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
            "the melt pool. To set the depth from a measurement of this beam, use "
            "column_share=0 and a beam_depth.",
            stacklevel=stacklevel + 1,
        )


def _check_size(radius):
    if radius > _LARGEST:
        raise ValueError(f"The radius is in m, and {radius:g} m is too large.")


def _read_table(text):
    """The numbers of a table, or an error that says where it has something else."""
    lines = [line.strip(" \r") for line in text.split("\n")]
    lines = [line for line in lines if line.strip()]
    # Letters in the first line, but for those of numbers such as 1e-3
    if lines and re.search(r"[^\W\d_]", re.sub(r"[\d.][eE][-+]?\d", "", lines[0])):
        raise ValueError(
            "Row 1 of the table has something that is not a number: "
            f"{lines[0][:40]!r}. Leave out headers."
        )
    marks = {mark.strip(" ") for line in lines for mark in _MARK.findall(line)}
    if len(marks) > 1:
        raise ValueError(
            "The table has more than one kind of mark between its numbers (commas, "
            "semicolons, tabs, spaces). If the commas are decimal commas, save it with "
            "decimal points."
        )
    rows = [_MARK.split(line) for line in lines]
    for number, row in enumerate(rows, 1):
        try:
            rows[number - 1] = [float(each) for each in row]
        except ValueError:
            if not all(row):
                empty = row.index("") + 1
                raise ValueError(
                    f"Row {number} of the table has nothing in column {empty}."
                ) from None
            raise ValueError(
                f"Row {number} of the table has something that is not a number: "
                f"{lines[number - 1][:40]!r}. Leave out headers."
            ) from None
        if len(row) != len(rows[0]):
            raise ValueError(
                f"Row {number} of the table has {len(row)} numbers, and the first has "
                f"{len(rows[0])}."
            )
    return np.array(rows, ndmin=2)


def _find_detail(shares, pixel, radius):
    """
    How fine a beam is: the square root of the integral of its intensity squared over twice
    that of its slope squared, in the direction in which the slopes are largest. For a
    Gaussian that is the standard deviation.

    A sharp edge or noise would have it go to zero, and heat flow wipes both out at once.
    So it is taken after a blur by a quarter of itself.
    """
    # Many more pixels than this across the beam only take time
    group = max(int(radius / 100 / pixel), 1)
    if group > 1:
        room = [(0, -n % group) for n in shares.shape]
        shares = np.pad(shares, room)
        rows, columns = np.array(shares.shape) // group
        shares = shares.reshape(rows, group, columns, group).sum(axis=(1, 3))
        pixel = pixel * group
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
