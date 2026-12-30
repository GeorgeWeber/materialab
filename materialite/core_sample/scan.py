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

"""Scan lines that fill the layers of a part."""

import numpy as np

from materialite.models.laser_path import LaserPath


def scan_layers(
    material,
    power,
    speed,
    hatch_spacing,
    angle=0.0,
    rotation=67.0,
    inset=0.0,
    turn_time=0.5e-3,
    layer_pause=10.0,
    bidirectional=True,
):
    """
    A ``LaserPath`` of parallel lines over every layer of a part, from the bottom up.

    The lines are cut where they leave the metal, so that a hole or a gap is not
    scanned, and pieces shorter than a point are left out. There are no passes along the outline: add them to the path yourself if
    your machine makes them.

    Parameters
    ----------
    material : Material
        The part, with the field "solid": points with a value above 0 are metal.
        Without the field all points are. Each layer of points along z is one layer of
        the build.
    power : float
        Laser power in W.
    speed : float
        In m/s.
    hatch_spacing : float
        Distance between lines in m.
    angle : float, default 0.0
        Direction of the lines of the first layer, in degrees from x.
    rotation : float, default 67.0
        Turn of the lines from one layer to the next, in degrees.
    inset : float, default 0.0
        Length in m by which a line stops short of the edge of the metal at each of its
        ends, measured along the line.
    turn_time : float, default 0.5e-3
        Time in s with the laser off between two lines.
    layer_pause : float, default 10.0
        Time in s from the last line of a layer to the first of the next, in which new
        powder is spread.
    bidirectional : bool, default True
        Whether every other line runs backwards.

    Returns
    -------
    LaserPath
        Its heights z are the tops of the layers, half a spacing above the points.
    """
    if not (power > 0 and speed > 0 and hatch_spacing > 0):
        raise ValueError("The power, speed and hatch spacing must be above zero.")
    if inset < 0 or turn_time < 0 or layer_pause < 0:
        raise ValueError("The inset and the times must not be negative.")
    solid = get_solid(material)
    corner = np.asarray(material.origin, float) - np.asarray(material.spacing) / 2
    starts, ends, start_times, end_times = [], [], [], []
    time = 0.0
    for layer in range(solid.shape[2]):
        lines = _fill(
            solid[:, :, layer],
            np.asarray(material.spacing[:2], float),
            hatch_spacing,
            np.deg2rad(angle + layer * rotation),
            inset,
            bidirectional,
        )
        if not lines:
            continue
        if starts:
            time += layer_pause
        top = (layer + 1) * material.spacing[2]
        for number, (start, end) in enumerate(lines):
            time += turn_time if number else 0.0
            starts.append(corner + [*start, top])
            ends.append(corner + [*end, top])
            start_times.append(time)
            time += np.linalg.norm(end - start) / speed
            end_times.append(time)
    if not starts:
        raise ValueError("No scan line fits into the part.")
    return LaserPath(starts, ends, start_times, end_times, [power] * len(starts))


def get_solid(material):
    """Whether there is metal at each point, as an array with the axes x, y and z."""
    if "solid" not in material.get_fields():
        return np.ones(np.asarray(material.dimensions).astype(int), dtype=bool)
    solid = material.extract("solid").astype(float) > 0
    if not solid.any():
        raise ValueError('The field "solid" is zero everywhere.')
    return solid.reshape(np.asarray(material.dimensions).astype(int))


def _fill(solid, spacing, hatch_spacing, angle, inset, bidirectional):
    """Start and end of the lines in one layer, from the corner of the layer."""
    size = np.array(solid.shape) * spacing
    along = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-along[1], along[0]])
    reach = np.linalg.norm(size) / 2
    count = int(np.ceil(reach / hatch_spacing))
    # Along the steps of a slanted edge a line can touch the metal for less than a point
    shortest = (1 - 1e-6) * spacing.min()
    lines = []
    row = 0
    for offset in (np.arange(-count, count) + 0.5) * hatch_spacing:
        pieces = _cut(solid, spacing, size / 2 + offset * across, along, reach)
        pieces = [(a + inset, b - inset) for a, b in pieces]
        pieces = [(a, b) for a, b in pieces if b - a > shortest]
        if not pieces:
            continue
        if bidirectional and row % 2:
            pieces = [(b, a) for a, b in reversed(pieces)]
        row += 1
        middle = size / 2 + offset * across
        lines += [(middle + a * along, middle + b * along) for a, b in pieces]
    return lines


def _cut(solid, spacing, middle, along, reach):
    """
    Stretches of a line that lie in the metal, as distances from its middle. The line
    changes from metal to gap only where it crosses a face between two points, so it is
    enough to look once between crossings.
    """
    crossings = [np.array([-reach, reach])]
    for axis in range(2):
        if abs(along[axis]) > 1e-12:
            faces = np.arange(solid.shape[axis] + 1) * spacing[axis]
            crossings.append((faces - middle[axis]) / along[axis])
    crossings = np.unique(np.clip(np.concatenate(crossings), -reach, reach))
    # Through a corner of a point a line crosses two faces at once
    crossings = crossings[np.diff(crossings, prepend=-np.inf) > 1e-9 * reach]
    centers = (crossings[1:] + crossings[:-1]) / 2
    # A line along a face, as one through the middle of the part can be, takes one side
    places = (middle + centers[:, None] * along) / spacing + 1e-9
    points = np.floor(places).astype(int)
    inside = np.all((points >= 0) & (points < solid.shape), axis=1)
    inside[inside] = solid[tuple(points[inside].T)]
    change = np.flatnonzero(np.diff(np.concatenate([[False], inside, [False]])))
    return [(crossings[a], crossings[b]) for a, b in zip(change[::2], change[1::2])]
