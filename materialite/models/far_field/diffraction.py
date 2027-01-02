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

import warnings

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from materialite.models.model import Model
from materialite.tensor import Order2SymmetricTensor, Orientation, Scalar, Vector


class FarFieldDiffraction(Model):
    """What a far-field detector records as a Material turns in a monochromatic X-ray beam.

    Every point is a small crystal. Points of one region that diffract through the same plane
    make one spot, at their intensity-weighted mean, as wide as they disagree. Spots closer
    than ``resolution`` are recorded as one.

    Parameters
    ----------
    reflections : Reflections
        The reference crystal. Strains are measured from it.
    wavelength : float
        In angstrom.
    distance : float
        From the rotation axis to the detector, in the length unit of the Material.
    pixel_size : float
        In the same unit.
    detector_pixels : int, default 2048
        Pixels along each side of the square detector, centred on the beam.
    min_eta : float, default 10
        Spots within this many degrees of the rotation axis on the detector are left out,
        because omega is poorly defined there.
    omega_range : tuple of float, default (0, 360)
        The turn over which frames are taken, in degrees.
    resolution : tuple of float, default (3, 0.5)
        Spots closer than this many pixels and degrees of omega merge.
    region_label : str, default "region"
        The grains. Only used to tell spots apart, never to find grains.

    Notes
    -----
    Strains are relative to the lattice given here, so an error of 0.1% in the lattice
    parameter, the wavelength or the distance reads as 0.1% of strain, and nothing in one scan
    can tell them apart: calibrate on a known standard. A detector centre that is off moves
    every grain, and a mirrored or shifted omega or detector axis turns every orientation.

    The rotation axis passes through the centre of the Material, along z. The Material needs an
    "orientation" field; "elastic_strain" (in the Material's axes) is zero if absent, and
    points whose "solid" field is false do not diffract. ``run`` adds ``state["spots"]``, a
    table with omega (degrees), y and z on the detector from the beam, intensity (diffracting
    volume), the widths of each spot in radius, azimuth (degrees) and omega (degrees), and the
    region and reflection that made most of it.

    The geometry is ideal: no detector tilt or distortion, and no structure, Lorentz or
    absorption factors. Reduce measured frames with MIDAS or hexrd, which do those.
    """

    def __init__(
        self,
        reflections,
        wavelength,
        distance,
        pixel_size,
        detector_pixels=2048,
        min_eta=10.0,
        omega_range=(0.0, 360.0),
        resolution=(3.0, 0.5),
        region_label="region",
    ):
        self.reflections = reflections
        self.wavelength = wavelength
        self.distance = distance
        self.pixel_size = pixel_size
        self.half_width = pixel_size * detector_pixels / 2
        self.min_eta = min_eta
        self.omega_range = omega_range
        self.resolution = resolution
        self.region_label = region_label

    def spot_positions(self, g, position, branch):
        """Where reciprocal vectors g of crystals at ``position`` put their spots.

        ``g`` and ``position`` (a Vector from the rotation axis) are given before any turn.
        Each g reflects at two angles, chosen by ``branch`` (a Scalar of +1 or -1). Returns
        omega in radians, y and z on the detector, and whether the spot is recorded at all.
        """
        gx, gy = g * Vector.X, g * Vector.Y
        rho = (gx**2 + gy**2).sqrt
        # 1e-12 keeps a plane normal to the rotation axis, which never reflects, finite
        cosine = -0.5 * self.wavelength * (g * g) / (rho + 1e-12)
        bragg = branch * cosine.apply(lambda c: np.arccos(np.clip(c, -1, 1)))
        omega = bragg - Scalar(np.arctan2(gy.components, gx.components), gx.dims)
        turn = about_z(omega)
        turned_g = g.rotate(turn)
        ray = Vector.X + self.wavelength * turned_g
        start = position.rotate(turn)
        spot = start + ray * ((self.distance - start * Vector.X) / (ray * Vector.X))
        y, z = spot * Vector.Y, spot * Vector.Z

        across, along = turned_g * Vector.Y, turned_g * Vector.Z
        off_axis = across.abs / ((across**2 + along**2).sqrt + 1e-12)
        start, stop = self.omega_range
        recorded = (
            (np.abs(cosine.components) <= 1)
            & ((np.degrees(omega.components) - start) % 360 <= stop - start)
            & (off_axis.components >= np.sin(np.radians(self.min_eta)))
            & (np.abs(y.components) <= self.half_width)
            & (np.abs(z.components) <= self.half_width)
        )
        return omega, y, z, Scalar(recorded, omega.dims)

    def run(self, material, points_per_block=4000):
        self.verify_material(material, ["orientation", self.region_label])
        fields = material.get_fields()
        solid = fields["solid"].to_numpy(bool) if "solid" in fields else slice(None)
        position = Vector(
            (fields[["x", "y", "z"]].to_numpy() - material.center)[solid], "p"
        )
        orientation = Orientation(material.extract("orientation").rotation_matrix, "p")
        orientation = orientation[solid]
        if "elastic_strain" in fields:
            strain = material.extract("elastic_strain")[solid]
        else:
            if "stress" in fields:
                warnings.warn(
                    'The Material has a "stress" field but no "elastic_strain" field, so '
                    "the spots are those of an unstrained crystal."
                )
            strain = Order2SymmetricTensor.zero().repeat(len(position), "p")
        regions, region = np.unique(
            fields[self.region_label].to_numpy()[solid], return_inverse=True
        )

        h = self.reflections.vectors
        shape = (len(regions), 2, len(h))
        # per spot: points, then sums of the radius and its square, and of the cosine and
        # sine of the azimuth and of omega. Averaging in radius and azimuth keeps a spot
        # that is smeared along its ring on the ring.
        sums = np.zeros((7, np.prod(shape)))
        for block in range(0, len(position), points_per_block):
            part = slice(block, block + points_per_block)
            g = (Order2SymmetricTensor.identity() + strain[part]).inv
            g = g @ h.rotate(orientation[part]).reorder("ph")
            omega, y, z, recorded = self.spot_positions(
                g, position[part], Scalar([1.0, -1.0], "b")
            )
            seen = recorded.reorder("pbh").components
            p, b, k = np.nonzero(seen)
            spot = np.ravel_multi_index((region[part][p], b, k), shape)
            omega, y, z = (a.reorder("pbh").components[seen] for a in (omega, y, z))
            radius, azimuth = np.hypot(y, z), np.arctan2(z, y)
            values = [np.ones_like(y), radius, radius**2]
            values += [f(a) for a in (azimuth, omega) for f in (np.cos, np.sin)]
            for total, value in zip(sums, values):
                total += np.bincount(spot, value, minlength=len(total))

        made = np.nonzero(sums[0])[0]
        radius, square, *circle = sums[1:, made] / sums[0, made]
        grain, _, reflection = np.unravel_index(made, shape)
        azimuth, omega = np.arctan2(circle[1], circle[0]), np.arctan2(
            circle[3], circle[2]
        )
        azimuth_width, omega_width = (
            np.degrees(np.sqrt(-2 * np.log(np.clip(np.hypot(c, s), 1e-12, 1))))
            for c, s in (circle[:2], circle[2:])
        )
        spots = pd.DataFrame(
            {
                "omega": np.degrees(omega) % 360,
                "y": radius * np.cos(azimuth),
                "z": radius * np.sin(azimuth),
                "intensity": sums[0, made] * np.prod(material.spacing),
                "radius_width": np.sqrt(np.maximum(square - radius**2, 0)),
                "azimuth_width": azimuth_width,
                "omega_width": omega_width,
                self.region_label: regions[grain],
                "reflection": reflection,
            }
        )
        result = material.copy()
        result.state["spots"] = self._merge(spots)
        return result

    def _merge(self, spots):
        """Record spots that the detector cannot tell apart as one."""
        pixels, degrees = self.resolution
        tree = spot_tree(spots, self.pixel_size * pixels, degrees)
        pairs = tree.query_pairs(1.0, output_type="ndarray") % max(len(spots), 1)
        graph = coo_matrix(
            (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), [len(spots)] * 2
        )
        group = connected_components(graph, directed=False)[1]
        angle = np.radians(spots.omega)
        sums = spots.intensity.groupby(group).sum().to_numpy()
        y, z, cosine, sine = (
            (value * spots.intensity).groupby(group).sum().to_numpy() / sums
            for value in (spots.y, spots.z, np.cos(angle), np.sin(angle))
        )
        # the other columns are those of the strongest spot of each group
        merged = spots.loc[spots.intensity.groupby(group).idxmax()]
        return merged.assign(
            omega=np.degrees(np.arctan2(sine, cosine)) % 360,
            y=y,
            z=z,
            intensity=sums,
        ).reset_index(drop=True)


def about_z(angle):
    """The turn of the sample: by ``angle`` (a Scalar, radians) about the rotation axis."""
    matrix = np.zeros((*angle.shape, 3, 3))
    matrix[..., 0, 0] = matrix[..., 1, 1] = np.cos(angle.components)
    matrix[..., 1, 0] = np.sin(angle.components)
    matrix[..., 0, 1] = -matrix[..., 1, 0]
    matrix[..., 2, 2] = 1
    return Orientation(matrix, angle.dims)


def periodic_tree(points, period):
    """A KD-tree of points whose last coordinate repeats; found indices are modulo
    len(points)."""
    turn = np.zeros(points.shape[1])
    turn[-1] = period
    return cKDTree(np.concatenate([points, points + turn, points - turn]))


def spot_coordinates(spots, length, degrees):
    """y, z and omega of spots in units of a search window."""
    return np.column_stack(
        [spots["y"] / length, spots["z"] / length, spots["omega"] % 360 / degrees]
    )


def spot_tree(spots, length, degrees):
    return periodic_tree(spot_coordinates(spots, length, degrees), 360 / degrees)
