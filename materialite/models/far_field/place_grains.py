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
from scipy.spatial import cKDTree

from materialite.models.model import Model
from materialite.tensor import Order2SymmetricTensor, Orientation, Vector


class PlaceGrains(Model):
    """A table of grains, as regions of a Material.

    ``FindGrains`` returns its grains through this model, and ``from_midas`` and
    ``from_hexrd`` read the grain tables that those programs write, so all three give
    the same Material.

    Parameters
    ----------
    grains : DataFrame
        A row per grain, with "orientation" (an Orientation, crystal to sample) and
        "centroid" (a Vector from the rotation axis). "elastic_strain" (in the sample's
        axes) and "volume" are optional, and other columns are kept.
    region_label : str, default "region"

    Notes
    -----
    ``run`` returns the Material with a region per grain, and the table as its regional
    fields. The rotation axis passes through the centre of the Material, along z, as for
    ``FarFieldDiffraction``. Each point goes to the grain whose centre is nearest, larger
    grains reaching farther. Volumes are relative: they are scaled to fill the Material.
    Far-field diffraction does not measure grain shapes, so the regions are a stand-in,
    and points outside a "solid" field get one too.

    A stress simulation does not feel "elastic_strain" by itself. To start from the
    measured strains, give their negative as the eigenstrain of SmallStrainFFT.
    """

    def __init__(self, grains, region_label="region"):
        missing = {"orientation", "centroid"} - set(grains.columns)
        if missing or len(grains) == 0:
            raise ValueError(
                "grains needs rows, with the columns orientation and centroid"
            )
        if region_label in ["orientation", "elastic_strain", "volume", "grain_id"]:
            raise ValueError(f"region_label {region_label!r} is a value of the table")
        matrices = np.array([q.rotation_matrix for q in grains.orientation])
        if not np.allclose(matrices @ matrices.swapaxes(1, 2), np.eye(3), atol=1e-3):
            raise ValueError("every orientation must be a rotation")
        self.grains = grains.reset_index(drop=True)
        self.region_label = region_label

    def run(self, material):
        label, grains = self.region_label, self.grains
        for name in [label, *grains.columns]:
            if name in material.fields:
                material = material.remove_field(name)
        fields = material.fields
        points = fields[["x", "y", "z"]].to_numpy()
        solid = fields["solid"].sum() if "solid" in fields else len(points)
        position = np.array([c.components for c in grains.centroid]) + material.center
        volume = np.ones(len(grains))
        if "volume" in grains:
            volume = grains.volume.to_numpy(float)
        volume = volume / volume.sum() * solid * np.prod(material.spacing)
        # nearest centre, measured as |x - centre|^2 - radius^2, by lifting to 4D
        radius = (3 * volume / (4 * np.pi)) ** (1 / 3)
        lift = np.sqrt(radius.max() ** 2 - radius**2)
        _, region = cKDTree(np.column_stack([position, lift])).query(
            np.column_stack([points, np.zeros(len(points))])
        )
        without_points = len(grains) - len(np.unique(region))
        if without_points:
            warnings.warn(
                f"{without_points} grains got no point of the Material; they are only in "
                "its regional fields. Use a finer grid, or check that the Material is "
                "in the table's frame and units."
            )
        table = grains.assign(
            **{label: np.arange(len(grains))},
            centroid=Vector(position, "p"),
            volume=volume,
        )
        return material.create_fields({label: region}).create_regional_fields(
            label, table
        )

    @classmethod
    def from_midas(cls, path, region_label="region"):
        """The grains of a Grains.csv that MIDAS wrote for a far-field scan.

        Columns are found by name: O11 to O33, X, Y, Z (micrometres), a to gamma,
        eKen11 to eKen33 (the strain fitted to d-spacings, in microstrain and sample
        axes), GrainRadius, Confidence, and PhaseNr (kept as "phase_number", so that a
        "phase" field of the Material stays). Lengths are in micrometres,
        so the Material's must be too. MIDAS sets a* of a crystal along X where
        materialite sets a, which matters for hexagonal grains and is undone here.

        Where MIDAS did not solve a strain (no residual, all zeros, or a component at
        its bound of 10000 microstrain) the grain's strain is NaN, with a warning.
        """
        with open(path) as file:
            lines = file.readlines()
        header = next(
            (
                i
                for i, line in enumerate(lines)
                if line.startswith("%") and "O11" in line.split()
            ),
            None,
        )
        if header is None or not "".join(lines[header + 1 :]).strip():
            raise ValueError(
                f"{path} needs a line of column names with O11, and grains below it"
            )
        table = pd.DataFrame(
            np.loadtxt(lines[header + 1 :], ndmin=2),
            columns=lines[header].lstrip("%").split(),
        )
        matrix = [f"{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)]
        orientation = np.array(table[["O" + ij for ij in matrix]]).reshape(-1, 3, 3)
        angles = table[["alpha", "beta", "gamma"]].to_numpy()
        right = (np.abs(angles - 90) < 1).all(axis=1)
        hexagonal = (np.abs(angles - [90, 90, 120]) < 1).all(axis=1)
        if not (right | hexagonal).all():
            raise ValueError(
                "only cells with right angles and hexagonal cells have agreed crystal axes"
            )
        # a is at -30 degrees from MIDAS's x
        turn = Orientation.from_rotation_vector(Vector([0, 0, -np.pi / 6]))
        orientation[hexagonal] = orientation[hexagonal] @ turn.rotation_matrix
        strain = np.array(table[["eKen" + ij for ij in matrix]])  # microstrain
        unsolved = (
            ~(table.RMSErrorStrain.to_numpy() > 0)
            | ~strain.any(axis=1)
            | (np.abs(strain) > 9999).any(axis=1)
        )
        strain = Order2SymmetricTensor.from_cartesian(
            strain.reshape(-1, 3, 3) * 1e-6, "p"
        ).components
        if unsolved.any():
            warnings.warn(
                f"MIDAS solved no strain for {unsolved.sum()} grains; theirs is NaN."
            )
            strain[unsolved] = np.nan
        grains = pd.DataFrame(
            {
                "orientation": Orientation(orientation, "p"),
                "elastic_strain": Order2SymmetricTensor(strain, "p"),
                "centroid": Vector(table[["X", "Y", "Z"]].to_numpy(), "p"),
                "volume": table.GrainRadius**3,
                "completeness": table.Confidence,
                "grain_id": table.iloc[:, 0].astype(int),
            }
        )
        if "PhaseNr" in table:
            grains["phase_number"] = table.PhaseNr.astype(int)
        return cls(grains, region_label)

    @classmethod
    def from_hexrd(cls, path, region_label="region"):
        """The grains of a grains.out that hexrd wrote.

        Its columns are the grain's number, completeness, chi squared, the exponential
        map of its orientation, its position in millimetres, the inverse stretch V^-1
        (so the elastic strain is V - I) and ln V. Positions become micrometres, so the
        Material's lengths must be too. hexrd's sample turns about y with the beam along
        -z; those become materialite's z and x. It gives no volumes, so grains are
        equal. Its crystal axes are materialite's: a along X, c along Z.
        """
        table = np.loadtxt(path, ndmin=2)
        if table.shape[1] != 21:
            raise ValueError(f"{path} does not have the 21 columns of a grains.out")
        # ours x, y, z are hexrd's -z, -x, y
        axes = np.array([[0.0, 0, -1], [-1, 0, 0], [0, 1, 0]])
        crystal = Orientation.from_rotation_vector(Vector(table[:, 3:6], "p"))
        # the strain columns are in materialite's order, with its factors of sqrt(2)
        stretch = Order2SymmetricTensor(table[:, 9:15], "p").inv
        strain = (stretch - Order2SymmetricTensor.identity()).rotate(
            Orientation(axes, "")
        )
        grains = pd.DataFrame(
            {
                "orientation": Orientation(axes @ crystal.rotation_matrix, "p"),
                "elastic_strain": strain,
                "centroid": Vector(1000 * table[:, 6:9] @ axes.T, "p"),
                "completeness": table[:, 1],
                "chi_squared": table[:, 2],
                "grain_id": table[:, 0].astype(int),
            }
        )
        return cls(grains, region_label)
