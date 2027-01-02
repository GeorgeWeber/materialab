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

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from materialite.get_ipf_colors import get_symmetry_operators
from materialite.models.model import Model
from materialite.tensor import Orientation, Vector

_CHUNK = 100_000


class PlaceOrientations(Model):
    """Orientations measured at points, such as a near-field map, on a Material.

    Parameters
    ----------
    points : DataFrame
        A row per measured point, with "position" (a Vector from the rotation axis, in
        the units of the Material) and "orientation" (an Orientation, crystal to
        sample). The points of one layer share their z. Two columns are optional:
        "completeness", from 0 to 1, and "apex", which is 1 or -1 for a point that
        stands for an equilateral triangle with a corner towards +y or -y.
    reach : float or array
        How far in x and y a measured point speaks for points of the Material, for all
        or for each. With "apex", the circumradius of its triangle, and only points
        inside the triangle count.
    min_completeness : float, default 0
        Where the completeness is below this, there is no grain.
    boundary_angle : float, default 5
        Neighbouring points of the Material that differ by more than about this many
        degrees belong to different grains.
    unit_cell : str, default "cubic"
        "cubic" or "hexagonal".
    region_label : str, default "region"

    Notes
    -----
    ``run`` returns the Material with "orientation" at each point, "completeness" if
    given, and the number of its grain in ``region_label``. Grains are the sets of
    points that are connected through their faces without crossing a boundary.

    The rotation axis passes through the centre of the Material, along z, as for
    ``FarFieldDiffraction``. Each point takes the nearest layer in z, and none beyond
    half a layer step past the first and last. A single layer is used at every z.

    A point with no grain gets the region -1, the identity orientation and 0 in the
    field "solid", so that stress solvers treat it as empty. Functions that describe
    grains list -1 like any other region. "completeness" stays as measured, and is 0
    where nothing was. A "solid" field that is already there, such as pores from a CT
    scan, is kept: what it empties stays empty.
    """

    def __init__(
        self,
        points,
        reach,
        min_completeness=0.0,
        boundary_angle=5.0,
        unit_cell="cubic",
        region_label="region",
    ):
        if {"position", "orientation"} - set(points.columns) or len(points) == 0:
            raise ValueError(
                "points needs rows, with the columns position and orientation"
            )
        if region_label in ["orientation", "completeness", "solid"]:
            raise ValueError(f"region_label {region_label!r} is a field of its own")
        self.points = points.reset_index(drop=True)
        self.reach = np.broadcast_to(np.asarray(reach, float), len(points))
        self.min_completeness = min_completeness
        self.boundary_angle = boundary_angle
        self.symmetry = get_symmetry_operators(unit_cell)
        self.region_label = region_label

    def run(self, material):
        row = self._nearest(material)
        found = row >= 0
        completeness = None
        if "completeness" in self.points:
            measured = self.points.completeness.to_numpy(float)
            completeness = np.where(found, measured[row], 0.0)
            found = found & (completeness >= self.min_completeness)
        if not found.any():
            raise ValueError(
                "no point of the Material has a measured orientation; check that its "
                "lengths have the units of the map, and that the rotation axis passes "
                "through its centre"
            )
        matrices = np.tile(np.eye(3), (len(row), 1, 1))
        measured = np.array([q.rotation_matrix for q in self.points.orientation])
        matrices[found] = measured[row[found]]

        new = {
            self.region_label: self._grains(material, matrices, found),
            "orientation": Orientation(matrices, "p"),
        }
        if completeness is not None:
            new["completeness"] = completeness
        fields = material.get_fields()
        if "solid" in fields:
            new["solid"] = fields["solid"].to_numpy() * found
        elif not found.all():
            new["solid"] = found.astype(float)
        # the new fields take the place of any of the same name, by point or by region
        for name in new:
            if name in material.fields:
                material = material.remove_field(name)
            for label, table in list(material._regional_fields.items()):
                if name in table and name != label:
                    material = material.remove_field(name, in_regional_field=label)
        return material.create_fields(new)

    def _nearest(self, material):
        """The row of the measured point for each point of the Material, or -1."""
        x = material.fields[["x", "y", "z"]].to_numpy() - material.center
        measured = np.array([p.components for p in self.points.position])
        layers, of_layer = np.unique(measured[:, 2].round(6), return_inverse=True)
        steps = np.diff(layers)
        layer = np.searchsorted(layers[:-1] + 0.5 * steps, x[:, 2])
        if len(layers) > 1:
            first = layers[0] - 0.5 * steps[0] * (1 + 1e-6)
            last = layers[-1] + 0.5 * steps[-1] * (1 + 1e-6)
            layer[(x[:, 2] < first) | (x[:, 2] > last)] = -1
        row = np.full(len(x), -1)
        for k in range(len(layers)):
            here = np.flatnonzero(layer == k)
            mine = np.flatnonzero(of_layer == k)
            distance, nearest = cKDTree(measured[mine, :2]).query(x[here, :2])
            near = mine[nearest]
            reach = self.reach[near] * (1 + 1e-6)
            if "apex" in self.points:
                # the nearest centre is that of the triangle around the point, unless
                # that one is missing: above the base and under both other sides
                dx, dy = (x[here, :2] - measured[near, :2]).T
                dy = dy * self.points.apex.to_numpy()[near]
                within = (dy >= -reach / 2) & (np.sqrt(3) * np.abs(dx) + dy <= reach)
            else:
                within = distance <= reach
            row[here[within]] = near[within]
        return row

    def _grains(self, material, matrices, found):
        """Number the grains from 0 in the order of their first point; -1 for none."""
        index = np.empty(material.dimensions, int)
        ids = material.fields[["x_id", "y_id", "z_id"]].to_numpy()
        index[tuple(ids.T)] = np.arange(len(found))
        first, second = [], []
        for axis in range(3):
            count = index.shape[axis]
            a = index.take(np.arange(count - 1), axis).ravel()
            b = index.take(np.arange(1, count), axis).ravel()
            both = found[a] & found[b]
            first.append(a[both])
            second.append(b[both])
        first, second = np.concatenate(first), np.concatenate(second)
        # two crystals are within the angle if, for one of the symmetries, the trace of
        # the rotation between them reaches 1 + 2 cos(angle)
        least = 1 + 2 * np.cos(np.radians(self.boundary_angle))
        same = np.zeros(len(first), bool)
        for start in range(0, len(first), _CHUNK):
            part = slice(start, start + _CHUNK)
            between = np.einsum(
                "pki,pkj->pij", matrices[first[part]], matrices[second[part]]
            )
            trace = np.einsum("pij,sij->ps", between, self.symmetry)
            same[part] = trace.max(axis=1) >= least
        graph = coo_matrix(
            (np.ones(same.sum(), bool), (first[same], second[same])),
            shape=(len(found), len(found)),
        )
        group = connected_components(graph, directed=False)[1]
        grain = np.full(len(found), -1)
        grain[found] = pd.factorize(group[found])[0]
        return grain

    @classmethod
    def from_midas(
        cls,
        path,
        z=None,
        unit_cell="cubic",
        min_completeness=0.0,
        boundary_angle=5.0,
        region_label="region",
    ):
        """The map of a near-field scan that MIDAS wrote, as a .mic file per layer.

        Parameters
        ----------
        path : str, path, or list of them
            The text .mic files, one per layer. MIDAS lengths are micrometres, so the
            Material's must be too.
        z : float or list, optional
            Where each layer lies along the rotation axis, from the centre of the
            Material, in micrometres. By default the GlobalPosition of each file, which
            MIDAS leaves the same for all layers unless it was set for each.
        unit_cell : str, default "cubic"
            "cubic" or "hexagonal"; the file does not say. MIDAS sets a* of a hexagonal
            crystal along X where materialite sets a, which is undone here.

        MIDAS's confidence becomes "completeness". Each row is a triangle of its
        hexagonal grid, and a triangle that MIDAS did not write stays empty. MIDAS also
        answers for points around the sample, with less confidence:
        ``min_completeness`` is what trims the map to the sample, and it empties poorly
        measured points inside it too. A scan of several phases gives a map for each;
        they are loaded one at a time.
        """
        paths = (
            [path] if isinstance(path, (str, bytes)) or not np.iterable(path) else path
        )
        layers = [_read_mic(p) for p in paths]
        if z is None:
            z = [position for _, position in layers]
        z = np.atleast_1d(np.asarray(z, float))
        if len(z) != len(layers):
            raise ValueError(f"z needs one value for each of the {len(layers)} files")
        if len(np.unique(z)) != len(z):
            raise ValueError(
                "every layer needs a z of its own: give z (maps of several phases at "
                "one z are not merged)"
            )
        table = pd.concat(
            [_triangles(t).assign(Z=position) for (t, _), position in zip(layers, z)],
            ignore_index=True,
        )
        orientation = Orientation.from_euler_angles(
            table[["Eul1", "Eul2", "Eul3"]].to_numpy(), dims="p"
        ).rotation_matrix.reshape(-1, 3, 3)
        if len(get_symmetry_operators(unit_cell)) == 12:
            # a is at -30 degrees from MIDAS's x
            turn = Orientation.from_rotation_vector(Vector([0, 0, -np.pi / 6]))
            orientation = orientation @ turn.rotation_matrix
        points = pd.DataFrame(
            {
                "position": Vector(table[["X", "Y", "Z"]].to_numpy(), "p"),
                "orientation": Orientation(orientation, "p"),
                "completeness": table.Confidence,
                "apex": table.apex,
            }
        )
        return cls(
            points,
            reach=table.reach.to_numpy(),
            min_completeness=min_completeness,
            boundary_angle=boundary_angle,
            unit_cell=unit_cell,
            region_label=region_label,
        )


def _read_mic(path):
    """The measured points of a .mic file, and its GlobalPosition."""
    with open(path) as file:
        lines = file.readlines()
    position, names = 0.0, None
    for number, line in enumerate(lines):
        if not line.startswith("%"):
            break
        words = line.lstrip("%").split()
        if words and words[0] == "GlobalPosition":
            position = float(words[1])
        if "Eul1" in words:
            names, body = words, lines[number + 1 :]
    if names is None or not "".join(body).strip():
        raise ValueError(
            f"{path} needs a line of column names with Eul1, and points below it"
        )
    values = np.loadtxt(body, ndmin=2)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} has values that are not numbers")
    return pd.DataFrame(values, columns=names), position


def _triangles(table):
    """The rows of one map with the circumradius and direction of their triangles."""
    xy = table[["X", "Y"]].to_numpy()
    # Neighbouring centres are edge / sqrt(3) apart. The grid's spacing is used, not
    # TriEdgeSize, which MIDAS lets be smaller than it (EdgeLength).
    reach = table.TriEdgeSize.iloc[0] / np.sqrt(3)
    if len(xy) > 1:
        reach = cKDTree(xy).query(xy, k=2)[0][:, 1].min()
    # Rows of the grid are whole triangle heights from y = 0, so a centre lies a third
    # or two thirds up its row. MIDAS's UpDown does not say which in every row.
    up = (table.Y.to_numpy() / (1.5 * reach)) % 1
    if np.abs(np.abs(up - 0.5) - 1 / 6).max() > 0.01:
        raise ValueError("the points are not the centres of a MIDAS triangle grid")
    return table.assign(reach=reach, apex=np.where(up < 0.5, 1, -1))
