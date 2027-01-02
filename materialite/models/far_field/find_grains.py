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
from materialite.tensor import (
    Order2SymmetricTensor,
    Order2Tensor,
    Orientation,
    Scalar,
    Vector,
)

from .diffraction import about_z, periodic_tree, spot_coordinates, spot_tree


class FindGrains(Model):
    """Which grains made these spots? Their positions, orientations and elastic strains.

    Run on a Material that has the shape of the sample, in the frame of the instrument (its
    centre on the rotation axis): a box, or a scan with a "solid" field.

    Parameters
    ----------
    spots : DataFrame
        With columns omega (degrees), y, z and intensity.
    instrument : FarFieldDiffraction
        The one that recorded them.
    min_completeness : float, default 0.6
        The smallest share of a grain's expected spots that must be present.

    Notes
    -----
    ``run`` returns the Material with a region per grain (each point goes to the grain whose
    centre is nearest, larger grains reaching farther) and, per region, orientation,
    elastic_strain, centroid, volume, completeness (the share of expected spots found) and
    misfit (the typical distance in pixels between the spots and where the grain puts them).
    An orientation is given as whichever of its symmetric equivalents the search met.
    ``state["unexplained_spots"]`` is the share of spots no grain accounts for. Grain shapes
    are not measured by far-field diffraction: the regions are a stand-in drawn from centres
    and volumes, and points outside a "solid" field get one too.

    Warnings are raised for many unexplained spots, grains too small for the grid, a
    hydrostatic strain shared by all grains (usually a calibration error) and widely smeared
    spots (orientation that varies inside grains by more than about a degree, as after large
    plastic strain, costs strain accuracy). No warning can catch every calibration error.

    One spot fixes an orientation up to a turn about one direction, which is searched; the 12
    numbers of each grain (orientation, position, strain) are then fitted to its spots by
    least squares, with numerical derivatives of ``instrument.spot_positions``.
    """

    # the orientation search: how close a spot's direction of g (radians) and omega
    # (degrees) must be to count, each scaled so that the window is 1.5
    search_window = (0.008, 8.0)
    # the windows (pixels, degrees of omega) in which a grain's spots are looked for again
    # as its fit improves
    match_windows = ((8, 4.0), (5, 2.0), (3, 1.0))
    # a spot's g must have the length of a family of planes to this relative error
    length_tolerance = 0.02
    # warnings: the share of spots left over, the mean hydrostatic strain that suggests a
    # calibration error, and the width of spots (degrees) at which strains degrade
    largest_unexplained = 0.2
    largest_mean_strain = 1e-3
    largest_spread = 1.0

    def __init__(self, spots, instrument, min_completeness=0.6):
        missing = {"omega", "y", "z", "intensity"} - set(spots.columns)
        if missing:
            raise ValueError(f"spots lacks the columns {sorted(missing)}")
        if len(spots) == 0 or not np.isfinite(
            spots[["omega", "y", "z", "intensity"]]
        ).all(axis=None):
            raise ValueError("spots must have rows, and no missing or infinite values")
        self.spots = spots.reset_index(drop=True)
        self.instrument = instrument
        self.min_completeness = min_completeness

    def run(self, material):
        grains = self._find(self._places(material.sizes))
        return self._fill(material, grains)

    def _places(self, sizes):
        """Where to suppose a grain sits while searching: the axis, then, for a sample too
        wide for that, the centres of the cells that divide it."""
        instrument = self.instrument
        # a grain this far from the supposed place is still found
        reach = (
            0.012
            * instrument.wavelength
            * instrument.reflections.families[0]
            * instrument.distance
        )
        cells = np.maximum(np.ceil(sizes / (2 * reach)), 1).astype(int)
        places = (np.indices(cells).reshape(3, -1).T + 0.5) / cells * sizes - sizes / 2
        return np.unique(np.concatenate([[[0, 0, 0]], places]), axis=0).tolist()

    def _observe(self, place):
        """For every spot, if its grain sat at ``place``: the family of its reciprocal
        vector, the direction of that vector, and whether the length fits the family."""
        instrument, spots = self.instrument, self.spots
        omega = Scalar(np.radians(spots.omega.to_numpy()), "s")
        detector = np.stack(
            [np.full(len(spots), instrument.distance), spots.y, spots.z], axis=1
        )
        ray = Vector(detector, "s") - Vector(place).rotate(about_z(omega))
        turned_g = (ray.unit - Vector.X) / instrument.wavelength
        g = turned_g.rotate(about_z(-1 * omega))
        families = instrument.reflections.families
        off = np.abs(g.norm.components[:, None] / families - 1)
        family = off.argmin(axis=1)
        return (
            family,
            g.components / families[family, None],
            off.min(axis=1) < self.length_tolerance,
        )

    def _find(self, places):
        """The grains, each a dict of orientation, position (from the rotation axis),
        strain, spots and completeness."""
        reflections = self.instrument.reflections
        # one reflection of each family that no symmetry turns into another
        h = reflections.vectors.components
        tree = cKDTree(h)
        turns = reflections.symmetries().rotation_matrix
        representatives, covered = [], np.zeros(len(h), bool)
        for k in range(len(h)):
            if not covered[k]:
                representatives.append(k)
                covered[tree.query(turns @ h[k])[1]] = True
        # search from the two families with the fewest planes among the first three
        seed_families = np.argsort(np.bincount(reflections.family)[:3], kind="stable")
        seed_families = seed_families[:2]
        seeds_of = {
            family: [k for k in representatives if reflections.family[k] == family]
            for family in seed_families
        }

        # a spot may belong to two grains (twins share planes), so claimed spots stay
        # searchable; they only stop being places to start from
        claimed = np.zeros(len(self.spots), bool)
        strongest = np.argsort(-self.spots.intensity.to_numpy())
        grains = []
        for place in places:
            family, direction, fits = self._observe(place)
            search = self._search_tree(direction, fits)
            for seed in strongest[(fits & np.isin(family, seed_families))[strongest]]:
                if claimed[seed]:
                    continue
                grain = self._grain_from(
                    Vector(direction[seed]).unit,
                    seeds_of[family[seed]],
                    search,
                    place,
                )
                # a grain already found would bring nearly no spots of its own
                if grain is not None and np.mean(~claimed[grain["spots"]]) >= 0.5:
                    grains.append(grain)
                    claimed[grain["spots"]] = True
        if not grains:
            raise ValueError(
                "No grain explains enough spots. Check the wavelength, distance, lattice, "
                "detector centre and omega_range, or lower min_completeness."
            )
        return self._fit_unshared(grains)

    def _fit_unshared(self, grains):
        """Fit every grain again on the spots that no other grain claims. A shared spot, as
        between twins, is a blend that belongs to neither."""
        claims = np.bincount(
            np.concatenate([grain["spots"] for grain in grains]),
            minlength=len(self.spots),
        )
        for grain in grains:
            own = claims[grain["spots"]] == 1
            if own.sum() >= 12 and not own.all():
                grain.update(
                    self._fit(
                        grain,
                        grain["spots"][own],
                        grain["reflections"][own],
                        grain["branches"][own],
                    )
                )
                grain["misfit"] = self._misfit(grain, own)
        return grains

    def _misfit(self, grain, own=slice(None)):
        """The median distance, in pixels, between a grain's spots and where it puts them."""
        spot = grain["spots"][own]
        predicted, _ = self._predict(
            grain["orientation"][None],
            grain["position"][None],
            grain["strain"][None],
            grain["reflections"][own],
            grain["branches"][own],
        )
        distance = predicted[0, :, :2] - self.spots[["y", "z"]].to_numpy()[spot]
        return np.median(np.linalg.norm(distance, axis=1)) / self.instrument.pixel_size

    def _search_tree(self, direction, usable):
        """Observed spots as (direction of g, omega), in units of the search window."""
        index = np.nonzero(usable)[0]
        omega = self.spots.omega.to_numpy()[index] % 360
        angle, degrees = self.search_window
        where = np.column_stack([direction[index] / angle, omega / degrees])
        return periodic_tree(where, 360 / degrees), index

    def _grain_from(self, g, reflections_like_g, search, place):
        """The best grain that has a plane along ``g``, or None."""
        instrument = self.instrument
        h = instrument.reflections.vectors
        tree, index = search
        angles = np.radians(np.arange(360))
        about_g = Orientation.from_rotation_vector(
            Vector(angles[:, None] * g.components, "c")
        )
        candidates = []
        for k in reflections_like_g:
            start = h[k].unit
            cosine = max((start * g).components, -0.999999)
            # the rotation that takes one unit vector to the other
            wedge = start.outer(g) - g.outer(start)
            align = (
                Order2Tensor.identity() - wedge + (wedge @ wedge) * (1 / (1 + cosine))
            )
            candidates.append(
                (about_g @ Orientation(align.components, "")).rotation_matrix
            )
        orientation = Orientation(np.concatenate(candidates), "c")

        predicted = h.rotate(orientation).reorder("ch")
        omega, _, _, recorded = instrument.spot_positions(
            predicted, Vector(place), Scalar([1.0, -1.0], "b")
        )
        seen = recorded.reorder("cbh").components
        c, b, k = np.nonzero(seen)
        omega = np.degrees(omega.reorder("cbh").components[seen]) % 360
        angle, degrees = self.search_window
        where = np.column_stack(
            [predicted.unit.components[c, k] / angle, omega / degrees]
        )
        distance, neighbor = tree.query(where, distance_upper_bound=1.5)
        matched = np.isfinite(distance)
        found = np.bincount(c[matched], minlength=len(seen))
        completeness = found / np.maximum(seen.sum(axis=(1, 2)), 1)
        best = np.argmax(found * completeness)
        if completeness[best] < 0.8 * self.min_completeness:
            return None

        mine = matched & (c == best)
        spot = index[neighbor[mine] % len(index)]
        reflection, branch = k[mine], 1.0 - 2.0 * b[mine]
        grain = {
            "orientation": orientation.rotation_matrix[best],
            "position": np.array(place, float),
            "strain": np.zeros(6),
        }
        # fit, then look again for its spots with a narrowing window
        for pixels, degrees in self.match_windows:
            grain = self._fit(grain, spot, reflection, branch)
            spot, reflection, branch, expected = self._match(grain, pixels, degrees)
            if len(spot) < max(12, 0.8 * self.min_completeness * expected):
                return None
        grain = self._fit(grain, spot, reflection, branch)
        grain["spots"], grain["reflections"], grain["branches"] = (
            spot,
            reflection,
            branch,
        )
        grain["completeness"] = len(spot) / expected
        grain["misfit"] = self._misfit(grain)
        return grain if grain["completeness"] >= self.min_completeness else None

    def _predict(self, orientation, position, strain, reflection, branch):
        """(y, z, omega) of the given reflections, for several trial sets of the numbers
        of a grain."""
        h = self.instrument.reflections.vectors[reflection]
        h = Vector(h.components, "s")
        g = (Order2SymmetricTensor.identity() + Order2SymmetricTensor(strain, "a")).inv
        g = g @ h.rotate(Orientation(orientation, "a")).reorder("as")
        omega, y, z, recorded = self.instrument.spot_positions(
            g, Vector(position, "a"), Scalar(branch, "s")
        )
        prediction = np.stack(
            [
                y.reorder("as").components,
                z.reorder("as").components,
                np.degrees(omega.reorder("as").components),
            ],
            axis=-1,
        )
        return prediction, recorded.reorder("as").components

    def _fit(self, grain, spot, reflection, branch, iterations=3):
        """Least squares for the 12 numbers of one grain, outliers dropped."""
        observed = self.spots[["y", "z", "omega"]].to_numpy()[spot]
        # one pixel of y or z counts as much as a quarter of a degree of omega
        scale = np.array([self.instrument.pixel_size] * 2 + [0.25])
        steps = np.array(
            [1e-6] * 3 + [1e-2 * self.instrument.pixel_size] * 3 + [1e-6] * 6
        )
        keep = np.ones(len(spot), bool)
        for _ in range(iterations):
            trial = np.zeros((13, 12))
            trial[1:] = np.diag(steps)
            orientation = (
                Orientation.from_rotation_vector(Vector(trial[:, :3], "a"))
                @ Orientation(grain["orientation"], "")
            ).rotation_matrix
            predicted, _ = self._predict(
                orientation,
                grain["position"] + trial[:, 3:6],
                grain["strain"] + trial[:, 6:],
                reflection,
                branch,
            )
            residual = predicted - observed
            residual[..., 2] = (residual[..., 2] + 180) % 360 - 180
            residual /= scale
            jacobian = (residual[1:] - residual[0]) / steps[:, None, None]
            size = np.linalg.norm(residual[0], axis=-1)
            keep = size <= 4 * np.median(size) + 0.5
            columns = jacobian[:, keep].reshape(12, -1).T
            norms = np.linalg.norm(columns, axis=0) + 1e-12
            change = (
                -np.linalg.lstsq(
                    columns / norms, residual[0][keep].ravel(), rcond=1e-8
                )[0]
                / norms
            )
            grain = {
                "orientation": (
                    Orientation.from_rotation_vector(Vector(change[:3]))
                    @ Orientation(grain["orientation"], "")
                ).rotation_matrix,
                "position": grain["position"] + change[3:6],
                "strain": grain["strain"] + change[6:],
            }
        return grain

    def _match(self, grain, pixels, degrees):
        """The spots within a window of those the grain should make, with their
        reflections and branches, and how many it should make."""
        num = len(self.instrument.reflections)
        reflection = np.tile(np.arange(num), 2)
        branch = np.repeat([1.0, -1.0], num)
        predicted, recorded = self._predict(
            grain["orientation"][None],
            grain["position"][None],
            grain["strain"][None],
            reflection,
            branch,
        )
        predicted, seen = predicted[0][recorded[0]], recorded[0]
        predicted = pd.DataFrame(predicted, columns=["y", "z", "omega"])
        length = pixels * self.instrument.pixel_size
        tree = spot_tree(self.spots, length, degrees)
        distance, neighbor = tree.query(
            spot_coordinates(predicted, length, degrees), distance_upper_bound=1.0
        )
        matched = np.isfinite(distance)
        return (
            neighbor[matched] % len(self.spots),
            reflection[seen][matched],
            branch[seen][matched],
            seen.sum(),
        )

    def _fill(self, material, grains):
        """Write the grains into the Material."""
        label = self.instrument.region_label
        for name in [label, "orientation", "elastic_strain"]:
            if name in material.fields:
                material = material.remove_field(name)
        points = material.fields[["x", "y", "z"]].to_numpy()
        solid = (
            material.fields["solid"].to_numpy(bool)
            if "solid" in material.fields
            else np.ones(len(points), bool)
        )
        position = np.array([grain["position"] for grain in grains]) + material.center
        # a spot's intensity is proportional to the volume of its grain
        size = np.array(
            [
                np.median(self.spots.intensity.to_numpy()[grain["spots"]])
                for grain in grains
            ]
        )
        cell = np.prod(material.spacing)
        volume = size / size.sum() * solid.sum() * cell
        # nearest centre, measured as |x - centre|^2 - radius^2, by lifting to 4D
        radius = (3 * volume / (4 * np.pi)) ** (1 / 3)
        lift = np.sqrt(radius.max() ** 2 - radius**2)
        _, region = cKDTree(np.column_stack([position, lift])).query(
            np.column_stack([points, np.zeros(len(points))])
        )
        material = material.create_fields({label: region})
        material = material.create_regional_fields(
            label,
            pd.DataFrame(
                {
                    label: np.arange(len(grains)),
                    "orientation": Orientation(
                        np.array([grain["orientation"] for grain in grains]), "p"
                    ),
                    "elastic_strain": Order2SymmetricTensor(
                        np.array([grain["strain"] for grain in grains]), "p"
                    ),
                    "centroid": Vector(position, "p"),
                    "volume": volume,
                    "completeness": [grain["completeness"] for grain in grains],
                    "misfit": [grain["misfit"] for grain in grains],
                }
            ),
        )
        explained = np.unique(np.concatenate([grain["spots"] for grain in grains]))
        unexplained = 1 - len(explained) / len(self.spots)
        material.state["unexplained_spots"] = unexplained
        self._warn(grains, unexplained, len(grains) - len(np.unique(region)))
        return material

    def _warn(self, grains, unexplained, without_points):
        """Say what can be seen to be wrong."""
        if unexplained > self.largest_unexplained:
            warnings.warn(
                f"{unexplained:.0%} of the spots are not explained by any grain."
            )
        if without_points:
            warnings.warn(
                f"{without_points} grains got no point of the Material; they are only in "
                "its regional fields. Use a finer grid."
            )
        mean_strain = np.mean([grain["strain"][:3].mean() for grain in grains])
        if abs(mean_strain) > self.largest_mean_strain:
            warnings.warn(
                f"The grains share a hydrostatic strain of {mean_strain:.1e}. Unless the "
                "sample is under pressure, check the lattice parameter, wavelength and "
                "distance."
            )
        widths = [c for c in ["omega_width", "azimuth_width"] if c in self.spots]
        if widths and self.spots[widths].median().max() > self.largest_spread:
            warnings.warn(
                "The spots are widely smeared, so the orientation varies inside grains: "
                "strains are less accurate."
            )
