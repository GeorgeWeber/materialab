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
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    center_of_mass,
    distance_transform_edt,
    gaussian_filter,
    label,
    map_coordinates,
)

from materialite.models.model import Model
from materialite.tensor import Order2SymmetricTensor

from .terms import active_axes, point_positions, rescaled, sample


class SolidStrain(Model):
    """The strain of the solid itself, without the stretch of its pores.

    Registration measures how the material deformed as a whole. Pores stretch several times
    more than the solid around them, so where there are pores that is not the strain of the
    solid. Here one rule is fitted to all pores at once: a pore changes volume ``alpha``
    times, and shape ``beta`` times, as much as the material around it. The two numbers are
    read from the pixels around every pore in the two scans, and the local porosity then
    takes the pores' share out of the strain.

    Parameters
    ----------
    deformed_material : Material
        The later scan.
    field : str, default "gray"
        CT gray values or a pore segmentation, in both Materials. The smaller of the two
        phases is taken to be the pores.
    porosity_length : float, default 8
        Width in points over which the local porosity is averaged. A hole with more area (or
        volume) than a circle (or ball) of this radius is part of the specimen's shape, not
        porosity, and is left out.

    Notes
    -----
    Run after Registration, on its result. Adds a solid strain field and writes
    ``state["pore_stretch"] = (alpha, beta)`` and their standard errors,
    ``state["pore_stretch_error"]``. This is mean-field homogenization with the pores'
    strain concentration measured instead of assumed. It is meant for porosity up to a few
    tens of percent.

    The two numbers are ratios to the strain around the pores, so they cannot be read where
    that strain is too small to change the shape of a pore. A number is set to 1, which
    leaves that part of the strain as it is, and a warning says so, when it is negative or
    its standard error is more than a fifth of it (but never less than 0.35 nor more than
    1 is asked). On 192 x 192 test scans with 2% gray noise the numbers could be read down
    to about 0.5% strain, and with 10% noise down to about 2%.

    Examples
    --------
    >>> material = reference_material.run(Registration(deformed_material, "gray"))
    >>> material = material.run(SolidStrain(deformed_material, "gray"))
    """

    def __init__(self, deformed_material, field="gray", porosity_length=8.0):
        self.deformed_material = deformed_material
        self.field = field
        self.porosity_length = porosity_length

    def run(
        self,
        material,
        displacement_label="displacement",
        strain_label="strain",
        solid_strain_label="solid_strain",
    ):
        material = self.verify_material(
            material, [self.field, displacement_label, strain_label]
        )
        self.verify_material(self.deformed_material, [self.field])
        axes = active_axes(material)
        shape = tuple(material.dimensions[a] for a in axes)
        d = len(shape)
        first = rescaled(material, self.field)
        second = rescaled(self.deformed_material, self.field)

        offset = (self.deformed_material.origin - material.origin)[axes]
        displacement = material.extract(displacement_label).components[:, axes]
        mapped = (
            point_positions(shape) + (displacement - offset) / material.spacing[axes[0]]
        )

        largest = np.pi * self.porosity_length**d * (4 / 3 if d == 3 else 1)
        pores, centers, share = _pores(first, largest)
        stretch, error = _pore_stretch(
            first, second, mapped.reshape(shape + (d,)), pores, centers
        )
        allowed = np.clip(0.2 * stretch, 0.35, 1.0)
        unsure = ~((error <= allowed) & (stretch >= 0))
        if unsure.any():
            part = " and ".join(np.array(["volume", "shape"])[unsure])
            warnings.warn(
                f"The pore stretch in {part} could not be measured, so that part of the "
                "strain still includes the pores."
            )
        alpha, beta = (float(v) for v in np.where(unsure, 1.0, stretch))

        porosity = np.clip(gaussian_filter(share, self.porosity_length), 0.0, 0.5)
        porosity = porosity.ravel()[:, None, None]
        block = np.ix_(range(material.num_points), axes, axes)
        strain = material.extract(strain_label).cartesian[block]
        volume = np.trace(strain, axis1=1, axis2=2)[:, None, None] / d * np.eye(d)
        # strain = (1 - porosity) solid strain + porosity pore strain, where the pore
        # strain is alpha, or beta, times the strain around the pore
        solid = volume * np.maximum(1 - porosity * alpha, 0.1)
        solid += (strain - volume) * np.maximum(1 - porosity * beta, 0.1)
        solid /= 1 - porosity

        result = np.zeros((material.num_points, 3, 3))
        result[block] = solid
        material = material.create_fields(
            {solid_strain_label: Order2SymmetricTensor.from_cartesian(result)}
        )
        material.state["pore_stretch"] = (alpha, beta)
        material.state["pore_stretch_error"] = tuple(float(v) for v in error)
        return material


def _pores(image, largest):
    """The pores, numbered from 1, their centers, and the share of pore at every point.

    Holes of more than ``largest`` points are left out of both.
    """
    bright = gaussian_filter(image, 1.0) > 0.5
    mask = bright if bright.mean() <= 0.5 else ~bright
    labels = label(mask)[0]
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    wide = sizes > largest
    kept = (sizes >= 5) & ~wide
    if not kept.any():
        raise ValueError("No pores were found.")
    pores = label(kept[labels])[0]
    centers = center_of_mass(mask, pores, np.arange(1, pores.max() + 1))
    # partly filled points count in part, from the gray levels of the two phases
    core = binary_erosion(mask)
    low = image[~binary_dilation(mask, iterations=3)].mean()
    high = image[core if core.any() else mask].mean()
    share = (image - low) / (high - low)
    if wide.any():
        share[binary_dilation(wide[labels], iterations=2)] = 0.0
    return pores, np.array(centers) + 0.5, share


def _pore_stretch(first, second, mapped, pores, centers, margin=2.5):
    """Fit how much more pores stretch than their surroundings, in volume and in shape.

    Around each pore the scans are compared under the local motion of the smooth fit, with
    its stretch E scaled by alpha in volume and beta in shape. Each pore may also shift.
    Returns (alpha, beta) and their standard errors, which come from how much the pores
    disagree with one another (infinite where nothing can be read).
    """
    shape, d = first.shape, first.ndim
    reference = first.ravel()
    slopes = np.gradient(gaussian_filter(second, 0.7))  # smooth, to keep noise out
    outlines = gaussian_filter(second, 1.0)
    bright = first[pores > 0].mean() > 0.5

    # the points of each pore and of its rim, whatever its shape
    distance, nearest = distance_transform_edt(pores == 0, return_indices=True)
    near = distance.ravel() <= margin
    pore = pores[tuple(nearest)].ravel()[near] - 1
    points, reference = point_positions(shape)[near], reference[near]
    inside = pores.ravel()[near] > 0
    areas = np.bincount(pore, inside, len(centers))
    count = len(centers)

    components = np.moveaxis(mapped, -1, 0)
    centers_mapped = np.stack([sample(c, centers) for c in components], 1)
    gradient = np.stack(
        [np.stack([sample(g, centers) for g in np.gradient(c)], 1) for c in components],
        1,
    )
    u, stretches, vt = np.linalg.svd(gradient)
    rotation = u @ vt
    strain = np.swapaxes(vt, 1, 2) @ (stretches[..., None] * vt) - np.eye(d)
    volume = np.trace(strain, axis1=1, axis2=2)[:, None, None] / d * np.eye(d)
    arm = points - centers[pore]
    move = lambda matrix: np.einsum("nij,nj->ni", (rotation @ matrix)[pore], arm)
    basis = np.stack([move(volume), move(strain - volume)], -1)
    start = centers_mapped[pore] + move(np.eye(d) + strain)

    shift = np.zeros((count, d))
    extra = np.zeros(2)  # (alpha - 1, beta - 1)
    used = np.ones(count, dtype=bool)

    def total(values):
        return np.bincount(pore, values, count)

    for iteration in range(5):
        positions = start + shift[pore] + basis @ extra
        # cubic sampling and no blur: either would bias the change of so small a shape
        residual = map_coordinates(second, (positions - 0.5).T, order=3, mode="nearest")
        residual -= reference
        jacobian = np.stack([sample(s, positions) for s in slopes], 1)
        jacobian_extra = np.einsum("ni,nik->nk", jacobian, basis)
        if iteration >= 2:  # drop pores that closed, merged or gained a neighbor
            misfit = np.sqrt(total(residual**2) / np.maximum(np.bincount(pore), 1))
            differs = ((sample(outlines, positions) > 0.5) == bright) != inside
            used = (misfit < 2.0 * np.median(misfit)) & (total(differs) < 0.3 * areas)
        weight = used[pore].astype(float)

        # each pore's shift is eliminated, leaving two equations for all pores
        products = [
            [total(weight * jacobian[:, i] * jacobian[:, j]) for j in range(d)]
            for i in range(d)
        ]
        own = np.moveaxis(np.array(products), -1, 0) + 1e-3 * np.eye(d)
        mixed = np.array(
            [
                [total(weight * jacobian[:, i] * jacobian_extra[:, k]) for k in (0, 1)]
                for i in range(d)
            ]
        )
        mixed = np.moveaxis(mixed, -1, 0)
        force = np.stack(
            [total(weight * jacobian[:, i] * residual) for i in range(d)], 1
        )
        inverse = np.linalg.inv(own)
        # what each pore says about the two numbers
        outer = lambda values: np.stack([total(v) for v in values], 1)
        matrices = outer(
            weight * jacobian_extra[:, k] * jacobian_extra[:, m]
            for k in (0, 1)
            for m in (0, 1)
        ).reshape(count, 2, 2)
        matrices -= np.einsum("pik,pij,pjl->pkl", mixed, inverse, mixed)
        vectors = outer(weight * jacobian_extra[:, k] * residual for k in (0, 1))
        vectors -= np.einsum("pik,pij,pj->pk", mixed, inverse, force)
        matrix = matrices.sum(0)
        # a number that changes nothing cannot be fitted; pinv leaves it where it is
        solve = np.linalg.pinv(matrix, rcond=1e-10)
        step = -solve @ vectors.sum(0)
        move_pores = -np.einsum("pij,pj->pi", inverse, force + mixed @ step)
        shift += np.clip(move_pores, -0.5, 0.5)
        extra += step

    left = vectors + matrices @ step
    pores_used = used.sum()
    error = np.full(2, np.inf)
    if pores_used > 2 and np.linalg.matrix_rank(matrix, rtol=1e-10) == 2:
        covariance = solve @ (left.T @ left) @ solve * pores_used / (pores_used - 2)
        error = np.sqrt(np.diag(covariance))
    return 1 + extra, error
