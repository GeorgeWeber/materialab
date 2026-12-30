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

import logging
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from materialite.models import Model
from materialite.models.small_strain_fem.preconditioner import Preconditioner
from materialite.models.small_strain_fem.voxel_elements import (
    BASIS,
    VoxelElements,
    isotropic_moduli,
    plane_stress_moduli,
)
from materialite.tensor import (
    Order2SymmetricTensor,
    Order2Tensor,
    Order4SymmetricTensor,
    Scalar,
    Vector,
)


class SmallStrainFEM(Model):
    """
    Small strain mechanics on the Material's grid with finite elements.

    It takes the same load schedule, constitutive models and settings as
    ``SmallStrainFFT``, and gives the same fields, plus "displacement". The
    difference is the boundary: the Material is a specimen with free surfaces,
    not one cell of a periodic pattern. The strains of the LoadSchedule move the
    faces and its stresses pull on them, so uniaxial strain along z is a tensile
    test with free sides. See ``LoadSchedule.with_face``, ``with_grips`` and
    ``with_periodic`` for more.

    Each point of the Material is the center of one brick element, and the
    constitutive model is asked for one stress and tangent there, as by
    ``SmallStrainFFT``. The elements don't lock when the material flows without
    changing volume, and are exact in bending for one isotropic material.
    A phase with zero stiffness is a void.

    Examples
    --------
    A tensile test of a bar::

        load_schedule = LoadSchedule.from_constant_uniaxial_strain_rate(1.0, "z")
        model = SmallStrainFEM(
            load_schedule,
            end_time=0.01,
            initial_time_increment=0.001,
            constitutive_model=constitutive_model,
        )
        material = material.run(model)
    """

    def __init__(
        self,
        load_schedule,
        end_time=1,
        initial_time_increment=None,
        max_time_increment=None,
        min_time_increment=1.0e-9,
        start_time=0.0,
        constitutive_model=None,
        temperature_history=None,
    ):
        self.load_schedule = load_schedule
        self.end_time = end_time
        self.initial_time_increment = (
            self.end_time if initial_time_increment is None else initial_time_increment
        )
        self.max_time_increment = (
            self.initial_time_increment
            if max_time_increment is None
            else max_time_increment
        )
        self.min_time_increment = min_time_increment
        self.start_time = start_time
        self._constitutive_model = constitutive_model
        self.temperature_history = temperature_history
        self._logger = logging.getLogger("SmallStrainFEM")

    def run(
        self,
        material,
        orientation_label="orientation",
        output_variables=None,
        output_times=None,
        global_tolerance=1.0e-3,
        strain_correction_tolerance=1.0e-2,
        linear_solver_tolerance=1.0e-5,
        postprocessor=None,
    ):
        model = self._constitutive_model
        time = self.start_time
        time_tolerance = self.min_time_increment / 2.0
        time_increment = min(self.initial_time_increment, self.end_time - time)
        if output_times is not None:
            time_idx = 0
            output_times = np.append(output_times, np.inf)
            next_output_time = output_times[time_idx]
            time_increment = min(time_increment, next_output_time - time)
        else:
            next_output_time = np.inf
        new_state = defaultdict(list)

        orientations = material.extract(orientation_label)
        tangent = model.initialize(orientations)
        specimen = _Specimen(material, self.load_schedule, tangent)
        elements = specimen.elements
        num_points = material.num_points
        ref_stress = (
            tangent.mean("p") @ Order2SymmetricTensor([1.0e-10, 0, 0, 0, 0, 0])
        ).components[0]
        initial_shear = isotropic_moduli(tangent)[1]

        zero = Order2SymmetricTensor.zero().repeat(num_points)
        stress, strain, thermal_strain = zero.copy(), zero.copy(), zero.copy()
        old_stress, old_thermal_strain = zero.copy(), zero.copy()
        old_tangent = tangent
        motion = specimen.rest()
        hourglass = specimen.rest().nodes
        total_strain = Order2SymmetricTensor.zero()
        summed_von_mises_stress = 0.0
        time_step_id = 0

        while time < (self.end_time - time_tolerance):
            self._logger.info(f"New increment: time {time} + {time_increment}")
            strain_increment = self.load_schedule.strain_increment(time, time_increment)
            boundary = specimen.boundary(
                total_strain + strain_increment,
                self.load_schedule.stress(time, time_increment),
                time + time_increment,
            )
            if self.temperature_history is not None:
                delta_temperature = self.temperature_history.temperature_increment(
                    time, time_increment
                )
                thermal_strain = old_thermal_strain + model.calculate_thermal_strain(
                    delta_temperature
                )

            # The stiffness of the higher parts of the strain follows the tangent
            # of the last converged step, but keeps a little of the elastic one
            bulk, shear = isotropic_moduli(old_tangent)
            shear = Scalar(
                np.maximum(shear.components, 0.01 * initial_shear.components), "p"
            )
            young, lame = plane_stress_moduli(bulk, shear)
            moduli = [
                m.unstack("p", "xyz", elements.dimensions) for m in (young, shear, lame)
            ]
            mean_moduli = specimen.solid_mean(bulk), specimen.solid_mean(shear)

            def hourglass_forces(nodes):
                return elements.assemble(
                    elements.stabilization_forces(elements.parts(nodes), *moduli)
                )

            def normalize(stress):
                von_mises = specimen.solid_mean(stress.dev.norm) * np.sqrt(1.5)
                time_average = (summed_von_mises_stress + von_mises) / (
                    time_step_id + 1
                )
                return max(von_mises, 0.01 * time_average, ref_stress), von_mises

            def solve(tangent, residual, tolerance):
                return specimen.solve(
                    tangent,
                    hourglass_forces,
                    boundary,
                    mean_moduli,
                    -1.0 * residual,
                    tolerance,
                )

            # A linear step from the last converged state
            step = specimen.prescribed_step(motion, boundary)
            thermal_increment = thermal_strain - old_thermal_strain
            predicted = old_stress + old_tangent @ (
                specimen.strain(step) - thermal_increment
            )
            residual = specimen.residual(
                predicted, hourglass + hourglass_forces(step.nodes), boundary
            )
            equilibrium_error = specimen.error(residual, normalize(predicted)[0])
            correction = solve(
                old_tangent,
                residual,
                linear_solver_tolerance if time_step_id == 0 else 1.0e-4,
            )
            step = step + correction
            guess_stress = old_stress + old_tangent @ (
                specimen.strain(step) - thermal_increment
            )

            MAX_ITERATIONS = 50
            converged = False
            iteration = 0
            all_constit_iters = []
            while not converged:
                iteration += 1
                self._logger.debug(f"global iteration {iteration}")
                strain = specimen.strain(motion + step)
                stress, tangent, constit_iters = model.calculate_stress_and_tangent(
                    strain - thermal_strain, guess_stress, time_increment
                )
                if not constit_iters:
                    break
                all_constit_iters.append(constit_iters)
                new_hourglass = hourglass + hourglass_forces(step.nodes)
                residual = specimen.residual(stress, new_hourglass, boundary)

                old_equilibrium_error = max(equilibrium_error, global_tolerance)
                stress_normalizer, von_mises = normalize(stress)
                equilibrium_error = specimen.error(residual, stress_normalizer)
                # Strain correction (mapped to stress to filter out zero stiffness)
                max_stress_increment = max(
                    np.max((stress - old_stress).dev.norm.components) * np.sqrt(1.5),
                    ref_stress,
                )
                scaled_strain_error = (
                    np.max((tangent @ specimen.strain(correction)).norm.components)
                    / max_stress_increment
                )
                projected_scaled_strain_error = (
                    scaled_strain_error * equilibrium_error / old_equilibrium_error
                )
                self._logger.debug(f"equilibrium error: {equilibrium_error}")
                self._logger.debug(f"scaled strain error: {scaled_strain_error}")
                converged = equilibrium_error < global_tolerance and (
                    scaled_strain_error < strain_correction_tolerance
                    or projected_scaled_strain_error < strain_correction_tolerance
                    or time_step_id == 0
                    or equilibrium_error < 1e-8
                )
                if converged:
                    break
                if iteration == MAX_ITERATIONS or not np.isfinite(equilibrium_error):
                    self._logger.info("Too many iterations in macroloading loop")
                    break

                # Solve no tighter than what is left of the equilibrium error needs
                tolerance = np.clip(
                    0.1 * global_tolerance / max(equilibrium_error, global_tolerance),
                    linear_solver_tolerance,
                    max(linear_solver_tolerance, 1.0e-2),
                )
                correction = solve(tangent, residual, tolerance)
                if not np.max(np.abs(specimen.strain(correction).components)) < 1.0:
                    self._logger.info("Runaway correction in macroloading loop")
                    break
                step = step + correction
                guess_stress = stress + tangent @ specimen.strain(correction)

            if converged:
                model.update_state_variables()
                motion = motion + step
                hourglass = new_hourglass
                old_stress = stress.copy()
                old_tangent = tangent.copy()
                old_thermal_strain = thermal_strain.copy()
                total_strain = total_strain + strain_increment
                summed_von_mises_stress += von_mises
                time_step_id += 1
                time += time_increment
                if time >= (next_output_time - time_tolerance):
                    outputs = model.generate_outputs(output_variables)
                    outputs.update(specimen.fields(stress, strain, motion))
                    if self.temperature_history is not None:
                        outputs.update({"thermal_strain": thermal_strain})
                    if postprocessor is not None:
                        outputs = postprocessor(outputs)
                    for k, v in outputs.items():
                        new_state[k].append(v)
                    time_idx += 1
                    next_output_time = output_times[time_idx]
                eligible_increments = [
                    self.max_time_increment,
                    next_output_time - time,
                    self.end_time - time,
                ]
                slow = max(all_constit_iters) >= 11 or iteration >= 8
                eligible_increments.append(time_increment * (1.0 if slow else 2.0))
                time_increment = min(eligible_increments)
            else:
                time_increment = time_increment / 2.0
                if time_increment < self.min_time_increment:
                    raise ValueError(
                        "min time increment reached: no converged solution at time"
                        f" {time} even with the smallest step"
                    )

        outputs = model.postprocess(output_variables)
        outputs.update(specimen.fields(stress, strain, motion))
        if self.temperature_history is not None:
            outputs.update({"thermal_strain": thermal_strain})
        if output_times is None:
            new_material = material.create_fields(outputs)
        elif postprocessor is None:
            for k, v in new_state.items():
                tensor_type = type(v[0])
                new_state[k] = tensor_type.from_stack(
                    v, new_dim="t", axis=len(v[0].dims_str)
                )
            new_material = material.create_fields(new_state)
        else:
            new_material = material.create_fields(outputs)
            new_material.state.update(new_state)
        return new_material


class _Motion:
    """
    A displacement of the nodes and a mean strain of the periodic directions, or
    the forces that do work on them.
    """

    def __init__(self, nodes, mean):
        self.nodes = nodes
        self.mean = mean

    def __add__(self, other):
        return _Motion(self.nodes + other.nodes, self.mean + other.mean)

    def __sub__(self, other):
        return self + -1.0 * other

    def __rmul__(self, number):
        return _Motion(self.nodes * number, self.mean * number)

    def dot(self, other):
        nodes = (self.nodes * other.nodes).stack("xyz", "p").sum("p")
        return float(nodes.components + (self.mean * other.mean).components)

    @property
    def norm(self):
        return np.sqrt(self.dot(self))


@dataclass
class _Boundary:
    """What the load asks of the specimen at the end of one time step."""

    # Projectors on the held and free directions of each node
    held: Order2Tensor
    free: Order2Tensor
    # Displacement of the held directions and force on the free ones
    values: Vector
    force: Vector
    # Mean strain of the periodic directions that are strain-controlled, and the
    # mean stress of those that are stress-controlled
    mean_strain: Order2SymmetricTensor
    mean_stress: Order2SymmetricTensor
    rigid_motions: list
    # Whether each component is held on the whole low and high face of a direction
    held_faces: dict


class _Specimen:
    """The Material as elements and nodes, and what the load does to its faces."""

    def __init__(self, material, load_schedule, tangent):
        self.load_schedule = load_schedule
        periodic = load_schedule.periodic or ""
        for face, *_ in load_schedule.faces:
            if face[0] in periodic:
                raise ValueError(f"face {face!r} is in a periodic direction")
        elements = VoxelElements(material.dimensions, material.spacing, periodic)
        self.elements = elements
        dimensions = elements.dimensions
        spacing = elements.spacing

        solid = tangent.norm.apply(lambda norm: np.where(norm > 0, 1.0, 0.0))
        self.solid = solid.unstack("p", "xyz", dimensions)
        self.num_solid = max(solid.sum().components, 1.0)
        count = self.solid
        for d in "xyz":
            count = elements._transpose_split(count, d, 0)
        self.alive = count.apply(lambda c: np.where(c > 0, 1.0, 0.0))

        # Positions, measured from the low corner of the specimen
        self.low = Vector(
            material.origin - np.array([spacing[d] / 2.0 for d in "xyz"])
        )
        lines = [spacing[d] * np.arange(n) for d, n in zip("xyz", elements.nodes)]
        self.positions = Vector(
            np.stack(np.meshgrid(*lines, indexing="ij"), axis=-1), "xyz"
        )
        centers = [
            spacing[d] * (np.arange(n) + 0.5) for d, n in zip("xyz", dimensions)
        ]
        self.centers = Vector(
            np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1), "xyz"
        )

        # The mean strain has a part for each pair of periodic directions
        both = np.array(
            [[float(a in periodic and b in periodic) for b in "xyz"] for a in "xyz"]
        )
        controlled = Order2SymmetricTensor.from_stress_voigt(
            load_schedule.stress_mask
        ).cartesian
        self.controlled = controlled
        self.free_mean = _projector(both * controlled)
        self.held_mean = _projector(both * (1.0 - controlled))
        self.volume = elements.volume * float(np.prod(dimensions))
        self._preconditioners = dict()

    def rest(self):
        nodes = Vector(np.zeros((*self.elements.nodes, 3)), "xyz")
        return _Motion(nodes, Order2SymmetricTensor.zero())

    def solid_mean(self, field):
        solid = self.solid.stack("xyz", "p")
        return float((field * solid).sum("p").components / self.num_solid)

    def strain(self, motion):
        gradient = self.elements.gradient(self.elements.parts(motion.nodes))
        return (gradient.sym + motion.mean).stack("xyz", "p")

    def _face(self, face):
        index = [slice(None)] * 3
        axis = "xyz".index(face[0])
        index[axis] = slice(0, 1) if face[1] == "-" else slice(-1, None)
        return tuple(index)

    def _face_areas(self, face):
        """The area of the solid that each node of a face stands for."""
        areas = self.solid[self._face(face)]
        for d in "xyz".replace(face[0], ""):
            areas = self.elements._transpose_split(areas, d, 0)
            areas = areas * self.elements.spacing[d]
        return areas

    def boundary(self, mean_strain, mean_stress, time):
        elements = self.elements
        periodic = elements.periodic
        nodes = elements.nodes
        held = {c: Scalar(np.zeros(nodes), "xyz") for c in "xyz"}
        values = {c: Scalar(np.zeros(nodes), "xyz") for c in "xyz"}
        forces = {c: Scalar(np.zeros(nodes), "xyz") for c in "xyz"}

        # Strain-controlled components of the average load move the faces: they
        # displace the face positions as that strain would. A shear toward a
        # periodic direction can only be given by the other one
        factor = np.array(
            [
                [
                    0.0 if periodic[b] else (2.0 if periodic[a] and a != b else 1.0)
                    for b in "xyz"
                ]
                for a in "xyz"
            ]
        )
        gradient = Order2Tensor(
            mean_strain.cartesian * (1.0 - self.controlled) * factor
        )
        moved = gradient @ self.positions
        for d, direction in zip("xyz", range(3)):
            if periodic[d]:
                continue
            for side, sign in (("-", -1.0), ("+", 1.0)):
                face = self._face(d + side)
                areas = self._face_areas(d + side)
                traction = (mean_stress @ BASIS[d]) * sign
                for c, component in zip("xyz", range(3)):
                    if self.controlled[component, direction] == 0:
                        held[c][face] = 1.0
                        values[c][face] = (moved * BASIS[c])[face]
                    else:
                        forces[c][face] = forces[c][face] + areas * (
                            traction * BASIS[c]
                        )

        for name, displacement, traction, components in self.load_schedule.faces:
            face = self._face(name)
            points = (self.positions[face] + self.low).stack("xyz", "p")
            shape = self.positions[face].shape
            no_values = Vector(np.zeros(points.components.shape), "p")

            def on_face(condition):
                value = condition(points, time) if callable(condition) else condition
                return (no_values + value).unstack("p", "xyz", shape)

            if displacement is not None:
                value = on_face(displacement)
                for c in components:
                    held[c][face] = 1.0
                    values[c][face] = value * BASIS[c]
                    forces[c][face] = 0.0
            if traction is not None:
                value = on_face(traction)
                areas = self._face_areas(name)
                for c in "xyz":
                    if c not in components:
                        held[c][face] = 0.0
                        values[c][face] = 0.0
                        forces[c][face] = areas * (value * BASIS[c])

        # Nodes of no solid element have no motion
        for c in "xyz":
            held[c] = held[c] * self.alive
            forces[c] = forces[c] * self.alive
        held_projector = Order2Tensor.zero()
        for c in "xyz":
            held_projector = held_projector + held[c] * BASIS[c].outer(BASIS[c])
        free = self.alive * Order2Tensor.identity() - held_projector
        value = sum((values[c] * BASIS[c] for c in "xyz"), Vector.zero())
        force = sum((forces[c] * BASIS[c] for c in "xyz"), Vector.zero())
        rigid_motions = self._rigid_motions(free, held_projector)

        for motion in rigid_motions:
            push = (motion * force).stack("xyz", "p").sum("p").components
            size = np.sum(force.norm.components) * np.max(motion.norm.components)
            if abs(push) > 1.0e-8 * size:
                raise ValueError(
                    "the forces on the faces don't balance and nothing holds the "
                    "Material: hold a face"
                )

        # Faces that are held as a whole, which the preconditioner can use
        held_faces = {
            c: {
                d: tuple(
                    not periodic[d]
                    and bool(np.all(held[c][self._face(d + side)].components == 1.0))
                    for side in "-+"
                )
                for d in "xyz"
            }
            for c in "xyz"
        }
        return _Boundary(
            held_projector,
            free,
            value,
            force,
            mean_strain,
            mean_stress,
            rigid_motions,
            held_faces,
        )

    def _rigid_motions(self, free, held):
        """Orthonormal rigid motions that move no held node."""
        periodic = self.elements.periodic
        alive_nodes = self.alive.stack("xyz", "p")
        center = (self.positions.stack("xyz", "p") * alive_nodes).sum("p")
        center = center / float(alive_nodes.sum().components)
        offsets = self.positions - center
        candidates = [self.alive * BASIS[c] for c in "xyz"]
        for c in "xyz":
            if not any(periodic[d] for d in "xyz" if d != c):
                candidates.append(BASIS[c].cross(offsets) * self.alive)

        def dot(a, b):
            return float((a * b).stack("xyz", "p").sum("p").components)

        moved = [held @ candidate for candidate in candidates]
        gram = np.array([[dot(a, b) for b in moved] for a in moved])
        sizes, combinations = np.linalg.eigh(gram)
        combinations = combinations[:, sizes <= 1.0e-10 * max(sizes.max(), 1.0)]
        motions = []
        for weights in combinations.T:
            motion = sum(
                (m * float(w) for m, w in zip(candidates, weights)), Vector.zero()
            )
            motion = free @ motion
            for other in motions:
                motion = motion - other * dot(other, motion)
            size = np.sqrt(dot(motion, motion))
            if size > 1.0e-8:
                motions.append(motion / size)
        return motions

    def prescribed_step(self, motion, boundary):
        """The part of the next step that the load fixes."""
        nodes = boundary.held @ (boundary.values - motion.nodes)
        return _Motion(nodes, self.held_mean @ (boundary.mean_strain - motion.mean))

    def residual(self, stress, hourglass, boundary):
        elements = self.elements
        grid_stress = stress.unstack("p", "xyz", elements.dimensions)
        nodes = elements.assemble(elements.stress_forces(grid_stress))
        nodes = boundary.free @ (nodes + hourglass - boundary.force)
        mean = stress.sum("p") * elements.volume - boundary.mean_stress * self.volume
        return _Motion(nodes, self.free_mean @ mean)

    def error(self, residual, stress_scale):
        """Out of balance forces, as a fraction of the stress on one element face."""
        area = self.elements.volume / max(self.elements.spacing.values())
        nodes = np.max(residual.nodes.norm.components) / area
        mean = residual.mean.norm.components / self.volume
        return max(nodes, mean) / stress_scale

    def fields(self, stress, strain, motion):
        center = self.elements.parts(motion.nodes)[""]
        displacement = center + motion.mean @ self.centers
        return {
            "stress": stress,
            "strain": strain,
            "displacement": displacement.stack("xyz", "p"),
        }

    def solve(
        self, tangent, hourglass_forces, boundary, mean_moduli, rhs, tolerance
    ):
        """Conjugate gradients on the linearized equilibrium."""
        elements = self.elements
        free, free_mean = boundary.free, self.free_mean

        def apply(motion):
            stress = tangent @ self.strain(motion)
            grid_stress = stress.unstack("p", "xyz", elements.dimensions)
            nodes = elements.assemble(elements.stress_forces(grid_stress))
            nodes = free @ (nodes + hourglass_forces(motion.nodes))
            mean = stress.sum("p") * elements.volume
            return _Motion(nodes, free_mean @ mean)

        mean_stiffness = tangent.sum("p") * elements.volume
        identity = Order4SymmetricTensor.identity()
        mean_inverse = (
            free_mean @ mean_stiffness @ free_mean + (identity - free_mean)
        ).inv

        key = str(boundary.held_faces)
        if key not in self._preconditioners:
            self._preconditioners[key] = Preconditioner(elements, boundary.held_faces)
        preconditioner = self._preconditioners[key]

        def remove_rigid_motions(motion):
            nodes = motion.nodes
            for rigid in boundary.rigid_motions:
                along = (rigid * nodes).stack("xyz", "p").sum("p").components
                nodes = nodes - rigid * float(along)
            return _Motion(nodes, motion.mean)

        def precondition(residual):
            nodes = preconditioner(free @ residual.nodes, *mean_moduli)
            mean = free_mean @ (mean_inverse @ residual.mean)
            return remove_rigid_motions(_Motion(free @ nodes, mean))

        solution = self.rest()
        residual = remove_rigid_motions(rhs)
        target = tolerance * residual.norm
        if residual.norm == 0.0:
            return solution
        search = precondition(residual)
        product = residual.dot(search)
        for iteration in range(1, 1001):
            applied = remove_rigid_motions(apply(search))
            curvature = search.dot(applied)
            if not curvature > 0.0:
                logging.getLogger("SmallStrainFEM").debug(
                    "tangent is not positive definite"
                )
                break
            length = product / curvature
            solution = solution + length * search
            residual = residual - length * applied
            if residual.norm <= target:
                break
            preconditioned = precondition(residual)
            product, previous = residual.dot(preconditioned), product
            search = preconditioned + (product / previous) * search
        logging.getLogger("SmallStrainFEM").debug(
            f"linear solver iterations: {iteration}"
        )
        return solution


def _projector(mask):
    """Keep the components of a symmetric tensor where mask (3 x 3) is one."""
    projector = Order4SymmetricTensor.zero()
    # The components in Voigt order, which is the order of the Mandel basis
    for component, one in zip(np.eye(6), mask[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]):
        if one:
            basis = Order2SymmetricTensor(component)
            projector = projector + basis.outer(basis)
    return projector
