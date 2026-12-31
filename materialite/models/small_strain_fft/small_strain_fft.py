# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
#
# This model is based on the following references:
# [1]: T.W.J. de Geus, J. Vondrejc, J. Zeman, R.H.J. Peerlings, M.G.D. Geers. Finite strain FFT-based non-linear solvers made simple. Computer Methods in Applied Mechanics and Engineering, 2017, 318:412–430. doi: 10.1016/j.cma.2016.12.032, arXiv: 1603.08893
# [2]: J. Zeman, T.W.J. de Geus, J. Vondrejc, R.H.J. Peerlings, M.G.D. Geers. A finite element perspective on nonlinear FFT-based micromechanical simulations. International Journal for Numerical Methods in Engineering, 2017, 111(10):903–926. doi: 10.1002/nme.5481, arXiv: 1601.05970
# [3]: T.W.J. de Geus, J. Vondrejc. FFT-based non-linear solvers made simple (v0.1.0). Zenodo, 2019. doi:10.5281/zenodo.3550748. url:https://github.com/tdegeus/GooseFFT

import logging
from collections import defaultdict

import numpy as np

from scipy.sparse.linalg import LinearOperator
from materialite.models import Model
from materialite.models.memory import read_memory, write_memory
from materialite.models.small_strain_fft.minres import minres
from materialite.models.small_strain_fft.step_control import StepErrorControl
from materialite.tensor import Order2SymmetricTensor, Order4SymmetricTensor, Scalar
from scipy.fft import fftfreq, rfftfreq, rfftn, irfftn


class SmallStrainFFT(Model):
    """Small strain solver on the voxel grid of a Material.

    G_type, given to run, sets how derivatives are taken on the grid. "staggered",
    the default, is often closer on the mean stress, most of all in shear. "rotated"
    gives the stress and strain point by point more accurately, at about the same cost.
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
        self._logger = logging.getLogger("SmallStrainFFT")

        self._sizes = None
        self._dimensions = None
        self._spacing = None
        self._num_points = None
        self._projection = None
        self._G_type = None
        self._solid = None
        self._empty = None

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
        G_type="staggered",
        remember=False,
        stress_error_tolerance=None,
    ):
        """
        Run the simulation.

        Parameters
        ----------
        remember : bool, default False
            If True, the Material remembers how it was deformed: later simulations start where
            this one ended, so that two runs equal one run, if they take the same time steps.
            They remember too. The load schedule adds to the average strain, and its stresses
            replace the earlier ones. For limits, see ``materialite.models.memory``.
        stress_error_tolerance : float, optional
            The error accepted in stress, as a fraction of the stress (e.g., 0.01). The solver
            then chooses its load steps from an estimate of their error. It is a goal calibrated
            on test cases, not a proven bound. At least 0.001. By default, no error is estimated.
        """
        self._G_type = G_type
        self._sizes = material.sizes
        self._dimensions = material.dimensions
        self._spacing = material.spacing
        self._num_points = material.num_points
        time = self.start_time
        time_tolerance = self.min_time_increment / 2.0
        time_increment = min(self.initial_time_increment, self.end_time - time)
        if output_times is not None:
            time_idx = 0
            output_times = np.append(output_times, np.inf)
            next_output_time = output_times[time_idx]
            if next_output_time < time + time_increment:
                time_increment = next_output_time - time
        else:
            next_output_time = np.inf
        new_state = defaultdict(list)

        # Values that stay constant
        orientations = material.extract(orientation_label)
        solid = self.get_solid(material)
        self._solid = Scalar(solid, "p")
        self._empty = Scalar(np.where(solid > 0, 0.0, 1.0), "p")
        self._projection = self._get_projection_operator()
        ndof = self._num_points * 6

        # Initialize
        tangent = self._constitutive_model.initialize(orientations) * self._solid
        ref_stress = (
            tangent.mean("p") @ Order2SymmetricTensor([1.0e-10, 0, 0, 0, 0, 0])
        ).components[0]
        stress = Order2SymmetricTensor.zero().repeat(self._num_points)
        strain = Order2SymmetricTensor.zero().repeat(self._num_points)
        thermal_strain = Order2SymmetricTensor.zero().repeat(self._num_points)
        stiffness = tangent.copy()
        birth_strain = Order2SymmetricTensor.zero().repeat(self._num_points)
        old_tangent = tangent.copy()
        old_strain = Order2SymmetricTensor.zero().repeat(self._num_points)
        old_stress = Order2SymmetricTensor.zero().repeat(self._num_points)
        old_fluctuation_strain = Order2SymmetricTensor.zero().repeat(self._num_points)
        old_thermal_strain = Order2SymmetricTensor.zero().repeat(self._num_points)
        old_max_strain_increment = 0.0
        summed_von_mises_stress = 0.0
        time_step_id = 0
        last, identities = read_memory(
            material, self._constitutive_model, orientations, solid, remember
        )
        if last is not None:
            # The last simulation counts as the first time step
            strain, stress, thermal_strain, birth_strain = last
            old_strain, old_stress, old_thermal_strain, _ = (t.copy() for t in last)
            summed_von_mises_stress = stress.dev.norm.mean().components * np.sqrt(1.5)
            time_step_id = 1
        control = None
        if stress_error_tolerance is not None:
            control = StepErrorControl(
                stress_error_tolerance,
                self._constitutive_model,
                stiffness,
                self.min_time_increment,
            )
            time_increment = min(time_increment, self.end_time - time)

        while time < (self.end_time - time_tolerance):
            if control is not None and control.starting_a_step:
                planned_increment = time_increment
                time_increment = control.fit_to_load(
                    self.load_schedule, self.temperature_history, time, time_increment
                )
                old_fluctuation_strain = (
                    old_fluctuation_strain * time_increment / planned_increment
                )
                control.save(
                    dict(
                        time=time,
                        old_strain=old_strain,
                        old_stress=old_stress,
                        old_tangent=old_tangent,
                        old_thermal_strain=old_thermal_strain,
                        old_fluctuation_strain=old_fluctuation_strain,
                        summed_von_mises_stress=summed_von_mises_stress,
                        old_max_strain_increment=old_max_strain_increment,
                        time_step_id=time_step_id,
                    ),
                    time_increment,
                )
            self._logger.info(f"New increment: time {time} + {time_increment}")
            strain_increment = self.load_schedule.strain_increment(time, time_increment)
            stress_increment = self.load_schedule.stress_increment(time, time_increment)
            mean_applied_stress = self.load_schedule.stress(time, time_increment)

            # Check for load path change to reset initial guess for fluctuation strains
            max_strain_increment_idx = np.argmax(np.abs(strain_increment.components))
            max_strain_increment = strain_increment.components[max_strain_increment_idx]
            if max_strain_increment * old_max_strain_increment < 0.0:
                old_fluctuation_strain = Order2SymmetricTensor.zero().repeat(
                    self._num_points
                )
            strain = old_strain + strain_increment + old_fluctuation_strain
            initial_fluctuation_strain = old_fluctuation_strain
            # A correction larger than this means the iteration has blown up. It is
            # 100% strain, unless the load step itself is as large as that
            largest_correction = max(
                1.0, 100 * self._get_point_norm(strain - old_strain)
            )

            # Stress and thermal strain increments
            if not np.all(stress_increment.components < 1.0e-14):
                # A first guess at the strain that the stress increment causes. It is
                # left out if there is too little stiffness to make it
                try:
                    estimate = tangent.mean().inv @ stress_increment
                    # The iterations cannot correct strain-controlled components of the mean
                    estimate = Order2SymmetricTensor(
                        estimate.components * self.load_schedule.stress_mask
                    )
                    if np.linalg.norm(estimate.components) <= largest_correction:
                        strain += estimate
                except np.linalg.LinAlgError:
                    pass
            if self.temperature_history is not None:
                delta_temperature = self.temperature_history.temperature_increment(
                    time, time_increment
                )
                thermal_strain_increment = self._constitutive_model.calculate_thermal_strain(
                    delta_temperature
                )
                thermal_strain = old_thermal_strain + thermal_strain_increment
            if time_step_id == 0:
                # Avoid possibility of zero guess stress
                guess_stress = stress_increment + tangent @ strain_increment
            else:
                guess_stress = old_stress + stress_increment

            MAX_ITERATIONS = 100
            converged = False
            iteration = 0
            all_constit_iters = []
            while not converged:
                iteration += 1
                self._logger.debug(f"global iteration {iteration}")
                if iteration == 1:
                    stress, tangent, constit_iters = (
                        self._calculate_stress_and_tangent(
                            strain - thermal_strain - birth_strain,
                            guess_stress,
                            time_increment,
                        )
                    )
                    if not constit_iters:
                        tangent = old_tangent.copy()
                        break
                    b = self._apply_projection_tensor(mean_applied_stress - stress)
                    mean_von_mises_stress = stress.mean().dev.norm.components * np.sqrt(
                        1.5
                    )
                    stress_normalizer = self._get_stress_normalizer(
                        mean_von_mises_stress,
                        summed_von_mises_stress,
                        ref_stress,
                        time_step_id,
                    )
                    equilibrium_error = np.max(np.abs(b)) / stress_normalizer
                    self._logger.debug(f"equilibrium error: {equilibrium_error}")
                    guess_stress = stress.copy()
                    all_constit_iters.append(constit_iters)
                old_equilibrium_error = np.max([equilibrium_error, global_tolerance])

                # Solve A * x = b for fluctuation strains
                # A loose linear solve is made good by the iterations that follow, so
                # solve no tighter than what is left of the equilibrium error needs.
                # None may follow in the first time step or with a global tolerance
                # looser than the default, and a linear tolerance tighter than the
                # default asks for accuracy: then it is used as given
                solve_tolerance = linear_solver_tolerance
                if (
                    time_step_id > 0
                    and global_tolerance <= 1.0e-3
                    and linear_solver_tolerance >= 1.0e-5
                ):
                    solve_tolerance = np.clip(
                        0.1 * global_tolerance / old_equilibrium_error,
                        linear_solver_tolerance,
                        max(linear_solver_tolerance, 1.0e-3),
                    )
                fluctuation_strain = self._get_fluctuation_strain(
                    tangent,
                    ndof,
                    b,
                    solve_tolerance,
                    self._get_rounding_error(stress, stiffness, strain),
                )
                # Perfect plasticity can leave almost no stiffness against some strain
                # field, and then the correction is enormous. The iteration does not
                # come back from there, or "converges" to a wrong answer, so take a
                # shorter step instead. "not <=" also catches NaN
                if not self._get_point_norm(fluctuation_strain) <= largest_correction:
                    self._logger.info("Runaway correction in macroloading loop")
                    tangent = old_tangent.copy()
                    break
                strain += fluctuation_strain
                old_fluctuation_strain += fluctuation_strain
                # Start the constitutive model near the stress this strain leads to
                guess_stress += tangent @ fluctuation_strain

                stress, tangent, constit_iters = (
                    self._calculate_stress_and_tangent(
                        strain - thermal_strain - birth_strain,
                        guess_stress,
                        time_increment,
                    )
                )
                if not constit_iters:
                    tangent = old_tangent.copy()
                    break
                all_constit_iters.append(constit_iters)

                # Update right-hand-side with new stresses
                b = self._apply_projection_tensor(mean_applied_stress - stress)

                # Check convergence
                # Equilibrium
                mean_von_mises_stress = stress.mean().dev.norm.components * np.sqrt(1.5)
                stress_normalizer = self._get_stress_normalizer(
                    mean_von_mises_stress,
                    summed_von_mises_stress,
                    ref_stress,
                    time_step_id,
                )
                equilibrium_error = np.max(np.abs(b)) / stress_normalizer
                # The linear solver leaves a b that is only rounding error as it is,
                # so it counts as balanced, however tight the tolerance is
                balanced = equilibrium_error < global_tolerance or np.linalg.norm(
                    b
                ) <= self._get_rounding_error(stress, stiffness, strain)

                # Strain correction (mapped to stress to filter out zero-stiffness points)
                max_stress_increment = np.max(
                    (stress - old_stress).dev.norm.components
                ) * np.sqrt(1.5)
                if max_stress_increment < ref_stress:
                    max_stress_increment = ref_stress
                scaled_strain_error = (
                    np.max((tangent @ fluctuation_strain).norm.components)
                    / max_stress_increment
                )
                projected_scaled_strain_error = (
                    scaled_strain_error * equilibrium_error / old_equilibrium_error
                )

                if balanced and (
                    scaled_strain_error < strain_correction_tolerance
                    or projected_scaled_strain_error < strain_correction_tolerance
                    or time_step_id == 0
                    or equilibrium_error < 1e-8
                ):
                    converged = True

                guess_stress = stress.copy()
                self._logger.debug(f"equilibrium error: {equilibrium_error}")
                self._logger.debug(f"scaled strain error: {scaled_strain_error}")
                self._logger.debug(
                    f"projected scaled strain error: {projected_scaled_strain_error}"
                )

                if iteration == MAX_ITERATIONS and not converged:
                    self._logger.info("Too many iterations in macroloading loop")
                    break

            if control is not None:
                keep, next_increment = control.judge(
                    converged, time_increment, time, stress, strain, thermal_strain
                )
                if not keep:
                    saved = control.restore()
                    time = saved["time"]
                    old_strain = saved["old_strain"]
                    old_stress = saved["old_stress"]
                    old_tangent = saved["old_tangent"]
                    old_thermal_strain = saved["old_thermal_strain"]
                    old_fluctuation_strain = (
                        saved["old_fluctuation_strain"] * next_increment / control.step
                    )
                    summed_von_mises_stress = saved["summed_von_mises_stress"]
                    old_max_strain_increment = saved["old_max_strain_increment"]
                    time_step_id = saved["time_step_id"]
                    tangent = old_tangent.copy()
                    time_increment = next_increment
                    continue

            if converged:
                self._constitutive_model.update_state_variables()
                old_stress = stress.copy()
                old_strain = strain.copy()
                old_tangent = tangent.copy()
                old_thermal_strain = thermal_strain.copy()
                summed_von_mises_stress += mean_von_mises_stress
                old_max_strain_increment = max_strain_increment
                time_step_id += 1
                time += time_increment
                if time >= (next_output_time - time_tolerance):
                    outputs = self._constitutive_model.generate_outputs(output_variables)
                    outputs.update({"stress": stress, "strain": strain})
                    if self.temperature_history is not None:
                        outputs.update({"thermal_strain": thermal_strain})
                    if postprocessor is not None:
                        outputs = postprocessor(outputs)
                    for k, v in outputs.items():
                        new_state[k].append(v)
                    time_idx += 1
                    next_output_time = output_times[time_idx]
                if control is None:
                    max_constit_iters = np.max(all_constit_iters)
                    new_time_increment = self._get_new_time_increment(
                        time,
                        time_increment,
                        next_output_time,
                        max_constit_iters,
                    )
                else:
                    new_time_increment = min(
                        next_increment,
                        self.max_time_increment,
                        next_output_time - time,
                        self.end_time - time,
                    )
                old_fluctuation_strain = (
                    old_fluctuation_strain * new_time_increment / time_increment
                )
                time_increment = new_time_increment
            else:
                time_increment = time_increment / 2.0
                # Retry without the corrections of the failed attempt
                old_fluctuation_strain = initial_fluctuation_strain / 2.0
                if time_increment < self.min_time_increment:
                    raise ValueError(
                        "min time increment reached: no converged solution at time"
                        f" {time} even with the smallest step. Check the material"
                        " properties and the load."
                    )

        if remember or last is not None:
            # Metal that fills an empty point later has no stress in its present shape
            empty = self._empty
            material = write_memory(
                material,
                self._constitutive_model,
                identities,
                orientations,
                solid,
                strain,
                stress,
                thermal_strain,
                birth_strain * (1.0 - empty) + (strain - thermal_strain) * empty,
            )
        outputs = self._constitutive_model.postprocess(output_variables)
        outputs.update({"stress": stress, "strain": strain})
        if self.temperature_history is not None:
            outputs.update({"thermal_strain": thermal_strain})
        if output_times is None:
            # get final values of output variables and create fields
            new_material = material.create_fields(outputs)
        elif postprocessor is None:
            # collect values of output variables into one tensor
            for k, v in new_state.items():
                tensor_type = type(v[0])
                num_tensor_dims = len(v[0].dims_str)
                new_state[k] = tensor_type.from_stack(
                    v, new_dim="t", axis=num_tensor_dims
                )
            new_material = material.create_fields(new_state)
        else:
            new_material = material.create_fields(outputs)
            new_material.state.update(new_state)

        return new_material

    def _get_point_norm(self, tensor):
        # Root mean square over the points of the norm at each point
        return np.linalg.norm(tensor.components) / np.sqrt(self._num_points)

    def _calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
        # Stresses are averages over each point, but the constitutive model needs the
        # stress in its solid. The strain of an empty point has no meaning, so use zero.
        stress, tangent, iterations = (
            self._constitutive_model.calculate_stress_and_tangent(
                strain * (1.0 - self._empty),
                guess_stress / (self._solid + self._empty),
                time_increment,
            )
        )
        if iterations:
            stress, tangent = stress * self._solid, tangent * self._solid
        return stress, tangent, iterations

    def _get_stress_normalizer(self, mean_von_mises_stress, summed_von_mises_stress, ref_stress, time_step_id):
        time_avg_von_mises_stress = (
            summed_von_mises_stress + mean_von_mises_stress
        ) / (time_step_id + 1)
        if mean_von_mises_stress < 1.0e-10 * time_avg_von_mises_stress:
            mean_von_mises_stress = time_avg_von_mises_stress
        # Deal with case where all mean stresses are zero (e.g., free thermal expansion)
        if mean_von_mises_stress < ref_stress:
            stress_normalizer = ref_stress
        else:
            stress_normalizer = mean_von_mises_stress
        return stress_normalizer

    def _get_new_time_increment(
        self,
        time,
        time_increment,
        next_output_time,
        max_constit_iters,
    ):
        fixed_time_increment = np.min([next_output_time - time, self.end_time - time])
        eligible_increments = [self.max_time_increment, fixed_time_increment]
        if max_constit_iters < 11:
            eligible_increments.append(time_increment * 2.0)
        else:
            eligible_increments.append(time_increment)
        return np.min(eligible_increments)

    def _get_rounding_error(self, stress, stiffness, strain):
        # The size of the rounding error in b. Stiffness times strain covers large
        # terms that cancel to a small stress, as in free thermal expansion
        scale = np.linalg.norm(stress.components) + np.linalg.norm(
            (stiffness @ strain).components
        )
        # The smallest number stands for zero stress, where the linear solver needs
        # a limit above zero
        return max(10.0 * np.finfo(float).eps * scale, np.finfo(float).tiny)

    def _get_fluctuation_strain(
        self, tangent, ndof, b, linear_solver_tolerance, rounding_error
    ):
        linear_solver_iters = 0

        def count_iters(arr):
            nonlocal linear_solver_iters
            linear_solver_iters += 1

        Ax = lambda deps: self._left_hand_side(deps, tangent)
        deps_vector, _ = minres(
            rtol=linear_solver_tolerance,
            # A relative tolerance alone is unreachable when b is only rounding error
            atol=rounding_error,
            A=LinearOperator(shape=(ndof, ndof), matvec=Ax, dtype="float"),
            b=b,
            callback=count_iters,
        )
        if np.any(np.iscomplex(deps_vector)):
            deps_vector = np.real(deps_vector)
        self._logger.debug(f"linear solver iterations: {linear_solver_iters}")
        fluctuation_strain = Order2SymmetricTensor(
            deps_vector.reshape(self._num_points, 6), "p"
        )
        return fluctuation_strain

    def _get_projection_operator(self):
        k = self._frequencies()
        freq_points = k.shape[1:]
        if self._G_type == "staggered":
            k0 = np.ravel(k[0, ...])
            k1 = np.ravel(k[1, ...])
            k2 = np.ravel(k[2, ...])
            B = np.zeros((*k0.shape, 6, 3), dtype="complex")
            B[:, 0, 0] = k0
            B[:, 1, 1] = k1
            B[:, 2, 2] = k2
            k_minus = -np.conj(k) / np.sqrt(2)
            B[:, 3, 1] = k_minus[2, ...].ravel()
            B[:, 4, 0] = k_minus[2, ...].ravel()
            B[:, 3, 2] = k_minus[1, ...].ravel()
            B[:, 5, 0] = k_minus[1, ...].ravel()
            B[:, 4, 2] = k_minus[0, ...].ravel()
            B[:, 5, 1] = k_minus[0, ...].ravel()
            B_star = np.einsum("pij -> pji", np.conj(B), optimize=True)
            tensor = np.einsum("pij, pjk -> pik", B_star, B, optimize=True)
            tensor_inv = np.zeros_like(tensor)
            tensor_inv[1:, :, :] = np.linalg.inv(tensor[1:, :, :])
            tensor = np.einsum(
                "pij, pjk, pkl -> pil", B, tensor_inv, B_star, optimize=True
            ).reshape(*freq_points, 6, 6)
            tensor = Order4SymmetricTensor(tensor.reshape(np.prod(freq_points), 6, 6), "p")
        else:
            A = np.einsum("im, jxyz, lxyz -> xyzijlm", np.eye(3), k, k, optimize=True)
            B = np.einsum(
                "ixyz, jxyz, lxyz, mxyz -> xyzijlm", k, k, k, k, optimize=True
            )
            Ghat4 = (
                0.5
                * (
                    A
                    + np.einsum("xyzijlm -> xyzijml", A, optimize=True)
                    + np.einsum("xyzijlm -> xyzjilm", A, optimize=True)
                    + np.einsum("xyzijlm -> xyzjiml", A, optimize=True)
                )
                - B
            )
            tensor = Order4SymmetricTensor.from_cartesian(
                Ghat4.reshape((np.prod(freq_points), 3, 3, 3, 3)), "p"
            )
        if not np.array_equal(self.load_schedule.stress_mask, np.zeros(6)):
            stress_bc = np.zeros((6, 6))
            indices = np.nonzero(self.load_schedule.stress_mask)[0]
            stress_bc[indices, indices] = 1
            tensor[0] = Order4SymmetricTensor(stress_bc)
        return tensor.components.reshape((*freq_points, 6, 6))

    def _frequencies(self):
        Nx, Ny, Nz = self._dimensions
        qx = fftfreq(Nx)
        qy = fftfreq(Ny)
        qz = rfftfreq(Nz)
        if Nz % 2 == 0:
            qz[-1] = -qz[-1]
        frequencies = np.array(np.meshgrid(qx, qy, qz, indexing="ij")) * 2 * np.pi
        new_frequencies = np.zeros_like(frequencies)
        # Derivatives scale with 1 / spacing, but only the ratios of the spacings matter
        spacing = np.ones((3, 1, 1, 1))
        active = self._dimensions > 1
        if np.any(active):
            active_spacing = self._spacing[active]
            spacing[active, 0, 0, 0] = active_spacing / np.max(active_spacing)
        q0 = frequencies[0, ...]
        q1 = frequencies[1, ...]
        q2 = frequencies[2, ...]
        if self._G_type == "continuum":
            new_frequencies = frequencies
        elif self._G_type == "rotated":
            cosines = np.cos(frequencies / 2)
            cosines[np.abs(cosines) < 1.0e-12] = 0.0  # cos(pi / 2)
            c0, c1, c2 = cosines
            new_frequencies[0, ...] = 2 * np.sin(q0 / 2) * c1 * c2
            new_frequencies[1, ...] = 2 * np.sin(q1 / 2) * c0 * c2
            new_frequencies[2, ...] = 2 * np.sin(q2 / 2) * c0 * c1
        elif self._G_type == "centered":
            new_frequencies[0, ...] = np.sin(q0)
            new_frequencies[1, ...] = np.sin(q1)
            new_frequencies[2, ...] = np.sin(q2)
        elif self._G_type == "staggered":
            new_frequencies = np.zeros_like(frequencies, dtype="complex")
            new_frequencies[0, ...] = np.exp(1j * q0) - 1
            new_frequencies[1, ...] = np.exp(1j * q1) - 1
            new_frequencies[2, ...] = np.exp(1j * q2) - 1
            return new_frequencies / spacing
        else:
            raise ValueError(f"invalid G_type: {self._G_type}")
        new_frequencies = new_frequencies / spacing
        new_frequency_norms = np.linalg.norm(new_frequencies, axis=0)
        normalized_new_frequencies = np.divide(
            new_frequencies,
            new_frequency_norms,
            out=np.zeros_like(new_frequencies),
            where=new_frequency_norms != 0,
        )
        k = normalized_new_frequencies
        # The rotated frequencies vanish by themselves where they are undefined, and
        # are needed on the rest of the Nyquist planes (e.g., alternating layers).
        if self._G_type != "rotated":
            if Nx % 2 == 0:
                k[:, Nx // 2, :, :] = 0.0
            if Ny % 2 == 0:
                k[:, :, Ny // 2, :] = 0.0
            if Nz % 2 == 0:
                k[:, :, :, -1] = 0.0
        return k

    def _left_hand_side(self, deps, d_sigma_d_epsilon):
        stress_guess = d_sigma_d_epsilon @ Order2SymmetricTensor(
            deps.reshape((self._num_points, 6)), "p"
        )
        return self._apply_projection_tensor(stress_guess)

    def _apply_projection_tensor(self, tensor):
        tensor_grid = tensor.components.reshape((*self._dimensions, 6))
        fourier_tensor = rfftn(tensor_grid, axes=(0, 1, 2))
        fourier_product = np.einsum(
            "xyzij, xyzj -> xyzi", self._projection, fourier_tensor, optimize=True
        )
        return irfftn(
            fourier_product, tensor_grid.shape[:-1], axes=(0, 1, 2)
        ).real.ravel()
