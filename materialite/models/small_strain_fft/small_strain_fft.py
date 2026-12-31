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
from materialite.models.small_strain_fft.green_jacobi import GreenJacobiSolver
from materialite.models.small_strain_fft.minres import minres
from materialite.tensor import Order2SymmetricTensor, Order4SymmetricTensor
from scipy.fft import fftfreq, rfftfreq, rfftn, irfftn


class SmallStrainFFT(Model):
    """Small strain solver on the voxel grid of a Material.

    A constitutive model may have fields of its own on the grid, such as the damage of
    Cracking, which are solved together with the stress. It does so with two methods:

    set_material(material)
        Called before initialize, to take the grid and any fields of the Material.
    update_fields(time_increment)
        Called after the stresses are computed. Returns (stress, tangent, unsettled,
        growth): the stress and tangent with the updated fields, how far the fields still
        are from settled, and how much they changed in this load step, both as multiples
        of what is accepted. The step is redone shorter if growth is above 1.

    solve_field solves the usual equation of such a field. A model may also have an
    attribute softened, True while its stiffness varies strongly and smoothly; the
    "staggered" scheme then uses a second linear solver that is faster there.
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
        self._num_points = None
        self._projection = None
        self._G_type = None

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
    ):
        self._G_type = G_type
        self._sizes = material.sizes
        self._dimensions = material.dimensions
        self._num_points = material.num_points
        time = self.start_time
        time_tolerance = self.min_time_increment / 2.0
        if output_times is not None:
            time_idx = 0
            output_times = np.append(output_times, np.inf)
            next_output_time = output_times[time_idx]
            if next_output_time < time + self.initial_time_increment:
                self.initial_time_increment = next_output_time - time
        else:
            next_output_time = np.inf
        new_state = defaultdict(list)

        model = self._constitutive_model
        if hasattr(model, "set_material"):
            model.set_material(material)
        has_fields = hasattr(model, "update_fields")
        if has_fields:
            # A load step is not shortened below this for the growth of the fields,
            # which can be sudden however short the step is
            shortest_for_growth = (
                min(
                    self.initial_time_increment,
                    self.max_time_increment,
                    (self.end_time - self.start_time) / 100,
                )
                / 16
            )
        preconditioned_solver = None

        # Values that stay constant
        orientations = material.extract(orientation_label)
        self._projection = self._get_projection_operator()
        ndof = self._num_points * 6

        # Initialize
        tangent = self._constitutive_model.initialize(orientations)
        ref_stress = (
            tangent.mean("p") @ Order2SymmetricTensor([1.0e-10, 0, 0, 0, 0, 0])
        ).components[0]
        stress = Order2SymmetricTensor.zero().repeat(self._num_points)
        strain = Order2SymmetricTensor.zero().repeat(self._num_points)
        thermal_strain = Order2SymmetricTensor.zero().repeat(self._num_points)
        old_tangent = tangent.copy()
        old_strain = Order2SymmetricTensor.zero().repeat(self._num_points)
        old_stress = Order2SymmetricTensor.zero().repeat(self._num_points)
        old_fluctuation_strain = Order2SymmetricTensor.zero().repeat(self._num_points)
        old_thermal_strain = Order2SymmetricTensor.zero().repeat(self._num_points)
        old_max_strain_increment = 0.0
        summed_von_mises_stress = 0.0
        time_step_id = 0
        time_increment = self.initial_time_increment

        while time < (self.end_time - time_tolerance):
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

            # Stress and thermal strain increments
            if not np.all(stress_increment.components < 1.0e-14):
                strain += tangent.mean().inv @ stress_increment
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

            # Fields that are solved along with the stress take more iterations
            MAX_ITERATIONS = 1000 if has_fields else 100
            unsettled = growth = 0.0
            converged = False
            iteration = 0
            all_constit_iters = []
            while not converged:
                iteration += 1
                self._logger.debug(f"global iteration {iteration}")
                if iteration == 1:
                    stress, tangent, constit_iters = (
                        self._constitutive_model.calculate_stress_and_tangent(
                            strain - thermal_strain, guess_stress, time_increment
                        )
                    )
                    if not constit_iters:
                        tangent = old_tangent.copy()
                        break
                    if has_fields:
                        stress, tangent, unsettled, growth = model.update_fields(
                            time_increment
                        )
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
                if getattr(model, "softened", False) and G_type == "staggered":
                    if preconditioned_solver is None:
                        preconditioned_solver = GreenJacobiSolver(
                            self._get_strain_operator(self._frequencies()),
                            self._dimensions,
                            self.load_schedule.stress_mask,
                        )
                    # A loose solve is enough, since the fields change after it
                    fluctuation_strain = preconditioned_solver.solve(
                        tangent,
                        mean_applied_stress - stress,
                        max(linear_solver_tolerance, 0.1),
                    )
                else:
                    fluctuation_strain = self._get_fluctuation_strain(
                        tangent, ndof, b, linear_solver_tolerance
                    )
                strain += fluctuation_strain
                old_fluctuation_strain += fluctuation_strain

                stress, tangent, constit_iters = (
                    self._constitutive_model.calculate_stress_and_tangent(
                        strain - thermal_strain, guess_stress, time_increment
                    )
                )
                # Around a crack, a correction can be more than the constitutive model
                # can follow. Half of it serves better than a shorter load step
                halvings = 0
                while has_fields and not constit_iters and halvings < 30:
                    halvings += 1
                    fluctuation_strain = fluctuation_strain * 0.5
                    strain = strain - fluctuation_strain
                    old_fluctuation_strain = (
                        old_fluctuation_strain - fluctuation_strain
                    )
                    stress, tangent, constit_iters = (
                        self._constitutive_model.calculate_stress_and_tangent(
                            strain - thermal_strain, guess_stress, time_increment
                        )
                    )
                if not constit_iters:
                    tangent = old_tangent.copy()
                    break
                all_constit_iters.append(constit_iters)
                if has_fields:
                    stress, tangent, unsettled, growth = model.update_fields(
                        time_increment
                    )
                    if growth > 1.0 and time_increment > shortest_for_growth:
                        self._logger.info("The fields grew too much in this step")
                        tangent = old_tangent.copy()
                        break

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

                if equilibrium_error < global_tolerance and unsettled <= 1.0 and (
                    # A crack's corrections are large next to the stress increment of
                    # a short step. Equilibrium and settled fields are the test there
                    has_fields
                    or scaled_strain_error < strain_correction_tolerance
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
                max_constit_iters = np.max(all_constit_iters)
                new_time_increment = self._get_new_time_increment(
                    time,
                    time_increment,
                    next_output_time,
                    max_constit_iters,
                )
                # Keep the steps short enough for the fields
                if growth > 0.6:
                    new_time_increment = min(
                        new_time_increment,
                        max(time_increment / 2.0, shortest_for_growth),
                    )
                elif growth > 0.25:
                    new_time_increment = min(new_time_increment, time_increment)
                old_fluctuation_strain = (
                    old_fluctuation_strain * new_time_increment / time_increment
                )
                time_increment = new_time_increment
            else:
                time_increment = time_increment / 2.0
                # With fields, leave out the corrections of the failed try: they can
                # hold the broken state that a too long step jumped to
                old_fluctuation_strain = (
                    initial_fluctuation_strain if has_fields else old_fluctuation_strain
                ) / 2.0
                if time_increment < self.min_time_increment:
                    raise ValueError("min time increment reached")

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

    def _get_fluctuation_strain(self, tangent, ndof, b, linear_solver_tolerance):
        linear_solver_iters = 0

        def count_iters(arr):
            nonlocal linear_solver_iters
            linear_solver_iters += 1

        Ax = lambda deps: self._left_hand_side(deps, tangent)
        deps_vector, _ = minres(
            rtol=linear_solver_tolerance,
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
            B = self._get_strain_operator(k)
            B_star = np.einsum("pij -> pji", np.conj(B), optimize=True)
            tensor = np.einsum("pij, pjk -> pik", B_star, B, optimize=True)
            tensor_inv = np.zeros_like(tensor)
            tensor_inv[1:, :, :] = np.linalg.inv(tensor[1:, :, :])
            tensor = np.einsum(
                "pij, pjk, pkl -> pil", B, tensor_inv, B_star, optimize=True
            ).reshape(*freq_points, 6, 6)
            Nx, Ny, Nz = self._dimensions
            if Nx % 2 == 0 and Ny % 2 == 0 and Nz % 2 == 0:
                tensor[Nx // 2, Ny // 2, -1, ...] = 0.0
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

    @staticmethod
    def _get_strain_operator(k):
        # Strain from displacement in Fourier space, for the staggered scheme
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
        return B

    def _frequencies(self):
        Nx, Ny, Nz = self._dimensions
        qx = fftfreq(Nx)
        qy = fftfreq(Ny)
        qz = rfftfreq(Nz)
        if Nz % 2 == 0:
            qz[-1] = -qz[-1]
        frequencies = np.array(np.meshgrid(qx, qy, qz, indexing="ij")) * 2 * np.pi
        new_frequencies = np.zeros_like(frequencies)
        q0 = frequencies[0, ...]
        q1 = frequencies[1, ...]
        q2 = frequencies[2, ...]
        if self._G_type == "continuum":
            new_frequencies = frequencies
        elif self._G_type == "rotated":
            c0 = np.cos(q0 / 2)
            c1 = np.cos(q1 / 2)
            c2 = np.cos(q2 / 2)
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
            return new_frequencies
        else:
            raise ValueError(f"invalid G_type: {self._G_type}")
        new_frequency_norms = np.linalg.norm(new_frequencies, axis=0)
        normalized_new_frequencies = np.divide(
            new_frequencies,
            new_frequency_norms,
            out=np.zeros_like(new_frequencies),
            where=new_frequency_norms != 0,
        )
        k = normalized_new_frequencies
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
