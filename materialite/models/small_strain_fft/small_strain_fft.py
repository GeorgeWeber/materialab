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

import numpy as np

from scipy.sparse.linalg import LinearOperator
from materialite.models import Model
from materialite.models.coupled import Coupled
from materialite.models.small_strain_fft.green_jacobi import GreenJacobiSolver
from materialite.models.small_strain_fft.minres import minres
from materialite.tensor import Order2SymmetricTensor, Order4SymmetricTensor
from scipy.fft import fftfreq, rfftfreq, rfftn, irfftn


class SmallStrainFFT(Model):
    """Small strain solver on the voxel grid of a Material.

    It runs alone, or with other models in Coupled. There a field "temperature" strains
    the material, and other fields go to the constitutive model, which takes them with
    receive(fields) and provides its own with send(), as Damageable does.
    """

    # What run takes that a load step needs, also in Coupled
    settings = (
        "orientation_label",
        "global_tolerance",
        "strain_correction_tolerance",
        "linear_solver_tolerance",
        "G_type",
    )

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
        return Coupled(
            [self],
            self.end_time,
            self.initial_time_increment,
            self.max_time_increment,
            self.min_time_increment,
            self.start_time,
        ).run(
            material,
            output_variables,
            output_times,
            postprocessor,
            orientation_label=orientation_label,
            global_tolerance=global_tolerance,
            strain_correction_tolerance=strain_correction_tolerance,
            linear_solver_tolerance=linear_solver_tolerance,
            G_type=G_type,
        )

    # A load step, as Coupled takes it

    def start(
        self,
        material,
        orientation_label="orientation",
        global_tolerance=1.0e-3,
        strain_correction_tolerance=1.0e-2,
        linear_solver_tolerance=1.0e-5,
        G_type="staggered",
    ):
        self._global_tolerance = global_tolerance
        self._strain_correction_tolerance = strain_correction_tolerance
        self._linear_solver_tolerance = linear_solver_tolerance
        self._G_type = G_type
        self._sizes = material.sizes
        self._dimensions = material.dimensions
        self._num_points = material.num_points
        model = self._constitutive_model
        if hasattr(model, "set_material"):
            model.set_material(material)
        # A constitutive model that takes fields, such as damage, has a stiffness that
        # changes within a load step, which needs a more patient solve
        self._takes_fields = hasattr(model, "receive")
        orientations = material.extract(orientation_label)
        self._projection = self._get_projection_operator()
        self._preconditioned_solver = None

        tangent = model.initialize(orientations)
        self._reference_stress = (
            tangent.mean("p") @ Order2SymmetricTensor([1.0e-10, 0, 0, 0, 0, 0])
        ).components[0]
        zero = Order2SymmetricTensor.zero().repeat(self._num_points)
        self._kept = dict(
            stress=zero,
            strain=zero,
            thermal_strain=zero,
            temperature=None,
            tangent=tangent.copy(),
            max_strain_increment=0.0,
            summed_von_mises_stress=0.0,
            steps=0,
        )
        self._stress = self._strain = self._thermal_strain = zero
        self._tangent = tangent
        self._fluctuation = zero
        self._temperature = None
        self._accepted = True
        self._time_increment = None
        return self._send()

    def begin_step(self, time, time_increment, fields):
        kept = self._kept
        model = self._constitutive_model
        if hasattr(model, "begin_step"):
            model.begin_step()
        strain_increment = self.load_schedule.strain_increment(time, time_increment)
        stress_increment = self.load_schedule.stress_increment(time, time_increment)
        self._mean_applied_stress = self.load_schedule.stress(time, time_increment)

        # The guess of the fluctuation strains: the last ones, scaled to this step
        if self._time_increment is None:
            fluctuation = self._fluctuation
        elif self._accepted:
            fluctuation = self._fluctuation * time_increment / self._time_increment
        else:
            # With fields of other models, leave out the corrections of the failed
            # try: they can hold the broken state that a too long step jumped to
            coupled = self._takes_fields or self._temperature is not None
            fluctuation = (
                self._first_fluctuation if coupled else self._fluctuation
            ) * (time_increment / self._time_increment)
        # Check for load path change to reset initial guess for fluctuation strains
        max_strain_increment_idx = np.argmax(np.abs(strain_increment.components))
        max_strain_increment = strain_increment.components[max_strain_increment_idx]
        if max_strain_increment * kept["max_strain_increment"] < 0.0:
            fluctuation = Order2SymmetricTensor.zero().repeat(self._num_points)
        self._fluctuation = self._first_fluctuation = fluctuation
        strain = kept["strain"] + strain_increment + fluctuation

        if self._takes_fields and not self._accepted:
            self._tangent = kept["tangent"].copy()
        # Stress and thermal strain increments
        if not np.all(stress_increment.components < 1.0e-14):
            strain += self._tangent.mean().inv @ stress_increment
        self._strain = strain
        self._thermal_strain = kept["thermal_strain"]
        if self.temperature_history is not None:
            if "temperature" in fields:
                raise ValueError(
                    "give the temperature as a history or as a model, not both"
                )
            delta_temperature = self.temperature_history.temperature_increment(
                time, time_increment
            )
            self._thermal_strain = self._thermal_strain + (
                self._constitutive_model.calculate_thermal_strain(delta_temperature)
            )
        # The temperature that goes with the thermal strain that was kept
        self._temperature = kept["temperature"]
        if self._temperature is None:
            self._temperature = fields.get("temperature")
        self._start_temperature = self._temperature
        if kept["steps"] == 0:
            # Avoid possibility of zero guess stress
            self._guess_stress = stress_increment + self._tangent @ strain_increment
        else:
            self._guess_stress = kept["stress"] + stress_increment

        self._time_increment = time_increment
        self._max_strain_increment = max_strain_increment
        self._evaluated = False
        self._accepted = False
        self._solves = 0
        self._constitutive_iterations = []

    def iterate(self, fields, settled):
        model = self._constitutive_model
        temperature = fields.get("temperature")
        heated = temperature is not None and not np.array_equal(
            temperature.components, self._temperature.components
        )
        if heated:
            self._temperature = temperature
            self._thermal_strain = self._kept["thermal_strain"] + (
                model.calculate_thermal_strain(temperature - self._start_temperature)
            )
        received = model.receive(fields) if hasattr(model, "receive") else None

        # The first turn only predicts
        if not self._evaluated:
            if not self._evaluate():
                return None
            self._evaluated = True
            self._check_equilibrium()
            return self._send(), False

        if heated:
            if not self._evaluate():
                return None
            self._check_equilibrium()
        elif received is not None:
            self._stress, self._tangent = received
            self._check_equilibrium()
        # Wait for the other fields to settle only while they change the stress. A
        # solution that holds is not solved again for a field that it doesn't use
        changed = heated or received is not None
        if self._solves > 0 and (settled or not changed) and self._holds():
            return self._send(), True
        # Fields that are solved along with the stress take more iterations
        if self._solves == (1000 if self._takes_fields else 100):
            self._logger.info("Too many iterations in macroloading loop")
            return None
        if not self._improve():
            return None
        return self._send(), False

    def accept(self):
        self._constitutive_model.update_state_variables()
        self._kept = dict(
            stress=self._stress.copy(),
            strain=self._strain.copy(),
            thermal_strain=self._thermal_strain.copy(),
            temperature=self._temperature,
            tangent=self._tangent.copy(),
            max_strain_increment=self._max_strain_increment,
            summed_von_mises_stress=self._kept["summed_von_mises_stress"]
            + self._mean_von_mises_stress,
            steps=self._kept["steps"] + 1,
        )
        self._accepted = True
        return 2.0 if np.max(self._constitutive_iterations) < 11 else 1.0

    def outputs(self, output_variables, final):
        model = self._constitutive_model
        if final:
            outputs = model.postprocess(output_variables)
        else:
            outputs = model.generate_outputs(output_variables)
        outputs.update({"stress": self._stress, "strain": self._strain})
        if self.temperature_history is not None or self._temperature is not None:
            outputs.update({"thermal_strain": self._thermal_strain})
        return outputs

    def _send(self):
        fields = {"stress": self._stress, "strain": self._strain}
        model = self._constitutive_model
        if hasattr(model, "send"):
            fields.update(model.send())
        return fields

    def _evaluate(self):
        """Stress and tangent at the strain as it is. False if the model failed."""
        stress, tangent, iterations = (
            self._constitutive_model.calculate_stress_and_tangent(
                self._strain - self._thermal_strain,
                self._guess_stress,
                self._time_increment,
            )
        )
        if not iterations:
            self._tangent = self._kept["tangent"].copy()
            return False
        self._stress, self._tangent = stress, tangent
        self._guess_stress = stress.copy()
        self._constitutive_iterations.append(iterations)
        return True

    def _check_equilibrium(self):
        self._residual = self._apply_projection_tensor(
            self._mean_applied_stress - self._stress
        )
        self._mean_von_mises_stress = self._stress.mean().dev.norm.components * np.sqrt(
            1.5
        )
        stress_normalizer = self._get_stress_normalizer(
            self._mean_von_mises_stress,
            self._kept["summed_von_mises_stress"],
            self._reference_stress,
            self._kept["steps"],
        )
        self._equilibrium_error = np.max(np.abs(self._residual)) / stress_normalizer
        self._logger.debug(f"equilibrium error: {self._equilibrium_error}")

    def _improve(self):
        """One solve for the fluctuation strains. False if the constitutive model failed."""
        tolerance = self._linear_solver_tolerance
        old_equilibrium_error = np.max(
            [self._equilibrium_error, self._global_tolerance]
        )

        # Solve A * x = b for fluctuation strains
        softened = getattr(self._constitutive_model, "softened", False)
        correction = None
        if softened and self._G_type == "staggered":
            if self._preconditioned_solver is None:
                self._preconditioned_solver = GreenJacobiSolver(
                    self._get_strain_operator(self._frequencies()),
                    self._dimensions,
                    self.load_schedule.stress_mask,
                )
            try:
                # A loose solve is enough, since the fields change after it
                correction = self._preconditioned_solver.solve(
                    self._tangent,
                    self._mean_applied_stress - self._stress,
                    max(tolerance, 0.1),
                )
            except RuntimeError:
                self._logger.info("Falling back on the standard linear solver")
        if correction is None:
            correction = self._get_fluctuation_strain(
                self._tangent, self._num_points * 6, self._residual, tolerance
            )
        self._strain += correction
        self._fluctuation += correction

        converged = self._evaluate()
        # Around a crack, a correction can be more than the constitutive model
        # can follow. Half of it serves better than a shorter load step
        halvings = 0
        while self._takes_fields and not converged and halvings < 5:
            halvings += 1
            correction = correction * 0.5
            self._strain = self._strain - correction
            self._fluctuation = self._fluctuation - correction
            converged = self._evaluate()
        if not converged:
            return False
        self._solves += 1
        self._check_equilibrium()

        # Strain correction (mapped to stress to filter out zero-stiffness points)
        max_stress_increment = np.max(
            (self._stress - self._kept["stress"]).dev.norm.components
        ) * np.sqrt(1.5)
        if max_stress_increment < self._reference_stress:
            max_stress_increment = self._reference_stress
        self._strain_error = (
            np.max((self._tangent @ correction).norm.components) / max_stress_increment
        )
        self._projected_strain_error = (
            self._strain_error * self._equilibrium_error / old_equilibrium_error
        )
        self._logger.debug(f"scaled strain error: {self._strain_error}")
        self._logger.debug(
            f"projected scaled strain error: {self._projected_strain_error}"
        )
        return True

    def _holds(self):
        tolerance = self._strain_correction_tolerance
        return self._equilibrium_error < self._global_tolerance and (
            # A crack's corrections are large next to the stress increment of a short
            # step. Equilibrium and settled fields are the test there
            self._takes_fields
            or self._strain_error < tolerance
            or self._projected_strain_error < tolerance
            or self._kept["steps"] == 0
            or self._equilibrium_error < 1e-8
        )

    def _get_stress_normalizer(
        self, mean_von_mises_stress, summed_von_mises_stress, ref_stress, time_step_id
    ):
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
            tensor = Order4SymmetricTensor(
                tensor.reshape(np.prod(freq_points), 6, 6), "p"
            )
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
