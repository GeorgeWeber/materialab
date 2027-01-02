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
import warnings

import numpy as np

from scipy.sparse.linalg import LinearOperator
from materialite.models import Model
from materialite.models.coupled import Coupled
from materialite.models.damage import heal
from materialite.models.field import fields_of
from materialite.models.memory import read_memory, unwrap, write_memory
from materialite.models.small_strain_fft.green_jacobi import GreenJacobiSolver
from materialite.models.small_strain_fft.lattice_bending import lattice_bending
from materialite.models.small_strain_fft.minres import minres
from materialite.models.small_strain_fft.step_control import StepErrorControl
from materialite.models.small_strain_fft.wrapper import forget
from materialite.tensor import Order2SymmetricTensor, Order4SymmetricTensor, Scalar
from scipy.fft import fftfreq, rfftfreq, rfftn, irfftn

# The field in which a run leaves how fast the plastic distortion was changing
_DISTORTION_RATE = "plastic_distortion_rate"


class _EigenstrainFields(dict):
    """The fields that an eigenstrain function gets, with a reason for a missing one."""

    def __missing__(self, name):
        if name in ("stress", "strain"):
            raise KeyError(
                f"an eigenstrain can't depend on the {name} of the same run, which "
                "depends on the eigenstrain"
            )
        raise KeyError(f"eigenstrain: there is no field {name!r}")


class SmallStrainFFT(Model):
    """Small strain solver on the voxel grid of a Material.

    G_type, given to run, sets how derivatives are taken on the grid. "staggered",
    the default, is often closer on the mean stress, most of all in shear. "rotated"
    gives the stress and strain point by point more accurately, at about the same cost.

    It runs alone, or with other models in Coupled. There a field "temperature" strains
    the material, and other fields go to the constitutive model, which takes them with
    receive(fields) and provides its own with send(), as Damageable does.

    eigenstrain is the strain that a piece of the metal would take on if it were cut out
    and let go, such as from hydrogen, composition, a phase change or a slip patch. The
    constitutive model sees the strain without it, so any model takes it. It is measured
    from the shape in which the metal has no stress, and thermal strain from
    thermal_expansion_coefficients adds to it. It can be:

    - a function ``f(fields)`` that returns an Order2SymmetricTensor in the crystal's
      axes, turned with the orientation. It acts on each point by itself. ``fields``
      holds the fields of the other models in Coupled and of the Material, and "time",
      but no "stress" or "strain". Fields of numbers of the Material are arrays, so
      write ``Scalar(fields["c"], "p") * tensor``.
    - an Order2SymmetricTensor in the crystal's axes, for all points.
    - the label of a field of the Material, in the sample's axes. Measured elastic
      strains, such as from PlaceGrains, are the opposite of an eigenstrain: give
      their negative.

    It is on the Material afterwards as the field "eigenstrain". With remember=True it
    stays in the metal: a later run without one keeps it. With eigenstrain, a
    constitutive model without thermal_expansion_coefficients doesn't expand with
    temperature. stress_error_tolerance doesn't work with it yet. To apply it in steps,
    let it grow with ``fields["time"]``.

    In Coupled, the stress pushes back on a field through driving_force.

    Examples
    --------
    Hydrogen that swells a metal and gathers where it is stretched, in N, mm, mol and K::

        def swelling(fields):
            excess = fields["hydrogen"] - concentration
            return volume_per_mole / 3 * excess * Order2SymmetricTensor.identity()

        solver = SmallStrainFFT(load_schedule, constitutive_model=model, eigenstrain=swelling)

        def potential(fields):
            return -solver.driving_force(fields, "hydrogen") / (8314.0 * 300.0)

        hydrogen = FieldModel("hydrogen", diffusivity, potential=potential, initial=concentration)
        material = material.run(Coupled([solver, hydrogen], end_time=0.004))
    """

    # What run takes that a load step needs, also in Coupled
    settings = (
        "orientation_label",
        "global_tolerance",
        "strain_correction_tolerance",
        "linear_solver_tolerance",
        "G_type",
        "remember",
        "stress_error_tolerance",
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
        eigenstrain=None,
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
        if isinstance(eigenstrain, str) and eigenstrain == "elastic_strain":
            raise ValueError(
                "eigenstrain is a strain without stress, but elastic_strain is the strain "
                "that goes with a stress: taken as an eigenstrain, the stress would come "
                "out with the wrong sign. To start from measured strains, give their "
                "negative: material.create_fields({'misfit': -1.0 * "
                "material.extract('elastic_strain')}) and eigenstrain='misfit'. Only what "
                "can be in equilibrium stays."
            )
        self.eigenstrain = eigenstrain
        self._logger = logging.getLogger("SmallStrainFFT")

        self._sizes = None
        self._dimensions = None
        self._spacing = None
        self._num_points = None
        self._projection = None
        self._G_type = None
        self._solid = None
        self._empty = None
        self._of_material = None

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
            remember=remember,
            stress_error_tolerance=stress_error_tolerance,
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
        remember=False,
        stress_error_tolerance=None,
    ):
        self._global_tolerance = global_tolerance
        self._strain_correction_tolerance = strain_correction_tolerance
        self._linear_solver_tolerance = linear_solver_tolerance
        self._G_type = G_type
        self._sizes = material.sizes
        self._dimensions = material.dimensions
        self._spacing = material.spacing
        self._num_points = material.num_points
        model = self._constitutive_model
        if hasattr(model, "set_material"):
            model.set_material(material)

        # Values that stay constant
        try:
            orientations = material.extract(orientation_label)
        except KeyError:
            raise KeyError(
                f"the Material has no field {orientation_label!r}, which the solver "
                "needs, for an isotropic model too: material.create_uniform_field("
                f"{orientation_label!r}, Orientation.identity()) gives one"
            ) from None
        self._orientations = orientations
        if self.eigenstrain is not None:
            if stress_error_tolerance is not None:
                raise ValueError(
                    "stress_error_tolerance doesn't work with eigenstrain yet"
                )
            self._of_material = fields_of(material)
        solid = self.get_solid(material)
        self._solid = Scalar(solid, "p")
        self._empty = Scalar(np.where(solid > 0, 0.0, 1.0), "p")
        self._projection = self._get_projection_operator()
        self._preconditioned_solver = None

        # Initialize
        tangent = model.initialize(orientations) * self._solid
        # Points without stiffness are pores, whether the Material or the model says
        # so: nothing is bent against a free surface
        self._no_stiffness = ~np.any(tangent.components, axis=(1, 2))
        self._reference_stress = (
            tangent.mean("p") @ Order2SymmetricTensor([1.0e-10, 0, 0, 0, 0, 0])
        ).components[0]
        zero = Order2SymmetricTensor.zero().repeat(self._num_points)
        stress = strain = thermal_strain = birth_strain = zero
        summed_von_mises_stress = 0.0
        steps = 0
        temperature = None
        last, identities = read_memory(material, model, orientations, solid, remember)
        self._bent = None
        self._temperature = None
        eigenstrain = None
        if last is not None:
            # What is remembered may already bend the lattice, and was changing
            rate = None
            if _DISTORTION_RATE in material.get_fields():
                rate = material.extract(_DISTORTION_RATE)
            self._keep_distortion(None, rate)
            # The last simulation counts as the first time step
            strain, stress, thermal_strain, birth_strain, temperature, eigenstrain = (
                last
            )
            summed_von_mises_stress = stress.dev.norm.mean().components * np.sqrt(1.5)
            steps = 1
        if stress_error_tolerance is not None:
            self._check_starting_temperature(temperature)
        self._memory = None
        if remember or last is not None:
            self._memory = identities, orientations, solid
        self._kept = dict(
            birth_strain=birth_strain,
            stress=stress,
            strain=strain,
            thermal_strain=thermal_strain,
            eigenstrain=eigenstrain,
            temperature=temperature,
            tangent=tangent.copy(),
            max_strain_increment=0.0,
            summed_von_mises_stress=summed_von_mises_stress,
            steps=steps,
        )
        self._stress, self._strain = stress, strain
        self._thermal_strain = thermal_strain
        self._eigenstrain = eigenstrain
        self._tangent = tangent
        self._stiffness = tangent.copy()
        self._fluctuation = zero
        self._temperature = None
        self._accepted = True
        self._time_increment = None
        self._melted = np.zeros(self._num_points, bool)
        self._warn_of_cracks(material, model)

        self._control = None
        if stress_error_tolerance is not None:
            self._control = StepErrorControl(
                stress_error_tolerance,
                model,
                self._stiffness,
                self.min_time_increment,
            )
        self.judges_steps = self._control is not None
        return self._send()

    def _warn_of_cracks(self, material, model):
        if hasattr(model, "receive") or "damage" not in material.get_fields():
            return
        damage = material.extract("damage")
        if np.any(np.asarray(getattr(damage, "components", damage)) > 0):
            warnings.warn(
                "This Material is cracked (field damage). Without Damageable the crack is "
                "not felt, and the history that grows it is not carried on. Wrap the "
                "constitutive model in Damageable, or remove the field."
            )

    def _check_starting_temperature(self, remembered):
        """A jump in temperature happens in the first load step however short it is, so
        no step length can bring the error of it down."""
        history = self.temperature_history
        if history is None or remembered is None:
            return
        start = history.temperature(self.start_time).components
        if np.max(np.abs(start - remembered.components)) > 1.0:
            raise ValueError(
                "the temperature_history starts away from the temperature that the "
                "Material remembers, and with stress_error_tolerance that jump can't be "
                "split into steps. Begin the history where the last run ended."
            )

    def plan(self, time, time_increment):
        """The length of the next try. It doesn't pass a time of the temperature history
        if the constitutive model depends on temperature, so that no peak is missed. With
        stress_error_tolerance, it is also shortened until the load is close to linear
        across it."""
        history = self.temperature_history
        if history is not None and getattr(
            self._constitutive_model, "depends_on_temperature", False
        ):
            later = np.asarray(history.times)
            later = later[later > time + 1.0e-9 * max(abs(time), 1.0e-12)]
            if later.size:
                time_increment = min(time_increment, later.min() - time)
        control = self._control
        if control is None or not control.starting_a_step:
            return time_increment
        fluctuation = self._guess_fluctuation(time_increment)
        fitted = control.fit_to_load(
            self.load_schedule, self.temperature_history, time, time_increment
        )
        self._fluctuation = fluctuation * fitted / time_increment
        self._time_increment = None
        self._accepted = True
        kept = self._kept
        control.save(
            dict(
                time=time,
                kept=kept,
                bent=self._bent,
                fluctuation=self._fluctuation,
                old_stress=kept["stress"],
                old_strain=kept["strain"],
                old_thermal_strain=self._free_strain(
                    kept["thermal_strain"], kept["eigenstrain"]
                ),
            ),
            fitted,
        )
        return fitted

    def judge(self, converged, time, time_increment):
        """With stress_error_tolerance, whether to keep a try, and the time and the
        length of the next one. None otherwise."""
        if self._control is None:
            return None
        keep, next_increment = self._control.judge(
            converged,
            time_increment,
            time,
            self._stress,
            self._strain,
            self._free_strain(self._thermal_strain, self._eigenstrain),
        )
        if not keep:
            saved = self._control.restore()
            time = saved["time"]
            self._kept = saved["kept"]
            self._bent = saved["bent"]
            self._tangent = self._kept["tangent"].copy()
            self._fluctuation = saved["fluctuation"]
            self._time_increment = self._control.step
            self._accepted = True
        return keep, time, next_increment

    def _guess_fluctuation(self, time_increment):
        """The first guess of the fluctuation strains for a try of this length."""
        if self._time_increment is None:
            return self._fluctuation
        if self._accepted:
            return self._fluctuation * time_increment / self._time_increment
        # Retry without the corrections of the failed try
        return self._first_fluctuation * (time_increment / self._time_increment)

    def begin_step(self, time, time_increment, fields):
        kept = self._kept
        model = self._constitutive_model
        if hasattr(model, "begin_step"):
            model.begin_step()
        self._logger.info(f"New increment: time {time} + {time_increment}")
        self._harden_by_bending(time_increment)
        strain_increment = self.load_schedule.strain_increment(time, time_increment)
        stress_increment = self.load_schedule.stress_increment(time, time_increment)
        self._mean_applied_stress = self.load_schedule.stress(time, time_increment)

        # Check for load path change to reset initial guess for fluctuation strains
        fluctuation = self._guess_fluctuation(time_increment)
        max_strain_increment_idx = np.argmax(np.abs(strain_increment.components))
        max_strain_increment = strain_increment.components[max_strain_increment_idx]
        if max_strain_increment * kept["max_strain_increment"] < 0.0:
            fluctuation = Order2SymmetricTensor.zero().repeat(self._num_points)
        self._fluctuation = self._first_fluctuation = fluctuation
        strain = kept["strain"] + strain_increment + fluctuation
        # A correction larger than this means the iteration has blown up. It is
        # 100% strain, unless the load step itself is as large as that
        self._largest_correction = max(
            1.0, 100 * self._get_point_norm(strain - kept["strain"])
        )

        # Stress and thermal strain increments
        if not np.all(stress_increment.components < 1.0e-14):
            # A first guess at the strain that the stress increment causes. It is
            # left out if there is too little stiffness to make it
            try:
                # The iterations cannot correct strain-controlled components of the mean
                estimate = self.load_schedule.stress_projector @ (
                    self._tangent.mean().inv @ stress_increment
                )
                if np.linalg.norm(estimate.components) <= self._largest_correction:
                    strain += estimate
            except np.linalg.LinAlgError:
                pass
        self._strain = strain
        self._thermal_strain = kept["thermal_strain"]
        # The temperature that goes with the thermal strain that was kept
        self._temperature = kept["temperature"]
        if self.temperature_history is not None:
            if "temperature" in fields:
                raise ValueError(
                    "give the temperature as a history or as a model, not both"
                )
            # The change is from the temperature that the metal has, which may be that
            # of an earlier simulation, to that of the history at the end of the step
            start = self._temperature
            if start is None:
                start = self.temperature_history.temperature(time)
            self._temperature = self.temperature_history.temperature(
                time + time_increment
            )
            # Models with properties that depend on temperature need it itself
            if hasattr(model, "set_temperature"):
                model.set_temperature(self._temperature)
            self._thermal_strain = self._thermal_strain + self._thermal_increment(
                self._temperature - start
            )
        else:
            if self._temperature is None:
                self._temperature = fields.get("temperature")
            self._start_temperature = self._temperature
            if self._temperature is not None and hasattr(model, "set_temperature"):
                model.set_temperature(self._temperature)
        # At the end of the step, with the fields as they were at its start
        self._time = time + time_increment
        self._eigenstrain = kept["eigenstrain"]
        if self.eigenstrain is not None:
            self._eigenstrain = self._get_eigenstrain(self._prepare(fields))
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
            if hasattr(model, "set_temperature"):
                model.set_temperature(temperature)
            self._thermal_strain = self._kept["thermal_strain"] + (
                self._thermal_increment(temperature - self._start_temperature)
            )
        # Whether the stress-free strain changed, so that the stress has to be found again
        moved = heated
        if self.eigenstrain is not None:
            eigenstrain = self._get_eigenstrain(self._prepare(fields))
            if not np.array_equal(eigenstrain.components, self._eigenstrain.components):
                self._eigenstrain = eigenstrain
                moved = True
        received = model.receive(fields) if hasattr(model, "receive") else None

        # The first turn only predicts
        if not self._evaluated:
            self._logger.debug("global iteration 1")
            if not self._evaluate():
                return None
            self._evaluated = True
            self._check_equilibrium()
            # A stress out of balance is far from that of an eigenstrain, and the
            # force that a field feels from it farther still: solve before sending it
            if self.eigenstrain is not None and not self._improve():
                return None
            return self._send(), False

        if moved:
            if not self._evaluate():
                return None
            self._check_equilibrium()
        elif received is not None:
            stress, tangent = received
            self._stress, self._tangent = stress * self._solid, tangent * self._solid
            self._check_equilibrium()
        # Wait for the other fields to settle only while they change the stress. A
        # solution that holds is not solved again for a field that it doesn't use
        changed = moved or received is not None
        if self._solves > 0 and (settled or not changed) and self._holds():
            return self._send(), True
        # With fields that are solved along with the stress, such as damage, a step
        # takes many more iterations, and Coupled limits the turns
        if (
            self._solves == 100
            and self.eigenstrain is None
            and not hasattr(model, "receive")
        ):
            self._logger.info("Too many iterations in macroloading loop")
            return None
        if not self._improve():
            return None
        return self._send(), False

    def _keep_distortion(self, time_increment, rate=None):
        """
        Keep the plastic distortion of a load step and how fast it changes, for a
        constitutive model that wants to know how much its lattice is bent. Any model
        takes part that gives plastic_distortion(), an Order2Tensor at each point (or
        None), and takes harden_by_bending(bending), the norm of Nye's tensor at each
        point. It may give dislocation_spacing(), the shortest distance that bending
        means anything over, for all points or for each. Wrappers name the model
        inside them in "wrapped". Without a time_increment, the distortion and the
        rate are what an earlier run left.
        """
        model = unwrap(self._constitutive_model)
        distortion = getattr(model, "plastic_distortion", lambda: None)()
        if distortion is None:
            return
        if time_increment is not None:
            before = distortion * 0.0 if self._bent is None else self._bent[0]
            rate = (distortion - before) * (1.0 / time_increment)
        elif rate is None:
            rate = distortion * 0.0
        self._bent = distortion, rate
        self._harden_by_bending(0.0)

    def _harden_by_bending(self, time_increment):
        """
        Harden by the bending expected this long after the last load step that was kept,
        going on as it did during that step. Looking ahead makes the error second order
        in the time increment; using the bending as it was is first order, and much too
        soft where bending is strong.
        """
        if self._bent is None:
            return
        distortion, rate = self._bent
        model = unwrap(self._constitutive_model)
        empty = self._no_stiffness
        # Liquid has no lattice to bend, or to bend against
        new_material = getattr(self._constitutive_model, "new_material", None)
        if new_material is not None and self._temperature is not None:
            empty = empty | new_material()
        bending = lattice_bending(
            distortion + rate * time_increment,
            self._dimensions,
            self._spacing,
            getattr(model, "dislocation_spacing", lambda: 0.0)(),
            empty,
        )
        model.harden_by_bending(bending)

    def accept(self):
        model = self._constitutive_model
        model.update_state_variables()
        # New metal, such as what froze, has the state of new material and no stress in
        # the shape it has now
        birth_strain = self._kept["birth_strain"]
        if hasattr(model, "new_material"):
            new = model.new_material()
            if np.any(new):
                forget(model, new)
                self._melted |= new
                birth_strain = birth_strain.copy()
                shape = (
                    self._strain
                    - self._free_strain(self._thermal_strain, self._eigenstrain)
                ).components
                birth_strain.components[new] = shape[new]
        self._keep_distortion(self._time_increment)
        self._kept = dict(
            birth_strain=birth_strain,
            stress=self._stress.copy(),
            strain=self._strain.copy(),
            thermal_strain=self._thermal_strain.copy(),
            eigenstrain=self._eigenstrain,
            temperature=self._temperature,
            tangent=self._tangent.copy(),
            max_strain_increment=self._max_strain_increment,
            summed_von_mises_stress=self._kept["summed_von_mises_stress"]
            + self._mean_von_mises_stress,
            steps=self._kept["steps"] + 1,
        )
        self._accepted = True
        # A step may grow after one whose local solves were all easy
        easy = getattr(self._constitutive_model, "easy_iterations", 10)
        return 2.0 if np.max(self._constitutive_iterations) <= easy else 1.0

    def finish(self, material):
        """The Material with what later simulations need, if it remembers."""
        material = heal(material, self._melted)  # a crack that froze is closed
        if _DISTORTION_RATE in material.get_fields():
            material = material.remove_field(_DISTORTION_RATE)
        if self._memory is None:
            return material
        if self._bent is not None:
            # A later run looks ahead from it, as this one would have
            material = material.create_fields({_DISTORTION_RATE: self._bent[1]})
        identities, orientations, solid = self._memory
        temperature = self._kept["temperature"]
        model = self._constitutive_model
        if temperature is not None and hasattr(model, "solid_temperature"):
            temperature = model.solid_temperature(temperature)
        # Metal that fills an empty point later has no stress in its present shape
        empty = self._empty
        return write_memory(
            material,
            self._constitutive_model,
            identities,
            orientations,
            solid,
            self._strain,
            self._stress,
            self._thermal_strain,
            self._kept["birth_strain"] * (1.0 - empty)
            + (
                self._strain
                - self._free_strain(self._thermal_strain, self._eigenstrain)
            )
            * empty,
            temperature,
            self._eigenstrain,
        )

    def outputs(self, output_variables, final):
        model = self._constitutive_model
        if final:
            outputs = model.postprocess(output_variables)
        else:
            outputs = model.generate_outputs(output_variables)
        outputs.update({"stress": self._stress, "strain": self._strain})
        if self.temperature_history is not None or self._temperature is not None:
            outputs.update({"thermal_strain": self._thermal_strain})
        if self._eigenstrain is not None:
            outputs.update({"eigenstrain": self._eigenstrain})
        return outputs

    def driving_force(self, fields, name):
        """
        The force of the stress on the field name, through the eigenstrain:
        stress : d eigenstrain / d name at each point, with the stress in the metal. It
        is the work that the stress does per volume, per unit of the field. For a
        solute, the potential of FieldModel is -driving_force / kT; for a phase field,
        it adds to the source. The eigenstrain function is differenced, so there is no
        derivative to write.

        The stress is the one expected for these fields: that of the solver, less half
        of the tangent times what the eigenstrain has changed by since. That changes
        nothing once Coupled has converged. A point is held by its neighbours somewhere
        between not at all and fully, and half way lets the turns converge however
        strongly the stress and the field depend on each other.

        Use it in the functions of models that run with this solver in Coupled.

        Parameters
        ----------
        fields : dict
            The fields, as such a function gets them.
        name : str
            Label of the field.

        Returns
        -------
        Scalar
            One value for each point.
        """
        if not callable(self.eigenstrain):
            raise ValueError(
                "driving_force needs an eigenstrain that is a function of the fields"
            )
        if self._of_material is None:
            raise ValueError("driving_force is for use while the solver runs")
        values = fields[name]
        values = np.asarray(getattr(values, "components", values), dtype=float)
        # The other fields as the solver has them, and this one nudged either way
        prepared = self._prepare(fields)
        # Longer than best for accuracy, because what rounding leaves of the rate
        # changes from call to call, and the turns would never agree
        step = 1.0e-4 * (np.abs(values).max() or 1.0)
        higher, lower = (
            self._get_eigenstrain(
                {**prepared, name: Scalar(values + s, "p")}, check=False
            )
            for s in (step, -step)
        )
        now = self._get_eigenstrain(prepared)
        # At the edge of where the function has values, such as sqrt at 0: one side
        sides = [np.isfinite(e.components).all(axis=1) for e in (higher, lower)]
        width = step * (sides[0].astype(float) + sides[1])
        if not np.all(width > 0):
            raise ValueError(f"the eigenstrain can't be differenced in {name!r}")
        higher, lower = (
            np.where(side[:, np.newaxis], e.components, now.components)
            for side, e in zip(sides, (higher, lower))
        )
        rate = Order2SymmetricTensor((higher - lower) / width[:, np.newaxis], "p")
        # Without this, each turn answers the stress of the turn before it, and the
        # turns grow apart where the fields depend strongly on each other. A point
        # held by all, none or some of its neighbours: half is never too far from it
        change = now - self._eigenstrain
        stress = fields["stress"] - self._tangent @ (0.5 * change)
        return (stress / (self._solid + self._empty)) * rate

    def _prepare(self, fields):
        """The fields that the eigenstrain function gets."""
        # The stress and strain of the models answer the eigenstrain itself, so it
        # can't be a function of them: those of this run are not given
        fields = _EigenstrainFields(
            {
                name: value
                for name, value in {**self._of_material, **fields}.items()
                if name not in ("stress", "strain")
            }
        )
        fields["time"] = self._time
        # That of a temperature_history is not among the fields of the models
        if self._temperature is not None:
            fields["temperature"] = self._temperature
        return fields

    def _get_eigenstrain(self, fields, check=True):
        """The eigenstrain of each point in the sample's axes, from prepared fields."""
        given = self.eigenstrain
        model = self._constitutive_model
        if callable(given):
            # Metal changes its shape only as a solid: see Meltable
            if "temperature" in fields and hasattr(model, "solid_temperature"):
                temperature = fields["temperature"]
                if not isinstance(temperature, Scalar):
                    temperature = Scalar(temperature, "p")
                fields = _EigenstrainFields(fields)
                fields["temperature"] = model.solid_temperature(temperature)
            value = given(fields)
        elif not isinstance(given, str):
            value = given
        elif given in self._of_material or given in fields:
            # A label may name what an earlier run left, such as its strain
            value = fields.get(given, self._of_material.get(given))
        else:
            raise KeyError(f"eigenstrain: the Material has no field {given!r}")
        if not isinstance(value, Order2SymmetricTensor):
            raise TypeError(
                "eigenstrain must be an Order2SymmetricTensor, a function that returns "
                f"one or the label of such a field, not {type(value).__name__}"
            )
        finite = np.isfinite(value.components).all(axis=-1)
        if not np.all(finite):
            if check:
                raise ValueError("the eigenstrain is not finite at some points")
            # Rotating needs numbers: zero there for now
            components = np.where(finite[..., np.newaxis], value.components, 0.0)
            value = Order2SymmetricTensor(components, value.dims_str)
        if not isinstance(given, str):
            value = value.rotate(self._orientations)
        if "p" not in value.dims_str:
            value = value.repeat(self._num_points)
        if not np.all(finite):
            value.components[~np.broadcast_to(finite, self._num_points)] = np.nan
        return value

    def _thermal_increment(self, temperature_increment):
        """The change of the thermal strain for a change of temperature."""
        model = self._constitutive_model
        # With an eigenstrain, temperature may act through that alone
        if self.eigenstrain is not None and not getattr(
            model, "has_thermal_expansion", True
        ):
            return Order2SymmetricTensor.zero().repeat(self._num_points)
        return model.calculate_thermal_strain(temperature_increment)

    @staticmethod
    def _free_strain(thermal_strain, eigenstrain):
        """The whole stress-free strain."""
        if eigenstrain is None:
            return thermal_strain
        return thermal_strain + eigenstrain

    def _send(self):
        fields = {"stress": self._stress, "strain": self._strain}
        model = self._constitutive_model
        if hasattr(model, "send"):
            fields.update(model.send())
        return fields

    def _evaluate(self):
        """Stress and tangent at the strain as it is. False if the model failed."""
        # Stresses are averages over each point, but the constitutive model needs the
        # stress in its solid. The strain of an empty point has no meaning, so use zero.
        stress, tangent, iterations = (
            self._constitutive_model.calculate_stress_and_tangent(
                (
                    self._strain
                    - self._free_strain(self._thermal_strain, self._eigenstrain)
                    - self._kept["birth_strain"]
                )
                * (1.0 - self._empty),
                self._guess_stress / (self._solid + self._empty),
                self._time_increment,
            )
        )
        if not iterations:
            self._tangent = self._kept["tangent"].copy()
            return False
        self._stress, self._tangent = stress * self._solid, tangent * self._solid
        self._guess_stress = self._stress.copy()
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
        if self.eigenstrain is not None:
            # Misfit can stress every point and leave no mean stress at all, which
            # would ask for a balance finer than rounding
            stress_normalizer = max(
                stress_normalizer, self._get_point_norm(self._stress)
            )
        self._equilibrium_error = np.max(np.abs(self._residual)) / stress_normalizer
        self._logger.debug(f"equilibrium error: {self._equilibrium_error}")

    def _improve(self):
        """One solve for the fluctuation strains. False if it failed."""
        old_equilibrium_error = np.max(
            [self._equilibrium_error, self._global_tolerance]
        )
        # A loose linear solve is made good by the iterations that follow, so
        # solve no tighter than what is left of the equilibrium error needs.
        # None may follow in the first time step or with a global tolerance
        # looser than the default, and a linear tolerance tighter than the
        # default asks for accuracy: then it is used as given
        tolerance = self._linear_solver_tolerance
        if (
            self._kept["steps"] > 0
            and self._global_tolerance <= 1.0e-3
            and tolerance >= 1.0e-5
        ):
            tolerance = np.clip(
                0.1 * self._global_tolerance / old_equilibrium_error,
                tolerance,
                max(tolerance, 1.0e-3),
            )
        if self._solves > 0:
            self._logger.debug(f"global iteration {self._solves + 1}")

        # Solve A * x = b for fluctuation strains
        softened = getattr(self._constitutive_model, "softened", False)
        correction = None
        if softened and self._G_type == "staggered":
            if self._preconditioned_solver is None:
                self._preconditioned_solver = GreenJacobiSolver(
                    self._get_strain_operator(self._frequencies()),
                    self._dimensions,
                    self.load_schedule.stress_basis,
                )
            try:
                # A loose solve is enough, since the fields change after it
                correction = self._preconditioned_solver.solve(
                    self._tangent,
                    self._mean_applied_stress - self._stress,
                    max(tolerance, 0.1),
                )
            except (RuntimeError, np.linalg.LinAlgError):
                # Singular if no point has any stiffness, such as when all have melted
                self._logger.info("Falling back on the standard linear solver")
        if correction is None:
            correction = self._get_fluctuation_strain(
                self._tangent,
                self._num_points * 6,
                self._residual,
                tolerance,
                self._get_rounding_error(self._stress, self._stiffness, self._strain),
            )
        # Perfect plasticity can leave almost no stiffness against some strain
        # field, and then the correction is enormous. The iteration does not
        # come back from there, or "converges" to a wrong answer, so take a
        # shorter step instead. "not <=" also catches NaN
        if not self._get_point_norm(correction) <= self._largest_correction:
            self._logger.info("Runaway correction in macroloading loop")
            self._tangent = self._kept["tangent"].copy()
            return False
        strain, fluctuation = self._strain, self._fluctuation
        stress, guess, tangent = self._stress, self._guess_stress, self._tangent

        def evaluate(fraction):
            step = fraction * correction
            self._strain = strain + step
            self._fluctuation = fluctuation + step
            # Start the constitutive model near the stress this strain leads to
            self._guess_stress = guess + tangent @ step
            return self._evaluate()

        if not self._line_search(evaluate, stress, correction):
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

    def _line_search(self, evaluate, stress, correction):
        """Take the whole Newton correction, or less of it if it overshoots.

        A time step of associative plasticity minimizes a convex energy. Its slope
        along the correction is the sum over points of (stress - applied stress) :
        correction, negative at the start. If it is clearly positive at the end, the
        correction has passed the minimum, which can repeat without end where
        plastic points meet points without stiffness. Then the fraction of the
        correction with nearly zero slope is found by the method of false position.

        False if the constitutive model failed.
        """

        def slope(stress):
            excess = stress - self._mean_applied_stress
            return np.sum(excess.components * correction.components)

        if not evaluate(1.0):
            return False
        start, end = slope(stress), slope(self._stress)
        if start >= 0.0 or end <= -0.2 * start:
            return True
        low, slope_low, high, slope_high = 0.0, start, 1.0, end
        for _ in range(12):
            root = low - slope_low * (high - low) / (slope_high - slope_low)
            margin = 0.1 * (high - low)
            fraction = np.clip(root, low + margin, high - margin)
            if not evaluate(fraction):
                return False
            middle = slope(self._stress)
            if abs(middle) <= -0.2 * start:
                break
            if middle > 0.0:
                high, slope_high = fraction, middle
            else:
                low, slope_low = fraction, middle
        return True

    def _holds(self):
        # The linear solver leaves a residual that is only rounding error as it is,
        # so it counts as balanced, however tight the tolerance is
        balanced = self._equilibrium_error < self._global_tolerance or np.linalg.norm(
            self._residual
        ) <= self._get_rounding_error(self._stress, self._stiffness, self._strain)
        tolerance = self._strain_correction_tolerance
        return balanced and (
            self._strain_error < tolerance
            or self._projected_strain_error < tolerance
            or self._kept["steps"] == 0
            or self._equilibrium_error < 1e-8
        )

    def _get_point_norm(self, tensor):
        # Root mean square over the points of the norm at each point
        return np.linalg.norm(tensor.components) / np.sqrt(self._num_points)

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
            B = self._get_strain_operator(k)
            B_star = np.einsum("pij -> pji", np.conj(B), optimize=True)
            tensor = np.einsum("pij, pjk -> pik", B_star, B, optimize=True)
            tensor_inv = np.zeros_like(tensor)
            tensor_inv[1:, :, :] = np.linalg.inv(tensor[1:, :, :])
            tensor = np.einsum(
                "pij, pjk, pkl -> pil", B, tensor_inv, B_star, optimize=True
            ).reshape(*freq_points, 6, 6)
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
        # At zero frequency, the average: only its stress can be out of balance
        tensor[0] = self.load_schedule.stress_projector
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
