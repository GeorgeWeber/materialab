"""Stress in a whole part on a coarse grid, and in small regions of it with grains."""

import warnings

import numpy as np

from materialite.material import Material
from materialite.models import Model
from materialite.models.small_strain_fft import LoadSchedule, SmallStrainFFT
from materialite.part import _check_inside
from materialite.tensor import (
    Order2SymmetricTensor,
    Orientation,
    Scalar,
)


class ShapeStress(Model):
    """
    Calculate the average stress and strain in a part on a coarse grid.

    Grains are not resolved. The constitutive model describes how the metal deforms on
    average. Points on the surface of the part are partly solid: their stiffness is
    multiplied by the fraction of their volume that is inside the part.

    Parameters
    ----------
    shape : Mesh, Feature, or callable
        Shape of the part, such as ``part.shape``.
    constitutive_model : constitutive model
        Average behavior of the metal, such as an isotropic Elastic or
        IsotropicElasticPlastic. It is given only the points with metal, so a
        Multiphase model does not work here.
    load_schedule : LoadSchedule, optional
        Average stress and strain of the whole box, including its empty points. The
        default is zero average stress, for a part that is loaded only by pressure.
    pressure : float or callable, default 0.0
        Pressure in the cavity. A number is reached at `end_time` at a constant rate. A
        function takes the time and returns the pressure.
    cavity : Mesh, Feature, or callable, optional
        Volume that holds the pressure. Where it overlaps the shape, the shape counts.
    num_subpoints : int, default 4
        Points along x, y, and z at which each grid point is checked, to find the
        fraction of it that is solid.
    **options
        Other parameters of SmallStrainFFT, such as `end_time` and
        `initial_time_increment`.

    Notes
    -----
    The box repeats in all directions, as always in SmallStrainFFT. Leave at least one
    empty point beside each free surface, and none where the part continues.

    ``run`` takes a Material with the coarse grid, and options of ``SmallStrainFFT.run``.
    It adds the fields "solid" (solid fraction), "strain", and "stress". The stress is
    that in the metal, and zero in points without metal.

    The calculation always starts from undeformed metal. It cannot continue from an
    earlier one, choose its own load steps, or include a temperature history.
    """

    def __init__(
        self,
        shape,
        constitutive_model,
        load_schedule=None,
        pressure=0.0,
        cavity=None,
        num_subpoints=4,
        **options,
    ):
        self.shape = shape
        self.constitutive_model = constitutive_model
        self.load_schedule = _get_free() if load_schedule is None else load_schedule
        self.pressure = pressure
        self.cavity = cavity
        self.num_subpoints = num_subpoints
        self.options = _check_solver_options(self, options)

    def run(self, material, **options):
        material, options = _start_from_undeformed(self, material, options)
        solid, open_fraction = self._get_fractions(material)
        if not np.any(solid):
            raise ValueError("No point of the material is inside the shape.")
        label = options.setdefault("orientation_label", "orientation")
        orientations = Orientation.identity().repeat(material.num_points)
        if label in material.get_fields().columns:
            orientations = material.extract(label)
        box = Material(material.dimensions, spacing=material.spacing)
        given = box.get_fields().columns.union([label])
        box = box.create_fields({label: orientations})

        start = self.options.get("start_time", 0.0)
        end = self.options.get("end_time", 1.0)
        pressure = self.pressure
        if not callable(pressure):
            pressure = lambda t: self.pressure * (t - start) / (end - start)
        schedule = self.load_schedule
        offset = _get_offset(pressure(end)).components * schedule.stress_mask
        offset = Order2SymmetricTensor(offset)
        law = _PartlySolid(
            self.constitutive_model, solid, open_fraction, pressure, start, offset
        )
        schedule = LoadSchedule(
            schedule.strain_increment,
            schedule.stress_increment,
            lambda t, dt: self.load_schedule.stress(t, dt) + offset,
            schedule.stress_mask,
        )
        model = SmallStrainFFT(schedule, constitutive_model=law, **self.options)
        fields = model.run(box, **options).get_fields().drop(columns=given)
        fields = dict(fields)
        fields["stress"] = fields.pop("metal_stress")
        return material.create_fields(fields | {"solid": solid})

    def _get_fractions(self, material):
        n = self.num_subpoints
        steps = (np.arange(n) + 0.5) / n - 0.5
        points = material.extract(["x", "y", "z"])
        solid = np.zeros(len(points))
        open_fraction = np.zeros(len(points))
        for offset in np.stack(np.meshgrid(steps, steps, steps), -1).reshape(-1, 3):
            subpoints = points + offset * material.spacing
            is_solid = _check_inside(self.shape, subpoints)
            solid += is_solid
            if self.cavity is not None:
                open_fraction += _check_inside(self.cavity, subpoints) & ~is_solid
        return solid / n**3, open_fraction / n**3


class RegionStress(Model):
    """
    Calculate the stress in a region of a part, pulled the way the part pulls it.

    The region needs the fields "part_strain" and "part_stress", which
    ``Part.with_loads`` adds. They are the smooth strain and stress that the region
    would have without grains. The model calculates how the grains change them. At the
    edge of the region the grains are held by a thin elastic layer with the average
    stiffness of the region, which stands for the rest of the part.

    Parameters
    ----------
    constitutive_model : constitutive model
        Behavior of the grains. Any model that works with SmallStrainFFT works.
    times : float or array-like, default 1.0
        Time or times of "part_strain" and "part_stress": the `output_times` of the
        coarse calculation. The loads start from zero at time zero and change at a
        constant rate between these times.
    **options
        Other parameters of SmallStrainFFT, such as `initial_time_increment`.

    Notes
    -----
    ``run`` takes options of ``SmallStrainFFT.run`` and adds the fields "strain" and
    "stress", which include the smooth part.

    The calculation always starts from undeformed metal. It cannot continue from an
    earlier one, choose its own load steps, or include a temperature history.

    Points outside the part are calculated as if the metal continued there, so the
    stress in the first grain below a surface is only approximate.

    A few points near the edge of the region feel the layer. Use a border of one to two
    grains (``Part(..., border=8)``) to leave them out.

    The loads are only as good as the coarse calculation. Give it at least 10 points
    across the thinnest wall. With fewer than about three grains across the wall, or
    much plastic flow, the region is only a rough estimate.

    Examples
    --------
    >>> coarse = box.run(ShapeStress(shape, metal, pressure=10, cavity=channel))
    >>> def add_grains(material):
    ...     material = material.create_voronoi(material.num_points // 125, "grain")
    ...     material = material.assign_random_orientations("grain")
    ...     return material.run(RegionStress(Elastic(crystal_stiffness)))
    >>> part = Part(shape, 0.05, add_grains, bounds, border=8).with_loads(coarse)
    >>> regions = part.sample(20, dimensions=[16, 16, 16])
    """

    def __init__(self, constitutive_model, times=1.0, **options):
        self.constitutive_model = constitutive_model
        self.times = np.atleast_1d(np.asarray(times, dtype=float))
        if {"start_time", "end_time"} & set(options):
            raise ValueError(
                "RegionStress runs from time zero to the last of the given times, so it doesn't take start_time or end_time."
            )
        self.options = _check_solver_options(self, options)

    def run(self, material, **options):
        material, options = _start_from_undeformed(self, material, options)
        for label in ("part_strain", "part_stress"):
            if label not in material.get_fields().columns:
                raise ValueError(
                    f"The material has no field {label}. Get the region from a part with loads: part.with_loads(coarse).crop(...)."
                )
        strain = _Loads(material.extract("part_strain"), self.times)
        stress = _Loads(material.extract("part_stress"), self.times)

        # One more point on every side for the elastic layer
        layer = np.where(material.dimensions > 1, 1, 0)
        dimensions = material.dimensions + 2 * layer
        ids = np.indices(dimensions).reshape(3, -1).T
        is_region = np.all((ids >= layer) & (ids < dimensions - layer), axis=1)
        label = options.setdefault("orientation_label", "orientation")
        orientations = Orientation.identity().repeat(len(ids))
        orientations[is_region] = material.extract(label)
        box = Material(dimensions, spacing=material.spacing)
        box = box.create_fields({label: orientations})

        law = _Embedded(self.constitutive_model, strain, stress, is_region)
        zero = Order2SymmetricTensor.zero()
        model = SmallStrainFFT(
            LoadSchedule.from_constant_rates(zero, zero, np.zeros(6)),
            constitutive_model=law,
            end_time=self.times[-1],
            **self.options,
        )
        model.run(box, **options)
        if options.get("output_times") is None:
            return material.create_fields(law.outputs[-1])
        history = law.outputs[:-1]
        fields = {}
        for k, v in history[0].items():
            values = [outputs[k] for outputs in history]
            fields[k] = type(v).from_stack(values, new_dim="t", axis=len(v.dims_str))
        return material.create_fields(fields)


class _PartlySolid:
    """A constitutive model times the solid fraction, plus pressure in the rest."""

    def __init__(self, model, solid, open_fraction, pressure, start_time, offset):
        # Empty points can have any strain, so the constitutive model does not get them
        self.metal = np.flatnonzero(solid)
        self.model = model
        self.solid = Scalar(solid[self.metal], "p")
        self.num_points = len(solid)
        self.pressure = pressure
        self.pressure_stress = Order2SymmetricTensor.identity() * Scalar(
            -open_fraction, "p"
        )
        self.time = start_time
        self.offset = offset

    def initialize(self, orientations):
        tangent = self.model.initialize(orientations[self.metal])
        return self._fill(tangent * self.solid)

    def calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
        stress, tangent, iterations = self.model.calculate_stress_and_tangent(
            strain[self.metal], guess_stress[self.metal], time_increment
        )
        if not iterations:
            return None, None, iterations
        self.increment = time_increment
        self.stress = stress
        total = self.pressure_stress * self.pressure(self.time + time_increment)
        total = total + self._fill(stress * self.solid) + self.offset
        return total, self._fill(tangent * self.solid), iterations

    def update_state_variables(self):
        self.time += self.increment
        self.model.update_state_variables()

    def generate_outputs(self, output_variables=None):
        return self._get_outputs(self.model.generate_outputs(output_variables))

    def postprocess(self, output_variables=None):
        return self._get_outputs(self.model.postprocess(output_variables))

    def _get_outputs(self, outputs):
        outputs = {k: self._fill(v) for k, v in outputs.items()}
        return outputs | {"metal_stress": self._fill(self.stress)}

    def _fill(self, tensor):
        values = np.zeros((self.num_points, *tensor.components.shape[1:]))
        values[self.metal] = tensor.components
        return type(tensor)(values, tensor.dims_str)


class _Embedded:
    """
    A constitutive model for the difference from a smooth solution.

    The smooth stress is in equilibrium already, so the solver only has to find the
    strain that the grains add to the smooth strain.
    """

    def __init__(self, model, strain, stress, is_region):
        self.model = model
        self.strain = strain
        self.stress = stress
        self.region = np.flatnonzero(is_region)
        self.num_points = len(is_region)
        self.offset = _get_offset(stress.get_size())
        self.time = 0.0
        self.outputs = []

    def initialize(self, orientations):
        tangent = self.model.initialize(orientations[self.region])
        self.layer = tangent.mean("p").repeat(self.num_points)
        return self._fill(self.layer, tangent)

    def calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
        time = self.time + time_increment
        smooth_stress = self.stress.interpolate(time)
        total_strain = strain[self.region] + self.strain.interpolate(time)
        guess = smooth_stress
        if np.any(guess_stress.components):
            guess = guess + guess_stress[self.region] - self.offset
        stress, tangent, iterations = self.model.calculate_stress_and_tangent(
            total_strain, guess, time_increment
        )
        if not iterations:
            return None, None, iterations
        self.increment = time_increment
        self.result = {"stress": stress, "strain": total_strain}
        added_stress = self._fill(self.layer @ strain, stress - smooth_stress)
        return added_stress + self.offset, self._fill(self.layer, tangent), iterations

    def update_state_variables(self):
        self.time += self.increment
        self.model.update_state_variables()

    def generate_outputs(self, output_variables=None):
        outputs = self.model.generate_outputs(output_variables)
        self.outputs.append(outputs | self.result)
        return {}

    def postprocess(self, output_variables=None):
        outputs = self.model.postprocess(output_variables)
        self.outputs.append(outputs | self.result)
        return {}

    def _fill(self, values, region_values):
        values = values.copy()
        values[self.region] = region_values
        return values


class _Loads:
    """A tensor at every point that changes linearly between the given times."""

    def __init__(self, tensors, times):
        values = tensors.components
        values = values[:, np.newaxis] if values.ndim == 2 else values
        if values.shape[1] != len(times):
            raise ValueError(
                f"The loads of the part have {values.shape[1]} times, but {len(times)} times were given."
            )
        self.times = np.append(0.0, times)
        self.values = np.concatenate([np.zeros_like(values[:, :1]), values], axis=1)

    def interpolate(self, time):
        i = np.clip(np.searchsorted(self.times, time), 1, len(self.times) - 1)
        start, end = self.times[i - 1], self.times[i]
        weight = (time - start) / (end - start)
        values = self.values[:, i - 1] * (1 - weight) + self.values[:, i] * weight
        return Order2SymmetricTensor(values, "p")

    def get_size(self):
        """Largest root-mean-square von Mises value over time."""
        norms = Order2SymmetricTensor(self.values, "pt").dev.norm.components
        return np.sqrt(1.5 * np.mean(norms**2, axis=0).max())


def _check_solver_options(model, options):
    if options.get("temperature_history") is not None:
        raise ValueError(
            f"{type(model).__name__} cannot use a temperature_history yet."
        )
    return options


def _start_from_undeformed(model, material, options):
    """Refuse what would need an earlier state, and drop it if the user agrees."""
    name = type(model).__name__
    options = dict(options)
    keep_history = options.pop("keep_history", None)
    if keep_history or options.pop("changed_crystals", None) is not None:
        raise ValueError(
            f"{name} cannot continue from an earlier simulation or save a history for a later one. It always starts from undeformed metal."
        )
    if options.pop("stress_error_tolerance", None) is not None:
        raise ValueError(
            f"{name} cannot choose its load steps from a stress_error_tolerance yet. Set initial_time_increment and max_time_increment instead, and repeat with half the step to see the error."
        )
    if options.pop("postprocessor", None) is not None:
        raise ValueError(
            f"{name} cannot use a postprocessor. Use output_times and output_variables, and process the fields of the result."
        )
    fields = material.get_fields().columns
    history = [label for label in fields if label.startswith("history_")]
    if keep_history is False:
        for label in history:
            material = material.remove_field(label)
    elif history:
        raise ValueError(
            f"This material has the history of an earlier simulation (the fields {history}), but {name} always starts from undeformed metal. To drop the history and start over, use keep_history=False."
        )
    elif "strain" in fields:
        warnings.warn(
            f"This material already has strains. {name} starts from undeformed metal and replaces them. To hide this warning, use keep_history=False."
        )
    return material, options


def _get_offset(size):
    # SmallStrainFFT judges convergence relative to the average stress. That is zero in
    # a part under pressure alone, and for the stress that the grains add. A constant
    # stress has no effect on equilibrium, so add one with a sensible size.
    size = size / np.sqrt(3.0)
    return Order2SymmetricTensor([size, -size, 0, 0, 0, 0])


def _get_free():
    zero = Order2SymmetricTensor.zero()
    return LoadSchedule.from_constant_rates(zero, zero, np.ones(6))
