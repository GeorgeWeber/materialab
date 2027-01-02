import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
    SlipSystem,
)
from materialite.models import Coupled, Damage, FieldModel, forget
from materialite.models.small_strain_fft import (
    Damageable,
    Elastic,
    ElasticViscoplastic,
    LoadSchedule,
    Meltable,
    Multiphase,
    SmallStrainFFT,
    TemperatureHistory,
    voce,
)

E, NU = 200000.0, 0.3
STIFFNESS = Order4SymmetricTensor.from_isotropic_constants(E, E / (2 * (1 + NU)))
CUBIC = Order4SymmetricTensor.from_cubic_constants(243300, 156700, 117800)
IDENTITY = Order2SymmetricTensor.identity()
EXPANSION = Order2SymmetricTensor(np.array([1.0e-5, 1.4e-5, 2.2e-5, 0, 0, 0]))
FREE = LoadSchedule.from_constant_rates(
    Order2SymmetricTensor.zero(), Order2SymmetricTensor.zero(), np.ones(6)
)
PULL = LoadSchedule.from_constant_uniaxial_strain_rate(magnitude=0.002, direction="x")
TIGHT = dict(
    global_tolerance=1.0e-8,
    strain_correction_tolerance=1.0e-8,
    linear_solver_tolerance=1.0e-11,
)


def polycrystal(dimensions=(4, 4, 4), num_grains=5):
    rng = np.random.default_rng(3)
    material = (
        Material(dimensions=list(dimensions), spacing=[1 / dimensions[0]] * 3)
        .create_voronoi(num_grains, label="grain", rng=rng)
        .assign_random_orientations(region_label="grain", rng=rng)
    )
    half = Scalar(1.0 * (material.extract("x") < 0.5), "p")
    return material.create_fields({"c": half})


def crystal(expansion=None):
    return ElasticViscoplastic(
        stiffness=CUBIC,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=143.0,
        hardening_function=voce,
        hardening_properties={"tau_1": 50.0, "theta_0": 1450.0, "theta_1": 95.0},
        thermal_expansion_coefficients=expansion,
    )


def swelling(fields):
    return 0.004 * fields["c"] * IDENTITY


def ramp(fields):
    return fields["time"] * swelling(fields)


def stress(material):
    return material.extract("stress").components


def test_a_misfit_has_the_exact_volume_change_at_every_point():
    material = Material(dimensions=[16, 16, 1], spacing=[1 / 16] * 3)
    x, y = material.extract("x"), material.extract("y")
    inside = 1.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.1)
    material = material.create_uniform_field(
        "orientation", Orientation.identity()
    ).create_fields({"inside": Scalar(inside, "p")})
    result = material.run(
        SmallStrainFFT(
            FREE,
            constitutive_model=Elastic(STIFFNESS),
            eigenstrain=lambda fields: 0.01 * fields["inside"] * IDENTITY,
        ),
        **TIGHT,
    )
    # For an isotropic body on a periodic grid without mean stress
    free = 0.01 * inside
    exact = (1 + NU) / (1 - NU) * (free - free.mean()) + 3 * free.mean()
    assert_allclose(result.extract("strain").trace.components, exact, atol=1.0e-10)
    assert_allclose(stress(result).mean(axis=0), 0.0, atol=1.0e-6)


def test_it_reproduces_thermal_expansion():
    material = polycrystal()
    n = material.num_points
    rise = np.random.default_rng(0).uniform(100.0, 600.0, n)
    temperatures = np.stack([np.full(n, 300.0), 300.0 + rise], axis=1)
    history = TemperatureHistory(Scalar(temperatures, "pt"), times=[0.0, 1.0])

    def thermal(fields):
        return (fields["temperature"] - 300.0) * EXPANSION

    results = [
        material.run(
            SmallStrainFFT(
                PULL,
                constitutive_model=crystal(expansion),
                temperature_history=history,
                initial_time_increment=0.25,
                eigenstrain=eigenstrain,
            )
        )
        for expansion, eigenstrain in [(EXPANSION, None), (None, thermal)]
    ]
    # The same to the tolerance of the solver, on stresses of hundreds
    assert_allclose(stress(results[1]), stress(results[0]), atol=0.01)
    assert_allclose(
        results[1].extract("eigenstrain").components,
        results[0].extract("thermal_strain").components,
        atol=1.0e-15,
    )


def test_a_tensor_is_of_the_crystal_and_a_label_of_the_sample():
    material = polycrystal()
    orientations = material.extract("orientation")
    result = material.run(
        SmallStrainFFT(
            FREE, constitutive_model=Elastic(CUBIC), eigenstrain=0.1 * EXPANSION
        )
    )
    assert_allclose(
        result.extract("eigenstrain").components,
        (0.1 * EXPANSION).rotate(orientations).components,
    )
    given = (
        swelling({"c": material.extract("c")})
        + Scalar(material.extract("y"), "p") * EXPANSION
    )
    material = material.create_fields({"misfit": given})
    result = material.run(
        SmallStrainFFT(FREE, constitutive_model=Elastic(CUBIC), eigenstrain="misfit")
    )
    assert_allclose(result.extract("eigenstrain").components, given.components)


def test_every_phase_and_pores():
    material = polycrystal()
    phase = 1 + (material.extract("y") < 0.5).astype(int)
    solid = np.ones(material.num_points)
    solid[:5] = 0.0
    material = material.create_fields({"phase": phase, "solid": solid})
    model = Multiphase.from_material(
        material, "phase", [1, 2], [Elastic(CUBIC), Elastic(STIFFNESS)]
    )
    solver = SmallStrainFFT(FREE, constitutive_model=model, eigenstrain=swelling)
    result = material.run(solver, **TIGHT)
    # What a pore would swell makes no difference
    filled = Scalar(np.where(solid > 0, material.extract("c").components, 7.0), "p")
    other = material.create_fields({"c": filled}).run(solver, **TIGHT)
    assert np.abs(stress(result)).max() > 100.0
    assert_allclose(stress(other), stress(result), atol=1.0e-5)
    assert np.all(stress(result)[:5] == 0.0)


def solver(eigenstrain, start, end, load=PULL):
    return SmallStrainFFT(
        load,
        constitutive_model=crystal(),
        eigenstrain=eigenstrain,
        start_time=start,
        end_time=end,
        initial_time_increment=0.25,
    )


def test_two_runs_are_one_and_the_eigenstrain_stays_in_the_metal():
    material = polycrystal()
    whole = material.run(solver(ramp, 0.0, 1.0), **TIGHT)
    first = material.run(solver(ramp, 0.0, 0.5), remember=True, **TIGHT)
    second = first.run(solver(ramp, 0.5, 1.0), **TIGHT)
    assert_allclose(stress(second), stress(whole), rtol=1.0e-5, atol=1.0e-3)

    first = material.run(solver(swelling, 0.0, 0.5), remember=True, **TIGHT)
    with_function = first.run(solver(swelling, 0.5, 1.0), remember=True, **TIGHT)
    without = first.run(solver(None, 0.5, 1.0), remember=True, **TIGHT)
    assert_allclose(stress(without), stress(with_function), atol=1.0e-6)
    assert_allclose(
        without.extract("eigenstrain").components,
        first.extract("eigenstrain").components,
    )
    # New material is free of stress in the shape that it has, eigenstrain and all
    new = forget(first, np.ones(material.num_points, bool))
    rest = new.run(solver(None, 0.5, 0.75, load=FREE), **TIGHT)
    assert_allclose(stress(rest), 0.0, atol=1.0e-6)


def test_metal_that_swells_while_liquid_freezes_free_of_stress():
    material = polycrystal()
    n = material.num_points
    temperatures = np.tile([300.0, 1500.0, 300.0], (n, 1))
    history = TemperatureHistory(Scalar(temperatures, "pt"), times=[0.0, 1.0, 2.0])

    def grows_while_liquid(fields):
        share = min(max((fields["time"] - 0.5) / 0.5, 0.0), 1.0)
        return share * swelling(fields)

    result = material.run(
        SmallStrainFFT(
            FREE,
            constitutive_model=Meltable(Elastic(STIFFNESS), 1000.0),
            temperature_history=history,
            end_time=2.0,
            initial_time_increment=0.25,
            eigenstrain=grows_while_liquid,
        )
    )
    assert_allclose(stress(result), 0.0, atol=1.0e-6)


def test_swelling_is_not_plastic_work():
    model = Damageable(Elastic(STIFFNESS), plastic_fraction=1.0)
    stored = SmallStrainFFT(FREE, constitutive_model=model, eigenstrain=ramp)
    material = polycrystal().run(
        Coupled([stored, Damage(1.0e9, 0.2)], initial_time_increment=0.5)
    )
    assert np.abs(model._kept["plastic_work"].components).max() < 1.0e-10
    assert model._kept["history"].components.max() > 0.1  # but it stores energy
    assert material.extract("damage").components.max() < 1.0e-6


def test_the_stress_pushes_back_and_the_energy_is_at_rest():
    gas_temperature = 8314.0 * 300.0  # N mm / mol
    concentration = 1.0e-5  # mol / mm^3
    volume = Order2SymmetricTensor(np.array([400.0, 600.0, 1000.0, 0, 0, 0]))
    material = polycrystal()

    def expands(fields):
        return (fields["hydrogen"] - concentration) * volume

    held = SmallStrainFFT(
        FREE, constitutive_model=Elastic(CUBIC), eigenstrain=swelling_plus(expands)
    )

    def potential(fields):
        return -held.driving_force(fields, "hydrogen") / gas_temperature

    hydrogen = FieldModel("hydrogen", 1.0, potential=potential, initial=concentration)
    result = material.run(
        Coupled([held, hydrogen], end_time=0.6, initial_time_increment=0.1), **TIGHT
    )
    found = result.extract("hydrogen").components
    assert_allclose(found.mean(), concentration, rtol=1.0e-9)
    assert np.ptp(found) > 0.01 * concentration

    # The energy, found without driving_force: it changes by the same amount wherever
    # hydrogen is added, so no hydrogen wants to move
    def energy(values):
        solved = material.create_fields({"hydrogen": Scalar(values, "p")}).run(
            SmallStrainFFT(
                FREE,
                constitutive_model=Elastic(CUBIC),
                eigenstrain=swelling_plus(expands),
            ),
            **TIGHT,
        )
        elastic = solved.extract("strain") - solved.extract("eigenstrain")
        mechanical = 0.5 * np.sum(elastic.components * stress(solved))
        return mechanical + gas_temperature * np.sum(values * np.log(values) - values)

    slopes, step = [], 1.0e-3 * concentration
    for point in [0, 13, 27, 44, 63]:
        add = step * (np.arange(material.num_points) == point)
        slopes.append((energy(found + add) - energy(found - add)) / (2 * step))
    chemical = gas_temperature * np.log(found)
    assert np.std(slopes) < 1.0e-3 * np.std(chemical)


def swelling_plus(expands):
    """A fixed misfit, which the solute has to answer, and what the solute swells."""

    def eigenstrain(fields):
        return swelling(fields) + expands(fields)

    return eigenstrain


def test_fields_that_depend_strongly_on_each_other_converge():
    material = polycrystal()

    def crowding(own):
        # own sets how much the solute swells itself: at 0.02 the stress that this
        # makes holds it a hundred times more firmly than its entropy does
        def eigenstrain(fields):
            return swelling(fields) + own * (fields["u"] - 1.0) * IDENTITY

        mechanics = SmallStrainFFT(
            FREE, constitutive_model=Elastic(STIFFNESS), eigenstrain=eigenstrain
        )

        def potential(fields):
            return -mechanics.driving_force(fields, "u") / 5.0

        field = FieldModel("u", 1.0, potential=potential, initial=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = material.run(
                Coupled([mechanics, field], end_time=0.2, initial_time_increment=0.1)
            )
        found = result.extract("u").components
        assert_allclose(found.mean(), 1.0, rtol=1.0e-7)
        assert np.all(found > 0.0)
        return np.ptp(found)

    # The solute leaves where the fixed misfit is, less so the more it swells itself
    assert 0.0 < crowding(0.02) < 0.5 * crowding(0.004)


def test_a_potential_that_rises_steeply_with_its_own_field():
    material = Material(dimensions=[8, 1, 1], spacing=[0.125] * 3)
    start = 1.0 + 0.5 * np.cos(2 * np.pi * material.extract("x"))
    material = material.create_fields({"u": Scalar(start, "p")})
    field = FieldModel(
        "u",
        1.0,
        potential=lambda fields: 30.0 * fields["u"],
        end_time=0.1,
        initial_time_increment=0.02,
    )
    found = material.run(field).extract("u").components
    assert_allclose(found, 1.0, atol=1.0e-6)


def test_what_it_refuses():
    material = polycrystal()
    model = Elastic(STIFFNESS)
    with pytest.raises(TypeError, match="Order2SymmetricTensor"):
        material.run(
            SmallStrainFFT(
                FREE, constitutive_model=model, eigenstrain=lambda fields: fields["c"]
            )
        )
    with pytest.raises(ValueError, match="stress_error_tolerance"):
        material.run(
            SmallStrainFFT(FREE, constitutive_model=model, eigenstrain=swelling),
            stress_error_tolerance=0.01,
        )
    with pytest.raises(ValueError, match="function of the fields"):
        SmallStrainFFT(
            FREE, constitutive_model=model, eigenstrain=IDENTITY
        ).driving_force({}, "c")


def solutes(own, end_time, initial_time_increment, load=FREE):
    """Solutes that swell the metal, each by its own, and gather where it is stretched."""
    names = [f"u{i}" for i in range(len(own))]

    def eigenstrain(fields):
        total = swelling(fields)
        for name, strength in zip(names, own):
            total = total + strength * (fields[name] - 1.0) * IDENTITY
        return total

    mechanics = SmallStrainFFT(
        load, constitutive_model=Elastic(STIFFNESS), eigenstrain=eigenstrain
    )
    fields = [
        FieldModel(
            name,
            1.0,
            potential=lambda f, name=name: -mechanics.driving_force(f, name) / 5.0,
            initial=1.0,
        )
        for name in names
    ]
    result = polycrystal().run(
        Coupled(
            [mechanics, *fields],
            end_time=end_time,
            initial_time_increment=initial_time_increment,
        )
    )
    return [result.extract(name).components for name in names]


@pytest.mark.parametrize(
    "own, end_time, step, load",
    [
        ([0.004], 5.0, 0.5, PULL),  # to rest, where a step changes almost nothing
        ([0.02], 1000.0, 1000.0, FREE),  # one long step
        ([0.02, -0.02], 1.0, 0.25, FREE),  # two that work against each other
        ([0.05], 0.2, 0.1, FREE),
    ],
)
def test_two_way_runs_come_to_rest(own, end_time, step, load):
    for found in solutes(own, end_time, step, load):
        assert_allclose(found.mean(), 1.0, rtol=1.0e-7)
        assert 0.01 < np.ptp(found) < 1.0


def test_it_can_not_depend_on_what_it_causes():
    with pytest.raises(KeyError, match="can't depend on the stress"):
        polycrystal().run(
            SmallStrainFFT(
                FREE,
                constitutive_model=Elastic(STIFFNESS),
                eigenstrain=lambda fields: 1.0e-6 * fields["stress"],
            )
        )
    with pytest.raises(KeyError, match="no field 'nothing'"):
        polycrystal().run(
            SmallStrainFFT(
                FREE, constitutive_model=Elastic(STIFFNESS), eigenstrain="nothing"
            )
        )


def test_the_force_at_the_edge_of_where_the_function_has_values():
    material = polycrystal()
    mechanics = SmallStrainFFT(
        FREE,
        constitutive_model=Elastic(STIFFNESS),
        eigenstrain=lambda f: Scalar(0.004 * np.sqrt(f["c"].components), "p")
        * IDENTITY,
    )
    forces = []

    def source(fields):
        force = mechanics.driving_force(fields, "c")
        forces.append(force.components)
        return 0.0 * force.components

    material.run(
        Coupled([mechanics, FieldModel("c", 1.0, source=source)], end_time=0.1)
    )
    assert np.all(np.isfinite(forces))
