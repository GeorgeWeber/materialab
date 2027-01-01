import numpy as np
import pytest
from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Scalar,
    SlipSystem,
)
from materialite.models import CycleJump, NucleationModel, RecoveryModel, forget
from materialite.models.small_strain_fft import (
    Damageable,
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    Meltable,
    SmallStrainFFT,
    armstrong_frederick,
    linear,
    voce,
)
from materialite.models.small_strain_fft.hardening_laws import recover_hardening
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory
from numpy.testing import assert_allclose

COPPER = Order4SymmetricTensor.from_cubic_constants(168.4e3, 121.4e3, 75.4e3)
VOCE = {"tau_1": 100.0, "theta_0": 250.0, "theta_1": 10.0}
OUTPUTS = ["stored_energy"]


def crystal():
    return ElasticViscoplastic(
        COPPER, SlipSystem.octahedral(), 1.0, 10.0, 16.0, voce, VOCE
    )


def isotropic():
    return IsotropicElasticPlastic(
        120.0e3, 45.0e3, 50.0, linear, {"hardening_rate": 1000.0}
    )


def pull(model, end=0.02, start=0.0):
    return SmallStrainFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(1.0),
        start_time=start,
        end_time=end,
        initial_time_increment=(end - start) / 20,
        max_time_increment=(end - start) / 10,
        constitutive_model=model,
    )


def grains():
    rng = np.random.default_rng(0)
    return (
        Material(dimensions=[4, 4, 4])
        .create_voronoi(num_regions=4, rng=rng)
        .assign_random_orientations(rng=rng)
    )


def points(energy):
    return Material(dimensions=[len(energy), 1, 1]).create_fields(
        {"stored_energy": np.array(energy, dtype=float)}
    )


@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0, 3.0])
def test_subgrains_grow_and_energy_falls(exponent):
    energy = np.array([0.0, 0.1, 0.4])
    heated = points(energy).run(RecoveryModel(0.5, 20.0, 2.0, exponent))
    radius = heated.extract("subgrain_radius")
    after = heated.extract("stored_energy")
    growth = 1.0 + (1.0 + exponent) * 0.5 * 20.0 * energy[1:] / 2.0
    assert_allclose(radius[1:], 2.0 * growth ** (1.0 / (1.0 + exponent)))
    # w * R**exponent stays, and R / w grows at (1 + exponent) * mobility
    assert_allclose(after[1:] * radius[1:] ** exponent, energy[1:] * 2.0**exponent)
    assert_allclose(
        radius[1:] / after[1:] - 2.0 / energy[1:], (1.0 + exponent) * 0.5 * 20.0
    )
    assert radius[0] == 0.0 and after[0] == 0.0


def test_small_steps_solve_the_differential_equations():
    # dR = M w dt and d ln w = -beta d ln R, by brute force
    radius, energy = 2.0, 0.4
    for _ in range(20000):
        step = 0.5 * energy * 20.0 / 20000
        energy *= 1.0 - 0.7 * step / radius
        radius += step
    heated = points([0.4]).run(RecoveryModel(0.5, 20.0, 2.0, 0.7))
    assert_allclose(heated.extract("subgrain_radius"), radius, rtol=1.0e-4)
    assert_allclose(heated.extract("stored_energy"), energy, rtol=1.0e-4)


def test_two_runs_equal_one_run():
    energy = [0.0, 0.05, 0.3]
    once = points(energy).run(RecoveryModel(0.5, 30.0, 2.0, 0.6))
    twice = (
        points(energy)
        .run(RecoveryModel(0.5, 12.0, 2.0, 0.6))
        .run(RecoveryModel(0.5, 18.0, 2.0, 0.6))
    )
    for label in ["stored_energy", "subgrain_radius"]:
        assert_allclose(twice.extract(label), once.extract(label))


def test_new_deformation_brings_new_subgrains_beside_the_old():
    heated = points([0.1, 0.1]).run(RecoveryModel(1.0, 10.0, 2.0, 0.0))
    deformed_again = heated.create_fields({"stored_energy": np.array([0.3, 0.1])})
    again = deformed_again.run(RecoveryModel(1.0, 0.0, 2.0, 0.0))
    # a third of the energy came with subgrains of radius 3, the rest with radius 2
    assert_allclose(again.extract("subgrain_radius"), [2.0 + 1.0 / 3.0, 3.0])


def test_points_made_new_lose_their_record():
    heated = points([0.1, 0.1]).run(RecoveryModel(1.0, 10.0, 2.0, 0.0))
    swept = forget(heated, np.array([True, False]))
    assert_allclose(swept.extract("subgrain_radius"), [0.0, 3.0])


def test_subgrain_growth_brings_on_nucleation_unless_recovery_keeps_up():
    rng = np.random.default_rng(0)
    material = Material(dimensions=[8, 8, 8]).create_fields(
        {
            "grain": (np.arange(512) // 256).astype(int),
            "stored_energy": 0.2 * rng.uniform(0.5, 1.5, 512),
        }
    )
    nucleation = NucleationModel(0.625, 0.1, 1.0)
    number = nucleation.expected_number(material)

    def heated(exponent):
        return nucleation.expected_number(
            material.run(RecoveryModel(1.0, 20.0, 1.0, exponent))
        )

    assert heated(0.0) > 10.0 * number
    assert number < heated(0.5) < heated(0.0)
    assert_allclose(heated(1.0), number)  # w * R stays
    assert heated(2.0) < number


@pytest.mark.parametrize("model", [crystal, isotropic])
def test_next_simulation_starts_from_the_softened_metal(model):
    deformed_material = grains().run(
        pull(model()), remember=True, output_variables=OUTPUTS
    )
    heated = deformed_material.run(RecoveryModel(1.0, 100.0, 1.0, 1.0))
    left = (
        heated.extract("stored_energy").components
        / deformed_material.extract("stored_energy").components
    )
    assert 0.0 < left.min() and left.max() < 0.95

    # a run that hardly strains it keeps the softened state, and forgets nothing
    held = heated.run(
        pull(model(), end=0.020002, start=0.02),
        remember=True,
        output_variables=OUTPUTS,
    )
    assert_allclose(
        held.extract("stored_energy").components,
        heated.extract("stored_energy").components,
        rtol=2.0e-2,
    )

    def mean_stress(material, **kwargs):
        pulled = material.run(pull(model(), end=0.022, start=0.02), **kwargs)
        return pulled.extract("stress").components.mean(axis=0)[2]  # along z

    assert mean_stress(heated) < mean_stress(deformed_material)


def test_two_recoveries_between_simulations_equal_one():
    deformed_material = grains().run(
        pull(crystal()), remember=True, output_variables=OUTPUTS
    )
    once = deformed_material.run(RecoveryModel(1.0, 100.0, 1.0, 1.0))
    twice = deformed_material.run(RecoveryModel(1.0, 40.0, 1.0, 1.0)).run(
        RecoveryModel(1.0, 60.0, 1.0, 1.0)
    )
    assert_allclose(
        twice.extract("memory").components, once.extract("memory").components
    )


@pytest.mark.parametrize(
    "function, properties",
    [
        (voce, VOCE),
        (linear, {"hardening_rate": 200.0}),
        (armstrong_frederick, {"direct_hardening": 500.0, "dynamic_recovery": 5.0}),
    ],
)
def test_recovered_metal_is_metal_that_hardened_less(function, properties):
    def hardened(slip):
        result = function(
            properties,
            Scalar(np.zeros(1), "p"),
            Scalar(np.full((1, 12), 16.0), "ps"),
            Scalar(np.full((1, 12), slip / 12), "ps"),
            1.0,
        )
        return result.components

    strengths, slip = recover_hardening(
        function, properties, 16.0, hardened(0.3), np.array([0.3]), np.array([0.25])
    )
    assert_allclose(strengths - 16.0, 0.5 * (hardened(0.3) - 16.0))
    assert slip[0] < 0.3
    assert_allclose(hardened(slip[0]), strengths, rtol=1.0e-10)


def test_without_hardening_there_is_nothing_to_recover():
    strengths, slip = recover_hardening(
        linear,
        {"hardening_rate": 0.0},
        16.0,
        np.full((1, 12), 16.0),
        np.array([0.3]),
        np.array([0.25]),
    )
    assert_allclose(strengths, 16.0)
    assert_allclose(slip, 0.3)


def test_material_without_memory_only_changes_its_fields():
    heated = points([0.1]).run(RecoveryModel(1.0, 10.0, 1.0, 1.0))
    assert "memory" not in heated.get_fields()


def test_model_that_cannot_recover_says_so(monkeypatch):
    deformed_material = grains().run(
        pull(crystal()), remember=True, output_variables=OUTPUTS
    )
    heated = deformed_material.run(RecoveryModel(1.0, 100.0, 1.0, 1.0))
    monkeypatch.delattr(ElasticViscoplastic, "recover")
    with pytest.raises(ValueError, match="can't recover"):
        heated.run(pull(crystal(), end=0.022, start=0.02))


@pytest.mark.parametrize("values", [(-1, 1, 1, 0), (1, 1, 0, 0), (1, 1, 1, np.nan)])
def test_bad_values(values):
    with pytest.raises(ValueError):
        RecoveryModel(*values)


@pytest.mark.parametrize("model", [crystal, isotropic])
def test_stored_energy_stays_true_to_what_is_remembered(model):
    first = grains().run(pull(model()), remember=True, output_variables=OUTPUTS)
    second = pull(model(), end=0.04, start=0.02)
    unasked = first.run(second, remember=True)
    asked = first.run(second, remember=True, output_variables=OUTPUTS)
    assert_allclose(
        unasked.extract("stored_energy").components,
        asked.extract("stored_energy").components,
    )


def test_recovery_keeps_the_strain_that_the_metal_has_seen():
    first = grains().run(pull(isotropic()), remember=True, output_variables=OUTPUTS)
    heated = first.run(RecoveryModel(1.0, 100.0, 1.0, 1.0))
    held = heated.run(
        pull(isotropic(), end=0.020002, start=0.02),
        output_variables=["eq_plastic_strains"],
    )
    before = first.run(
        pull(isotropic(), end=0.020002, start=0.02),
        output_variables=["eq_plastic_strains"],
    )
    assert_allclose(
        held.extract("eq_plastic_strains").components,
        before.extract("eq_plastic_strains").components,
        rtol=1.0e-2,
    )


def test_cycle_jump_recovers_only_once():
    deformed_material = grains().run(
        pull(isotropic()), remember=True, output_variables=OUTPUTS
    )
    heated = deformed_material.run(RecoveryModel(1.0, 100.0, 1.0, 1.0))
    hold = SmallStrainFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(0.0),
        end_time=1.0,
        initial_time_increment=0.5,
        constitutive_model=isotropic(),
    )

    def stored(cycles):
        cycled = heated.run(CycleJump(hold, cycles), output_variables=OUTPUTS)
        return cycled.extract("stored_energy").components

    assert_allclose(stored(3), stored(1), rtol=1.0e-6)


def test_melted_points_lose_their_record():
    heated = points([0.1, 0.1]).run(RecoveryModel(1.0, 10.0, 2.0, 0.0))
    melted = forget(heated, np.array([True, False]), melted=True)
    assert_allclose(melted.extract("subgrain_radius"), [0.0, 3.0])


@pytest.mark.parametrize("wrap", [Meltable, Damageable])
def test_wrapped_models_recover(wrap):
    history = TemperatureHistory(
        Scalar(np.full((64, 2), 500.0), "pt"), times=[0.0, 1.0]
    )

    def wrapped_pull(end, start=0.0):
        model = ElasticViscoplastic(
            COPPER,
            SlipSystem.octahedral(),
            1.0,
            10.0,
            16.0,
            voce,
            VOCE,
            thermal_expansion_coefficients=Order2SymmetricTensor.zero(),
        )
        wrapped = Meltable(model, 1.0e4) if wrap is Meltable else Damageable(model)
        solver = pull(wrapped, end=end, start=start)
        if wrap is Meltable:
            solver.temperature_history = history
        return solver

    deformed_material = grains().run(
        wrapped_pull(0.02), remember=True, output_variables=OUTPUTS
    )
    heated = deformed_material.run(RecoveryModel(1.0, 100.0, 1.0, 1.0))
    held = heated.run(wrapped_pull(0.020002, start=0.02), output_variables=OUTPUTS)
    assert_allclose(
        held.extract("stored_energy").components,
        heated.extract("stored_energy").components,
        rtol=2.0e-2,
    )


def test_recovery_with_properties_that_depend_on_temperature():
    model = ElasticViscoplastic(
        COPPER,
        SlipSystem.octahedral(),
        1.0,
        10.0,
        lambda T: 16.0 - 0.01 * (T - 293.15),
        linear,
        {"hardening_rate": lambda T: 200.0 - 0.1 * (T - 293.15)},
        thermal_expansion_coefficients=Order2SymmetricTensor.zero(),
    )
    history = TemperatureHistory(
        Scalar(np.full((64, 2), 500.0), "pt"), times=[0.0, 1.0]
    )

    def hot_pull(end, start=0.0):
        solver = pull(model, end=end, start=start)
        solver.temperature_history = history
        return solver

    deformed_material = grains().run(
        hot_pull(0.02), remember=True, output_variables=OUTPUTS
    )
    heated = deformed_material.run(RecoveryModel(1.0, 100.0, 1.0, 1.0))
    held = heated.run(hot_pull(0.020002, start=0.02), output_variables=OUTPUTS)
    left = (
        heated.extract("stored_energy").components
        / deformed_material.extract("stored_energy").components
    )
    assert left.max() < 0.95
    assert_allclose(
        held.extract("stored_energy").components,
        heated.extract("stored_energy").components,
        rtol=2.0e-2,
    )


def test_a_field_with_several_times_gives_its_last():
    energy = np.array([0.0, 0.1, 0.4])
    timed = points(energy).create_fields(
        {"stored_energy": Scalar(np.outer(energy, [0.0, 1.0]), "pt")}
    )
    model = RecoveryModel(0.5, 20.0, 2.0, 0.5)

    assert_allclose(
        timed.run(model).extract("stored_energy").components,
        points(energy).run(model).extract("stored_energy"),
    )
