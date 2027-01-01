import numpy as np
import pytest
from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Scalar,
    SlipSystem,
)
from materialite.models import Coupled, Damage
from materialite.models.small_strain_fft import (
    Damageable,
    Elastic,
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    Meltable,
    Multiphase,
    SmallStrainFFT,
    perfect_plasticity,
    voce,
)
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory
from materialite.models.small_strain_fft.wrapper import Wrapper

ROOM, MELTING, HOT = 300.0, 1600.0, 2500.0
MODULUS, POISSON, EXPANSION = 200000.0, 0.3, 1.5e-5
EXPANDS = Order2SymmetricTensor([EXPANSION] * 3 + [0, 0, 0])
STIFFNESS = Order4SymmetricTensor.from_isotropic_constants(
    MODULUS, MODULUS / (2 * (1 + POISSON))
)
ZERO = Order2SymmetricTensor.zero()
# ends held along z, every other stress zero
HELD = LoadSchedule.from_constant_rates(ZERO, ZERO, np.array([1, 1, 0, 1, 1, 1]))
FREE = LoadSchedule.from_constant_rates(ZERO, ZERO, np.ones(6))


def elastic():
    return Elastic(STIFFNESS, EXPANDS)


def isotropic():
    return IsotropicElasticPlastic(
        modulus=MODULUS,
        shear_modulus=MODULUS / (2 * (1 + POISSON)),
        yield_stress=400.0,
        hardening_function=perfect_plasticity,
        hardening_properties={},
        thermal_expansion_coefficients=EXPANDS,
    )


def crystal():
    def softening(T):
        return 150.0 * (1.0 - 0.9 * np.clip((T - ROOM) / 1300.0, 0.0, 1.0))

    return ElasticViscoplastic(
        stiffness=Order4SymmetricTensor.from_cubic_constants(
            243300.0, 156700.0, 117800.0
        ),
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=softening,
        hardening_function=voce,
        hardening_properties={"tau_1": 50.0, "theta_0": 500.0, "theta_1": 50.0},
        thermal_expansion_coefficients=EXPANDS,
    )


def plate(num_points=8):
    material = Material(dimensions=[num_points, num_points, 1])
    grain = np.random.default_rng(1).integers(0, 4, material.num_points)
    return material.create_fields({"grain": grain}).assign_random_orientations(
        region_label="grain", rng=np.random.default_rng(0)
    )


def notched(num_points=8):
    """A plate with a crack half way across."""
    material = plate(num_points)
    x, y = (material.extract(c) for c in ("x", "y"))
    crack = (x == num_points // 2) & (y < num_points // 2)
    return material.create_fields({"damage": Scalar(1.0 * crack, "p")})


def spot_history(material, peak):
    """Heat up to peak at the middle of the plate, then cool again."""
    x, y = (material.extract(c) for c in ("x", "y"))
    weight = np.exp(-((x - x.mean()) ** 2 + (y - y.mean()) ** 2) / 6.0)
    top = ROOM + (peak - ROOM) * weight
    temperatures = np.stack([np.full_like(top, ROOM), top, np.full_like(top, ROOM)], 1)
    return TemperatureHistory(Scalar(temperatures, "pt"), np.array([0.0, 1.0, 2.0]))


def uniform_history(material, temperatures, times=None):
    times = np.arange(len(temperatures)) if times is None else times
    values = np.tile(temperatures, (material.num_points, 1))
    return TemperatureHistory(Scalar(values, "pt"), np.array(times, dtype=float))


def run(
    material,
    model,
    history,
    toughness=6.0,
    load=HELD,
    step=0.05,
    end_time=None,
    **kwargs,
):
    end_time = history.times[-1] if end_time is None else end_time
    solver = SmallStrainFFT(load, temperature_history=history, constitutive_model=model)
    models = [solver]
    if toughness is not None:
        models.append(Damage(toughness, 2.0))
    together = Coupled(models, end_time=end_time, initial_time_increment=step)
    return material.run(together, **kwargs)


def values(material, label):
    field = material.extract(label)
    return np.asarray(getattr(field, "components", field), dtype=float)


def assert_same(first, second, rtol=1e-6, atol=1e-4):
    for label in ("stress", "strain", "damage", "memory"):
        if label in first.get_fields():
            np.testing.assert_allclose(
                values(first, label), values(second, label), rtol=rtol, atol=atol
            )


# --------------------------------------------------------------- stacking order


@pytest.mark.parametrize("make", [elastic, isotropic, crystal])
def test_melting_and_damage_stack_in_either_order(make):
    material = notched()
    history = spot_history(material, HOT)
    toughness = 100.0 if make is elastic else 6.0
    damage_outside, melting_outside = (
        run(material, model, history, toughness, remember=True)
        for model in (
            Damageable(Meltable(make(), MELTING), plastic_fraction=0.3),
            Meltable(Damageable(make(), plastic_fraction=0.3), MELTING),
        )
    )
    assert_same(damage_outside, melting_outside, atol=1e-3)
    # cracks that cooling made, beyond the one that was there
    assert values(damage_outside, "damage").mean() > values(material, "damage").mean()


@pytest.mark.parametrize(
    "wrapped",
    [Damageable(elastic()), Meltable(elastic(), MELTING)],
    ids=["damage", "melting"],
)
def test_wrappers_are_refused_in_phases(wrapped):
    with pytest.raises(NotImplementedError, match="Wrap the whole model"):
        Multiphase([0, 1], [wrapped, elastic()], [[0], [1]], 2)


def test_step_control_is_refused_with_any_wrapper():
    material = plate(4)
    for model in (
        Meltable(Damageable(isotropic()), MELTING),
        Damageable(Multiphase([0], [isotropic()], [np.arange(16)], 16)),
    ):
        solver = SmallStrainFFT(HELD, constitutive_model=model)
        with pytest.raises(ValueError, match="state_variables"):
            material.run(solver, stress_error_tolerance=0.01)


# -------------------------------------------------------------- known answers


def exact(temperature, toughness_over_length):
    """A uniform bar between held ends that froze and cooled to this temperature."""
    mechanical = EXPANSION * (MELTING - temperature)
    energy = 0.5 * MODULUS * mechanical**2
    damage = 2.0 * energy / (toughness_over_length + 2.0 * energy)
    stiffness_left = (1.0 - damage) ** 2 * (1.0 - 1.0e-3) + 1.0e-3
    return damage, stiffness_left * MODULUS * mechanical


def test_a_bar_that_cools_between_held_ends_cracks_as_computed_by_hand():
    material = Material(dimensions=[2, 2, 2])
    material = material.create_uniform_field("grain", 1).assign_random_orientations(
        region_label="grain", rng=np.random.default_rng(0)
    )
    history = uniform_history(material, [ROOM, HOT, ROOM])
    toughness = 152.0  # half damaged at room temperature
    damage, stress = exact(ROOM, toughness / 2.0)
    assert 0.4 < damage < 0.6
    for model in (
        Damageable(Meltable(elastic(), MELTING)),
        Meltable(Damageable(elastic()), MELTING),
    ):
        cooled = run(material, model, history, toughness)
        np.testing.assert_allclose(values(cooled, "damage"), damage, rtol=1e-3)
        np.testing.assert_allclose(values(cooled, "stress")[:, 2], stress, rtol=2e-3)


@pytest.mark.parametrize("outside", ["damage", "melting"])
def test_a_cracked_bar_that_melts_ends_as_one_that_never_cracked(outside):
    def model():
        if outside == "damage":
            return Damageable(Meltable(isotropic(), MELTING))
        return Meltable(Damageable(isotropic()), MELTING)

    strain = Order2SymmetricTensor([2.0e-2, 0, 0, 0, 0, 0])
    pull = LoadSchedule.from_constant_rates(strain, ZERO, np.array([0, 1, 1, 1, 1, 1]))
    material = notched()
    cracked = material.run(
        Coupled(
            [
                SmallStrainFFT(pull, constitutive_model=Damageable(isotropic())),
                Damage(6.0, 2.0),
            ],
            end_time=1.0,
            initial_time_increment=0.05,
        ),
        remember=True,
    )
    assert values(cracked, "damage").max() > 0.9
    history = uniform_history(material, [ROOM, HOT, ROOM])
    healed = run(cracked, model(), history, toughness=1.0e4, load=FREE, remember=True)
    new = run(material.remove_field("damage"), model(), history, 1.0e4, load=FREE,
              remember=True)  # fmt: skip
    # Free to move, metal that froze is left with no stress and no crack at all
    assert np.all(np.abs(values(healed, "stress")) < 1e-3)
    assert np.all(values(healed, "damage") < 1e-6)
    # and with nothing of its past: the state of the metal and of the damage
    np.testing.assert_allclose(
        values(healed, "memory")[:, 36:], values(new, "memory")[:, 36:], atol=1e-6
    )


def test_a_melt_pool_heals_only_what_it_melts():
    material = notched()
    history = spot_history(material, HOT)
    molten = history.temperature(1.0).components >= MELTING
    old = values(material, "damage") > 0
    assert np.any(molten & old) and np.any(~molten & old)
    result = run(
        material,
        Damageable(Meltable(elastic(), MELTING)),
        history,
        toughness=1.0e4,
        load=FREE,
        output_times=[1.0, 2.0],
    )
    damage = result.extract("damage").components
    assert np.all(damage[molten, 0] == 0.0)  # no crack in the liquid
    assert np.all(damage[~molten & old] == 1.0)  # the rest of the crack stays
    assert np.all(damage[molten & old, 1] < 0.9)  # what froze is not cracked again


def test_without_damage_growing_what_froze_has_the_crack_healed():
    material = notched()
    history = uniform_history(material, [ROOM, HOT, ROOM])
    for model in (
        Damageable(Meltable(elastic(), MELTING)),
        Meltable(Damageable(elastic()), MELTING),
    ):
        result = run(material, model, history, toughness=None, remember=True)
        assert np.all(values(result, "damage") == 0.0)
        np.testing.assert_allclose(
            values(result, "stress")[:, 2].mean(),
            MODULUS * EXPANSION * (MELTING - ROOM),
            rtol=2e-2,
        )


def test_two_runs_of_a_melt_that_cracks_equal_one():
    material = notched()
    history = spot_history(material, HOT)
    model = lambda: Meltable(Damageable(isotropic(), plastic_fraction=0.3), MELTING)
    one = run(material, model(), history, remember=True)
    first = run(material, model(), history, end_time=1.2, remember=True)
    later = SmallStrainFFT(
        HELD,
        temperature_history=history,
        constitutive_model=model(),
        start_time=1.2,
    )
    two = first.run(
        Coupled(
            [later, Damage(6.0, 2.0)],
            start_time=1.2,
            end_time=2.0,
            initial_time_increment=0.05,
        ),
        remember=True,
    )
    assert_same(one, two, rtol=2e-2, atol=2.0)


# ------------------------------------------------------- a third wrapper


class Tiring(Wrapper):
    """A made up wrapper: each load step that a point lives through lowers its stress a
    little. It keeps state of its own, and writes nothing about other wrappers."""

    def initialize(self, orientations):
        stiffness = self.model.initialize(orientations)
        self.age = np.zeros(len(orientations))
        return stiffness

    def calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
        stress, tangent, iterations = self.model.calculate_stress_and_tangent(
            strain, guess_stress, time_increment
        )
        if not iterations:
            return stress, tangent, iterations
        return (*self.respond(stress, tangent), iterations)

    def respond(self, stress, tangent):
        left = Scalar(1.0 / (1.0 + 0.01 * self.age), "p")
        return stress * left, tangent * left

    def update_state_variables(self):
        self.model.update_state_variables()
        self.age = self.age + 1.0

    def get_own_memory(self):
        return [self.age]

    def set_own_memory(self, memory):
        self.age = np.nan_to_num(memory[:, 0])


def test_a_third_wrapper_stacks_without_special_cases():
    material = plate(4)
    history = spot_history(material, HOT)
    molten = history.temperature(1.0).components >= MELTING
    assert np.any(molten) and not np.all(molten)
    orders = [
        Tiring(Meltable(Damageable(isotropic()), MELTING)),
        Meltable(Tiring(Damageable(isotropic())), MELTING),
    ]
    results = [
        run(material, model, history, toughness=50.0, remember=True) for model in orders
    ]
    assert_same(*results, atol=1e-3)
    # its state, before the label and 14 columns of Damageable, starts again where the
    # metal froze
    age = values(results[0], "memory")[:, -17]
    assert np.all(age[molten] < age[~molten].min())


def test_melting_a_crack_does_not_shorten_the_load_steps(caplog):
    # Damage falling from 1 to 0 at the melt is no crack growth to follow in small steps
    material = notched()
    history = uniform_history(material, [ROOM, HOT, ROOM])
    run(material, Damageable(Meltable(elastic(), MELTING)), history, 1.0e4, load=FREE)
    assert "times its limit" not in caplog.text


def test_wrappers_find_their_own_state_when_they_change_places():
    material = notched(4)
    still = uniform_history(material, [ROOM, ROOM, ROOM])
    strain = Order2SymmetricTensor([6.0e-3, 0, 0, 0, 0, 0])
    mask = np.array([0, 1, 1, 1, 1, 1])
    pull = LoadSchedule.from_constant_rates(strain, ZERO, mask)
    stop = LoadSchedule.from_constant_rates(ZERO, ZERO, mask)
    first = run(material, Tiring(Damageable(isotropic())), still, load=pull,
                remember=True, end_time=1.0)  # fmt: skip
    # Damageable keeps 14 columns, the first of them the history of the energy,
    # and Tiring one, its age
    history = values(first, "memory")[:, -14]
    age = values(first, "memory")[:, -17]
    assert np.all(history > 0) and np.all(age > 10)

    def later(model):
        solver = SmallStrainFFT(
            stop, temperature_history=still, constitutive_model=model
        )
        together = Coupled(
            [solver, Damage(6.0, 2.0)],
            start_time=1.0,
            end_time=1.5,
            initial_time_increment=0.05,
        )
        return values(first.run(together, remember=True), "memory")

    memory = later(Damageable(isotropic()))
    np.testing.assert_allclose(memory[:, -14], history, rtol=1e-3)
    memory = later(Damageable(Tiring(isotropic())))  # the other way around
    np.testing.assert_allclose(memory[:, -17], history, rtol=1e-3)
    np.testing.assert_allclose(memory[:, -1], age + 10)
    # and a wrapper that is new starts as it can
    plain = first.create_fields(
        {"memory": Scalar(values(first, "memory")[:, :-19], "ps")}
    )
    first = plain
    memory = later(Tiring(Damageable(isotropic())))
    np.testing.assert_allclose(memory[:, -17], 10.0)


def test_memory_of_a_wrapper_in_the_old_layout_is_refused():
    material = plate(4)
    temperatures = uniform_history(material, [ROOM, ROOM])
    first = run(material, Damageable(isotropic()), temperatures, remember=True)
    memory = values(first, "memory")
    old = np.hstack([memory[:, :-16], memory[:, -14:]])  # without the label
    first = first.create_fields({"memory": Scalar(old, "ps")})
    with pytest.raises(ValueError, match="in an older way"):
        run(first, Damageable(isotropic()), temperatures)


def test_a_wrapper_that_hides_the_inside_is_named():
    class Hiding:
        def __init__(self, model):
            self.model = model
            self.wrapped = model

        def __getattr__(self, name):
            if name in ("forget", "model"):
                raise AttributeError(name)
            return getattr(self.model, name)

    material = plate(4)
    history = uniform_history(material, [ROOM, HOT, ROOM])
    with pytest.raises(TypeError, match="subclass of Wrapper"):
        run(material, Hiding(Meltable(isotropic(), MELTING)), history, toughness=None)
