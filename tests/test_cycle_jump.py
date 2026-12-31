import numpy as np
import pytest
from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
    SlipSystem,
)
from materialite.models import CycleJump
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    FlowModel,
    LoadSchedule,
    Multiphase,
    SmallStrainFFT,
    voce,
)
from materialite.models.memory import quantities
from numpy.testing import assert_allclose

STIFFNESS = Order4SymmetricTensor.from_cubic_constants(
    C11=243300, C12=156700, C44=117800
)


def polycrystal():
    """Eight points, each a grain of its own, to keep the cycles quick"""
    rng = np.random.default_rng(1)
    return (
        Material(dimensions=[2, 2, 2])
        .create_random_integer_field("grain", low=0, high=8, rng=rng)
        .assign_random_orientations(region_label="grain", rng=rng)
    )


def viscoplastic():
    return ElasticViscoplastic(
        stiffness=STIFFNESS,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=143.0,
        hardening_function=voce,
        hardening_properties={"tau_1": 60.0, "theta_0": 100.0, "theta_1": 1.0},
    )


def one_cycle(constitutive_model, steps=8):
    mask = np.array([1, 1, 0, 1, 1, 1])
    amplitude = Order2SymmetricTensor.from_strain_voigt([0, 0, 0.004, 0, 0, 0])
    return SmallStrainFFT(
        load_schedule=LoadSchedule.from_cyclic_strain(
            strain_amplitude=amplitude, frequency=1.0, stress_mask=mask
        ),
        end_time=1.0,
        initial_time_increment=1.0 / steps,
        constitutive_model=constitutive_model,
    )


def every_cycle(material, model, num_cycles):
    for _ in range(num_cycles):
        material = material.run(model, remember=True, global_tolerance=1.0e-5)
    return material


class _Relaxation:
    """A constitutive model that only says what it remembers"""

    memory = ["fast_hardening", "slow_hardening", "accumulated_slip"]

    def __init__(self, num_points):
        self.num_points = num_points

    def initialize(self, orientations):
        self.state_variables = {
            name: Scalar(np.zeros(self.num_points), "p") for name in self.memory
        }


class LinearCycle:
    """
    A stand-in for a simulation of one cycle, whose change is linear from cycle to cycle: two
    hardenings approach their limits at their own rates, and slip grows by the same amount.
    """

    start_time, end_time = 0.0, 1.0

    def __init__(
        self,
        num_points,
        largest_step=np.inf,
        faster_after=np.inf,
        noise=0.0,
        nan_after=np.inf,
    ):
        rng = np.random.default_rng(0)
        self.limits = rng.uniform(50.0, 100.0, (2, num_points))
        self.slip_per_cycle = rng.uniform(1.0e-3, 2.0e-3, num_points)
        self.rates = np.array([0.05, 0.002])[:, None]
        self.largest_step = largest_step
        self.faster_after = (
            faster_after  # cycle from which hardening is five times faster
        )
        self.noise = noise  # random change of the slip in each cycle
        self.nan_after = nan_after
        self.rng = rng
        self.last_slip = None
        self._constitutive_model = _Relaxation(num_points)
        self._constitutive_model.initialize(None)
        # The state variables come after the four tensors that every memory has
        first = quantities(self._constitutive_model, num_points)[4][1].start
        self.hardenings = slice(first, first + 2)
        self.slip = first + 2

    def __call__(
        self, material, remember=True, output_times=None, global_tolerance=None
    ):
        num_points = material.num_points
        if "memory" in material.get_fields():
            memory = material.extract("memory").components.copy()
        else:
            memory = np.zeros((num_points, self.slip + 1))
        if self.last_slip is not None:
            if np.abs(memory[:, self.slip] - self.last_slip).max() > self.largest_step:
                raise ValueError("min time increment reached")
        cycles = memory[:, self.slip] / self.slip_per_cycle
        rates = self.rates * np.where(cycles > self.faster_after - 0.5, 5.0, 1.0)
        hardenings = memory[:, self.hardenings]
        memory[:, self.hardenings] += (rates * (self.limits - hardenings.T)).T
        memory[:, self.hardenings][cycles > self.nan_after] = np.nan
        memory[:, self.slip] += self.slip_per_cycle
        memory[:, self.slip] += self.noise * self.rng.standard_normal(num_points)
        self.last_slip = memory[:, self.slip]
        zero = Order2SymmetricTensor.zero().repeat(num_points)
        return material.create_fields(
            {"memory": Scalar(memory, "ps"), "stress": zero, "strain": zero}
        )

    def after(self, num_cycles):
        hardening = self.limits * (1 - (1 - self.rates) ** num_cycles)
        return np.column_stack([*hardening, num_cycles * self.slip_per_cycle])


def oriented_points():
    return Material(dimensions=[2, 2, 2]).create_uniform_field(
        "orientation", Orientation.identity()
    )


def test_jumps_are_exact_where_the_change_is_linear():
    material = oriented_points()
    model = LinearCycle(material.num_points)

    result = material.run(CycleJump(model, num_cycles=20_000))

    state = result.extract("memory").components[:, -3:]
    assert_allclose(state, model.after(20_000), rtol=1.0e-6)
    assert result.state["num_solved_cycles"] < 200
    history = result.state["cycle_history"]
    assert history.jump.max() > 1000
    # every cycle is either in the history or jumped over
    assert len(history) + history.jump.sum() == 20_000
    assert history.cycle.iloc[-1] == 20_000


def test_a_jump_that_has_no_solution_is_shortened():
    material = oriented_points()
    # The stand-in fails on a jump of more than about 100 cycles
    model = LinearCycle(material.num_points, largest_step=0.2)

    result = material.run(CycleJump(model, num_cycles=2000))

    state = result.extract("memory").components[:, -3:]
    # A fading pattern is kept or dropped by rounding, which differs between processors,
    # so these shortened jumps are close, not exact
    assert_allclose(state, model.after(2000), rtol=1.0e-3)
    assert result.state["cycle_history"].jump.max() <= 200


def test_a_jump_across_a_change_of_behaviour_is_rejected():
    material = oriented_points()
    model = LinearCycle(material.num_points, faster_after=500)

    result = material.run(CycleJump(model, num_cycles=2000, tolerance=0.01))

    solved = np.zeros_like(model.limits)
    for n in range(2000):
        solved += model.rates * (5.0 if n >= 500 else 1.0) * (model.limits - solved)
    state = result.extract("memory").components[:, -3:-1]
    assert_allclose(state, solved.T, rtol=0.01)
    history = result.state["cycle_history"]
    assert result.state["num_solved_cycles"] > len(history) + 1  # some were rejected
    assert history.jump.sum() > 1500


def test_jumping_costs_little_where_it_does_not_work():
    material = oriented_points()
    model = LinearCycle(material.num_points, noise=1.0e-4)

    result = material.run(CycleJump(model, num_cycles=1000, tolerance=1.0e-6))

    assert result.state["num_solved_cycles"] < 1100


def test_max_jump():
    material = oriented_points()

    result = material.run(
        CycleJump(LinearCycle(material.num_points), num_cycles=1000, max_jump=50)
    )

    assert result.state["cycle_history"].jump.max() == 50


def test_values_that_are_not_finite_are_not_hidden():
    material = oriented_points()
    model = LinearCycle(material.num_points, nan_after=100)

    with pytest.raises(ValueError, match="not finite"):
        material.run(CycleJump(model, num_cycles=1000))


def test_an_error_in_record_is_not_taken_for_a_failed_jump():
    material = oriented_points()
    model = LinearCycle(material.num_points)
    calls = []

    def record(material):
        calls.append(1)
        if len(calls) == 10:
            raise ValueError("a mistake in record")
        return {}

    with pytest.raises(ValueError, match="a mistake in record"):
        material.run(CycleJump(model, num_cycles=1000, record=record))
    assert len(calls) == 10


def test_crystal_plasticity_agrees_with_solving_every_cycle():
    material = polycrystal()
    model = one_cycle(viscoplastic())

    jumped = material.run(CycleJump(model, num_cycles=60))
    solved = every_cycle(material, model, 60)

    assert jumped.state["num_solved_cycles"] < 50
    history = jumped.state["cycle_history"]
    assert len(history) + history.jump.sum() == 60
    assert (history.error_estimate.dropna() <= 0.01).all()
    at_the_peak = material.run(model, output_times=np.array([0.25, 1.0]))
    for label in ("stress", "strain"):
        peak = np.abs(at_the_peak.extract(label).components).max()
        expected = solved.extract(label).components
        assert_allclose(jumped.extract(label).components, expected, atol=0.01 * peak)
    expected = solved.extract("memory").components[:, -1]  # accumulated slip
    assert_allclose(jumped.extract("memory").components[:, -1], expected, rtol=0.02)


def test_too_few_cycles_to_jump_are_all_solved():
    material = polycrystal()
    model = one_cycle(viscoplastic())

    jumped = material.run(CycleJump(model, num_cycles=10))
    solved = every_cycle(material, model, 10)

    assert list(jumped.state["cycle_history"].cycle) == list(range(1, 11))
    assert jumped.state["num_solved_cycles"] == 10
    assert_allclose(
        jumped.extract("memory").components,
        solved.extract("memory").components,
        rtol=1.0e-8,
        atol=1.0e-12,
    )


def test_the_result_can_be_loaded_further():
    model = one_cycle(viscoplastic())
    material = polycrystal().run(CycleJump(model, num_cycles=2))

    further = material.run(model, output_times=np.array([0.25, 1.0]))

    assert further.extract("stress").dims_str == "pt"


def test_elastic_cycles_do_not_change():
    material = polycrystal()
    model = one_cycle(Elastic(STIFFNESS))

    jumped = material.run(CycleJump(model, num_cycles=10_000))

    assert jumped.state["num_solved_cycles"] < 100
    once = material.run(model, remember=True, global_tolerance=1.0e-5)
    assert_allclose(
        jumped.extract("strain").components,
        once.extract("strain").components,
        atol=1.0e-6,
    )


def test_phases_with_different_state_variables():
    rng = np.random.default_rng(1)
    material = polycrystal().create_random_integer_field(
        "phase", low=0, high=2, rng=rng
    )
    constitutive_model = Multiphase.from_material(
        material, "phase", [0, 1], [viscoplastic(), Elastic(STIFFNESS)]
    )
    model = one_cycle(constitutive_model)

    jumped = material.run(CycleJump(model, num_cycles=40))
    solved = every_cycle(material, model, 40)

    assert jumped.state["num_solved_cycles"] < 40
    expected = solved.extract("memory").components
    result = jumped.extract("memory").components
    assert np.array_equal(np.isnan(result), np.isnan(expected))
    plastic = ~np.isnan(expected[:, -1])  # the points that have an accumulated slip
    assert_allclose(result[plastic, -1], expected[plastic, -1], rtol=0.02)


def test_record():
    model = one_cycle(Elastic(STIFFNESS))
    record = lambda material: {
        "stress": material.extract("stress").mean().components[2]
    }

    result = polycrystal().run(CycleJump(model, num_cycles=100, record=record))

    history = result.state["cycle_history"]
    assert list(history.columns) == ["cycle", "jump", "error_estimate", "stress"]
    assert_allclose(history.stress, record(result)["stress"], atol=1.0e-6)


def test_a_written_flow_rule():
    def rule(stress, state):
        mises = np.sqrt(1.5) * stress.dev.norm
        rate = (mises / state["resistance"]) ** 10
        flow = 1.5 * rate / mises * stress.dev
        return flow, {"resistance": 20.0 * (250.0 - state["resistance"]) * rate}

    material = polycrystal()
    model = one_cycle(FlowModel(STIFFNESS, rule, state={"resistance": 180.0}))

    jumped = material.run(CycleJump(model, num_cycles=60))
    solved = every_cycle(material, model, 60)

    assert jumped.state["num_solved_cycles"] < 50
    expected = solved.extract("memory").components[:, -1]  # resistance
    assert_allclose(jumped.extract("memory").components[:, -1], expected, rtol=0.01)


@pytest.mark.parametrize("name", ["remember", "output_times", "postprocessor"])
def test_options_that_cycle_jump_sets_itself(name):
    jump = CycleJump(one_cycle(viscoplastic()), num_cycles=10)

    with pytest.raises(ValueError, match=name):
        polycrystal().run(jump, **{name: None})


@pytest.mark.parametrize("num_cycles", [0, 2.5])
def test_number_of_cycles(num_cycles):
    with pytest.raises(ValueError, match="num_cycles"):
        CycleJump(one_cycle(viscoplastic()), num_cycles=num_cycles)


def test_shortest_max_jump():
    with pytest.raises(ValueError, match="max_jump"):
        CycleJump(one_cycle(viscoplastic()), num_cycles=10, max_jump=2)


def test_takes_a_simulation_of_one_cycle():
    with pytest.raises(ValueError, match="SmallStrainFFT"):
        CycleJump(viscoplastic(), num_cycles=10)
