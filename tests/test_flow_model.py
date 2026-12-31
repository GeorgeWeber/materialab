import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import brentq

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
    SlipSystem,
    Sphere,
)
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    FlowModel,
    LoadSchedule,
    Multiphase,
    SmallStrainFFT,
    perfect_plasticity,
)

SHEAR_MODULUS = 77000.0


@pytest.fixture
def stiffness_tensor():
    return Order4SymmetricTensor.from_cubic_constants(
        C11=243300, C12=156700, C44=117800
    )


@pytest.fixture
def isotropic_stiffness():
    return Order4SymmetricTensor.from_isotropic_constants(
        modulus=200000, shear_modulus=SHEAR_MODULUS
    )


@pytest.fixture
def material():
    rng = np.random.default_rng(0)
    return (
        Material(dimensions=[4, 4, 4])
        .create_voronoi(num_regions=8, rng=rng)
        .assign_random_orientations(rng=rng)
        .create_uniform_field("phase", 1)
    )


@pytest.fixture
def load_schedule():
    return LoadSchedule.from_constant_uniaxial_strain_rate(magnitude=1.0, direction="z")


def creep(stress, state):
    mises = np.sqrt(1.5) * stress.dev.norm
    rate = (mises / 200.0) ** 5
    return 1.5 * rate / mises * stress.dev, {}


def shear(value):
    return Order2SymmetricTensor.from_strain_voigt([0, 0, 0, 0, 0, 2 * value]).repeat(1)


def one_point(constitutive_model, strain, time_increment):
    constitutive_model.initialize(Orientation.identity().repeat(1))
    guess = Order2SymmetricTensor.zero().repeat(1)
    return constitutive_model.calculate_stress_and_tangent(
        strain, guess, time_increment
    )


def test_no_flow_is_elasticity(material, stiffness_tensor, load_schedule):
    def no_flow(stress, state):
        return 0.0 * stress, {}

    settings = dict(load_schedule=load_schedule, end_time=0.001)
    flow_model = SmallStrainFFT(
        constitutive_model=FlowModel(stiffness_tensor, no_flow), **settings
    )
    elastic_model = SmallStrainFFT(
        constitutive_model=Elastic(stiffness_tensor), **settings
    )

    assert_allclose(
        material.run(flow_model).extract("stress").components,
        material.run(elastic_model).extract("stress").components,
        atol=1e-6,
    )


def test_same_answer_as_elastic_viscoplastic(material, stiffness_tensor, load_schedule):
    schmid = SlipSystem.octahedral().schmid_tensor.sym

    def slip(stress, state):
        ratio = stress * schmid / 150.0
        rate = ratio.abs**9 * ratio
        return (rate * schmid).sum("s"), {}

    built_in = ElasticViscoplastic(
        stiffness=stiffness_tensor,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=150.0,
        hardening_function=perfect_plasticity,
        hardening_properties={},
    )
    settings = dict(
        load_schedule=load_schedule, end_time=0.005, initial_time_increment=0.001
    )
    flow_model = SmallStrainFFT(
        constitutive_model=FlowModel(stiffness_tensor, slip), **settings
    )
    built_in_model = SmallStrainFFT(constitutive_model=built_in, **settings)

    assert_allclose(
        material.run(flow_model).extract("stress").components,
        material.run(built_in_model).extract("stress").components,
        atol=0.1,
    )


def test_one_backward_euler_step(isotropic_stiffness):
    strain, time_increment = 0.003, 0.01
    constitutive_model = FlowModel(isotropic_stiffness, creep)

    stress, _, _ = one_point(constitutive_model, shear(strain), time_increment)

    def residual(s):
        flow = np.sqrt(3) / 2 * (np.sqrt(3) * s / 200.0) ** 5
        return s - 2 * SHEAR_MODULUS * (strain - time_increment * flow)

    expected = brentq(residual, 0, 2 * SHEAR_MODULUS * strain, xtol=1e-12)
    assert_allclose(stress.stress_voigt[0, 5], expected, rtol=1e-5)


def test_state_is_taken_at_the_end_of_the_step(isotropic_stiffness):
    strain, time_increment = 0.003, 0.01

    def hardening_creep(stress, state):
        mises = np.sqrt(1.5) * stress.dev.norm
        rate = (mises / state["resistance"]) ** 5
        flow = 1.5 * rate / mises * stress.dev
        return flow, {"resistance": 5000.0 * rate}

    constitutive_model = FlowModel(
        isotropic_stiffness, hardening_creep, state={"resistance": 200.0}
    )

    stress, _, _ = one_point(constitutive_model, shear(strain), time_increment)
    constitutive_model.update_state_variables()

    def resistance(s):
        return brentq(
            lambda g: g - 200.0 - 5000.0 * time_increment * (np.sqrt(3) * s / g) ** 5,
            200.0,
            1e4,
            xtol=1e-12,
        )

    def residual(s):
        flow = np.sqrt(3) / 2 * (np.sqrt(3) * s / resistance(s)) ** 5
        return s - 2 * SHEAR_MODULUS * (strain - time_increment * flow)

    expected = brentq(residual, 0, 2 * SHEAR_MODULUS * strain, xtol=1e-12)
    assert_allclose(stress.stress_voigt[0, 5], expected, rtol=1e-4)
    assert_allclose(
        constitutive_model.state_variables["resistance"].components,
        resistance(expected),
        rtol=1e-4,
    )


def test_state_that_acts_strongly_on_itself(isotropic_stiffness):
    strain, time_increment = 0.0022, 0.001

    def softening_creep(stress, state):
        mises = np.sqrt(1.5) * stress.dev.norm
        rate = (mises / state["strength"]) ** 10
        flow = 1.5 * rate / mises * stress.dev
        return flow, {"strength": -500.0 * (state["strength"] - 50.0) * rate}

    constitutive_model = FlowModel(
        isotropic_stiffness, softening_creep, state={"strength": 400.0}
    )

    stress, _, converged = one_point(constitutive_model, shear(strain), time_increment)
    constitutive_model.update_state_variables()

    assert converged
    # The answer satisfies both equations of the backward Euler step
    tau = stress.stress_voigt[0, 5]
    strength = constitutive_model.state_variables["strength"].components[0]
    rate = (np.sqrt(3) * tau / strength) ** 10
    flow = np.sqrt(3) / 2 * rate
    assert_allclose(
        tau, 2 * SHEAR_MODULUS * (strain - time_increment * flow), rtol=1e-3
    )
    assert_allclose(
        strength, 400.0 - 500.0 * time_increment * (strength - 50.0) * rate, rtol=1e-3
    )


def test_large_step_from_zero_stress(isotropic_stiffness):
    constitutive_model = FlowModel(isotropic_stiffness, creep)

    stress, _, converged = one_point(constitutive_model, shear(0.05), 1.0)

    assert converged
    assert 0 < stress.stress_voigt[0, 5] < 200.0


def test_tangent(isotropic_stiffness):
    constitutive_model = FlowModel(isotropic_stiffness, creep)
    strain = Order2SymmetricTensor([[0.002, -0.001, 0.0, 0.001, 0.0, 0.0015]])

    _, tangent, _ = one_point(constitutive_model, strain, 0.01)

    difference = 1e-6
    for j in range(6):
        nudged = strain.components.copy()
        nudged[0, j] += difference
        high, _, _ = one_point(constitutive_model, Order2SymmetricTensor(nudged), 0.01)
        nudged[0, j] -= 2 * difference
        low, _, _ = one_point(constitutive_model, Order2SymmetricTensor(nudged), 0.01)
        assert_allclose(
            tangent.components[0, :, j],
            (high.components - low.components)[0] / (2 * difference),
            rtol=1e-2,
            atol=100.0,
        )


def test_tensor_state_and_multiphase(material, isotropic_stiffness, load_schedule):
    def kinematic_hardening(stress, state):
        effective = stress.dev - state["backstress"]
        mises = np.sqrt(1.5) * effective.norm
        rate = (mises / 200.0) ** 10
        flow = 1.5 * rate / mises * effective
        return flow, {"backstress": 2000.0 * flow - 100.0 * rate * state["backstress"]}

    constitutive_model = FlowModel(
        isotropic_stiffness,
        kinematic_hardening,
        state={"backstress": Order2SymmetricTensor.zero()},
    )
    material = material.insert_feature(
        Sphere(radius=1.5, centroid=[1.5, 1.5, 1.5]), fields={"phase": 2}
    )
    constitutive_model = Multiphase.from_material(
        material, "phase", [1, 2], [constitutive_model, Elastic(isotropic_stiffness)]
    )
    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=0.005,
        initial_time_increment=0.001,
        constitutive_model=constitutive_model,
    )

    material = material.run(model, output_variables=["plastic_strains", "backstress"])

    backstress = material.extract("backstress")
    elastic = material.extract("phase") == 2
    assert np.all(backstress.norm.components[~elastic] > 0)
    assert np.all(backstress.norm.components[elastic] == 0)
    assert_allclose(backstress.trace.components, 0, atol=1e-8)


@pytest.mark.parametrize(
    "result, message",
    [
        (lambda stress: stress, "must return"),
        (lambda stress: (stress.dev.norm, {}), "must return"),
        (lambda stress: (0.0 * stress, {"wear": Scalar(np.ones(3), "s")}), "shape"),
        (lambda stress: (stress * Scalar(np.ones(3), "s"), {"wear": 0.0}), "sum"),
        (lambda stress: (np.nan * stress, {"wear": 0.0}), "NaN"),
    ],
)
def test_wrong_flow_rule(isotropic_stiffness, result, message):
    constitutive_model = FlowModel(
        isotropic_stiffness,
        lambda stress, state: result(stress),
        state={"wear": 0.0},
    )

    with pytest.raises(ValueError, match=message):
        one_point(constitutive_model, shear(0.001), 0.001)


def hardening_creep(stress, state):
    mises = np.sqrt(1.5) * stress.dev.norm
    rate = (mises / state["resistance"]) ** 5
    flow = 1.5 * rate / mises * stress.dev
    return flow, {"resistance": 5000.0 * rate}


def test_starting_state_of_whole_numbers(isotropic_stiffness):
    resistances = []
    for start in (200, 200.0):
        constitutive_model = FlowModel(
            isotropic_stiffness, hardening_creep, state={"resistance": start}
        )
        one_point(constitutive_model, shear(0.003), 0.01)
        constitutive_model.update_state_variables()
        resistance = constitutive_model.state_variables["resistance"]
        resistances.append(resistance.components[0])

    assert resistances[0] == resistances[1] > 200.1


def test_starting_state_for_each_point(isotropic_stiffness):
    starts = np.array([150.0, 200.0, 300.0])
    strain = Order2SymmetricTensor(np.tile(shear(0.003).components, (3, 1)))
    constitutive_model = FlowModel(
        isotropic_stiffness, hardening_creep, state={"resistance": Scalar(starts)}
    )
    constitutive_model.initialize(Orientation.identity().repeat(3))

    stress, _, _ = constitutive_model.calculate_stress_and_tangent(
        strain, Order2SymmetricTensor.zero().repeat(3), 0.01
    )

    for i, start in enumerate(starts):
        uniform = FlowModel(
            isotropic_stiffness, hardening_creep, state={"resistance": start}
        )
        expected, _, _ = one_point(uniform, shear(0.003), 0.01)
        assert_allclose(stress.components[i], expected.components[0], rtol=1e-4)
    with pytest.raises(ValueError, match="3 points"):
        constitutive_model.initialize(Orientation.identity().repeat(2))


@pytest.mark.parametrize(
    "name", ["orientations", "plastic_strains", "stress", "_state"]
)
def test_names_the_state_cannot_have(isotropic_stiffness, name):
    with pytest.raises(ValueError, match=name):
        FlowModel(isotropic_stiffness, creep, state={name: 0.0})


def test_no_strain_at_zero_stress(stiffness_tensor):
    schmid = SlipSystem.octahedral().schmid_tensor.sym

    def slip(stress, state):
        ratio = stress * schmid / 150.0
        rate = ratio.abs**9 * ratio
        return (rate * schmid).sum("s"), {}

    stress, _, converged = one_point(
        FlowModel(stiffness_tensor, slip), shear(0.0), 0.001
    )

    assert converged
    assert_allclose(stress.components, 0, atol=1e-3)


def test_state_that_flows_at_zero_stress(isotropic_stiffness):
    def creep_from_backstress(stress, state):
        effective = stress.dev - state["backstress"]
        mises = np.sqrt(1.5) * effective.norm
        flow = 1.5 * (mises / 200.0) ** 5 / mises * effective
        return flow, {"backstress": 0.0 * flow}

    backstress = Order2SymmetricTensor([100.0, -50.0, -50.0, 0.0, 0.0, 0.0])
    constitutive_model = FlowModel(
        isotropic_stiffness, creep_from_backstress, state={"backstress": backstress}
    )

    stress, _, converged = one_point(constitutive_model, shear(0.0), 1.0)

    assert converged
    # The strain is zero, so the stress is what undoing the flow costs
    flow, _ = creep_from_backstress(stress, {"backstress": backstress.repeat(1)})
    expected = isotropic_stiffness @ (-1.0 * flow)
    assert_allclose(stress.components, expected.components, atol=1e-2)


@pytest.mark.parametrize(
    "rate", [0.0, Scalar(np.zeros(1)), np.zeros(1), Scalar(np.zeros((1, 12)), "ps")]
)
def test_forms_a_rate_can_take(isotropic_stiffness, rate):
    def with_resistances(stress, state):
        return creep(stress, state)[0], {"resistance": rate}

    constitutive_model = FlowModel(
        isotropic_stiffness,
        with_resistances,
        state={"resistance": Scalar(150.0 * np.ones(12), "s")},
    )

    _, _, converged = one_point(constitutive_model, shear(0.001), 0.001)

    assert converged


def test_every_state_needs_a_rate(isotropic_stiffness):
    constitutive_model = FlowModel(isotropic_stiffness, creep, state={"damage": 0.0})

    with pytest.raises(ValueError, match="damage"):
        one_point(constitutive_model, shear(0.001), 0.001)


def test_parameters_of_state_can_be_per_slip_system(stiffness_tensor):
    schmid = SlipSystem.octahedral().schmid_tensor.sym

    def slip(stress, state):
        ratio = stress * schmid / state["resistance"]
        rate = ratio.abs**9 * ratio
        total = rate.abs.sum("s")
        return (rate * schmid).sum("s"), {"resistance": 100.0 * total}

    constitutive_model = FlowModel(
        stiffness_tensor,
        slip,
        state={"resistance": Scalar(150.0 * np.ones(12), "s")},
    )

    one_point(constitutive_model, shear(0.003), 0.001)
    constitutive_model.update_state_variables()

    resistance = constitutive_model.state_variables["resistance"]
    assert resistance.components.shape == (1, 12)
    assert np.all(resistance.components > 150.0)
