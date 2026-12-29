"""The physics checks, on every shipped constitutive model and on broken copies."""

import inspect

import numpy as np
import pytest
from materialite.laws import check_laws
from materialite.models import DecoupledCrystalElasticity, TaylorModel
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    Multiphase,
    armstrong_frederick,
    linear,
    perfect_plasticity,
    voce,
)

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
    SlipSystem,
    Vector,
)

CUBIC = Order4SymmetricTensor.from_cubic_constants(168e3, 121e3, 75e3)
EXPANSION = Order2SymmetricTensor([1.7e-5] * 3 + [0.0] * 3)
VOCE = {"tau_1": 30.0, "theta_0": 2000.0, "theta_1": 100.0}
LINEAR = {"hardening_rate": 500.0}
ELASTIC_CLAIMS = {"symmetry": "cubic", "elastic": True}
CRYSTAL_CLAIMS = {"symmetry": "cubic", "plastic": True}
J2_CLAIMS = {"symmetry": "isotropic", "plastic": True, "rate_independent": True}


def crystal(
    hardening=perfect_plasticity,
    properties=None,
    slip_systems=None,
    cls=ElasticViscoplastic,
    **kwargs,
):
    return cls(
        CUBIC,
        slip_systems or SlipSystem.octahedral(),
        1.0,
        20.0,
        100.0,
        hardening,
        properties,
        **kwargs,
    )


def isotropic(
    hardening=perfect_plasticity, properties=None, cls=IsotropicElasticPlastic
):
    return cls(150000.0, 60000.0, 150.0, hardening, properties)


class Implicit(IsotropicElasticPlastic):
    """IsotropicElasticPlastic with the hardening solved inside the step.

    A control: it shows that a von Mises model can obey every law.
    """

    def calculate_stress_and_tangent(self, strains, guess_stresses, time_increment):
        state = self.state_variables
        mu, bulk = self.shear_modulus, self.bulk_modulus
        one = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        strain = (strains - state["old_plastic_strains"]).components
        volume = strain @ one
        trial = 2 * mu * (strain - volume[:, None] / 3 * one)
        length = np.linalg.norm(trial, axis=1)
        mises = np.sqrt(1.5) * length
        direction = trial / np.maximum(length, 1e-300)[:, None]

        def yield_stress(increment):
            value = self.hardening_function(
                self.hardening_properties,
                state["old_eq_plastic_strains"],
                state["old_yield_stresses"],
                Scalar(increment / time_increment, "p"),
                time_increment,
            )
            return np.broadcast_to(value.components, mises.shape)

        def excess(increment):
            return mises - 3 * mu * increment - yield_stress(increment)

        before, excess_before = np.zeros_like(mises), excess(np.zeros_like(mises))
        flows = excess_before > 0
        increment = np.where(flows, excess_before / (3 * mu), 0.0)
        for _ in range(50):  # secant iterations
            value = excess(increment)
            step = increment - before
            slope = np.where(step != 0, (value - excess_before) / (step + 1e-300), 0)
            slope = np.where(slope != 0, slope, -3 * mu)
            before, excess_before = increment, value
            increment = np.where(flows, increment - value / slope, 0.0)
            if np.abs(increment - before).max() < 1e-14:
                break

        ratio = 3 * mu * increment / np.maximum(mises, 1e-300)
        yields = np.array(yield_stress(increment))
        hardening = (yield_stress(increment + 1e-7) - yields) / 1e-7
        stress = (1 - ratio)[:, None] * trial + (bulk * volume)[:, None] * one
        plastic = state["old_plastic_strains"].components + (
            1.5 * increment[:, None] * trial / np.maximum(mises, 1e-300)[:, None]
        )
        stored = yields
        state["plastic_strains"] = Order2SymmetricTensor(plastic)
        state["eq_plastic_strains"] = Scalar(
            state["old_eq_plastic_strains"].components + increment
        )
        state["yield_stresses"] = Scalar(stored)

        deviator = np.eye(6) - np.outer(one, one) / 3
        softening = np.where(flows, 3 * mu / (3 * mu + hardening) - ratio, 0.0)
        tangent = (
            bulk * np.outer(one, one)
            + 2 * mu * (1 - ratio)[:, None, None] * deviator
            - 2
            * mu
            * softening[:, None, None]
            * direction[:, :, None]
            * direction[:, None, :]
        )
        return Order2SymmetricTensor(stress), Order4SymmetricTensor(tangent), 1


def edited(cls, *edits):
    """A copy of a class with a few lines changed, the way bugs happen."""
    source = inspect.getsource(cls)
    for old, new in edits:
        assert source.count(old) == 1, f"{old!r} is not in {cls.__name__} exactly once"
        source = source.replace(old, new)
    namespace = dict(vars(inspect.getmodule(cls)), Orientation=Orientation)
    exec(source, namespace)
    return namespace[cls.__name__]


def _bent_slip_systems():
    octahedral = SlipSystem.octahedral()
    directions = octahedral.direction.components.copy()
    directions[0] = [1.0, 0.0, 0.0]  # not in the (1 1 -1) plane
    return SlipSystem(octahedral.normal, Vector(directions, "s"))


def _eleven_slip_systems():
    octahedral = SlipSystem.octahedral()
    return SlipSystem(octahedral.normal[:11], octahedral.direction[:11])


def _lopsided_hardening():
    matrix = np.full((12, 12), 1.4) - 0.4 * np.eye(12)
    matrix[0, 5] = 6.0  # one latent hardening coefficient mistyped
    return crystal(linear, {"hardening_rate": 2000.0, "hardening_matrix": matrix})


# name: (how to build it, what it claims, a law that must catch it)
BROKEN = {
    "stiffness never rotated": (
        lambda: edited(
            Elastic,
            (
                "self.stiffness.rotate(orientations)",
                "self.stiffness.rotate("
                "Orientation(np.tile(np.eye(3), (len(orientations), 1, 1))))",
            ),
        )(CUBIC),
        ELASTIC_CLAIMS,
        "frame",
    ),
    "stiffness rotated the wrong way": (
        lambda: edited(
            Elastic,
            (
                "self.stiffness.rotate(orientations)",
                "self.stiffness.rotate(orientations.inv)",
            ),
        )(CUBIC),
        ELASTIC_CLAIMS,
        "frame",
    ),
    "one stiffness entry off": (
        lambda: edited(
            Elastic,
            (
                'return self.state_variables["stiffnesses"]',
                'self.state_variables["stiffnesses"].components[:, 0, 1] *= 1.3\n'
                '        return self.state_variables["stiffnesses"]',
            ),
        )(CUBIC),
        ELASTIC_CLAIMS,
        "conservative",
    ),
    "state saved while only being asked": (
        lambda: isotropic(
            linear,
            LINEAR,
            edited(
                Implicit,
                (
                    "        return Order2SymmetricTensor(stress)",
                    "        self.update_state_variables()\n"
                    "        return Order2SymmetricTensor(stress)",
                ),
            ),
        ),
        J2_CLAIMS,
        "pure_trial",
    ),
    "points share their hardening": (
        lambda: isotropic(
            linear,
            {"hardening_rate": 1.0e4},
            edited(
                Implicit,
                ("stored = yields", "stored = np.full_like(yields, yields.max())"),
            ),
        ),
        J2_CLAIMS,
        "local",
    ),
    "sign error in the radial return": (
        lambda: isotropic(
            cls=edited(
                Implicit,
                ("(1 - ratio)[:, None] * trial", "(1 + ratio)[:, None] * trial"),
            )
        ),
        J2_CLAIMS,
        "coarse_steps",
    ),
    "wrong factor in the plastic strain": (
        lambda: isotropic(cls=edited(Implicit, ("1.5 * increment", "1.0 * increment"))),
        J2_CLAIMS,
        "coarse_steps",
    ),
    "wrong sign in the tangent": (
        lambda: isotropic(
            cls=edited(Implicit, ("- 2\n            * mu", "+ 2\n            * mu"))
        ),
        J2_CLAIMS,
        "tangent",
    ),
    "strain not turned into the crystal frame": (
        lambda: crystal(
            cls=edited(
                ElasticViscoplastic,
                ("strains = strains.rotate(orientations.inv)", "pass"),
            )
        ),
        CRYSTAL_CLAIMS,
        "frame",
    ),
    "hardening saved while only being asked": (
        lambda: crystal(
            linear,
            {"hardening_rate": 2000.0},
            cls=edited(
                ElasticViscoplastic,
                (
                    'self.state_variables["_plastic_strains"] = plastic_strains\n',
                    'self.state_variables["old_slip_resistances"] = slip_resistances\n'
                    '        self.state_variables["_plastic_strains"] = plastic_strains\n',
                ),
            ),
        ),
        CRYSTAL_CLAIMS,
        "pure_trial",
    ),
    "plastic strain never saved": (
        lambda: crystal(
            cls=edited(
                ElasticViscoplastic,
                (
                    'self.state_variables["_old_plastic_strains"] = '
                    "reference_plastic_strains.copy()",
                    "pass",
                ),
            )
        ),
        CRYSTAL_CLAIMS,
        "converges",
    ),
    "time step forgotten": (
        lambda: crystal(
            cls=edited(
                ElasticViscoplastic,
                ('.sum("s") * time_increment', '.sum("s") * 1.0e-3'),
                (
                    "+ time_increment\n            * stiffnesses",
                    "+ 1.0e-3\n            * stiffnesses",
                ),
            )
        ),
        CRYSTAL_CLAIMS,
        "converges",
    ),
    "slip direction out of its plane": (
        lambda: crystal(slip_systems=_bent_slip_systems()),
        CRYSTAL_CLAIMS,
        "keeps_volume",
    ),
    "one slip system missing": (
        lambda: crystal(slip_systems=_eleven_slip_systems()),
        CRYSTAL_CLAIMS,
        "symmetry",
    ),
    "one hardening coefficient mistyped": (
        _lopsided_hardening,
        CRYSTAL_CLAIMS,
        "symmetry",
    ),
}

# Self-consistent but wrong: no law of this kind can see them.
UNSEEN = {
    "shear stiffness doubled": (
        lambda: Elastic(
            Order4SymmetricTensor.from_cubic_constants(168e3, 121e3, 150e3)
        ),
        ELASTIC_CLAIMS,
    ),
    "yield stress halved": (
        lambda: Implicit(150000.0, 60000.0, 75.0, perfect_plasticity, None),
        J2_CLAIMS,
    ),
    "rate exponent mistyped": (
        lambda: ElasticViscoplastic(
            CUBIC, SlipSystem.octahedral(), 1.0, 2.0, 100.0, perfect_plasticity, None
        ),
        CRYSTAL_CLAIMS,
    ),
}


def two_phases():
    return Multiphase(
        [1, 2],
        [Elastic(CUBIC), crystal()],
        [np.array([0, 1]), np.array([2, 3])],
        4,
    )


@pytest.mark.parametrize(
    "model, claims",
    [
        (Elastic(CUBIC, EXPANSION), ELASTIC_CLAIMS),
        (crystal(thermal_expansion_coefficients=EXPANSION), CRYSTAL_CLAIMS),
        (crystal(voce, VOCE), CRYSTAL_CLAIMS),
        (crystal(linear, LINEAR), CRYSTAL_CLAIMS),
        (two_phases(), {"symmetry": "cubic"}),
    ],
    ids=["elastic", "crystal", "crystal-voce", "crystal-linear", "multiphase"],
)
def test_shipped_model_obeys_its_laws(model, claims):
    check_laws(model, cases=3, **claims).assert_ok()


def test_hexagonal_crystal_has_hexagonal_symmetry_and_not_cubic():
    stiffness = Order4SymmetricTensor.from_transverse_isotropic_constants(
        162e3, 92e3, 69e3, 181e3, 47e3
    )
    systems = SlipSystem.basal().concatenate(SlipSystem.prismatic())
    model = ElasticViscoplastic(
        stiffness, systems, 1.0, 20.0, 100.0, perfect_plasticity, None
    )
    check_laws(model, symmetry="hexagonal", plastic=True, cases=3).assert_ok()
    claimed = check_laws(Elastic(stiffness), symmetry="cubic", only=["symmetry"])
    assert claimed.failures == {"symmetry"}


def test_armstrong_frederick_crystal_obeys_its_laws_up_to_solver_tolerance():
    model = crystal(
        armstrong_frederick, {"direct_hardening": 1000.0, "dynamic_recovery": 5.0}
    )
    check_laws(model, cases=3, **CRYSTAL_CLAIMS).assert_ok()


@pytest.mark.parametrize(
    "hardening, properties",
    [(linear, {"hardening_rate": 1.0e4}), (voce, VOCE)],
    ids=["linear", "voce"],
)
def test_isotropic_plasticity_hardening_lags_one_step(hardening, properties):
    """Known findings in the shipped model, recorded so that a fix shows here.

    on_surface: a step is solved with the yield stress from the step before.
    local: a point with no deviatoric strain becomes NaN next to a yielding one.
    """
    report = check_laws(isotropic(hardening, properties), cases=3, **J2_CLAIMS)
    assert report.failures == {"local"}
    assert report.warnings == {"on_surface"}


def test_isotropic_plasticity_without_hardening():
    report = check_laws(isotropic(), cases=3, **J2_CLAIMS)
    assert report.failures == {"local"}


@pytest.mark.parametrize(
    "hardening, properties",
    [(perfect_plasticity, None), (linear, {"hardening_rate": 1.0e4}), (voce, VOCE)],
    ids=["perfect", "linear", "voce"],
)
def test_implicit_von_mises_obeys_every_law(hardening, properties):
    model = isotropic(hardening, properties, Implicit)
    report = check_laws(model, **J2_CLAIMS)
    report.assert_ok()
    assert not report.warnings


@pytest.mark.parametrize("name", BROKEN)
def test_broken_copy_is_caught(name):
    build, claims, law = BROKEN[name]
    report = check_laws(build(), cases=3, only=[law], **claims)
    assert report.failures | report.warnings == {law}, str(report)


@pytest.mark.parametrize("name", UNSEEN)
def test_wrong_constants_cannot_be_seen(name):
    build, claims = UNSEEN[name]
    check_laws(build(), cases=3, **claims).assert_ok()


def test_counterexample_is_small_and_replays():
    build, claims, law = BROKEN["stiffness never rotated"]
    model = build()
    case = check_laws(model, only=[law], **claims)[law].case
    assert len(case.strains) == 1
    assert np.count_nonzero(case.strains) == 1
    assert case.stresses(model).shape == (1, 6)


class _FromModel:
    """Lets a Model that only maps strain to stress take the laws."""

    def __init__(self, stress_field):
        self.stress_field = stress_field

    def initialize(self, orientations):
        self.orientations = orientations
        return Order4SymmetricTensor(np.zeros((len(orientations), 6, 6)))

    def calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
        stress = self.stress_field(self.orientations, strain)
        return stress, Order4SymmetricTensor(np.zeros((len(stress), 6, 6))), 1

    def update_state_variables(self):
        pass


def _material(orientations):
    return Material(dimensions=[len(orientations), 1, 1]).create_fields(
        {"orientation": orientations}
    )


def _taylor(orientations, strain):
    applied = Order2SymmetricTensor(strain.components[0]).dev
    return TaylorModel(applied)(_material(orientations)).extract("stress")


def _decoupled(orientations, strain):
    material = _material(orientations).create_uniform_field("stiffness", CUBIC)
    applied = Order2SymmetricTensor(strain.components[0])
    return DecoupledCrystalElasticity(applied)(material).extract("stress")


@pytest.mark.parametrize("stress_field", [_taylor, _decoupled])
def test_stress_only_models_turn_with_the_crystal(stress_field):
    report = check_laws(
        _FromModel(stress_field),
        symmetry="cubic",
        only=["frame", "symmetry"],
        strain=1.0e-3,
    )
    report.assert_ok()


def test_claims_that_contradict_each_other_are_refused():
    with pytest.raises(ValueError):
        check_laws(Elastic(CUBIC), elastic=True, plastic=True)
