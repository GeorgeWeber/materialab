"""Dendrite tips and growth laws against closed forms and published numbers."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import exp1, expn

from materialite.alloy import (
    ALLOYS,
    DiluteAlloy,
    PowerLaw,
    Solute,
    TabulatedLaw,
    _interface,
    _solutal_stability,
    _thermal_stability,
    absolute_stability,
    constitutional_limit,
    growth_law,
    ivantsov,
    tip_kinetics,
)

NI_NB = ALLOYS["Ni-5Nb"]
NI_MO_AL = ALLOYS["Ni-22.2Mo-2.8Al"]
NB = NI_NB.solutes[0]


def straight_law(above="warn"):
    """speed = undercooling ** 2 between 1 and 10 K."""
    undercoolings = np.linspace(1.0, 10.0, 10)
    return TabulatedLaw(undercoolings, undercoolings**2.0, above)


# The alloy


def test_liquidus_and_solidus():
    assert NI_NB.liquidus == pytest.approx(1609.0)
    freezing_range = 10.5 * 5.0 * (1.0 - 0.48) / 0.48
    assert NI_NB.liquidus - NI_NB.solidus == pytest.approx(freezing_range)
    # Table 1 of Tourret et al. 2023 gives 1675 K along with the slopes
    assert NI_MO_AL.liquidus == pytest.approx(1675.0, abs=0.5)


def test_composition_moves_the_liquidus():
    richer = NI_NB.with_composition(Nb=6.0)
    assert richer.liquidus == pytest.approx(NI_NB.liquidus - 10.5)
    assert richer.name == "Ni-5Nb (Nb=6)"
    speed = [0.01, 0.1]
    more = tip_kinetics(richer, speed, 1.0e6).undercooling
    assert np.all(more > tip_kinetics(NI_NB, speed, 1.0e6).undercooling)
    with pytest.raises(ValueError, match="no solute"):
        NI_NB.with_composition(Al=1.0)


def test_solutes_that_make_no_sense_are_refused():
    with pytest.raises(ValueError, match="contradict"):
        Solute("X", 1.0, k=1.2, slope=-3.0, diffusivity=1.0e-9)
    with pytest.raises(ValueError, match="k above 0"):
        Solute("X", 1.0, k=1.0, slope=-3.0, diffusivity=1.0e-9)
    with pytest.raises(ValueError, match="trapping speed"):
        Solute("X", 1.0, 0.5, -3.0, 1.0e-9, trapping_speed=0.0)


def test_diffusivity_with_an_activation_energy():
    solute = Solute("X", 1.0, 0.5, -3.0, diffusivity=2.0e-7, activation=6.0e4)
    ratio = solute.get_diffusivity(1600.0) / solute.get_diffusivity(1500.0)
    exact = np.exp(6.0e4 / 8.314462618 * (1.0 / 1500.0 - 1.0 / 1600.0))
    assert ratio == pytest.approx(exact)
    assert NB.get_diffusivity(1000.0) == NB.diffusivity


# The interface


def test_trapping_against_published_values():
    # Table 3 of Yu et al. 2021 for Ni-Nb: k and slope at three speeds
    _, _, k, slope = _interface(NI_NB, [0.02, 0.05, 0.075], 1609.0)[0]
    assert_allclose(k, [0.496, 0.519, 0.536], atol=6.0e-4)
    assert_allclose(slope, [-10.505, -10.531, -10.564], atol=6.0e-4)


@pytest.mark.parametrize("drag", [0.0, 24.0 / 35.0])
def test_trapping_goes_from_equilibrium_to_no_partition(drag):
    _, _, k, slope = _interface(NI_NB, [1.0e-9, 1.0e6], 1609.0, drag=drag)[0]
    assert_allclose(k, [NB.k, 1.0], rtol=1.0e-5)
    # With k = 1, the two lines meet at slope * ln(k) / (k - 1)
    together = NB.slope * np.log(NB.k) / (NB.k - 1.0)
    assert_allclose(slope, [NB.slope, together], rtol=1.0e-5)


def test_default_trapping_speed():
    metal = replace(NI_NB, solutes=(replace(NB, trapping_speed=None),))
    estimate = 0.207 * np.log(1.0 / 0.48) / 0.52 * 3.0e-9 / 1.0e-9
    k = _interface(metal, estimate, 1609.0)[0][2]
    assert k == pytest.approx((0.48 + 1.0) / 2.0)


# Dendrite tips


def test_ivantsov_function():
    P = np.array([1.0e-3, 0.1, 1.0, 10.0, 100.0])
    assert_allclose(ivantsov(P), P * np.exp(P) * exp1(P), rtol=1.0e-12)
    # E2(P) = exp(-P) - P E1(P)
    assert_allclose(ivantsov(P), 1.0 - np.exp(P) * expn(2, P), rtol=1.0e-9)
    tiny = 1.0e-7
    assert_allclose(ivantsov(tiny), -tiny * (np.log(tiny) + np.euler_gamma), rtol=1e-5)
    assert_allclose(ivantsov(1.0e4), 1.0 - 1.0e-4 + 2.0e-8, atol=1.0e-11)
    assert_allclose(ivantsov(299.999), ivantsov(300.0), rtol=1.0e-7)
    assert_array_equal(ivantsov([0.0, np.inf]), [0.0, 1.0])


def test_stability_functions():
    for function in (lambda P: _solutal_stability(P, 0.48), _thermal_stability):
        value = function(np.geomspace(1.0e-4, 1.0e5, 60))
        assert np.all(np.diff(value) < 0)
        assert_allclose(value[[0, -1]], [1.0, 0.0], atol=1.0e-3)
    # As written in equation 7 of Ramirez and Beckermann 2005
    P, k = np.array([0.3, 3.0, 30.0]), 0.3
    root = np.sqrt(1.0 + (2.0 * np.pi / P) ** 2.0)
    exact = 1.0 + 2.0 * k / (1.0 - 2.0 * k - root)
    assert_allclose(_solutal_stability(P, k), exact, rtol=1.0e-10)


def test_slow_tips_follow_the_closed_form():
    # For small Peclet numbers, the balance is 4 pi^2 Gamma / R^2 = V |m| c (1 - k) / D
    V = np.geomspace(1.0e-7, 1.0e-5, 9)
    tip = tip_kinetics(NI_NB, V, trapping=False)
    drive = 10.5 * 5.0 * 0.52 * V / NB.diffusivity
    exact = 2.0 * np.pi * np.sqrt(NI_NB.gibbs_thomson / drive)
    assert_allclose(tip.radius, exact, rtol=0.03)
    assert_allclose(tip.curvature, 2.0 * NI_NB.gibbs_thomson / tip.radius)
    assert_allclose(tip.attachment, V / 0.7)
    assert tip_kinetics(NI_NB, 1.0e-9).undercooling[0] < 0.2


def test_columnar_tip_solves_the_published_equation():
    # Equations 5 to 8 of Tourret et al. 2023, written out for one solute
    V, G, k = np.geomspace(1.0e-3, 0.3, 9), 2.0e6, NB.k
    tip = tip_kinetics(NI_NB, V, G, trapping=False)
    R, P = tip.radius, tip.radius * V / (2.0 * NB.diffusivity)
    xi = 1.0 - 2.0 * k / (np.sqrt(1.0 + (2.0 * np.pi / P) ** 2.0) - 1.0 + 2.0 * k)
    build_up = 1.0 - (1.0 - k) * P * np.exp(P) * exp1(P)
    solute = 2.0 / R * P * NB.slope * NB.content * (1.0 - k) * xi / build_up
    capillarity = 4.0 * np.pi**2.0 * NI_NB.gibbs_thomson / R**2.0
    assert_allclose(capillarity + G, -solute, rtol=1.0e-8)
    temperature = (
        NI_NB.solvent_melting
        + NB.slope * NB.content / build_up
        - 2.0 * NI_NB.gibbs_thomson / R
        - V / NI_NB.kinetic_coefficient
    )
    assert_allclose(NI_NB.liquidus - tip.undercooling, temperature, rtol=1.0e-12)


def test_free_tip_solves_the_published_equation():
    # Equations 6 to 8 of Ramirez and Beckermann 2005
    V, k, s = np.geomspace(1.0e-5, 1.0e-2, 7), NB.k, 1.0 / (4.0 * np.pi**2.0)
    tip = tip_kinetics(NI_NB, V, free=True, trapping=False)
    unit = NI_NB.latent_heat / NI_NB.heat_capacity
    heat = tip.radius * V / (2.0 * NI_NB.thermal_diffusivity)
    P = tip.radius * V / (2.0 * NB.diffusivity)
    xi_heat = 1.0 - 1.0 / np.sqrt(1.0 + 1.0 / (s * heat**2.0))
    xi = 1.0 + 2.0 * k / (1.0 - 2.0 * k - np.sqrt(1.0 + 1.0 / (s * P**2.0)))
    solute = -NB.slope * NB.content * (1.0 - k) / unit / (1.0 - (1.0 - k) * ivantsov(P))
    selected = NI_NB.gibbs_thomson / unit / s / (heat * xi_heat + 2.0 * xi * P * solute)
    assert_allclose(tip.radius, selected, rtol=1.0e-8)
    assert_allclose(tip.thermal, unit * ivantsov(heat))


def test_free_dendrite_without_latent_heat_is_a_columnar_one():
    V = np.geomspace(1.0e-4, 0.1, 10)
    cold = tip_kinetics(replace(NI_NB, latent_heat=0.0), V, free=True)
    assert_allclose(cold.undercooling, tip_kinetics(NI_NB, V).undercooling, rtol=1e-8)
    hot = tip_kinetics(NI_NB, V, free=True)
    assert np.all(hot.undercooling > cold.undercooling)
    with pytest.raises(ValueError, match="latent heat"):
        tip_kinetics(NI_MO_AL, V, free=True)


def test_two_halves_of_a_solute_act_as_one():
    half = replace(NB, content=2.5)
    two = replace(NI_NB, solutes=(half, replace(half, name="the rest")))
    V = np.geomspace(1.0e-3, 0.3, 8)
    one = tip_kinetics(NI_NB, V, 1.0e6)
    assert_allclose(tip_kinetics(two, V, 1.0e6).undercooling, one.undercooling)


def test_largest_dendrite_speeds_of_a_published_case():
    # Section 4.3 of Tourret et al. 2023: 0.120 m/s, 0.122 m/s with solute drag, and 0.173 m/s
    # with the properties at equilibrium
    V = np.geomspace(0.08, 0.25, 800)
    for options, published in [
        ({}, 0.120),
        ({"drag": 24.0 / 35.0}, 0.122),
        ({"trapping": False}, 0.173),
    ]:
        tip = tip_kinetics(NI_MO_AL, V, 1.0e4, **options)
        assert V[~tip.planar].max() == pytest.approx(published, rel=0.02)


@pytest.mark.parametrize("trapping", [False, True])
def test_front_is_planar_above_absolute_stability(trapping):
    limit = absolute_stability(NI_NB, trapping)
    tip = tip_kinetics(NI_NB, limit * np.array([0.98, 1.02]), trapping=trapping)
    assert_array_equal(tip.planar, [False, True])


def test_limits_of_a_binary():
    # Ghosh et al. 2017: V = freezing range * D / (k Gamma), and V = G D / freezing range
    freezing_range = NI_NB.liquidus - NI_NB.solidus
    exact = freezing_range * NB.diffusivity / (NB.k * NI_NB.gibbs_thomson)
    assert absolute_stability(NI_NB, trapping=False) == pytest.approx(exact)
    assert absolute_stability(NI_NB) < exact
    slowest = constitutional_limit(NI_NB, 1.0e6)
    assert slowest == pytest.approx(1.0e6 * NB.diffusivity / freezing_range)
    # The model has no tip until somewhat above that limit. A planar front is at the solidus
    tip = tip_kinetics(NI_NB, slowest * np.array([0.9, 2.0]), 1.0e6)
    assert_array_equal(tip.planar, [True, False])
    assert tip.solutal[0] == pytest.approx(freezing_range, rel=0.01)


@pytest.mark.parametrize("speed, gradient", [(0.0, 0.0), (0.1, -1.0), (np.nan, 0.0)])
def test_tips_need_a_speed_and_a_gradient(speed, gradient):
    with pytest.raises(ValueError, match="above 0"):
        tip_kinetics(NI_NB, speed, gradient)


# Growth laws


@pytest.mark.parametrize("gradient", [0.0, 1.0e6, 1.0e7])
@pytest.mark.parametrize("name", list(ALLOYS))
def test_law_agrees_with_the_tips(name, gradient):
    law = growth_law(ALLOYS[name], gradient)
    speed = np.array([0.013, 0.057])
    tip = tip_kinetics(ALLOYS[name], speed, gradient)
    assert_allclose(law.undercooling(speed), tip.undercooling, rtol=2.0e-3)
    assert_allclose(law(law.undercooling(speed)), speed, rtol=1.0e-6)


@pytest.mark.parametrize("gradient", [0.0, 2.0e6])
def test_law_never_decreases(gradient):
    law = growth_law(NI_NB, gradient, above="hold")
    undercooling = np.concatenate([[-5.0], np.linspace(0.0, 60.0, 5001), [1.0e6]])
    speed = law(undercooling)
    assert np.all(np.isfinite(speed)) and np.all(np.diff(speed) >= 0)
    assert_array_equal(speed[:2], 0.0)


def test_law_ends_at_the_largest_undercooling():
    law = growth_law(NI_NB, 2.0e6)
    undercooling, speed = law.top
    around = tip_kinetics(NI_NB, speed * np.array([0.9, 1.0, 1.1]), 2.0e6)
    assert np.argmax(around.undercooling) == 1
    assert around.undercooling[1] == pytest.approx(undercooling)
    assert speed < absolute_stability(NI_NB)


def test_law_warns_once_above_its_end():
    law = straight_law()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_allclose(law([0.5, 1.0, 5.0, 10.0]), [0.25, 1.0, 25.0, 100.0])
        assert law.undercooling(25.0) == pytest.approx(5.0)
    with pytest.warns(UserWarning, match="end at 10 K and 100 m/s"):
        assert_allclose(law([5.0, 20.0]), [25.0, 100.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert law(1.0e6) == pytest.approx(100.0)


def test_law_can_hold_or_refuse_above_its_end():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert straight_law("hold")(20.0) == pytest.approx(100.0)
        assert straight_law("hold").undercooling(200.0) == pytest.approx(10.0)
    law = straight_law("raise")
    assert law(10.0) == pytest.approx(100.0)
    with pytest.raises(ValueError, match="asked for 20 K"):
        law([5.0, 20.0])
    with pytest.raises(ValueError, match="asked for 200 m/s"):
        law.undercooling(200.0)
    assert growth_law(NI_NB, 1.0e6).above == "warn"
    assert growth_law(NI_NB, 1.0e6, above="raise").above == "raise"


def test_tables_that_are_no_law_are_refused():
    with pytest.raises(ValueError, match="above should be"):
        straight_law("ignore")
    with pytest.raises(ValueError, match="must increase"):
        TabulatedLaw([1.0, 2.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="all above 0"):
        TabulatedLaw([0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="as many"):
        TabulatedLaw([1.0, 2.0], [1.0, 2.0, 3.0])


def test_no_law_without_dendrites():
    with pytest.raises(ValueError, match="no dendrites"):
        growth_law(NI_NB, 1.0e6, speeds=(1.0, 10.0))


def test_power_law():
    law = PowerLaw(2.0e-6, 3.0)
    assert_allclose(law([-1.0, 0.0, 10.0]), [0.0, 0.0, 2.0e-3])
    assert law.undercooling(2.0e-3) == pytest.approx(10.0)


def test_fit_finds_a_power_law():
    fit = straight_law().fit(1.0, 50.0)
    assert (fit.a, fit.b) == (pytest.approx(1.0), pytest.approx(2.0))
    assert fit.speed_error < 1.0e-10 and fit.undercooling_error < 1.0e-10


def test_fit_stays_within_the_errors_it_reports():
    law = growth_law(NI_NB, 1.0e6)
    fit = law.fit(0.01)
    assert fit.speeds == (0.01, law.top[1])
    speed = np.geomspace(*fit.speeds, 777)[1:-1]  # not the points of the fit
    undercooling = law.undercooling(speed)
    speed_error = np.max(np.abs(fit(undercooling) / speed - 1.0))
    undercooling_error = np.max(np.abs(fit.undercooling(speed) - undercooling))
    assert speed_error <= 1.02 * fit.speed_error
    assert undercooling_error <= 1.02 * fit.undercooling_error
    with pytest.raises(ValueError, match="covers speeds"):
        law.fit(0.01, 2.0)


# A model of a front


def test_undercooling_of_a_speed_can_be_found_by_bisection():
    # What a grain growth model does to find how far a tilted grain falls behind
    law = growth_law(NI_NB, 2.0e6, above="hold")
    low, high = 0.0, 1.0e6
    for _ in range(80):
        middle = 0.5 * (low + high)
        if law(np.array([middle]))[0] < 0.05:
            low = middle
        else:
            high = middle
    assert high == pytest.approx(law.undercooling(0.05), rel=1.0e-6)
