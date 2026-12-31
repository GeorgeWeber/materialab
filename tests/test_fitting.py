import numpy as np
import pytest
from numpy.testing import assert_allclose

from materialite import Scalar, fit

STRAIN = np.linspace(0.002, 0.05, 25)
TRUE = dict(yield_stress=200.0, extra=150.0, rate=80.0)


def curve(yield_stress, extra, rate, strain=STRAIN):
    return yield_stress + extra * (1 - np.exp(-rate * strain))


def grainy_curve(seed, **numbers):
    # every "material" is a little stronger or weaker by chance
    return curve(**numbers) * (1 + 0.1 * np.random.default_rng(seed).normal())


@pytest.fixture
def data():
    return curve(**TRUE) + np.random.default_rng(0).normal(0, 2, STRAIN.shape)


@pytest.fixture
def guess():
    return dict(yield_stress=150.0, extra=250.0, rate=40.0)


def test_finds_the_numbers_inside_its_ranges(data, guess):
    found = fit(curve, data, guess, error=2.0)
    for name, true in TRUE.items():
        low, high = found.ranges[name]
        assert low < true < high
        assert_allclose(found.values[name], true, rtol=0.1)
        assert found.determined[name]
    assert 0.5 < found.misfit < 1.5


def test_uses_few_simulations(data, guess):
    assert fit(curve, data, guess, error=2.0).runs < 30


def test_error_is_estimated_when_not_given(data, guess):
    found = fit(curve, data, guess)
    given = fit(curve, data, guess, error=2.0)
    assert_allclose(found.values["rate"], given.values["rate"], rtol=0.05)
    assert_allclose(
        np.diff(found.ranges["rate"]), np.diff(given.ranges["rate"]), rtol=0.5
    )


def test_materials_widen_the_ranges(data, guess):
    alone = fit(curve, data, guess, error=2.0)
    found = fit(grainy_curve, data, guess, materials=range(8), error=2.0)
    assert alone.from_grains == 0
    assert found.from_grains > 0.5
    assert np.diff(found.ranges["yield_stress"]) > 1.5 * np.diff(
        alone.ranges["yield_stress"]
    )


def test_says_what_the_data_cannot_determine(guess):
    start = STRAIN[:6] / 20  # hardening has hardly begun
    data = curve(**TRUE, strain=start) + np.random.default_rng(1).normal(0, 2, 6)
    found = fit(
        lambda **numbers: curve(**numbers, strain=start), data, guess, error=2.0
    )
    assert found.determined["yield_stress"]
    assert not found.determined["rate"]
    assert "not determined" in repr(found)


def test_bounds_are_kept(data, guess):
    found = fit(curve, data, guess, error=2.0, bounds=dict(rate=(1.0, 60.0)))
    assert found.values["rate"] <= 60.0


def test_several_tests_are_fitted_together(data, guess):
    both = lambda **numbers: {"a": curve(**numbers), "b": curve(**numbers) * 2}
    found = fit(both, {"a": data, "b": 2 * data}, guess, error={"a": 2.0, "b": 4.0})
    assert_allclose(found.values["extra"], TRUE["extra"], rtol=0.1)


def test_samples_fit_the_data(data, guess):
    found = fit(curve, data, guess, error=2.0)
    for numbers in found.sample(5, rng=0):
        assert np.abs(curve(**numbers) - data).mean() < 6


def test_samples_spread_like_the_ranges(data, guess):
    found = fit(grainy_curve, data, guess, materials=range(8), error=2.0)
    rates = [numbers["rate"] for numbers in found.sample(4000, rng=0)]
    low, high = found.ranges["rate"]
    assert_allclose(np.percentile(rates, [2.5, 97.5]), [low, high], rtol=0.05)


def test_tensors_can_be_fitted(data, guess):
    found = fit(
        lambda **numbers: Scalar(curve(**numbers), "t"),
        Scalar(data, "t"),
        guess,
        error=2.0,
    )
    assert_allclose(found.values["extra"], TRUE["extra"], rtol=0.1)


def test_a_simulation_that_fails_far_from_the_answer(data, guess):
    def touchy(**numbers):
        if numbers["rate"] < 30:
            raise ValueError("did not converge")
        return curve(**numbers)

    found = fit(touchy, data, dict(guess, rate=35.0), error=2.0)
    assert_allclose(found.values["rate"], TRUE["rate"], rtol=0.15)


def test_wrong_shape_is_an_error(data, guess):
    with pytest.raises(ValueError, match="like the measurement"):
        fit(lambda **numbers: curve(**numbers)[:-1], data, guess, error=2.0)


def test_misfit_shows_a_simulation_that_cannot_fit(data, guess):
    found = fit(curve, data + 40 * np.sin(60 * STRAIN), guess, error=2.0)
    assert found.misfit > 2
    assert "cannot reproduce" in repr(found)
