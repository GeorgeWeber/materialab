import numpy as np
import pytest
from numpy.testing import assert_allclose

from materialite.fit import fit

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
        assert found.narrowed[name]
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
    assert found.narrowed["yield_stress"]
    assert not found.narrowed["rate"]
    assert "not determined" in repr(found)


def test_bounds_are_kept(data, guess):
    found = fit(curve, data, guess, error=2.0, bounds=dict(rate=(1.0, 60.0)))
    assert found.values["rate"] <= 60.0


def test_several_tests_are_fitted_together(data, guess):
    both = lambda **numbers: {"a": curve(**numbers), "b": curve(**numbers) * 2}
    found = fit(both, {"a": data, "b": 2 * data}, guess, error={"a": 2.0, "b": 4.0})
    assert_allclose(found.values["extra"], TRUE["extra"], rtol=0.1)


def test_next_test_prefers_what_tells_more(guess):
    start = STRAIN[:6] / 20
    data = curve(**TRUE, strain=start) + np.random.default_rng(1).normal(0, 2, 6)
    found = fit(
        lambda **numbers: curve(**numbers, strain=start), data, guess, error=2.0
    )
    table = found.next_test(
        {
            "same again": lambda **numbers: curve(**numbers, strain=start),
            "pull further": lambda **numbers: curve(**numbers),
        }
    )
    assert table.index[0] == "pull further"
    assert table.loc["pull further", "rate"] < table.loc["same again", "rate"]
    assert table.loc["now", "bits"] == 0


def test_samples_fit_the_data(data, guess):
    found = fit(curve, data, guess, error=2.0)
    for numbers in found.sample(5, rng=0):
        assert np.abs(curve(**numbers) - data).mean() < 6
