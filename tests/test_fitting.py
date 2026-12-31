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
    assert found.ranges["rate"] == (0.0, np.inf)
    (line,) = [line for line in repr(found).splitlines() if line.startswith("  rate")]
    assert line.endswith("not fixed by this data")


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
    with pytest.raises(ValueError, match="returned shapes"):
        fit(lambda **numbers: curve(**numbers)[:-1], data, guess, error=2.0)


def test_misfit_shows_a_simulation_that_cannot_fit(data, guess):
    found = fit(curve, data + 40 * np.sin(60 * STRAIN), guess, error=2.0)
    assert found.misfit > 2
    assert "cannot reproduce" in repr(found)


def rough_curve(**numbers):
    # the same numbers always give the same result, but it is not smooth in them
    roughness = np.random.default_rng(abs(hash(tuple(numbers.values()))) % 2**32)
    return curve(**numbers) + roughness.normal(0, 0.6, STRAIN.shape)


def test_a_rough_simulation_does_not_narrow_the_ranges(data, guess):
    smooth = fit(curve, data, guess, error=2.0)
    rough = fit(rough_curve, data, guess, error=2.0)
    for name in TRUE:
        assert np.diff(rough.ranges[name]) > 0.6 * np.diff(smooth.ranges[name])


def test_few_measured_values_widen_an_estimated_error(guess):
    few = STRAIN[::5]
    data = curve(**TRUE, strain=few) + np.random.default_rng(3).normal(0, 2, 5)
    simulate = lambda **numbers: curve(**numbers, strain=few)
    estimated = fit(simulate, data, guess)
    given = fit(simulate, data, guess, error=float(estimated._problem.error[0]))
    assert np.diff(estimated.ranges["extra"]) > 1.5 * np.diff(given.ranges["extra"])
    with pytest.raises(ValueError, match="more measured values"):
        fit(simulate, data[:3], guess)


def test_far_guess_without_an_error(data):
    found = fit(curve, data, dict(yield_stress=20.0, extra=3000.0, rate=1500.0))
    assert_allclose(found.values["rate"], TRUE["rate"], rtol=0.2)


def test_tests_in_other_units_each_get_their_error(data, guess):
    both = lambda **numbers: {
        "stress": curve(**numbers),
        "strain": 1e-6 * curve(**numbers),
    }
    found = fit(both, {"stress": data, "strain": 1e-6 * data[::-1][::-1]}, guess)
    assert all(found.determined.values())
    assert_allclose(found._problem.error[-1] / found._problem.error[0], 1e-6, rtol=0.5)


def test_number_that_can_be_zero_needs_bounds():
    line = lambda slope, offset: offset + slope * STRAIN
    data = line(-25.0, 50.0) + np.random.default_rng(4).normal(0, 1, STRAIN.shape)
    with pytest.raises(ValueError, match="needs both bounds"):
        fit(line, data, dict(slope=0.0, offset=0.0), error=1.0)
    bounds = dict(slope=(-1000, 1000), offset=(-1000, 1000))
    found = fit(line, data, dict(slope=0.0, offset=0.0), error=1.0, bounds=bounds)
    low, high = found.ranges["offset"]
    assert low < 50.0 < high


@pytest.mark.parametrize(
    "bounds, message",
    [
        (dict(rates=(1.0, 100.0)), "not in the guess"),
        (dict(rate=(100.0, 1.0)), "in order"),
        (dict(rate=(50.0, 100.0)), "hold its guess"),
    ],
)
def test_wrong_bounds_are_errors(data, guess, bounds, message):
    with pytest.raises(ValueError, match=message):
        fit(curve, data, guess, error=2.0, bounds=bounds)


def test_narrow_bounds_are_never_left(data, guess):
    seen = []

    def watched(**numbers):
        seen.append(numbers["rate"])
        return curve(**numbers)

    found = fit(watched, data, guess, error=2.0, bounds=dict(rate=(38.0, 41.0)))
    assert min(seen) >= 38.0 - 1e-9 and max(seen) <= 41.0 + 1e-9
    low, high = found.ranges["rate"]
    assert low >= 38.0 - 1e-9 and high <= 41.0 + 1e-9


def test_search_that_runs_out_warns(data, guess):
    with pytest.warns(UserWarning, match="max_runs"):
        fit(curve, data, guess, error=2.0, max_runs=5)


def test_a_material_that_fails_is_named(data, guess):
    def touchy(seed, **numbers):
        if seed == 3:
            raise ValueError("did not converge")
        return curve(**numbers)

    with pytest.raises(RuntimeError, match="material 3"):
        fit(touchy, data, guess, materials=range(5), error=2.0)


@pytest.mark.parametrize("bad", [dict(materials=[]), dict(error=0.0)])
def test_wrong_input_is_an_error(data, guess, bad):
    with pytest.raises(ValueError):
        fit(
            grainy_curve if "materials" in bad else curve,
            data,
            guess,
            **{"error": 2.0, **bad},
        )


def test_a_range_that_reaches_a_bound_is_open_on_that_side():
    points = np.linspace(1, 2, 6)
    found = fit(
        lambda slope: slope * points,
        9.0 * points,
        dict(slope=8.0),
        error=4.0,
        bounds=dict(slope=(0.0, 10.0)),
    )
    low, high = found.ranges["slope"]
    assert 6.0 < low < 9.0
    assert_allclose(high, 10.0)
    assert not found.determined["slope"]
    assert f"not fixed by this data: at least {low:.4g}" in repr(found)


def test_a_number_fixed_by_the_data_has_a_closed_range(data, guess):
    found = fit(curve, data, guess, error=2.0)
    assert all(found.determined.values())
    assert "not fixed" not in repr(found)
    assert all(0 < low < high < np.inf for low, high in found.ranges.values())
