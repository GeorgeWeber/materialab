import numpy as np
import pytest
from materialite.models.discrete_gaussian import (
    discrete_gaussian_weights,
    smooth_window,
)


def variance_of(weights):
    radius = (len(weights) - 1) // 2
    points = np.arange(-radius, radius + 1)
    return np.sum(weights * points**2)


@pytest.mark.parametrize("variance", [1e-6, 0.0025, 0.24, 1.0, 4.32, 9.0, 400.0])
def test_weights_add_up_to_one_and_have_the_variance_asked_for(variance):
    weights = discrete_gaussian_weights(variance)
    assert len(weights) % 2 == 1
    assert np.all(weights >= 0)
    np.testing.assert_allclose(weights, weights[::-1], rtol=1e-12)
    assert np.sum(weights) == pytest.approx(1.0, abs=1e-14)
    assert variance_of(weights) == pytest.approx(variance, rel=1e-8)


def test_no_variance_leaves_the_field_as_it_is():
    weights = discrete_gaussian_weights(0.0)
    assert weights[(len(weights) - 1) // 2] == 1.0
    assert np.sum(weights) == 1.0


@pytest.mark.parametrize("variance", [0.1, 0.48, 2.0])
def test_two_half_steps_are_one_whole_step(variance):
    half = discrete_gaussian_weights(variance / 2)
    whole = discrete_gaussian_weights(variance)
    twice = np.convolve(half, half)
    pad = (len(twice) - len(whole)) // 2
    if pad >= 0:
        whole = np.pad(whole, pad)
    else:
        twice = np.pad(twice, -pad)
    np.testing.assert_allclose(twice, whole, atol=1e-11)


def test_a_sampled_gaussian_would_spread_too_little():
    # What the discrete Gaussian is for: at a standard deviation of half a grid
    # point the sampled Gaussian has under 90 % of the variance asked for
    variance = 0.24
    points = np.arange(-4, 5)
    sampled = np.exp(-(points**2) / (2 * variance))
    sampled /= sampled.sum()
    assert variance_of(sampled) < 0.9 * variance
    assert variance_of(discrete_gaussian_weights(variance)) == pytest.approx(variance)


@pytest.mark.parametrize("variance", [-1.0, np.nan, np.inf])
def test_a_variance_that_makes_no_sense_raises(variance):
    with pytest.raises(ValueError, match="variance"):
        discrete_gaussian_weights(variance)


def test_the_same_weights_are_not_changed_by_their_user():
    first = discrete_gaussian_weights(0.7)
    with pytest.raises(ValueError):
        first[0] = 5.0


def test_a_variance_too_large_for_the_weights_raises():
    with pytest.raises(ValueError, match="too large"):
        discrete_gaussian_weights(1e12)


@pytest.mark.parametrize("shape", [(4, 3, 0), (0, 3, 2), (4, 0, 2)])
def test_an_empty_window_is_smoothed_without_a_warning(shape, recwarn):
    weights = discrete_gaussian_weights(1.0)
    out = np.empty(shape)

    assert smooth_window(np.empty(shape), weights, 300.0).shape == shape
    assert smooth_window(np.empty(shape), weights, 300.0, out=out) is out
    assert len(recwarn) == 0
