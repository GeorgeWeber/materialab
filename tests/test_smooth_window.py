# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.


"""The compiled smoothing of the CPU convolution model against that of SciPy."""

import numpy as np
import pytest
import scipy.ndimage
from materialite.models.discrete_gaussian import (
    discrete_gaussian_weights,
    smooth_window,
)


def smooth_with_scipy(values, weights, outside):
    for axis, mode in enumerate(["constant", "constant", "reflect"]):
        values = scipy.ndimage.correlate1d(
            values, weights, axis=axis, mode=mode, cval=outside
        )
    return values


# Kernels from one point to far wider than the window, in windows of all proportions
@pytest.mark.parametrize("variance", [0.0, 0.001, 0.1, 2.0, 4.5, 20.0])
@pytest.mark.parametrize(
    "shape", [(1, 1, 1), (9, 5, 3), (3, 600, 2), (2, 3, 600), (30, 20, 12)]
)
def test_smooth_window_equals_scipy(shape, variance):
    values = np.random.default_rng(0).uniform(300.0, 3000.0, shape)
    before = values.copy()
    weights = discrete_gaussian_weights(variance)
    smooth = smooth_window(values, weights, outside=300)
    expected = smooth_with_scipy(values, weights, 300)
    np.testing.assert_allclose(smooth, expected, rtol=1e-14)
    assert np.array_equal(values, before)


def test_smooth_window_of_a_part_of_an_array_into_given_memory():
    whole = np.random.default_rng(0).uniform(300.0, 3000.0, (12, 11, 10))
    weights = discrete_gaussian_weights(2.0)
    out = np.empty((12, 11, 4))
    smooth = smooth_window(whole[:, :, 3:7], weights, 300.0, out=out)
    assert smooth is out
    expected = smooth_with_scipy(whole[:, :, 3:7], weights, 300.0)
    np.testing.assert_allclose(smooth, expected, rtol=1e-14)
