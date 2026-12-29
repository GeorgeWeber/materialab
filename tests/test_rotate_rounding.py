import numpy as np
from numpy.testing import assert_allclose

from materialite import Order2SymmetricTensor, Orientation


def test_large_tensors_with_zero_components_survive_rotation():
    # Rotating there and back leaves shear components that are pure rounding noise
    orientations = Orientation.random(1000, rng=np.random.default_rng(0))
    stress = Order2SymmetricTensor([1000.0, 2000.0, 3000.0, 0, 0, 0])

    result = stress.rotate(orientations).rotate(orientations.inv)

    expected = np.tile(stress.components, (1000, 1))
    assert_allclose(result.components, expected, rtol=0, atol=1.0e-10)
