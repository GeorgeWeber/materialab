import numpy as np
import pytest
from materialite.models.small_strain_fft import (
    Elastic,
    LoadSchedule,
    Multiphase,
    SmallStrainFFT,
)
from numpy.testing import assert_allclose

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
)


@pytest.mark.parametrize("G_type", ["staggered", "rotated"])
@pytest.mark.parametrize("layers", [[1, 2, 1, 2, 1, 2, 1, 2], [2, 2, 2, 1, 1, 1, 1, 1]])
@pytest.mark.parametrize("axis", [0, 2])
def test_layers_pulled_across_share_the_stress(G_type, layers, axis):
    # Exact with Poisson's ratio 0: stress s everywhere, strain s / E in each layer.
    moduli = {1: 100.0, 2: 1000.0}
    dimensions = [4, 4, 4]
    dimensions[axis] = len(layers)
    material = Material(dimensions=dimensions)
    phase = np.array(layers)[
        material.extract(["x_id", "y_id", "z_id"][axis]).astype(int)
    ]
    material = material.create_fields(
        {"phase": phase, "orientation": Orientation.identity().repeat(len(phase))}
    )
    models = [
        Elastic(Order4SymmetricTensor.from_isotropic_constants(E, E / 2))
        for E in moduli.values()
    ]
    stress = np.zeros(6)
    stress[axis] = 1.0
    load_schedule = LoadSchedule.from_constant_rates(
        Order2SymmetricTensor.zero(), Order2SymmetricTensor(stress), np.ones(6)
    )
    model = SmallStrainFFT(
        load_schedule,
        end_time=1.0,
        initial_time_increment=1.0,
        constitutive_model=Multiphase.from_material(material, "phase", [1, 2], models),
    )

    solved = model(material, G_type=G_type, linear_solver_tolerance=1.0e-10)

    modulus = np.array([moduli[p] for p in phase])
    assert_allclose(
        solved.extract("strain").components[:, axis], 1.0 / modulus, rtol=1.0e-6
    )
    assert_allclose(
        solved.extract("stress").components,
        np.tile(stress, (len(phase), 1)),
        atol=1.0e-6,
    )
