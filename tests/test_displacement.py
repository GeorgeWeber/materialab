import numpy as np
import pytest
from materialite import (
    Displacement,
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
)
from materialite.models.small_strain_fft import Elastic, LoadSchedule, SmallStrainFFT
from numpy.testing import assert_allclose


def test_inverts_the_staggered_grid():
    """Strain made from a known displacement on the faces gives that displacement back."""
    rng = np.random.default_rng(0)
    material = Material(dimensions=[8, 6, 4], spacing=[0.5, 0.5, 0.5])
    faces = rng.random((8, 6, 4, 3))
    faces -= faces.mean((0, 1, 2))
    forward = lambda i, j: (np.roll(faces[..., i], -1, axis=j) - faces[..., i]) / 0.5
    backward = lambda i, j: (faces[..., i] - np.roll(faces[..., i], 1, axis=j)) / 0.5
    strain = np.zeros((8, 6, 4, 3, 3))
    for i in range(3):
        strain[..., i, i] = forward(i, i)
        for j in range(3):
            if i != j:
                strain[..., i, j] = (backward(i, j) + backward(j, i)) / 2
    mean = np.array([[1.0, 0.2, 0.0], [0.2, -0.5, 0.1], [0.0, 0.1, 0.3]])
    strain = Order2SymmetricTensor.from_cartesian(strain.reshape(-1, 3, 3) + mean)

    result = material.create_fields({"strain": strain}).run(Displacement())

    centers = np.stack(
        [(faces[..., i] + np.roll(faces[..., i], -1, axis=i)) / 2 for i in range(3)],
        -1,
    )
    positions = material.fields[["x", "y", "z"]].to_numpy()
    expected = positions @ mean + centers.reshape(-1, 3)
    assert_allclose(result.extract("displacement").components, expected, atol=1e-12)


def test_uniform_body_after_a_solve():
    material = Material(dimensions=[4, 4, 4])
    law = Elastic(Order4SymmetricTensor.from_cubic_constants(C11=3, C12=1, C44=1))
    solver = SmallStrainFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(magnitude=1.0, direction="x"),
        end_time=0.01,
        constitutive_model=law,
    )
    orientations = Orientation(np.eye(3)).repeat(material.num_points)
    material = material.create_fields({"orientation": orientations})
    result = material.run(solver).run(Displacement())

    strain = result.extract("strain").cartesian[0]
    positions = result.fields[["x", "y", "z"]].to_numpy()
    assert_allclose(
        result.extract("displacement").components, positions @ strain, atol=1e-12
    )


def test_needs_cubic_points():
    material = Material(dimensions=[4, 4, 4], spacing=[1, 1, 2])
    material = material.create_fields(
        {"strain": Order2SymmetricTensor.zero().repeat(material.num_points)}
    )
    with pytest.raises(ValueError, match="cubes"):
        material.run(Displacement())
