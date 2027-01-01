import numpy as np
import pytest
from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Vector,
    displacement_from_strain,
    strain_from_displacement,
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

    material = material.create_fields({"strain": strain}).apply(
        displacement_from_strain,
        "strain",
        "dimensions",
        "spacing",
        return_="displacement",
    )

    centers = np.stack(
        [(faces[..., i] + np.roll(faces[..., i], -1, axis=i)) / 2 for i in range(3)],
        -1,
    )
    positions = material.fields[["x", "y", "z"]].to_numpy()
    expected = positions @ mean + centers.reshape(-1, 3)
    assert_allclose(material.extract("displacement").components, expected, atol=1e-12)


def test_uniform_body_after_a_solve():
    material = Material(dimensions=[4, 4, 4])
    constitutive_model = Elastic(
        Order4SymmetricTensor.from_cubic_constants(C11=3, C12=1, C44=1)
    )
    solver = SmallStrainFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(magnitude=1.0, direction="x"),
        end_time=0.01,
        constitutive_model=constitutive_model,
    )
    orientations = Orientation(np.eye(3)).repeat(material.num_points)
    material = material.create_fields({"orientation": orientations})
    material = material.run(solver)
    displacement = displacement_from_strain(
        material.extract("strain"), material.dimensions, material.spacing
    )

    strain = material.extract("strain").cartesian[0]
    positions = material.fields[["x", "y", "z"]].to_numpy()
    assert_allclose(displacement.components, positions @ strain, atol=1e-12)


def test_needs_cubic_points():
    strain = Order2SymmetricTensor.zero().repeat(64)
    with pytest.raises(ValueError, match="cubes"):
        displacement_from_strain(strain, [4, 4, 4], [1, 1, 2])


def test_turning_is_not_strain():
    material = Material(dimensions=[5, 4, 3], spacing=[0.5, 1.0, 2.0])
    positions = material.fields[["x", "y", "z"]].to_numpy()
    cos, sin = np.cos(0.5), np.sin(0.5)
    turn = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
    stretch = np.diag([1.02, 0.99, 1.01])
    displacement = Vector(positions @ (turn @ stretch - np.eye(3)).T)

    strain = strain_from_displacement(
        displacement, material.dimensions, material.spacing
    )

    expected = np.broadcast_to(stretch - np.eye(3), (60, 3, 3))
    assert_allclose(strain.cartesian, expected, atol=1e-12)
