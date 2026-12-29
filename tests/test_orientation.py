import numpy as np
import pytest  # Includes: tmp_path, mocker
from numpy import array, pi
from numpy.testing import assert_allclose, assert_array_equal

from materialite import Orientation, Scalar, Vector, Order4SymmetricTensor


@pytest.fixture
def seeded_rng():
    return np.random.default_rng(seed=12345)


@pytest.fixture
def cubic_symmetry():
    # identity, 120/240 deg about the 4 <111> axes (8 signed directions), 180 deg about the 3 <100> axes
    axes = Vector(
        [
            [1, 0, 0],
            [-1, -1, -1],
            [1, 1, 1],
            [1, -1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, 1, -1],
            [-1, 1, 1],
            [1, -1, 1],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 0],
        ]
    ).unit
    angles = Scalar([0] + [120] * 8 + [180] * 3) * np.pi / 180
    return Orientation.from_rotation_vector(axes.unit * angles)


def test_get_rotation_matrix():
    rotation_matrix = np.eye(3)
    orientation = Orientation.from_rotation_matrix(rotation_matrix)
    assert_array_equal(rotation_matrix, orientation.rotation_matrix)


def test_initialize_with_euler_angles():
    euler_angles = [pi / 2, pi / 2, pi / 2]
    expected_rotation_matrix = array(
        [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]
    )
    orientation = Orientation.from_euler_angles(euler_angles)
    assert_allclose(expected_rotation_matrix, orientation.rotation_matrix, atol=1e-14)


def test_initialize_with_euler_angles_singleton_dimension():
    euler_angles = [[pi / 2, pi / 2, pi / 2]]
    expected_rotation_matrix = array(
        [[[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]]
    )
    orientation = Orientation.from_euler_angles(euler_angles)
    assert orientation.dims_str == "p"
    assert_allclose(expected_rotation_matrix, orientation.rotation_matrix, atol=1e-14)


def test_rotation_vector_with_singleton_dimension():
    euler_angles = [[pi / 2, 0, 0]]
    orientation = Orientation.from_euler_angles(euler_angles)
    rotation_vector = orientation.rotation_vector
    assert rotation_vector.dims_str == "p"
    assert_allclose(rotation_vector.components, np.array([[0, 0, pi / 2]]))


@pytest.mark.parametrize(
    "axis",
    [[0, 1, -1], [0, -1, 2], [1, 0, -1], [1, -1, 0], [1, -2, 3], [1, 0, 0], [0, 0, 1]],
)
def test_rotation_vector_half_turn(axis):
    axis = np.array(axis) / np.linalg.norm(axis)
    orientation = Orientation(2 * np.outer(axis, axis) - np.eye(3))
    assert_allclose(orientation.rotation_vector.components, pi * axis, atol=1e-7)


@pytest.mark.parametrize("angle", [1e-9, 1e-8, 1e-3, pi - 1e-5, pi - 2e-6])
def test_rotation_vector_near_zero_and_half_turn(angle):
    rotation_vector = angle * np.array([1, -2, 2]) / 3
    orientation = Orientation.from_rotation_vector(rotation_vector)
    assert_allclose(orientation.rotation_vector.components, rotation_vector, rtol=1e-8)


def test_euler_angles_R22_equals_one():
    euler_angles = [pi / 6, 0, pi / 4]
    expected_euler_angles = [5 * pi / 12, 0, 0]
    orientation = Orientation.from_euler_angles(euler_angles)
    assert_allclose(orientation.euler_angles, expected_euler_angles)
    assert_allclose(
        orientation.rotation_matrix,
        Orientation.from_euler_angles(expected_euler_angles).rotation_matrix,
        atol=1e-15,
    )


def test_euler_angles_R22_equals_minus_one():
    euler_angles = [pi / 6, pi, pi / 4]
    expected_euler_angles = [-pi / 12, pi, 0]
    orientation = Orientation.from_euler_angles(euler_angles)
    assert_allclose(orientation.euler_angles, expected_euler_angles)
    assert_allclose(
        orientation.rotation_matrix,
        Orientation.from_euler_angles(expected_euler_angles).rotation_matrix,
        atol=1e-15,
    )


def test_euler_angles_of_rotations_about_z():
    angles = np.arange(-175, 180, 5) * pi / 180
    rotation_vectors = np.c_[np.zeros((len(angles), 2)), angles]
    orientations = Orientation.from_rotation_vector(rotation_vectors)
    expected_euler_angles = np.c_[angles, np.zeros((len(angles), 2))]
    assert_allclose(orientations.euler_angles, expected_euler_angles, atol=1e-14)


@pytest.mark.parametrize("phi", [0, 1e-9, 1e-8, 2e-8, 1e-7, pi - 1e-7, pi])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_euler_angles_with_rounding_near_gimbal_lock(seeded_rng, phi, dtype):
    n = 1000
    orientations = Orientation.random(n, rng=seeded_rng)
    orientations = Orientation(orientations.rotation_matrix.astype(dtype))
    euler_angles = np.c_[np.linspace(-3, 3, n), np.full(n, phi), np.ones(n)]
    rotations = Orientation.from_euler_angles(euler_angles)
    composed = orientations.inv @ (orientations @ rotations)
    assert_allclose(
        Orientation.from_euler_angles(composed.euler_angles).rotation_matrix,
        composed.rotation_matrix,
        atol=5e-8 if dtype == np.float64 else 1e-3,
    )


@pytest.mark.parametrize(
    "euler_angles", [[pi / 3, pi / 6, pi / 2], [pi / 2, pi / 3, pi / 6], [0, 0, 0]]
)
def test_get_orientation_from_euler_angles(euler_angles):
    orientation = Orientation.from_euler_angles(euler_angles)
    assert_allclose(euler_angles, orientation.euler_angles)


def test_get_orientation_from_euler_angles_in_degrees():
    euler_angles = [90, 60, 30]
    orientation = Orientation.from_euler_angles(euler_angles, in_degrees=True)
    assert_allclose(euler_angles, orientation.euler_angles_in_degrees)


def test_euler_angles_in_degrees_do_not_change_input():
    euler_angles = np.array([[90.0, 60.0, 30.0], [10.0, 20.0, 30.0]])
    original = euler_angles.copy()
    first = Orientation.from_euler_angles(euler_angles, in_degrees=True)
    second = Orientation.from_euler_angles(euler_angles, in_degrees=True)
    assert_array_equal(euler_angles, original)
    assert_array_equal(second.rotation_matrix, first.rotation_matrix)


def test_get_orientations_from_euler_angles():
    euler_angles = [[pi / 3, pi / 6, pi / 2], [pi / 2, pi / 3, pi / 6], [0, 0, 0]]
    orientations = Orientation.from_euler_angles(euler_angles)
    assert_allclose(orientations.euler_angles, euler_angles)


def test_initialize_with_orientations():
    euler_angles = [[pi / 3, pi / 6, pi / 2], [pi / 2, pi / 3, pi / 6], [0, 0, 0]]
    orientations = Orientation.from_euler_angles(euler_angles)
    orientations2 = Orientation(orientations)
    assert_allclose(orientations2.euler_angles, euler_angles)
    assert orientations2.dims_str == "p"


def test_index_with_integer_and_list_keeps_order_of_dims(seeded_rng):
    orientations = Orientation.random((2, 3, 3), rng=seeded_rng)
    selected = orientations[0, :, [0, 2, 1]]
    expected = orientations.rotation_matrix[0][:, [0, 2, 1]]
    assert selected.dims_str == "st"
    assert_array_equal(selected.rotation_matrix, expected)

    orientations[1, :, [0, 2, 1]] = selected
    assert_array_equal(orientations[1].rotation_matrix, orientations[0].rotation_matrix)


def test_initialize_with_orientations_and_new_dims(seeded_rng):
    orientations = Orientation.random(3, rng=seeded_rng)
    orientations2 = Orientation(orientations, dims="s")
    vectors = Vector([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert orientations2.dims_str == "s"
    assert vectors.rotate(orientations2).shape == (3, 3)
    assert_array_equal(orientations2.rotation_matrix, orientations.rotation_matrix)


def test_iteration_keeps_dims(seeded_rng):
    orientations = Orientation.random((2, 3), rng=seeded_rng)
    vectors = Vector([[1, 0, 0], [0, 1, 0], [0, 0, 1]], "s")
    for i, orientation in enumerate(orientations):
        assert orientation.dims_str == "s"
        assert_array_equal(
            vectors.rotate(orientation).components,
            vectors.rotate(orientations[i]).components,
        )


def test_set_item_of_orientations_from_integer_matrices(seeded_rng):
    orientations = Orientation([[[1, 0, 0], [0, 1, 0], [0, 0, 1]]] * 2)
    orientation = Orientation.random(rng=seeded_rng)
    orientations[1] = orientation
    assert_array_equal(orientations[0].rotation_matrix, np.eye(3))
    assert_array_equal(orientations[1].rotation_matrix, orientation.rotation_matrix)


def test_get_random_orientation(seeded_rng):
    orientation = Orientation.random(1, rng=seeded_rng)
    expected_euler_angles = np.array([1.42839436, 1.94602287, 5.00999493 - 2 * np.pi])
    assert_allclose(orientation.euler_angles, expected_euler_angles)


def test_get_random_orientation_points_dimension(seeded_rng):
    orientation = Orientation.random(1, rng=seeded_rng, dims="p")
    expected_euler_angles = np.array([[1.42839436, 1.94602287, 5.00999493 - 2 * np.pi]])
    assert orientation.dims_str == "p"
    assert_allclose(orientation.euler_angles, expected_euler_angles)


def test_get_random_orientation_implicit_points_dimension(seeded_rng):
    orientation = Orientation.random((1,), rng=seeded_rng)
    expected_euler_angles = np.array([[1.42839436, 1.94602287, 5.00999493 - 2 * np.pi]])
    assert orientation.dims_str == "p"
    assert_allclose(orientation.euler_angles, expected_euler_angles)


def test_get_rotation_matrices():
    rotation_matrices = np.tile(np.eye(3), (2, 1, 1))
    orientations = Orientation.from_rotation_matrix(rotation_matrices)
    assert_array_equal(rotation_matrices, orientations.rotation_matrix)


def test_get_orientations_from_euler_angles_with_s_dimension():
    euler_angles = [
        [[pi / 3, pi / 6, pi / 2], [pi / 2, pi / 3, pi / 6]],
        [[pi / 6, pi / 2, pi / 3], [0, 0, 0]],
    ]
    orientations = Orientation.from_euler_angles(euler_angles)
    assert orientations.dims_str == "ps"
    assert_allclose(orientations.euler_angles, euler_angles)


def test_consistent_rotation_matrices_with_extracted_euler_angles(seeded_rng):
    n = 10**3
    orientations = Orientation.random(n, rng=seeded_rng)
    expected_rotation_matrices = orientations.rotation_matrix
    euler_angles = orientations.euler_angles
    rotation_matrices = Orientation.from_euler_angles(euler_angles).rotation_matrix
    assert_allclose(rotation_matrices, expected_rotation_matrices)


def test_get_random_orientations(seeded_rng):
    orientations = Orientation.random(2, rng=seeded_rng)
    expected_euler_angles = np.array(
        [[1.42839436, 0.93386543, 2.45741378], [1.99025135, 1.2105451, 2.09113158]]
    )
    assert_allclose(orientations.euler_angles, expected_euler_angles)


@pytest.mark.parametrize(
    "euler_angles, plane, direction",
    [
        ([35.264389682754654, 45, 0], [0, 1, 1], [2, -1, 1]),
        (
            [[0, 0, 0], [35.264389682754654, 45, 0]],
            [[0, 0, 1], [0, 1, 1]],
            [[1, 0, 0], [2, -1, 1]],
        ),
    ],
)
def test_miller_indices(euler_angles, plane, direction):
    expected_rotation_matrix = Orientation.from_euler_angles(
        euler_angles, in_degrees=True
    ).rotation_matrix
    rotation_matrix = Orientation.from_miller_indices(plane, direction).rotation_matrix
    assert_allclose(rotation_matrix, expected_rotation_matrix)


def test_identity():
    orientation = Orientation.identity()
    assert_array_equal(orientation.rotation_matrix, np.eye(3))
    assert_array_equal(orientation.euler_angles, [0, 0, 0])


def test_trace():
    orientation = Orientation.identity()
    assert orientation.trace.components == 3
    rng = np.random.default_rng(0)
    orientations = Orientation.random(100, rng=rng)
    assert_allclose(
        orientations.trace.components,
        np.trace(orientations.rotation_matrix, axis1=1, axis2=2),
    )


def test_compose_orientations():
    euler_angles = np.array([30, 0, 0])
    expected_euler_angles = np.array([60, 0, 0])
    orientation = Orientation.from_euler_angles(euler_angles, in_degrees=True)
    assert_allclose(
        (orientation @ orientation).euler_angles_in_degrees,
        expected_euler_angles,
        atol=1.0e-13,
    )


def test_compose_orientations_with_burgers_orientation_relationship(cubic_symmetry):
    euler_angles = [135.0, 90.0, 324.74]
    orientation = Orientation.from_euler_angles(euler_angles, in_degrees=True)
    variants = cubic_symmetry @ orientation
    alpha_plane = Vector([0, 0, 1])
    beta_planes = np.array(
        [
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [0, -1, 1],
            [0, -1, -1],
            [0, 1, -1],
            [1, 0, -1],
            [-1, 0, -1],
            [-1, 0, 1],
            [-1, 1, 0],
            [-1, -1, 0],
            [1, -1, 0],
        ]
    )
    alpha_direction = Vector([1, 0, 0])
    beta_directions = np.array(
        [
            [-1, 1, -1],
            [1, -1, -1],
            [-1, -1, 1],
            [1, 1, 1],
            [-1, 1, -1],
            [1, -1, -1],
            [1, 1, 1],
            [-1, -1, 1],
            [-1, 1, -1],
            [1, 1, 1],
            [1, -1, -1],
            [-1, -1, 1],
        ]
    )
    calculated_beta_planes = alpha_plane.rotate(variants).components * np.sqrt(2)
    calculated_beta_directions = alpha_direction.rotate(variants).components * np.sqrt(
        3
    )
    assert_allclose(calculated_beta_planes, beta_planes, atol=1.0e-13)
    assert_allclose(
        calculated_beta_directions, beta_directions, rtol=1.0e-3, atol=1.0e-13
    )


def test_compose_orientations_with_burgers_orientation_relationship_s_dimension(
    cubic_symmetry,
):
    euler_angles = [[135.0, 90.0, 324.74]] * 2
    orientation = Orientation.from_euler_angles(euler_angles, in_degrees=True, dims="s")
    variants = (cubic_symmetry[:3] @ orientation).reorder("ps")
    alpha_plane = Vector([0, 0, 1])
    beta_planes = np.array(
        [
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
        ]
    )
    beta_planes = np.repeat(beta_planes[:, np.newaxis, :], 2, axis=1)
    alpha_direction = Vector([1, 0, 0])
    beta_directions = np.array(
        [
            [-1, 1, -1],
            [1, -1, -1],
            [-1, -1, 1],
        ]
    )
    beta_directions = np.repeat(beta_directions[:, np.newaxis, :], 2, axis=1)
    calculated_beta_planes = alpha_plane.rotate(variants).components * np.sqrt(2)
    calculated_beta_directions = alpha_direction.rotate(variants).components * np.sqrt(
        3
    )
    assert_allclose(calculated_beta_planes, beta_planes, atol=1.0e-13)
    assert_allclose(
        calculated_beta_directions, beta_directions, rtol=1.0e-3, atol=1.0e-13
    )


def test_mandel(seeded_rng):
    tensor = Order4SymmetricTensor.from_cubic_constants(C11=252.0, C12=72.0, C44=90.0)
    orientation = Orientation.random(rng=seeded_rng)
    rotated_tensor = tensor.rotate(orientation)
    expected_rotated_tensor = np.einsum(
        "mi, nj, qk, rl, ijkl -> mnqr",
        orientation.rotation_matrix,
        orientation.rotation_matrix,
        orientation.rotation_matrix,
        orientation.rotation_matrix,
        tensor.cartesian,
    )
    assert_allclose(rotated_tensor.cartesian, expected_rotated_tensor, atol=1.0e-13)


def test_mandel_with_singleton_points_dimension(seeded_rng):
    tensor = Order4SymmetricTensor.from_cubic_constants(C11=252.0, C12=72.0, C44=90.0)
    orientation = Orientation.random(shape=(1,), rng=seeded_rng)
    rotated_tensor = tensor.rotate(orientation)
    expected_rotated_tensor = np.einsum(
        "pmi, pnj, pqk, prl, ijkl -> pmnqr",
        orientation.rotation_matrix,
        orientation.rotation_matrix,
        orientation.rotation_matrix,
        orientation.rotation_matrix,
        tensor.cartesian,
    )
    assert_allclose(rotated_tensor.cartesian, expected_rotated_tensor, atol=1.0e-13)
