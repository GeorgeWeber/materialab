import numpy as np
import pytest
import pyvista as pv
from materialite import Box, Material, Mesh, Vector


@pytest.fixture
def points():
    return np.random.default_rng(0).uniform(-1.2, 1.2, (5000, 3))


def test_inside_of_sphere(points):
    # Between the inscribed sphere of the triangles and the true sphere, either is right
    mesh = Mesh(pv.Sphere(radius=1.0, theta_resolution=60, phi_resolution=60))
    radius = np.linalg.norm(points, axis=1)
    is_clear = (radius < 0.99) | (radius > 1.0)
    is_inside = mesh.check_inside(Vector(points))
    np.testing.assert_array_equal(is_inside[is_clear], radius[is_clear] < 1.0)


def test_inside_of_box_matches_box_feature(points):
    corners = [-0.5, -0.7, -0.9], [0.6, 0.8, 1.0]
    mesh = Mesh(pv.Box(np.transpose(corners).ravel()))
    np.testing.assert_array_equal(
        mesh.check_inside(Vector(points)), Box(*corners).check_inside(Vector(points))
    )


def test_grid_on_faces_and_edges():
    # Neighboring boxes share the points between them without gaps or overlaps
    low, high = Mesh(pv.Box([0, 1, 0, 2, 0, 2])), Mesh(pv.Box([1, 2, 0, 2, 0, 2]))
    both = Mesh(pv.Box([0, 2, 0, 2, 0, 2]))
    grid = Vector(np.indices((9, 9, 9)).reshape(3, -1).T / 4)
    counts = low.check_inside(grid).astype(int) + high.check_inside(grid)
    np.testing.assert_array_equal(counts, both.check_inside(grid))
    assert counts.sum() == 8**3


def test_hollow_shape(points):
    surface = pv.Cube(x_length=2, y_length=2, z_length=2).triangulate()
    hole = pv.Cube(x_length=1, y_length=1, z_length=1).triangulate()
    hole = hole.flip_faces()
    size = np.abs(points).max(axis=1)
    np.testing.assert_array_equal(
        Mesh(surface.merge(hole)).check_inside(Vector(points)),
        (size < 1.0) & (size > 0.5),
    )


def test_read_stl_with_scale(tmp_path):
    pv.Cube(center=(5, 5, 5), x_length=2, y_length=4, z_length=6).save(
        tmp_path / "cube.stl"
    )
    mesh = Mesh(tmp_path / "cube.stl", scale=1.0e-3)
    np.testing.assert_allclose(
        mesh.bounds, [[0.004, 0.003, 0.002], [0.006, 0.007, 0.008]]
    )
    material = Material([11, 11, 11], sizes=[0.01, 0.01, 0.01])
    material = material.create_uniform_field("phase", 0)
    material = material.insert_feature(mesh, {"phase": 1})
    assert material.extract("phase").sum() == 2 * 4 * 6


def test_error_for_open_surface():
    with pytest.raises(ValueError, match="not closed"):
        Mesh(pv.Plane())


def test_overlapping_bodies(points):
    corners = [[-1, -1, -1], [0.5, 1, 1]], [[-0.2, -0.5, -0.5], [1, 0.5, 0.5]]
    bodies = [pv.Box(np.transpose(c).ravel()).triangulate() for c in corners]
    is_inside = Mesh(bodies[0] + bodies[1]).check_inside(Vector(points))
    expected = [Box(*c).check_inside(Vector(points)) for c in corners]
    np.testing.assert_array_equal(is_inside, expected[0] | expected[1])


def test_triangles_facing_the_wrong_way(points):
    cube = pv.Cube(x_length=2, y_length=2, z_length=2).triangulate()
    faces = cube.regular_faces.copy()
    faces[[1, 4, 7]] = faces[[1, 4, 7], ::-1]
    mixed = pv.PolyData.from_regular_faces(cube.points, faces)
    expected = np.abs(points).max(axis=1) < 1.0
    for surface in (mixed, cube.flip_faces()):
        is_inside = Mesh(surface).check_inside(Vector(points))
        np.testing.assert_array_equal(is_inside, expected)
