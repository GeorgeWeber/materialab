from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from materialite import Material
from materialite.get_ipf_colors import get_symmetry_operators
from materialite.models import PlaceOrientations, place_orientations
from materialite.tensor import Orientation, Vector

TURNS = Rotation.random(3, random_state=7).as_matrix()


def misorientation(first, second, unit_cell):
    """Degrees between crystals, for arrays of rotation matrices."""
    between = np.einsum("pki,pkj->pij", first, second)
    trace = np.einsum("pij,sij->ps", between, get_symmetry_operators(unit_cell)).max(
        axis=1
    )
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


def points(positions, orientations, **others):
    return pd.DataFrame(
        {
            "position": Vector(np.asarray(positions, float), "p"),
            "orientation": Orientation(np.asarray(orientations), "p"),
            **others,
        }
    )


def grain_of(x, y):
    """The sample of the midas_map_*.mic files: a disc of radius 16 with three grains."""
    return np.where(x < -2.0, 0, np.where(y > 0.5 * x, 1, 2))


@pytest.mark.parametrize("unit_cell", ["cubic", "hexagonal"])
def test_maps_written_by_midas_give_the_known_sample(unit_cell):
    # MIDAS made these from images of that sample, with its own grid, reflections,
    # spot list, fit and writer. Its hexagonal axes differ from ours by 30 degrees.
    path = Path(__file__).parent / f"midas_map_{unit_cell}.mic"
    model = PlaceOrientations.from_midas(
        path, unit_cell=unit_cell, min_completeness=0.5
    )

    material = Material(dimensions=[48, 48, 1], origin=[100, -50, 7]).run(model)

    x, y = (material.fields[["x", "y"]].to_numpy() - material.center[:2]).T
    # away from the boundaries, where a 4 um triangle lies in one grain
    sure = (np.hypot(x, y) < 12) & (np.abs(x + 2) > 4)
    sure &= np.abs(y - 0.5 * x) / np.sqrt(1.25) > 4
    truth = grain_of(x, y)[sure]
    found = material.extract("orientation").rotation_matrix[sure]
    assert misorientation(found, TURNS[truth], unit_cell).max() < 0.5
    region = material.fields.region.to_numpy()
    of_grain = [np.unique(region[sure][truth == g]) for g in range(3)]
    assert [len(r) for r in of_grain] == [1, 1, 1]
    assert len(np.unique(np.concatenate(of_grain))) == 3
    outside = np.hypot(x, y) > 27  # beyond the grid of the map
    assert (region[outside] == -1).all()
    assert (material.fields.solid[outside] == 0).all()
    assert (material.fields.completeness[sure] >= 0.5).all()
    # the confidence of the points around the sample is what trims the map to it
    strict = PlaceOrientations.from_midas(
        path, unit_cell=unit_cell, min_completeness=0.95
    )
    trimmed = Material(dimensions=[64, 64, 1]).run(strict)
    assert trimmed.fields.solid.sum() == pytest.approx(np.pi * 16**2, rel=0.1)


def test_each_point_takes_the_nearest_layer_and_a_single_layer_fills_all():
    measured = [[0, 0, -5], [0, 0, 5]]
    table = points(measured, TURNS[:2])
    material = Material(dimensions=[1, 1, 7], spacing=[1, 1, 5])  # z from -15 to 15

    layered = material.run(PlaceOrientations(table, reach=1.0))
    single = material.run(PlaceOrientations(table.iloc[:1], reach=1.0))

    # half a step past the last layer still belongs to it; further there is nothing
    np.testing.assert_array_equal(layered.fields.region, [-1, 0, 0, 0, 1, 1, -1])
    np.testing.assert_array_equal(layered.fields.solid, [0, 1, 1, 1, 1, 1, 0])
    np.testing.assert_allclose(
        layered.extract("orientation").rotation_matrix[[1, 4]], TURNS[:2]
    )
    np.testing.assert_array_equal(single.fields.region, 0)
    assert "solid" not in single.fields


def test_points_out_of_reach_or_below_the_completeness_have_no_grain():
    table = points([[-2, 0, 0], [2, 0, 0]], TURNS[:2], completeness=[0.9, 0.3])
    material = Material(dimensions=[9, 1, 1]).create_uniform_field("solid", 0.5)

    placed = material.run(PlaceOrientations(table, reach=1.0, min_completeness=0.5))

    np.testing.assert_array_equal(placed.fields.region, [-1, 0, 0, 0] + [-1] * 5)
    np.testing.assert_allclose(placed.fields.solid, 0.5 * (placed.fields.region == 0))
    # the completeness stays as measured, also where it was too low for a grain
    np.testing.assert_allclose(
        placed.fields.completeness, [0, 0.9, 0.9, 0.9, 0, 0.3, 0.3, 0.3, 0]
    )
    np.testing.assert_allclose(
        placed.extract("orientation").rotation_matrix[0], np.eye(3)
    )
    with pytest.raises(ValueError, match="no point of the Material"):
        material.run(PlaceOrientations(table, reach=1.0, min_completeness=0.95))


def test_grains_are_connected_points_without_a_boundary_between(monkeypatch):
    # compare neighbors in several pieces
    monkeypatch.setattr(place_orientations, "_CHUNK", 2)
    half_turn = Rotation.from_euler("z", 180, degrees=True).as_matrix()  # a symmetry
    small = Rotation.from_euler("x", 3, degrees=True).as_matrix()
    first = TURNS[0]
    orientations = [first, first @ half_turn, small @ first, TURNS[1], first]
    table = points([[x, 0, 0] for x in range(-2, 3)], orientations)

    placed = Material(dimensions=[5, 1, 1]).run(PlaceOrientations(table, reach=0.1))
    finer = Material(dimensions=[5, 1, 1]).run(
        PlaceOrientations(table, reach=0.1, boundary_angle=1.0)
    )

    np.testing.assert_array_equal(placed.fields.region, [0, 0, 0, 1, 2])
    np.testing.assert_array_equal(finer.fields.region, [0, 0, 1, 2, 3])


def test_the_map_takes_the_place_of_fields_of_the_same_name():
    material = Material(dimensions=[4, 4, 4]).create_uniform_field("grain", 7)
    material = material.create_regional_fields(
        "grain",
        {
            "grain": [7],
            "orientation": Orientation(TURNS[1:2]),
            "solid": [0.5],
            "strength": [90.0],
        },
    )
    table = points([[0, 0, 0]], TURNS[:1])

    placed = material.run(PlaceOrientations(table, reach=10.0))

    np.testing.assert_array_equal(placed.fields.region, 0)
    np.testing.assert_allclose(
        placed.extract("orientation").rotation_matrix,
        np.broadcast_to(TURNS[0], (64, 3, 3)),
    )
    np.testing.assert_allclose(placed.extract("solid"), 0.5)
    np.testing.assert_allclose(placed.extract("strength"), 90.0)


def test_triangles_cover_the_plane_and_a_missing_one_stays_empty(tmp_path):
    path = Path(__file__).parent / "midas_map_cubic.mic"
    lines = path.read_text().splitlines(keepends=True)
    removed = next(
        line for line in lines[4:] if all(abs(float(v)) < 3 for v in line.split()[3:5])
    )
    (tmp_path / "hole.mic").write_text("".join(x for x in lines if x != removed))
    # points 0.25 um apart, within 10 um of the axis in x and y
    material = Material(dimensions=[81, 81, 1], spacing=[0.25] * 3)

    empty = [
        (material.run(PlaceOrientations.from_midas(p)).fields.region < 0).sum()
        for p in [path, tmp_path / "hole.mic"]
    ]

    assert empty[0] == 0
    # a triangle of edge 4 um has an area of 4 sqrt(3) um^2
    assert empty[1] * 0.25**2 == pytest.approx(4 * np.sqrt(3), rel=0.1)


def test_points_that_are_not_on_a_midas_grid_are_refused(tmp_path):
    path = Path(__file__).parent / "midas_map_cubic.mic"
    (tmp_path / "shifted.mic").write_text(
        path.read_text().replace("\t-15.011107\t", "\t-14.5\t")
    )

    assert sorted(PlaceOrientations.from_midas(path).points.apex.unique()) == [-1, 1]
    with pytest.raises(ValueError, match="triangle grid"):
        PlaceOrientations.from_midas(tmp_path / "shifted.mic")


@pytest.mark.parametrize(
    "z, message", [(None, "a z of its own"), ([0.0], "one value for each")]
)
def test_layers_need_a_position_each(z, message):
    path = Path(__file__).parent / "midas_map_cubic.mic"
    with pytest.raises(ValueError, match=message):
        PlaceOrientations.from_midas([path, path], z=z)


def test_layers_are_placed_at_the_z_given_or_written(tmp_path):
    path = Path(__file__).parent / "midas_map_cubic.mic"
    model = PlaceOrientations.from_midas([path, path], z=[-2.0, 2.0])

    assert sorted({p.components[2] for p in model.points.position}) == [-2.0, 2.0]
    higher = tmp_path / "higher.mic"
    higher.write_text(
        path.read_text().replace("%GlobalPosition 0.0", "%GlobalPosition 5.0")
    )
    written = PlaceOrientations.from_midas([path, higher])
    assert sorted({p.components[2] for p in written.points.position}) == [0.0, 5.0]
    (tmp_path / "empty.mic").write_text("%TriEdgeSize 4\n%X Y Eul1\n")
    with pytest.raises(ValueError, match="Eul1"):
        PlaceOrientations.from_midas(tmp_path / "empty.mic")
