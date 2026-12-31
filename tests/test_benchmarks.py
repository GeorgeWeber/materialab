import numpy as np
import pytest

from materialite import Order2SymmetricTensor
from materialite.benchmarks import Pore, SixtyFour
from materialite.models.small_strain_fft import SmallStrainFFT


@pytest.fixture
def pore():
    return Pore()


def test_the_reference_scores_zero(pore):
    assert pore.score(pore.reference) == 0


def test_score_is_mean_distance_in_percent(pore):
    assert pore.score(pore.reference + 0.01) == pytest.approx(1)


def test_a_text_file_of_numbers_can_be_scored(pore, tmp_path):
    path = tmp_path / "answers.txt"
    np.savetxt(path, pore.reference)
    assert pore.score(path) == pytest.approx(0)


def test_wrong_count_or_nan_is_refused(pore):
    with pytest.raises(ValueError):
        pore.score(pore.reference[:-1])
    with pytest.raises(ValueError):
        pore.score(np.full_like(pore.reference, np.nan))


def test_solid_is_the_share_of_metal(pore):
    share = Pore(points_per_side=16).material.extract("solid")
    assert share.min() == 0 and share.max() == 1
    radius = pore.problem["pore"]["radius"]
    assert share.mean() == pytest.approx(1 - 4 / 3 * np.pi * radius**3, abs=2e-3)


def test_the_points_are_in_the_metal_of_the_box(pore):
    radius = pore.problem["pore"]["radius"]
    distance = np.linalg.norm(pore.points - 0.5, axis=1)
    assert distance.min() > radius - 1e-5
    assert pore.points.min() >= 0 and pore.points.max() <= 1


def test_read_interpolates_the_stress_in_the_metal(pore):
    material = Pore(points_per_side=16).material
    position = material.fields[["x", "y", "z"]].to_numpy()
    linear = position @ [1.0, 2.0, 3.0]
    solid = material.extract("solid")
    components = np.zeros((material.num_points, 6))
    components[:, 2] = solid  # a uniform stress of 1 in the metal
    uniform = material.create_fields({"stress": Order2SymmetricTensor(components, "p")})
    np.testing.assert_allclose(pore.read(uniform), 1)

    components[:, 2] = linear
    everywhere = material.create_fields(
        {"stress": Order2SymmetricTensor(components, "p"), "solid": 1.0}
    )
    # the interpolation wraps round the periodic box, so compare away from the faces
    inside = pore.points[np.all(np.abs(pore.points - 0.5) < 0.5 - 1 / 32, axis=1)]
    np.testing.assert_allclose(pore.read(everywhere, inside), inside @ [1.0, 2.0, 3.0])


def test_a_solved_material_can_be_scored(pore):
    def nothing_to_see(material):
        components = np.zeros((material.num_points, 6))
        components[:, 2] = material.extract("solid")  # 1 everywhere in the metal
        return material.create_fields(
            {"stress": Order2SymmetricTensor(components, "p")}
        )

    solved = pore.material.run(nothing_to_see)
    assert pore.score(solved) == pytest.approx(pore.score(np.ones(39)))


@pytest.fixture
def grains():
    return SixtyFour()


def test_sixty_four_reference_scores_zero(grains):
    assert grains.reference.shape == (64, 2)
    assert grains.score(grains.reference) == 0


def test_grains_are_equal_cubes_in_the_stated_order(grains):
    fields = grains.material.fields
    assert np.all(np.bincount(fields["grain"]) == 16**3 / 64)
    first = fields[fields["grain"] == 16 * 1 + 4 * 2 + 3]
    assert np.all(first[["x", "y", "z"]].min() > [0.25, 0.5, 0.75])


def test_orientations_follow_the_angles_as_described(grains):
    phi1, Phi, _ = np.radians(grains.problem["angles"]).T
    crystal_z = np.stack(
        [np.sin(phi1) * np.sin(Phi), -np.cos(phi1) * np.sin(Phi), np.cos(Phi)], 1
    )
    orientations = grains.material.extract("orientation").rotation_matrix
    grain = grains.material.extract("grain").astype(int)
    np.testing.assert_allclose(orientations[:, :, 2], crystal_z[grain], atol=1e-12)


def test_load_pulls_and_pushes_back(grains):
    load = grains.load_schedule
    pulled = sum(load.strain_increment(i * 0.5, 0.5).components for i in range(20))
    pushed = sum(load.strain_increment(10 + i * 0.5, 0.5).components for i in range(20))
    np.testing.assert_allclose(pulled, [0, 0, 0.01, 0, 0, 0], atol=1e-15)
    np.testing.assert_allclose(pushed, [0, 0, -0.01, 0, 0, 0], atol=1e-15)


def test_a_coarse_run_scores_near_the_reference():
    grains = SixtyFour(points_per_side=4)
    model = SmallStrainFFT(
        grains.load_schedule,
        end_time=20,
        initial_time_increment=2.0,
        constitutive_model=grains.constitutive_model,
    )
    solved = grains.material.run(model, output_times=grains.times)
    assert 0 < grains.score(solved) < 15


def test_a_solved_material_needs_both_times(grains):
    components = np.zeros((grains.material.num_points, 6))
    once = grains.material.create_fields(
        {"stress": Order2SymmetricTensor(components, "p")}
    )
    with pytest.raises(ValueError, match="output_times"):
        grains.score(once)


def test_points_per_side_must_split_into_the_grains():
    with pytest.raises(ValueError):
        SixtyFour(points_per_side=10)
