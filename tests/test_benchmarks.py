import numpy as np
import pytest

from materialite import Order2SymmetricTensor
from materialite.benchmarks import benchmark


@pytest.fixture
def pore():
    return benchmark("pore")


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
    share = pore.material(16).extract("solid")
    assert share.min() == 0 and share.max() == 1
    assert share.mean() == pytest.approx(1 - 4 / 3 * np.pi * 0.25**3, abs=1e-3)


def test_read_interpolates_the_stress_in_the_metal(pore):
    material = pore.material(16)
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
    np.testing.assert_allclose(pore.read(everywhere), pore.points @ [1.0, 2.0, 3.0])


def test_unknown_name():
    with pytest.raises(ValueError):
        benchmark("sixty-four")
