import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from materialite import Material
from materialite.models import FarFieldDiffraction, FindGrains, Reflections
from materialite.tensor import Order2SymmetricTensor, Orientation, Scalar, Vector

WAVELENGTH = 0.173
DISTANCE = 1.0e6


@pytest.fixture
def instrument():
    return FarFieldDiffraction(
        Reflections.fcc(3.6), WAVELENGTH, distance=DISTANCE, pixel_size=200.0
    )


def polycrystal(num_grains, seed=0, strain=1e-3, size=1000.0, points=20):
    rng = np.random.default_rng(seed)
    material = Material(dimensions=[points] * 3, spacing=[size / points] * 3)
    material = material.create_voronoi(num_regions=num_grains, rng=rng)
    material = material.assign_random_orientations(rng=rng)
    ids = material.extract_regional_field("region")["region"].to_numpy()
    strains = Order2SymmetricTensor(rng.normal(0, strain, (len(ids), 6)), "p")
    return material.create_regional_fields(
        "region", {"region": ids, "elastic_strain": strains}
    )


def compare(found, material):
    """Misorientation (degrees), position and strain error of the found grain that best
    matches each true one."""
    truth = material.region_centroids().extract_regional_field("region")
    grains = found.extract_regional_field("region")
    symmetries = Reflections.fcc(3.6).symmetries().rotation_matrix
    errors = []
    for _, true_grain in truth.iterrows():
        equivalents = true_grain.orientation.rotation_matrix @ symmetries
        traces = [
            np.einsum("sij,ij->s", equivalents, q.rotation_matrix).max()
            for q in grains.orientation
        ]
        best = int(np.argmax(traces))
        grain = grains.iloc[best]
        errors.append(
            (
                np.degrees(np.arccos(np.clip((traces[best] - 1) / 2, -1, 1))),
                np.linalg.norm(
                    grain.centroid.components - true_grain.centroid.components
                ),
                np.abs(
                    grain.elastic_strain.components
                    - true_grain.elastic_strain.components
                ).max(),
            )
        )
    return np.array(errors).T


@pytest.mark.parametrize(
    "reflections, num_vectors, num_symmetries",
    [
        (Reflections.fcc(3.6), 8 + 6 + 12 + 24, 24),
        (Reflections.bcc(2.87), 12 + 6 + 24 + 12, 24),
        (Reflections.hcp(2.95, 4.68), 6 + 2 + 12 + 12 + 6 + 12, 12),
    ],
)
def test_reflections_and_their_symmetries(reflections, num_vectors, num_symmetries):
    assert len(reflections) == num_vectors
    assert len(reflections.symmetries().rotation_matrix) == num_symmetries


def test_spots_obey_bragg_and_lie_on_the_diffracted_ray(instrument):
    rng = np.random.default_rng(1)
    g = rng.normal(size=(50, 3))
    g *= (rng.uniform(0.45, 0.9, 50) / np.linalg.norm(g, axis=1))[:, None]
    position = rng.uniform(-500, 500, 3)
    omega, y, z, recorded = instrument.spot_positions(
        Vector(g, "h"), Vector(position), Scalar([1.0, -1.0], "b")
    )
    beam = np.array([1.0, 0, 0]) / WAVELENGTH
    seen = recorded.reorder("bh").components
    assert seen.sum() > 20
    for b, h in zip(*np.nonzero(seen)):
        turn = Rotation.from_euler("z", omega.reorder("bh").components[b, h])
        diffracted = beam + turn.apply(g[h])
        # elastic scattering: the wave keeps its length
        np.testing.assert_allclose(np.linalg.norm(diffracted), 1 / WAVELENGTH)
        start = turn.apply(position)
        steps = (DISTANCE - start[0]) / diffracted[0]
        spot = start + steps * diffracted
        np.testing.assert_allclose(spot[1], y.reorder("bh").components[b, h])
        np.testing.assert_allclose(spot[2], z.reorder("bh").components[b, h])


@pytest.mark.parametrize("expansion", [0.0, 2e-3])
def test_ring_radius_follows_the_strain(instrument, expansion):
    material = Material(dimensions=[1, 1, 1]).create_uniform_field("region", 0)
    strain = expansion * Order2SymmetricTensor.identity()
    material = material.create_regional_fields(
        "region",
        {
            "region": [0],
            "orientation": Orientation(Orientation.identity().rotation_matrix[None]),
            "elastic_strain": Order2SymmetricTensor(strain.components[None], "p"),
        },
    )
    spots = material.run(instrument).state["spots"]

    lengths = instrument.reflections.vectors.norm.components / (1 + expansion)
    two_theta = 2 * np.arcsin(WAVELENGTH * lengths[spots.reflection] / 2)
    np.testing.assert_allclose(
        np.hypot(spots.y, spots.z), DISTANCE * np.tan(two_theta), rtol=1e-9
    )


def test_spots_the_detector_cannot_separate_are_recorded_once(instrument):
    material = Material(dimensions=[2, 1, 1])
    material = material.create_fields({"region": [0, 1]})
    one = material.create_regional_fields(
        "region",
        {
            "region": [0, 1],
            "orientation": Orientation(np.tile(np.eye(3), (2, 1, 1))),
        },
    )
    spots = one.run(instrument).state["spots"]
    alone = one.crop_by_id(x=[0, 0]).run(instrument).state["spots"]

    assert len(spots) == len(alone)
    np.testing.assert_allclose(spots.intensity.sum(), 2 * alone.intensity.sum())
    assert spots.omega.between(0, 360).all()


def test_finds_grains_from_noisy_spots(instrument):
    material = polycrystal(12)
    spots = material.run(instrument).state["spots"]
    rng = np.random.default_rng(2)
    spots["y"] += rng.normal(0, 50, len(spots))
    spots["z"] += rng.normal(0, 50, len(spots))
    spots["omega"] = (spots.omega + rng.normal(0, 0.1, len(spots))) % 360
    spots = spots.sample(frac=0.9, random_state=3)[["omega", "y", "z", "intensity"]]

    sample = Material(dimensions=[20] * 3, spacing=[50] * 3)
    found = sample.run(FindGrains(spots, instrument))

    assert len(found.extract_regional_field("region")) == 12
    misorientation, distance, strain = compare(found, material)
    assert misorientation.max() < 0.05
    assert distance.max() < 40
    assert strain.max() < 5e-4
    assert found.state["unexplained_spots"] < 0.05


def test_finds_grains_far_from_the_axis(instrument):
    material = polycrystal(8, size=3000.0, points=15)
    spots = material.run(instrument).state["spots"]

    sample = Material(dimensions=[15] * 3, spacing=[200] * 3)
    found = sample.run(FindGrains(spots, instrument))

    misorientation, distance, strain = compare(found, material)
    assert misorientation.max() < 0.01
    assert distance.max() < 5
    assert strain.max() < 5e-5


def test_runs_again_on_its_own_result(instrument):
    material = polycrystal(4)
    spots = material.run(instrument).state["spots"]
    sample = Material(dimensions=[10] * 3, spacing=[100] * 3)
    sample = sample.create_uniform_field("region", 0).create_uniform_field(
        "orientation", Orientation.identity()
    )

    found = sample.run(FindGrains(spots, instrument))
    again = found.run(FindGrains(spots, instrument))

    assert set(found.fields.region) == {0, 1, 2, 3}
    assert len(again.extract("orientation").rotation_matrix) == 1000
    volumes = found.extract_regional_field("region").volume
    np.testing.assert_allclose(volumes.sum(), 1000 * 100**3)


def test_warns_when_stress_is_there_without_elastic_strain(instrument):
    material = polycrystal(2).remove_field("elastic_strain", "region")
    material = material.create_fields(
        {"stress": Order2SymmetricTensor.zero().repeat(material.num_points)}
    )
    with pytest.warns(UserWarning, match="elastic_strain"):
        material.run(instrument)


def test_says_so_when_no_grain_fits(instrument):
    spots = polycrystal(3).run(instrument).state["spots"]
    wrong = FarFieldDiffraction(
        Reflections.fcc(4.05), WAVELENGTH, distance=DISTANCE, pixel_size=200.0
    )
    with pytest.raises(ValueError, match="No grain"):
        Material().run(FindGrains(spots, wrong))
