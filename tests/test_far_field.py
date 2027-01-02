from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from materialite import Material
from materialite.models import (
    FarFieldDiffraction,
    FindGrains,
    PlaceGrains,
    Reflections,
)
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


def test_finds_both_twins_though_they_share_planes(instrument):
    rng = np.random.default_rng(0)
    parent = Orientation.random(rng=rng).rotation_matrix
    normal = np.ones(3) / np.sqrt(3)
    half_turn = 2 * np.outer(normal, normal) - np.eye(3)
    material = Material(dimensions=[20] * 3, spacing=[50] * 3)
    material = material.create_voronoi(num_regions=2, rng=rng)
    material = material.create_regional_fields(
        "region",
        {
            "region": [0, 1],
            "orientation": Orientation(np.array([parent, parent @ half_turn])),
            "elastic_strain": Order2SymmetricTensor(np.zeros((2, 6)), "p"),
        },
    )
    spots = material.run(instrument).state["spots"]

    found = Material(dimensions=[20] * 3, spacing=[50] * 3).run(
        FindGrains(spots, instrument)
    )

    assert len(found.extract_regional_field("region")) == 2
    misorientation, distance, strain = compare(found, material)
    assert misorientation.max() < 0.01
    assert distance.max() < 5
    assert strain.max() < 5e-5


def test_a_spot_smeared_along_its_ring_stays_on_it(instrument):
    rng = np.random.default_rng(0)
    material = Material(dimensions=[6] * 3, spacing=[30] * 3)
    material = material.create_uniform_field("region", 0)
    turns = Orientation.from_rotation_vector(
        Vector(rng.normal(0, np.radians(1.0), (216, 3)), "p")
    )
    material = material.create_fields(
        {"orientation": turns @ Orientation.random(rng=rng)}
    )

    spots = material.run(instrument).state["spots"]

    rings = instrument.reflections.vectors.norm.components
    two_theta = 2 * np.arcsin(WAVELENGTH * rings[spots.reflection] / 2)
    assert spots.omega_width.median() > 0.5
    # within a pixel in ten of the unstrained ring: positions in the grain, not the smear
    np.testing.assert_allclose(
        np.hypot(spots.y, spots.z), DISTANCE * np.tan(two_theta), rtol=0, atol=100
    )


def test_warns_when_the_lattice_is_off(instrument):
    spots = polycrystal(4).run(instrument).state["spots"]
    off = FarFieldDiffraction(
        Reflections.fcc(3.6 * 1.002), WAVELENGTH, distance=DISTANCE, pixel_size=200.0
    )
    with pytest.warns(UserWarning, match="hydrostatic"):
        Material(dimensions=[20] * 3, spacing=[50] * 3).run(FindGrains(spots, off))


def test_records_and_reads_half_a_turn():
    half = FarFieldDiffraction(
        Reflections.fcc(3.6),
        WAVELENGTH,
        distance=DISTANCE,
        pixel_size=200.0,
        omega_range=(0.0, 180.0),
    )
    material = polycrystal(6)
    spots = material.run(half).state["spots"]

    found = Material(dimensions=[20] * 3, spacing=[50] * 3).run(FindGrains(spots, half))

    assert spots.omega.max() <= 180
    misorientation, distance, _ = compare(found, material)
    assert misorientation.max() < 0.01
    assert distance.max() < 5


def test_reflections_are_complete_and_have_both_signs():
    # every fcc reflection with h^2 + k^2 + l^2 up to that of the 13th family
    assert len(Reflections.fcc(3.6, num_families=13)) == 258
    one_sided = Reflections(Vector(np.array([[1.0, 0, 0], [0, 1, 0]]), "h"))
    assert len(one_sided) == 4


def test_volumes_of_a_flat_material_add_up(instrument):
    material = Material(dimensions=[20, 20, 1], spacing=[50] * 3)
    material = material.create_voronoi(num_regions=3, rng=np.random.default_rng(0))
    material = material.assign_random_orientations(rng=np.random.default_rng(1))
    spots = material.run(instrument).state["spots"]

    found = Material(dimensions=[20, 20, 1], spacing=[50] * 3).run(
        FindGrains(spots, instrument)
    )

    volumes = found.extract_regional_field("region").volume
    np.testing.assert_allclose(volumes.sum(), 400 * 50**3)


def test_refuses_spots_it_cannot_use(instrument):
    spots = polycrystal(2).run(instrument).state["spots"]
    with pytest.raises(ValueError, match="columns"):
        FindGrains(spots[["y", "z"]], instrument)
    with pytest.raises(ValueError, match="rows"):
        FindGrains(spots.iloc[:0], instrument)
    with pytest.raises(ValueError, match="missing or infinite"):
        FindGrains(spots.assign(y=np.nan), instrument)


# The two table files in this folder were written by MIDAS's and hexrd's own writers, and
# the spots below are those that the same program's forward model gives for their grains
# (midas-diffract 0.11 and hexrd 0.10.7), as omega in degrees and y and z in micrometres
# from the beam. Each file holds a cubic grain and a hexagonal one.
TABLE_SPOTS = {
    "from_midas": (
        "midas_Grains.csv",
        [
            [
                (103.8561, 75283.5225, -34072.8528),
                (104.5713, 94032.9341, -129315.4185),
                (111.8398, 57389.515, 59972.016),
            ],
            [
                (100.3786, -66493.3396, -97011.3139),
                (-131.92, -44367.3237, -89869.0497),
                (46.4669, -93889.4138, -36168.3349),
            ],
        ],
    ),
    "from_hexrd": (
        "hexrd_grains.out",
        [
            [
                (329.4255, 16426.026, -81657.7456),
                (345.3636, 149619.3181, -57096.1721),
                (221.3461, 138680.7315, 79498.1693),
            ],
            [
                (39.2191, 56910.9685, -36973.1968),
                (41.7089, 65919.3722, 39801.5308),
                (309.2336, 29477.9606, 60798.5881),
            ],
        ],
    ),
}


@pytest.mark.parametrize("reader", TABLE_SPOTS)
def test_grains_read_from_a_table_make_the_spots_its_program_predicts(reader):
    filename, expected = TABLE_SPOTS[reader]
    path = Path(__file__).parent / filename
    grains = getattr(PlaceGrains, reader)(path).grains
    crystals = [Reflections.fcc(3.615), Reflections.hcp(2.95, 4.686)]
    for (_, grain), reflections, spots in zip(grains.iterrows(), crystals, expected):
        instrument = FarFieldDiffraction(
            reflections, WAVELENGTH, DISTANCE, pixel_size=200.0
        )
        h = Vector(reflections.vectors.components, "h").rotate(grain.orientation)
        g = (Order2SymmetricTensor.identity() + grain.elastic_strain).inv @ h
        omega, y, z, recorded = instrument.spot_positions(
            g, grain.centroid, Scalar([1.0, -1.0], "b")
        )
        seen = recorded.reorder("bh").components
        omega, y, z = (a.reorder("bh").components[seen] for a in (omega, y, z))
        for spot in spots:
            difference = np.stack([np.degrees(omega), y, z], axis=1) - spot
            difference[:, 0] = (difference[:, 0] + 180) % 360 - 180
            assert (np.abs(difference) < [0.01, 2.0, 2.0]).all(axis=1).any()


def test_reads_midas_crystal_axes_and_grain_sizes():
    path = Path(__file__).parent / "midas_Grains.csv"
    grains = PlaceGrains.from_midas(path).grains
    row = path.read_text().splitlines()[-1].split()
    matrix = np.array(row[1:10], float).reshape(3, 3)
    # MIDAS has the hexagonal a at -30 degrees from its x; a hexagonal cell cannot tell
    # this from +30, but a trigonal one can
    a = [np.cos(np.pi / 6), -np.sin(np.pi / 6), 0]
    np.testing.assert_allclose(
        grains.orientation.iloc[1].rotation_matrix[:, 0], matrix @ a, atol=1e-8
    )
    assert grains.volume[1] / grains.volume[0] == pytest.approx((45 / 40) ** 3)
    assert list(grains.grain_id) == [101, 102]
    assert list(grains.phase_number) == [1, 2]


def test_places_the_grains_of_a_table_in_a_material():
    grains = pd.DataFrame(
        {
            "orientation": Orientation(np.stack([np.eye(3)] * 3), "p"),
            "centroid": Vector([[-3.0, 0, 0], [3.0, 0, 0], [500.0, 0, 0]], "p"),
            "name": ["left", "right", "far away"],
        }
    )
    material = Material(dimensions=[8, 4, 4], spacing=[2.0] * 3)
    with pytest.warns(UserWarning, match="1 grains got no point"):
        placed = material.run(PlaceGrains(grains))
    fields = placed.get_fields()
    assert ((fields.region == 0) == (fields.x < material.center[0])).all()
    table = placed.extract_regional_field("region")
    assert table.volume.sum() == pytest.approx(8 * 4 * 4 * 8.0)
    assert list(table["name"]) == ["left", "right", "far away"]
    np.testing.assert_allclose(
        table.centroid.iloc[0].components, material.center + [-3.0, 0, 0]
    )
    with pytest.raises(ValueError, match="centroid"):
        PlaceGrains(grains.drop(columns="centroid"))


def test_refuses_tables_it_cannot_read_and_marks_unsolved_strain(tmp_path):
    folder = Path(__file__).parent
    lines = (folder / "midas_Grains.csv").read_text().splitlines()
    names = lines[-3].lstrip("%").split()

    def write(column, value):
        row = lines[-1].split()
        row[names.index(column)] = value
        path = tmp_path / "Grains.csv"
        path.write_text("\n".join(lines[:-1] + ["\t".join(row)]))
        return path

    for column, value in [("RMSErrorStrain", "nan"), ("eKen11", "-1.0e4")]:
        with pytest.warns(UserWarning, match="no strain for 1 grains"):
            grains = PlaceGrains.from_midas(write(column, value)).grains
        assert np.isnan(grains.elastic_strain.iloc[1].components).all()
        assert np.isfinite(grains.elastic_strain.iloc[0].components).all()
    with pytest.raises(ValueError, match="rotation"):
        PlaceGrains.from_midas(write("O11", "nan"))
    with pytest.raises(ValueError, match="value of the table"):
        PlaceGrains.from_midas(folder / "midas_Grains.csv", region_label="grain_id")
    with pytest.raises(ValueError, match="crystal axes"):
        PlaceGrains.from_midas(write("beta", "101.5"))
    with pytest.raises(ValueError, match="O11"):
        PlaceGrains.from_midas(folder / "hexrd_grains.out")
    with pytest.raises(ValueError):
        PlaceGrains.from_hexrd(folder / "midas_Grains.csv")
