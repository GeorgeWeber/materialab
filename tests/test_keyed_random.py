import numpy as np
import pytest
from materialite import KeyedRandom, Material, Orientation
from materialite.keyed_random import get_places, philox
from materialite.models import VoronoiGrains
from numpy.testing import assert_allclose, assert_array_equal


@pytest.fixture
def material():
    return Material([12, 11, 10], origin=[-30, 7, 0], spacing=[3, 1, 0.1])


def with_seed(material, seed=1):
    return material.create_uniform_field("seed", seed)


def test_matches_numpy_philox():
    rng = np.random.default_rng(0)
    for _ in range(50):
        x, y, z, step = [int(i) for i in rng.integers(-(2**40), 2**40, size=4)]
        seed = int(rng.integers(2**62))
        stream, block = [int(i) for i in rng.integers(2**32, size=2)]

        words = philox(np.array([x, y, z]), step, seed, stream, block)

        # NumPy adds one to the counter before it is used
        counter = sum((w % 2**64) << (64 * i) for i, w in enumerate([x, y, z, step]))
        key = seed | (((stream << 32) | block) << 64)
        expected = np.random.Philox(counter=(counter - 1) % 2**256, key=key)
        assert_array_equal(np.array(words, dtype=np.uint64), expected.random_raw(4))


@pytest.mark.parametrize(
    "draw",
    [
        lambda rng: rng.random(),
        lambda rng: rng.random((len(rng.places), 2, 3)),
        lambda rng: rng.integers(-5, 10**12),
        lambda rng: rng.normal(size=(len(rng.places), 3)),
    ],
)
def test_same_numbers_after_crop(material, draw):
    part = material[3:9, 2:, 4:7]
    whole = np.arange(material.num_points)
    in_part = material.create_fields({"i": whole})[3:9, 2:, 4:7].extract("i")

    numbers = draw(KeyedRandom.from_material(with_seed(material)))
    part_numbers = draw(KeyedRandom.from_material(with_seed(part)))

    assert_array_equal(numbers[in_part], part_numbers)


def test_same_events_after_crop(material):
    ids = material.create_fields({"i": np.arange(material.num_points)})
    in_part = ids[3:9, 2:, 4:7].extract("i")
    part = material[3:9, 2:, 4:7]

    points, chances = KeyedRandom.from_material(with_seed(material)).events(1.5)
    part_events = KeyedRandom.from_material(with_seed(part)).events(1.5)

    is_in_part = np.isin(points, in_part)
    assert_array_equal(points[is_in_part], in_part[part_events[0]])
    assert_array_equal(chances[is_in_part], part_events[1])


def test_address_changes_numbers():
    places = np.arange(1000)
    rng = KeyedRandom(1, places)
    numbers = [
        rng.random(),
        rng.random(),
        rng.at(1).random(),
        KeyedRandom(2, places).random(),
        KeyedRandom(1, places, stream="a").random(),
        KeyedRandom(1, places, stream=("a", 1)).random(),
        KeyedRandom(1, np.c_[places, places]).random()[1:],
    ]
    all_numbers = np.concatenate(numbers)
    assert len(np.unique(all_numbers)) == len(all_numbers)
    assert_array_equal(KeyedRandom(1, places).random(), numbers[0])


def test_order_of_calls_does_not_depend_on_shape():
    rng1, rng2 = KeyedRandom(1, np.arange(10)), KeyedRandom(1, np.arange(10))
    expected = rng1.random((10, 7))
    actual = np.c_[rng2.random((10, 3)), rng2.random(), rng2.random((10, 3))]
    assert_array_equal(actual, expected)


def test_seed_at_each_place():
    places = np.arange(6)
    mixed = KeyedRandom([1, 1, 1, 2, 2, 2], places).random()
    assert_array_equal(mixed[:3], KeyedRandom(1, places).random()[:3])
    assert_array_equal(mixed[3:], KeyedRandom(2, places).random()[3:])


def test_some_places():
    rng = KeyedRandom(1, np.arange(10))
    assert_array_equal(rng.at(3, [7, 2]).random(), rng.at(3).random()[[7, 2]])


def test_distributions():
    rng = KeyedRandom(1, np.arange(200000))
    uniform = rng.random()
    assert np.all((uniform >= 0) & (uniform < 1))
    assert_allclose(np.histogram(uniform, 10, (0, 1))[0], 20000, rtol=0.03)
    assert_allclose(np.bincount(rng.integers(4)), 50000, rtol=0.02)
    normal = rng.normal(3.0, 2.0)
    assert_allclose([normal.mean(), normal.std()], [3.0, 2.0], atol=0.02)


def test_event_distribution():
    num_places = 200000
    points, chances = KeyedRandom(1, np.arange(num_places)).events(0.7)
    counts = np.bincount(np.bincount(points, minlength=num_places)) / num_places
    expected = np.exp(-0.7) * np.array([1, 0.7, 0.7**2 / 2, 0.7**3 / 6])
    assert_allclose(counts[:4], expected, atol=0.004)
    assert_allclose(chances.mean(axis=0), 0.5, atol=0.004)
    # Times are not in the order of the places
    assert abs(np.corrcoef(points, np.arange(len(points)))[0, 1]) < 0.01


def test_use_as_rng(material):
    part = material[3:9, 2:, 4:7]
    fields = [
        m.create_random_integer_field("grain", 0, 9, KeyedRandom.from_material(m))
        for m in (with_seed(material), with_seed(part))
    ]
    assert_array_equal(
        fields[0][3:9, 2:, 4:7].extract("grain"), fields[1].extract("grain")
    )

    grains = np.array([50, 3, 3, 8])
    orientations = Orientation.random(4, rng=KeyedRandom(0, grains)).rotation_matrix
    subset = Orientation.random(2, rng=KeyedRandom(0, grains[2:])).rotation_matrix
    assert_allclose(orientations[1], orientations[2])
    assert_allclose(orientations[2:], subset)


def test_wrong_size():
    with pytest.raises(ValueError):
        KeyedRandom(1, np.arange(10)).random(5)


@pytest.mark.parametrize("offset", [0, 0.5, 0.3])
def test_get_places(offset):
    spacing = np.array([5.0e-6, 0.1, 3])
    first = np.array([10**5, -7, 2])
    material = Material([4, 5, 6], origin=(first + offset) * spacing, spacing=spacing)
    places = get_places(material)
    assert_array_equal(places[0], first)
    assert_array_equal(places[-1], first + [3, 4, 5])
    assert_array_equal(get_places(material[1:, 2, 3:])[0], first + [1, 2, 3])


def test_regions_keep_their_luck():
    def make_grains(material):
        material = material.create_uniform_field("seed", 1).run(VoronoiGrains(4))
        rng = KeyedRandom.from_regions(material, "grain")
        return material.assign_random_orientations("grain", rng=rng)

    material = make_grains(Material([24, 12, 12]))
    other = make_grains(Material([18, 12, 12], origin=[6, 0, 0]))
    shared = material.crop(x=[6, 23])
    is_same = shared.extract("grain") == other.extract("grain")
    assert is_same.mean() > 0.8
    np.testing.assert_allclose(
        shared.extract("orientation").rotation_matrix[is_same],
        other.extract("orientation").rotation_matrix[is_same],
    )
