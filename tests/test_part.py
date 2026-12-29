import warnings

import numpy as np
import pytest
import pyvista as pv
from materialite import Box, KeyedRandom, Material, Part, Sphere
from materialite.border import BorderSearch
from materialite.models import GrainCoarseningModel, VoronoiGrains
from scipy.ndimage import uniform_filter

BOUNDS = [[-10, -10, -10], [10, 10, 10]]


def ball(x, y, z):
    return x**2 + y**2 + z**2 < 9.75**2


def make_grains(material):
    # Uses only what Materialite had before Part
    num_grains = max(material.num_points // 27, 1)
    material = material.create_voronoi(num_grains, "grain")
    material = material.assign_random_orientations("grain")
    return material.apply(lambda grain: grain % 3, grain="grain", return_="phase")


def grow_grains(material):
    # Grains in the part, and powder with the ID 0 around it
    material = material.run(VoronoiGrains(grain_size=4))
    grains = np.where(material.extract("inside"), material.extract("grain"), 0)
    material = material.create_fields({"grain": grains})
    return material.run(GrainCoarseningModel(sweeps=3, keyed=True))


def make_hardness(material):
    rng = KeyedRandom.from_material(material)
    return material.create_fields({"hardness": rng.normal(100, 10)})


def divide_by(total):
    def process(material):
        hardness = make_hardness(material).extract("hardness")
        return material.create_fields({"relative": hardness / total(hardness)})

    return process


def test_region_is_an_ordinary_material():
    part = Part(ball, 0.5, make_grains, bounds=BOUNDS)
    region = part.crop(x=[1, 3], y=[-0.6, 0.6], z=[8, 11])
    assert isinstance(region, Material)
    np.testing.assert_array_equal(region.dimensions, [5, 3, 7])
    np.testing.assert_allclose(region.origin, [1, -0.5, 8])
    np.testing.assert_allclose(region.spacing, 0.5)
    assert {"grain", "orientation", "phase"} <= set(region.get_fields().columns)
    x, y, z = region.extract(["x", "y", "z"]).T
    np.testing.assert_array_equal(region.extract("inside"), ball(x, y, z))


def test_whole_part_by_default():
    region = Part(ball, 1.0, bounds=BOUNDS).crop(z=[0, 2])
    np.testing.assert_array_equal(region.dimensions, [21, 21, 3])


@pytest.mark.parametrize(
    "shape",
    [
        ball,
        Sphere(9.75, [0, 0, 0]),
        pv.Sphere(radius=9.75, theta_resolution=99, phi_resolution=99),
    ],
)
def test_random_regions_are_inside(shape):
    part = Part(shape, 0.5, make_grains, bounds=BOUNDS)
    regions = list(part.sample(12, [8, 4, 6]))
    assert len(regions) == 12
    assert all(r.extract("inside").all() for r in regions)
    assert all(tuple(r.dimensions) == (8, 4, 6) for r in regions)
    origins = np.array([r.origin for r in regions])
    assert len(np.unique(origins, axis=0)) == 12
    np.testing.assert_allclose(origins * 2, np.round(origins * 2))

    # The same seed gives the same places, however many are asked for
    again = [r.origin for r in part.sample(3, [8, 4, 6])]
    np.testing.assert_array_equal(again, origins[:3])
    other = [r.origin for r in part.sample(3, [8, 4, 6], seed=1)]
    assert not np.array_equal(other, origins[:3])


def test_random_places_are_uniform():
    part = Part(lambda x, y, z: x > 0, 1.0, bounds=[[-20, 0, 0], [20, 9, 9]])
    places = np.array([r.origin for r in part.sample(2000, 3)])
    assert places[:, 0].min() == 1 and places[:, 0].max() == 18
    expected = np.array([9.5, 3.5, 3.5])
    spread = np.sqrt((np.array([18, 8, 8]) ** 2 - 1) / 12 / 2000)
    assert np.all(np.abs(places.mean(axis=0) - expected) < 4 * spread)


def test_regions_are_calculated_when_asked_for():
    calls = []

    def process(material):
        calls.append(material)
        return material

    regions = Part(ball, 0.5, process, bounds=BOUNDS).sample(5, 4)
    assert len(calls) == 0
    next(regions)
    assert len(calls) == 1


def test_sample_from_existing_material():
    source = Material([20, 20, 20]).create_random_integer_field("grain", 1000)
    part = Part(
        Box([0, 0, 0], [19, 19, 19]),
        spacing=1,
        process=lambda material: material.sample_from(source),
        bounds=[source.min_corner, source.max_corner],
    )
    for region in part.sample(5, 6):
        ranges = dict(zip("xyz", np.transpose([region.min_corner, region.max_corner])))
        np.testing.assert_array_equal(
            region.extract("grain"), source.crop(**ranges).extract("grain")
        )


def test_warning_when_samples_are_copies():
    def fixed_seed(material):
        rng = np.random.default_rng(0)
        return material.create_voronoi(10, "grain", rng=rng)

    with pytest.warns(UserWarning, match="field grain is identical"):
        list(Part(ball, 0.5, fixed_seed, bounds=BOUNDS).sample(3, 6))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        list(Part(ball, 0.5, make_grains, bounds=BOUNDS).sample(3, 6))


def test_regions_with_border_match_whole_part():
    # This part is small enough to calculate as a whole
    part = Part(ball, 0.5, grow_grains, bounds=BOUNDS, seed=3)
    ranges = dict(x=[6, 10], y=[-2, 2], z=[-1, 3])
    region = part.crop(**ranges)
    whole = part.crop().crop(**ranges)
    assert 0 < whole.extract("inside").mean() < 1
    assert np.mean(region.extract("grain") != whole.extract("grain")) > 0.01

    search = part.find_border("grain", region)
    matched = part.with_border(search)
    assert search.border > 0
    assert f"border of {search.border} points" in repr(matched)
    np.testing.assert_array_equal(
        matched.crop(**ranges).extract("grain"), whole.extract("grain")
    )
    assert part.border == 0 and "do not match the whole part" in repr(part)

    for region in matched.sample(3, 8):
        ranges = dict(zip("xyz", np.transpose([region.min_corner, region.max_corner])))
        np.testing.assert_array_equal(
            region.extract("grain"), part.crop().crop(**ranges).extract("grain")
        )


def test_apply_needs_no_border():
    def process(material):
        material = make_hardness(material)
        return material.apply(lambda h: h**2, h="hardness", return_="squared")

    part = Part(ball, 0.5, process, bounds=BOUNDS)
    region = next(part.sample(1, 8))
    assert part.find_border("squared", region).border == 0


@pytest.mark.parametrize("total", [np.mean, np.max])
def test_reason_for_whole_volume_totals(total):
    part = Part(ball, 0.5, divide_by(total), bounds=BOUNDS)
    region = next(part.sample(1, 6))
    search = part.find_border("relative", region, max_border=8)
    assert search.border is None
    assert "a step uses the whole volume" in str(search)
    with pytest.raises(ValueError, match="a step uses the whole volume"):
        part.with_border(search)


def test_reason_for_sums_and_random_numbers():
    part = Part(ball, 0.5, divide_by(np.sum), bounds=BOUNDS)
    region = next(part.sample(1, 6))
    search = part.find_border("relative", region, max_border=8)
    assert "depends on the box" in str(search)

    part = Part(ball, 0.5, make_grains, bounds=BOUNDS)
    search = part.find_border("grain", region, max_border=8)
    assert "different answers for the same material" in str(search)
    assert isinstance(search, BorderSearch)


def test_errors():
    part = Part(ball, 0.5)
    with pytest.raises(ValueError, match="with bounds"):
        part.crop(x=[0, 1])
    with pytest.raises(ValueError, match="with bounds"):
        part.sample(1, 4)
    with pytest.raises(ValueError, match="no points"):
        part.crop([0.1, 0.2], [0, 1], [0, 1])
    part = Part(ball, 0.5, bounds=BOUNDS)
    with pytest.raises(ValueError, match="Use a smaller region"):
        part.sample(1, 30)
    with pytest.raises(ValueError, match="Use a smaller region"):
        part.sample(1, 100)


def test_places_without_calculating():
    part = Part(ball, 0.5, bounds=BOUNDS)
    places = part.find_places(4, [8, 4, 6], seed=2)
    regions = [part.crop(**place) for place in places]
    for region, sample in zip(regions, part.sample(4, [8, 4, 6], seed=2)):
        np.testing.assert_array_equal(region.dimensions, [8, 4, 6])
        np.testing.assert_array_equal(region.origin, sample.origin)
    assert part.find_places(0, 4) == [] and list(part.sample(0, 4)) == []


def test_error_for_region_outside_part():
    with pytest.raises(ValueError, match="Check the units"):
        Part(ball, 0.5, bounds=BOUNDS).crop([100, 102], [0, 2], [0, 2])


def test_process_can_return_a_number_but_not_nothing():
    ranges = dict(x=[0, 2], y=[0, 2], z=[0, 2])

    def measure(material):
        return make_hardness(material).extract("hardness").mean()

    part = Part(ball, 0.5, measure, bounds=BOUNDS)
    assert len([float(value) for value in part.sample(3, 4)]) == 3
    with pytest.raises(TypeError, match="returned float"):
        part.with_border(2).crop(**ranges)
    with pytest.raises(TypeError, match="returned None"):
        Part(ball, 0.5, lambda material: None, bounds=BOUNDS).crop(**ranges)


def test_border_covers_every_given_field():
    def process(material):
        material = make_hardness(material)
        smooth = uniform_filter(
            material.extract("hardness").reshape(material.dimensions), 5
        )
        return material.create_fields({"smooth": smooth.ravel()})

    part = Part(ball, 0.5, process, bounds=BOUNDS)
    region = next(part.sample(1, 6))
    assert part.find_border("hardness", region).border == 0
    search = part.find_border(["hardness", "smooth"], region)
    assert search.border == 2
    assert "checked for hardness and smooth only" in repr(part.with_border(search))
