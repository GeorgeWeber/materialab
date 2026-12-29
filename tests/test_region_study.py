import numpy as np
import pytest
from materialite import KeyedRandom, Material, Part

BOUNDS = [[0, 0, 0], [99, 99, 99]]


def cube(x, y, z):
    return (np.abs(np.stack([x, y, z]) - 49.5) < 50).all(axis=0)


def make_hardness(material):
    rng = KeyedRandom.from_material(material)
    return material.create_fields({"hardness": rng.normal(100, 50)})


def make_part(process, **options):
    return Part(cube, 1.0, process, bounds=BOUNDS, **options)


def make_random(effect, spread=0.1, seed=0):
    # A number instead of a material, with a known average and effect of the size
    rng = np.random.default_rng(seed)

    def process(material):
        size = material.dimensions[0]
        noise = spread * rng.normal() / size**1.5
        return effect(size) * (1 + noise)

    return make_part(process)


def get_value(result):
    return result


def test_average_of_a_field():
    part = make_part(make_hardness)
    study = part.find_average("hardness", 0.02, size=8)
    assert study.is_settled
    assert study.size == 8
    assert abs(study.value - 100) < study.error < 2
    # Points that are independent of each other need no larger regions
    assert len(study.values) == study.sizes[-1]["num_regions"]
    np.testing.assert_allclose(study.values.mean(), study.value)
    np.testing.assert_allclose(study.sizes[0]["in_blocks"], study.value)
    assert str(study).startswith("Settled: ")
    regions = part.sample(len(study.values), dimensions=[8, 8, 8])
    np.testing.assert_allclose(
        study.values, [r.extract("hardness").mean() for r in regions]
    )


def test_more_regions_for_more_accuracy():
    part = make_part(make_hardness)
    numbers = [
        len(part.find_average("hardness", accuracy, size=4).values)
        for accuracy in (0.05, 0.02)
    ]
    assert numbers[1] > 2 * numbers[0]


def test_larger_regions_until_their_size_does_not_matter():
    # The faces of a region make it too soft
    part = make_random(lambda size: 200 * (1 - 0.5 / size))
    study = part.find_average(get_value, 0.05, size=4)
    assert study.is_settled
    assert [s["size"] for s in study.sizes] == [4, 8, 16, 32][: len(study.sizes)]
    assert study.size > 8
    assert abs(study.value - 200) < study.error < 0.05 * study.value


def test_settled_answers_are_right():
    num_wrong = num_settled = 0
    for seed in range(100):
        part = make_random(lambda size: 1 - 0.5 / size, spread=5.0, seed=seed)
        study = part.find_average(get_value, 0.05, size=8, max_size=32)
        num_settled += study.is_settled
        num_wrong += study.is_settled and abs(study.value - 1) > 0.05
    assert num_settled > 50
    assert num_wrong <= 2


@pytest.mark.parametrize(
    "effect",
    [lambda size: size**3, lambda size: 1 + 0.5 * np.log(size)],
    ids=["sum", "maximum"],
)
def test_property_that_depends_on_the_size_is_not_settled(effect):
    study = make_random(effect).find_average(get_value, 0.05, size=8)
    assert not study.is_settled
    assert "Not settled within 5%" in str(study)
    assert "did not shrink from 8 to 16 points" in str(study)
    # It stops as soon as this is clear
    assert [s["size"] for s in study.sizes] == [8, 16]


def test_reasons_for_stopping():
    part = make_random(lambda size: 1 - 1 / size)
    study = part.find_average(get_value, 0.01, size=8, max_size=16)
    assert not study.is_settled
    assert "Larger regions are needed, but max_size is 16" in str(study)

    study = part.find_average(get_value, 0.001, size=16, max_size=500)
    assert not study.is_settled
    assert "do not fit" in str(study)

    part = make_random(lambda size: 1, spread=30.0)
    study = part.find_average(get_value, 0.01, size=8, max_regions=10)
    assert not study.is_settled
    assert "regions of 8 points are needed, but max_regions is 10" in str(study)
    assert len(study.values) == 10


def test_errors():
    part = make_part(make_hardness)
    with pytest.raises(ValueError, match="fraction"):
        part.find_average("hardness", 5)
    with pytest.raises(ValueError, match="even"):
        part.find_average("hardness", 0.05, size=5)
    with pytest.raises(ValueError, match="at least 8"):
        part.find_average("hardness", 0.05, max_regions=2)
    with pytest.raises(ValueError, match="Found room for 0"):
        part.find_average("hardness", 0.05, size=200)
    with pytest.raises(TypeError, match=r"shape \(64,\).*one number"):
        part.find_average(lambda r: r.extract("hardness"), 0.05, size=4)
    with pytest.raises(ValueError, match="nan"):
        part.find_average(lambda r: np.nan, 0.05, size=4)
    part = make_part(lambda m: m.assign_random_orientations("x_id"))
    with pytest.raises(TypeError, match="orientation holds tensors"):
        part.find_average("orientation", 0.05, size=4)


def test_warning_for_copies():
    def process(material):
        rng = np.random.default_rng(0)
        return material.create_fields({"hardness": rng.random(material.num_points)})

    with pytest.warns(UserWarning, match="not independent"):
        make_part(process).find_average("hardness", 0.2, size=4)


def test_constant_property():
    study = make_random(lambda size: 3.0, spread=0).find_average(get_value, 0.01)
    assert study.is_settled
    assert (study.value, study.error, len(study.values)) == (3.0, 0.0, 8)
