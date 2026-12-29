import numpy as np
import pytest
from materialite import Material, Order2SymmetricTensor, compare_materials
from materialite.compare import _shuffle, _test
from scipy.spatial import cKDTree

SIZE = 12


def grains(rng, size=SIZE, diameter=4.0, stretch=(1.0, 1.0, 1.0), even=False):
    """Voronoi grains with random numbers, cut out of a larger block."""
    material = Material(dimensions=np.broadcast_to(size, 3))
    points = material.fields[["x", "y", "z"]].to_numpy() / stretch
    margin = 3.0 * diameter
    length = points.max(axis=0) + 2.0 * margin
    if even:
        axes = [np.arange(0.0, n, diameter) for n in length]
        seeds = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        seeds += rng.uniform(0.0, diameter, 3) + rng.uniform(-1, 1, seeds.shape)
    else:
        seeds = rng.random((int(np.prod(length) / diameter**3), 3)) * length
    names = rng.permutation(10**6)[: len(seeds)]
    grain = names[cKDTree(seeds - margin).query(points)[1]]
    return material.create_fields({"grain": grain})


def with_stress(material, rng, exponent=1.0):
    """One random stress per grain, with some scatter inside."""
    _, grain = np.unique(material.extract("grain"), return_inverse=True)
    stress = rng.normal(size=(grain.max() + 1, 6))[grain]
    stress = stress + 0.3 * rng.normal(size=stress.shape)
    stress = np.sign(stress) * np.abs(stress) ** exponent
    stress = 100.0 * stress / stress.std(axis=0) + 50.0
    return material.create_fields({"stress": Order2SymmetricTensor(stress)})


def group(seed, num_samples=10, **kwargs):
    rng = np.random.default_rng(seed)
    return [grains(rng, **kwargs) for _ in range(num_samples)]


def stressed_group(seed, num_samples=10, exponent=1.0, **kwargs):
    rng = np.random.default_rng(seed)
    materials = group(seed, num_samples, **kwargs)
    return [with_stress(m, rng, exponent) for m in materials]


def count_boundaries(materials):
    grids = [m.extract("grain").reshape(m.dimensions) for m in materials]
    return np.mean([(np.diff(g, axis=a) != 0).mean() for g in grids for a in range(3)])


def test_same_process():
    result = compare_materials(
        stressed_group(0), stressed_group(1), values="stress", regions="grain"
    )

    assert not result.different
    assert result.num_samples == [10, 10]
    assert list(result.aspects) == [
        "values of stress",
        "pattern of grain",
        "pattern of stress",
        "link of grain and stress",
    ]
    assert str(result).startswith("No difference found (p = ")


def test_false_alarms_are_as_rare_as_promised():
    # Numbers that are linked, have a long tail, and outnumber the samples
    rng = np.random.default_rng(0)
    mix = rng.normal(size=(5, 40))
    p_values = []
    for _ in range(1000):
        numbers = np.exp(rng.normal(size=(12, 5))) @ mix
        p_values.append(_test(numbers, _shuffle(6, 6, 200, rng))[0])

    # The smaller of two p-values is below 0.05 in 5% to 10% of the cases
    assert 0.03 < np.mean(np.array(p_values) < 0.05) < 0.12


@pytest.mark.parametrize(
    "kwargs",
    [
        {"diameter": 4.8},
        {"stretch": (0.8, 1.0, 1.25)},
        {"even": True, "diameter": 3.61},
    ],
)
def test_different_grains(kwargs):
    result = compare_materials(group(0), group(1, **kwargs), regions="grain")

    assert result.different
    assert str(result).startswith("Different (p = ")
    assert result.aspects["pattern of grain"].number.startswith("share in unlike grain")


def test_same_amount_of_boundary_in_another_pattern():
    # The case above with evenly spaced grains can't be seen in the number of boundaries
    random, even = group(0, 40), group(1, 40, even=True, diameter=3.61)
    assert abs(count_boundaries(random) / count_boundaries(even) - 1.0) < 0.01


def test_different_values_only():
    first = stressed_group(0)
    second = [
        m.create_fields({"stress": m.extract("stress") * 1.1})
        for m in stressed_group(1)
    ]
    result = compare_materials(first, second, values="stress", regions="grain")

    assert result.different
    assert result.aspects["values of stress"].p_value < 0.01
    assert result.aspects["pattern of grain"].p_value > 0.05


def test_fields_that_do_not_belong_together():
    first, second = stressed_group(0), stressed_group(1)
    grains_of_others = [m.extract("grain") for m in second[1:] + second[:1]]
    mixed = [m.create_fields({"grain": g}) for m, g in zip(second, grains_of_others)]
    result = compare_materials(first, mixed, values="stress", regions="grain")

    p_values = {name: aspect.p_value for name, aspect in result.aspects.items()}
    assert p_values.pop("link of grain and stress") < 0.01
    assert min(p_values.values()) > 0.05


def test_names_and_order_do_not_matter():
    first, second = group(0), group(1, diameter=5.0)
    renamed = [m.create_fields({"grain": 7 * m.extract("grain") + 3}) for m in first]
    result = compare_materials(first, second, regions="grain")

    assert compare_materials(renamed, second, regions="grain") == result
    swapped = compare_materials(second, first, regions="grain")
    np.testing.assert_allclose(swapped.p_value, result.p_value, atol=0.005)


def test_one_material_is_cut_into_blocks():
    rng = np.random.default_rng(0)
    first = grains(rng, size=[24, 24, 12])
    second = grains(rng, size=[36, 24, 12], diameter=6.0)
    result = compare_materials(first, second, regions="grain", block=[12, 8, 12])

    assert result.num_samples == [6, 9]
    assert result.different
    with pytest.raises(ValueError, match="or give a block size"):
        compare_materials(first, second, regions="grain")


def test_one_sample_against_many():
    many = group(0, 150, size=8)
    same = compare_materials(group(1, 1, size=8), many, regions="grain")
    larger = compare_materials(group(1, 1, size=8, diameter=7.0), many, regions="grain")

    assert not same.different
    assert np.isfinite(same.aspects["pattern of grain"].could_miss)
    assert larger.different


def test_two_dimensional_materials():
    first = group(0, size=[24, 24, 1])
    second = group(1, size=[24, 24, 1], stretch=(1.6, 0.625, 1.0))
    assert compare_materials(first, second, regions="grain").different
    assert not compare_materials(first, first, regions="grain").different


def test_identical_and_constant_fields():
    constant = [Material([4, 4, 4]).create_uniform_field("t", 1.0) for _ in range(6)]
    other = [m.create_fields({"t": 2.0 * m.extract("t")}) for m in constant]
    assert compare_materials(constant, constant, values="t").p_value == 1.0
    assert compare_materials(constant, other, values="t").different


def test_bad_input():
    samples = stressed_group(0, 6)
    with pytest.raises(ValueError, match="at least one field"):
        compare_materials(samples, samples)
    with pytest.raises(ValueError, match="no difference would ever be found"):
        compare_materials(samples[:3], samples[3:], values="stress")
    with pytest.raises(ValueError, match="same dimensions"):
        compare_materials(samples, group(0, 6, size=10), regions="grain")
    coarse = [Material(m.dimensions, spacing=[2, 2, 2]) for m in samples]
    coarse = [
        c.create_fields({"grain": m.extract("grain")}) for c, m in zip(coarse, samples)
    ]
    with pytest.raises(ValueError, match="same spacing"):
        compare_materials(samples, coarse, regions="grain")
    unknown = [m.create_uniform_field("stress", np.nan) for m in samples]
    with pytest.raises(ValueError, match="not finite"):
        compare_materials(samples, unknown, values="stress")
    oriented = [m.assign_random_orientations("grain") for m in samples]
    with pytest.raises(ValueError, match="orientation"):
        compare_materials(oriented, oriented, values="orientation")
