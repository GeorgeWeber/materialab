"""Coarsening of many points at a time, against the model that picks them one by one."""

import numpy as np
import pytest
from materialite.models import GrainCoarseningModel, grain_coarsening_model
from materialite.models.potts_groups import coarsen_in_groups
from numpy.testing import assert_allclose, assert_array_equal

from materialite import Material

try:
    import cupy

    has_gpu = cupy.is_available()
except Exception:
    has_gpu = False
needs_gpu = pytest.mark.skipif(not has_gpu, reason="needs CuPy and a GPU")


def one_grain_per_point(*shape):
    return np.arange(np.prod(shape)).reshape(shape)


def coarsen_one_by_one(grains, sweeps, seed, kbTs=0.0, **fields):
    fields = {name: np.ravel(values) for name, values in fields.items()}
    material = Material(grains.shape).create_fields({"grain": grains.ravel(), **fields})
    attempts = int(sweeps * grains.size)
    model = GrainCoarseningModel(
        num_flip_attempts=attempts, seed=seed, kbTs=kbTs, record_frequency=0
    )
    return model(material).extract("grain").reshape(grains.shape)


def count_grains(grains):
    return np.unique(grains).size


@pytest.mark.parametrize("shape", [(9, 10, 11), (12, 13, 1), (2, 3, 5), (1, 1, 1)])
def test_points_of_a_draw_do_not_touch_and_all_get_their_turn(shape):
    # With each point a grain of its own, every try changes the point
    start = one_grain_per_point(*shape)
    one_draw = 1 / np.prod(np.minimum(shape, 4))
    tries = np.zeros(shape)
    for seed in range(3000):
        changed = coarsen_in_groups(start, one_draw, seed=seed) != start
        tries += changed
        near = np.pad(changed.astype(int), 1)  # tries in cubes of 2 x 2 x 2 points
        for axis in range(3):
            near = near + np.roll(near, 1, axis)
        assert near.max() <= 1
    if start.size > 1:
        expected = 3000 * one_draw
        assert_allclose(tries, expected, atol=5 * np.sqrt(expected))


def test_grains_grow_as_fast_as_with_points_picked_one_by_one_in_2d():
    # The mean area of a grain grows by 0.58 points per sweep in long runs of the
    # model (see test_grain_growth_law.py). If each point had one try per sweep, as in
    # a plain loop over the groups, it would grow by 0.87
    times, mean_area = [40, 80, 160, 320], []
    grains, now = one_grain_per_point(600, 600, 1), 0
    for time in times:
        grains = coarsen_in_groups(grains, time - now, seed=time)
        now = time
        mean_area.append(grains.size / count_grains(grains))
    assert_allclose(np.polyfit(times, mean_area, 1)[0], 0.57, atol=0.05)


@pytest.mark.parametrize("kbTs", [0.0, 0.8])
def test_as_many_grains_are_left_as_with_points_picked_one_by_one_in_3d(kbTs):
    start = one_grain_per_point(36, 36, 36)
    ours, theirs = [
        np.mean([count_grains(coarsen(start, 40, seed=i, kbTs=kbTs)) for i in range(6)])
        for coarsen in (coarsen_in_groups, coarsen_one_by_one)
    ]
    # One try per point and sweep would leave 20 % fewer
    assert_allclose(ours, theirs, rtol=0.08)


@pytest.mark.parametrize("shape", [(48, 48, 48), (300, 300, 1)])
def test_grain_counts_differ_as_little_from_seed_to_seed_as_one_by_one(shape):
    # If all cubes picked the same point, the counts would differ by 7 % in 3D and 6 %
    # in 2D. One by one they differ by 1 %
    start = one_grain_per_point(*shape)
    counts = [count_grains(coarsen_in_groups(start, 10, seed=i)) for i in range(12)]
    assert np.std(counts, ddof=1) / np.mean(counts) < 0.025


def test_mobility_and_empty_points_act_as_in_the_model():
    start = one_grain_per_point(40, 40, 40)
    mobility = np.ones(start.shape) * np.linspace(1, 0, 40)[:, None, None]
    solid = np.random.default_rng(0).random(start.shape) > 0.15
    ours = coarsen_in_groups(start, 60, seed=1, mobility=mobility, solid=solid)
    theirs = coarsen_one_by_one(
        start, 60, seed=1, mobility=mobility, solid=solid.astype(float)
    )

    assert_array_equal(ours[~solid], start[~solid])
    assert_array_equal(ours[-1], start[-1])  # no mobility
    for part in (slice(0, 10), slice(10, 20), slice(20, 30), slice(30, 40)):
        counts = [count_grains(g[part][solid[part]]) for g in (ours, theirs)]
        assert_allclose(*counts, rtol=0.1)


def test_no_grain_crosses_a_wall_of_empty_points():
    grains = np.ones((20, 10, 10), dtype=int)
    grains[11:] = 2
    solid = np.ones(grains.shape, dtype=bool)
    solid[10] = False
    assert_array_equal(coarsen_in_groups(grains, 50, seed=0, solid=solid), grains)


def test_without_kbTs_no_group_adds_boundary():
    def count_unlike_pairs(grains):
        padded = np.pad(grains, 1, constant_values=-1)
        unlike = 0
        for step in np.ndindex(3, 3, 3):
            other = np.roll(padded, np.array(step) - 1, axis=(0, 1, 2))
            unlike += np.sum((padded != other) & (padded >= 0) & (other >= 0))
        return unlike

    grains = one_grain_per_point(12, 12, 12)
    before = count_unlike_pairs(grains)
    for seed in range(200):
        grains = coarsen_in_groups(grains, 1 / 64, seed=seed)  # one group
        after = count_unlike_pairs(grains)
        assert after <= before
        before = after


@pytest.mark.parametrize("sweeps", [0.004, 0.02])
def test_less_than_one_group_or_a_few_make_the_right_number_of_tries(sweeps):
    # Every try changes a point as long as each point is a grain of its own
    start = one_grain_per_point(60, 60, 60)
    changed = np.mean(
        [coarsen_in_groups(start, sweeps, seed=i) != start for i in range(5)]
    )
    assert_allclose(changed, sweeps, rtol=0.1)


def test_values_out_of_range_act_as_in_the_model():
    start = one_grain_per_point(14, 15, 16)
    plain = coarsen_in_groups(start, 6.3, seed=1)
    assert_array_equal(coarsen_in_groups(start, 6.3, seed=1, kbTs=-1), plain)
    assert_array_equal(coarsen_in_groups(start - 9, 6.3, seed=1), plain - 9)
    high = coarsen_in_groups(start, 6.3, seed=1, mobility=np.full(start.shape, 1.5))
    assert_array_equal(high, plain)
    low = coarsen_in_groups(start, 6.3, seed=1, mobility=np.full(start.shape, -0.5))
    assert_array_equal(low, start)

    # Boundary is added 1.5 times as often with a mobility of 1.5
    grains = np.zeros((40, 40, 40), dtype=int)
    grains[20:] = 1
    for coarsen in (coarsen_in_groups, coarsen_one_by_one):
        added = [
            np.mean(
                [
                    np.sum(coarsen(grains, 0.2, seed=i, kbTs=3.0, mobility=m) != grains)
                    for i in range(20)
                ]
            )
            for m in (np.ones(grains.shape), np.full(grains.shape, 1.5))
        ]
        assert_allclose(added[1] / added[0], 1.5, atol=0.15)


def test_seed_and_input():
    start = one_grain_per_point(10, 11, 12).astype(np.int16)
    copy = start.copy()
    first = coarsen_in_groups(start, 5.3, seed=7)
    assert first.dtype == np.int16
    assert_array_equal(start, copy)
    assert_array_equal(first, coarsen_in_groups(start, 5.3, seed=7))
    assert np.any(first != coarsen_in_groups(start, 5.3, seed=8))
    assert_array_equal(coarsen_in_groups(start, 0, seed=7), start)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"grains": np.ones((3, 3), dtype=int)}, "shape"),
        ({"grains": np.ones((3, 3, 3))}, "integers"),
        ({"grains": np.arange(27).reshape(3, 3, 3) * 2**28}, "numbers of the grains"),
        ({"sweeps": -1}, "sweeps"),
        ({"sweeps": np.inf}, "sweeps"),
        ({"kbTs": np.nan}, "kbTs"),
        ({"mobility": np.full((3, 3, 3), np.nan)}, "mobility must not be NaN"),
        ({"mobility": np.ones(27)}, "mobility has the shape"),
        ({"solid": np.ones((3, 3, 1))}, "solid has the shape"),
    ],
)
def test_wrong_input_is_refused(change, message):
    values = {"grains": np.ones((3, 3, 3), dtype=int), "sweeps": 1} | change
    with pytest.raises(ValueError, match=message):
        coarsen_in_groups(**values)


@needs_gpu
@pytest.mark.parametrize("shape", [(21, 22, 23), (40, 1, 31), (3, 2, 50)])
@pytest.mark.parametrize("all_fields", [False, True])
def test_gpu_gives_the_same_grains(shape, all_fields):
    rng = np.random.default_rng(5)
    fields = {}
    if all_fields:
        solid = rng.random(shape) > 0.2
        fields = {"mobility": rng.random(shape), "solid": solid, "kbTs": 1.5}
    start = one_grain_per_point(*shape)
    on_cpu = coarsen_in_groups(start, 30.7, seed=2, **fields)
    on_gpu = coarsen_in_groups(start, 30.7, seed=2, use_gpu=True, **fields)
    assert np.any(on_cpu != start)
    assert_array_equal(on_gpu, on_cpu)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=needs_gpu)])
def test_model_in_groups_hands_all_fields_on(device):
    shape = (12, 13, 14)
    rng = np.random.default_rng(0)
    start = one_grain_per_point(*shape)
    temperature, solid = rng.random(shape), rng.random(shape) > 0.2
    material = Material(shape).create_fields(
        {
            "spin": start.ravel(),
            "heat": temperature.ravel(),
            "solid": solid.ravel().astype(float),
        }
    )
    model = GrainCoarseningModel(
        num_flip_attempts=20000,
        seed=4,
        kbTs=0.7,
        temperature_mobility_relationship=lambda t: t**2,
        in_groups=True,
        device=device,
    )
    new = model(material, grain_label="spin", temperature_label="heat")

    mobility = temperature.astype(np.float32) ** 2
    expected = coarsen_in_groups(
        start, 20000 / start.size, seed=4, mobility=mobility, solid=solid, kbTs=0.7
    )
    assert np.any(expected != start)
    assert_array_equal(new.extract("spin"), expected.ravel())
    assert_array_equal(new.extract("mobility"), mobility.ravel())
    assert_array_equal(material.extract("spin"), start.ravel())
    # Runs before and after it keep their own count of attempts
    assert new.successful_flip_attempts is None
    again = GrainCoarseningModel(num_flip_attempts=10, seed=0)(new, grain_label="spin")
    assert again.successful_flip_attempts is not None
    last = model(again, grain_label="spin")
    assert last.state["successful_flip_attempts"] is None
    assert again.state["successful_flip_attempts"] == again.successful_flip_attempts


def test_both_names_of_the_device_mean_the_same():
    old = GrainCoarseningModel(in_groups=True, use_gpu=True)
    new = GrainCoarseningModel(in_groups=True, device="gpu")
    assert vars(old) == vars(new) and new.use_gpu is True
    both = GrainCoarseningModel(in_groups=True, use_gpu=True, device="cpu")
    assert both.device == "gpu"
    new.use_gpu = False
    assert new.device == "cpu"
    assert GrainCoarseningModel().device == "cpu"


@pytest.mark.parametrize("setting", [{"use_gpu": True}, {"device": "gpu"}])
def test_model_hands_the_device_on(monkeypatch, setting):
    asked = []

    def coarsen(grains, *arguments, use_gpu, **options):
        asked.append(use_gpu)
        return grains

    monkeypatch.setattr(grain_coarsening_model, "coarsen_in_groups", coarsen)
    material = Material([3, 3, 3])
    GrainCoarseningModel(in_groups=True, **setting)(material)
    GrainCoarseningModel(in_groups=True)(material)
    assert asked == [True, False]


def test_device_is_checked_again_at_the_run():
    material = Material([3, 3, 3])
    model = GrainCoarseningModel(in_groups=True)
    model.device = "cuda"
    with pytest.raises(ValueError, match="must be 'cpu' or 'gpu'"):
        model(material)
    model = GrainCoarseningModel()
    model.use_gpu = True
    with pytest.raises(ValueError, match="needs in_groups"):
        model(material)


def test_model_in_groups_takes_one_mobility_for_all_points():
    material = Material([10, 11, 12]).create_fields({"grain": np.arange(1320)})
    runs = [
        GrainCoarseningModel(
            num_flip_attempts=5000,
            seed=0,
            in_groups=True,
            temperature_mobility_relationship=relationship,
        )(material)
        for relationship in (lambda t: 0.5, lambda t: np.full(len(t), 0.5))
    ]
    assert_array_equal(*[run.extract("grain") for run in runs])
    assert_array_equal(runs[0].extract("mobility"), 0.5)


def test_model_in_groups_grows_grains_like_one_by_one():
    material = Material([36, 36, 36])
    material = material.create_fields({"grain": np.arange(material.num_points)})
    counts = []
    for in_groups in (True, False):
        settings = {"num_flip_attempts": 40 * 36**3, "in_groups": in_groups}
        runs = [GrainCoarseningModel(seed=i, **settings)(material) for i in range(6)]
        counts.append(np.mean([count_grains(run.extract("grain")) for run in runs]))
    assert_allclose(*counts, rtol=0.08)


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"use_gpu": True}, "needs in_groups"),
        ({"device": "gpu"}, "needs in_groups"),
        ({"in_groups": True, "device": "cuda"}, "must be 'cpu' or 'gpu'"),
        ({"device": "GPU"}, "must be 'cpu' or 'gpu'"),
        ({"in_groups": True, "only_neighbors": False}, "needs only_neighbors"),
        ({"in_groups": True, "neighborhood_distance": 1}, "neighborhood_distance"),
    ],
)
def test_model_refuses_settings_that_do_not_fit(settings, message):
    with pytest.raises(ValueError, match=message):
        GrainCoarseningModel(**settings)
