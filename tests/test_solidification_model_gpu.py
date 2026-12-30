"""SolidificationModel on the GPU against the same model on the CPU."""

import warnings

import numpy as np
import pytest
from materialite.models.solidification_model import (
    SolidificationModel,
    _get_axis_of_rank,
    _sort_by,
    grow_grains,
)
from numpy.testing import assert_array_equal

from test_solidification_model import (
    GRADIENT,
    PULL_SPEED,
    SPACING,
    get_positions,
    melted_bar,
    nucleating_model,
    rotation,
    tip_speed,
)


def has_gpu():
    try:
        import cupy

        cupy.zeros(1)
    except Exception:
        return False
    return True


needs_gpu = pytest.mark.skipif(not has_gpu(), reason="needs CuPy and a GPU")


def run_quietly(model, material):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model(material)


def assert_same_fields(result, expected):
    for label in ("grain", "capture_time", "capture_undercooling"):
        assert_array_equal(
            np.asarray(result.extract(label)), np.asarray(expected.extract(label))
        )
    assert_array_equal(
        result.extract("orientation").rotation_matrix,
        expected.extract("orientation").rotation_matrix,
    )


@needs_gpu
@pytest.mark.parametrize("tilts", [(0, 30), (-20, 20), (45, 10)])
def test_gpu_gives_the_grains_of_the_cpu(tilts):
    material, melted = melted_bar(tilts=tilts)
    on_cpu = run_quietly(SolidificationModel(tip_speed), material)
    on_gpu = run_quietly(SolidificationModel(tip_speed, use_gpu=True), material)
    assert_same_fields(on_gpu, on_cpu)


@needs_gpu
def test_gpu_gives_the_nucleated_grains_of_the_cpu():
    material, melted = melted_bar(num_z=60, num_melted=50)
    model = nucleating_model()
    on_cpu = run_quietly(model, material)
    model.use_gpu = True
    on_gpu = run_quietly(model, material)
    assert np.asarray(on_cpu.extract("grain")).max() > 2
    assert_same_fields(on_gpu, on_cpu)


@needs_gpu
def test_gpu_gives_the_grains_of_the_cpu_in_a_pool_with_many_grains_and_powder():
    # A pool that moves along x under a layer of powder, in a substrate of columns
    # of grains with random orientations
    rng = np.random.default_rng(0)
    dimensions = np.array([24, 16, 12])
    num_points = int(np.prod(dimensions))
    positions = get_positions(dimensions, SPACING)
    ids = np.rint(positions / SPACING).astype(int)
    centre = (dimensions[1] - 1) * SPACING / 2
    top = (dimensions[2] - 1) * SPACING
    radius = np.hypot(positions[:, 1] - centre, top - positions[:, 2])
    powder = (ids[:, 2] == dimensions[2] - 1) & (radius >= 0.8 * centre)
    melted = radius < 0.8 * centre
    speed = 0.2
    liquidus_time = positions[:, 0] / speed + (0.8 * centre - radius) / (0.3 * speed)
    grain = (ids[:, 0] // 4) * 10 + ids[:, 1] // 4
    numbers, inverse = np.unique(grain, return_inverse=True)
    angles = rng.uniform(-45, 45, len(numbers))
    rotations = np.array([rotation("y", angle) for angle in angles])[inverse]
    results = [
        grow_grains(
            dimensions,
            [SPACING] * 3,
            melted,
            liquidus_time,
            np.full(num_points, GRADIENT * speed),
            rotations,
            tip_speed,
            seeds=np.nonzero(melted)[0][::97],
            seed_undercoolings=np.full(len(np.nonzero(melted)[0][::97]), 8.0),
            absent=powder,
            use_gpu=use_gpu,
        )
        for use_gpu in (False, True)
    ]
    for on_cpu, on_gpu in zip(*results):
        assert_array_equal(on_gpu, on_cpu)
    assert np.all(np.isfinite(results[0][1][melted]))


@needs_gpu
def test_growth_law_that_only_takes_numpy_arrays_works_on_the_gpu():
    def numpy_only(undercooling):
        return 1.09e-10 * np.asarray(undercooling) ** 5.23

    material, melted = melted_bar()
    on_cpu = run_quietly(SolidificationModel(tip_speed), material)
    on_gpu = run_quietly(SolidificationModel(numpy_only, use_gpu=True), material)
    assert_same_fields(on_gpu, on_cpu)


@needs_gpu
def test_helpers_give_the_same_on_the_gpu():
    import cupy

    rng = np.random.default_rng(1)
    sizes = np.round(rng.random((500, 3)), 1)
    for rank in range(3):
        expected = np.argsort(-sizes, axis=1, kind="stable")[:, rank]
        assert_array_equal(_get_axis_of_rank(sizes, rank, np), expected)
        on_gpu = _get_axis_of_rank(cupy.asarray(sizes), rank, cupy)
        assert_array_equal(on_gpu.get(), expected)
    # Keys that differ in the sixteenth digit only: not sorted in single precision
    keys = [rng.random(2000), 1.0 + rng.integers(0, 50, 2000) * 1.0e-13]
    expected = np.lexsort(keys)
    assert_array_equal(_sort_by(np, *keys), expected)
    assert_array_equal(_sort_by(cupy, *map(cupy.asarray, keys)).get(), expected)


def test_without_cupy_the_gpu_is_refused(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_cupy(name, *args, **kwargs):
        if name == "cupy":
            raise ImportError("no cupy here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_cupy)
    material, melted = melted_bar()
    with pytest.raises(ImportError, match="use_gpu=True needs CuPy"):
        run_quietly(SolidificationModel(tip_speed, use_gpu=True), material)


def test_axis_of_rank_orders_equal_sizes_by_column():
    sizes = np.array([[2.0, 2.0, 1.0], [1.0, 3.0, 3.0], [5.0, 5.0, 5.0]])
    assert_array_equal(_get_axis_of_rank(sizes, 0, np), [0, 1, 0])
    assert_array_equal(_get_axis_of_rank(sizes, 1, np), [1, 2, 1])
    assert_array_equal(_get_axis_of_rank(sizes, 2, np), [2, 0, 2])
