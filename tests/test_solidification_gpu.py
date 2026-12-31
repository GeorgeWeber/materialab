# Copyright 2026 Brodan Richter
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

import builtins
import warnings
from pathlib import Path
from time import monotonic

import numpy as np
import pytest
from materialite.hot_swap import AutomatonSolidification, HotSwap
from materialite.models import solidification_gpu
from materialite.models.solidification_model import (
    SolidificationModel,
    _LawSoFar,
    grow_grains,
)
from numpy.testing import assert_array_equal
from scipy.spatial.transform import Rotation
import test_solidification_model
from test_hot_swap import LIQUIDUS, SOURCES, grains, needs_gpu
from test_solidification_model import (
    grow_tracks,
    melted_bar,
    rotation,
    tip_speed,
    with_luck,
)

SPACING = 5e-6


def get_ids(dimensions):
    num_points = int(np.prod(dimensions))
    return np.column_stack(np.unravel_index(np.arange(num_points), dimensions))


def in_cells(ids, rotations, size=4):
    """A rotation for each point, the same within each cell of ``size`` points."""
    cell = ids // size
    number = (cell[:, 0] * 1000 + cell[:, 1]) * 1000 + cell[:, 2]
    return rotations[np.unique(number, return_inverse=True)[1].ravel() % len(rotations)]


def any_rotations(num, seed):
    return Rotation.random(num, random_state=seed).as_matrix()


def pool(seed=0, dimensions=(24, 21, 12)):
    """A melt pool that freezes along x, under random grains."""
    ids = get_ids(dimensions)
    x, y, z = (ids * SPACING).T
    top, middle = (dimensions[2] - 1) * SPACING, (dimensions[1] // 2) * SPACING
    radius = np.hypot(y - middle, top - z)
    melted = radius < 8 * SPACING
    speed = 0.2
    liquidus_time = x / speed + (8 * SPACING - radius) / (0.3 * speed)
    return dict(
        dimensions=dimensions,
        spacing=[SPACING] * 3,
        melted=melted,
        liquidus_time=np.where(melted, liquidus_time, np.nan),
        cooling_rate=np.where(melted, 1e7 * speed, np.nan),
        rotations=in_cells(ids, any_rotations(500, seed)),
        tip_speed=tip_speed,
    )


def diagonal(dimensions=(28, 8, 28)):
    """A front at 45 degrees to the grid, with crystals that lead with two corners."""
    ids = get_ids(dimensions)
    along = (ids[:, 0] + ids[:, 2]) * SPACING / np.sqrt(2)
    melted = ids[:, 0] + ids[:, 2] >= 8
    turns = [np.eye(3), rotation("y", 90), rotation("x", 90), rotation("y", 20)]
    turns += [rotation("y", -25), rotation("z", 90)]
    return dict(
        dimensions=dimensions,
        spacing=[SPACING] * 3,
        melted=melted,
        liquidus_time=np.where(melted, along / 0.05, np.nan),
        cooling_rate=np.where(melted, 1e7 * 0.05, np.nan),
        rotations=in_cells(ids, np.array(turns)[[0, 4, 1, 3, 5, 2, 0, 3, 1, 4, 2]]),
        tip_speed=tip_speed,
    )


def with_seeds(case, num=60, seed=3):
    """The case with crystals that start in the melt, some of them at its edge."""
    rng = np.random.default_rng(seed)
    melted = np.nonzero(case["melted"])[0]
    seeds = rng.choice(melted, num, replace=False)
    undercoolings = rng.uniform(0.0, 12.0, num)
    undercoolings[::5] = 0.0
    rotations = case["rotations"].copy()
    rotations[seeds] = any_rotations(num, seed + 1)
    return {
        **case,
        "rotations": rotations,
        "seeds": seeds,
        "seed_undercoolings": undercoolings,
    }


def all_at_once():
    """A melt with no thermal gradient, in which only seeds can tell points apart."""
    case = pool()
    case["liquidus_time"] = np.where(case["melted"], 1.0e-3, np.nan)
    return with_seeds(case)


def with_powder():
    """The pool under two layers of points with no metal."""
    case = pool()
    ids = get_ids(case["dimensions"])
    absent = ids[:, 2] >= case["dimensions"][2] - 2
    case["melted"] = case["melted"] & ~absent
    for name in ("liquidus_time", "cooling_rate"):
        case[name] = np.where(case["melted"], case[name], np.nan)
    return {**case, "absent": absent}


def two_tracks():
    """The pool, of which one half freezes again much later."""
    case = pool()
    ids = get_ids(case["dimensions"])
    later = case["melted"] & (ids[:, 1] > 12)
    case["liquidus_time"] = case["liquidus_time"] + np.where(later, 0.5, 0.0)
    return case


def nearly_level(size=3e-7, seed=0):
    """The pool with crystals a hair away from having two or three corners level."""
    case = pool()
    level = [rotation("y", 45), rotation("x", 45), rotation("z", 45), np.eye(3)]
    turns = np.random.default_rng(seed).normal(size=(200, 3))
    hair = Rotation.from_rotvec(size * turns).as_matrix()
    rotations = hair @ np.array(level)[np.arange(200) % 4]
    return {**case, "rotations": in_cells(get_ids(case["dimensions"]), rotations)}


def stored(name):
    """A case that was found by trying many, with its numbers as they were."""
    with np.load(Path(__file__).parent / "solidification_gpu_cases.npz") as file:
        fields = {
            key[len(name) + 1 :]: file[key] for key in file if key.startswith(name)
        }
    rotations = fields.pop("rotations")[fields.pop("grain")]
    fields["step_fraction"] = float(fields["step_fraction"])
    return {**fields, "rotations": rotations, "tip_speed": tip_speed}


CASES = {
    "pool": pool,
    "pool of other grains": lambda: pool(seed=1),
    "front at 45 degrees": diagonal,
    "in a plane": lambda: diagonal(dimensions=(28, 1, 28)),
    "seeds": lambda: with_seeds(pool()),
    "no gradient": all_at_once,
    "powder": with_powder,
    "two tracks": two_tracks,
    "block of a larger grid": lambda: {**pool(), "origin": (5, -3, 70000)},
    "long steps": lambda: {**pool(), "step_fraction": 0.5},
    "nearly level corners": nearly_level,
    "sharing": lambda: {**pool(), "sharing_distance": 2e-6},
    "sharing at 45 degrees": lambda: {**diagonal(), "sharing_distance": 1e-6},
    "sharing with seeds": lambda: {**with_seeds(pool()), "sharing_distance": 4e-6},
    "sharing over all": lambda: {**pool(seed=1), "sharing_distance": 1.0},
}


def on_gpu(run):
    """What ``run`` returns, without the hint that the CPU would be faster."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The front had")
        return run()


@needs_gpu
@pytest.mark.parametrize("case", CASES)
def test_gpu_gives_every_number_of_the_cpu(case):
    case = CASES[case]()

    on_cpu = grow_grains(**case)
    on_device = on_gpu(lambda: grow_grains(**case, use_gpu=True))

    melted = case["melted"]
    # Enough happens for the comparison to mean something
    assert len(np.unique(on_cpu[0][melted])) > 3
    assert np.mean(on_cpu[0][melted] >= 0) > 0.9
    for cpu, device in zip(on_cpu, on_device):
        assert_array_equal(device, cpu)


@needs_gpu
def test_corner_without_a_sign_is_held_back_as_on_the_cpu():
    # A corner on a crystal axis that is perpendicular to the liquidus slope has
    # no sign, and counts as the side of its envelope, which can be held back
    case = stored("zero_corner")

    on_cpu = grow_grains(**case)
    on_device = on_gpu(lambda: grow_grains(**case, use_gpu=True))

    for cpu, device in zip(on_cpu, on_device):
        assert_array_equal(device, cpu)


@needs_gpu
def test_sums_of_products_are_rounded_as_on_the_cpu():
    # Of 400 cases with crystals near a symmetric orientation, the one whose grains
    # change if the device fuses a product with a sum
    case = stored("rounding")

    on_cpu = grow_grains(**case)
    on_device = on_gpu(lambda: grow_grains(**case, use_gpu=True))

    assert len(np.unique(on_cpu[0][case["melted"]])) > 3
    for cpu, device in zip(on_cpu, on_device):
        assert_array_equal(device, cpu)


@needs_gpu
def test_model_on_the_gpu_gives_the_material_of_the_cpu():
    material, _ = melted_bar(tilts=(10, 35))
    material = with_luck(material)
    options = dict(site_density=3e14, nucleation_undercooling=4.0, nucleation_spread=1)

    on_cpu = SolidificationModel(tip_speed, **options)(material)
    model = SolidificationModel(tip_speed, **options, use_gpu=True)
    on_device = on_gpu(lambda: model(material))

    assert len(np.unique(on_cpu.extract("grain"))) > 4
    for field in ("grain", "capture_time", "capture_undercooling"):
        assert_array_equal(on_device.extract(field), on_cpu.extract(field))
    assert_array_equal(
        on_device.extract("orientation").rotation_matrix,
        on_cpu.extract("orientation").rotation_matrix,
    )


@needs_gpu
def test_hot_swap_takes_a_model_on_the_gpu():
    material = grains([24, 20, 12], 30)

    def run(use_gpu):
        model = SolidificationModel(tip_speed, use_gpu=use_gpu)
        rule = AutomatonSolidification(model)
        simulate = HotSwap(SOURCES["rosenthal"](), LIQUIDUS, rule)
        return on_gpu(lambda: simulate(material))

    on_cpu, on_device = run(False), run(True)
    assert np.any(on_cpu.extract("grain") != material.extract("grain"))
    for field in ("grain", "capture_time"):
        assert_array_equal(on_device.extract(field), on_cpu.extract(field))


@needs_gpu
def test_sharing_distance_is_not_left_out_on_the_gpu():
    case = pool()
    plain = on_gpu(lambda: grow_grains(**case, use_gpu=True))
    shared = on_gpu(lambda: grow_grains(**case, use_gpu=True, sharing_distance=2e-6))
    assert np.mean(shared[0] != plain[0]) > 0.01


def refusal(case, use_gpu):
    with pytest.raises(ValueError) as refused:
        grow_grains(**case, use_gpu=use_gpu)
    return str(refused.value)


def decreasing(undercooling):
    undercooling = np.asarray(undercooling)
    return np.where(undercooling > 3.0, 0.0, tip_speed(undercooling))


def not_a_number(undercooling):
    undercooling = np.asarray(undercooling)
    return np.where(undercooling > 3.0, np.nan, tip_speed(undercooling))


@needs_gpu
@pytest.mark.parametrize(
    "law, words",
    [(decreasing, "must not decrease"), (not_a_number, "not a number")],
)
def test_law_that_the_cpu_refuses_is_refused_with_the_same_words(law, words):
    case = {**pool(), "tip_speed": law}
    on_cpu = refusal(case, use_gpu=False)
    assert words in on_cpu
    assert refusal(case, use_gpu=True) == on_cpu


@needs_gpu
@pytest.mark.parametrize(
    "value, words", [(np.inf, "is infinite at"), (1e300, "1e+300")]
)
def test_law_that_is_too_fast_for_any_time_step_ends_with_the_words_of_the_cpu(
    value, words
):
    # The time once stood still here, so the law stops a run that does not end
    end = monotonic() + 60

    def law(undercooling):
        if monotonic() > end:
            pytest.fail("the model did not stop within 60 s")
        return np.where(np.asarray(undercooling) > 3.0, value, tip_speed(undercooling))

    case = {**pool(), "tip_speed": law}
    on_cpu = refusal(case, use_gpu=False)
    assert words in on_cpu
    assert refusal(case, use_gpu=True) == on_cpu


def with_dip(undercooling):
    # It rises again above the dip, so a run goes through if nothing refuses it
    undercooling = np.asarray(undercooling)
    is_dip = (undercooling > 20.0) & (undercooling < 25.0)
    return tip_speed(undercooling) * np.where(is_dip, 0.5, 1.0)


@pytest.mark.parametrize("use_gpu", [False, pytest.param(True, marks=needs_gpu)])
def test_dip_that_only_the_envelopes_of_the_front_meet_is_refused(
    monkeypatch, use_gpu
):
    # Seeds that wait are colder than any envelope here, so the search for the time
    # step asks the law above the dip only. The envelopes of the front are in it
    grow = test_solidification_model.grow_grains
    monkeypatch.setattr(
        test_solidification_model,
        "grow_grains",
        lambda *arguments, **options: grow(*arguments, **options, use_gpu=use_gpu),
    )
    with pytest.raises(ValueError, match="must not decrease with undercooling"):
        grow_tracks("cold seeds", with_dip)

    # Without the look at the front, the law would pass
    monkeypatch.setattr(_LawSoFar, "add_front", lambda *arguments: None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grow_tracks("cold seeds", with_dip)


@needs_gpu
def test_small_front_gets_the_hint_that_the_cpu_is_faster():
    with pytest.warns(UserWarning, match="the CPU is likely faster"):
        grow_grains(**pool(), use_gpu=True)


@needs_gpu
def test_full_gpu_says_how_much_memory_the_growth_needs(monkeypatch):
    import cupy

    def fill(*arguments):
        raise cupy.cuda.memory.OutOfMemoryError(2**30, 2**30)

    monkeypatch.setattr(solidification_gpu, "_grow_front", fill)
    with pytest.raises(MemoryError, match="GiB on the device for 6048 points"):
        grow_grains(**pool(), use_gpu=True)


def test_gpu_without_cupy_says_what_to_install(monkeypatch):
    load = builtins.__import__

    def without_cupy(name, *arguments, **options):
        if name == "cupy":
            raise ImportError("No module named 'cupy'")
        return load(name, *arguments, **options)

    monkeypatch.setattr(builtins, "__import__", without_cupy)
    with pytest.raises(ImportError, match="needs CuPy, which is not installed"):
        SolidificationModel(tip_speed, use_gpu=True)


def test_gpu_without_a_device_says_so(monkeypatch):
    class Device:
        def use(self):
            raise RuntimeError("no CUDA-capable device is detected")

    class Stand_in:
        class cuda:
            pass

    Stand_in.cuda.Device = Device
    load = builtins.__import__

    def with_stand_in(name, *arguments, **options):
        return Stand_in if name == "cupy" else load(name, *arguments, **options)

    monkeypatch.setattr(builtins, "__import__", with_stand_in)
    with pytest.raises(RuntimeError, match="needs a CUDA GPU.*no CUDA-capable"):
        SolidificationModel(tip_speed, use_gpu=True)


def test_model_runs_on_the_cpu_unless_asked():
    assert SolidificationModel(tip_speed).use_gpu is False
