# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

import numpy as np
import pytest
from materialite.hot_swap import (
    HotSwap,
    KeyholePores,
    LaserPath,
    MaterialState,
    Metal,
    PottsCoarsening,
    RodgersSolidification,
    RosenthalTemperature,
)

from materialite import Material, Orientation

try:
    import cupy

    has_gpu = cupy.is_available()
except Exception:  # CuPy is not there, or finds no driver
    has_gpu = False

LAYER, UNMELTED, PORE, BASE, MELTED = MaterialState
LIQUIDUS = 1609.0
SPACING = 5e-6
METAL = Metal(25.0, 5.2e6, LIQUIDUS)


class Recorded:
    """A source that gives these temperatures, one number or array for each time."""

    def __init__(self, times, temperatures):
        self.times, self.temperatures = times, temperatures

    def get_temperatures(self, material):
        for time, temperature in zip(self.times, self.temperatures):
            yield time, np.broadcast_to(temperature, material.num_points)


def freeze_at_once():
    return RodgersSolidification(lambda undercooling: 0.0 * undercooling + 1.0)


def grains(dimensions, number=30, powder_from=None):
    material = Material(dimensions=dimensions, spacing=[SPACING] * 3)
    material = material.create_voronoi(
        num_regions=number, label="grain", rng=np.random.default_rng(1)
    )
    material = material.assign_random_orientations(
        region_label="grain", rng=np.random.default_rng(2)
    )
    if powder_from is None:
        return material
    is_metal = material.extract("z_id") < powder_from
    return material.create_fields({"solid": is_metal.astype(float)})


# What each point is made of


def melt_columns(material, *lowest, start=0.0, record=True):
    """Melt each column along x from this layer up (None for not at all), and freeze it."""
    x, z = material.extract("x_id"), material.extract("z_id")
    first = np.array([1000 if low is None else low for low in lowest])
    is_hot = z >= first[x]
    hot = np.where(is_hot, 1700.0, 1000.0)
    source = Recorded(start + 1e-3 * np.arange(4), [1000.0, hot, 1000.0, 1000.0])
    return HotSwap(
        source, LIQUIDUS, freeze_at_once(), melt_powder=True, record_material_state=record
    ).run(material)


def slice_of_powder():
    """Three columns of six points: two layers of metal below four of powder."""
    material = Material(dimensions=[3, 1, 6], spacing=[SPACING] * 3)
    solid = np.where(material.extract("z_id") < 2, 1.0, 0.0)
    material = material.create_fields({"grain": np.ones(18, dtype=int), "solid": solid})
    return material.create_uniform_field("orientation", Orientation.identity())


def test_each_point_says_what_it_is_made_of():
    new = melt_columns(slice_of_powder(), 1, 4, None)
    expected = [
        [BASE, MELTED, MELTED, MELTED, MELTED, MELTED],
        [BASE, BASE, UNMELTED, UNMELTED, MELTED, MELTED],
        [BASE, BASE, LAYER, LAYER, LAYER, LAYER],
    ]
    state = new.extract("material_state")
    np.testing.assert_array_equal(state.reshape(3, 6), expected)
    np.testing.assert_array_equal(new.extract("solid"), state >= BASE)


def test_a_later_run_goes_on_from_the_states_and_can_melt_what_was_missed():
    first = melt_columns(slice_of_powder(), 1, 4, None)
    # The left column does not melt again
    new = melt_columns(first, None, 3, None, start=1.0)
    state = new.extract("material_state").reshape(3, 6)
    np.testing.assert_array_equal(state[0], [BASE] + 5 * [MELTED])
    np.testing.assert_array_equal(state[1], [BASE, BASE, UNMELTED] + 3 * [MELTED])
    np.testing.assert_array_equal(state[2], [BASE, BASE] + 4 * [LAYER])


def test_metal_that_melted_in_a_run_that_did_not_record_it_has_melted():
    first = melt_columns(slice_of_powder(), 1, 4, None, record=False)
    assert "material_state" not in first.get_fields()
    new = melt_columns(first, None, None, None, start=1.0)
    recorded = melt_columns(slice_of_powder(), 1, 4, None)
    assert UNMELTED in recorded.extract("material_state")
    np.testing.assert_array_equal(
        new.extract("material_state"), recorded.extract("material_state")
    )


def test_a_run_that_does_not_ask_for_the_states_keeps_them_up_to_date():
    first = melt_columns(slice_of_powder(), 1, 4, None)
    new = melt_columns(first, None, 3, None, start=1.0, record=False)
    expected = melt_columns(first, None, 3, None, start=1.0)
    np.testing.assert_array_equal(
        new.extract("material_state"), expected.extract("material_state")
    )
    assert np.any(new.extract("material_state") != first.extract("material_state"))
    # But not a field of this name with values of its own
    other = slice_of_powder().create_uniform_field("material_state", 7)
    new = melt_columns(other, 1, 4, None, record=False)
    np.testing.assert_array_equal(new.extract("material_state"), 7)


def test_solid_counts_where_the_states_do_not_fit_it():
    first = melt_columns(slice_of_powder(), 1, 4, None)
    solid = first.extract("solid").reshape(3, 6).copy()
    # A new layer of powder in place of the melted one, and metal put in by hand
    solid[0, 5], solid[2, 2] = 0.0, 1.0
    new = melt_columns(first.create_fields({"solid": solid.ravel()}), None, None, None)
    state = new.extract("material_state").reshape(3, 6)
    assert state[0, 5] == LAYER and state[2, 2] == BASE


def test_powder_that_melts_but_never_freezes_is_powder():
    material = slice_of_powder()
    hot = np.where(material.extract("z_id") >= 3, 1700.0, 1000.0)
    with pytest.warns(UserWarning, match="still liquid"):
        new = HotSwap(
            Recorded([0, 1e-3], [1000.0, hot]),
            LIQUIDUS,
            freeze_at_once(),
            melt_powder=True,
            record_material_state=True,
        ).run(material)
    state = new.extract("material_state").reshape(3, 6)
    np.testing.assert_array_equal(state, 3 * [[BASE, BASE] + 4 * [LAYER]])


def test_states_without_powder_and_only_on_request():
    material = grains([10, 8, 8])
    hot = np.where(material.extract("z_id") >= 5, 1700.0, 1000.0)
    source = Recorded(1e-3 * np.arange(4), [1000.0, hot, 1000.0, 1000.0])
    plain = HotSwap(source, LIQUIDUS, freeze_at_once()).run(material)
    new = HotSwap(
        source, LIQUIDUS, freeze_at_once(), record_material_state=True
    ).run(material)
    assert set(new.get_fields()) - set(plain.get_fields()) == {"material_state"}
    np.testing.assert_array_equal(new.extract("grain"), plain.extract("grain"))
    expected = np.where(hot > LIQUIDUS, MELTED, BASE)
    np.testing.assert_array_equal(new.extract("material_state"), expected)


def test_states_that_cannot_be_used_stop_the_run_before_it_starts():
    def run(material):
        HotSwap(Recorded([], []), LIQUIDUS, record_material_state=True).run(material)

    material = grains([4, 4, 4], 3)
    with pytest.raises(ValueError, match="none of those of hot_swap.MaterialState"):
        run(material.create_uniform_field("material_state", 7))
    labels = np.unique(material.extract("grain"))
    by_region = {"grain": labels, "material_state": np.full(len(labels), 3)}
    with pytest.raises(ValueError, match="its own material_state"):
        run(material.create_regional_fields("grain", by_region))


def test_tracks_that_are_too_far_apart_leave_unmelted_powder_between_them():
    # Pools of 72 um by 36 um through 30 um of powder. By the rule of Tang et al. (2017)
    # tracks leave no powder if (distance / width)^2 + (thickness / depth)^2 is below 1
    material = grains([10, 40, 20], 100, powder_from=14)
    top = 19 * SPACING

    def get_shares(distance):
        middle = 19.5 * SPACING
        lines = [
            LaserPath.single_line_scan(
                [-2e-4, middle + side * distance / 2, top],
                [6e-4, middle + side * distance / 2, top],
                velocity=1.0,
                power=100,
                start_time=start,
            )
            for side, start in [(-1, 0.0), (1, 1e-3)]
        ]
        source = RosenthalTemperature(
            LaserPath.from_list(lines), 5e-6, metal=METAL, absorptivity=0.4
        )
        new = HotSwap(
            source, LIQUIDUS, freeze_at_once(), melt_powder=True, record_material_state=True
        ).run(material)
        state = new.extract("material_state").reshape(10, 40, 20)
        between = state[:, 17:23, 14:]
        return [np.mean(between == value) for value in (UNMELTED, LAYER, MELTED)]

    assert get_shares(20e-6) == [0, 0, 1]
    unmelted, layer, _ = get_shares(65e-6)
    assert unmelted > 0.1 and layer == 0
    # Open to the top when the tracks do not touch
    assert get_shares(90e-6)[1] > 0.3


# Keyhole pores


def make_pores(places=None, monkeypatch=None, **more):
    """Pores for a path along x, or at places given as time, x, y and diameter."""
    path = LaserPath.single_line_scan([0, 5e-5, 1e-4], [1e-2, 5e-5, 1e-4], 0.2, 300)
    pores = KeyholePores(path, METAL, beam_radius=50e-6, **more)
    if places is not None:
        columns = np.array(places, dtype=float).reshape(-1, 4).T
        monkeypatch.setattr(pores, "draw", lambda rng: tuple(columns))
    return pores


def test_the_number_of_pores_is_that_of_the_measured_tracks():
    # Forien et al. (2020): the normalized enthalpy of 375 W and 0.22 m/s is 12.4, with
    # about 10 pores per track of 5 mm for each 1 above 11
    steel = Metal(29.7, 7305.0 * 744.6, 1673.0)

    def count(power, speed):
        path = LaserPath.single_line_scan([0, 0, 0], [5e-3, 0, 0], speed, power)
        pores = KeyholePores(path, steel, beam_radius=47.5e-6)
        return pores.get_keyhole_numbers()[0], pores.get_expected_number()[0]

    number, expected = count(375, 0.22)
    assert number == pytest.approx(12.4 * 1673 / 1373, rel=0.01)
    assert expected == pytest.approx(10 * (12.4 - 11), abs=1.5)
    assert count(147.5, 0.22)[1] == 0


def test_pores_are_at_random_places_on_the_track_with_the_diameters_that_were_asked_for():
    pores = make_pores(onset=3.0, rate=2e5)
    expected = pores.get_expected_number()[0]
    times, x, y, diameters = pores.draw(np.random.default_rng(0))
    assert len(times) == pytest.approx(expected, abs=4 * np.sqrt(expected))
    assert np.all(np.diff(times) >= 0)
    np.testing.assert_allclose(x, 0.2 * times)
    np.testing.assert_allclose(y, 5e-5)
    assert np.mean(x) == pytest.approx(5e-3, rel=0.05)
    assert np.mean(diameters) == pytest.approx(53e-6, rel=0.03)
    assert np.std(diameters) == pytest.approx(17e-6, rel=0.05)
    assert diameters.min() >= 53e-6 / 5


def test_no_pores_where_the_laser_is_off_or_stands_still():
    path = LaserPath(
        [[0, 0, 0], [1e-3, 0, 0], [2e-3, 0, 0]],
        [[1e-3, 0, 0], [2e-3, 0, 0], [2e-3, 0, 0]],
        [0, 1e-2, 2e-2],
        [1e-2, 2e-2, 3e-2],
        [300, 0, 300],
    )
    expected = KeyholePores(path, METAL, 50e-6, onset=1.0).get_expected_number()
    assert expected[0] > 0 and expected[1] == expected[2] == 0


def test_a_keyhole_deeper_than_any_with_counted_pores_gives_a_warning():
    path = LaserPath.single_line_scan([0, 0, 0], [1e-3, 0, 0], 0.05, 400)
    with pytest.warns(UserWarning, match="only up to 23"):
        KeyholePores(path, METAL, 50e-6).draw(np.random.default_rng(0))


SIDE = 21
MIDDLE = 10 * SPACING


def pool(material, depth):
    """Temperature of a melt pool: half a ball below the middle of the top."""
    x, y, z = (material.extract(name) for name in ("x", "y", "z"))
    distance = np.sqrt((x - MIDDLE) ** 2 + (y - MIDDLE) ** 2 + (z - 2 * MIDDLE) ** 2)
    return np.maximum(LIQUIDUS + 1e7 * (depth - distance), 300.0)


def melt_pools(pores, depths, device="cpu", material=None, **more):
    """One pool that has these depths, one after the other, in points."""
    material = grains([SIDE] * 3, 200) if material is None else material
    fields = [pool(material, depth * SPACING) for depth in depths]
    simulate = HotSwap(
        Recorded(1e-5 * np.arange(len(depths)), fields),
        LIQUIDUS,
        freeze_at_once(),
        melt_powder=True,
        keyhole_pores=pores,
        device=device,
        **more,
    )
    return simulate.run(material)


SECOND = [9.2, 6.2, 3.2] + 4 * [-9]
POOL = [-9, 8.2, 12.2] + SECOND
BALL = [0.5e-5, MIDDLE, MIDDLE, 6 * SPACING]


def test_a_pore_stays_at_the_bottom_of_the_pool_and_has_its_volume(monkeypatch):
    new = melt_pools(make_pores([BALL], monkeypatch), POOL, record_conditions=True)
    is_pore = new.extract("material_state") == PORE
    assert is_pore.sum() == round(np.pi / 6 * 6**3)
    x, y, z = np.array(new.extract(["x_id", "y_id", "z_id"]))[is_pore].T
    # The pool went down to layer 20 - 12 = 8
    assert z.min() == 8 and z.max() == 13
    assert np.mean(x) == pytest.approx(10, abs=0.1)
    assert np.mean(y) == pytest.approx(10, abs=0.1)
    np.testing.assert_array_equal(new.extract("solid"), ~is_pore)
    melted = new.extract("melt_count") > 0
    assert np.all(melted[is_pore])
    np.testing.assert_array_equal(
        new.extract("material_state") == MELTED, melted & ~is_pore
    )
    np.testing.assert_array_equal(
        np.isfinite(new.extract("capture_time")), melted & ~is_pore
    )
    speed = new.extract("front_speed")
    assert np.all(np.isnan(speed[is_pore])) and np.any(np.isfinite(speed[~is_pore]))


def test_a_pore_that_does_not_fit_at_the_bottom_is_higher_and_else_left_out(monkeypatch):
    # The pool is narrow at its bottom, so the ball does not reach it
    wide = [*BALL[:3], 10 * SPACING]
    new = melt_pools(make_pores([wide], monkeypatch), POOL)
    is_pore = new.extract("material_state") == PORE
    assert is_pore.sum() == round(np.pi / 6 * 10**3)
    assert 8 <= new.extract("z_id")[is_pore].min() and new.extract("z_id")[is_pore].max() < 20
    too_wide = [*BALL[:3], 14 * SPACING]
    too_small = [*BALL[:3], 0.5 * SPACING]
    far_from_the_pool = [BALL[0], 0.0, 0.0, 3 * SPACING]
    outside = [BALL[0], -1.0, 0.0, 3 * SPACING]
    places = [too_wide, too_small, far_from_the_pool, outside]
    with pytest.warns(UserWarning, match="3 of 3 keyhole pores were left out"):
        new = melt_pools(make_pores(places, monkeypatch), POOL)
    assert np.all(new.extract("solid") == 1)
    assert PORE not in new.extract("material_state")


def test_two_pores_in_one_place_are_one_hole(monkeypatch):
    beside = [BALL[0], MIDDLE + 2 * SPACING, MIDDLE, 6 * SPACING]
    one = melt_pools(make_pores([BALL], monkeypatch), POOL).extract("solid") == 0
    two = melt_pools(make_pores([BALL, beside], monkeypatch), POOL).extract("solid") == 0
    assert np.all(two[one]) and one.sum() < two.sum() < 2 * one.sum()


def test_a_pore_waits_until_the_pool_is_at_its_deepest(monkeypatch):
    depths = [-9, 8.2, 12.2, 12.2, 14.2] + SECOND
    new = melt_pools(make_pores([BALL], monkeypatch), depths)
    assert new.extract("z_id")[new.extract("material_state") == PORE].min() == 6


def test_a_pore_does_not_go_into_metal_that_an_earlier_pool_left(monkeypatch):
    # Beside the middle of the second pool, which is too shallow there. All around it is
    # metal of the first pool
    birth = (len(POOL) - 0.5) * 1e-5
    ball = [birth, MIDDLE + 3 * SPACING, MIDDLE, 4 * SPACING]
    depths = POOL + [5.2, 4.2, 3.2] + 4 * [-9]
    with pytest.warns(UserWarning, match="1 of 1 keyhole pores were left out"):
        new = melt_pools(make_pores([ball], monkeypatch), depths)
    assert np.all(new.extract("solid") == 1)


def test_pores_whose_pool_is_still_liquid_at_the_end_are_counted(monkeypatch):
    with pytest.warns(UserWarning) as told:
        melt_pools(make_pores([BALL], monkeypatch), [-9, 8.2, 12.2])
    assert any("1 of 1 keyhole pores were left out" in str(w.message) for w in told)


def test_a_pore_in_metal_from_powder_is_as_empty_as_any(monkeypatch):
    # The lowest layer of the pool is of metal, from which all of it freezes
    material = grains([SIDE] * 3, 200, powder_from=9)
    pores = make_pores([BALL], monkeypatch)
    depths = POOL + 12 * [-9]
    new = melt_pools(pores, depths, material=material)
    expected = melt_pools(pores, depths).extract("material_state") == PORE
    is_pore = new.extract("material_state") == PORE
    np.testing.assert_array_equal(is_pore, expected)
    assert np.all(new.extract("solid")[is_pore] == 0)
    assert np.all(new.extract("solid")[new.extract("material_state") == MELTED] == 1)


def test_a_later_pool_fills_the_part_of_a_pore_that_it_melts(monkeypatch):
    # The second pool reaches down to layer 20 - 9 = 11, the third one again to 8
    pores = make_pores([BALL], monkeypatch)
    once = melt_pools(pores, POOL).extract("material_state")
    twice = melt_pools(pores, POOL + SECOND)
    x, y, z = (twice.extract(name) for name in ("x", "y", "z"))
    distance = np.sqrt((x - MIDDLE) ** 2 + (y - MIDDLE) ** 2 + (z - 2 * MIDDLE) ** 2)
    is_filled = distance <= 9.2 * SPACING
    state = twice.extract("material_state")
    assert np.any(is_filled & (once == PORE)) and np.any(~is_filled & (once == PORE))
    np.testing.assert_array_equal(state == PORE, (once == PORE) & ~is_filled)
    np.testing.assert_array_equal(twice.extract("solid"), state != PORE)
    # In a run of its own too, which knows the pore only from the fields
    material = melt_pools(pores, POOL)
    none = make_pores(np.zeros((0, 4)), monkeypatch)
    again = melt_pools(none, [-9] + SECOND, material=material)
    np.testing.assert_array_equal(again.extract("material_state"), state)


def test_without_any_pores_the_grains_are_those_without_the_option():
    material = grains([24, 20, 12], powder_from=10)
    path = LaserPath.single_line_scan([0, 5e-5, 5.5e-5], [9e-4, 5e-5, 5.5e-5], 0.5, 40)
    simulate = {
        "temperature": RosenthalTemperature(path, time_step=4e-6),
        "liquidus_temperature": LIQUIDUS,
        "coarsening": PottsCoarsening(Q=285e3, K_0=900.0, K_MC=0.27695),
        "melt_powder": True,
    }

    def run(**more):
        rule = RodgersSolidification(lambda dT: 1.09e-10 * dT**5.23)
        return HotSwap(solidification=rule, **simulate, **more).run(material)

    # All of the second ones are beside the Material, but they take random numbers too
    beside = LaserPath.single_line_scan([0, 1.0, 1e-4], [1e-2, 1.0, 1e-4], 0.2, 300)
    beside = KeyholePores(beside, METAL, beam_radius=50e-6, onset=3.0)
    assert beside.get_expected_number()[0] > 20
    plain = run()
    for pores in (make_pores(rate=0.0), beside):
        new = run(keyhole_pores=pores)
        for field in ("grain", "solid", "capture_time"):
            np.testing.assert_array_equal(new.extract(field), plain.extract(field))


@pytest.mark.parametrize("kind", ["PCG64", "MT19937", "Philox", "SFC64"])
def test_pores_leave_any_generator_as_it_is_and_follow_its_seed(kind, monkeypatch):
    def draw(self, rng):
        drawn.append(rng.random())
        return (np.zeros(0),) * 4

    monkeypatch.setattr(KeyholePores, "draw", draw)

    def run(seed, pores):
        rng = np.random.Generator(getattr(np.random, kind)(seed))
        melt_pools(pores, POOL, seed=rng)
        return rng.random()

    drawn = []
    after = [run(seed, make_pores()) for seed in (1, 1, 2)]
    assert drawn[0] == drawn[1] != drawn[2]
    assert after[0] == run(1, None)


def test_keyhole_pores_need_powder_that_melts_and_the_same_liquidus():
    source = Recorded([], [])
    with pytest.raises(ValueError, match="melt_powder=True"):
        HotSwap(source, LIQUIDUS, keyhole_pores=make_pores())
    with pytest.raises(TypeError, match="hot_swap.KeyholePores"):
        HotSwap(source, LIQUIDUS, melt_powder=True, keyhole_pores=True)
    with pytest.raises(ValueError, match="liquidus"):
        HotSwap(source, 1700.0, melt_powder=True, keyhole_pores=make_pores())
    for name in ("absorptivity", "mean_diameter"):
        with pytest.raises(ValueError, match=name):
            make_pores(**{name: 0.0})
    for name in ("onset", "rate", "diameter_spread"):
        with pytest.raises(ValueError, match=name):
            make_pores(**{name: -1.0})
    with pytest.raises(ValueError, match="initial_temperature"):
        make_pores(initial_temperature=2000.0)


@pytest.mark.skipif(not has_gpu, reason="needs CuPy and a GPU")
def test_the_gpu_leaves_the_pores_of_the_cpu(monkeypatch):
    pores = make_pores([BALL], monkeypatch)
    on_cpu, on_gpu = (melt_pools(pores, POOL + SECOND, name) for name in ("cpu", "gpu"))
    assert PORE in on_cpu.extract("material_state")
    for field in ("material_state", "solid", "grain", "capture_time"):
        np.testing.assert_array_equal(on_gpu.extract(field), on_cpu.extract(field))
