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


"""The temperatures of a Hot Swap run as a stress simulation takes them."""

import numpy as np
import pytest
from gpu_check import needs_gpu
from materialite.hot_swap import (
    FiniteDifferenceTemperature,
    HotSwap,
    RodgersSolidification,
    TemperatureForStress,
)
from materialite.models import Coupled, LaserPath, RecordedTemperature
from materialite.models.small_strain_fft import (
    Elastic,
    LoadSchedule,
    Meltable,
    SmallStrainFFT,
)
from test_hot_swap import LIQUIDUS, grains, powder_on_a_plate, recorded

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Scalar,
)

ABOVE = LIQUIDUS + 1
COLD = 1000.0
HOT = np.array([1000.0, 1500, 1700, 1500])


def print_on(material, source):
    rule = RodgersSolidification(lambda undercooling: 0.0 * undercooling + 1.0)
    return material.run(HotSwap(source, LIQUIDUS, rule, melt_powder=True))


def get_all(source, material):
    times, temperatures = zip(*source.get_temperatures(material))
    return list(times), np.array(temperatures)


def test_powder_is_as_hot_as_liquid_until_it_melts():
    plate = powder_on_a_plate()
    source = recorded([0, 1e-3, 2e-3, 3e-3, 4e-3], COLD, 1100.0, HOT, 1200.0, COLD)
    printed = print_on(plate, source)
    times, given = get_all(TemperatureForStress(source, plate, LIQUIDUS), printed)

    assert times == [0, 1e-3, 2e-3, 3e-3, 4e-3]
    # Base, base, powder that melts, and powder that never does
    np.testing.assert_array_equal(given[:, 2], [ABOVE, ABOVE, 1700, 1200, COLD])
    for point in (0, 1, 3):
        expected = [COLD, 1100, HOT[point], 1200, COLD]
        np.testing.assert_array_equal(given[:, point], expected)
    # Nothing is to come for a second track over the same metal
    again = print_on(printed, source)
    _, given = get_all(TemperatureForStress(source, printed, LIQUIDUS), again)
    np.testing.assert_array_equal(given[:, 2], [COLD, 1100, 1700, 1200, COLD])


def test_a_layer_to_come_is_liquid_only_if_it_melts():
    plate = powder_on_a_plate().create_uniform_field("solid", 1)
    early = np.array([COLD, COLD, np.nan, np.nan])
    source = recorded([0, 1e-3, 2e-3, 3e-3, 4e-3], early, early, COLD, HOT, COLD)
    printed = print_on(plate, source)
    _, given = get_all(TemperatureForStress(source, plate, LIQUIDUS), printed)

    np.testing.assert_array_equal(given[:, 2], [ABOVE, ABOVE, ABOVE, 1700, COLD])
    np.testing.assert_array_equal(given[:, 3], [np.nan, np.nan, COLD, 1500, COLD])


def test_metal_that_is_liquid_again_at_the_end_was_powder_too():
    plate = powder_on_a_plate()
    source = recorded([0, 1e-3, 2e-3, 3e-3], COLD, HOT, COLD, HOT)
    with pytest.warns(UserWarning, match="still liquid"):
        printed = print_on(plate, source)
    assert np.isnan(printed.extract("capture_time")[2])
    _, given = get_all(TemperatureForStress(source, plate, LIQUIDUS), printed)
    np.testing.assert_array_equal(given[:, 2], [ABOVE, 1700, COLD, 1700])

    # And so it is for a layer to come, which was metal
    layers = plate.create_uniform_field("solid", 1)
    early = np.array([COLD, COLD, np.nan, np.nan])
    source = recorded([0, 1e-3, 2e-3], early, COLD, HOT)
    with pytest.warns(UserWarning, match="still liquid"):
        printed = print_on(layers, source)
    _, given = get_all(TemperatureForStress(source, layers, LIQUIDUS), printed)
    np.testing.assert_array_equal(given[:, 2], [ABOVE, ABOVE, 1700])


def test_metal_of_an_earlier_run_is_not_a_layer_to_come():
    plate = powder_on_a_plate()
    first = print_on(plate, recorded([0, 1e-3, 2e-3], COLD, HOT, COLD))
    early = np.array([COLD, COLD, np.nan, np.nan])
    source = recorded([0, 1e-3, 2e-3], early, HOT, COLD)
    second = print_on(first, source)
    _, given = get_all(TemperatureForStress(source, first, LIQUIDUS), second)
    np.testing.assert_array_equal(given[:, 2], [np.nan, 1700, COLD])


def test_a_point_melts_at_the_liquidus_itself():
    plate = powder_on_a_plate()
    hot = np.where(np.arange(4) == 2, LIQUIDUS, COLD)
    source = recorded([0, 1e-3, 2e-3], COLD, hot, COLD)
    printed = print_on(plate, source)
    _, given = get_all(TemperatureForStress(source, plate, LIQUIDUS), printed)
    np.testing.assert_array_equal(given[:, 2], [ABOVE, LIQUIDUS, COLD])


def test_the_temperatures_of_the_source_are_not_written_over():
    plate = powder_on_a_plate()
    frames = [np.full(4, COLD), HOT.copy(), np.full(4, COLD)]
    source = recorded([0, 1e-3, 2e-3], *(Scalar(frame, "p") for frame in frames))
    source.get_temperatures = lambda material: zip(
        source.times, (Scalar(frame, "p") for frame in frames)
    )
    printed = print_on(plate, source)
    get_all(TemperatureForStress(source, plate, LIQUIDUS), printed)

    np.testing.assert_array_equal(frames[0], COLD)


def thin(times, values, largest_change, solidus=None):
    """What is left of the temperatures of one point that was always metal."""
    block = Material(dimensions=[1, 1, 1]).create_uniform_field("capture_time", np.nan)
    source = recorded(times, *values)
    source.solidus_temperature = solidus
    wrapped = TemperatureForStress(source, block, LIQUIDUS, largest_change)
    times, given = get_all(wrapped, block)
    return np.array(times), given[:, 0]


@pytest.mark.parametrize("largest_change", [5.0, 50.0, 300.0])
def test_what_is_left_out_is_within_the_largest_change(largest_change):
    times = np.linspace(0, 1, 400)
    values = 300 + 1200 * np.exp(-8 * times)
    kept, given = thin(times, values, largest_change)

    assert len(kept) < len(times)
    assert (kept[0], kept[-1]) == (times[0], times[-1])
    error = np.abs(np.interp(times, kept, given) - values)
    assert 0 < error.max() <= largest_change


def test_a_wait_before_a_change_keeps_its_end():
    times = np.arange(8.0)
    values = [300, 300, 300, 300, 1500, 1500, 1500, 300]
    kept, given = thin(times, values, 50.0)

    np.testing.assert_array_equal(kept, [0, 3, 4, 6, 7])
    np.testing.assert_array_equal(given, [300, 300, 1500, 1500, 300])


def test_changes_of_liquid_and_of_empty_points_are_left_out():
    hot = [1700.0, 2000, 2500, 1900, 1650]
    kept, _ = thin(np.arange(7.0), [300, *hot, 300], 50.0)
    np.testing.assert_array_equal(kept, [0, 1, 5, 6])

    plate = powder_on_a_plate().create_uniform_field("capture_time", np.nan)
    frames = [np.array([COLD, COLD, other, np.nan]) for other in (300.0, 900, 300, 900)]
    wrapped = TemperatureForStress(recorded(range(4), *frames), plate, LIQUIDUS, 50.0)
    assert get_all(wrapped, plate)[0] == [0, 3]


@pytest.mark.parametrize(
    "peak, solidus, is_kept",
    [
        (LIQUIDUS, None, True),
        (LIQUIDUS - 1, None, False),
        (LIQUIDUS - 1, LIQUIDUS - 1, True),
    ],
)
def test_no_melting_is_left_out(peak, solidus, is_kept):
    values = [300, peak - 40, peak, peak - 40, 300]
    kept, _ = thin(np.arange(5.0), values, 50.0, solidus)
    assert (2 in kept) == is_kept


@pytest.mark.parametrize(
    "middle, solidus, is_kept",
    [
        (LIQUIDUS, None, True),
        (LIQUIDUS - 100, None, False),
        (LIQUIDUS - 100, LIQUIDUS - 100, True),
    ],
)
def test_no_freezing_is_left_out(middle, solidus, is_kept):
    values = [300, middle + 20, middle - 20, middle + 20, 300]
    kept, _ = thin(np.arange(5.0), values, 50.0, solidus)
    assert (2 in kept) == is_kept


def test_a_point_that_appears_is_a_change():
    kept, _ = thin(np.arange(5.0), [np.nan, np.nan, 300, 300, 300], 50.0)
    np.testing.assert_array_equal(kept, [0, 1, 2, 4])


def test_powder_carries_no_stress_until_it_freezes():
    # Held along x, and with a Poisson's ratio of 0 the stress along x at each point is
    # -modulus * expansion * (temperature - the temperature without stress)
    modulus, expansion, melting = 2.0e5, 1.5e-5, 1550.0
    plate = powder_on_a_plate()
    source = recorded([0, 1e-3, 2e-3, 3e-3], COLD, 1100.0, HOT, COLD)
    printed = print_on(plate, source)
    zero = Order2SymmetricTensor.zero()
    solver = SmallStrainFFT(
        LoadSchedule.from_constant_rates(zero, zero, np.array([0, 1, 1, 1, 1, 1])),
        constitutive_model=Meltable(
            Elastic(
                Order4SymmetricTensor.from_isotropic_constants(modulus, modulus / 2),
                Order2SymmetricTensor([expansion] * 3 + [0, 0, 0]),
            ),
            melting_temperature=melting,
        ),
    )

    def get_stress(source):
        play = Coupled(
            [RecordedTemperature(source), solver],
            end_time=3e-3,
            initial_time_increment=1e-4,
        )
        stressed = printed.run(play, output_times=[1e-3, 3e-3])
        return stressed.extract("stress").components[:, :, 0].T

    warm, end = get_stress(TemperatureForStress(source, plate, LIQUIDUS))
    per_kelvin = modulus * expansion
    np.testing.assert_allclose(warm, [-100 * per_kelvin] * 2 + [0, 0], atol=1e-3)
    frozen = (melting - COLD) * per_kelvin
    np.testing.assert_allclose(end, [0, 0, frozen, 0], atol=1e-2)
    # Without it the powder is held as metal is
    warm, _ = get_stress(source)
    np.testing.assert_allclose(warm, [-100 * per_kelvin] * 3 + [0], atol=1e-3)


@needs_gpu
def test_a_source_on_the_gpu_gives_the_same():
    plate = grains([10, 10, 8], 20, spacing=1e-5)
    plate = plate.create_fields({"solid": 1.0 * (plate.extract("z") < 45e-6)})
    path = LaserPath.single_line_scan(
        start=[0, 5e-5, 7e-5], end=[1e-4, 5e-5, 7e-5], velocity=0.5, power=25
    )

    def get(device):
        source = FiniteDifferenceTemperature(
            path,
            time_step=1e-5,
            beam_radius=3e-5,
            liquidus_temperature=LIQUIDUS,
            cooling_time=1e-3,
            device=device,
        )
        printed = print_on(plate, source)
        return get_all(TemperatureForStress(source, plate, largest_change=50), printed)

    (times, given), (gpu_times, gpu_given) = get("cpu"), get("gpu")
    assert np.any(given[0] == ABOVE) and not np.any(given[-1] == ABOVE)
    np.testing.assert_allclose(gpu_times, times)
    np.testing.assert_allclose(gpu_given, given, rtol=1e-9)


def test_what_cannot_be_is_an_error():
    plate = powder_on_a_plate()
    source = recorded([0, 1e-3, 2e-3], COLD, HOT, COLD)
    printed = print_on(plate, source)
    with pytest.raises(TypeError, match="get_temperatures"):
        TemperatureForStress(300.0, plate, LIQUIDUS)
    with pytest.raises(ValueError, match="Recorded has none"):
        TemperatureForStress(source, plate)
    with pytest.raises(ValueError, match="above zero"):
        TemperatureForStress(source, plate, LIQUIDUS, largest_change=0)
    with pytest.raises(ValueError, match="Run Hot Swap first"):
        get_all(TemperatureForStress(source, plate, LIQUIDUS), plate)
    with pytest.raises(TypeError, match="not a NoneType"):
        TemperatureForStress(source, None, LIQUIDUS)
    other = Material(dimensions=[1, 4, 1])  # as many points
    with pytest.raises(ValueError, match=r"has \(1, 4, 1\) points"):
        get_all(TemperatureForStress(source, other, LIQUIDUS), printed)
    colder = recorded([0, 1e-3, 2e-3], COLD, 1500.0, COLD)
    with pytest.raises(ValueError, match="1 points of powder became metal"):
        get_all(TemperatureForStress(colder, plate, LIQUIDUS), printed)
    with pytest.raises(ValueError, match="gave no temperatures"):
        get_all(TemperatureForStress(recorded([]), plate, LIQUIDUS), printed)
