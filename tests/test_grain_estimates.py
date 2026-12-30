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

"""GrainEstimates against the formulas in closed form and against grains followed step by
step, and get_likely_texture against directions with a known answer."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from materialite import Material, load_sheet
from materialite.alloy import (
    ALLOYS,
    PowerLaw,
    Solute,
    constitutional_limit,
    growth_law,
)
from materialite.core_sample import (
    GrainEstimates,
    ThermalMap,
    get_likely_texture,
    get_spacings,
    scan_layers,
)
from materialite.core_sample.grain_estimates import (
    COLUMNAR,
    EQUIAXED,
    MIXED,
    NOT_MELTED,
    UNKNOWN,
)
from materialite.model_laws import check_model
from materialite.tensor import Vector

ALLOY = ALLOYS["Ni-5Nb"]
LAW = PowerLaw(1e-5, 2.0)


def make_material(speeds, gradients, directions=(0.0, 0.0, 1.0), **fields):
    """A row of points with the fields of ThermalMap set by hand."""
    speeds, gradients = np.broadcast_arrays(*np.atleast_1d(speeds, gradients))
    vectors = np.asarray(gradients, float)[:, None] * np.asarray(directions)
    material = Material(dimensions=[len(speeds), 1, 1])
    return material.create_fields(
        {
            "front_speed": np.array(speeds, dtype=float),
            "thermal_gradient": Vector(vectors, "p"),
            **fields,
        }
    )


def make_model(law=LAW, site_density=1e15, nucleation=5.0, most=200.0, **options):
    return GrainEstimates(ALLOY, law, site_density, nucleation, most, **options)


@pytest.mark.parametrize("n", [2.0, 3.13])
@pytest.mark.parametrize("nucleation", [0.0, 12.0])
def test_equiaxed_fraction_is_hunts_for_a_power_law(n, nucleation):
    """At the gradient that equation 36 of Hariharan et al. 2023 gives for a fraction."""
    law, density, tip = PowerLaw(1e-6, n), 1e14, 30.0
    fractions = np.array([1e-3, 0.0066, 0.2, 0.49, 0.9])
    gradients = np.cbrt(-4 * np.pi * density / (3 * np.log(1 - fractions)))
    gradients *= tip / (n + 1) * (1 - (nucleation / tip) ** (n + 1))

    model = make_model(law, density, nucleation)
    result = model.run(make_material(law(tip), gradients))

    assert_allclose(result.extract("tip_undercooling"), tip, rtol=1e-6)
    assert_allclose(result.extract("equiaxed_fraction"), fractions, rtol=1e-4)


def test_limit_of_equiaxed_grains_is_hunts_number():
    """Hunt 1984 has 0.617 for a square law, at an extended fraction of 0.66."""
    density, tip, nucleation = 1e14, 25.0, 10.0
    gradient = 0.617 * np.cbrt(density) * tip * (1 - (nucleation / tip) ** 3)

    result = make_model(LAW, density, nucleation).run(make_material(LAW(tip), gradient))

    assert_allclose(result.extract("equiaxed_fraction"), 1 - np.exp(-0.66), rtol=2e-3)


@pytest.mark.parametrize("name", ["sheet", "composition"])
def test_new_grains_have_the_size_of_grains_followed_through_time(name):
    """For laws that are no power law: grains that start ahead of the front, and grow
    until it gets to them."""
    if name == "sheet":
        law, most = load_sheet("IN718").law("dendrite_growth_speed"), None
        growth = law.evaluate
    else:
        law, most = growth_law(ALLOY, 1e6), None
        growth = law
    tip, nucleation, gradient, density = 25.0, 8.0, 1e6, 1e14
    speed = float(growth(np.array(tip)))
    times = np.linspace(0, (tip - nucleation) / (gradient * speed), 20001)
    speeds = growth(np.minimum(nucleation + gradient * speed * times, tip))
    radius = np.sum((speeds[1:] + speeds[:-1]) / 2) * times[1]

    result = make_model(law, density, nucleation, most).run(
        make_material(speed, gradient)
    )

    fraction = 1 - np.exp(-4 / 3 * np.pi * density * radius**3)
    assert 0.001 < fraction < 0.9
    assert_allclose(result.extract("tip_undercooling"), tip, rtol=1e-5)
    assert_allclose(result.extract("equiaxed_fraction"), fraction, rtol=1e-3)


def test_kinds_and_the_site_density_that_changes_them():
    material = make_material(LAW(30.0), [1e5, 1e6, 1e7, 1e8, 1e9])
    kinds = make_model(site_density=1e14).run(material)
    assert_array_equal(
        kinds.extract("grain_kind"), [EQUIAXED, MIXED, COLUMNAR, COLUMNAR, COLUMNAR]
    )
    needed = kinds.extract("equiaxed_site_density")
    for n, density in enumerate(needed):
        for factor, kind in [
            (1.001, EQUIAXED),
            (0.999, MIXED),
            (1 / 101, MIXED),
            (1 / 102, COLUMNAR),
        ]:
            result = make_model(site_density=factor * density).run(material)
            assert result.extract("grain_kind")[n] == kind


def test_no_new_grains_if_the_tips_are_not_undercooled_enough():
    result = make_model(nucleation=30.0).run(make_material(LAW([29.0, 31.0]), 1e4))

    assert_array_equal(result.extract("grain_kind"), [COLUMNAR, EQUIAXED])
    assert result.extract("equiaxed_fraction")[0] == 0
    assert result.extract("equiaxed_site_density")[0] == np.inf


def test_vary_gives_the_shares_of_the_kinds():
    speeds = np.append(LAW(np.linspace(10, 40, 50)), np.nan)
    material = make_material(speeds, np.append(np.geomspace(1e5, 1e7, 50), np.nan))
    densities, nucleations = [1e12, 1e14, 1e16], [5.0, 20.0]

    table = make_model().vary(material, densities, nucleations)

    assert len(table) == 6
    for _, row in table.iterrows():
        density, nucleation = row["site_density"], row["nucleation_undercooling"]
        result = make_model(site_density=density, nucleation=nucleation).run(material)
        kinds = result.extract("grain_kind")[:-1]
        shares = [np.mean(kinds == kind) for kind in (COLUMNAR, MIXED, EQUIAXED)]
        assert_allclose(row[["columnar", "mixed", "equiaxed"]].tolist(), shares)
    assert len(make_model().vary(material, 1e15)) == 1


def test_spacings_are_those_of_the_papers():
    """Equations 7 and 8 of Ghosh et al. 2017 with their data for Ni-5Nb."""
    gradient, speed = np.array([1e6, 1e7, 2e7]), np.array([0.01, 0.1, 0.3])
    k, gibbs_thomson, diffusivity = 0.48, 3.65e-7, 3e-9
    freezing_range = 10.5 * 5 * (1 - k) / k
    trend = gradient**-0.5 * speed**-0.25

    hunt, kurz_fisher = get_spacings(ALLOY, gradient, speed)

    product = gibbs_thomson * freezing_range * diffusivity
    assert_allclose(hunt, 2.83 * (k * product) ** 0.25 * trend)
    assert_allclose(kurz_fisher, 4.3 * (product / k) ** 0.25 * trend)


def test_spacings_with_a_solute_in_two_parts():
    parts = [Solute(n, c, 0.48, -10.5, 3e-9) for n, c in (("A", 2.0), ("B", 3.0))]
    split = type(ALLOY).from_liquidus("split", parts, 1609.0, ALLOY.gibbs_thomson)

    assert_allclose(get_spacings(split, 1e7, 0.1), get_spacings(ALLOY, 1e7, 0.1))


def test_slow_fronts_have_no_spacing():
    gradient = 1e7
    # Kurz and Fisher: cells turn into dendrites at 1 / k times the planar limit
    limit = constitutional_limit(ALLOY, gradient) / 0.48

    spacings = get_spacings(ALLOY, gradient, limit * np.array([0.99, 1.01]))

    assert_array_equal(np.isnan(spacings), [[True, False]] * 2)


def test_coarsening_is_the_growth_law_along_the_cooling():
    Q, K_0, rate = 285000.0, 0.2994, 1e6
    material = make_material(0.1, 1e7, time_hot=np.array([2e-3]))
    result = make_model(Q=Q, K_0=K_0).run(material)

    temperature = np.linspace(300, ALLOY.liquidus, 200001)
    rates = K_0 * np.exp(-Q / 8.314 / temperature)
    squared = np.sum((rates[1:] + rates[:-1]) / 2 * np.diff(temperature)) / rate
    assert_allclose(result.extract("coarsening_length"), np.sqrt(squared), rtol=1e-5)
    limit = np.sqrt(rates[-1] * 2e-3)
    assert_allclose(result.extract("coarsening_length_limit"), limit, rtol=1e-5)
    # The last 100 K before the liquidus give most of it
    late = temperature > ALLOY.liquidus - 100
    assert np.sum(rates[late]) > 0.7 * np.sum(rates)


def test_points_without_a_front():
    speeds = np.array([0.01, np.nan, np.nan, 0.0, 0.1])
    material = make_material(speeds, [1e6, np.nan, np.nan, 1e6, 0.0], (0.6, 0, 0.8))
    material = material.create_fields({"melt_count": np.array([2, 0, 1, 1, 1])})

    result = make_model(Q=285000.0, K_0=0.3).run(material)

    kinds = result.extract("grain_kind")
    assert_array_equal(kinds[1:], [NOT_MELTED, UNKNOWN, UNKNOWN, UNKNOWN])
    assert kinds[0] in (COLUMNAR, MIXED, EQUIAXED)
    direction = result.extract("growth_direction").components
    assert_allclose(direction[0], [0.6, 0, 0.8])
    assert np.all(np.isnan(direction[1:]))
    for label in ("spacing_hunt", "equiaxed_fraction", "coarsening_length"):
        assert_array_equal(np.isnan(result.extract(label)), [False] + [True] * 4)


def test_fronts_faster_than_the_law_are_counted():
    law = growth_law(ALLOY, 1e7, above="raise")
    most, fastest = law.top
    material = make_material(fastest * np.array([0.5, 0.9, 1.1, 3.0]), 1e7)
    with pytest.warns(UserWarning, match="At 50% of the points"):
        result = make_model(law, most=None).run(material)

    assert_allclose(result.extract("tip_undercooling")[2:], most)


@pytest.mark.parametrize(
    "run",
    [
        lambda model, material: material.run(model),
        lambda model, material: model(material),
        lambda model, material: model.run(material),
        lambda model, material: model.vary(material, 1e15),
    ],
)
def test_the_warning_points_at_the_line_that_runs_the_model(run):
    with pytest.warns(UserWarning, match="the front is faster") as caught:
        run(make_model(most=10.0), make_material(LAW(20.0), 1e7))

    assert [warning.filename for warning in caught] == [__file__]


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(site_density=-1.0), "site density"),
        (dict(nucleation=np.nan), "nucleation undercooling"),
        (dict(most=None), "where it ends"),
        (dict(law=lambda x: 40 - x, most=30.0), "must not fall"),
        (dict(law=lambda x: 0 * x), "above zero"),
        (dict(Q=1e5), "both Q and K_0"),
        (dict(Q=-1e5, K_0=0.3), "Q must be"),
    ],
)
def test_model_rejects_what_it_cannot_use(change, message):
    with pytest.raises(ValueError, match=message):
        make_model(**change)


def test_estimates_follow_a_map():
    part = Material(
        [10, 8, 2], origin=[25e-6, 25e-6, 20e-6], spacing=[5e-5, 5e-5, 4e-5]
    )
    path = scan_layers(part, power=250.0, speed=1.0, hatch_spacing=1e-4)
    part = part.run(
        ThermalMap(path, 1609.0, 25.0, 8190.0 * 635.0, 0.4, 80e-6, end_time=0.01)
    )
    model = GrainEstimates(
        ALLOY, growth_law(ALLOY, 1e7), 1e15, 5.0, Q=285000.0, K_0=0.3
    )
    result = part.run(model)

    froze = np.isfinite(part.extract("front_speed"))
    assert froze.any()
    assert_array_equal(result.extract("grain_kind") > 0, froze)
    short, long = [
        result.extract(label)[froze]
        for label in ("coarsening_length", "coarsening_length_limit")
    ]
    assert np.all((short > 0) & (short < long) & (long < 5e-6))


def test_model_keeps_the_laws():
    material = make_material(LAW([10.0, 20.0, 30.0]), [1e5, 1e6, 1e7])
    check_model(make_model(), material)


# Where the front of a part goes


def test_texture_of_two_opposite_slopes_has_110_upright():
    """Melt pools with sides at 45 degrees, all scanned along x."""
    directions = [[0, 1, 1], [0, -1, 1]] * np.array(np.sqrt(0.5))
    material = make_material([0.1, 0.1], 1e7, directions)

    texture = get_likely_texture(material)

    assert_allclose(texture["tilt"], 45, atol=0.5)
    assert texture["misfit"] < 0.5
    assert_allclose(np.abs(texture["axes"][0]), [1, 0, 0], atol=0.02)
    assert_allclose(texture["upright_misfit"], 45, atol=0.1)


def test_texture_of_directions_around_the_build_direction_is_upright():
    turn = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    slope = np.deg2rad(20)
    around = [np.sin(slope) * np.cos(turn), np.sin(slope) * np.sin(turn)]
    directions = np.column_stack([*around, np.full(360, np.cos(slope))])
    material = make_material(np.full(360, 0.1), 1e7, directions)

    texture = get_likely_texture(material)

    assert texture["tilt"] < 1.5
    assert_allclose(texture["misfit"], 20, atol=0.1)
    assert_allclose(texture["upright_misfit"], 20, atol=0.1)


def test_texture_of_random_directions_is_as_good_as_none():
    directions = np.random.default_rng(1).normal(size=(3000, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    material = make_material(np.full(3000, 0.1), 1e7, directions)

    texture = get_likely_texture(material)

    assert texture["random_misfit"] - texture["misfit"] < 1.5


def test_texture_of_chosen_points():
    directions = np.repeat([[1.0, 0, 0], [0, 0.6, 0.8]], 5, axis=0)
    material = make_material(np.full(10, 0.1), 1e7, directions)

    texture = get_likely_texture(material, np.arange(10) >= 5)

    assert_allclose(texture["axes"][2], [0, 0.6, 0.8], atol=0.01)
    with pytest.raises(ValueError, match="True or False"):
        get_likely_texture(material, [1, 2])
    with pytest.raises(ValueError, match="None of the points"):
        get_likely_texture(material, np.zeros(10, dtype=bool))
