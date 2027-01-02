import warnings

import numpy as np
import pytest
from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
    SlipSystem,
    Variants,
)
from materialite.models import Coupled, Damage
from materialite.models.small_strain_fft import (
    Damageable,
    Elastic,
    ElasticViscoplastic,
    FlowModel,
    LoadSchedule,
    Meltable,
    Multiphase,
    SmallStrainFFT,
    TemperatureHistory,
    Transformable,
    linear,
)

# c/a of magnesium and its twinning shear
C_OVER_A = 1.624
SHEAR = (3 - C_OVER_A**2) / (np.sqrt(3) * C_OVER_A)
# Young's modulus and Poisson's ratio of the isotropic test metal
YOUNG, SHEAR_MODULUS = 60000.0, 23000.0


@pytest.fixture
def twins():
    return Variants.twin(
        [1, 0, -1, 2], [-1, 0, 1, 1], SHEAR, symmetry="hexagonal", c_over_a=C_OVER_A
    )


@pytest.fixture
def stiffness():
    return Order4SymmetricTensor.from_isotropic_constants(YOUNG, SHEAR_MODULUS)


def crystal_model(burgers_vector=None):
    slips = SlipSystem.basal().concatenate(SlipSystem.prismatic())
    stiffness = Order4SymmetricTensor.from_transverse_isotropic_constants(
        59400.0, 25600.0, 21400.0, 61600.0, 16400.0
    )
    return ElasticViscoplastic(
        stiffness,
        slips,
        reference_slip_rate=1.0,
        rate_exponent=10,
        slip_resistance=40.0,
        hardening_function=linear,
        hardening_properties={"hardening_rate": 100.0},
        burgers_vector=burgers_vector,
    )


def one_variant(axial=0.05):
    """One variant that lengthens along z and keeps the volume."""
    strain = Order2SymmetricTensor(
        np.array([-axial / 2, -axial / 2, axial, 0.0, 0.0, 0.0])
    )
    return Variants(strain)


def polycrystal(n=4, grains=6, seed=1):
    material = Material(dimensions=[n, n, n], spacing=[1 / n] * 3)
    rng = np.random.default_rng(seed)
    material = material.create_voronoi(
        seeds=rng.random((grains, 3)), periodic=True, label="grain"
    )
    orientations = Orientation.random(grains, rng=np.random.default_rng(seed + 1))
    grain = np.asarray(material.extract("grain")).astype(int)
    grain -= grain.min()
    return material.create_fields(
        {"orientation": Orientation(orientations.rotation_matrix[grain], "p")}
    )


def point():
    return Material(dimensions=[1, 1, 1]).create_fields(
        {"orientation": Orientation(np.eye(3)[np.newaxis], "p")}
    )


def stretch(material, model, strain, steps=10, start=0.0, direction="z", **kwargs):
    load = LoadSchedule.from_constant_uniaxial_strain_rate(
        magnitude=strain, direction=direction, start_time=start
    )
    solver = SmallStrainFFT(
        load,
        constitutive_model=model,
        start_time=start,
        end_time=start + 1.0,
        initial_time_increment=1.0 / steps,
        max_time_increment=1.0 / steps,
    )
    return material.run(solver, **kwargs)


def values(material, name):
    field = material.extract(name)
    field = getattr(field, "rotation_matrix", field)
    return np.asarray(getattr(field, "components", field))


def test_twins_of_magnesium(twins):
    assert len(twins) == 6
    strains = twins.shape_strains
    np.testing.assert_allclose(strains.trace.components, 0.0, atol=1e-12)
    np.testing.assert_allclose(strains.norm.components, SHEAR / np.sqrt(2))
    # along c every twin lengthens the crystal
    assert np.all(strains.components[:, 2] > 0)
    symmetry = Variants.from_symmetry(
        Order2SymmetricTensor.identity(), symmetry="hexagonal"
    )
    assert len(symmetry) == 1
    # the textbook misorientation of the extension twin
    rotation = twins.rotations.rotation_matrix[0]
    from materialite.get_ipf_colors import get_symmetry_operators

    traces = [np.trace(rotation @ h) for h in get_symmetry_operators("hexagonal")]
    angle = np.degrees(np.arccos((max(traces) - 1) / 2))
    assert angle == pytest.approx(86.3, abs=0.1)


def test_twins_of_fcc():
    twins = Variants.twin([1, 1, 1], [1, 1, -2], np.sqrt(2) / 2)
    assert len(twins) == 12


def test_martensite_variants():
    tetragonal = one_variant().shape_strains[0]
    assert len(Variants.from_symmetry(tetragonal)) == 3
    twins = Variants.twin([1, 1, 1], [1, 1, -2], 0.7)
    both = twins.concatenate(Variants.from_symmetry(tetragonal))
    assert len(both) == 15


def test_variants_refuses_bad_input():
    with pytest.raises(ValueError, match="lie in its plane"):
        Variants.twin([1, 1, 1], [1, 0, 0], 0.7)
    with pytest.raises(ValueError, match="4 indices"):
        Variants.twin([1, 1, 1], [1, 1, -2], 0.1, symmetry="hexagonal")


@pytest.mark.parametrize("steps", [4, 25])
def test_one_variant_has_an_exact_answer(stiffness, steps):
    # stress * axial = energy + cost + hardening * share while turning, and
    # strain = stress / young + axial * share. No rate, so any number of steps does
    axial, cost, energy, hardening = 0.05, 2.0, 3.0, 4.0
    variant = one_variant(axial)
    model = Transformable(
        Elastic(stiffness), variant, cost=cost, energy=energy, hardening=hardening
    )
    strain = 0.03
    result = stretch(point(), model, strain, steps=steps)
    share = (YOUNG * axial * strain - energy - cost) / (hardening + YOUNG * axial**2)
    stress = YOUNG * (strain - axial * share)
    assert values(result, "transformed_fraction")[0] == pytest.approx(share, rel=1e-3)
    assert values(result, "stress")[0, 2] == pytest.approx(stress, rel=1e-3)


@pytest.mark.parametrize("energy, comes_back", [(6.0, True), (0.0, False)])
def test_loops_close_or_stay(stiffness, energy, comes_back):
    model = lambda: Transformable(
        Elastic(stiffness), one_variant(), cost=2.0, energy=energy, hardening=2.0
    )
    loaded = stretch(point(), model(), 0.03, remember=True)
    assert values(loaded, "transformed_fraction")[0] > 0.3
    # back to no stress
    stress = Order2SymmetricTensor(
        np.array([values(loaded, "stress")[0], 0 * np.ones(6)])
    )
    zero = Order2SymmetricTensor(np.zeros((2, 6)))
    load = LoadSchedule.from_ramp([1.0, 2.0], zero, stress, np.ones(6))
    solver = SmallStrainFFT(
        load,
        constitutive_model=model(),
        start_time=1.0,
        end_time=2.0,
        initial_time_increment=0.1,
        max_time_increment=0.1,
    )
    unloaded = loaded.run(solver, remember=True)
    np.testing.assert_allclose(values(unloaded, "stress")[0], 0.0, atol=1e-6)
    share = values(unloaded, "transformed_fraction")[0]
    if comes_back:
        assert share == pytest.approx(0.0, abs=1e-8)
        np.testing.assert_allclose(values(unloaded, "strain")[0], 0.0, atol=1e-7)
    else:
        assert share > 0.3


def test_shape_memory_recovers_on_heating(stiffness):
    energy = lambda temperature: 0.1 * (temperature - 300.0)
    model = lambda: Transformable(
        Elastic(stiffness), one_variant(), cost=2.0, energy=energy
    )
    zero = Order2SymmetricTensor.zero()
    load = LoadSchedule.from_constant_rates(zero, zero, np.ones(6))
    history = TemperatureHistory(np.array([300.0, 260.0, 300.0, 360.0]), [0, 1, 2, 3])
    solver = SmallStrainFFT(
        load,
        constitutive_model=model(),
        temperature_history=history,
        end_time=3.0,
        initial_time_increment=0.1,
        max_time_increment=0.1,
    )
    result = point().run(solver, output_times=[1.0, 2.0, 3.0])
    # cooled it turns, warmed a little it stays, warmed more it comes back
    np.testing.assert_allclose(
        values(result, "transformed_fraction")[0], [1.0, 1.0, 0.0], atol=1e-8
    )


def test_missing_temperature_raises(stiffness):
    model = Transformable(
        Elastic(stiffness), one_variant(), cost=1.0, energy=lambda t: 1.0
    )
    with pytest.raises(ValueError, match="temperature"):
        stretch(point(), model, 0.01)


def test_magnesium_twins_one_way_and_turns(twins):
    # stretched along c, twins form at the resolved shear stress given
    resolved = 15.0
    model = Transformable(crystal_model(), twins, cost=resolved * SHEAR)
    result = stretch(
        point(), model, 0.05, steps=20, output_variables=["variant_fractions"]
    )
    schmid = twins.shape_strains.components[:, 2].max() / SHEAR
    assert values(result, "stress")[0, 2] == pytest.approx(resolved / schmid, rel=1e-3)
    assert values(result, "transformed_fraction")[0] > 0.6
    variant = int(values(result, "variant")[0])
    assert variant > 0
    expected = twins.rotations.rotation_matrix[variant - 1]
    np.testing.assert_allclose(
        values(result, "lattice_orientation")[0], expected, atol=1e-12
    )
    assert values(result, "variant_fractions").shape == (1, 6)
    # pressed along c nothing twins
    model = Transformable(crystal_model(), twins, cost=resolved * SHEAR)
    result = stretch(point(), model, -0.02)
    assert values(result, "transformed_fraction")[0] == 0.0


def test_reversing_the_load_untwins(twins):
    model = lambda: Transformable(crystal_model(), twins, cost=15.0 * SHEAR)
    forward = stretch(point(), model(), 0.04, remember=True)
    assert values(forward, "variant")[0] > 0
    back = stretch(forward, model(), -0.04, start=1.0, remember=True)
    assert values(back, "transformed_fraction")[0] < 0.05
    assert values(back, "variant")[0] == 0


def test_two_runs_equal_one(twins):
    model = lambda: Transformable(crystal_model(), twins, cost=15.0 * SHEAR)
    material = polycrystal()
    one = stretch(material, model(), -0.06, steps=16, direction="x", remember=True)
    load = lambda start: LoadSchedule.from_constant_uniaxial_strain_rate(
        -0.06, "x", start
    )
    half = material
    for start in [0.0, 0.5]:
        solver = SmallStrainFFT(
            load(start),
            constitutive_model=model(),
            start_time=start,
            end_time=start + 0.5,
            initial_time_increment=1 / 16,
            max_time_increment=1 / 16,
        )
        half = half.run(solver, remember=True)
    assert np.any(values(one, "variant") > 0)
    np.testing.assert_array_equal(values(half, "variant"), values(one, "variant"))
    np.testing.assert_allclose(
        values(half, "transformed_fraction"),
        values(one, "transformed_fraction"),
        atol=2e-3,
    )
    np.testing.assert_allclose(
        values(half, "stress"), values(one, "stress"), rtol=2e-3, atol=0.2
    )


def test_no_volume_could_turn_and_gain(stiffness):
    # the rule, checked at every point of a polycrystal
    variants = Variants.from_symmetry(
        Order2SymmetricTensor(np.array([0.04, -0.02, -0.02, 0.01, 0.0, 0.0]))
    )
    cost, energy, hardening = 2.0, 3.0, 1.0
    model = Transformable(
        Elastic(stiffness), variants, cost=cost, energy=energy, hardening=hardening
    )
    material = polycrystal()
    result = stretch(material, model, 0.03, output_variables=["variant_fractions"])
    shares = values(result, "variant_fractions")
    turned = shares.sum(axis=1)
    assert turned.mean() > 0.2
    orientations = material.extract("orientation")
    strains = variants.shape_strains.rotate(orientations).reorder("pv").components
    stress = values(result, "stress")
    gain = (
        np.einsum("pm,pvm->pv", stress, strains)
        - energy
        - hardening * turned[:, np.newaxis]
    )
    # at every point: no move of volume from one lattice to another would
    # gain more than it costs, and what is left turned would not pay to undo
    tolerance = 2e-2
    grown = shares > 1e-6
    assert np.all(gain[grown] >= -cost - tolerance)
    between = gain.max(axis=1, keepdims=True) - gain
    assert np.all(between[grown] <= 2 * cost + tolerance)
    assert np.all(gain[turned < 1 - 1e-6] <= cost + tolerance)


def test_tangent_matches_differences(twins):
    orientations = Orientation.random(5, rng=np.random.default_rng(3))
    model = Transformable(crystal_model(), twins, cost=10.0 * SHEAR)
    model.initialize(orientations)
    strain = np.tile([-0.02, 0.0, 0.015, 0.0, 0.0, 0.005], (5, 1))
    guess = Order2SymmetricTensor(np.zeros((5, 6)), "p")

    def answer(strain):
        model.begin_step()
        model._anchor = None
        return model.calculate_stress_and_tangent(
            Order2SymmetricTensor(strain, "p"), guess, 0.1
        )

    _, tangent, _ = answer(strain)
    step = 2e-4
    differences = np.stack(
        [
            (
                answer(strain + nudge)[0].components
                - answer(strain - nudge)[0].components
            )
            / (2 * step)
            for nudge in step * np.eye(6)
        ],
        axis=-1,
    )
    assert np.any(model._shares[:, 1:] > 0)
    scale = np.abs(differences).max()
    np.testing.assert_allclose(tangent.components, differences, atol=0.02 * scale)


def test_irreversible(stiffness):
    model = lambda: Transformable(
        Elastic(stiffness), one_variant(), cost=2.0, energy=6.0, reversible=False
    )
    loaded = stretch(point(), model(), 0.03, remember=True)
    share = values(loaded, "transformed_fraction")[0]
    back = stretch(loaded, model(), -0.03, start=1.0, remember=True)
    assert values(back, "transformed_fraction")[0] == pytest.approx(share)


def test_cost_from_a_field_stops_phases_and_pores(stiffness):
    material = polycrystal()
    phase = np.arange(material.num_points) % 2
    solid = np.ones(material.num_points)
    solid[:5] = 0.0
    material = material.create_fields(
        {"phase": phase, "cost": np.where(phase == 0, 2.0, np.inf), "solid": solid}
    )
    models = Multiphase.from_material(
        material, "phase", [0, 1], [crystal_model(), crystal_model()]
    )
    variants = Variants.twin([1, 0, -1, 2], [-1, 0, 1, 1], SHEAR, "hexagonal", C_OVER_A)
    result = stretch(material, Transformable(models, variants, cost="cost"), 0.05)
    share = values(result, "transformed_fraction")
    assert np.all(share[phase == 1] == 0.0) and np.all(share[:5] == 0.0)
    assert share[(phase == 0) & (solid == 1)].mean() > 0.05


def test_flow_model_inside(stiffness, twins):
    def creep(stress, state):
        mises = np.sqrt(1.5) * stress.dev.norm
        return 1.5 * (mises / 300.0) ** 5 / mises * stress.dev, {}

    model = Transformable(FlowModel(stiffness, creep), twins, cost=2.0)
    result = stretch(polycrystal(), model, 0.04, direction="x")
    assert np.any(values(result, "variant") > 0)


@pytest.mark.parametrize("kind", ["elastic", "crystal", "flow"])
def test_reorient_turns_the_lattice_and_keeps_the_plastic_strain(stiffness, kind):
    def creep(stress, state):
        return 1e-4 * stress.dev, {"extra": 0.0 * stress}

    model = {
        "elastic": lambda: Elastic(
            Order4SymmetricTensor.from_cubic_constants(200.0, 120.0, 100.0) * 1e3
        ),
        "crystal": crystal_model,
        "flow": lambda: FlowModel(
            stiffness, creep, state={"extra": Order2SymmetricTensor.zero()}
        ),
    }[kind]
    old = Orientation.random(3, rng=np.random.default_rng(1))
    new = Orientation.random(3, rng=np.random.default_rng(2))
    strain = Order2SymmetricTensor(
        np.tile([0.004, -0.002, -0.002, 0.0, 0.0, 0.001], (3, 1)), "p"
    )
    zero = Order2SymmetricTensor(np.zeros((3, 6)), "p")
    turned, fresh = model(), model()
    turned.initialize(old)
    fresh.initialize(new)
    turned.reorient(new)
    np.testing.assert_allclose(
        turned.calculate_stress_and_tangent(strain, zero, 0.1)[0].components,
        fresh.calculate_stress_and_tangent(strain, zero, 0.1)[0].components,
        rtol=1e-8,
        atol=1e-8,
    )
    if kind != "elastic":
        turned.update_state_variables()
        before = turned.state_variables["plastic_strains"].components.copy()
        assert np.abs(before).max() > 0
        turned.reorient(old)
        after = turned.state_variables["plastic_strains"].components
        np.testing.assert_allclose(after, before, atol=1e-12)


def test_goes_outside_other_wrappers(stiffness, twins):
    model = Transformable(Elastic(stiffness), twins, cost=1.0)
    for wrap in [
        Damageable,
        lambda m: Meltable(m, 900.0),
        lambda m: Transformable(m, twins, cost=1.0),
    ]:
        with pytest.raises(ValueError, match="goes outside"):
            wrap(model)


def test_damageable_inside(twins):
    model = Transformable(Damageable(crystal_model()), twins, cost=15.0 * SHEAR)
    load = LoadSchedule.from_constant_uniaxial_strain_rate(0.04, "z")
    solver = SmallStrainFFT(
        load,
        constitutive_model=model,
        initial_time_increment=0.1,
        max_time_increment=0.1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = polycrystal().run(
            Coupled(
                [solver, Damage(toughness=0.3, length=0.4)],
                initial_time_increment=0.1,
                max_time_increment=0.1,
            )
        )
    assert values(result, "damage").max() > 0
    assert values(result, "transformed_fraction").max() > 0.5


def test_outputs_over_time_have_the_turned_lattice(twins):
    model = Transformable(crystal_model(), twins, cost=15.0 * SHEAR)
    result = stretch(
        point(),
        model,
        0.05,
        output_times=[0.5, 1.0],
        output_variables=["transformation_strain", "slip_resistances"],
    )
    assert values(result, "lattice_orientation").shape == (1, 2, 3, 3)
    assert values(result, "transformation_strain").shape == (1, 2, 6)


def test_a_later_run_needs_the_same_variants(stiffness):
    def model(axial=0.05, cost=2.0, **kwargs):
        return Transformable(
            Elastic(stiffness), one_variant(axial), cost=cost, **kwargs
        )

    turned = stretch(point(), model(), 0.03, remember=True)
    for other, message in [
        (Elastic(stiffness), "have turned"),
        (model(0.04), "other variants"),
    ]:
        with pytest.raises(ValueError, match=message):
            stretch(turned, other, 0.01, start=1.0)
    # where nothing turned, nothing holds the next run to these variants
    untouched = stretch(point(), model(cost=1e9), 0.03, remember=True)
    stretch(untouched, Elastic(stiffness), 0.001, start=1.0)
    result = stretch(untouched, model(0.04), 0.001, start=1.0)
    assert 0 < values(result, "transformed_fraction")[0] < 1


def test_a_later_run_may_keep_the_lattice_as_it_was(twins):
    def model(**kwargs):
        return Transformable(crystal_model(), twins, cost=15.0 * SHEAR, **kwargs)

    turned = stretch(point(), model(), 0.05, steps=20, remember=True)
    assert values(turned, "variant")[0] > 0
    same = stretch(turned, model(), 1e-6, steps=1, start=1.0)
    kept = stretch(turned, model(turn_lattice=False), 1e-6, steps=1, start=1.0)
    assert values(kept, "variant")[0] == 0
    # the plastic strain is still that of the same metal, so the stress stays
    np.testing.assert_allclose(values(kept, "stress"), values(same, "stress"), atol=2.0)


@pytest.mark.parametrize("hardening", [0.0, 1.0])
def test_stress_control_crosses_the_flat_part(stiffness, hardening):
    model = Transformable(
        Elastic(stiffness), one_variant(), cost=2.0, hardening=hardening
    )
    stress = Order2SymmetricTensor(
        np.array([[0.0] * 6, [0.0, 0.0, 110.0, 0.0, 0.0, 0.0]])
    )
    zero = Order2SymmetricTensor(np.zeros((2, 6)))
    load = LoadSchedule.from_ramp([0.0, 1.0], zero, stress, np.ones(6))
    solver = SmallStrainFFT(
        load,
        constitutive_model=model,
        initial_time_increment=0.1,
        max_time_increment=0.1,
    )
    result = point().run(solver)
    assert values(result, "transformed_fraction")[0] == pytest.approx(1.0)
    assert values(result, "strain")[0, 2] == pytest.approx(110.0 / YOUNG + 0.05)


def test_the_lattice_does_not_turn_back_and_forth():
    # a softer lattice takes up more as soon as it has turned
    stiffness = Order4SymmetricTensor.from_cubic_constants(200e3, 130e3, 120e3)
    axis = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    turn = Orientation.from_axis_angle(axis, np.arccos(1 / np.sqrt(3))).rotation_matrix
    crystal = Orientation(turn, "")
    # long along z of the sample, and with the lattice turned back onto the axes
    along_z = Order2SymmetricTensor(np.array([-0.025, -0.025, 0.05, 0.0, 0.0, 0.0]))
    variants = Variants(along_z.rotate(crystal.inv), Orientation(turn.T, ""))
    material = point().create_fields({"orientation": Orientation(turn[None], "p")})
    model = lambda: Transformable(Elastic(stiffness), variants, cost=0.5, energy=8.0)
    loaded = stretch(material, model(), 0.0265, remember=True)
    zero = Order2SymmetricTensor.zero()
    hold = LoadSchedule.from_constant_rates(zero, zero, np.zeros(6), start_time=1.0)
    solver = SmallStrainFFT(
        hold,
        constitutive_model=model(),
        start_time=1.0,
        end_time=6.0,
        initial_time_increment=1.0,
        max_time_increment=1.0,
    )
    held = loaded.run(solver, output_times=[2.0, 3.0, 4.0, 5.0, 6.0])
    assert len(set(values(held, "variant")[0].tolist())) == 1


def test_variants_that_differ_only_in_their_lattice():
    bain = Order2SymmetricTensor(np.array([0.12, 0.12, -0.2, 0.0, 0.0, 0.0]))
    rotation = Orientation.from_axis_angle(np.array([1.0, 2.0, 3.0]) / 14**0.5, 0.3)
    assert len(Variants.from_symmetry(bain)) == 3
    assert len(Variants.from_symmetry(bain, rotation)) == 24


def test_cost_for_each_variant_from_a_field(stiffness):
    variants = Variants.from_symmetry(one_variant().shape_strains[0])
    material = polycrystal()
    cost = np.tile([np.inf, 2.0, 2.0], (material.num_points, 1))
    material = material.create_fields({"cost": Scalar(cost, "pv")})
    model = Transformable(Elastic(stiffness), variants, cost="cost")
    result = stretch(material, model, 0.04, output_variables=["variant_fractions"])
    shares = values(result, "variant_fractions")
    assert np.all(shares[:, 0] == 0.0) and shares[:, 1:].mean() > 0.01


def test_energy_for_each_variant_from_a_function(stiffness):
    variants = Variants.from_symmetry(one_variant().shape_strains[0])
    model = Transformable(
        Elastic(stiffness), variants, cost=2.0, energy=lambda t: [0.0, 1e9, 1e9]
    )
    load = LoadSchedule.from_constant_uniaxial_strain_rate(0.04, "z")
    solver = SmallStrainFFT(
        load,
        constitutive_model=model,
        temperature_history=TemperatureHistory([300.0, 300.0], [0.0, 1.0]),
        initial_time_increment=0.1,
        max_time_increment=0.1,
    )
    result = point().run(solver, output_variables=["variant_fractions"])
    shares = values(result, "variant_fractions")
    assert np.all(shares[0, 1:] == 0.0) and shares[0, 0] > 0.1


def test_refuses_what_it_cannot_do(stiffness, twins):
    elastic = Elastic(stiffness)
    for kwargs, message in [
        ({"cost": [1.0, 2.0]}, "one for each of the 6"),
        ({"cost": -1.0}, "negative"),
        ({"cost": 1.0, "energy": [1.0, 2.0]}, "one for each of the 6"),
        ({"cost": 1.0, "energy": np.nan}, "finite"),
        ({"cost": 1.0, "hardening": -1.0}, "negative"),
    ]:
        with pytest.raises(ValueError, match=message):
            Transformable(elastic, twins, **kwargs)
    model = Transformable(crystal_model(burgers_vector=3e-7), twins, cost=1.0)
    with pytest.raises(ValueError, match="bending"):
        model.initialize(Orientation.random(2, rng=np.random.default_rng(0)))


def test_goes_on_when_a_guess_asks_too_much_of_the_model(stiffness):
    class Touchy(Elastic):
        """Gives no answer far from the last strain it was given."""

        last = None

        def calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
            now = strain.components.copy()
            if self.last is not None and np.abs(now - self.last).max() > 0.004:
                return None, None, False
            self.last = now
            return super().calculate_stress_and_tangent(
                strain, guess_stress, time_increment
            )

    variant = one_variant()
    model = Transformable(Touchy(stiffness), variant, cost=2.0, hardening=20.0)
    orientations = Orientation(np.eye(3)[np.newaxis], "p")
    model.initialize(orientations)
    model.begin_step()
    strain = Order2SymmetricTensor(np.array([[-0.01, -0.01, 0.03, 0.0, 0.0, 0.0]]), "p")
    zero = Order2SymmetricTensor(np.zeros((1, 6)), "p")
    stress, _, iterations = model.calculate_stress_and_tangent(strain, zero, 1.0)
    assert iterations
    share = model._shares[0, 1]
    assert share > 0.1
    gain = (stress.components * variant.shape_strains.components).sum()
    assert gain - 20.0 * share == pytest.approx(2.0, rel=1e-2)
