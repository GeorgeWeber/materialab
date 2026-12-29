import warnings

import numpy as np
import pytest
from materialite import Material, Order2SymmetricTensor, Order4SymmetricTensor, Scalar
from materialite import SlipSystem
from materialite.models import (
    DecoupledCrystalElasticity,
    GrainCoarseningModel,
    LaserPath,
    RosenthalSolidificationModel,
    TaylorModel,
    forget_history,
)
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    Multiphase,
    SmallStrainFFT,
    linear,
    voce,
)
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory
from numpy.testing import assert_allclose, assert_array_equal

STIFFNESS = Order4SymmetricTensor.from_cubic_constants(C11=250e3, C12=140e3, C44=120e3)
TIGHT = {
    "global_tolerance": 1.0e-6,
    "strain_correction_tolerance": 1.0e-5,
    "linear_solver_tolerance": 1.0e-8,
}


def crystal(slip_systems=None, **kwargs):
    return ElasticViscoplastic(
        stiffness=STIFFNESS,
        slip_systems=SlipSystem.octahedral() if slip_systems is None else slip_systems,
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=143.0,
        hardening_function=voce,
        hardening_properties={"tau_1": 50.0, "theta_0": 1450.0, "theta_1": 95.0},
        **kwargs,
    )


def isotropic(yield_stress=300.0):
    return IsotropicElasticPlastic(
        modulus=200.0e3,
        shear_modulus=77.0e3,
        yield_stress=yield_stress,
        hardening_function=linear,
        hardening_properties={"hardening_rate": 5000.0},
    )


def two_phases(material, model_1, model_2):
    return Multiphase.from_material(material, "phase", [1, 2], [model_1, model_2])


def pull(model, start_time=0.0, end_time=0.004, direction="z", step=0.001, **kwargs):
    return SmallStrainFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(1.0, direction),
        start_time=start_time,
        end_time=end_time,
        initial_time_increment=step,
        constitutive_model=model,
        **kwargs,
    )


def assert_same_history(material_1, material_2, tolerance):
    labels = [f for f in material_1.get_fields() if f.startswith("history_")]
    assert labels == [f for f in material_2.get_fields() if f.startswith("history_")]
    for label in labels:
        if label == "history_orientation":
            continue
        a = material_1.extract(label).components
        b = material_2.extract(label).components
        assert_allclose(a, b, atol=tolerance * np.nanmax(np.abs(a)) + 1.0e-12)


@pytest.fixture
def material():
    rng = np.random.default_rng(0)
    return (
        Material(dimensions=[6, 6, 6])
        .create_voronoi(num_regions=5, rng=rng)
        .assign_random_orientations(rng=rng)
        .create_fields({"phase": np.where(np.arange(216) % 6 < 3, 1, 2)})
    )


@pytest.mark.parametrize(
    "make_model",
    [
        lambda m: crystal(),
        lambda m: isotropic(),
        lambda m: two_phases(m, isotropic(), isotropic(200.0)),
        lambda m: two_phases(m, crystal(), Elastic(STIFFNESS)),
        lambda m: two_phases(m, crystal(), crystal(SlipSystem.octahedral())),
        lambda m: two_phases(m, crystal(), isotropic()),
    ],
)
def test_two_halves_equal_one_run(material, make_model):
    model = make_model(material)
    one = material.run(pull(model), keep_history=True, **TIGHT)
    half = material.run(pull(model, end_time=0.002), keep_history=True, **TIGHT)
    two = half.run(pull(model, start_time=0.002), **TIGHT)

    assert_same_history(one, two, 1.0e-5)
    assert_array_equal(
        two.extract("stress").components, two.extract("history_stress").components
    )


def test_two_halves_equal_one_run_elastic(material):
    model = Elastic(STIFFNESS)
    one = material.run(pull(model, step=0.002), keep_history=True, **TIGHT)
    half = material.run(
        pull(model, end_time=0.002, step=0.002), keep_history=True, **TIGHT
    )
    two = half.run(pull(model, start_time=0.002, step=0.002), **TIGHT)

    assert_same_history(one, two, 1.0e-6)


def test_two_halves_equal_one_run_heated(material):
    expansion = Order2SymmetricTensor.identity() * 1.2e-5
    model = crystal(thermal_expansion_coefficients=expansion)
    temperature_history = TemperatureHistory(
        Scalar(np.tile([0.0, 40.0], (216, 1)), "pt"), np.array([0.0, 0.004])
    )
    heated = {"temperature_history": temperature_history}
    one = material.run(pull(model, **heated), keep_history=True, **TIGHT)
    half = material.run(
        pull(model, end_time=0.002, **heated), keep_history=True, **TIGHT
    )
    two = half.run(pull(model, start_time=0.002, **heated), **TIGHT)

    assert_same_history(one, two, 1.0e-5)

    # Thermal strain stays without a temperature history
    held = half.run(pull(model, start_time=0.002), **TIGHT)
    assert_array_equal(
        held.extract("history_thermal_strain").components,
        half.extract("history_thermal_strain").components,
    )


def test_load_changes_direction(material):
    rates = [
        Order2SymmetricTensor.from_strain_voigt([-0.5, -0.5, 1.0, 0, 0, 0]),
        Order2SymmetricTensor.from_strain_voigt([1.0, -0.5, -0.5, 0, 0, 0]),
    ]
    no_stress = lambda t, dt: Order2SymmetricTensor.zero()
    schedule = LoadSchedule(
        lambda t, dt: rates[0 if t < 0.0019 else 1] * dt,
        no_stress,
        no_stress,
        np.zeros(6),
    )
    options = {"initial_time_increment": 0.001, "constitutive_model": crystal()}
    one = material.run(
        SmallStrainFFT(schedule, end_time=0.004, **options), keep_history=True, **TIGHT
    )
    half = material.run(
        SmallStrainFFT(schedule, end_time=0.002, **options), keep_history=True, **TIGHT
    )
    two = half.run(
        SmallStrainFFT(schedule, start_time=0.002, end_time=0.004, **options), **TIGHT
    )

    assert_same_history(one, two, 1.0e-4)


def test_history_does_not_depend_on_outputs(material):
    model = crystal()
    simple = material.run(pull(model, end_time=0.002), keep_history=True)
    many_times = material.run(
        pull(model, end_time=0.002),
        output_times=[0.001, 0.002],
        output_variables=["plastic_strains"],
        keep_history=True,
    )

    assert many_times.extract("stress").dims_str == "pt"
    assert_same_history(simple, many_times, 0.0)


def test_results_are_the_same_without_history(material):
    model = crystal()
    without = material.run(pull(model), output_variables=["slip_resistances"])
    with_history = material.run(
        pull(model), output_variables=["slip_resistances"], keep_history=True
    )

    assert not any(f.startswith("history_") for f in without.get_fields())
    for label in ["stress", "strain", "slip_resistances"]:
        assert_array_equal(
            without.extract(label).components, with_history.extract(label).components
        )


def test_start_from_undeformed_material(material):
    model = crystal()
    first = material.run(pull(model))
    kept = material.run(pull(model), keep_history=True)

    with pytest.warns(UserWarning, match="doesn't have their history"):
        second = first.run(pull(model))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        third = kept.run(pull(model), keep_history=False)
        fourth = forget_history(kept).run(pull(model), keep_history=False)

    for result in [second, third, fourth]:
        assert not any(f.startswith("history_") for f in result.get_fields())
        assert_array_equal(
            result.extract("stress").components, first.extract("stress").components
        )


def test_changed_crystals(material):
    model = crystal()
    first = material.run(pull(model), keep_history=True)
    region = first.extract("region")
    other = np.unique(region[region != region[0]])[0]
    changed = region == region[0]
    material_2 = first.create_fields({"region": np.where(changed, other, region)})

    with pytest.raises(ValueError, match=f"changed at {changed.sum()} of 216 points"):
        material_2.run(pull(model))

    # No load and no time, to see what the points start from
    hold = SmallStrainFFT(
        LoadSchedule.from_constant_rates(
            Order2SymmetricTensor.zero(), Order2SymmetricTensor.zero(), np.zeros(6)
        ),
        end_time=1.0e-8,
        constitutive_model=model,
    )
    soft = material_2.run(hold, changed_crystals="soft")
    keep = material_2.run(hold, changed_crystals="keep")
    old = first.extract("history_slip_resistances").components
    new = soft.extract("history_slip_resistances").components
    assert_allclose(new[changed], 143.0, rtol=1.0e-3)
    assert_allclose(new[~changed], old[~changed], rtol=1.0e-3)
    assert_allclose(
        keep.extract("history_slip_resistances").components, old, rtol=1.0e-3
    )
    for result in [soft, keep]:
        assert_allclose(
            result.extract("history_plastic_strains").components,
            first.extract("history_plastic_strains").components,
            atol=1.0e-5,
        )

    with pytest.raises(ValueError, match="must be 'soft', 'keep', or None"):
        material.run(hold, changed_crystals="hard")

    # The new crystals are only new once
    assert_same_history(soft.run(hold), soft.run(hold, changed_crystals="keep"), 0.0)

    with pytest.raises(ValueError, match="must be 'soft', 'keep', or None"):
        material_2.run(hold, changed_crystals="hard")


@pytest.mark.parametrize("make_model", [crystal, isotropic])
def test_unload_and_pull_again(material, make_model):
    model = make_model()
    zero = Order2SymmetricTensor.zero()

    def change_stress(first, last):
        stresses = Order2SymmetricTensor(np.stack([first.components, last.components]))
        ramp = LoadSchedule.from_ramp(
            [0.0, 0.001], 0.0 * stresses, stresses, np.ones(6)
        )
        return SmallStrainFFT(
            ramp,
            end_time=0.001,
            initial_time_increment=0.00025,
            constitutive_model=model,
        )

    pulled = material.run(pull(model), keep_history=True)
    released = pulled.run(change_stress(pulled.extract("stress").mean(), zero))
    held = released.run(change_stress(zero, zero))
    again = held.run(pull(model, end_time=0.0002, step=0.0002))

    strain = [m.extract("strain").mean().cartesian[2, 2] for m in (released, again)]
    assert 0.001 < strain[0] < 0.004
    assert_allclose(strain[1] - strain[0], 0.0002, rtol=1.0e-4)
    for result in [released, held]:
        assert_allclose(result.extract("stress").mean().components, 0.0, atol=1.0e-3)
    assert_allclose(
        held.extract("strain").components,
        released.extract("strain").components,
        atol=2.0e-5,
    )


def test_run_does_not_change_its_input(material):
    first = material.run(pull(crystal(), end_time=0.002), keep_history=True)
    copy = first.copy()
    results = [first.run(pull(crystal(), end_time=0.002)) for _ in range(2)]

    assert_same_history(first, copy, 0.0)
    assert_same_history(*results, 0.0)


def test_starting_values_only_count_for_undeformed_material(material):
    first = material.run(pull(crystal(), end_time=0.002), keep_history=True)
    weaker = crystal()
    weaker.initial_slip_resistance = 0.5 * weaker.initial_slip_resistance

    assert_same_history(
        first.run(pull(crystal(), end_time=0.001)),
        first.run(pull(weaker, end_time=0.001)),
        0.0,
    )


def test_region_cut_out(material):
    first = material.run(pull(crystal()), keep_history=True)
    region = first[1:5, 1:5, 1:5]
    result = region.run(pull(crystal(), end_time=0.002))

    # Strains add to those that the region already had in the larger Material
    expected_strain = region.extract("history_strain").mean().cartesian[2, 2] + 0.002
    assert_allclose(result.extract("strain").mean().cartesian[2, 2], expected_strain)
    assert_allclose(result.extract("stress").mean().cartesian[0, 0], 0.0, atol=0.1)


def test_error_if_history_does_not_fit(material):
    kept = material.run(pull(crystal(), end_time=0.001), keep_history=True)

    with pytest.raises(ValueError, match="needs the fields .'history_accumulated_slip"):
        kept.remove_field("history_accumulated_slip").run(pull(crystal()))
    with pytest.raises(ValueError, match="needs the fields .'history_eq_plastic"):
        kept.run(pull(isotropic()))
    with pytest.raises(ValueError, match="doesn't use the fields"):
        kept.run(pull(Elastic(STIFFNESS)))
    with pytest.raises(ValueError, match="has shape"):
        kept.run(pull(crystal(SlipSystem.basal())))


def test_error_if_phase_changed(material):
    model = two_phases(material, crystal(), Elastic(STIFFNESS))
    kept = material.run(pull(model, end_time=0.001), keep_history=True)
    grown = kept.create_fields({"phase": np.where(np.arange(216) % 6 < 4, 1, 2)})

    with pytest.raises(ValueError, match="history_plastic_strains is unknown at 36"):
        grown.run(pull(two_phases(grown, crystal(), Elastic(STIFFNESS))))


def test_change_phase_after_deformation(material):
    kept = material.run(pull(crystal()), keep_history=True)

    # A hole needs no history
    hole = two_phases(kept, crystal(), Elastic(STIFFNESS * 0.0))
    result = kept.run(pull(hole, end_time=0.001))
    in_hole = result.extract("phase") == 2
    assert_array_equal(result.extract("stress").components[in_hole], 0.0)
    assert np.all(
        np.isnan(result.extract("history_plastic_strains").components[in_hole])
    )

    # Any other new phase can't have the plastic strains of the old one
    with pytest.raises(ValueError, match="Elastic doesn't use history_plastic_strains"):
        kept.run(pull(two_phases(kept, crystal(), Elastic(STIFFNESS))))


def test_models_that_ignore_the_history(material):
    strain = Order2SymmetricTensor.from_strain_voigt([-0.0005, -0.0005, 0.001, 0, 0, 0])
    kept = material.run(pull(isotropic(), end_time=0.002), keep_history=True)
    kept = kept.create_uniform_field("stiffness", STIFFNESS)
    for model in [TaylorModel(strain), DecoupledCrystalElasticity(strain)]:
        with pytest.warns(UserWarning, match="doesn't use the history"):
            result = kept.run(model)
        assert_same_history(kept, result, 0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            forget_history(kept).run(model)


def test_new_crystals_from_grain_growth(material):
    kept = material.run(pull(crystal(), end_time=0.002), keep_history=True)
    grown = kept.run(
        GrainCoarseningModel(num_flip_attempts=2000, seed=0), grain_label="region"
    )

    with pytest.raises(ValueError, match="The orientation changed at"):
        grown.run(pull(crystal(), end_time=0.001))
    grown.run(pull(crystal(), end_time=0.001), changed_crystals="soft")


def test_error_if_material_with_history_is_melted(material):
    kept = material.run(pull(isotropic(), end_time=0.002), keep_history=True)
    path = LaserPath.single_line_scan([0, 3, 5], [5, 3, 5], velocity=1000.0, power=1.0)
    laser = RosenthalSolidificationModel(path, time_steps=2)

    with pytest.raises(ValueError, match="melted material would keep"):
        kept.run(laser, grain_id_label="region")
    forget_history(kept).run(laser, grain_id_label="region")


class ElasticWithoutHistory:
    def __init__(self):
        self.model = Elastic(STIFFNESS)
        self.num_calls = 0
        self.available_state_variables = None
        self.state_variables = self.model.state_variables
        self.update_state_variables = self.model.update_state_variables
        self.postprocess = self.model.postprocess

    def initialize(self, orientations):
        return self.model.initialize(orientations)

    def calculate_stress_and_tangent(self, *args):
        self.num_calls += 1
        return self.model.calculate_stress_and_tangent(*args)


def test_models_without_history_variables(material):
    model = ElasticWithoutHistory()
    result = material.run(pull(model, step=0.004))
    expected = material.run(pull(Elastic(STIFFNESS), step=0.004))
    assert_array_equal(
        result.extract("stress").components, expected.extract("stress").components
    )


@pytest.mark.parametrize("in_phase", [False, True])
def test_error_before_simulation_if_history_cannot_be_kept(material, in_phase):
    model = ElasticWithoutHistory()
    used_model = two_phases(material, crystal(), model) if in_phase else model
    with pytest.raises(ValueError, match="ElasticWithoutHistory .* no history_variab"):
        material.run(pull(used_model), keep_history=True)

    model.history_variables = {"damage": "hardening"}
    with pytest.raises(ValueError, match="lists damage in history_variables, but"):
        material.run(pull(used_model), keep_history=True)

    assert model.num_calls == 0
