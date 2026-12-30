import numpy as np
import pytest
from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
    SlipSystem,
)
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    LoadSchedule,
    Multiphase,
    Nested,
    SmallStrainFFT,
    voce,
)
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory
from numpy.testing import assert_allclose
from scipy.fft import irfftn, rfftn

TIGHT = {
    "global_tolerance": 1.0e-5,
    "strain_correction_tolerance": 1.0e-4,
    "linear_solver_tolerance": 1.0e-7,
}


def crystal():
    return ElasticViscoplastic(
        stiffness=Order4SymmetricTensor.from_cubic_constants(250e3, 140e3, 120e3),
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=143.0,
        hardening_function=voce,
        hardening_properties={"tau_1": 50.0, "theta_0": 1450.0, "theta_1": 95.0},
    )


def make_grains(seed=0, dimensions=(4, 4, 4), num_grains=10):
    rng = np.random.default_rng(seed)
    material = Material(dimensions).create_voronoi(num_grains, label="grain", rng=rng)
    return material.assign_random_orientations(region_label="grain", rng=rng)


def make_uniform(dimensions, orientation=Orientation.identity()):
    material = Material(dimensions)
    return material.create_fields(
        {"orientation": orientation.repeat(material.num_points)}
    )


def pull(material, model, end_time=0.003, rate=1.0, direction="z", **kwargs):
    schedule = LoadSchedule.from_constant_uniaxial_strain_rate(rate, direction)
    solver = SmallStrainFFT(
        schedule,
        end_time=end_time,
        initial_time_increment=0.001,
        constitutive_model=model,
    )
    return material.run(solver, **TIGHT, **kwargs)


def get(material, label="stress"):
    return material.extract(label).components


def assert_close(actual, desired, tolerance=1.0e-4):
    assert_allclose(actual, desired, atol=tolerance * np.abs(desired).max())


def add_pore(grains):
    material = grains.create_fields({"phase": np.arange(64) == 21})
    pore = Elastic(Order4SymmetricTensor.from_isotropic_constants(1.0e-2, 4.0e-3))
    return material, Multiphase.from_material(
        material, "phase", [False, True], [crystal(), pore]
    )


@pytest.mark.parametrize("has_pore", [False, True])
def test_same_grains_everywhere_equal_the_grains_alone(has_pore):
    grains, model = add_pore(make_grains()) if has_pore else (make_grains(), crystal())
    big = make_uniform([2, 1, 2])
    nested = Nested(grains, model, tolerance=2.0e-5)
    for load in ({}, {"rate": -1.0}, {"direction": "x"}):
        grains = pull(grains, model, remember=True, **load)
        big = pull(big, nested, remember=True, **load)
        average = get(grains).mean(axis=0)
        assert_close(get(big), np.tile(average, (4, 1)))

    # What is inside is an ordinary Material that can be deformed further
    inside = nested.look_inside(big, 3)
    assert_close(get(inside), get(grains))
    assert_close(get(inside, "strain"), get(grains, "strain"))
    assert_close(get(pull(inside, model)), get(pull(grains, model)))


def test_unequal_spacing_inside():
    grains = make_grains()
    grains = Material(
        dimensions=grains.dimensions,
        spacing=[1.0, 2.0, 4.0],
        fields=grains.get_fields()[["grain", "orientation"]],
    )
    nested = Nested(grains, crystal(), tolerance=2.0e-5)
    big = pull(make_uniform([2, 1, 1]), nested)
    average = get(pull(grains, crystal())).mean(axis=0)
    assert_close(get(big), np.tile(average, (2, 1)))

    cubes = make_grains()
    with pytest.raises(ValueError, match="spacings"):
        Nested([grains, cubes], crystal())


def test_nested_crystals_equal_a_polycrystal():
    # The two start their local iterations from different stresses, so they agree to
    # the tolerance of the constitutive model
    polycrystal = make_grains()
    expected = get(pull(polycrystal, crystal()))
    one_crystal = make_uniform([2, 2, 2])
    turned_by_points = pull(polycrystal, Nested(one_crystal, crystal()))
    assert_close(get(turned_by_points), expected, 2.0e-5)

    crystals = [make_uniform([2, 1, 1], o) for o in polycrystal.extract("orientation")]
    one_for_each_point = pull(make_uniform([4, 4, 4]), Nested(crystals, crystal()))
    assert_close(get(one_for_each_point), expected, 2.0e-5)


class TwoScaleFFT(SmallStrainFFT):
    """
    Solves both scales as one linear system. The strain that is allowed on two scales is a field
    with a mean of zero inside each point, plus a field over the points. The two are orthogonal,
    so that their projection is a sum.
    """

    def _apply_projection_tensor(self, tensor):
        def project(stress, dimensions, projection):
            axes = (1, 2, 3)
            fourier = rfftn(stress.reshape(-1, *dimensions, 6, 1), axes=axes)
            return irfftn(projection @ fourier, dimensions, axes=axes)

        stress = tensor.components.reshape(-1, self.inside_size, 6)
        inside = project(stress, self.inside_dimensions, self.inside_projection)
        means = project(stress.mean(axis=1), self._dimensions, self._projection)
        return (inside.reshape(stress.shape) + means.reshape(-1, 1, 6)).ravel()


def test_nested_equals_both_scales_in_one_linear_system():
    big = make_uniform([3, 2, 1])
    grains = [make_grains(seed) for seed in range(6)]
    nested = Nested(grains, crystal(), tolerance=2.0e-5)
    result = pull(big, nested, remember=True)

    solver = TwoScaleFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(),
        end_time=0.003,
        initial_time_increment=0.001,
        constitutive_model=crystal(),
    )
    solver.inside_size, solver.inside_dimensions = 64, (4, 4, 4)
    solver.inside_projection = nested._projection

    class Points:
        """All points inside all points."""

        dimensions, sizes, num_points = big.dimensions, big.sizes, 6 * 64
        spacing = big.spacing
        rotations = [g.extract("orientation").rotation_matrix for g in grains]
        get_fields = dict
        extract = lambda self, _: Orientation(np.concatenate(self.rotations), "p")
        create_fields = lambda self, fields: fields

    expected = solver.run(Points(), **TIGHT)["stress"].components.reshape(6, 64, 6)
    assert np.ptp(expected.mean(axis=1)[:, 2]) > 50.0
    assert_close(get(result), expected.mean(axis=1))
    for i in range(6):
        assert_close(get(nested.look_inside(result, i)), expected[i], 2.0e-4)


def test_nest_twice():
    grains = make_grains(dimensions=(2, 2, 2))
    model = Nested(make_uniform([1, 1, 2]), Nested(grains, crystal(), tolerance=2.0e-5))
    result = pull(make_uniform([1, 2, 1]), model)
    average = get(pull(grains, crystal())).mean(axis=0)
    assert_close(get(result), np.tile(average, (2, 1)))


def test_nest_only_some_points():
    # Both kinds of points have the same crystal model, which they don't share
    big = make_grains().create_fields({"phase": np.arange(64) % 3})
    model = crystal()
    one_crystal = make_uniform([2, 1, 1])
    models = [Nested(one_crystal, model), model, Nested(one_crystal, model)]
    phases = Multiphase.from_material(big, "phase", [0, 1, 2], models)
    result = pull(big, phases, remember=True)
    assert_close(get(result), get(pull(big, crystal())), 1.0e-5)
    inside = models[0].look_inside(result, 3).extract("stress")
    turned = inside.rotate(big.extract("orientation")[3]).components
    assert_close(turned, get(result)[[3, 3]])
    with pytest.raises(ValueError, match="in point 4"):
        models[0].look_inside(result, 4)


def test_two_runs_equal_one_run():
    big = make_uniform([3, 1, 1])
    nested = Nested([make_grains(seed) for seed in range(3)], crystal())
    half = pull(big, nested, end_time=0.002, remember=True)
    assert_close(get(pull(half, nested, 0.002)), get(pull(big, nested, 0.004)), 1.0e-3)


def test_unload_to_zero_stress():
    stiffness = Order4SymmetricTensor.from_cubic_constants(250e3, 140e3, 120e3)
    nested = Nested(make_grains(), Elastic(stiffness))
    big = make_uniform([2, 1, 1])
    strain = Order2SymmetricTensor([0.0, 0.0, 1.0e-3, 0.0, 3.0e-4, 0.0])
    zero = Order2SymmetricTensor.zero()
    for rate in (strain, -strain):
        schedule = LoadSchedule.from_constant_rates(rate, zero, np.zeros(6))
        solver = SmallStrainFFT(schedule, constitutive_model=nested)
        big = big.run(solver, remember=True)
    assert_allclose(get(big), 0.0, atol=1.0e-9)


def test_wrong_input():
    grains = make_grains()
    big = make_uniform([2, 1, 1])
    deformed = pull(big, Nested([grains, make_grains(1)], crystal()), remember=True)
    with pytest.raises(ValueError, match="remembers other crystals or another"):
        pull(deformed, Nested([make_grains(1), grains], crystal()))
    with pytest.raises(ValueError, match="same dimensions"):
        Nested([grains, make_uniform([2, 2, 2])], crystal())
    with pytest.raises(ValueError, match="3 Materials for 2 points"):
        pull(big, Nested([grains] * 3, crystal()))
    with pytest.raises(ValueError, match="phases of one Material"):
        Nested([grains] * 2, add_pore(grains)[1])
    solver = SmallStrainFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(),
        constitutive_model=Nested(grains, crystal()),
        temperature_history=TemperatureHistory(Scalar([[0.0, 1.0]] * 2, "pt"), [0, 1]),
    )
    with pytest.raises(ValueError, match="temperature"):
        big.run(solver)
