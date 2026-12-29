from materialite import Material, Order4SymmetricTensor, Orientation
from materialite.models.small_strain_fft import (
    Elastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    SmallStrainFFT,
    voce,
)
from numpy.testing import assert_allclose, assert_array_equal


def test_run_does_not_change_time_increment():
    material = Material(dimensions=[2, 2, 2]).create_uniform_field(
        "orientation", Orientation.identity()
    )
    model = SmallStrainFFT(
        load_schedule=LoadSchedule.from_constant_uniaxial_strain_rate(),
        end_time=0.004,
        initial_time_increment=0.002,
        constitutive_model=IsotropicElasticPlastic(
            modulus=200.0e3,
            shear_modulus=77.0e3,
            yield_stress=300.0,
            hardening_function=voce,
            hardening_properties={"tau_1": 50.0, "theta_0": 5000.0, "theta_1": 95.0},
        ),
    )

    before = material.run(model)
    material.run(model, output_times=[0.0005, 0.004])
    after = material.run(model)

    assert model.initial_time_increment == 0.002
    assert_array_equal(
        before.extract("stress").components, after.extract("stress").components
    )


def test_first_time_step_ends_at_end_time():
    material = Material(dimensions=[2, 2, 2]).create_uniform_field(
        "orientation", Orientation.identity()
    )
    model = SmallStrainFFT(
        load_schedule=LoadSchedule.from_constant_uniaxial_strain_rate(),
        start_time=0.001,
        end_time=0.0012,
        initial_time_increment=0.001,
        constitutive_model=Elastic(
            Order4SymmetricTensor.from_isotropic_constants(200.0e3, 77.0e3)
        ),
    )

    result = material.run(model)

    assert_allclose(result.extract("strain").components[:, 2], 0.0002)
    assert_allclose(result.extract("stress").components[:, 2], 40.0)
