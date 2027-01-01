import numpy as np
from materialite import Material, Order4SymmetricTensor, Orientation, SlipSystem
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    Multiphase,
    SmallStrainFFT,
    linear,
)
from numpy.testing import assert_allclose

COPPER = Order4SymmetricTensor.from_cubic_constants(168.4e3, 121.4e3, 75.4e3)
OUTPUTS = ["stored_energy"]


def crystal(**kwargs):
    return ElasticViscoplastic(
        stiffness=COPPER,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=16.0,
        hardening_function=linear,
        hardening_properties={"hardening_rate": 200.0},
        **kwargs,
    )


def isotropic(**kwargs):
    return IsotropicElasticPlastic(
        modulus=120.0e3,
        shear_modulus=45.0e3,
        yield_stress=50.0,
        hardening_function=linear,
        hardening_properties={"hardening_rate": 1000.0},
        **kwargs,
    )


def pull(model, strain=0.02, start=0.0):
    return SmallStrainFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(1.0),
        start_time=start,
        end_time=start + strain,
        initial_time_increment=strain / 10,
        constitutive_model=model,
    )


def grains():
    rng = np.random.default_rng(0)
    return (
        Material(dimensions=[4, 4, 4])
        .create_voronoi(num_regions=4, rng=rng)
        .assign_random_orientations(rng=rng)
    )


def test_shear_modulus_is_average_over_orientations():
    assert_allclose(crystal().shear_modulus, (168.4e3 - 121.4e3 + 3 * 75.4e3) / 5)
    stiffness = Order4SymmetricTensor.from_isotropic_constants(120.0e3, 45.0e3)
    model = ElasticViscoplastic(
        stiffness, SlipSystem.octahedral(), 1.0, 10.0, 16.0, linear, {}
    )
    assert_allclose(model.shear_modulus, 45.0e3)
    assert crystal(shear_modulus=48.0e3).shear_modulus == 48.0e3


def test_crystal_stored_energy_follows_hardening():
    model = crystal()
    deformed_material = grains().run(
        pull(model), output_variables=OUTPUTS + ["slip_resistances"]
    )
    rise = deformed_material.extract("slip_resistances").components - 16.0
    expected = np.mean(rise**2, axis=1) / (2 * 0.3**2 * model.shear_modulus)
    assert expected.min() > 0.0
    assert_allclose(deformed_material.extract("stored_energy").components, expected)


def test_isotropic_stored_energy_follows_hardening():
    deformed_material = grains().run(
        pull(isotropic(taylor_constant=1.0)),
        output_variables=OUTPUTS + ["yield_stresses"],
    )
    rise = deformed_material.extract("yield_stresses").components - 50.0
    assert rise.min() > 0.0
    assert_allclose(
        deformed_material.extract("stored_energy").components,
        rise**2 / (2 * 45.0e3),
    )


def test_elastic_metal_stores_nothing():
    for model in [crystal(), isotropic()]:
        deformed_material = grains().run(
            pull(model, strain=1.0e-5), output_variables=OUTPUTS
        )
        energy = deformed_material.extract("stored_energy").components
        assert energy.shape == (64,)
        assert_allclose(energy, 0.0, atol=1.0e-10)


def test_elastic_phase_stores_nothing():
    material = Material(dimensions=[4, 4, 4]).create_fields(
        {"phase": np.repeat([1, 2], 32)}
    )
    material = material.create_uniform_field(
        "orientation", Orientation.random(rng=np.random.default_rng(1))
    )
    model = Multiphase.from_material(
        material, "phase", [1, 2], [crystal(), Elastic(COPPER)]
    )
    energy = (
        material.run(pull(model), output_variables=OUTPUTS)
        .extract("stored_energy")
        .components
    )
    assert energy[:32].min() > 0.0
    assert_allclose(energy[32:], 0.0)


def test_remembered_metal_keeps_its_stored_energy():
    model = crystal()
    deformed_material = grains().run(
        pull(model), output_variables=OUTPUTS, remember=True
    )
    energy = deformed_material.extract("stored_energy").components
    again = deformed_material.run(
        pull(model, strain=1.0e-6, start=0.02), output_variables=OUTPUTS, remember=True
    )
    assert_allclose(again.extract("stored_energy").components, energy, rtol=1.0e-3)
