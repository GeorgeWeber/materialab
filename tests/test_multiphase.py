import numpy as np
import pytest  # Includes: tmp_path, mocker
from materialite.models.small_strain_fft import (
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    SmallStrainFFT,
    Multiphase,
    linear,
    perfect_plasticity,
    Elastic,
)
from numpy.testing import assert_allclose

from materialite import (
    Box,
    Material,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
    SlipSystem,
    Vector,
)


@pytest.fixture
def material():
    sizes = [3, 3, 3]
    box = Box(max_corner=[2, 2, 2])
    return (
        Material(dimensions=[8, 8, 8], sizes=sizes)
        .create_uniform_field("orientation", Orientation.identity())
        .create_uniform_field("phase", 0)
        .insert_feature(box, fields={"phase": 1})
    )


@pytest.fixture
def constitutive_model(material):
    modulus = 150000.0
    shear_modulus = 60000.0
    yield_stress = 150.0
    hardening_rate = 1000.0
    constitutive_model1 = IsotropicElasticPlastic(
        modulus, shear_modulus, yield_stress, linear, {"hardening_rate": hardening_rate}
    )
    constitutive_model2 = IsotropicElasticPlastic(
        modulus, shear_modulus, yield_stress, linear, {"hardening_rate": hardening_rate}
    )
    return Multiphase.from_material(
        material,
        phase_label="phase",
        phases=[0, 1],
        constitutive_models=[constitutive_model1, constitutive_model2],
    )


def test_with_linear_hardening(material, constitutive_model):
    expected_mean_stress_norm = 150.4966887
    yield_stress = 150.0
    hardening_rate = 1000.0
    load_schedule = LoadSchedule.from_constant_uniaxial_strain_rate(direction="z")
    time_increment = 1.0e-4
    end_time = 15.0e-4
    num_time_steps = 15
    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=end_time,
        initial_time_increment=time_increment,
        constitutive_model=constitutive_model,
    )
    output_times = np.round((np.arange(num_time_steps) + 1) * time_increment, 10)
    material = model(
        material,
        output_times=output_times,
        output_variables=["eq_plastic_strains"],
    )
    stress = material.extract("stress")
    mean_stress_norm = stress[:, -1].mean().norm.components
    axial_stresses = stress.mean("p").components[:, 2]
    eq_plastic_strains = material.extract("eq_plastic_strains")
    mean_eq_plastic_strains = eq_plastic_strains.mean("p").components
    assert_allclose(mean_stress_norm, expected_mean_stress_norm)
    assert_allclose(stress[:, -1].components[:, 2], axial_stresses[-1])
    assert_allclose(
        axial_stresses[12:],
        hardening_rate * mean_eq_plastic_strains[12:] + yield_stress,
    )
    mean_eq_plastic_strains = np.tile(
        mean_eq_plastic_strains, (len(eq_plastic_strains), 1)
    )
    assert_allclose(eq_plastic_strains.components, mean_eq_plastic_strains)


def test_phases_with_the_same_model():
    material = (
        Material(dimensions=[4, 2, 2])
        .create_uniform_field("orientation", Orientation.identity())
        .create_uniform_field("phase", 0)
        .insert_feature(
            Box(max_corner=[1, None, None]),
            fields={
                "phase": 1,
                "orientation": Orientation.from_euler_angles([0, np.pi / 4, 0]),
            },
        )
    )
    stiffness = Order4SymmetricTensor.from_cubic_constants(
        C11=243300, C12=156700, C44=117800
    )
    load_schedule = LoadSchedule.from_constant_uniaxial_strain_rate(
        direction="z", magnitude=0.001
    )
    elastic_model = Elastic(stiffness)
    multiphase_model = Multiphase.from_material(
        material,
        phase_label="phase",
        phases=[0, 1],
        constitutive_models=[elastic_model, elastic_model],
    )
    expected_stress, stress = [
        SmallStrainFFT(load_schedule=load_schedule, constitutive_model=m)(
            material
        ).extract("stress")
        for m in [elastic_model, multiphase_model]
    ]
    assert_allclose(stress.components, expected_stress.components, atol=1.0e-9)


def test_output_with_different_numbers_of_slip_systems(material):
    octahedral = SlipSystem.octahedral()
    single = SlipSystem(Vector([[1, 1, 1]], "s"), Vector([[0, 1, -1]], "s"))
    models = [
        ElasticViscoplastic(
            stiffness=Order4SymmetricTensor.from_cubic_constants(
                C11=243300, C12=156700, C44=117800
            ),
            slip_systems=slip_systems,
            reference_slip_rate=1.0,
            rate_exponent=10.0,
            slip_resistance=100.0,
            hardening_function=linear,
            hardening_properties={"hardening_rate": 10.0},
        )
        for slip_systems in [octahedral, single]
    ]
    multiphase_model = Multiphase.from_material(
        material, phase_label="phase", phases=[0, 1], constitutive_models=models
    )
    multiphase_model.initialize(material.extract("orientation"))
    outputs = multiphase_model.generate_outputs(["slip_resistances"])
    slip_resistances = outputs["slip_resistances"].components
    indices = material.get_region_indices("phase")
    assert_allclose(slip_resistances[indices[0]], 100.0)
    assert_allclose(slip_resistances[indices[1], 0], 100.0)
    assert_allclose(slip_resistances[indices[1], 1:], 0.0)


def test_plasticity_beside_empty_points_converges_in_one_large_step():
    # Newton's whole correction overshoots here, and without a shorter one the
    # iterations never converge.
    phase = np.zeros(27, dtype=int)
    phase[[2, 13, 18, 22, 25]] = 1
    material = (
        Material(dimensions=[3, 3, 3])
        .create_uniform_field("orientation", Orientation.identity())
        .create_fields({"phase": phase})
    )
    metal = IsotropicElasticPlastic(200000.0, 76923.0, 300.0, perfect_plasticity, {})
    empty = Elastic(Order4SymmetricTensor.zero())
    constitutive_model = Multiphase.from_material(
        material,
        phase_label="phase",
        phases=[0, 1],
        constitutive_models=[metal, empty],
    )

    def final_stress(time_increment):
        model = SmallStrainFFT(
            load_schedule=LoadSchedule.from_constant_uniaxial_strain_rate(
                direction="z"
            ),
            end_time=0.01,
            initial_time_increment=time_increment,
            min_time_increment=time_increment,
            constitutive_model=constitutive_model,
        )
        return model(material).extract("stress")

    one_step = final_stress(0.01)
    small_steps = final_stress(0.01 / 20)

    assert_allclose(one_step.components[phase == 1], 0.0)
    assert_allclose(one_step.mean("p").components[[0, 1, 3, 4, 5]], 0.0, atol=0.05)
    assert_allclose(
        one_step.mean("p").components[2],
        small_steps.mean("p").components[2],
        rtol=5.0e-3,
    )
