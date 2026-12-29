"""Luck cuts a simulation in space, memory cuts it in time. Here they do both at once."""

import numpy as np
import pytest
from materialite import Order4SymmetricTensor, Part, SlipSystem
from materialite.models import GrainCoarseningModel
from materialite.models.small_strain_fft import (
    ElasticViscoplastic,
    LoadSchedule,
    SmallStrainFFT,
    voce,
)
from numpy.testing import assert_array_equal

REGION = [[0, 5], [0, 5], [0, 5]]


def make_grains(material):
    material = material.create_voronoi(material.num_points / 64, label="grain")
    return material.assign_random_orientations("grain")


def deform(load_schedule):
    law = ElasticViscoplastic(
        stiffness=Order4SymmetricTensor.from_cubic_constants(250e3, 140e3, 120e3),
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=143.0,
        hardening_function=voce,
        hardening_properties={"tau_1": 50.0, "theta_0": 1450.0, "theta_1": 95.0},
    )
    return SmallStrainFFT(
        load_schedule,
        end_time=0.002,
        initial_time_increment=0.001,
        constitutive_model=law,
    )


roll = deform(LoadSchedule.from_constant_uniaxial_strain_rate(-1.0, "z"))
pull = deform(LoadSchedule.from_constant_uniaxial_strain_rate(1.0, "x"))


def assert_same(material1, material2, labels):
    for label in labels:
        field1, field2 = [
            getattr(m.extract(label), "components", m.extract(label))
            for m in (material1, material2)
        ]
        assert_array_equal(field1, field2, label)


def test_crop_then_roll_then_pull():
    part = Part().run(make_grains)
    region = part.crop(*REGION)
    rolled = region.run(roll, remember=True)
    pulled = rolled.run(pull)

    # Rolling made the region harder, and loads don't use up any luck
    stress, fresh_stress = [
        m.extract("stress").components[:, 0].mean() for m in (pulled, region.run(pull))
    ]
    assert stress > 1.01 * fresh_stress
    assert_same(pulled, region, ["luck", "grain"])

    # A Part takes no loads, because they would come from the box around the region
    with pytest.raises(ValueError, match="Crop first, then run it"):
        part.run(roll, remember=True).crop(*REGION)


def test_luck_and_memory_stay_with_their_points():
    rolled = Part().run(make_grains).crop(*REGION).run(roll, remember=True)
    piece = rolled.crop([2, 5], [2, 5], [2, 5])
    inside = np.all(rolled.extract(["x", "y", "z"]) >= 2, axis=1)
    for label in ("luck", "memory"):
        whole, cut = [
            getattr(m.extract(label), "components", m.extract(label))
            for m in (rolled, piece)
        ]
        assert_array_equal(whole[inside], cut)
