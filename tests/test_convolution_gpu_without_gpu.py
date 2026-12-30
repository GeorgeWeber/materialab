"""The two GPU convolution models, run on any machine. See cupy_stand_in.py."""

import sys
from unittest.mock import Mock

import numpy as np
import pytest
from cupy_stand_in import load_gpu_model
from materialite import Material, Orientation


def block(spacing=5e-6, points=(16, 16, 8), origin=(0.0, 0.0, 0.0)):
    material = Material(list(points), origin=list(origin), spacing=[spacing] * 3)
    spins = np.random.default_rng(0).integers(1, 20, material.num_points)
    return material.create_fields({"spin": spins}).create_uniform_field(
        "temperature", 300.0
    )


class GpuModel:
    def __init__(self, module_name, class_name, grains):
        self.module = load_gpu_model(module_name)
        self.model_class = getattr(self.module, class_name)
        self.grains = grains

    def laser(self, material, hatch_spacing=6):
        laser = self.module.LaserBeam(
            material,
            laser_power=50,
            hatch_spacing=hatch_spacing,
            beam_x_radius=20e-6,
            beam_y_radius=20e-6,
            beam_z_radius=15e-6,
            num_layers=1,
            scan_offset_start=0,
            hatch_offset_start=2,
            hatch_offset_end=-2,
            z_start=8,
            time_between_scans=0.0,
        )
        laser.create_build_path(material, adjust_domain=True, domain_epsilon=5e-6)
        return laser

    def model(self, time_steps=20, z_range=8, **settings):
        if self.grains:
            settings.update(orientations=Orientation.random(20), max_spin=20, seed=1)
        return self.model_class(
            time_steps=time_steps, z_range=z_range, progress_bar=False, **settings
        )

    def run(self, material, laser, model=None, **settings):
        model = model or self.model(**settings)
        labels = ["temperature", "spin"] if self.grains else ["temperature"]
        return model.run(material, laser, *labels).extract("temperature")


@pytest.fixture(
    scope="module",
    params=[
        ("convolution_gpu_model", "ConvolutionGPUModel", False),
        (
            "convolution_microstructure_model",
            "ConvolutionMicrostructureGPUModel",
            True,
        ),
    ],
    ids=["temperature", "microstructure"],
)
def gpu(request):
    return GpuModel(*request.param)


def test_a_reused_laser_starts_again_at_the_beginning(gpu):
    material = block()
    laser = gpu.laser(material)
    first = gpu.run(material, laser)

    for _ in range(3):
        np.testing.assert_allclose(gpu.run(material, laser), first, rtol=1e-9)


def test_the_laser_follows_a_material_that_does_not_start_at_zero(gpu):
    origin = np.array([200e-6, -100e-6, 50e-6])
    at_zero, moved = block(), block(origin=origin)
    laser, moved_laser = gpu.laser(at_zero), gpu.laser(moved)

    np.testing.assert_allclose(moved_laser.x_pos - origin[0], laser.x_pos, atol=1e-12)
    np.testing.assert_allclose(moved_laser.y_pos - origin[1], laser.y_pos, atol=1e-12)
    np.testing.assert_allclose(moved_laser.z_pos - origin[2], laser.z_pos, atol=1e-12)
    np.testing.assert_allclose(
        gpu.run(moved, moved_laser), gpu.run(at_zero, laser), rtol=1e-9
    )


def test_a_laser_deposits_the_same_heat_on_a_finer_grid(gpu):
    coarse = block()
    fine = block(spacing=2.5e-6, points=(32, 32, 16))
    laser = gpu.laser(coarse)

    rise_coarse = gpu.run(coarse, laser).mean() - 300.0
    # z_range is in points, so twice as many reach the same depth
    rise_fine = gpu.run(fine, laser, z_range=16).mean() - 300.0

    np.testing.assert_allclose(rise_fine, rise_coarse, rtol=0.05)


def test_a_short_path_does_not_shorten_later_runs(gpu):
    material = block()
    model = gpu.model(time_steps=40, save_frequency=1)

    gpu.run(material, gpu.laser(material, hatch_spacing=40), model)
    gpu.run(material, gpu.laser(material), model)

    assert max(model.temperature_history) == 40


def test_a_model_that_cannot_be_imported_is_an_error_where_there_is_a_gpu(monkeypatch):
    # NumPy must not take the place of CuPy there: the GPU would go untested
    monkeypatch.setitem(sys.modules, "cupy", Mock(is_available=lambda: True))
    with pytest.raises(ModuleNotFoundError, match="no_such_model"):
        load_gpu_model("no_such_model")
