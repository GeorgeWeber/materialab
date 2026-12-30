"""The plots of the beam profile of the three convolution models."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from cupy_stand_in import load_gpu_model
from materialite import Material
from numpy.testing import assert_allclose


def load(name):
    if name == "convolution_model":
        import materialite.models.convolution_model as module

        return module
    return load_gpu_model(name)


@pytest.mark.parametrize(
    "module_name",
    [
        "convolution_model",
        "convolution_gpu_model",
        "convolution_microstructure_model",
    ],
)
@pytest.mark.parametrize(
    "direction, expected_range",
    [("x", (-30.0, 30.0)), ("y", (-120.0, 120.0)), ("z", (0.0, 60.0))],
)
def test_beam_profile_spans_three_radii(
    module_name, direction, expected_range, monkeypatch
):
    module = load(module_name)
    monkeypatch.setattr(module.plt, "show", lambda *args, **kwargs: None)
    material = Material(dimensions=[8, 8, 8], spacing=[5e-6, 5e-6, 5e-6])
    laser = module.LaserBeam(
        material, beam_x_radius=10e-6, beam_y_radius=40e-6, beam_z_radius=20e-6
    )

    plt.close("all")
    laser.plot_1d_beam_shape(direction=direction)
    positions = plt.gca().lines[0].get_xdata()  # in um
    power = plt.gca().lines[0].get_ydata()
    plt.close("all")

    assert_allclose([positions.min(), positions.max()], expected_range)
    # the profile is 1 at the beam center and has fallen to exp(-18) three radii out
    assert_allclose(power.max(), 1.0, atol=1e-3)
    assert_allclose(power[-1], 1.5e-8, rtol=0.1)
    if direction != "z":
        assert_allclose(power[0], power[-1])
