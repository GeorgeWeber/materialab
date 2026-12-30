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

"""Checks of the voxels, the thermal window and the time step of the convolution models."""

import warnings

import numpy as np


def check_voxels_are_cubic(material):
    """Refuse a Material whose voxels aren't cubic to rounding."""
    spacing = np.asarray(material.spacing, dtype=float)
    if not np.allclose(spacing, spacing[0], rtol=1e-9, atol=0.0):
        raise ValueError(
            f"The voxel spacing is {spacing.tolist()}, but this model needs cubic "
            "voxels. Use a Material with the same spacing in x, y and z."
        )


def check_path_is_on_the_cpu(laser):
    """Refuse a beam path in CuPy arrays, which a model on the CPU can't use."""
    if any(_is_on_gpu(values) for values in vars(laser).values()):
        raise TypeError(
            "The beam path is held on the GPU, but this model runs on the CPU. Give "
            "import_beam_path NumPy arrays: x.get() makes one of a CuPy array x."
        )


def warn_if_z_range_is_shallow(material, laser, z_range, thermal_diffusivity):
    """Warn if heat reaches the bottom of the thermal window, which reflects it."""
    dx = material.spacing[0]
    # The window is the z_range voxels below the current layer, cut off at the
    # top and at the bottom of the material. Use the highest layer in the path.
    top_layer = int(np.round((np.max(laser.z_pos) - material.origin[2]) / dx))
    if z_range >= top_layer:
        return  # the window reaches the bottom of the material

    # A layer above the material leaves that much less of the window inside it
    voxels_above = max(top_layer - material.dimensions[2], 0)
    window_depth = max(z_range - voxels_above, 0) * dx
    beam_diameter = 2 * max(laser.beam_x_radius, laser.beam_y_radius)
    transit_time = beam_diameter / get_scan_speed(laser)
    required_depth = 2 * np.sqrt(4 * thermal_diffusivity * transit_time)

    if window_depth < required_depth:
        suggested = int(np.ceil(required_depth / dx)) + voxels_above
        suggested = min(suggested, top_layer)
        warnings.warn(
            f"z_range={z_range} voxels gives a thermal window "
            f"{window_depth * 1e6:.0f} um deep, but heat penetrates about "
            f"{required_depth * 1e6:.0f} um while the beam passes. The window "
            "bottom reflects heat, so the melt pool will run hot. "
            f"Use z_range >= {suggested}.",
            UserWarning,
            stacklevel=2,  # the model, so that each model shows its own
        )


def warn_if_time_step_is_long(laser, thermal_diffusivity):
    """Warn if the temperature under the beam reads high for the length of the step."""
    # The heat of a time step is put in at its end, with the shape of the
    # beam, and has not spread when the temperature is read. Conduction
    # spreads heat by sqrt(2 * diffusivity * dt) in a step. Where that is
    # not small beside the beam, the peak under the beam reads high
    time_step = _beam_on_time_step(laser)
    if time_step is None:
        return
    spread = np.sqrt(2 * thermal_diffusivity * time_step)
    radius = min(laser.beam_x_radius, laser.beam_y_radius)
    if spread > radius / 3:
        # Rounded down, so that the time step it names does not warn
        suggested = _round_down(radius**2 / (18 * thermal_diffusivity), 3)
        fraction = _round_down(suggested * get_scan_speed(laser) / laser.dx, 2)
        warnings.warn(
            f"Heat spreads {spread * 1e6:.3g} um in one time step of "
            f"{time_step * 1e6:.3g} us, which is more than a third of the beam "
            f"radius of {radius * 1e6:.3g} um. The heat of a step is put in at "
            "its end, so the peak temperature under the beam will read more "
            "than about a quarter too high (three times too high when the "
            "spread equals the radius). Away from the beam the temperature is "
            f"not affected. Use a time step of {suggested * 1e6:.3g} us or less "
            "along the path. For a path built by LaserBeam at this speed that "
            f"is a laser_step_voxel_fraction of {fraction:.2g} or less.",
            UserWarning,
            stacklevel=2,  # the model, so that each model shows its own
        )


def get_scan_speed(laser):
    """The speed of the beam along its path while it is on [m/s].

    Taken from the path itself, because an imported path need not move at the
    laser_velocity the LaserBeam was made with.
    """
    # An imported path may be held on the GPU
    x, y, time, power = (
        _on_cpu(values)
        for values in (laser.x_pos, laser.y_pos, laser.time, laser.beam_power)
    )
    distance = np.hypot(np.diff(x), np.diff(y))
    duration = np.diff(time)
    # The steps that end with the beam on, also those where it stays in place
    beam_on = (power[1:] > 0) & (duration > 0)
    if not np.any(beam_on) or distance[beam_on].sum() == 0:
        return laser.laser_velocity
    # The usual speed of a step. Jumps between scan lines do not move it
    speed = float(np.median(distance[beam_on] / duration[beam_on]))
    if speed == 0:
        # The beam mostly stays in place and hops on: take its speed overall
        speed = float(distance[beam_on].sum() / duration[beam_on].sum())
    return speed


def _beam_on_time_step(laser):
    """A time step that 9 in 10 of the steps with the beam on do not exceed [s].

    None for a path on which the beam is never on.
    """
    # An imported path may be held on the GPU
    duration = np.diff(_on_cpu(laser.time))
    beam_on = (_on_cpu(laser.beam_power)[1:] > 0) & (duration > 0)
    if not np.any(beam_on):
        return None
    # Not the mean, which a few long waits would raise, and not the median,
    # which would miss a path where a fifth of the steps are long
    return float(np.percentile(duration[beam_on], 90))


def _round_down(value, digits):
    """The value rounded down to that many significant digits."""
    if not value > 0:
        return value
    digit = 10.0 ** (np.floor(np.log10(value)) - digits + 1)
    return np.floor(value / digit) * digit


def _on_cpu(values):
    """A NumPy array of values that may be a CuPy array."""
    return values.get() if _is_on_gpu(values) else np.asarray(values)


def _is_on_gpu(values):
    return type(values).__module__.startswith("cupy")
