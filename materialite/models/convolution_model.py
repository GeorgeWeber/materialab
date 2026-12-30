# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

import copy
import random
import warnings

import matplotlib.pyplot as plt
import numba
import numpy as np
import scipy
from scipy.interpolate import RegularGridInterpolator
from tqdm import trange

from materialite import Material
from materialite.models import Model
from materialite.models.discrete_gaussian import discrete_gaussian_weights
from materialite.models.memory import forget


class ConvolutionModel(Model):
    """
    Temperature model for laser scanning using the convolution method (CPU).

    Notes
    -----
    ``z_range`` sets the depth of the thermal window. Each step, heat conduction
    is solved only in a window that extends ``z_range`` voxels below the current
    layer. This is what keeps the run time down, so the window is normally
    shallower than the domain.

    - ``z_range`` is in voxels. The physical depth is ``z_range`` times the voxel
      size: the default of 30 is 150 um at a 5 um voxel. If the voxel size
      changes, scale ``z_range`` to keep the same physical depth (30 at 5 um
      becomes 60 at 2.5 um).
    - The window starts just below the current layer and extends ``z_range``
      voxels down, or to the bottom of the domain if that is closer. With the
      layer at voxel 20 and ``z_range`` = 30, the window is the 20 voxels below
      the layer. Voxels at or above the current layer are not in the window.
    - The bottom of the window reflects heat. Over a long run, heat that would
      diffuse deeper stays in the window, so the material runs warmer than it
      would with a deeper window. To see how much this matters for a result,
      repeat the run with a larger ``z_range``.
    - A warning is issued at the start of a run if the window is shallower than
      about twice the depth heat penetrates while the beam passes, because the
      reflection then affects the melt pool itself.

    Each time step first conducts the heat that is there, with a discrete
    Gaussian kernel that is exact for any step length, and then adds the heat of
    the beam for that step.

    - The heat of a step goes in at its end, with the shape of the beam, and has
      not spread when the temperature is read. The peak temperature under the
      beam therefore reads high when conduction spreads heat in one step,
      ``sqrt(2 * thermal_diffusivity * dt)``, by an amount that is not small
      beside the beam radius: about 10 % high at 0.2 of the radius, 25 % at a
      third, 60 % at a half, and 3 times at the radius. Away from the beam the
      temperature is not affected. A warning is issued above a third; a shorter
      step along the path (``laser_step_voxel_fraction`` of the LaserBeam)
      brings the peak down.
    """

    def __init__(
        self,
        auto_assign_fields=False,
        save_history=True,
        adjust_xy_radii_multiple=2,
        adjust_xy_extra_voxels=0,
        z_range=30,
        save_frequency=10,
        time_steps=10,
        initial_temperature=300,  # [K]
        thermophysical_props={
            "thermal_diffusivity": 12e-6,
            "melt_temperature": 1500,
            "volumetric_specific_heat": 678.6 * 4252,
            "power_absorptivity": 0.5,
        },
        enthalpy_props={
            "vapor_temperature": 1500,
            "heat_of_fusion": 0,
            "heat_of_vapor": 0,
            "melt_range": 0,
            "vapor_range": 0,
        },
        progress_bar=True,
    ):
        self.save_frequency = save_frequency
        self.auto_assign_fields = auto_assign_fields
        self.initial_temperature = initial_temperature  # [K]
        self.save_history = save_history
        self.time_steps = time_steps
        self.melt_temperature = thermophysical_props["melt_temperature"]  # [K]
        self.thermal_diffusivity = thermophysical_props["thermal_diffusivity"]  # [m2/s]
        self.power_absorptivity = thermophysical_props["power_absorptivity"]  # [-]
        self.volumetric_specific_heat = thermophysical_props["volumetric_specific_heat"]
        # [J/m^3/K]
        self.vapor_temperature = enthalpy_props["vapor_temperature"]
        self.heat_of_fusion = enthalpy_props["heat_of_fusion"]
        self.heat_of_vapor = enthalpy_props["heat_of_vapor"]
        self.melt_range = enthalpy_props["melt_range"]
        self.vapor_range = enthalpy_props["vapor_range"]
        self.enthalpy_method = False

        self.adjust_xy_radii_multiple = adjust_xy_radii_multiple
        self.adjust_xy_extra_voxels = adjust_xy_extra_voxels
        self.z_range = int(z_range)
        self.progress_bar = progress_bar

    def run(self, material, laser, temperature_label):
        laser = laser._with_time_steps(material)
        self._initiate_temperature_simulation(material, laser, temperature_label)
        self._initiate_enthalpy_method()
        self._save_fields()
        self._update_z_domain(laser)

        progress_range = trange if self.progress_bar else range
        if self.enthalpy_method:
            for i in progress_range(self.num_steps):
                # Check and update the z-domain details
                self._check_and_update_layer(laser)
                self._take_enthalpy_time_step(laser)
                self._update_time(laser)
                self._save_fields()
        else:
            for i in progress_range(self.num_steps):
                self._check_and_update_layer(laser)
                self._take_temperature_time_step(laser)
                self._update_time(laser)
                self._save_fields()

        new_material = self._finalize_material(material, temperature_label)

        return new_material

    def _check_and_update_layer(self, laser):
        self.current_layer = laser.get_current_beam_conditions()["layer_number"]
        if self.current_layer != self.previous_layer:
            print("\n---- New Layer ----")
            self._update_z_domain(laser)
        self.previous_layer = self.current_layer
        return None

    def _initiate_temperature_simulation(self, material, laser, temperature_label):
        # The model uses the x spacing for all three directions
        spacing = np.asarray(material.spacing, dtype=float)
        if not np.allclose(spacing, spacing[0], rtol=1e-9, atol=0.0):
            raise ValueError(
                f"The voxel spacing is {spacing.tolist()}, but this model needs cubic "
                "voxels. Use a Material with the same spacing in x, y and z."
            )

        if self.auto_assign_fields:
            material = material.create_uniform_field(
                temperature_label, self.initial_temperature
            )
        else:
            material = self.verify_material(material, [temperature_label])

        self.domain = Domain(
            material, laser, self.adjust_xy_radii_multiple, self.adjust_xy_extra_voxels
        )

        self._x, self._y, self._z, self._temperature = (
            self.domain._generate_input_fields(temperature_label)
        )

        phase_temp = np.copy(self._temperature.super_set)
        phase_temp = self._update_phase_field(
            self._temperature.super_set, self.melt_temperature
        )
        self._phase = Field(self.domain, phase_temp)
        self._has_melted = False

        self.dx = material.spacing[0]
        self.origin = material.origin
        self.voxel_volume = np.prod(material.spacing)
        self._warn_if_z_range_is_shallow(material, laser)
        self._warn_if_time_step_is_long(laser)

        self.time = 0.0
        self.previous_time = 0.0
        self.time_step = 0
        self.dt = 0

        # A laser may have been run before, so start at the beginning of its path
        laser.time_step = 0

        # Updating the z-domain details
        conditions = laser.get_current_beam_conditions()
        self.current_layer = conditions["layer_number"]
        self.previous_layer = self.current_layer

        # A short path limits this run only, not the model's setting
        self.num_steps = min(self.time_steps, laser.x_pos.size - 2)
        if self.num_steps < self.time_steps:
            print("Too many steps. Adjusting total time steps to ", self.num_steps)

        # Empty when save_history is off, so nothing from an earlier run is left
        self.temperature_history = {}
        self.phase_history = {}
        self.dt_history = {}
        self.time_history = {}

        return None

    def _initiate_enthalpy_method(self):
        if self.heat_of_fusion <= 0 and self.heat_of_vapor <= 0:
            self.enthalpy_method = False
        else:
            self.enthalpy_method = True
            if self.melt_range <= 0:
                self.melt_range = 0.1

            if self.vapor_range <= 0:
                self.vapor_range = 0.1

            if self.vapor_temperature <= self.melt_temperature:
                self.vapor_temperature = self.melt_temperature + 0.1

            self.temp_interp = np.array(
                [
                    0.0,
                    self.melt_temperature - self.melt_range,
                    self.melt_temperature,
                    self.vapor_temperature - self.vapor_range,
                    self.vapor_temperature,
                    1000000000.0,
                ]
            )

            self.enth_interp = np.array(
                [
                    self.temp_interp[0] * self.volumetric_specific_heat,
                    self.temp_interp[1] * self.volumetric_specific_heat,
                    self.temp_interp[2] * self.volumetric_specific_heat
                    + self.heat_of_fusion,
                    self.temp_interp[3] * self.volumetric_specific_heat
                    + self.heat_of_fusion,
                    self.temp_interp[4] * self.volumetric_specific_heat
                    + self.heat_of_fusion
                    + self.heat_of_vapor,
                    self.temp_interp[5] * self.volumetric_specific_heat
                    + self.heat_of_fusion
                    + self.heat_of_vapor,
                ]
            )

            # Since temperature/ phase relationship is monotonic, can interp with floor
            # Corresponds to solid, mushy, liquid, mushy/vapor, vapor, not physical
            self.phase_interp = np.array([0, 1, 2, 3, 4, 5])
            enthalpy_temp = np.interp(
                self._temperature.sub_set, self.temp_interp, self.enth_interp
            )
            self._enthalpy = Field(self.domain, enthalpy_temp)

        return None

    def _update_time(self, laser):
        laser.increment_time_step()
        self.time = laser.get_time()
        self.dt = laser.get_dt_of_step()
        self.previous_time = self.time
        self.time_step += 1

        return None

    def _conduct(self, temperature):
        """The temperature after conducting heat for the time step self.dt."""
        # The discrete Gaussian has the right variance at any time step, where a
        # sampled Gaussian spreads too little under about one voxel
        variance = (
            2 * self.thermal_diffusivity * np.round(self.dt, decimals=12) / self.dx**2
        )
        weights = discrete_gaussian_weights(variance)
        # The sides are held at the initial temperature; the top and the bottom
        # of the window reflect heat
        for axis, mode in enumerate(["constant", "constant", "reflect"]):
            temperature = scipy.ndimage.correlate1d(
                temperature,
                weights,
                axis=axis,
                mode=mode,
                cval=self.initial_temperature,
            )
        return temperature

    def _take_temperature_time_step(self, laser):

        if self.dt != 0:
            if laser.get_power() > 0.0001:
                dtemp_beam = (
                    self.dt
                    / self.volumetric_specific_heat
                    * self.power_absorptivity
                    * laser.heat_input(
                        self._x.sub_set,
                        self._y.sub_set,
                        self._z.sub_set,
                        self.voxel_volume,
                    )
                )
            else:
                dtemp_beam = 0.0

            dtemp_diffusion = self._conduct(self._temperature.sub_set)

            self._temperature.sub_set[:, :, :] = dtemp_beam + dtemp_diffusion

        self._phase.sub_set[:, :, :] = self._update_phase_field(
            self._temperature.sub_set[:, :, :], self.melt_temperature
        )

        return None

    def _take_enthalpy_time_step(self, laser):

        if self.dt != 0:
            if laser.get_power() > 0.0001:
                dtemp_beam = (
                    self.dt
                    / self.volumetric_specific_heat
                    * self.power_absorptivity
                    * laser.heat_input(
                        self._x.sub_set,
                        self._y.sub_set,
                        self._z.sub_set,
                        self.voxel_volume,
                    )
                )
            else:
                dtemp_beam = 0.0

            dtemp_diffusion = self._conduct(self._temperature.sub_set)
            dtemp_diffusion = dtemp_diffusion - self._temperature.sub_set

            dtemp = dtemp_beam + dtemp_diffusion

            self._enthalpy.sub_set[:, :, :] += dtemp * self.volumetric_specific_heat
            self._temperature.sub_set[:, :, :] = np.interp(
                self._enthalpy.sub_set[:, :, :], self.enth_interp, self.temp_interp
            )

        self._phase.sub_set[:, :, :] = self._update_enthalpy_phase_field(
            self._temperature.sub_set[:, :, :],
            self.phase_interp,
            self.temp_interp,
        )

        return None

    def _save_fields(self):
        self._has_melted |= self._temperature.original_set >= self.melt_temperature
        if self.save_history:
            if (self.time_step % self.save_frequency) == 0:
                self.temperature_history.update(
                    {self.time_step: np.copy(self._temperature.super_set)}
                )
                self.phase_history.update(
                    {self.time_step: np.copy(self._phase.super_set)}
                )
                self.dt_history.update({self.time_step: self.dt})
                self.time_history.update({self.time_step: self.time})
        return None

    def _finalize_material(self, material, temperature_label):
        material = forget(material, np.ravel(self._has_melted))
        new_material = material.create_fields(
            {"phase": self._phase.original_set.reshape(material.num_points)}
        )
        new_material = new_material.create_fields(
            {
                temperature_label: self._temperature.original_set.reshape(
                    material.num_points
                )
            }
        )

        new_material.state["temperature_history"] = self.temperature_history
        new_material.state["phase_history"] = self.phase_history
        new_material.state["dt_history"] = self.dt_history
        new_material.state["time_history"] = self.time_history

        return new_material

    @staticmethod
    @numba.jit(nopython=True)
    def _update_phase_field(temperature_field, melt_temperature):
        updated_phase_field = np.where(temperature_field < melt_temperature, 0, 1)
        return updated_phase_field

    @staticmethod
    @numba.jit(nopython=True)
    def _update_enthalpy_phase_field(temperature_field, phase_interp, temp_interp):
        updated_phase_field = np.interp(temperature_field, temp_interp, phase_interp)
        updated_phase_field = np.floor(updated_phase_field)
        return updated_phase_field

    def plot_temperature_enthalpy_relationship(self):
        if self.enthalpy_method:
            plt.plot(self.temp_interp, self.enth_interp)
            plt.xlim(0, self.vapor_temperature + self.vapor_range + 100)
            plt.ylim(0, self.enth_interp[4] * 1.2)
            plt.xlabel("Temperature (K)")
            plt.ylabel("Enthalpy")
            plt.show()
        else:
            print("Cannot plot. Enthalpy method not in use or initialized.")

        return None

    def get_material_from_snapshot(self, time_step):
        snapshot_material = Material(
            dimensions=self.domain.original_dimensions,
            origin=self.origin,
            spacing=[self.dx, self.dx, self.dx],
        )

        temperature_super_set = self.temperature_history[time_step]
        temperature_original_dimensions = temperature_super_set[self.domain.x_super_to_orig_indices[0]:self.domain.x_super_to_orig_indices[1],
                                                                self.domain.y_super_to_orig_indices[0]:self.domain.y_super_to_orig_indices[1],
                                                                :]
        snapshot_material = snapshot_material.create_fields({'temperature': np.ravel(temperature_original_dimensions)})

        phase_super_set = self.phase_history[time_step]
        phase_original_dimensions = phase_super_set[self.domain.x_super_to_orig_indices[0]:self.domain.x_super_to_orig_indices[1],
                                                    self.domain.y_super_to_orig_indices[0]:self.domain.y_super_to_orig_indices[1],
                                                    :]
        snapshot_material = snapshot_material.create_fields({'phase': np.ravel(phase_original_dimensions)})

        snapshot_material.state['time'] = self.time_history[time_step]

        return snapshot_material

    def _update_z_domain(self, laser):
        conditions = laser.get_current_beam_conditions()
        self.z_upper = int(np.round((conditions["z"] - self.origin[2]) / self.dx))
        self.z_lower = int(self.z_upper - self.z_range)
        self.domain._set_sub_z_range(self.z_lower, self.z_upper)
        self._x._update_sub_set()
        self._y._update_sub_set()
        self._z._update_sub_set()
        self._temperature._update_sub_set()
        self._phase._update_sub_set()
        if self.enthalpy_method:
            self._enthalpy._update_sub_set()

        return None

    def _warn_if_z_range_is_shallow(self, material, laser):
        dx = material.spacing[0]
        # The window is the z_range voxels below the current layer, cut off at the
        # top and at the bottom of the material. Use the highest layer in the path.
        top_layer = int(np.round((np.max(laser.z_pos) - material.origin[2]) / dx))
        if self.z_range >= top_layer:
            return None  # the window reaches the bottom of the material

        # A layer above the material leaves that much less of the window inside it
        voxels_above = max(top_layer - material.dimensions[2], 0)
        window_depth = max(self.z_range - voxels_above, 0) * dx
        beam_diameter = 2 * max(laser.beam_x_radius, laser.beam_y_radius)
        transit_time = beam_diameter / _scan_speed(laser)
        required_depth = 2 * np.sqrt(4 * self.thermal_diffusivity * transit_time)

        if window_depth < required_depth:
            suggested = int(np.ceil(required_depth / dx)) + voxels_above
            suggested = min(suggested, top_layer)
            warnings.warn(
                f"z_range={self.z_range} voxels gives a thermal window "
                f"{window_depth * 1e6:.0f} um deep, but heat penetrates about "
                f"{required_depth * 1e6:.0f} um while the beam passes. The window "
                "bottom reflects heat, so the melt pool will run hot. "
                f"Use z_range >= {suggested}.",
                UserWarning,
            )
        return None

    def _warn_if_time_step_is_long(self, laser):
        # The heat of a time step is put in at its end, with the shape of the
        # beam, and has not spread when the temperature is read. Conduction
        # spreads heat by sqrt(2 * diffusivity * dt) in a step. Where that is
        # not small beside the beam, the peak under the beam reads high
        time_step = _beam_on_time_step(laser)
        if time_step is None:
            return None
        spread = np.sqrt(2 * self.thermal_diffusivity * time_step)
        radius = min(laser.beam_x_radius, laser.beam_y_radius)
        if spread > radius / 3:
            # Rounded down, so that the time step it names does not warn
            suggested = _round_down(radius**2 / (18 * self.thermal_diffusivity), 3)
            fraction = _round_down(suggested * _scan_speed(laser) / laser.dx, 2)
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
            )
        return None


def _round_down(value, digits):
    """The value rounded down to that many significant digits."""
    if not value > 0:
        return value
    digit = 10.0 ** (np.floor(np.log10(value)) - digits + 1)
    return np.floor(value / digit) * digit


def _beam_on_time_step(laser):
    """A time step that 9 in 10 of the steps with the beam on do not exceed [s].

    None for a path on which the beam is never on.
    """
    duration = np.diff(np.asarray(laser.time))
    beam_on = (np.asarray(laser.beam_power)[1:] > 0) & (duration > 0)
    if not np.any(beam_on):
        return None
    # Not the mean, which a few long waits would raise, and not the median,
    # which would miss a path where a fifth of the steps are long
    return float(np.percentile(duration[beam_on], 90))


def _scan_speed(laser):
    """The speed of the beam along its path while it is on [m/s].

    Taken from the path itself, because an imported path need not move at the
    laser_velocity the LaserBeam was made with.
    """
    x, y, time, power = (
        np.asarray(values)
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


class Domain:
    def __init__(self, material, laser, xy_radii_multi, xy_extra_voxels):

        self.material = material
        self.original_dimensions = material.dimensions

        self._determine_xy_adjustments(material, laser, xy_radii_multi, xy_extra_voxels)

        self.super_dimensions = material.dimensions
        self.super_dimensions[0] = material.dimensions[0] + sum(
            self.x_adjustment_amount
        )
        self.super_dimensions[1] = material.dimensions[1] + sum(
            self.y_adjustment_amount
        )
        self.super_dimensions[2] = material.dimensions[2]

        self.x_super_to_orig_indices = [
            self.x_adjustment_amount[0],
            int(self.super_dimensions[0] - self.x_adjustment_amount[1]),
        ]

        self.y_super_to_orig_indices = [
            self.y_adjustment_amount[0],
            int(self.super_dimensions[1] - self.y_adjustment_amount[1]),
        ]

        self.sub_dimensions = np.copy(self.super_dimensions)

    def _generate_input_fields(self, temperature_label):
        # These should act on fields that have initial values, rather than
        # resultant fields (like phase or enthalpy). Those can be handled
        # with the field class by passing in the domain

        # the data to interpolate
        x = self.material.fields["x"].to_numpy().reshape(self.material.dimensions)
        y = self.material.fields["y"].to_numpy().reshape(self.material.dimensions)
        z = self.material.fields["z"].to_numpy().reshape(self.material.dimensions)
        temp = (
            self.material.fields[temperature_label]
            .to_numpy()
            .reshape(self.material.dimensions)
        )

        # the inputs / x, y, z positional data
        x_id = np.unique(self.material.fields["x_id"].to_numpy())
        y_id = np.unique(self.material.fields["y_id"].to_numpy())
        z_id = np.unique(self.material.fields["z_id"].to_numpy())

        x_interp = RegularGridInterpolator(
            (x_id, y_id, z_id), x, method="linear", bounds_error=False, fill_value=None
        )

        y_interp = RegularGridInterpolator(
            (x_id, y_id, z_id), y, method="linear", bounds_error=False, fill_value=None
        )

        z_interp = RegularGridInterpolator(
            (x_id, y_id, z_id), z, method="linear", bounds_error=False, fill_value=None
        )

        temp_interp = RegularGridInterpolator(
            (x_id, y_id, z_id),
            temp,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )

        x_new_id = np.concatenate(
            (
                np.arange(x_id[0] - self.x_adjustment_amount[0], x_id[0]),
                x_id,
                np.arange(x_id[-1] + 1, x_id[-1] + 1 + self.x_adjustment_amount[1]),
            ),
            axis=0,
        )

        y_new_id = np.concatenate(
            (
                np.arange(y_id[0] - self.y_adjustment_amount[0], y_id[0]),
                y_id,
                np.arange(y_id[-1] + 1, y_id[-1] + 1 + self.y_adjustment_amount[1]),
            ),
            axis=0,
        )

        z_new_id = z_id

        xv, yv, zv = np.meshgrid(x_new_id, y_new_id, z_new_id, indexing="ij")
        points = np.column_stack((xv.flatten(), yv.flatten(), zv.flatten()))

        x_new = x_interp(points).reshape(self.super_dimensions)
        y_new = y_interp(points).reshape(self.super_dimensions)
        z_new = z_interp(points).reshape(self.super_dimensions)
        temp_new = temp_interp(points).reshape(self.super_dimensions)

        x_field = Field(self, x_new)
        y_field = Field(self, y_new)
        z_field = Field(self, z_new)
        temp_field = Field(self, temp_new)

        return x_field, y_field, z_field, temp_field

    def _determine_xy_adjustments(
        self, material, laser, xy_radii_multi, xy_extra_voxels
    ):

        x = material.fields["x"].to_numpy()
        y = material.fields["y"].to_numpy()
        dx = material.spacing[0]

        x_laser_max = np.max(laser.x_pos) + laser.beam_x_radius * xy_radii_multi
        x_laser_min = np.min(laser.x_pos) - laser.beam_x_radius * xy_radii_multi

        x_max_adjustment = (
            int(np.round((x_laser_max - np.max(x)) / dx)) + xy_extra_voxels
        )
        x_min_adjustment = (
            int(np.round((np.min(x) - x_laser_min) / dx)) + xy_extra_voxels
        )

        y_laser_max = np.max(laser.y_pos) + laser.beam_y_radius * xy_radii_multi
        y_laser_min = np.min(laser.y_pos) - laser.beam_y_radius * xy_radii_multi
        y_max_adjustment = (
            int(np.round((y_laser_max - np.max(y)) / dx)) + xy_extra_voxels
        )
        y_min_adjustment = (
            int(np.round((np.min(y) - y_laser_min) / dx)) + xy_extra_voxels
        )

        # Prevents domain from shrinking (only grows)
        self.x_adjustment_amount = np.maximum([x_min_adjustment, x_max_adjustment], 0)
        self.y_adjustment_amount = np.maximum([y_min_adjustment, y_max_adjustment], 0)

        return None

    def _set_sub_z_range(self, z_lower, z_upper):

        if z_lower < 0:
            z_lower = 0

        if z_upper > self.super_dimensions[2]:
            z_upper = self.super_dimensions[2]

        # Note - this is different than how adjustment is defined
        self.z_sub_adjustment = [z_lower, z_upper]
        self.sub_dimensions[2] = z_upper - z_lower
        return None


class Field:
    # The super, sub, and original sets all share memory with one another
    # If one changes values, they all change
    def __init__(self, domain, super_set):
        self.domain = domain
        self.super_set = super_set

        # Can the original set point to the super set?
        self.original_set = self.super_set[
            self.domain.x_super_to_orig_indices[
                0
            ] : self.domain.x_super_to_orig_indices[1],
            self.domain.y_super_to_orig_indices[
                0
            ] : self.domain.y_super_to_orig_indices[1],
            :,
        ]

        self.sub_set = super_set[:, :, :]

    def _update_sub_set(self):
        # Can make happen automatically with _set_sub_z_range if make
        # circular reference
        z_lower = self.domain.z_sub_adjustment[0]
        z_upper = self.domain.z_sub_adjustment[1]
        self.sub_set = self.super_set[:, :, z_lower:z_upper]
        return None

    def return_save_array(self):
        return None


class LaserBeam:
    def __init__(
        self,
        material,
        beam_x_radius=10.0e-6,
        beam_y_radius=10.0e-6,
        beam_z_radius=10.0e-6,
        laser_power=50,
        laser_velocity=1.0,
        hatch_spacing=10.0,  # [Voxels]
        layer_thickness=5,  # [Voxels]
        num_layers=1,
        z_start=35,  # [Voxels]
        rotation_angle_increment=90.0 * np.pi / 180,
        first_rotation_angle=0.0,
        scan_strategy="serpentine",
        scan_offset_start=-5,  # [Voxels]
        scan_offset_end=0,  # [Voxels]
        hatch_offset_start=5,  # [Voxels]
        hatch_offset_end=-5,  # [Voxels]
        pore_prob=0.000,
        dist_type="normal",
        mu=4.0,  # Voxels
        sigma=1.0,  # Voxels
        T_ref=300,  # Kelvin
        time_between_scans=0.01,
        time_between_layers=0.0,
        laser_step_voxel_fraction=0.9, #fraction of material spacing to step each laser position
        minimum_time_step=20e-6,
    ):
        self.beam_x_radius = beam_x_radius
        self.beam_y_radius = beam_y_radius
        self.beam_z_radius = beam_z_radius
        self.laser_power = laser_power
        self.laser_velocity = laser_velocity
        self.layer_thickness = layer_thickness
        self.hatch_spacing = hatch_spacing

        self.num_layers = num_layers
        self.z_start = z_start
        self.rotation_angle_increment = rotation_angle_increment
        self.first_rotation_angle = first_rotation_angle
        self.scan_strategy = scan_strategy

        self.scan_offset_start = scan_offset_start
        self.scan_offset_end = scan_offset_end
        self.hatch_offset_start = hatch_offset_start
        self.hatch_offset_end = hatch_offset_end

        self.pore_prob = pore_prob
        self.dist_type = dist_type
        self.mu = mu
        self.sigma = sigma

        self.T_ref = T_ref

        self.time_between_scans = time_between_scans
        self.time_between_layers = time_between_layers
        if laser_step_voxel_fraction>1:
            print("Warning: laser step too coarse. Resetting laser_step_voxel_fraction to 0.9")
            laser_step_voxel_fraction = 0.9
        self.laser_step_voxel_fraction = laser_step_voxel_fraction
        self.minimum_time_step = minimum_time_step

        self.dx = material.spacing[0]
        self.origin = material.origin
        self.x_voxels = material.dimensions[0]
        self.y_voxels = material.dimensions[1]
        self.z_voxels = material.dimensions[2]

        self.voxel_velocity = self.laser_velocity / self.dx

        self.dt = self.dx / self.laser_velocity * self.laser_step_voxel_fraction
        # self.dt_between_lines = self.dt * 0
        self.dt_between_lines = 0.5 * self.dx * self.hatch_spacing / self.laser_velocity
        self.dt_short = self.dt_between_lines

        self.time_step = 0
        self.dt_step = None

        self.goldak_prefactor = (
            6
            * np.sqrt(3)
            / (
                np.pi
                * np.sqrt(np.pi)
                * self.beam_x_radius
                * self.beam_y_radius
                * self.beam_z_radius
            )
        )

    def create_build_path(self, material, adjust_domain=False, domain_epsilon=0.0):
        build = Build(self.dx)
        time_start_i = 0.0  # track start time for each layer

        for i in range(self.num_layers):
            # height and rotation angle of current layer
            z_layer_i = i * self.layer_thickness + self.z_start
            rotation_angle_i = (
                i * self.rotation_angle_increment + self.first_rotation_angle
            )

            # Create Layer instance (will contain a list of scans and
            # transitions between the scans that comprise the layer)
            layer_i = AutoLayer(
                self.x_voxels,
                self.y_voxels,
                z_layer_i,
                time_start_i,
                self.scan_strategy,
                self.hatch_spacing,
                self.laser_power,
                self.voxel_velocity,
                rotation_angle_i,
                self.dt,
                self.T_ref,
            )

            # Add scans to layer based on scan parameters
            layer_i.auto_generate_scans(
                self.scan_offset_start,
                self.scan_offset_end,
                self.hatch_offset_start,
                self.hatch_offset_end,
                self.dt_short,
            )
            layer_i.insert_transitions(self.T_ref)  # moving laser between scans
            time_start_i = layer_i.time_end

            # Add layer to Build instance
            build.add_layer_to_build(layer_i)

        build.keyhole_porosity(self.pore_prob, self.dist_type, self.mu, self.sigma)

        # Get points for directing beam around
        x_pos, y_pos, z_pos, time, beam_power, scan_number, layer_number = (
            build.get_all_real_path_points()
        )

        self.x_pos = x_pos
        self.y_pos = y_pos
        self.z_pos = z_pos
        self.time = time
        self.beam_power = beam_power
        self.scan_number = scan_number
        self.layer_number = layer_number
        self.dt_step = None

        if adjust_domain:
            # The path is still measured from the laser's own corner, so put the
            # material there too while trimming the path to it
            local = Material(
                material.dimensions,
                origin=material.origin - self.origin,
                spacing=material.spacing,
            )
            self.adjust_beam_pathing_to_domain(local, domain_epsilon)

        self.x_pos = self.x_pos + self.origin[0]
        self.y_pos = self.y_pos + self.origin[1]
        self.z_pos = self.z_pos + self.origin[2]

    def adjust_beam_pathing_to_domain(self, material, domain_epsilon=0.0):
        dt = np.copy(self.dt)

        # Mask of all of the steps outside in x or y
        mask = (
            (self.x_pos <= (np.max(material.extract("x"))) + domain_epsilon)
            * (self.y_pos <= (np.max(material.extract("y"))) + domain_epsilon)
            * (self.x_pos >= (np.min(material.extract("x"))) - domain_epsilon)
            * (self.y_pos >= (np.min(material.extract("y"))) - domain_epsilon)
        ) * self.beam_power != 0

        x_adjust = np.copy(self.x_pos[mask])
        y_adjust = np.copy(self.y_pos[mask])
        z_adjust = np.copy(self.z_pos[mask])
        scan_adjust = np.copy(self.scan_number[mask])
        layer_adjust = np.copy(self.layer_number[mask])
        power_adjust = np.copy(self.beam_power[mask])

        power_new = []
        x_new = []
        y_new = []
        z_new = []
        layer_new = []
        scan_new = []
        time_step_new = []

        scan_list = np.unique(scan_adjust)

        time_between_tracks = self.time_between_scans
        extra_scan_steps = int(np.round(time_between_tracks / self.minimum_time_step))

        time_between_layers = self.time_between_layers
        extra_layer_steps = int(np.round(time_between_layers / self.minimum_time_step))

        for i in range(scan_list.size):

            # go down scan list and pull off each one
            x_scan = x_adjust[np.where(scan_adjust == scan_list[i])]
            y_scan = y_adjust[np.where(scan_adjust == scan_list[i])]
            z_scan = z_adjust[np.where(scan_adjust == scan_list[i])]
            power_scan = power_adjust[np.where(scan_adjust == scan_list[i])]
            layer_scan = layer_adjust[np.where(scan_adjust == scan_list[i])]
            time_step_scan = np.ones(x_scan.size) * dt

            x_between_scans = np.ones(extra_scan_steps) * x_scan[-1]
            y_between_scans = np.ones(extra_scan_steps) * y_scan[-1]
            z_between_scans = np.ones(extra_scan_steps) * z_scan[-1]
            power_between_scans = np.ones(extra_scan_steps) * 0.0
            layer_between_scans = np.ones(extra_scan_steps) * layer_scan[-1]
            time_step_between_scans = np.ones(extra_scan_steps) * self.minimum_time_step

            x_between_layers = np.ones(extra_layer_steps) * x_scan[-1]
            y_between_layers = np.ones(extra_layer_steps) * y_scan[-1]
            z_between_layers = np.ones(extra_layer_steps) * z_scan[-1]
            power_between_layers = np.ones(extra_layer_steps) * 0.0
            layer_between_layers = np.ones(extra_layer_steps) * layer_scan[-1]
            time_step_between_layers = (
                np.ones(extra_layer_steps) * self.minimum_time_step
            )

            next_point = np.max(np.where(scan_adjust == scan_list[i])) + 1
            if (next_point < layer_adjust.size) and (
                layer_adjust[next_point] != layer_scan[0]
            ):
                x_combined = np.concatenate((x_scan, x_between_scans, x_between_layers))
                y_combined = np.concatenate((y_scan, y_between_scans, y_between_layers))
                z_combined = np.concatenate((z_scan, z_between_scans, z_between_layers))
                power_combined = np.concatenate(
                    (power_scan, power_between_scans, power_between_layers)
                )
                layer_combined = np.concatenate(
                    (layer_scan, layer_between_scans, layer_between_layers)
                )
                time_step_combined = np.concatenate(
                    (time_step_scan, time_step_between_scans, time_step_between_layers)
                )
            else:
                x_combined = np.concatenate((x_scan, x_between_scans))
                y_combined = np.concatenate((y_scan, y_between_scans))
                z_combined = np.concatenate((z_scan, z_between_scans))
                power_combined = np.concatenate((power_scan, power_between_scans))
                layer_combined = np.concatenate((layer_scan, layer_between_scans))
                time_step_combined = np.concatenate(
                    (time_step_scan, time_step_between_scans)
                )

            x_new = np.append(x_new, x_combined)
            y_new = np.append(y_new, y_combined)
            z_new = np.append(z_new, z_combined)
            power_new = np.append(power_new, power_combined)
            layer_new = np.append(layer_new, layer_combined)
            time_step_new = np.append(time_step_new, time_step_combined)

            scan_tmp = np.zeros(x_combined.size) + scan_list[i]
            scan_new = np.append(scan_new, scan_tmp)

        self.x_pos = x_new
        self.y_pos = y_new
        self.z_pos = z_new
        self.time = np.cumsum(time_step_new)
        self.dt_step = time_step_new
        self.beam_power = power_new
        self.scan_number = scan_new
        self.layer_number = layer_new

        return None

    def _with_time_steps(self, material):
        """The path as a model runs it, with the time spent at each point.

        Trimming a path to the material works these out. For a path that was not
        trimmed, return a copy that keeps every point where the laser is on and
        waits between scans and layers in the same way. The path itself is left
        as it was built.
        """
        if self.dt_step is not None:
            return self
        timed = copy.copy(self)
        timed.adjust_beam_pathing_to_domain(material, np.inf)
        return timed

    def plot_beam_path(self):
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.plot(
            [0, self.x_voxels, self.x_voxels, 0, 0],
            [0, 0, self.y_voxels, self.y_voxels, 0],
            "k-",
            linewidth=5,
        )
        x_points = (self.x_pos - self.origin[0]) / self.dx
        y_points = (self.y_pos - self.origin[1]) / self.dx
        plt.plot(x_points, y_points, "ro")
        plt.plot(x_points, y_points, "b--")
        ax.set_aspect(1.0)
        plt.show()

    def get_current_beam_conditions(self):
        conditions = {
            "x": self.x_pos[self.time_step],
            "y": self.y_pos[self.time_step],
            "z": self.z_pos[self.time_step],
            "time": self.time[self.time_step],
            "beam_power": self.beam_power[self.time_step],
            "scan_number": self.scan_number[self.time_step],
            "layer_number": self.layer_number[self.time_step],
        }

        return conditions

    def get_time(self):
        return self.time[self.time_step]

    def get_power(self):
        return self.beam_power[self.time_step]

    def get_dt_of_step(self):
        return self.dt_step[self.time_step]

    def increment_time_step(self):
        self.time_step += 1

    def distance_to_beam(self, x, y, z):
        return np.sqrt(
            (x - self.x_pos[self.time_step]) ** 2
            + (y - self.y_pos[self.time_step]) ** 2
            + (z - self.z_pos[self.time_step]) ** 2
        )

    def _gaussian_beam(self, x, y, z):
        # x, y and z are a regular 3D grid: x changes only along the first axis, y
        # along the second and z along the third. Each term is worked out along
        # its own axis and the sum fills the grid, which takes far fewer passes
        # over the grid than working out every term at every point
        x_offset = x[:, :1, :1] - self.x_pos[self.time_step]
        y_offset = y[:1, :, :1] - self.y_pos[self.time_step]
        z_offset = z[:1, :1, :] - self.z_pos[self.time_step]
        return np.exp(
            -2 * x_offset**2 / self.beam_x_radius**2
            + -2 * y_offset**2 / self.beam_y_radius**2
            + -2 * z_offset**2 / self.beam_z_radius**2
        )

    def heat_input(self, x, y, z, voxel_volume=None):
        """The heat the beam puts into each point of a grid [W/m^3].

        x, y and z must be the coordinates of a regular 3D grid, as np.meshgrid
        gives with indexing="ij": three arrays of one shape, where x changes only
        along the first axis, y along the second and z along the third. The beam
        is worked out along each axis on its own, so a grid in another axis order
        gives a wrong result, and 1D lists of points are not accepted.
        """
        # The volume of one point of the grid that x, y and z belong to. The
        # spacing the laser was built with is only right for that grid.
        if voxel_volume is None:
            voxel_volume = self.dx**3
        q_beam = self.goldak_prefactor * self._gaussian_beam(x, y, z)
        normalization_coeff = np.sum(q_beam * voxel_volume)
        if normalization_coeff == 0:
            q_beam = 0
        else:
            q_beam = q_beam * self.beam_power[self.time_step] / normalization_coeff
        return q_beam

    def plot_1d_beam_shape(self, direction="x"):
        if direction == "x":
            x = np.linspace(-self.beam_x_radius * 3, self.beam_x_radius * 3, 200)
            p = np.exp(-2 * ((x - 0) ** 2) / self.beam_x_radius**2)
            plt.plot(x * 1e6, p)
            plt.xlabel("X-Position (µm)")
            plt.ylabel("Normalized Beam Power")
            plt.show()

        elif direction == "y":
            y = np.linspace(-self.beam_x_radius * 3, self.beam_y_radius * 3, 200)
            p = np.exp(-2 * ((y - 0) ** 2) / self.beam_y_radius**2)
            plt.plot(y * 1e6, p)
            plt.xlabel("Y-Position (µm)")
            plt.ylabel("Normalized Beam Power")
            plt.show()

        elif direction == "z":
            z = np.linspace(0, self.beam_z_radius * 3, 200)
            p = np.exp(-2 * ((z - 0) ** 2) / self.beam_z_radius**2)
            plt.plot(z * 1e6, p)
            plt.xlabel("Z-Position (µm)")
            plt.ylabel("Normalized Beam Power")
            plt.show()

    def import_beam_path(self, x, y, z, time, power, scan, layer):
        "Not going to do any sanitization; user beware"
        arrays = [x, y, z, time, power, scan, layer]
        first_shape = arrays[0].shape
        if np.all([arr.shape == first_shape for arr in arrays]):
            if np.all(np.diff(time) >= 0):
                self.x_pos = x
                self.y_pos = y
                self.z_pos = z
                self.time = time
                self.dt_step = np.diff(time, prepend=0.0)
                self.beam_power = power
                self.scan_number = scan
                self.layer_number = layer
            else:
                print("Time does not advance monotonically")

        else:
            print("Array size mismatch")

        return None


class Build:
    def __init__(self, voxel_spacing):
        self.voxel_spacing = voxel_spacing

        self.total_time = 0.0
        self.layer_list = []

    def write_to_spparks_path_file(
        self,
        fname,
        fmt=["%g", "%g", "%g", "%g", "%g", "%.0f", "%g", "%g"],
        num_keyhole_pores=0,
        **kwargs,
    ):
        all_data = []
        for layer in self.layer_list:
            for scan in layer.scan_list:
                scan_data = [
                    scan.x_points,
                    scan.y_points,
                    scan.z_points,
                    scan.power_points,
                    scan.velocity_points,
                    scan.time_points,
                    scan.temperature_points,
                    scan.keyhole_points,
                ]
                all_data.append(scan_data)

        data_to_write = np.concatenate(all_data, axis=1).T
        data_to_write[:, 4] = self._convert_velocity_to_real_units(data_to_write[:, 4])
        data_to_write[:, 5] = self._convert_time_to_nanoseconds(data_to_write[:, 5])

        if num_keyhole_pores > 0:
            all_points = np.arange(len(data_to_write))
            x_bounds = kwargs.get("x_bounds", None)
            y_bounds = kwargs.get("y_bounds", None)
            z_bounds = kwargs.get("z_bounds", None)
            keyhole_radius = kwargs.get("keyhole_radius", None)
            region_idx = self._get_points_in_region(
                data_to_write[:, 0],
                data_to_write[:, 1],
                data_to_write[:, 2],
                x_bounds,
                y_bounds,
                z_bounds,
            )
            allowed_points = all_points[region_idx]
            keyhole_points = random.sample(list(allowed_points), num_keyhole_pores)
            data_to_write[keyhole_points, -1] = keyhole_radius

        np.savetxt(fname, data_to_write, fmt=fmt, delimiter=",")

    def get_all_real_path_points(self):
        scan_count = 0
        layer_count = 0

        all_data = []
        for layer in self.layer_list:
            for scan in layer.scan_list:
                scan_track = np.zeros(scan.x_points.size) + scan_count
                layer_track = np.zeros(scan.x_points.size) + layer_count

                scan_data = [
                    scan.x_points,
                    scan.y_points,
                    scan.z_points,
                    scan.time_points,
                    scan.power_points,
                    scan_track,
                    layer_track,
                ]
                all_data.append(scan_data)

                scan_count += 1

            layer_count += 1

        all_data = np.concatenate(all_data, axis=1).T
        x = all_data[:, 0] * self.voxel_spacing
        y = all_data[:, 1] * self.voxel_spacing
        z = all_data[:, 2] * self.voxel_spacing
        time = all_data[:, 3]
        power = all_data[:, 4]
        scan_number = all_data[:, 5]
        layer_number = all_data[:, 6]
        return x, y, z, time, power, scan_number, layer_number

    def get_layer_real_path_points(self, layer_number):
        layer_data = []
        for scan in self.layer_list[layer_number].scan_list:
            scan_data = [
                scan.x_points,
                scan.y_points,
                scan.z_points,
                scan.time_points,
                scan.power_points,
            ]
            layer_data.append(scan_data)

        layer_data = np.concatenate(layer_data, axis=1).T
        x = layer_data[:, 0] * self.voxel_spacing
        y = layer_data[:, 1] * self.voxel_spacing
        z = layer_data[:, 2] * self.voxel_spacing
        time = layer_data[:, 3]
        power = layer_data[:, 4]
        return x, y, z, time, power

    def add_layer_to_build(self, layer):
        self.layer_list.append(layer)
        self.total_time = layer.time_end

    def keyhole_porosity(self, pore_prob, dist_type, *args, **kwargs):
        for layer in self.layer_list:
            for scan in layer.scan_list:
                scan.insert_keyhole_porosity(pore_prob, dist_type, *args, **kwargs)

    def get_number_of_points_in_region(self, x_bounds, y_bounds, z_bounds):
        num_points = 0
        for layer in self.layer_list:
            for scan in layer.scan_list:
                z_check = scan.z_points[0]
                if np.logical_or(z_check < z_bounds[0], z_check > z_bounds[1]):
                    continue
                scan_points, _ = scan.get_points_in_region(x_bounds, y_bounds)
                num_points = num_points + scan_points
        return num_points

    def _convert_velocity_to_real_units(self, data):
        real_velocity_flag = data >= 0
        data[real_velocity_flag] = data[real_velocity_flag] * self.voxel_spacing
        return data

    @staticmethod
    def _get_points_in_region(
        x_points, y_points, z_points, x_bounds, y_bounds, z_bounds
    ):
        region_idx_x = Build._get_region_indices(x_points, x_bounds)
        region_idx_y = Build._get_region_indices(y_points, y_bounds)
        region_idx_z = Build._get_region_indices(z_points, z_bounds)
        region_idx_xy = np.logical_and(region_idx_x, region_idx_y)
        region_idx = np.logical_and(region_idx_xy, region_idx_z)
        return region_idx

    @staticmethod
    def _get_region_indices(points, bounds):
        if bounds is not None:
            return np.logical_and(points >= bounds[0], points <= bounds[1])
        else:
            return np.ones(len(points), dtype=bool)

    @staticmethod
    def _convert_time_to_nanoseconds(data):
        data = data * 10**9
        return data


class Layer:
    def __init__(self, x_size, y_size, z, time_start):
        self.x_size = x_size
        self.y_size = y_size
        self.z = z
        self.time_start = time_start
        self.time_end = time_start

        self.scan_list = []

    def insert_transitions(self, reference_temperature):
        idx = 1
        scan_list_tmp = self.scan_list.copy()
        for scan_end, scan_start in zip(scan_list_tmp[:-1], scan_list_tmp[1:]):
            x = scan_start.x_points[0]
            y = scan_start.y_points[0]
            z = scan_start.z_points[0]
            v = scan_start.velocity_points[0]
            t = scan_end.time_points[-1]
            rotation_angle = scan_start.rotation_angle
            transition = Transition(
                x, y, z, v, t, reference_temperature, rotation_angle
            )
            self.scan_list.insert(idx, transition)
            idx = idx + 2

        first_scan = self.scan_list[0]
        x_start = first_scan.x_points[0]
        y_start = first_scan.y_points[0]
        velocity_start = first_scan.velocity_points[0]
        rotation_angle_start = first_scan.rotation_angle
        transition_start = Transition(
            x_start,
            y_start,
            self.z,
            velocity_start,
            self.time_start,
            reference_temperature,
            rotation_angle_start,
        )
        self.scan_list.insert(0, transition_start)

    def add_scan_to_layer(self, scan):
        self.scan_list.append(scan)
        self.time_end = scan.time_points[-1]


class AutoLayer(Layer):
    def __init__(
        self,
        x_size,
        y_size,
        z,
        time_start,
        path_type,
        hatch_spacing,
        laser_power,
        velocity,
        rotation_angle,
        time_step,
        reference_temperature,
    ):
        super().__init__(x_size, y_size, z, time_start)
        self.path_type = path_type
        self.hatch_spacing = hatch_spacing
        self.laser_power = laser_power
        self.velocity = velocity
        self.rotation_angle = rotation_angle
        self.reference_temperature = reference_temperature
        self._time_step = time_step

        self._quadrant = None
        self._num_scans = None
        self._rotation_matrix_passive = None
        self._build_rotation_matrices()

    def auto_generate_scans(
        self,
        offset_start,
        offset_end,
        hatch_offset_start,
        hatch_offset_end,
        time_offset,
        *args,
        **kwargs,
    ):
        (
            x_points_rotated,
            y_points_rotated,
            rotation_angle_list,
            scan_length,
        ) = self._get_rotated_scan_points(
            offset_start, offset_end, hatch_offset_start, hatch_offset_end
        )
        total_time = self.time_start + time_offset

        for x_start, y_start, rotation_angle in zip(
            x_points_rotated, y_points_rotated, rotation_angle_list
        ):
            scan = LaserScan(
                self.velocity,
                self.laser_power,
                self._time_step,
                scan_length,
                rotation_angle,
                self.reference_temperature,
            )
            scan.generate_path_points(
                x_start, y_start, self.z, total_time, xy_coord_type="local"
            )
            scan.generate_power_and_velocity_points(*args, **kwargs)
            self.add_scan_to_layer(scan)
            total_time = scan.time_points[-1] + time_offset

    def _get_rotated_scan_points(
        self, offset_start, offset_end, hatch_offset_start, hatch_offset_end
    ):
        corners = self._domain_corners()
        scan_start_corner_rotated = self._passive_rotation(corners[self._quadrant])
        scan_end_corner_rotated = self._passive_rotation(
            corners[(self._quadrant + 2) % 4]
        )
        start_corner_rotated = self._passive_rotation(corners[self._start_corner])
        end_corner_rotated = self._passive_rotation(corners[self._end_corner])
        layer_bounds = [
            start_corner_rotated[1] + hatch_offset_start,
            end_corner_rotated[1] + hatch_offset_end,
        ]
        scan_bounds = [
            scan_start_corner_rotated[0] - offset_start,
            scan_end_corner_rotated[0] + offset_start,
        ]
        layer_length = layer_bounds[1] - layer_bounds[0]
        scan_length = scan_bounds[1] - scan_bounds[0] + offset_end
        self._num_scans = int(np.ceil(layer_length / self.hatch_spacing) + 1)
        x_points_rotated = (scan_start_corner_rotated[0] - offset_start) * np.ones(
            (self._num_scans,)
        )
        y_points_rotated = (
            np.arange(self._num_scans) * self.hatch_spacing + layer_bounds[0]
        )
        rotation_angle_list = self.rotation_angle * np.ones((self._num_scans,))
        if self.path_type == "serpentine":
            ref_corner_serpentine = corners[(self._quadrant + 2) % 4]
            x_points_rotated[1::2] = (
                -self._passive_rotation(ref_corner_serpentine)[0] - offset_start
            )
            y_points_rotated[1::2] = -y_points_rotated[1::2]
            rotation_angle_list[1::2] = rotation_angle_list[1::2] + np.pi
        return x_points_rotated, y_points_rotated, rotation_angle_list, scan_length

    def _domain_corners(self):
        corners = {}
        corners[0] = [0, 0]
        corners[1] = [self.x_size, 0]
        corners[2] = [self.x_size, self.y_size]
        corners[3] = [0, self.y_size]
        return corners

    def _passive_rotation(self, points_to_rotate):
        return np.matmul(self._rotation_matrix_passive, points_to_rotate)

    def _build_rotation_matrices(self):
        c = np.cos(self.rotation_angle)
        s = np.sin(self.rotation_angle)
        tol = 1.0e-10
        if np.abs(c) < tol:
            c = 0.0
        if np.abs(s) < tol:
            s = 0.0
        if c > 0 and s >= 0:
            self._quadrant = 0
        elif c <= 0 and s > 0:
            self._quadrant = 1
        elif c < 0 and s <= 0:
            self._quadrant = 2
        else:
            self._quadrant = 3
        self._start_corner = (self._quadrant + 1) % 4
        self._end_corner = (self._quadrant + 3) % 4
        self._rotation_matrix_passive = np.array([[c, s], [-s, c]])


class LaserScan:
    def __init__(
        self,
        velocity,
        laser_power,
        time_step,
        distance,
        rotation_angle,
        reference_temperature,
    ):
        self._velocity = velocity
        self._laser_power = laser_power
        self._time_step = time_step
        self._distance = distance
        self.rotation_angle = rotation_angle

        self._path_step = time_step * velocity
        self.x_points = None
        self.y_points = None
        self.z_points = None
        self.power_points = None
        self.velocity_points = None
        self.time_points = None
        self.num_points = int(np.ceil(distance / self._path_step) + 1)
        self.keyhole_points = np.zeros(self.num_points)
        self.temperature_points = reference_temperature * np.ones(self.num_points)

    def generate_path_points(
        self, x_start, y_start, z, time_start, xy_coord_type="global"
    ):
        # As many points as num_points, so every array of the line has the same length
        path_points = np.arange(self.num_points) * self._path_step
        self._rotate_and_shift_path_points(path_points, x_start, y_start, xy_coord_type)
        self._generate_time_points(time_start)
        self.z_points = z * np.ones((self.num_points,))

    def generate_power_and_velocity_points(self, power_flag=None, *args, **kwargs):
        # if power_flag == "matern":
        #     sigma = kwargs.get("sigma")
        #     l = kwargs.get("l")
        #     distance = kwargs.get("voxel_spacing") * self._distance
        #     nu = kwargs.get("nu", 1.5)
        #     kernel = sigma**2 * Matern(length_scale=l, nu=nu)
        #     gp = GaussianProcessRegressor(kernel)
        #     x = np.linspace(0, distance, self.num_points).reshape(-1, 1)
        #     power_fluctuations = np.squeeze(gp.sample_y(x, n_samples=1))
        #     self.power_points = self._laser_power * (1 + power_fluctuations)
        # else:
        self.power_points = self._laser_power * np.ones((self.num_points,))
        self.velocity_points = self._velocity * np.ones((self.num_points,))

    def insert_keyhole_porosity(
        self,
        pore_prob,
        dist_type,
        *args,
        x_bounds=None,
        y_bounds=None,
        z_bounds=None,
        **kwargs,
    ):
        if z_bounds is not None:
            if np.logical_or(
                self.z_points[0] < z_bounds[0], self.z_points[0] > z_bounds[1]
            ):
                return
        num_eligible_points, eligible_idx = self.get_points_in_region(
            x_bounds, y_bounds
        )
        rng = np.random.default_rng()
        if dist_type == "normal":
            pore_dist = rng.normal
        pore_check = np.ones((self.num_points,))
        pore_check[eligible_idx] = rng.random(num_eligible_points)
        pore_idx = np.nonzero(pore_check < pore_prob)[0]
        num_pores = len(pore_idx)
        if num_pores > 0:
            pore_sizes = np.array([pore_dist(*args, size=num_pores)])
            pore_sizes = np.reshape(pore_sizes, (np.size(pore_sizes),))
            pore_sizes[pore_sizes < 0] = 0
            self.keyhole_points[pore_idx] = pore_sizes

    def get_points_in_region(self, x_bounds, y_bounds):
        if x_bounds is not None:
            region_idx_x = np.logical_and(
                self.x_points >= x_bounds[0], self.x_points <= x_bounds[1]
            )
        else:
            region_idx_x = np.ones((self.num_points), dtype=bool)
        if y_bounds is not None:
            region_idx_y = np.logical_and(
                self.y_points >= y_bounds[0], self.y_points <= y_bounds[1]
            )
        else:
            region_idx_y = np.ones((self.num_points), dtype=bool)
        region_idx = np.logical_and(region_idx_x, region_idx_y)
        num_region_points = len(np.nonzero(region_idx)[0])
        return num_region_points, region_idx

    def _rotate_and_shift_path_points(
        self, path_points, x_start, y_start, xy_coord_type
    ):
        c = np.cos(self.rotation_angle)
        s = np.sin(self.rotation_angle)
        tol = 1.0e-10
        if np.abs(c) < tol:
            c = 0.0
        if np.abs(s) < tol:
            s = 0.0
        if xy_coord_type == "local":
            self.x_points = c * path_points + c * x_start - s * y_start
            self.y_points = s * path_points + s * x_start + c * y_start
        else:
            self.x_points = c * path_points + x_start
            self.y_points = s * path_points + y_start
        max_x_jump = np.max(self.x_points[1:] - self.x_points[:-1])
        max_y_jump = np.max(self.y_points[1:] - self.y_points[:-1])
        if max_x_jump > 1 or max_y_jump > 1:
            raise ValueError(
                "Reduce time step: laser jumps >1 voxel in one step! "
                f"global x-direction jump = {max_x_jump}, "
                f"global y-direction jump = {max_y_jump}, "
                f"time step = {self._time_step}"
            )

    def _generate_time_points(self, time_start):
        time_stop = time_start + (self.num_points - 1) * self._time_step
        self.time_points = np.linspace(time_start, time_stop, self.num_points)


class Transition:
    def __init__(self, x, y, z, velocity, t, reference_temperature, rotation_angle):
        c = np.cos(rotation_angle)
        if np.abs(c) < 1e-10:
            c = 0.0
        s = np.sin(rotation_angle)
        if np.abs(s) < 1e-10:
            s = 0.0

        self.x_points = np.array([x, x]) - c * 0.02
        self.y_points = np.array([y, y]) - s * 0.02
        self.z_points = np.array([z, z])
        self.time_points = np.array([t, t])
        self.power_points = np.array([0.0, 0.0])
        self.velocity_points = np.array([-1.0, velocity])
        self.keyhole_points = np.array([0.0, 0.0])
        self.temperature_points = np.array(
            [reference_temperature, reference_temperature]
        )

    def insert_keyhole_porosity(self, *args, **kwargs):
        pass

    def get_points_in_region(self, x_bounds, y_bounds):
        return 0, np.array([False, False])
