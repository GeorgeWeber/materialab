# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

import warnings

import numpy as np
from numba import njit
from tqdm import trange

from scipy.spatial import KDTree

from materialite import Material
from materialite.models import Model
from materialite.models.laser_path import LaserPath
from materialite.models.memory import forget
from materialite.tensor import Scalar, Vector


@njit
def _potts_monte_carlo_flips(
    grain_ids, voxel_status, neighbors, mobility_values, selected_voxels
):
    for voxel_idx in selected_voxels:
        # Skip if voxel is not solid
        if voxel_status[voxel_idx] != 3:
            continue

        neighbor_list = neighbors[voxel_idx]
        valid_neighbors = neighbor_list[neighbor_list != -1]
        # Liquid and mushy neighbors still hold their pre-melt grain ids
        valid_neighbors = valid_neighbors[voxel_status[valid_neighbors] == 3]

        if len(valid_neighbors) == 0:
            continue

        selected_neighbor = valid_neighbors[np.random.randint(0, len(valid_neighbors))]
        proposed_grain_id = grain_ids[selected_neighbor]

        current_grain_id = grain_ids[voxel_idx]
        if proposed_grain_id == current_grain_id:
            continue

        # Do flip attempt
        current_energy = 0
        for neighbor_idx in valid_neighbors:
            if grain_ids[neighbor_idx] != current_grain_id:
                current_energy += 1

        new_energy = 0
        for neighbor_idx in valid_neighbors:
            if grain_ids[neighbor_idx] != proposed_grain_id:
                new_energy += 1

        delta_energy = new_energy - current_energy

        if delta_energy > 0:
            continue
        else:
            if np.random.rand() < mobility_values[voxel_idx]:
                grain_ids[voxel_idx] = proposed_grain_id
    return grain_ids


class RosenthalSolidificationModel(Model):
    """
    Temperature history model using the Rosenthal analytical solution.

    This model simulates the temperature evolution in a material during a moving
    heat source process (e.g., welding, laser scanning) using the Rosenthal
    equation for a point heat source. The model computes temperature fields at
    discrete time steps as a laser moves through the material domain.

    The Rosenthal equation provides an analytical solution for the temperature
    field around a moving point heat source in a semi-infinite medium, accounting
    for heat conduction and the velocity of the heat source.

    Parameters
    ----------
    laser_path : LaserPath
        LaserPath object defining the laser scanning trajectory. The path determines
        the laser position, velocity, and power at each time step during the simulation.
    initial_temperature : float, default 300
        Base temperature of the material in Kelvin.
    thermophysical_properties : dict, optional
        Dictionary containing material thermal properties with the following keys:

        - "conductivity" (float, default 10.0): Thermal conductivity in W/(m·K)
        - "diffusivity" (float, default 5.0e-6): Thermal diffusivity in m²/s
        - "absorptivity" (float, default 0.5): Laser absorption coefficient (0-1)
        - "melt_temperature" (float, default 1500.0): Melting temperature in K
    solidification_properties : dict, optional
        Dictionary containing solidification kinetics parameters with the following keys:

        - "prefactor" (float, default 1.0e-5): Prefactor for capture distance calculation
        - "exponent" (float, default 2.0): Exponent for undercooling dependence in
          capture distance calculation

        The growth speed in m/s is prefactor * undercooling**exponent, for voxels
        of any size and shape. The rate of grain coarsening still assumes voxels
        of 5 micrometers.
    potts_properties : dict, optional
        Dictionary containing Potts model parameters for grain coarsening with the
        following keys:

        - "Q" (float, default 285000): Activation energy for grain boundary mobility
        - "K_0" (float, default 0.2994): Reference mobility constant
        - "K_MC" (float, default 0.27695): Monte Carlo mobility constant

        With these defaults and points 5 um apart coarsening is nearly off: a solid
        voxel gets about 5 flip attempts per second at the melt temperature (one
        Monte Carlo sweep takes 0.19 s), and fewer where it is colder, so a scan that
        lasts milliseconds changes few voxels. A lower Q or a higher K_0 gives more,
        and so does a finer Material: the attempts go with one over the square of
        its spacing, so points 10 um apart get about 1.3 per second and points
        2.5 um apart about 21.

        In the metal, grains grow as size**2 = size_0**2 + K_0 * exp(-Q / (R * T)) *
        time. K_MC is the same constant for the Potts model, in voxels squared per
        sweep. It depends on how grain size is measured, so it has to be for the same
        measure as K_0. The defaults are meant for the cube root of the mean grain
        volume. That is a choice, because K_0 has no known source. With a K_0 for the
        mean intercept use a K_MC of 0.21, and with one for the diameter of a sphere
        of the mean grain volume 0.44.
    time_step_duration : float, default 0.001
        Duration of each time step in seconds.
    time_steps : int, optional
        Number of time steps to simulate. If None (default), automatically calculated
        from laser_path.total_time and time_step_duration.
    output_times : list of float, optional
        Specific times (in seconds) at which to save temperature and grain history.
        If provided, temperature_history and grain_history fields will be created
        with dimensions "pt" (points x times). If None (default), only the final
        state is saved. The laser_path.total_time is automatically appended if not
        already included. Each output is taken at the first time step at or after
        the output time, and is nan if the simulation ends before that.
    smoothing_steps : int, default 3
        Number of Monte Carlo smoothing steps to apply to newly solidified voxels
        for grain structure refinement.
    z_scale_factor : float, default 0.6
        Scaling factor applied to the z-component of displacement when calculating
        distances from the laser position. Used to account for anisotropic heat
        transfer in the build direction.

    Examples
    --------
    >>> from materialite import Material
    >>> from materialite.models import RosenthalSolidificationModel
    >>> from materialite.models.laser_path import LaserPath
    >>>
    >>> # Create a material
    >>> material = Material(dimensions=[50, 50, 50], spacing=[0.001, 0.001, 0.001])
    >>>
    >>> # Define a laser path
    >>> laser_path = LaserPath.single_line_scan(
    ...     start=[0, 0.005, 0.005],
    ...     end=[0.01, 0.005, 0.005],
    ...     velocity=0.5,
    ...     power=50
    ... )
    >>>
    >>> # Create and run the model
    >>> model = RosenthalSolidificationModel(
    ...     laser_path=laser_path,
    ...     time_steps=100,
    ...     output_times=[0.005, 0.01, 0.015, 0.02]
    ... )
    >>> new_material = model.run(material)
    >>>
    >>> # Access final temperature (final state)
    >>> final_temp = new_material.extract("temperature")  # Scalar with dims="pt"
    >>>
    >>> # Access time history if output_times was specified
    >>> if model.output_times is not None:
    ...     temp_history = new_material.extract("temperature")  # Scalar with dims="pt"
    ...     grain_history = new_material.extract("grain_history")  # Scalar with dims="pt"
    ...     time_history = new_material.state["time_history"]  # Array of output times

    Notes
    -----
    The Rosenthal equation used here is:

    .. math::

        T(x, y, z, t) = T_0 + \\frac{\\eta Q}{2\\pi R k} \\exp\\left(\\frac{-v(x' + R)}{2\\alpha}\\right)

    where:
    - :math:`T_0` is the initial temperature
    - :math:`\\eta` is the power absorptivity
    - :math:`Q` is the laser power
    - :math:`R` is the distance from the laser position
    - :math:`k` is the thermal conductivity
    - :math:`v` is the laser velocity
    - :math:`\\alpha` is the thermal diffusivity
    - :math:`x'` is the position in the moving coordinate system

    The model uses Materialite's Scalar and Vector tensor objects for efficient
    computation and clear type semantics.

    The number of coarsening sweeps in a given time goes with one over the square of
    the spacing of the Material in x: points 10 um apart get a quarter of the sweeps
    of points 5 um apart.
    """

    def __init__(
        self,
        laser_path: LaserPath,
        initial_temperature: float = 300,
        thermophysical_properties: dict = {
            "conductivity": 10.0,
            "diffusivity": 5.0e-6,
            "absorptivity": 0.5,
            "melt_temperature": 1500.0,
        },
        solidification_properties: dict = {"prefactor": 1.0e-5, "exponent": 2.0},
        potts_properties: dict = {"Q": 285000, "K_0": 0.2994, "K_MC": 0.27695},
        time_step_duration: float = 0.001,
        time_steps: int = None,
        output_times: list = None,
        smoothing_steps: int = 3,
        z_scale_factor: float = 0.6,
    ):
        self.initial_temperature = initial_temperature
        self.diffusivity = thermophysical_properties["diffusivity"]
        self.conductivity = thermophysical_properties["conductivity"]
        self.absorptivity = thermophysical_properties["absorptivity"]
        self.melt_temperature = thermophysical_properties["melt_temperature"]
        self.a = solidification_properties["prefactor"]
        self.b = solidification_properties["exponent"]
        self.time_step_duration = time_step_duration
        self.output_times = output_times
        self.laser_path = laser_path
        self.smoothing_steps = smoothing_steps
        self.potts_properties = potts_properties
        self.z_scale_factor = z_scale_factor
        self._flip_attempts_carried = 0.0
        self._spacing = None  # that of the Material, set by run

        if time_steps is None:
            self.time_steps = (
                int(np.ceil(self.laser_path.total_time / time_step_duration)) + 1
            )
        else:
            self.time_steps = time_steps

        if self.output_times is not None:
            end_time = self.laser_path.total_time
            if self.output_times[-1] < end_time - 1.0e-9:
                self.output_times = np.append(
                    self.output_times, self.laser_path.total_time
                )

    def run(
        self,
        material: Material,
        grain_id_label: str = "grain",
    ):
        positions = Vector(material.extract(["x", "y", "z"]), dims="p")
        grain_ids = material.extract(grain_id_label)

        neighbors, distances = _get_neighbors(material)
        capture_distances = np.zeros(material.num_points)
        # Coarsening flip attempts that did not make a whole one yet
        self._flip_attempts_carried = 0.0
        # The time of a coarsening sweep goes with the square of the spacing
        self._spacing = float(material.spacing[0])

        # Initialize indices for liquid and mushy zone sites
        voxel_status = np.ones(material.num_points, dtype=np.int8) * 3
        melted = np.zeros(material.num_points, dtype=bool)
        solid = self.get_solid(material)
        voxel_status[solid == 0] = 0  # powder

        time_array = np.arange(self.time_steps) * self.time_step_duration

        (
            laser_positions_array,
            scan_indices,
            scan_velocities,
            scan_directions,
            powers,
        ) = self._get_scan_information(time_array)

        if self.output_times is not None:
            # Output times that the simulation does not reach stay nan
            temperature_history_array = np.full(
                (material.num_points, len(self.output_times)), np.nan
            )
            grain_history_array = np.full(
                (material.num_points, len(self.output_times)), np.nan
            )
        # Time loop
        old_scan_idx = -1
        old_laser_z = None
        full_mobility = np.ones(material.num_points)
        output_idx = 0
        for time_step in trange(self.time_steps):
            scan_idx = scan_indices[time_step]

            if scan_idx >= 0:
                laser_position = laser_positions_array[time_step]
                laser_z = laser_position.components[2]

                laser = (
                    laser_position,
                    scan_directions[scan_idx],
                    powers[scan_idx],
                    scan_velocities[scan_idx],
                )

                if scan_idx != old_scan_idx or laser_z != old_laser_z:
                    active_mask = positions.components[:, 2] <= laser_z + 1.0e-9
                    eligible_mask = active_mask.copy()
                    # Layers that are not deposited yet have no grains to pass on
                    deposited_status = np.where(active_mask, voxel_status, 0)
                    # Only these voxels can melt or solidify before the next scan
                    track_mask = self._find_track(positions, *laser)
                    track_mask |= voxel_status != 3
                    track_indices = np.where(track_mask & active_mask)[0]
                    # Keeping the memory layout of positions makes calculations faster
                    track_positions = Vector(
                        np.asfortranarray(positions.components[track_indices]),
                        dims="p",
                    )
                    old_scan_idx = scan_idx
                    old_laser_z = laser_z

                track_temperature = self._get_temperature(track_positions, *laser)
                temperature = _LazyTemperature(self, positions, laser)
                update_voxels = True
            else:
                # While the laser is off, metal that is still liquid or mushy goes on
                # freezing. Such metal is all in the track of the last scan
                update_voxels = np.any((voxel_status == 1) | (voxel_status == 2))
                if update_voxels:
                    track_temperature, temperature = (
                        Scalar(self.initial_temperature * np.ones(n), dims="p")
                        for n in (len(track_indices), material.num_points)
                    )

            if update_voxels:
                voxel_status = self._update_liquid_and_mushy_voxels(
                    voxel_status, track_temperature, track_indices
                )
                liquid_indices = track_indices[voxel_status[track_indices] == 2]
                melted[liquid_indices] = True
                # Growth into a voxel starts over when it melts again
                capture_distances[liquid_indices] = 0.0
                voxel_status, grain_ids, capture_distances, new_solid_indices = (
                    self._solidify_voxels(
                        voxel_status,
                        grain_ids,
                        track_temperature,
                        capture_distances,
                        neighbors,
                        distances,
                        active_mask,
                        track_indices,
                    )
                )
                deposited_status[track_indices] = voxel_status[track_indices]
                for _ in range(self.smoothing_steps):
                    grain_ids = _potts_monte_carlo_flips(
                        grain_ids,
                        deposited_status,
                        neighbors,
                        full_mobility,
                        new_solid_indices,
                    )

                eligible_mask[track_indices] = voxel_status[track_indices] == 3

                grain_ids = self._coarsen_microstructure(
                    deposited_status, grain_ids, temperature, neighbors, eligible_mask
                )

            # Number of output times that this step reaches
            num_due = 0
            if self.output_times is not None:
                # The tolerance allows for rounding in the time and the output times
                time = time_array[time_step] + 1.0e-6 * self.time_step_duration
                num_due = (
                    np.searchsorted(self.output_times, time, side="right") - output_idx
                )
            if num_due or time_step == self.time_steps - 1:
                if scan_idx < 0:
                    # Laser is not active at this time - use ambient temperature
                    temperature_field = Scalar(
                        self.initial_temperature * np.ones(material.num_points),
                        dims="p",
                    )
                else:
                    temperature_field = self._get_temperature(positions, *laser)
                    temperature_field[~active_mask] = self.initial_temperature
            if num_due:
                due = slice(output_idx, output_idx + num_due)
                temperature_history_array[:, due] = temperature_field.components[
                    :, None
                ]
                grain_history_array[:, due] = grain_ids[:, None]
                output_idx += num_due

        if self.output_times is not None:
            temperature_field = Scalar(temperature_history_array, dims="pt")
            grain_field = Scalar(grain_history_array, dims="pt")
            new_fields = {
                "temperature": temperature_field,
                grain_id_label: grain_ids,
                grain_id_label + "_history": grain_field,
            }
        else:
            new_fields = {
                "temperature": temperature_field,
                grain_id_label: grain_ids,
            }

        if "solid" in material.get_fields():
            solid[solid == 0] = 1.0  # powder that melted, unless it is still liquid
            solid[voxel_status != 3] = 0.0
            num_liquid = np.sum((voxel_status == 1) | (voxel_status == 2))
            if num_liquid > 0:
                warnings.warn(
                    f"{num_liquid} points were still liquid at the end, so they are zero in the field solid. Give them time with a longer laser path (end_offset). A layer thicker than the depth of the melt pool never becomes solid."
                )
            new_fields["solid"] = solid
        new_material = forget(material, melted, melted=True).create_fields(new_fields)

        if self.output_times is not None:
            new_material.state["time_history"] = self.output_times

        return new_material

    def _coarsen_microstructure(
        self, voxel_status, grain_ids, temperature, neighbors, active_mask
    ):
        Q = self.potts_properties["Q"]
        K_0 = self.potts_properties["K_0"]
        K_MC = self.potts_properties["K_MC"]

        get_mobility = lambda temperature: (
            Q
            * (temperature - self.melt_temperature)
            / (8.314 * temperature * self.melt_temperature)
        ).apply(np.exp)
        active_indices = np.where(active_mask)[0]
        if len(active_indices) == 0:
            return grain_ids

        # Monte Carlo sweeps per second at the melt temperature; one sweep is one
        # flip attempt per solid voxel. The time of one sweep is
        # dx^2 * K_MC / K_0 * exp(Q / (R * T))
        sweeps_per_second = (
            K_0
            / (self._spacing**2 * K_MC)
            * np.exp(-Q / 8.314 / self.melt_temperature)
        )
        # Attempts for this time step; the fraction left over goes to the next step
        attempts = (
            len(active_indices) * self.time_step_duration * sweeps_per_second
            + self._flip_attempts_carried
        )
        num_flips = int(attempts)
        self._flip_attempts_carried = attempts - num_flips
        selected_voxels = active_indices[
            np.random.randint(0, len(active_indices), size=num_flips)
        ]

        # The mobility is only used where voxels are selected
        needed_voxels = min(selected_voxels, active_indices, key=len)
        mobility = np.empty(len(grain_ids))
        mobility[needed_voxels] = get_mobility(temperature[needed_voxels]).components

        grain_ids = _potts_monte_carlo_flips(
            grain_ids, voxel_status, neighbors, mobility, selected_voxels
        )

        return grain_ids

    def _get_distances(self, positions, laser_position, scan_direction):
        displacement = positions.components - laser_position.components
        displacement[:, -1] = displacement[:, -1] * self.z_scale_factor
        displacement = Vector(displacement, dims="p")

        # Signed distance along travel direction, and distance from the laser
        return displacement * scan_direction, displacement.norm

    def _get_temperature(self, positions, laser_position, scan_direction, Qp, v):
        x_prime, distance = self._get_distances(
            positions, laser_position, scan_direction
        )
        return self.rosenthal_temperature(x_prime=x_prime, R=distance, Qp=Qp, v=v)

    def _find_track(self, positions, laser_position, scan_direction, Qp, v):
        """
        Find all voxels that can melt while the laser moves along scan_direction.

        Where the Rosenthal temperature is above the melt temperature,
        exp(-v * (x' + R) / (2 * alpha)) > R / R_max, with
        R_max = eta * Q / (2 * pi * k * (T_melt - T_0)). As x' + R >= 0, this needs
        R < R_max, and the distance r from the line of the laser follows from
        r^2 = R^2 - x'^2 <= 2 * R * (x' + R) < 2 * R * ln(R_max / R) * 2 * alpha / v,
        which is never more than 4 * alpha * R_max / (e * v).
        """
        if self.initial_temperature >= self.melt_temperature:
            return np.ones(len(positions), dtype=bool)
        max_distance = (self.absorptivity * Qp) / (
            2
            * np.pi
            * self.conductivity
            * (self.melt_temperature - self.initial_temperature)
        )
        max_r_squared = 4 * self.diffusivity * max_distance / (np.e * v.components)
        x_prime, distance = self._get_distances(
            positions, laser_position, scan_direction
        )
        r_squared = distance.components**2 - x_prime.components**2
        # The factor allows for rounding
        return r_squared <= 1.001 * min(max_distance**2, max_r_squared)

    def rosenthal_temperature(
        self,
        x_prime: Scalar,
        R: Scalar,
        Qp: float,
        v: float,
    ) -> Scalar:
        """
        Calculate temperature using the Rosenthal analytical solution.

        Parameters
        ----------
        x_prime : Scalar
            Position in the moving coordinate system (along travel direction).
        R : Scalar
            Distance from each point to the laser beam.
        alpha : float
            Thermal diffusivity [m²/s].
        cond : float
            Thermal conductivity [W/(m·K)].
        absorp : float
            Power absorptivity coefficient [dimensionless].
        Qp : float
            Laser power [W].
        v : float
            Laser velocity [m/s].
        T_0 : float
            Initial/ambient temperature [K].
        T_melt : float
            Maximum temperature cap (melt temperature) [K].

        Returns
        -------
        Scalar
            Temperature at each point [K], capped at T_melt.

        Notes
        -----
        The Rosenthal equation for a point heat source:

        .. math::

            T = T_0 + \\frac{\\eta Q}{2\\pi R k} \\exp\\left(\\frac{-v(x' + R)}{2\\alpha}\\right)

        Temperature values exceeding T_melt are capped at T_melt to represent
        the energy consumed by phase change (melting).
        """
        M = v / (2 * self.diffusivity)
        N = (
            2
            * np.pi
            * self.conductivity
            * (self.melt_temperature - self.initial_temperature)
            / (self.absorptivity * Qp)
        )

        R[R.components == 0] = 1.0e-15
        R_inv = R ** (-1)

        temperature_norm = R_inv / N * (-M * (x_prime + R)).apply(np.exp)
        temperature = (
            temperature_norm * (self.melt_temperature - self.initial_temperature)
            + self.initial_temperature
        )

        temperature[temperature.components > self.melt_temperature] = (
            self.melt_temperature
        )

        return temperature

    def _update_liquid_and_mushy_voxels(self, voxel_status, temperature, voxels):
        # mushy: 1, liquid: 2, solid: 3
        # The temperature is only given for these voxels
        liquid_idx = temperature.components >= self.melt_temperature
        new_mushy_idx = (temperature.components < self.melt_temperature) & (
            voxel_status[voxels] == 2
        )
        voxel_status[voxels[liquid_idx]] = 2
        voxel_status[voxels[new_mushy_idx]] = 1
        return voxel_status

    def _solidify_voxels(
        self,
        voxel_status,
        grain_ids,
        temperature,
        capture_distances,
        neighbors,
        distances,
        active_mask,
        voxels,
    ):
        # Find voxels in mushy zone
        mushy_mask = voxel_status[voxels] == 1
        mushy_indices = voxels[mushy_mask]

        if len(mushy_indices) == 0:
            return voxel_status, grain_ids, capture_distances, mushy_indices

        # Update capture distances
        undercooling = self.melt_temperature - temperature.components[mushy_mask]
        delta_capture = self.a * (undercooling**self.b) * self.time_step_duration
        capture_distances[mushy_indices] += delta_capture
        mushy_neighbors = neighbors[mushy_indices]  # (num_mushy, 27)
        mushy_distances = distances[mushy_indices]  # (num_mushy, 27)

        # Create combined eligibility mask
        valid_mask = mushy_neighbors != -1
        within_capture = mushy_distances <= capture_distances[mushy_indices, np.newaxis]

        # Safe indexing for solid status (replace -1 with 0 to avoid index errors)
        safe_neighbors = np.where(mushy_neighbors >= 0, mushy_neighbors, 0)
        is_solid = voxel_status[safe_neighbors] == 3
        is_active = active_mask[
            safe_neighbors
        ]  # Neighbor must also be in active region

        eligible_mask = valid_mask & within_capture & is_solid & is_active

        # Random selection via argmax trick (one neighbor per mushy voxel)
        random_vals = np.random.rand(*eligible_mask.shape)
        random_vals[~eligible_mask] = -np.inf
        selected_idx = np.argmax(random_vals, axis=1)

        # Update grain IDs and voxel status for voxels with eligible neighbors
        has_eligible = eligible_mask.any(axis=1)
        selected_neighbors = safe_neighbors[np.arange(len(mushy_indices)), selected_idx]
        grain_ids[mushy_indices[has_eligible]] = grain_ids[
            selected_neighbors[has_eligible]
        ]
        voxel_status[mushy_indices[has_eligible]] = 3
        capture_distances[mushy_indices[has_eligible]] = 0.0

        return voxel_status, grain_ids, capture_distances, mushy_indices[has_eligible]

    def _get_scan_information(self, time_array):
        laser_positions_array = Vector(
            self.laser_path.get_position(time_array), dims="t"
        )  # (time_steps, 3)
        scan_indices = self.laser_path.get_scan_indices(time_array)  # (time_steps,)

        scan_vectors = Vector(
            self.laser_path.end_positions - self.laser_path.start_positions, dims="a"
        )
        durations = Scalar(
            self.laser_path.end_times - self.laser_path.start_times, dims="a"
        )
        scan_velocities = scan_vectors.norm / durations
        scan_directions = scan_vectors.unit
        powers = self.laser_path.powers
        return (
            laser_positions_array,
            scan_indices,
            scan_velocities,
            scan_directions,
            powers,
        )


def _get_neighbors(material, neighborhood_distance=np.sqrt(3)):
    points = material.extract(["x_id", "y_id", "z_id"])
    epsilon = 1.0e-8
    distances, neighbors = KDTree(points).query(
        points,
        k=27,
        distance_upper_bound=(neighborhood_distance + epsilon),
        workers=-1,
    )
    neighbors[distances == 0] = -1
    neighbors[np.isinf(distances)] = -1
    # Distances in units of length, as the voxels can have any size and shape
    distances = np.sqrt(
        sum(
            ((points[neighbors, i] - points[:, [i]]) * material.spacing[i]) ** 2
            for i in range(3)
        )
    )
    neighbors = np.roll(neighbors, -1)
    distances = np.roll(distances, -1)
    return neighbors, distances


class _LazyTemperature:
    """Temperature field that is calculated only for the voxels asked for."""

    def __init__(self, model, positions, laser):
        self.model = model
        self.positions = positions
        self.laser = laser

    def __getitem__(self, voxels):
        return self.model._get_temperature(self.positions[voxels], *self.laser)
