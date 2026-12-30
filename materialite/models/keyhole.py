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

"""
How deep a laser digs into the metal.

A strong, narrow or slow laser boils the metal under it. The vapor pushes the melt aside,
and the beam goes down into the hole, the keyhole, so its heat arrives far below the
surface. Gan et al. measured the depth of keyholes with X-rays in Ti-6Al-4V, aluminum
6061 and stainless steel 316, and found one line for all of them::

    depth / radius = 0.4 * (Ke - 1.4)

with the keyhole number

    Ke = absorbed power
         / (rise * pi * heat_capacity * sqrt(diffusivity * speed * radius**3))

where the rise is that from the initial to the liquidus temperature, and the radius is
that at which the intensity of the beam is 1/e^2 of that in the middle. They call it
conduction below 1.4, a transition up to 6, and a keyhole above. Their settings were 100
to 520 W, 0.3 to 1.2 m/s and radii of 44 to 70 um on bare plates.

Z. Gan, O. L. Kafka, N. Parab, C. Zhao, L. Fang, O. Heinonen, T. Sun and W. K. Liu,
Universal scaling laws of keyhole stability and porosity in 3D printing of metals, Nature
Communications 12, 2379 (2021), doi 10.1038/s41467-021-22704-0, equations 1 and 2.
"""

import warnings

import numpy as np

# Above this keyhole number Gan et al. speak of a keyhole
_KEYHOLE = 6.0


def get_keyhole_number(
    absorbed_power, speed, beam_radius, conductivity, heat_capacity, temperature_rise
):
    """
    The keyhole number of Gan et al. (see the top of this module).

    Parameters
    ----------
    absorbed_power : float or array_like
        Power of the laser times the absorptivity, in W.
    speed : float or array_like
        Of the laser, in m/s. For a laser that stands still the number is infinite.
    beam_radius : float
        In m, where the intensity is 1/e^2 of that in the middle. This is half of the
        diameter that is called D4sigma.
    conductivity : float
        In W/(m K).
    heat_capacity : float
        Per volume, in J/(m^3 K).
    temperature_rise : float
        From the initial to the liquidus temperature, in K.

    Returns
    -------
    float or ndarray
    """
    power, speed = np.broadcast_arrays(
        np.asarray(absorbed_power, dtype=float), np.asarray(speed, dtype=float)
    )
    diffusivity = conductivity / heat_capacity
    below = temperature_rise * np.pi * heat_capacity
    below = below * np.sqrt(diffusivity * speed * beam_radius**3)
    number = np.full(power.shape, np.inf)
    np.divide(power, below, out=number, where=below > 0)
    return np.where(power > 0, number, 0.0)[()]


def get_keyhole_depth(
    absorbed_power, speed, beam_radius, conductivity, heat_capacity, temperature_rise
):
    """
    The depth of the keyhole in m by the law of Gan et al., 0 where there is none.

    The parameters are those of ``get_keyhole_number``.
    """
    number = get_keyhole_number(
        absorbed_power,
        speed,
        beam_radius,
        conductivity,
        heat_capacity,
        temperature_rise,
    )
    return np.maximum(0.4 * (number - 1.4), 0.0) * beam_radius


def check_column_share(share):
    """Refuse a share of the heat that is none."""
    if not 0 <= share <= 1:
        raise ValueError("column_share is a fraction, so it must be from 0 to 1.")


def get_column_depths(powers, speeds, share, beam_depth, *properties, stacklevel=2):
    """
    How deep the column of heat of each scan goes, in m: as deep as the keyhole, but at
    least as deep as the rest of the heat.

    Without a share of the heat for it the column is as deep as the rest, and there is a
    warning if a scan makes a keyhole that is deeper.

    powers are those that the metal absorbs, and properties are the last four parameters
    of ``get_keyhole_number``.
    """
    powers, speeds = np.asarray(powers, dtype=float), np.asarray(speeds, dtype=float)
    depths = get_keyhole_depth(powers, speeds, *properties)
    moves = speeds > 0
    if share > 0:
        if np.any(~moves & (powers > 0)):
            raise ValueError(
                "The depth of the column is known only for a laser that moves, and in at "
                "least one scan it stands still. Use column_share=0 and a beam_depth."
            )
        # To the nanometer, so that scans that differ by rounding alone share a depth
        return np.maximum(np.round(depths, 9), beam_depth)
    numbers = get_keyhole_number(powers, speeds, *properties)
    is_deep = moves & (numbers > _KEYHOLE) & (depths > beam_depth)
    if np.any(is_deep):
        warnings.warn(
            f"With these settings the laser digs a keyhole in {is_deep.sum()} of "
            f"{len(powers)} scans (keyhole number up to {numbers[is_deep].max():.1f}; "
            f"keyholes start at about {_KEYHOLE:g}), but the heat goes in only "
            f"{beam_depth * 1e6:.0f} um deep. The melt pool will be too shallow: do not "
            "trust its depth. Set column_share to send a part of the heat down the "
            "keyhole.",
            stacklevel=stacklevel + 1,
        )
    return np.full(len(powers), float(beam_depth))
