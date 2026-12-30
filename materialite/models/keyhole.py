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
to 520 W, 0.3 to 1.2 m/s and radii of 44 to 70 um on bare plates, with keyhole numbers up
to 38. The absorptivity in the number is not a constant: by their equation 6 it rises with
the power and stays below 0.7, and in their measurements it is 0.12 to 0.67.

The heat sources that use this take one absorptivity for all scans, and let the heat fade
with depth as half of a Gaussian that is down to 1/e^2 at the depth of the law. For them
it is an effective depth and not a prediction of the keyhole: with the numbers that fit
tracks on In718 it is 1.5 to 2.4 times as deep as the whole melt pool.

Z. Gan, O. L. Kafka, N. Parab, C. Zhao, L. Fang, O. Heinonen, T. Sun and W. K. Liu,
Universal scaling laws of keyhole stability and porosity in 3D printing of metals, Nature
Communications 12, 2379 (2021), doi 10.1038/s41467-021-22704-0, equations 1 and 2.
"""

import warnings

import numpy as np

# Above this keyhole number Gan et al. speak of a keyhole
_KEYHOLE = 6.0
# The highest of their measurements
_HIGHEST = 38.0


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
    np.divide(power, below, out=number, where=below != 0)
    return np.where(power == 0, 0.0, number)[()]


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


def get_column_depths(
    powers,
    speeds,
    share,
    beam_depth,
    *properties,
    is_round=True,
    stacklevel=2,
    depth_name="beam_depth",
):
    """
    How deep the column of heat of each scan goes, in m: to the depth of the law, but at
    least as deep as the rest of the heat. There is a warning if a scan makes no full
    keyhole, or if the law was not measured that far.

    Without a share of the heat for it the column is as deep as the rest, and there is a
    warning if a scan makes a keyhole that is deeper.

    powers are those that the metal absorbs, and properties are the last four parameters
    of ``get_keyhole_number``. is_round is False for a beam that is not a round Gaussian,
    for which the law was not measured: the warning then does not advise to use it.
    depth_name is what the user knows beam_depth as.
    """
    powers, speeds = np.asarray(powers, dtype=float), np.asarray(speeds, dtype=float)
    moves = speeds > 0
    if share > 0:
        if not np.all((powers >= 0) & (powers < np.inf)):
            raise ValueError("The power of each scan must be a number of zero or more.")
        if np.any(~moves & (powers > 0)):
            raise ValueError(
                "The depth of the column is known only for a laser that moves, and in at "
                "least one scan it stands still. Use column_share=0 "
                f"and set {depth_name}."
            )
        numbers = get_keyhole_number(powers, speeds, *properties)
        _check_range(numbers[powers > 0], stacklevel)
        depths = get_keyhole_depth(powers, speeds, *properties)
        # To the nanometer, so that scans that differ by rounding alone share a depth
        return np.maximum(np.round(depths, 9), beam_depth)
    numbers = get_keyhole_number(powers, speeds, *properties)
    depths = get_keyhole_depth(powers, speeds, *properties)
    is_deep = moves & (numbers > _KEYHOLE) & (depths > beam_depth)
    if np.any(is_deep):
        depth = np.ceil(depths[is_deep].max() * 1e6)
        depth = f"{depth:.0f} um or more ends this warning."
        advice = (
            "Set column_share to send a part of the heat down the keyhole. If "
            f"{depth_name} is meant to stand in for the keyhole, a depth of {depth}"
        )
        if not is_round:
            advice = (
                "These numbers are those of a round Gaussian beam of the same size, and "
                "for this beam_shape only a rough guide. "
                f"Set {depth_name} from a measurement of this beam; a depth of {depth}"
            )
        warnings.warn(
            f"With these settings the laser digs a keyhole in {is_deep.sum()} of "
            f"{len(powers)} scans (keyhole number up to {numbers[is_deep].max():.1f}; "
            f"keyholes start at about {_KEYHOLE:g}), but the heat goes in only "
            f"{beam_depth * 1e6:.0f} um deep. The melt pool will be too shallow: do not "
            f"trust its depth. {advice}",
            stacklevel=stacklevel + 1,
        )
    return np.full(len(powers), float(beam_depth))


def _check_range(numbers, stacklevel):
    """Warn where the keyhole numbers are not those of keyholes that were measured."""
    low, high = numbers < _KEYHOLE, numbers > _HIGHEST
    if np.any(low):
        warnings.warn(
            f"In {low.sum()} of {len(numbers)} scans the keyhole number is below "
            f"{_KEYHOLE:g} (down to {numbers.min():.1f}), so there is no full keyhole. A "
            "surface without one absorbs less: an absorptivity fitted to keyholes makes "
            "these melt pools too deep (about twice on In625).",
            stacklevel=stacklevel + 2,
        )
    if np.any(high):
        warnings.warn(
            f"In {high.sum()} of {len(numbers)} scans the keyhole number is above "
            f"{_HIGHEST:g} (up to {numbers.max():.0f}). The law for the depth was not "
            "measured that far, so do not trust the depth of these melt pools.",
            stacklevel=stacklevel + 2,
        )
