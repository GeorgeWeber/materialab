# Copyright 2026 Brodan Richter
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""
Where a solidification front has dendrites, and where it would not.

A front grows as steady dendrites or cells between two speeds. Below the lower one,
the limit of constitutional undercooling, which rises with the thermal gradient, a
planar front is stable. A dendrite growth law ends where the undercooling of the
tips stops rising with speed, and dendrites themselves end near absolute stability.
A planar front is not steady there until its own temperature falls with speed:
between absolute stability and that speed the front can oscillate and leave bands.
``FrontMorphology`` compares the speed of the front at each melted point with these
limits and labels the point. It is a diagnostic: it changes no grain and no
orientation.
"""

import warnings

import numpy as np
from materialite.models.model import Model

#: The labels of ``FrontMorphology``, in the order of their numbers
KINDS = (
    "not melted",
    "dendritic",
    "slow",
    "past the growth law",
    "banding possible",
    "fast planar",
    "unknown",
)
NOT_MELTED, DENDRITIC, SLOW, PAST_LAW, BANDED, PLANAR, UNKNOWN = range(7)

# Share of the melted points without a known label above which get_shares warns
_LARGE_UNKNOWN_SHARE = 0.1


class FrontMorphology(Model):
    """
    Label each melted point by the kind of front that solidified it.

    Parameters
    ----------
    slow_limit_per_gradient : float
        Speed in m/s below which a planar front is stable, for each K/m of thermal
        gradient: the limit of constitutional undercooling is this times the size of
        the gradient. In m^2/(K s).
    fast_limit : float
        Speed in m/s at which the dendrite growth law ends. Infinite for no such
        limit.
    banding_limit : float, default infinity
        Speed in m/s above which dendrites end, and bands can form: absolute
        stability. Not below ``fast_limit``.
    planar_limit : float, default infinity
        Speed in m/s above which a planar front is steady. Not below
        ``banding_limit``.
    label : str, default "front_kind"
        Name of the new field.

    Notes
    -----
    The Material needs the fields ``front_speed`` and ``thermal_gradient`` of
    ``SolidificationConditions``, which are those of the last solidification of a
    point. The new field holds one number for each point:

    - 0, not melted: the point has no liquidus time, or no such field exists.
    - 1, dendritic: the speed of the front is between the slow and the fast limit.
    - 2, slow: below the limit of constitutional undercooling, as at the bottom of a
      melt pool, where the front starts from rest. A planar front is stable.
    - 3, past the growth law: above ``fast_limit``, up to ``banding_limit``. Still
      dendritic, but a growth law that ends at the fast limit has no speed for the
      tips: their undercooling falls as their speed rises.
    - 4, banding possible: above ``banding_limit``, up to ``planar_limit``. Above
      absolute stability the front has no dendrites, and the temperature of a
      planar front still rises with its speed, so that it is not steady. The front
      can cycle between the two and leave bands across the growth direction [1]_
      [2]_. Possible, not certain: the latent heat and the thermal gradient, which
      this model does not see, can make the range smaller or remove it. And the
      authors of [2]_ know of no report of banding in an alloy of nickel or iron,
      which the alloys of ``materialite.alloy`` are.
    - 5, fast planar: above ``planar_limit``, where a planar front is steady and
      the solid has nearly the composition of the liquid (the partition coefficient
      of Ni-5Nb is 0.91 there).
    - 6, unknown: melted, but its last solidification has no known speed. Either
      the point froze in a jump of the temperature source, or it was still liquid
      when the source ended.

    For Ni-5Nb the three limits are 0.26, 0.37 and 3.0 m/s. In a single track of
    it (285 W at 0.96 m/s, Rosenthal temperatures), by area of the section, 0.77 of
    the melt is dendritic, 0.11 past the growth law, 0.11 where banding is possible
    and none slow or fast planar. The two shares of 0.11 are upper-end figures, for
    the reasons below.

    The speed is that of the liquidus isotherm along the thermal gradient. A grain
    whose <100> direction is tilted from the gradient needs a higher tip speed, so
    the label "dendritic" is for a grain that is aligned with the gradient. With
    the speed along the nearest <100> direction, more points are above the fast
    limit: in one single track, 0.30 of them for grains with a cube axis along the
    build direction and 0.33 for random grains, against 0.25.

    The labels are as good as the temperatures behind them. A conduction solution
    without latent heat, such as ``RosenthalTemperature``, is least reliable where
    the front is fast. The latent heat that the front releases, as a flux, is
    (density x latent heat x speed) against (conductivity x gradient) for the
    conducted one. In a single track of Ni-5Nb (285 W, 0.96 m/s) the ratio is 0.7
    at the median point, 2.1 at 0.26 m/s and about 4 at 0.35 m/s: above the fast
    limit the latent heat is the larger of the two, and the real front is slower.
    Read the share of points above the fast limit as the upper end of what to
    expect. It also moves with the absorptivity: from 0.33 to 0.17 for 0.3 to 0.7
    in that track.

    A model of grain growth does not use these labels. A point with a label other
    than "dendritic" is one where its dendrite growth law does not hold.

    References
    ----------
    .. [1] K. Ji, E. Dorari, A. J. Clarke and A. Karma, "Microstructural pattern
       formation during far-from-equilibrium alloy solidification",
       arXiv:2209.11352.
    .. [2] J. Mancias, B. Vela, J. Flórez-Coronel, R. Tavakoli, D. Allaire, R.
       Arróyave and D. Tourret, "Mapping of microstructure transitions during rapid
       alloy solidification using Bayesian-guided phase-field simulations",
       arXiv:2505.07752.

    The model of banding goes back to Carrard, Gremaud, Zimmermann and Kurz, Acta
    Metallurgica et Materialia 40 (1992) 983, which was not at hand for this.

    Examples
    --------
    >>> from materialite.alloy import ALLOYS
    >>> from materialite.models.front_morphology import FrontMorphology, get_shares
    >>> model = FrontMorphology.from_alloy(ALLOYS["Ni-5Nb"], gradient=2.0e6)
    >>> # material = model(material)
    >>> # get_shares(material)
    """

    def __init__(
        self,
        slow_limit_per_gradient,
        fast_limit,
        banding_limit=np.inf,
        planar_limit=np.inf,
        label="front_kind",
    ):
        if not slow_limit_per_gradient >= 0 or not fast_limit > 0:
            raise ValueError(
                "The slow limit cannot be below 0 and the fast limit must be above 0."
            )
        if not fast_limit <= banding_limit <= planar_limit:
            raise ValueError(
                "The banding limit cannot be below the fast limit, nor the planar "
                "limit below the banding limit."
            )
        self.slow_limit_per_gradient = slow_limit_per_gradient
        self.fast_limit = fast_limit
        self.banding_limit = banding_limit
        self.planar_limit = planar_limit
        self.label = label

    @classmethod
    def from_alloy(cls, alloy, gradient, label="front_kind", **options):
        """
        The limits of a dilute alloy from ``materialite.alloy``.

        The slow limit is ``constitutional_limit``. The fast limit is the speed at
        which the growth law of the alloy ends, if that is the end of steady
        dendrite tips (the law is ``complete``), and infinite with a warning if the
        law only ends where its table does. The banding limit is
        ``absolute_stability`` and the planar limit is ``get_planar_limit``.

        Parameters
        ----------
        alloy : DiluteAlloy
        gradient : float
            Thermal gradient in K/m for the growth law, such as the median of the
            melt. For Ni-5Nb the end of the law hardly depends on it. For others
            it does: for Ni-Mo-Al it is 0.100 m/s at 1e6 K/m and 0.076 m/s at 3e7
            K/m.
        label : str, default "front_kind"
        **options
            Options of ``growth_law``, such as ``drag`` and ``speeds``. The solute
            drag and ``trapping`` are also those of the other two limits. With
            ``trapping=False`` there is no range of banding: the planar limit is
            the banding limit.
        """
        from materialite.alloy import (
            absolute_stability,
            constitutional_limit,
            growth_law,
        )

        law = growth_law(alloy, gradient, above="hold", **options)
        fast_limit = law.top[1]
        if not law.complete:
            warnings.warn(
                f"The growth law of {alloy.name} ends at {fast_limit:.3g} m/s where "
                "its table ends, not where dendrite tips end. No point is labeled "
                "as above it."
            )
            fast_limit = np.inf
        drag = {"drag": options["drag"]} if "drag" in options else {}
        trapping = options.get("trapping", True)
        banding_limit = absolute_stability(alloy, trapping=trapping, **drag)
        banding_limit = max(banding_limit, fast_limit)
        # Without solute trapping the temperature of a planar front only falls with
        # its speed: it is steady from absolute stability on
        planar_limit = get_planar_limit(alloy, **drag) if trapping else 0.0
        planar_limit = max(planar_limit, banding_limit)
        slow_limit = constitutional_limit(alloy, 1.0)
        return cls(slow_limit, fast_limit, banding_limit, planar_limit, label)

    def run(self, material):
        self.verify_material(material, ["front_speed", "thermal_gradient"])
        speed = np.asarray(material.extract("front_speed"), dtype=float)
        gradient = material.extract("thermal_gradient")
        gradient = np.asarray(getattr(gradient, "components", gradient), dtype=float)
        gradient = np.linalg.norm(gradient.reshape(len(speed), -1), axis=1)
        known = np.isfinite(speed) & np.isfinite(gradient)
        melted = known.copy()
        times = None
        if "liquidus_time" in material.get_fields():
            times = material.extract("liquidus_time")
            times = np.asarray(getattr(times, "components", times), dtype=float)
            times = times.reshape(len(speed), -1)
            melted |= np.any(np.isfinite(times), axis=1)
        if "melt_count" in material.get_fields():
            melt_count = np.asarray(material.extract("melt_count")).astype(int)
            melted |= melt_count > 0
            if times is not None:
                # The last time a point was liquid is its event number melt_count.
                # If that one has no liquidus time, the point froze in a jump or is
                # still liquid, and a speed it has is that of an earlier time
                counted = melt_count > 0
                last = np.clip(melt_count - 1, 0, times.shape[1] - 1)
                has_last = np.isfinite(times[np.arange(len(speed)), last])
                has_last &= melt_count <= times.shape[1]
                known &= has_last | ~counted

        kind = np.full(len(speed), NOT_MELTED)
        kind[melted] = UNKNOWN
        kind[known] = DENDRITIC
        with np.errstate(invalid="ignore"):
            kind[known & (speed < self.slow_limit_per_gradient * gradient)] = SLOW
            kind[known & (speed > self.fast_limit)] = PAST_LAW
            kind[known & (speed > self.banding_limit)] = BANDED
            kind[known & (speed > self.planar_limit)] = PLANAR
        return material.create_fields({self.label: kind})


def get_planar_front_temperature(alloy, speed, drag=None):
    """
    Temperature in K of a steady planar front of a dilute alloy.

    The solid of a steady planar front has the composition of the alloy, so the
    liquid at the front has that divided by the partition coefficient k. With the
    k and the liquidus slope m at the speed V of the front, and the kinetic
    coefficient, the temperature is

        T = (melting point of the solvent) + sum of m(V) c / k(V) - V / coefficient

    At low speed it is the solidus. It rises with speed while solute trapping
    brings k toward 1, and falls where the undercooling of attachment takes over.

    Parameters
    ----------
    alloy : DiluteAlloy
    speed : float or ndarray
        In m/s.
    drag : float, optional
        Solute drag coefficient. The default is that of ``materialite.alloy``.
    """
    from materialite import alloy as alloys

    speed = np.asarray(speed, dtype=float)
    drag = alloys.SOLUTE_DRAG if drag is None else drag
    temperature = np.full(speed.shape, float(alloy.liquidus))
    # The diffusivity, and with it k and m, can depend on the temperature
    for _ in range(50):
        warm = np.maximum(temperature, 300.0)
        parts = alloys._interface(alloy, speed, warm, drag=drag)
        solutal = sum(m * solute.content / k for solute, _, k, m in parts)
        new = alloy.solvent_melting + solutal - speed / alloy.kinetic_coefficient
        if np.allclose(new, temperature, rtol=0, atol=1.0e-9):
            break
        temperature = new
    return new


def get_planar_limit(alloy, drag=None, speeds=(1.0e-4, 1.0e3)):
    """
    Speed in m/s at which the temperature of a steady planar front is highest.

    Above it the temperature of the front falls as its speed rises, which makes a
    planar front steady. Below it, down to absolute stability, the front can
    oscillate and leave bands (see ``FrontMorphology``).

    For Ni-5Nb it is 3.0 m/s, and 2.2 and 1.9 m/s for trapping speeds of 0.32 and
    0.23 m/s in place of 0.62 m/s. Without solute drag it is about half of that.
    It depends as much on the kinetic coefficient, which for the alloys of
    ``materialite.alloy`` is that of pure nickel: 2.0 m/s with half of it and 4.4
    m/s with twice.

    Parameters
    ----------
    alloy : DiluteAlloy
    drag : float, optional
        Solute drag coefficient. The default is that of ``materialite.alloy``.
    speeds : tuple of float, default (1e-4, 1e3)
        Range of speeds to look in.

    Returns
    -------
    float
        Infinite if the temperature still rises at the upper end of the range, as
        for an alloy with an infinite kinetic coefficient.
    """
    grid = np.logspace(np.log10(speeds[0]), np.log10(speeds[1]), 2801)
    temperature = get_planar_front_temperature(alloy, grid, drag)
    highest = int(np.argmax(temperature))
    if highest == len(grid) - 1:
        return np.inf
    if highest == 0:
        return float(grid[0])
    # Finer around the highest point of the grid
    grid = np.linspace(grid[highest - 1], grid[highest + 1], 2001)
    temperature = get_planar_front_temperature(alloy, grid, drag)
    return float(grid[np.argmax(temperature)])


def get_shares(material, label="front_kind"):
    """
    The share of points with each label of ``FrontMorphology``.

    The shares of "dendritic", "slow", "past the growth law", "banding possible" and
    "fast planar" are of the melted points whose label is known, and add up to 1.
    The share "unknown" is of all melted points. The points without a known label
    are not a fair sample: those that freeze in a jump when the source ends are
    mostly near the surface, where the front is fastest. So shares of all melted
    points would understate the fast ones, and with a large share of unknown points
    even these do. A warning says so if more than a tenth of the melted points are
    unknown. To avoid it, let the track run on well past the end of the Material.

    Each point counts the same, also those of the top surface, which stand for
    half a spacing of material. In a single track at 5 micrometers this raises the
    share above the fast limit from 0.225 to 0.248.

    Returns
    -------
    dict
        With a key for each of the labels named above, and "num_melted" and
        "num_known". The shares are NaN if nothing has a known label.
    """
    kind = np.asarray(material.extract(label))
    num_melted = int(np.sum(kind != NOT_MELTED))
    num_known = num_melted - int(np.sum(kind == UNKNOWN))
    shares = {
        name: float(np.sum(kind == number)) / num_known if num_known else np.nan
        for number, name in enumerate(KINDS)
        if number not in (NOT_MELTED, UNKNOWN)
    }
    unknown = 1.0 - num_known / num_melted if num_melted else np.nan
    if unknown > _LARGE_UNKNOWN_SHARE:
        warnings.warn(
            f"{unknown:.0%} of the melted points have no known front speed. Those "
            "are mostly the fast points near the surface, so the shares of the "
            "other points understate the fast ones."
        )
    return shares | {
        "unknown": unknown,
        "num_melted": num_melted,
        "num_known": num_known,
    }
