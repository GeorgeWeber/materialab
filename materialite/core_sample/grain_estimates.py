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
What formulas say about the grains of a part, without growing any.

``ThermalMap`` gives each point of a part the gradient and the speed of the front that
solidified it. ``GrainEstimates`` puts these into formulas from the theory of
solidification: columnar or equiaxed grains, the spacing of the dendrites or cells, and
how far grains can coarsen while the metal is hot. ``get_likely_texture`` finds the
cube axes that fit the growth directions of many points best. The width of the grains is
not predicted: it comes from competition between grains over many layers, and no simple
formula gives it.
"""

import sys
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation
from scipy.special import expn

from materialite.material import Material
from materialite.models.model import Model
from materialite.tensor import Vector

_GAS_CONSTANT = 8.314

#: The labels of ``GrainEstimates``, in the order of their numbers
KINDS = ("not melted", "columnar", "mixed", "equiaxed", "unknown")
NOT_MELTED, COLUMNAR, MIXED, EQUIAXED, UNKNOWN = range(5)

#: Hunt's limits: the equiaxed fraction up to which grains count as columnar, and the one
#: from which they count as equiaxed
COLUMNAR_LIMIT, EQUIAXED_LIMIT = 0.0066, 0.49


class GrainEstimates(Model):
    """
    Estimate the kind of grains, the dendrite spacing and the coarsening at each point.

    Parameters
    ----------
    alloy : DiluteAlloy
        For the spacings and the liquidus, such as ``ALLOYS["Ni-5Nb"]`` of
        ``materialite.alloy``, which stands in for In718.
    growth_law : callable
        Speed of a dendrite tip in m/s for an array of undercoolings in K, such as from
        ``growth_law`` of ``materialite.alloy`` or the law of a sheet.
    site_density : float
        Number of places per m^3 at which new grains can start in the melt. There is no
        default, because it is not known for In718 and the answer hangs on it: see the
        notes.
    nucleation_undercooling : float
        In K. New grains start where the melt is this far below the liquidus.
    max_undercooling : float, optional
        Where the growth law ends, in K. By default, the end that the law itself gives.
        Needed for a law that gives none.
    Q, K_0 : float, optional
        Activation energy in J/mol and prefactor in m^2/s of grain growth in the solid,
        ``size**2 = size_0**2 + K_0 * exp(-Q / (R * T)) * time``, as in
        ``PottsCoarsening``. Without them there is no estimate of coarsening. The size
        is measured in the way that K_0 is meant for. For the In718 sheet that is the
        cube root of the mean grain volume.

    Notes
    -----
    The Material needs the fields ``front_speed`` and ``thermal_gradient`` of
    ``ThermalMap`` or ``SolidificationConditions``. Coarsening also uses ``time_hot``, if
    it is there. All new fields are for the last solidification of a point, and NaN where
    that is unknown:

    - ``growth_direction``: Vector of length 1 along the gradient, from cold to hot. The
      front moves this way.
    - ``tip_undercooling``: of columnar dendrites at the speed of the front, in K.
    - ``equiaxed_fraction``: share of the volume taken by new grains when the columnar
      front arrives.
    - ``grain_kind``: 0 not melted, 1 columnar (a fraction up to 0.0066), 2 mixed, 3
      equiaxed (0.49 or more), 4 unknown.
    - ``equiaxed_site_density``: the site density in 1/m^3 from which the point would be
      equiaxed. It does not depend on ``site_density``. A point stops being fully
      columnar at 1/102 of it. Infinite where the tips are not undercooled enough.
    - ``spacing_hunt`` and ``spacing_kurz_fisher``: distance between the trunks of
      neighboring dendrites or cells in m, by two formulas. NaN too where the front is so
      slow that it has cells or is planar, and the formulas do not hold.
    - ``coarsening_length``: in m. A grain of size d grows to ``sqrt(d**2 + length**2)``
      while the metal cools down after its last solidification.
    - ``coarsening_length_limit``: the same with the metal at the liquidus for all of
      ``time_hot``, which is more than any reheating can do.

    **Columnar or equiaxed** is Hunt's criterion [1]_. New grains start at once at the
    nucleation undercooling, and grow with the growth law until the columnar front gets
    there. In a steady front of speed V and gradient G their radius is then the integral
    of the growth law from the nucleation to the tip undercooling, over G V. They fill the
    fraction ``1 - exp(-4/3 pi site_density radius**3)``. For a law ``a * undercooling
    ** n`` this is equation 36 of [2]_. The integral takes any law, so none is fitted.

    The answer hangs on the two nucleation inputs. The fraction of new grains, while it is
    small, is proportional to the site density. Two are published for In718. One is 5.4e12
    1/m^3: 206 grains counted in the 38.4 nL that an electron beam melted at one spot,
    which the authors call a lower bound [3]_. The other is 2.65e14 1/m^3: fitted, together
    with a growth law, to a map for castings, and used for powder beds melted by an
    electron beam [4]_. With either, 99.7 % or more of the points in the builds below are
    columnar. At 1e15 up to half of the points are mixed. At 1e16 none is equiaxed yet, and
    at 1e17 up to half are. The nucleation undercooling hardly matters until it comes close
    to that of the tips, 30 to 40 K there, and then it can rule out new grains altogether.
    The growth law counts as well: between four of them for In718 and Ni-5Nb the density
    that makes a point equiaxed differs 10 times at 0.08 m/s and 100 times at 0.2 m/s. Use
    ``vary`` to see what a range of inputs does, or ``equiaxed_site_density``. The steady
    state is an assumption too: in a melt pool the front speeds up all the way.

    A growth law has an end. Where the front is faster, the undercooling at the end is
    used, and a warning gives the share of such points. New grains there are more likely
    than the numbers say.

    **Spacing** is ``2.83 * (k Gamma dT D)**0.25`` by Hunt and ``4.3 * (Gamma dT D /
    k)**0.25`` by Kurz and Fisher, both times ``G**-0.5 V**-0.25`` [5]_ [6]_, with the
    partition coefficient k, the Gibbs-Thomson coefficient Gamma, the freezing range dT
    and the diffusivity D of an alloy with one solute. For several solutes the module uses
    its own extension, from the stability of a tip with all of them. Kurz-Fisher is 2.2
    times Hunt for Ni-5Nb. Both are for slow growth, where the diffusion length is much
    longer than the tip radius. In laser melting the two are alike.

    Against measured spacings of In718, in micrometers. The values are medians, for Ni-5Nb
    and small builds with the settings of each paper in ``ThermalMap``. The first is
    without a keyhole and the second with a ``column_share`` of 0.6. For builds with a *
    the width of the beam is assumed, because it was not found in the paper.

    =========================================  ==========  ==========  ===========
    Build                                      Measured    Hunt        Kurz-Fisher
    =========================================  ==========  ==========  ===========
    285 W, 0.96 m/s*, bottom of a track [7]_   0.3 to 0.6  0.47, 0.39  1.04, 0.86
    285 W, 0.96 m/s*, a part [7]_              1 to 2      0.67, 0.88  1.47, 1.94
    195 W, 1.2 m/s, a part [8]_                about 1     0.49, 0.70  1.08, 1.53
    95 W, 1.5 m/s*, a part [9]_                1.1         0.39, 0.50  0.86, 1.10
    130 W, 1.0 m/s*, a part [9]_               1.0         0.56, 0.97  1.22, 2.13
    85 W, 0.74 m/s, beam 30 um wide [10]_      0.1 to 0.2  0.42        0.92
    =========================================  ==========  ==========  ===========

    In parts made with common beams the measured spacing is 0.5 to 1.4 times that of
    Kurz-Fisher and 1 to 3 times that of Hunt. At the bottom of the track Hunt is the
    closer one, and for the narrow beam both are above the measurement. Simulated cells in
    three dimensions at about 1e7 K/m and 0.05 m/s are 0.62 [7]_ and 0.22 um [11]_ apart,
    where Hunt gives 0.8. So the formulas rank the places in a part, and for values within
    better than a factor of 2 to 3 they need calibration with a measured spacing.

    **Coarsening** uses the cooling rate at the liquidus all the way down. As metal cools
    more slowly later on, the length is somewhat too short, but most of the growth is
    within 100 K of the liquidus. With the Q and K_0 of the sheet of In718 it is 0.05 to
    0.3 um in these builds, and the limit 0.3 to 3 um. Even the limit only makes a grain of
    10 um one of 10.5 um. That K_0 has no known source. The Q equals that of a published
    study, but it is not confirmed that it came from there.

    **Growth direction** is that of the front. A dendrite grows along the <100> direction
    of its grain that is closest to it. See ``get_likely_texture``. For the part of [8]_,
    with lines turned by 67 degrees from layer to layer, that gives <100> within 1 degree
    of the build direction and no preference around it, which is what was measured. This
    is the only texture it was compared with.

    The estimates are no better than the map. Without ``column_share`` a map has melt pools
    that are too shallow for a keyhole.

    References
    ----------
    .. [1] J. D. Hunt, Materials Science and Engineering 65, 75-83, 1984. Not opened: the
       criterion was derived again and compared with [2]_.
    .. [2] V. S. Hariharan et al., "Interface response functions for multicomponent alloy
       solidification", arXiv:2303.07663, 2023. Also gives the two limits of the fraction.
    .. [3] A. T. Polonsky et al., "3D characterization of the columnar-to-equiaxed
       transition in additively manufactured Inconel 718", Superalloys 2020.
    .. [4] G. L. Knapp et al., Additive Manufacturing 25, 511-521, 2019.
    .. [5] S. Ghosh et al., "On the primary spacing and microsegregation of cellular
       dendrites in laser deposited Ni-Nb alloys", arXiv:1705.06669, 2017, equations 7 and
       8.
    .. [6] T. Keller et al., "Application of finite element, phase-field, and
       CALPHAD-based methods to additive manufacturing of Ni-based superalloys",
       arXiv:1705.02016, 2017, equations 6 and 7.
    .. [7] G. Boussinot et al., "Strongly out-of-equilibrium columnar solidification during
       the laser powder-bed fusion additive manufacturing process", arXiv:1809.09882, 2018.
    .. [8] M. Calandri et al., Materials 12, 1293, 2019.
    .. [9] L. Chechik and I. Todd, Additive Manufacturing Letters, 2023, doi
       10.1016/j.addlet.2023.100145.
    .. [10] S. Khademzadeh et al., Materials 15, 5231, 2022.
    .. [11] S. Ghosh, N. Ofori-Opoku and J. E. Guyer, arXiv:1707.05732, 2017.
    """

    def __init__(
        self,
        alloy,
        growth_law,
        site_density,
        nucleation_undercooling,
        max_undercooling=None,
        Q=None,
        K_0=None,
    ):
        if not 0 <= site_density < np.inf:
            raise ValueError("The site density must be finite and not negative.")
        if not 0 <= nucleation_undercooling < np.inf:
            raise ValueError(
                "The nucleation undercooling must be finite and not negative."
            )
        if (Q is None) != (K_0 is None):
            raise ValueError("Coarsening needs both Q and K_0.")
        if Q is not None and not (0 < Q < np.inf and 0 <= K_0 < np.inf):
            raise ValueError("Q must be above zero, and K_0 not negative.")
        self.alloy = alloy
        self.growth_law = growth_law
        self.site_density = site_density
        self.nucleation_undercooling = nucleation_undercooling
        self.max_undercooling = max_undercooling
        self.Q = Q
        self.K_0 = K_0
        self._table = _tabulate(growth_law, max_undercooling)

    def run(self, material):
        speed, gradient, direction, melted = self._read(material)
        size = np.where(np.isfinite(speed), gradient, np.nan)
        tip = self._get_tip_undercooling(speed)
        volume = self._get_volume(speed, size, self.nucleation_undercooling)
        fraction = -np.expm1(-self.site_density * volume)
        with np.errstate(divide="ignore"):
            needed = -np.log1p(-EQUIAXED_LIMIT) / volume
        hunt, kurz_fisher = get_spacings(self.alloy, size, speed)
        fields = {
            "growth_direction": Vector(direction, "p"),
            "tip_undercooling": tip,
            "equiaxed_fraction": fraction,
            "grain_kind": _get_kind(fraction, melted),
            "equiaxed_site_density": needed,
            "spacing_hunt": hunt,
            "spacing_kurz_fisher": kurz_fisher,
        }
        if self.Q is not None:
            fields.update(self._coarsen(material, speed * size))
        return material.create_fields(fields)

    def vary(self, material, site_densities, nucleation_undercoolings=None):
        """
        The shares of columnar, mixed and equiaxed points for other nucleation inputs.

        Parameters
        ----------
        material : Material
            With the fields that ``run`` needs.
        site_densities : array_like
            In 1/m^3.
        nucleation_undercoolings : array_like, optional
            In K. By default, only that of the model.

        Returns
        -------
        pandas.DataFrame
            One row for each pair, with the shares of the points whose front is known.
        """
        if nucleation_undercoolings is None:
            nucleation_undercoolings = [self.nucleation_undercooling]
        speed, gradient, _, _ = self._read(material)
        known = np.isfinite(speed)
        if not np.any(known):
            raise ValueError("No point has a known front speed and gradient.")
        rows = []
        for undercooling in np.atleast_1d(nucleation_undercoolings):
            volume = self._get_volume(speed[known], gradient[known], undercooling)
            for density in np.atleast_1d(site_densities):
                kind = _get_kind(-np.expm1(-density * volume), True)
                shares = [np.mean(kind == n) for n in (COLUMNAR, MIXED, EQUIAXED)]
                rows.append([density, undercooling, *shares])
        names = "site_density", "nucleation_undercooling", *KINDS[COLUMNAR:UNKNOWN]
        return pd.DataFrame(rows, columns=names)

    def _read(self, material):
        """Speed, gradient and direction of the front, NaN where one is unknown, and where
        there was melt."""
        self.verify_material(material, ["front_speed", "thermal_gradient"])
        speed = np.asarray(material.extract("front_speed"), dtype=float)
        vectors = material.extract("thermal_gradient")
        vectors = np.asarray(getattr(vectors, "components", vectors), dtype=float)
        gradient = np.linalg.norm(vectors, axis=1)
        known = (
            np.isfinite(speed) & np.isfinite(gradient) & (speed > 0) & (gradient > 0)
        )
        melted = known.copy()
        if "melt_count" in material.get_fields():
            melted |= np.asarray(material.extract("melt_count")) > 0
        speed = np.where(known, speed, np.nan)
        gradient = np.where(known, gradient, np.nan)
        fastest = self._table[1][-1]
        above = np.sum(speed[known] > fastest)
        if above:
            warnings.warn(
                f"At {above / known.sum():.0%} of the points the front is faster than "
                f"{fastest:.3g} m/s, where the growth law ends. The undercooling at that "
                "end is used there.",
                stacklevel=_find_caller(),
            )
        return speed, gradient, vectors / gradient[:, None], melted

    def _get_tip_undercooling(self, speed):
        undercoolings, speeds, _ = self._table
        # A growth law can be flat, and there its lowest undercooling counts
        rises = np.append(True, np.diff(speeds) > 0) & (speeds > 0)
        low, high = np.log(speeds[rises]), np.log(undercoolings[rises])
        return np.exp(np.interp(np.log(speed), low, high))

    def _get_volume(self, speed, gradient, nucleation_undercooling):
        """Volume of a new grain when the columnar front gets to it, in m^3."""
        undercoolings, _, integral = self._table
        tip = self._get_tip_undercooling(speed)
        grown = np.interp(tip, undercoolings, integral)
        grown -= np.interp(nucleation_undercooling, undercoolings, integral)
        grown = np.where(tip > nucleation_undercooling, np.maximum(grown, 0), 0 * tip)
        return 4 / 3 * np.pi * (grown / (gradient * speed)) ** 3

    def _coarsen(self, material, rate):
        liquidus = self.alloy.liquidus
        x = self.Q / (_GAS_CONSTANT * liquidus)
        # The integral of exp(-Q / (R T)) over T from 0 to the liquidus
        length = np.sqrt(self.K_0 * liquidus * expn(2, x) / rate)
        fields = {"coarsening_length": length}
        if "time_hot" in material.get_fields():
            hot = np.asarray(material.extract("time_hot"), dtype=float)
            hot = np.where(np.isfinite(rate), hot, np.nan)
            fields["coarsening_length_limit"] = np.sqrt(self.K_0 * np.exp(-x) * hot)
        return fields


def get_spacings(alloy, gradient, speed):
    """
    Spacing of the primary dendrites or cells by Hunt and by Kurz and Fisher, in m.

    See the notes of ``GrainEstimates`` for the formulas and how far off they are.

    Parameters
    ----------
    alloy : DiluteAlloy
    gradient : float or array_like
        In K/m.
    speed : float or array_like
        Of the front, in m/s.

    Returns
    -------
    tuple of 2 ndarray
        Hunt and Kurz-Fisher. NaN where the speed is below ``G D / (k dT)``, up to which
        a front has cells, to which the formulas do not apply, or is planar.
    """
    gradient, speed = np.asarray(gradient, float), np.asarray(speed, float)
    # k times the freezing range, for each solute
    parts = [s.slope * (s.k - 1) * s.content for s in alloy.solutes]
    diffusivities = [s.get_diffusivity(alloy.liquidus) for s in alloy.solutes]
    over_diffusivity = sum(p / d for p, d in zip(parts, diffusivities))
    has_dendrites = speed > gradient / over_diffusivity
    speed = np.where(has_dendrites, speed, np.nan)
    # Radius of a tip in slow growth, over 2 pi
    radius = np.sqrt(alloy.gibbs_thomson / (over_diffusivity * speed))
    hunt = 2.83 * np.sqrt(sum(parts) * radius / gradient)
    freezing_range = alloy.liquidus - alloy.solidus
    kurz_fisher = 4.3 * np.sqrt(freezing_range * radius / gradient)
    return hunt, kurz_fisher


def get_likely_texture(material, where=None, num_points=1000, seed=0):
    """
    The cube axes that fit the growth directions of many points best.

    Dendrites grow along <100>, and a grain keeps up with the front best where one of its
    <100> directions is close to the direction of growth. Over many layers a grain meets
    the growth directions of all places in a melt pool. This looks for the orientation
    with the smallest mean angle between the growth direction and the nearest <100>. It is
    the likely texture of a part in which grains grow on from layer to layer. It says
    nothing about how strong that texture is.

    Parameters
    ----------
    material : Material
        With the field ``thermal_gradient`` of ``ThermalMap`` or
        ``SolidificationConditions``.
    where : array_like of bool, optional
        Which points to use, such as the inside of a wall. By default, all that have a
        gradient.
    num_points : int, default 1000
        At most this many of them are used, picked at random.
    seed : int, default 0

    Returns
    -------
    dict
        - "axes": the three cube axes as rows, the one closest to the build direction z
          last.
        - "tilt": angle between that one and z in degrees. 0 is <100> along the build
          direction, 45 is <110> and 54.7 is <111>.
        - "misfit": mean angle in degrees between growth directions and the nearest axis.
        - "upright_misfit": the same for the best grain with a cube axis along z. If it is
          close to "misfit", <100> along the build direction is as likely.
        - "random_misfit": the same for random grains. If it is close to "misfit", there is
          no likely texture.

    Notes
    -----
    Directions that are all alike fix only one axis of the grain, and it can turn around
    that one. If they are far from z, the tilt is then that of any of these grains and
    changes with the seed: look for the axis along the directions instead.
    """
    vectors = material.extract("thermal_gradient")
    vectors = np.asarray(getattr(vectors, "components", vectors), dtype=float)
    if where is not None:
        where = np.asarray(where)
        if where.dtype != bool or where.shape != (len(vectors),):
            raise ValueError("where must have True or False for each point.")
        vectors = vectors[where]
    length = np.linalg.norm(vectors, axis=1)
    known = np.isfinite(length) & (length > 0)
    if not np.any(known):
        raise ValueError("None of the points has a thermal gradient.")
    directions = vectors[known] / length[known, None]
    rng = np.random.default_rng(seed)
    if len(directions) > num_points:
        directions = rng.choice(directions, num_points, replace=False, axis=0)

    grains = Rotation.random(4000, random_state=rng)
    misfits = _get_misfits(grains.as_matrix(), directions)
    best, misfit = grains[int(np.argmin(misfits))], misfits.min()
    for step in np.deg2rad([4, 2, 1, 0.5, 0.25]):
        turns = Rotation.from_rotvec(rng.normal(scale=step, size=(300, 3)))
        near = turns * best
        values = _get_misfits(near.as_matrix(), directions)
        if values.min() < misfit:
            best, misfit = near[int(np.argmin(values))], values.min()
    turned = Rotation.from_euler("z", np.arange(0, 90, 0.5)[:, None], degrees=True)
    values = _get_misfits(turned.as_matrix(), directions)
    upright = values.min()
    if upright <= misfit:
        best, misfit = turned[int(np.argmin(values))], upright

    axes = best.as_matrix()
    axes = axes[np.argsort(np.abs(axes[:, 2]))]
    axes *= np.where(axes[:, 2:] < 0, -1, 1)
    return {
        "axes": axes,
        "tilt": float(np.rad2deg(np.arccos(min(axes[2, 2], 1.0)))),
        "misfit": float(misfit),
        "upright_misfit": float(upright),
        "random_misfit": float(misfits.mean()),
    }


def _find_caller():
    """The stacklevel with which the function that warns points at the line that ran the
    model, whether through the Material, the model or one of its methods."""
    inside = {
        f.__code__.co_filename for f in (_find_caller, Model.__call__, Material.run)
    }
    frame, level = sys._getframe(1), 1
    while frame.f_back is not None and frame.f_code.co_filename in inside:
        frame, level = frame.f_back, level + 1
    return level


def _get_misfits(axes, directions):
    """Mean angle in degrees from the directions to the nearest axis of each grain."""
    nearest = np.abs(axes @ directions.T).max(axis=1)
    return np.rad2deg(np.arccos(np.minimum(nearest, 1.0))).mean(axis=1)


def _get_kind(fraction, melted):
    kind = np.where(melted, UNKNOWN, NOT_MELTED) * np.ones(fraction.shape, dtype=int)
    kind[np.isfinite(fraction)] = MIXED
    kind[fraction <= COLUMNAR_LIMIT] = COLUMNAR
    kind[fraction >= EQUIAXED_LIMIT] = EQUIAXED
    return kind


def _tabulate(law, end):
    """Undercoolings, speeds and the integral of the speed over the undercooling."""
    if end is None:
        if hasattr(law, "top"):
            end = law.top[0]
        else:
            limits = getattr(getattr(law, "record", None), "range", None)
            end = None if limits is None else limits[1]
    if end is None or not 0 < end < np.inf:
        raise ValueError(
            "The growth law does not say where it ends. Give max_undercooling, in K."
        )
    undercoolings = np.geomspace(1e-4 * end, end, 5000)
    speeds = np.asarray(law(undercoolings), dtype=float)
    # In a steep gradient a law can fall to zero well above an undercooling of zero
    if not (speeds[-1] > 0 and np.all(speeds >= 0) and np.all(np.isfinite(speeds))):
        raise ValueError("The speeds of the growth law must be above zero and finite.")
    if np.any(np.diff(speeds) < 0):
        raise ValueError("The speed of the growth law must not fall with undercooling.")
    integral = cumulative_trapezoid(speeds, undercoolings, initial=0)
    return undercoolings, speeds, integral
