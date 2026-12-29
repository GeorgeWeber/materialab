# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this
# file except in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.


"""
Growth speed of dendrites from the composition of the alloy.

Models of grain growth during solidification need the speed of a dendrite tip at a given
undercooling. This module computes it from the phase diagram and the diffusivities of a dilute
alloy with the model of Kurz, Giovanola, and Trivedi (KGT)::

    from materialite.alloy import ALLOYS, growth_law

    law = growth_law(ALLOYS["Ni-5Nb"], gradient=1.0e6)
    law(20.0)                   # speed in m/s at an undercooling of 20 K
    law.top                     # where the law ends: undercooling and speed
    fit = law.fit(0.01)         # fit.a, fit.b of speed = a * undercooling ** b

- the alloy: ``Solute``, ``DiluteAlloy``, and two examples in ``ALLOYS``;
- the tips: ``tip_kinetics``, ``absolute_stability``, ``constitutional_limit``, and ``ivantsov``;
- the growth law: ``growth_law``, ``TabulatedLaw``, and ``PowerLaw``.

Conventions:

- SI units, with compositions in wt% and temperatures in K.
- The slope of a liquidus is negative if the solute lowers the liquidus (k < 1), and positive if
  the solute raises it (k > 1).
- Undercooling is counted from the liquidus of the alloy.

Choices that change the result:

- Solute drag is on in full by default: the coefficient is the 24/35 of [1]_ (``SOLUTE_DRAG``). For Ni-5Nb
  at 2e6 K/m, going from ``drag=0`` to 24/35 raises the undercooling at 0.05 m/s from 29.3 to
  32.9 K, moves the end of the law from 0.193 to 0.263 m/s, and lowers the speed at 30 K from
  0.057 to 0.035 m/s.
- The trapping speed of Nb in Ni-5Nb is the highest of three values in [3]_, 0.62 m/s. With the
  others, 0.32 and 0.23 m/s, the law at 2e6 K/m ends at 0.182 and 0.149 m/s in place of
  0.263 m/s. See ``ALLOYS``.

What the model leaves out:

- The liquidus and solidus are straight lines, and solutes don't affect one another. An alloy far
  from dilute needs slopes fitted near its own liquidus.
- The crystal orientation, the anisotropy of the interface, flow of the melt, and the change from
  dendrites to cells.
- The model says that dendrites end at the speed of absolute stability. In experiments on a
  Ni-Mo-Al alloy, dendrites and cells were still found at higher speeds [1]_.

References
----------
.. [1] D. Tourret, J. Klemm-Toole, A. Eres Castellanos, B. Rodgers, et al., "Morphological
   stability of solid-liquid interfaces under additive manufacturing conditions", Acta
   Materialia 250, 118858, 2023. arXiv:2303.09137. Section 2 has the equations of the KGT model
   for several solutes and of solute trapping. Table 1 has the data of the Ni-Mo-Al alloy.
.. [2] J. C. Ramirez and C. Beckermann, "Examination of binary alloy free dendritic growth
   theories with a phase-field model", Acta Materialia 53, 1721-1736, 2005. Equations 1 to 8 are
   the model of Lipton, Kurz, and Trivedi (LKT) for a dendrite in undercooled melt, in two
   dimensions.
.. [3] S. Ghosh, N. Ofori-Opoku, and J. E. Guyer, "Simulation and analysis of gamma-Ni cellular
   growth during laser powder deposition of Ni-based superalloys", arXiv:1707.05732, 2017.
.. [4] Y. Yu, Y. Li, W. Yan, and F. Lin, "A multi-grid Cellular Automaton model for simulating
   dendrite growth and its application in additive manufacturing", arXiv:2105.11143, 2021.
"""

import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy.constants import R as GAS_CONSTANT
from scipy.special import exp1

# The solute drag coefficient of Tourret et al. 2023 goes from 0 (no drag) to 24/35 (full drag)
SOLUTE_DRAG = 24.0 / 35.0

# --------------------------------------------------------------------------------------------
# The alloy
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Solute:
    """
    One solute of a dilute alloy.

    Parameters
    ----------
    name : str
    content : float
        In wt%.
    k : float
        Equilibrium partition coefficient: content of the solid over content of the liquid.
    slope : float
        Slope of the liquidus in K/wt%.
    diffusivity : float
        In the liquid, in m^2/s. With an activation energy, this is the factor D0 of
        D0 * exp(-activation / (R T)).
    activation : float, default 0
        Activation energy of diffusion in J/mol.
    trapping_speed : float, optional
        Speed in m/s at which the interface starts to trap the solute, called V_D in the
        literature. By default, it is estimated from the diffusivity and the width of the
        interface of the alloy.
    """

    name: str
    content: float
    k: float
    slope: float
    diffusivity: float
    activation: float = 0.0
    trapping_speed: float | None = None

    def __post_init__(self):
        numbers = (
            self.content,
            self.k,
            self.slope,
            self.diffusivity,
            self.activation,
        )
        if not np.all(np.isfinite(numbers)):
            raise ValueError(
                f"The content, k, slope, diffusivity, and activation of {self.name} should be finite numbers"
            )
        if self.content < 0 or self.k <= 0 or self.k == 1 or self.diffusivity <= 0:
            raise ValueError(
                f"{self.name} needs a content of 0 or more, a k above 0 that isn't 1, and a diffusivity above 0"
            )
        if self.slope * (self.k - 1.0) < 0:
            raise ValueError(
                f"The slope {self.slope} and the k {self.k} of {self.name} contradict each other: the solidus would be above the liquidus"
            )
        if self.trapping_speed is not None and not self.trapping_speed > 0:
            raise ValueError(f"The trapping speed of {self.name} should be above 0")

    def get_diffusivity(self, temperature):
        """Diffusivity in the liquid in m^2/s at a temperature in K."""
        temperature = np.asarray(temperature, dtype=float)
        return self.diffusivity * np.exp(
            -self.activation / (GAS_CONSTANT * temperature)
        )


@dataclass(frozen=True)
class DiluteAlloy:
    """
    An alloy with straight liquidus and solidus lines.

    Parameters
    ----------
    name : str
    solutes : tuple of Solute
        At least one needs a content and a slope that aren't 0. A pure metal is refused.
    solvent_melting : float
        Temperature in K at which the liquidus lines meet without solute. For an alloy that isn't
        very dilute, this is a fitted number and not the melting point of the pure metal. See
        ``from_liquidus``.
    gibbs_thomson : float
        Gibbs-Thomson coefficient in K m.
    kinetic_coefficient : float, default infinity
        Speed of the interface in m/s for each K of attachment undercooling. The default is an
        interface that needs none.
    interface_width : float, default 1e-9
        In m, for the estimate of the trapping speed of solutes that don't give one. The default
        is the order of magnitude used in [1]_.
    latent_heat, heat_capacity, thermal_diffusivity : float, optional
        Of the liquid, in J/kg, J/(kg K), and m^2/s. Only needed for free dendrites.
    """

    name: str
    solutes: tuple
    solvent_melting: float
    gibbs_thomson: float
    kinetic_coefficient: float = np.inf
    interface_width: float = 1.0e-9
    latent_heat: float | None = None
    heat_capacity: float | None = None
    thermal_diffusivity: float | None = None

    def __post_init__(self):
        if not any(s.slope * s.content for s in self.solutes):
            raise ValueError(
                f"{self.name} needs at least one solute with a content and a slope that aren't 0"
            )
        if not np.isfinite(self.solvent_melting):
            raise ValueError(
                f"The melting temperature of {self.name} should be a finite number"
            )
        if not 0 < self.gibbs_thomson < np.inf:
            raise ValueError(
                f"The Gibbs-Thomson coefficient of {self.name} should be above 0 and finite"
            )
        if not self.kinetic_coefficient > 0:
            raise ValueError(
                f"The kinetic coefficient of {self.name} should be above 0. It is infinite for an interface that needs no undercooling"
            )
        if not 0 < self.interface_width < np.inf:
            raise ValueError(
                f"The interface width of {self.name} should be above 0 and finite"
            )

    @classmethod
    def from_liquidus(cls, name, solutes, liquidus, gibbs_thomson, **others):
        """Make an alloy from its liquidus temperature in K, instead of ``solvent_melting``."""
        melting = liquidus - sum(s.slope * s.content for s in solutes)
        return cls(name, tuple(solutes), melting, gibbs_thomson, **others)

    def with_composition(self, **contents):
        """
        The same phase diagram with other contents in wt%, such as ``with_composition(Nb=4.8)``.

        The liquidus moves along its slopes. Solutes that aren't named keep their content.
        """
        unknown = set(contents) - {s.name for s in self.solutes}
        if unknown:
            raise ValueError(f"{self.name} has no solute {sorted(unknown)}")
        solutes = tuple(
            replace(s, content=contents.get(s.name, s.content)) for s in self.solutes
        )
        label = ", ".join(f"{name}={value:g}" for name, value in contents.items())
        return replace(self, solutes=solutes, name=f"{self.name} ({label})")

    @property
    def liquidus(self):
        """Liquidus temperature in K."""
        return self.solvent_melting + sum(s.slope * s.content for s in self.solutes)

    @property
    def solidus(self):
        """Equilibrium solidus temperature in K, from straight lines."""
        return self.solvent_melting + sum(
            s.slope * s.content / s.k for s in self.solutes
        )


# --------------------------------------------------------------------------------------------
# Dendrite tips
# --------------------------------------------------------------------------------------------


def ivantsov(peclet):
    """
    Ivantsov function P exp(P) E1(P) of a Peclet number, with E1 the exponential integral.

    It is the build-up of solute (or heat) in front of a parabolic tip: 0 for slow tips and 1
    for fast ones. Equation 9 of [1]_.
    """
    p = np.asarray(peclet, dtype=float)
    # exp(P) overflows for large P. The asymptotic series of E1 is exact to rounding there
    small = np.minimum(p, 300.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        direct = np.where(p > 0, small * np.exp(small) * exp1(small), 0.0)
    inverse, series, term = 1.0 / np.maximum(p, 300.0), 1.0, 1.0
    for n in range(1, 8):
        term = -term * n * inverse
        series = series + term
    return np.where(p < 300.0, direct, series)


@dataclass(frozen=True)
class TipCurve:
    """
    Steady dendrite tips over a range of speeds, from ``tip_kinetics``.

    Attributes
    ----------
    alloy : DiluteAlloy
    gradient : float
        Temperature gradient in K/m.
    speed : numpy.ndarray
        In m/s. The other arrays have one value for each speed.
    radius : numpy.ndarray
        Of the tip in m. It is infinite where the front is planar.
    solutal, curvature, attachment, thermal : numpy.ndarray
        Parts of the undercooling in K.
    """

    alloy: DiluteAlloy
    gradient: float
    speed: np.ndarray
    radius: np.ndarray
    solutal: np.ndarray
    curvature: np.ndarray
    attachment: np.ndarray
    thermal: np.ndarray

    @property
    def undercooling(self):
        """Total undercooling below the liquidus of the alloy in K."""
        return self.solutal + self.curvature + self.attachment + self.thermal

    @property
    def planar(self):
        """Whether the front is planar, so that there is no tip."""
        return np.isinf(self.radius)


def tip_kinetics(
    alloy, speed, gradient=0.0, free=False, trapping=True, drag=SOLUTE_DRAG
):
    """
    Radius and undercooling of dendrite tips that grow at given speeds.

    The tip is a paraboloid. Its radius is the shortest wavelength at which a flat front would
    be unstable (marginal stability).

    Parameters
    ----------
    alloy : DiluteAlloy
    speed : float or array_like
        In m/s.
    gradient : float, default 0
        Temperature gradient in K/m. It isn't used for free dendrites.
    free : bool, default False
        False for a columnar dendrite in a temperature gradient (KGT), and True for an equiaxed
        dendrite that gives its latent heat to the undercooled melt around it (LKT). Free
        dendrites are not validated: see the Notes.
    trapping : bool, default True
        Whether partition coefficients and slopes depend on the speed of the interface.
    drag : float, default 24/35
        Solute drag coefficient, from 0 for no solute drag to 24/35 for full drag [1]_. The
        choice matters at high speeds. For Ni-5Nb at 2e6 K/m, 0 and 24/35 give undercoolings of
        29.3 and 32.9 K at 0.05 m/s.

    Returns
    -------
    TipCurve

    Notes
    -----
    A columnar tip solves equations 5 to 9 of [1]_, with the sum over the solutes::

        4 pi^2 Gamma / R^2 + (2 / R) sum(P m c (1 - k) xi / (1 - (1 - k) Iv(P))) + G = 0
        P = R V / (2 D)
        xi = 1 - 2 k / (sqrt(1 + (2 pi / P)^2) - 1 + 2 k)
        T = T_M + sum(m c / (1 - (1 - k) Iv(P))) - 2 Gamma / R - V / mu

    The last term is the attachment undercooling, which equations 14 and 15 of [1]_ give for a
    planar front. The dependence of D on temperature, and of k and m on speed, are equations 10
    to 13 of [1]_.

    There is no tip at speeds near and below ``constitutional_limit`` and above
    ``absolute_stability``. The front is planar there, at the solidus for its speed (equation 14
    of [1]_). Just above the first limit, real fronts are cellular, but the model has no
    tip for them.

    For a free dendrite, the heat of the tip takes the place of the gradient, as in equations 5
    to 8 of [2]_ for equal conductivities of solid and liquid. With P the Peclet number of
    heat, G becomes ``-(L / c) P xi / R`` with ``xi = 1 - 1 / sqrt(1 + (2 pi / P)^2)``, and the
    undercooling has the additional part ``(L / c) Iv(P)``. [2]_ is for two dimensions. Here, the
    Ivantsov function and the 2 Gamma / R are those of three. The stability constant is
    1 / (4 pi^2), which is the one in the first equation above. Trapping and attachment, which
    [2]_ doesn't consider, are the same as for a columnar tip. That combination is this module's
    own. It has not been validated against experiments or published results.
    """
    V = np.atleast_1d(np.asarray(speed, dtype=float))
    G = 0.0 if free else float(gradient)
    if not np.all(V > 0) or not G >= 0:
        raise ValueError("Speeds should be above 0, and the gradient 0 or more")
    heat = (alloy.latent_heat, alloy.heat_capacity, alloy.thermal_diffusivity)
    if free and (None in heat or not (heat[0] >= 0 and heat[1] > 0 and heat[2] > 0)):
        raise ValueError(
            f"A free dendrite needs the latent heat, heat capacity, and thermal diffusivity of {alloy.name}, none of them negative"
        )
    T, planar = np.full(V.shape, alloy.liquidus), np.zeros(V.shape, dtype=bool)
    for _ in range(100):
        # The floor only keeps the diffusivity above zero while the temperature settles
        interface = _interface(alloy, V, np.maximum(T, 300.0), trapping, drag)
        R = _tip_radius(V, G, alloy, interface, free)
        # A front found planar stays so, or it could flip back and forth with D(T)
        planar |= np.isinf(R)
        R = np.where(planar, np.inf, R)
        solutal = np.zeros_like(V)
        for s, D, k, slope in interface:
            build_up = np.where(planar, 1.0, ivantsov(_peclet(R, V, D)))
            solutal += s.content * (s.slope - slope / (1.0 - (1.0 - k) * build_up))
        curvature = 2.0 * alloy.gibbs_thomson / R
        attachment = V / alloy.kinetic_coefficient
        new = alloy.liquidus - solutal - curvature - attachment
        change = np.max(np.abs(new - T))
        # Only diffusivities that depend on temperature need more than one pass
        if change < 1.0e-6 or not any(s.activation for s in alloy.solutes):
            break
        T = 0.5 * (T + new)
    else:
        warnings.warn(
            f"The tip temperatures of {alloy.name} still changed by {change:.1e} K after 100 passes"
        )
    thermal = np.zeros_like(V)
    if free:
        build_up = ivantsov(_peclet(R, V, alloy.thermal_diffusivity))
        thermal = alloy.latent_heat / alloy.heat_capacity * build_up
    return TipCurve(alloy, G, V, R, solutal, curvature, attachment, thermal)


def absolute_stability(alloy, trapping=True, drag=SOLUTE_DRAG):
    """
    Speed in m/s above which a planar front is stable, so that dendrites end.

    Equation 4 of [1]_: the sum of D m (k - 1) c / k^2 over the solutes, divided by the
    Gibbs-Thomson coefficient. Diffusivities are those at the liquidus.

    Parameters
    ----------
    alloy : DiluteAlloy
    trapping : bool, default True
        Whether to use the partition coefficients and slopes at that speed, instead of those at
        equilibrium.
    drag : float, default 24/35
        Solute drag coefficient, as in ``tip_kinetics``. It has no effect without trapping.

    Returns
    -------
    float
    """

    def limit(V):
        parts = _interface(alloy, V, alloy.liquidus, trapping, drag)
        total = sum(D * m * s.content * (k - 1.0) / k**2.0 for s, D, k, m in parts)
        return float(total) / alloy.gibbs_thomson

    if not trapping:
        return limit(1.0)
    low, high = -12.0, np.log10(limit(1.0e-12)) + 1.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        if limit(10.0**middle) > 10.0**middle:
            low = middle
        else:
            high = middle
    return float(10.0**low)


def constitutional_limit(alloy, gradient):
    """
    Speed in m/s below which a planar front is stable in a temperature gradient in K/m.

    The criterion of constitutional undercooling, equation 3 of [1]_: the gradient divided by the
    sum of m (k - 1) c / (D k) over the solutes. Diffusivities are those at the liquidus.
    """
    parts = _interface(alloy, 1.0, alloy.liquidus, trapping=False)
    return float(
        gradient / sum(m * s.content * (k - 1.0) / (k * D) for s, D, k, m in parts)
    )


# --------------------------------------------------------------------------------------------
# Growth laws
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PowerLaw:
    """
    The growth law ``speed = a * undercooling ** b``, in m/s and K.

    It can be called with an array of undercoolings. The speed is 0 at and below 0 K.

    Parameters
    ----------
    a, b : float
    speeds : tuple of 2 floats, optional
        For a fit, the range of speeds that it used. The law has no end of its own.
    speed_error : float, optional
        For a fit, the largest relative error of the speed at a given undercooling in that range.
    undercooling_error : float, optional
        For a fit, the largest error of the undercooling in K at a given speed in that range.
    """

    a: float
    b: float
    speeds: tuple | None = None
    speed_error: float | None = None
    undercooling_error: float | None = None

    def __call__(self, undercooling):
        return self.a * np.maximum(undercooling, 0.0) ** self.b

    def undercooling(self, speed):
        """Undercooling in K at which tips grow at a speed in m/s."""
        return (np.asarray(speed, dtype=float) / self.a) ** (1.0 / self.b)


@dataclass(eq=False)
class TabulatedLaw:
    """
    A growth law as a table, from ``growth_law``.

    It can be called with an array of undercoolings in K and returns speeds in m/s, which never
    decrease with undercooling. It is therefore a ``tip_speed`` for ``SolidificationModel``.

    Parameters
    ----------
    undercoolings, speeds : array_like
        Points of the law in K and m/s. Both must increase. Between them, the law is a straight
        line in the logarithms.
    above : str, default "warn"
        What a call does with undercoolings above the last point, where the law has no answer (see
        ``top``):

        - "warn": use the last speed, and warn in every call in which this happens;
        - "hold": use the last speed without a warning;
        - "raise": raise a ValueError.

        Use "warn" in ``SolidificationModel``. A grain that is tilted from the gradient grows at
        a larger undercooling than the front, so "raise" can stop a run whose front speed is
        well below the last speed.
    complete : bool, default False
        Whether the last point is where dendrite tips have their largest undercooling. If False,
        the table just stops there, and faster tips may have a larger undercooling.

    Notes
    -----
    The last speed is held, and not extrapolated, because the model has no tips with a larger
    undercooling. A columnar front that is driven faster than that falls further and further
    behind the liquidus, and its undercooling means nothing.

    The law doesn't remember that it warned. The warning filters of Python decide how often it is
    shown: by default, once for each line of code that calls the law, however many calls that line
    makes. ``warnings.simplefilter("always")`` shows it for every call.

    A model that searches for the undercooling of a given speed should use ``undercooling``, which
    never warns or raises. A search that calls the law at undercoolings that it then doesn't use,
    such as one for the length of a time step, can stay at or below ``top`` or use
    ``dataclasses.replace(law, above="hold")``.

    Below the first point, the law goes on with the slope of the first interval, down to a speed
    of 0 at 0 K. In a steep temperature gradient, the first point is the smallest undercooling at
    which there are dendrites, and the speed falls to almost 0 just below it.
    """

    undercoolings: np.ndarray
    speeds: np.ndarray
    above: str = "warn"
    complete: bool = False

    def __post_init__(self):
        if self.above not in ("warn", "hold", "raise"):
            raise ValueError(
                f'above should be "warn", "hold", or "raise", not {self.above}'
            )
        self.undercoolings = np.asarray(self.undercoolings, dtype=float)
        self.speeds = np.asarray(self.speeds, dtype=float)
        for values in (self.undercoolings, self.speeds):
            if values.ndim != 1 or len(values) < 2 or not values[0] > 0:
                raise ValueError("A law needs at least 2 points, all above 0")
            if not np.all(np.diff(values) > 0):
                raise ValueError("The points of a law must increase")
        if len(self.undercoolings) != len(self.speeds):
            raise ValueError("A law needs as many undercoolings as speeds")

    @property
    def top(self):
        """
        Undercooling in K and speed in m/s of the last point.

        If ``complete`` is True, this is where dendrite tips have their largest undercooling.
        Faster tips, up to absolute stability, have a smaller undercooling, so there is no speed
        for a larger one. If ``complete`` is False, it is only the end of the table, such as the
        highest speed that ``growth_law`` looked at. The undercooling of free dendrites can rise
        without end, and then their law ends in this way.
        """
        return float(self.undercoolings[-1]), float(self.speeds[-1])

    def __call__(self, undercooling):
        undercooling = np.asarray(undercooling, dtype=float)
        if self.above != "hold" and np.any(undercooling > self.undercoolings[-1]):
            place = f"{self.top[0]:.3g} K and {self.top[1]:.3g} m/s"
            if self.complete:
                end = f"the largest undercooling of a dendrite tip, at {place}"
            else:
                end = f"the end of its table, at {place}. Dendrites may go on above it"
            if self.above == "raise":
                raise ValueError(
                    f"The growth law was asked for {np.max(undercooling):.3g} K, which is above {end}."
                )
            # The same text in every call, so that Python can recognize a repeated warning
            warnings.warn(
                f"The growth law was asked for an undercooling above {end}. The speed at that point is used instead.",
                stacklevel=2,
            )
        return _read(undercooling, self.undercoolings, self.speeds)

    def undercooling(self, speed):
        """
        Undercooling in K at which tips grow at a speed in m/s.

        It is infinite for speeds above the last point, which the law doesn't reach at any
        undercooling. There is no warning or error for them, whatever ``above`` is.
        """
        speed = np.asarray(speed, dtype=float)
        found = _read(speed, self.speeds, self.undercoolings)
        # Not above the last point by a rounding error, which a call would take as above the law
        found = np.minimum(found, self.undercoolings[-1])
        return np.where(speed > self.speeds[-1], np.inf, found)[()]

    def fit(self, slowest, fastest=None):
        """
        Fit a power law, for models that need one.

        The fit is a straight line by least squares in the logarithms, with speeds spaced
        evenly. The numbers a and b depend on the range and trade off against each other, so
        compare laws by their undercoolings and not by a and b.

        Parameters
        ----------
        slowest : float
            Lowest speed of the fit in m/s.
        fastest : float, optional
            Highest speed of the fit in m/s. The default is the end of the law.

        Returns
        -------
        PowerLaw
            With the largest errors of the fit.
        """
        first, last = float(self.speeds[0]), float(self.speeds[-1])
        fastest = last if fastest is None else float(fastest)
        if not first <= slowest < fastest <= last:
            raise ValueError(
                f"The law covers speeds from {first:.3g} to {last:.3g} m/s, not {slowest:.3g} to {fastest:.3g}"
            )
        speed = np.clip(np.geomspace(slowest, fastest, 100), slowest, fastest)
        undercooling = self.undercooling(speed)
        b, log_a = np.polyfit(np.log(undercooling), np.log(speed), 1)
        law = PowerLaw(float(np.exp(log_a)), float(b))
        return replace(
            law,
            speeds=(float(slowest), fastest),
            speed_error=float(np.max(np.abs(law(undercooling) / speed - 1.0))),
            undercooling_error=float(
                np.max(np.abs(law.undercooling(speed) - undercooling))
            ),
        )


def growth_law(
    alloy, gradient, above="warn", speeds=(1.0e-6, 10.0), num_speeds=400, **options
):
    """
    Speed of dendrite tips against undercooling for an alloy.

    The law is the part of the curve from ``tip_kinetics`` on which speed and undercooling rise
    together. In a temperature gradient, the undercooling first falls with speed, then rises, and
    falls again near absolute stability. The law runs from the lowest to the highest point, with
    more speeds around both.

    Parameters
    ----------
    alloy : DiluteAlloy
    gradient : float
        Temperature gradient in K/m. It matters for slow tips and hardly for fast ones.
    above : str, default "warn"
        What the law does above its end: "warn", "hold", or "raise". See ``TabulatedLaw``.
    speeds : tuple of 2 floats, default (1e-6, 10)
        Range of speeds in m/s in which to look for tips.
    num_speeds : int, default 400
        Number of speeds, spaced evenly in the logarithm.
    **options
        ``free``, ``trapping``, and ``drag`` of ``tip_kinetics``. The solute drag matters: for
        Ni-5Nb at 2e6 K/m, drags of 0 and the default 24/35 give 0.057 and 0.035 m/s at 30 K,
        and laws that end at 0.193 and 0.263 m/s. ``free=True`` is not validated.

    Returns
    -------
    TabulatedLaw
        Undercoolings count from the liquidus of the alloy. Use that liquidus in the model that
        the law is given to. The law is ``complete`` if its end lies within ``speeds``.

    Notes
    -----
    The law can be far from a power law that is used in its place. For Ni-5Nb at 2e6 K/m and an
    undercooling of 30 K, it gives 0.035 m/s, which is about six times the 0.0058 m/s of
    ``1.09e-10 * undercooling ** 5.23``. The ratio changes with undercooling: it is 39 at 10 K,
    12 at 20 K, and 4.4 at 40 K. Neither law has been validated for Inconel 718.

    Between its points, the law is off from ``tip_kinetics`` by less than 0.5 % in speed at a given
    undercooling, and by less than 0.004 K at a given speed. These are the largest errors for the
    two alloys in ``ALLOYS`` with the default speeds, at gradients of 0, 1e5, 2e6, and 1e7 K/m.
    """
    grid = np.geomspace(*speeds, num_speeds)
    curve = tip_kinetics(alloy, grid, gradient, **options)
    undercooling = np.where(curve.planar, np.nan, curve.undercooling)
    if not np.all(curve.planar):
        # The curve is flat at both ends of the law, so small errors of the undercooling are large
        # ones of the speed there
        more = [
            np.geomspace(grid[max(i - 1, 0)], grid[min(i + 1, num_speeds - 1)], 42)
            for i in _rising_part(undercooling)
        ]
        more = np.setdiff1d(np.concatenate([more[0][1:-1], more[1][1:-1]]), grid)
        extra = tip_kinetics(alloy, more, gradient, **options)
        grid = np.concatenate([grid, more])
        undercooling = np.concatenate(
            [undercooling, np.where(extra.planar, np.nan, extra.undercooling)]
        )
        order = np.argsort(grid)
        grid, undercooling = grid[order], undercooling[order]
        first, last = _rising_part(undercooling)
        complete = last < len(grid) - 1
        tips = first + np.flatnonzero(np.isfinite(undercooling[first : last + 1]))
        undercooling, speed = undercooling[tips], grid[tips]
    else:
        speed = np.array([])
    if len(speed) < 3:
        raise ValueError(
            f"{alloy.name} has no dendrites that grow faster with undercooling at {gradient:.3g} K/m and {speeds[0]:.3g} to {speeds[1]:.3g} m/s"
        )
    rising = np.ones(len(speed), dtype=bool)
    rising[1:] = undercooling[1:] > np.maximum.accumulate(undercooling)[:-1]
    return TabulatedLaw(undercooling[rising], speed[rising], above, complete)


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def _rising_part(undercooling):
    """First and last point of the law on a curve that is NaN where the front is planar."""
    first = int(np.nanargmin(undercooling))
    return first, first + int(np.nanargmax(undercooling[first:]))


def _read(x, known, wanted):
    """Values on a table that is straight in the logarithms, and held above its last point."""
    with np.errstate(divide="ignore"):
        log_x = np.log(np.maximum(x, 0.0))
    log_known, log_wanted = np.log(known), np.log(wanted)
    slope = (log_wanted[1] - log_wanted[0]) / (log_known[1] - log_known[0])
    below = log_wanted[0] + slope * (log_x - log_known[0])
    inside = np.interp(log_x, log_known, log_wanted)
    return np.exp(np.where(log_x < log_known[0], below, inside))


def _interface(alloy, V, T, trapping=True, drag=0.0):
    """Each solute with its D, k, and slope at a front of speed V and temperature T."""
    V = np.asarray(V, dtype=float)
    if not 0.0 <= drag <= SOLUTE_DRAG:
        raise ValueError("The solute drag coefficient should be from 0 to 24/35")
    parts = []
    for s in alloy.solutes:
        D = s.get_diffusivity(T) * np.ones_like(V)
        k, slope = s.k * np.ones_like(V), s.slope * np.ones_like(V)
        if trapping:
            # Equations 11 to 13 of Tourret et al.
            limit = s.trapping_speed
            if limit is None:
                limit = 0.207 * np.log(1.0 / s.k) / (1.0 - s.k)
                limit = limit * D / alloy.interface_width
            k = (s.k + V / limit) / (1.0 + V / limit)
            change = 1.0 - k + (k + (1.0 - k) * drag) * np.log(k / s.k)
            slope = s.slope * change / (1.0 - s.k)
        parts.append((s, D, k, slope))
    return parts


def _peclet(R, V, D):
    return R * V / (2.0 * D)


def _solutal_stability(peclet, k):
    """Stability function of the solute: 1 for slow tips and 0 for fast ones."""
    square = (2.0 * np.pi / np.asarray(peclet)) ** 2.0
    # sqrt(1 + square) - 1, without the loss of digits for fast tips
    root = square / (1.0 + np.sqrt(1.0 + square))
    return root / (root + 2.0 * k)


def _thermal_stability(peclet):
    """Stability function of the heat, for equal conductivities of solid and liquid."""
    return 1.0 - 1.0 / np.sqrt(1.0 + (2.0 * np.pi / np.asarray(peclet)) ** 2.0)


def _balance(R, V, G, alloy, interface, free):
    """Left side of the condition of marginal stability, in K/m."""
    total = 4.0 * np.pi**2.0 * alloy.gibbs_thomson / R**2.0 + G
    for s, D, k, slope in interface:
        P = _peclet(R, V, D)
        gradient = V / D * slope * s.content * (1.0 - k) / (1 - (1 - k) * ivantsov(P))
        total = total + gradient * _solutal_stability(P, k)
    if free:
        P = _peclet(R, V, alloy.thermal_diffusivity)
        gradient = alloy.latent_heat / alloy.heat_capacity * P / R
        total = total - gradient * _thermal_stability(P)
    return total


def _tip_radius(V, G, alloy, interface, free):
    """Smallest radius that solves the balance for each speed, infinite if there is none."""
    columns = [(s, D[:, None], k[:, None], m[:, None]) for s, D, k, m in interface]

    def balance(R):
        return _balance(R, V[:, None], G, alloy, columns, free)

    rows = np.arange(V.size)
    grid = np.broadcast_to(np.logspace(-10.0, 0.0, 301), (V.size, 301))
    value = balance(grid)
    # Near the ends of the tips, the unstable radii are close together: look again around the
    # lowest value
    lowest = np.clip(np.argmin(value, axis=1), 1, 299)
    fine = np.geomspace(grid[rows, lowest - 1], grid[rows, lowest + 1], 41, axis=1)
    grid = np.concatenate([grid, fine], axis=1)
    value = np.concatenate([value, balance(fine)], axis=1)
    order = np.argsort(grid, axis=1)
    grid = np.take_along_axis(grid, order, axis=1)
    unstable = np.take_along_axis(value, order, axis=1) < 0
    first = np.maximum(np.argmax(unstable, axis=1), 1)
    low, high = np.log(grid[rows, first - 1]), np.log(grid[rows, first])
    for _ in range(50):
        middle = 0.5 * (low + high)
        stable = balance(np.exp(middle)[:, None])[:, 0] > 0
        low, high = np.where(stable, middle, low), np.where(stable, high, middle)
    return np.where(np.any(unstable, axis=1), np.exp(0.5 * (low + high)), np.inf)


# --------------------------------------------------------------------------------------------
# Examples
# --------------------------------------------------------------------------------------------

# Nickel with 5 wt% niobium, which [3] and [4] use in the place of Inconel 718
_NI_NB = DiluteAlloy.from_liquidus(
    "Ni-5Nb",
    # Table 1 of [3], and Table 4 of [4]. The trapping speed was fitted in [3] to simulations
    # of cells in three dimensions and is also used in [4]. It is the highest of three: [3] also
    # has 0.32 m/s from cells in two dimensions and 0.23 m/s from a planar front
    [Solute("Nb", 5.0, k=0.48, slope=-10.5, diffusivity=3.0e-9, trapping_speed=0.62)],
    liquidus=1609.0,  # of Inconel 718, Table 2 of [4]. For Ni-5Nb, [3] has 1637 K
    gibbs_thomson=3.65e-7,  # Table 1 of [3], and Table 4 of [4]
    kinetic_coefficient=0.7,  # of pure nickel along <100>, Table 1 of [1]
    # Of Inconel 718, Table 2 of [4]
    latent_heat=2.1e5,
    heat_capacity=720.0,
    thermal_diffusivity=29.0 / (8190.0 * 720.0),
)

# All from Table 1 of [1]
_NI_MO_AL = DiluteAlloy(
    "Ni-22.2Mo-2.8Al",
    (
        Solute("Mo", 22.2, k=0.859, slope=-4.52, diffusivity=1.60e-9),
        Solute(
            "Al",
            2.8,
            k=0.861,
            slope=-13.2,
            diffusivity=1.86e-7,
            activation=63.68e3,
        ),
    ),
    solvent_melting=1812.0,
    gibbs_thomson=2.49e-7,
    kinetic_coefficient=0.7,
    interface_width=1.0e-9,
)

#: Two alloys with data from the references at the top of this module: "Ni-5Nb", a stand-in for
#: Inconel 718, and "Ni-22.2Mo-2.8Al". The undercooling of the first doesn't depend on its liquidus.
#: Its trapping speed of 0.62 m/s is the highest of three values in [3]: 0.62 m/s from simulated
#: cells in three dimensions, 0.32 m/s in two, and 0.23 m/s for a planar front. At 2e6 K/m, its
#: law ends at 0.263, 0.182, and 0.149 m/s with them.
ALLOYS = {alloy.name: alloy for alloy in (_NI_NB, _NI_MO_AL)}
