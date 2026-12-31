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

"""Fit the unknown numbers of any simulation to measured data.

    found = fit(simulate, measured, guess, materials=materials, error=2.0)
    print(found)

`simulate(material, **numbers)` is any function that returns what the measurement
would have been.  Nothing is assumed about what happens inside it, and no
derivatives are needed.  Three ideas keep the number of simulations small and the
stated ranges honest:

1. Every simulation already made teaches the slope of the simulation with respect
   to its numbers (a secant update [1]), so a step costs one simulation instead of
   one per unknown.  The search stops when the next step is far inside the range.
2. Random grains make a simulation noisy.  The search uses one material; the best
   fit is then replayed on the others.  Each one asks for a small shift of the
   numbers, and the spread of the shifts is the part of the ranges that comes
   from the grains.  If together they move the answer by more than its range,
   they are replayed once more at the new answer.
3. The slope used for the ranges is measured across the ranges: the simulation is
   run at both ends of every axis of the error ellipsoid.  How much the two ends
   disagree with a straight line widens the ranges.

[1] C. G. Broyden, A class of methods for solving nonlinear simultaneous equations,
    Mathematics of Computation 19 (1965) 577-593.
"""

import numpy as np
from scipy import stats

__all__ = ["fit", "Fit"]

_Z95 = stats.norm.ppf(0.975)


def fit(
    simulate, measured, guess, materials=None, error=None, bounds=None, max_runs=200
):
    """
    Find the numbers that make a simulation reproduce a measurement.

    Parameters
    ----------
    simulate : callable
        ``simulate(material, **numbers)``, or ``simulate(**numbers)`` when no
        materials are given.  Returns an array or tensor shaped like `measured`,
        or a dictionary of them with the keys of `measured`.
    measured : array_like, tensor or dict
        The measurement.  Use a dictionary to fit several tests together.
    guess : dict
        A starting value for each unknown number.  A positive guess is fitted on a
        logarithmic scale unless its lower bound allows zero.
    materials : list, optional
        Materials that differ only by chance, for example the same recipe with
        other random grains.  The differences between them become part of the
        ranges, so give at least five.  Each is handed to `simulate` as it is.
    error : float, array_like or dict, optional
        Standard deviation of the measurement.  If not given it is estimated from
        the misfit, which then also holds whatever the simulation cannot reproduce.
    bounds : dict, optional
        ``{name: (low, high)}``.  Without bounds, a number is assumed to lie within
        a factor of about 20 of its guess.
    max_runs : int, default 200
        Most simulations the search may use.

    Returns
    -------
    Fit
        Print it.  See `Fit` for what it holds.

    Notes
    -----
    The ranges cover the measurement error and the scatter between the materials
    given.  They do not cover a simulation that is wrong in the same way for all
    of them: blocks that are too coarse or too small to behave like the specimen
    shift every number, and no range shows it.  Repeat the fit on finer blocks to
    see how much.

    Examples
    --------
    Two tensile tests at different rates, and the three numbers of a flow rule::

        def simulate(material, strength, hardening, exponent):
            ...  # run both tests on the material with these numbers
            return {"slow": slow_stress, "fast": fast_stress}

        found = fit(
            simulate,
            measured={"slow": measured_slow, "fast": measured_fast},
            guess={"strength": 100.0, "hardening": 500.0, "exponent": 10.0},
            materials=materials,
            error=2.0,
        )
        print(found)
        found.values["strength"], found.ranges["strength"]
    """
    problem = _Problem(simulate, measured, guess, materials, error, bounds)
    size = len(problem.names)
    z = np.zeros(size)
    r = problem(z)
    J = np.empty((len(r), size))
    for i in range(size):
        step = np.zeros(size)
        step[i] = 0.1 if problem.high[i] >= 0.1 else -0.1
        J[:, i] = (problem(step) - r) / step[i]

    for _ in range(3):
        z, r, J = _descend(problem, z, r, J, max_runs)
        R = np.array([r] + [problem(z, k) for k in range(1, problem.repeats)])
        spread, axes = np.linalg.eigh(_parts(J, R, [])[0])
        reach = np.minimum(2 * np.sqrt(spread), 1.0)
        best, bends = (r @ r - 1.0, None, None), []
        for j in range(size):
            ends = [
                np.clip(z + sign * reach[j] * axes[:, j], problem.low, problem.high)
                for sign in (1, -1)
            ]
            r_ends = [problem(end) for end in ends]
            J += np.outer(
                (r_ends[0] - r_ends[1]) / ((ends[0] - ends[1]) @ axes[:, j])
                - J @ axes[:, j],
                axes[:, j],
            )
            if np.allclose(
                ends[0] + ends[1], 2 * z
            ):  # neither end was held back by a bound
                bends.append(
                    (r_ends[0] + r_ends[1] - 2 * r) / 2 * spread[j] / reach[j] ** 2
                )
            for end, r_end in zip(ends, r_ends):
                if r_end @ r_end < best[0]:
                    best = (r_end @ r_end, end, r_end)
        if best[1] is None:
            break
        z, r = best[1:]  # an end of a range fits better than the middle: search on

    measured_part, grains, shifts = _parts(J, R, bends)
    shift = np.clip(z + shifts.mean(axis=0), problem.low, problem.high) - z
    if shift @ np.linalg.solve(measured_part + grains, shift) > size:
        # the materials moved the answer by more than its range: replay them there,
        # and let the change of their mean correct the slope
        R_there = np.array([problem(z + shift, k) for k in range(problem.repeats)])
        J += np.outer((R_there - R).mean(axis=0) - J @ shift, shift) / (shift @ shift)
        z, R = z + shift, R_there
    return Fit(problem, z, J, R, bends)


class Fit:
    """
    What `fit` found.  Print it.

    Attributes
    ----------
    values : dict
        The best number for each name.
    ranges : dict
        ``{name: (low, high)}``.  Each range holds the true number 95 times in 100.
    determined : dict
        ``{name: False}`` where the data narrowed the assumed range by less than
        half: that number is not determined by this data.
    from_grains : float
        Share of the uncertainty that comes from the differences between the
        materials, between 0 and 1.  The rest comes from the measurement.
    misfit : float
        Misfit of the best fit divided by what the errors explain.  Far above 1
        means the simulation cannot reproduce the data.
    runs : int
        Number of simulations used.
    """

    def __init__(self, problem, z_runs, J, R, bends):
        self._measured, self._grains, shifts = _parts(J, R, bends)
        self._few = (
            stats.t.ppf(0.975, len(R) - 1) / _Z95 if len(R) > 1 else 1.0
        )  # few materials: wider
        self._problem, self._z = problem, np.clip(
            z_runs + shifts.mean(axis=0), problem.low, problem.high
        )
        variance = np.diag(self._measured) + self._few**2 * np.diag(self._grains)
        half = _Z95 * np.sqrt(variance)
        names = problem.names
        self.values = dict(zip(names, problem.numbers(self._z).tolist()))
        low, high = (
            problem.numbers(self._z - half).tolist(),
            problem.numbers(self._z + half).tolist(),
        )
        self.ranges = dict(zip(names, zip(low, high)))
        self.determined = dict(
            zip(names, (np.sqrt(variance) < 0.5 * problem.prior).tolist())
        )
        self.from_grains = float(
            np.mean(self._few**2 * np.diag(self._grains) / variance)
        )
        points = len(problem.measured)
        left = (R + shifts @ J.T)[:, :points]  # what each material leaves unexplained
        explained = max(points - len(names), 1) + (
            left.var(axis=0, ddof=1).sum() / len(R) if len(R) > 1 else 0
        )
        self.misfit = float(np.sqrt(np.sum(left.mean(axis=0) ** 2) / explained))
        self.runs = problem.count

    def sample(self, number, rng=None):
        """
        Draw sets of numbers that all fit the data.

        Simulate anything else with each set, and the spread of the results is
        the honest range of that prediction.

        Parameters
        ----------
        number : int
            How many sets.
        rng : numpy.random.Generator or int, optional

        Returns
        -------
        list of dict
        """
        rng = np.random.default_rng(rng)
        size, materials = len(self._z), self._problem.repeats
        z = self._z + rng.multivariate_normal(
            np.zeros(size), self._measured, size=number
        )
        if materials > 1:  # a covariance known from few materials: Student's t
            wide = np.sqrt((materials - 1) / rng.chisquare(materials - 1, size=number))
            z += wide[:, None] * rng.multivariate_normal(
                np.zeros(size), self._grains, size=number
            )
        z = np.clip(z, self._problem.low, self._problem.high)
        return [
            dict(zip(self._problem.names, self._problem.numbers(row).tolist()))
            for row in z
        ]

    def __repr__(self):
        problem = self._problem
        lines = [
            f"{len(problem.names)} numbers fitted to {len(problem.measured)} measured values with {self.runs} simulations"
        ]
        for name in problem.names:
            low, high = self.ranges[name]
            line = f"  {name:<12} {self.values[name]:<10.4g} {low:.4g} to {high:.4g}"
            lines.append(
                line
                + ("" if self.determined[name] else "   not determined by this data")
            )
        covariance = self._measured + self._few**2 * self._grains
        correlation = covariance / np.sqrt(
            np.outer(np.diag(covariance), np.diag(covariance))
        )
        for i, j in zip(*np.triu_indices(len(problem.names), 1)):
            if abs(correlation[i, j]) > 0.9:
                way = "together" if correlation[i, j] > 0 else "against each other"
                lines.append(
                    f"  {problem.names[i]} and {problem.names[j]} can be traded {way}: the data fix a combination better than either"
                )
        if problem.repeats > 1:
            lines.append(
                f"{self.from_grains:.0%} of the uncertainty comes from the differences between the {problem.repeats} materials"
            )
        else:
            lines.append(
                "one material only: what other random grains would change is not in the ranges"
            )
        if problem.error_given:
            lines.append(
                f"misfit {self.misfit:.2g} times what the errors explain"
                + (
                    ": the simulation cannot reproduce the data"
                    if self.misfit > 2
                    else ""
                )
            )
        else:
            lines.append(
                f"measurement error estimated from the misfit: {np.mean(problem.error):.3g}"
            )
        return "\n".join(lines)


class _Problem:
    """The simulation as a function of scaled numbers z, returning the misfit in
    units of the error, followed by one value per number for the assumed range."""

    def __init__(self, simulate, measured, guess, materials, error, bounds):
        self.simulate, self.count = simulate, 0
        self.materials = None if materials is None else list(materials)
        self.repeats = 1 if materials is None else len(self.materials)
        self.keys = list(measured) if isinstance(measured, dict) else None
        self.measured = _flat(measured, self.keys)
        self.error_given = error is not None
        if isinstance(error, dict):
            error = {
                key: np.broadcast_to(error[key], np.shape(_flat(measured[key])))
                for key in self.keys
            }
        self.error = np.broadcast_to(
            _flat(1.0 if error is None else error, self.keys), self.measured.shape
        ).copy()
        self.names = list(guess)
        bounds = bounds or {}
        self.guess = np.array([guess[name] for name in self.names], dtype=float)
        low, high = np.array(
            [
                [np.nan if b is None else b for b in bounds.get(name, (None, None))]
                for name in self.names
            ]
        ).T
        self.log = (self.guess > 0) & ~(low <= 0)
        both = np.isfinite(low) & np.isfinite(high)
        self.scale = np.where(
            both, (high - low) / 4, np.where(self.guess == 0, 1.0, np.abs(self.guess))
        )
        self.low = np.nan_to_num(self._scaled(low), nan=-np.inf)
        self.high = np.nan_to_num(self._scaled(high), nan=np.inf)
        self.prior = np.where(both, (self.high - self.low) / 4, 3.0)

    def _scaled(self, x):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(
                self.log, np.log(x / self.guess), (x - self.guess) / self.scale
            )

    def numbers(self, z):
        return np.where(
            self.log,
            self.guess * np.exp(np.where(self.log, z, 0)),
            self.guess + z * self.scale,
        )

    def __call__(self, z, k=0):
        self.count += 1
        numbers = dict(zip(self.names, self.numbers(z).tolist()))
        material = () if self.materials is None else (self.materials[k],)
        simulated = _flat(self.simulate(*material, **numbers), self.keys)
        if simulated.shape != self.measured.shape or not np.all(np.isfinite(simulated)):
            raise ValueError(
                f"the simulation must return {len(self.measured)} finite values like the measurement, with {numbers}"
            )
        return np.concatenate(
            [(simulated - self.measured) / self.error, z / self.prior]
        )

    def learn_error(self, r, J):
        """Without a given error, the error is the misfit so far."""
        points = len(self.measured)
        factor = np.sqrt(r[:points] @ r[:points] / max(points - len(self.names), 1))
        if not self.error_given and factor > 0:
            self.error *= factor
            r[:points] /= factor
            J[:points] /= factor


def _flat(values, keys=None):
    if isinstance(values, dict):
        return np.concatenate([_flat(values[key]) for key in (keys or values)])
    return np.ravel(getattr(values, "components", values)).astype(float)


def _descend(problem, z, r, J, max_runs):
    """Least squares in which every run made corrects the slope J."""
    radius = 0.7
    problem.learn_error(r, J)
    while problem.count < max_runs:
        step = np.clip(z + _step(J, r, radius), problem.low, problem.high) - z
        if (
            np.linalg.norm(J @ step) < 0.3
        ):  # the fit would move by under a third of the error
            break
        try:
            r_new = problem(z + step)
        except Exception:  # the simulation fails for these numbers: stay closer
            if radius < 1e-3:
                raise
            radius = np.linalg.norm(step) / 2
            continue
        J = J + np.outer(r_new - r - J @ step, step) / (step @ step)
        if r_new @ r_new < r @ r:
            z, r = z + step, r_new
            radius = min(2 * radius, 1.5)
            problem.learn_error(r, J)
        else:
            radius = np.linalg.norm(step) / 2
    return z, r, J


def _step(J, r, radius):
    """The least squares step, shortened to the radius (Levenberg-Marquardt)."""
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    step = lambda damping: -Vt.T @ (s * (U.T @ r) / (s**2 + damping))
    if np.linalg.norm(step(0.0)) <= radius:
        return step(0.0)
    low, high = 0.0, s[0] ** 2
    while np.linalg.norm(step(high)) > radius:
        low, high = high, 10 * high
    for _ in range(40):
        middle = 0.5 * (low + high)
        low, high = (
            (middle, high) if np.linalg.norm(step(middle)) > radius else (low, middle)
        )
    return step(high)


def _parts(J, R, bends):
    """The two parts of the covariance of the numbers, and the shift each material
    asks for.  First the part from the measurement, widened by how far the ends of
    the ranges were from a straight line.  Then the spread of the shifts, which is
    the part from the grains."""
    solve = np.linalg.pinv(J)
    shifts = -R @ solve.T
    measured = solve @ solve.T + 3 * sum(
        np.outer(solve @ bend, solve @ bend) for bend in bends
    )
    grains = (
        np.atleast_2d(np.cov(shifts.T)) / len(R)
        if len(R) > 1
        else np.zeros_like(measured)
    )
    return measured, grains, shifts
