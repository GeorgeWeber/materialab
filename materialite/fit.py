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

    found = fit(simulate, data, guess, materials=grains, error=2.0)
    print(found)

`simulate(material, **numbers)` is any function that returns what the measurement
would have been.  Nothing is assumed about what happens inside it, and no
derivatives are needed.  Three ideas keep the number of simulations small and the
stated ranges honest:

1. Every simulation already made teaches the slope of the simulation with respect
   to its numbers (a secant update [1]), so a step costs one simulation instead of
   one per unknown.  The search stops when the next step is far inside the range.
2. The slope used for the ranges is measured across the ranges: the simulation is
   run at both ends of every axis of the error ellipsoid.
3. Random grains make a simulation noisy.  The search uses one material; the best
   fit is then replayed on the others.  Each one shifts the answer a little, and
   the spread of the shifts is the part of the ranges that comes from the grains.

[1] C. G. Broyden, A class of methods for solving nonlinear simultaneous equations,
    Mathematics of Computation 19 (1965) 577-593.
"""

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["fit", "Fit"]

_Z95 = stats.norm.ppf(0.975)


def fit(simulate, data, guess, materials=None, error=None, bounds=None, max_runs=200):
    """
    Find the numbers that make a simulation reproduce measured data.

    Parameters
    ----------
    simulate : callable
        ``simulate(material, **numbers)``, or ``simulate(**numbers)`` when no
        materials are given.  Returns an array shaped like `data`, or a dictionary
        of arrays with the keys of `data`.
    data : array_like or dict of array_like
        The measurement.  Use a dictionary to fit several tests together.
    guess : dict
        A starting value for each unknown number.  A positive guess is fitted on a
        logarithmic scale unless its lower bound allows zero.
    materials : list, optional
        Materials that differ only by chance, for example the same recipe with
        other random grains.  The differences between them become part of the
        ranges.  Anything can be in the list; it is handed to `simulate` as is.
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
    """
    problem = _Problem(simulate, data, guess, materials, error, bounds)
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
        spread, axes = np.linalg.eigh(_covariance(J, R)[0])
        reach = np.minimum(2 * np.sqrt(spread), 1.0)
        best = (r @ r - 1.0, None, None)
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
            for end, r_end in zip(ends, r_ends):
                if r_end @ r_end < best[0]:
                    best = (r_end @ r_end, end, r_end)
        if best[1] is None:
            break
        z, r = best[1:]  # an end of a range fits better than the middle: search on

    return Fit(problem, z, J, R)


class Fit:
    """
    What `fit` found.

    Attributes
    ----------
    values : dict
        The best number for each name.
    ranges : dict
        ``{name: (low, high)}``, which hold the true number 95 times in 100.
    narrowed : dict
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

    def __init__(self, problem, z_runs, J, R):
        covariance, self._from_grains, shifts = _covariance(J, R)
        z = np.clip(z_runs + shifts.mean(axis=0), problem.low, problem.high)
        self._problem, self._z, self._J, self._R, self.covariance = (
            problem,
            z,
            J,
            R,
            covariance,
        )
        sd = np.sqrt(np.diag(covariance))
        names = problem.names
        self.values = dict(zip(names, problem.numbers(z)))
        self.ranges = dict(
            zip(
                names,
                zip(problem.numbers(z - _Z95 * sd), problem.numbers(z + _Z95 * sd)),
            )
        )
        self.narrowed = dict(zip(names, sd < 0.5 * problem.prior))
        self.from_grains = float(
            np.mean(np.diag(self._from_grains) / np.diag(covariance))
        )
        points = len(problem.data)
        left = (R + shifts @ J.T)[:, :points]  # what each material leaves unexplained
        explained = max(points - len(names), 1) + (
            left.var(axis=0, ddof=1).sum() / len(R) if len(R) > 1 else 0
        )
        self.misfit = float(np.sqrt(np.sum(left.mean(axis=0) ** 2) / explained))
        self.runs = problem.count

    def sample(self, number, rng=None):
        """Draw sets of numbers that all fit the data, for honest predictions."""
        rng = np.random.default_rng(rng)
        z = rng.multivariate_normal(self._z, self.covariance, size=number)
        z = np.clip(z, self._problem.low, self._problem.high)
        return [dict(zip(self._problem.names, self._problem.numbers(row))) for row in z]

    def next_test(self, tests, error=None):
        """
        Say how much each test that could be done next would narrow the ranges.

        Parameters
        ----------
        tests : dict
            ``{name: simulate}``, each with the same arguments as the function that
            was fitted, returning what that test would measure.
        error : float or dict of float, optional
            Standard deviation of each measurement.  Default: the error of the fit.

        Returns
        -------
        pandas.DataFrame
            One row per test, best first, with the row "now" for comparison and
            the row "twice the materials" for what more simulations would give.
            "bits" is the information gained.  The other columns are the half
            width of each range: a fraction of the value for numbers on a
            logarithmic scale (0.1 is plus or minus 10 %), otherwise the number.
        """
        problem, z = self._problem, self._z
        spread, axes = np.linalg.eigh(self.covariance)
        reach = np.minimum(np.sqrt(spread), 1.0)
        measured = self.covariance - self._from_grains
        options = {
            "now": self.covariance,
            "twice the materials": measured + self._from_grains / 2,
        }
        for name, simulate in tests.items():
            sigma = error[name] if isinstance(error, dict) else error
            sigma = np.mean(problem.error) if sigma is None else sigma
            run = lambda z, k=0: _flat(problem.call(simulate, z, k)) / sigma
            runs = np.array([run(z, k) for k in range(problem.repeats)])
            slope = (
                np.array(
                    [
                        (run(z + reach[j] * axes[:, j]) - runs[0]) / reach[j]
                        for j in range(len(z))
                    ]
                ).T
                @ axes.T
            )
            J = np.vstack([self._J, slope])
            options[name] = _covariance(J, np.hstack([self._R, runs]))[0]
        table = {}
        for name, covariance in options.items():
            half = _Z95 * np.sqrt(np.diag(covariance))
            half = np.where(problem.log, np.expm1(half), half * problem.scale)
            bits = (
                np.linalg.slogdet(self.covariance)[1] - np.linalg.slogdet(covariance)[1]
            ) / np.log(4)
            table[name] = dict(zip(problem.names, half), bits=bits)
        return pd.DataFrame(table).T.sort_values("bits", ascending=False, kind="stable")

    def __repr__(self):
        problem = self._problem
        lines = [
            f"{len(problem.names)} numbers fitted to {len(problem.data)} measured values with {self.runs} simulations"
        ]
        for name in problem.names:
            low, high = self.ranges[name]
            line = f"  {name:<12} {self.values[name]:<10.4g} {low:.4g} to {high:.4g}"
            lines.append(
                line + ("" if self.narrowed[name] else "   not determined by this data")
            )
        correlation = self.covariance / np.sqrt(
            np.outer(np.diag(self.covariance), np.diag(self.covariance))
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

    def __init__(self, simulate, data, guess, materials, error, bounds):
        self.simulate, self.count = simulate, 0
        self.materials = None if materials is None else list(materials)
        self.repeats = 1 if materials is None else len(self.materials)
        self.keys = list(data) if isinstance(data, dict) else None
        self.data = _flat(data, self.keys)
        self.error_given = error is not None
        if isinstance(error, dict):
            error = {
                key: np.broadcast_to(error[key], np.shape(data[key]))
                for key in self.keys
            }
        self.error = np.broadcast_to(
            _flat(1.0 if error is None else error, self.keys), self.data.shape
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

    def call(self, simulate, z, k=0):
        numbers = dict(zip(self.names, self.numbers(z).tolist()))
        return (
            simulate(**numbers)
            if self.materials is None
            else simulate(self.materials[k], **numbers)
        )

    def __call__(self, z, k=0):
        self.count += 1
        simulated = _flat(self.call(self.simulate, z, k), self.keys)
        return np.concatenate([(simulated - self.data) / self.error, z / self.prior])

    def learn_error(self, r, J):
        """Without a given error, the error is the misfit so far."""
        points = len(self.data)
        factor = np.sqrt(r[:points] @ r[:points] / max(points - len(self.names), 1))
        if not self.error_given and factor > 0:
            self.error *= factor
            r[:points] /= factor
            J[:points] /= factor


def _flat(values, keys=None):
    if isinstance(values, dict):
        return np.concatenate(
            [np.ravel(values[key]) for key in (keys or values)]
        ).astype(float)
    return np.ravel(values).astype(float)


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
        r_new = problem(z + step)
        if not np.all(np.isfinite(r_new)):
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


def _covariance(J, R):
    """Covariance of the numbers: the part from the measurement plus the spread of
    the shifts that each material asks for, which is the part from the grains."""
    solve = np.linalg.pinv(J)
    shifts = -R @ solve.T
    from_grains = np.zeros((J.shape[1],) * 2)
    if len(R) > 1:
        few = stats.t.ppf(0.975, len(R) - 1) / _Z95  # few materials: wider
        from_grains = np.atleast_2d(np.cov(shifts.T)) / len(R) * few**2
    return solve @ solve.T + from_grains, from_grains, shifts
