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
   run at both ends of every axis of the error ellipsoid, again if the ranges
   then turn out much wider or narrower than thought.  How much the two ends
   disagree with a straight line widens the ranges.

[1] C. G. Broyden, A class of methods for solving nonlinear simultaneous equations,
    Mathematics of Computation 19 (1965) 577-593.
"""

import warnings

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
        A starting value for each unknown number.  A positive number is fitted on
        a logarithmic scale unless its lower bound is zero or less.
    materials : list, optional
        Materials that differ only by chance, for example the same recipe with
        other random grains.  The differences between them become part of the
        ranges, so give at least five.  Each is handed to `simulate` as it is.
    error : float, array_like or dict, optional
        Standard deviation of the measurement.  If not given it is estimated from
        the misfit, one value for each entry of a dictionary, and then also holds
        whatever the simulation cannot reproduce.
    bounds : dict, optional
        ``{name: (low, high)}``, limits that the numbers are kept within.  Use
        None for a side without a limit.  A positive number without a limit is
        looked for within a factor of 20 of its guess.  A number that can be zero
        or negative needs both limits.
    max_runs : int, default 200
        Most simulations the search may use.  The replays on the other materials
        and the runs at the ends of the ranges come on top.

    Returns
    -------
    Fit
        Print it.  See `Fit` for what it holds.

    Notes
    -----
    The simulation should give the same result when it is called again with the
    same material and numbers, and be smooth in the numbers to well within the
    measurement error.

    The ranges cover the measurement error and the scatter between the materials
    given.  They do not cover a simulation that is wrong in the same way for all
    of them: blocks that are too coarse or too small to behave like the specimen
    shift every number, and no range shows it.  Repeat the fit on finer blocks to
    see how much.

    Each range is for its own number.  Nothing is claimed about all numbers at
    once; for a prediction that depends on several, use `Fit.sample`.

    A number that the data does not fix is printed as such and marked in
    `Fit.determined`.  The fit does not always notice: where the misfit levels
    off a little away from the best fit, the number can look fixed.  In tests
    with one such number each range still held its true number at least 92 times
    in 100, but a prediction that depended on that number held only 85 times in
    100.  Do not trust a prediction that depends on a number the tests hardly
    touch: measure something that fixes the number first.

    If the simulation fails for some numbers, give bounds that keep the search
    away from them.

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
        room = problem.high[i] if problem.high[i] > -problem.low[i] else problem.low[i]
        step = np.zeros(size)
        step[i] = np.sign(room) * min(0.1, abs(room) / 2)
        J[:, i] = (problem(step) - r) / step[i]

    replayed = None
    for _ in range(4):
        z, r, J = _descend(problem, z, r, J, max_runs)
        if replayed is None or not np.array_equal(z, replayed):
            R = np.array([r] + [problem(z, k) for k in range(1, problem.repeats)])
            replayed = z
        spread, axes = np.linalg.eigh(sum(_parts(J, R, [])[:2]))
        reach = np.minimum(2 * np.sqrt(spread), 1.0)
        best, bends = (r @ r - 1.0, None, None), []
        for j in range(size):
            axis = axes[:, j]
            ends = [
                np.clip(z + sign * reach[j] * axis, problem.low, problem.high)
                for sign in (1, -1)
            ]
            r_ends = [problem(end) for end in ends]
            half, straight = (r_ends[0] - r_ends[1]) / 2, 1.0
            if np.allclose(
                ends[0] + ends[1], 2 * z
            ):  # neither end was held back by a limit
                bend = (r_ends[0] + r_ends[1] - 2 * r) / 2
                bends.append(bend * spread[j] / reach[j] ** 2)
                # three points off a straight line: roughness has steepened the slope
                straight = max(1 - bend @ bend / (3 * half @ half), 0.1)
            slope = 2 * half / ((ends[0] - ends[1]) @ axis) * np.sqrt(straight)
            J += np.outer(slope - J @ axis, axis)
            for end, r_end in zip(ends, r_ends):
                if r_end @ r_end < best[0]:
                    best = (r_end @ r_end, end, r_end)
        if best[1] is not None:
            z, r = best[1:]  # an end of a range fits better than the middle: search on
        elif np.all(
            np.abs(np.log(np.linalg.eigvalsh(sum(_parts(J, R, [])[:2])) / spread))
            < np.log(4)
        ):
            break  # the ranges agree with the slopes measured across them
    if not np.array_equal(z, replayed):
        R = np.array([r] + [problem(z, k) for k in range(1, problem.repeats)])

    measured_part, grains, shifts = _parts(J, R, bends)
    shift = np.clip(z + shifts.mean(axis=0), problem.low, problem.high) - z
    if shift @ np.linalg.solve(measured_part + grains, shift) > size:
        # the materials moved the answer by more than its range: replay them there
        z, R = z + shift, np.array(
            [problem(z + shift, k) for k in range(problem.repeats)]
        )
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
        An end that the data does not fix is the bound that was given, or 0 or
        infinity without one.
    determined : dict
        ``{name: False}`` where an end of the range is not fixed by this data.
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
        points, names, materials = len(problem.measured), problem.names, len(R)
        # an error estimated from few values, or grains seen in few materials: wider
        self._freedom = (
            None if problem.error_given else points - len(names),
            materials - 1,
        )
        wider = [
            1.0 if n is None or n < 1 else stats.t.ppf(0.975, n) / _Z95
            for n in self._freedom
        ]
        self._problem = problem
        self._z = np.clip(z_runs + shifts.mean(axis=0), problem.low, problem.high)
        self._variance = wider[0] ** 2 * self._measured + wider[1] ** 2 * self._grains
        sd = np.sqrt(np.diag(self._variance))
        self.values = dict(zip(names, problem.numbers(self._z).tolist()))
        room = np.array([self._z - problem.low, problem.high - self._z])
        self._open = _Z95 * sd >= room  # an end that reaches its limit is not fixed
        reach = np.minimum(_Z95 * sd, room)
        low = problem.numbers(self._z - reach[0])
        high = problem.numbers(self._z + reach[1])
        low = np.where(self._open[0] & problem.assumed[0], 0.0, low).tolist()
        high = np.where(self._open[1] & problem.assumed[1], np.inf, high).tolist()
        self.ranges = dict(zip(names, zip(low, high)))
        self.determined = dict(zip(names, (~self._open.any(axis=0)).tolist()))
        self.from_grains = float(np.mean(wider[1] ** 2 * np.diag(self._grains) / sd**2))
        left = (R + shifts @ J.T)[:, :points]  # what each material leaves unexplained
        explained = max(points - len(names), 1) + (
            left.var(axis=0, ddof=1).sum() / materials if materials > 1 else 0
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
        z = np.tile(self._z, (number, 1))
        for part, freedom in zip((self._measured, self._grains), self._freedom):
            draws = rng.multivariate_normal(np.zeros(len(self._z)), part, size=number)
            if freedom is not None and freedom >= 1:  # known from few: Student's t
                draws *= np.sqrt(freedom / rng.chisquare(freedom, size=number))[:, None]
            z += draws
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
        for name, (below, above) in zip(problem.names, self._open.T):
            low, high = self.ranges[name]
            if below and above:
                found = "not fixed by this data"
            elif below or above:
                found = "not fixed by this data: " + (
                    f"at most {high:.4g}" if below else f"at least {low:.4g}"
                )
            else:
                found = f"{low:.4g} to {high:.4g}"
            lines.append(f"  {name:<12} {self.values[name]:<10.4g} {found}")
        correlation = self._variance / np.sqrt(
            np.outer(np.diag(self._variance), np.diag(self._variance))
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
            errors = ", ".join(
                f"{np.mean(problem.error[block]):.3g}" for block in problem.blocks
            )
            lines.append(f"measurement error estimated from the misfit: {errors}")
        return "\n".join(lines)


class _Problem:
    """The simulation as a function of scaled numbers z, returning the misfit in
    units of the error, followed by one value per number that holds it loosely
    within its limits."""

    def __init__(self, simulate, measured, guess, materials, error, bounds):
        self.simulate, self.count = simulate, 0
        self.materials = None if materials is None else list(materials)
        self.repeats = 1 if materials is None else len(self.materials)
        self.keys = list(measured) if isinstance(measured, dict) else None
        self.shapes = _shapes(measured, self.keys)
        self.measured = _flat(measured, self.keys)
        sizes = [int(np.prod(shape)) for shape in self.shapes]
        self.blocks = [
            slice(int(end) - size, int(end))
            for size, end in zip(sizes, np.cumsum(sizes))
        ]
        self.error_given = error is not None
        if isinstance(error, dict):
            error = {
                key: np.broadcast_to(_components(error[key]), shape)
                for key, shape in zip(self.keys, self.shapes)
            }
        elif error is not None and self.keys is not None:
            error = {
                key: np.broadcast_to(_components(error), shape)
                for key, shape in zip(self.keys, self.shapes)
            }
        self.error = np.broadcast_to(
            _flat(1.0 if error is None else error, self.keys), self.measured.shape
        ).copy()
        self.names = list(guess)
        self.guess = np.array([guess[name] for name in self.names], dtype=float)
        bounds = bounds or {}
        low, high = np.array(
            [
                [np.nan if b is None else b for b in bounds.get(name, (None, None))]
                for name in self.names
            ]
        ).T
        self.log = (self.guess > 0) & ~(low <= 0)
        self.assumed = np.array([np.isnan(low), np.isnan(high)]) & self.log
        low = np.where(np.isnan(low) & self.log, self.guess / 20, low)
        high = np.where(np.isnan(high) & self.log, self.guess * 20, high)
        self._check(bounds, low, high)
        self.scale = (high - low) / 4
        self.low, self.high = self._scaled(low), self._scaled(high)
        self.width = self.high - self.low

    def _check(self, bounds, low, high):
        if self.repeats == 0:
            raise ValueError("materials is empty")
        if not np.all(np.isfinite(self.measured)):
            raise ValueError("the measurement has values that are not finite")
        if not np.all(self.error > 0):
            raise ValueError("the error must be positive")
        if not self.error_given and len(self.measured) <= len(self.names):
            raise ValueError(
                "without an error there must be more measured values than numbers"
            )
        unknown = [name for name in bounds if name not in self.names]
        if unknown:
            raise ValueError(f"bounds for numbers that are not in the guess: {unknown}")
        for name, start, bottom, top in zip(self.names, self.guess, low, high):
            if np.isnan(bottom) or np.isnan(top):
                raise ValueError(
                    f"{name} can be zero or negative, so it needs both bounds"
                )
            if not bottom < top or not bottom <= start <= top:
                raise ValueError(
                    f"the bounds of {name} must be in order and hold its guess"
                )

    def _scaled(self, x):
        return np.where(
            self.log,
            np.log(np.where(self.log, x / np.where(self.log, self.guess, 1.0), 1.0)),
            (x - self.guess) / self.scale,
        )

    def numbers(self, z):
        return np.where(
            self.log,
            self.guess * np.exp(np.where(self.log, z, 0)),
            self.guess + z * self.scale,
        )

    def __call__(self, z, k=0, searching=False):
        self.count += 1
        numbers = dict(zip(self.names, self.numbers(z).tolist()))
        material = () if self.materials is None else (self.materials[k],)
        try:
            simulated = self.simulate(*material, **numbers)
        except Exception as failure:
            if searching:
                raise
            raise RuntimeError(
                f"the simulation failed with {numbers} on material {k}. Bounds can keep the numbers where it runs."
            ) from failure
        if _shapes(simulated, self.keys) != self.shapes:
            raise ValueError(
                f"the simulation returned shapes {_shapes(simulated, self.keys)}, the measurement has {self.shapes}"
            )
        simulated = _flat(simulated, self.keys)
        if not np.all(np.isfinite(simulated)):
            raise ValueError(
                f"the simulation returned values that are not finite with {numbers}"
            )
        middle = (self.low + self.high) / 2
        return np.concatenate(
            [(simulated - self.measured) / self.error, (z - middle) / self.width]
        )

    def learn_error(self, r, J):
        """Without a given error, the error of each test is its misfit so far."""
        if self.error_given:
            return
        points = len(self.measured)
        for block in self.blocks:
            mean_square = np.sum(r[block] ** 2) / (block.stop - block.start)
            factor = np.sqrt(mean_square / (1 - len(self.names) / points))
            if factor > 0:
                self.error[block] *= factor
                r[block] /= factor
                J[block] /= factor


def _components(values):
    return np.asarray(getattr(values, "components", values), dtype=float)


def _shapes(values, keys):
    if keys is None:
        return [_components(values).shape]
    return [_components(values[key]).shape for key in keys]


def _flat(values, keys=None):
    if isinstance(values, dict):
        return np.concatenate([_flat(values[key]) for key in (keys or values)])
    return np.ravel(_components(values))


def _descend(problem, z, r, J, max_runs):
    """Least squares in which every run made corrects the slope J."""
    radius = 0.7
    problem.learn_error(r, J)
    while radius > 1e-3:
        step = np.clip(z + _step(J, r, radius), problem.low, problem.high) - z
        change = np.linalg.norm(J @ step)
        # stop when the fit would move by under a third of the error; an error that
        # is still being learned says so only once the whole step fits in the radius
        if change < 0.3 and (
            problem.error_given or np.linalg.norm(step) < 0.99 * radius
        ):
            break
        if problem.count >= max_runs:
            warnings.warn("the search used max_runs simulations before it settled")
            break
        try:
            r_new = problem(z + step, searching=True)
        except Exception:  # the simulation fails for these numbers: stay closer
            radius = np.linalg.norm(step) / 2
            continue
        if change > 1:  # a shorter step says more about roughness than about the slope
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
