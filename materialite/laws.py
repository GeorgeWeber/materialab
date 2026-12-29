"""Physics checks for constitutive models.

A model is a black box with the interface SmallStrainFFT uses: ``initialize``,
``calculate_stress_and_tangent`` and ``update_state_variables``. A law is a
function of one loading case that returns a defect, zero when the law holds.
When some case has a defect above the law's tolerance, that case is shrunk to a
smaller one that still does, and the law is reported as failed. Laws about
accuracy (the tangent, coarse time steps) only warn.

Nothing here runs unless you call it.

    from materialite.laws import check_laws

    report = check_laws(model, symmetry="cubic", plastic=True)
    print(report)

Which laws truly hold depends on the kind of model, so say what yours is:

symmetry
    "cubic", "hexagonal" (c along z), "orthotropic", "isotropic", or a list of
    rotation matrices that should leave the crystal unchanged.
elastic
    Stress follows from the current strain alone, through a stored energy.
plastic
    Metal plasticity: linear elasticity (the stiffness ``initialize`` returns)
    plus flow by slip or von Mises, with no backstress, twinning, non-Schmid or
    pressure effects.
rate_independent
    The clock does not matter. Implied by ``elastic``.

A pass means no counterexample was found, not that the model is right. Laws
catch a model that contradicts itself or physics. They cannot catch a wrong
material constant.
"""

from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from typing import Callable

import numpy as np

from materialite.tensor import Order2SymmetricTensor, Orientation, Scalar

_ROOT2 = np.sqrt(2.0)
_WEIGHTS = np.array([1.0, 1.0, 1.0, _ROOT2, _ROOT2, _ROOT2])
_NAMES = ("xx", "yy", "zz", "yz", "xz", "xy")


@dataclass
class Case:
    """One loading case. Strains are Mandel 6-vectors, one row per time step."""

    orientation: np.ndarray
    strains: np.ndarray
    time_step: float
    observer: np.ndarray

    def stresses(self, model):
        """Stress after each step, for replaying a counterexample."""
        return _run(model, self.orientation, self.strains, self.time_step)[0]

    def __str__(self):
        lines = [f"orientation: {_describe_rotation(self.orientation)}"]
        for i, strain in enumerate(self.strains / _WEIGHTS):
            parts = [f"e_{n}={v:.3g}" for n, v in zip(_NAMES, strain) if v != 0]
            lines.append(f"step {i + 1}: " + (", ".join(parts) or "zero strain"))
        lines.append(f"time step: {self.time_step:g}")
        return "\n".join(lines)


@dataclass(frozen=True)
class Law:
    name: str
    statement: str
    assumes: str
    defect: Callable  # (checker, case) -> float, or None if the case cannot tell
    tolerance: float
    applies: Callable = lambda claims: True
    fatal: bool = True  # False: a shortfall of accuracy, never more than a warning


@dataclass
class Result:
    law: Law
    status: str  # "pass", "warn", "FAIL", "untested"
    defect: float = 0.0
    case: Case = None
    note: str = ""


class Report:
    def __init__(self, results):
        self.results = {r.law.name: r for r in results}

    def __getitem__(self, name):
        return self.results[name]

    @property
    def failures(self):
        return {n for n, r in self.results.items() if r.status == "FAIL"}

    @property
    def warnings(self):
        return {n for n, r in self.results.items() if r.status == "warn"}

    def assert_ok(self):
        assert not self.failures, "\n" + str(self)

    def __str__(self):
        out = []
        for r in self.results.values():
            out.append(f"{r.status:8s} {r.law.name:17s} {r.law.statement}")
            if r.status in ("FAIL", "warn"):
                out.append(
                    f"         defect {r.defect:.2g}, limit {r.law.tolerance:g}."
                    f" Assumes: {r.law.assumes}"
                )
                if r.note:
                    out.append(f"         {r.note}")
                out.append("         smallest case found:")
                out.extend("           " + line for line in str(r.case).split("\n"))
        return "\n".join(out)


# ---------------------------------------------------------------- driving a model


class _NoAnswer(Exception):
    pass


class _Points:
    """A batch of material points carried through a strain history."""

    def __init__(self, model, orientations):
        self.model = deepcopy(model)
        stiffness = self.model.initialize(Orientation(orientations)).components
        self.stiffness = np.array(np.broadcast_to(stiffness, (len(orientations), 6, 6)))
        self.strain = np.zeros((len(orientations), 6))
        self.stress = np.zeros((len(orientations), 6))
        self.log = []  # committed substeps: (strain, time step, stress)

    def guess(self, strain):
        # The same starting guess SmallStrainFFT uses
        if self.log:
            return self.stress
        return np.einsum("pij, pj -> pi", self.stiffness, strain - self.strain)

    def trial(self, strain, time_step, guess=None):
        """Stress and tangent for a step, without committing it."""
        guess = self.guess(strain) if guess is None else guess
        try:
            with np.errstate(all="ignore"):
                stress, tangent, converged = self.model.calculate_stress_and_tangent(
                    Order2SymmetricTensor(strain.copy()),
                    Order2SymmetricTensor(guess.copy()),
                    time_step,
                )
        except np.linalg.LinAlgError as error:
            raise _NoAnswer(str(error))
        if not converged or not np.all(np.isfinite(stress.components)):
            raise _NoAnswer("no finite, converged stress")
        tangent = np.broadcast_to(tangent.components, self.stiffness.shape)
        return np.array(stress.components), np.array(tangent)

    def advance(self, strain, time_step):
        """Take one step exactly as asked."""
        stress, tangent = self.trial(strain, time_step)
        self.model.update_state_variables()
        self.strain, self.stress = strain, stress
        self.log.append((strain, time_step, stress))

    def step(self, strain, time_step, depth=0):
        """Take a step, halving it if the model cannot, as solvers do."""
        try:
            self.advance(strain, time_step)
        except _NoAnswer:
            if depth == 6:
                raise
            self.step((self.strain + strain) / 2, time_step / 2, depth + 1)
            self.step(strain, time_step / 2, depth + 1)

    def drive(self, strains, time_step):
        """Stresses (steps, points, 6) along strains (steps, points, 6)."""
        stresses = []
        for strain in strains:
            self.step(strain, time_step)
            stresses.append(self.stress)
        return np.array(stresses)

    def logged_stresses(self):
        return np.array([stress for _, _, stress in self.log])


def _batch_size(model):
    return getattr(model, "num_points", 3)


def _uniform(model, orientation):
    n = _batch_size(model)
    return _Points(model, np.tile(orientation, (n, 1, 1)))


def _copies(points, strains):
    """The same strain (path) at every point of a batch."""
    strains = np.asarray(strains)
    n = len(points.strain)
    return np.repeat(strains[..., None, :], n, axis=-2)


def _run(model, orientation, strains, time_step):
    """Stresses (steps, 6) of one history, and the points that took it."""
    points = _uniform(model, orientation)
    return points.drive(_copies(points, strains), time_step)[:, 0], points


def _refine(strains, pieces):
    """Split every leg of a strain path into equal pieces."""
    corners = np.vstack([np.zeros(6), strains])
    weights = np.arange(1, pieces + 1)[:, None] / pieces
    return np.vstack([a + weights * (b - a) for a, b in zip(corners, corners[1:])])


def _voigt_matrix(rotation):
    return Orientation(rotation).rotation_matrix_mandel


class _Checker:
    """What the laws see of the model under test."""

    def __init__(self, model, symmetry):
        self.model = model
        self.symmetry = symmetry
        self._runs = {}

    def history(self, orientation, strains, time_step):
        key = (orientation.tobytes(), strains.tobytes(), time_step)
        if key not in self._runs:
            self._runs[key] = _run(self.model, orientation, strains, time_step)
        return self._runs[key]

    def run(self, case, orientation=None, strains=None, time_step=None):
        return self.history(
            case.orientation if orientation is None else orientation,
            case.strains if strains is None else strains,
            case.time_step if time_step is None else time_step,
        )[0]

    def twin(
        self,
        case,
        orientation=None,
        strain=lambda e: e,
        stress=lambda s: s,
        clock=1.0,
        before=None,
    ):
        """Defect between a case and an altered copy that should match it.

        The copy takes the substeps the original needed, so that step size is
        never mistaken for a difference. ``before`` runs ahead of each substep.
        """
        original, points = self.history(case.orientation, case.strains, case.time_step)
        other = case.orientation if orientation is None else orientation
        copy = _uniform(self.model, other)
        try:
            for e, dt, _ in points.log:
                if before is not None:
                    before(copy, strain(e), dt * clock)
                copy.advance(strain(e), dt * clock)
            expected = stress(points.logged_stresses()[:, 0])
            got = copy.logged_stresses()[:, 0]
        except _NoAnswer:
            if before is not None:
                return None
            expected = stress(original)
            got = self.run(case, other, strain(case.strains), case.time_step * clock)
        return self.difference(case, expected, got)

    def stiffness(self, orientation):
        return _uniform(self.model, orientation).stiffness[0]

    def stress_scale(self, case, *stresses):
        floor = 1e-3 * np.abs(self.stiffness(case.orientation)).max()
        floor *= np.abs(case.strains).max()
        return max([floor, 1e-12] + [np.abs(s).max() for s in stresses])

    def difference(self, case, a, b):
        return np.abs(a - b).max() / self.stress_scale(case, a, b)

    def thermal_strain(self, orientation):
        """Thermal strain for a unit temperature rise, or None if not modelled."""
        points = _uniform(self.model, orientation)
        try:
            strain = points.model.calculate_thermal_strain(Scalar(1.0))
        except (AttributeError, NotImplementedError, ValueError):
            return None
        return np.atleast_2d(strain.components)[0]

    def finite_difference_tangent(self, case, h):
        """Forward and backward differences of the last step's stress."""
        points = _uniform(self.model, case.orientation)
        for strain in case.strains[:-1]:
            points.step(_copies(points, strain), case.time_step)
        # approach the end in smaller steps, so that the last one can be taken
        start = points.strain[0]
        last = _refine(case.strains[-1:] - start, 4) + start
        for strain in last[:-1]:
            points.step(_copies(points, strain), case.time_step / 4)
        end, time_step = _copies(points, case.strains[-1]), case.time_step / 4
        stress, tangent = points.trial(end, time_step)
        forward, backward = np.zeros((6, 6)), np.zeros((6, 6))
        for j, unit in enumerate(np.eye(6)):
            up = points.trial(end + h * unit, time_step, stress)[0][0]
            down = points.trial(end - h * unit, time_step, stress)[0][0]
            forward[:, j] = (up - stress[0]) / h
            backward[:, j] = (stress[0] - down) / h
        return forward, backward, tangent[0]

    def plastic_increments(self, case, stresses):
        compliance = np.linalg.inv(self.stiffness(case.orientation))
        elastic = stresses @ compliance.T
        plastic = case.strains - elastic
        return np.diff(plastic, axis=0, prepend=np.zeros((1, 6)))


# ---------------------------------------------------------------- the laws


def _rest(c, case):
    zero = np.zeros_like(case.strains)
    stress = c.run(case, strains=zero)
    reference = 1e-3 * np.abs(c.stiffness(case.orientation)).max()
    return np.abs(stress).max() / max(reference, 1e-12)


def _pure_trial(c, case):
    def detour(points, strain, time_step):
        elsewhere = 2 * points.strain - strain + 0.3 * np.abs(strain).max()
        try:
            points.trial(elsewhere, time_step)
        except _NoAnswer:
            pass

    return c.twin(case, before=detour)


def _guess(c, case):
    points = _uniform(c.model, case.orientation)
    for strain in case.strains[:-1]:
        points.step(_copies(points, strain), case.time_step)
    end = _copies(points, case.strains[-1])
    guess = points.guess(end)
    answers = []
    for scale in (1.0, 0.9, 1.1):
        try:
            answers.append(points.trial(end, case.time_step, scale * guess + 1e-3)[0])
        except _NoAnswer:
            pass  # saying "not converged" is honest, a different answer is not
    if len(answers) < 2:
        return None
    return max(c.difference(case, answers[0], a) for a in answers[1:])


def _local(c, case):
    n = _batch_size(c.model)
    factors = np.resize([1.0, 0.0, -0.6, 0.3], n)
    turn = np.array([np.eye(3), case.observer])[np.arange(n) % 2]
    orientations = turn @ case.orientation

    together = _Points(c.model, orientations)
    together.drive(factors[None, :, None] * case.strains[:, None, :], case.time_step)
    mixed = together.logged_stresses()
    worst = None
    for i in range(n):
        # the same point with every neighbour identical to itself
        alone = _Points(c.model, np.tile(orientations[i], (n, 1, 1)))
        try:
            for strain, time_step, _ in together.log:
                alone.advance(_copies(alone, strain[i]), time_step)
        except _NoAnswer:
            continue
        own = alone.logged_stresses()[:, i]
        worst = max(worst or 0.0, c.difference(case, mixed[:, i], own))
    return worst


def _frame(c, case):
    turn = _voigt_matrix(case.observer)
    defect = c.twin(
        case,
        orientation=case.observer @ case.orientation,
        strain=lambda e: e @ turn.T,
        stress=lambda s: s @ turn.T,
    )
    thermal = c.thermal_strain(case.orientation)
    if thermal is not None:
        other = c.thermal_strain(case.observer @ case.orientation)
        size = max(np.abs(thermal).max(), 1e-30)
        defect = max(defect, np.abs(turn @ thermal - other).max() / size)
    return defect


def _symmetric(c, case):
    thermal = c.thermal_strain(case.orientation)
    defect = 0.0
    for g in c.symmetry:
        same = case.orientation @ g
        defect = max(defect, c.twin(case, orientation=same))
        if thermal is not None:
            size = max(np.abs(thermal).max(), 1e-30)
            other = c.thermal_strain(same)
            defect = max(defect, np.abs(thermal - other).max() / size)
    return defect


def _persisting(case, measure, tolerance):
    """A defect that smaller steps do not remove.

    A single coarse step can show negative work from the step size alone, both
    in the sum that estimates the work and in an explicit update.
    """
    coarse = measure(case.strains, case.time_step)
    if coarse <= tolerance:
        return coarse
    fine = measure(_refine(case.strains, 4), case.time_step / 4)
    if fine <= tolerance:
        return fine
    finer = measure(_refine(case.strains, 16), case.time_step / 16)
    return finer if finer > 0.5 * fine else 0.0


def _passive(c, case):
    def negative_work(strains, time_step):
        stresses = c.run(case, strains=strains, time_step=time_step)
        before = np.vstack([np.zeros(6), stresses[:-1]])
        moved = np.diff(strains, axis=0, prepend=np.zeros((1, 6)))
        work = np.cumsum(np.sum(0.5 * (before + stresses) * moved, axis=1))
        scale = c.stress_scale(case, stresses) * np.abs(strains).max()
        return max(-work.min(), 0.0) / max(scale, 1e-30)

    return _persisting(case, negative_work, 1e-4)


def _converges(c, case):
    k = len(case.strains)
    keep = np.unique(np.linspace(0, k - 1, min(k, 3)).round().astype(int))

    def corners(pieces):
        fine = _refine(case.strains[keep], pieces)
        return c.run(case, strains=fine, time_step=case.time_step / pieces)[
            pieces - 1 :: pieces
        ]

    previous = corners(8)
    peak = c.difference(case, corners(4), previous)
    # Coarse steps can be erratic, so keep halving before calling it
    for pieces in (16, 32, 64):
        current = corners(pieces)
        change = c.difference(case, previous, current)
        if change <= max(0.75 * peak, 2e-3):
            return 0.0
        previous, peak = current, max(peak, change)
    return change


def _tangent(c, case):
    try:
        forward, backward, tangent = c.finite_difference_tangent(case, 1e-6)
    except _NoAnswer:
        return None
    middle = (forward + backward) / 2
    size = max(np.linalg.norm(middle), 1e-30)
    if np.linalg.norm(forward - backward) / size > 1e-2:
        return None  # a corner of the response: there is no derivative here
    return np.linalg.norm(tangent - middle) / size


def _path_independent(c, case):
    direct = c.run(case, strains=case.strains[-1:])[-1]
    return c.difference(case, c.run(case)[-1], direct)


def _conservative(c, case):
    try:
        # a wider step, to stand clear of a loosely converged stress
        forward, backward, _ = c.finite_difference_tangent(case, 1e-5)
    except _NoAnswer:
        return None
    middle = (forward + backward) / 2
    size = max(np.linalg.norm(middle), 1e-30)
    return np.linalg.norm(middle - middle.T) / size


def _no_clock(c, case):
    return max(c.twin(case, clock=factor) for factor in (1.0e-3, 1.0e3))


def _negative_plastic_work(c, case, strains, time_step):
    stresses = c.run(case, strains=strains, time_step=time_step)
    plastic = c.plastic_increments(replace(case, strains=strains), stresses)
    work = np.sum(stresses * plastic, axis=1)
    scale = c.stress_scale(case, stresses) * np.abs(strains).max()
    return max(-work.min(), 0.0) / max(scale, 1e-30)


def _dissipates(c, case):
    return _persisting(case, partial(_negative_plastic_work, c, case), 2e-4)


def _dissipates_each_step(c, case):
    return _negative_plastic_work(c, case, case.strains, case.time_step)


def _keeps_volume(c, case):
    plastic = c.plastic_increments(case, c.run(case)).cumsum(axis=0)
    return np.abs(plastic[:, :3].sum(axis=1)).max() / max(
        np.abs(case.strains).max(), 1e-30
    )


def _odd(c, case):
    return c.twin(case, strain=np.negative, stress=np.negative)


def _on_surface(c, case):
    # One large step from rest, then a little further the same way
    end = case.strains[-1]
    stresses = c.run(case, strains=np.array([end, 1.002 * end]))
    plastic = c.plastic_increments(replace(case, strains=end[None]), stresses[:1])
    if np.abs(plastic).max() < 0.05 * np.abs(end).max():
        return None  # it never yielded
    elastic = c.stiffness(case.orientation) @ (0.002 * end)
    moved = stresses[1] - stresses[0]
    for v in (elastic, moved):
        v[:3] -= v[:3].mean()
    # 1 for an elastic response, less once it yields, negative when it softens
    size = max(elastic @ elastic, 1e-30)
    leap = np.sqrt(moved @ moved / size)
    # a response many times the elastic one is a jump, not softening
    return leap if leap > 3 else moved @ elastic / size


def _is_elastic(claims):
    return claims["elastic"]


def _is_plastic(claims):
    return claims["plastic"]


LAWS = (
    Law("rest", "no strain, no stress", "no residual stress at the start", _rest, 1e-6),
    Law(
        "pure_trial",
        "asking about a step does not change the material",
        "state is committed only by update_state_variables",
        _pure_trial,
        2e-3,  # iterative models stop early, so allow them some slack
    ),
    Law(
        "guess",
        "the starting guess does not change the answer",
        "the step has one solution",
        _guess,
        2e-3,
    ),
    Law(
        "local",
        "points do not feel each other",
        "a local law (neighbours here are at rest, reversed or smaller)",
        _local,
        2e-3,
    ),
    Law(
        "frame",
        "turning the whole experiment turns the stress",
        "every directional property follows the orientation",
        _frame,
        5e-4,
    ),
    Law(
        "symmetry",
        "symmetric crystal orientations behave alike",
        "the declared symmetry",
        _symmetric,
        5e-4,
        lambda claims: claims["symmetry"] is not None,
    ),
    Law(
        "passive",
        "from rest, no loading path gives back more work than it took",
        "starts stress-free at its lowest energy, constant temperature",
        _passive,
        1e-4,
    ),
    Law(
        "converges",
        "smaller steps settle on one answer",
        "a well-posed law (no snap-back)",
        _converges,
        2e-3,
    ),
    Law(
        "tangent",
        "the returned tangent is the slope of the returned stress",
        "nothing: a wrong tangent slows the solver but not its converged answer",
        _tangent,
        1e-2,
        fatal=False,
    ),
    Law(
        "path_independent",
        "stress depends only on where the strain is",
        "elasticity",
        _path_independent,
        5e-4,
        _is_elastic,
    ),
    Law(
        "conservative",
        "closed loading loops do no net work",
        "elasticity with a stored energy",
        _conservative,
        1e-3,
        _is_elastic,
    ),
    Law(
        "no_clock",
        "faster or slower gives the same stress",
        "rate independence",
        _no_clock,
        5e-4,
        lambda claims: claims["rate_independent"],
    ),
    Law(
        "dissipates",
        "plastic work is never negative",
        "slip or von Mises flow, no backstress",
        _dissipates,
        2e-4,
        _is_plastic,
    ),
    Law(
        "coarse_steps",
        "plastic work is not negative at this step size either",
        "an implicit update. An explicit one may dip at coarse steps",
        _dissipates_each_step,
        2e-4,
        _is_plastic,
        fatal=False,
    ),
    Law(
        "keeps_volume",
        "plastic flow does not change volume",
        "metal plasticity",
        _keeps_volume,
        1e-5,
        _is_plastic,
    ),
    Law(
        "odd",
        "reversing all loading reverses the stress",
        "no twinning, non-Schmid or pressure effects",
        _odd,
        5e-4,
        _is_plastic,
    ),
    Law(
        "on_surface",
        "after yielding, pushing on keeps yielding",
        "rate-independent plasticity. An explicit update lands here too: it is"
        " only right in the limit of small steps",
        _on_surface,
        0.99,
        lambda claims: claims["plastic"] and claims["rate_independent"],
        fatal=False,
    ),
)


# ---------------------------------------------------------------- cases


def _rotation(axis, degrees):
    return Orientation.from_axis_angle(axis, np.radians(degrees)).rotation_matrix


def _describe_rotation(rotation):
    angle = np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    if angle < 1e-6:
        return "identity"
    values, vectors = np.linalg.eig(rotation)
    axis = np.real(vectors[:, np.argmin(np.abs(values - 1))])
    skew = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    if skew @ axis < 0:
        axis = -axis
    return f"{angle:.3g} degrees about {np.round(axis, 3) + 0.0}"


def _symmetry_rotations(symmetry, rng):
    if symmetry is None:
        return None
    if not isinstance(symmetry, str):
        return [np.asarray(g) for g in symmetry]
    generators = {
        "cubic": [([0, 0, 1], 90), ([1, 1, 1], 120)],
        "hexagonal": [([0, 0, 1], 60), ([1, 0, 0], 180)],
        "orthotropic": [([1, 0, 0], 180), ([0, 1, 0], 180)],
        "isotropic": [(rng.normal(size=3), 73.0), (rng.normal(size=3), 141.0)],
    }
    return [_rotation(axis, angle) for axis, angle in generators[symmetry]]


def _random_strain(rng, amplitude):
    direction = rng.normal(size=6)
    return amplitude * direction / np.linalg.norm(direction)


def _cases(number, amplitude, time_step, rng):
    """Straight, zigzag and looping strain paths at random orientations."""
    for i in range(number):
        kind = i % 3
        if kind == 0:
            strains = _refine(_random_strain(rng, amplitude)[None], 6)
        elif kind == 1:
            corners = [_random_strain(rng, amplitude) for _ in range(3)]
            strains = _refine(np.array(corners), 4)
        else:
            a, b = _random_strain(rng, amplitude), _random_strain(rng, amplitude)
            angle = np.linspace(0, 4 * np.pi, 17)[1:, None]
            strains = 0.5 * (np.sin(angle) * a + (1 - np.cos(angle)) * b)
        yield Case(
            Orientation.random(rng=rng).rotation_matrix,
            strains,
            time_step,
            Orientation.random(rng=rng).rotation_matrix,
        )


# ---------------------------------------------------------------- shrinking


def _simpler(case):
    """Candidate simplifications of a case, boldest first."""
    strains = case.strains
    for j in range(1, len(strains)):
        yield replace(case, strains=strains[-1:] if j == 1 else strains[:j])
        yield replace(case, strains=strains[:j])
    for i in range(len(strains) - 1):
        yield replace(case, strains=np.delete(strains, i, axis=0))
    if not np.allclose(case.orientation, np.eye(3)):
        yield replace(case, orientation=np.eye(3))
    for axis, angle in (([0, 0, 1], 90), ([0, 0, 1], 45), ([1, 1, 1], 30)):
        simple = _rotation(axis, angle)
        if np.allclose(case.observer, simple):
            break  # only ever move to an easier turn than the present one
        yield replace(case, observer=simple)
    for j in range(6):
        if np.any(strains[:, j]):
            fewer = strains.copy()
            fewer[:, j] = 0.0
            yield replace(case, strains=fewer)
    peak = np.abs(strains / _WEIGHTS).max()
    if peak > 0:
        unit = 10.0 ** np.floor(np.log10(peak))
        rounded = np.round(strains / _WEIGHTS / unit) * unit * _WEIGHTS
        if not np.allclose(rounded, strains, rtol=1e-12, atol=0):
            yield replace(case, strains=rounded)
        if peak > 2e-4:
            yield replace(case, strains=strains / 2)


def _shrink(fails, case, budget=250):
    progress = True
    while progress and budget > 0:
        progress = False
        for candidate in _simpler(case):
            budget -= 1
            if fails(candidate):
                case, progress = candidate, True
                break
            if budget <= 0:
                break
    return case


# ---------------------------------------------------------------- the check


def check_laws(
    model,
    symmetry=None,
    elastic=False,
    plastic=False,
    rate_independent=False,
    strain=5.0e-3,
    time_step=1.0e-3,
    cases=6,
    seed=0,
    only=None,
):
    """Try to break a constitutive model against the laws that fit its claims.

    Parameters
    ----------
    model : a constitutive model. It is copied, never changed.
    symmetry, elastic, plastic, rate_independent : what the model claims to be.
    strain : size of the loading cases. Make it well past yield.
    time_step : time per loading step.
    cases : random loading cases tried per law.
    only : names of the laws to run.
    """
    if elastic and plastic:
        raise ValueError("a model cannot claim to be both elastic and plastic")
    claims = {
        "symmetry": symmetry,
        "elastic": elastic,
        "plastic": plastic,
        "rate_independent": rate_independent or elastic,
    }
    rng = np.random.default_rng(seed)
    checker = _Checker(model, _symmetry_rotations(symmetry, rng))
    trials = list(_cases(cases, strain, time_step, rng))
    results = []
    for law in LAWS:
        if not law.applies(claims) or (only is not None and law.name not in only):
            continue
        results.append(_check(checker, law, trials))
    return Report(results)


def _measure(checker, law, case):
    try:
        return law.defect(checker, case), ""
    except _NoAnswer as error:
        return np.inf, f"the model gave no answer: {error}"
    except Exception as error:  # a crashing model is a finding, not a crash here
        return np.inf, f"the model raised {type(error).__name__}: {error}"


def _check(checker, law, trials):
    worst, worst_case, note, exercised = 0.0, None, "", False
    for case in trials:
        defect, message = _measure(checker, law, case)
        if defect is None:
            continue
        exercised = True
        if defect >= worst:
            worst, worst_case, note = defect, case, message
        if worst > law.tolerance:
            break
    if not exercised:
        return Result(law, "untested")
    if worst <= law.tolerance:
        return Result(law, "pass", worst)

    def fails(candidate):
        defect = _measure(checker, law, candidate)[0]
        return defect is not None and defect > law.tolerance

    small = _shrink(fails, worst_case)
    defect, note = _measure(checker, law, small)
    # an inaccuracy only warns, but a model that crashes is still a failure
    status = "FAIL" if law.fatal or not np.isfinite(worst) else "warn"
    return Result(law, status, defect, small, note)
