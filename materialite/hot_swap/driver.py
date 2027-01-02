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

"""The driver of Hot Swap, which owns the clock and the melting."""

import warnings
from dataclasses import dataclass, field

import numpy as np
from materialite.models.convolution_steps import threads_for
from materialite.models.device import check_device, get_array_module, to_host
from materialite.models.memory import forget
from materialite.models.model import Model
from materialite.models.shared_elements import share_elements
from materialite.models.solidification_conditions import ConditionsRecorder
from materialite.models.solidification_model import SolidificationModel
from materialite.tensor import Orientation, Scalar
from numba import njit, prange

from .powder_and_pores import (
    Bubbles,
    KeyholePores,
    get_material_state,
    has_material_state,
    read_material_state,
)

LIQUID, ABSENT = -1, -2
# Layers of absent points around the grid, so that a look at a neighbor, or at the
# one behind it, never leaves the arrays
RIM = 2
_MOST_PIECES = 100_000


class Rule:
    """
    A solidification or a coarsening rule.

    Write ``advance``. A rule that needs short steps also writes ``longest_step``. A
    rule may keep what it likes between steps, on any grid of its own: the driver only
    looks at ``state.grain``. Of the arrays of a ``Step`` it must keep copies, such as
    ``step.temperature.copy()``, and not the arrays themselves: the driver writes the
    temperatures of later steps over them, without an error.
    """

    needs_orientations = False

    def start(self, state):
        """Get ready for a run. Forget the last one."""

    def longest_step(self, state, step):
        """
        The longest time in s that this rule can take from here.

        ``step`` is the rest of the time to the next temperature of the source.
        """
        return np.inf

    def advance(self, state, step):
        """
        Change ``state.grain`` over one step.

        A solidification rule gives a grain to points of ``step.undercooled``. A
        coarsening rule changes the grain of points that have one.
        """
        raise NotImplementedError

    def leave(self, state, points):
        """
        Forget what is known of points that went away, whose temperature became NaN.

        They are ABSENT now. If they come back, they do so as new metal or powder.
        """

    def finish(self, state):
        """
        Change ``state.grain`` a last time, after the last temperature.

        For a solidification rule that waits until it knows how the metal cools. It may
        only give grains to points that have cooled below the liquidus.
        """

    def close(self):
        """
        Say what is left to say, and let go of what is not needed any more.

        The driver always calls this at the end, also when a run stops with an error,
        which can be before ``start``.
        """


@dataclass
class State:
    """
    What the parts share. The arrays are NumPy or CuPy arrays, as ``xp`` says.

    The grid is flat and has a rim of absent points, so the neighbors of points ``p``
    are at ``p[:, None] + offsets``.

    Attributes
    ----------
    grain : array of int
        Row of the grain in ``rotations``, LIQUID, or ABSENT for a point that is not
        there: powder, a pore, a layer to come, and the rim.
    rotations : array, shape (grains, 3, 3), or None
        Rotation matrix of each grain. Its columns are the crystal axes.
    dimensions : tuple of int
        Points along x, y and z, without the rim.
    strides : tuple of int
        Distance in the flat arrays between neighbors along x, y and z.
    spacing : float
        Distance between points in m.
    origin : tuple of float
        Place of the first point of the Material in m.
    liquidus_temperature : float
        In K.
    rng : numpy.random.Generator
        The random numbers of the run.
    capture_time : array
        Time in s at which each point last became solid, NaN if it is liquid. A rule
        that knows it better than to one step writes it here together with the grain.
    last_grain : array of int
        The grain that each liquid or absent point had when it was last solid. A point
        that never freezes gets it back. The driver writes it when solid melts. A rule
        that freezes a point and melts it again in one ``advance`` does so itself. It is
        ABSENT for powder that has melted and not frozen yet.
    """

    xp: object
    grain: object
    rotations: object
    dimensions: tuple
    strides: tuple
    spacing: float
    liquidus_temperature: float
    rng: np.random.Generator
    capture_time: object = None
    last_grain: object = None
    origin: tuple = (0.0, 0.0, 0.0)

    def add_grains(self, rotations):
        """New grains with these rotation matrices, which get the next rows."""
        if len(rotations):
            new = self.xp.asarray(rotations)
            self.rotations = self.xp.concatenate([self.rotations, new])

    def random(self, number):
        """Random numbers in [0, 1), the same on a CPU and a GPU."""
        return self.xp.asarray(self.rng.random(int(number)))

    def get_offsets(self):
        """
        Offsets to the 26 neighbors in the flat arrays, and the distances in points.
        """
        steps = np.indices((3, 3, 3)).reshape(3, -1).T - 1
        steps = steps[np.any(steps != 0, axis=1)]
        distances = np.linalg.norm(steps, axis=1)
        return self.xp.asarray(steps @ self.strides), self.xp.asarray(distances)

    def get_places(self, points):
        """x, y and z numbers of points, counted from the corner of the rim."""
        sx, sy, _ = self.strides
        return points // sx, points % sx // sy, points % sy


@dataclass
class Step:
    """
    A piece of time in which the temperature of each point changes linearly.

    The arrays are only good during a call. The driver writes other temperatures over
    them in later steps, so a rule that keeps one must keep a copy.

    Attributes
    ----------
    start, end : float
        In s.
    before, temperature : array
        Temperature of each point in K at the start and at the end. NaN where a point
        is absent.
    undercooled : array of int
        The liquid points that are below the liquidus at the end.
    liquid : array of int
        All liquid points, by number.

    Both lists are those from when the solidification rule gets the step. The coarsening
    rule gets the same ones, also with points that have frozen since.
    """

    start: float
    end: float
    before: object
    temperature: object
    undercooled: object = None
    liquid: object = None

    @property
    def duration(self):
        return self.end - self.start


class HotSwap(Model):
    """
    Simulate melting, solidification and coarsening with parts of your choice.

    The parts share one clock. The driver reads the temperatures of the source one
    after the other. In each step it melts the points at or above the liquidus, lets
    the solidification rule give grains to the liquid, and lets the coarsening rule
    change the grains of the solid. If a rule needs a shorter step than the source
    gives, the driver cuts the step and takes the temperature in between as linear in
    time. The grains do not change the temperature.

    Parameters
    ----------
    temperature : object
        Anything with ``get_temperatures(material)``, which gives pairs of a time in s
        and the temperature in K of every point, in the order of time: a
        ``ConvolutionTemperature`` on a CPU or a GPU, a ``RosenthalTemperature``, a
        ``FiniteDifferenceTemperature``, a ``DirectionalTemperature``, a
        ``UniformTemperature`` for a heat treatment, a ``FieldTemperature`` with a
        recorded history, or your own. NaN marks a point that is not there yet. A time
        given twice marks a jump, in which no time passes.
    liquidus_temperature : float, optional
        Temperature in K from which on a point is liquid. By default that of the
        temperature part, if it has one.
    solidification : Rule or SolidificationModel, optional
        ``RodgersSolidification``, a ``SolidificationModel`` or your own. Without it
        nothing may melt. ``AutomatonSolidification`` says how the model runs here.
    coarsening : Rule, optional
        Such as ``PottsCoarsening``. Without it the solid keeps its grains.
    seed : int, default 0
        Seed of the random numbers. Use another one for a second run on the same
        Material, such as for its next layer.
    device : {"cpu", "gpu"}, default "cpu"
        Where the grains live. "gpu" needs CuPy. A source on the other device works,
        but its temperatures are copied at every step.
    grain_label, orientation_label : str
        Fields with the grain number and the crystal orientation of each point.
    record_conditions : bool, default False
        Whether to also find how each point froze. See the notes.
    melt_powder : bool, default False
        Whether points where the field ``solid`` is 0 melt too, and become metal when they
        freeze. See the notes.
    record_material_state : bool, default False
        Whether to also say what each point is made of, in the field ``material_state``:
        the powder layer, unmelted powder, a keyhole pore, the base or melted metal. See the
        notes. Always on with ``keyhole_pores``, and for a Material that has the field.
    keyhole_pores : KeyholePores, optional
        Leaves pores in the melt pools of deep keyholes. Needs ``melt_powder=True``, because
        a pore that melts again is filled as powder is.

    Notes
    -----
    The returned Material has the new grains, the orientations that belong to them, and
    ``capture_time``: the time in s at which each point last became solid, by the clock
    of the run in which it did. A second run keeps it for the points that it does not
    melt. It is NaN where the material never melted.

    With ``record_conditions`` it has the fields of ``SolidificationConditions`` too, with
    the same values: ``liquidus_time``, ``cooling_rate``, ``thermal_gradient``,
    ``front_speed`` and ``melt_count``. They come from the temperatures alone, so they do
    not depend on the solidification part. Powder has none, unless it can melt.
    They are those of this run, also where an earlier run left others. The conditions are
    found on the CPU.

    A point that is still liquid at the end, or that falls from the liquidus or above to
    below it in a jump, has no known way of freezing. It gets back the grain it had
    before it melted, its ``capture_time`` is NaN, and a warning says how many there
    are. Liquid that was below the liquidus before the jump goes on freezing after it,
    at once if it is much colder then, and can take a grain that a point next to it has
    just got back. The warning does not count these points.

    No grains grow in from outside of the Material. The melt should stay away from its
    sides, or the grains near them are too few. ``ConvolutionMicrostructureGPUModel``
    adds metal at the sides if the laser comes near them, so there the two differ.

    Points where the field ``solid`` is 0 are not there, and no grain grows through
    them. With ``melt_powder`` they are not there until the temperature reaches the
    liquidus. Then they are liquid as any other, and where a grain takes them their
    ``solid`` becomes 1, as in ``SolidificationModel``. Those that never freeze stay as
    they were. This is so for all points with a ``solid`` of 0, also for pores, and metal
    does not shrink or flow. The sources do not know about powder and conduct heat in it
    as in metal.

    **What each point is made of.** With ``record_material_state`` the returned Material has
    the field ``material_state``, with the numbers of ``MaterialState``. Metal is ``MELTED``
    if it melted in this run or has a ``capture_time`` from one before, and else ``BASE``.
    Powder is ``UNMELTED_POWDER`` if there is melted metal anywhere above it, and else still
    ``POWDER_LAYER``. The first is the lack of fusion between tracks and layers. It is also
    the powder below an edge of a track that hangs over it, so leave out the sides of the
    scanned area when you measure porosity. Its share of the volume is an upper bound for
    that of the gas: powder fills about half of its room, and is not pressed together here.
    A later run on the same Material goes on from the field and brings it up to date, also
    if it does not ask for it. Where the field does not fit the field ``solid``, as after a
    new layer was added, ``solid`` counts.

    Hot Swap knows the field by its name and its values only. A field of your own that is
    called ``material_state`` and holds nothing but the numbers 0 to 4 is written over by
    every run, so give such a field another name. One with any other value is left alone, and
    stops a run with ``record_material_state``.

    **Keyhole pores** are ``KEYHOLE_PORE`` and have a ``solid`` of 0. Grains grow around
    them. If a later track melts a point of a pore, it is filled with metal again. A pore
    keeps a grain number, which means nothing, and has no ``capture_time`` and no freezing
    conditions but its ``melt_count``. See ``KeyholePores`` for how many there are and where.

    Orientations belong to grains: all points of a grain need the same one.

    On a CPU it runs on the threads of Numba. To run two at once in one Python process,
    Numba needs its threading layer "tbb" or "omp": with "workqueue" it ends Python.

    Examples
    --------
    One track over random grains. The thermal properties are the defaults of the
    source, and the growth law is that of the convolution models: neither is alloy
    data.

    >>> from materialite import Material
    >>> from materialite.hot_swap import (
    ...     HotSwap,
    ...     LaserPath,
    ...     PottsCoarsening,
    ...     RodgersSolidification,
    ...     RosenthalTemperature,
    ... )
    >>> material = Material(dimensions=[40, 40, 20], spacing=[5e-6, 5e-6, 5e-6])
    >>> material = material.create_voronoi(num_regions=60, label="grain")
    >>> material = material.assign_random_orientations(region_label="grain")
    >>> path = LaserPath.single_line_scan(
    ...     start=[0, 1e-4, 95e-6], end=[1.0e-3, 1e-4, 95e-6], velocity=0.5, power=100
    ... )
    >>> simulate = HotSwap(
    ...     temperature=RosenthalTemperature(path, time_step=4e-6),
    ...     liquidus_temperature=1609.0,
    ...     solidification=RodgersSolidification(lambda dT: 1.09e-10 * dT**5.23),
    ...     coarsening=PottsCoarsening(Q=285000.0, K_0=0.2994, K_MC=0.27695),
    ... )
    >>> material = material.run(simulate)
    >>> grains = material.extract("grain")
    """

    def __init__(
        self,
        temperature,
        liquidus_temperature=None,
        solidification=None,
        coarsening=None,
        seed=0,
        device="cpu",
        grain_label="grain",
        orientation_label="orientation",
        record_conditions=False,
        melt_powder=False,
        record_material_state=False,
        keyhole_pores=None,
    ):
        if not callable(getattr(temperature, "get_temperatures", None)):
            raise TypeError(
                "The temperature part needs a method get_temperatures(material)."
            )
        if isinstance(solidification, SolidificationModel):
            from materialite.hot_swap.automaton import AutomatonSolidification

            solidification = AutomatonSolidification(solidification)
        for slot, part in [
            ("solidification", solidification),
            ("coarsening", coarsening),
        ]:
            if part is not None and not isinstance(part, Rule):
                raise TypeError(
                    f"The {slot} part must be a hot_swap.Rule or None, not a "
                    f"{type(part).__name__}."
                )
        if liquidus_temperature is None:
            liquidus_temperature = getattr(temperature, "liquidus_temperature", None)
        if liquidus_temperature is None:
            raise ValueError(
                f"Give a liquidus_temperature: this {type(temperature).__name__} has none."
            )
        if keyhole_pores is not None:
            if not isinstance(keyhole_pores, KeyholePores):
                raise TypeError(
                    "keyhole_pores must be a hot_swap.KeyholePores or None, not a "
                    f"{type(keyhole_pores).__name__}."
                )
            if not melt_powder:
                raise ValueError("keyhole_pores need melt_powder=True.")
        for part in (temperature, solidification, coarsening, keyhole_pores):
            other = getattr(part, "liquidus_temperature", None)
            if other is not None and not np.isclose(
                other, liquidus_temperature, rtol=1e-9
            ):
                raise ValueError(
                    f"{type(part).__name__} has a liquidus temperature of {other} K, "
                    f"but the simulation has {liquidus_temperature} K."
                )
        self.temperature = temperature
        self.liquidus_temperature = float(liquidus_temperature)
        self.solidification = solidification
        self.coarsening = coarsening
        self.seed = seed
        self.device = check_device(device)
        self.grain_label = grain_label
        self.orientation_label = orientation_label
        self.record_conditions = record_conditions
        self.melt_powder = melt_powder
        self.record_material_state = record_material_state or keyhole_pores is not None
        self.keyhole_pores = keyhole_pores

    def run(self, material):
        self.verify_material(material, [self.grain_label])
        self._check_new_fields(material)
        if self.record_material_state:
            read_material_state(material)
        xp = get_array_module(self.device)
        parts = [p for p in (self.solidification, self.coarsening) if p is not None]
        numbers, grain = np.unique(
            material.extract(self.grain_label), return_inverse=True
        )
        grain = grain.reshape(-1)
        rotations = self._get_rotations(material, grain, len(numbers), parts)
        state = self._make_state(xp, material, rotations)
        inside = self._get_inside(state)

        last = xp.full(len(state.grain), ABSENT)
        last[inside] = xp.asarray(grain)
        has_metal = xp.zeros(len(last), dtype=bool)
        is_metal = self.get_solid(material) > 0
        has_metal[inside] = xp.asarray(is_metal)
        capture_time = xp.full(len(last), np.nan)
        if "capture_time" in material.get_fields():
            capture_time[inside] = xp.asarray(material.extract("capture_time"))
        powder = xp.flatnonzero(~has_metal[inside])
        melted = xp.zeros(len(last), dtype=bool)
        state.capture_time, state.last_grain = capture_time, last
        history = _History(melted, xp.zeros(0, dtype=int), 0)
        history.powder = inside[powder]
        if self.melt_powder and (len(powder) or self.keyhole_pores is not None):
            by_point = "solid" in material.fields.columns
            if "solid" in material.get_fields() and not by_point:
                raise ValueError(
                    'melt_powder changes the field "solid", which is given by region. '
                    "Give it by point: material.create_fields("
                    '{"solid": material.extract("solid")}).'
                )
            history.powder_grain = last.copy()
            history.molten_powder = xp.zeros(0, dtype=int)
        if self.keyhole_pores is not None:
            history.bubbles = Bubbles(self.keyhole_pores, state, RIM, ABSENT)
            history.is_pore = xp.zeros(len(last), dtype=bool)

        recorder = None
        if self.record_conditions:
            can_melt = None if self.melt_powder else is_metal
            recorder = ConditionsRecorder(material, self.liquidus_temperature, can_melt)
        old_time, old = None, None
        # The temperatures with the rim take turns in two arrays
        spare = [xp.full(len(last), np.nan) for _ in range(2)]
        try:
            for time, given in self.temperature.get_temperatures(material):
                time = float(time)
                given = _to_device(xp, given).reshape(-1)
                if len(given) != material.num_points:
                    raise ValueError(
                        "The source must give one temperature for each point of the "
                        "Material."
                    )
                new = self._add_rim(state, given, spare.pop())
                if history.bubbles is not None:
                    cold = history.bubbles.release(state, new)
                    history.powder = xp.concatenate([history.powder, cold])
                if history.powder_grain is not None:
                    self._melt_powder(state, history, old, new)
                if len(history.powder):
                    _take_away(new, history.powder)
                if old is None:
                    for part in parts:
                        part.start(state)
                elif time < old_time:
                    raise ValueError("The times of the source must not decrease.")
                if old is not None and time > old_time:
                    self._cross(state, history, Step(old_time, time, old, new), parts)
                else:
                    self._jump(state, history, old, new)
                if history.powder_grain is not None:
                    self._return_powder(state, history, new)
                if history.bubbles is not None:
                    self._leave_pores(state, history, time, new)
                if recorder is not None:
                    recorder.follow(time, given)
                if old is not None:
                    spare.append(old)
                old_time, old = time, new
            if old is None:
                raise ValueError("The source gave no temperatures.")
            for part in parts:
                part.finish(state)
        finally:
            for part in parts:
                part.close()
        self._note_captures(state, history, history.liquid, old_time)
        if history.bubbles is not None:
            history.bubbles.warn()
        new = self._finish(material, state, history, inside, numbers)
        if recorder is None:
            return new
        if history.is_pore is not None:
            recorder.leave_out(np.flatnonzero(to_host(history.is_pore[inside])))
        return new.create_fields(recorder.get_fields())

    def _check_new_fields(self, material):
        """Stop before a long run whose results could not be written."""
        names = ["capture_time"]
        if self.record_material_state:
            names.append("material_state")
        if self.record_conditions:
            names += ConditionsRecorder.FIELDS
        for region, table in material._regional_fields.items():
            taken = [name for name in names if name in table.columns]
            if taken:
                raise ValueError(
                    f"Hot Swap gives each point its own {', '.join(taken)}, but the "
                    f"Material has that by region, for each '{region}'. Remove it first, "
                    f"with material.remove_field('{taken[0]}', '{region}')."
                )

    def _get_rotations(self, material, grain, num_grains, parts):
        """Rotation matrix of each grain, or None if the Material has none."""
        if self.orientation_label not in material.get_fields():
            for part in parts:
                if part.needs_orientations:
                    raise AttributeError(
                        f"{type(part).__name__} needs the crystal orientations of the "
                        f"grains in the field '{self.orientation_label}'."
                    )
            return None
        of_points = material.extract(self.orientation_label).rotation_matrix
        of_points = np.broadcast_to(of_points, (len(grain), 3, 3))
        first = np.zeros(num_grains, dtype=int)
        first[grain[::-1]] = np.arange(len(grain))[::-1]
        rotations = of_points[first]
        if not np.allclose(of_points, rotations[grain], atol=1e-6):
            raise ValueError(
                f"Points of the same '{self.grain_label}' have different values of "
                f"'{self.orientation_label}'. Hot Swap moves grains with one "
                "orientation each."
            )
        return rotations

    def _make_state(self, xp, material, rotations):
        spacing = np.asarray(material.spacing, dtype=float)
        if not np.allclose(spacing, spacing[0], rtol=1e-9, atol=0):
            raise ValueError("Hot Swap needs the same spacing along x, y and z.")
        dimensions = tuple(int(n) for n in material.dimensions)
        _, wide_y, wide_z = (n + 2 * RIM for n in dimensions)
        size = (dimensions[0] + 2 * RIM) * wide_y * wide_z
        return State(
            xp=xp,
            grain=xp.full(size, ABSENT),
            rotations=None if rotations is None else xp.asarray(rotations),
            dimensions=dimensions,
            strides=(wide_y * wide_z, wide_z, 1),
            spacing=float(spacing[0]),
            liquidus_temperature=self.liquidus_temperature,
            rng=np.random.default_rng(self.seed),
            origin=tuple(float(x) for x in material.origin),
        )

    def _get_inside(self, state):
        """The points of the Material, in its order, in the arrays with the rim."""
        x, y, z = (state.xp.arange(n) + RIM for n in state.dimensions)
        sx, sy, sz = state.strides
        places = x[:, None, None] * sx + y[None, :, None] * sy + z[None, None, :] * sz
        return places.reshape(-1)

    def _add_rim(self, state, given, new):
        """Write the temperatures of the Material in an array with a rim of NaN."""
        with_rim = new.reshape([n + 2 * RIM for n in state.dimensions])
        inside = with_rim[RIM:-RIM, RIM:-RIM, RIM:-RIM]
        _copy(given.reshape(state.dimensions), inside)
        return new

    def _cross(self, state, history, whole, parts):
        """Go from one temperature of the source to the next."""
        start = whole.start
        # A point that appears or goes away does so at once
        appearing = self._update_presence(state, history, whole.temperature)
        if len(appearing):
            whole.before[appearing] = whole.temperature[appearing]
        at_start = whole.before
        for number in range(_MOST_PIECES):
            rest = Step(start, whole.end, at_start, whole.temperature)
            rest.liquid = history.liquid
            rest.undercooled = self._get_undercooled(history, rest.temperature)
            longest = min([p.longest_step(state, rest) for p in parts], default=np.inf)
            if longest >= rest.duration:
                self._advance(state, history, rest)
                return
            end = start + float(longest)
            share = (end - whole.start) / whole.duration
            if len(history.pieces) < 2:
                history.pieces.append(state.xp.empty_like(whole.before))
            at_end = history.pieces[number % 2]
            _go_part_of_the_way(whole.before, whole.temperature, share, at_end)
            self._advance(state, history, Step(start, end, at_start, at_end))
            start, at_start = end, at_end
        raise RuntimeError(
            f"The step from {whole.start:.6g} to {whole.end:.6g} s needs more than "
            f"{_MOST_PIECES} pieces. A growth law that rises without end does this "
            "where metal is quenched: let it level off."
        )

    def _advance(self, state, history, step):
        self._melt(state, history, step.temperature)
        step.liquid = history.liquid
        step.undercooled = self._get_undercooled(history, step.temperature)
        if self.solidification is not None:
            self.solidification.advance(state, step)
            self._note_captures(state, history, step.undercooled, step.end)
        if self.coarsening is not None:
            self.coarsening.advance(state, step)

    def _note_captures(self, state, history, points, time):
        """Points that a rule froze without saying when did so at this time."""
        new = points[state.grain[points] >= 0]
        new = new[state.xp.isnan(state.capture_time[new])]
        state.capture_time[new] = time
        history.liquid = history.liquid[state.grain[history.liquid] == LIQUID]

    def _get_undercooled(self, history, temperature):
        liquid = history.liquid
        return liquid[temperature[liquid] < self.liquidus_temperature]

    def _update_presence(self, state, history, temperature):
        """
        Take the grain of points that go away, and give it to those that appear.

        Returns the points that appear.
        """
        xp, grain = state.xp, state.grain
        changed = _find_changed_presence(xp, temperature, grain)
        is_there = xp.isfinite(temperature[changed])
        gone, appearing = changed[~is_there], changed[is_there]
        solid = gone[grain[gone] >= 0]
        state.last_grain[solid] = grain[solid]
        grain[gone] = ABSENT
        if len(gone):
            for part in (self.solidification, self.coarsening):
                if part is not None:
                    part.leave(state, gone)
        history.liquid = history.liquid[grain[history.liquid] == LIQUID]
        grain[appearing] = state.last_grain[appearing]
        return appearing

    def _melt(self, state, history, temperature):
        """Take the grain of the points that are at or above the liquidus."""
        grain = state.grain
        melting = _find_melting(state.xp, temperature, self.liquidus_temperature, grain)
        if len(melting):
            state.last_grain[melting] = grain[melting]
            self._make_liquid(state, history, melting)

    def _make_liquid(self, state, history, points, what="points"):
        if self.solidification is None:
            raise ValueError(
                f"{len(points)} {what} melted, and there is no solidification part to "
                "freeze them. Pick one, or use a source that stays below the liquidus of "
                f"{self.liquidus_temperature} K."
            )
        state.grain[points] = LIQUID
        state.capture_time[points] = np.nan
        history.melted[points] = True
        liquid = state.xp.concatenate([history.liquid, points])
        if state.xp is np:
            # Two lists that are mostly in order. This kind makes use of that
            history.liquid = np.sort(liquid, kind="stable")
        else:
            history.liquid = state.xp.sort(liquid)

    def _melt_powder(self, state, history, before, temperature):
        """Make liquid of the powder that is at or above the liquidus."""
        melting, powder = _split_off_hot(
            state.xp, temperature, history.powder, self.liquidus_temperature
        )
        if not len(melting):
            return
        self._make_liquid(state, history, melting, "points of powder")
        history.powder = powder
        history.molten_powder = state.xp.concatenate([history.molten_powder, melting])
        # It had no grain. What does not freeze is powder again
        state.last_grain[melting] = ABSENT
        if before is not None:
            before[melting] = temperature[melting]

    def _return_powder(self, state, history, temperature):
        """Molten powder that went away or froze in a jump is powder again."""
        points = history.molten_powder
        is_back = (state.grain[points] == ABSENT) & (state.last_grain[points] == ABSENT)
        back = points[is_back]
        if len(back):
            history.molten_powder = points[~is_back]
            history.powder = state.xp.concatenate([history.powder, back])
            temperature[back] = np.nan

    def _leave_pores(self, state, history, time, temperature):
        """Take away the metal and the liquid where bubbles become keyhole pores."""
        points = history.bubbles.place(state, time, temperature, history.melted)
        if not len(points):
            return
        temperature[points] = np.nan
        self._update_presence(state, history, temperature)
        state.capture_time[points] = np.nan
        history.is_pore[points] = True
        molten = history.molten_powder
        history.molten_powder = molten[~state.xp.isin(molten, points)]

    def _jump(self, state, history, before, temperature):
        """The temperature changes and no time passes, also at the start."""
        self._update_presence(state, history, temperature)
        self._melt(state, history, temperature)
        if before is None:
            return
        # Liquid that was below the liquidus before goes on freezing from there
        cold = self._get_undercooled(history, temperature)
        frozen = cold[before[cold] >= self.liquidus_temperature]
        state.grain[frozen] = state.last_grain[frozen]
        history.liquid = history.liquid[state.grain[history.liquid] == LIQUID]
        history.num_jumped += len(frozen)

    def _finish(self, material, state, history, inside, numbers):
        xp, grain = state.xp, state.grain
        solid = None
        if history.powder_grain is not None:
            # Also what froze and is liquid again now, or went away since: it gets back
            # the grain that it had as metal
            points = history.molten_powder
            points = points[(grain[points] >= 0) | (state.last_grain[points] >= 0)]
            is_new = xp.zeros(len(grain), dtype=bool)
            is_new[points] = True
            if history.is_pore is not None:
                history.is_pore &= ~is_new
            is_pore = self._get_pores(history, inside)
            if len(points) or self.keyhole_pores is not None:
                solid = np.array(self._get_solid_field(material))
                solid[to_host(is_new[inside])] = 1
                solid[is_pore] = 0
            no_grain = xp.flatnonzero((grain < 0) & (state.last_grain == ABSENT))
            state.last_grain[no_grain] = history.powder_grain[no_grain]
        if history.num_jumped:
            warnings.warn(
                f"{history.num_jumped} points fell from the liquidus or above to below "
                "it in no time, where the source gives one time twice. They have the "
                "grains they had before they melted. Let the source cool them over "
                "some time, so that they can freeze.",
                stacklevel=3,
            )
        if len(history.liquid):
            warnings.warn(
                f"{len(history.liquid)} points were still liquid when the temperatures "
                "ended. They have the grains they had before they melted. Let the "
                "source go on until the metal is solid.",
                stacklevel=3,
            )
        lost = xp.flatnonzero(grain < 0)
        grain[lost] = state.last_grain[lost]
        new = to_host(grain[inside])
        belongs_to_grains = any(
            region == self.grain_label and self.orientation_label in table.columns
            for region, table in material._regional_fields.items()
        )
        rotations = None if state.rotations is None else to_host(state.rotations)
        if rotations is not None and len(rotations) > len(numbers):
            old_number = len(numbers)
            numbers = self._add_numbers(material, numbers, len(rotations) - old_number)
            if self.grain_label in material._regional_fields:
                rows = {self.grain_label: numbers[old_number:]}
                if belongs_to_grains:
                    rows[self.orientation_label] = Orientation(
                        rotations[old_number:], "p"
                    )
                material = material.update_regional_field(self.grain_label, rows)
        fields = {
            self.grain_label: numbers[new],
            "capture_time": to_host(state.capture_time[inside]),
        }
        if solid is not None:
            fields["solid"] = solid
        melted = to_host(history.melted[inside])
        # An old field would be wrong where something changed
        if self.record_material_state or has_material_state(material):
            fields["material_state"] = get_material_state(
                material,
                self._get_solid_field(material) if solid is None else solid,
                melted,
                self._get_pores(history, inside),
            )
        if rotations is not None and not belongs_to_grains:
            orientations = Orientation(rotations, "p")
            fields[self.orientation_label] = share_elements(orientations, new)
        return forget(material, melted, melted=True).create_fields(fields)

    def _get_solid_field(self, material):
        if "solid" in material.get_fields():
            return material.extract("solid")
        return np.ones(material.num_points)

    def _get_pores(self, history, inside):
        """Whether each point is a keyhole pore of this run."""
        if history.is_pore is None:
            return np.zeros(len(inside), dtype=bool)
        return to_host(history.is_pore[inside])

    def _add_numbers(self, material, numbers, how_many):
        """Labels of new grains, after the largest of the points and of the table."""
        known = [numbers]
        if self.grain_label in material._regional_fields:
            table = material._regional_fields[self.grain_label]
            known.append(table[self.grain_label].to_numpy())
        if not all(np.issubdtype(labels.dtype, np.integer) for labels in known):
            raise ValueError(
                f"New grains are numbered on from the largest '{self.grain_label}', "
                "which needs whole numbers as grain labels."
            )
        largest = max(int(labels.max()) for labels in known)
        return np.append(numbers, largest + 1 + np.arange(how_many))


@dataclass
class _History:
    melted: object
    # The points that are liquid now, in order
    liquid: object
    # How many points went from liquid to undercooled in a jump
    num_jumped: int
    # The points without metal, in any order
    powder: object = None
    # Only if powder can melt: the grains that points had at the start, and the points
    # that were powder and have melted
    powder_grain: object = None
    molten_powder: object = None
    # Only with keyhole pores: those to come, and whether each point is or was in one
    bubbles: object = None
    is_pore: object = None
    # Room for the temperatures at the start and the end of a piece of a step
    pieces: list = field(default_factory=list)


# These look at every point in every step, and mostly find none. Compiled, they go over
# the points once, where the same in NumPy fills an array for each comparison. In a large
# Material blocks of points go to several threads. What they find is the same, and in the
# order of the points

_BLOCK = 16384
# With fewer points than this, threads take longer to start than they save
_FEWEST_FOR_THREADS = 200_000


def _copy(values, out):
    if isinstance(out, np.ndarray) and values.size >= _FEWEST_FOR_THREADS:
        with threads_for(values.size):
            _copy_on_threads(values, out)
    else:
        out[:] = values


@njit(cache=True, parallel=True)
def _copy_on_threads(values, out):
    for i in prange(len(values)):
        out[i] = values[i]


def _find_changed_presence(xp, temperature, grain):
    """Points that have a temperature and are absent, or the other way around."""
    if xp is not np:
        return xp.flatnonzero(xp.isfinite(temperature) == (grain == ABSENT))
    return _find(temperature, None, grain)


def _find_melting(xp, temperature, liquidus, grain):
    """Solid points that are at or above the liquidus."""
    if xp is not np:
        return xp.flatnonzero((temperature >= liquidus) & (grain >= 0))
    return _find(temperature, float(liquidus), grain)


def _find(temperature, liquidus, grain):
    """What the two above look for, the first of them with a liquidus of None."""
    if len(grain) < _FEWEST_FOR_THREADS:
        return _find_on_one_thread(temperature, liquidus, grain)
    with threads_for(len(grain)):
        return _find_on_threads(temperature, liquidus, grain)


@njit(cache=True, inline="always")
def _is_sought(temperature, liquidus, grain):
    # Numba compiles only the case that it needs, as None has a type of its own. Put into
    # the loops by Numba itself, it is faster there
    if liquidus is None:
        return np.isfinite(temperature) == (grain == ABSENT)
    return (temperature >= liquidus) & (grain >= 0)


@njit(cache=True)
def _find_on_one_thread(temperature, liquidus, grain):
    num = 0
    for i in range(len(grain)):
        num += _is_sought(temperature[i], liquidus, grain[i])
    found, place = np.empty(num, np.intp), 0
    for i in range(len(grain) if num else 0):
        if _is_sought(temperature[i], liquidus, grain[i]):
            found[place] = i
            place += 1
    return found


@njit(cache=True, parallel=True)
def _find_on_threads(temperature, liquidus, grain):
    ends = np.zeros((len(grain) + _BLOCK - 1) // _BLOCK + 1, np.intp)
    for block in prange(len(ends) - 1):
        part = slice(block * _BLOCK, (block + 1) * _BLOCK)
        found = _find_on_one_thread(temperature[part], liquidus, grain[part])
        ends[block + 1] = len(found)
    ends = np.cumsum(ends)
    all_found = np.empty(ends[-1], np.intp)
    for block in prange(len(ends) - 1):
        if ends[block + 1] > ends[block]:
            part = slice(block * _BLOCK, (block + 1) * _BLOCK)
            found = _find_on_one_thread(temperature[part], liquidus, grain[part])
            all_found[ends[block] : ends[block + 1]] = found + block * _BLOCK
    return all_found


def _split_off_hot(xp, temperature, points, liquidus):
    """
    The points of a list that are at or above the liquidus, and the rest of them.

    On the CPU the rest is in the room of the list that was given, and the last points of
    it fill the gaps. With many points that is much less work than to move all of them.
    """
    if xp is not np:
        is_hot = temperature[points] >= liquidus
        hot = points[is_hot]
        return hot, points[~is_hot] if len(hot) else points
    places = _find_hot(temperature, points, liquidus)
    hot, num_left = points[places], len(points) - len(places)
    is_gap = np.zeros(len(places), dtype=bool)
    is_late = places >= num_left
    is_gap[places[is_late] - num_left] = True
    points[places[~is_late]] = points[num_left:][~is_gap]
    return hot, points[:num_left]


def _find_hot(temperature, points, liquidus):
    """Where in a list the points are that are at or above the liquidus."""
    if len(points) < _FEWEST_FOR_THREADS:
        return np.flatnonzero(temperature[points] >= liquidus)
    with threads_for(len(points)):
        has_hot = _find_hot_blocks(temperature, points, liquidus)
    places = [np.zeros(0, dtype=np.intp)]
    for start in np.flatnonzero(has_hot) * _BLOCK:
        block = points[start : start + _BLOCK]
        places.append(start + np.flatnonzero(temperature[block] >= liquidus))
    return np.concatenate(places)


@njit(cache=True, parallel=True)
def _find_hot_blocks(temperature, points, liquidus):
    """Whether each block of a list has a point at or above the liquidus."""
    has_hot = np.zeros((len(points) + _BLOCK - 1) // _BLOCK, np.bool_)
    for block in prange(len(has_hot)):
        for point in points[block * _BLOCK : (block + 1) * _BLOCK]:
            if temperature[point] >= liquidus:
                has_hot[block] = True
                break
    return has_hot


def _take_away(temperature, points):
    """Points without metal have no temperature."""
    if isinstance(temperature, np.ndarray) and len(points) >= _FEWEST_FOR_THREADS:
        with threads_for(len(points)):
            _take_away_on_threads(temperature, points)
    else:
        temperature[points] = np.nan


@njit(cache=True, parallel=True)
def _take_away_on_threads(temperature, points):
    for i in prange(len(points)):
        temperature[points[i]] = np.nan


def _go_part_of_the_way(start, end, share, out):
    """Write the values that lie a share of the way from the start to the end."""
    if not isinstance(out, np.ndarray):
        out[:] = end - start
        out *= share
        out += start
    elif len(out) < _FEWEST_FOR_THREADS:
        _go_part_of_the_way_on_cpu(start, end, share, out)
    else:
        with threads_for(len(out)):
            _go_part_of_the_way_on_threads(start, end, share, out)


@njit(cache=True)
def _go_part_of_the_way_on_cpu(start, end, share, out):
    for i in range(len(out)):
        out[i] = share * (end[i] - start[i]) + start[i]


@njit(cache=True, parallel=True)
def _go_part_of_the_way_on_threads(start, end, share, out):
    for i in prange(len(out)):
        out[i] = share * (end[i] - start[i]) + start[i]


def _to_device(xp, values):
    if isinstance(values, Scalar):
        values = values.components
    if xp is np:
        values = to_host(values)
    return xp.asarray(values, dtype=float)
