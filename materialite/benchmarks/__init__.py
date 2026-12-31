"""Benchmarks: one small file, one question, one score.

    from materialite.benchmarks import Pore

    pore = Pore()
    solved = pore.material.run(my_model)   # a materialite model, or any function
    pore.score(solved)                     # or pore.score("answers.txt")

Each problem, with its reference answer, is in one ``.json`` file next to this
one. The score is the mean distance from the reference in percent of the loading
stress, so lower is better. `Pore` is a single pore; `SixtyFour` is a polycrystal.
"""

import json
from pathlib import Path

import numpy as np

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    SlipSystem,
)
from materialite.models.small_strain_fft import (
    ElasticViscoplastic,
    LoadSchedule,
    linear,
)


class Benchmark:
    """What the benchmarks share: the problem file and the score."""

    stress_scale = 1.0  # the score is a percentage of this stress

    def __init__(self, name):
        path = Path(__file__).with_name(f"{name}.json")
        self.problem = json.loads(path.read_text())
        self.reference = np.array(self.problem.get("reference", {}).get("szz", []))

    def score(self, answers):
        """The score of a solved Material, or of answers from any code: an array
        shaped like `reference`, or a text file of it."""
        if isinstance(answers, Material):
            answers = self.read(answers)
        elif isinstance(answers, (str, Path)):
            answers = np.loadtxt(answers)
        answers = np.asarray(answers, dtype=float)
        if answers.shape != self.reference.shape or not np.isfinite(answers).all():
            raise ValueError(f"expected numbers of shape {self.reference.shape}")
        miss = np.abs(answers - self.reference).mean()
        return float(100 * miss / self.stress_scale)


class Pore(Benchmark):
    """Stress around one spherical pore in a periodic cube pulled along z.

    `material` is the cube to solve, `points_per_side` points each way. Its field
    `solid` is the share of metal in the volume around each point: 0 in the pore,
    1 away from it. `points` are where the answer is wanted.
    """

    def __init__(self, points_per_side=32):
        super().__init__("pore")
        self.points = np.array(self.problem["points"])
        self.material = self._make_material(points_per_side)

    def _make_material(self, n):
        material = _cube(n)
        pore = self.problem["pore"]
        offsets = material.fields[["x", "y", "z"]].to_numpy() - pore["center"]
        distance = np.linalg.norm(offsets, axis=1)
        solid = (distance > pore["radius"]).astype(float)
        cut = np.abs(distance - pore["radius"]) < np.sqrt(3) / (2 * n)
        samples = (np.indices((8, 8, 8)).reshape(3, -1).T - 3.5) / (8 * n)
        parts = np.linalg.norm(offsets[cut][:, None] + samples, axis=2)
        solid[cut] = (parts > pore["radius"]).mean(axis=1)
        return material.create_fields(
            {"solid": solid, "orientation": Orientation.identity().repeat(n**3)}
        )

    def read(self, material, points=None):
        """The stress szz in the metal at each point, from a solved Material.

        `stress` is the average over the volume around each point (zero where
        there is no metal) and `solid`, if present, the share that was treated
        as metal. Values are interpolated linearly between the points.
        """
        points = self.points if points is None else np.asarray(points)
        shape = material.dimensions
        if not np.allclose(shape * material.spacing, 1):
            raise ValueError("the Material must cover the box, which has side 1")
        index = tuple(material.fields[["x_id", "y_id", "z_id"]].to_numpy().T)
        stress, solid = np.zeros(shape), np.zeros(shape)
        stress[index] = material.extract("stress").components[:, 2]
        has_solid = "solid" in material.get_fields()
        solid[index] = material.extract("solid") if has_solid else 1.0
        position = (points - material.origin) / material.spacing
        lower = np.floor(position).astype(int)
        upper_weight = position - lower
        total, metal = np.zeros(len(points)), np.zeros(len(points))
        for corner in np.ndindex(2, 2, 2):
            weight = np.where(corner, upper_weight, 1 - upper_weight).prod(axis=1)
            neighbor = tuple(((lower + corner) % shape).T)
            total += weight * stress[neighbor]
            metal += weight * solid[neighbor]
        return total / metal


class SixtyFour(Benchmark):
    """64 cube-shaped grains in a periodic cube, pulled to 1% and pushed back.

    `material` has `points_per_side` points each way (a multiple of 4), with the
    fields `grain` and `orientation`. A model solves it with `load_schedule` and
    `constitutive_model`, and returns `stress` at both `times`. The answer is the
    mean stress szz of each grain at each of the two times.
    """

    def __init__(self, points_per_side=16):
        super().__init__("sixty_four")
        if points_per_side % 4:
            raise ValueError("points_per_side must be a multiple of 4")
        self.times = np.array(self.problem["times"], dtype=float)
        self.stress_scale = self.problem.get("mean_stress_after_pull", 1.0)
        self.material = self._make_material(points_per_side)

    def _make_material(self, n):
        material = _cube(n)
        index = material.fields[["x_id", "y_id", "z_id"]].to_numpy() // (n // 4)
        grain = index @ [16, 4, 1]
        angles = np.array(self.problem["angles"])
        orientations = Orientation.from_euler_angles(angles, in_degrees=True)
        return material.create_fields(
            {"grain": grain, "orientation": orientations[grain]}
        )

    @property
    def load_schedule(self):
        """Mean strain along z up to the peak and back; no other mean stress."""
        rate, peak = self.problem["load"]["rate"], self.problem["load"]["peak"]

        def strain(time):
            return Order2SymmetricTensor(
                [0, 0, peak - abs(peak - rate * time), 0, 0, 0]
            )

        nothing = lambda time, step: Order2SymmetricTensor.zero()
        return LoadSchedule(
            lambda time, step: strain(time + step) - strain(time),
            nothing,
            nothing,
            np.array([1, 1, 0, 1, 1, 1]),
        )

    @property
    def constitutive_model(self):
        """A new materialite crystal model with the problem's constants."""
        elastic, slip = self.problem["elasticity"], self.problem["slip"]
        return ElasticViscoplastic(
            Order4SymmetricTensor.from_cubic_constants(
                elastic["C11"], elastic["C12"], elastic["C44"]
            ),
            SlipSystem.octahedral(),
            slip["gamma0"],
            slip["n"],
            slip["g_at_start"],
            linear,
            {"hardening_rate": slip["h"]},
        )

    def read(self, material):
        """The mean stress szz of each grain at both times, from a solved Material
        that has the fields `grain` and `stress`."""
        stress = material.extract("stress").components
        if stress.ndim != 3 or stress.shape[1] != len(self.times):
            raise ValueError("solve with output_times=problem.times")
        grain = material.extract("grain").astype(int)
        total = np.zeros((64, len(self.times)))
        np.add.at(total, grain, stress[..., 2])
        return total / np.bincount(grain, minlength=64)[:, None]


def _cube(n):
    """A cube of side 1 with `n` points along each side."""
    return Material(dimensions=[n, n, n], origin=[0.5 / n] * 3, spacing=[1 / n] * 3)
