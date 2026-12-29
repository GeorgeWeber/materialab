"""Benchmarks: one small file, one question, one score.

    from materialite.benchmarks import benchmark

    pore = benchmark("pore")
    pore.run(my_model)          # any function from a Material to a Material
    pore.score("answers.txt")   # or numbers from any code, one per line

The problem, the points where the answer is wanted and the reference answer are
all in ``pore.json``. The score is the mean distance from the reference as a
percentage of the applied stress, so lower is better.
"""

import json
from pathlib import Path

import numpy as np

from materialite import Material, Orientation


def benchmark(name):
    """The benchmark called `name`. So far there is one: "pore"."""
    if name != "pore":
        raise ValueError(f"there is no benchmark called {name!r}; there is: 'pore'")
    return Pore(json.loads(Path(__file__).with_name("pore.json").read_text()))


class Pore:
    """Stress around one spherical pore in a periodic cube pulled along z."""

    def __init__(self, problem):
        self.problem = problem
        self.points = np.array(problem["points"])
        self.reference = np.array(problem["reference"]["szz"])

    def material(self, n=32):
        """The cube as `n` points per side. The field `solid` is the share of
        metal in the volume around each point: 0 in the pore, 1 away from it."""
        material = Material(
            dimensions=[n, n, n], origin=[0.5 / n] * 3, spacing=[1 / n] * 3
        )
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

    def run(self, model, n=32):
        """Score `model`, a function that takes the Material and returns it with
        the field `stress`."""
        return self.score(self.read(model(self.material(n))))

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

    def score(self, answers):
        """Score answers from any code: an array, or a text file with one number
        per line, in the order of `points`."""
        if isinstance(answers, (str, Path)):
            answers = np.loadtxt(answers)
        answers = np.asarray(answers, dtype=float)
        if answers.shape != self.reference.shape or not np.isfinite(answers).all():
            raise ValueError(f"expected {len(self.reference)} numbers")
        return float(100 * np.abs(answers - self.reference).mean())
