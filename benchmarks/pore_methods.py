"""Very different ways to answer the Pore benchmark, and their scores.

python benchmarks/pore_methods.py [picture.png]
"""

import sys
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from pore_reference import ClassicalCavity, PoreFEM, outside

from materialite import Order2SymmetricTensor, Order4SymmetricTensor
from materialite.benchmarks import benchmark
from materialite.models.small_strain_fft import Elastic, LoadSchedule, SmallStrainFFT

pore = benchmark("pore")
RADIUS = pore.problem["pore"]["radius"]
NU = pore.problem["material"]["poisson_ratio"]
STIFFNESS = Order4SymmetricTensor.from_isotropic_constants(1.0, 0.5 / (1 + NU))


class SharedElastic(Elastic):
    """Elasticity at points that are only partly metal: the stiffness times the share."""

    def __init__(self, stiffness, share):
        super().__init__(stiffness)
        self.share = share

    def initialize(self, orientations):
        full = super().initialize(orientations)
        self.state_variables["stiffnesses"] = Order4SymmetricTensor(
            full.components * self.share[:, None, None], "p"
        )
        return self.state_variables["stiffnesses"]


def fft(partly_solid, scheme="staggered"):
    """materialite's FFT solver. A point is partly metal, or else all or nothing.
    "staggered" is the solver's default discretization, "rotated" its other one."""

    def model(material):
        solid = material.extract("solid")
        if not partly_solid:
            offsets = material.fields[["x", "y", "z"]].to_numpy() - 0.5
            solid = (np.linalg.norm(offsets, axis=1) > RADIUS).astype(float)
        load = LoadSchedule.from_constant_rates(
            Order2SymmetricTensor.zero(),
            Order2SymmetricTensor([0, 0, 1, 0, 0, 0]),
            np.ones(6),
        )
        solver = SmallStrainFFT(
            load, constitutive_model=SharedElastic(STIFFNESS, solid)
        )
        solved = solver.run(
            material,
            global_tolerance=1e-6,
            linear_solver_tolerance=1e-8,
            G_type=scheme,
        )
        return solved.create_fields({"solid": solid})

    return model


def relative(points):
    return outside(np.asarray(points) - 0.5, RADIUS)


def body_fitted(order, elements=(1, 1)):
    fem = PoreFEM(order, elements, radius=RADIUS, poisson=NU).solve_periodic()
    size = 3 * len(fem.x)
    return lambda points: fem.stress(relative(points))[:, 2, 2], size


def textbook():
    exact = ClassicalCavity(radius=RADIUS, poisson=NU)
    return lambda points: exact.stress(relative(points))[:, 2, 2]


def surface(angles):
    """Points on the pore's surface, from the pole (0) to the equator (90)."""
    a = np.radians(angles)
    return 0.5 + RADIUS * np.stack([np.sin(a), 0 * a, np.cos(a)], axis=1)


if __name__ == "__main__":
    angles = np.linspace(0, 90, 181)
    curves = {}
    rows = []

    def record(name, size, function, seconds, answers=None):
        answers = function(pore.points) if answers is None else answers
        rows.append((name, size, pore.score(answers), seconds))
        curves[name] = function(surface(angles))

    record(
        "no pore at all",
        "none",
        lambda p: np.ones(len(p)),
        0.0,
    )
    t0 = time.time()
    record("textbook: infinite body", "formula", textbook(), time.time() - t0)
    for partly, scheme, label in (
        (False, "staggered", "voxels, all or nothing"),
        (True, "staggered", "voxels, partly solid"),
        (True, "rotated", "voxels, partly solid, rotated"),
    ):
        for n in (32, 64):
            t0 = time.time()
            solved = fft(partly, scheme)(pore.material(n))
            seconds = time.time() - t0
            record(
                f"{label} {n}",
                f"{n}^3 points",
                lambda p, solved=solved: pore.read(solved, p),
                seconds,
            )
    for order in (2, 4):
        t0 = time.time()
        function, size = body_fitted(order)
        seconds = time.time() - t0
        record(f"body-fitted, order {order}", f"{size} unknowns", function, seconds)

    for name, size, score, seconds in rows:
        print(f"{name:36s}{size:16s}{score:8.3f}{seconds:8.1f} s")

    for scheme in ("staggered", "rotated"):
        solved = fft(True, scheme)(pore.material(32))
        scores = []
        for flip in np.ndindex(2, 2, 2):
            mirrored = np.where(flip, 1 - pore.points, pore.points)
            scores.append(pore.score(pore.read(solved, mirrored)))
        print(
            f"{scheme}, 32^3: score in the 8 mirror-image octants "
            f"{min(scores):.2f} to {max(scores):.2f}"
        )

    if len(sys.argv) > 1:
        reference, _ = body_fitted(7, (2, 2))
        score = {name: value for name, _, value, _ in rows}
        styles = [
            ("textbook: infinite body", "#eda100", "Textbook, infinite body"),
            ("voxels, all or nothing 32", "#eb6834", "Voxels 32³, all or nothing"),
            (
                "voxels, partly solid, rotated 64",
                "#2a78d6",
                "Voxels 64³, partly solid, rotated",
            ),
            ("no pore at all", "#898781", "No pore at all"),
        ]
        fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
        fig.patch.set_facecolor("#fcfcfb")
        ax.set_facecolor("#fcfcfb")
        for name, color, text in styles:
            ax.plot(
                angles,
                curves[name],
                color=color,
                lw=2,
                label=f"{text}  (score {score[name]:.1f})",
            )
        ax.plot(
            angles,
            reference(surface(angles)),
            color="#0b0b0b",
            lw=2,
            ls=(0, (5, 2)),
            label="Reference  (score 0)",
        )
        ax.set_xlim(0, 90)
        ax.set_xticks(range(0, 91, 15))
        ax.set_xlabel(
            "angle from the pole (load direction) to the equator, degrees",
            color="#52514e",
        )
        ax.set_ylabel("tensile stress σzz ÷ applied stress", color="#52514e")
        ax.set_title(
            "Stress on the skin of one pore", loc="left", color="#0b0b0b", fontsize=13
        )
        ax.grid(color="#e1e0d9", lw=0.6)
        ax.tick_params(colors="#898781", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor="#0b0b0b")
        fig.tight_layout()
        fig.savefig(sys.argv[1], facecolor=fig.get_facecolor())
