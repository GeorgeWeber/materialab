"""Very different ways to answer the Sixty-four benchmark, and their scores.

python benchmarks/sixty_four_methods.py [picture.png]
"""

import sys
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import sixty_four_fem
from matplotlib import pyplot as plt

from materialite import Order2SymmetricTensor, Orientation
from materialite.benchmarks import SixtyFour
from materialite.models.small_strain_fft import SmallStrainFFT

problem = SixtyFour()


def fft(points_per_side, scheme="staggered", step=0.2):
    """materialite's FFT solver on a grid, with a time step in seconds."""
    grid = SixtyFour(points_per_side)
    model = SmallStrainFFT(
        grid.load_schedule,
        end_time=grid.times[-1],
        initial_time_increment=step,
        constitutive_model=grid.constitutive_model,
    )
    return grid.material.run(model, output_times=grid.times, G_type=scheme)


def taylor(step=0.2):
    """Every grain is strained like the whole box (Taylor's assumption)."""
    model = problem.constitutive_model
    angles = np.array(problem.problem["angles"])
    stiffness = model.initialize(Orientation.from_euler_angles(angles, in_degrees=True))
    mean_strain = np.zeros(6)
    stress = stiffness @ Order2SymmetricTensor(np.zeros((64, 6)), "p")
    free = [0, 1, 3, 4, 5]
    answers = []
    for i in range(1, int(round(problem.times[-1] / step)) + 1):
        t = i * step
        mean_strain[2] = 0.01 - abs(0.01 - 0.001 * t)
        for _ in range(30):
            strain = Order2SymmetricTensor(np.tile(mean_strain, (64, 1)), "p")
            guess = stress if i > 1 else stiffness @ strain
            new_stress, tangent, converged = model.calculate_stress_and_tangent(
                strain, guess, step
            )
            assert converged
            residual = new_stress.components.mean(axis=0)[free]
            if np.abs(residual).max() < 1e-6:
                break
            slope = tangent.components.mean(axis=0)[np.ix_(free, free)]
            mean_strain[free] -= np.linalg.solve(slope, residual)
        stress = new_stress
        model.update_state_variables()
        if np.any(np.isclose(t, problem.times)):
            answers.append(stress.components[:, 2].copy())
    return np.array(answers).T


def picture(path, reference, rows):
    """The 64 grains after the pull, sorted by their reference stress."""
    order = np.argsort(reference[:, 0])
    rank = np.arange(1, 65)
    answers = {name: (score, values) for name, _, score, _, values in rows}
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=200)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for name, color, text in (
        (
            "the right mean, the same in every grain",
            "#898781",
            "Right mean, same in every grain",
        ),
        ("every grain the same strain (Taylor)", "#eb6834", "Same strain (Taylor)"),
        ("FFT, 4 across, defaults", "#2a78d6", "FFT, 4 points across a grain"),
    ):
        score, values = answers[name]
        ax.plot(
            rank,
            values[order, 0],
            "o",
            color=color,
            ms=4.5,
            mec="#fcfcfb",
            mew=0.5,
            label=f"{text}  (score {score:.1f})",
        )
    ax.plot(
        rank, reference[order, 0], color="#0b0b0b", lw=2, label="Reference  (score 0)"
    )
    ax.set_xlim(0, 65)
    ax.set_xlabel(
        "the 64 grains, from least to most stressed in the reference", color="#52514e"
    )
    ax.set_ylabel("mean stress in the grain after the pull, MPa", color="#52514e")
    ax.set_title(
        "Which grains carry the load?", loc="left", color="#0b0b0b", fontsize=13
    )
    ax.grid(axis="y", color="#e1e0d9", lw=0.6)
    ax.tick_params(colors="#898781", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(
        frameon=False,
        fontsize=8.5,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.13),
        labelcolor="#0b0b0b",
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    reference = problem.reference
    rows = []

    def record(name, size, function):
        t0 = time.time()
        answers = function()
        rows.append((name, size, problem.score(answers), time.time() - t0, answers))

    record(
        "the right mean, the same in every grain",
        "none",
        lambda: np.tile(reference.mean(0), (64, 1)),
    )
    record("every grain the same strain (Taylor)", "64 points", taylor)
    record("FFT, 2 points across a grain", "8^3 points", lambda: problem.read(fft(8)))
    record("FFT, 4 across, defaults", "16^3 points", lambda: problem.read(fft(16)))
    record(
        "FFT, 4 across, rotated",
        "16^3 points",
        lambda: problem.read(fft(16, "rotated")),
    )
    record("FFT, 8 across, defaults", "32^3 points", lambda: problem.read(fft(32)))
    record(
        "FFT, 8 across, rotated",
        "32^3 points",
        lambda: problem.read(fft(32, "rotated")),
    )
    # materialite cuts a step it cannot solve, so this takes about 30 steps, not 100
    record(
        "FFT, 4 across, rotated, long steps",
        "16^3 points",
        lambda: problem.read(fft(16, "rotated", 10.0)),
    )
    for bricks in (1, 2):
        record(
            f"finite elements, {bricks} across a grain",
            f"{4 * bricks}^3 bricks",
            lambda b=bricks: sixty_four_fem.solve(b),
        )

    for name, size, score, seconds, _ in rows:
        print(f"{name:40s}{size:14s}{score:7.2f}{seconds:8.0f} s")

    if len(sys.argv) > 1:
        picture(sys.argv[1], reference, rows)
