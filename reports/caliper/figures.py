"""Every number, table and figure in this report. Run it through reports/build.py."""

import os
import subprocess
import sys
import tempfile
import time
import warnings
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import materialite
import report
from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Scalar,
    SlipSystem,
)
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    Multiphase,
    SmallStrainFFT,
    linear,
    perfect_plasticity,
    voce,
)
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory

HERE = Path(__file__).resolve().parent
STIFFNESS = Order4SymmetricTensor.from_cubic_constants(168e3, 121e3, 75e3)
NOTHING = Order2SymmetricTensor.zero()
TARGETS = (0.03, 0.01, 0.003, 0.001)
EQUAL_STEPS = (1, 2, 4, 5, 10, 20, 40, 50, 100)
STRAINS = (0.002, 0.004, 0.01)


def polycrystal(n=8, seed=0):
    rng = np.random.default_rng(seed)
    material = (
        Material(dimensions=[n] * 3, sizes=[8, 8, 8])
        .create_voronoi(num_regions=10, rng=rng)
        .assign_random_orientations(rng=rng)
    )
    # Every other grain is a "soft" or "hard" phase, used by the isotropic model
    return material.create_fields(
        {"phase": 1 + np.asarray(material.extract("region")) % 2}
    )


def ball():
    """A hard ball in a soft matrix."""
    material = (
        Material(dimensions=[8] * 3)
        .create_uniform_field("region", 1)
        .assign_random_orientations(rng=np.random.default_rng(0))
    )
    xyz = material.fields[["x", "y", "z"]].to_numpy()
    radius = 2.5 * np.ptp(xyz[:, 0]) / 7
    inside = np.linalg.norm(xyz - xyz.mean(0), axis=1) < radius
    return material.create_fields({"phase": 1 + inside.astype(int)})


def crystal(hardening=perfect_plasticity, properties=None, **kwargs):
    return ElasticViscoplastic(
        stiffness=STIFFNESS,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=100.0,
        hardening_function=hardening,
        hardening_properties=properties,
        **kwargs,
    )


def isotropic_phases(material, soft, hard):
    phases = [
        IsotropicElasticPlastic(200e3, 77e3, y, linear, {"hardening_rate": 2000.0})
        for y in (soft, hard)
    ]
    return Multiphase.from_material(material, "phase", [1, 2], phases)


MODELS = {
    "crystal": lambda m: crystal(),
    "crystal voce": lambda m: crystal(
        voce, {"tau_1": 100.0, "theta_0": 2000.0, "theta_1": 10.0}
    ),
    "isotropic": lambda m: isotropic_phases(m, 200.0, 400.0),
    "hard ball": lambda m: isotropic_phases(m, 300.0, 1000.0),
}

# The 20 cases: (model, seed, strain)
CASES = [
    (model, seed, strain)
    for model in ("crystal", "crystal voce", "isotropic")
    for seed in (0, 1)
    for strain in STRAINS
] + [("hard ball", 0, strain) for strain in (0.004, 0.01)]


def pull(law, strain, **kwargs):
    schedule = LoadSchedule.from_constant_uniaxial_strain_rate(direction="z")
    return SmallStrainFFT(schedule, end_time=strain, constitutive_model=law, **kwargs)


def timed(material, solver, target=None):
    options = {} if target is None else {"stress_error_tolerance": target}
    start = time.perf_counter()
    result = solver(material, **options)
    seconds = time.perf_counter() - start
    return result.extract("stress").components, seconds


def difference(stress, reference):
    return float(np.linalg.norm(stress - reference) / np.linalg.norm(reference))


def reference(material, make_solver, steps=200):
    """Extrapolate to a zero step from two fine runs; the error falls with the step."""
    coarse, _ = timed(material, make_solver(steps))
    fine, _ = timed(material, make_solver(2 * steps))
    return 2 * fine - coarse, difference(coarse, fine)


# Experiments. Each returns what the figures and tables need.


def _case(case):
    warnings.simplefilter("ignore")
    model, seed, strain = case
    material = ball() if model == "hard ball" else polycrystal(seed=seed)

    def solver(steps=None):
        options = {} if steps is None else {"initial_time_increment": strain / steps}
        return pull(MODELS[model](material), strain, **options)

    truth, spread = reference(material, solver)
    row = {"model": model, "seed": seed, "strain": strain, "spread": spread}
    for kind, keys in (("equal", EQUAL_STEPS), ("target", TARGETS)):
        row[kind] = []
        for key in keys:
            run = solver(key) if kind == "equal" else solver()
            stress, seconds = timed(material, run, None if kind == "equal" else key)
            row[kind].append([key, difference(stress, truth), seconds])
    print(f"  {model}, seed {seed}, strain {strain}", flush=True)
    return row


def cases():
    with Pool(4) as pool:
        return {"rows": pool.map(_case, CASES, chunksize=1)}


def trace():
    """Which steps the error target takes, and which it throws away."""
    from materialite.models.small_strain_fft.step_control import StepErrorControl

    material, strain = polycrystal(), 0.01
    steps, judge = [], StepErrorControl.judge

    def recording(control, converged, *args):
        keep, next_increment = judge(control, converged, *args)
        if control.starting_a_step:  # a whole step was just kept or thrown away
            steps.append([control.solver_state["time"], control.step, bool(keep)])
        return keep, next_increment

    StepErrorControl.judge = recording
    try:
        timed(material, pull(crystal(), strain), target=0.01)
    finally:
        StepErrorControl.judge = judge
    times = np.round(np.linspace(0, strain, 101)[1:], 8)
    fine = pull(crystal(), strain, initial_time_increment=strain / 400)
    result = material.run(fine, output_times=times)
    stress = result.extract("stress").mean("p").cartesian[:, 2, 2]
    return {"steps": steps, "curve": [times.tolist(), stress.tolist()]}


def grids():
    rows = []
    for n in (8, 16, 32):
        material = polycrystal(n)

        def solver(steps=None):
            options = {} if steps is None else {"initial_time_increment": 0.004 / steps}
            return pull(crystal(), 0.004, **options)

        truth, _ = reference(material, solver, steps=100)
        row = [n]
        for steps, target in ((None, None), (None, 0.01), (4, None), (8, None)):
            stress, seconds = timed(material, solver(steps), target)
            row.append([difference(stress, truth), seconds])
        rows.append(row)
        print(f"  {n} points a side", flush=True)
    return {"rows": rows}


def thermal():
    """Heating with anisotropic expansion and no load."""
    material = polycrystal()
    expansion = Order2SymmetricTensor.from_strain_voigt([1e-5, 1.4e-5, 2e-5, 0, 0, 0])
    heating = TemperatureHistory(
        Scalar(np.tile([0.0, 300.0], (material.num_points, 1)), "pt"),
        np.array([0.0, 1.0]),
    )
    free = LoadSchedule.from_constant_rates(NOTHING, NOTHING, np.ones(6))

    def solver(steps=None):
        options = {} if steps is None else {"initial_time_increment": 1.0 / steps}
        law = crystal(thermal_expansion_coefficients=expansion)
        return SmallStrainFFT(
            free,
            end_time=1.0,
            constitutive_model=law,
            temperature_history=heating,
            **options,
        )

    truth, _ = reference(material, solver)
    one, _ = timed(material, solver())
    asked, _ = timed(material, solver(), target=0.01)
    return {"one": difference(one, truth), "target": difference(asked, truth)}


def blind():
    """A load that goes up and comes back before the first quarter of the run."""
    material = polycrystal()

    def pulse(t):
        height = 0.004 * max(0.0, 1.0 - abs(t - 0.125) / 0.125)
        return Order2SymmetricTensor([0, 0, height, 0, 0, 0])

    schedule = LoadSchedule(
        lambda t, dt: pulse(t + dt) - pulse(t),
        lambda t, dt: NOTHING,
        lambda t, dt: NOTHING,
        np.array([1, 1, 0, 1, 1, 1]),
    )

    def solver(steps=None, **options):
        if steps is not None:
            options["initial_time_increment"] = 1.0 / steps
        return SmallStrainFFT(
            schedule, end_time=1.0, constitutive_model=crystal(), **options
        )

    truth, _ = reference(material, solver, steps=400)
    limits = {
        "alone": {},
        "only_max": {"max_time_increment": 1 / 16},
        "limited": {"max_time_increment": 1 / 16, "initial_time_increment": 1 / 16},
    }
    errors = {}
    for name, options in limits.items():
        stress, _ = timed(material, solver(**options), target=0.01)
        errors[name] = difference(stress, truth)
    return errors


def picture():
    """Where the error sits in a thin polycrystal pulled to 0.4 % strain."""
    n = 128
    rng = np.random.default_rng(5)
    sheet = (
        Material([n, n, 1])
        .create_voronoi(num_regions=60, label="grain", rng=rng, periodic=True)
        .assign_random_orientations(region_label="grain", rng=rng)
    )

    def solver(steps=None):
        options = {} if steps is None else {"initial_time_increment": 0.004 / steps}
        schedule = LoadSchedule.from_constant_uniaxial_strain_rate(direction="y")
        return SmallStrainFFT(
            schedule, end_time=0.004, constitutive_model=crystal(), **options
        )

    truth, spread = reference(sheet, solver, steps=100)
    one, _ = timed(sheet, solver())
    asked, _ = timed(sheet, solver(), target=0.01)
    rms = np.sqrt((truth**2).sum(1).mean())

    def at_each_point(stress):
        return (np.linalg.norm(stress - truth, axis=1) / rms).reshape(n, n)

    top = float(np.percentile(at_each_point(one), 99))
    maps = {
        name: np.round(255 * np.clip(at_each_point(stress) / top, 0, 1))
        for name, stress in (("one", one), ("asked", asked))
    }
    grain = np.asarray(sheet.extract("grain")).reshape(n, n)
    np.savez_compressed(
        HERE / "error_map.npz",
        grain=grain.astype(np.int16),
        **{name: m.astype(np.uint8) for name, m in maps.items()},
    )
    return {
        "top": top,
        "spread": spread,
        "one": difference(one, truth),
        "asked": difference(asked, truth),
    }


def draw_picture(results):
    data = np.load(HERE / "error_map.npz")
    copper = LinearSegmentedColormap.from_list(
        "copper",
        ["#fdf9f4", "#f2d3b4", "#d98e53", "#9c4a1d", "#53200a", "#1d0a03"],
    )
    top = 100 * results["picture"]["top"]
    # Boundaries drawn on a four times finer grid, so that the lines stay thin
    grain = data["grain"].repeat(4, axis=0).repeat(4, axis=1)
    edge = np.zeros(grain.shape, bool)
    edge[1:] |= grain[1:] != grain[:-1]
    edge[:, 1:] |= grain[:, 1:] != grain[:, :-1]
    lines = np.zeros(grain.shape + (4,))
    lines[edge] = (0.1, 0.05, 0.02, 0.45)

    figure, axes = plt.subplots(1, 2, figsize=(8.4, 4.6), layout="constrained")
    titles = ["one step (the default)", "1 % asked"]
    for ax, name, title in zip(axes, ["one", "asked"], titles):
        image = ax.imshow(
            data[name].T * top / 255,
            origin="lower",
            cmap=copper,
            vmin=0,
            vmax=top,
            interpolation="nearest",
            extent=(0, 1, 0, 1),
        )
        ax.imshow(lines.transpose(1, 0, 2), origin="lower", extent=(0, 1, 0, 1))
        ax.set_title(title, color=report.MUTED)
        ax.set_axis_off()
    bar = figure.colorbar(
        image, ax=axes, orientation="horizontal", shrink=0.45, aspect=30
    )
    bar.set_label("error of the stress at each point (%)")
    bar.outline.set_visible(False)
    figure.savefig(HERE / "error_map.png", dpi=160, metadata={"Software": None})
    plt.close(figure)


# Runs that don't ask for an error target, which must give what main gives
PLAIN = [
    (name, strain, steps)
    for name in ("crystal", "crystal voce", "isotropic", "elastic")
    for strain in STRAINS
    for steps in (1, 4)
]
TIME_LIMIT = 120  # seconds; a plain run that works takes a few


def fingerprint(index, path):
    """Save the stress of one plain run. Runs on main too."""
    name, strain, steps = PLAIN[index]
    material = polycrystal()
    law = Elastic(STIFFNESS) if name == "elastic" else MODELS[name](material)
    run = pull(law, strain, initial_time_increment=strain / steps)
    np.save(path, timed(material, run)[0])


def _plain_run(job):
    """The stress of one plain run on one branch, or None if it crashed or did not end."""
    role, index, folder = job
    source = os.environ[f"SOURCE_{role}"]
    paths = os.pathsep.join([source, str(HERE.parent / "common")])
    path = Path(folder, f"{role}-{index}.npy")
    command = [sys.executable, __file__, "--fingerprint", str(index), str(path)]
    try:
        done = subprocess.run(
            command,
            env=dict(os.environ, PYTHONPATH=paths),
            capture_output=True,
            text=True,
            timeout=TIME_LIMIT,
        )
    except subprocess.TimeoutExpired:
        return "slow", None
    if done.returncode:
        assert "LinAlgError" in done.stderr or "ValueError" in done.stderr, done.stderr
        return "crashed", None
    assert Path(done.stdout.strip()).is_relative_to(Path(source).resolve())
    return "done", np.load(path)


def unchanged():
    with tempfile.TemporaryDirectory() as folder, ThreadPool(3) as pool:
        ran = {
            role: pool.map(_plain_run, [(role, i, folder) for i in range(len(PLAIN))])
            for role in ("MAIN", "FEATURE")
        }
    pairs = list(zip(ran["FEATURE"], ran["MAIN"]))
    both = [(a, b) for (x, a), (y, b) in pairs if x == y == "done"]
    for (x, _), (y, _), case in zip(ran["FEATURE"], ran["MAIN"], PLAIN):
        if (x, y) != ("done", "done"):
            print(f"  {case}: branch {x}, main {y}", flush=True)
    return {
        "runs": len(pairs),
        "failed_on_main": sum(state != "done" for state, _ in ran["MAIN"]),
        "failed_on_branch": sum(state != "done" for state, _ in ran["FEATURE"]),
        "identical": sum(bool(np.array_equal(a, b)) for a, b in both),
        "compared": len(both),
        "largest": max(difference(a, b) for a, b in both),
    }


def tests():
    new = "tests/test_step_error_target.py"
    return {
        "new": report.test_counts(os.environ["SOURCE_FEATURE"], new),
        "branch": report.test_counts(os.environ["SOURCE_FEATURE"], "tests"),
        "main": report.test_counts(os.environ["SOURCE_MAIN"], "tests"),
    }


def size():
    return report.line_changes(os.environ["SOURCE_MAIN"], os.environ["SOURCE_FEATURE"])


EXPERIMENTS = {
    f.__name__: f
    for f in (cases, trace, grids, thermal, blind, picture, unchanged, tests, size)
}


# Figures, tables and numbers


def percent(value):
    if value >= 0.995:
        return f"{100 * value:.0f} %"
    if value >= 0.01:
        return f"{100 * value:.1f} %"
    return f"{100 * value:.2g} %"


def draw_errors(rows):
    figure, axes = plt.subplots(figsize=(9.2, 4.4))
    jitter = np.random.default_rng(0)
    columns = [[r["equal"][0][1] for r in rows]]
    columns += [[r["target"][i][1] for r in rows] for i in range(len(TARGETS))]
    for i, values in enumerate(columns):
        axes.scatter(
            i + jitter.uniform(-0.17, 0.17, len(values)),
            100 * np.array(values),
            s=36,
            color=report.BLUE if i else "#8a8a8a",
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
    for i, target in enumerate(TARGETS, 1):
        axes.hlines(100 * target, i - 0.36, i + 0.36, color=report.INK, lw=2, zorder=4)
    axes.set_yscale("log")
    axes.set_yticks([0.01, 0.1, 1, 10], ["0.01 %", "0.1 %", "1 %", "10 %"])
    axes.minorticks_off()
    labels = ["one step\n(the default)"] + [f"asked\n{100 * t:g} %" for t in TARGETS]
    axes.set_xticks(range(len(labels)), labels)
    axes.set_ylabel("true error of the stress field")
    axes.grid(axis="x", visible=False)
    report.save(figure, HERE / "errors.svg")


def draw_trace(data):
    times, stress = data["curve"]
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(9.2, 5.2), sharex=True, height_ratios=[1, 1.2]
    )
    top.plot(100 * np.array([0.0, *times]), [0.0, *stress], color=report.MUTED, lw=1.5)
    top.set_ylabel("stress (MPa)")
    for kept, colour, marker, label in (
        (True, report.BLUE, "o", "step kept"),
        (False, report.ORANGE, "x", "step thrown away"),
    ):
        chosen = [s for s in data["steps"] if s[2] is kept]
        bottom.scatter(
            [100 * s[0] for s in chosen],
            [100 * s[1] for s in chosen],
            color=colour,
            marker=marker,
            s=40,
            label=label,
            zorder=3,
        )
    bottom.set_yscale("log")
    bottom.set_yticks([0.01, 0.1, 1], ["0.01 %", "0.1 %", "1 %"])
    bottom.minorticks_off()
    bottom.set_ylabel("length of the step")
    bottom.set_xlabel("strain where the step starts (%)")
    bottom.legend(loc="upper right")
    figure.align_ylabels()
    report.save(figure, HERE / "trace.svg")


def draw_cost(rows):
    row = next(
        r for r in rows if (r["model"], r["seed"], r["strain"]) == ("crystal", 0, 0.004)
    )
    figure, axes = plt.subplots(figsize=(9.2, 4.0))
    for kind, colour, marker, label in (
        ("equal", report.MUTED, "o-", "equal steps (number beside the point)"),
        ("target", report.BLUE, "s-", "error target (value asked beside the point)"),
    ):
        seconds = [p[2] for p in row[kind]]
        errors = [100 * p[1] for p in row[kind]]
        axes.plot(seconds, errors, marker, color=colour, label=label)
        for key, x, y in zip((p[0] for p in row[kind]), seconds, errors):
            text = f"{key}" if kind == "equal" else f"{100 * key:g} %"
            offset = (-4, -13) if kind == "equal" else (5, 5)
            axes.annotate(
                text,
                (x, y),
                xytext=offset,
                textcoords="offset points",
                color=colour,
                fontsize=9,
            )
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlabel("run time (seconds)")
    axes.set_ylabel("true error of the stress field (%)")
    axes.legend(loc="upper right")
    report.save(figure, HERE / "cost.svg")


def draw(results):
    rows = results["cases"]["rows"]
    draw_picture(results)
    draw_errors(rows)
    draw_trace(results["trace"])
    draw_cost(rows)

    table = []
    for i, target in enumerate(TARGETS):
        share = [r["target"][i][1] / target for r in rows]
        ratios = []
        for r in rows:
            enough = [p for p in r["equal"] if p[1] <= target]
            if enough:
                ratios.append(r["target"][i][2] / enough[0][2])
        seconds = [r["target"][i][2] for r in rows]
        table.append(
            [
                f"{100 * target:g} %",
                f"{np.median(share):.2f} / {max(share):.2f}",
                f"{np.median(ratios):.1f}× ({len(ratios)} cases)",
                f"{np.median(seconds):.1f} / {max(seconds):.1f} s",
            ]
        )
    cases_table = report.table(
        [
            "Error asked for",
            "True error over asked: median / worst",
            "Time over best equal steps: median",
            "Run time: median / longest",
        ],
        table,
    )
    grids_table = report.table(
        [
            "Points a side",
            "One step (default)",
            "Asked 1 %",
            "4 equal steps",
            "8 equal steps",
        ],
        [
            [n, *(f"{percent(error)}, {seconds:.1f} s" for error, seconds in runs)]
            for n, *runs in results["grids"]["rows"]
        ],
    )
    t = results["tests"]
    tests_table = report.table(
        ["Tests", "Result"],
        [
            ["`tests/test_step_error_target.py` (new)", report.describe(t["new"])],
            ["Whole suite on the branch", report.describe(t["branch"])],
            ["Whole suite on `main`", report.describe(t["main"])],
        ],
        align=":--",
    )
    commits = results["cases"]["commits"]
    assert all(r["commits"] == commits for r in results.values()), "mixed commits"
    assert not results["unchanged"]["failed_on_branch"], "a plain run fails"
    one = [r["equal"][0][1] for r in rows]
    worst = max(r["target"][i][1] / t for r in rows for i, t in enumerate(TARGETS))
    values = {
        "one_median": percent(np.median(one)),
        "one_worst": percent(max(one)),
        "worst_share": f"{worst:.2f}",
        "reference": percent(max(r["spread"] for r in rows)),
        "thermal_one": percent(results["thermal"]["one"]),
        "thermal_target": percent(results["thermal"]["target"]),
        "blind_alone": percent(results["blind"]["alone"]),
        "blind_only_max": percent(results["blind"]["only_max"]),
        "blind_limited": percent(results["blind"]["limited"]),
        "top": percent(results["picture"]["top"]),
        "map_one": percent(results["picture"]["one"]),
        "map_asked": percent(results["picture"]["asked"]),
        "runs": results["unchanged"]["runs"],
        "compared": results["unchanged"]["compared"],
        "failed": results["unchanged"]["failed_on_main"],
        "identical": results["unchanged"]["identical"],
        "largest": report.bound(results["unchanged"]["largest"]),
        "kept": sum(s[2] for s in results["trace"]["steps"]),
        "thrown": sum(not s[2] for s in results["trace"]["steps"]),
        "added": results["size"]["added"],
        "removed": results["size"]["removed"],
        "feature": f"`{commits['feature']}`",
        "main": f"`{commits['main']}`",
    }
    blocks = {"cases": cases_table, "grids": grids_table, "tests": tests_table}
    report.fill(HERE, blocks, values)


if __name__ == "__main__":
    if "--fingerprint" in sys.argv:
        warnings.simplefilter("ignore")
        fingerprint(int(sys.argv[-2]), sys.argv[-1])
        print(Path(materialite.__file__).resolve())
    else:
        report.main(HERE, EXPERIMENTS, draw)
