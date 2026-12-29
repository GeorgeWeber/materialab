"""Every number, table and figure in this report. Run it through reports/build.py."""

import hashlib
import logging
import os
import pickle
import subprocess
import sys
import tempfile
import time
import warnings
from multiprocessing import Pool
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
    Sphere,
)
from materialite.models import GrainCoarseningModel
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    Multiphase,
    SmallStrainFFT,
    armstrong_frederick,
    linear,
    perfect_plasticity,
    voce,
)
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory

HERE = Path(__file__).resolve().parent
STIFFNESS = Order4SymmetricTensor.from_cubic_constants(C11=250e3, C12=140e3, C44=120e3)
VOCE = {"tau_1": 50.0, "theta_0": 1450.0, "theta_1": 95.0}
TIGHT = {
    "global_tolerance": 1.0e-6,
    "strain_correction_tolerance": 1.0e-5,
    "linear_solver_tolerance": 1.0e-8,
}
NOTHING = Order2SymmetricTensor.zero()
# Expected here: some points are new material, or the memory was removed on purpose
warnings.filterwarnings("ignore", message=".*have a new crystal")
warnings.filterwarnings("ignore", message=".*was deformed before")


def crystal(hardening=voce, properties=VOCE, **kwargs):
    return ElasticViscoplastic(
        stiffness=STIFFNESS,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=143.0,
        hardening_function=hardening,
        hardening_properties=properties,
        **kwargs,
    )


def isotropic(hardening=linear, properties={"hardening_rate": 5000.0}):
    return IsotropicElasticPlastic(
        modulus=200.0e3,
        shear_modulus=77.0e3,
        yield_stress=300.0,
        hardening_function=hardening,
        hardening_properties=properties,
    )


def block(n=12, seed=0, grains=20):
    rng = np.random.default_rng(seed)
    return (
        Material([n] * 3)
        .create_voronoi(num_regions=grains, label="grain", rng=rng)
        .assign_random_orientations(region_label="grain", rng=rng)
    )


def pull(law, end, start=0.0, step=0.001, axis="z", rate=1.0, **kwargs):
    return SmallStrainFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(rate, axis),
        start_time=start,
        end_time=end,
        initial_time_increment=step,
        constitutive_model=law,
        **kwargs,
    )


def unload(law, duration=0.001):
    free = LoadSchedule.from_constant_rates(NOTHING, NOTHING, np.ones(6))
    return SmallStrainFFT(
        free, end_time=duration, initial_time_increment=duration, constitutive_model=law
    )


def mean(material, field="stress", i=2):
    return float(material.extract(field).mean().cartesian[i, i])


def array(tensor):
    return np.asarray(getattr(tensor, "components", tensor), float)


# How many numbers each state variable of the shipped laws has at a point
SIZES = {
    "_plastic_strains": 6,
    "plastic_strains": 6,
    "slip_resistances": 12,
    "slip_system_shear_strains": 12,
    "accumulated_slip": 1,
    "eq_plastic_strains": 1,
    "yield_stresses": 1,
}
OWN = 35  # the first column of "memory" that belongs to the constitutive model


def parts(law, material):
    """Where the field "memory" keeps each quantity: (points, first column, last column)."""
    everywhere = np.arange(material.num_points)
    # Strain, stress, thermal strain, and the strain at which a point became new material
    found = [(everywhere, start, start + 6) for start in (0, 6, 12, 18)]
    numbers = array(material.extract("memory"))
    models = getattr(law, "models", [law])
    indices = getattr(law, "indices", [everywhere])
    for model, points in zip(models, indices):
        points = np.asarray(points)
        end = OWN  # after the rotation, and two numbers that say which law it is
        for name in model.memory:
            found.append((points, end, end + SIZES[name]))
            end += SIZES[name]
        assert np.all(np.sum(~np.isnan(numbers[points, OWN:]), axis=1) == end - OWN)
    return found


def gap(one, two, law):
    """
    Largest difference between two memories at any point, for each quantity as a share of its
    largest value.
    """
    a, b = array(one.extract("memory")), array(two.extract("memory"))
    worst = 0.0
    for points, start, end in parts(law, one):
        x, y = a[points, start:end], b[points, start:end]
        largest = max(np.abs(x).max(), 1.0e-30)
        worst = max(worst, float(np.abs(x - y).max() / largest))
    return worst


# Experiments. Each returns what the figures and tables need.


def curve():
    material = block(16, seed=1, grains=60)

    def stretch(material, start, end, **kwargs):
        times = np.round(np.arange(start + 0.001, end + 0.0005, 0.001), 6)
        result = material.run(pull(crystal(), end, start), output_times=times, **kwargs)
        strain = result.extract("strain").mean("p").cartesian[:, 2, 2] * 100
        stress = result.extract("stress").mean("p").cartesian[:, 2, 2]
        return result, [strain.tolist(), stress.tolist()]

    _, one = stretch(material, 0.0, 0.012)
    half, first = stretch(material, 0.0, 0.006, remember=True)
    _, continued = stretch(half, 0.006, 0.012)
    _, without = stretch(half.remove_field("memory"), 0.006, 0.012)
    return {"one": one, "first": first, "continued": continued, "without": without}


def halves():
    material = block()
    inclusion = material.create_uniform_field("phase", 1).insert_feature(
        Sphere(3, [5.5, 5.5, 5.5]), {"phase": 2}
    )
    layers = material.create_fields(
        {"phase": np.where(np.arange(12**3) % 12 < 6, 1, 2)}
    )
    expansion = Order2SymmetricTensor.identity() * 1.2e-5
    heating = TemperatureHistory(
        Scalar(np.tile([0.0, 30.0, 60.0], (12**3, 1)), "pt"),
        np.array([0.0, 0.003, 0.006]),
    )

    def phases(material, a, b):
        return Multiphase.from_material(material, "phase", [1, 2], [a, b])

    cases = [
        ("Elastic", material, lambda m: Elastic(STIFFNESS), {"step": 0.003}),
        ("Crystal, Voce hardening", material, lambda m: crystal(), {}),
        (
            "Crystal, linear hardening",
            material,
            lambda m: crystal(linear, {"hardening_rate": 500.0}),
            {},
        ),
        (
            "Crystal, Armstrong-Frederick",
            material,
            lambda m: crystal(
                armstrong_frederick,
                {"direct_hardening": 10000.0, "dynamic_recovery": 15.0},
            ),
            {},
        ),
        (
            "Crystal, no hardening",
            material,
            lambda m: crystal(perfect_plasticity, None),
            {},
        ),
        ("Isotropic, linear", material, lambda m: isotropic(), {}),
        (
            "Isotropic, Voce",
            material,
            lambda m: isotropic(
                voce, {"tau_1": 50.0, "theta_0": 5000.0, "theta_1": 95.0}
            ),
            {},
        ),
        (
            "Crystal matrix, stiff elastic ball",
            inclusion,
            lambda m: phases(m, crystal(), Elastic(STIFFNESS * 2.0)),
            {},
        ),
        (
            "Crystal and isotropic layers",
            layers,
            lambda m: phases(m, crystal(), isotropic()),
            {},
        ),
        (
            "Crystal, heated by 60 degrees meanwhile",
            material,
            lambda m: crystal(thermal_expansion_coefficients=expansion),
            {"temperature_history": heating},
        ),
    ]
    rows = []
    for name, start, law, options in cases:
        model = law(start)
        one = start.run(pull(model, 0.006, **options), remember=True, **TIGHT)
        half = start.run(pull(law(start), 0.003, **options), remember=True, **TIGHT)
        rest = pull(law(half), 0.006, 0.003, **options)
        two = half.run(rest, **TIGHT)
        without = half.remove_field("memory").run(rest, **TIGHT)
        worst = gap(one, two, model)
        rows.append([name, mean(one), mean(two), mean(without), worst])
        print(f"  {name}: {worst:.1e}", flush=True)
    return {"rows": rows}


def harder():
    material = block()
    small = block(8, grains=6)
    rates = [
        Order2SymmetricTensor.from_strain_voigt([-0.5, -0.5, 1.0, 0, 0, 0]),
        Order2SymmetricTensor.from_strain_voigt([1.0, -0.5, -0.5, 0, 0, 0]),
    ]
    turning = LoadSchedule(
        lambda t, dt: rates[0 if t < 0.003 - 1e-9 else 1] * dt,
        lambda t, dt: NOTHING,
        lambda t, dt: NOTHING,
        np.zeros(6),
    )
    stress_rate = Order2SymmetricTensor.from_stress_voigt([0, 0, 300.0, 0, 0, 0])
    stressing = LoadSchedule.from_constant_rates(
        NOTHING, stress_rate * 100.0, np.ones(6)
    )
    cycling = LoadSchedule.from_cyclic_strain(
        Order2SymmetricTensor([0, 0, 0.004, 0, 0, 0]),
        1.0,
        np.array([1, 1, 0, 1, 1, 1]),
    )

    def split(material, schedule, times, step):
        def stage(start, end, law):
            return SmallStrainFFT(
                schedule,
                start_time=start,
                end_time=end,
                initial_time_increment=step,
                constitutive_model=law,
            )

        law = crystal()
        one = material.run(stage(times[0], times[-1], law), remember=True, **TIGHT)
        pieces = material
        for start, end in zip(times[:-1], times[1:]):
            pieces = pieces.run(stage(start, end, crystal()), remember=True, **TIGHT)
        return gap(one, pieces, law)

    turn = split(material, turning, [0.0, 0.003, 0.006], 0.001)
    stressed = split(small, stressing, [0.0, 0.005, 0.01], 0.001)
    cycled = split(small, cycling, [0.0, 0.25, 0.5, 0.75, 1.0], 0.025)

    law = crystal()
    one = material.run(pull(law, 0.006), remember=True)
    half = material.run(pull(crystal(), 0.003), remember=True)
    two = half.run(pull(crystal(), 0.006, 0.003))
    default = gap(one, two, law)

    law = crystal()
    kept = small.run(pull(law, 0.003), remember=True)
    loaded = pickle.loads(pickle.dumps(kept))
    saved = gap(kept.run(pull(law, 0.003)), loaded.run(pull(crystal(), 0.003)), law)

    along_x = pull(crystal(), 0.005, step=0.0005, axis="x")
    pulled = material.run(pull(crystal(), 0.02, step=0.002), remember=True)
    return {
        "turn": turn,
        "stressed": stressed,
        "cycled": cycled,
        "saved": saved,
        "default": default,
        "sideways": mean(pulled.run(along_x), i=0),
        "sideways_fresh": mean(material.run(along_x), i=0),
    }


def _split(seed):
    """Two runs against one for one small polycrystal: the gap in stress, and the time steps."""
    steps = []
    handler = logging.Handler()
    handler.emit = lambda record: steps.append(record.getMessage())
    logger = logging.getLogger("SmallStrainFFT")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    def run(material, end, start=0.0):
        steps.clear()
        result = material.run(pull(crystal(), end, start), remember=True, **TIGHT)
        return result, sum(step.startswith("New increment") for step in steps)

    material = block(8, seed=seed, grains=12)
    one, tried = run(material, 0.004)
    half, tried_first = run(material, 0.002)
    two, tried_second = run(half, 0.004, 0.002)
    logger.removeHandler(handler)
    a, b = array(one.extract("stress")), array(two.extract("stress"))
    largest = np.linalg.norm(a, axis=1).max()
    gap = np.linalg.norm(a - b, axis=1).max() / largest
    average = abs(mean(two) / mean(one) - 1.0)
    return [float(gap), float(average), tried, tried_first + tried_second]


def steps():
    """Many polycrystals: how often does the solver take other time steps in two runs?"""
    with Pool(4) as pool:
        return {"rows": pool.map(_split, range(100), chunksize=1)}


def fingerprint():
    """Hash of results from scripts that never ask to remember. Runs on main too."""
    material = (
        block(8, grains=6)
        .create_uniform_field("phase", 1)
        .insert_feature(Sphere(2, [3.5] * 3), {"phase": 2})
    )

    def phases(a, b):
        return Multiphase.from_material(material, "phase", [1, 2], [a, b])

    recovery = {"direct_hardening": 10000.0, "dynamic_recovery": 15.0}
    laws = [
        Elastic(STIFFNESS),
        crystal(),
        crystal(linear, {"hardening_rate": 500.0}),
        crystal(armstrong_frederick, recovery),
        crystal(perfect_plasticity, None),
        isotropic(),
        isotropic(voce, {"tau_1": 50.0, "theta_0": 5000.0, "theta_1": 95.0}),
        phases(crystal(), Elastic(STIFFNESS * 0.0)),
        phases(crystal(), isotropic()),
        phases(isotropic(), Elastic(STIFFNESS * 2.0)),
    ]
    digest, count = hashlib.sha256(), 0
    for law in laws:
        step = 0.004 if isinstance(law, Elastic) else 0.001
        outputs = [{}] if step == 0.004 else [{}, {"output_times": [0.002, 0.004]}]
        for options in outputs:
            first = material.run(pull(law, 0.004, step=step), **options)
            second = first.run(pull(law, 0.004, step=step, axis="x"), **options)
            for field in ("stress", "strain"):
                digest.update(array(second.extract(field)).tobytes())
                count += 1
    return f"{digest.hexdigest()} {count}"


def unchanged():
    hashes = {}
    for role in ("MAIN", "FEATURE"):
        source = os.environ[f"SOURCE_{role}"]
        paths = os.pathsep.join([source, str(HERE.parent / "common")])
        environment = dict(os.environ, PYTHONPATH=paths)
        output = subprocess.run(
            [sys.executable, __file__, "--fingerprint"],
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
        assert Path(output[2]).is_relative_to(Path(source).resolve())
        hashes[role] = output[:2]
    return {
        "same": hashes["MAIN"] == hashes["FEATURE"],
        "fields": int(hashes["MAIN"][1]),
    }


def memory():
    """A thin polycrystal, compressed and then left to grow. What does it remember?"""
    n = 224
    rng = np.random.default_rng(5)
    sheet = (
        Material([n, n, 1])
        .create_voronoi(num_regions=130, label="grain", rng=rng, periodic=True)
        .assign_random_orientations(region_label="grain", rng=rng)
    )
    squeeze = pull(crystal(), 0.02, step=0.002, axis="y", rate=-1.0)
    states = [sheet.run(squeeze, remember=True).run(unload(crystal()))]
    for seed, sweeps in enumerate((60, 220, 700), 1):
        growth = GrainCoarseningModel(num_flip_attempts=sweeps * n * n, seed=seed)
        grown = states[-1].run(growth)
        states.append(grown.run(unload(crystal())))

    def maps(field):
        return np.stack([array(s.extract(field)).reshape(n, n) for s in states])

    # For this law the last number that a point remembers is its accumulated slip
    assert array(states[0].extract("memory")).shape[1] == OWN + 6 + 12 + 12 + 1
    memories = np.stack([array(s.extract("memory")) for s in states])
    slip, grain = memories[..., -1].reshape(-1, n, n), maps("grain")
    darkest = float(np.percentile(slip[0], 99.5))
    np.savez_compressed(
        HERE / "memory.npz",
        slip=np.round(255 * np.clip(slip / darkest, 0, 1)).astype(np.uint8),
        grain=grain.astype(np.int16),
    )
    return {
        "darkest": darkest,
        "regrown": [float((grain[0] != g).mean()) for g in grain],
    }


def strength():
    material = block(16, seed=1, grains=60)
    test = pull(crystal(), 0.004, step=0.0005)
    squeeze = pull(crystal(), 0.02, step=0.002, rate=-1.0)
    worked = material.run(squeeze, remember=True).run(unload(crystal(), 0.0005))
    rows = []
    for sweeps in (2, 10, 40):
        growth = GrainCoarseningModel(num_flip_attempts=sweeps * 16**3, seed=3)
        grown = worked.run(growth)
        changed = array(worked.extract("grain")) != array(grown.extract("grain"))
        rows.append([float(changed.mean()), mean(grown.run(test))])
    return {
        "never_worked": mean(material.run(test)),
        "worked": mean(worked.run(test)),
        "rows": rows,
    }


CORNER, WIDTH = 10, 12  # the middle of a 32-point block, where errors are measured


def _first():
    return pull(crystal(), 0.01, step=0.002)


def _second(axis):
    return pull(crystal(), 0.005, axis=axis)


def _middle(material, offset):
    n = round(len(material.fields) ** (1 / 3))
    stress = array(material.extract("stress").cartesian).reshape(n, n, n, 3, 3)
    start = CORNER - offset
    return stress[start : start + WIDTH, start : start + WIDTH, start : start + WIDTH]


def _whole_block(job):
    seed, folder = job
    deformed = block(32, seed=seed, grains=150).run(_first(), remember=True)
    Path(folder, f"{seed}.pickle").write_bytes(pickle.dumps(deformed))
    return seed, {axis: _middle(deformed.run(_second(axis)), 0) for axis in "zx"}


def _regions(job):
    seed, low, folder, truth = job
    cut = slice(low, 32 - low)
    deformed = pickle.loads(Path(folder, f"{seed}.pickle").read_bytes())
    region = deformed[cut, cut, cut]
    alone = block(32, seed=seed, grains=150)[cut, cut, cut]
    alone = alone.run(_first(), remember=True)

    errors = {}
    for axis in "zx":
        results = {
            "memory": region.run(_second(axis)),
            "removed": region.remove_field("memory").run(_second(axis)),
            "alone": alone.run(_second(axis)),
        }
        norm = np.sqrt((truth[axis] ** 2).sum((-1, -2))).mean()
        for name, result in results.items():
            difference = _middle(result, low) - truth[axis]
            error = np.sqrt((difference**2).sum((-1, -2))).mean() / norm
            errors[axis, name] = float(error)
    return low, errors


def cut():
    seeds, lows = (2, 3), (8, 6, 4)
    with tempfile.TemporaryDirectory() as folder, Pool(4) as pool:
        truth = dict(pool.map(_whole_block, [(s, folder) for s in seeds]))
        jobs = [(s, low, folder, truth[s]) for s in seeds for low in lows]
        done = pool.map(_regions, jobs, chunksize=1)
    rows = []
    for axis in "zx":
        for low in lows:
            both = [errors for at, errors in done if at == low]
            means = [
                float(np.mean([e[axis, name] for e in both]))
                for name in ("removed", "alone", "memory")
            ]
            rows.append([axis, CORNER - low, *means])
    return {"rows": rows}


def cost():
    material = block(32)
    kept = material.run(pull(crystal(), 0.002), remember=True)
    seconds = {"plain": [], "kept": []}
    runs = (("plain", {}), ("kept", {"remember": True}))
    for i in range(7):
        for name, options in runs[:: 1 if i % 2 else -1]:  # take turns going first
            start = time.perf_counter()
            material.run(pull(crystal(), 0.002), **options)
            seconds[name].append(time.perf_counter() - start)
    return {
        "bytes": array(kept.extract("memory")).nbytes / material.num_points,
        **{name: float(np.median(t)) for name, t in seconds.items()},
        "range": [float(f(sum(seconds.values(), []))) for f in (min, max)],
    }


def tests():
    return {
        "new": report.test_counts(os.environ["SOURCE_FEATURE"], "tests/test_memory.py"),
        "branch": report.test_counts(os.environ["SOURCE_FEATURE"], "tests"),
        "main": report.test_counts(os.environ["SOURCE_MAIN"], "tests"),
    }


def size():
    return report.line_changes(os.environ["SOURCE_MAIN"], os.environ["SOURCE_FEATURE"])


EXPERIMENTS = {
    f.__name__: f
    for f in (
        curve,
        halves,
        harder,
        steps,
        unchanged,
        memory,
        strength,
        cut,
        cost,
        tests,
        size,
    )
}


# Figures, tables and numbers


def draw_curve(results):
    data = results["curve"]
    figure, axes = plt.subplots(figsize=(9.2, 3.5))
    start = [data["first"][0][-1], data["first"][1][-1]]
    one = [[0.0, *data["one"][0]], [0.0, *data["one"][1]]]
    continued = [[start[0], *data["continued"][0]], [start[1], *data["continued"][1]]]
    without = [
        [start[0], *(start[0] + e for e in data["without"][0])],
        [0.0, *data["without"][1]],
    ]
    axes.plot(
        *one, color=report.GREY, lw=10, solid_capstyle="round", label="one run of 1.2 %"
    )
    axes.plot(*continued, "o-", color=report.BLUE, label="second run, continued")
    axes.plot(*without, "s-", color=report.ORANGE, label="second run, memory removed")
    axes.axvline(start[0], color=report.MUTED, lw=0.8, ls=":")
    axes.text(start[0] - 0.015, 25, "first run ends", color=report.MUTED, ha="right")
    for points, offset in ((continued, 12), (without, -20)):
        axes.annotate(
            f"{points[1][-1]:.0f} MPa",
            (points[0][-1], points[1][-1]),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
        )
    axes.set(xlim=(0, 1.28), ylim=(0, 500))
    axes.set_xlabel("total stretch of the metal (%)")
    axes.set_ylabel("average stress along the pull (MPa)")
    axes.legend(loc="lower right")
    report.save(figure, HERE / "curve.svg")


def draw_memory(results):
    data = np.load(HERE / "memory.npz")
    copper = LinearSegmentedColormap.from_list(
        "copper",
        ["#fdf9f4", "#f2d3b4", "#d98e53", "#9c4a1d", "#53200a", "#1d0a03"],
    )
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.25), layout="constrained")
    for i, (ax, slip, grain) in enumerate(zip(axes, data["slip"], data["grain"])):
        ax.imshow(slip.T, origin="lower", cmap=copper, vmin=0, vmax=255)
        edge = np.zeros(grain.shape, bool)
        edge[1:] |= grain[1:] != grain[:-1]
        edge[:, 1:] |= grain[:, 1:] != grain[:, :-1]
        lines = np.zeros(grain.shape + (4,))
        lines[edge] = (0.1, 0.05, 0.02, 0.45)
        ax.imshow(lines.transpose(1, 0, 2), origin="lower", interpolation="nearest")
        share = 100 * results["memory"]["regrown"][i]
        ax.set_title(
            f"{share:.0f} % regrown" if i else "compressed", color=report.MUTED
        )
        ax.set_axis_off()
    figure.savefig(HERE / "memory.png", dpi=160, metadata={"Software": None})
    plt.close(figure)


def draw_strength(results):
    data = results["strength"]
    share = [0.0, *(100 * r[0] for r in data["rows"])]
    stress = [data["worked"], *(r[1] for r in data["rows"])]
    figure, axes = plt.subplots(figsize=(9.2, 3.4))
    axes.plot(share, stress, "o-", color=report.BLUE)
    for x, y in zip(share, stress):
        axes.annotate(
            f"{y:.0f}",
            (x, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
        )
    axes.axhline(data["never_worked"], color=report.MUTED, ls="--", lw=1.2)
    axes.text(1, data["never_worked"] + 3, "never compressed", color=report.MUTED)
    axes.set(ylim=(360, 460), xlim=(-2, 57))
    axes.set_xlabel("points taken over by another grain (%)")
    axes.set_ylabel("stress at 0.4 % stretch (MPa)")
    report.save(figure, HERE / "strength.svg")


def draw(results):
    draw_curve(results)
    draw_memory(results)
    draw_strength(results)

    rows = results["halves"]["rows"]
    halves_table = report.table(
        [
            "Constitutive model",
            "One run",
            "Two runs, continued",
            "Two runs, memory removed",
            "Largest difference",
        ],
        [
            [n, f"{a:.1f}", f"{b:.1f}", f"{c:.1f}", report.bound(w)]
            for n, a, b, c, w in rows
        ],
    )
    h = results["harder"]
    harder_table = report.table(
        ["Case", "Result"],
        [
            [
                "Stretch direction turns from z to x halfway",
                f"same as one run, within {report.bound(h['turn'])}",
            ],
            [
                "Stress-controlled load, in 2 runs",
                f"same as one run, within {report.bound(h['stressed'])}",
            ],
            [
                "Strain cycle, in 4 runs",
                f"same as one run, within {report.bound(h['cycled'])}",
            ],
            [
                "Solver's default tolerances instead of tight ones",
                f"same as one run, within {report.bound(h['default'])}",
            ],
            [
                "Material pickled and loaded between runs",
                (
                    "identical"
                    if h["saved"] == 0
                    else f"differs by {report.bound(h['saved'])}"
                ),
            ],
        ],
        align=":--",
    )
    cut_table = report.table(
        [
            "Second pull",
            "Border (points)",
            "Memory removed",
            "Region deformed alone",
            "Cut out with its memory",
        ],
        [
            [f"along {axis}", border, *(f"{100 * e:.1f} %" for e in errors)]
            for axis, border, *errors in results["cut"]["rows"]
        ],
    )
    t = results["tests"]

    tests_table = report.table(
        ["Tests", "Result"],
        [
            ["`tests/test_memory.py` (new)", report.describe(t["new"])],
            ["Whole suite on the branch", report.describe(t["branch"])],
            ["Whole suite on `main`", report.describe(t["main"])],
        ],
        align=":--",
    )
    c, s, g = results["cost"], results["size"], results["strength"]
    commits = results["curve"]["commits"]
    slower = results["cost"]["kept"] / results["cost"]["plain"] - 1
    assert abs(slower) < 0.05, f"remembering changes the run time by {slower:.0%}"
    everything = [r["commits"] for r in results.values()]
    assert all(x == commits for x in everything), "results come from different commits"
    assert results["unchanged"][
        "same"
    ], "scripts that don't ask to remember give other numbers"
    split = results["steps"]["rows"]
    apart = [r for r in split if r[2] != r[3]]
    alike = [r for r in split if r[2] == r[3]]
    assert max(r[0] for r in alike) < 1.0e-5, "runs differ although their steps don't"
    values = {
        "worst": report.bound(max(r[4] for r in rows)),
        "apart": f"{len(apart)} of {len(split)}",
        "apart_worst": f"{100 * max(r[0] for r in apart):.1f}",
        "apart_average": f"{100 * max(r[1] for r in apart):.1f}",
        "alike_worst": report.bound(max(r[0] for r in alike)),
        "darkest": f"{100 * results['memory']['darkest']:.0f}",
        "share": f"{100 * g['rows'][-1][0]:.0f}",
        "regrown_stress": f"{g['rows'][-1][1]:.0f}",
        "worked_stress": f"{g['worked']:.0f}",
        "fresh_stress": f"{g['never_worked']:.0f}",
        "sideways": f"{h['sideways']:.0f}",
        "sideways_fresh": f"{h['sideways_fresh']:.0f}",
        "fields": results["unchanged"]["fields"],
        "bytes": f"{c['bytes']:.0f}",
        "gigabytes": f"{c['bytes'] * 128**3 / 1e9:.1f}",
        "plain_seconds": f"{c['plain']:.1f}",
        "kept_seconds": f"{c['kept']:.1f}",
        "fastest": f"{c['range'][0]:.1f}",
        "slowest": f"{c['range'][1]:.1f}",
        "added": s["added"],
        "removed": s["removed"],
        "feature": f"`{commits['feature']}`",
        "main": f"`{commits['main']}`",
    }
    blocks = {
        "halves": halves_table,
        "harder": harder_table,
        "cut": cut_table,
        "tests": tests_table,
    }
    report.fill(HERE, blocks, values)


if __name__ == "__main__":
    if "--fingerprint" in sys.argv:
        warnings.simplefilter("ignore")
        print(fingerprint(), Path(materialite.__file__).resolve())
    else:
        report.main(HERE, EXPERIMENTS, draw)
