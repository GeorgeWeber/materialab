"""Every number, table and figure in this report. Run it through reports/build.py."""

import difflib
import hashlib
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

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


def gap(one, two, field):
    """Largest difference at any point, as a share of the largest value."""
    a, b = array(one.extract(field)), array(two.extract(field))
    return float(np.nanmax(np.abs(a - b)) / max(np.nanmax(np.abs(a)), 1.0e-30))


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
    half, first = stretch(material, 0.0, 0.006, keep_history=True)
    _, continued = stretch(half, 0.006, 0.012)
    _, without = stretch(half, 0.006, 0.012, keep_history=False)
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
        one = start.run(pull(law(start), 0.006, **options), keep_history=True, **TIGHT)
        half = start.run(pull(law(start), 0.003, **options), keep_history=True, **TIGHT)
        rest = pull(law(half), 0.006, 0.003, **options)
        two = half.run(rest, **TIGHT)
        without = half.run(rest, keep_history=False, **TIGHT)
        kept = [f for f in one.get_fields() if f.startswith("history_")]
        kept.remove("history_orientation")
        worst = max(gap(one, two, f) for f in kept)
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
        def stage(start, end):
            return SmallStrainFFT(
                schedule,
                start_time=start,
                end_time=end,
                initial_time_increment=step,
                constitutive_model=crystal(),
            )

        one = material.run(stage(times[0], times[-1]), keep_history=True, **TIGHT)
        pieces = material
        for start, end in zip(times[:-1], times[1:]):
            pieces = pieces.run(stage(start, end), keep_history=True, **TIGHT)
        fields = ["stress", "strain", "plastic_strains", "slip_resistances"]
        return max(gap(one, pieces, f"history_{f}") for f in fields)

    turn = split(material, turning, [0.0, 0.003, 0.006], 0.001)
    stressed = split(small, stressing, [0.0, 0.005, 0.01], 0.001)
    cycled = split(small, cycling, [0.0, 0.25, 0.5, 0.75, 1.0], 0.025)

    one = material.run(pull(crystal(), 0.006), keep_history=True)
    half = material.run(pull(crystal(), 0.003), keep_history=True)
    two = half.run(pull(crystal(), 0.006, 0.003))
    default = max(gap(one, two, f"history_{f}") for f in ("stress", "plastic_strains"))

    kept = small.run(pull(crystal(), 0.003), keep_history=True)
    loaded = pickle.loads(pickle.dumps(kept))
    saved = gap(
        kept.run(pull(crystal(), 0.003)), loaded.run(pull(crystal(), 0.003)), "stress"
    )

    along_x = pull(crystal(), 0.005, step=0.0005, axis="x")
    pulled = material.run(pull(crystal(), 0.02, step=0.002), keep_history=True)
    return {
        "turn": turn,
        "stressed": stressed,
        "cycled": cycled,
        "saved": saved,
        "default": default,
        "sideways": mean(pulled.run(along_x), i=0),
        "sideways_fresh": mean(material.run(along_x), i=0),
    }


def fingerprint():
    """Hash of results from scripts that never mention a history. Runs on main too."""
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


def grow():
    """A thin slab: compressed, unloaded, then left to grow."""
    n, layers = 72, 4
    rng = np.random.default_rng(5)
    slab = (
        Material([n, n, layers])
        .create_voronoi(num_regions=170, label="grain", rng=rng, periodic=True)
        .assign_random_orientations(region_label="grain", rng=rng)
    )
    squeeze = pull(crystal(), 0.02, step=0.002, axis="y", rate=-1.0)
    worked = slab.run(squeeze, keep_history=True).run(unload(crystal()))
    growth = GrainCoarseningModel(num_flip_attempts=150 * n * n * layers, seed=1)
    grown = worked.run(growth)
    renewed = grown.run(unload(crystal()), changed_crystals="soft")

    def middle(values):
        return values.reshape(n, n, layers)[:, :, 1]

    def resistance(material):
        return middle(array(material.extract("history_slip_resistances")).mean(1))

    np.savez_compressed(
        HERE / "grains.npz",
        grains_before=middle(array(slab.extract("grain"))).astype(np.int16),
        grains_after=middle(array(grown.extract("grain"))).astype(np.int16),
        resistance_before=resistance(worked).astype(np.float32),
        resistance_after=resistance(renewed).astype(np.float32),
    )
    changed = array(slab.extract("grain")) != array(grown.extract("grain"))
    return {"changed": float(changed.mean())}


def strength():
    material = block(16, seed=1, grains=60)
    test = pull(crystal(), 0.004, step=0.0005)
    squeeze = pull(crystal(), 0.02, step=0.002, rate=-1.0)
    worked = material.run(squeeze, keep_history=True).run(unload(crystal(), 0.0005))
    rows = []
    for sweeps in (2, 10, 40):
        growth = GrainCoarseningModel(num_flip_attempts=sweeps * 16**3, seed=3)
        grown = worked.run(growth)
        changed = array(worked.extract("grain")) != array(grown.extract("grain"))
        rows.append(
            [
                float(changed.mean()),
                mean(grown.run(test, changed_crystals="soft")),
                mean(grown.run(test, changed_crystals="keep")),
            ]
        )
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
    deformed = block(32, seed=seed, grains=150).run(_first(), keep_history=True)
    Path(folder, f"{seed}.pickle").write_bytes(pickle.dumps(deformed))
    return seed, {axis: _middle(deformed.run(_second(axis)), 0) for axis in "zx"}


def _regions(job):
    seed, low, folder, truth = job
    cut = slice(low, 32 - low)
    deformed = pickle.loads(Path(folder, f"{seed}.pickle").read_bytes())
    region = deformed[cut, cut, cut]
    alone = block(32, seed=seed, grains=150)[cut, cut, cut]
    alone = alone.run(_first(), keep_history=True)

    errors = {}
    for axis in "zx":
        results = {
            "history": region.run(_second(axis)),
            "ignored": region.run(_second(axis), keep_history=False),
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
                for name in ("ignored", "alone", "history")
            ]
            rows.append([axis, CORNER - low, *means])
    return {"rows": rows}


def cost():
    material = block(32)
    kept = material.run(pull(crystal(), 0.002), keep_history=True)
    bytes_per_point = (
        sum(
            array(kept.extract(f)).nbytes
            for f in kept.get_fields()
            if f.startswith("history_") and f != "history_orientation"
        )
        / material.num_points
        + 9 * 8
    )  # the orientation, as a rotation matrix
    seconds = {"plain": [], "kept": []}
    for _ in range(3):
        for name, options in (("plain", {}), ("kept", {"keep_history": True})):
            start = time.perf_counter()
            material.run(pull(crystal(), 0.002), **options)
            seconds[name].append(time.perf_counter() - start)
    return {
        "bytes": bytes_per_point,
        **{name: float(np.median(t)) for name, t in seconds.items()},
    }


def _pytest(source, what):
    environment = dict(os.environ, PYTHONPATH=source)
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", what]
    output = subprocess.run(
        command, cwd=source, env=environment, capture_output=True, text=True
    ).stdout.strip()
    summary = output.splitlines()[-1]
    counts = {
        w: int(n)
        for n, w in re.findall(r"(\d+) (passed|failed|skipped|error)", summary)
    }
    return {k: counts.get(k, 0) for k in ("passed", "failed", "error", "skipped")}


def tests():
    return {
        "new": _pytest(os.environ["SOURCE_FEATURE"], "tests/test_history.py"),
        "branch": _pytest(os.environ["SOURCE_FEATURE"], "tests"),
        "main": _pytest(os.environ["SOURCE_MAIN"], "tests"),
    }


def size():
    main, feature = (Path(os.environ[f"SOURCE_{r}"]) for r in ("MAIN", "FEATURE"))
    names = {
        p.relative_to(s) for s in (main, feature) for p in s.glob("materialite/**/*.py")
    }
    added = removed = 0
    for name in names:
        old, new = (
            (s / name).read_text().splitlines() if (s / name).exists() else []
            for s in (main, feature)
        )
        for line in difflib.unified_diff(old, new, n=0, lineterm=""):
            added += line.startswith("+") and not line.startswith("+++")
            removed += line.startswith("-") and not line.startswith("---")
    return {"added": added, "removed": removed}


EXPERIMENTS = {
    f.__name__: f
    for f in (curve, halves, harder, unchanged, grow, strength, cut, cost, tests, size)
}


# Figures, tables and numbers


def draw_curve(results):
    data = results["curve"]
    figure, axes = plt.subplots(figsize=(9.2, 4.4))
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
    axes.plot(*continued, "o-", color=report.BLUE, label="second run, history kept")
    axes.plot(*without, "s-", color=report.ORANGE, label="second run, no history")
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


def draw_grains():
    data = np.load(HERE / "grains.npz")
    colours = np.random.default_rng(4).uniform(0.45, 0.95, (200, 3))
    grain_map = ListedColormap(colours)
    blue = LinearSegmentedColormap.from_list("blue", ["#eaf2fc", "#257de0", "#0c2f57"])
    low, high = 143.0, float(np.ceil(data["resistance_before"].max()))
    figure, axes = plt.subplots(1, 4, figsize=(10, 3.2), layout="constrained")
    for ax, name, title in zip(
        axes,
        ["grains_before", "grains_after", "resistance_before", "resistance_after"],
        [
            "grains, compressed",
            "grains, after growth",
            "hardening, compressed",
            'after growth, "soft"',
        ],
    ):
        options = {"origin": "lower", "interpolation": "nearest"}
        if name.startswith("grains"):
            ax.imshow(data[name].T, cmap=grain_map, vmin=0, vmax=199, **options)
        else:
            image = ax.imshow(data[name].T, cmap=blue, vmin=low, vmax=high, **options)
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    bar = figure.colorbar(image, ax=axes[2:], orientation="horizontal", shrink=0.8)
    bar.set_label("slip resistance, mean of 12 slip systems (MPa)")
    figure.savefig(HERE / "grains.png", dpi=180, metadata={"Software": None})
    plt.close(figure)


def draw_strength(results):
    data = results["strength"]
    share = [0.0, *(100 * r[0] for r in data["rows"])]
    figure, axes = plt.subplots(figsize=(9.2, 4.0))
    for column, colour, marker, label in (
        (2, report.BLUE, "o-", '"keep": the new crystal inherits the hardening'),
        (1, report.ORANGE, "s-", '"soft": the hardening is lost'),
    ):
        values = [data["worked"], *(r[column] for r in data["rows"])]
        axes.plot(share, values, marker, color=colour, label=label)
        axes.annotate(
            f"{values[-1]:.0f}",
            (share[-1], values[-1]),
            xytext=(9, -4),
            textcoords="offset points",
        )
    axes.axhline(data["never_worked"], color=report.MUTED, ls="--", lw=1.2)
    axes.text(1, data["never_worked"] + 3, "never compressed", color=report.MUTED)
    axes.set(ylim=(360, 470), xlim=(-1, 57))
    axes.set_xlabel("points taken over by another grain (%)")
    axes.set_ylabel("stress at 0.4 % stretch (MPa)")
    axes.legend(loc="center left", bbox_to_anchor=(0.0, 0.4))
    report.save(figure, HERE / "strength.svg")


def exponent(value):
    """An upper bound on a small difference, like 2×10⁻⁶."""
    if value == 0:
        return "0"
    power = int(np.floor(np.log10(value)))
    lead = int(np.ceil(value / 10.0**power - 1.0e-9))
    if lead == 10:
        lead, power = 1, power + 1
    superscripts = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{lead}×10{str(power).translate(superscripts)}"


def draw(results):
    draw_curve(results)
    draw_grains()
    draw_strength(results)

    rows = results["halves"]["rows"]
    halves_table = report.table(
        [
            "Constitutive model",
            "One run",
            "Two runs, history kept",
            "Two runs, no history",
            "Largest difference",
        ],
        [
            [n, f"{a:.1f}", f"{b:.1f}", f"{c:.1f}", exponent(w)]
            for n, a, b, c, w in rows
        ],
    )
    h = results["harder"]
    harder_table = report.table(
        ["Case", "Result"],
        [
            [
                "Stretch direction turns from z to x halfway",
                f"same as one run, within {exponent(h['turn'])}",
            ],
            [
                "Stress-controlled load, in 2 runs",
                f"same as one run, within {exponent(h['stressed'])}",
            ],
            [
                "Strain cycle, in 4 runs",
                f"same as one run, within {exponent(h['cycled'])}",
            ],
            [
                "Solver's default tolerances instead of tight ones",
                f"same as one run, within {exponent(h['default'])}",
            ],
            [
                "Material pickled and loaded between runs",
                (
                    "identical"
                    if h["saved"] == 0
                    else f"differs by {exponent(h['saved'])}"
                ),
            ],
        ],
        align=":--",
    )
    cut_table = report.table(
        [
            "Second pull",
            "Border (points)",
            "History ignored",
            "Region deformed alone",
            "Cut out with its history",
        ],
        [
            [f"along {axis}", border, *(f"{100 * e:.1f} %" for e in errors)]
            for axis, border, *errors in results["cut"]["rows"]
        ],
    )
    t = results["tests"]

    def counts(c):
        words = {"error": "errors" if c["error"] > 1 else "error"}
        return ", ".join(f"{v} {words.get(k, k)}" for k, v in c.items() if v)

    tests_table = report.table(
        ["Tests", "Result"],
        [
            ["`tests/test_history.py` (new)", counts(t["new"])],
            ["Whole suite on the branch", counts(t["branch"])],
            ["Whole suite on `main`", counts(t["main"])],
        ],
        align=":--",
    )
    c, s, g = results["cost"], results["size"], results["strength"]
    commits = results["curve"]["commits"]
    everything = [r["commits"] for r in results.values()]
    assert all(x == commits for x in everything), "results come from different commits"
    assert results["unchanged"]["same"], "scripts without a history give other numbers"
    values = {
        "continued": f"{results['curve']['continued'][1][-1]:.0f}",
        "one": f"{results['curve']['one'][1][-1]:.0f}",
        "without": f"{results['curve']['without'][1][-1]:.0f}",
        "changed": f"{100 * results['grow']['changed']:.0f}",
        "swing": f"{g['rows'][-1][2] - g['rows'][-1][1]:.0f}",
        "share": f"{100 * g['rows'][-1][0]:.0f}",
        "sideways": f"{h['sideways']:.0f}",
        "sideways_fresh": f"{h['sideways_fresh']:.0f}",
        "fields": results["unchanged"]["fields"],
        "bytes": f"{c['bytes']:.0f}",
        "gigabytes": f"{c['bytes'] * 128**3 / 1e9:.1f}",
        "plain_seconds": f"{c['plain']:.1f}",
        "kept_seconds": f"{c['kept']:.1f}",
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
    report.fill(HERE / "README.md", blocks, values)


if __name__ == "__main__":
    if "--fingerprint" in sys.argv:
        warnings.simplefilter("ignore")
        print(fingerprint(), Path(materialite.__file__).resolve())
    else:
        report.main(HERE, EXPERIMENTS, draw)
