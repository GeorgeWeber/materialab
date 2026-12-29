"""Every number, table and figure in this report. Run it through reports/build.py."""

import hashlib
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap

import materialite
import report
from materialite import Material, Order4SymmetricTensor
from materialite.models import GrainCoarseningModel
from materialite.models.small_strain_fft import Elastic, LoadSchedule, SmallStrainFFT

Part = getattr(materialite, "Part", None)  # main doesn't have it

HERE = Path(__file__).resolve().parent
STIFFNESS = Order4SymmetricTensor.from_cubic_constants(C11=250e3, C12=140e3, C44=120e3)
TILE = 40  # points along the side of one of the nine squares


def grains(material, size=5):
    """Grains about `size` points wide."""
    return material.create_voronoi(material.num_points / size**3, label="grain")


def grow(material, sweeps=10):
    model = GrainCoarseningModel(num_flip_attempts=sweeps * material.num_points)
    return material.run(model)


def pull(material):
    """Random orientations, then a small elastic stretch."""
    schedule = LoadSchedule.from_constant_uniaxial_strain_rate(1.0, "z")
    solver = SmallStrainFFT(
        schedule,
        end_time=0.001,
        initial_time_increment=0.001,
        constitutive_model=Elastic(STIFFNESS),
    )
    return material.assign_random_orientations("grain").run(solver)


def labels(material, label="grain"):
    return np.asarray(material.extract(label))


def cube(low, high):
    return [[low, high]] * 3


# Experiments. Each returns what the figures and tables need.


def _picture_process(material):
    return grow(grains(material, 10), 20)


def _square(job):
    """One of the nine squares (or all of them at once), and the same without Part."""
    i, j = job
    part = Part(seed=5).run(_picture_process)
    if i is None:
        whole = part.crop([0, 3 * TILE - 1], [0, 3 * TILE - 1], [0, 0], border=19)
        return labels(whole).reshape(3 * TILE, 3 * TILE), None
    x, y = [i * TILE, i * TILE + TILE - 1], [j * TILE, j * TILE + TILE - 1]
    new = labels(part.crop(x, y, [0, 0])).reshape(TILE, TILE)
    # Without Part: an ordinary Material for the square, with some depth around the slice
    number = 3 * i + j
    material = Material(dimensions=[TILE, TILE, 20], origin=[x[0], y[0], -10])
    material = material.create_voronoi(
        round(material.num_points / 10**3),
        label="grain",
        rng=np.random.default_rng(number),
    )
    model = GrainCoarseningModel(
        num_flip_attempts=20 * material.num_points, seed=number
    )
    old = labels(material.run(model)).reshape(TILE, TILE, 20)[:, :, 10]
    return new, old + 100_000 * number


def tiles():
    squares = [(i, j) for i in range(3) for j in range(3)]
    with Pool(4) as pool:
        done = pool.map(_square, [(None, None), *squares], chunksize=1)
    new = np.zeros((3 * TILE, 3 * TILE), np.int64)
    old = new.copy()
    for (i, j), (with_part, without) in zip(squares, done[1:]):
        where = slice(i * TILE, (i + 1) * TILE), slice(j * TILE, (j + 1) * TILE)
        new[where], old[where] = with_part, without
    whole = done[0][0]
    # Number the grains from zero, the same way for the squares and the whole
    numbered = np.unique(np.stack([new, whole]), return_inverse=True)[1]
    numbered = numbered.reshape(2, *new.shape).astype(np.int32)
    old = np.unique(old, return_inverse=True)[1].reshape(new.shape).astype(np.int32)
    np.savez_compressed(HERE / "tiles.npz", new=numbered[0], old=old)
    return {"points": whole.size, "differ": int((new != whole).sum())}


def _crops_by_size(job):
    """A crop of grains of one size, against a much larger calculation."""
    size, seed = job
    part = Part(seed=seed).run(grains, size=size)
    margin = 70 if size > 15 else 45
    region = cube(0, 11)
    whole = part.crop(*cube(-margin, 11 + margin), border=0).crop(*region)
    try:
        cropped = part.crop(*region)
    except ValueError:
        return size, None
    return size, int((labels(cropped) != labels(whole)).sum())


def _grown(material):
    return grow(grains(material))


def _crops_after_growth(world):
    """Eight random crops of grown grains, against one large calculation."""
    rng = np.random.default_rng(world)
    part = Part(seed=world).run(_grown)
    whole = labels(part.crop(*cube(-20, 79), border=0)).reshape(100, 100, 100)
    wrong = []
    for _ in range(8):
        corner = rng.integers(0, 48, size=3)
        region = [[a, a + 11] for a in corner]
        same = whole[tuple(slice(a + 20, a + 32) for a in corner)]
        try:
            cropped = labels(part.crop(*region)).reshape(12, 12, 12)
        except ValueError:
            wrong.append(None)
            continue
        wrong.append(int((cropped != same).sum()))
    return wrong


def crops():
    jobs = [
        (size, seed)
        for size in (3, 5, 8, 12, 20, 30)
        for seed in range(16 if size > 15 else 32)
    ]
    with Pool(4) as pool:
        by_size = pool.map(_crops_by_size, jobs, chunksize=1)
        grown = sum(pool.map(_crops_after_growth, range(8), chunksize=1), [])
    rows = []
    for size in (3, 5, 8, 12, 20, 30):
        rows.append([f"{size} points", [w for s, w in by_size if s == size]])
    rows.append(["5 points, then grown", grown])
    return {
        "rows": [
            [
                name,
                len(wrong),
                sum(w == 0 for w in wrong),
                sum(w is None for w in wrong),
                sum(w for w in wrong if w),
            ]
            for name, wrong in rows
        ]
    }


def split():
    material = Part(seed=1).run(grains).crop(*cube(0, 31), border=0)
    one = grow(material, 16)
    differ = {}
    for pieces in (2, 4, 16):
        stepped = material
        for _ in range(pieces):
            stepped = grow(stepped, 16 // pieces)
        differ[pieces] = int((labels(stepped) != labels(one)).sum())
    return {
        "differ": differ,
        "changed": float((labels(material) != labels(one)).mean()),
    }


def _speed(seed):
    """Number of grains left after growth, with luck and with the model's own numbers."""
    start = Part(seed=seed).run(grains, size=4).crop(*cube(0, 47), border=0)
    model = GrainCoarseningModel(num_flip_attempts=40 * start.num_points, seed=seed)
    left = [len(np.unique(labels(grow(start, 40))))]
    left.append(len(np.unique(labels(start.remove_field("luck").run(model)))))
    return left


def speed():
    with Pool(4) as pool:
        left = np.array(pool.map(_speed, range(8), chunksize=1))
    ratios = left[:, 0] / left[:, 1]
    return {
        "ratio": float(ratios.mean()),
        "error": float(ratios.std(ddof=1) / np.sqrt(len(ratios))),
        "grains": float(left[:, 1].mean()),
    }


def _difference(a, b):
    a, b = (m.extract("stress").components for m in (a, b))
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _stress(seed):
    part = Part(seed=seed).run(grains).run(pull)
    region = cube(0, 15)
    whole = part.crop(*cube(-24, 39), border=0).crop(*region)
    errors = [_difference(part.crop(*region, tolerance=t), whole) for t in (0.05, 0.03)]
    # How good is the large calculation itself? Compare it with a larger one
    spread = None
    if seed < 4:
        larger = part.crop(*cube(-40, 55), border=0).crop(*region)
        spread = _difference(whole, larger)
    return errors, spread


def stress():
    with Pool(3) as pool:
        done = pool.map(_stress, range(16), chunksize=1)
    return {
        "loose": [errors[0] for errors, _ in done],
        "tight": [errors[1] for errors, _ in done],
        "spread": max(s for _, s in done if s is not None),
    }


BOX_STEPS = {
    "divides by the mean": lambda m: m.create_fields(
        {"a": m.extract("luck") / m.extract("luck").mean()}
    ),
    "divides by the maximum": lambda m: m.create_fields(
        {"a": m.extract("luck") / m.extract("luck").max()}
    ),
    "ranks the points": lambda m: m.create_fields(
        {"a": np.argsort(np.argsort(m.extract("luck")))}
    ),
    "uses a fixed random seed": lambda m: m.create_voronoi(
        m.num_points // 125, rng=np.random.default_rng(0)
    ),
}


def _box_step(job):
    name, seed = job
    try:
        Part(seed=seed).run(BOX_STEPS[name]).crop(*cube(0, 11))
    except ValueError:
        return name, False
    return name, True


def whole_box():
    """Steps that can't be cropped. Does the check notice every time?"""
    with Pool(4) as pool:
        done = pool.map(_box_step, [(n, s) for n in BOX_STEPS for s in range(24)])
    return {"accepted": {n: sum(ok for m, ok in done if m == n) for n in BOX_STEPS}}


def nozzle_shape():
    """A rocket nozzle 120 mm long, as a closed surface."""
    z = np.linspace(0.0, 120.0, 121)
    inner = 20.0 + 0.005 * (z - 40.0) ** 2
    radius = np.concatenate([inner, inner[::-1] + 5.0])
    height = np.concatenate([z, z[::-1]])
    points = np.column_stack([radius, np.zeros_like(radius), height])
    loop = np.arange(len(points))
    profile = pv.PolyData(points, lines=[len(loop) + 1, *loop, 0])
    surface = profile.extrude_rotate(resolution=360, capping=False)
    return surface.triangulate().clean(tolerance=1.0e-6)


def _wall(material):
    return grow(grains(material))


def nozzle():
    shape, spacing = nozzle_shape(), 0.05
    assert shape.n_open_edges == 0
    part = Part(shape, spacing=spacing).run(_wall)
    where = {"x": [24, 25], "y": [0, 1], "z": [60, 61]}  # 1 mm cube inside the wall
    part.crop(**where)  # compiles the grain growth code, which isn't what we time
    start = time.perf_counter()
    region = part.crop(**where)
    seconds = time.perf_counter() - start
    start = time.perf_counter()
    part.run(pull).crop(**where, tolerance=0.05)
    with_stress = time.perf_counter() - start
    return {
        "points": float(abs(shape.volume) / spacing**3),
        "cropped": int(region.num_points),
        "inside": float(region.extract("inside").mean()),
        "grains": int(len(np.unique(labels(region)))),
        "seconds": seconds,
        "with_stress": with_stress,
    }


def fingerprint():
    """Hash of results from seeded scripts that don't use a Part. Runs on main too."""
    digest, count = hashlib.sha256(), 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        material = (
            Material(dimensions=[16, 16, 16])
            .create_voronoi(num_regions=30, label="grain", rng=rng)
            .assign_random_orientations(region_label="grain", rng=rng)
            .create_random_integer_field("number", 0, 9, rng=rng)
        )
        outputs = [material.extract("grain"), material.extract("number")]
        outputs.append(material.extract("orientation").rotation_matrix)
        for only_neighbors in (True, False):
            model = GrainCoarseningModel(
                num_flip_attempts=5 * material.num_points,
                max_grain_id=30,
                only_neighbors=only_neighbors,
                seed=seed,
            )
            outputs.append(material.run(model).extract("grain"))
        for output in outputs:
            digest.update(np.asarray(output).tobytes())
            count += 1
    return f"{digest.hexdigest()} {count}"


def unchanged():
    hashes = {}
    for role in ("MAIN", "FEATURE"):
        source = os.environ[f"SOURCE_{role}"]
        paths = os.pathsep.join([source, str(HERE.parent / "common")])
        output = subprocess.run(
            [sys.executable, __file__, "--fingerprint"],
            env=dict(os.environ, PYTHONPATH=paths),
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


def tests():
    return {
        "new": report.test_counts(os.environ["SOURCE_FEATURE"], "tests/test_part.py"),
        "branch": report.test_counts(os.environ["SOURCE_FEATURE"], "tests"),
        "main": report.test_counts(os.environ["SOURCE_MAIN"], "tests"),
    }


def size():
    return report.line_changes(os.environ["SOURCE_MAIN"], os.environ["SOURCE_FEATURE"])


EXPERIMENTS = {
    f.__name__: f
    for f in (
        tiles,
        crops,
        split,
        speed,
        stress,
        whole_box,
        nozzle,
        unchanged,
        tests,
        size,
    )
}


# Figures, tables and numbers


def draw_tiles():
    data = np.load(HERE / "tiles.npz")
    copper = LinearSegmentedColormap.from_list(
        "copper",
        ["#fdf9f4", "#f2d3b4", "#d98e53", "#9c4a1d", "#53200a", "#1d0a03"],
    )
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.9), layout="constrained")
    titles = ["nine squares, each on its own", "the same nine, with Part"]
    side = 3 * TILE
    for ax, name, title in zip(axes, ["old", "new"], titles):
        grain = data[name]
        # A shade for each grain, spread so that neighbors rarely look alike
        shade = 0.04 + 0.68 * ((grain * 0.6180339887) % 1.0)
        color = copper(shade)[..., :3]
        fine = np.kron(color, np.ones((6, 6, 1)))
        big = grain.repeat(6, axis=0).repeat(6, axis=1)
        edge = np.zeros(big.shape, bool)
        edge[1:] |= big[1:] != big[:-1]
        edge[:, 1:] |= big[:, 1:] != big[:, :-1]
        fine[edge] = fine[edge] * 0.3
        ax.imshow(fine.transpose(1, 0, 2), origin="lower", extent=(0, side, 0, side))
        # Where the squares meet, marked outside the picture so that nothing hides it
        for line in (TILE, 2 * TILE):
            for low, high in ((-5, -1), (side + 1, side + 5)):
                style = {"color": report.INK, "lw": 1.6, "clip_on": False}
                ax.plot([line, line], [low, high], **style)
                ax.plot([low, high], [line, line], **style)
        ax.set(xlim=(0, side), ylim=(0, side))
        ax.set_title(title, color=report.MUTED, pad=18)
        ax.set_axis_off()
    figure.savefig(HERE / "tiles.png", dpi=160, metadata={"Software": None})
    plt.close(figure)


def draw(results):
    draw_tiles()
    rows = results["crops"]["rows"]
    total = sum(r[1] for r in rows)
    identical = sum(r[2] for r in rows)
    refused = sum(r[3] for r in rows)
    wrong_points = sum(r[4] for r in rows)
    crops_table = report.table(
        ["Grains", "Crops", "Identical to the whole", "Refused", "Wrong points"], rows
    )
    s = results["stress"]
    stress_table = report.table(
        ["`tolerance`", "Median error", "Range of errors"],
        [
            [
                t,
                f"{100 * np.median(s[key]):.1f} %",
                f"{100 * min(s[key]):.1f} to {100 * max(s[key]):.1f} %",
            ]
            for t, key in (("0.05", "loose"), ("0.03", "tight"))
        ],
    )
    accepted = results["whole_box"]["accepted"]
    box_table = report.table(
        ["A step that", "Times it got through, of 24"],
        [[name, n] for name, n in accepted.items()],
    )
    t = results["tests"]
    tests_table = report.table(
        ["Tests", "Result"],
        [
            ["`tests/test_part.py` (new)", report.describe(t["new"])],
            ["Whole suite on the branch", report.describe(t["branch"])],
            ["Whole suite on `main`", report.describe(t["main"])],
        ],
        align=":--",
    )
    assert results["tiles"]["differ"] == 0, "the nine squares don't match the whole"
    assert not any(results["split"]["differ"].values()), "growth in pieces differs"
    assert results["unchanged"]["same"], "ordinary materials give other numbers"
    commits = results["tiles"]["commits"]
    assert all(r["commits"] == commits for r in results.values()), "mixed commits"
    n, g, loose = results["nozzle"], results["speed"], s["loose"]
    assert n["inside"] == 1.0, "the timed cube is not inside the wall"
    values = {
        "points": f"{results['tiles']['points']:,}",
        "crops": total,
        "identical": identical,
        "missed": total - identical - refused,
        "wrong_points": wrong_points,
        "changed": f"{100 * results['split']['changed']:.0f}",
        "ratio": f"{g['ratio']:.3f} ± {g['error']:.3f}",
        "loose_low": f"{100 * min(loose):.1f}",
        "loose_high": f"{100 * max(loose):.1f}",
        "spread": f"{100 * s['spread']:.1f}",
        "billions": f"{n['points'] / 1e9:.1f}",
        "cropped": f"{n['cropped']:,}",
        "nozzle_grains": n["grains"],
        "seconds": f"{n['seconds']:.0f}",
        "with_stress": f"{n['with_stress']:.0f}",
        "maximum": accepted["divides by the maximum"],
        "fields": results["unchanged"]["fields"],
        "added": results["size"]["added"],
        "removed": results["size"]["removed"],
        "feature": f"`{commits['feature']}`",
        "main": f"`{commits['main']}`",
    }
    blocks = {
        "crops": crops_table,
        "stress": stress_table,
        "box": box_table,
        "tests": tests_table,
    }
    report.fill(HERE, blocks, values)


if __name__ == "__main__":
    if "--fingerprint" in sys.argv:
        print(fingerprint(), Path(materialite.__file__).resolve())
    else:
        report.main(HERE, EXPERIMENTS, draw)
