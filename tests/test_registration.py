import numpy as np
import pytest
from materialite import (
    Material,
    Order2SymmetricTensor,
    Registration,
    SolidStrain,
    Vector,
)
from materialite.models.registration import Image, Smooth
from materialite.models.registration.smooth import SplineGrid
from numpy.testing import assert_allclose
from scipy.special import erfc


def scans(
    shape=(96, 96),
    angle=4.0,
    shift=(5.0, -3.0),
    stretch=(0.02, -0.01),
    pores=70,
    radius=3.5,
    lost=0.0,
):
    """Two scans of a porous body that was stretched, turned and shifted."""
    rng = np.random.default_rng(0)
    d = len(shape)
    centers = rng.random((pores, d)) * (np.array(shape) + 20) - 10
    turn = np.eye(d)
    a = np.radians(angle)
    turn[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    motion = turn @ np.diag(1 + np.array(stretch))
    middle = np.array(shape) / 2

    sub = 3 if d == 2 else 2
    axes = [(np.arange(n * sub) + 0.5) / sub for n in shape]
    fine = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)

    def scan(positions, centers):
        inside = np.zeros(len(positions), dtype=bool)
        for center in centers:
            inside |= ((positions - center) ** 2).sum(1) <= radius**2
        blocks = inside.reshape(sum(((n, sub) for n in shape), ()))
        gray = blocks.mean(tuple(range(1, 2 * d, 2)))
        dimensions = list(shape) + [1] * (3 - d)
        return Material(dimensions=dimensions).create_fields({"gray": gray.ravel()})

    back = (fine - middle - np.array(shift)) @ np.linalg.inv(motion).T + middle
    kept = centers[rng.random(pores) >= lost]
    return scan(fine, centers), scan(back, kept)


def mean_strain(registered_material, margin=12, label="strain"):
    shape = [n for n in registered_material.dimensions if n > 1]
    d = len(shape)
    strain = registered_material.extract(label).cartesian.reshape(shape + [3, 3])
    inner = strain[(slice(margin, -margin),) * d]
    return inner.reshape(-1, 3, 3).mean(0)


def angle_of(registered_material):
    rotation = registered_material.state["rotation"]
    return np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))


@pytest.fixture(scope="module")
def pair():
    return scans()


def test_recovers_turn_shift_and_stretch(pair):
    reference_material, deformed_material = pair
    registered_material = reference_material.run(
        Registration(deformed_material, "gray")
    )

    assert_allclose(angle_of(registered_material), 4.0, atol=0.1)
    assert_allclose(registered_material.state["shift"], [5.0, -3.0, 0.0], atol=0.1)
    assert_allclose(
        np.diag(mean_strain(registered_material)), [0.02, -0.01, 0.0], atol=0.0015
    )
    # the map of each point of the first scan
    points = registered_material.fields[["x", "y"]].to_numpy()
    displacement = registered_material.extract("displacement").components
    a = np.radians(4.0)
    motion = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag(
        [1.02, 0.99]
    )
    middle = np.array([47.5, 47.5])
    expected = (points - middle) @ motion.T + middle + [5.0, -3.0] - points
    error = np.linalg.norm(displacement[:, :2] - expected, axis=1)
    assert np.sqrt((error**2).mean()) < 0.15
    assert_allclose(displacement[:, 2], 0.0)


def test_turning_is_not_strain():
    reference_material, deformed_material = scans(angle=25.0, stretch=(0.0, 0.0))
    registered_material = reference_material.run(
        Registration(deformed_material, "gray")
    )

    assert_allclose(angle_of(registered_material), 25.0, atol=0.1)
    assert_allclose(mean_strain(registered_material), 0.0, atol=1e-3)


def test_three_dimensions():
    reference_material, deformed_material = scans(
        shape=(40, 40, 40),
        angle=2.0,
        shift=(2.0, -1.0, 1.0),
        stretch=(0.02, -0.01, 0.005),
        pores=110,
        radius=3.0,
    )
    registered_material = reference_material.run(
        Registration(deformed_material, "gray", Smooth(length=20.0))
    )

    assert_allclose(angle_of(registered_material), 2.0, atol=0.2)
    assert_allclose(
        np.diag(mean_strain(registered_material, margin=8)),
        [0.02, -0.01, 0.005],
        atol=0.004,
    )


def test_pores_that_disappear_are_ignored():
    reference_material, deformed_material = scans(lost=0.2)
    registered_material = reference_material.run(
        Registration(deformed_material, "gray")
    )

    assert_allclose(
        np.diag(mean_strain(registered_material))[:2], [0.02, -0.01], atol=0.0025
    )


class Markers:
    """A term written here: points whose place in the second scan is known."""

    def __init__(self, first, second):
        self.points, self.second = first, second

    def bind(self, reference_material, deformed_material):
        return self

    def __call__(self, positions):
        gradient = np.broadcast_to(np.eye(2), (len(positions), 2, 2))
        return positions - self.second, gradient, np.ones(len(positions))


def markers(strain, shift):
    first = np.random.default_rng(1).random((30, 2)) * 96
    return Markers(first, (first - 48) * (1 + np.array(strain)) + 48 + shift)


def test_a_new_term_needs_no_base_class(pair):
    reference_material, deformed_material = pair
    registered_material = reference_material.run(
        Registration(deformed_material, markers([0.01, 0.0], [2.0, 1.0]))
    )

    assert_allclose(
        np.diag(mean_strain(registered_material))[:2], [0.01, 0.0], atol=1e-4
    )
    assert_allclose(registered_material.state["shift"], [2.0, 1.0, 0.0], atol=0.1)


def test_terms_add(pair):
    """Images and markers that agree give what either would."""
    reference_material, deformed_material = pair
    a = np.radians(4.0)
    motion = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag(
        [1.02, 0.99]
    )
    first = np.random.default_rng(1).random((30, 2)) * 96
    second = (first - 48) @ motion.T + 48 + [5.0, -3.0]
    registered_material = reference_material.run(
        Registration(deformed_material, [Image("gray"), Markers(first, second)])
    )

    assert_allclose(angle_of(registered_material), 4.0, atol=0.1)
    assert_allclose(
        np.diag(mean_strain(registered_material))[:2], [0.02, -0.01], atol=0.0015
    )


def test_brightness_may_differ(pair):
    reference_material, deformed_material = pair
    dim_material = deformed_material.create_fields(
        {"gray": 0.4 * deformed_material.extract("gray") + 30.0}
    )
    registered_material = reference_material.run(Registration(dim_material, "gray"))

    assert_allclose(
        np.diag(mean_strain(registered_material))[:2], [0.02, -0.01], atol=0.0015
    )


def test_one_result_starts_the_next(pair):
    reference_material, deformed_material = pair
    registered_material = reference_material.run(
        Registration(deformed_material, "gray")
    )
    start = (registered_material.state["rotation"], registered_material.state["shift"])
    restarted_material = reference_material.run(
        Registration(deformed_material, "gray", start=start)
    )

    assert_allclose(
        angle_of(restarted_material), angle_of(registered_material), atol=0.05
    )
    assert_allclose(
        restarted_material.state["shift"],
        registered_material.state["shift"],
        atol=0.05,
    )


def test_scans_need_the_same_spacing(pair):
    reference_material, _ = pair
    coarse_material = Material(dimensions=[48, 48, 1], spacing=[2, 2, 1])
    coarse_material = coarse_material.create_fields(
        {"gray": np.zeros(coarse_material.num_points)}
    )

    with pytest.raises(ValueError, match="spacing"):
        reference_material.run(Registration(coarse_material, "gray"))


def test_constant_field_cannot_be_matched(pair):
    reference_material, _ = pair
    blank_material = reference_material.create_fields(
        {"gray": np.ones(reference_material.num_points)}
    )

    with pytest.raises(ValueError, match="constant"):
        blank_material.run(Registration(reference_material, "gray"))


def test_missing_field(pair):
    reference_material, deformed_material = pair

    with pytest.raises(AttributeError, match="porosity"):
        reference_material.run(Registration(deformed_material, "porosity"))


def test_small_scans_need_no_hidden_blocks():
    reference_material, deformed_material = scans(
        shape=(24, 24), angle=0.0, shift=(1.0, 0.0), pores=20
    )
    registered_material = reference_material.run(
        Registration(deformed_material, "gray")
    )

    assert_allclose(registered_material.state["shift"], [1.0, 0.0, 0.0], atol=0.3)


def pore_scans(strain, alpha=3.0, beta=2.0, hole=0.0):
    """Two scans where pores stretch more than the motion: alpha in volume, beta in shape.

    A hole of radius ``hole`` in the middle moves with the motion and stretches no more.
    The reference material already carries the exact motion.
    """
    n, radius = 96, 3.5
    rng = np.random.default_rng(0)
    grid = np.stack(np.meshgrid(*2 * [np.arange(8, n - 8, 16)], indexing="ij"), -1)
    centers = grid.reshape(-1, 2) + rng.uniform(-3, 3, (grid[..., 0].size, 2))
    cos, sin = np.cos(0.05), np.sin(0.05)
    turn = np.array([[cos, -sin], [sin, cos]])
    motion = turn @ (np.eye(2) + strain)
    volume = np.trace(strain) / 2 * np.eye(2)
    pore_motion = turn @ (np.eye(2) + alpha * volume + beta * (strain - volume))

    axis = (np.arange(4 * n) + 0.5) / 4
    fine = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)

    def scan(centers, shape, motion):
        arm = fine @ np.linalg.inv(motion).T - n / 2
        inside = (arm**2).sum(1) <= hole**2
        for center in centers:
            arm = (fine - center) @ np.linalg.inv(shape).T
            inside |= (arm**2).sum(1) <= radius**2
        gray = inside.reshape(n, 4, n, 4).mean((1, 3))
        return Material(dimensions=[n, n, 1]).create_fields({"gray": gray.ravel()})

    reference_material = scan(centers, np.eye(2), np.eye(2))
    deformed_material = scan(centers @ motion.T, pore_motion, motion)
    points = reference_material.fields[["x", "y"]].to_numpy() + 0.5
    displacement = np.zeros((n * n, 3))
    displacement[:, :2] = points @ (motion - np.eye(2)).T
    full = np.zeros((3, 3))
    full[:2, :2] = strain
    reference_material = reference_material.create_fields(
        {
            "displacement": Vector(displacement),
            "strain": Order2SymmetricTensor.from_cartesian(
                np.tile(full, (n * n, 1, 1))
            ),
        }
    )
    return reference_material, deformed_material


def test_pore_stretch_is_taken_out_of_the_strain():
    n, alpha, beta = 96, 3.0, 2.0
    strain = np.diag([0.04, -0.01])
    volume = np.trace(strain) / 2 * np.eye(2)
    reference_material, deformed_material = pore_scans(strain, alpha, beta)

    material = reference_material.run(SolidStrain(deformed_material, "gray"))

    assert_allclose(material.state["pore_stretch"], (alpha, beta), rtol=0.1)
    porosity = reference_material.extract("gray").reshape(n, n)[12:-12, 12:-12].mean()
    mean = mean_strain(material, label="solid_strain")[:2, :2]
    volume_part = np.trace(mean) / 2 * np.eye(2)
    share = porosity / (1 - porosity)
    # the porosity is local, so its average gives the strain only roughly
    assert_allclose(volume_part, volume * (1 - share * (alpha - 1)), rtol=0.08)
    assert_allclose(
        mean - volume_part, (strain - volume) * (1 - share * (beta - 1)), rtol=0.08
    )


def test_a_large_hole_is_not_taken_for_porosity():
    reference_material, deformed_material = pore_scans(np.diag([0.04, -0.01]), hole=14)

    material = reference_material.run(SolidStrain(deformed_material, "gray"))

    assert_allclose(material.state["pore_stretch"], (3, 2), rtol=0.1)


def test_pore_stretch_is_left_alone_when_the_strain_is_too_small_to_show_it():
    reference_material, deformed_material = pore_scans(np.zeros((2, 2)))

    with pytest.warns(UserWarning, match="volume and shape could not be measured"):
        material = reference_material.run(SolidStrain(deformed_material, "gray"))

    assert material.state["pore_stretch"] == (1.0, 1.0)
    assert_allclose(material.extract("solid_strain").cartesian, 0, atol=1e-12)


def test_prior_judges_volume_in_the_axes_of_the_material():
    """Turning the whole motion with its rigid guess does not change what it costs."""
    grid = SplineGrid((32, 24), 8)
    along_x = np.indices(grid.sizes)[0].ravel()
    control = np.stack([along_x**2, 0 * along_x], 1).astype(float)  # uneven volume
    cos, sin = np.cos(0.7), np.sin(0.7)
    turn = np.array([[cos, -sin], [sin, cos]])
    turned = control @ turn.T
    cost = lambda values, rotation: (
        values.T.ravel() @ Smooth(volume=3).roughness(grid, rotation) @ values.T.ravel()
    )

    assert_allclose(cost(turned, turn), cost(control, np.eye(2)))
    assert cost(turned, np.eye(2)) < 0.8 * cost(control, np.eye(2))


def soft_scans(motion, size=128, noise=0.03, seed=0, scene_seed=0):
    """Two noisy scans of round pores. The point at x in the first is at x + motion(x) in
    the second, for any motion, because the pores are drawn from a formula."""
    rng = np.random.default_rng(seed)
    centers = np.random.default_rng(scene_seed).random((160, 2)) * (size + 80) - 40
    points = np.moveaxis(np.indices((size, size)), 0, -1).reshape(-1, 2) + 0.5

    def scan(positions):
        distance = np.linalg.norm(positions[:, None] - centers, axis=2).min(1)
        gray = 0.5 * erfc((distance - 3.0) / 1.1) + noise * rng.standard_normal(
            len(positions)
        )
        return Material(dimensions=[size, size, 1]).create_fields({"gray": gray})

    back = points - motion(points)
    for _ in range(40):
        back = (back + points - motion(back)) / 2
    return scan(points), scan(back)


def stretched(x):
    return (x - 64) @ np.diag([0.02, -0.007])


def test_keeps_strain_that_varies_from_place_to_place():
    k = 2 * np.pi / 64

    def wave(x):
        return np.stack([0.03 / k * np.sin(k * x[:, 0]), 0 * x[:, 0]], 1)

    reference_material, deformed_material = soft_scans(wave)
    registered_material = reference_material.run(
        Registration(deformed_material, "gray")
    )

    found = registered_material.extract("strain").cartesian[:, 0, 0]
    true = 0.03 * np.cos(k * (np.arange(128) + 0.5)).repeat(128)
    error = (found - true).reshape(128, 128)[12:-12, 12:-12]
    assert np.sqrt((error**2).mean()) < 0.3 * 0.03


def test_warns_when_the_scans_do_not_match():
    reference_material, _ = soft_scans(stretched)
    _, unrelated_material = soft_scans(stretched, seed=1, scene_seed=1)

    with pytest.warns(UserWarning, match="do not match"):
        registered_material = reference_material.run(
            Registration(unrelated_material, "gray", Smooth(length=12))
        )

    assert registered_material.state["match"] < 0.6


def test_warns_when_part_of_the_scans_does_not_match():
    reference_material, deformed_material = soft_scans(stretched)
    _, unrelated_material = soft_scans(stretched, seed=1, scene_seed=1)
    gray = deformed_material.extract("gray").reshape(128, 128).copy()
    gray[90:] = unrelated_material.extract("gray").reshape(128, 128)[90:]
    deformed_material = deformed_material.create_fields({"gray": gray.ravel()})

    with pytest.warns(UserWarning, match="do not match in"):
        registered_material = reference_material.run(
            Registration(deformed_material, "gray", Smooth(length=12))
        )

    assert registered_material.state["match"] > 0.6
    assert registered_material.state["unmatched"] > 0.15


@pytest.mark.parametrize("pores", [1, 2])
def test_warns_when_there_is_too_little_to_follow(pores):
    reference_material, deformed_material = scans(pores=pores, radius=8.0)
    with pytest.warns(UserWarning, match="fewer than three separate features"):
        reference_material.run(Registration(deformed_material, "gray"))


def test_finds_a_shift_of_a_third_of_the_scan():
    reference_material, deformed_material = soft_scans(
        lambda x: np.zeros_like(x) + [42.0, -5.0]
    )
    registered_material = reference_material.run(
        Registration(deformed_material, "gray")
    )

    assert registered_material.state["match"] > 0.9
    assert registered_material.state["unmatched"] == 0
    assert_allclose(registered_material.state["shift"], [42.0, -5.0, 0.0], atol=0.1)
    # points that left the second scan have nothing to be compared with
    assert np.isnan(registered_material.extract("residual")).any()


def test_brightness_that_varies_across_the_scan_is_not_strain():
    reference_material, deformed_material = soft_scans(stretched)
    ramp = deformed_material.extract("x") / 128
    deformed_material = deformed_material.create_fields(
        {"gray": deformed_material.extract("gray") + ramp}
    )
    registered_material = reference_material.run(
        Registration(deformed_material, "gray")
    )

    assert_allclose(
        np.diag(mean_strain(registered_material)), [0.02, -0.007, 0.0], atol=0.001
    )
