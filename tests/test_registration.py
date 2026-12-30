import numpy as np
import pytest
from materialite import Material, Registration
from materialite.models.registration import Image, Smooth
from numpy.testing import assert_allclose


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


def mean_strain(moved, margin=12):
    shape = [n for n in moved.dimensions if n > 1]
    d = len(shape)
    strain = moved.extract("strain").cartesian.reshape(shape + [3, 3])
    inner = strain[(slice(margin, -margin),) * d]
    return inner.reshape(-1, 3, 3).mean(0)


def angle_of(moved):
    rotation = moved.state["rotation"]
    return np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))


@pytest.fixture(scope="module")
def pair():
    return scans()


def test_recovers_turn_shift_and_stretch(pair):
    before, after = pair
    moved = before.run(Registration(after, "gray"))

    assert_allclose(angle_of(moved), 4.0, atol=0.1)
    assert_allclose(moved.state["shift"], [5.0, -3.0, 0.0], atol=0.1)
    assert_allclose(np.diag(mean_strain(moved)), [0.02, -0.01, 0.0], atol=0.0015)
    # the map of each point of the first scan
    points = moved.fields[["x", "y"]].to_numpy()
    displacement = moved.extract("displacement").components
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
    before, after = scans(angle=25.0, stretch=(0.0, 0.0))
    moved = before.run(Registration(after, "gray"))

    assert_allclose(angle_of(moved), 25.0, atol=0.1)
    assert_allclose(mean_strain(moved), 0.0, atol=1e-3)


def test_three_dimensions():
    before, after = scans(
        shape=(40, 40, 40),
        angle=2.0,
        shift=(2.0, -1.0, 1.0),
        stretch=(0.02, -0.01, 0.005),
        pores=110,
        radius=3.0,
    )
    moved = before.run(Registration(after, "gray", Smooth(length=20.0)))

    assert_allclose(angle_of(moved), 2.0, atol=0.2)
    assert_allclose(
        np.diag(mean_strain(moved, margin=8)), [0.02, -0.01, 0.005], atol=0.004
    )


def test_pores_that_disappear_are_ignored():
    before, after = scans(lost=0.2)
    moved = before.run(Registration(after, "gray"))

    assert_allclose(np.diag(mean_strain(moved))[:2], [0.02, -0.01], atol=0.0025)


class Markers:
    """A term written here: points whose place in the second scan is known."""

    def __init__(self, first, second):
        self.points, self.second = first, second

    def bind(self, before, after):
        return self

    def __call__(self, positions):
        gradient = np.broadcast_to(np.eye(2), (len(positions), 2, 2))
        return positions - self.second, gradient, np.ones(len(positions))


def markers(strain, shift):
    first = np.random.default_rng(1).random((30, 2)) * 96
    return Markers(first, (first - 48) * (1 + np.array(strain)) + 48 + shift)


def test_a_new_term_needs_no_base_class(pair):
    before, after = pair
    moved = before.run(Registration(after, markers([0.01, 0.0], [2.0, 1.0])))

    assert_allclose(np.diag(mean_strain(moved))[:2], [0.01, 0.0], atol=1e-4)
    assert_allclose(moved.state["shift"], [2.0, 1.0, 0.0], atol=0.1)


def test_terms_add(pair):
    """Images and markers that agree give what either would."""
    before, after = pair
    a = np.radians(4.0)
    motion = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag(
        [1.02, 0.99]
    )
    first = np.random.default_rng(1).random((30, 2)) * 96
    second = (first - 48) @ motion.T + 48 + [5.0, -3.0]
    moved = before.run(Registration(after, [Image("gray"), Markers(first, second)]))

    assert_allclose(angle_of(moved), 4.0, atol=0.1)
    assert_allclose(np.diag(mean_strain(moved))[:2], [0.02, -0.01], atol=0.0015)


def test_brightness_may_differ(pair):
    before, after = pair
    dim = after.create_fields({"gray": 0.4 * after.extract("gray") + 30.0})
    moved = before.run(Registration(dim, "gray"))

    assert_allclose(np.diag(mean_strain(moved))[:2], [0.02, -0.01], atol=0.0015)


def test_one_result_starts_the_next(pair):
    before, after = pair
    first = before.run(Registration(after, "gray"))
    start = (first.state["rotation"], first.state["shift"])
    second = before.run(Registration(after, "gray", start=start))

    assert_allclose(angle_of(second), angle_of(first), atol=0.05)
    assert_allclose(second.state["shift"], first.state["shift"], atol=0.05)


def test_scans_need_the_same_spacing(pair):
    before, _ = pair
    coarse = Material(dimensions=[48, 48, 1], spacing=[2, 2, 1])
    coarse = coarse.create_fields({"gray": np.zeros(coarse.num_points)})

    with pytest.raises(ValueError, match="spacing"):
        before.run(Registration(coarse, "gray"))


def test_constant_field_cannot_be_matched(pair):
    before, _ = pair
    blank = before.create_fields({"gray": np.ones(before.num_points)})

    with pytest.raises(ValueError, match="constant"):
        blank.run(Registration(before, "gray"))


def test_missing_field(pair):
    before, after = pair

    with pytest.raises(AttributeError, match="porosity"):
        before.run(Registration(after, "porosity"))


def test_small_scans_need_no_hidden_blocks():
    before, after = scans(shape=(24, 24), angle=0.0, shift=(1.0, 0.0), pores=20)
    moved = before.run(Registration(after, "gray"))

    assert_allclose(moved.state["shift"], [1.0, 0.0, 0.0], atol=0.3)
