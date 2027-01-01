import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from materialite import Material, Order2SymmetricTensor, Orientation, Scalar, picture
from materialite.picture import _columns, _faces, _label_colors, _read
from matplotlib import pyplot as plt
from numpy.testing import assert_allclose
from PIL import Image


@pytest.fixture(autouse=True)
def small_pictures(monkeypatch):
    monkeypatch.setattr(picture, "_PIXELS", 500)
    yield
    plt.close("all")


@pytest.fixture
def material():
    rng = np.random.default_rng(1)
    material = Material(dimensions=[8, 8, 8]).create_voronoi(6, "grain", rng=rng)
    return material.assign_random_orientations(region_label="grain", rng=rng)


def pixels(figure_and_axes):
    return np.asarray(figure_and_axes[1].images[0].get_array())


def colors_in(image):
    """The distinct colors of a picture without its background."""
    return {tuple(c) for c in np.round(image[image[..., 3] == 1][:, :3], 2)}


def colorbar_of(fig):
    return fig.axes[1].get_ylabel(), fig.axes[1].get_ylim()


def test_one_voxel_has_six_faces_and_shared_ones_are_not_drawn():
    assert len(_faces(np.ones((1, 1, 1), bool))[0]) == 6
    assert len(_faces(np.ones((2, 1, 1), bool))[0]) == 10


def test_each_number_keeps_its_color_in_every_picture(material):
    ids = np.arange(200)
    colors = _label_colors(ids)
    assert_allclose(_label_colors(ids[50:60]), colors[50:60])
    steps = np.linalg.norm(np.diff(colors, axis=0), axis=1)
    assert steps.min() > 0.1  # numbers that follow each other look different
    assert np.ptp(colors.mean(1)) < 0.5  # calm: none near black or white


def test_grains_are_drawn_without_a_display_with_lines_between_them(material):
    fig, ax = material.plot("grain")
    image = pixels((fig, ax))
    assert image[..., 3].min() == 0 and image[..., 3].max() == 1
    dark = (image[..., :3].sum(-1) < 0.9) & (image[..., 3] == 1)
    without_lines = pixels(material.plot("grain", boundaries=False))
    dark_without = (without_lines[..., :3].sum(-1) < 0.9) & (without_lines[..., 3] == 1)
    assert dark.sum() > 1.5 * dark_without.sum()


def test_cut_shows_the_inside():
    material = Material(dimensions=[6, 6, 6])
    # The corner that faces the viewer is marked 1
    corner = (
        (material.extract("x") >= 3)
        & (material.extract("y") < 3)
        & (material.extract("z") >= 3)
    )
    material = material.create_fields({"phase": corner.astype(float)})

    def red(**how):
        image = pixels(material.plot("phase", colormap="coolwarm", **how))
        return np.sum((image[..., 0] - image[..., 2] > 0.2) & (image[..., 3] == 1))

    assert red() > 1000
    assert red(cut=True) == 0
    assert red(cut=[2, None, None]) == 0  # everything beyond x = 2, toward the viewer


def test_pores_and_cracks_are_left_empty(material):
    half = (material.extract("x") < 4).astype(float)
    for fields in ({"solid": half}, {"damage": Scalar(1.0 - half, "p")}):
        with_gap = material.create_fields(fields)
        image = pixels(with_gap.plot("grain", view="z"))
        assert (image[..., 3] == 1).mean() == pytest.approx(
            (pixels(material.plot("grain", view="z"))[..., 3] == 1).mean() / 2,
            rel=0.05,
        )


def test_signed_fields_are_centered_on_zero(material):
    signed = material.create_fields({"error": material.extract("x") - 2.0})
    fig, _ = signed.plot("error")
    assert colorbar_of(fig) == ("error", (-5.0, 5.0))
    fig, _ = signed.plot("error", cut=True)
    assert colorbar_of(fig)[1] == (-5.0, 5.0)  # a cut does not change the scale


def test_symmetric_tensors_need_no_component(material):
    stress = np.zeros((material.num_points, 6))
    stress[:, 2] = material.extract("x") * 100
    material = material.create_fields(
        {"stress": Order2SymmetricTensor.from_stress_voigt(stress)}
    )
    values, _, name = _read(
        _columns(material), "stress", None, "voxel", None, None, None
    )
    assert name == "von Mises stress"
    assert values.max() == pytest.approx(700)
    for component in ("zz", 2, [2]):
        fig, _ = material.plot("stress", component=component)
        assert colorbar_of(fig) == ("stress zz", (0.0, 700.0))


def test_orientations_get_their_colors_and_a_key(material):
    fig, ax = material.plot("orientation")
    (key,) = ax.child_axes
    assert {t.get_text() for t in key.texts} == {"001", "101", "111"}
    fig, ax = material.plot("orientation", unit_cell="hcp", direction=[1, 0, 0])
    assert "0001" in {t.get_text() for t in ax.child_axes[0].texts}
    cube = Material([4, 4, 4]).create_fields(
        {"orientation": Orientation.from_euler_angles(np.zeros((64, 3)))}
    )
    image = pixels(cube.plot("orientation", view="z"))
    assert_allclose(image[image[..., 3] == 1][:, :3].mean(0), [1, 0, 0], atol=0.05)


def test_deformed_shape_says_how_much_it_is_exaggerated(material):
    strain = np.zeros((material.num_points, 6))
    strain[:, 2] = 0.01
    material = material.create_fields(
        {"strain": Order2SymmetricTensor.from_strain_voigt(strain)}
    )
    fig, ax = material.plot("grain", deformed=True, view="x")
    # The largest motion, 0.04 spacings, becomes a tenth of the block of 8
    assert "shape exaggerated 20×" in [t.get_text() for t in ax.texts]
    image = pixels((fig, ax))
    rows, columns = np.nonzero(image[..., 3] > 0.5)
    assert np.ptp(rows) / np.ptp(columns) == pytest.approx(1.2, abs=0.01)
    with pytest.raises(ValueError, match="displacement or strain"):
        Material().create_uniform_field("phase", 1).plot("phase", deformed=True)


def test_a_map_has_coordinates_and_true_shape():
    material = Material(dimensions=[20, 10, 1], spacing=[2.0, 2.0, 2.0])
    material = material.create_fields({"temperature": material.extract("x")})
    fig, ax = material.plot("temperature")
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("x", "y")
    assert_allclose(ax.images[0].get_extent(), [-1, 39, -1, 19])
    assert ax.images[0].get_cmap().name == "viridis"  # the default of imshow
    assert fig.axes[1].get_ylabel() == "temperature"


def test_calls_that_worked_before_still_work(material, tmp_path):
    material = material.create_uniform_field("array", np.arange(3))
    material = material.create_fields(
        {"ipf_color": np.random.default_rng(0).random((512, 3)).tolist()}
    )
    material.plot("grain", show_grid=True, show_edges=True, colormap="inferno")
    material.plot("array", component=2)
    material.plot("grain", color_lims=(1, 3))
    material.plot("ipf_color", kind="ipf_map")
    material.plot("z", mask="grain")
    material[:, :, 3].plot("grain")
    with pytest.raises(TypeError, match="not found"):
        material.plot("nothing")
    with pytest.raises(ValueError, match="component"):
        material.plot("array")
    with pytest.raises(ValueError, match="valid plot kind"):
        material.plot("grain", kind="pie")


def test_saves_a_picture_and_draws_into_given_axes(material, tmp_path):
    for name in ("grains.png", "grains.pdf"):
        material.plot("grain", save=tmp_path / name)
        assert (tmp_path / name).stat().st_size > 1000
    assert not plt.get_fignums()  # nothing is left open
    fig, axes = plt.subplots(1, 2)
    material.plot("grain", ax=axes[0])
    material.plot("orientation", ax=axes[1])
    assert len(axes[0].images) == len(axes[1].images) == 1


@pytest.mark.parametrize("suffix", ["gif", "webp"])
def test_a_movie_of_the_outputs_of_a_run(material, tmp_path, suffix):
    strain = np.zeros((material.num_points, 3, 6))
    strain[..., 2] = np.array([0.0, 0.005, 0.01])
    material = material.create_fields(
        {"strain": Order2SymmetricTensor.from_strain_voigt(strain, "pt")}
    )
    path = tmp_path / f"pull.{suffix}"
    material.plot("strain", component="zz", deformed=True, save=path)
    with Image.open(path) as movie:
        assert movie.n_frames == 3
    with pytest.raises(ValueError, match="gif or .webp"):
        material.plot("strain", save=tmp_path / "pull.mp4")
    with pytest.raises(ValueError, match="one time"):
        material.plot("grain", save=path)
