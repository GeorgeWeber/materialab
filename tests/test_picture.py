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
    dark = (image[..., :3].max(-1) < 0.4) & (image[..., 3] == 1)
    without_lines = pixels(material.plot("grain", boundaries=False))
    dark_without = (without_lines[..., :3].max(-1) < 0.4) & (without_lines[..., 3] == 1)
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
        _columns(material), "stress", None, "voxel", None, None, None, None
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


def test_only_named_fields_of_whole_numbers_are_identities(material):
    material = material.create_uniform_field("modulus", 10)
    material = material.create_fields(
        {"float_grain": material.extract("grain").astype(float)}
    )

    def kind(label, **how):
        column = _columns(material)
        limits = how.get("color_lims")
        return _read(column, label, None, "voxel", None, limits, None, None)[1]

    assert kind("grain") == kind("float_grain") == "label"
    assert kind("modulus") == kind("x") == "number"
    assert kind("grain", color_lims=(0, 3)) == "number"


def test_limits_about_zero_are_neutral_at_zero(material):
    fig, _ = material.plot("x", color_lims=(-2, 14), colormap="coolwarm")
    bar = next(c for c in fig.axes[1].collections if c.get_array() is not None)
    assert bar.norm(0) == pytest.approx(0.5)


def test_the_picture_says_what_it_leaves_out(material):
    damaged = material.create_fields(
        {"damage": Scalar((material.extract("x") > 5).astype(float), "p")}
    )
    _, ax = damaged.plot("grain", boundaries="damage")
    assert any("cracks" in t.get_text() for t in ax.texts)
    _, ax = material.plot("x", boundaries=3.5)
    assert "line: x = 3.5" in [t.get_text() for t in ax.texts]


def test_the_hexagonal_key_ends_on_an_arc(material):
    _, ax = material.plot("orientation", unit_cell="hcp")
    key = np.asarray(ax.child_axes[0].images[0].get_array())
    # The corner of the box is outside the circle of radius 1 and has no color
    assert key[-1, -1, 3] == 0


def test_unknown_orientations_are_gray():
    material = Material([2, 2, 2])
    rotations = np.tile(np.eye(3), (8, 1, 1))
    rotations[material.extract("y") == 0] = np.nan
    material = material.create_fields({"orientation": Orientation(rotations)})
    image = pixels(material.plot("orientation", view="x"))
    colors = image[image[..., 3] == 1][:, :3]
    gray = (np.ptp(colors, axis=1) < 0.01) & (np.abs(colors[:, 0] - 0.75) < 0.05)
    assert gray.sum() > 0.4 * len(colors)


def test_a_strain_that_no_periodic_block_has_warns(material):
    strain = np.zeros((material.num_points, 6))
    strain[:, 0] = material.extract("z") - 3.5
    material = material.create_fields(
        {"strain": Order2SymmetricTensor.from_strain_voigt(strain)}
    )
    with pytest.warns(UserWarning, match="periodic"):
        _, ax = material.plot("grain", deformed=True)
    assert "shape to scale" in ax.texts[-1].get_text()


def test_views_of_pyvista_refuse_what_they_cannot_do(material, tmp_path):
    with pytest.raises(ValueError, match="do not work"):
        material.plot("grain", opacity=0.5, save=tmp_path / "grain.png")


def test_a_field_kept_once_is_drawn_on_the_last_state_of_the_run(material, tmp_path):
    # Damage and strain were kept twice; the grains and the share of solid once
    damage = np.zeros((material.num_points, 2))
    damage[material.extract("x") == 7, 1] = 1.0
    strain = np.zeros((material.num_points, 2, 6))
    strain[:, 1, 2] = 0.01
    material = material.create_fields(
        {
            "damage": Scalar(damage, "pt"),
            "strain": Order2SymmetricTensor.from_strain_voigt(strain, "pt"),
        }
    ).create_uniform_field("solid", 1.0)

    _, ax = material.plot("grain", deformed=True)
    notes = ax.texts[-1].get_text()
    assert "cracks" in notes and "exaggerated" in notes
    _, ax = material.plot("grain", time=0)
    assert not ax.texts or "cracks" not in ax.texts[-1].get_text()

    material.plot("grain", deformed=True, save=tmp_path / "grain.gif")
    with Image.open(tmp_path / "grain.gif") as movie:
        assert movie.n_frames == 2
        assert movie.convert("RGB").getpixel((1, 1)) == (255, 255, 255)


def test_a_line_at_a_value_that_is_only_reached(material):
    capped = material.create_fields(
        {"temperature": Scalar(np.minimum(material.extract("x"), 4.0), "p")}
    )
    flat = pixels(capped.plot("temperature", boundaries=False, view="z"))
    lined = capped.plot("temperature", boundaries=4.0, view="z")
    assert np.any(pixels(lined) != flat)
    assert "line: temperature = 4" in [t.get_text() for t in lined[1].texts]
    _, ax = capped.plot("temperature", boundaries=5.0)
    assert not [t for t in ax.texts if t.get_text().startswith("line")]
