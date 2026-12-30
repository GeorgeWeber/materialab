import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pandas.testing import assert_frame_equal

from materialite import Material, Orientation, Scalar, read_from_json, write_to_json


@pytest.fixture
def material():
    num_regions = 10
    rng = np.random.default_rng(12345)
    test_field = rng.random(8**3)
    array_test_field = rng.random((8**3, 3))
    regions = np.arange(num_regions)
    region_field = pd.DataFrame(
        {
            "grain": regions,
            "grain_data": regions * 0.1,
        }
    )
    state = {
        "1.0": {"stress": 1},
        "2.0": {"strain": [1, 2, 3]},
    }
    material = (
        Material(dimensions=[8, 8, 8], origin=[1, 2, 3], spacing=[3, 2, 1])
        .create_voronoi(num_regions=num_regions, label="grain", rng=rng)
        .assign_random_orientations(region_label="grain")
        .create_fields(
            {
                "test": test_field,
                "scalar_test": Scalar(test_field * 100),
                "array_test": list(array_test_field),
            }
        )
        .create_regional_fields("grain", region_field)
    )
    material.state = state
    return material


def test_write_and_read_yields_same_material(tmp_path, material):
    fname = tmp_path / "test.txt"
    write_to_json(material, fname)
    loaded_material = read_from_json(fname)
    columns = [
        "x",
        "y",
        "z",
        "x_id",
        "y_id",
        "z_id",
        "grain",
        "test",
        "array_test",
    ]
    assert_array_equal(loaded_material.dimensions, material.dimensions)
    assert_array_equal(loaded_material.spacing, material.spacing)
    assert_array_equal(loaded_material.sizes, material.sizes)
    assert_frame_equal(
        material.get_fields()[columns], loaded_material.get_fields()[columns]
    )
    assert_allclose(
        material.extract("orientation").rotation_matrix,
        loaded_material.extract("orientation").rotation_matrix,
    )
    assert_allclose(
        material.extract("scalar_test").components,
        loaded_material.extract("scalar_test").components,
    )
    assert_frame_equal(
        loaded_material.extract_regional_field("grain").drop("orientation", axis=1),
        material.extract_regional_field("grain").drop("orientation", axis=1),
    )
    assert loaded_material.state == material.state


def test_compressed_write_and_read_yields_same_material(tmp_path, material):
    fname = tmp_path / "test.txt"
    write_to_json(material, fname, compress=True)
    loaded_material = read_from_json(fname, decompress=True)
    columns = [
        "x",
        "y",
        "z",
        "x_id",
        "y_id",
        "z_id",
        "grain",
        "test",
        "array_test",
    ]
    assert_array_equal(loaded_material.dimensions, material.dimensions)
    assert_array_equal(loaded_material.spacing, material.spacing)
    assert_array_equal(loaded_material.sizes, material.sizes)
    assert_frame_equal(
        material.get_fields()[columns], loaded_material.get_fields()[columns]
    )
    assert_allclose(
        material.extract("orientation").rotation_matrix,
        loaded_material.extract("orientation").rotation_matrix,
    )
    assert_allclose(
        material.extract("scalar_test").components,
        loaded_material.extract("scalar_test").components,
    )
    assert_frame_equal(
        loaded_material.extract_regional_field("grain").drop("orientation", axis=1),
        material.extract_regional_field("grain").drop("orientation", axis=1),
    )
    assert loaded_material.state == material.state


def test_read_and_write_simple_material(tmp_path):
    fname = tmp_path / "test.txt"
    material = Material()
    write_to_json(material, fname)
    loaded_material = read_from_json(fname)
    assert_array_equal(loaded_material.dimensions, material.dimensions)
    assert_array_equal(loaded_material.spacing, material.spacing)
    assert_array_equal(loaded_material.sizes, material.sizes)
    assert_frame_equal(loaded_material.get_fields(), material.get_fields())
    assert not loaded_material.state
    assert not loaded_material._regional_fields


@pytest.mark.parametrize("label", ["state", "metadata", "regional_fields"])
def test_field_with_reserved_label(tmp_path, label):
    fname = tmp_path / "test.txt"
    material = Material(dimensions=[2, 1, 1]).create_fields(
        {label: [3, 4], "grain": [1, 2]}
    )
    material = material.create_regional_fields("grain", {"grain": [1, 2], "a": [5, 6]})
    material.state = {"time": 1.5}
    write_to_json(material, fname)
    loaded_material = read_from_json(fname)
    assert_array_equal(loaded_material.extract(label), [3, 4])
    assert_array_equal(loaded_material.extract("a"), [5, 6])
    assert loaded_material.state == material.state


def test_labels_and_state_keys_can_be_named_data(tmp_path):
    fname = tmp_path / "test.txt"
    material = Material(dimensions=[2, 1, 1]).create_fields(
        {"grain": [1, 2], "data": [0.5, 1.5]}
    )
    write_to_json(material, fname)
    assert_array_equal(read_from_json(fname).extract("data"), [0.5, 1.5])

    material = material.remove_field("data").create_regional_fields(
        "grain", {"grain": [1, 2], "data": [3, 4]}
    )
    material.state = {"data": [1, 2], "units": "MPa"}
    write_to_json(material, fname)
    loaded_material = read_from_json(fname)
    assert_array_equal(loaded_material.extract("data"), [3, 4])
    assert loaded_material.state == material.state


@pytest.mark.parametrize(
    "state",
    [
        {"run": {"data": [1.0, 2.0]}},
        {"data": [1.0, 2.0]},  # the whole state has the shape
        {"run": {"data": "Scalar", "type": "Scalar"}},
        {"run": {"data": [1.0], "type": "Scalar", "dims": "p"}},
        {"runs": [{"data": [1.0]}, {"data": {"data": 2.0}}]},
        {"run": {"data": None}},
        {"fit": {"data": [1.0, 2.0], "source": "tensile test"}},
    ],
)
def test_state_dictionaries_shaped_like_encoded_arrays(tmp_path, state):
    material = Material(dimensions=[2, 2, 2])
    material.state = state
    file = tmp_path / "material.json"

    write_to_json(material, file)

    assert read_from_json(file).state == state
    assert material.state is state  # writing leaves the state alone
    assert "_materialite_plain_dict" not in str(state)


def test_arrays_and_tensors_next_to_plain_data_dictionaries(tmp_path):
    material = Material(dimensions=[2, 2, 2])
    material.state = {
        "run": {"data": np.array([1.0, 2.0])},
        "array": np.array([3.0, 4.0]),
        "scalar": Scalar(5.0),
    }
    file = tmp_path / "material.json"

    write_to_json(material, file)
    state = read_from_json(file).state

    assert state["run"] == {"data": [1.0, 2.0]}
    assert state["array"] == [3.0, 4.0]
    assert isinstance(state["scalar"], Scalar)
    assert_allclose(state["scalar"].components, 5.0)


def test_file_without_marked_dictionaries_is_unchanged(tmp_path):
    # a file as written before: an entry of the encoder's shape is an array
    file = tmp_path / "material.json"
    file.write_text(
        '{"metadata": {"origin": [0, 0, 0], "dimensions": [1, 1, 1], '
        '"spacing": [1, 1, 1]}, "state": {"a": {"data": [1.0, 2.0]}}}'
    )
    assert read_from_json(file).state == {"a": [1.0, 2.0]}


def test_marker_key_is_refused_on_writing(tmp_path):
    material = Material(dimensions=[2, 2, 2])
    material.state = {"run": {"_materialite_plain_dict": 1}}
    with pytest.raises(ValueError, match="_materialite_plain_dict"):
        write_to_json(material, tmp_path / "material.json")


def test_numpy_scalars_in_state(tmp_path):
    residual, tolerance = np.float64(1e-9), 1e-6
    state = {
        "converged": residual < tolerance,  # a NumPy boolean
        "failed": np.bool_(False),
        "steps": np.int64(3),
        "residual": residual,
        "flags": np.array([True, False]),
    }
    material = Material(dimensions=[2, 2, 2])
    material.state = state
    file = tmp_path / "material.json"

    write_to_json(material, file)
    new_state = read_from_json(file).state

    assert new_state["converged"] is True
    assert new_state["failed"] is False
    assert new_state["steps"] == 3
    assert new_state["residual"] == 1e-9
    assert new_state["flags"] == [True, False]


def test_orientation_in_state_keeps_dims(tmp_path):
    fname = tmp_path / "test.txt"
    material = Material(dimensions=[2, 2, 2])
    orientation = Orientation.random(3, rng=np.random.default_rng(1), dims="t")
    material.state = {"orientation": orientation}
    write_to_json(material, fname)
    loaded_orientation = read_from_json(fname).state["orientation"]
    assert loaded_orientation.dims_str == "t"
    assert_array_equal(loaded_orientation.rotation_matrix, orientation.rotation_matrix)
