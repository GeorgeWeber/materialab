import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order2Tensor,
    Order4SymmetricTensor,
    Scalar,
    Vector,
)

rng = np.random.default_rng(0)

TENSORS = [
    (Scalar, ()),
    (Vector, (3,)),
    (Order2Tensor, (3, 3)),
    (Order2SymmetricTensor, (6,)),
    (Order4SymmetricTensor, (6, 6)),
]


def random_tensor(tensor_type, component_shape, shape, dims):
    return tensor_type(rng.random((*shape, *component_shape)), dims)


@pytest.mark.parametrize("tensor_type, component_shape", TENSORS)
def test_stack_and_unstack_are_inverse(tensor_type, component_shape):
    tensor = random_tensor(tensor_type, component_shape, (2, 3, 4), "xyz")
    stacked = tensor.stack("xyz", "p")
    assert type(stacked) is tensor_type
    assert stacked.dims_str == "p"
    assert len(stacked) == 24
    assert_array_equal(stacked.components[5], tensor.components[0, 1, 1])
    unstacked = stacked.unstack("p", "xyz", [2, 3, 4])
    assert unstacked.dims_str == "xyz"
    assert_array_equal(unstacked.components, tensor.components)


def test_stack_follows_the_order_of_a_material():
    material = Material(dimensions=[2, 3, 4])
    x_id = Scalar(material.extract("x_id"), "p")
    grid = x_id.unstack("p", "xyz", material.dimensions)
    assert_array_equal(grid.components[1], 1)
    assert_array_equal(grid.stack("xyz", "p").components, x_id.components)


def test_stack_keeps_other_dimensions():
    tensor = random_tensor(Vector, (3,), (5, 2, 3, 4), "txyz")
    stacked = tensor.stack("xy", "p")
    assert stacked.dims_str == "tpz"
    assert stacked.shape == (5, 6, 4)
    reordered = tensor.stack("zx", "p")
    assert reordered.dims_str == "tpy"
    # p counts z in steps of 2 and x in steps of 1: p = 1 is z = 0, x = 1
    assert_array_equal(reordered.components[1, 1, 2], tensor.components[1, 1, 2, 0])


def test_unstack_a_middle_dimension():
    tensor = random_tensor(Scalar, (), (2, 6, 3), "tps")
    unstacked = tensor.unstack("p", "xy", [2, 3])
    assert unstacked.dims_str == "txys"
    assert_array_equal(unstacked.components[1, 1, 2], tensor.components[1, 5])


@pytest.mark.parametrize("tensor_type, component_shape", TENSORS)
def test_pad(tensor_type, component_shape):
    tensor = random_tensor(tensor_type, component_shape, (2, 3), "xy")
    padded = tensor.pad("y", before=1, after=2)
    assert padded.shape == (2, 6)
    assert_array_equal(padded.components[:, 1:4], tensor.components)
    assert_array_equal(padded.components[:, 0], 0)
    assert_array_equal(padded.components[:, 4:], 0)
    wrapped = tensor.pad("x", after=1, mode="wrap")
    assert wrapped.shape == (3, 3)
    assert_array_equal(wrapped.components[2], tensor.components[0])


def test_pad_rejects_other_modes():
    with pytest.raises(ValueError):
        Scalar([1.0, 2.0]).pad("p", after=1, mode="reflect")


@pytest.mark.parametrize("tensor_type, component_shape", TENSORS)
def test_contract_equals_product_then_sum(tensor_type, component_shape):
    tensor = random_tensor(tensor_type, component_shape, (4, 3), "ps")
    weights = random_tensor(Scalar, (), (4, 3), "ps")
    result = tensor.contract(weights, "s")
    expected = (tensor * weights).sum("s")
    assert type(result) is tensor_type
    assert result.dims_str == "p"
    assert_allclose(result.components, expected.components)


def test_contract_applies_a_matrix_along_a_dimension():
    field = random_tensor(Vector, (3,), (4, 5), "xy")
    matrix = random_tensor(Scalar, (), (2, 4), "ax")
    result = field.contract(matrix, "x")
    assert sorted(result.dims_str) == ["a", "y"]
    assert_allclose(
        result.reorder("ay").components,
        np.einsum("ax, xyj -> ayj", matrix.components, field.components),
    )


def test_contract_checks_its_input():
    vector = random_tensor(Vector, (3,), (4,), "p")
    with pytest.raises(ValueError):
        vector.contract(vector, "p")
    with pytest.raises(ValueError):
        vector.contract(Scalar(np.ones(4)), "s")


def test_conversions_with_three_dimensions():
    full = Order2Tensor(rng.random((2, 3, 4, 3, 3)), "xyz")
    symmetric = full.sym
    assert symmetric.dims_str == "xyz"
    assert_allclose(symmetric.cartesian, (full.components + full.T.components) / 2)
    assert_allclose(
        Order2SymmetricTensor.from_cartesian(symmetric.cartesian, "xyz").components,
        symmetric.components,
    )
    for name in ["stress_voigt", "strain_voigt", "natural"]:
        values = getattr(symmetric, name)
        assert_allclose(
            values[1, 2, 3], getattr(symmetric[1, 2, 3], name), err_msg=name
        )
    stiffness = Order4SymmetricTensor(rng.random((2, 3, 4, 6, 6)), "xyz")
    assert_allclose(stiffness.cartesian[1, 2, 3], stiffness[1, 2, 3].cartesian)
    assert_allclose(stiffness.voigt[1, 2, 3], stiffness[1, 2, 3].voigt)
    assert_allclose(
        Order4SymmetricTensor.from_cartesian(stiffness.cartesian, "xyz").components,
        stiffness.components,
    )
    assert_allclose(
        (stiffness @ symmetric).components[1, 2, 3],
        (stiffness[1, 2, 3] @ symmetric[1, 2, 3]).components,
    )
