
import numpy as np
import pytest

from Core.tensor import Tensor, is_grad_enabled

def test_matrix_row_broadcasting():
    x = Tensor(
        [[1., 2., 3.],
         [4., 5., 6.]],
        requires_grad=True
    )
    y = Tensor([10., 20., 30.], requires_grad=True)

    z = x + y
    z.backward(Tensor(np.ones((2, 3))))

    np.testing.assert_array_equal(x.grad.data, np.ones((2, 3)))
    np.testing.assert_array_equal(y.grad.data, [2., 2., 2.])


def test_matrix_column_broadcasting():
    x = Tensor(
        [[1., 2., 3.],
         [4., 5., 6.]],
        requires_grad=True
    )
    y = Tensor([[10.], [20.]], requires_grad=True)

    z = x * y
    z.backward(Tensor(np.ones((2, 3))))

    np.testing.assert_array_equal(
        x.grad.data,
        [[10., 10., 10.],
         [20., 20., 20.]]
    )

    np.testing.assert_array_equal(
        y.grad.data,
        [[6.], [15.]]
    )


def test_multi_dimension_broadcasting():
    x = Tensor(
        np.ones((2, 3, 4)),
        requires_grad=True
    )
    y = Tensor(
        np.ones((1, 3, 1)),
        requires_grad=True
    )

    z = x * y
    z.backward(Tensor(np.ones((2, 3, 4))))

    assert x.grad.data.shape == (2, 3, 4)
    np.testing.assert_array_equal(
        y.grad.data,
        np.full((1, 3, 1), 8.)
    )


def test_scalar_subtraction_gradient():
    x = Tensor([2., 4., 6., 8.], requires_grad=True)
    y = Tensor(3., requires_grad=True)

    z = x - y
    z.backward(Tensor([1., 2., 3., 4.]))

    np.testing.assert_array_equal(
        x.grad.data,
        [1., 2., 3., 4.]
    )
    assert y.grad.data.shape == ()
    assert y.grad.data == -10.


def test_complex_graph():
    x = Tensor(2., requires_grad=True)
    y = Tensor(3., requires_grad=True)

    a = x * y
    b = x ** 2
    c = a + b
    d = c * y

    d.backward()


    assert x.grad.data == 21.
    assert y.grad.data == 16.


def test_deep_graph():
    x = Tensor(1.5, requires_grad=True)

    y = x
    for _ in range(30):
        y = y * 2

    y.backward()

    assert x.grad.data == 2 ** 30


def test_multiple_backward_calls():
    x = Tensor(3., requires_grad=True)

    y = x ** 2
    y.backward()

    assert x.grad.data == 6.

    x.grad = None

    z = x ** 3
    z.backward()

    assert x.grad.data == 27.


def test_no_grad_graph_tracking():
    x = Tensor(3., requires_grad=True)

    with Tensor.no_grad():
        y = x * x

    assert y.requires_grad is False
    assert y.creator is None
    assert x.requires_grad is True


def test_backward_restores_grad_mode_after_error():
    x = Tensor(2., requires_grad=True)
    y = x * x

    assert is_grad_enabled() is True

    y.creator.ctx.saved_tensors = ()

    with pytest.raises(ValueError):
        y.backward()

    assert is_grad_enabled() is True


def test_invalid_broadcasting_shapes():
    x = Tensor(np.ones((2, 3)), requires_grad=True)
    y = Tensor(np.ones((4, 2)), requires_grad=True)

    with pytest.raises(ValueError):
        z = x + y


def test_broadcasting_gradient_shape():
    x = Tensor(
        np.ones((1, 3, 1)),
        requires_grad=True
    )
    y = Tensor(
        np.ones((2, 1, 4)),
        requires_grad=True
    )

    z = x * y
    z.backward(Tensor(np.ones((2, 3, 4))))

    assert x.grad.data.shape == (1, 3, 1)
    assert y.grad.data.shape == (2, 1, 4)

    np.testing.assert_array_equal(
        x.grad.data,
        np.full((1, 3, 1), 8.)
    )

    np.testing.assert_array_equal(
        y.grad.data,
        np.full((2, 1, 4), 3.)
    )


def test_multidimensional_sum():
    x = Tensor(
        [[1., 2.],
         [3., 4.]],
        requires_grad=True
    )

    y = x.sum()
    y.backward()

    np.testing.assert_array_equal(
        x.grad.data,
        np.ones((2, 2))
    )
def test_second_derivative():
    x = Tensor(2.0, requires_grad=True)

    y = x ** 3

    y.backward(create_graph=True)

    first_grad = x.grad

    assert first_grad.data == 12.0
    assert first_grad.requires_grad
    assert first_grad.creator is not None

    x.grad = None

    first_grad.backward()

    assert x.grad.data == 12.0