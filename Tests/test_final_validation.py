
import numpy as np
import pytest

from Core.tensor import Tensor

def test_addition_gradient():
    x = Tensor(3.0, requires_grad=True)
    y = Tensor(4.0, requires_grad=True)

    z = x + y
    z.backward()

    assert x.grad.data == 1.0
    assert y.grad.data == 1.0


def test_subtraction_gradient():
    x = Tensor(5.0, requires_grad=True)
    y = Tensor(2.0, requires_grad=True)

    z = x - y
    z.backward()

    assert x.grad.data == 1.0
    assert y.grad.data == -1.0


def test_multiplication_gradient():
    x = Tensor(3.0, requires_grad=True)
    y = Tensor(4.0, requires_grad=True)

    z = x * y
    z.backward()

    assert x.grad.data == 4.0
    assert y.grad.data == 3.0


def test_power_gradient():
    x = Tensor(2.0, requires_grad=True)

    y = x ** 4
    y.backward()

    assert x.grad.data == 32.0


def test_negation_gradient():
    x = Tensor(5.0, requires_grad=True)

    y = -x
    y.backward()

    assert x.grad.data == -1.0


def test_sum_gradient():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)

    y = x.sum()
    y.backward()

    np.testing.assert_array_equal(
        x.grad.data,
        np.array([1.0, 1.0, 1.0])
    )

def test_shared_computational_graph():
    x = Tensor(2.0, requires_grad=True)

    a = x * x
    b = x + 3
    y = a * b

    y.backward()


    assert x.grad.data == 24.0


def test_non_grad_input():
    x = Tensor(3.0, requires_grad=True)
    y = Tensor(4.0, requires_grad=False)

    z = x * y
    z.backward()

    assert x.grad.data == 4.0
    assert y.grad is None


def test_output_without_grad_tracking():
    x = Tensor(3.0, requires_grad=False)

    y = x * 2

    assert y.requires_grad is False
    assert y.creator is None


def test_retain_graph():
    x = Tensor(3.0, requires_grad=True)

    y = x ** 2

    y.backward(retain_graph=True)

    assert y.creator is not None
    assert x.grad.data == 6.0

    y.grad = None

    y.backward()

    assert x.grad.data == 12.0
    assert y.creator is None


def test_graph_released_after_backward():
    x = Tensor(3.0, requires_grad=True)

    y = x ** 2
    y.backward()

    assert y.creator is None


def test_no_grad_context():
    x = Tensor(3.0, requires_grad=True)

    with Tensor.no_grad():
        y = x * 2

    assert y.data == 6.0
    assert y.requires_grad is False
    assert y.creator is None

    z = x * 2

    assert z.requires_grad is True
    assert z.creator is not None


def test_non_scalar_backward_requires_gradient():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)

    with pytest.raises(RuntimeError):
        x.backward()


def test_gradient_shape_mismatch():
    x = Tensor([1.0, 2.0], requires_grad=True)

    with pytest.raises(ValueError):
        x.backward(Tensor([1.0, 2.0, 3.0]))


def test_backward_without_requires_grad():
    x = Tensor(3.0, requires_grad=False)

    with pytest.raises(RuntimeError):
        x.backward()


def numerical_gradient(f, x, h=1e-5):
    """
    Estimate the derivative using the central difference method.
    """
    return (f(x + h) - f(x - h)) / (2 * h)


def test_numerical_gradient():
    x_value = 1.5
    y_value = 2.0

    x = Tensor(x_value, requires_grad=True)
    y = Tensor(y_value, requires_grad=True)

    output = (x ** 2) * y + y ** 3
    output.backward()

    def f_x(value):
        return value ** 2 * y_value + y_value ** 3

    def f_y(value):
        return x_value ** 2 * value + value ** 3

    numerical_dx = numerical_gradient(f_x, x_value)
    numerical_dy = numerical_gradient(f_y, y_value)

    np.testing.assert_allclose(
        x.grad.data,
        numerical_dx,
        rtol=1e-5,
        atol=1e-5
    )

    np.testing.assert_allclose(
        y.grad.data,
        numerical_dy,
        rtol=1e-5,
        atol=1e-5
    )
