
import numpy as np
import pytest

from Core.tensor import Tensor, is_grad_enabled

def test_add():
    x = Tensor(3.0, requires_grad=True)
    y = Tensor(4.0, requires_grad=True)

    z = x + y
    z.backward()

    assert z.data == 7.0
    assert x.grad.data == 1.0
    assert y.grad.data == 1.0


def test_sub():
    x = Tensor(7.0, requires_grad=True)
    y = Tensor(3.0, requires_grad=True)

    z = x - y
    z.backward()

    assert z.data == 4.0
    assert x.grad.data == 1.0
    assert y.grad.data == -1.0


def test_mul():
    x = Tensor(3.0, requires_grad=True)
    y = Tensor(4.0, requires_grad=True)

    z = x * y
    z.backward()

    assert z.data == 12.0
    assert x.grad.data == 4.0
    assert y.grad.data == 3.0


def test_pow():
    x = Tensor(2.0, requires_grad=True)

    y = x ** 3
    y.backward()

    assert y.data == 8.0
    assert x.grad.data == 12.0


def test_neg():
    x = Tensor(5.0, requires_grad=True)

    y = -x
    y.backward()

    assert y.data == -5.0
    assert x.grad.data == -1.0


def test_sum():
    x = Tensor([2.0, 4.0, 6.0], requires_grad=True)

    y = x.sum()
    y.backward()

    assert y.data == 12.0

    np.testing.assert_array_equal(
        x.grad.data,
        np.array([1.0, 1.0, 1.0])
    )


def test_gradient_accumulation():
    x = Tensor(3.0, requires_grad=True)

    y = x * x + x
    y.backward()

    assert y.data == 12.0
    assert x.grad.data == 7.0


def test_gradient_accumulation_multiple_paths():
    x = Tensor(2.0, requires_grad=True)

    a = x * 3
    b = x * 5
    y = a + b

    y.backward()

    assert x.grad.data == 8.0

def test_gradient_reset():
    x = Tensor(3.0, requires_grad=True)

    y = x ** 2
    y.backward()

    assert x.grad.data == 6.0

    x.grad = None

    z = x ** 3
    z.backward()

    assert x.grad.data == 27.0


def test_no_grad():
    x = Tensor(2.0, requires_grad=True)

    with Tensor.no_grad():
        y = x * x

    assert y.requires_grad is False
    assert y.creator is None


def test_no_grad_restores_previous_mode():
    x = Tensor(2.0, requires_grad=True)

    assert is_grad_enabled() is True

    with Tensor.no_grad():
        assert is_grad_enabled() is False

    assert is_grad_enabled() is True

    y = x * 3

    assert y.requires_grad is True
    assert y.creator is not None


def test_create_graph():
    x = Tensor(2.0, requires_grad=True)

    y = x ** 3
    y.backward(create_graph=True)

    assert x.grad is not None
    assert x.grad.requires_grad is True

    first_grad = x.grad
    x.grad = None

    first_grad.backward()

    assert x.grad.data == 12.0

def test_add_broadcasting():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = Tensor(5.0, requires_grad=True)

    z = x + y
    z.backward(Tensor([1.0, 1.0, 1.0]))

    np.testing.assert_array_equal(
        x.grad.data,
        [1.0, 1.0, 1.0]
    )

    assert y.grad.data == 3.0


def test_sub_broadcasting():
    x = Tensor([5.0, 7.0, 9.0], requires_grad=True)
    y = Tensor(2.0, requires_grad=True)

    z = x - y
    z.backward(Tensor([1.0, 1.0, 1.0]))

    np.testing.assert_array_equal(
        x.grad.data,
        [1.0, 1.0, 1.0]
    )

    assert y.grad.data == -3.0


def test_mul_broadcasting():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = Tensor(2.0, requires_grad=True)

    z = x * y
    z.backward(Tensor([1.0, 1.0, 1.0]))

    np.testing.assert_array_equal(
        x.grad.data,
        [2.0, 2.0, 2.0]
    )

    assert y.grad.data == 6.0


def test_matrix_vector_broadcasting():
    x = Tensor(
        [[1.0, 2.0, 3.0],
         [4.0, 5.0, 6.0]],
        requires_grad=True
    )

    y = Tensor(
        [10.0, 20.0, 30.0],
        requires_grad=True
    )

    z = x + y
    z.backward(Tensor(np.ones((2, 3))))

    np.testing.assert_array_equal(
        x.grad.data,
        np.ones((2, 3))
    )

    np.testing.assert_array_equal(
        y.grad.data,
        [2.0, 2.0, 2.0]
    )


def test_broadcasting_singleton_dimension():
    x = Tensor(
        [[1.0, 2.0, 3.0],
         [4.0, 5.0, 6.0]],
        requires_grad=True
    )

    y = Tensor(
        [[10.0, 20.0, 30.0]],
        requires_grad=True
    )

    z = x * y
    z.backward(Tensor(np.ones((2, 3))))

    np.testing.assert_array_equal(
        y.grad.data,
        [[5.0, 7.0, 9.0]]
    )

def test_reverse_operations():
    x = Tensor(3.0, requires_grad=True)

    a = 2 + x
    b = 10 - x
    c = 4 * x

    assert a.data == 5.0
    assert b.data == 7.0
    assert c.data == 12.0

    (a + b + c).backward()

    assert x.grad.data == 4.0

def test_non_scalar_backward():
    x = Tensor([2.0, 3.0, 4.0], requires_grad=True)

    y = x * x
    y.backward(Tensor([1.0, 1.0, 1.0]))

    np.testing.assert_array_equal(
        x.grad.data,
        [4.0, 6.0, 8.0]
    )

def test_retain_graph():
    x = Tensor(2.0, requires_grad=True)

    y = x * x

    y.backward(retain_graph=True)

    assert x.grad.data == 4.0

    y.grad = None
    y.backward()

    assert x.grad.data == 8.0

def test_non_scalar_without_grad():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)

    with pytest.raises(RuntimeError):
        x.backward()


def test_invalid_gradient_shape():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)

    with pytest.raises(ValueError):
        x.backward(Tensor([1.0, 2.0]))
