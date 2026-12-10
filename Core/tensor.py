
import weakref
import numpy as np


_ENABLE_BACKPROP = True


def _sum_to_shape(grad, shape):
    grad = np.asarray(grad, dtype=np.float64)
    if grad.shape == shape:
        return grad

    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)

    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)

    if grad.shape != shape:
        grad = np.reshape(grad, shape)
    return grad


def is_grad_enabled():
    return _ENABLE_BACKPROP


class no_grad:
    def __enter__(self):
        global _ENABLE_BACKPROP
        self.previous = _ENABLE_BACKPROP
        _ENABLE_BACKPROP = False
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        global _ENABLE_BACKPROP
        _ENABLE_BACKPROP = self.previous
        return False


class enable_grad(no_grad):
    def __enter__(self):
        global _ENABLE_BACKPROP
        self.previous = _ENABLE_BACKPROP
        _ENABLE_BACKPROP = True
        return self


class Tensor:
    def __init__(self, data, creator=None, requires_grad=False):
        array = np.asarray(data, dtype=np.float64)
        if array.dtype.kind not in "biufc":
            array = array.astype(np.float64)
        self.data = array
        self.grad = None
        self.requires_grad = bool(requires_grad)
        if isinstance(creator, weakref.ReferenceType):
            self._creator_owner = creator()
            self._creator = creator
        else:
            self._creator_owner = creator
            self._creator = weakref.ref(creator) if creator is not None else None

    @property
    def creator(self):
        if isinstance(self._creator, weakref.ReferenceType):
            creator = self._creator_owner
            if creator is None:
                creator = self._creator()
            return creator
        return self._creator_owner if hasattr(self, "_creator_owner") else self._creator

    @creator.setter
    def creator(self, value):
        self._creator_owner = value
        self._creator = weakref.ref(value) if value is not None else None

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    def _require_grad(self):
        return self.requires_grad or is_grad_enabled()

    def zero_grad(self):
        self.grad = None

    def detach(self):
        return Tensor(self.data.copy(), requires_grad=False)

    def item(self):
        return self.data.item()

    def numpy(self):
        return self.data.copy()

    def __add__(self, other):
        from .functions import Add
        return Add()(self, other)

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        from .functions import Sub
        return Sub()(self, other)

    def __rsub__(self, other):
        from .functions import Sub
        return Sub()(other, self)

    def __mul__(self, other):
        from .functions import Mul
        return Mul()(self, other)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        from .functions import Div
        return Div()(self, other)

    def __rtruediv__(self, other):
        from .functions import Div
        return Div()(other, self)

    def __pow__(self, power):
        from .functions import Pow
        return Pow(power)(self)

    def __neg__(self):
        from .functions import Neg
        return Neg()(self)

    def __matmul__(self, other):
        from .functions import MatMul
        return MatMul()(self, other)

    def sum(self, axis=None, keepdims=False):
        from .functions import Sum
        return Sum(axis=axis, keepdims=keepdims)(self)

    def mean(self, axis=None, keepdims=False):
        return self.sum(axis=axis, keepdims=keepdims) / np.asarray(
            self.data.size if axis is None else
            (self.data.shape[axis] if isinstance(axis, int) else
             np.prod([self.data.shape[i] for i in axis])), dtype=np.float64
        )

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        from .functions import Reshape
        return Reshape(shape)(self)

    def view(self, *shape):
        return self.reshape(*shape)

    def transpose(self, *axes):
        from .functions import Transpose
        if len(axes) == 0:
            axes = tuple(reversed(range(self.ndim)))
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        return Transpose(axes)(self)

    def exp(self):
        from .functions import Exp
        return Exp()(self)

    def backward(self, grad=None, retain_graph=False, create_graph=False):
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("backward() needs a grad for tensors with multiple elements")
            grad = np.ones_like(self.data)
        grad = np.asarray(grad, dtype=np.float64)

        topo = []
        visited = set()

        def build(tensor):
            if id(tensor) in visited:
                return
            visited.add(id(tensor))
            creator = tensor.creator
            if creator is not None:
                for input_tensor in creator.inputs:
                    build(input_tensor)
            topo.append(tensor)

        build(self)

        self.grad = (np.zeros_like(self.data) if self.grad is None else self.grad) + grad
        for tensor in reversed(topo):
            if tensor is self:
                tensor_grad = tensor.grad
            else:
                tensor_grad = tensor.grad
            creator = tensor.creator
            if creator is None or tensor_grad is None:
                continue
            grads = creator.backward(tensor_grad)
            if not isinstance(grads, (tuple, list)):
                grads = (grads,)
            for input_tensor, input_grad in zip(creator.inputs, grads):
                if input_grad is None:
                    continue
                input_grad = np.asarray(input_grad, dtype=np.float64)
                if input_grad.shape != input_tensor.data.shape:
                    input_grad = _sum_to_shape(input_grad, input_tensor.data.shape)
                if input_tensor.grad is None:
                    input_tensor.grad = np.zeros_like(input_tensor.data)
                input_tensor.grad = input_tensor.grad + input_grad

        if not retain_graph:
            for tensor in topo:
                tensor._creator = None
                tensor._creator_owner = None