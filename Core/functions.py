
from abc import ABC
import weakref
import numpy as np

from .tensor import Tensor, is_grad_enabled


def _sum_to_shape(grad, shape):
    grad = np.asarray(grad, dtype=np.float64)
    if grad.shape == shape:
        return grad
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if grad.ndim > axis and grad.shape[axis] == 1 and size != 1:
            pass
    for axis in range(len(shape)):
        if shape[axis] == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    for axis in range(grad.ndim - len(shape), -1, -1):
        if axis < 0:
            break
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    if grad.shape != shape:
        try:
            grad = np.reshape(grad, shape)
        except ValueError:
            grad = np.broadcast_to(grad, shape).copy()
    return grad


class Function(ABC):
    def __init__(self):
        self.inputs = ()

    def __call__(self, *inputs):
        converted = tuple(x if isinstance(x, Tensor) else Tensor(x) for x in inputs)
        track = is_grad_enabled() and any(
            x.requires_grad or getattr(x, "creator", None) is not None for x in converted
        )
        self.inputs = tuple(converted) if track else ()
        output_data = self.forward(*(x.data for x in converted))
        if isinstance(output_data, tuple):
            outputs = tuple(
                Tensor(value, creator=weakref.ref(self) if track else None,
                       requires_grad=track)
                for value in output_data
            )
            for output in outputs:
                output._creator = weakref.ref(self) if track else None
                output.requires_grad = track
            return outputs
        output = Tensor(
            output_data,
            creator=weakref.ref(self) if track else None,
            requires_grad=track,
        )
        return output

    def forward(self, *inputs):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError


class Add(Function):
    def forward(self, a, b):
        return np.add(a, b)
    def backward(self, grad):
        return grad, grad


class Sub(Function):
    def forward(self, a, b):
        return np.subtract(a, b)
    def backward(self, grad):
        return grad, -grad


class Mul(Function):
    def forward(self, a, b):
        return np.multiply(a, b)
    def backward(self, grad):
        a, b = self.inputs
        return grad * b.data, grad * a.data


class Div(Function):
    def forward(self, a, b):
        return np.divide(a, b)
    def backward(self, grad):
        a, b = self.inputs
        return grad / b.data, -grad * a.data / (b.data ** 2)


class Pow(Function):
    def __init__(self, power):
        super().__init__()
        self.power = power
    def forward(self, x):
        return np.power(x, self.power)
    def backward(self, grad):
        x = self.inputs[0]
        return grad * self.power * np.power(x.data, self.power - 1)


class Neg(Function):
    def forward(self, x):
        return -x
    def backward(self, grad):
        return -grad


class MatMul(Function):
    def forward(self, a, b):
        return np.matmul(a, b)
    def backward(self, grad):
        a, b = self.inputs
        return np.matmul(grad, b.data.T), np.matmul(a.data.T, grad)


class Sum(Function):
    def __init__(self, axis=None, keepdims=False):
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims
    def forward(self, x):
        return np.sum(x, axis=self.axis, keepdims=self.keepdims)
    def backward(self, grad):
        x = self.inputs[0]
        grad = np.asarray(grad)
        if not self.keepdims and self.axis is not None:
            axes = (self.axis,) if isinstance(self.axis, int) else tuple(self.axis)
            grad = np.expand_dims(grad, axis=axes[0] if len(axes) else 0)
            for axis in axes[1:] if len(axes) > 1 else []:
                grad = np.expand_dims(grad, axis=axis)
        return np.broadcast_to(grad, x.data.shape)


class Reshape(Function):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape
    def forward(self, x):
        return x.reshape(self.shape)
    def backward(self, grad):
        return np.asarray(grad).reshape(self.inputs[0].data.shape)


class Transpose(Function):
    def __init__(self, axes):
        super().__init__()
        self.axes = axes
    def forward(self, x):
        return x.transpose(self.axes)
    def backward(self, grad):
        inverse = np.argsort(self.axes)
        return np.asarray(grad).transpose(inverse)


class Exp(Function):
    def forward(self, x):
        return np.exp(np.clip(x, -700, 700))
    def backward(self, grad):
        return grad * self.forward(self.inputs[0].data)


class Log(Function):
    def forward(self, x):
        return np.log(x)
    def backward(self, grad):
        x = self.inputs[0]
        return grad / x.data


class Sin(Function):
    def forward(self, x):
        return np.sin(x)
    def backward(self, grad):
        x = self.inputs[0]
        return grad * np.cos(x.data)


class ReLU(Function):
    def forward(self, x):
        return np.maximum(x, 0)
    def backward(self, grad):
        x = self.inputs[0]
        return grad * (x.data > 0)


class Sigmoid(Function):
    def forward(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    def backward(self, grad):
        y = self.forward(self.inputs[0].data)
        return grad * y * (1 - y)


class Tanh(Function):
    def forward(self, x):
        return np.tanh(x)
    def backward(self, grad):
        y = self.forward(self.inputs[0].data)
        return grad * (1 - y * y)


class Softmax(Function):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        shifted = x - np.max(x, axis=self.dim, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / np.sum(exp_values, axis=self.dim, keepdims=True)

    def backward(self, grad):
        y = self.forward(self.inputs[0].data)
        dot = np.sum(grad * y, axis=self.dim, keepdims=True)
        return y * (grad - dot)


class CrossEntropy(Function):
    def forward(self, logits, target):
        target = np.asarray(target, dtype=np.int64).reshape(-1)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        rows = np.arange(logits.shape[0])
        return -np.mean(log_probs[rows, target])

    def backward(self, grad):
        logits, target = self.inputs
        target_data = target.data.astype(np.int64).reshape(-1)
        shifted = logits.data - np.max(logits.data, axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= np.sum(probabilities, axis=1, keepdims=True)
        result = probabilities.copy()
        result[np.arange(logits.data.shape[0]), target_data] -= 1
        result /= logits.data.shape[0]
        return grad * result, None


class Conv2d(Function):
    def __init__(self, kernel_size, stride=(1, 1), padding=(0, 0)):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x, weight, bias=None):
        n, c, h, w = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        padded = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
        oh = (h + 2 * ph - kh) // sh + 1
        ow = (w + 2 * pw - kw) // sw + 1
        result = np.zeros((n, weight.shape[0], oh, ow))
        for i in range(oh):
            for j in range(ow):
                ih, iw = i * sh, j * sw
                patch = padded[:, :, ih:ih + kh, iw:iw + kw]
                result[:, :, i, j] = np.einsum("nchw,ochw->no", patch, weight)
        if bias is not None:
            result += np.asarray(bias).reshape(1, -1, 1, 1)
        return result

    def backward(self, grad):
        x, weight = self.inputs[:2]
        bias = self.inputs[2] if len(self.inputs) > 2 else None
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        padded = np.pad(x.data, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
        dx_padded = np.zeros_like(padded)
        dw = np.zeros_like(weight.data)
        db = np.sum(grad, axis=(0, 2, 3)) if bias is not None else None
        oh, ow = grad.shape[2], grad.shape[3]
        for i in range(oh):
            for j in range(ow):
                ih, iw = i * sh, j * sw
                patch = padded[:, :, ih:ih + kh, iw:iw + kw]
                dw += np.einsum("no,nchw->ochw", grad[:, :, i, j], patch)
                dx_padded[:, :, ih:ih + kh, iw:iw + kw] += np.einsum(
                    "no,ochw->nchw", grad[:, :, i, j], weight.data
                )
        dx = dx_padded
        if ph:
            dx = dx[:, :, ph:-ph]
        else:
            dx = dx[:, :, :, :]
        if pw:
            dx = dx[:, :, :, pw:-pw]
        grads = [dx, dw]
        if bias is not None:
            grads.append(db)
        return tuple(grads)