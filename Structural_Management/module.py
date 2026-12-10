import numpy as np

from Core.tensor import Tensor, no_grad
from Core.functions import (
    MatMul,
    ReLU as ReLUFunction,
    Sigmoid as SigmoidFunction,
)


class Parameter(Tensor):
    def __init__(self, data):
        super().__init__(data, requires_grad=True)


class Module:
    def __init__(self):
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)

    def __setattr__(self, name, value):
        if isinstance(value, Parameter):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def parameters(self):
        for parameter in self._parameters.values():
            yield parameter
        for module in self._modules.values():
            yield from module.parameters()

    def named_parameters(self, prefix=""):
        for name, parameter in self._parameters.items():
            yield (prefix + name if prefix else name), parameter
        for name, module in self._modules.items():
            subprefix = prefix + name + "." if prefix else name + "."
            yield from module.named_parameters(subprefix)

    def train(self, mode=True):
        self.training = mode
        for module in self._modules.values():
            module.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class ModuleList(Module):
    def __init__(self, modules=None):
        super().__init__()
        object.__setattr__(self, "_items", [])
        if modules is not None:
            for module in modules:
                self.append(module)

    def append(self, module):
        if not isinstance(module, Module):
            raise TypeError("ModuleList only accepts Module instances")
        self._items.append(module)
        index = len(self._items) - 1
        self._modules[str(index)] = module
        return self

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self._items[index]
        return self._items[index]


class Sequential(Module):
    def __init__(self, *args):
        super().__init__()
        modules = args[0] if len(args) == 1 and isinstance(args[0], (list, tuple, ModuleList)) else args
        self.layers = ModuleList(modules)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        limit = 1 / np.sqrt(in_features)
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(np.random.uniform(-limit, limit, (in_features, out_features)))
        if bias:
            self.bias = Parameter(np.zeros(out_features))
        else:
            self.bias = None

    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        result = MatMul()(x, self.weight)
        if self.bias is not None:
            result = result + self.bias
        return result


class ReLU(Module):
    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        return ReLUFunction()(x)


class Sigmoid(Module):
    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        return SigmoidFunction()(x)


class Tanh(Module):
    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        from Core.functions import Tanh as TanhFunction
        return TanhFunction()(x)


class Softmax(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        from Core.functions import Softmax as SoftmaxFunction
        return SoftmaxFunction(dim=self.dim)(x)


class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        if not self.training or self.p == 0:
            return x
        if self.p == 1:
            return Tensor(np.zeros_like(x.data), requires_grad=x.requires_grad)
        mask = (np.random.rand(*x.data.shape) >= self.p) / (1 - self.p)
        from Core.functions import Mul
        return Mul()(x, Tensor(mask))


class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        kh, kw = self.kernel_size
        limit = 1 / np.sqrt(in_channels * kh * kw)
        self.weight = Parameter(np.random.uniform(-limit, limit,
                                                  (out_channels, in_channels, kh, kw)))
        self.bias = Parameter(np.zeros(out_channels)) if bias else None

    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        from Core.functions import Conv2d as ConvFunction
        inputs = (x, self.weight)
        if self.bias is not None:
            inputs += (self.bias,)
        return ConvFunction(
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
        )(*inputs)


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = (stride if isinstance(stride, tuple) else (stride, stride)) if stride else self.kernel_size
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)

    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        n, c, h, w = x.data.shape
        ph, pw = self.padding
        padded = np.pad(x.data, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=-np.inf)
        oh = (h + 2 * ph - self.kernel_size[0]) // self.stride[0] + 1
        ow = (w + 2 * pw - self.kernel_size[1]) // self.stride[1] + 1
        result = np.zeros((n, c, oh, ow))
        for i in range(oh):
            for j in range(ow):
                ih = i * self.stride[0]
                iw = j * self.stride[1]
                patch = padded[:, :, ih:ih + self.kernel_size[0], iw:iw + self.kernel_size[1]]
                result[:, :, i, j] = np.max(patch, axis=(2, 3))
        return Tensor(result, requires_grad=x.requires_grad)


class BatchNorm2d(Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.gamma = Parameter(np.ones(num_features))
        self.beta = Parameter(np.zeros(num_features))
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)

    def forward(self, x):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        if self.training:
            mean = np.mean(x.data, axis=(0, 2, 3), keepdims=True)
            var = np.var(x.data, axis=(0, 2, 3), keepdims=True)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean.reshape(-1)
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var.reshape(-1)
        else:
            mean = self.running_mean.reshape(1, -1, 1, 1)
            var = self.running_var.reshape(1, -1, 1, 1)
        normalized = (x.data - mean) / np.sqrt(var + self.eps)
        gamma = self.gamma.data.reshape(1, -1, 1, 1)
        beta = self.beta.data.reshape(1, -1, 1, 1)
        return Tensor(normalized * gamma + beta,
                      requires_grad=x.requires_grad or self.gamma.requires_grad)


class RNNCell(Module):
    def __init__(self, input_size, hidden_size, bias=True):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        limit = 1 / np.sqrt(hidden_size)
        self.weight_ih = Parameter(np.random.uniform(-limit, limit, (input_size, hidden_size)))
        self.weight_hh = Parameter(np.random.uniform(-limit, limit, (hidden_size, hidden_size)))
        self.bias_ih = Parameter(np.zeros(hidden_size)) if bias else None
        self.bias_hh = Parameter(np.zeros(hidden_size)) if bias else None

    def forward(self, x, h0=None):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        if h0 is None:
            h0 = Tensor(np.zeros((x.data.shape[0], self.hidden_size)))
        elif not isinstance(h0, Tensor):
            h0 = Tensor(h0)
        combined = MatMul()(x, self.weight_ih) + MatMul()(h0, self.weight_hh)
        if self.bias_ih is not None:
            combined = combined + self.bias_ih
        if self.bias_hh is not None:
            combined = combined + self.bias_hh
        from Core.functions import Tanh as TanhFunction
        return TanhFunction()(combined)


class LSTMCell(Module):
    def __init__(self, input_size, hidden_size, bias=True):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        limit = 1 / np.sqrt(hidden_size)
        self.weight_ih = Parameter(np.random.uniform(-limit, limit, (input_size, 4 * hidden_size)))
        self.weight_hh = Parameter(np.random.uniform(-limit, limit, (hidden_size, 4 * hidden_size)))
        self.bias_ih = Parameter(np.zeros(4 * hidden_size)) if bias else None
        self.bias_hh = Parameter(np.zeros(4 * hidden_size)) if bias else None

    def forward(self, x, state=None):
        if not isinstance(x, Tensor):
            x = Tensor(x)
        if state is None:
            h = Tensor(np.zeros((x.data.shape[0], self.hidden_size)))
            c = Tensor(np.zeros((x.data.shape[0], self.hidden_size)))
        else:
            h, c = state
        gates = MatMul()(x, self.weight_ih) + MatMul()(h, self.weight_hh)
        if self.bias_ih is not None:
            gates = gates + self.bias_ih
        if self.bias_hh is not None:
            gates = gates + self.bias_hh
        i, f, g, o = np.split(gates.data, 4, axis=1)
        i_t = Tensor(1 / (1 + np.exp(-np.clip(i, -500, 500))), requires_grad=gates.requires_grad)
        f_t = Tensor(1 / (1 + np.exp(-np.clip(f, -500, 500))), requires_grad=gates.requires_grad)
        g_t = Tensor(np.tanh(g), requires_grad=gates.requires_grad)
        o_t = Tensor(1 / (1 + np.exp(-np.clip(o, -500, 500))), requires_grad=gates.requires_grad)
        c_next = f_t * c + i_t * g_t
        from Core.functions import Tanh as TanhFunction
        h_next = o_t * TanhFunction()(c_next)
        return h_next, c_next


class MSELoss(Module):
    def forward(self, prediction, target):
        if not isinstance(prediction, Tensor):
            prediction = Tensor(prediction)
        if not isinstance(target, Tensor):
            target = Tensor(target, requires_grad=False)
        diff = prediction - target
        return (diff * diff).mean()


class CrossEntropyLoss(Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, target):
        if not isinstance(logits, Tensor):
            logits = Tensor(logits)
        if not isinstance(target, Tensor):
            target = Tensor(target)
        from Core.functions import CrossEntropy
        return CrossEntropy()(logits, target)
