
from .function import Function
import numpy as np

class Add(Function):
    def forward(self, ctx, *inputs):
        x, y = inputs
        ctx.save_for_backward(x, y)
        return x.data + y.data

    def backward(self, ctx, grad_output):
        x, y = ctx.saved_tensors

        grad_x = grad_output.sum_to_shape(x.data.shape)
        grad_y = grad_output.sum_to_shape(y.data.shape)

        return grad_x, grad_y



class Sub(Function):

    def forward(self, ctx, *inputs):
        x, y = inputs

        ctx.save_for_backward(x, y)

        return x.data - y.data

    def backward(self, ctx, grad_output):
        x, y = ctx.saved_tensors

        grad_x = grad_output.sum_to_shape(x.data.shape)
        grad_y = (-grad_output).sum_to_shape(y.data.shape)

        return grad_x, grad_y

class Mul(Function):

    def forward(self, ctx, *inputs):
        x, y = inputs
        ctx.save_for_backward(x, y)
        return x.data * y.data

    def backward(self, ctx, grad_output):
     x, y = ctx.saved_tensors

     grad_x = (grad_output * y).sum_to_shape(x.data.shape)
     grad_y = (grad_output * x).sum_to_shape(y.data.shape)

     return grad_x, grad_y


class Pow(Function):

    def forward(self, ctx, *inputs):
        x, power = inputs
        ctx.save_for_backward(x)
        ctx.power = power.data.item()

        return x.data ** ctx.power

    def backward(self, ctx, grad_output):
        (x,) = ctx.saved_tensors
        power = ctx.power

        grad_x = grad_output * power * (x ** (power - 1))

        return grad_x, None


class Neg(Function):

    def forward(self, ctx, *inputs):
        (x,) = inputs
        return -x.data

    def backward(self, ctx, grad_output):
        return (-grad_output,)

class Sum(Function):
    def forward(self, ctx, *inputs):
        (x,) = inputs
        ctx.input_shape = x.data.shape
        return np.sum(x.data)

    def backward(self, ctx, grad_output):
        from .tensor import Tensor

        ones = Tensor(np.ones(ctx.input_shape))
        return (grad_output * ones,)



class MatMul(Function):

    def forward(self, ctx, x, y):
        ctx.save_for_backward(x, y)

        return x.data @ y.data

    def backward(self, ctx, grad_output):
        x, y = ctx.saved_tensors

        grad_x = grad_output @ y.data.T
        grad_y = x.data.T @ grad_output

        return grad_x, grad_y
