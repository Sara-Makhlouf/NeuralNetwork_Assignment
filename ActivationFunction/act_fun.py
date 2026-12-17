
from ..Core.function import Function
import numpy as np


class ReLU(Function):

    def forward(self, ctx, x):
        ctx.save_for_backward(x)
        return np.maximum(0, x.data)

    def backward(self, ctx, grad_output):
        (x,) = ctx.saved_tensors
        grad_x = grad_output * (x.data > 0)
        return (grad_x,)



class Sigmoid(Function):

    def forward(self, ctx, x):
        output = 1 / (1 + np.exp(-x.data))
        ctx.output = output
        return output

    def backward(self, ctx, grad_output):
        output = ctx.output
        return (grad_output * output * (1 - output),)


class Tanh(Function):

    def forward(self, ctx, x):
        output = np.tanh(x.data)
        ctx.output = output
        return output

    def backward(self, ctx, grad_output):
        output = ctx.output
        return (grad_output * (1 - output ** 2),)


class Softmax(Function):

    def __init__(self, axis=-1):
        self.axis = axis

    def forward(self, ctx, x):
        shifted = x.data - np.max(
            x.data, axis=self.axis, keepdims=True
        )
        exp_x = np.exp(shifted)
        output = exp_x / np.sum(
            exp_x, axis=self.axis, keepdims=True
        )

        ctx.output = output
        return output

    def backward(self, ctx, grad_output):
        output = ctx.output

        grad_x = output * (
            grad_output -
            np.sum(
                grad_output * output,
                axis=self.axis,
                keepdims=True
            )
        )

        return (grad_x,)
