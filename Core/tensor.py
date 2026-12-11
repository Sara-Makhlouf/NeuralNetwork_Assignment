
import numpy as np

from .operations_overloading import Add, Sub, Mul, Pow, Neg


enable_backprop= True


def is_grad_enabled():
    return enable_backprop


class Tensor:

    def __init__(self, data, requires_grad=False):
        self.data = np.array(data)
        self.grad = None
        self.requires_grad = requires_grad
        self.creator = None

    def __add__(self, other):
        return Add()(self, other)

    def __sub__(self, other):
        return Sub()(self, other)

    def __mul__(self, other):
        return Mul()(self, other)

    def __pow__(self, power):
        return Pow()(self, power)

    def __neg__(self):
        return Neg()(self)

    def build_topo_order(self):
        visited = set()
        topo_order = []

        def dfs(tensor):
            if tensor in visited:
                return

            visited.add(tensor)

            if tensor.creator is not None:
                for input_tensor in tensor.creator.inputs:
                    dfs(input_tensor)

            topo_order.append(tensor)

        dfs(self)

        return topo_order

    def backward(self, grad=None, retain_graph=False, create_graph=False):

        if not self.requires_grad:
            raise RuntimeError("This Tensor does not require gradients.")

        if grad is None:
            if self.data.size != 1:
                raise RuntimeError(
                    "grad must be specified for non-scalar tensors."
                )

            grad = Tensor(np.ones_like(self.data))

        elif not isinstance(grad, Tensor):
            grad = Tensor(grad)

        if grad.data.shape != self.data.shape:
            raise ValueError("Gradient shape must match Tensor shape.")

        if self.grad is None:
            self.grad = grad
        else:
            self.grad = self.grad + grad

        topo_order = self.build_topo_order()

        global enable_backprop
        previous_grad_mode = enable_backprop
        enable_backprop= create_graph

        try:
            for tensor in reversed(topo_order):

                if tensor.creator is None:
                    continue

                if tensor.grad is None:
                    continue

                creator = tensor.creator

                input_grads = creator.function.backward(
                    creator.ctx,
                    tensor.grad
                )

                for input_tensor, input_grad in zip(
                    creator.inputs,
                    input_grads
                ):

                    if not input_tensor.requires_grad:
                        continue

                    if input_grad is None:
                        continue

                    if not isinstance(input_grad, Tensor):
                        input_grad = Tensor(input_grad)

                    if input_tensor.grad is None:
                        input_tensor.grad = input_grad
                    else:
                        input_tensor.grad = (
                            input_tensor.grad + input_grad
                        )

        finally:
            enable_backprop= previous_grad_mode

        if not retain_graph and not create_graph:
            for tensor in topo_order:
                if tensor.creator is not None:
                    tensor.creator.ctx.saved_tensors = ()
                    tensor.creator = None
