
import numpy as np
from .operations_overloading import Sum,Add, Sub, Mul, Pow, Neg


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
    def __radd__(self, other):
        return self.__add__(other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __rsub__(self, other):
        return Tensor(other).__sub__(self)
    
    def sum(self):
        return Sum()(self)
    
   #ما فهمتا لان ذكاء
    def sum_to_shape(self, shape):
        """
        Reduce a broadcasted gradient to the original input shape.
        """

        if self.data.shape == shape:
            return self

        grad = self.data

        # Remove extra leading dimensions.
        while grad.ndim > len(shape):
            grad = grad.sum(axis=0)

        # Reduce dimensions that were originally equal to 1.
        for axis, dim in enumerate(shape):
            if dim == 1 and grad.shape[axis] != 1:
                grad = grad.sum(axis=axis, keepdims=True)

        return Tensor(grad.reshape(shape))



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
    
    def release_graph(self, topo_order):
     for t in topo_order:
        if t.creator is not None:
            t.creator.ctx.saved_tensors = ()
            t.creator.inputs = ()
            t.creator = None
    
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

        if self.grad is None or create_graph:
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

                    if input_tensor.grad is None or create_graph:
                        input_tensor.grad = input_grad
                    else:
                        input_tensor.grad = (
                            input_tensor.grad + input_grad
                        )

        finally:
            enable_backprop= previous_grad_mode

        if not retain_graph and not create_graph:
            self.release_graph(topo_order)            

    class no_grad:

      def __enter__(self):
        global enable_backprop
        self.previous = enable_backprop
        enable_backprop = False

      def __exit__(self, exc_type, exc_value, traceback):
        global enable_backprop
        enable_backprop = self.previous