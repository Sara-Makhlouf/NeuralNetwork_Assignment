
from abc import ABC

from .tensor import Tensor


class Function(ABC):

    def __init__(self):
        self.inputs = ()

    def __call__(self, *inputs):

        inputs = tuple(
            x if isinstance(x, Tensor) else Tensor(x)
            for x in inputs
        )

        self.inputs = inputs

        output_data = self.forward(
            *(x.data for x in inputs)
        )

        output = Tensor(
            data=output_data,
        )

        return output