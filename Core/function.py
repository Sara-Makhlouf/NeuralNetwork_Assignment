from abc import ABC, abstractmethod
from .tensor import Tensor

class Function(ABC):

    def __init__(self):
        super().__init__()

    def __call__(self, *inputs):
        inputs = tuple(
            x if isinstance(x, Tensor) else Tensor(x)
            for x in inputs
        )

        ctx = Context()

        requires_grad = any(
            x.requires_grad for x in inputs
        )

        outputs = self.forward(ctx, *inputs)

        output = Tensor(
            outputs,
            requires_grad=requires_grad
        )

        output.creator = FunctionContext(
            function=self,
            inputs=inputs,
            ctx=ctx
        )

        return output

    
    @abstractmethod
    def forward(self, ctx, *inputs):
        pass

    @abstractmethod
    def backward(self, ctx, grad_output):
        pass


class Context:

    def __init__(self):
        self.saved_tensors = ()    
    def save_for_backward(self,*inputs):
       self.saved_tensors = inputs    

class FunctionContext:

    def __init__(self, function, inputs, ctx):
        self.function = function
        self.inputs = inputs
        self.ctx = ctx       