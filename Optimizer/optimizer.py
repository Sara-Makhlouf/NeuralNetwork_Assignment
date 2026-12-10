from Core.tensor import no_grad


class Optimizer:
    def __init__(self, params, lr):
        if callable(params):
            params = params()
        self.params = list(params)
        self.lr = lr

    def zero_grad(self):
        for parameter in self.params:
            parameter.grad = None

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, params, lr=0.1, momentum=0.0):
        super().__init__(params, lr)
        self.momentum = momentum
        self.velocities = [None] * len(self.params)

    def step(self):
        with no_grad():
            for i, parameter in enumerate(self.params):
                if parameter.grad is None:
                    continue
                if self.momentum:
                    if self.velocities[i] is None:
                        self.velocities[i] = parameter.grad.copy()
                    else:
                        self.velocities[i] = (
                            self.momentum * self.velocities[i] + parameter.grad
                        )
                    update = self.velocities[i]
                else:
                    update = parameter.grad
                parameter.data -= self.lr * update
