
import numpy as np


class Tensor:

    def __init__(self, data, creator=None):

        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None
        self.creator = creator

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    def zero_grad(self):
        self.grad = None

    def detach(self):
        return Tensor(self.data.copy())

    def item(self):
        return self.data.item()

    def numpy(self):
        return self.data.copy()