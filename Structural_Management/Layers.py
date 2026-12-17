from .module import Module
from .parameter import Parameter
from ..Core.tensor import Tensor
import numpy as np

class Linear(Module):
    def __init__(self,in_feature ,out_feature):
      super().__init__()       
      self.weight = Parameter(data=np.random.rand(out_feature,in_feature))
      self.bias = Parameter(data=np.random.rand())
    
    def forward(self,x):
     y = x @ self.weight + self.bias
     return y