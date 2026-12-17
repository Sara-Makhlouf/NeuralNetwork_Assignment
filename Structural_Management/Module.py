from .parameter import Parameter
class Module:

    def __init__(self):
        self._params = {}
        self._modules = {}
    
    def __setattr__(self, name, value):
         if isinstance(value,Parameter):
             self._params[name] = value
             
         elif isinstance(value,Module):
          self._modules[name]=value
         object.__setattr__(self, name, value)
    
    def parameters(self):
     for param in self._params.values():
        yield param

     for module in self._modules.values():
        yield from module.parameters()

    def train(self):
     self.training = True

     for module in self._modules.values():
        module.train()    
        