class Module:
    def __init__(self,w,b,data):
        self.w =w
        self.b = b
        self.data = data

    def __setattr__(self, m, p,name):
        self.params = [m.name,p.name]
    def parameters(self):
         yield from object.parameters()
         