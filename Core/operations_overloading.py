from .function import Function

class Add(Function):
   
   def forward(self, ctx, *inputs):
     
     x, y = inputs
     z = x.data+y.data
     return z

   def backward(self, ctx, grad_output):
     
      return grad_output,grad_output

class Sub(Function):   
   
   def forward(self, ctx, *inputs):
      x, y = inputs 
      z=x.data - y.data 
      return z

   def backward(self, ctx, grad_output):
       return grad_output,-grad_output

class Mul(Function):
   
   def forward(self, ctx, *inputs):
     x,y = inputs
     ctx.save_for_backward(x,y)
     z = x.data * y.data
     return z

   def backward(self, ctx, grad_output):
        x ,y= ctx.save_tensors()
        new_gradx = grad_output*y.data
        new_grady = grad_output*x.data
        return new_gradx,new_grady

class Pow(Function):
    
    def forward(self, ctx, *inputs):
        x, power = inputs
        ctx.save_for_backward(x)
        ctx.power = power.data.item()
        return x.data ** ctx.power

    def backward(self, ctx, grad_output):
        (x,) = ctx.saved_tensors
        power = ctx.power

        grad_x = grad_output * power * (x.data ** (power - 1))

        return grad_x, None


class Neg(Function):
   
    def forward(self, ctx, *inputs):
        (x,) = inputs
        return -x.data

    def backward(self, ctx, grad_output):
        return -grad_output   