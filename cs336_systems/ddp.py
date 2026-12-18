import torch 
import torch.distributed as dist
from torch import nn

class FlatDDP(nn.Module):

    def __init__(self, module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param, 0, async_op=False)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


    def sync_gradients(self):
        grad_list = []
        for param in self.module.parameters():
            if param.grad is None:
                continue
            grad_list.append(param.grad)
        flat_tensor = torch._utils._flatten_dense_tensors(grad_list)
        flat_tensor.div_(self.world_size)
        dist.all_reduce(flat_tensor, async_op=False)
        unflat_grad = torch._utils._unflatten_dense_tensors(flat_tensor, grad_list)
        for a, b in zip(grad_list, unflat_grad):
            a.copy_(b)
        
