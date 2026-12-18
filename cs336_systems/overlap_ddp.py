import torch
import torch.distributed as dist
from torch import nn

class OverlapDDP(nn.Module):

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.handles = []
        self.world_size = dist.get_world_size()
        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param, 0, async_op=False)
                if param.requires_grad == True:
                    param.register_post_accumulate_grad_hook(self.hook)


    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def hook(self, param):

        # Asychronous, return immediately after each call and wait on results at the end
        handle = dist.all_reduce(param.grad.div_(self.world_size),async_op=True)
        self.handles.append(handle)


    def finish_gradient_synchronization(self):
        for handle in self.handles:
            handle.wait()
        self.handles.clear()