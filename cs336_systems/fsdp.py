import torch
from torch import nn
import torch.distributed as dist
from cs336_basics.model import Linear
from cs336_basics.model import Embedding
from cs336_basics.model import RMSNorm
from functools import partial

class FSDP(nn.Module):

    def __init__(self, module: nn.Module, compute_dtype : torch.dtype | None = None):

        super().__init__()
        self.module = module
        self.compute_dtype = compute_dtype
        # Reduce-scatter handle
        self.scatter_handles = []
        # Gather weights handle
        self.gather_handles = {}
        # Gather weights bufffer
        self.full_weights_buffer = {}
        # Master weight storage
        self.master_weight = {}

        # Record is first forward
        self.is_first_forward = True
        self.execute_order = []

        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()

        with torch.no_grad():
            for m in self.module.modules():
                if isinstance(m, (Linear, Embedding)):
                    # Divide the parameter
                    m.weight = nn.Parameter(torch.chunk(m.weight, self.world_size, dim=0)[self.rank].clone(), m.weight.requires_grad)
                    # Register hook
                    m.register_forward_pre_hook(self.params_prefetch_hook)
                    m.register_forward_hook(self.params_release_after_forward)
                    m.register_full_backward_pre_hook(self.params_gather_before_backward)
                    m.register_full_backward_hook(self.params_release_after_backward)
                    
                elif isinstance(m, RMSNorm) and m.weight.requires_grad:
                    m.weight.register_post_accumulate_grad_hook(self.norm_grad_all_reduce_hook)

    @torch.no_grad()
    # All gather weights in time for the forward pass
    def params_prefetch_hook(self, module, input):
        if self.is_first_forward:
            self.execute_order.append(module)
            
        # Ensure current layer's weight available 
        # If not yet finished prefetch
        if self.gather_handles.get(module) is not None:
            self.gather_handles[module].wait()
            self.gather_handles.pop(module)
        # If not yet prefetch
        if self.full_weights_buffer.get(module) is None:
            weight_shape = (module.weight.shape[0] * self.world_size, module.weight.shape[1])
            self.full_weights_buffer[module] = torch.empty(weight_shape, dtype = self.compute_dtype, device = module.weight.device)
            dist.all_gather_into_tensor(self.full_weights_buffer[module], module.weight.to(self.compute_dtype), async_op=False)

        # If finished gather weight 
        self.master_weight[module] = module.weight # Save mater weight!
        module.weight = nn.Parameter(self.full_weights_buffer[module], requires_grad=module.weight.requires_grad) # Replace with the new full weight
        if module.weight.requires_grad:
            gsc_hook = partial(self.grad_reduce_scatter_hook, master_param = self.master_weight[module])
            module.weight.register_post_accumulate_grad_hook(gsc_hook)

        # Ensure the next layer's prefetch if possible
        if not self.is_first_forward:
            i = self.execute_order.index(module)
            if i != len(self.execute_order) - 1:
                next_module = self.execute_order[i+1]
                next_weight_shape = (next_module.weight.shape[0] * self.world_size, next_module.weight.shape[1])
                self.full_weights_buffer[next_module] = torch.empty(next_weight_shape, dtype=self.compute_dtype, device=next_module.weight.device)
                handle = dist.all_gather_into_tensor(self.full_weights_buffer[next_module], next_module.weight.to(self.compute_dtype), async_op=True)
                self.gather_handles[next_module] = handle
        return None

    @torch.no_grad()
    def params_gather_before_backward(self, module, grad_ouput):
        weight_shape = (module.weight.shape[0] * self.world_size, module.weight.shape[1])
        self.full_weights_buffer[module] = torch.empty(weight_shape, dtype = self.compute_dtype, device = module.weight.device)
        dist.all_gather_into_tensor(self.full_weights_buffer[module], module.weight.to(self.compute_dtype), async_op=False)
        return None

    def params_release_after_backward(self, module, grad_output, grad_input):
        self.full_weights_buffer.pop(module)
        return None

    def params_release_after_forward(self, module, grad_input, grad_output):
        module.weight = self.master_weight[module]
        self.full_weights_buffer[module].untyped_storage().resize_(0)
        self.master_weight.pop(module)
        self.full_weights_buffer.pop(module)
        return None

    def pack_hook(self, x: torch.Tensor):
        tensor_storage = x.untyped_storage().data_ptr()
        for key, value in self.full_weights_buffer.items():
            if tensor_storage == value.untyped_storage().data_ptr():
                return (key, x.shape, x.stride(), x.storage_offset())
        # If is activations
        return x.detach()

    def unpack_hook(self, packed_data):
        if isinstance(packed_data, tuple):
            module, shape, stride, storage_offset = packed_data
            x = torch.as_strided(self.full_weights_buffer[module], shape, stride, storage_offset)
            return x
        else:
            return packed_data

    @torch.no_grad()
    def grad_reduce_scatter_hook(self, param, master_param):
        # param shape: full weight
        shape = (param.shape[0] // self.world_size, param.shape[1])
        output = torch.empty(shape, dtype = param.dtype, device=param.device)
        param.grad.div_(self.world_size)
        handle = dist.reduce_scatter_tensor(output, param.grad, async_op=True)
        self.scatter_handles.append((handle, output, master_param))
        param.grad = None

    @torch.no_grad()
    def norm_grad_all_reduce_hook(self, param):
        # param shape: full weight
        param.grad.div_(self.world_size)
        handle = dist.all_reduce(param.grad, async_op=True)
        self.scatter_handles.append((handle, None, None))
        

    def finish_gradient_synchronization(self):
        # Wait for asychronous communication to be finished on the GPU
        for handle, output, master_param in self.scatter_handles:
            handle.wait()
            if output is not None:
                if master_param.grad is None:
                    master_param.grad = output.to(master_param.dtype)
                else:
                    master_param.grad.add_(output.to(master_param.dtype))
        self.scatter_handles.clear()

    def forward(self, *inputs, **kwargs):
        with torch.autograd.graph.saved_tensors_hooks(self.pack_hook, self.unpack_hook):
            result = self.module(*inputs, **kwargs)
        self.is_first_forward = False
        return result
    

        