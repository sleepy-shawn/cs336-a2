import torch
import torch.distributed as dist
from torch.optim import Optimizer
from typing import Type
from typing import Any
from collections.abc import Callable


class OptimizerStateSharding(Optimizer):

    def __init__(self, params, optimizer_cls: Type[Optimizer], **kwargs: Any):
        self.world_size = dist.get_world_size()
        self.optimizer = None
        self.rank = dist.get_rank()
        super().__init__(params, kwargs)
        sharded = []
        for g in self.param_groups:
            group= g.copy()
            group["params"] = group["params"][self.rank:: self.world_size]
            sharded.append(group)
        self.optimizer = optimizer_cls(sharded, **kwargs)

    def step(self, closure: Callable | None = None, **kwargs):
        loss = self.optimizer.step(closure=closure, **kwargs)
        with torch.no_grad():
            for g in self.param_groups:
                for index, p in enumerate(g["params"]):
                        dist.broadcast(p, index % self.world_size, async_op=False)
        return loss
    def add_param_group(self, param_group: dict[str, Any]):
        # Add a parameter group to the sharded optimizer 
        super().add_param_group(param_group)
        if self.optimizer is None:
            return
        group = param_group.copy()
        group["params"] = group["params"][self.rank::self.world_size]
        self.optimizer.add_param_group(group)