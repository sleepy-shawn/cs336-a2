import torch
import os
import torch.distributed as dist
import torch.multiprocessing as mp
from statistics import mean
from cs336_basics.model import BasicsTransformerLM
from cs336_systems.optimizer_state_sharding import OptimizerStateSharding
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import cross_entropy
from cs336_systems.fsdp import FSDP
import time


def set_up (rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def fsdp_benchmark(rank, world_size):
    torch.cuda.set_device(rank)
    set_up(rank, world_size)

    # Try XL size model
    model = BasicsTransformerLM(
    vocab_size= 10000,
    context_length= 256,
    d_model = 2560,
    num_layers=32,
    num_heads=32,
    d_ff=10240,
    rope_theta=10000,
    ).to("cuda")

    model = FSDP(model, compute_dtype=torch.bfloat16)
    optimizer = AdamW(model.parameters())

    data = torch.randint(0, 10000, (2, 257), dtype=torch.long, device="cuda")
    input_x = data[:, :-1]
    target_y = data[:, 1:]

    # Warm up
    with torch.cuda.nvtx.range("Warm_up"):
        for _ in range (2):
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(input_x)
            loss = cross_entropy(output, target_y)
            loss.backward()
            model.finish_gradient_synchronization()
            optimizer.step()

    
    # Start benchmarking
    with torch.cuda.nvtx.range("Training step"):
        for _ in range(2):
            optimizer.zero_grad()
            with torch.cuda.nvtx.range("forward"):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                     output = model(input_x)
            loss = cross_entropy(output, target_y)
            with torch.cuda.nvtx.range("backward"):
                loss.backward()
                model.finish_gradient_synchronization()
            with torch.cuda.nvtx.range("optimize"):
                optimizer.step()
 
    dist.destroy_process_group()
    


if __name__ == "__main__":
    world_size = 2
    mp.spawn(fn = fsdp_benchmark, args = (world_size,), nprocs=world_size, join=True)