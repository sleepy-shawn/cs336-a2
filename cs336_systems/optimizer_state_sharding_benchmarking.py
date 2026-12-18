import torch
import os
import torch.distributed as dist
import torch.multiprocessing as mp
from statistics import mean
from cs336_basics.model import BasicsTransformerLM
from cs336_systems.optimizer_state_sharding import OptimizerStateSharding
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import cross_entropy
from cs336_systems.overlap_ddp import OverlapDDP
import time



def set_up (rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def optimizer_state_sharding_benchmark(rank, world_size):
    torch.cuda.set_device(rank)
    set_up(rank, world_size)

    model = BasicsTransformerLM(
    vocab_size= 10000,
    context_length= 256,
    d_model = 1280,
    num_layers=36,
    num_heads=20,
    d_ff=5120,
    rope_theta=10000,
    ).to("cuda")

    model = OverlapDDP(model)
    model_memory = torch.cuda.memory_allocated()
    # optimizer = OptimizerStateSharding(model.parameters(), AdamW)
    optimizer = AdamW(model.parameters())
    optimizer_memory = torch.cuda.memory_allocated() - model_memory
    data = torch.randint(0, 10000, (2, 257), dtype=torch.long, device="cuda")
    input_x = data[:, :-1]
    target_y = data[:, 1:]


    optimizer.zero_grad()
    output = model(input_x)
    loss = cross_entropy(output, target_y)
    loss.backward()
    model.finish_gradient_synchronization()
    m = torch.cuda.memory_allocated()
    optimizer.step()
    adamw_state_memory = torch.cuda.memory_allocated() - m

    # Warm up
    for _ in range (4):
        optimizer.zero_grad()
        output = model(input_x)
        loss = cross_entropy(output, target_y)
        loss.backward()
        model.finish_gradient_synchronization()
        optimizer.step()

    torch.cuda.reset_peak_memory_stats()
    
    torch.cuda.synchronize()
    total_time_start = time.perf_counter()

    # Start benchmarking
    for _ in range(10):
        optimizer.zero_grad()
        output = model(input_x)
        loss = cross_entropy(output, target_y)
        loss.backward()
        model.finish_gradient_synchronization()
        optimizer.step()
    torch.cuda.synchronize()
    total_time_end = time.perf_counter()
    max_memory = torch.cuda.max_memory_allocated()
    total_time_list = [None] * world_size
    max_memory_list = [None] * world_size
    model_memory_list = [None] * world_size
    optimizer_memory_list = [None] * world_size
    adamw_state_memory_list = [None] * world_size
    dist.all_gather_object(total_time_list, total_time_end - total_time_start)
    dist.all_gather_object(max_memory_list, max_memory)
    dist.all_gather_object(model_memory_list, model_memory)
    dist.all_gather_object(optimizer_memory_list, optimizer_memory)
    dist.all_gather_object(adamw_state_memory_list, adamw_state_memory)

    if rank == 0:
        print(f"total time is {mean(total_time_list) * 100} ms, max memory is {max(max_memory_list)/1e9} GB, model memory is {mean(model_memory_list)/1e9}GB, optimizer memory is {mean(optimizer_memory_list)/1e9} GB,adamw state memory is {mean(adamw_state_memory_list)/1e9} GB")
    dist.destroy_process_group()
    

    

if __name__ == "__main__":
    world_size = 2
    # Measure the L size model
    mp.spawn(fn = optimizer_state_sharding_benchmark, args = (world_size,), nprocs=world_size, join=True)