import torch
import os
import torch.distributed as dist
import torch.multiprocessing as mp
from statistics import mean
from cs336_basics.model import BasicsTransformerLM
from cs336_systems.ddp import FlatDDP
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import cross_entropy
import time



def set_up (rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def naive_ddp_benchmark(rank, world_size):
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


    ddp = FlatDDP(model)
    optimizer = AdamW(ddp.module.parameters())
    data = torch.randint(0, 10000, (2, 257), dtype=torch.long, device="cuda")
    input_x = data[:, :-1]
    target_y = data[:, 1:]


    # Warm up
    for _ in range (5):
        optimizer.zero_grad()
        output = ddp.forward(input_x)
        loss = cross_entropy(output, target_y)
        loss.backward()
        ddp.sync_gradients()
        optimizer.step()


    torch.cuda.synchronize()
    total_time_list = [None] * world_size
    commun_time_list = [None] * world_size
    total_time_start = time.perf_counter()
    commun_list = []
    # Start benchmarking
    for _ in range(10):
        optimizer.zero_grad()
        output = ddp(input_x)
        loss = cross_entropy(output, target_y)
        loss.backward()

        torch.cuda.synchronize()
        start_time = time.perf_counter()
        ddp.sync_gradients()
        torch.cuda.synchronize()
        end_time = time.perf_counter()

        commun_list.append(end_time - start_time)
        optimizer.step()
    torch.cuda.synchronize()
    total_time_end = time.perf_counter()
    total_time = total_time_end - total_time_start
    dist.all_gather_object(total_time_list, total_time)
    dist.all_gather_object(commun_time_list, mean(commun_list))

    if rank == 0:
        print(f"total time is {mean(total_time_list) * 100} ms")
        print(f"communication time is {mean(commun_time_list) * 1000} ms")
        print(f"communication ratio is {mean(commun_time_list) / mean(total_time_list) * 10 * 100} %")
    dist.destroy_process_group()
    

    

if __name__ == "__main__":
    world_size = 2
    # Measure the L size model

    mp.spawn(fn = naive_ddp_benchmark, args = (world_size,), nprocs=world_size, join=True)