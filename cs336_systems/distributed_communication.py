import torch
import argparse
import os
import torch.distributed as dist
import torch.multiprocessing as mp
import time
from statistics import mean

def set_up(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def distributed_benchmark(rank, world_size, tensor_size):
    torch.cuda.set_device(rank)
    set_up(rank, world_size)
    data = torch.randn((tensor_size,), dtype=torch.float32, device="cuda")
    rec_list = [None] * world_size
    # Warm up
    for _ in range(5):
        dist.all_reduce(data, async_op=False)
    # Start Benchmarking!
    torch.cuda.synchronize()
    start_time = time.perf_counter()
    dist.all_reduce(data, async_op = False)
    torch.cuda.synchronize()
    end_time = time.perf_counter()
    run_time = (end_time - start_time) * 1000
    # All gather measured time
    dist.all_gather_object(rec_list, run_time)
    if rank == 0:
        run_time = mean(rec_list)
        print(f"runtime is {run_time} ms")
    dist.destroy_process_group()

if __name__== "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-size", type=int, required=True)
    world_size = 4

    args = parser.parse_args()
    tensor_size = args.data_size // 4

    mp.spawn(fn=distributed_benchmark, args=(world_size, tensor_size, ), nprocs=world_size, join=True)


