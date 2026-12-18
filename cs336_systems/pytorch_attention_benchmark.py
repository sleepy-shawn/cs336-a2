import torch
import argparse
from einops import einsum
import math
from cs336_basics.nn_utils import softmax
import timeit
import statistics


def pytorch_attention(q, k, v, is_causal = False):
    d_model = q.shape[-1]
    atten_scores = einsum(q, k, "... query dk, ... key dk -> ... query key") / math.sqrt(d_model)
    if is_causal:
        mask = torch.ones(atten_scores.shape[-2:], dtype=bool, device=atten_scores.device)
        mask = torch.triu(mask, diagonal=1)
        atten_scores = torch.where(mask, atten_scores -1e6, atten_scores)
    atten_weights = softmax(atten_scores, -1)
    return einsum(atten_weights, v, "... query key, ... key value -> ... query value")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--d-model", type=int, required=True)
    parser.add_argument("--sequence-length", type=int, required=True)

    compiled_attention = torch.compile(pytorch_attention)

    args = parser.parse_args()
    seq_len = args.sequence_length
    d_model = args.d_model

    batch_size = 8
    steps = 100
    device = "cuda:0"

    shape = (batch_size, seq_len, d_model)

    # Forward
    q = torch.randn(shape, device=device, requires_grad=True)
    k = torch.randn(shape, device=device, requires_grad=True)
    v = torch.randn(shape, device=device, requires_grad=True)

    # Warm up
    with torch.no_grad():
        for _ in range(10):
            output = compiled_attention(q, k, v)   

        # Timing
        torch.cuda.synchronize()
        start_time = timeit.default_timer()
        for _ in range(100):
            output = compiled_attention(q, k, v)
        torch.cuda.synchronize()
        end_time = timeit.default_timer()
        time_per_step = end_time - start_time
        print(f"forward_time per step is {time_per_step * 10} ms")


    # Before backward memory values
    output = compiled_attention(q, k, v)
    memory = torch.cuda.memory_allocated() / 1024**2
    print(f"memory use before the backward starts is {memory} MB")
    output.sum().backward()


    # Backward
    # Warm up
    for _ in range(100):
        q.grad = k.grad = v.grad = None
        output = compiled_attention(q, k, v)   
        output.sum().backward()

    time_list = []
    for _ in range(100):
        q.grad = k.grad = v.grad = None
        output = compiled_attention(q, k, v) 
        loss = output.sum()
        torch.cuda.synchronize()
        start_time = timeit.default_timer()
        loss.backward()
        torch.cuda.synchronize()
        end_time = timeit.default_timer()
        time_per_step = end_time - start_time
        time_list.append(time_per_step)
    backward_time_per_step = statistics.mean(time_list) * 1000
    print(f"backward_time per step is {backward_time_per_step} ms")

    
