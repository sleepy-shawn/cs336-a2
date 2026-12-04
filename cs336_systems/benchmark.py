import argparse
import torch
import timeit
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
import statistics
import pandas
import pathlib
import torch.cuda.nvtx as nvtx


if __name__ == "__main__":

    # Initialize a model and a optimizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--num-layers", type = int, required=True)
    parser.add_argument("--head-nums", type = int, required=True)
    parser.add_argument("--vocab-size", type = int, required=True)
    parser.add_argument("--d-model", type = int, required=True)
    parser.add_argument("--context-length", type = int, required=True)
    parser.add_argument("--theta", type = float, required=True)
    parser.add_argument("--d-ff", type = int, required=True)
    parser.add_argument("--mode", required=True)

    args = parser.parse_args()
    vocab_size = args.vocab_size
    head_nums = args.head_nums
    vocab_size = args.vocab_size
    context_length = args.context_length
    num_layers = args.num_layers
    d_model = args.d_model
    d_ff = args.d_ff
    theta = args.theta
    mode = args.mode
    device = "cuda:0"

    test_model = BasicsTransformerLM(vocab_size, context_length, d_model, num_layers,head_nums,d_ff,theta).to(device=device)
    params = test_model.parameters()
    optimizer = AdamW(params)

    # Generate a random batch of data
    batch_size = 4
    data = torch.randint(0, vocab_size, (batch_size, context_length + 1), device=device)
    input_data= data[:, : -1]
    target_data = data[:, 1: ]

    # Warm up
    warmup_steps = 5

    # Benchmarking
    n_steps = 10
    step_times = []
    if mode == "forward_only":
        for _ in range(warmup_steps):
            optimizer.zero_grad()
            output = test_model.forward(input_data)
        torch.cuda.synchronize()
        with nvtx.range("benchmark"):
            for _ in range (n_steps):
                torch.cuda.synchronize()
                t_start = timeit.default_timer()
                with nvtx.range("forward"):
                    output = test_model.forward(input_data)
                torch.cuda.synchronize()
                t_end = timeit.default_timer()
                step_times.append(t_end - t_start)
    elif mode == "forward_and_backward":
        for _ in range(warmup_steps):
            optimizer.zero_grad()
            with nvtx.range("forward"):
                output = test_model.forward(input_data)
            loss = cross_entropy(output, target_data)
            with nvtx.range("backward"):
                loss.backward()
        torch.cuda.synchronize()
        with nvtx.range("benchmark"):
            for _ in range (n_steps):
                optimizer.zero_grad()
                torch.cuda.synchronize()
                t_start = timeit.default_timer()
                with nvtx.range("forward"):
                    output = test_model.forward(input_data)
                loss = cross_entropy(output, target_data)
                with nvtx.range("backward"):
                    loss.backward()
                torch.cuda.synchronize()
                t_end = timeit.default_timer()
                step_times.append(t_end - t_start)
    elif mode == "train":
        for _ in range(warmup_steps):
            optimizer.zero_grad()
            output = test_model.forward(input_data)
            loss = cross_entropy(output, target_data)
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        with nvtx.range("benchmark"):
            for _ in range (n_steps):
                optimizer.zero_grad()
                torch.cuda.synchronize()
                t_start = timeit.default_timer()
                with nvtx.range("forward"):
                    output = test_model.forward(input_data)
                loss = cross_entropy(output, target_data)
                with nvtx.range("backward"):
                    loss.backward()
                with nvtx.range("optimize_step"):
                    optimizer.step()
                torch.cuda.synchronize()
                t_end = timeit.default_timer()
                step_times.append(t_end - t_start)
    mean = statistics.mean(step_times)
    stdev = statistics.stdev(step_times)
    print(f"mode is {mode}, mean time is {mean}, time stdev is {stdev}")
    result_dict = {"mode": mode, "d_model":d_model, "d_ff": d_ff, "num_layers":num_layers, "num_heads" : head_nums, "mean_ms": mean * 1000, "stdev_ms":stdev * 1000}
    data_frame = pandas.DataFrame([result_dict])
    file_path = "nvtx_benchmark_results.csv"
    if pathlib.Path(file_path).exists():
        data_frame.to_csv(file_path, mode = 'a', index = False, header=False)
    else:
        data_frame.to_csv(file_path, mode='a', index=False, header=True)