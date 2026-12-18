import torch
import triton
import argparse
from cs336_systems.triton_flash_attention import FlashAttention
from functools import partial
from pytorch_attention_benchmark import pytorch_attention



if __name__ == "__main__":
    # Initialize a model and a optimizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--d-model", type = int, required=True)
    parser.add_argument("--context-length", type = int, required=True)
    parser.add_argument("--precision", required=True, choices=["fp32", "bf16"])

    args = parser.parse_args()
    context_length = args.context_length
    d_model = args.d_model
    if args.precision == "bf16":
        precision = torch.bfloat16
    else:
        precision = torch.float32
    device = "cuda:0"

    Q = torch.randn((1, context_length, d_model), dtype=precision, device=device, requires_grad=True)
    K = torch.randn((1, context_length, d_model), dtype=precision, device=device, requires_grad=True)
    V = torch.randn((1, context_length, d_model), dtype=precision, device=device, requires_grad=True)
    dO = torch.randn((1, context_length, d_model), dtype=precision, device=device)

    # Benchmark forward
    flashAttention = FlashAttention.apply
    flash_forward = partial(flashAttention, Q, K, V,True)
    flash_forward_mean = triton.testing.do_bench(
        flash_forward,
        grad_to_none=[Q,K,V],
        return_mode="mean",
    )
    

    pytorch_forward = partial(pytorch_attention, Q, K, V,True)
    pytorch_forward_mean = triton.testing.do_bench(
        pytorch_forward,
        grad_to_none=[Q,K,V],
        return_mode="mean"
    )

    # Benchmark backward
    O = FlashAttention.apply(Q, K, V, True)
    flash_backward = partial(O.backward, dO, True)
    flash_backward_mean = triton.testing.do_bench(
        flash_backward,
        grad_to_none=[Q,K,V],
        return_mode="mean"
    )

    O = pytorch_attention(Q, K, V, True)
    pytorch_backward = partial(O.backward, dO,True)
    pytorch_backward_mean = triton.testing.do_bench(
        pytorch_backward,
        grad_to_none=[Q,K,V],
        return_mode = "mean"
    )

    # Benchmark forward + backward
    def flash_fw(Q, K, V, is_causal):
        O = FlashAttention.apply(Q, K, V, is_causal)
        O.backward(dO)

    def pytorch_fw(Q, K, V, is_causal):
        O = pytorch_attention(Q, K, V, is_causal)
        O.backward(dO)

    flashFW = partial(flash_fw, Q, K, V, True)
    flashFW_mean = triton.testing.do_bench(
        flashFW,
        grad_to_none=[Q,K,V],
        return_mode = "mean"
    )

    pytorchFW = partial(pytorch_fw, Q, K, V, True)
    pytorchFW_mean = triton.testing.do_bench(
        pytorchFW,
        grad_to_none=[Q,K,V],
        return_mode = "mean"
    )

    print(
        f"flash forward, backward, forward+backward is {flash_forward_mean}, {flash_backward_mean}, {flashFW_mean}"
    )

    print(
        f"pytorch forward, backward, forward+backward is {pytorch_forward_mean}, {pytorch_backward_mean}, {pytorchFW_mean}"
    )


