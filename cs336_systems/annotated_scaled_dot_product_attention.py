import torch.cuda.nvtx as nvtx
from jaxtyping import Bool, Float, Int
from torch import Tensor
import torch
from einops import einsum
import math
from cs336_basics.nn_utils import softmax


@nvtx.range("scaled dot product attention")
def annotated_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys    d_k"],
    V: Float[Tensor, " ... keys    d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    d_k = K.shape[-1]

    with nvtx.range("compute attention scores"):
        attention_scores = einsum(Q, K, "... query dk, ... key dk -> ... query key") / math.sqrt(d_k)
        if mask is not None:
            attention_scores = torch.where(mask, attention_scores, float("-inf"))
    with nvtx.range("compute softmax"):
        attention_weights = softmax(attention_scores, -1)
    with nvtx.range("final matmul"):
        result = einsum(attention_weights, V, "... query key, ... key dv -> ... query dv")
    return result