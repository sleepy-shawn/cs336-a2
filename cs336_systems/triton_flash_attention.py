import triton
import triton.language as tl
import math
import torch
from einops import einsum


@triton.jit
def flash_forward_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stirde_kb, stride_kk, stride_kd,
    stride_vb, stride_vv, stride_vd,
    stirde_ob, stride_oq, stride_od,
    stirde_lb, stride_lq,
    N_queries, N_keys,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    # Launch grid size should be as (Tq, batch_size)
    # Program indices
    query_tile_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)

    # Offer each pointer with the corrsponding batch index
    # Multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_idx * stride_qb,
        shape = (N_queries, D),
        strides = (stride_qq, stride_qd),
        offsets = (query_tile_idx * Q_TILE_SIZE, 0),
        block_shape = (Q_TILE_SIZE, D),
        order = (1, 0),
    )
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_idx * stirde_ob,
        shape = (N_queries, D),
        strides = (stride_oq, stride_od),
        offsets = (query_tile_idx * Q_TILE_SIZE, 0),
        block_shape = (Q_TILE_SIZE, D),
        order = (1, 0),
    )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_idx * stirde_lb,
        shape = (N_queries, ),
        strides = (stride_lq, ),
        offsets = (Q_TILE_SIZE * query_tile_idx,),
        block_shape = (Q_TILE_SIZE, ),
        order = (0,),
    )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_idx * stirde_kb,
        shape = (N_keys, D),
        strides = (stride_kk, stride_kd),
        offsets = (0, 0),
        block_shape = (K_TILE_SIZE, D),
        order = (1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_idx * stride_vb,
        shape = (N_keys, D),
        strides = (stride_vv, stride_vd), 
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order = (1, 0)
    )
    
    # Initialize two buffers to write to
    l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    o = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    m = tl.full((Q_TILE_SIZE, ), -math.inf, dtype = tl.float32)

    # Load the q block pointers since in the program it will not change
    q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")

    for i in range(tl.cdiv(N_keys, K_TILE_SIZE)):
        # Load the current block pointers
        k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")


        # Compute the attention
        attention_scores = tl.dot(q, k.T) * scale
        # Check if causal
        if is_causal:
            q_idx = query_tile_idx * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            k_idx = i * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            mask = q_idx[:, None] >= k_idx[None,:]
            attention_scores = tl.where(mask, attention_scores, attention_scores - 1e6)

            
        m_old = m
        m = tl.maximum(m, tl.max(attention_scores, axis=-1))
        p = tl.exp(attention_scores - m[:, None])
        l = tl.exp(m_old - m) * l + tl.sum(p, axis = -1)
        o = tl.dot(p.to(v.dtype), v, acc = tl.exp(m_old - m)[:, None] * o )

        # Advance block pointers
        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    # Final normalization
    O = o / l[:, None]
    # Save LSE for backward pass
    L = m + tl.log(l)
    tl.store(O_block_ptr, O.to(O_ptr.type.element_ty), boundary_check=(0, 1))
    tl.store(L_block_ptr, L.to(L_ptr.type.element_ty), boundary_check=(0,))

@torch.compile
def flash_backward_kernel(
    Q, K, V, O,
    dO, L,
    is_causal
):
    S = einsum(Q, K, "... dq d, ... dk d -> ... dq dk") / math.sqrt(Q.shape[-1])
    if is_causal:
       mask = torch.ones(S.shape[-2:], dtype=bool,device=S.device)
       mask = torch.triu(mask, diagonal=1)
       S = torch.where(mask, S-1e6, S)
    # S shape(B, Q, K)
    # L shape(B, Q)
    P = torch.exp(S - L.unsqueeze(-1))
    # dP shape(B, Q, K)
    # dO shape(B, Q, V)
    # dV shape(B, K, V)
    dV = einsum(P, dO, "... Q K, ... Q V -> ... K V")
    dP = einsum(dO, V, "... Q V, ... K V -> ... Q K")
    D = torch.sum(O * dO, dim = -1)
    # D shape (B, Q)
    dS = P * (dP - D.unsqueeze(-1))
    # dS shape (B, Q, K)
    # K shape(B, K, D)
    dQ = einsum(dS, K, "... Q K, ... K D -> ... Q D") / math.sqrt(Q.shape[-1])
    dK = einsum(dS, Q, "... Q K, ... Q D -> ... K D") / math.sqrt(Q.shape[-1])
    return dQ, dK, dV

# Wrap this kernel in PyTorch Autograd function
class FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):

        batch_size = Q.shape[0]
        N_queries = Q.shape[1]
        D = Q.shape[2]
        scale = 1 / math.sqrt(D)
        N_keys = K.shape[1]


        assert Q.is_cuda and K.is_cuda and V.is_cuda, "Expected CUDA tensors"

        ctx.Q_TILE_SIZE = 32
        ctx.K_TILE_SIZE = 32
        ctx.is_causal = is_causal

        # Intialize the empty result tensor
        O = torch.empty(Q.shape, device=Q.device, dtype = Q.dtype)
        L = torch.empty(Q.shape[:-1], device=Q.device, dtype=torch.float32)

        # Launch our kernel with 2D grids
        T_q = triton.cdiv(N_queries, ctx.Q_TILE_SIZE)
        flash_forward_kernel[(T_q, batch_size)](
            Q, K, V, 
            O, L,
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            V.stride(0), V.stride(1), V.stride(2),
            O.stride(0), O.stride(1), O.stride(2),
            L.stride(0), L.stride(1),
            N_queries, N_keys,
            scale, D,
            ctx.Q_TILE_SIZE, ctx.K_TILE_SIZE,
            is_causal,
        )

        ctx.save_for_backward(Q, K, V, L, O)
        return O

    @staticmethod
    def backward(ctx, dO):
        Q, K, V, L, O = ctx.saved_tensors
        is_causal = ctx.is_causal
        dQ, dK, dV = flash_backward_kernel(
            Q.float(), K.float(), V.float(), O.float(),
            dO.float(), L,
            is_causal
        )
        return dQ.to(Q.dtype), dK.to(Q.dtype), dV.to(Q.dtype), None
    