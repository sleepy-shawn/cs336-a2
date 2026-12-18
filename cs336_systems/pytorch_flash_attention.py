import torch
import math
from einops import einsum

class Pytorch_Flash_Attention(torch.autograd.Function):


    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        # Input Q, K, V, is_casual
        # output O and the log sum value L
        # Take the context as the First parameter

        # Q shape: ..., d_q, d_model
        # K, V shape: ..., d_k, d_model
        
        d_q = Q.shape[-2]
        d_model = Q.shape[-1]
        d_k = K.shape[-2]
        # Tile sizes B_q, B_k
        B_q = 16
        B_k = 16
        O = torch.empty(Q.shape, device=Q.device)
        L = torch.empty(Q.shape[:-1], device=Q.device)

        # Split Q into T_q tiles 
        # Split K, V into T_k and tiles
        T_q = (d_q + B_q - 1) // B_q
        T_k = (d_k + B_k - 1) // B_k


        for i in range(T_q):
            # Load Q_i from the global memory， here in pytorch we directly use slice
            Q_i = Q[..., i * B_q : (i+1) * B_q, :]

            # Initialize O_i ,l_i, m_i
            O_i = torch.zeros(Q_i.shape, device=Q.device)
            l_i = torch.zeros(Q_i.shape[:-1], device=Q.device)
            m_i = torch.full(Q_i.shape[:-1], -math.inf, device=Q.device)

            for j in range(T_k):
                K_j = K[..., j * B_k : (j+1) * B_k, :]
                V_j = V[..., j * B_k : (j+1) * B_k, :]

                S_i = einsum(Q_i, K_j, " ... d_q d_model, ... d_k d_model -> ... d_q d_k") / math.sqrt(d_model)
                m_i_old = m_i
                m_i = torch.maximum(m_i, torch.amax(S_i, dim = -1))
                P_i = torch.exp(S_i - m_i.unsqueeze(-1))
                l_i = torch.exp(m_i_old - m_i) * l_i + P_i.sum(dim=-1)
                O_i = torch.exp(m_i_old - m_i).unsqueeze(-1) * O_i + einsum(P_i, V_j, "... d_q d_k, ... d_k d_v -> ... d_q d_v")

            O_i = O_i / l_i.unsqueeze(-1)
            L_i = torch.log(l_i) + m_i # Log-Sum-Exp for rebuilding softmax probility in backward pass
            O[..., i * B_q : (i+1) * B_q, :] = O_i
            L[..., i * B_q : (i+1) * B_q] = L_i
        # In forward save L, Q, K, V, O for the backward pass   
        ctx.save_for_backward(Q,K,V, L, O)
        return O

    @staticmethod
    def backward(ctx, grad_output):
        raise NotImplementedError