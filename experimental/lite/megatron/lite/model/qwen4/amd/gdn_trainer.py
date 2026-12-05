"""Trainer side of the BI GDN contract: the `visible_op` body for mLite qwen4
`gdn_op` on ROCm. Same signature as vllm_ops.gdn_op's visible_op.

It runs exactly the rollout's ops (qwen_gdn_bi_rocm forward_core_bi):
  qkvz = BI linear(x, cat[w_qkv, w_z])   (vLLM in_proj_qkvz = merged [qkv; z])
  ba   = BI linear(x, cat[w_b, w_a])     (vLLM in_proj_ba   = merged [b; a])
  core = gdn_bi_core(zero initial state per sequence, packed cu_seqlens)
  y    = gated_rmsnorm_bi(core, z) ; out = BI linear(y, w_out)
The backward is a deterministic functional_op (torch chunk reference, VJP).
"""
from __future__ import annotations

import torch

from vllm.third_party.flash_linear_attention.ops.gdn_bi_rocm import gated_rmsnorm_bi, gdn_bi_core


def _bi_linear(x, w):
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    return linear_batch_invariant(x, w, None)


def gdn_visible_forward(
    inp, wqkv, wz, wb, wa, wconv, alog, dtb, wnorm, wout, cu_seqlens, *,
    num_k_heads: int, head_k_dim: int, num_v_heads: int, head_v_dim: int,
    rms_norm_eps: float, norm_activation: str = "sigmoid", linear=_bi_linear,
):
    with torch.no_grad():
        t = inp.shape[0]
        qkv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
        qkvz = linear(inp, torch.cat([wqkv, wz], dim=0))
        ba = linear(inp, torch.cat([wb, wa], dim=0))
        mixed_qkv = qkvz[:, :qkv_dim]
        z = qkvz[:, qkv_dim:].view(t, num_v_heads, head_v_dim)
        b, a = ba.chunk(2, dim=-1)
        core, _ = gdn_bi_core(
            mixed_qkv, a, b, wconv.reshape(wconv.shape[0], -1).contiguous(), alog, dtb,
            cu_seqlens.to(torch.int32).contiguous(), num_k_heads=num_k_heads,
            head_k_dim=head_k_dim, head_v_dim=head_v_dim,
        )
        y = gated_rmsnorm_bi(core, z, wnorm, rms_norm_eps, norm_activation)
        return linear(y.reshape(t, num_v_heads * head_v_dim), wout)
