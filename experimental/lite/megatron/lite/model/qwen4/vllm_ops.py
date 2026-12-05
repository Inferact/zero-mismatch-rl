"""Bitwise-consistent vLLM-forward / differentiable-backward primitives for Qwen4.

Every primitive wraps vLLM's exact BI=1 forward kernel in `visible_functional_vjp`
and pairs it with an exact differentiable PyTorch / mLite functional recompute
for backward. This guarantees:
  - 0-bit logprob diff vs vLLM BI=1 rollout on BOTH no_grad and grad-enabled paths
  - Finite, exact gradients for every trainable parameter family
  - Full compatibility with PyTorch FSDP2 and activation checkpointing
"""

from __future__ import annotations

import os

import math
from typing import Any

import torch
import torch.nn.functional as F

from megatron.lite.model.deepseek_v4.vllm.primitive._recompute import (
    visible_functional_vjp,
)
from megatron.lite.primitive.ops.gated_delta_rule import torch_chunk_gated_delta_rule


# ---------------------------------------------------------------------------
# Differentiable building blocks (backward functional_op)
# ---------------------------------------------------------------------------


def _bi_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Exact match to vLLM UnquantizedLinearMethod.apply under VLLM_BATCH_INVARIANT=1."""
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    return linear_batch_invariant(x, w, None)


def _grouped_gemma_rmsnorm_ref(
    x: torch.Tensor, weight: torch.Tensor, eps: float, hc_count: int
) -> torch.Tensor:
    t, d = x.shape
    h = d // hc_count
    xf = x.float().view(t, hc_count, h)
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    yf = xf * inv_rms * (1.0 + weight.float().view(1, hc_count, h))
    return yf.view(t, d).to(x.dtype)


def _hc_combine_ref(
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    t, d = hidden_states.shape
    h = d // hc_count
    hs = hidden_states.float().view(t, hc_count, h)
    blk = block_output.float().view(t, 1, h)
    if injection is not None:
        inj = (2.0 * torch.sigmoid(injection.float() / float(hc_count))).unsqueeze(-1)
        out = hs + blk * inj
    else:
        out = hs + blk
    return out.view(t, d).to(hidden_states.dtype)


def _hc_silu_ref(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    xf = x.float() / float(hc_count)
    return (xf * torch.sigmoid(xf)).to(x.dtype)


def _hc_gate_mix_ref(
    xn: torch.Tensor, gate: torch.Tensor, hc_count: int
) -> torch.Tensor:
    t, d = xn.shape
    h = d // hc_count
    xf = xn.float().view(t, hc_count, h)
    gf = torch.sigmoid(gate.float().view(t, hc_count, h))
    return (gf * xf).mean(dim=1).to(xn.dtype)


def _gemma_rmsnorm_ref(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * (1.0 + weight.float())).to(x.dtype)


def _rms_norm_gated_ref(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    xf = x.float()
    zf = z.float()
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    normed = xf * inv_rms * weight.float()
    gated = normed * torch.sigmoid(zf)
    return gated.to(x.dtype)


def _apply_partial_neox_rope_ref(
    x: torch.Tensor, cos_sin_cache: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Apply NeoX partial RoPE to first `2 * HALF` dims of x: [T, H, D]."""
    half = cos_sin_cache.shape[-1] // 2
    rot_dim = 2 * half
    pos = positions.to(torch.long)
    cs = cos_sin_cache.index_select(0, pos)  # [T, 2*half]
    cos = cs[:, :half].float().unsqueeze(1)  # [T, 1, half]
    sin = cs[:, half:rot_dim].float().unsqueeze(1)
    x_rot = x[..., :rot_dim].float()
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    out = torch.cat([o1.to(x.dtype), o2.to(x.dtype), x[..., rot_dim:]], dim=-1)
    return out


# ---------------------------------------------------------------------------
# 1. HyperConnection (GatedResidual) Ops
# ---------------------------------------------------------------------------

def hc_combine_op(
    hidden_states: torch.Tensor,
    routed: torch.Tensor,
    shared: torch.Tensor,
    shared_gate: torch.Tensor,
    injection: torch.Tensor,
    *,
    hc_count: int,
) -> torch.Tensor:
    """Materialize pending GatedSharedMoEOutput combine before PLE."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import GatedSharedMoEOutput, hc_combine

    def visible_op(hs, r, sh, sg, inj):
        with torch.no_grad():
            blk = GatedSharedMoEOutput(r, sh, sg)
            return hc_combine(hs, blk, inj, hc_count)

    def functional_op(hs, r, sh, sg, inj):
        blk = (r.float() + torch.sigmoid(sg.float()) * sh.float()).to(hs.dtype)
        return _hc_combine_ref(hs, blk, inj, hc_count)

    return visible_functional_vjp(
        visible_op, functional_op, (hidden_states, routed, shared, shared_gate, injection)
    )


def hc_mix_op(
    hidden_states: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_inj: torch.Tensor | None,
    w_up: torch.Tensor,
    *,
    hc_count: int,
    hc_lowrank: int,
    rms_norm_eps: float,
    use_combine: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor]:
    """GatedResidual.mix (used at layer 0 and after PLE)."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        grouped_gemma_rmsnorm,
        hc_silu,
        hc_up_gate_mix_tcgen05,
    )

    pad_size = (-(hc_lowrank + hc_count)) % 16 if use_combine else 0

    if use_combine:
        assert w_inj is not None

        def visible_op(hs, nw, wd, wi, wu):
            with torch.no_grad():
                xn = grouped_gemma_rmsnorm(hs, nw, rms_norm_eps, hc_count)
                if pad_size > 0:
                    w_pad = wd.new_zeros((pad_size, wd.shape[1]))
                    w_merged = torch.cat([wd, wi, w_pad], dim=0)
                else:
                    w_merged = torch.cat([wd, wi], dim=0)
                from vllm.models.qwen4_exp.nvidia.ops.bi_hc_down_silu_cuda import bi_hc_down_silu_sm100
                from vllm.models.qwen4_exp.nvidia.ops.hc import hc_down_silu_sm100_supported
                if hc_down_silu_sm100_supported(w_merged, hc_lowrank, hc_count):
                    lr, inj = bi_hc_down_silu_sm100(xn, w_merged)
                else:
                    down_inj = _bi_linear(xn, w_merged)
                    lr, inj, _ = down_inj.split([hc_lowrank, hc_count, pad_size], dim=-1)
                    lr = hc_silu(lr, hc_count)
                blk_in = hc_up_gate_mix_tcgen05(lr, xn, wu)
                return hs, blk_in, inj

        def functional_op(hs, nw, wd, wi, wu):
            xn = _grouped_gemma_rmsnorm_ref(hs, nw, rms_norm_eps, hc_count)
            lr = _hc_silu_ref(F.linear(xn, wd), hc_count)
            inj = F.linear(xn, wi)
            gate = F.linear(lr, wu)
            blk_in = _hc_gate_mix_ref(xn, gate, hc_count)
            return hs, blk_in, inj

        return visible_functional_vjp(
            visible_op,
            functional_op,
            (hidden_states, hc_norm_w, w_down, w_inj, w_up),
            version_indices=(1, 2, 3, 4),
        )
    else:
        def visible_op(hs, nw, wd, wu):
            with torch.no_grad():
                xn = grouped_gemma_rmsnorm(hs, nw, rms_norm_eps, hc_count)
                lr = hc_silu(_bi_linear(xn, wd), hc_count)
                blk_in = hc_up_gate_mix_tcgen05(lr, xn, wu)
                return hs, blk_in

        def functional_op(hs, nw, wd, wu):
            xn = _grouped_gemma_rmsnorm_ref(hs, nw, rms_norm_eps, hc_count)
            lr = _hc_silu_ref(F.linear(xn, wd), hc_count)
            gate = F.linear(lr, wu)
            blk_in = _hc_gate_mix_ref(xn, gate, hc_count)
            return hs, blk_in

        return visible_functional_vjp(
            visible_op,
            functional_op,
            (hidden_states, hc_norm_w, w_down, w_up),
            version_indices=(1, 2, 3),
        )


def hc_combine_and_mix_tensor_op(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_inj: torch.Tensor,
    w_up: torch.Tensor,
    *,
    hc_count: int,
    hc_lowrank: int,
    rms_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GatedResidual.combine_and_mix consuming a plain tensor (attn_out)."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        hc_combine_norm,
        hc_silu,
        hc_up_gate_mix_tcgen05,
    )

    pad_size = (-(hc_lowrank + hc_count)) % 16

    def visible_op(hs, blk, pinj, nw, wd, wi, wu):
        with torch.no_grad():
            hs_new, xn = hc_combine_norm(hs, blk, pinj, nw, rms_norm_eps, hc_count)
            if pad_size > 0:
                w_merged = torch.cat([wd, wi, wd.new_zeros((pad_size, wd.shape[1]))], dim=0)
            else:
                w_merged = torch.cat([wd, wi], dim=0)
            from vllm.models.qwen4_exp.nvidia.ops.bi_hc_down_silu_cuda import bi_hc_down_silu_sm100
            from vllm.models.qwen4_exp.nvidia.ops.hc import hc_down_silu_sm100_supported
            if hc_down_silu_sm100_supported(w_merged, hc_lowrank, hc_count):
                lr, inj = bi_hc_down_silu_sm100(xn, w_merged)
            else:
                down_inj = _bi_linear(xn, w_merged)
                lr, inj, _ = down_inj.split([hc_lowrank, hc_count, pad_size], dim=-1)
                lr = hc_silu(lr, hc_count)
            blk_in = hc_up_gate_mix_tcgen05(lr, xn, wu)
            return hs_new, blk_in, inj

    def functional_op(hs, blk, pinj, nw, wd, wi, wu):
        hs_new = _hc_combine_ref(hs, blk, pinj, hc_count)
        xn = _grouped_gemma_rmsnorm_ref(hs_new, nw, rms_norm_eps, hc_count)
        lr = _hc_silu_ref(F.linear(xn, wd), hc_count)
        inj = F.linear(xn, wi)
        gate = F.linear(lr, wu)
        blk_in = _hc_gate_mix_ref(xn, gate, hc_count)
        return hs_new, blk_in, inj

    return visible_functional_vjp(
        visible_op,
        functional_op,
        (hidden_states, prev_block_output, prev_injection, hc_norm_w, w_down, w_inj, w_up),
        version_indices=(3, 4, 5, 6),
    )


def hc_combine_and_mix_moe_op(
    hidden_states: torch.Tensor,
    routed: torch.Tensor,
    shared: torch.Tensor,
    shared_gate: torch.Tensor,
    prev_injection: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_inj: torch.Tensor | None,
    w_up: torch.Tensor,
    *,
    hc_count: int,
    hc_lowrank: int,
    rms_norm_eps: float,
    use_combine: bool = True,
):
    """GatedResidual.combine_and_mix consuming GatedSharedMoEOutput."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        GatedSharedMoEOutput,
        hc_combine_norm,
        hc_silu,
        hc_up_gate_mix_tcgen05,
    )

    pad_size = (-(hc_lowrank + hc_count)) % 16 if use_combine else 0

    if use_combine:
        assert w_inj is not None

        def visible_op(hs, r, sh, sg, pinj, nw, wd, wi, wu):
            with torch.no_grad():
                blk = GatedSharedMoEOutput(r, sh, sg)
                hs_new, xn = hc_combine_norm(hs, blk, pinj, nw, rms_norm_eps, hc_count)
                if pad_size > 0:
                    w_merged = torch.cat([wd, wi, wd.new_zeros((pad_size, wd.shape[1]))], dim=0)
                else:
                    w_merged = torch.cat([wd, wi], dim=0)
                from vllm.models.qwen4_exp.nvidia.ops.bi_hc_down_silu_cuda import bi_hc_down_silu_sm100
                from vllm.models.qwen4_exp.nvidia.ops.hc import hc_down_silu_sm100_supported
                if hc_down_silu_sm100_supported(w_merged, hc_lowrank, hc_count):
                    lr, inj = bi_hc_down_silu_sm100(xn, w_merged)
                else:
                    down_inj = _bi_linear(xn, w_merged)
                    lr, inj, _ = down_inj.split([hc_lowrank, hc_count, pad_size], dim=-1)
                    lr = hc_silu(lr, hc_count)
                blk_in = hc_up_gate_mix_tcgen05(lr, xn, wu)
                return hs_new, blk_in, inj

        def functional_op(hs, r, sh, sg, pinj, nw, wd, wi, wu):
            blk = (r.float() + torch.sigmoid(sg.float()) * sh.float()).to(hs.dtype)
            hs_new = _hc_combine_ref(hs, blk, pinj, hc_count)
            xn = _grouped_gemma_rmsnorm_ref(hs_new, nw, rms_norm_eps, hc_count)
            lr = _hc_silu_ref(F.linear(xn, wd), hc_count)
            inj = F.linear(xn, wi)
            gate = F.linear(lr, wu)
            blk_in = _hc_gate_mix_ref(xn, gate, hc_count)
            return hs_new, blk_in, inj

        return visible_functional_vjp(
            visible_op,
            functional_op,
            (hidden_states, routed, shared, shared_gate, prev_injection, hc_norm_w, w_down, w_inj, w_up),
            version_indices=(5, 6, 7, 8),
        )
    else:
        def visible_op(hs, r, sh, sg, pinj, nw, wd, wu):
            with torch.no_grad():
                blk = GatedSharedMoEOutput(r, sh, sg)
                hs_new, xn = hc_combine_norm(hs, blk, pinj, nw, rms_norm_eps, hc_count)
                lr = hc_silu(_bi_linear(xn, wd), hc_count)
                blk_in = hc_up_gate_mix_tcgen05(lr, xn, wu)
                return hs_new, blk_in

        def functional_op(hs, r, sh, sg, pinj, nw, wd, wu):
            blk = (r.float() + torch.sigmoid(sg.float()) * sh.float()).to(hs.dtype)
            hs_new = _hc_combine_ref(hs, blk, pinj, hc_count)
            xn = _grouped_gemma_rmsnorm_ref(hs_new, nw, rms_norm_eps, hc_count)
            lr = _hc_silu_ref(F.linear(xn, wd), hc_count)
            gate = F.linear(lr, wu)
            blk_in = _hc_gate_mix_ref(xn, gate, hc_count)
            return hs_new, blk_in

        return visible_functional_vjp(
            visible_op,
            functional_op,
            (hidden_states, routed, shared, shared_gate, prev_injection, hc_norm_w, w_down, w_up),
            version_indices=(5, 6, 7),
        )


# ---------------------------------------------------------------------------
# 2. PLE (Position-Learning Enhancement) Op
# ---------------------------------------------------------------------------

def ple_op(
    hidden_states: torch.Tensor,
    ple_emb: torch.Tensor,
    w_key: torch.Tensor,
    w_val: torch.Tensor,
    w_norm_key: torch.Tensor,
    w_norm_query: torch.Tensor,
    w_norm_conv: torch.Tensor,
    w_conv1d: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    hc_count: int,
    rms_norm_eps: float,
    dilation: int = 3,
) -> torch.Tensor:
    """PLE layer (key/value proj + ple_gate + dilated short_conv + residuals)."""
    from vllm.models.qwen4_exp.common.ops.ple import ple_conv, ple_gate

    num_reqs = cu_seqlens.numel() - 1
    k_dim = w_key.shape[0]
    v_dim = w_val.shape[0]
    k_width = w_conv1d.shape[-1]
    state_len = (k_width - 1) * dilation

    def visible_op(hs, emb, wk, wv, wnk, wnq, wnc, wc):
        with torch.no_grad():
            kv = _bi_linear(emb, torch.cat([wk, wv], dim=0))
            key, val = kv.split([k_dim, v_dim], dim=-1)
            gated_out, conv_in = ple_gate(key, val, hs, wnk, wnq, wnc, rms_norm_eps)
            conv_state = hs.new_zeros((num_reqs + 1, hs.shape[-1], state_len))
            state_indices = torch.arange(1, num_reqs + 1, dtype=torch.int32, device=hs.device)
            has_init = torch.zeros(num_reqs, dtype=torch.bool, device=hs.device)
            ple_conv(
                inputs=conv_in,
                residual=gated_out,
                conv_state=conv_state,
                conv_weights=wc.squeeze(1),
                state_indices=state_indices,
                outer_residual=hs,
                mode="prefill",
                dilation=dilation,
                query_start_loc=cu_seqlens.to(torch.int32),
                has_initial_states=has_init,
            )
            return gated_out

    def functional_op(hs, emb, wk, wv, wnk, wnq, wnc, wc):
        t, hc_h = hs.shape
        h = hc_h // hc_count
        key = F.linear(emb, wk).float().view(t, hc_count, h)
        val = F.linear(emb, wv).float().view(t, 1, h)
        q = hs.float().view(t, hc_count, h)

        # Gemma RMSNorm on k and q per stream
        k_n = key * torch.rsqrt(key.square().mean(dim=-1, keepdim=True) + rms_norm_eps) * (1.0 + wnk.float().view(1, hc_count, h))
        q_n = q * torch.rsqrt(q.square().mean(dim=-1, keepdim=True) + rms_norm_eps) * (1.0 + wnq.float().view(1, hc_count, h))
        dot = (k_n * q_n).sum(dim=-1, keepdim=True) / math.sqrt(float(h))
        # sign(d) * sqrt(max(|d|, 1e-6))
        signed_sqrt = torch.sign(dot) * torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
        gate = torch.sigmoid(signed_sqrt)
        gated = (gate * val).view(t, hc_h)

        # norm_conv (GemmaRMSNorm per stream)
        gf = gated.view(t, hc_count, h)
        conv_in = (gf * torch.rsqrt(gf.square().mean(dim=-1, keepdim=True) + rms_norm_eps) * (1.0 + wnc.float().view(1, hc_count, h))).view(t, hc_h)

        # Causal dilated depthwise conv1d per sequence
        cu_list = cu_seqlens.tolist()
        conv_outs = []
        w_c = wc.float()  # [C, 1, K]
        pad_left = (k_width - 1) * dilation
        for r in range(num_reqs):
            s, e = cu_list[r], cu_list[r + 1]
            seg = conv_in[s:e].transpose(0, 1).unsqueeze(0)  # [1, C, L]
            seg_pad = F.pad(seg, (pad_left, 0))
            c_out = F.conv1d(seg_pad, w_c, bias=None, dilation=dilation, groups=hc_h)
            c_out = F.silu(c_out).squeeze(0).transpose(0, 1)  # [L, C]
            conv_outs.append(c_out)
        conv_all = torch.cat(conv_outs, dim=0)
        return (gated + conv_all + hs.float()).to(hs.dtype)

    return visible_functional_vjp(
        visible_op,
        functional_op,
        (hidden_states, ple_emb, w_key, w_val, w_norm_key, w_norm_query, w_norm_conv, w_conv1d),
        version_indices=(2, 3, 4, 5, 6, 7),
    )


# ---------------------------------------------------------------------------
# 3. GDN (Gated DeltaNet Linear Attention) Op
# ---------------------------------------------------------------------------

def gdn_op(
    x: torch.Tensor,
    w_qkv: torch.Tensor,
    w_z: torch.Tensor,
    w_b: torch.Tensor,
    w_a: torch.Tensor,
    w_conv: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    w_norm: torch.Tensor,
    w_out: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    rms_norm_eps: float,
) -> torch.Tensor:
    """Qwen4 GDN linear attention using vLLM's exact BI=1 CUDA/Triton kernels in forward."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
        fused_sigmoid_gating_delta_rule_update,
    )
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        layernorm_fn as fla_rms_norm_gated,
    )

    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim
    qkv_dim = 2 * key_dim + val_dim
    num_reqs = cu_seqlens.numel() - 1
    cu_i32 = cu_seqlens.to(torch.int32).contiguous()

    def visible_op(inp, wqkv, wz, wb, wa, wconv, alog, dtb, wnorm, wout):
        with torch.no_grad():
            t = inp.shape[0]
            qkvz = _bi_linear(inp, torch.cat([wqkv, wz], dim=0))
            ba = _bi_linear(inp, torch.cat([wb, wa], dim=0))
            mixed_qkv, z = qkvz.split([qkv_dim, val_dim], dim=-1)
            b_proj, a_proj = ba.split([num_v_heads, num_v_heads], dim=-1)
            z = z.reshape(t, num_v_heads, head_v_dim)

            # causal_conv1d_fn expects [C, T] (transposed from contiguous [T, C])
            conv_state = inp.new_zeros((num_reqs + 1, wconv.shape[-1] - 1, qkv_dim)).transpose(1, 2)
            state_idx = torch.arange(1, num_reqs + 1, dtype=torch.int32, device=inp.device)
            has_init = torch.zeros(num_reqs, dtype=torch.bool, device=inp.device)
            mixed_qkv_t = mixed_qkv.transpose(0, 1)
            conv_out = causal_conv1d_fn(
                mixed_qkv_t,
                wconv.squeeze(1),
                None,
                activation="silu",
                conv_states=conv_state,
                has_initial_state=has_init,
                cache_indices=state_idx,
                query_start_loc=cu_i32,
            )
            conv_out_t = conv_out.transpose(0, 1).contiguous()
            if torch.cuda.get_device_capability(inp.device)[0] >= 10 and os.environ.get("VLLM_DISABLE_BI_CHUNK_GDN", "0") != "1":
                from flashinfer.gdn_prefill import chunk_gated_delta_rule as _fi_chunk_gdn
                from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import fused_post_conv_prep
                q_p, k_p, v_p, g_p, b_p = fused_post_conv_prep(
                    conv_output=conv_out_t,
                    a=a_proj,
                    b=b_proj,
                    A_log=alog.float(),
                    dt_bias=dtb,
                    num_k_heads=num_k_heads,
                    head_k_dim=head_k_dim,
                    head_v_dim=head_v_dim,
                    apply_l2norm=True,
                    output_g_exp=True,
                    beta_scale=1.0,
                )
                init_st = torch.zeros(
                    (num_reqs, num_v_heads, head_v_dim, head_k_dim),
                    dtype=torch.float32,
                    device=inp.device,
                )
                core_out = _fi_chunk_gdn(
                    q=q_p,
                    k=k_p,
                    v=v_p,
                    g=g_p,
                    beta=b_p,
                    initial_state=init_st,
                    output_final_state=False,
                    cu_seqlens=cu_seqlens.to(torch.int64),
                    use_cp=False,
                    backend="flashinfer",
                )
            else:
                q_flat, k_flat, v_flat = conv_out_t.split([key_dim, key_dim, val_dim], dim=-1)
                q = q_flat.reshape(1, t, num_k_heads, head_k_dim)
                k = k_flat.reshape(1, t, num_k_heads, head_k_dim)
                v = v_flat.reshape(1, t, num_v_heads, head_v_dim)

                ssm_state = torch.zeros(
                    (num_reqs + 1, num_v_heads, head_v_dim, head_k_dim),
                    dtype=torch.float32,
                    device=inp.device,
                )
                core_out, _ = fused_sigmoid_gating_delta_rule_update(
                    A_log=alog.float(),
                    a=a_proj.unsqueeze(0),
                    b=b_proj.unsqueeze(0),
                    dt_bias=dtb,
                    q=q,
                    k=k,
                    v=v,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=cu_i32,
                    ssm_state_indices=state_idx,
                    use_qk_l2norm_in_kernel=True,
                    has_initial_state=has_init,
                    store_final_state_only=True,
                )
                core_out = core_out.squeeze(0)  # [T, HV, V]
            norm_out = fla_rms_norm_gated(
                core_out.reshape(-1, head_v_dim),
                wnorm,
                bias=None,
                z=z.reshape(-1, head_v_dim),
                eps=rms_norm_eps,
                group_size=None,
                norm_before_gate=True,
                is_rms_norm=True,
                activation="sigmoid",
            ).reshape(t, val_dim)
            return _bi_linear(norm_out, wout)

    def functional_op(inp, wqkv, wz, wb, wa, wconv, alog, dtb, wnorm, wout):
        t = inp.shape[0]
        mixed_qkv = F.linear(inp, wqkv)
        z = F.linear(inp, wz).reshape(t, num_v_heads, head_v_dim)
        b_proj = F.linear(inp, wb)
        a_proj = F.linear(inp, wa)

        cu_list = cu_seqlens.tolist()
        k_w = wconv.shape[-1]
        w_c = wconv.float()
        hv_per_hk = num_v_heads // num_k_heads

        core_segs = []
        for r in range(num_reqs):
            s, e = cu_list[r], cu_list[r + 1]
            seg = mixed_qkv[s:e].float().transpose(0, 1).unsqueeze(0)  # [1, C, L]
            seg_c = F.conv1d(F.pad(seg, (k_w - 1, 0)), w_c, groups=qkv_dim)
            seg_c = F.silu(seg_c).squeeze(0).transpose(0, 1)  # [L, C]
            qs, ks, vs = seg_c.split([key_dim, key_dim, val_dim], dim=-1)
            L = e - s
            qs = qs.view(1, L, num_k_heads, head_k_dim).repeat_interleave(hv_per_hk, dim=2)
            ks = ks.view(1, L, num_k_heads, head_k_dim).repeat_interleave(hv_per_hk, dim=2)
            vs = vs.view(1, L, num_v_heads, head_v_dim)

            a_s = a_proj[s:e].float() + dtb.float().unsqueeze(0)
            g_s = -torch.exp(alog.float()).unsqueeze(0) * F.softplus(a_s, beta=1.0, threshold=20.0)
            beta_s = torch.sigmoid(b_proj[s:e].float())

            out_s, _ = torch_chunk_gated_delta_rule(
                query=qs,
                key=ks,
                value=vs,
                g=g_s.unsqueeze(0),
                beta=beta_s.unsqueeze(0),
                chunk_size=64,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
            )
            core_segs.append(out_s.squeeze(0))

        core_all = torch.cat(core_segs, dim=0)  # [T, HV, V]
        norm_out = _rms_norm_gated_ref(core_all, z, wnorm, rms_norm_eps).reshape(t, val_dim)
        return F.linear(norm_out.to(wout.dtype), wout)

    return visible_functional_vjp(
        visible_op,
        functional_op,
        (x, w_qkv, w_z, w_b, w_a, w_conv, A_log, dt_bias, w_norm, w_out),
        version_indices=(1, 2, 3, 4, 5, 6, 7, 8, 9),
    )


# ---------------------------------------------------------------------------
# 4. QSA (Qwen Sparse Attention + NVFP4 KV + FP8 Indexer) Op
# ---------------------------------------------------------------------------

def _build_qsa_temp_caches_and_meta(
    cu_seqlens: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    idx_head_dim: int,
    compress_ratio: int,
    device: torch.device,
):
    """Build exact per-microbatch temporary paged metadata for vLLM QSA kernels."""
    from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim

    page_size = 16
    cu_list = cu_seqlens.tolist()
    num_reqs = len(cu_list) - 1
    total_tokens = cu_list[-1]
    seq_lens_list = [cu_list[r + 1] - cu_list[r] for r in range(num_reqs)]
    max_seq_len = max(seq_lens_list) if seq_lens_list else 0

    # Allocate contiguous physical blocks for main KV cache and compressed key cache
    max_main_blocks = max((L + page_size - 1) // page_size for L in seq_lens_list)
    max_comp_blocks = max(max(((L // compress_ratio) + page_size - 1) // page_size, 1) for L in seq_lens_list)

    main_block_table = torch.zeros((num_reqs, max_main_blocks), dtype=torch.int32, device="cpu")
    comp_block_table = torch.zeros((num_reqs, max_comp_blocks), dtype=torch.int32, device="cpu")
    raw_block_table = torch.arange(1, num_reqs + 1, dtype=torch.int32, device="cpu").unsqueeze(1)

    main_slot_mapping = torch.empty(total_tokens, dtype=torch.int64, device="cpu")
    raw_slot_mapping = torch.full((total_tokens,), -1, dtype=torch.int64, device="cpu")
    comp_slot_mapping = torch.full((total_tokens,), -1, dtype=torch.int64, device="cpu")
    token_to_req = torch.empty(total_tokens, dtype=torch.int32, device="cpu")
    logical_positions = torch.empty(total_tokens, dtype=torch.int32, device="cpu")
    visible_blocks = torch.empty(total_tokens, dtype=torch.int32, device="cpu")

    k_work_list = []
    next_main_blk = 1  # reserve block 0 as null block
    next_comp_blk = 1
    for r in range(num_reqs):
        s, e = cu_list[r], cu_list[r + 1]
        L = e - s
        n_m = (L + page_size - 1) // page_size
        n_c = max(((L // compress_ratio) + page_size - 1) // page_size, 1)
        for b in range(n_m):
            main_block_table[r, b] = next_main_blk + b
        for b in range(n_c):
            comp_block_table[r, b] = next_comp_blk + b

        for pos in range(L):
            tok = s + pos
            token_to_req[tok] = r
            logical_positions[tok] = pos
            visible_blocks[tok] = min((pos + 1) // compress_ratio, L // compress_ratio)
            m_blk = main_block_table[r, pos // page_size].item()
            main_slot_mapping[tok] = m_blk * page_size + (pos % page_size)
            if tok + compress_ratio >= e:
                raw_slot_mapping[tok] = (r + 1) * compress_ratio + (pos % compress_ratio)
            if (pos + 1) % compress_ratio == 0:
                cpos = pos // compress_ratio
                c_blk = comp_block_table[r, cpos // page_size].item()
                comp_slot_mapping[tok] = c_blk * page_size + (cpos % page_size)

        num_groups = L // compress_ratio
        for g in range(num_groups):
            k_work_list.append((r, g))
        next_main_blk += n_m
        next_comp_blk += n_c

    if k_work_list:
        k_work_metadata = torch.tensor(k_work_list, dtype=torch.int32, device=device)
    else:
        k_work_metadata = torch.empty((0, 2), dtype=torch.int32, device=device)
    cache_head_size = nvfp4_kv_cache_full_dim(head_dim)
    main_kv_cache = torch.zeros(
        (next_main_blk, num_kv_heads, page_size, 2 * cache_head_size),
        dtype=torch.uint8,
        device=device,
    )
    raw_key_cache = torch.zeros(
        (num_reqs + 1, compress_ratio, 1, idx_head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    comp_key_cache = torch.zeros(
        (next_comp_blk, page_size, 1, idx_head_dim),
        dtype=torch.float8_e4m3fn,
        device=device,
    )

    return {
        "page_size": page_size,
        "cu_list": cu_list,
        "seq_lens": torch.tensor(seq_lens_list, dtype=torch.int32, device=device),
        "max_seq_len": max_seq_len,
        "main_block_table": main_block_table.to(device),
        "comp_block_table": comp_block_table.to(device),
        "raw_block_table": raw_block_table.to(device),
        "main_slot_mapping": main_slot_mapping.to(device),
        "raw_slot_mapping": raw_slot_mapping.to(device),
        "comp_slot_mapping": comp_slot_mapping.to(device),
        "token_to_req": token_to_req.to(device),
        "logical_positions": logical_positions.to(device),
        "visible_blocks": visible_blocks.to(device),
        "k_work_metadata": k_work_metadata,
        "main_kv_cache": main_kv_cache,
        "raw_key_cache": raw_key_cache,
        "comp_key_cache": comp_key_cache,
        "cache_head_size": cache_head_size,
    }


def _sparse_gqa_causal_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selected_blocks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    compress_ratio: int,
    indexer_budget: int,
) -> torch.Tensor:
    """Memory-bounded differentiable causal GQA matching QSA's selected blocks + open-group tail."""
    from torch.utils.checkpoint import checkpoint as _ckpt

    t, hq, d = q.shape
    hkv = k.shape[1]
    group_rep = hq // hkv
    scale = d ** -0.5
    cu_list = cu_seqlens.tolist()
    outs = []

    for r in range(len(cu_list) - 1):
        s, e = cu_list[r], cu_list[r + 1]
        L = e - s
        qr = q[s:e]  # [L, HQ, D]
        kr = k[s:e]  # [L, HKV, D]
        vr = v[s:e]  # [L, HKV, D]
        if L <= indexer_budget:
            o = F.scaled_dot_product_attention(
                qr.transpose(0, 1).unsqueeze(0),
                kr.transpose(0, 1).unsqueeze(0),
                vr.transpose(0, 1).unsqueeze(0),
                is_causal=True,
                scale=scale,
                enable_gqa=(hq != hkv),
            ).squeeze(0).transpose(0, 1)
            outs.append(o)
        else:
            sel_r = selected_blocks[s:e]  # [L, block_topk] int32
            chunk_outs = []
            c_offsets = torch.arange(compress_ratio, device=q.device, dtype=torch.long)
            tail_offsets = torch.arange(compress_ratio - 1, device=q.device, dtype=torch.long)

            def _run_chunk(q_slice, k_full, v_full, cand_toks, cand_mask):
                ql = q_slice.shape[0]
                q_c = q_slice.view(ql, hkv, group_rep, d).float()
                k_g = k_full[cand_toks].float()  # [ql, M, HKV, D]
                v_g = v_full[cand_toks].float()  # [ql, M, HKV, D]
                scores = torch.einsum("qkgd,qmkd->qkgm", q_c, k_g) * scale
                scores = scores.masked_fill(~cand_mask[:, None, None, :], float("-inf"))
                attn_w = torch.softmax(scores, dim=-1)
                return torch.einsum("qkgm,qmkd->qkgd", attn_w, v_g).reshape(ql, hq, d).to(q_slice.dtype)

            for qs in range(0, L, 32):
                qe = min(qs + 32, L)
                ql = qe - qs
                pos_q = torch.arange(qs, qe, device=q.device, dtype=torch.long)
                blk_ids = sel_r[qs:qe].long()
                valid_blk = blk_ids >= 0
                safe_blk = blk_ids.clamp(min=0)
                blk_toks = (safe_blk.unsqueeze(-1) * compress_ratio + c_offsets).reshape(ql, -1)
                blk_mask = valid_blk.unsqueeze(-1).expand(-1, -1, compress_ratio).reshape(ql, -1)
                tail_start = (pos_q // compress_ratio) * compress_ratio
                tail_toks = (tail_start.unsqueeze(-1) + tail_offsets).clamp(max=L - 1)
                has_tail = ((pos_q + 1) % compress_ratio) != 0
                tail_mask = ((tail_start.unsqueeze(-1) + tail_offsets) <= pos_q.unsqueeze(-1)) & has_tail.unsqueeze(-1)
                cand_toks = torch.cat([blk_toks, tail_toks], dim=-1)
                cand_mask = torch.cat([blk_mask, tail_mask], dim=-1) & (cand_toks <= pos_q.unsqueeze(-1))
                q_slice = qr[qs:qe]
                if torch.is_grad_enabled() and (q_slice.requires_grad or kr.requires_grad or vr.requires_grad):
                    out_c = _ckpt(_run_chunk, q_slice, kr, vr, cand_toks, cand_mask, use_reentrant=False)
                else:
                    out_c = _run_chunk(q_slice, kr, vr, cand_toks, cand_mask)
                chunk_outs.append(out_c)
            outs.append(torch.cat(chunk_outs, dim=0))

    return torch.cat(outs, dim=0)


_PRIMTS_WORKSPACE_CACHE: dict[torch.device, torch.Tensor] = {}


def qsa_op(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_idx_qk: torch.Tensor,
    w_q_norm: torch.Tensor,
    w_k_norm: torch.Tensor,
    w_idx_q_norm: torch.Tensor,
    w_idx_k_norm: torch.Tensor,
    w_o: torch.Tensor,
    positions: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    idx_n_heads: int,
    idx_kv_heads: int,
    idx_head_dim: int,
    compress_ratio: int,
    indexer_budget: int,
    mrope_section: tuple[int, int, int],
    rms_norm_eps: float,
) -> torch.Tensor:
    """Qwen4 QSA full attention using exact vLLM NVFP4 KV + FP8 Indexer PrimTS in forward."""
    import triton
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import init_gvr2, qsa_select_paged_prefill
    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import (
        build_qsa_nvfp4_primts_metadata,
        qsa_nvfp4_primts_attention,
    )
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare
    from vllm.models.qwen4_exp.nvidia.ops.qsa_flashinfer import _zero_partial_tail_kernel

    block_topk = indexer_budget // compress_ratio
    qkv_width = (2 * num_heads + 2 * num_kv_heads) * head_dim
    cu_i32 = cu_seqlens.to(torch.int32).contiguous()

    # Stash exact forward-selected blocks for backward STE (detached int32)
    saved_sel: list[torch.Tensor] = []

    def visible_op(inp, wq, wk, wv, wiqk, wqn, wkn, wiqn, wikn, wo):
        with torch.no_grad():
            t = inp.shape[0]
            dev = inp.device
            w_all = torch.cat([wq, wk, wv, wiqk], dim=0)
            proj_all = _bi_linear(inp, w_all)
            main_qkv = proj_all[:, :qkv_width].contiguous()
            idx_qk = proj_all[:, qkv_width:].contiguous()
            proj_q, raw_keys = idx_qk.split(
                [idx_n_heads * idx_head_dim, idx_kv_heads * idx_head_dim], dim=-1
            )

            meta = _build_qsa_temp_caches_and_meta(
                cu_seqlens, num_kv_heads, head_dim, idx_head_dim, compress_ratio, dev
            )
            idx_q = torch.empty((t, idx_n_heads, idx_head_dim), dtype=torch.float8_e4m3fn, device=dev)
            main_kv_t = meta["main_kv_cache"].transpose(1, 2)  # [blocks, page, kv_heads, 2*cache_head]

            main_q, main_gate = qsa_prepare(
                proj_q.contiguous(),
                raw_keys.contiguous(),
                positions,
                cos_sin_cache,
                wiqn,
                wikn,
                rms_norm_eps,
                idx_q,
                meta["raw_key_cache"],
                meta["raw_slot_mapping"],
                meta["raw_block_table"],
                cu_i32,
                meta["logical_positions"],
                meta["comp_key_cache"],
                meta["comp_slot_mapping"],
                meta["k_work_metadata"],
                compress_ratio=compress_ratio,
                mrope_section=mrope_section,
                rope_pos_offset=None,
                main_qkv=main_qkv,
                main_q_norm_weight=wqn,
                main_k_norm_weight=wkn,
                main_eps=rms_norm_eps,
                main_kv_cache=main_kv_t,
                main_slot_mapping=meta["main_slot_mapping"],
                main_k_scale=1.0,
                main_v_scale=1.0,
                main_nvfp4=True,
            )

            init_gvr2(max(t, 16384))
            selected = torch.empty((t, block_topk), dtype=torch.int32, device=dev)
            qsa_select_paged_prefill(
                idx_q,
                meta["comp_key_cache"],
                meta["comp_block_table"],
                cu_i32,
                meta["visible_blocks"],
                indexer_budget,
                compress_ratio,
                meta["max_seq_len"],
                selected,
                meta["max_seq_len"],
                "auto",
            )
            saved_sel.clear()
            saved_sel.append(selected.detach())

            # Zero partial tail in main_kv_cache (exact match to Qwen4ExpQSAImpl)
            kv_c = meta["main_kv_cache"]
            _zero_partial_tail_kernel[(meta["seq_lens"].numel(),)](
                kv_c,
                meta["main_block_table"],
                meta["seq_lens"],
                kv_c.stride(0),
                kv_c.stride(1),
                kv_c.stride(2),
                meta["main_block_table"].stride(0),
                PAGE_SIZE=kv_c.shape[2],
                NUM_KV_HEADS=kv_c.shape[1],
                ROW=kv_c.shape[-1],
                ROW_BLOCK=triton.next_power_of_2(kv_c.shape[-1]),
                KV_BLOCK=compress_ratio,
                launch_pdl=False,
            )

            ws = _PRIMTS_WORKSPACE_CACHE.get(dev)
            if ws is None:
                ws = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=dev)
                _PRIMTS_WORKSPACE_CACHE[dev] = ws

            primts_meta = build_qsa_nvfp4_primts_metadata(
                meta["cu_list"],
                num_heads,
                num_kv_heads,
                head_dim,
                meta["page_size"],
                meta["main_block_table"].shape[1] * meta["page_size"],
                block_topk,
                compress_ratio,
                dev,
                True,  # is_prefill
                16,
                16,
                num_tokens=t,
                cache_group=("mlite_qsa",),
                workspace_buffer=ws,
            )
            k_cache, v_cache = main_kv_t.split(meta["cache_head_size"], dim=-1)
            attn_out = torch.empty((t, num_heads, head_dim), dtype=torch.bfloat16, device=dev)
            qsa_nvfp4_primts_attention(
                main_q,
                k_cache,
                v_cache,
                selected,
                meta["main_block_table"],
                meta["token_to_req"],
                meta["logical_positions"],
                primts_meta,
                compress_ratio,
                True,
                attn_out,
                main_gate,
                force_single_query=False,
            )
            return _bi_linear(attn_out.reshape(t, num_heads * head_dim), wo)

    def functional_op(inp, wq, wk, wv, wiqk, wqn, wkn, wiqn, wikn, wo):
        t = inp.shape[0]
        qg = F.linear(inp, wq).view(t, num_heads, 2, head_dim)
        q_raw, gate = qg[:, :, 0, :], qg[:, :, 1, :]
        k_raw = F.linear(inp, wk).view(t, num_kv_heads, head_dim)
        v_raw = F.linear(inp, wv).view(t, num_kv_heads, head_dim)

        q_n = _gemma_rmsnorm_ref(q_raw, wqn, rms_norm_eps)
        k_n = _gemma_rmsnorm_ref(k_raw, wkn, rms_norm_eps)
        q_rot = _apply_partial_neox_rope_ref(q_n, cos_sin_cache, positions)
        k_rot = _apply_partial_neox_rope_ref(k_n, cos_sin_cache, positions)

        sel = saved_sel[0] if saved_sel else torch.full((t, block_topk), -1, dtype=torch.int32, device=inp.device)
        attn_out = _sparse_gqa_causal_ref(
            q_rot, k_rot, v_raw, sel, cu_seqlens, compress_ratio, indexer_budget
        )
        gated = (attn_out.float() * torch.sigmoid(gate.float())).to(inp.dtype)
        return F.linear(gated.reshape(t, num_heads * head_dim), wo)

    return visible_functional_vjp(
        visible_op,
        functional_op,
        (x, w_q, w_k, w_v, w_idx_qk, w_q_norm, w_k_norm, w_idx_q_norm, w_idx_k_norm, w_o),
        version_indices=(1, 2, 3, 4, 5, 6, 7, 8, 9),
    )


# ---------------------------------------------------------------------------
# 5. MoE (Shared Expert + Routed Experts via TrtLlmBf16ExpertsMonolithic) Op
# ---------------------------------------------------------------------------

_PERMUTE_IDX_CACHE: dict[torch.Size, torch.Tensor] = {}
_MOE_SCRATCH_BUFFERS: dict = {}


def moe_op(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_experts_w13: torch.Tensor,
    w_experts_w2: torch.Tensor,
    w_sh_gate: torch.Tensor,
    w_sh_up: torch.Tensor,
    w_sh_down: torch.Tensor,
    w_sh_expert_gate: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Qwen4 Sparse MoE returning (routed, shared, shared_gate) for GatedSharedMoEOutput."""
    import flashinfer
    def _silu_and_mul(gu: torch.Tensor) -> torch.Tensor:
        out = gu.new_empty(gu.shape[:-1] + (gu.shape[-1] // 2,))
        torch.ops._C.silu_and_mul(out, gu)
        return out
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
        bi_trtllm_moe_finalize,
        convert_flashinfer_moe_output,
        view_as_block_major_k,
    )
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        convert_moe_weights_to_flashinfer_trtllm_block_layout,
    )
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        activation_to_flashinfer_int,
    )

    routing_method = (
        RoutingMethodType.Renormalize
        if renormalize
        else RoutingMethodType.Default
    )
    act_int = activation_to_flashinfer_int(MoEActivation.SILU)

    def visible_op(inp, wg, w13, w2, wsg, wsu, wsd, wseg):
        with torch.no_grad():
            # 1. Shared expert (exact same merged gate_up + silu_and_mul + down + gate as vLLM)
            sh_gu = _bi_linear(inp, torch.cat([wsg, wsu], dim=0))
            sh_act = _silu_and_mul(sh_gu)
            shared = _bi_linear(sh_act, wsd)
            shared_gate = _bi_linear(inp, wseg)

            # 2. Routed experts via exact TrtLlmBf16ExpertsMonolithic kernel
            router_logits = _bi_linear(inp, wg)
            _buf_key = (tuple(w13.shape), tuple(w2.shape), w13.dtype, w13.device)
            _bufs = _MOE_SCRATCH_BUFFERS.get(_buf_key)
            if _bufs is None:
                _bufs = (torch.empty_like(w13), torch.empty_like(w2))
                _MOE_SCRATCH_BUFFERS[_buf_key] = _bufs
            w13_blk, w2_blk = _bufs
            w13_blk.copy_(w13)
            w2_blk.copy_(w2)
            _perm_dev_cache = _PERMUTE_IDX_CACHE.setdefault(w13.device, {})
            convert_moe_weights_to_flashinfer_trtllm_block_layout(
                _perm_dev_cache,
                w13_blk,
                w2_blk,
                is_gated_act_gemm=True,
            )
            fi_out = flashinfer.fused_moe.trtllm_bf16_moe(
                routing_logits=router_logits,
                routing_bias=None,
                hidden_states=inp,
                gemm1_weights=view_as_block_major_k(w13_blk),
                gemm2_weights=view_as_block_major_k(w2_blk),
                num_experts=num_experts,
                top_k=top_k,
                n_group=None,
                topk_group=None,
                intermediate_size=intermediate_size,
                local_expert_offset=0,
                local_num_experts=num_experts,
                routed_scaling_factor=None,
                routing_method_type=routing_method,
                activation_type=act_int,
                tune_max_num_tokens=16384,
                do_finalize=False,
            )
            uf = convert_flashinfer_moe_output(
                fi_out,
                do_finalize=False,
                num_tokens=inp.shape[0],
                top_k=top_k,
            )
            routed = bi_trtllm_moe_finalize(
                uf.gemm2_permuted,
                uf.expert_weights,
                uf.expanded_idx_to_permuted_idx,
            )
            return routed, shared, shared_gate

    def functional_op(inp, wg, w13, w2, wsg, wsu, wsd, wseg):
        t, h = inp.shape
        # 1. Differentiable shared expert
        sh_g = F.linear(inp, wsg)
        sh_u = F.linear(inp, wsu)
        shared = F.linear(F.silu(sh_g) * sh_u, wsd)
        shared_gate = F.linear(inp.float(), wseg.float()).to(inp.dtype)

        # 2. Differentiable routed experts (softmax -> topk -> renorm -> active expert SwiGLU)
        router_logits = F.linear(inp, wg).float()
        if renormalize:
            topk_vals, topk_idx = torch.topk(router_logits, k=top_k, dim=-1)
            topk_w = torch.softmax(topk_vals, dim=-1)
        else:
            probs = torch.softmax(router_logits, dim=-1)
            topk_w, topk_idx = torch.topk(probs, k=top_k, dim=-1)

        # Sort assignments by expert id for fast grouped matmuls over active experts only
        flat_eid = topk_idx.reshape(-1)
        flat_w = topk_w.reshape(-1)
        flat_tid = torch.arange(t, device=inp.device).unsqueeze(1).expand(t, top_k).reshape(-1)
        order = torch.argsort(flat_eid)
        s_eid = flat_eid[order]
        s_tid = flat_tid[order]
        s_w = flat_w[order]

        unique_eids, counts = torch.unique_consecutive(s_eid, return_counts=True)
        routed_acc = torch.zeros((t, h), dtype=torch.float32, device=inp.device)
        eids_list = unique_eids.tolist()
        cnts_list = counts.tolist()
        offset = 0
        for eid, cnt in zip(eids_list, cnts_list):
            tids = s_tid[offset : offset + cnt]
            ws = s_w[offset : offset + cnt].unsqueeze(-1)
            xe = inp.index_select(0, tids)
            gu = F.linear(xe, w13[eid])
            g_e, u_e = gu.chunk(2, dim=-1)
            act_e = F.silu(g_e) * u_e
            ye = F.linear(act_e, w2[eid]).float() * ws
            routed_acc.index_add_(0, tids, ye)
            offset += cnt

        return routed_acc.to(inp.dtype), shared, shared_gate

    return visible_functional_vjp(
        visible_op,
        functional_op,
        (x, w_gate, w_experts_w13, w_experts_w2, w_sh_gate, w_sh_up, w_sh_down, w_sh_expert_gate),
        version_indices=(1, 2, 3, 4, 5, 6, 7),
    )


# ---------------------------------------------------------------------------
# 6. Chunked LM Head + Exact vLLM Logprobs (+ optional entropy)
# ---------------------------------------------------------------------------

def chunked_vllm_logprobs(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    temperature: float = 1.0,
    chunk_size: int = 512,
    compute_entropy: bool = False,
    entropy_requires_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute exact vLLM selected-token logprobs in memory-bounded token chunks.

    Forward uses `vllm.v1.worker.gpu.sample.logprob.compute_token_logprobs`
    (guaranteed 0-bit match vs vLLM rollout); backward uses exact differentiable
    `F.log_softmax`.
    """
    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    t = hidden_states.shape[0]
    lp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []

    inv_temp = 1.0 / float(temperature)
    for s in range(0, t, chunk_size):
        e = min(s + chunk_size, t)
        h_c = hidden_states[s:e]
        y_c = target_ids[s:e]
        detached_ent: list[torch.Tensor] = []

        def _vis_chunk(hc, wl, yc=y_c, _det=detached_ent):
            with torch.no_grad():
                rollout_raw = _bi_linear(hc, wl)
                if temperature == 1.0:
                    rollout_logits = rollout_raw
                else:
                    rollout_logits = rollout_raw.float() * inv_temp
                rlp = compute_token_logprobs(rollout_logits, yc.unsqueeze(-1)).squeeze(-1)
                if compute_entropy:
                    scaled = rollout_raw.float() * inv_temp
                    lsm = F.log_softmax(scaled, dim=-1)
                    ent = -(lsm.exp() * lsm).sum(dim=-1)
                    if entropy_requires_grad:
                        return rlp, ent
                    _det.append(ent)
                return rlp

        def _fun_chunk(hc, wl, yc=y_c):
            logits = F.linear(hc, wl)
            scaled = logits.float() * inv_temp
            log_probs_vocab = F.log_softmax(scaled, dim=-1)
            ref_lp = log_probs_vocab.gather(-1, yc.unsqueeze(-1)).squeeze(-1)
            if compute_entropy and entropy_requires_grad:
                ent = -(log_probs_vocab.exp() * log_probs_vocab).sum(dim=-1)
                return ref_lp, ent
            return ref_lp

        if torch.is_grad_enabled() and (h_c.requires_grad or lm_head_weight.requires_grad):
            out_c = visible_functional_vjp(
                _vis_chunk,
                _fun_chunk,
                (h_c, lm_head_weight),
                version_indices=(1,),
            )
        else:
            out_c = _vis_chunk(h_c, lm_head_weight)

        if compute_entropy and entropy_requires_grad:
            sel_lp, ent = out_c
            ent_chunks.append(ent)
        elif compute_entropy:
            sel_lp = out_c
            ent_chunks.append(detached_ent[0])
        else:
            sel_lp = out_c
        lp_chunks.append(sel_lp)

    logprobs = torch.cat(lp_chunks, dim=0)
    entropy = torch.cat(ent_chunks, dim=0) if compute_entropy else None
    return logprobs, entropy


# ROCm: same signatures, AMD batch-invariant kernels (see vllm_ops_amd.py).
if torch.version.hip is not None:
    from .vllm_ops_amd import (  # noqa: E402,F401,F811
        chunked_vllm_logprobs,
        gdn_op,
        hc_combine_and_mix_moe_op,
        hc_combine_and_mix_tensor_op,
        hc_combine_op,
        hc_mix_op,
        moe_op,
        ple_op,
        qsa_op,
    )
