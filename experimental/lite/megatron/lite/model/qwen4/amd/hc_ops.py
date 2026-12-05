"""AMD (ROCm) HyperConnection ops for mLite Qwen4, BI on: trainer == rollout.

Dispatched from qwen4/vllm_ops_amd.py. The signatures are the same as qwen4/vllm_ops.py
hc_combine_op / hc_mix_op / hc_combine_and_mix_tensor_op. visible_op calls the same AMD vLLM kernels the
rollout runs under VLLM_BATCH_INVARIANT=1:
  amd/ops/hc.py  grouped_gemma_rmsnorm, hc_combine_norm, hc_combine (row-local Triton)
  amd/ops/bi_hc.py  bi_hc_down_silu (fixed SPLITK=8, BK=64), bi_hc_up_gate_mix
functional_op is the FP32 torch reference used only for the VJP (as on CUDA).

AMD difference vs NVIDIA: the AMD rollout passes the MoE output to combine_and_mix
as a plain tensor (amd/model.py), so there is no GatedSharedMoEOutput. The trainer
must materialize mlp_out exactly as the AMD BI MoE does (amd/moe_ops.py) and call
hc_combine_and_mix_tensor_op with it; hc_combine_op takes the same plain tensor.

Weight layout: the rollout's merged weight is [down(256) | inject(4) | pad(12)].
bi_hc_down_silu reads only the first rank + n_inject rows, and every output column
depends only on its own weight row, so cat([wd, wi]) (no pad) gives identical bits.
"""

from __future__ import annotations

# Backward refs avoid .mean(): in the trainer process init_batch_invariance() overrides
# aten::mean with vLLM's slow BI Triton kernel (>50% of HC backward). sum()/n is
# deterministic too, and the backward only needs determinism, not BI bits.

import torch
import torch.nn.functional as F

from .._recompute import visible_functional_vjp


def _grouped_gemma_rmsnorm_ref(x, weight, eps, hc_count):
    t, d = x.shape
    h = d // hc_count
    xf = x.float().view(t, hc_count, h)
    inv_rms = torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) / h + eps)
    yf = xf * inv_rms * (1.0 + weight.float().view(1, hc_count, h))
    return yf.view(t, d).to(x.dtype)


def _hc_combine_ref(hs, blk, inj, hc_count):
    t, d = hs.shape
    h = d // hc_count
    w = (2.0 * torch.sigmoid(inj.float() / float(hc_count))).unsqueeze(-1)
    out = hs.float().view(t, hc_count, h) + blk.float().unsqueeze(1) * w
    return out.view(t, d).to(hs.dtype)


def _hc_silu_ref(x, hc_count):
    xf = x.float() / float(hc_count)
    return (xf * torch.sigmoid(xf)).to(x.dtype)


def _hc_gate_mix_ref(xn, gate, hc_count):
    t, d = xn.shape
    h = d // hc_count
    xf = xn.float().view(t, hc_count, h)
    gf = torch.sigmoid(gate.float().view(t, hc_count, h))
    return ((gf * xf).sum(1) / hc_count).to(xn.dtype)


def _bi_down_up(xn, wd, wi, wu, hc_lowrank, hc_count):
    from vllm.models.qwen4_exp.amd.ops.bi_hc import bi_hc_down_silu, bi_hc_up_gate_mix

    if wi is not None:
        w = torch.cat([wd, wi], dim=0)
        lr, inj = bi_hc_down_silu(xn, w, hc_lowrank, wi.shape[0], hc_count)
    else:
        lr, inj = bi_hc_down_silu(xn, wd.contiguous(), hc_lowrank, 0, hc_count)
    blk_in = bi_hc_up_gate_mix(lr, xn, wu.contiguous(), hc_count)
    return blk_in, (inj.contiguous() if inj is not None else None)


def hc_combine_op(hidden_states, block_output, injection, *, hc_count):
    """Materialize a pending combine (before PLE, at the end of the stack)."""
    from vllm.models.qwen4_exp.amd.ops.hc import hc_combine

    def visible_op(hs, blk, inj):
        with torch.no_grad():
            return hc_combine(hs, blk.contiguous(), inj.contiguous(), hc_count)

    def functional_op(hs, blk, inj):
        return _hc_combine_ref(hs, blk, inj, hc_count)

    return visible_functional_vjp(visible_op, functional_op, (hidden_states, block_output, injection))


def hc_mix_op(hidden_states, hc_norm_w, w_down, w_inj, w_up, *, hc_count, hc_lowrank,
              rms_norm_eps, use_combine=True):
    """GatedResidual.mix (layer 0, after PLE, final mixer with use_combine=False)."""
    from vllm.models.qwen4_exp.amd.ops.hc import grouped_gemma_rmsnorm

    if use_combine:
        assert w_inj is not None

        def visible_op(hs, nw, wd, wi, wu):
            with torch.no_grad():
                xn = grouped_gemma_rmsnorm(hs, nw, rms_norm_eps, hc_count)
                blk_in, inj = _bi_down_up(xn, wd, wi, wu, hc_lowrank, hc_count)
                return hs, blk_in, inj

        def functional_op(hs, nw, wd, wi, wu):
            xn = _grouped_gemma_rmsnorm_ref(hs, nw, rms_norm_eps, hc_count)
            lr = _hc_silu_ref(F.linear(xn, wd), hc_count)
            inj = F.linear(xn, wi)
            blk_in = _hc_gate_mix_ref(xn, F.linear(lr, wu), hc_count)
            return hs, blk_in, inj

        return visible_functional_vjp(visible_op, functional_op,
                                      (hidden_states, hc_norm_w, w_down, w_inj, w_up),
                                      version_indices=(1, 2, 3, 4))

    def visible_op(hs, nw, wd, wu):
        with torch.no_grad():
            xn = grouped_gemma_rmsnorm(hs, nw, rms_norm_eps, hc_count)
            blk_in, _ = _bi_down_up(xn, wd, None, wu, hc_lowrank, hc_count)
            return hs, blk_in

    def functional_op(hs, nw, wd, wu):
        xn = _grouped_gemma_rmsnorm_ref(hs, nw, rms_norm_eps, hc_count)
        lr = _hc_silu_ref(F.linear(xn, wd), hc_count)
        blk_in = _hc_gate_mix_ref(xn, F.linear(lr, wu), hc_count)
        return hs, blk_in

    return visible_functional_vjp(visible_op, functional_op,
                                  (hidden_states, hc_norm_w, w_down, w_up),
                                  version_indices=(1, 2, 3))


def hc_combine_and_mix_tensor_op(hidden_states, prev_block_output, prev_injection, hc_norm_w,
                                 w_down, w_inj, w_up, *, hc_count, hc_lowrank, rms_norm_eps,
                                 use_combine=True):
    """GatedResidual.combine_and_mix consuming a plain tensor (attn_out or the
    materialized AMD MoE output). use_combine=False: final mixer (w_inj None)."""
    from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm

    def visible_op(hs, blk, pinj, nw, wd, wi, wu):
        with torch.no_grad():
            hs_new, xn = hc_combine_norm(hs, blk.contiguous(), pinj.contiguous(), nw,
                                         rms_norm_eps, hc_count)
            blk_in, inj = _bi_down_up(xn, wd, wi if use_combine else None, wu, hc_lowrank, hc_count)
            return hs_new, blk_in, (inj if use_combine else blk_in.new_zeros(blk_in.shape[0], 0))

    def functional_op(hs, blk, pinj, nw, wd, wi, wu):
        hs_new = _hc_combine_ref(hs, blk, pinj, hc_count)
        xn = _grouped_gemma_rmsnorm_ref(hs_new, nw, rms_norm_eps, hc_count)
        lr = _hc_silu_ref(F.linear(xn, wd), hc_count)
        inj = F.linear(xn, wi) if use_combine else xn.new_zeros(xn.shape[0], 0)
        blk_in = _hc_gate_mix_ref(xn, F.linear(lr, wu), hc_count)
        return hs_new, blk_in, inj

    if not use_combine:
        w_inj = w_down.new_zeros(0, w_down.shape[1])
    return visible_functional_vjp(
        visible_op, functional_op,
        (hidden_states, prev_block_output, prev_injection, hc_norm_w, w_down, w_inj, w_up),
        version_indices=(3, 4, 5, 6))
