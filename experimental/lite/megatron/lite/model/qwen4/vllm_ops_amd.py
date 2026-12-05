"""ROCm (MI355X) bodies of the Qwen4 ops, with the `vllm_ops.py` signatures.

`vllm_ops.py` re-exports these names when torch is a HIP build, so `model.py` is unchanged.

Forward (visible) = the kernels the ROCm vLLM rollout runs under VLLM_BATCH_INVARIANT=1
(imported from vLLM). Backward = VJP of an FP32 torch reference, as on CUDA. Op bodies:
  HC        amd/hc_ops.py
  MoE       amd/moe_ops.py, amd/moe_grouped.py  (shared + routed summed into one tensor)
  GDN, PLE  amd/bwd_ops.py, amd/gdn_trainer.py, amd/gdn_ref.py
  QSA       amd/qsa_ops.py, amd/qsa_bwd.py      (dense and sparse; STE indexer)
  linear    vllm.model_executor.determinism.bi_linear_rocm (BI GEMM with autograd, LM-head logprobs)

The ROCm rollout feeds the MoE output to the next HC as ONE tensor
(`routed + sigmoid(gate) * shared`), so `moe_op` returns (mlp_out, empty, empty) and the
`*_moe_op` HC entry points take `routed` as that tensor.

After batch-invariant mode is enabled on ROCm, the aten mm/linear overrides have no
autograd, so every functional (backward) reference must use `bi_linear` (or torch.mm), never
F.linear / matmul / @. `_F` is a torch.nn.functional proxy with linear=bi_linear that is
installed into the modules that build those references.
"""

from __future__ import annotations

import os
import types

import torch
import torch.nn.functional as F

# The CUDA-path ple_op, captured before vllm_ops re-exports the ROCm one under the same name; its
# visible forward (common PLE kernels) is reused as is.
from .vllm_ops import ple_op as _zm_ple_op  # noqa: F401


def _mode() -> str:
    """QWEN4_TRAINER_OPS=ref: visible forward = the torch reference (debug only)."""
    return os.environ.get("QWEN4_TRAINER_OPS", "amd")


def _ref_visible(functional_op):
    def _vis(*args):
        with torch.no_grad():
            return functional_op(*args)

    return _vis


def _lin(x, w):
    from vllm.model_executor.determinism.bi_linear_rocm import bi_linear

    return bi_linear(x, w)


class _FProxy(types.ModuleType):
    """torch.nn.functional with linear -> bi_linear (autograd-safe under ROCm BI)."""

    def __getattr__(self, name):
        if name == "linear":
            return lambda x, w, bias=None: _lin(x, w) if bias is None else _lin(x, w) + bias
        return getattr(F, name)


_F = _FProxy("qwen4_amd_functional")
_INSTALLED = False


def install() -> None:
    """Route the functional linears of the trainer ops to bi_linear and enable the
    batch-invariant linear kernels (the BI MoE tiles are built into vLLM's fused_moe)."""
    global _INSTALLED
    if _INSTALLED:
        return
    from vllm.model_executor.determinism import bi_linear_rocm

    from . import vllm_ops
    from .amd import hc_ops, moe_ops

    hc_ops.F = _F
    moe_ops.F = _F
    vllm_ops.F = _F  # its references (PLE functional, QSA/GDN helpers) also run on ROCm
    if os.environ.get("VLLM_BATCH_INVARIANT", "0") == "1":
        bi_linear_rocm.install(rollout=False)
    _INSTALLED = True


# HyperConnections


def hc_combine_op(hidden_states, routed, shared, shared_gate, injection, *, hc_count):
    """`routed` is the summed block output on ROCm."""
    install()
    from .amd.hc_ops import hc_combine_op as _op

    del shared, shared_gate
    return _op(hidden_states, routed, injection, hc_count=hc_count)


def hc_mix_op(hidden_states, hc_norm_w, w_down, w_inj, w_up, *, hc_count, hc_lowrank,
              rms_norm_eps, use_combine=True):
    install()
    from .amd.hc_ops import hc_mix_op as _op

    return _op(hidden_states, hc_norm_w, w_down, w_inj, w_up, hc_count=hc_count,
               hc_lowrank=hc_lowrank, rms_norm_eps=rms_norm_eps, use_combine=use_combine)


def hc_combine_and_mix_tensor_op(hidden_states, prev_block_output, prev_injection, hc_norm_w,
                                 w_down, w_inj, w_up, *, hc_count, hc_lowrank, rms_norm_eps):
    install()
    from .amd.hc_ops import hc_combine_and_mix_tensor_op as _op

    return _op(hidden_states, prev_block_output, prev_injection, hc_norm_w, w_down, w_inj, w_up,
               hc_count=hc_count, hc_lowrank=hc_lowrank, rms_norm_eps=rms_norm_eps)


def hc_combine_and_mix_moe_op(hidden_states, routed, shared, shared_gate, prev_injection,
                              hc_norm_w, w_down, w_inj, w_up, *, hc_count, hc_lowrank,
                              rms_norm_eps, use_combine=True):
    """Routes to the tensor op with the summed MoE output (`routed`)."""
    install()
    from .amd.hc_ops import hc_combine_and_mix_tensor_op as _op

    del shared, shared_gate
    out = _op(hidden_states, routed, prev_injection, hc_norm_w, w_down, w_inj, w_up,
              hc_count=hc_count, hc_lowrank=hc_lowrank, rms_norm_eps=rms_norm_eps,
              use_combine=use_combine)
    return out if use_combine else out[:2]


# MoE


def moe_op(x, w_gate, w_experts_w13, w_experts_w2, w_sh_gate, w_sh_up, w_sh_down,
           w_sh_expert_gate, *, num_experts, top_k, intermediate_size, renormalize=True):
    """Returns (mlp_out, empty, empty) with mlp_out = routed + sigmoid(gate) * shared."""
    install()
    from .amd.moe_ops import moe_combined_op

    out = moe_combined_op(x, w_gate, w_experts_w13, w_experts_w2, w_sh_gate, w_sh_up, w_sh_down,
                          w_sh_expert_gate, num_experts=num_experts, top_k=top_k,
                          intermediate_size=intermediate_size, renormalize=renormalize)
    empty = out.new_empty(0)
    return out, empty, empty


# PLE, GDN


def ple_op(*args, **kwargs):
    install()
    from .amd.bwd_ops import ple_op as _op

    return _op(*args, **kwargs)


def gdn_op(*args, **kwargs):
    install()
    from .amd.bwd_ops import gdn_op as _op

    return _op(*args, **kwargs)


# QSA


def qsa_op(x, w_q, w_k, w_v, w_idx_qk, w_q_norm, w_k_norm, w_idx_q_norm, w_idx_k_norm, w_o,
           positions, cu_seqlens, cos_sin_cache, *, num_heads, num_kv_heads, head_dim,
           idx_n_heads, idx_kv_heads, idx_head_dim, compress_ratio, indexer_budget,
           mrope_section, rms_norm_eps):
    install()
    from .amd.qsa_ops import qsa_op as _op

    return _op(x, w_q, w_k, w_v, w_idx_qk, w_q_norm, w_k_norm, w_idx_q_norm, w_idx_k_norm, w_o,
               positions, cu_seqlens, cos_sin_cache, num_heads=num_heads,
               num_kv_heads=num_kv_heads, head_dim=head_dim, idx_n_heads=idx_n_heads,
               idx_kv_heads=idx_kv_heads, idx_head_dim=idx_head_dim,
               compress_ratio=compress_ratio, indexer_budget=indexer_budget,
               mrope_section=mrope_section, rms_norm_eps=rms_norm_eps)


# LM head + logprobs (vLLM convention: logits.float() / T)


def chunked_vllm_logprobs(hidden_states, lm_head_weight, target_ids, *, temperature=1.0,
                          chunk_size=512, compute_entropy=False, entropy_requires_grad=True):
    install()
    from vllm.model_executor.determinism.bi_linear_rocm import bi_lm_head_logprobs

    lp = bi_lm_head_logprobs(hidden_states, lm_head_weight, target_ids,
                             temperature=temperature, chunk=max(chunk_size, 1024))
    ent = None
    if compute_entropy:
        chunks = []
        for s in range(0, hidden_states.shape[0], chunk_size):
            h = hidden_states[s:s + chunk_size]
            ctx = torch.enable_grad() if entropy_requires_grad else torch.no_grad()
            with ctx:
                logits = _lin(h, lm_head_weight).float() / float(temperature)
                lsm = F.log_softmax(logits, dim=-1)
                chunks.append(-(lsm.exp() * lsm).sum(dim=-1))
        ent = torch.cat(chunks)
    return lp, ent
