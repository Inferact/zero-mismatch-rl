# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-invariant Qwen GDN layer path for ROCm (VLLM_BATCH_INVARIANT=1).

forward    = in_proj_qkvz + in_proj_ba (one N-concat batch-invariant GEMM)
             -> torch.ops.vllm.qwen_gdn_attention_core_fused_norm_rocm (opaque
                custom op) -> _forward_core_rocm -> forward_core_bi
             -> out_proj
forward_core_bi = gdn_bi_core (conv + gates + L2 norm + FP32 recurrence, one
                  kernel for every batch shape) + gated_rmsnorm_bi (row-local).
Only row-local views run outside custom ops, so compiled == eager.
"""

from __future__ import annotations

import types

import torch

from vllm.logger import init_logger
from vllm.model_executor.determinism.bi_linear_rocm import link_nconcat, mm_cat2
from vllm.third_party.flash_linear_attention.ops.gdn_bi_rocm import (
    MAX_SPEC_Q,
    gated_rmsnorm_bi,
    gdn_bi_core,
)

logger = init_logger(__name__)


def setup_layer(layer) -> None:
    """Switch a QwenGatedDeltaNetAttention layer to the batch-invariant path."""
    if getattr(layer.cache_config, "use_replayssm", False):
        raise ValueError(
            "Batch-invariant GDN: ReplaySSM decode is not batch-invariant; disable it"
        )
    sc = layer.speculative_config
    if sc is not None and sc.num_speculative_tokens + 1 > MAX_SPEC_Q:
        raise ValueError(
            f"Batch-invariant GDN: num_speculative_tokens + 1 > {MAX_SPEC_Q}"
        )
    if layer.gqa_interleaved_layout:
        raise ValueError(
            "Batch-invariant GDN: only the flat [q, k, v, z] layout is supported"
        )
    if layer.tp_size != 1:
        raise ValueError("Batch-invariant GDN: TP=1 only")
    layer._gdn_bi_rocm = True
    layer.enable_packed_recurrent_decode = False
    layer.enable_fused_gdn_spec_decode = False
    layer.use_replayssm = False
    layer.use_aiter_fused_gdn_decode = False
    layer._fused_gdn_gated_rms_norm = None
    # No in-kernel prefill checkpoint export: the scheduler splits prefills at
    # cache block boundaries instead, and the state after any token is exact.
    layer._checkpoint_alignment = None
    layer._forward_method = types.MethodType(forward_bi, layer)
    # in_proj_qkvz and in_proj_ba read the same input: one N-concat GEMM.
    # Both params keep their identity (views into one buffer); the bits equal
    # two separate batch-invariant linears.
    link_nconcat(layer.in_proj_qkvz, layer.in_proj_ba)
    logger.info_once("Batch-invariant GDN (ROCm): in_proj nconcat=on")


def forward_bi(self, hidden_states: torch.Tensor) -> torch.Tensor:
    num_tokens = hidden_states.size(0)
    n_qkvz = self.in_proj_qkvz.weight.shape[0]
    qkvz, ba = mm_cat2(
        hidden_states, self.in_proj_qkvz.weight, self.in_proj_ba.weight
    ).split([n_qkvz, self.in_proj_ba.weight.shape[0]], dim=-1)
    normed = torch.empty(
        (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    from vllm.utils.torch_utils import _encode_layer_name

    torch.ops.vllm.qwen_gdn_attention_core_fused_norm_rocm(
        qkvz.view(num_tokens, -1),
        ba.view(num_tokens, -1),
        normed,
        layer_name=_encode_layer_name(self.prefix),
    )
    output, _ = self.out_proj(normed.flatten(-2))
    return output


def _norm_activation(layer) -> str:
    act = getattr(layer.norm, "activation", "sigmoid")
    assert act in ("sigmoid", "silu", "swish"), act
    return "sigmoid" if act == "sigmoid" else "silu"


def forward_core_bi(self, qkvz, ba, z_out, core_attn_out) -> None:
    """Called from _forward_core_rocm. Writes the gated-normed output into
    core_attn_out ([T, HV, V]); z_out is unused (z is read in place from qkvz)."""
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    md = get_forward_context().attn_metadata
    md = md.get(self.prefix) if isinstance(md, dict) else None
    if md is None:  # profile / dummy run
        return
    if md.checkpoint is not None:
        raise RuntimeError(
            "Batch-invariant GDN: prefill checkpoint export is not supported"
        )
    T = md.num_actual_tokens
    nseq = md.num_decodes + md.num_prefills
    spec = md.spec_sequence_masks is not None
    if T == 0 or (nseq == 0 and not spec):
        return
    HV = self.num_v_heads // self.tp_size
    V = self.head_v_dim
    qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
    mixed_qkv = qkvz[:T, :qkv_size]
    z = qkvz[:T, qkv_size:].view(T, HV, V)
    b, a = self.split_ba(ba[:T])

    kv = self.kv_cache
    conv_state = kv[0] if is_conv_state_dim_first() else kv[0].transpose(-1, -2)
    ssm_state = kv[1]
    cu = md.non_spec_query_start_loc[: nseq + 1] if nseq > 0 else None
    has_init = md.has_initial_state if md.num_prefills > 0 else None
    conv_w = self.conv1d.weight.view(
        self.conv1d.weight.size(0), self.conv1d.weight.size(2)
    )

    core = torch.empty(
        (T, HV, V), dtype=core_attn_out.dtype, device=core_attn_out.device
    )
    kw = dict(
        num_k_heads=self.num_k_heads // self.tp_size,
        head_k_dim=self.head_k_dim,
        head_v_dim=V,
        conv_state=conv_state,
        ssm_state=ssm_state,
    )
    if not spec:
        gdn_bi_core(
            mixed_qkv, a, b, conv_w, self.A_log, self.dt_bias, cu, out=core,
            state_indices=md.non_spec_state_indices_tensor,
            has_initial_state=has_init, **kw,
        )
    else:
        # MTP verify (same kernel, spec mode) for spec sequences; non-spec
        # (prefill) sequences as usual. Each program is one sequence, so
        # splitting into two launches is batch-invariant.
        ns = md.num_spec_decodes
        scu = md.spec_query_start_loc[: ns + 1]
        sidx = md.spec_state_indices_tensor[:ns]
        nacc = md.num_accepted_tokens[:ns]
        if nseq == 0:  # pure spec batch: spec tokens are rows [0, n) in order
            gdn_bi_core(
                mixed_qkv, a, b, conv_w, self.A_log, self.dt_bias, scu, out=core,
                state_indices=sidx, num_accepted_tokens=nacc, **kw,
            )
        else:
            si, ni = md.spec_token_indx, md.non_spec_token_indx
            o_s, _ = gdn_bi_core(
                mixed_qkv.index_select(0, si), a.index_select(0, si).contiguous(),
                b.index_select(0, si).contiguous(), conv_w, self.A_log,
                self.dt_bias, scu, state_indices=sidx,
                num_accepted_tokens=nacc, **kw,
            )
            o_n, _ = gdn_bi_core(
                mixed_qkv.index_select(0, ni), a.index_select(0, ni).contiguous(),
                b.index_select(0, ni).contiguous(), conv_w, self.A_log,
                self.dt_bias, cu, state_indices=md.non_spec_state_indices_tensor,
                has_initial_state=has_init, **kw,
            )
            core.index_copy_(0, si, o_s)
            core.index_copy_(0, ni, o_n)
    gated_rmsnorm_bi(
        core, z, self.norm.weight, self.norm.eps, _norm_activation(self),
        out=core_attn_out[:T],
    )
