"""Trainer-side Qwen4 QSA op on ROCm.

Forward (visible) = the same image functions the BI rollout layer runs
(`Qwen4ExpQSAAttention.attend_gated` + o_proj, vLLM qwen4_exp/amd,
VLLM_BATCH_INVARIANT=1), on temporary BF16 paged caches
built per microbatch with the image's own QSA metadata builder:

  qkv = bi_linear(x, [w_q; w_k; w_v])          # qkv_proj  [9216, 2048]
  idx = bi_linear(x, w_idx_qk)                 # index_qk_proj [640, 2048]
  qsa_prepare(...)                             # norms, mRoPE, raw ring, compression, KV write
  qsa_select_paged_tokens(...)                 # BI scorer + deterministic top-k
  qsa_sparse_paged_attention(...)              # pinned launch
  out = bi_linear(attn * sigmoid(gate), w_o)   # eager BF16 glue, as the rollout's forward

Every sequence in a microbatch is a full prefill from position 0. Results do not
depend on the page sizes chosen here (pages only change addressing).

Backward = VJP of an FP32 torch reference with the forward's selected blocks
detached (straight-through: the indexer weights get no gradient, as on CUDA). The
sparse branch uses qsa_bwd.sparse_gqa_causal_dense_masked:
same candidate set as vllm_ops.py's gathered reference, gather-free, FP32 fixed-order dK/dV.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch

_BF16_PER_INT64 = 4
_ROPE_AXES = 3
_PAGE = 16
_COMP_PAGE = 16

# Rollout glue `o_proj(attn * sigmoid(gate))`. "eager" (default, required): BF16 ops, which is
# what the BI rollout computes (compiled with emulate_precision_casts=True; compiled matches eager).
# "fp32" is a debug option for a rollout compiled without that flag; never use it with BI rollouts.
GATE_MODE = os.environ.get("QWEN4_QSA_GATE", "eager")


class _CommonMeta(SimpleNamespace):
    """The CommonAttentionMetadata fields the QSA torch metadata builder reads."""

    def token_to_req_indices(self, buf: torch.Tensor) -> torch.Tensor:
        out = buf[: self.num_actual_tokens]
        out.copy_(self.token_req)
        return out


def _bi_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from vllm.model_executor.determinism.bi_linear_rocm import bi_linear

    return bi_linear(x, w)


def build_qsa_temp_state(
    cu_seqlens: torch.Tensor,
    *,
    num_kv_heads: int,
    head_dim: int,
    idx_head_dim: int,
    compress_ratio: int,
    page: int = _PAGE,
    comp_page: int = _COMP_PAGE,
) -> dict:
    """Temporary caches + metadata for one packed microbatch of full prefills."""
    from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch

    dev = cu_seqlens.device
    cu = [int(v) for v in cu_seqlens.tolist()]
    lens = [b - a for a, b in zip(cu[:-1], cu[1:])]
    nreq, T = len(lens), cu[-1]
    mp = max(max(-(-L // page) for L in lens), 1)
    cp = max(max(-(-(L // compress_ratio) // comp_page) for L in lens), 1)
    i32 = dict(dtype=torch.int32, device=dev)
    main_bt = (1 + torch.arange(nreq * mp, **i32)).view(nreq, mp)
    comp_bt = (1 + torch.arange(nreq * cp, **i32)).view(nreq, cp)
    ring_bt = (1 + torch.arange(nreq, **i32)).view(nreq, 1)
    rope_off = -(-idx_head_dim // _BF16_PER_INT64) * _BF16_PER_INT64
    bf = dict(dtype=torch.bfloat16, device=dev)
    kv = torch.zeros(1 + nreq * mp, num_kv_heads, page, 2 * head_dim, **bf)
    comp = torch.zeros(1 + nreq * cp, comp_page, 1, idx_head_dim, **bf)
    ring = torch.zeros(1 + nreq, compress_ratio, 1, rope_off + _ROPE_AXES * _BF16_PER_INT64, **bf)

    lens_t = torch.tensor(lens, **i32)
    token_req = torch.repeat_interleave(torch.arange(nreq, **i32), lens_t.long())
    starts = torch.tensor(cu[:-1], dtype=torch.long, device=dev)
    pos = torch.arange(T, dtype=torch.long, device=dev) - starts[token_req.long()]
    main_slot = main_bt[token_req.long(), pos // page].long() * page + pos % page
    qsl = torch.tensor(cu, **i32)

    def build(bt, **kw):
        cam = _CommonMeta(num_actual_tokens=T, query_start_loc_cpu=cu, query_start_loc=qsl,
                          seq_lens=lens_t, block_table_tensor=bt, slot_mapping=main_slot,
                          token_req=token_req)
        bufs = [torch.empty(T, **i32) for _ in range(3)] + [torch.empty(T, dtype=torch.long, device=dev)]
        return _build_qsa_metadata_torch(cam, *bufs, compress_ratio=compress_ratio, **kw)

    t2r, lpos, _, ring_slot = build(ring_bt, storage_block_size=compress_ratio,
                                    circular_buffer_size=compress_ratio)
    kwork = torch.empty((T + (compress_ratio - 1) * nreq) // compress_ratio, 2, **i32)
    _, _, _, comp_slot = build(comp_bt, storage_block_size=comp_page, k_work_metadata_buffer=kwork)
    return dict(T=T, lens=lens_t, qsl=qsl, main_bt=main_bt, comp_bt=comp_bt, ring_bt=ring_bt,
                kv=kv, comp=comp, ring=ring, rope_off=rope_off, main_slot=main_slot,
                t2r=t2r, lpos=lpos, ring_slot=ring_slot, comp_slot=comp_slot, kwork=kwork,
                max_len=max(lens))


def qsa_visible_forward(
    x, w_q, w_k, w_v, w_idx_qk, w_q_norm, w_k_norm, w_idx_q_norm, w_idx_k_norm, w_o,
    positions, cu_seqlens, cos_sin_cache, *, num_heads, num_kv_heads, head_dim,
    idx_n_heads, idx_kv_heads, idx_head_dim, compress_ratio, indexer_budget,
    mrope_section, rms_norm_eps, page=_PAGE, comp_page=_COMP_PAGE, return_parts=False,
):
    """The rollout layer's BI forward. Returns out [T, hidden] (and parts if asked)."""
    from vllm.models.qwen4_exp.amd.ops.qsa import (
        qsa_select_paged_tokens,
        qsa_sparse_paged_attention,
    )
    from vllm.models.qwen4_exp.amd.ops.qsa_prepare import qsa_prepare

    assert os.environ.get("VLLM_BATCH_INVARIANT") == "1", "QSA trainer op needs VLLM_BATCH_INVARIANT=1"
    assert idx_kv_heads == 1
    with torch.no_grad():
        st = build_qsa_temp_state(cu_seqlens, num_kv_heads=num_kv_heads, head_dim=head_dim,
                                  idx_head_dim=idx_head_dim, compress_ratio=compress_ratio,
                                  page=page, comp_page=comp_page)
        T = st["T"]
        qkv = _bi_linear(x, torch.cat([w_q, w_k, w_v], dim=0))
        idx = _bi_linear(x, w_idx_qk)
        proj_q, raw_k = idx.split([idx_n_heads * idx_head_dim, idx_kv_heads * idx_head_dim], dim=-1)
        pos3 = positions if positions.dim() == 2 else positions.view(1, -1).expand(_ROPE_AXES, -1)
        pos3 = pos3.to(torch.int64).contiguous()
        q_idx = x.new_empty(T, idx_n_heads, idx_head_dim)
        kv_t = st["kv"].transpose(1, 2)
        main_q, gate = qsa_prepare(
            proj_q, raw_k, pos3, cos_sin_cache, w_idx_q_norm, w_idx_k_norm, rms_norm_eps, q_idx,
            st["ring"], st["ring_slot"], st["ring_bt"], st["qsl"], st["lpos"],
            st["comp"], st["comp_slot"], st["kwork"],
            compress_ratio=compress_ratio, mrope_section=tuple(mrope_section),
            rope_pos_offset=st["rope_off"],
            main_qkv=qkv, main_q_norm_weight=w_q_norm, main_k_norm_weight=w_k_norm,
            main_eps=rms_norm_eps, main_kv_cache=kv_t, main_slot_mapping=st["main_slot"],
            main_k_scale=1.0, main_v_scale=1.0,
        )
        sel = qsa_select_paged_tokens(
            q_idx, st["comp"], st["comp_bt"], st["t2r"], st["lpos"], st["lens"],
            indexer_budget, compress_ratio, single_row_decode=False,
            max_seq_len=st["max_len"],
        )
        k_cache, v_cache = kv_t.split(head_dim, dim=-1)
        attn = qsa_sparse_paged_attention(main_q, k_cache, v_cache, sel, st["main_bt"], st["t2r"])
        flat, g = attn.view(T, -1), gate.view(T, -1)
        gated = flat * torch.sigmoid(g) if GATE_MODE == "eager" else (
            flat.float() * torch.sigmoid(g.float())).to(flat.dtype)
        out = _bi_linear(gated, w_o)
    if return_parts:
        return out, dict(sel=sel, q_idx=q_idx, main_q=main_q, gate=gate, attn=attn, lpos=st["lpos"],
                         lens=st["lens"], t2r=st["t2r"])
    return out


def selected_blocks_from_tokens(sel, lpos, t2r, lens, compress_ratio, block_topk):
    """Block ids [T, block_topk] (-1 padded) from the expanded token list of the select op."""
    complete = torch.minimum((lpos + 1) // compress_ratio, lens[t2r.long()] // compress_ratio)
    complete = complete.clamp(max=block_topk)
    cand = sel[:, : block_topk * compress_ratio : compress_ratio]
    keep = torch.arange(block_topk, device=sel.device)[None, :] < complete[:, None]
    return torch.where(keep, torch.div(cand, compress_ratio, rounding_mode="floor"),
                       torch.full_like(cand, -1)).to(torch.int32)


def qsa_op(x, w_q, w_k, w_v, w_idx_qk, w_q_norm, w_k_norm, w_idx_q_norm, w_idx_k_norm, w_o,
           positions, cu_seqlens, cos_sin_cache, *, num_heads, num_kv_heads, head_dim,
           idx_n_heads, idx_kv_heads, idx_head_dim, compress_ratio, indexer_budget,
           mrope_section, rms_norm_eps, functional_refs=None):
    """vllm_ops `qsa_op` signature. `functional_refs` = (gemma_norm_ref, partial_rope_ref,
    sparse_gqa_ref, linear); defaults to vllm_ops.py's references and bi_linear."""
    from .._recompute import visible_functional_vjp

    block_topk = indexer_budget // compress_ratio
    kw = dict(num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
              idx_n_heads=idx_n_heads, idx_kv_heads=idx_kv_heads, idx_head_dim=idx_head_dim,
              compress_ratio=compress_ratio, indexer_budget=indexer_budget,
              mrope_section=mrope_section, rms_norm_eps=rms_norm_eps)
    saved: list[torch.Tensor] = []

    def visible_op(inp, wq, wk, wv, wiqk, wqn, wkn, wiqn, wikn, wo):
        out, p = qsa_visible_forward(inp, wq, wk, wv, wiqk, wqn, wkn, wiqn, wikn, wo, positions,
                                     cu_seqlens, cos_sin_cache, return_parts=True, **kw)
        saved.clear()
        saved.append(selected_blocks_from_tokens(p["sel"], p["lpos"], p["t2r"], p["lens"],
                                                 compress_ratio, block_topk).detach())
        return out

    if functional_refs is None:
        from ..vllm_ops import (
            _apply_partial_neox_rope_ref,
            _gemma_rmsnorm_ref,
        )

        from .qsa_bwd import sparse_gqa_causal_dense_masked

        functional_refs = (_gemma_rmsnorm_ref, _apply_partial_neox_rope_ref,
                           sparse_gqa_causal_dense_masked, _bi_linear)
    norm_ref, rope_ref, attn_ref, lin = functional_refs

    def functional_op(inp, wq, wk, wv, wiqk, wqn, wkn, wiqn, wikn, wo):
        t = inp.shape[0]
        qg = lin(inp, wq).view(t, num_heads, 2, head_dim)
        q_raw, gate = qg[:, :, 0, :], qg[:, :, 1, :]
        k_raw = lin(inp, wk).view(t, num_kv_heads, head_dim)
        v_raw = lin(inp, wv).view(t, num_kv_heads, head_dim)
        q_rot = rope_ref(norm_ref(q_raw, wqn, rms_norm_eps), cos_sin_cache, positions)
        k_rot = rope_ref(norm_ref(k_raw, wkn, rms_norm_eps), cos_sin_cache, positions)
        sel = saved[0] if saved else torch.full((t, block_topk), -1, dtype=torch.int32,
                                                 device=inp.device)
        attn = attn_ref(q_rot, k_rot, v_raw, sel, cu_seqlens, compress_ratio, indexer_budget)
        gated = (attn.float() * torch.sigmoid(gate.float())).to(inp.dtype)
        return lin(gated.reshape(t, num_heads * head_dim), wo)

    return visible_functional_vjp(
        visible_op, functional_op,
        (x, w_q, w_k, w_v, w_idx_qk, w_q_norm, w_k_norm, w_idx_q_norm, w_idx_k_norm, w_o),
        version_indices=(1, 2, 3, 4, 5, 6, 7, 8, 9),
    )
