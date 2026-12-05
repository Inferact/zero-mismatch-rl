"""Gather-free differentiable QSA sparse attention for the trainer VJP.

Drop-in replacement for `vllm_ops._sparse_gqa_causal_ref` as the `sparse_gqa_ref` functional reference in
`amd.qsa_ops.qsa_op`. Only the trainer BACKWARD uses it: the visible (rollout-identical) forward is
unchanged, so trainer logprobs are unchanged.

Why: in the sparse regime (L > indexer_budget) the reference gathers K/V per 32-query chunk (`k[cand_toks]`), and
the backward of every gather is a full-length sort-based bf16 index_put(accumulate) into [L, HKV, D], summed by
autograd in bf16: ~3,200 x 4.5 ms at L=5120 (71% of the step), O(L^2/32).

What this does instead, per sequence in the sparse regime:
  * K and V are cast to fp32 ONCE; every chunk reads these fp32 leaves, so autograd accumulates dK/dV in fp32,
    chunk by chunk, in the fixed (reverse) chunk order of the single-device autograd engine; the one bf16 cast
    happens in the ToCopy backward at the end. No atomics, no scatter, no index_put.
  * Each chunk of QCHUNK queries attends DENSELY over its causal key prefix [0, qe) with a boolean mask equal to
    the reference's candidate set: tokens of the selected (complete) blocks, plus the open-group tail
    [floor(pos/r)*r, pos] when (pos+1) % r != 0, all <= pos. Masked keys get -inf, so exp() = 0 exactly: the same
    softmax distribution as the gathered reference (up to fp32 summation order). dK/dV/dQ are dense matmuls.
  * Chunks are checkpointed (only q/k/v/mask inputs live), so memory is O(QCHUNK * HQ * L) per layer in flight.
The dense regime (L <= indexer_budget) is the reference's SDPA call, unchanged.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

QCHUNK = int(os.environ.get("QWEN4_QSA_BWD_QCHUNK", 256))


def _cand_mask(sel_r: torch.Tensor, qs: int, qe: int, compress_ratio: int) -> torch.Tensor:
    """Bool [qe-qs, qe]: key j is a candidate of query p (reference semantics, see module doc)."""
    dev = sel_r.device
    ql = qe - qs
    pos = torch.arange(qs, qe, device=dev, dtype=torch.long)
    keys = torch.arange(qe, device=dev, dtype=torch.long)
    nblk = (qe + compress_ratio - 1) // compress_ratio
    blk = sel_r[qs:qe].long()
    valid = blk >= 0
    # block-level selection [ql, nblk + 1]; invalid (-1) entries go to a scratch column that is dropped
    bsel = torch.zeros(ql, nblk + 1, dtype=torch.bool, device=dev)
    bsel.scatter_(1, torch.where(valid, blk.clamp(max=nblk - 1), torch.full_like(blk, nblk)), True)
    m = bsel[:, :nblk].repeat_interleave(compress_ratio, dim=1)[:, :qe]
    tail_start = (pos // compress_ratio) * compress_ratio
    has_tail = ((pos + 1) % compress_ratio) != 0
    tail = (keys[None, :] >= tail_start[:, None]) & has_tail[:, None]
    return (m | tail) & (keys[None, :] <= pos[:, None])


def _chunk(q_slice, kf, vf, mask, scale, hkv, grp):
    ql, hq, d = q_slice.shape
    qe = mask.shape[1]
    qc = q_slice.view(ql, hkv, grp, d).float()
    s = torch.einsum("qkgd,mkd->qkgm", qc, kf[:qe]) * scale
    s = s.masked_fill(~mask[:, None, None, :], float("-inf"))
    w = torch.softmax(s, dim=-1)
    return torch.einsum("qkgm,mkd->qkgd", w, vf[:qe]).reshape(ql, hq, d).to(q_slice.dtype)


def sparse_gqa_causal_dense_masked(q, k, v, selected_blocks, cu_seqlens, compress_ratio, indexer_budget):
    """Same signature/semantics as `_sparse_gqa_causal_ref` (q [T,HQ,D], k/v [T,HKV,D], selected_blocks
    [T, block_topk] int32 -1-padded); returns [T, HQ, D] in q.dtype."""
    t, hq, d = q.shape
    hkv = k.shape[1]
    grp = hq // hkv
    scale = d ** -0.5
    cu = cu_seqlens.tolist()
    outs = []
    for r in range(len(cu) - 1):
        s, e = cu[r], cu[r + 1]
        L = e - s
        qr, kr, vr = q[s:e], k[s:e], v[s:e]
        if L <= indexer_budget:
            outs.append(F.scaled_dot_product_attention(
                qr.transpose(0, 1).unsqueeze(0), kr.transpose(0, 1).unsqueeze(0), vr.transpose(0, 1).unsqueeze(0),
                is_causal=True, scale=scale, enable_gqa=(hq != hkv)).squeeze(0).transpose(0, 1))
            continue
        sel_r = selected_blocks[s:e]
        kf, vf = kr.float(), vr.float()  # single fp32 leaf per sequence: fp32 dK/dV accumulation, one cast
        grad = torch.is_grad_enabled() and (qr.requires_grad or kr.requires_grad or vr.requires_grad)
        chunk_outs = []
        for qs in range(0, L, QCHUNK):
            qe = min(qs + QCHUNK, L)
            mask = _cand_mask(sel_r, qs, qe, compress_ratio)
            if grad:
                chunk_outs.append(_ckpt(_chunk, qr[qs:qe], kf, vf, mask, scale, hkv, grp, use_reentrant=False))
            else:
                chunk_outs.append(_chunk(qr[qs:qe], kf, vf, mask, scale, hkv, grp))
        outs.append(torch.cat(chunk_outs, dim=0))
    return torch.cat(outs, dim=0)
