# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic per-row top-k for the QSA indexer under VLLM_BATCH_INVARIANT.

One program per row, so the selection depends only on that row's scores. Ties
go to the larger column; the selected columns are written in ascending order,
then -1. A row with at most `topk` visible columns returns `0..n-1`, the same
as the dense shortcut of `top_k_per_row_decode`.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _ordered_u32(x):
    # fp32 bits -> uint32 ordered like the float values.
    bits = x.to(tl.int32, bitcast=True)
    u = bits.to(tl.uint32, bitcast=True)
    return tl.where(bits < 0, ~u, u | tl.full((), 0x80000000, tl.uint32))


@triton.jit
def _count_ge(row_ptr, stride1, end, cand, BLOCK: tl.constexpr):
    cnt = tl.zeros((), dtype=tl.int32)
    for c0 in range(0, end, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        m = cols < end
        u = _ordered_u32(tl.load(row_ptr + cols * stride1, mask=m, other=0.0))
        cnt += tl.sum((m & (u >= cand)).to(tl.int32), axis=0)
    return cnt


@triton.jit
def _qsa_det_topk_kernel(
    logits_ptr,
    stride0,
    stride1,
    row_ends_ptr,
    out_ptr,
    out_stride,
    n_cols,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    end = tl.minimum(tl.maximum(tl.load(row_ends_ptr + row), 0), n_cols)
    sel = tl.minimum(end, TOPK)
    row_ptr = logits_ptr + row.to(tl.int64) * stride0
    out_row = out_ptr + row.to(tl.int64) * out_stride
    if end > TOPK:
        # Threshold key: the largest t with #(key >= t) >= TOPK.
        thr = tl.zeros((), dtype=tl.uint32)
        for bit in tl.static_range(31, -1, -1):
            cand = thr | tl.full((), 1 << bit, tl.uint32)
            if _count_ge(row_ptr, stride1, end, cand, BLOCK) >= sel:
                thr = cand
        n_gt = tl.zeros((), dtype=tl.int32)
        n_eq = tl.zeros((), dtype=tl.int32)
        for c0 in range(0, end, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            m = cols < end
            u = _ordered_u32(tl.load(row_ptr + cols * stride1, mask=m, other=0.0))
            n_gt += tl.sum((m & (u > thr)).to(tl.int32), axis=0)
            n_eq += tl.sum((m & (u == thr)).to(tl.int32), axis=0)
        # Of the tied columns keep the (sel - n_gt) largest.
        skip_eq = n_eq - (sel - n_gt)
        eq_seen = tl.zeros((), dtype=tl.int32)
        written = tl.zeros((), dtype=tl.int32)
        for c0 in range(0, end, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            m = cols < end
            u = _ordered_u32(tl.load(row_ptr + cols * stride1, mask=m, other=0.0))
            eq = m & (u == thr)
            eq_rank = eq_seen + tl.cumsum(eq.to(tl.int32), axis=0) - 1
            take = (m & (u > thr)) | (eq & (eq_rank >= skip_eq))
            pos = written + tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(out_row + pos, cols, mask=take)
            eq_seen += tl.sum(eq.to(tl.int32), axis=0)
            written += tl.sum(take.to(tl.int32), axis=0)
    else:
        for c0 in range(0, sel, BLOCK):
            j = c0 + tl.arange(0, BLOCK)
            tl.store(out_row + j, j, mask=j < sel)
    for c0 in range(0, TOPK, BLOCK):
        j = c0 + tl.arange(0, BLOCK)
        tl.store(out_row + j, -1, mask=(j >= sel) & (j < TOPK))


def qsa_det_topk(
    logits: torch.Tensor, row_ends: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Top-`out.shape[1]` of `logits[row, :row_ends[row]]` per row; see module doc."""
    rows, topk = out.shape
    if rows == 0:
        return out
    assert logits.dtype == torch.float32 and out.dtype == torch.int32
    assert logits.shape[0] >= rows and row_ends.shape[0] >= rows
    _qsa_det_topk_kernel[(rows,)](
        logits,
        logits.stride(0),
        logits.stride(1),
        row_ends,
        out,
        out.stride(0),
        logits.shape[1],
        TOPK=topk,
        BLOCK=1024,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _qsa_det_topk_expand_kernel(
    logits_ptr,
    stride0,
    stride1,
    row_ends_ptr,
    positions_ptr,
    seq_lens_ptr,
    token_to_req_ptr,
    num_requests,
    out_ptr,
    out_stride,
    n_cols,
    TOPK: tl.constexpr,
    CR: tl.constexpr,
    OUT_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """_qsa_det_topk_kernel + _expand_qsa_indices_kernel in one program per row.

    The selection is the same; each selected block (ascending, rank r) writes its
    CR token ids at r * CR + j directly, then the open tail and -1 padding follow
    the expand kernel's rules.
    """
    row = tl.program_id(0)
    end = tl.minimum(tl.maximum(tl.load(row_ends_ptr + row), 0), n_cols)
    sel = tl.minimum(end, TOPK)
    request = tl.load(token_to_req_ptr + row)
    req_ok = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    seq_len = tl.load(seq_lens_ptr + safe_request, mask=req_ok, other=0)
    pos = tl.load(positions_ptr + row)
    complete = tl.minimum(tl.minimum((pos + 1) // CR, seq_len // CR), TOPK)
    expanded = complete * CR
    tail_start = ((pos + 1) // CR) * CR
    tail_count = (pos + 1) - tail_start
    row_ptr = logits_ptr + row.to(tl.int64) * stride0
    out_row = out_ptr + row.to(tl.int64) * out_stride
    if end > TOPK:
        thr = tl.zeros((), dtype=tl.uint32)
        for bit in tl.static_range(31, -1, -1):
            cand = thr | tl.full((), 1 << bit, tl.uint32)
            if _count_ge(row_ptr, stride1, end, cand, BLOCK) >= sel:
                thr = cand
        n_gt = tl.zeros((), dtype=tl.int32)
        n_eq = tl.zeros((), dtype=tl.int32)
        for c0 in range(0, end, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            m = cols < end
            u = _ordered_u32(tl.load(row_ptr + cols * stride1, mask=m, other=0.0))
            n_gt += tl.sum((m & (u > thr)).to(tl.int32), axis=0)
            n_eq += tl.sum((m & (u == thr)).to(tl.int32), axis=0)
        skip_eq = n_eq - (sel - n_gt)
        eq_seen = tl.zeros((), dtype=tl.int32)
        written = tl.zeros((), dtype=tl.int32)
        for c0 in range(0, end, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            m = cols < end
            u = _ordered_u32(tl.load(row_ptr + cols * stride1, mask=m, other=0.0))
            eq = m & (u == thr)
            eq_rank = eq_seen + tl.cumsum(eq.to(tl.int32), axis=0) - 1
            take = (m & (u > thr)) | (eq & (eq_rank >= skip_eq))
            rank = written + tl.cumsum(take.to(tl.int32), axis=0) - 1
            for j in tl.static_range(CR):
                tok = cols * CR + j
                tl.store(out_row + rank * CR + j,
                         tl.where((tok >= 0) & (tok < seq_len), tok, -1),
                         mask=take & (rank < complete))
            eq_seen += tl.sum(eq.to(tl.int32), axis=0)
            written += tl.sum(take.to(tl.int32), axis=0)
    else:
        for c0 in range(0, sel, BLOCK):
            r = c0 + tl.arange(0, BLOCK)
            for j in tl.static_range(CR):
                tok = r * CR + j
                tl.store(out_row + r * CR + j,
                         tl.where((tok >= 0) & (tok < seq_len), tok, -1),
                         mask=(r < sel) & (r < complete))
    # open tail after the expanded blocks, then -1 to the row width
    tl.debug_barrier()
    for c0 in range(0, OUT_W, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        toff = c - expanded
        tok = tail_start + toff
        is_tail = (toff >= 0) & (toff < tail_count) & (toff < CR - 1)
        val = tl.where(is_tail & (tok >= 0) & (tok < seq_len), tok, -1)
        # blocks the selection did not provide (never with the BI scorer) read as -1, as in expand
        lowest = tl.minimum(sel, complete) * CR
        tl.store(out_row + c, val, mask=(c < OUT_W) & (c >= lowest))


def qsa_det_topk_expand(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    block_topk: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Top-`block_topk` blocks (as in qsa_det_topk) expanded to token ids, written to `out`."""
    rows = out.shape[0]
    if rows == 0:
        return out
    _qsa_det_topk_expand_kernel[(rows,)](
        logits,
        logits.stride(0),
        logits.stride(1),
        row_ends,
        positions,
        seq_lens,
        token_to_req,
        seq_lens.shape[0],
        out,
        out.stride(0),
        logits.shape[1],
        TOPK=block_topk,
        CR=compress_ratio,
        OUT_W=out.shape[1],
        BLOCK=1024,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return out
