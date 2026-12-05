# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Faster softmax top-k for 256 experts under VLLM_BATCH_INVARIANT on ROCm.

Bitwise equal to the C++ topkGating<8, 256, ...> for BF16 router logits: per row, 32
lanes x 8 contiguous logits; exact max; expf (ocml); lane sums in order j = 0..7, then
the XOR butterfly 16, 8, 4, 2, 1; p = e * (1 / sum); NaN/Inf -> 0; 8 argmax rounds
(ties -> lowest expert); renormalized with the selections summed in order. Also writes
token_expert_indices (k * M + row) and -1 ids for padding rows, as the C++ op does.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _exp(x):
    return tl.extra.hip.libdevice.exp(x)


@triton.jit(do_not_specialize=["stride_l", "M"])
def _gate_kernel(logits_ptr, stride_l, w_ptr, ids_ptr, tei_ptr, pad_ptr, M,
                 TOPK: tl.constexpr, RENORM: tl.constexpr, HAS_PAD: tl.constexpr):
    NE: tl.constexpr = 256
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    col = tl.arange(0, NE)
    base = logits_ptr + row.to(tl.int64) * stride_l
    x = tl.load(base + col).to(tl.float32)
    rmax = tl.max(x, axis=0)  # max is exact in any order
    # lane t holds experts t*8 .. t*8+7 and adds them in order j = 0..7
    s = _exp(tl.load(base + lane * 8).to(tl.float32) - rmax)
    for j in tl.static_range(1, 8):
        s = s + _exp(tl.load(base + lane * 8 + j).to(tl.float32) - rmax)
    # XOR butterfly 16, 8, 4, 2, 1 == pairwise sums of halves
    s = tl.sum(tl.reshape(s, (2, 16)), axis=0)
    s = tl.sum(tl.reshape(s, (2, 8)), axis=0)
    s = tl.sum(tl.reshape(s, (2, 4)), axis=0)
    s = tl.sum(tl.reshape(s, (2, 2)), axis=0)
    tot = tl.sum(tl.reshape(s, (2, 1)), axis=0)  # [1]
    recip = tl.math.div_rn(tl.full(tot.shape, 1.0, tl.float32), tot)
    p = _exp(x - rmax) * recip
    p = tl.where((p != p) | (tl.abs(p) == float("inf")), 0.0, p)
    kcol = tl.arange(0, TOPK)
    w = tl.zeros((TOPK,), tl.float32)
    ids = tl.zeros((TOPK,), tl.int32)
    sel_sum = tl.zeros((1,), tl.float32)
    for k in tl.static_range(TOPK):
        best = tl.max(p, axis=0)
        eidx = tl.min(tl.where(p == best, col, NE), axis=0)  # ties -> lowest expert
        p = tl.where(col == eidx, -10000.0, p)
        sel_sum = sel_sum + best
        w = tl.where(kcol == k, best, w)
        ids = tl.where(kcol == k, eidx, ids)
    if RENORM:
        denom = tl.where(sel_sum > 0.0, sel_sum, 1.0)
        scale = tl.math.div_rn(tl.full(denom.shape, 1.0, tl.float32), denom)
    else:
        scale = tl.full(sel_sum.shape, 1.0, tl.float32)
    if HAS_PAD:
        ids = tl.where(tl.load(pad_ptr + row) != 0, -1, ids)
    tl.store(w_ptr + row * TOPK + kcol, w * scale)
    tl.store(ids_ptr + row * TOPK + kcol, ids)
    tl.store(tei_ptr + row * TOPK + kcol, kcol * M + row)




def supported(topk_weights, topk_indices, gating_output) -> bool:
    return (
        gating_output.dim() == 2
        and gating_output.shape[1] == 256
        and gating_output.dtype == torch.bfloat16
        and gating_output.stride(1) == 1
        and topk_indices.shape[-1] == 8
        and topk_indices.dtype == torch.int32
        and topk_weights.dtype == torch.float32
    )


def topk_softmax_bi(topk_weights, topk_indices, token_expert_indices, gating_output,
                    renormalize=False, is_padding=None):
    M = gating_output.shape[0]
    pad = is_padding if is_padding is not None else topk_indices
    _gate_kernel[(M,)](gating_output, gating_output.stride(0), topk_weights, topk_indices,
                       token_expert_indices, pad, M, TOPK=8, RENORM=renormalize,
                       HAS_PAD=is_padding is not None, num_warps=4, enable_fp_fusion=False)
    return topk_weights, topk_indices
