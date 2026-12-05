# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-invariant HyperConnection kernels for the AMD (ROCm) Qwen4 model, Triton.

Used under VLLM_BATCH_INVARIANT by GatedResidual (amd/hyperconnection.py); the
training side can call the same functions to get bitwise-identical HC outputs.

  bi_hc_down_silu(xn, w_down, rank, n_inject) -> (lowrank, injection)
      xn [M, K=HC*H] bf16, w_down [N, K] bf16 (N = rank + n_inject + pad, the
      merged down|inject weight). lowrank = bf16(silu(acc[:, :rank] / HC)),
      injection = bf16(acc[:, rank:rank + n_inject]).
      acc = sum over a FIXED number of K splits (SPLITK), each split summed over
      fixed BLOCK_K steps in K order, splits added in index order 0..SPLITK-1 in
      fp32. Neither SPLITK nor BLOCK_K nor the MFMA shape depend on M; only the
      launch mode (split partials + reduce kernel, or all splits in one program)
      and BLOCK_M / BLOCK_N may, and both modes do the same fp32 arithmetic.

  bi_hc_up_gate_mix(lowrank, xn, w_up) -> block_input
      block_input[m, j] = (sum_{s=0..HC-1} sigmoid(bf16(lowrank[m] . w_up[s*H+j]))
                           * xn[m, s*H+j]) / HC, without materializing the gate.
      K = rank (256) in fixed BLOCK_K steps; streams in order 0..HC-1 (as
      ops/hc.py _hc_gate_mix does).

A row's output is bitwise independent of M and of the M-adaptive launch
config. Pinned for every launch: BLOCK_K, SPLITK, matrix_instr_nonkdim=16,
kpack=1, no FP contraction.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

# ---- pinned constants (changing any of these changes the bits) -------------
DOWN_SPLITK = 8
DOWN_BK = 64
UP_BK = 64
NONKDIM = 16
KPACK = 1

# ---- M-adaptive launch configs (the bits do not depend on these) -----------
# down: (max M, mode, BM, BN, warps, stages); mode "split" = partials + reduce,
# "fused" = all splits in one program.
# Tuned on MI355X with cold weights. Deep pipelining (num_stages 6-8) hides the
# latency of the 16 dependent BK steps per split at decode (us per site at
# M=32: down 15.0 -> 7.7, up 12.1 -> 9.7).
DOWN_CONFIGS = [
    (16, "split", 16, 16, 2, 8),
    (32, "split", 32, 16, 2, 8),
    (64, "split", 32, 32, 4, 6),
    (128, "split", 32, 64, 4, 6),
    (256, "split", 64, 64, 8, 4),
    (512, "split", 128, 64, 8, 4),
    (1024, "split", 128, 128, 8, 4),
    (2048, "split", 64, 128, 4, 2),
    (4096, "split", 128, 64, 8, 2),
    (1 << 62, "split", 128, 128, 4, 2),
]
# up_gate_mix: (max M, BM, BN, warps, stages[, "x4"]); "x4" = _up_gate_mix4_kernel
# (4 streams in one interleaved dot, same bits). us per site: 5.1 @1, 5.8 @32,
# 6.3 @64, 7.7 @128 (x4); 10.8 @256, 17.1 @1K, 54 @4K, 198 @16K.
UP_CONFIGS = [
    (64, 16, 16, 2, 1, "x4"),
    (128, 32, 16, 4, 1, "x4"),
    (256, 16, 32, 1, 1),
    (512, 16, 32, 1, 2),
    (1024, 64, 16, 2, 1),
    (4096, 64, 128, 4, 1),
    (1 << 62, 64, 64, 2, 1),
]
# FMA contraction must be off: with it on, `out += sigmoid(g) * x` contracts
# differently per tile config on gfx950, which breaks batch invariance.
FP_FUSION = False


@triton.jit
def _silu_inj_store(
    acc,
    offs_m,
    offs_n,
    M,
    lr_ptr,
    inj_ptr,
    s_lr,
    s_inj,
    R: tl.constexpr,
    NI: tl.constexpr,
    HC: tl.constexpr,
):
    rows = offs_m[:, None].to(tl.int64)
    cols = offs_n[None, :]
    mrow = offs_m[:, None] < M
    x = acc / HC
    y = x * tl.sigmoid(x)
    tl.store(
        lr_ptr + rows * s_lr + cols,
        y.to(lr_ptr.dtype.element_ty),
        mask=mrow & (cols < R),
    )
    if NI > 0:
        icol = cols - R
        tl.store(
            inj_ptr + rows * s_inj + icol,
            acc.to(inj_ptr.dtype.element_ty),
            mask=mrow & (cols >= R) & (icol < NI),
        )


@triton.jit
def _down_kernel(
    x_ptr,
    w_ptr,
    p_ptr,
    lr_ptr,
    inj_ptr,
    M,
    N,
    s_xm,
    s_wn,
    s_ps,
    s_pm,
    s_lr,
    s_inj,
    K: tl.constexpr,
    SPLITK: tl.constexpr,
    BK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    R: tl.constexpr,
    NI: tl.constexpr,
    HC: tl.constexpr,
    FUSED: tl.constexpr,
):
    KS: tl.constexpr = K // SPLITK
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N
    x_base = x_ptr + offs_m[:, None].to(tl.int64) * s_xm + offs_k[None, :]
    w_base = w_ptr + offs_n[None, :].to(tl.int64) * s_wn + offs_k[:, None]
    if FUSED:
        total = tl.zeros([BM, BN], dtype=tl.float32)
        for s in tl.static_range(SPLITK):
            acc = tl.zeros([BM, BN], dtype=tl.float32)
            for kk in range(0, KS, BK):
                k0 = s * KS + kk
                a = tl.load(x_base + k0, mask=m_mask[:, None], other=0.0)
                b = tl.load(w_base + k0, mask=n_mask[None, :], other=0.0)
                acc = tl.dot(a, b, acc)
            total += acc
        _silu_inj_store(
            total, offs_m, offs_n, M, lr_ptr, inj_ptr, s_lr, s_inj, R, NI, HC
        )
    else:
        s = tl.program_id(2)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for kk in range(0, KS, BK):
            k0 = s * KS + kk
            a = tl.load(x_base + k0, mask=m_mask[:, None], other=0.0)
            b = tl.load(w_base + k0, mask=n_mask[None, :], other=0.0)
            acc = tl.dot(a, b, acc)
        p = p_ptr + s * s_ps + offs_m[:, None].to(tl.int64) * s_pm + offs_n[None, :]
        tl.store(p, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _down_reduce_kernel(
    p_ptr,
    lr_ptr,
    inj_ptr,
    M,
    N,
    s_ps,
    s_pm,
    s_lr,
    s_inj,
    SPLITK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    R: tl.constexpr,
    NI: tl.constexpr,
    HC: tl.constexpr,
):
    offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
    offs_n = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    p = p_ptr + offs_m[:, None].to(tl.int64) * s_pm + offs_n[None, :]
    total = tl.zeros([BM, BN], dtype=tl.float32)
    for s in tl.static_range(SPLITK):
        total += tl.load(p + s * s_ps, mask=mask, other=0.0)
    _silu_inj_store(total, offs_m, offs_n, M, lr_ptr, inj_ptr, s_lr, s_inj, R, NI, HC)


def _pick(table, m):
    return next(c for c in table if m <= c[0])


def bi_hc_down_silu(
    xn: torch.Tensor,
    w_down: torch.Tensor,
    rank: int,
    n_inject: int,
    hc_count: int = 4,
    config=None,
):
    """Returns (lowrank [M, rank] bf16, injection [M, n_inject] bf16 or None)."""
    assert xn.dim() == 2 and xn.stride(1) == 1 and w_down.stride(1) == 1
    M, K = xn.shape
    N = w_down.shape[0]
    assert w_down.shape[1] == K and rank + n_inject <= N
    assert K % (DOWN_SPLITK * DOWN_BK) == 0, (K, DOWN_SPLITK, DOWN_BK)
    lowrank = xn.new_empty(M, rank)
    inj = xn.new_empty(M, max(n_inject, 1))
    if M == 0:
        return lowrank, (inj[:, :n_inject] if n_inject else None)
    Nc = rank + n_inject  # columns we need (skip the pad rows of w_down)
    _, mode, bm, bn, warps, stages = config or _pick(DOWN_CONFIGS, M)
    common = dict(
        K=K,
        SPLITK=DOWN_SPLITK,
        BK=DOWN_BK,
        BM=bm,
        BN=bn,
        R=rank,
        NI=n_inject,
        HC=hc_count,
        num_warps=warps,
        num_stages=stages,
        matrix_instr_nonkdim=NONKDIM,
        kpack=KPACK,
        enable_fp_fusion=FP_FUSION,
    )
    gm, gn = triton.cdiv(M, bm), triton.cdiv(Nc, bn)
    if mode == "fused":
        _down_kernel[(gm, gn)](
            xn,
            w_down,
            xn,
            lowrank,
            inj,
            M,
            Nc,
            xn.stride(0),
            w_down.stride(0),
            0,
            0,
            lowrank.stride(0),
            inj.stride(0),
            FUSED=True,
            **common,
        )
    else:
        part = torch.empty(DOWN_SPLITK, M, Nc, device=xn.device, dtype=torch.float32)
        _down_kernel[(gm, gn, DOWN_SPLITK)](
            xn,
            w_down,
            part,
            lowrank,
            inj,
            M,
            Nc,
            xn.stride(0),
            w_down.stride(0),
            part.stride(0),
            part.stride(1),
            lowrank.stride(0),
            inj.stride(0),
            FUSED=False,
            **common,
        )
        rbm, rbn = 16, 64
        _down_reduce_kernel[(triton.cdiv(M, rbm), triton.cdiv(Nc, rbn))](
            part,
            lowrank,
            inj,
            M,
            Nc,
            part.stride(0),
            part.stride(1),
            lowrank.stride(0),
            inj.stride(0),
            SPLITK=DOWN_SPLITK,
            BM=rbm,
            BN=rbn,
            R=rank,
            NI=n_inject,
            HC=hc_count,
            num_warps=4,
            enable_fp_fusion=FP_FUSION,
        )
    return lowrank, (inj[:, :n_inject] if n_inject else None)


@triton.jit
def _up_gate_mix_kernel(
    lr_ptr,
    w_ptr,
    x_ptr,
    out_ptr,
    M,
    s_lr,
    s_w,
    s_x,
    s_out,
    H: tl.constexpr,
    R: tl.constexpr,
    HC: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m[:, None] < M
    rows = offs_m[:, None].to(tl.int64)
    out = tl.zeros([BM, BN], dtype=tl.float32)
    for s in tl.static_range(HC):
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in tl.static_range(0, R, BK):
            a = tl.load(
                lr_ptr + rows * s_lr + k0 + offs_k[None, :], mask=m_mask, other=0.0
            )
            b = tl.load(
                w_ptr
                + (s * H + offs_n[None, :]).to(tl.int64) * s_w
                + k0
                + offs_k[:, None]
            )
            acc = tl.dot(a, b, acc)
        g = acc.to(lr_ptr.dtype.element_ty).to(tl.float32)
        x = tl.load(
            x_ptr + rows * s_x + s * H + offs_n[None, :], mask=m_mask, other=0.0
        )
        out += tl.sigmoid(g) * x.to(tl.float32)
    out /= HC
    tl.store(
        out_ptr + rows * s_out + offs_n[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=m_mask,
    )


@triton.jit
def _up_gate_mix4_kernel(
    lr_ptr,
    w_ptr,
    x_ptr,
    out_ptr,
    M,
    s_lr,
    s_w,
    s_x,
    s_out,
    H: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Same arithmetic as _up_gate_mix_kernel (HC=4), but the 4 streams' gate
    GEMMs run as ONE dot with interleaved columns j = n*4 + s (4 dependent K
    steps instead of 16). Per element the K order / MFMA is unchanged; the
    stream sum is done explicitly in order 0,1,2,3."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    j = tl.arange(0, 4 * BN)
    n = pid_n * BN + j // 4
    st = j % 4
    wrow = (st * H + n).to(tl.int64)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m[:, None] < M
    rows = offs_m[:, None].to(tl.int64)
    acc = tl.zeros([BM, 4 * BN], dtype=tl.float32)
    for k0 in tl.static_range(0, R, BK):
        a = tl.load(lr_ptr + rows * s_lr + k0 + offs_k[None, :], mask=m_mask, other=0.0)
        b = tl.load(w_ptr + wrow[None, :] * s_w + k0 + offs_k[:, None])
        acc = tl.dot(a, b, acc)
    g = acc.to(lr_ptr.dtype.element_ty).to(tl.float32)
    x = tl.load(x_ptr + rows * s_x + (st * H + n)[None, :], mask=m_mask, other=0.0)
    t = tl.sigmoid(g) * x.to(tl.float32)  # [BM, 4*BN], column = n*4 + s
    t = tl.reshape(t, [BM, BN, 2, 2])  # (n, s_hi, s_lo); s = 2*s_hi + s_lo
    t_lo0, t_lo1 = tl.split(t)  # s_lo = 0 / 1 -> [BM, BN, 2] over s_hi
    t0, t2 = tl.split(t_lo0)  # s = 0, 2
    t1, t3 = tl.split(t_lo1)  # s = 1, 3
    out = tl.zeros([BM, BN], dtype=tl.float32)
    out += t0
    out += t1
    out += t2
    out += t3
    out /= 4
    offs_n = pid_n * BN + tl.arange(0, BN)
    tl.store(
        out_ptr + rows * s_out + offs_n[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=m_mask,
    )


def bi_hc_up_gate_mix(
    lowrank: torch.Tensor,
    xn: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int = 4,
    config=None,
) -> torch.Tensor:
    assert lowrank.stride(1) == 1 and xn.stride(1) == 1 and w_up.stride(1) == 1
    M, width = xn.shape
    R = lowrank.shape[1]
    H = width // hc_count
    assert w_up.shape == (width, R) and R % UP_BK == 0
    out = xn.new_empty(M, H)
    if M == 0:
        return out
    cfg = config or _pick(UP_CONFIGS, M)
    _, bm, bn, warps, stages = cfg[:5]
    assert H % bn == 0
    if len(cfg) > 5 and cfg[5] == "x4" and hc_count == 4:
        _up_gate_mix4_kernel[(triton.cdiv(M, bm), H // bn)](
            lowrank,
            w_up,
            xn,
            out,
            M,
            lowrank.stride(0),
            w_up.stride(0),
            xn.stride(0),
            out.stride(0),
            H=H,
            R=R,
            BM=bm,
            BN=bn,
            BK=UP_BK,
            num_warps=warps,
            num_stages=stages,
            matrix_instr_nonkdim=NONKDIM,
            kpack=KPACK,
            enable_fp_fusion=FP_FUSION,
        )
        return out
    _up_gate_mix_kernel[(triton.cdiv(M, bm), H // bn)](
        lowrank,
        w_up,
        xn,
        out,
        M,
        lowrank.stride(0),
        w_up.stride(0),
        xn.stride(0),
        out.stride(0),
        H=H,
        R=R,
        HC=hc_count,
        BM=bm,
        BN=bn,
        BK=UP_BK,
        num_warps=warps,
        num_stages=stages,
        matrix_instr_nonkdim=NONKDIM,
        kpack=KPACK,
        enable_fp_fusion=FP_FUSION,
    )
    return out


# ---- torch custom ops (opaque to torch.compile / safe in HIP graphs) -------
def _down_op(
    xn: torch.Tensor, w_down: torch.Tensor, rank: int, n_inject: int, hc_count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    lr, inj = bi_hc_down_silu(xn, w_down, rank, n_inject, hc_count)
    if inj is None:
        inj = xn.new_empty(xn.shape[0], 0)
    return lr, inj


def _down_op_fake(xn, w_down, rank, n_inject, hc_count):
    return xn.new_empty(xn.shape[0], rank), xn.new_empty(xn.shape[0], n_inject)


def _up_op(
    lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor, hc_count: int
) -> torch.Tensor:
    return bi_hc_up_gate_mix(lowrank, xn, w_up, hc_count)


def _up_op_fake(lowrank, xn, w_up, hc_count):
    return xn.new_empty(xn.shape[0], xn.shape[1] // hc_count)


direct_register_custom_op(
    op_name="qwen4_bi_hc_down_silu", op_func=_down_op, fake_impl=_down_op_fake
)
direct_register_custom_op(
    op_name="qwen4_bi_hc_up_gate_mix", op_func=_up_op, fake_impl=_up_op_fake
)

__all__ = ["bi_hc_down_silu", "bi_hc_up_gate_mix"]
