# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-invariant MoE for Qwen4-35B-A3B on ROCm (gfx950).

Under VLLM_BATCH_INVARIANT=1 on ROCm, fused_moe.get_default_config uses bi_moe_config() for the BF16 E256 / I512 / H2048
shape: a per-token-count tile table instead of the single fixed batch-invariant tile. SPLIT_K stays 1 and the MFMA is
pinned, so every row keeps one K order (see the TABLE comment); with COMPILE pinned (no FMA contraction, fixed MFMA 16)
every tile is bitwise equal to every other. Other shapes, other platforms and non-BI runs are untouched.
Also provides the fused w13 GEMM + SiLU-and-mul kernel used by the batch-invariant MoE path.
"""

import torch
import triton
import triton.language as tl

E, N_I, K_H = 256, 512, 2048
BLOCK_K = 32
# Triton compile options pinned for every bucket: FMA contraction and the auto-selected MFMA shape can change bits across tiles.
COMPILE = {"enable_fp_fusion": False, "matrix_instr_nonkdim": 16, "kpack": 1}
# (max tokens, (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, waves_per_eu)); gfx950.
# T <= 128 buckets are tuned for decode under HIP graphs. An optional third element gives per-GEMM
#   (BLOCK_N, BLOCK_K, num_warps, num_stages, waves_per_eu) for the w13 (GEMM1) and w2 (GEMM2) launches; BLOCK_M is shared
#   (moe_align_block_size pads to it once). Applied in invoke_fused_moe_triton_kernel via per_gemm_config().
#
# Why per-bucket tiles cannot change bits (structural):
# - The BF16 path of fused_moe_kernel accumulates `accumulator = tl.dot(a, b, acc=accumulator)` over K-tiles in ascending K,
#   into ONE fp32 accumulator per output element; SPLIT_K = 1, no atomics, no cross-program reduction.
# - matrix_instr_nonkdim=16 and kpack=1 are pinned for every bucket, so every tile compiles to the same MFMA
#   (v_mfma_f32_16x16x32_bf16, verified in the amdgcn); BLOCK_K only sets how many of those K-steps one loop
#   iteration issues, never their order. BLOCK_M/BLOCK_N/num_warps/GROUP_SIZE_M only regroup independent output elements;
#   num_stages/waves_per_eu are scheduling.
# - enable_fp_fusion=False: no FMA contraction in the epilogue (topk-weight multiply / cast).
# - Per-GEMM tiles change nothing in this argument: each GEMM is its own launch of the same kernel with the same pins.
# Measured too: every candidate tile bitwise == the reference at T=1..16384, uniform + skewed routing.
TABLE = (
    (1, (16, 64, 256, 4, 3, 2)),
    (8, (16, 128, 64, 4, 2, 0)),
    (128, (16, 64, 64, 4, 3, 0), {"w13": (32, 256, 4, 3, 0), "w2": (64, 64, 4, 3, 0)}),
    (512, (64, 256, 32, 4, 2, 0)),
    (2048, (128, 128, 32, 8, 2, 0)),
    (1 << 62, (128, 256, 32, 4, 2, 0)),
)
_PER_GEMM_KEY = "qwen4_bi_per_gemm"  # private config key, consumed (always popped) by the invoke wrapper


def _knobs(bn, bk, w, s, wpe):
    return {"BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "num_warps": w, "num_stages": s, "waves_per_eu": wpe}


def tile(M):
    for row in TABLE:
        mx, (bm, bn, bk, w, s, wpe) = row[0], row[1]
        if M <= mx:
            cfg = {"BLOCK_SIZE_M": bm, "GROUP_SIZE_M": 8, "SPLIT_K": 1, **_knobs(bn, bk, w, s, wpe), **COMPILE}
            if len(row) > 2:
                cfg[_PER_GEMM_KEY] = {k: _knobs(*v) for k, v in row[2].items()}
            return cfg


def per_gemm_config(config, B):
    """Config for one fused_moe GEMM launch: strip the private key; apply the w13/w2 override for the Qwen4 BF16 shape."""
    if _PER_GEMM_KEY not in config:
        return config
    config = dict(config)
    over = config.pop(_PER_GEMM_KEY)
    if B.dim() == 3 and B.shape[0] == E:
        which = "w13" if B.shape[1] == 2 * N_I and B.shape[2] == K_H else ("w2" if B.shape[1] == K_H and B.shape[2] == N_I else None)
        if which in over:
            config.update(over[which])
    return config


def bi_moe_config(M, E_, N, K, dtype, block_shape=None):
    """Batch-invariant config for the Qwen4 BF16 MoE shape (per-token-count tile from TABLE), else None."""
    if E_ == E and N == N_I and K == K_H and dtype is None and block_shape is None:
        return tile(M)
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Fused w13 GEMM + SiluAndMul (bitwise == w13 launch + torch.ops._C.silu_and_mul). Used by TritonExperts.apply and
# fused_experts_impl (fused_moe._qwen4_bi_fused_silu) only when fused_w13_silu_ok accepts the launch.
# Bits: GEMM columns keep the BF16 fused_moe_kernel K loop and pins (argument above); activation = C++ act_and_mul
# rounding (silu rounded to BF16, then BF16 product), checked exhaustively over all 65,536 BF16 inputs.
# ---------------------------------------------------------------------------------------------------------------------


def fused_w13_silu_ok(B, config) -> bool:
    """True only for the Qwen4 BF16 w13 shape with a config from this module's table (pinned MFMA / no FMA fusion), so
    the fused kernel's bit-equality is structural. Anything else keeps the unfused path."""
    return (B.dim() == 3 and tuple(B.shape) == (E, 2 * N_I, K_H) and B.dtype == torch.bfloat16
            and all(config.get(k) == v for k, v in COMPILE.items())
            and all(k in config for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M",
                                          "num_warps", "num_stages")))


SILU_KEY = "qwen4_bi_silu"  # optional private config key: tile overrides for the fused launch


@triton.jit
def fused_moe_w13_silu_kernel(
    a_ptr, b_ptr, c_ptr, topk_weights_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_post_padded_ptr,
    I, K, EM, num_valid_tokens,
    stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
    naive_block_assignment: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr, top_k: tl.constexpr, compute_type: tl.constexpr,
):
    # program -> (pid_m, pid_n): same grouped ordering as fused_moe_kernel, over the I activation columns
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(I, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    if not naive_block_assignment:
        offs_token_id = pid_m * BLOCK_SIZE_M + offs
        offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    else:
        offs_token = tl.where(offs == 0, pid_m, num_valid_tokens)
    offs_token = offs_token.to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < I)

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        # unfused: the w13 GEMM writes zeros, silu(0) * 0 = 0
        tl.store(c_ptrs, tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type), mask=c_mask)
        return

    offs_g = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % I  # gate rows of w13
    offs_u = offs_g + I  # up rows of w13
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak)
    bg_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_g[None, :] * stride_bn)
    bu_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_u[None, :] * stride_bn)

    acc_g = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        kmask = offs_k < K - k * BLOCK_SIZE_K
        a = tl.load(a_ptrs, mask=token_mask[:, None] & kmask[None, :], other=0.0)
        bg = tl.load(bg_ptrs, mask=kmask[:, None], other=0.0)
        bu = tl.load(bu_ptrs, mask=kmask[:, None], other=0.0)
        # exactly the BF16 path of fused_moe_kernel: `accumulator += tl.dot(a, b)`
        acc_g += tl.dot(a, bg)
        acc_u += tl.dot(a, bu)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        bg_ptrs += BLOCK_SIZE_K * stride_bk
        bu_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:  # as fused_moe_kernel: fp32 multiply before the cast
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        acc_g *= moe_weight[:, None]
        acc_u *= moe_weight[:, None]
    # the BF16 values the unfused w13 GEMM stores into cache1
    g = acc_g.to(compute_type).to(tl.float32)
    u = acc_u.to(compute_type).to(tl.float32)
    # C++ act_and_mul: silu in fp32, rounded to BF16, then the BF16 product
    s = (g / (1.0 + tl.exp(-g))).to(compute_type).to(tl.float32)
    tl.store(c_ptrs, (s * u).to(compute_type), mask=c_mask)


_PINS = ("enable_fp_fusion", "matrix_instr_nonkdim", "kpack", "waves_per_eu")


def silu_config(config):
    """Fused-launch tile from the (per-GEMM-resolved) w13 config: same BM/GROUP_M/pins; BN halved so a program holds
    the same number of accumulator elements (gate + up) as the unfused w13 tile. SILU_KEY overrides any field."""
    c = {k: v for k, v in config.items() if k != SILU_KEY}
    c["BLOCK_SIZE_N"] = max(16, c["BLOCK_SIZE_N"] // 2)
    c.update(config.get(SILU_KEY, {}))
    return c


def fused_w13_silu(A, B, C2, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded,
                   mul_routed_weight, top_k, config, compute_type=tl.bfloat16):
    """cache2 = silu_and_mul(w13 GEMM). A [M, K] bf16, B = w13 [E, 2I, K] bf16, C2 [M*top_k, I] (or [M, top_k, I]).
    config: the resolved w13 config of the unfused launch (BLOCK_SIZE_M must match the moe_align padding)."""
    assert A.dtype == B.dtype == torch.bfloat16 and fused_w13_silu_ok(B, config), "not a Qwen4 batch-invariant table w13 launch"
    assert topk_weights is not None or not mul_routed_weight
    c = silu_config(config)
    I, K = B.size(1) // 2, B.size(2)
    C2v = C2.view(-1, I)
    M = A.size(0)
    num_tokens = M * top_k
    if sorted_token_ids is not None:
        EM = sorted_token_ids.size(0)
        if A.size(0) < c["BLOCK_SIZE_M"]:
            EM = min(sorted_token_ids.size(0), A.size(0) * top_k * c["BLOCK_SIZE_M"])
    else:
        EM = num_tokens * c["BLOCK_SIZE_M"]
    grid = (triton.cdiv(EM, c["BLOCK_SIZE_M"]) * triton.cdiv(I, c["BLOCK_SIZE_N"]),)
    extra = {k: c[k] for k in _PINS if k in c}
    fused_moe_w13_silu_kernel[grid](
        A, B, C2v, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded,
        I, K, EM, num_tokens,
        A.stride(0), A.stride(1), B.stride(0), B.stride(2), B.stride(1), C2v.stride(0), C2v.stride(1),
        naive_block_assignment=(sorted_token_ids is None),
        BLOCK_SIZE_M=c["BLOCK_SIZE_M"], BLOCK_SIZE_N=c["BLOCK_SIZE_N"], BLOCK_SIZE_K=c["BLOCK_SIZE_K"],
        GROUP_SIZE_M=c["GROUP_SIZE_M"], MUL_ROUTED_WEIGHT=mul_routed_weight, top_k=top_k,
        compute_type=compute_type, num_warps=c["num_warps"], num_stages=c["num_stages"], **extra,
    )
    return C2
