# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-invariant Gated DeltaNet for ROCm (Qwen3.5/Qwen4 GDN layers).

One Triton kernel serves prefill, chunked prefill, decode, MTP verify and the
training forward: causal conv (k=4) + SiLU -> q/k L2-norm ->
g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b) -> FP32 delta-rule
recurrence, token by token.

One program = (sequence, v-head, V-block). It walks its sequence's tokens in
order and touches no other sequence, so its bits do not depend on batch
composition, on where a sequence was split into chunks, or on prefill vs decode
(a decode step is a length-1 sequence with an initial state). Mode flags are
runtime ints (not constexpr) and optional tensors are replaced by dummies, so
all callers share one compiled kernel.

Conv state convention (same as causal_conv1d): conv_state[slot, c, j],
j = 0..W-2, oldest first (j = W-2 is x_{t-1}).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

# Pinned launch config (never derived from batch shape).
# V block: BV_MULTI for batches of <= BV_MULTI_MAX_SEQS sequences averaging more
# than one token each (long prefill, training with few sequences), else BV.
# The bits do not depend on the V block: it only tiles the value axis, and both
# K-reductions of the recurrence and the q/k L2-norm reductions use layouts that
# do not involve it. num_warps does enter the L2-norm layout, so it is pinned.
BV = 32
BV_MULTI = 16
BV_MULTI_MAX_SEQS = 4
NUM_WARPS = 2  # part of the bit contract
NUM_STAGES = 1
PREFETCH = 1
# waves_per_eu hint for pure-decode batches (T <= N): changes register
# allocation only (same TTGIR, fp contraction off), so the bits are unchanged.
WPE_DECODE = 4
CONV_W = 4


MAX_SPEC_Q = 8  # max tokens per sequence in one spec-verify step (1 + num_speculative_tokens)

_DUMMY: dict = {}


def _dummy(dev, dtype):
    key = (dev, dtype)
    t = _DUMMY.get(key)
    if t is None:
        t = torch.zeros(1, dtype=dtype, device=dev)
        _DUMMY[key] = t
    return t


@triton.jit(
    do_not_specialize=[
        "N", "stride_x", "stride_a", "stride_b", "stride_o_t", "stride_o_h",
        "stride_cs_slot", "stride_cs_c", "stride_cs_j", "stride_ss",
        "use_slots", "has_init_mask", "use_init", "write_final", "write_slot_state",
        "scale", "stride_slots", "is_spec", "fuse_conv",
    ]
)
def _gdn_bi_fused_kernel(
    X,  # [T, C] raw (pre-conv) q|k|v, row stride stride_x
    A, B,  # [T, HV] raw a / b (row strides stride_a / stride_b)
    CW,  # [C, 4] conv weight
    A_LOG, DT_BIAS,  # [HV]
    O,  # [T, HV, V] output
    CU,  # [N+1] int32 cu_seqlens
    SLOTS,  # [N] (or [N, 1+num_spec] in spec mode, row stride stride_slots) slot ids; dummy in trainer
    NUM_ACC,  # [N] int32 num_accepted_tokens (spec mode), dummy otherwise
    CNT,  # [>= N*H] int32 zeroed workspace (fused conv-state write), dummy otherwise
    HAS_INIT,  # [N] bool, dummy otherwise
    CONV_STATE,  # [slots, C, 3] (rollout), dummy otherwise
    SSM_STATE,  # [slots, HV, V, K] fp32 (rollout) or [N, HV, V, K] initial (trainer)
    FINAL,  # [N, HV, V, K] fp32 final state out (trainer), dummy otherwise
    N,
    stride_x, stride_a, stride_b, stride_o_t, stride_o_h,
    stride_cs_slot, stride_cs_c, stride_cs_j, stride_ss,
    use_slots,  # 1: SLOTS indexes CONV_STATE/SSM_STATE, slot<=0 -> skip (padding)
    has_init_mask,  # 1: read HAS_INIT per sequence
    use_init,  # 1: initial state exists at all (else zeros)
    write_final,  # 1: write final state to FINAL[n]
    write_slot_state,  # 1: write final state back to SSM_STATE[slot]
    scale,
    stride_slots,
    is_spec,  # 1: spec verify: state from SLOTS[n, acc-1], conv window at acc-1, state stored per token
    fuse_conv,  # 1: write the new conv state (last 3 raw inputs) here instead of a separate kernel
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BVc: tl.constexpr,
    PF: tl.constexpr,
    DEC: tl.constexpr = 0,  # r4: 1 = pure non-spec decode launch: the spec / fused-conv blocks are compiled out
):
    # DEC (r4): r1-mtp added the spec-verify and fused-conv paths as RUNTIME flags, so pure decode carried their
    # loads, branches and live registers (bi:7 decode 31.2 -> 37.9 us/call vs the pre-MTP kernel). With DEC=1 those
    # blocks are dead code (constexpr); every other launch (DEC=0) compiles exactly the r3 kernel (making is_spec
    # itself constexpr slowed prefill 6% through LLVM scheduling). Dead-code elimination only: FP op order unchanged.
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    bos = tl.load(CU + i_n).to(tl.int64)
    eos = tl.load(CU + i_n + 1).to(tl.int64)
    T = eos - bos

    slot = i_n.to(tl.int64)  # conv slot / non-spec state slot
    hslot = slot  # initial recurrent-state slot
    coff = tl.full([], 0, tl.int64)  # conv window offset
    p_sl = SLOTS + i_n.to(tl.int64) * stride_slots
    if use_slots != 0:
        slot = tl.load(p_sl).to(tl.int64)
        hslot = slot
        if DEC == 0:
            if is_spec != 0:
                coff = tl.load(NUM_ACC + i_n).to(tl.int64) - 1
                hslot = tl.load(p_sl + coff).to(tl.int64)
        if slot <= 0:
            return
    if T <= 0:
        return

    load_init = use_init != 0
    if has_init_mask != 0:
        load_init = load_init & (tl.load(HAS_INIT + i_n).to(tl.int32) != 0)

    o_k = tl.arange(0, K)
    o_v = i_v * BVc + tl.arange(0, BVc)
    c_q = i_h * K + o_k
    c_k = H * K + i_h * K + o_k
    c_v = 2 * H * K + i_hv * V + o_v

    # conv weights, fp32
    wq0 = tl.load(CW + c_q * 4 + 0).to(tl.float32)
    wq1 = tl.load(CW + c_q * 4 + 1).to(tl.float32)
    wq2 = tl.load(CW + c_q * 4 + 2).to(tl.float32)
    wq3 = tl.load(CW + c_q * 4 + 3).to(tl.float32)
    wk0 = tl.load(CW + c_k * 4 + 0).to(tl.float32)
    wk1 = tl.load(CW + c_k * 4 + 1).to(tl.float32)
    wk2 = tl.load(CW + c_k * 4 + 2).to(tl.float32)
    wk3 = tl.load(CW + c_k * 4 + 3).to(tl.float32)
    wv0 = tl.load(CW + c_v * 4 + 0).to(tl.float32)
    wv1 = tl.load(CW + c_v * 4 + 1).to(tl.float32)
    wv2 = tl.load(CW + c_v * 4 + 2).to(tl.float32)
    wv3 = tl.load(CW + c_v * 4 + 3).to(tl.float32)

    # conv window (raw inputs x_{t-3}, x_{t-2}, x_{t-1}) and recurrent state
    q3 = tl.zeros([K], dtype=tl.float32)
    q2 = tl.zeros([K], dtype=tl.float32)
    q1 = tl.zeros([K], dtype=tl.float32)
    k3 = tl.zeros([K], dtype=tl.float32)
    k2 = tl.zeros([K], dtype=tl.float32)
    k1 = tl.zeros([K], dtype=tl.float32)
    v3 = tl.zeros([BVc], dtype=tl.float32)
    v2 = tl.zeros([BVc], dtype=tl.float32)
    v1 = tl.zeros([BVc], dtype=tl.float32)
    b_h = tl.zeros([BVc, K], dtype=tl.float32)
    hoff = i_hv * (V * K) + o_v[:, None] * K + o_k[None, :]
    p_h = SSM_STATE + slot * stride_ss + hoff
    if load_init:
        b_h += tl.load(SSM_STATE + hslot * stride_ss + hoff)
        if use_slots != 0:
            pcs = CONV_STATE + slot * stride_cs_slot + coff * stride_cs_j
            q3 = tl.load(pcs + c_q * stride_cs_c + 0 * stride_cs_j).to(tl.float32)
            q2 = tl.load(pcs + c_q * stride_cs_c + 1 * stride_cs_j).to(tl.float32)
            q1 = tl.load(pcs + c_q * stride_cs_c + 2 * stride_cs_j).to(tl.float32)
            k3 = tl.load(pcs + c_k * stride_cs_c + 0 * stride_cs_j).to(tl.float32)
            k2 = tl.load(pcs + c_k * stride_cs_c + 1 * stride_cs_j).to(tl.float32)
            k1 = tl.load(pcs + c_k * stride_cs_c + 2 * stride_cs_j).to(tl.float32)
            v3 = tl.load(pcs + c_v * stride_cs_c + 0 * stride_cs_j).to(tl.float32)
            v2 = tl.load(pcs + c_v * stride_cs_c + 1 * stride_cs_j).to(tl.float32)
            v1 = tl.load(pcs + c_v * stride_cs_c + 2 * stride_cs_j).to(tl.float32)

    neg_exp_A = -tl.exp(tl.load(A_LOG + i_hv).to(tl.float32))
    dtb = tl.load(DT_BIAS + i_hv).to(tl.float32)

    p_x = X + bos * stride_x
    p_a = A + bos * stride_a + i_hv
    p_b = B + bos * stride_b + i_hv
    p_o = O + bos * stride_o_t + i_hv * stride_o_h + o_v
    if PF:
        nq = tl.load(p_x + c_q)
        nk = tl.load(p_x + c_k)
        nv = tl.load(p_x + c_v)
        na = tl.load(p_a)
        nb = tl.load(p_b)
    for _t in range(0, T):
        if PF:
            xq = nq.to(tl.float32)
            xk = nk.to(tl.float32)
            xv = nv.to(tl.float32)
            ra = na
            rb = nb
            more = _t + 1 < T
            nq = tl.load(p_x + stride_x + c_q, mask=(c_q >= 0) & more, other=0)
            nk = tl.load(p_x + stride_x + c_k, mask=(c_k >= 0) & more, other=0)
            nv = tl.load(p_x + stride_x + c_v, mask=(c_v >= 0) & more, other=0)
            na = tl.load(p_a + stride_a, mask=more, other=0)
            nb = tl.load(p_b + stride_b, mask=more, other=0)
        else:
            xq = tl.load(p_x + c_q).to(tl.float32)
            xk = tl.load(p_x + c_k).to(tl.float32)
            xv = tl.load(p_x + c_v).to(tl.float32)
            ra = tl.load(p_a)
            rb = tl.load(p_b)
        # causal conv, fixed tap order, then SiLU, rounded to bf16 like the causal_conv1d output
        cq = q3 * wq0
        cq = cq + q2 * wq1
        cq = cq + q1 * wq2
        cq = cq + xq * wq3
        ck = k3 * wk0
        ck = ck + k2 * wk1
        ck = ck + k1 * wk2
        ck = ck + xk * wk3
        cv = v3 * wv0
        cv = cv + v2 * wv1
        cv = cv + v1 * wv2
        cv = cv + xv * wv3
        cq = (cq * tl.sigmoid(cq)).to(tl.bfloat16).to(tl.float32)
        ck = (ck * tl.sigmoid(ck)).to(tl.bfloat16).to(tl.float32)
        cv = (cv * tl.sigmoid(cv)).to(tl.bfloat16).to(tl.float32)
        q3 = q2
        q2 = q1
        q1 = xq
        k3 = k2
        k2 = k1
        k1 = xk
        v3 = v2
        v2 = v1
        v1 = xv

        # gates
        xa = ra.to(tl.float32) + dtb
        sp = tl.where(xa <= 20.0, tl.log(1 + tl.exp(xa)), xa)
        g = neg_exp_A * sp
        beta = tl.sigmoid(rb.to(tl.float32))

        # q/k L2 norm
        cq = cq * tl.rsqrt(tl.sum(cq * cq) + 1e-6)
        ck = ck * tl.rsqrt(tl.sum(ck * ck) + 1e-6)
        cq = cq * scale

        # delta rule
        b_h *= tl.exp(g)
        cv -= tl.sum(b_h * ck[None, :], 1)
        cv *= beta
        b_h += cv[:, None] * ck[None, :]
        b_o = tl.sum(b_h * cq[None, :], 1)
        tl.store(p_o, b_o.to(O.dtype.element_ty))

        if DEC == 0:
            if is_spec != 0:
                ts = tl.load(p_sl + _t).to(tl.int64)
                if ts > 0:
                    tl.store(SSM_STATE + ts * stride_ss + hoff, b_h)

        p_x += stride_x
        p_a += stride_a
        p_b += stride_b
        p_o += stride_o_t

    if DEC == 1:
        if write_slot_state != 0:
            tl.store(p_h, b_h)
    elif write_slot_state != 0 and is_spec == 0:
        tl.store(p_h, b_h)
    if DEC == 0:
        if fuse_conv != 0:
            # the window registers hold the last 3 raw inputs (older from the old state / zeros): plain copies.
            # v channels are read only by this program; q/k channels are read by all (HV//H)*(V//BVc) programs of
            # this (seq, k-head): the last one to arrive (atomic counter, acq_rel) writes them and resets the counter.
            pcs = CONV_STATE + slot * stride_cs_slot
            cdt = CONV_STATE.dtype.element_ty
            tl.store(pcs + c_v * stride_cs_c + 0 * stride_cs_j, v3.to(cdt))
            tl.store(pcs + c_v * stride_cs_c + 1 * stride_cs_j, v2.to(cdt))
            tl.store(pcs + c_v * stride_cs_c + 2 * stride_cs_j, v1.to(cdt))
            p_cnt = CNT + i_n.to(tl.int64) * H + i_h
            # relaxed is enough: every program's conv-state loads were consumed by its token loop before it reaches
            # this atomic, and the writer's stores are control-dependent on the returned count.
            arrived = tl.atomic_add(p_cnt, 1, sem="relaxed")
            if arrived == (HV // H) * (V // BVc) - 1:
                tl.store(pcs + c_q * stride_cs_c + 0 * stride_cs_j, q3.to(cdt))
                tl.store(pcs + c_q * stride_cs_c + 1 * stride_cs_j, q2.to(cdt))
                tl.store(pcs + c_q * stride_cs_c + 2 * stride_cs_j, q1.to(cdt))
                tl.store(pcs + c_k * stride_cs_c + 0 * stride_cs_j, k3.to(cdt))
                tl.store(pcs + c_k * stride_cs_c + 1 * stride_cs_j, k2.to(cdt))
                tl.store(pcs + c_k * stride_cs_c + 2 * stride_cs_j, k1.to(cdt))
                tl.atomic_xchg(p_cnt, 0, sem="relaxed")
    if write_final != 0:
        p_f = FINAL + i_n.to(tl.int64) * (HV * V * K) + i_hv * (V * K) + o_v[:, None] * K + o_k[None, :]
        tl.store(p_f, b_h)


@triton.jit(do_not_specialize=["stride_x", "stride_cs_slot", "stride_cs_c", "stride_cs_j", "has_init_mask", "C",
                               "stride_slots", "is_spec"])
def _conv_state_update_kernel(
    X, CU, SLOTS, HAS_INIT, CONV_STATE, NUM_ACC,
    stride_x, stride_cs_slot, stride_cs_c, stride_cs_j, has_init_mask, C, stride_slots, is_spec,
    BC: tl.constexpr, MAXQ: tl.constexpr,
):
    """New conv state = last 3 raw inputs of the sequence (older ones from the old state)."""
    i_c = tl.program_id(0)
    i_n = tl.program_id(1)
    slot = tl.load(SLOTS + i_n.to(tl.int64) * stride_slots).to(tl.int64)
    if slot <= 0:
        return
    bos = tl.load(CU + i_n).to(tl.int64)
    eos = tl.load(CU + i_n + 1).to(tl.int64)
    L = eos - bos
    if L <= 0:
        return
    init = True
    if has_init_mask != 0:
        init = tl.load(HAS_INIT + i_n).to(tl.int32) != 0
    oc = i_c * BC + tl.arange(0, BC)
    m = oc < C
    pcs = CONV_STATE + slot * stride_cs_slot + oc * stride_cs_c
    if is_spec != 0:
        # vLLM spec layout: window was entries [acc-1, acc, acc+1]; new state = window[1:] ++ x[0:L]
        acc = tl.load(NUM_ACC + i_n).to(tl.int64)
        w1 = tl.load(pcs + acc * stride_cs_j, mask=m, other=0)
        w2 = tl.load(pcs + (acc + 1) * stride_cs_j, mask=m, other=0)
        tl.store(pcs + 0 * stride_cs_j, w1, mask=m)
        tl.store(pcs + 1 * stride_cs_j, w2, mask=m)
        for i in tl.static_range(MAXQ):
            if i < L:
                xv = tl.load(X + (bos + i) * stride_x + oc, mask=m, other=0).to(w1.dtype)
                tl.store(pcs + (2 + i) * stride_cs_j, xv, mask=m)
        return
    old0 = tl.load(pcs + 0 * stride_cs_j, mask=m, other=0)
    old1 = tl.load(pcs + 1 * stride_cs_j, mask=m, other=0)
    old2 = tl.load(pcs + 2 * stride_cs_j, mask=m, other=0)
    if not init:
        old0 = tl.zeros_like(old0)
        old1 = tl.zeros_like(old1)
        old2 = tl.zeros_like(old2)
    # history h[-3], h[-2], h[-1] = old0, old1, old2 ; then x[0..L-1]
    # new j-th entry = element at position L-3+j of concat(old, x)
    for j in tl.static_range(3):
        pos = L - 3 + j
        if pos >= 0:
            val = tl.load(X + (bos + pos) * stride_x + oc, mask=m, other=0).to(old0.dtype)
        else:
            if pos == -3:
                val = old0
            elif pos == -2:
                val = old1
            else:
                val = old2
        tl.store(pcs + j * stride_cs_j, val, mask=m)


def gdn_bi_core(
    mixed_qkv: torch.Tensor,  # [T, 2*H*K + HV*V] raw (pre-conv), last-dim contiguous
    a: torch.Tensor,  # [T, HV]
    b: torch.Tensor,  # [T, HV]
    conv_weight: torch.Tensor,  # [C, 4]
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,  # [N+1] int32
    num_k_heads: int,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    out: torch.Tensor | None = None,  # [T, HV, V]
    # rollout (vLLM cache) mode
    conv_state: torch.Tensor | None = None,  # [slots, C, 3] view
    ssm_state: torch.Tensor | None = None,  # [slots, HV, V, K] fp32 (rollout) / [N,HV,V,K] (trainer initial)
    # NOTE: slot ids <= 0 are vLLM's NULL_BLOCK_ID (padding): the sequence is skipped and its output rows
    # are left untouched (garbage). Tests must use slots >= 1.
    state_indices: torch.Tensor | None = None,  # [N], or [N, 1+num_spec] in spec mode
    has_initial_state: torch.Tensor | None = None,  # [N] bool
    num_accepted_tokens: torch.Tensor | None = None,  # [N] -> spec-verify mode (vLLM MTP layout)
    # trainer mode
    output_final_state: bool = False,
):
    T, C = mixed_qkv.shape
    H, K, V = num_k_heads, head_k_dim, head_v_dim
    HV = (C - 2 * H * K) // V
    assert C == 2 * H * K + HV * V and K == 128
    assert mixed_qkv.stride(-1) == 1 and a.stride(-1) == 1 and b.stride(-1) == 1
    assert conv_weight.shape == (C, CONV_W) and conv_weight.is_contiguous()
    N = cu_seqlens.numel() - 1
    dev = mixed_qkv.device
    if out is None:
        out = torch.empty((T, HV, V), dtype=mixed_qkv.dtype, device=dev)
    assert out.stride(-1) == 1
    use_slots = state_indices is not None
    if use_slots:
        assert conv_state is not None and ssm_state is not None
        if num_accepted_tokens is None:
            assert state_indices.dim() == 1 and state_indices.shape[0] >= N
        else:
            assert state_indices.dim() == 2 and state_indices.shape[0] >= N and state_indices.stride(1) == 1
            assert num_accepted_tokens.shape[0] >= N
    if ssm_state is not None:
        assert ssm_state.dtype == torch.float32 and ssm_state.shape[1:] == (HV, V, K)
        assert ssm_state.stride()[1:] == (V * K, K, 1)
    final = None
    if output_final_state:
        final = torch.empty((N, HV, V, K), dtype=torch.float32, device=dev)
    dummy_f = _dummy(dev, torch.float32)
    cs = conv_state if conv_state is not None else dummy_f
    N_ = cu_seqlens.numel() - 1
    bv = BV_MULTI if (T > N_ and N_ <= BV_MULTI_MAX_SEQS) else BV
    wpe = WPE_DECODE if T <= N_ else 0
    assert V % bv == 0 and NUM_WARPS == 2
    grid = (V // bv, N * HV)
    fuse = False  # the kernel's in-kernel conv-state write is not used
    if N > 0:
        _gdn_bi_fused_kernel[grid](
            mixed_qkv, a, b, conv_weight, A_log, dt_bias, out, cu_seqlens,
            state_indices if use_slots else _dummy(dev, torch.int32),
            num_accepted_tokens if num_accepted_tokens is not None else _dummy(dev, torch.int32),
            _dummy(dev, torch.int32),
            has_initial_state if has_initial_state is not None else _dummy(dev, torch.bool),
            cs,
            ssm_state if ssm_state is not None else dummy_f,
            final if final is not None else dummy_f,
            N,
            mixed_qkv.stride(0), a.stride(0), b.stride(0), out.stride(0), out.stride(1),
            cs.stride(0) if conv_state is not None else 0,
            cs.stride(1) if conv_state is not None else 0,
            cs.stride(2) if conv_state is not None else 0,
            ssm_state.stride(0) if ssm_state is not None else 0,
            int(use_slots), int(has_initial_state is not None),
            int(ssm_state is not None), int(final is not None), int(use_slots),
            float(K ** -0.5),
            state_indices.stride(0) if use_slots else 0, int(num_accepted_tokens is not None), int(fuse),
            H=H, HV=HV, K=K, V=V, BVc=bv, PF=PREFETCH,
            DEC=int(T <= N_ and num_accepted_tokens is None and not fuse),
            num_warps=NUM_WARPS, num_stages=NUM_STAGES, enable_fp_fusion=False,
            **({"waves_per_eu": wpe} if wpe else {}),
        )
        if use_slots and not fuse:
            BC = 512
            _conv_state_update_kernel[(triton.cdiv(C, BC), N)](
                mixed_qkv, cu_seqlens, state_indices,
                has_initial_state if has_initial_state is not None else _dummy(dev, torch.bool),
                conv_state,
                num_accepted_tokens if num_accepted_tokens is not None else _dummy(dev, torch.int32),
                mixed_qkv.stride(0), conv_state.stride(0), conv_state.stride(1),
                conv_state.stride(2), int(has_initial_state is not None), C,
                state_indices.stride(0), int(num_accepted_tokens is not None), BC=BC, MAXQ=MAX_SPEC_Q,
                num_warps=4, enable_fp_fusion=False,
            )
    return out, final


# ---------------- gated RMSNorm (row-local, one row per program) ----------------

@triton.jit(do_not_specialize=["R", "stride_x", "stride_z", "stride_y", "eps", "rows_per_tok"])
def _gated_rmsnorm_kernel(X, Z, W, Y, R, rows_per_tok, stride_x, stride_z, stride_y, eps,
                          D: tl.constexpr, ACT_SIGMOID: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    t = r // rows_per_tok
    h = r % rows_per_tok
    o = tl.arange(0, D)
    x = tl.load(X + t * stride_x + h * D + o).to(tl.float32)
    z = tl.load(Z + t * stride_z + h * D + o).to(tl.float32)
    var = tl.sum(x * x) / D
    rstd = tl.rsqrt(var + eps)
    w = tl.load(W + o).to(tl.float32)
    y = x * rstd * w
    if ACT_SIGMOID:
        y = y * tl.sigmoid(z)
    else:
        y = y * (z * tl.sigmoid(z))
    tl.store(Y + t * stride_y + h * D + o, y.to(Y.dtype.element_ty))


def gated_rmsnorm_bi(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float,
                     activation: str = "silu", out: torch.Tensor | None = None) -> torch.Tensor:
    """x, z: [T, HV, D] (z may be a row-strided view); norm before gate, per head."""
    T, HV, D = x.shape
    assert x.stride(2) == 1 and x.stride(1) == D and z.stride(2) == 1 and z.stride(1) == D
    if out is None:
        out = torch.empty((T, HV, D), dtype=x.dtype, device=x.device)
    if T > 0:
        _gated_rmsnorm_kernel[(T * HV,)](
            x, z, weight, out, T * HV, HV, x.stride(0), z.stride(0), out.stride(0), float(eps),
            D=D, ACT_SIGMOID=(activation == "sigmoid"), num_warps=1, num_stages=1, enable_fp_fusion=False,
        )
    return out
