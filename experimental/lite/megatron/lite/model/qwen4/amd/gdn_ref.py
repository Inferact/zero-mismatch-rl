"""ROCm-safe torch reference for the Gated Delta Rule backward (mLite Qwen4 gdn_op functional_op).

Why: in the trainer, vLLM init_batch_invariance() registers aten::matmul at the CUDA key. matmul
is CompositeImplicit, so autograd then needs aten::matmul_backward, which has no CUDA kernel:
    NotImplementedError: Could not run 'aten::matmul_backward' ... 'CUDA' backend
Every `@` / torch.matmul in a backward reference fails this way. This copy of mLite's
torch_chunk_gated_delta_rule does the products with einsum (-> aten::bmm, which keeps
its derivative formula; the BI bmm override is deterministic). Same math, FP32.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from megatron.lite.primitive.ops.gated_delta_rule import l2norm


# Chunk size of the backward reference only (the forward is the rollout kernel); any power of
# two gives the same math. Larger = fewer sequential steps (the reference is launch-bound).
GDN_BWD_CHUNK = int(__import__("os").environ.get("QWEN4_GDN_BWD_CHUNK", "128"))


def _mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...ij,...jk->...ik", a, b)


def torch_chunk_gated_delta_rule_rocm(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """mLite torch_chunk_gated_delta_rule with every `@` replaced by _mm (einsum -> aten::bmm)."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query)
        key = l2norm(key)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, key_dim = key.shape
    value_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)

    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
    )
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -(_mm(k_beta, key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)

    value = _mm(attn, v_beta)
    k_cumdecay = _mm(attn, k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, key_dim, value_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1
    )

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (_mm(q_i, k_i.transpose(-1, -2)) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = _mm(k_cumdecay[:, :, i], last_recurrent_state)
        v_new = v_i - v_prime
        attn_inter = _mm(q_i * g[:, :, i, :, None].exp(), last_recurrent_state)
        core_attn_out[:, :, i] = attn_inter + _mm(attn, v_new)
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + _mm((k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2), v_new)
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


# ----------------------------------------------------------------------------------------------
# Fast deterministic variant (same math). Differences from the mLite loop version:
#  * (I - L)^-1 for the strictly-lower chunk matrix L via the nilpotent product
#    (I+L)(I+L^2)(I+L^4)...(I+L^32): 6 batched products instead of a 63-step Python loop.
#  * chunks are unbind()-ed once and outputs stack()-ed: no per-chunk select_backward that
#    zero-fills the whole tensor (762 of them at 4K) and no in-place slice writes.
# ----------------------------------------------------------------------------------------------


GDN_BUCKET_RATIO = float(os.environ.get("QWEN4_GDN_BUCKET_RATIO", "0.5"))


def _tri_inv_unit_lower(L: torch.Tensor) -> torch.Tensor:
    """(I - L)^-1 for strictly lower-triangular L [..., C, C] (C a power of two).

    Blocked recursive doubling: for A = [[A11, 0], [A21, A22]] (unit lower),
    A^-1 = [[B11, 0], [-B22 A21 B11, B22]] with A21 = -L21. log2(C) batched levels, as stable as
    forward substitution. (Do NOT use the product (I+L)(I+L^2)(I+L^4)...: with real weights,
    correlated keys and beta, decay ~ 1 give L ~ -(strict lower ones), and L^64 overflows FP32
    at C=128 even though the inverse is finite. That was the full-model NaN.)
    """
    c = L.shape[-1]
    lead = L.shape[:-2]
    # D: diagonal blocks of the inverse, [..., nb, s, s]; start with s=1 (all ones).
    D = torch.ones(*lead, c, 1, 1, dtype=L.dtype, device=L.device)
    s = 1
    while s < c:
        nb = c // (2 * s)
        # diagonal 2s-blocks of L: [..., nb, 2s, 2s]
        Lb = torch.diagonal(L.reshape(*lead, nb, 2 * s, nb, 2 * s), dim1=-4, dim2=-2).movedim(-1, -3)
        L21 = Lb[..., s:, :s]
        Dp = D.reshape(*lead, nb, 2, s, s)
        B11, B22 = Dp[..., 0, :, :], Dp[..., 1, :, :]
        low = _mm(_mm(B22, L21), B11)
        top = torch.cat([B11, torch.zeros_like(B11)], dim=-1)
        bot = torch.cat([low, B22], dim=-1)
        D = torch.cat([top, bot], dim=-2)
        s *= 2
    return D.reshape(*lead, c, c)


def chunk_gated_delta_rule_fast(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    use_qk_l2norm_in_kernel: bool = False,
) -> torch.Tensor:
    """Same contract as torch_chunk_gated_delta_rule(..., initial_state=None,
    output_final_state=False)[0]. Inputs [B, L, H, D] / g, beta [B, L, H]."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query)
        key = l2norm(key)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    B, H, L, dk = key.shape
    dv = value.shape[-1]
    C = chunk_size
    pad = (C - L % C) % C
    query = F.pad(query, (0, 0, 0, pad))
    key = F.pad(key, (0, 0, 0, pad))
    value = F.pad(value, (0, 0, 0, pad))
    beta = F.pad(beta, (0, pad))
    g = F.pad(g, (0, pad))
    n = (L + pad) // C
    query = query * (1 / (dk ** 0.5))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(B, H, n, C, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(B, H, n, C).cumsum(dim=-1)
    tril = torch.tril(torch.ones(C, C, dtype=torch.bool, device=query.device))
    decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).masked_fill(~tril, float("-inf")).exp()
    strict = torch.tril(torch.ones(C, C, dtype=torch.bool, device=query.device), diagonal=-1)
    Lm = (-(_mm(k_beta, key.transpose(-1, -2)) * decay)).masked_fill(~strict, 0)
    T = _tri_inv_unit_lower(Lm)
    value = _mm(T, v_beta)
    k_cumdecay = _mm(T, k_beta * g.exp().unsqueeze(-1))
    # intra-chunk q k^T (causal incl. diagonal) for all chunks at once
    qk = (_mm(query, key.transpose(-1, -2)) * decay).masked_fill(~tril, 0)
    q_g = query * g.exp().unsqueeze(-1)
    k_g = key * (g[..., -1:] - g).exp().unsqueeze(-1)
    g_last = g[..., -1].exp()
    state = torch.zeros(B, H, dk, dv, dtype=torch.float32, device=query.device)
    outs = []
    for qk_i, v_i, kc_i, qg_i, kg_i, gl_i in zip(
        qk.unbind(2), value.unbind(2), k_cumdecay.unbind(2), q_g.unbind(2), k_g.unbind(2),
        g_last.unbind(2),
    ):
        v_new = v_i - _mm(kc_i, state)
        outs.append(_mm(qg_i, state) + _mm(qk_i, v_new))
        state = state * gl_i[..., None, None] + _mm(kg_i.transpose(-1, -2), v_new)
    out = torch.stack(outs, dim=2).reshape(B, H, n * C, dv)[:, :, :L]
    return out.transpose(1, 2).contiguous().to(initial_dtype)


def causal_depthwise_conv_silu(x: torch.Tensor, w: torch.Tensor, dilation: int = 1,
                               silu: bool = True) -> torch.Tensor:
    """(silu of) causal depthwise conv1d on x [L, C] with w [C, 1, K] in FP32, as K shifted
    multiply-adds, taps in order j=0..K-1 (deterministic backward; the ROCm conv1d weight-grad
    is not)."""
    k = w.shape[-1]
    pad = (k - 1) * dilation
    xf = F.pad(x.float(), (0, 0, pad, 0))
    wf = w.float().reshape(w.shape[0], k)  # [C, K]
    L = x.shape[0]
    acc = xf[0:L] * wf[:, 0]
    for j in range(1, k):
        acc = acc + xf[j * dilation:j * dilation + L] * wf[:, j]
    return F.silu(acc) if silu else acc


def rms_norm_gated_ref(x, z, weight, eps):
    """_rms_norm_gated_ref with sum()/n instead of mean (BI aten::mean override is slow)."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.square().sum(dim=-1, keepdim=True) / xf.shape[-1] + eps)
    return (xf * inv_rms * weight.float() * torch.sigmoid(z.float())).to(x.dtype)


def gdn_functional(inp, wqkv, wz, wb, wa, wconv, alog, dtb, wnorm, wout, cu_seqlens, *,
                   num_k_heads, head_k_dim, num_v_heads, head_v_dim, rms_norm_eps, lin):
    """Drop-in for vllm_ops_amd.gdn_op's functional_op (same math, deterministic, faster).
    `lin(x, w)` = the trainer's autograd-safe linear (bi_linear)."""
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim
    t = inp.shape[0]
    mixed_qkv = lin(inp, wqkv)
    z = lin(inp, wz).reshape(t, num_v_heads, head_v_dim)
    b_proj = lin(inp, wb)
    a_proj = lin(inp, wa)
    cu_list = cu_seqlens.tolist()
    rep = num_v_heads // num_k_heads
    bounds = list(zip(cu_list[:-1], cu_list[1:]))
    # conv per sequence (zero history), then all sequences zero-padded at the END into the batch
    # dim of one chunked call: padding after a sequence cannot affect its outputs (causal), and
    # the padded outputs are dropped. One launch stream for all sequences instead of one per seq.
    conv = [causal_depthwise_conv_silu(mixed_qkv[s:e], wconv).to(torch.bfloat16).float()
            for s, e in bounds]
    a_all = a_proj.float() + dtb.float().unsqueeze(0)
    g_all = -torch.exp(alog.float()).unsqueeze(0) * F.softplus(a_all, beta=1.0, threshold=20.0)
    beta_all = torch.sigmoid(b_proj.float())
    # Length buckets (deterministic given the lengths): sort by length descending, open a new
    # bucket when a sequence is shorter than GDN_BUCKET_RATIO * the bucket's longest. Padding to
    # every sequence's max wastes compute and memory on skewed RL lengths (3.3x memory).
    order = sorted(range(len(bounds)), key=lambda i: (-(bounds[i][1] - bounds[i][0]), i))
    buckets = []
    for i in order:
        L = bounds[i][1] - bounds[i][0]
        if buckets and L >= GDN_BUCKET_RATIO * buckets[-1][0]:
            buckets[-1][1].append(i)
        else:
            buckets.append((L, [i]))
    segs = [None] * len(bounds)
    for Lmax, idx in buckets:
        def _padstack(parts):
            return torch.stack([F.pad(x, (0, 0) * (x.dim() - 1) + (0, Lmax - x.shape[0])) for x in parts])

        B = len(idx)
        qkv = _padstack([conv[i] for i in idx])  # [B, Lmax, C]
        qs, ks, vs = qkv.split([key_dim, key_dim, val_dim], dim=-1)
        qs = qs.reshape(B, Lmax, num_k_heads, head_k_dim).repeat_interleave(rep, dim=2)
        ks = ks.reshape(B, Lmax, num_k_heads, head_k_dim).repeat_interleave(rep, dim=2)
        vs = vs.reshape(B, Lmax, num_v_heads, head_v_dim)
        g_b = _padstack([g_all[bounds[i][0]:bounds[i][1]] for i in idx])
        beta_b = _padstack([beta_all[bounds[i][0]:bounds[i][1]] for i in idx])
        o = chunk_gated_delta_rule_fast(qs, ks, vs, g_b, beta_b, chunk_size=GDN_BWD_CHUNK,
                                        use_qk_l2norm_in_kernel=True)
        for j, i in enumerate(idx):
            segs[i] = o[j, : bounds[i][1] - bounds[i][0]]
    core = torch.cat(segs, dim=0)
    normed = rms_norm_gated_ref(core, z, wnorm, rms_norm_eps).reshape(t, val_dim)
    return lin(normed.to(wout.dtype), wout)
