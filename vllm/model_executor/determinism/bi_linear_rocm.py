# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-invariant linear, RMSNorm and logprob ops for ROCm (gfx950).

Used by the vLLM forward under VLLM_BATCH_INVARIANT=1 and by the training forward,
so both see the same bits. Every op is row-local with a fixed reduction order.

    bi_linear(x, w, bias=None)           x @ w.T (w: [N, K])
        bits == linear_batch_invariant
    bi_rms_norm(x, w, eps, gemma=False, residual=None)
        gemma=False: y = (x * inv_rms) * w (== rms_norm_batch_invariant, no residual)
        gemma=True:  y = (x * inv_rms) * (1 + w), FP32 (1 + w)
        residual:    s = x + residual (FP32), returns (y, s.to(x.dtype))
    bi_token_logprobs(logits, token_ids, temperature=1.0)
        == the v1 GPU sampler's compute_token_logprobs
    bi_lm_head_logprobs(h, w_lm, token_ids, temperature=1.0, chunk=1024)
        training: chunked lm_head + logprobs
    install_gfx950_tiles()               M-bucketed GEMM tiles, bits == default tile
    mm_cat2 / link_nconcat               one GEMM for two projections of one input

Autograd: the forward is the batch-invariant kernel; the backward is an FP32 torch
reference VJP.
"""

from __future__ import annotations

import torch

import triton
import triton.language as tl

from vllm.model_executor.determinism import batch_invariant as _bi

# --------------------------------------------------------------------------------------
# 1. Linear
# --------------------------------------------------------------------------------------


def _bi_linear_fwd(x, w, bias=None):
    return _bi.linear_batch_invariant(x, w, bias)


class _BILinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias):
        ctx.save_for_backward(x, w)
        ctx.has_bias = bias is not None
        return _bi_linear_fwd(x, w, bias)

    @staticmethod
    def backward(ctx, gy):
        x, w = ctx.saved_tensors
        g2 = gy.reshape(-1, gy.shape[-1])
        x2 = x.reshape(-1, x.shape[-1])
        gx = gw = gb = None
        if ctx.needs_input_grad[0]:
            # deterministic (no split-K / atomics) BI matmul for the input grad too
            gx = _bi.matmul_persistent(g2.contiguous(), w.contiguous()).view(*x.shape)
        if ctx.needs_input_grad[1]:
            gw = (
                (g2.t().float() @ x2.float()).to(w.dtype)
                if w.dtype != torch.float32
                else g2.t() @ x2
            )
        if ctx.has_bias and ctx.needs_input_grad[2]:
            gb = g2.float().sum(0).to(gy.dtype)
        return gx, gw, gb


def bi_linear(
    x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """x[..., K] @ w[N, K].T (+bias). Forward bits == linear_batch_invariant."""
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad):
        return _BILinearFn.apply(x, w, bias)
    return _bi_linear_fwd(x, w, bias)


# --------------------------------------------------------------------------------------
# 2. RMSNorm (plain / Gemma (1+w) / fused residual add). One program per row, fixed
#    BLOCK=1024, per-block tl.sum added left to right, same as vLLM _rms_norm_kernel ->
#    bitwise equal to rms_norm_batch_invariant for the plain no-residual case.
# --------------------------------------------------------------------------------------

_NORM_BLOCK = 1024


@triton.jit
def _bi_rms_norm_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    y_ptr,
    rout_ptr,
    x_stride,
    r_stride,
    y_stride,
    rout_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    GEMMA: tl.constexpr,
    HAS_RES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    xr = x_ptr + row * x_stride
    yr = y_ptr + row * y_stride
    rr = r_ptr + row * r_stride
    ro = rout_ptr + row * rout_stride
    sum_sq = tl.zeros([1], dtype=tl.float32)
    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        m = cols < n_cols
        v = tl.load(xr + cols, mask=m, other=0.0).to(tl.float32)
        if HAS_RES:
            v = v + tl.load(rr + cols, mask=m, other=0.0).to(tl.float32)
            tl.store(ro + cols, v.to(rout_ptr.dtype.element_ty), mask=m)
        sum_sq += tl.sum(tl.where(m, v * v, 0.0))
    mean_sq = sum_sq / n_cols
    rms = tl.sqrt(mean_sq + eps)
    inv_rms = 1.0 / rms
    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        m = cols < n_cols
        v = tl.load(xr + cols, mask=m, other=0.0).to(tl.float32)
        if HAS_RES:
            v = v + tl.load(rr + cols, mask=m, other=0.0).to(tl.float32)
        o = v * inv_rms
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=m, other=1.0).to(tl.float32)
            if GEMMA:
                w = w + 1.0
            o = o * w
        tl.store(yr + cols, o.to(y_ptr.dtype.element_ty), mask=m)


def _bi_rms_norm_fwd(x, w, eps, gemma, residual):
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    n_rows, n_cols = x2.shape
    y = torch.empty((n_rows, n_cols), dtype=x.dtype, device=x.device)
    if residual is not None:
        r2 = residual.reshape(-1, shape[-1])
        if r2.stride(-1) != 1:
            r2 = r2.contiguous()
        rout = torch.empty_like(y)
    else:
        r2 = rout = x2
    if w is not None:
        w = w.contiguous()
    _bi_rms_norm_kernel[(n_rows,)](
        x2,
        r2,
        w if w is not None else x2,
        y,
        rout,
        x2.stride(0),
        r2.stride(0),
        y.stride(0),
        rout.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=_NORM_BLOCK,
        HAS_WEIGHT=w is not None,
        GEMMA=bool(gemma),
        HAS_RES=residual is not None,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    y = y.view(shape)
    if residual is not None:
        return y, rout.view(shape)
    return y


def _rms_norm_ref(x, w, eps, gemma, residual):
    """FP32 torch reference (differentiable) used for the backward."""
    xf = x.float()
    if residual is not None:
        xf = xf + residual.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    o = xf * inv
    if w is not None:
        o = o * ((1.0 + w.float()) if gemma else w.float())
    y = o.to(x.dtype)
    if residual is not None:
        return y, xf.to(x.dtype)
    return y


class _BIRmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, residual, eps, gemma):
        ctx.save_for_backward(x, w, residual)
        ctx.eps, ctx.gemma = eps, gemma
        out = _bi_rms_norm_fwd(x, w, eps, gemma, residual)
        return out if residual is not None else (out,)

    @staticmethod
    def backward(ctx, *grads):
        x, w, residual = ctx.saved_tensors
        with torch.enable_grad():
            xs = x.detach().requires_grad_(ctx.needs_input_grad[0])
            ws = (
                w.detach().requires_grad_(ctx.needs_input_grad[1])
                if w is not None
                else None
            )
            rs = (
                residual.detach().requires_grad_(ctx.needs_input_grad[2])
                if residual is not None
                else None
            )
            out = _rms_norm_ref(xs, ws, ctx.eps, ctx.gemma, rs)
            outs = out if isinstance(out, tuple) else (out,)
            pairs = [(o, g) for o, g in zip(outs, grads) if g is not None]
            ins = [t for t in (xs, ws, rs) if t is not None and t.requires_grad]
            gs = torch.autograd.grad(
                [p[0] for p in pairs], ins, [p[1] for p in pairs], allow_unused=True
            )
        it = iter(gs)
        gx = next(it) if xs.requires_grad else None
        gw = next(it) if ws is not None and ws.requires_grad else None
        gr = next(it) if rs is not None and rs.requires_grad else None
        return gx, gw, gr, None, None


# Opaque custom ops so torch.compile / Inductor never re-lowers (and re-fuses) the norm.
@torch.library.custom_op("vllm_bi_rocm::rms_norm", mutates_args=())
def _rms_norm_op(
    x: torch.Tensor, w: torch.Tensor | None, eps: float, gemma: bool
) -> torch.Tensor:
    return _bi_rms_norm_fwd(x, w, eps, gemma, None)


@_rms_norm_op.register_fake
def _(x, w, eps, gemma):
    return torch.empty_like(x)


@torch.library.custom_op("vllm_bi_rocm::rms_norm_res", mutates_args=())
def _rms_norm_res_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    w: torch.Tensor | None,
    eps: float,
    gemma: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _bi_rms_norm_fwd(x, w, eps, gemma, residual)


@_rms_norm_res_op.register_fake
def _(x, residual, w, eps, gemma):
    return torch.empty_like(x), torch.empty_like(x)


def bi_rms_norm(x, w, eps: float = 1e-6, gemma: bool = False, residual=None):
    """BI RMSNorm. Returns y, or (y, residual_out) when residual is given."""
    need_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (x, w, residual)
    )
    if need_grad:
        out = _BIRmsNormFn.apply(x, w, residual, eps, gemma)
        return out if residual is not None else out[0]
    if residual is not None:
        return _rms_norm_res_op(x, residual, w, float(eps), bool(gemma))
    return _rms_norm_op(x, w, float(eps), bool(gemma))


# --------------------------------------------------------------------------------------
# 3. Logprobs. vLLM (v1 GPU sampler, logprobs_mode=raw_logprobs): bf16 lm_head logits ->
#    _topk_log_softmax_kernel (one program per row, BLOCK 1024). processed_logprobs with
#    T != 1: logits.float() / T (division, as vLLM _temperature_kernel) before the same
#    kernel.
# --------------------------------------------------------------------------------------


def bi_token_logprobs(
    logits: torch.Tensor, token_ids: torch.Tensor, temperature: float = 1.0
) -> torch.Tensor:
    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    if temperature not in (0.0, 1.0):
        logits = logits.float() / float(temperature)
    ids = token_ids if token_ids.dim() == 2 else token_ids.unsqueeze(-1)
    out = compute_token_logprobs(logits, ids)
    return out if token_ids.dim() == 2 else out.squeeze(-1)


class _BILmHeadLogprobFn(torch.autograd.Function):
    """Forward: BI lm_head + the vLLM logprob kernel.
    Backward: FP32 softmax VJP, chunked."""

    @staticmethod
    def forward(ctx, h, w, ids, temperature, chunk):
        out = torch.empty(h.shape[0], dtype=torch.float32, device=h.device)
        for s in range(0, h.shape[0], chunk):
            e = min(s + chunk, h.shape[0])
            out[s:e] = bi_token_logprobs(
                _bi_linear_fwd(h[s:e], w), ids[s:e], temperature
            )
        ctx.save_for_backward(h, w, ids)
        ctx.temperature, ctx.chunk = temperature, chunk
        return out

    @staticmethod
    def backward(ctx, g):
        h, w, ids = ctx.saved_tensors
        T = ctx.temperature if ctx.temperature not in (0.0,) else 1.0
        gh = torch.zeros_like(h) if ctx.needs_input_grad[0] else None
        gw = (
            torch.zeros(w.shape, dtype=torch.float32, device=w.device)
            if ctx.needs_input_grad[1]
            else None
        )
        for s in range(0, h.shape[0], ctx.chunk):
            e = min(s + ctx.chunk, h.shape[0])
            logits = _bi_linear_fwd(h[s:e], w).float() / T
            p = torch.softmax(logits, dim=-1)
            # d logp[y] / d logits = onehot(y) - p ; chain through /T
            dl = -p
            dl.scatter_add_(
                1,
                ids[s:e].unsqueeze(-1),
                torch.ones_like(ids[s:e], dtype=dl.dtype).unsqueeze(-1),
            )
            dl = dl * (g[s:e].float() / T).unsqueeze(-1)
            dlb = dl.to(h.dtype)
            if gh is not None:
                gh[s:e] = _bi.matmul_persistent(dlb.contiguous(), w.contiguous())
            if gw is not None:
                gw += dl.t() @ h[s:e].float()
        return gh, (gw.to(w.dtype) if gw is not None else None), None, None, None


def bi_lm_head_logprobs(
    h, w_lm, token_ids, temperature: float = 1.0, chunk: int = 1024
):
    """Training: logprob of token_ids[t] under lm_head(h[t]).
    Bits == vLLM raw logprobs."""
    h2 = h.reshape(-1, h.shape[-1])
    ids = token_ids.reshape(-1).to(torch.int64)
    if torch.is_grad_enabled() and (h2.requires_grad or w_lm.requires_grad):
        out = _BILmHeadLogprobFn.apply(h2, w_lm, ids, float(temperature), chunk)
    else:
        out = _BILmHeadLogprobFn.forward(
            _Ctx(), h2, w_lm, ids, float(temperature), chunk
        )
    return out.view(token_ids.shape)


class _Ctx:
    def save_for_backward(self, *a):
        pass


# --------------------------------------------------------------------------------------
# 4. gfx950 tiles (speed only); one pinned MFMA instruction for all tiles (see _PIN).
# --------------------------------------------------------------------------------------
from vllm.model_executor.determinism.bi_linear_rocm_tiles import (  # noqa: E402
    GFX950_TILES,
)

# Pins applied to every matmul_kernel_persistent launch on gfx950 (tuned and default
# tiles). Why the tile cannot change bits:
# - matmul_kernel_persistent: one program per output tile, `acc = tl.dot(a, b, acc)`
#   over K-tiles in ascending K into one fp32 accumulator; no split-K, atomics or
#   cross-program reduction; the epilogue is an optional bias add and one cast.
# - matrix_instr_nonkdim=16 + kpack=1 pin one MFMA instruction
#   (v_mfma_f32_16x16x32_bf16) for every tile. Unpinned, the default tile selects
#   32x32x16 and small tiles 16x16x32, which have different K steps per instruction.
# - With one instruction and one K order, BLOCK_K only sets how many K steps a loop
#   iteration issues; BLOCK_M/BLOCK_N/GROUP_SIZE_M/num_warps regroup independent
#   outputs; num_stages/waves_per_eu are scheduling.
# - enable_fp_fusion=False: no FMA contraction in the epilogue.
# The vLLM forward and the training forward must use the same pins.
_PIN = dict(enable_fp_fusion=False, matrix_instr_nonkdim=16, kpack=1)

_orig_get_cfg = None


def _get_matmul_config_gfx950(M, N, K, dtype, default):
    if dtype == torch.bfloat16:
        rows = GFX950_TILES.get((N, K))
        if rows:
            for max_m, cfg in rows:
                if M <= max_m:
                    return {**cfg, **_PIN}
            return {**rows[-1][1], **_PIN}
    return {**_orig_get_cfg(M, N, K, dtype, default), **_PIN}


# Opaque custom op around the persistent matmul. Under torch.compile with dynamic
# num_tokens, Dynamo would otherwise trace into matmul_persistent and specialize on M in
# the tile lookup, or freeze one tile for all M. Inside the op M is concrete; Inductor
# cannot fuse around it.
_raw_matmul_persistent = _bi.matmul_persistent


@torch.library.custom_op("vllm_bi_rocm::mm", mutates_args=())
def _bi_mm_op(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype | None,
) -> torch.Tensor:
    return _raw_matmul_persistent(a, b, bias, out_dtype)


@_bi_mm_op.register_fake
def _(a, b, bias, out_dtype):
    return a.new_empty((a.shape[0], b.shape[1]), dtype=out_dtype or a.dtype)


def _matmul_persistent_op(a, b, bias=None, out_dtype=None):
    return _bi_mm_op(a, b, bias, out_dtype)


def install_gfx950_tiles() -> bool:
    """Use the gfx950 tile table with the pins above and make matmul_persistent an
    opaque op. Bits are unchanged vs the default tile."""
    global _orig_get_cfg, _raw_matmul_persistent
    from vllm.platforms import current_platform

    if (
        not current_platform.is_rocm()
        or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
    ):
        return False
    if _orig_get_cfg is None:
        _orig_get_cfg = _bi._get_matmul_config
        _bi._get_matmul_config = _get_matmul_config_gfx950
        _raw_matmul_persistent = _bi.matmul_persistent
        _bi.matmul_persistent = _matmul_persistent_op
    return True


# --------------------------------------------------------------------------------------
# 4b. N-concat merge of projections that read the same input (fewer decode launches).
# With the pins above, output column n is the same K-ascending fp32 MFMA sequence over x
# and weight row n whichever N-tile or launch contains it, so concatenating weights
# along N only regroups independent outputs: mm_cat2(x, w1, w2) == [linear(x, w1) |
# linear(x, w2)] bitwise. Correctness never depends on the weights being merged: if
# w1/w2 are not adjacent rows of one buffer (e.g. a reload rebound a param before the
# post-load hook ran), mm_cat2 runs two GEMMs into one output, with the same bits. The
# pair's buffer is allocated once and never reallocated (see _remerge), so captured
# graphs never hold a stale address.
# --------------------------------------------------------------------------------------
def _adjacent(w1: torch.Tensor, w2: torch.Tensor) -> bool:
    return (
        w1.dim() == 2
        and w2.dim() == 2
        and w1.shape[1] == w2.shape[1]
        and w1.dtype == w2.dtype
        and w1.device == w2.device
        and w1.is_contiguous()
        and w2.is_contiguous()
        and w1.untyped_storage().data_ptr()
        == w2.untyped_storage().data_ptr()  # same allocation, not just
        and w2.data_ptr() == w1.data_ptr() + w1.numel() * w1.element_size()
    )  # neighbours by chance


@torch.library.custom_op("vllm_bi_rocm::mm_cat2", mutates_args=())
def _mm_cat2_op(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    n1, n2 = w1.shape[0], w2.shape[0]
    if _adjacent(w1, w2):
        wcat = w1.as_strided((n1 + n2, w1.shape[1]), w1.stride())
        return _raw_matmul_persistent(x, wcat.t(), None, None)
    MERGE_STATS["fallback"] += 1
    y = x.new_empty((x.shape[0], n1 + n2))
    y[:, :n1] = _raw_matmul_persistent(x, w1.t(), None, None)
    y[:, n1:] = _raw_matmul_persistent(x, w2.t(), None, None)
    return y


@_mm_cat2_op.register_fake
def _(x, w1, w2):
    return x.new_empty((x.shape[0], w1.shape[0] + w2.shape[0]))


MERGE_STATS = {"fallback": 0, "remerge": 0}


def mm_cat2(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """[x @ w1.T | x @ w2.T] in one BI launch when w1, w2 are adjacent rows of one
    buffer (see link_nconcat)."""
    return _mm_cat2_op(x, w1, w2)


def _remerge(first, second) -> None:
    """Make first/second.weight adjacent views of ONE buffer, allocated once per pair
    and never reallocated.

    Weight sync safety: HIP graphs / torch.compile capture the buffer's address. A
    reload that copy_s into the params writes through the views (no-op here). A reload
    that REBINDS a param is repaired by copying its new values into the SAME buffer and
    re-pointing the param at it, so every captured address stays valid and sees the
    new values."""
    w1, w2 = first.weight, second.weight
    if w1.is_meta or w2.is_meta:
        return
    n1 = w1.shape[0]
    cat = getattr(second, "_q4bi_cat", None)
    if cat is None:
        if _adjacent(w1, w2):  # already one buffer: adopt it
            second._q4bi_cat = w1.as_strided(
                (n1 + w2.shape[0], w1.shape[1]), w1.stride()
            )
            return
        cat = torch.empty(
            (n1 + w2.shape[0], w1.shape[1]), dtype=w1.dtype, device=w1.device
        )
        second._q4bi_cat = cat
    if w1.data_ptr() == cat.data_ptr() and _adjacent(w1, w2):
        return
    if w1.data_ptr() != cat.data_ptr():
        cat[:n1].copy_(w1.data)
        w1.data = cat[:n1]
    if w2.data_ptr() != cat[n1:].data_ptr():
        cat[n1:].copy_(w2.data)
        w2.data = cat[n1:]
    MERGE_STATS["remerge"] += 1


def link_nconcat(first, second) -> None:
    """Make second.weight follow first.weight in one buffer.

    Params keep their identity; loads and syncs copy_ into the views. Re-merged after
    every process_weights_after_loading of `second` (initial load and layerwise
    reload)."""
    assert (
        getattr(first, "bias", None) is None and getattr(second, "bias", None) is None
    )
    second._q4bi_merge_first = first
    _remerge(first, second)
    _hook_post_load()


_POST_LOAD_HOOKED = False


def _hook_post_load() -> None:
    global _POST_LOAD_HOOKED
    if _POST_LOAD_HOOKED:
        return
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    orig = UnquantizedLinearMethod.process_weights_after_loading

    def process_weights_after_loading(self, layer):
        orig(self, layer)
        first = getattr(layer, "_q4bi_merge_first", None)
        if first is not None:
            _remerge(first, layer)

    UnquantizedLinearMethod.process_weights_after_loading = (
        process_weights_after_loading
    )
    _POST_LOAD_HOOKED = True


def install(rollout: bool = True) -> None:
    """Training entry point: install the gfx950 tiles. In vLLM,
    init_batch_invariance() does this and layernorm.py routes RMSNorm and
    GemmaRMSNorm to bi_rms_norm."""
    install_gfx950_tiles()
