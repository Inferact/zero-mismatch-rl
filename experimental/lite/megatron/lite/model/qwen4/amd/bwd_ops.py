"""Trainer GDN / PLE ops on ROCm with deterministic backward references.

gdn_op: same signature and visible forward as vllm_ops_amd.gdn_op (the rollout's BI kernels),
functional_op = gdn_ref.gdn_functional (deterministic, no aten::matmul, ~fast).
"""

from __future__ import annotations

from .._recompute import visible_functional_vjp

from .gdn_ref import gdn_functional


def _lin(x, w):
    from vllm.model_executor.determinism.bi_linear_rocm import bi_linear

    return bi_linear(x, w)


def gdn_op(x, w_qkv, w_z, w_b, w_a, w_conv, A_log, dt_bias, w_norm, w_out, cu_seqlens, *,
           num_k_heads, head_k_dim, num_v_heads, head_v_dim, rms_norm_eps):
    from .. import vllm_ops_amd as amd

    amd.install()
    kw = dict(num_k_heads=num_k_heads, head_k_dim=head_k_dim, num_v_heads=num_v_heads,
              head_v_dim=head_v_dim, rms_norm_eps=rms_norm_eps)

    def functional_op(inp, wqkv, wz, wb, wa, wconv, alog, dtb, wnorm, wout):
        return gdn_functional(inp, wqkv, wz, wb, wa, wconv, alog, dtb, wnorm, wout, cu_seqlens,
                              lin=_lin, **kw)

    if amd._mode() == "ref":
        visible_op = amd._ref_visible(functional_op)
    else:
        def visible_op(inp, wqkv, wz, wb, wa, wconv, alog, dtb, wnorm, wout):
            from .gdn_trainer import gdn_visible_forward

            return gdn_visible_forward(inp, wqkv, wz, wb, wa, wconv, alog, dtb, wnorm, wout,
                                       cu_seqlens, **kw)

    return visible_functional_vjp(
        visible_op, functional_op,
        (x, w_qkv, w_z, w_b, w_a, w_conv, A_log, dt_bias, w_norm, w_out),
        version_indices=(1, 2, 3, 4, 5, 6, 7, 8, 9),
    )


def ple_op(hidden_states, ple_emb, w_key, w_val, w_norm_key, w_norm_query, w_norm_conv, w_conv1d,
           cu_seqlens, *, hc_count, rms_norm_eps, dilation=3):
    """vllm_ops.ple_op with a deterministic functional_op: the dilated depthwise conv is written as
    shifted FMAs (ROCm F.conv1d weight-grad is non-deterministic), norms use sum()/n, and
    linears use bi_linear. The visible_op is vllm_ops.py's unchanged (common ple_gate/ple_conv kernels)."""
    import math

    import torch

    from .. import vllm_ops as zm

    from .gdn_ref import causal_depthwise_conv_silu

    captured = {}

    def _grab(visible_op, functional_op, inputs, **kw):
        captured["v"] = visible_op
        return None

    # reuse vllm_ops.py's visible_op verbatim. On ROCm vllm_ops.ple_op is re-exported as the AMD op (which
    # delegates here), so call the original, kept by vllm_ops_amd as _zm_ple_op.
    from .. import vllm_ops_amd as amd

    orig = zm.visible_functional_vjp
    zm.visible_functional_vjp = _grab
    try:
        amd._zm_ple_op(hidden_states, ple_emb, w_key, w_val, w_norm_key, w_norm_query, w_norm_conv,
                  w_conv1d, cu_seqlens, hc_count=hc_count, rms_norm_eps=rms_norm_eps,
                  dilation=dilation)
    finally:
        zm.visible_functional_vjp = orig
    visible_op = captured["v"]

    def _gemma(x, w, h):
        return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) / h + rms_norm_eps) * (
            1.0 + w.float().view(1, hc_count, h))

    def functional_op(hs, emb, wk, wv, wnk, wnq, wnc, wc):
        t, hc_h = hs.shape
        h = hc_h // hc_count
        key = _lin(emb, wk).float().view(t, hc_count, h)
        val = _lin(emb, wv).float().view(t, 1, h)
        q = hs.float().view(t, hc_count, h)
        # Note: the gate sign(d)*sqrt(|d|) has derivative ~1/(2 sqrt|d|). Near d=0 the bf16
        # rounding of the key projection (as in the rollout) moves the key/query/norm grads ~38%
        # (rel L2, random weights) from an all-FP64 evaluation; the vllm_ops.py reference is identical. Inherent.
        dot = (_gemma(key, wnk, h) * _gemma(q, wnq, h)).sum(dim=-1, keepdim=True) / math.sqrt(float(h))
        gate = torch.sigmoid(torch.sign(dot) * torch.sqrt(torch.clamp(dot.abs(), min=1e-6)))
        gated = (gate * val).view(t, hc_h)
        conv_in = _gemma(gated.view(t, hc_count, h), wnc, h).view(t, hc_h)
        cu_list = cu_seqlens.tolist()
        conv_all = torch.cat([causal_depthwise_conv_silu(conv_in[s:e], wc, dilation=dilation)
                              for s, e in zip(cu_list[:-1], cu_list[1:])], dim=0)
        return (gated + conv_all + hs.float()).to(hs.dtype)

    return visible_functional_vjp(
        visible_op, functional_op,
        (hidden_states, ple_emb, w_key, w_val, w_norm_key, w_norm_query, w_norm_conv, w_conv1d),
        version_indices=(2, 3, 4, 5, 6, 7),
    )
