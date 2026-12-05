"""Qwen4 MoE for the mLite trainer on ROCm (dispatched from qwen4/vllm_ops_amd.py): forward = the rollout's own BI kernels, backward = VJP
of a torch reference (as on CUDA). Requires VLLM_BATCH_INVARIANT=1 + vllm init_batch_invariance() in the trainer process
(the BI MoE tile table is built into vLLM's fused_moe).

Rollout path mirrored (vLLM 0.35 qwen4 image, AITER off, no fused shared expert):
  router  : GateLinear -> ReplicatedLinear -> linear_batch_invariant (bf16 logits) -> fused_topk softmax, renormalize
  routed  : Triton fused_experts (BI tiles) -> moe_sum over top-k
  shared  : Qwen3MoeMLP: gate_up (merged [gate; up]) -> SiluAndMul -> down; out = F.sigmoid(shared_expert_gate(x)) * out
  output  : shared + routed (moe_runner), one bf16 tensor  -> moe_combined_op
moe_combined_op backward: deterministic FP32 reference (_RoutedExperts, explicit fixed-order backward, no atomics).
moe_op keeps vllm_ops.py's signature and returns (routed, shared, shared_gate) for an HC path that combines them itself.
Eager numerics only: the rollout must run these ops unfused.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _lbi(x, w):
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    return linear_batch_invariant(x, w, None)


def _silu_and_mul(gu):
    out = gu.new_empty(gu.shape[:-1] + (gu.shape[-1] // 2,))
    torch.ops._C.silu_and_mul(out, gu)
    return out


def _visible_parts(inp, wg, w13, w2, wsg, wsu, wsd, wseg, top_k, renormalize):
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
    with torch.no_grad():
        logits = _lbi(inp, wg)
        tw, ti, _ = fused_topk(inp, logits, top_k, renormalize)
        routed = fused_experts(inp, w13, w2, tw, ti)
        sh = _lbi(_silu_and_mul(_lbi(inp, torch.cat([wsg, wsu], dim=0))), wsd)
        sgate = _lbi(inp, wseg)
    return routed, sh, sgate


def _functional_parts(inp, wg, w13, w2, wsg, wsu, wsd, wseg, top_k, renormalize):
    t, h = inp.shape
    sh = F.linear(F.silu(F.linear(inp, wsg)) * F.linear(inp, wsu), wsd)
    sgate = F.linear(inp, wseg)
    logits = F.linear(inp, wg).float()
    if renormalize:
        vals, idx = torch.topk(logits, top_k, dim=-1)
        w = torch.softmax(vals, dim=-1)
    else:
        w, idx = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)
    flat_e = idx.reshape(-1)
    order = torch.argsort(flat_e)
    s_e = flat_e[order]
    s_t = torch.arange(t, device=inp.device).repeat_interleave(top_k)[order]
    s_w = w.reshape(-1)[order]
    acc = torch.zeros((t, h), dtype=torch.float32, device=inp.device)
    eids, cnts = torch.unique_consecutive(s_e, return_counts=True)
    off = 0
    for e, c in zip(eids.tolist(), cnts.tolist()):
        tids = s_t[off:off + c]
        g, u = F.linear(inp.index_select(0, tids), w13[e]).chunk(2, dim=-1)
        acc.index_add_(0, tids, F.linear(F.silu(g) * u, w2[e]).float() * s_w[off:off + c, None])
        off += c
    return acc.to(inp.dtype), sh, sgate


# ---- deterministic backward (eager FP32, torch.mm, no atomics); see moe_bwd.py for the notes
def _cd(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _mm(a, b_t):
    """a @ b_t.T with torch.mm (row-major b_t: [N, K])."""
    return torch.mm(a, b_t.t())


class _RoutedExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wk, idx, w13, w2):
        # x [T, H] (cd), wk [T, k] (cd), idx [T, k] int, w13 [E, 2I, H], w2 [E, H, I] -> [T, H] (cd)
        T, k = idx.shape
        cd = x.dtype
        flat = idx.reshape(-1).long()
        order = torch.sort(flat, stable=True).indices  # slots grouped by expert, slot order within an expert
        counts = torch.bincount(flat, minlength=w13.shape[0]).tolist()
        Y = torch.empty((T * k, x.shape[1]), dtype=cd, device=x.device)
        off = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            s = order[off:off + c]
            xe = x.index_select(0, s // k)
            g, u = _mm(xe, w13[e].to(cd)).chunk(2, dim=-1)
            Y[s] = _mm(torch.nn.functional.silu(g) * u, w2[e].to(cd))  # unique rows
            off += c
        out = (Y.view(T, k, -1) * wk.unsqueeze(-1)).sum(1)  # fixed-order combine over the k choices
        ctx.save_for_backward(x, wk, idx, w13, w2, Y, order)
        ctx.counts = counts
        return out

    @staticmethod
    def backward(ctx, go):
        x, wk, idx, w13, w2, Y, order = ctx.saved_tensors
        T, k = idx.shape
        cd = x.dtype
        go = go.to(cd)
        Yv = Y.view(T, k, -1)
        g_wk = (Yv * go.unsqueeze(1)).sum(-1)
        gY = (wk.unsqueeze(-1) * go.unsqueeze(1)).reshape(T * k, -1)
        gXs = torch.zeros((T * k, x.shape[1]), dtype=cd, device=x.device)
        g13 = torch.zeros(w13.shape, dtype=cd, device=x.device) if ctx.needs_input_grad[3] else None
        g2 = torch.zeros(w2.shape, dtype=cd, device=x.device) if ctx.needs_input_grad[4] else None
        off = 0
        for e, c in enumerate(ctx.counts):
            if c == 0:
                continue
            s = order[off:off + c]
            xe = x.index_select(0, s // k)
            w13e, w2e = w13[e].to(cd), w2[e].to(cd)
            g, u = _mm(xe, w13e).chunk(2, dim=-1)
            sg = torch.sigmoid(g)
            silu = g * sg
            a = silu * u
            gye = gY.index_select(0, s)
            if g2 is not None:
                g2[e] = torch.mm(gye.t(), a)
            ga = torch.mm(gye, w2e)
            gh = torch.cat([ga * u * (sg * (1 + g * (1 - sg))), ga * silu], dim=-1)
            if g13 is not None:
                g13[e] = torch.mm(gh.t(), xe)
            gXs[s] = torch.mm(gh, w13e)  # unique rows
            off += c
        gx = gXs.view(T, k, -1).sum(1)  # fixed-order sum over the k choices
        return gx, g_wk, None, g13, g2


class _RoutedExpertsGrouped(torch.autograd.Function):
    """FP32 routed experts on the deterministic grouped GEMMs (moe_grouped.py); same math as _RoutedExperts."""

    @staticmethod
    def forward(ctx, x, wk, idx, w13, w2):
        from . import moe_grouped as mg
        T, k = idx.shape
        plan = mg.Plan(idx, w13.shape[0])
        Xs = plan.gather_tokens(x)                          # [P, H] fp32, zero pads
        Hs = mg.gmm(Xs, w13, plan, True, mg.CFG['gmm_h_nt'], mg.MODE['gmm_h_nt'])       # [P, 2I]
        g, u = Hs.chunk(2, dim=-1)
        As = torch.nn.functional.silu(g) * u                # [P, I]
        Ys = mg.gmm(As, w2, plan, True, mg.CFG['gmm_y_nt'], mg.MODE['gmm_y_nt'])        # [P, H]
        Y = plan.scatter(Ys, x.shape[1])                    # [T*k, H] per slot
        out = (Y.view(T, k, -1) * wk.unsqueeze(-1)).sum(1)  # fixed-order combine over the k choices
        ctx.save_for_backward(wk, w13, w2, Y, Xs, Hs, As)
        ctx.plan = plan
        return out

    @staticmethod
    def backward(ctx, go):
        from . import moe_grouped as mg
        wk, w13, w2, Y, Xs, Hs, As = ctx.saved_tensors
        plan = ctx.plan
        T, k = plan.T, plan.k
        go = go.float()
        g_wk = (Y.view(T, k, -1) * go.unsqueeze(1)).sum(-1)
        gYs = plan.gather((wk.unsqueeze(-1) * go.unsqueeze(1)).reshape(T * k, -1))  # [P, H]
        g2 = mg.wgrad(gYs, As, plan, mg.CFG['wg_w2'], mg.MODE['wg_w2']) if ctx.needs_input_grad[4] else None           # [E, H, I]
        gA = mg.gmm(gYs, w2, plan, False, mg.CFG['gmm_ga_nn'], mg.MODE['gmm_ga_nn'])                              # [P, I]
        g, u = Hs.chunk(2, dim=-1)
        sg = torch.sigmoid(g)
        silu = g * sg
        gHs = torch.cat([gA * u * (sg * (1 + g * (1 - sg))), gA * silu], dim=-1)    # [P, 2I]
        g13 = mg.wgrad(gHs, Xs, plan, mg.CFG['wg_w13'], mg.MODE['wg_w13']) if ctx.needs_input_grad[3] else None          # [E, 2I, H]
        gXs = mg.gmm(gHs, w13, plan, False, mg.CFG['gmm_gx_nn'], mg.MODE['gmm_gx_nn'])                             # [P, H]
        gx = plan.scatter(gXs, gXs.shape[1]).view(T, k, -1).sum(1)                  # fixed-order sum over k
        return gx, g_wk, None, g13, g2


def moe_functional(x, wg, w13, w2, wsg, wsu, wsd, wseg, ids, renormalize=True):
    """Differentiable reference of moe_combined_op given the routing ids [T, k]. Returns x.dtype."""
    cd = _cd(x)
    xc = x.to(cd)
    logits = _mm(xc, wg.to(cd))
    if renormalize:
        wk = torch.softmax(torch.gather(logits, 1, ids.long()), dim=-1)
    else:
        wk = torch.gather(torch.softmax(logits, dim=-1), 1, ids.long())
    fn = _RoutedExperts if cd == torch.float64 else _RoutedExpertsGrouped  # fp64: torch loop (grad-check only)
    routed = fn.apply(xc, wk, ids, w13, w2)
    g = _mm(xc, wsg.to(cd))
    sh = _mm(torch.nn.functional.silu(g) * _mm(xc, wsu.to(cd)), wsd.to(cd))
    gate = torch.sigmoid(_mm(xc, wseg.to(cd)))
    return (gate * sh + routed).to(x.dtype)


def _bi_routing_ids(inp, wg, top_k, renormalize):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
    with torch.no_grad():
        return fused_topk(inp, _lbi(inp, wg), top_k, renormalize)[1]


def _vjp():
    from .._recompute import visible_functional_vjp
    return visible_functional_vjp


def moe_op(x, w_gate, w_experts_w13, w_experts_w2, w_sh_gate, w_sh_up, w_sh_down, w_sh_expert_gate, *,
           num_experts, top_k, intermediate_size, renormalize=True):
    """vllm_ops.py signature: (routed, shared, shared_gate); shared is ungated, shared_gate the pre-sigmoid logit."""
    del num_experts, intermediate_size

    def visible_op(*a):
        return _visible_parts(*a, top_k, renormalize)

    def functional_op(*a):
        return _functional_parts(*a, top_k, renormalize)

    return _vjp()(visible_op, functional_op,
                  (x, w_gate, w_experts_w13, w_experts_w2, w_sh_gate, w_sh_up, w_sh_down, w_sh_expert_gate),
                  version_indices=(1, 2, 3, 4, 5, 6, 7))


def moe_combined_op(x, w_gate, w_experts_w13, w_experts_w2, w_sh_gate, w_sh_up, w_sh_down, w_sh_expert_gate, *,
                    num_experts, top_k, intermediate_size, renormalize=True):
    """AMD rollout form: shared + routed with shared = sigmoid(shared_gate) * shared_mlp, bf16 ops in rollout order."""
    del num_experts, intermediate_size

    def visible_op(*a):
        routed, sh, sgate = _visible_parts(*a, top_k, renormalize)
        with torch.no_grad():
            return F.sigmoid(sgate) * sh + routed

    def functional_op(inp, wg, w13, w2, wsg, wsu, wsd, wseg):
        # routing = the forward's BI routing; weights stay differentiable (softmax over the selected logits)
        ids = _bi_routing_ids(inp, wg, top_k, renormalize)
        return moe_functional(inp, wg, w13, w2, wsg, wsu, wsd, wseg, ids, renormalize)

    return _vjp()(visible_op, functional_op,
                  (x, w_gate, w_experts_w13, w_experts_w2, w_sh_gate, w_sh_up, w_sh_down, w_sh_expert_gate),
                  version_indices=(1, 2, 3, 4, 5, 6, 7))
