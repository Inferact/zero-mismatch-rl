# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test-only recorder for the ROCm batch-invariant GDN layer path.

Wraps vllm.model_executor.layers.mamba.gdn.qwen_gdn_bi_rocm.forward_core_bi
(looked up at call time by _forward_core_rocm, so patching the module
attribute is enough) and records one layer's per-call kernel inputs/outputs:

  dump mode (eager engines): one file per call, <dir>/call%06d.pt, plus
      <dir>/params.pt (conv_w, A_log, dt_bias, norm_w, eps, act, H).
  ring mode (HIP-graph safe): static device buffers + a device-side row
      counter, filled by Triton kernels that are captured into the graph;
      save with save_ring(path) after the run.

The file formats match the replay gates' inputs. Install in the process that
runs the model (in-process engine: call install() before building the LLM;
multiprocess engine: from a sitecustomize.py on PYTHONPATH, see
install_from_env()).
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_CFG = {"dump_dir": None, "ring_rows": 0, "layer": "layers.0.linear_attn", "n": 0}
_R: dict = {}


# ----------------------------------------------------------------- install
def install(dump_dir: str | None = None, ring_rows: int = 0,
            layer_suffix: str = "layers.0.linear_attn") -> None:
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_bi_rocm as m

    if getattr(m.forward_core_bi, "_gdn_bi_record", False):
        return
    _CFG.update(dump_dir=dump_dir, ring_rows=int(ring_rows), layer=layer_suffix, n=0)
    orig = m.forward_core_bi

    def wrapped(self, qkvz, ba, z_out, core_attn_out):
        r = orig(self, qkvz, ba, z_out, core_attn_out)
        if self.prefix.endswith(_CFG["layer"]):
            _after(self, qkvz, ba, core_attn_out)
        return r

    wrapped._gdn_bi_record = True
    m.forward_core_bi = wrapped


def install_from_env() -> None:
    """GDN_BI_RECORD_DUMP=<dir> and/or GDN_BI_RECORD_RING=<rows>,
    GDN_BI_RECORD_LAYER=<prefix suffix>. For a sitecustomize.py:
        import gdn_bi_record; gdn_bi_record.install_from_env()"""
    d = os.environ.get("GDN_BI_RECORD_DUMP")
    r = int(os.environ.get("GDN_BI_RECORD_RING", "0"))
    if d or r:
        install(d, r, os.environ.get("GDN_BI_RECORD_LAYER", "layers.0.linear_attn"))


# ----------------------------------------------------------------- capture
def _inputs(self, qkvz, ba, md):
    """The same derived tensors forward_core_bi feeds the kernel."""
    T = md.num_actual_tokens
    HV = self.num_v_heads // self.tp_size
    V = self.head_v_dim
    qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
    mixed_qkv = qkvz[:T, :qkv_size]
    z = qkvz[:T, qkv_size:].view(T, HV, V)
    b, a = self.split_ba(ba[:T])
    return T, HV, V, mixed_qkv, a, b, z


def _after(self, qkvz, ba, core_attn_out):
    from vllm.forward_context import get_forward_context

    md = get_forward_context().attn_metadata
    md = md.get(self.prefix) if isinstance(md, dict) else None
    if md is None or md.num_actual_tokens == 0:
        return
    nseq = md.num_decodes + md.num_prefills
    spec = md.spec_sequence_masks is not None
    if nseq == 0 and not spec:
        return
    T, HV, V, mixed_qkv, a, b, z = _inputs(self, qkvz, ba, md)
    out = core_attn_out[:T]
    has_init = md.has_initial_state if md.num_prefills > 0 else None
    cu = md.non_spec_query_start_loc[: nseq + 1] if nseq > 0 else None
    if _CFG["ring_rows"] and not spec:
        if not _R:
            ring_init(_CFG["ring_rows"], mixed_qkv.shape[1], HV, V, mixed_qkv.device)
        if _CFG["dump_dir"] and _CFG["n"] == 0:
            _save_params(self)
            _CFG["n"] = 1
        ring_record(mixed_qkv, a, b, z, out, cu, md.non_spec_state_indices_tensor, has_init)
        return
    if _CFG["dump_dir"] and not _CFG["ring_rows"] and not torch.cuda.is_current_stream_capturing():
        if spec:
            _dump_spec(self, mixed_qkv, a, b, z, out, md, nseq, has_init)
        else:
            _dump(self, mixed_qkv, a, b, z, cu, md.non_spec_state_indices_tensor[:nseq],
                  has_init, out, md)


def _norm_activation(layer) -> str:
    act = getattr(layer.norm, "activation", "sigmoid")
    return "sigmoid" if act == "sigmoid" else "silu"


def _save_params(layer):
    os.makedirs(_CFG["dump_dir"], exist_ok=True)
    torch.save(dict(conv_w=layer.conv1d.weight.detach().cpu().clone(), A_log=layer.A_log.detach().cpu(),
                    dt_bias=layer.dt_bias.detach().cpu(), norm_w=layer.norm.weight.detach().cpu(),
                    eps=layer.norm.eps, act=_norm_activation(layer), H=layer.num_k_heads),
               os.path.join(_CFG["dump_dir"], "params.pt"))


def _dump(layer, mixed_qkv, a, b, z, cu, slots, has_init, out, md):
    d = {k: v.detach().cpu().clone() for k, v in dict(
        mixed_qkv=mixed_qkv, a=a, b=b, z=z, cu=cu, slots=slots, out=out).items()}
    d["has_init"] = None if has_init is None else has_init[: cu.numel() - 1].cpu().clone()
    d["num_decodes"] = md.num_decodes
    d["num_prefills"] = md.num_prefills
    if _CFG["n"] == 0:
        _save_params(layer)
    torch.save(d, os.path.join(_CFG["dump_dir"], f"call{_CFG['n']:06d}.pt"))
    _CFG["n"] += 1


def _dump_spec(layer, mixed_qkv, a, b, z, out, md, nseq, has_init):
    def c(t):
        return None if t is None else t.detach().cpu().clone()
    ns = md.num_spec_decodes
    d = dict(spec=True, mixed_qkv=c(mixed_qkv), a=c(a), b=c(b), z=c(z), out=c(out),
             spec_cu=c(md.spec_query_start_loc[: ns + 1]), spec_slots=c(md.spec_state_indices_tensor[:ns]),
             num_accepted=c(md.num_accepted_tokens[:ns]), nseq=nseq,
             spec_idx=None if nseq == 0 else c(md.spec_token_indx),
             nonspec_idx=None if nseq == 0 else c(md.non_spec_token_indx),
             cu=None if nseq == 0 else c(md.non_spec_query_start_loc[: nseq + 1]),
             slots=None if nseq == 0 else c(md.non_spec_state_indices_tensor[:nseq]),
             has_init=None if has_init is None else c(has_init[:nseq]))
    if _CFG["n"] == 0:
        _save_params(layer)
    torch.save(d, os.path.join(_CFG["dump_dir"], f"call{_CFG['n']:06d}.pt"))
    _CFG["n"] += 1


# ----------------------------------------------------------------- ring (HIP-graph safe)
def ring_init(rows, C, HV, V, dev):
    _R.update(dict(
        x=torch.zeros(rows, C, dtype=torch.bfloat16, device=dev),
        ab=torch.zeros(rows, 2 * HV, dtype=torch.bfloat16, device=dev),
        z=torch.zeros(rows, HV * V, dtype=torch.bfloat16, device=dev),
        out=torch.zeros(rows, HV * V, dtype=torch.bfloat16, device=dev),
        meta=torch.zeros(rows, 4, dtype=torch.int32, device=dev),  # slot, first_in_piece, has_init, call
        ctr=torch.zeros(2, dtype=torch.int32, device=dev),  # rows used, calls
        rows=rows))


@triton.jit
def _copy_row(SRC, stride_src, DST, n, BLOCK: tl.constexpr):
    for c in range(0, n, BLOCK):
        o = c + tl.arange(0, BLOCK)
        m = o < n
        tl.store(DST + o, tl.load(SRC + o, mask=m), mask=m)


@triton.jit
def _record(X, sx, A, sa, B, sb, Z, sz, O, so, CU, SLOTS, HINIT, has_mask,
            RX, RAB, RZ, RO, RM, CTR, MAXR, C, HV, HVV, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    base = tl.load(CTR)
    call = tl.load(CTR + 1)
    bos = tl.load(CU + i)
    eos = tl.load(CU + i + 1)
    slot = tl.load(SLOTS + i)
    hi = 1
    if has_mask != 0:
        hi = tl.load(HINIT + i).to(tl.int32)
    for r in range(bos, eos):
        d = base + r
        if d < MAXR:
            _copy_row(X + r * sx, 0, RX + d * C, C, BLOCK)
            _copy_row(A + r * sa, 0, RAB + d * (2 * HV) + HV, HV, BLOCK)
            _copy_row(B + r * sb, 0, RAB + d * (2 * HV), HV, BLOCK)
            _copy_row(Z + r * sz, 0, RZ + d * HVV, HVV, BLOCK)
            _copy_row(O + r * so, 0, RO + d * HVV, HVV, BLOCK)
            tl.store(RM + d * 4 + 0, slot)
            tl.store(RM + d * 4 + 1, (r == bos).to(tl.int32))
            tl.store(RM + d * 4 + 2, hi)
            tl.store(RM + d * 4 + 3, call)


@triton.jit
def _advance(CTR, CU, N):
    t = tl.load(CU + N)
    tl.store(CTR, tl.load(CTR) + t)
    tl.store(CTR + 1, tl.load(CTR + 1) + 1)


def ring_record(mixed_qkv, a, b, z, out, cu, slots, has_init):
    if not _R:
        return
    N = cu.numel() - 1
    T, C = mixed_qkv.shape
    HV = a.shape[1]
    HVV = z.shape[1] * z.shape[2]
    hm = has_init if has_init is not None else slots
    _record[(N,)](mixed_qkv, mixed_qkv.stride(0), a, a.stride(0), b, b.stride(0), z, z.stride(0),
                  out, out.stride(0), cu, slots, hm, int(has_init is not None),
                  _R["x"], _R["ab"], _R["z"], _R["out"], _R["meta"], _R["ctr"], _R["rows"],
                  C, HV, HVV, BLOCK=1024)
    _advance[(1,)](_R["ctr"], cu, N)


def save_ring(path):
    n = min(int(_R["ctr"][0].item()), _R["rows"])
    torch.save({k: _R[k][:n].cpu() for k in ("x", "ab", "z", "out", "meta")}
               | {"calls": int(_R["ctr"][1].item())}, path)
    return n


# ----------------------------------------------------------------- FP64 reference
def gdn_ref(mixed_qkv, a, b, conv_weight, A_log, dt_bias, cu_seqlens, H, K=128, V=128):
    """Exact math in float64, per sequence, zero initial state. Returns [T, HV, V] float64."""
    x = mixed_qkv.double()
    T, C = x.shape
    HV = (C - 2 * H * K) // V
    w = conv_weight.double()
    out = torch.empty((T, HV, V), dtype=torch.float64, device=x.device)
    cu = cu_seqlens.tolist()
    for n in range(len(cu) - 1):
        s, e = cu[n], cu[n + 1]
        L = e - s
        xs = torch.cat([x.new_zeros(3, C), x[s:e]], 0)
        conv = sum(xs[j:j + L] * w[:, j] for j in range(4))
        conv = conv * torch.sigmoid(conv)
        q = conv[:, :H * K].view(L, H, K)
        k = conv[:, H * K:2 * H * K].view(L, H, K)
        v = conv[:, 2 * H * K:].view(L, HV, V)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        rep = HV // H
        q = q.repeat_interleave(rep, 1) * K ** -0.5
        k = k.repeat_interleave(rep, 1)
        g = -torch.exp(A_log.double()) * torch.nn.functional.softplus(a[s:e].double() + dt_bias.double())
        beta = torch.sigmoid(b[s:e].double())
        h = x.new_zeros(HV, V, K)
        for t in range(L):
            h = h * torch.exp(g[t])[:, None, None]
            kv = (h * k[t][:, None, :]).sum(-1)
            u = (v[t] - kv) * beta[t][:, None]
            h = h + u[:, :, None] * k[t][:, None, :]
            out[s + t] = (h * q[t][:, None, :]).sum(-1)
    return out
