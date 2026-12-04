# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""G1 gates for the BI GDN kernel. Bitwise on raw bits.

python gate_kernel.py OUT.json [MODEL_DIR]
  - whole prefill (each seq alone, trainer mode) is the reference R
  - packed: all 8 seqs in one call (trainer mode)            == R
  - rollout mode (vLLM cache slots): random chunked prefill, interleaved with other seqs,
    then token-by-token decode of the remainder in a batch    == R  (outputs and final state)
  - rollout decode batch varying size/order                     == R
  - rerun determinism
  - |o - fp64| accuracy
  - gated RMSNorm: rows alone vs in batches
  - timing
"""
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vllm.third_party.flash_linear_attention.ops.gdn_bi_rocm import gdn_bi_core, gated_rmsnorm_bi  # noqa: E402
from gdn_bi_record import gdn_ref  # noqa: E402

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
H, HV, K, V = 16, 32, 128, 128
C = 2 * H * K + HV * V
LENS = [1, 37, 63, 64, 65, 300, 2048, 4097]
res = {"checks": {}, "fails": []}


def check(name, ok, info=None):
    res["checks"][name] = {"ok": bool(ok), **({"info": info} if info is not None else {})}
    if not ok:
        res["fails"].append(name)
    print(("PASS " if ok else "FAIL ") + name, info if info is not None else "", flush=True)


def bits_eq(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int16 if x.element_size() == 2 else torch.int32),
                                              y.contiguous().view(torch.int16 if y.element_size() == 2 else torch.int32))


def load_params(model_dir):
    if model_dir:
        from safetensors import safe_open
        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        pre = None
        for k_ in idx:
            if k_.endswith("layers.0.linear_attn.A_log"):
                pre = k_[: -len("A_log")]
        assert pre, "no layer-0 linear_attn"
        out = {}
        for nm in ["A_log", "dt_bias", "conv1d.weight"]:
            with safe_open(os.path.join(model_dir, idx[pre + nm]), "pt", device="cpu") as f:
                out[nm] = f.get_tensor(pre + nm)
        print("real weights", {k: (tuple(v.shape), v.dtype) for k, v in out.items()})
        return (out["conv1d.weight"].reshape(C, 4).to(dev).to(torch.bfloat16).contiguous(),
                out["A_log"].to(dev), out["dt_bias"].to(dev), "real-layer0")
    g = torch.Generator().manual_seed(1)
    cw = ((torch.rand(C, 4, generator=g) - 0.5)).to(torch.bfloat16).to(dev)
    A_log = torch.log(torch.rand(HV, generator=g) * 15 + 1).float().to(dev)
    dt = (torch.randn(HV, generator=g) * 0.5).to(torch.bfloat16).to(dev)
    return cw, A_log, dt, "synthetic"


def main():
    out_path = sys.argv[1]
    model_dir = sys.argv[2] if len(sys.argv) > 2 else None
    cw, A_log, dt, src = load_params(model_dir)
    res["params"] = src
    torch.manual_seed(0)
    Ttot = sum(LENS)
    # realistic-ish raw projection activations
    X = (torch.randn(Ttot, C, device=dev) * 1.0).to(torch.bfloat16)
    BA = (torch.randn(Ttot, 2 * HV, device=dev) * 1.5).to(torch.bfloat16)  # packed [b, a] like in_proj_ba
    b_all, a_all = BA[:, :HV], BA[:, HV:]  # strided views
    cu_all = torch.tensor([0] + list(torch.tensor(LENS).cumsum(0).tolist()), dtype=torch.int32, device=dev)
    starts = cu_all.tolist()

    def seg(n):
        return slice(starts[n], starts[n + 1])

    # --- R: each sequence alone, trainer mode
    R_o, R_h = [], []
    for n, L in enumerate(LENS):
        cu = torch.tensor([0, L], dtype=torch.int32, device=dev)
        o, h = gdn_bi_core(X[seg(n)], a_all[seg(n)], b_all[seg(n)], cw, A_log, dt, cu, H, output_final_state=True)
        R_o.append(o.clone()); R_h.append(h[0].clone())
    torch.cuda.synchronize()

    # rerun
    o2, _ = gdn_bi_core(X[seg(7)], a_all[seg(7)], b_all[seg(7)], cw, A_log, dt,
                        torch.tensor([0, LENS[7]], dtype=torch.int32, device=dev), H)
    check("rerun_bitwise", bits_eq(o2, R_o[7]))

    # --- packed all 8 (trainer mode), and shuffled order
    o, h = gdn_bi_core(X, a_all, b_all, cw, A_log, dt, cu_all, H, output_final_state=True)
    ok = all(bits_eq(o[seg(n)], R_o[n]) and bits_eq(h[n], R_h[n]) for n in range(len(LENS)))
    check("packed8_vs_alone", ok)
    perm = list(range(len(LENS)))
    random.Random(3).shuffle(perm)
    Xp = torch.cat([X[seg(n)] for n in perm]); BAp = torch.cat([BA[seg(n)] for n in perm])
    cup = torch.tensor([0] + list(torch.tensor([LENS[n] for n in perm]).cumsum(0).tolist()), dtype=torch.int32, device=dev)
    o, h = gdn_bi_core(Xp, BAp[:, HV:], BAp[:, :HV], cw, A_log, dt, cup, H, output_final_state=True)
    ok = all(bits_eq(o[cup[i]:cup[i + 1]], R_o[n]) and bits_eq(h[i], R_h[n]) for i, n in enumerate(perm))
    check("packed8_shuffled_vs_alone", ok)

    # --- rollout mode: slots, chunked prefill interleaved + decode
    for layout in ("dim_first", "transposed"):
        nslots = 64
        if layout == "dim_first":
            conv_state = torch.randn(nslots, C, 3, device=dev).to(torch.bfloat16)  # garbage: must be ignored w/o init
        else:
            conv_state = torch.randn(nslots, 3, C, device=dev).to(torch.bfloat16).transpose(1, 2)
        if layout == "dim_first":
            ssm = torch.randn(nslots, HV, V, K, device=dev)  # garbage
        else:  # slot stride padded, like a vLLM hybrid page
            ssm = torch.randn(nslots, HV * V * K + 4096, device=dev)[:, :HV * V * K].unflatten(1, (HV, V, K))
        rng = random.Random(7 if layout == "dim_first" else 8)
        slot_of = {n: 10 + 3 * n for n in range(len(LENS))}
        pos = [0] * len(LENS)
        out_r = [torch.empty_like(R_o[n]) for n in range(len(LENS))]
        # phase A: chunked prefill of random cut points, random subsets per step (mixed with decodes of done seqs)
        prefill_end = {n: (L if L < 64 else rng.randint(L // 2, L - 1)) for n, L in enumerate(LENS)}
        steps = 0
        while True:
            active = [n for n in range(len(LENS)) if pos[n] < LENS[n]]
            if not active:
                break
            pick = [n for n in active if rng.random() < 0.7] or active[:1]
            rng.shuffle(pick)
            chunks = []
            for n in pick:
                if pos[n] < prefill_end[n]:
                    ln = min(prefill_end[n] - pos[n], rng.choice([1, 5, 63, 64, 100, 777, 2000]))
                else:
                    ln = 1  # decode
                chunks.append((n, pos[n], ln))
            xs = torch.cat([X[starts[n] + p: starts[n] + p + ln] for n, p, ln in chunks])
            bas = torch.cat([BA[starts[n] + p: starts[n] + p + ln] for n, p, ln in chunks])
            cu = torch.tensor([0] + list(torch.tensor([c[2] for c in chunks]).cumsum(0).tolist()), dtype=torch.int32, device=dev)
            slots = torch.tensor([slot_of[n] for n, _, _ in chunks], dtype=torch.int32, device=dev)
            hinit = torch.tensor([p > 0 for _, p, _ in chunks], dtype=torch.bool, device=dev)
            all_decode = all(p > 0 and ln == 1 for _, p, ln in chunks)
            o, _ = gdn_bi_core(xs, bas[:, HV:], bas[:, :HV], cw, A_log, dt, cu, H,
                               conv_state=conv_state, ssm_state=ssm, state_indices=slots,
                               has_initial_state=None if all_decode else hinit)
            for i, (n, p, ln) in enumerate(chunks):
                out_r[n][p:p + ln] = o[cu[i]:cu[i + 1]]
                pos[n] += ln
            steps += 1
        ok_o = all(bits_eq(out_r[n], R_o[n]) for n in range(len(LENS)))
        ok_h = all(bits_eq(ssm[slot_of[n]], R_h[n]) for n in range(len(LENS)))
        bad = [n for n in range(len(LENS)) if not bits_eq(out_r[n], R_o[n])]
        check(f"rollout_chunked+decode_{layout}_outputs", ok_o, {"steps": steps, "bad_seqs": bad})
        check(f"rollout_chunked+decode_{layout}_final_state", ok_h)

    # --- pure token-by-token decode of every token (first token is a len-1 prefill w/o init)
    conv_state = torch.zeros(64, C, 3, device=dev, dtype=torch.bfloat16)
    ssm = torch.zeros(64, HV, V, K, device=dev)
    sel = [0, 1, 2, 3, 4, 5]  # lens up to 300
    out_d = [torch.empty_like(R_o[n]) for n in sel]
    for t in range(max(LENS[n] for n in sel)):
        act = [n for n in sel if t < LENS[n]]
        xs = torch.stack([X[starts[n] + t] for n in act]); bas = torch.stack([BA[starts[n] + t] for n in act])
        cu = torch.arange(len(act) + 1, dtype=torch.int32, device=dev)
        slots = torch.tensor([5 + n for n in act], dtype=torch.int32, device=dev)
        hinit = torch.tensor([t > 0] * len(act), dtype=torch.bool, device=dev)
        o, _ = gdn_bi_core(xs, bas[:, HV:], bas[:, :HV], cw, A_log, dt, cu, H, conv_state=conv_state,
                           ssm_state=ssm, state_indices=slots, has_initial_state=hinit if t == 0 else None)
        for i, n in enumerate(act):
            out_d[sel.index(n)][t] = o[i]
    check("pure_decode_vs_prefill", all(bits_eq(out_d[i], R_o[n]) for i, n in enumerate(sel)))

    # padding slot (NULL=0) rows are skipped and do not disturb others
    cu = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    ssm0 = ssm[0].clone()
    gdn_bi_core(X[:2], a_all[:2], b_all[:2], cw, A_log, dt, cu, H, conv_state=conv_state, ssm_state=ssm,
                state_indices=torch.tensor([0, 0], dtype=torch.int32, device=dev))
    check("null_slot_untouched", bits_eq(ssm[0], ssm0))

    # --- accuracy vs fp64
    errs = {}
    for n in [1, 5, 6]:
        cu = torch.tensor([0, LENS[n]], dtype=torch.int32, device=dev)
        ref = gdn_ref(X[seg(n)], a_all[seg(n)], b_all[seg(n)], cw, A_log, dt, cu, H)
        e = (R_o[n].double() - ref).abs()
        errs[LENS[n]] = {"max_abs": e.max().item(), "ref_absmax": ref.abs().max().item(),
                         "mean_abs": e.mean().item()}
    check("accuracy_vs_fp64", all(v["max_abs"] <= 2e-2 * max(1.0, v["ref_absmax"]) for v in errs.values()), errs)

    # --- gated rmsnorm row invariance
    T = 4097
    xo = torch.randn(T, HV, V, device=dev).to(torch.bfloat16)
    z = torch.randn(T, HV * V + 512, device=dev).to(torch.bfloat16)[:, :HV * V].view(T, HV, V)
    w = (torch.randn(V, device=dev) * 0.1 + 1).to(torch.bfloat16)
    full = gated_rmsnorm_bi(xo, z, w, 1e-6)
    ok = True
    for M in [1, 2, 7, 64, 65, 1000]:
        idx = torch.randperm(T, device=dev)[:M].sort().values
        part = gated_rmsnorm_bi(xo[idx].contiguous(), z[idx], w, 1e-6)
        ok &= bits_eq(part, full[idx])
    ref = xo.float() * torch.rsqrt(xo.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float() * torch.nn.functional.silu(z.float())
    check("gated_rmsnorm_row_invariant", ok, {"max_abs_vs_fp32": (full.float() - ref).abs().max().item()})

    # --- timing
    tim = {}
    def bench(fn, it=10):
        fn(); torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(it):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t0) / it * 1e3
    for L in [512, 4096, 8192]:
        x = torch.randn(L, C, device=dev).to(torch.bfloat16); ba = torch.randn(L, 2 * HV, device=dev).to(torch.bfloat16)
        cu = torch.tensor([0, L], dtype=torch.int32, device=dev)
        tim[f"prefill_1seq_T{L}_ms"] = bench(lambda: gdn_bi_core(x, ba[:, HV:], ba[:, :HV], cw, A_log, dt, cu, H))
    for nseq, L in [(8, 4096), (32, 4096)]:
        x = torch.randn(nseq * L, C, device=dev).to(torch.bfloat16); ba = torch.randn(nseq * L, 2 * HV, device=dev).to(torch.bfloat16)
        cu = torch.arange(nseq + 1, dtype=torch.int32, device=dev) * L
        tim[f"packed_{nseq}x{L}_ms"] = bench(lambda: gdn_bi_core(x, ba[:, HV:], ba[:, :HV], cw, A_log, dt, cu, H), 3)
    for Bsz in [1, 64, 256]:
        cs = torch.zeros(Bsz + 1, C, 3, device=dev, dtype=torch.bfloat16); st = torch.zeros(Bsz + 1, HV, V, K, device=dev)
        x = torch.randn(Bsz, C, device=dev).to(torch.bfloat16); ba = torch.randn(Bsz, 2 * HV, device=dev).to(torch.bfloat16)
        cu = torch.arange(Bsz + 1, dtype=torch.int32, device=dev); sl = torch.arange(1, Bsz + 1, dtype=torch.int32, device=dev)
        tim[f"decode_B{Bsz}_ms"] = bench(lambda: gdn_bi_core(x, ba[:, HV:], ba[:, :HV], cw, A_log, dt, cu, H, conv_state=cs, ssm_state=st, state_indices=sl), 50)
    res["timing"] = tim
    print(json.dumps(tim, indent=1))
    res["ok"] = not res["fails"]
    json.dump(res, open(out_path, "w"), indent=1)
    print("ALL PASS" if res["ok"] else f"FAILS: {res['fails']}")


if __name__ == "__main__":
    main()
