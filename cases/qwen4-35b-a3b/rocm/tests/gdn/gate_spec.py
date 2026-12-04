# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""G2-spec gate for the BI GDN kernel: MTP spec-verify == prefill, bitwise.

python gate_spec.py OUT.json [MODEL_DIR]
vLLM MTP layout (mirrored): state_indices [N, 1+k]; recurrent state read from slot[acc-1], the state
after each verify token t stored in slot[t]; conv state width 3+k, window at entries acc-1..acc+1,
updated to window[1:] ++ x. Prefill (non-spec) uses slot[:, 0] and conv entries 0..2.
Simulation: per sequence a true token stream; random prefill length, then verify steps with
d in 0..k drafts (varlen), the first `a` inputs true (accepted) and the rest junk rows (rejected);
next step num_accepted = a. Accepted rows must equal whole-sequence prefill rows; final state at
slot[a-1] must equal the trainer final state. Batches mix sequences in random order and subsets.
"""
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_kernel import bits_eq, load_params  # noqa: E402
from vllm.third_party.flash_linear_attention.ops.gdn_bi_rocm import gdn_bi_core  # noqa: E402

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
H, HV, K, V = 16, 32, 128, 128
C = 2 * H * K + HV * V


def main():
    out_path = sys.argv[1]
    model_dir = sys.argv[2] if len(sys.argv) > 2 else None
    cw, A_log, dt, src = load_params(model_dir)
    res = {"params": src, "cases": {}, "fails": []}
    for k_spec in (1, 3):
        for seed in range(3):
            rng = random.Random(100 * k_spec + seed)
            torch.manual_seed(seed)
            lens = [rng.randint(5, 400) for _ in range(6)] + [1, 2]
            N = len(lens)
            X = [(torch.randn(L, C, device=dev)).to(torch.bfloat16) for L in lens]
            BA = [(torch.randn(L, 2 * HV, device=dev) * 1.5).to(torch.bfloat16) for L in lens]
            # reference: each sequence alone, trainer mode
            R_o, R_h = [], []
            for n in range(N):
                o, h = gdn_bi_core(X[n], BA[n][:, HV:], BA[n][:, :HV], cw, A_log, dt,
                                   torch.tensor([0, lens[n]], dtype=torch.int32, device=dev), H,
                                   output_final_state=True)
                R_o.append(o); R_h.append(h[0])
            nslots = 1 + N * (k_spec + 1) + 5
            S = 3 + k_spec
            conv = torch.randn(nslots, C, S, device=dev).to(torch.bfloat16)  # garbage
            ssm = torch.randn(nslots, HV, V, K, device=dev)
            slots = torch.tensor([[1 + n * (k_spec + 1) + j for j in range(k_spec + 1)] for n in range(N)],
                                 dtype=torch.int32, device=dev)
            pos = [0] * N
            acc = [1] * N
            out = [torch.empty_like(R_o[n]) for n in range(N)]
            # prefill (non-spec) of a random prefix, in random chunks/batches
            pre = [max(1, rng.randint(1, L)) if L > 1 else 1 for L in lens]
            steps = {"prefill": 0, "spec": 0}
            while any(pos[n] < pre[n] for n in range(N)):
                pick = [n for n in range(N) if pos[n] < pre[n] and rng.random() < 0.8] or \
                       [n for n in range(N) if pos[n] < pre[n]][:1]
                rng.shuffle(pick)
                ch = [(n, pos[n], min(pre[n] - pos[n], rng.choice([1, 3, 17, 64, 200]))) for n in pick]
                xs = torch.cat([X[n][p:p + l] for n, p, l in ch]); bas = torch.cat([BA[n][p:p + l] for n, p, l in ch])
                cu = torch.tensor([0] + list(torch.tensor([c[2] for c in ch]).cumsum(0).tolist()), dtype=torch.int32, device=dev)
                sl = slots[[n for n, _, _ in ch]][:, 0]  # [:, 0] column (strided view of a fresh tensor is fine)
                hi = torch.tensor([p > 0 for _, p, _ in ch], dtype=torch.bool, device=dev)
                o, _ = gdn_bi_core(xs, bas[:, HV:], bas[:, :HV], cw, A_log, dt, cu, H, conv_state=conv,
                                   ssm_state=ssm, state_indices=sl.contiguous(), has_initial_state=hi)
                for i, (n, p, l) in enumerate(ch):
                    out[n][p:p + l] = o[cu[i]:cu[i + 1]]
                    pos[n] += l
                steps["prefill"] += 1
            # spec verify steps
            while any(pos[n] < lens[n] for n in range(N)):
                act = [n for n in range(N) if pos[n] < lens[n] and rng.random() < 0.85] or \
                      [n for n in range(N) if pos[n] < lens[n]][:1]
                rng.shuffle(act)
                rows_x, rows_ba, Ls, a_new = [], [], [], []
                for n in act:
                    d = rng.randint(0, k_spec)
                    Lq = 1 + d
                    rem = lens[n] - pos[n]
                    a = min(rem, rng.randint(1, Lq))
                    junk = Lq - a
                    rows_x.append(torch.cat([X[n][pos[n]:pos[n] + a],
                                             torch.randn(junk, C, device=dev).to(torch.bfloat16)]))
                    rows_ba.append(torch.cat([BA[n][pos[n]:pos[n] + a],
                                              torch.randn(junk, 2 * HV, device=dev).to(torch.bfloat16)]))
                    Ls.append(Lq); a_new.append(a)
                xs = torch.cat(rows_x); bas = torch.cat(rows_ba)
                cu = torch.tensor([0] + list(torch.tensor(Ls).cumsum(0).tolist()), dtype=torch.int32, device=dev)
                sl = slots[act].contiguous()
                na = torch.tensor([acc[n] for n in act], dtype=torch.int32, device=dev)
                o, _ = gdn_bi_core(xs, bas[:, HV:], bas[:, :HV], cw, A_log, dt, cu, H, conv_state=conv,
                                   ssm_state=ssm, state_indices=sl, num_accepted_tokens=na)
                for i, n in enumerate(act):
                    a = a_new[i]
                    out[n][pos[n]:pos[n] + a] = o[cu[i]:cu[i] + a]
                    pos[n] += a
                    acc[n] = a
                steps["spec"] += 1
            ok_o = [bits_eq(out[n], R_o[n]) for n in range(N)]
            ok_h = [bits_eq(ssm[slots[n, acc[n] - 1]], R_h[n]) for n in range(N)]
            name = f"k{k_spec}_seed{seed}"
            ok = all(ok_o) and all(ok_h)
            res["cases"][name] = {"ok": ok, "steps": steps, "bad_out": [n for n in range(N) if not ok_o[n]],
                                  "bad_state": [n for n in range(N) if not ok_h[n]], "lens": lens}
            if not ok:
                res["fails"].append(name)
            print(("PASS " if ok else "FAIL ") + name, res["cases"][name], flush=True)
    res["ok"] = not res["fails"]
    json.dump(res, open(out_path, "w"), indent=1)
    print("ALL PASS" if res["ok"] else f"FAILS {res['fails']}")


if __name__ == "__main__":
    main()
