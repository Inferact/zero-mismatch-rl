# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-engine G2 for BI GDN under MTP spec decode. Layer-0 dump, eager or compiled (graph NONE).
  run:    python engine_gate_mtp.py run DUMPDIR MAXB [K] [--compiled]
  replay: python engine_gate_mtp.py replay DUMPDIR OUT.json
Replay rebuilds each request's true row stream: prefill rows, then for each verify call the first
`num_accepted` rows (read from that request's NEXT verify call). Rows of the last verify call of a request
(acceptance unknown) and rejected rows are dropped. The whole stream is recomputed in one trainer-mode call;
engine outputs on accepted rows must be bitwise equal.
"""
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run(dump, max_batched, k, compiled):
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import gdn_bi_record
    gdn_bi_record.install(dump_dir=dump)
    import numpy as np
    from vllm import LLM, SamplingParams
    rng = np.random.default_rng(7)
    prompts = []
    for L in [17, 300, 1025, 2049, 100, 7]:  # random text: drafts mostly rejected
        prompts.append(rng.integers(1000, 150000, size=L).tolist())
    for L, rep in [(23, 20), (50, 12), (9, 40), (128, 6)]:  # repeated blocks: drafts mostly accepted
        blk = rng.integers(1000, 150000, size=L).tolist()
        prompts.append(blk * rep)
    llm = LLM(model=os.environ.get("GDN_GATE_MODEL", "/model"), trust_remote_code=True, enforce_eager=not compiled, max_model_len=8192,
              max_num_batched_tokens=max_batched, max_num_seqs=16, enable_prefix_caching=False,
              gpu_memory_utilization=0.85, language_model_only=True, seed=0,
              speculative_config={"method": "mtp", "num_speculative_tokens": k},
              **({"compilation_config": {"cudagraph_mode": os.environ.get("GDN_BI_GATE_CG", "NONE")}} if compiled else {}))
    sp = SamplingParams(max_tokens=64, temperature=0.0, ignore_eos=True)
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp)
    for o in outs:
        print("gen", o.outputs[0].token_ids[:12])
    print("dumped calls:", len(glob.glob(os.path.join(dump, "call*.pt"))))


def replay(dump, out_json):
    from vllm.third_party.flash_linear_attention.ops.gdn_bi_rocm import gated_rmsnorm_bi, gdn_bi_core
    dev = torch.device("cuda:0"); torch.cuda.set_device(dev)
    P = torch.load(os.path.join(dump, "params.pt"))
    cw = P["conv_w"].reshape(P["conv_w"].shape[0], -1).contiguous().to(dev)
    A_log, dtb, nw = P["A_log"].to(dev), P["dt_bias"].to(dev), P["norm_w"].to(dev)
    files = sorted(glob.glob(os.path.join(dump, "call*.pt")))
    data = [torch.load(f) for f in files]
    st = {}  # slot0 -> dict(rows=[(ci, idx)], pending=(ci, idx) | None, ok=bool)
    done = []
    stats = {"calls": len(data), "spec_calls": 0, "mixed_spec_calls": 0, "nonspec_calls": 0,
             "verify_steps": 0, "acc_hist": {}, "anomalies": [], "orphans": 0, "dropped_pending_rows": 0}

    def close(s):
        if s in st:
            S = st.pop(s)
            if S["pending"] is not None:
                stats["dropped_pending_rows"] += len(S["pending"][1])
            done.append(S)

    def nonspec(ci, cu, slots, has_init, idx_map):
        for i, s in enumerate(slots):
            if s <= 0 or cu[i + 1] == cu[i]:
                continue
            rows = torch.arange(cu[i], cu[i + 1]) if idx_map is None else idx_map[cu[i]:cu[i + 1]]
            init = True if has_init is None else bool(has_init[i])
            if not init:
                close(s)
                st[s] = {"rows": [], "pending": None, "ok": True}
            elif s not in st:
                stats["orphans"] += 1
                continue
            S = st[s]
            if S["pending"] is not None:
                stats["anomalies"].append(f"call{ci}: non-spec step after verify on slot {s}")
                S["ok"] = False
            S["rows"].append((ci, rows))

    for ci, d in enumerate(data):
        if not d.get("spec"):
            stats["nonspec_calls"] += 1
            nonspec(ci, d["cu"].tolist(), d["slots"].tolist(), d["has_init"], None)
            continue
        stats["spec_calls"] += 1
        if d["nseq"] > 0:
            stats["mixed_spec_calls"] += 1
            nonspec(ci, d["cu"].tolist(), d["slots"].tolist(), d["has_init"], d["nonspec_idx"])
        scu = d["spec_cu"].tolist()
        for j in range(len(scu) - 1):
            s = int(d["spec_slots"][j, 0])
            acc = int(d["num_accepted"][j])
            rows = torch.arange(scu[j], scu[j + 1]) if d["spec_idx"] is None else d["spec_idx"][scu[j]:scu[j + 1]]
            if s not in st:
                stats["orphans"] += 1
                continue
            S = st[s]
            if S["pending"] is not None:
                pci, prow = S["pending"]
                if not (1 <= acc <= len(prow)):
                    stats["anomalies"].append(f"call{ci}: acc {acc} vs pending {len(prow)}")
                    S["ok"] = False
                else:
                    S["rows"].append((pci, prow[:acc]))
                    stats["acc_hist"][acc] = stats["acc_hist"].get(acc, 0) + 1
                    stats["dropped_pending_rows"] += len(prow) - acc
            elif acc != 1:
                stats["anomalies"].append(f"call{ci}: first verify with acc {acc}")
                S["ok"] = False
            S["pending"] = (ci, rows)
            stats["verify_steps"] += 1
    for s in list(st):
        close(s)

    nbad, ntok, bad = 0, 0, []
    for si, S in enumerate(done):
        if not S["ok"] or not S["rows"]:
            continue
        g = lambda key: torch.cat([data[c][key][r] for c, r in S["rows"]]).to(dev)
        x, a, b, z, eng = g("mixed_qkv"), g("a").contiguous(), g("b").contiguous(), g("z"), g("out")
        cu = torch.tensor([0, x.shape[0]], dtype=torch.int32, device=dev)
        core, _ = gdn_bi_core(x, a, b, cw, A_log, dtb, cu, P["H"])
        y = gated_rmsnorm_bi(core, z, nw, P["eps"], P["act"])
        ntok += x.shape[0]
        if not torch.equal(y.view(torch.int16), eng.view(torch.int16)):
            nbad += 1
            bad.append({"stream": si, "len": x.shape[0], "pieces": len(S["rows"]),
                        "first_bad_row": int((y.view(torch.int16) != eng.view(torch.int16)).flatten(1).any(1).nonzero()[0])})
    nstreams = sum(1 for S in done if S["ok"] and S["rows"])
    res = {"ok": nbad == 0 and nstreams > 0 and not stats["anomalies"] and stats["verify_steps"] > 0,
           "streams": nstreams, "tokens": ntok, "bad": bad, **stats}
    res["acc_hist"] = {str(k_): v for k_, v in sorted(res["acc_hist"].items())}
    json.dump(res, open(out_json, "w"), indent=1)
    print(json.dumps({k_: v for k_, v in res.items() if k_ != "anomalies"}), "anomalies:", res["anomalies"][:5])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 3,
            "--compiled" in sys.argv)
    else:
        replay(sys.argv[2], sys.argv[3])
