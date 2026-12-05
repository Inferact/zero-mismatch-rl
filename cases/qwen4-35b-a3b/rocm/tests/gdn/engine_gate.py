# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-engine G2/G1 for BI GDN. Run inside an image with the in-tree ROCm BI GDN path.
  run:    python engine_gate.py run DUMPDIR [--max-batched N] [--prefix-cache]
  replay: python engine_gate.py replay DUMPDIR OUT.json
run: offline LLM, VLLM_BATCH_INVARIANT=1, eager; prompts of varied length are chunk-prefilled
     (max_num_batched_tokens small) and decoded together; layer-0 GDN calls are dumped.
replay: per request (tracked by state slot), concatenate its rows across calls and recompute the whole
     sequence in one trainer-mode gdn_bi_core + gated_rmsnorm_bi call; engine outputs must be bitwise equal.
"""
import json, os, sys, glob
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run(dump, max_batched, prefix_cache, compiled=False, phase2=False):
    # the recorder patches the layer in this process: run the engine in-process
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import gdn_bi_record
    ring_rows = int(os.environ.get("GDN_BI_RECORD_RING", "0"))
    gdn_bi_record.install(dump_dir=dump, ring_rows=ring_rows)
    from vllm import LLM, SamplingParams
    import numpy as np
    rng = np.random.default_rng(5)
    lens = [17, 64, 65, 300, 1025, 2049, 3000, 100, 513, 7]
    prompts = [{"prompt_token_ids": rng.integers(1000, 150000, size=L).tolist()} for L in lens]
    llm = LLM(model=os.environ.get("GDN_GATE_MODEL", "/model"), trust_remote_code=True, enforce_eager=not compiled, max_model_len=8192,
              max_num_batched_tokens=max_batched, max_num_seqs=16, enable_prefix_caching=prefix_cache,
              gpu_memory_utilization=0.85, language_model_only=True, seed=0,
              **({"compilation_config": {"cudagraph_mode": os.environ.get("GDN_BI_GATE_CG", "NONE")}} if compiled else {}))
    sp = SamplingParams(max_tokens=40, temperature=0.0, ignore_eos=True)
    if phase2:
        # warm the prefix cache with the full prompts, then send prompts that share long prefixes
        llm.generate(prompts, sp)
        open(os.path.join(dump, "PHASE2"), "w").write(str(len(glob.glob(os.path.join(dump, "call*.pt")))))
        prompts = [{"prompt_token_ids": p["prompt_token_ids"][: max(1, len(p["prompt_token_ids"]) * 3 // 4)]
                    + rng.integers(1000, 150000, size=37).tolist()} for p in prompts]
    outs = llm.generate(prompts, sp)
    for o in outs[:3]:
        print("gen", o.outputs[0].token_ids[:10])
    print("dumped calls:", len(glob.glob(os.path.join(dump, "call*.pt"))))
    if ring_rows:
        os.makedirs(dump, exist_ok=True)
        print("ring rows:", gdn_bi_record.save_ring(os.path.join(dump, "ring.pt")))
        ring_to_calls(dump)


def ring_to_calls(dump):
    R = torch.load(os.path.join(dump, "ring.pt"))
    meta = R["meta"]
    HV = R["ab"].shape[1] // 2
    calls = meta[:, 3].unique(sorted=True).tolist()
    kinds = {}
    for c in calls:
        idx = (meta[:, 3] == c).nonzero().flatten()
        m = meta[idx]
        starts = (m[:, 1] == 1).nonzero().flatten().tolist() + [len(idx)]
        cu = torch.tensor([0] + starts[1:], dtype=torch.int32) if starts[0] == 0 else None
        assert cu is not None
        firsts = starts[:-1]
        d = dict(mixed_qkv=R["x"][idx], b=R["ab"][idx][:, :HV], a=R["ab"][idx][:, HV:],
                 z=R["z"][idx].view(len(idx), HV, -1), out=R["out"][idx].view(len(idx), HV, -1), cu=cu,
                 slots=m[firsts, 0].clone(), has_init=m[firsts, 2].bool().clone(),
                 num_decodes=int(sum(1 for i in range(len(firsts)) if starts[i + 1] - starts[i] == 1)),
                 num_prefills=int(sum(1 for i in range(len(firsts)) if starts[i + 1] - starts[i] > 1)))
        torch.save(d, os.path.join(dump, f"call{c:06d}.pt"))


def replay(dump, out_json):
    from vllm.third_party.flash_linear_attention.ops.gdn_bi_rocm import gdn_bi_core, gated_rmsnorm_bi
    dev = torch.device("cuda:0"); torch.cuda.set_device(dev)
    P = torch.load(os.path.join(dump, "params.pt"))
    cw = P["conv_w"].reshape(P["conv_w"].shape[0], -1).contiguous().to(dev)
    A_log, dtb, nw = P["A_log"].to(dev), P["dt_bias"].to(dev), P["norm_w"].to(dev)
    streams = {}  # slot -> list of (call, row_lo, row_hi)
    done = []
    calls = sorted(glob.glob(os.path.join(dump, "call*.pt")))
    data = [torch.load(f) for f in calls]
    kinds = {"mixed": 0, "prefill_only": 0, "decode_only": 0}
    for ci, d in enumerate(data):
        cu = d["cu"].tolist(); slots = d["slots"].tolist()
        nd, npf = d["num_decodes"], d["num_prefills"]
        kinds["mixed" if nd and npf else ("decode_only" if nd else "prefill_only")] += 1
        for i, s in enumerate(slots):
            if s <= 0 or cu[i + 1] == cu[i]:
                continue
            init = True if d["has_init"] is None else bool(d["has_init"][i])
            if not init:
                if s in streams:
                    done.append(streams.pop(s))
                streams[s] = []
            elif s not in streams:
                streams[s] = [("orphan",)]
            streams[s].append((ci, cu[i], cu[i + 1]))
    done += list(streams.values())
    orphans = [st[1:] for st in done if st and st[0] == ("orphan",)]
    done = [st for st in done if not (st and st[0] == ("orphan",))]
    nbad, ntok, bad = 0, 0, []
    full_y = []
    for si, st in enumerate(done):
        x = torch.cat([data[c]["mixed_qkv"][lo:hi] for c, lo, hi in st]).to(dev)
        a = torch.cat([data[c]["a"][lo:hi] for c, lo, hi in st]).to(dev).contiguous()
        b = torch.cat([data[c]["b"][lo:hi] for c, lo, hi in st]).to(dev).contiguous()
        z = torch.cat([data[c]["z"][lo:hi] for c, lo, hi in st]).to(dev)
        eng = torch.cat([data[c]["out"][lo:hi] for c, lo, hi in st]).to(dev)
        cu = torch.tensor([0, x.shape[0]], dtype=torch.int32, device=dev)
        core, _ = gdn_bi_core(x, a, b, cw, A_log, dtb, cu, P["H"])
        y = gated_rmsnorm_bi(core, z, nw, P["eps"], P["act"])
        eq = torch.equal(y.view(torch.int16), eng.view(torch.int16))
        full_y.append((x, y))
        ntok += x.shape[0]
        if not eq:
            nbad += 1
            bad.append({"stream": si, "len": x.shape[0], "pieces": len(st),
                        "first_bad_row": int((y.view(torch.int16) != eng.view(torch.int16)).flatten(1).any(1).nonzero()[0])})
    # prefix-cache hits: the orphan's rows must equal the rows at the same place of a whole stream
    # that has the same inputs (the cache-warming request or another request sharing the prefix)
    n_orph_ok, n_orph_rows, orph_unmatched = 0, 0, 0
    for st in orphans:
        x = torch.cat([data[c]["mixed_qkv"][lo:hi] for c, lo, hi in st]).to(dev)
        eng = torch.cat([data[c]["out"][lo:hi] for c, lo, hi in st]).to(dev)
        hit = None
        for fx, fy in full_y:
            m = (fx == x[0]).all(-1).nonzero().flatten().tolist()
            for p0 in m:
                n = min(x.shape[0], fx.shape[0] - p0)
                # compare only the prefix of rows whose inputs match (decode tokens may diverge)
                same = (fx[p0:p0 + n] == x[:n]).all(-1)
                k = int(same.long().cumprod(0).sum())
                if k > 0 and (hit is None or k > hit[2]):
                    hit = (fy, p0, k)
        if hit is None:
            orph_unmatched += 1
            continue
        fy, p0, k = hit
        n_orph_rows += k
        if torch.equal(fy[p0:p0 + k].view(torch.int16), eng[:k].view(torch.int16)):
            n_orph_ok += 1
        else:
            nbad += 1
            bad.append({"orphan_len": x.shape[0], "matched_rows": k})
    res = {"ok": nbad == 0 and len(done) > 0, "prefix_hit_streams": len(orphans),
           "prefix_hit_ok": n_orph_ok, "prefix_hit_rows_checked": n_orph_rows,
           "prefix_hit_unmatched": orph_unmatched, "streams": len(done), "tokens": ntok, "bad": bad,
           "calls": len(data), "call_kinds": kinds,
           "pieces_per_stream": sorted(len(s) for s in done)}
    print(json.dumps(res))
    json.dump(res, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 512, "--prefix-cache" in sys.argv,
            "--compiled" in sys.argv, "--phase2" in sys.argv)
    elif sys.argv[1] == "replay":
        replay(sys.argv[2], sys.argv[3])


def xcmp(ref_dump, test_dump, out_json, win=4):
    """Prefix-cache gate: every chunk (>= win rows) of the TEST engine run must equal, bitwise, the rows
    with the same inputs in REF (a no-prefix-cache run of the same prompts whose streams passed replay)."""
    dev = torch.device("cuda:0")
    ref = [torch.load(f) for f in sorted(glob.glob(os.path.join(ref_dump, "call*.pt")))]
    tst = [torch.load(f) for f in sorted(glob.glob(os.path.join(test_dump, "call*.pt")))]
    # reference streams by slot (valid without prefix caching)
    streams, done = {}, []
    for ci, d in enumerate(ref):
        cu = d["cu"].tolist()
        for i, s in enumerate(d["slots"].tolist()):
            if s <= 0 or cu[i + 1] == cu[i]:
                continue
            init = True if d["has_init"] is None else bool(d["has_init"][i])
            if not init and s in streams:
                done.append(streams.pop(s))
            streams.setdefault(s, []).append((ci, cu[i], cu[i + 1]))
    done += list(streams.values())
    R = [(torch.cat([ref[c]["mixed_qkv"][lo:hi] for c, lo, hi in st]).to(dev),
          torch.cat([ref[c]["out"][lo:hi] for c, lo, hi in st]).to(dev)) for st in done]
    n_chunks = n_ok = n_rows = n_unmatched = n_hit_chunks = 0
    bad = []
    for ci, d in enumerate(tst):
        cu = d["cu"].tolist()
        for i, s in enumerate(d["slots"].tolist()):
            m = cu[i + 1] - cu[i]
            if s <= 0 or m < win:
                continue
            init = True if d["has_init"] is None else bool(d["has_init"][i])
            x = d["mixed_qkv"][cu[i]:cu[i + 1]].to(dev)
            y = d["out"][cu[i]:cu[i + 1]].to(dev)
            best = None
            for fx, fy in R:
                cand = (fx == x[0]).all(-1).nonzero().flatten().tolist()
                for p0 in cand:
                    n = min(m, fx.shape[0] - p0)
                    k = int((fx[p0:p0 + n] == x[:n]).all(-1).long().cumprod(0).sum())
                    if k >= win and (best is None or k > best[2]):
                        best = (fy, p0, k)
            n_chunks += 1
            if best is None:
                n_unmatched += 1
                continue
            fy, p0, k = best
            n_rows += k
            n_hit_chunks += int(init)
            if torch.equal(fy[p0:p0 + k].view(torch.int16), y[:k].view(torch.int16)):
                n_ok += 1
            else:
                bad.append({"call": ci, "len": m, "init": init, "matched": k, "ref_pos": p0})
    res = {"ok": not bad and n_ok > 0, "chunks": n_chunks, "chunks_ok": n_ok, "chunks_with_initial_state": n_hit_chunks,
           "rows_compared": n_rows, "unmatched_chunks": n_unmatched, "ref_streams": len(R), "bad": bad[:20]}
    print(json.dumps(res))
    json.dump(res, open(out_json, "w"), indent=1)


if __name__ == "__main__" and sys.argv[1] == "xcmp":
    xcmp(sys.argv[2], sys.argv[3], sys.argv[4])
