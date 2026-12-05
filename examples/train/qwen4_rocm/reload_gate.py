"""Weight-reload gate for Qwen4-35B-A3B under batch invariance (2 GPUs: 1 vLLM TP1 engine + 1 mLite rank).

After a trainer -> engine weight sync, the engine must behave exactly like a fresh engine booted from the
same weights. This catches reload bugs that a plain "did generation change" check misses: derived tensors
that are not recomputed on reload, tensors re-allocated under captured graphs, and params the sync skips.

  phase "sync":  boot the engine from MODEL, sample P0; init the mLite policy, scale a few params by
                 (1 + PERTURB_EPS) and dump the exact BF16 bytes it will send; sync twice; sample P1.
  phase "fresh": write an overlay checkpoint = MODEL with the dumped tensors replaced; boot a fresh engine
                 from it; sample twice (F1, F2).
PASS iff P1 == F1 (tokens and logprobs bitwise), F1 == F2 (control), and P0 != F1 (the overlay took effect).
Sampling is the RL setting (T=1, top_p=1, top_k off, min_p=0, min_tokens=0) with a fixed per-request seed,
so the two engines draw the same tokens only if their logits match bitwise.

Usage (VLLM_BATCH_INVARIANT=1 and the rollout engine settings in the environment, see README.md):
  python -m examples.train.qwen4_rocm.reload_gate sync && python -m examples.train.qwen4_rocm.reload_gate fresh
Env: MODEL, WORKDIR (overlay, dumps, results), ENGINE_KWARGS_JSON, MAXTOK (64), LONGCTX (4500), PERTURB_EPS,
PERTURB_RE, GATE_SEED.
"""

import asyncio
import json
import os
import re
import sys
import time

import ray
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

from skyrl.backends.skyrl_train.inference_servers.engine_utils import get_sampling_params_for_backend
from skyrl.train.config import SkyRLTrainConfig
from tests.backends.skyrl_train.gpu.utils import InferenceEngineState, init_worker_with_type

MODEL = os.environ["MODEL"]
WORKDIR = os.environ.get("WORKDIR", "/tmp/qwen4_reload_gate")
DUMP = os.path.join(WORKDIR, "perturbed.safetensors")
OVERLAY = os.path.join(WORKDIR, "overlay")
SYNC_JSON = os.path.join(WORKDIR, "sync.json")
OUT_JSON = os.path.join(WORKDIR, "result.json")
MAXTOK = int(os.environ.get("MAXTOK", "64"))
PERTURB_EPS = float(os.environ.get("PERTURB_EPS", "0.02"))
PERTURB_RE = os.environ.get("PERTURB_RE", r"hyper_connection|layers\.0\.|layers\.3\.|^lm_head")

PROMPTS = [
    "What is 17 * 23? Answer with just the number.",
    "Write one sentence about the ocean.",
    "List three prime numbers greater than 50.",
    "Explain in one sentence what a hash table is.",
    "Translate 'good morning' to French.",
    "What is the derivative of x^3 + 2x?",
    "Name the capital of Australia.",
    "Give a haiku about autumn.",
]
LONGCTX = int(os.environ.get("LONGCTX", "4500"))
if LONGCTX > 0:  # two long prompts: decode at long KV length (sparse attention past its dense window)
    _lines = "\n".join(
        f"Record {k}: code {(k * 7919) % 10007}, colour {['red', 'green', 'blue', 'amber'][k % 4]}."
        for k in range(LONGCTX // 14)
    )
    PROMPTS += [
        f"{_lines}\n\nWhich colour does Record {LONGCTX // 28} have, and what is its code? Answer briefly.",
        f"{_lines}\n\nSummarise the pattern of the colours above in one sentence.",
    ]


def engine_kwargs() -> dict:
    kw = {"trust_remote_code": True, "sleep_preserve_parameter_names": ["*.ple.ple_embedding.*"]}
    kw.update(json.loads(os.environ.get("ENGINE_KWARGS_JSON", "{}")))
    return kw


def make_cfg(model: str) -> SkyRLTrainConfig:
    cfg = SkyRLTrainConfig()
    cfg.trainer.strategy = "mlite"
    cfg.trainer.policy.model.path = model
    cfg.trainer.critic.model.path = ""
    cfg.trainer.policy.inference_only_init = True
    cfg.trainer.placement.colocate_all = False
    cfg.trainer.placement.policy_num_gpus_per_node = 1
    ie = cfg.generator.inference_engine
    ie.backend = "vllm"
    ie.num_engines = 1
    ie.tensor_parallel_size = 1
    ie.run_engines_locally = True
    ie.weight_sync_backend = "nccl"
    ie.language_model_only = True
    ie.enable_prefix_caching = True
    ie.gpu_memory_utilization = 0.75
    ie.engine_init_kwargs = engine_kwargs()
    sp = cfg.generator.sampling_params
    sp.temperature, sp.top_p, sp.top_k, sp.min_p = 1.0, 1.0, -1, 0.0
    sp.additional_kwargs = {"seed": int(os.environ.get("GATE_SEED", "1234")), "min_tokens": 0}
    sp.max_generate_length = MAXTOK
    sp.logprobs = 0
    return cfg


def perturb_worker_cls():
    from skyrl.backends.skyrl_train.workers.mlite.mlite_worker import MLitePolicyWorkerBase

    class PerturbPolicyWorker(MLitePolicyWorkerBase):
        def perturb(self, eps: float, pattern: str, dump: str) -> dict:
            from vllm.distributed.weight_transfer.base import materialize_full_tensor

            out = {}
            with torch.no_grad():
                for name, p in self.model.model.named_parameters():
                    if re.search(pattern, name):
                        (p.to_local() if hasattr(p, "to_local") else p.data).mul_(1.0 + eps)
                        out[name] = materialize_full_tensor(p.detach()).to(torch.bfloat16).contiguous().cpu()
            if torch.distributed.get_rank() == 0:
                save_file(out, dump)
            return {"n_params": len(out)}

    return ray.remote(num_gpus=1)(PerturbPolicyWorker)


async def generate(client, tokenizer, sampling_params) -> dict:
    from skyrl.backends.skyrl_train.inference_servers.base import InferenceEngineInput

    ids = tokenizer.apply_chat_template(
        [[{"role": "user", "content": p}] for p in PROMPTS], add_generation_prompt=True, tokenize=True, return_dict=False
    )
    out = await client.generate(InferenceEngineInput(prompt_token_ids=ids, sampling_params=sampling_params))
    return {"tokens": out["response_ids"], "logprobs": out["response_logprobs"]}


def compare(a: dict, b: dict) -> dict:
    """Sequences with identical tokens, and logprob bit mismatches over all positions both have."""
    seq_eq = sum(x == y for x, y in zip(a["tokens"], b["tokens"]))
    n = mm = 0
    for x, y in zip(a["logprobs"], b["logprobs"]):
        k = min(len(x), len(y))
        xa = torch.tensor(x[:k], dtype=torch.float32).view(torch.int32)
        ya = torch.tensor(y[:k], dtype=torch.float32).view(torch.int32)
        n += k + abs(len(x) - len(y))
        mm += int((xa != ya).sum()) + abs(len(x) - len(y))
    return {"seq_equal": seq_eq, "n_seq": len(a["tokens"]), "logprob_bit_mismatch": mm, "n_logprobs": n}


async def phase_sync():
    os.makedirs(WORKDIR, exist_ok=True)
    cfg = make_cfg(MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    sp = get_sampling_params_for_backend("vllm", cfg.generator.sampling_params)
    res = {}
    async with InferenceEngineState.create(
        model=MODEL, cfg=cfg, use_local=True, tp_size=1, colocate_all=False, sleep_level=2,
        engine_init_kwargs=engine_kwargs(), language_model_only=True,
    ) as engines:
        client = engines.client
        res["p0"] = await generate(client, tok, sp)
        policy = init_worker_with_type(
            "policy", shared_pg=None, colocate_all=False, num_gpus_per_node=1, cfg=cfg, worker_cls=perturb_worker_cls()
        )
        res["perturb"] = ray.get(policy.async_run_ray_method("pass_through", "perturb", PERTURB_EPS, PERTURB_RE, DUMP))
        ray.get(policy.async_run_ray_method("pass_through", "init_weight_sync_state", client, cfg.generator.inference_engine))
        res["sync_s"] = []
        for _ in range(2):  # the second sync exercises the steady-state path
            t = time.time()
            ray.get(
                policy.async_run_ray_method("pass_through", "broadcast_to_inference_engines", client, cfg.generator.inference_engine)
            )
            res["sync_s"].append(round(time.time() - t, 2))
            await client.reset_prefix_cache()
        res["p1"] = await generate(client, tok, sp)
    json.dump(res, open(SYNC_JSON, "w"))
    print("RELOAD_GATE_SYNC " + json.dumps({"perturb": res["perturb"], "sync_s": res["sync_s"]}), flush=True)


def build_overlay() -> dict:
    with safe_open(DUMP, "pt") as f:
        pert = {k: f.get_tensor(k) for k in f.keys()}
    idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
    missing = [k for k in pert if k not in idx]
    assert not missing, f"synced names missing from the checkpoint: {missing[:5]}"
    by_shard = {}
    for k in pert:
        by_shard.setdefault(idx[k], []).append(k)
    os.makedirs(OVERLAY, exist_ok=True)
    for fn in os.listdir(MODEL):
        dst = os.path.join(OVERLAY, fn)
        if os.path.lexists(dst):
            os.remove(dst)
        if fn not in by_shard:
            os.symlink(os.path.join(MODEL, fn), dst)
            continue
        with safe_open(os.path.join(MODEL, fn), "pt") as f:
            meta = f.metadata()
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        for k in by_shard[fn]:
            assert tensors[k].shape == pert[k].shape and tensors[k].dtype == pert[k].dtype, k
            tensors[k] = pert[k]
        save_file(tensors, dst, metadata=meta)
    return {"n_tensors": len(pert), "rewritten_shards": len(by_shard)}


async def phase_fresh():
    res = {"overlay": build_overlay()}
    cfg = make_cfg(OVERLAY)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    sp = get_sampling_params_for_backend("vllm", cfg.generator.sampling_params)
    async with InferenceEngineState.create(
        model=OVERLAY, cfg=cfg, use_local=True, tp_size=1, colocate_all=False, sleep_level=2,
        num_inference_engines=1, engine_init_kwargs=engine_kwargs(), language_model_only=True,
    ) as engines:
        f1 = await generate(engines.client, tok, sp)
        await engines.client.reset_prefix_cache()
        f2 = await generate(engines.client, tok, sp)
    s = json.load(open(SYNC_JSON))
    res["synced_vs_fresh"] = compare(s["p1"], f1)
    res["fresh_vs_fresh"] = compare(f1, f2)
    res["cold_vs_fresh"] = compare(s["p0"], f1)
    n = len(PROMPTS)
    exact = lambda r: r["seq_equal"] == n and r["logprob_bit_mismatch"] == 0  # noqa: E731
    checks = {
        "synced_eq_fresh_bitwise": exact(res["synced_vs_fresh"]),
        "fresh_deterministic": exact(res["fresh_vs_fresh"]),
        "overlay_effective": res["cold_vs_fresh"]["logprob_bit_mismatch"] > 0,
    }
    res["checks"], res["PASS"] = checks, all(checks.values())
    json.dump(res, open(OUT_JSON, "w"), indent=1)
    print(f"RELOAD_GATE {'PASS' if res['PASS'] else 'FAIL'} " + json.dumps(
        {"checks": checks, **{k: res[k] for k in ("synced_vs_fresh", "fresh_vs_fresh", "cold_vs_fresh")}}), flush=True)
    return res["PASS"]


if __name__ == "__main__":
    ray.init(address=os.environ.get("RAY_ADDRESS"))
    if sys.argv[1:] == ["sync"]:
        asyncio.run(phase_sync())
    elif sys.argv[1:] == ["fresh"]:
        sys.exit(0 if asyncio.run(phase_fresh()) else 1)
    else:
        sys.exit("usage: reload_gate.py sync|fresh")
