# Qwen4-35B-A3B on ROCm (MI355X): batch-invariant DAPO

One 8 x MI355X node: 4 mLite FSDP2 trainer ranks and 4 vLLM TP1 engines, weight sync over NCCL (RCCL).
The rollout engines and the trainer run batch-invariant kernels, so the rollout logprobs equal the
trainer logprobs bitwise. The `bit_mismatch` metric must stay 0 at every step.

`run_dapo_qwen4_rocm.sh` is the GB200 recipe with the ROCm differences below. It needs the ROCm builds of
vLLM and mLite from the matching `*-rocm` branches.

## ROCm settings

| setting | why |
|---|---|
| `VLLM_ROCM_USE_AITER=0` | AITER kernels are not batch invariant. |
| `VLLM_ROCM_MOE_PADDING=0` | MoE padding re-lays the expert weights at load; an in-place weight reload does not, so the engine would run on unpadded weights after the first sync. |
| `kv_cache_dtype=auto` (BF16), no MTP | no NVFP4 KV cache on ROCm. |
| `compilation_config={custom_ops: [all], inductor_compile_config: {emulate_precision_casts: true}}` | keeps the compiled engine on the batch-invariant custom ops and rounding. |
| `VLLM_DISABLE_COMPILE_CACHE=1` | several engines booting at once on one compile cache can fail with `CUDA driver error 1`. |
| `NCCL_P2P_DISABLE=1` | with P2P on, the trainer rank failed setting up P2P/IPC to the engine GPUs in the weight-sync communicator and the engines hung in `init_weight_sync`. |
| `sleep_preserve_parameter_names=["*.ple.ple_embedding.*"]` | mLite does not train or send the PLE table; the engine keeps its copy across reloads. |
| `SKYRL_VLLM_START_PORT`, `SKYRL_VLLM_PORT_STRIDE`, `SKYRL_ROUTER_PROMETHEUS_PORT`, `RAY_PORT_BASE` | several runs on one host-network node: engine ports are `START + i * STRIDE` (default stride 100); `RAY_PORT_BASE` puts Ray in its own 100-port range and turns off worker prestart, which otherwise takes one worker port per CPU. |

## Sampling under batch invariance

`get_vllm_sampling_params` now defaults to `min_tokens=0` (was 1). With `min_tokens=1`, vLLM masks the stop
tokens at the first response position. The `processed_logprobs` it returns for that token are then
normalized without the EOS mass, which the trainer never computes. On this model, every response showed
a 1-2 ULP difference at position 0. The difference was deterministic per prompt and did not depend on
prefix caching. `generator.sampling_params.additional_kwargs={min_tokens: N}` still opts back in.

`validate_generator_cfg` rejects configs that cannot be bitwise on-policy when `VLLM_BATCH_INVARIANT=1`
and logprobs are requested. A valid config has:
- temperature 1, top_p 1 and min_p 0;
- top_k off;
- min_tokens 0;
- neutral repetition, frequency and presence penalties.

Known gap (not hit in these runs): when a response ends on a stop string rather than EOS, the generator
appends a synthetic EOS with rollout logprob 0.0 and loss mask 1. The trainer's logprob for that token
is not 0, so it shows up as a last-token mismatch.

## Reload gate

Run this on every new engine build before training (2 GPUs, ~8 min):

```bash
export VLLM_BATCH_INVARIANT=1 MLITE_TRAINER_BI=1 VLLM_ROCM_USE_AITER=0 VLLM_ROCM_MOE_PADDING=0 NCCL_P2P_DISABLE=1
export ENGINE_KWARGS_JSON='{"compilation_config": {"custom_ops": ["all"], "inductor_compile_config": {"emulate_precision_casts": true}}, "kv_cache_dtype": "auto"}'
export MODEL=/path/to/Qwen4-35B-A3B WORKDIR=/path/to/scratch
python -m examples.train.qwen4_rocm.reload_gate sync && python -m examples.train.qwen4_rocm.reload_gate fresh
```

The gate runs in two phases:
- **sync:** the engine samples P0. The trainer scales a few parameters by 1.02 (hyper-connection, layers
  0 and 3, lm_head), syncs twice and samples P1.
- **fresh:** a new engine boots from a checkpoint holding the exact synced bytes and samples twice.

The gate prints `RELOAD_GATE PASS` iff three checks hold:
- the synced engine equals the fresh engine bitwise (tokens and logprobs);
- the fresh engine is deterministic;
- the overlay changed the outputs.

The prompts are 8 short ones plus 2 of about 5K tokens. Sampling is T=1 with a fixed seed, so any logit
difference changes the tokens.

## Repeatable rollouts

Batch invariance fixes the logits, not the random draws. Without a per-request seed, vLLM samples from one
generator per engine across the batch rows. The drawn tokens then depend on request arrival order, so two
runs with the same config diverge from the first step.

Set `SKYRL_PER_REQUEST_SEED=<int>` in the environment of the training driver; it is off by default. Each
request then gets its own vLLM seed, derived from that base, the generate-call index and the request's
index in the batch. With the same base seed, `trainer.seed`, config and data, two runs produce bitwise
identical rollouts, losses, gradients and checkpoints. On this model, two 10-step DAPO runs on different
builds matched at every step and in all step-10 FP32 weights.

A fixed seed in `generator.sampling_params.additional_kwargs` is not a substitute. Every sample of a
prompt would get the same seed and the same response, so the GRPO advantages would all be zero. A seed
already present in the sampling params takes precedence over the flag.

## Checkpoints

FSDP checkpoints are written atomically per rank: tmp file, fsync, rename. Each rank writes a
`done_rank_<r>.json` recording file sizes. `verify_global_step` checks that every rank's files are
present and complete, and that the HF config, `data.pt` and `trainer_state.pt` exist, before
`latest_ckpt_global_step.txt` is updated. A resume never picks up a partial checkpoint. The script keeps
every checkpoint (`max_ckpts_to_keep=-1`); a full-state checkpoint of this model is about 390 GB.
