# Qwen4-35B-A3B batch-invariant rollout on ROCm (MI355X)

These are the settings under which the vLLM rollout engine on AMD Instinct MI355X gives token log-probs that are
bit-identical to the trainer forward pass, and independent of batch composition. All of them are required. Dropping
any one of them reintroduces mismatches.

## Engine environment

| Variable | Value | Why |
|---|---|---|
| `VLLM_BATCH_INVARIANT` | `1` | Selects the batch-invariant kernels: GDN, QSA top-k, MoE, HyperConnection, linear/norm. |
| `VLLM_ROCM_USE_AITER` | `0` | The AITER kernels are not batch-invariant. The BI paths replace them. |
| `VLLM_ROCM_MOE_PADDING` | `0` | Required; see below. |
| `QWEN4_REQUIRE_FUSED` | `1` | Recommended. An eligible MoE call that cannot take the fused w13+SiLU path raises instead of silently falling back. Bits are the same either way; the fallback is slower. |
| `VLLM_DISABLE_COMPILE_CACHE` | `1` | Set this when several engines on one node compile at the same time, so they do not share inductor cache writes. |

`VLLM_ROCM_MOE_PADDING=0` is **required** under batch invariance. With padding on, the ROCm MoE path re-strides
`w13`/`w2` (K+128) at cold load. An in-place weight update (direct reload) skips that relayout, so after a trainer → engine
sync the captured graphs keep reading the padded layout while the parameters are contiguous, and the engine runs on stale
weights. With padding off, cold-load log-probs are bit-identical to padding on, about 7.5 GiB more KV cache fits per GPU,
and decode throughput is about 1.5% lower.

## Serve flags

```bash
VLLM_BATCH_INVARIANT=1 VLLM_ROCM_USE_AITER=0 VLLM_ROCM_MOE_PADDING=0 QWEN4_REQUIRE_FUSED=1 \
vllm serve Qwen/Qwen4-35B-A3B \
  --tensor-parallel-size 1 \
  --compilation-config '{"custom_ops":["all"],"inductor_compile_config":{"emulate_precision_casts":true}}' \
  --logprobs-mode processed_logprobs \
  --enable-prefix-caching
```

- `custom_ops: ["all"]` and `emulate_precision_casts: true` are mandatory. Without them, inductor fuses norms and casts
  in a different order from eager mode, and compiled log-probs no longer match eager or the trainer.
- CUDA/HIP graphs (`FULL_AND_PIECEWISE`, including prefill graphs) are supported, as are chunked prefill and MTP-3
  speculative decoding.
- `processed_logprobs` and `raw_logprobs` give identical values as long as no sampling parameter truncates or rescales the
  distribution (see below).

## Sampling parameters

Set every parameter explicitly. If you omit one, the model's `generation_config.json` defaults apply. These include
`top_p`/`top_k`, which renormalise processed log-probs.

| Parameter | Value |
|---|---|
| `temperature` | `1.0` |
| `top_p` | `1.0` |
| `top_k` | `-1` |
| `min_p` | `0.0` |
| `repetition_penalty` | `1.0` |
| `min_tokens` | **`0`** |

`min_tokens >= 1` masks every stop token to `-inf` at the first response position. With `processed_logprobs`, the
first token's log-prob is then normalised without the stop-token mass. That is 1-2 ULP off the trainer on some prompts,
and it is also off-policy, because the policy can emit EOS there.

## Prefix caching

Prefix-cache hits resume at a multiple of the hash block size, the gcd of the cacheable KV group block sizes. Engine
startup checks that this is divisible by the QSA compressed-key group (4 tokens). A hit then gives the same first-token
log-probs, bit for bit, as a full prefill.

## Weight updates

In-place weight reload (trainer → engine sync) is supported. Derived buffers are refreshed in place, so captured graphs stay
valid: HyperConnection fused weights, and the online MXFP4 MoE quantization config and scales when the MXFP4 path is used.
After a sync, the engine produces bit-identical log-probs to a fresh engine loaded from the same weights.

## Validation

All of these hold on MI355X, TP1, BF16 weights:

| Gate | Result |
|---|---|
| Compiled == eager | 0 bit mismatches over 59,152 log-probs |
| Solo == batched == reverse submission order | 0 / 59,152 |
| Decode == prefill re-score, MTP-3 | 0 / 71,243 |
| Rollout == trainer, production sampling parameters, including two >2,300-token prompts (sparse QSA) | 0 / 82,035 |
