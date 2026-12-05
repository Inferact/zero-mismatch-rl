# Qwen4-35B-A3B Recipe

## Hardware & Topology

- **Hardware**: 2 × NVIDIA GB200 nodes (8 × GB200 189.5 GiB HBM3e, ARM64, CUDA 13.2+)
- **Placement**: Non-colocated (`4×` mLite FSDP2 trainer on Node 0, `4×` vLLM TP1 rollout engines on Node 1)
- **Host RAM**: Reserve ≥ 41 GB + runtime headroom per node for the BF16 N-gram embedding table (shared across trainer ranks via POSIX `/dev/shm` mmap)

## Environment

```bash
export VLLM_BATCH_INVARIANT=1
export NCCL_MNNVL_ENABLE=1
export NCCL_CUMEM_ENABLE=1
export NCCL_NVLS_ENABLE=0
```

## Standalone vLLM Rollout Serving (TP1, 1×GB200)

```bash
VLLM_BATCH_INVARIANT=1 vllm serve Qwen/Qwen4-35B-A3B \
  --trust-remote-code \
  --language-model-only \
  --tensor-parallel-size 1 \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --enable-prefix-caching \
  --max-model-len auto
```

## Native SkyRL + mLite DAPO-Math-17K Training (8×GB200)

```bash
python3 -u -m examples.train.algorithms.dapo.main_dapo \
  data.train_data="['${TRAIN_DATA}']" \
  data.val_data="['${VAL_DATA}']" \
  trainer.strategy=mlite \
  trainer.policy.model.path="Qwen/Qwen4-35B-A3B" \
  trainer.gradient_checkpointing=true \
  trainer.placement.colocate_all=false \
  trainer.placement.policy_num_nodes=1 \
  trainer.placement.policy_num_gpus_per_node=4 \
  generator.inference_engine.num_engines=4 \
  generator.inference_engine.tensor_parallel_size=1 \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.language_model_only=true \
  generator.inference_engine.enable_prefix_caching=true \
  generator.inference_engine.enforce_eager=false \
  generator.inference_engine.gpu_memory_utilization=0.80 \
  generator.inference_engine.engine_init_kwargs.kv_cache_dtype=nvfp4 \
  generator.inference_engine.engine_init_kwargs.attention_config.indexer_kv_dtype=fp8 \
  generator.inference_engine.engine_init_kwargs.trust_remote_code=true \
  generator.inference_engine.speculative_config.method=mtp \
  generator.inference_engine.speculative_config.num_speculative_tokens=3 \
  generator.inference_engine.speculative_config.index_share_for_mtp_iteration=true \
  generator.batched=true \
  generator.n_samples_per_prompt=4 \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.sampling_params.logprobs=0 \
  generator.sampling_params.max_generate_length=4096 \
  generator.eval_n_samples_per_prompt=4 \
  generator.eval_sampling_params.temperature=0.6 \
  generator.eval_sampling_params.top_p=0.95 \
  generator.eval_sampling_params.max_generate_length=16384 \
  trainer.max_prompt_length=1024 \
  trainer.max_training_steps=100 \
  trainer.train_batch_size=8 \
  trainer.policy_mini_batch_size=8 \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.update_epochs_per_batch=1 \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.policy_loss_type=dual_clip \
  trainer.algorithm.eps_clip_low=0.2 \
  trainer.algorithm.eps_clip_high=0.28 \
  trainer.algorithm.clip_ratio_c=10.0 \
  trainer.algorithm.grpo_norm_by_std=true \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.use_entropy_loss=false \
  trainer.algorithm.loss_reduction=token_mean_legacy \
  trainer.policy.optimizer_config.lr=1.0e-6 \
  trainer.policy.optimizer_config.weight_decay=0.0 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  environment.env_class=aime \
  trainer.eval_before_train=true \
  trainer.eval_interval=10
```
