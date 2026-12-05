#!/usr/bin/env bash
# Qwen4-35B-A3B DAPO on one 8 x MI355X node, batch-invariant (zero-mismatch) rollout:
# 4 x mLite FSDP2 trainer ranks + 4 x vLLM TP1 engines, NCCL (RCCL) weight sync.
# Same recipe as the GB200 run; the ROCm differences are marked below. See README.md.
# Env: MODEL, TRAIN_DATA, VAL_DATA, OUT, STEPS (100), KEEP_CKPTS (-1 = keep all), RAY_PORT_BASE (unset = Ray defaults).
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen4-35B-A3B}
OUT=${OUT:-$HOME/qwen4_rocm_dapo}
mkdir -p "$OUT"

export VLLM_BATCH_INVARIANT=1
export MLITE_TRAINER_BI=1
# ROCm: AITER kernels are not batch invariant; MoE weight padding re-lays the expert weights at load time,
# which an in-place weight reload does not repeat.
export VLLM_ROCM_USE_AITER=0 VLLM_ROCM_MOE_PADDING=0
# ROCm: 4 engines booting at once on a shared compile cache can fail with "CUDA driver error 1"; compile per engine.
export VLLM_DISABLE_COMPILE_CACHE=1
# ROCm: with P2P on, the trainer rank failed setting up P2P/IPC to the engine GPUs in the weight-sync
# communicator ("unhandled cuda error"); the engine side does not surface it and hangs in init_weight_sync.
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S=1800

# Port isolation when several runs share a node (host networking). Engine HTTP ports: START + i * STRIDE.
if [ -n "${RAY_PORT_BASE:-}" ]; then
  B=$RAY_PORT_BASE
  export SKYRL_VLLM_START_PORT=$((B + 25)) SKYRL_VLLM_PORT_STRIDE=1 SKYRL_ROUTER_PROMETHEUS_PORT=$((B + 9))
  # No idle-worker prestart: it takes ~1 worker port per CPU and starves actor workers of a narrow port range.
  export RAY_enable_worker_prestart=0 RAY_prestart_worker_first_driver=0
  ray start --head --port=$B --dashboard-port=$((B + 1)) --ray-client-server-port=$((B + 2)) \
    --node-manager-port=$((B + 3)) --object-manager-port=$((B + 4)) --metrics-export-port=$((B + 5)) \
    --dashboard-agent-listen-port=$((B + 6)) --dashboard-agent-grpc-port=$((B + 7)) --runtime-env-agent-port=$((B + 8)) \
    --min-worker-port=$((B + 40)) --max-worker-port=$((B + 99)) --num-gpus=8 --disable-usage-stats
  export RAY_ADDRESS=127.0.0.1:$B
fi

python3 -u -m examples.train.algorithms.dapo.main_dapo \
  data.train_data="['${TRAIN_DATA}']" \
  data.val_data="['${VAL_DATA}']" \
  trainer.strategy=mlite \
  trainer.policy.model.path="$MODEL" \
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
  generator.inference_engine.engine_init_kwargs.trust_remote_code=true \
  `# ROCm: BF16 KV (no NVFP4 KV), no MTP; batch-invariant compile settings` \
  generator.inference_engine.engine_init_kwargs.kv_cache_dtype=auto \
  'generator.inference_engine.engine_init_kwargs.compilation_config={custom_ops: [all], inductor_compile_config: {emulate_precision_casts: true}}' \
  `# mLite does not train or send the PLE table; keep the engine copy across sleep/reload` \
  'generator.inference_engine.engine_init_kwargs.sleep_preserve_parameter_names=["*.ple.ple_embedding.*"]' \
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
  trainer.max_training_steps=${STEPS:-100} \
  trainer.train_batch_size=8 \
  trainer.policy_mini_batch_size=8 \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.max_tokens_per_microbatch=16384 \
  trainer.balance_dp_tokens=true \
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
  trainer.algorithm.overlong_buffer_len=512 \
  trainer.policy.optimizer_config.lr=1.0e-6 \
  trainer.policy.optimizer_config.weight_decay=0.0 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  environment.env_class=aime \
  trainer.eval_before_train=true \
  trainer.eval_interval=10 \
  trainer.ckpt_path="$OUT/ckpt" \
  trainer.export_path="$OUT/export" \
  trainer.ckpt_interval=25 \
  trainer.max_ckpts_to_keep=${KEEP_CKPTS:--1} \
  "$@" 2>&1 | tee "$OUT/train.log"
