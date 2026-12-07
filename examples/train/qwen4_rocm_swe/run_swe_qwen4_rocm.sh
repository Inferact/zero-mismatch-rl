#!/usr/bin/env bash
# Qwen4-35B-A3B multi-turn SWE-agentic RL on one 8 x MI355X node, batch-invariant (zero-mismatch) rollout:
# 4 x mLite FSDP2 trainer ranks + 4 x vLLM TP1 engines, NCCL (RCCL) weight sync, one docker sandbox per trajectory.
# Same engine/trainer settings as ../qwen4_rocm/run_dapo_qwen4_rocm.sh; the SWE differences are marked below. See README.md.
# Env: MODEL, TRAIN_DATA, VAL_DATA (parquets, rows as in README.md), OUT, STEPS (40), EPOCHS (2), MAXTURNS (50),
#      SKYRL_PER_REQUEST_SEED (42), Q4SWE_RUN (sandbox run tag), RAY_PORT_BASE (unset = Ray defaults), DRY=1 (check config only).
# The driver needs the docker SDK (pip install docker) and access to the docker daemon (sandboxes are siblings).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODEL=${MODEL:-Qwen/Qwen4-35B-A3B}
OUT=${OUT:-$HOME/qwen4_rocm_swe}
mkdir -p "$OUT"

export VLLM_BATCH_INVARIANT=1
export MLITE_TRAINER_BI=1
export VLLM_ROCM_USE_AITER=0 VLLM_ROCM_MOE_PADDING=0
export VLLM_DISABLE_COMPILE_CACHE=1
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S=1800
# SWE: per-request seeds keyed on (phase:step, trajectory, turn) (q4swe/generator.py), sandbox run tag, trajectory dump
export SKYRL_PER_REQUEST_SEED=${SKYRL_PER_REQUEST_SEED:-42}
export Q4SWE_RUN=${Q4SWE_RUN:-swe-$(date -u +%Y%m%d-%H%M%S)}
export Q4SWE_TRAJ_DUMP=${Q4SWE_TRAJ_DUMP:-$OUT/traj}
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"

if [ -n "${RAY_PORT_BASE:-}" ] && [ "${DRY:-0}" != 1 ]; then
  B=$RAY_PORT_BASE
  export SKYRL_VLLM_START_PORT=$((B + 25)) SKYRL_VLLM_PORT_STRIDE=1 SKYRL_ROUTER_PROMETHEUS_PORT=$((B + 9))
  export RAY_enable_worker_prestart=0 RAY_prestart_worker_first_driver=0
  ray start --head --port=$B --dashboard-port=$((B + 1)) --ray-client-server-port=$((B + 2)) \
    --node-manager-port=$((B + 3)) --object-manager-port=$((B + 4)) --metrics-export-port=$((B + 5)) \
    --dashboard-agent-listen-port=$((B + 6)) --dashboard-agent-grpc-port=$((B + 7)) --runtime-env-agent-port=$((B + 8)) \
    --min-worker-port=$((B + 40)) --max-worker-port=$((B + 99)) --num-gpus=8 --disable-usage-stats
  export RAY_ADDRESS=127.0.0.1:$B
fi

SAMP='temperature=1.0 top_p=1.0 top_k=-1 min_p=0.0 logprobs=0 max_generate_length=2048'
ARGS=(
  data.train_data="['${TRAIN_DATA:?}']" data.val_data="['${VAL_DATA:?}']"
  trainer.strategy=mlite trainer.policy.model.path="$MODEL" trainer.seed=42
  trainer.gradient_checkpointing=true trainer.placement.colocate_all=false
  trainer.placement.policy_num_nodes=1 trainer.placement.policy_num_gpus_per_node=4
  generator.inference_engine.num_engines=4 generator.inference_engine.tensor_parallel_size=1
  generator.inference_engine.backend=vllm generator.inference_engine.run_engines_locally=true
  generator.inference_engine.weight_sync_backend=nccl generator.inference_engine.language_model_only=true
  generator.inference_engine.enable_prefix_caching=true generator.inference_engine.enforce_eager=false
  generator.inference_engine.gpu_memory_utilization=0.80
  generator.inference_engine.engine_init_kwargs.trust_remote_code=true
  'generator.inference_engine.engine_init_kwargs.sleep_preserve_parameter_names=["*.ple.ple_embedding.*"]'
  generator.inference_engine.engine_init_kwargs.kv_cache_dtype=auto
  'generator.inference_engine.engine_init_kwargs.compilation_config={custom_ops: [all], inductor_compile_config: {emulate_precision_casts: true}}'
  # SWE: 32K context per trajectory (prompt + all turns), 2,048 new tokens per turn
  generator.inference_engine.engine_init_kwargs.max_model_len=32768
  generator.inference_engine.engine_init_kwargs.max_num_batched_tokens=16384
  # SWE: one agent loop per trajectory, token-in/token-out multi-turn, no custom chat template, thinking off
  generator.batched=false generator.use_conversation_multi_turn=true generator.max_turns=${MAXTURNS:-50}
  generator.max_input_length=30719 'generator.chat_template_kwargs={enable_thinking: false}'
  generator.n_samples_per_prompt=4 generator.eval_n_samples_per_prompt=4
  $(for kv in $SAMP; do echo generator.sampling_params.$kv generator.eval_sampling_params.$kv; done)
  'generator.sampling_params.additional_kwargs={min_tokens: 0}' 'generator.eval_sampling_params.additional_kwargs={min_tokens: 0}'
  trainer.max_prompt_length=8192 trainer.max_training_steps=${STEPS:-40} trainer.epochs=${EPOCHS:-2}
  trainer.train_batch_size=16 trainer.policy_mini_batch_size=16
  trainer.micro_forward_batch_size_per_gpu=1 trainer.micro_train_batch_size_per_gpu=1 trainer.update_epochs_per_batch=1
  trainer.max_tokens_per_microbatch=32768 trainer.balance_dp_tokens=true
  trainer.algorithm.advantage_estimator=grpo trainer.algorithm.policy_loss_type=dual_clip
  trainer.algorithm.eps_clip_low=0.2 trainer.algorithm.eps_clip_high=0.28 trainer.algorithm.clip_ratio_c=10.0
  trainer.algorithm.grpo_norm_by_std=true trainer.algorithm.use_kl_loss=false trainer.algorithm.use_entropy_loss=false
  trainer.algorithm.loss_reduction=token_mean_legacy
  trainer.policy.optimizer_config.lr=1.0e-6 trainer.policy.optimizer_config.weight_decay=0.0
  trainer.policy.optimizer_config.max_grad_norm=1.0
  environment.env_class=swe environment.skyrl_gym.max_env_workers=${ENV_WORKERS:-256}
  trainer.eval_before_train=false trainer.eval_interval=${EVAL_INTERVAL:-10}
  trainer.logger=${LOGGER:-console} trainer.project_name=qwen4-rocm-swe trainer.run_name=$Q4SWE_RUN
  trainer.ckpt_path=$OUT/ckpt trainer.export_path=$OUT/export trainer.ckpt_interval=${CKPT:-10} trainer.max_ckpts_to_keep=-1
)

# Config check: the settings bitwise on-policy multi-turn RL depends on, and the exact step count
# (SkyRL runs min(max_training_steps, len(train_dataloader) * epochs); the loader drops the last partial batch).
python3 -u - "${ARGS[@]}" <<'PY'
import os, sys
import pyarrow.parquet as pq
from skyrl.train.config import SkyRLTrainConfig
from skyrl.backends.skyrl_train.inference_servers.engine_utils import get_sampling_params_for_backend
c = SkyRLTrainConfig.from_cli_overrides(sys.argv[1:]); g = c.generator; a = c.trainer.algorithm
assert g.chat_template_kwargs.get("enable_thinking") is False and not g.batched and g.use_conversation_multi_turn
assert not g.zero_reward_on_non_stop and not g.apply_overlong_filtering, "an overflow must be reward 0, not dropped or masked"
assert a.off_policy_correction.tis_ratio_type is None and not a.use_entropy_loss and not a.use_kl_loss
for name, sp in (("train", g.sampling_params), ("eval", g.eval_sampling_params)):
    v = get_sampling_params_for_backend("vllm", sp)
    assert (v["temperature"], v["top_p"], v.get("top_k", -1), v.get("min_p", 0.0), v.get("min_tokens", 0), v.get("logprobs")) == (1.0, 1.0, -1, 0.0, 0, 0), (name, v)
    assert g.max_input_length + v["max_tokens"] <= 32767 + 1, (name, v)
n = pq.ParquetFile(c.data.train_data[0]).metadata.num_rows
total = min(c.trainer.max_training_steps, n // c.trainer.train_batch_size * c.trainer.epochs)
print(f"TOTAL_TRAINING_STEPS {total} ({n} rows // {c.trainer.train_batch_size} x {c.trainer.epochs} epochs)")
assert total == c.trainer.max_training_steps, f"the run would stop at step {total}, not {c.trainer.max_training_steps}"
print("SWE RL CONFIG OK")
PY
[ "${DRY:-0}" = 1 ] && exit 0

set +e
python3 -u -m q4swe.main "${ARGS[@]}" 2>&1 | tee -a "$OUT/train.log"
RC=${PIPESTATUS[0]}
python3 -m q4swe.sandbox reap --run "$Q4SWE_RUN" 2>&1 | tee -a "$OUT/train.log"
exit $RC
