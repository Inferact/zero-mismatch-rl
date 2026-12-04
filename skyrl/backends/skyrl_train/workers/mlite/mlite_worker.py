"""Native SkyRL workers backed by Megatron-Lite (mLite) for bitwise BI=1 RL.

Supports `trainer.strategy="mlite"` through SkyRL's native RayPPOTrainer /
main_base / main_dapo entrypoints, PyTorch FSDP2 sharding (TP=1, DP=N),
and native `WeightTransferEngine` online weight sync to vLLM.
"""

from __future__ import annotations

import os
from functools import cached_property
from typing import TYPE_CHECKING, Any, Iterator, Optional, Union

import ray
import torch
import torch.distributed as dist
import torch.nn as nn
from loguru import logger
from vllm.distributed.weight_transfer.base import (
    ParamMeta,
    WeightSource,
    materialize_full_tensor,
)

from skyrl.backends.skyrl_train.distributed.fsdp_strategy import FSDPStrategy
from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
from skyrl.backends.skyrl_train.workers.fsdp.fsdp_worker import (
    FSDPCriticWorkerBase,
    FSDPPolicyWorkerBase,
    FSDPRefWorkerBase,
)
from skyrl.backends.skyrl_train.workers.model_wrapper import HFModelWrapper
from skyrl.backends.skyrl_train.workers.worker import WorkerOutput

if TYPE_CHECKING:
    from skyrl.train.config import InferenceEngineConfig


class MLiteQwen4Wrapper(HFModelWrapper):
    """Wraps `megatron.lite.model.qwen4.model.Qwen4ForCausalLM` with HFModelWrapper's contract."""

    def __init__(self, mlite_model: nn.Module, *, logprobs_chunk_size: int = 512) -> None:
        # Bypass HFModelWrapper's AutoModel loading; register `self.model` directly.
        nn.Module.__init__(self)
        self.model = mlite_model
        self.logprobs_chunk_size = int(logprobs_chunk_size or 512)
        self.sequence_parallel_size = 1
        self.remove_microbatch_padding = True
        self.attn_implementation = "mlite_bi1"
        self.use_sample_packing = True
        self._is_lora = False

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self) -> None:
        self.model.gradient_checkpointing_disable()

    def forward(
        self,
        sequences: torch.LongTensor,
        num_actions: Union[int, list[int]],
        attention_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        return_output: bool = False,
        compute_entropy: bool = False,
        entropy_requires_grad: bool = True,
        pixel_values=None,
        image_grid_thw=None,
        mm_token_type_ids=None,
        sample_support=None,
        loss_mask=None,
        enable_sample_support_replay: bool = False,
        centering_weight=None,
    ):
        """Unpack padded `[B, S]` sequences into varlen 1D packed inputs, run exact BI=1
        vLLM-forward logprobs, and return `[B, num_actions]` action logprobs (+ optional entropy)."""
        if enable_sample_support_replay or sample_support is not None:
            raise NotImplementedError("enable_sample_support_replay is not implemented for strategy=mlite")
        bsz, seqlen = sequences.shape
        device = sequences.device
        if attention_mask is None:
            attention_mask = torch.ones((bsz, seqlen), dtype=torch.long, device=device)

        # Build unpadded packed 1D sequences (zero pad tokens ever enter GDN/QSA/PLE!)
        inp_chunks: list[torch.Tensor] = []
        tgt_chunks: list[torch.Tensor] = []
        pos_chunks: list[torch.Tensor] = []
        cu_list: list[int] = [0]
        # Store each sequence's valid column indices in [0..seqlen-1] so we scatter back cleanly
        seq_valid_cols: list[torch.Tensor] = []

        for b in range(bsz):
            valid_idx = torch.nonzero(attention_mask[b] > 0, as_tuple=False).squeeze(-1)
            if valid_idx.numel() < 2:
                # Edge guard: keep at least 1 token pair if degenerate
                valid_idx = torch.arange(min(2, seqlen), device=device)
            toks = sequences[b, valid_idx]
            L = toks.numel()
            inp_chunks.append(toks[:-1])
            tgt_chunks.append(toks[1:])
            pos_chunks.append(torch.arange(L - 1, dtype=torch.long, device=device))
            cu_list.append(cu_list[-1] + (L - 1))
            # Prediction at packed index j predicts token at column valid_idx[j+1]
            # (stored at logit position valid_idx[j], which matches HFModelWrapper's sequences_rolled!)
            seq_valid_cols.append(valid_idx[:-1])

        input_ids = torch.cat(inp_chunks, dim=0)
        target_ids = torch.cat(tgt_chunks, dim=0)
        positions = torch.cat(pos_chunks, dim=0)
        cu_seqlens = torch.tensor(cu_list, dtype=torch.int32, device=device)

        # Call self.model(...) (NOT forward_logprobs directly) so FSDP2 root pre/post hooks
        # unshard hyper_connection_mixer & lm_head cleanly before forward!
        packed_lp, packed_ent = self.model(
            input_ids,
            positions,
            cu_seqlens,
            target_ids=target_ids,
            temperature=float(temperature),
            chunk_size=self.logprobs_chunk_size,
            compute_entropy=bool(compute_entropy),
            entropy_requires_grad=bool(entropy_requires_grad),
        )

        # Scatter back to canonical [B, seqlen] logit-position grid (logit at col c predicts col c+1)
        full_lp = packed_lp.new_zeros((bsz, seqlen))
        full_ent = packed_ent.new_zeros((bsz, seqlen)) if packed_ent is not None else None
        for b in range(bsz):
            s, e = cu_list[b], cu_list[b + 1]
            cols = seq_valid_cols[b]
            full_lp[b, cols] = packed_lp[s:e]
            if full_ent is not None and packed_ent is not None:
                full_ent[b, cols] = packed_ent[s:e]

        # Match HFModelWrapper's exact action slice:
        # In HFModelWrapper: log_probs[:, :-1] corresponds to predicting sequences[:, 1:],
        # so the last `num_actions` response tokens are predicted at columns `-(num_actions + 1) : -1`!
        if isinstance(num_actions, int):
            action_log_probs = full_lp[:, -(num_actions + 1) : -1]
        else:
            max_act = max(num_actions)
            action_log_probs = full_lp.new_zeros((bsz, max_act))
            for b, na in enumerate(num_actions):
                if na > 0:
                    action_log_probs[b, :na] = full_lp[b, -(na + 1) : -1]

        if return_output:
            output: dict[str, Any] = {}
            if full_ent is not None:
                output["entropy"] = full_ent
            return action_log_probs, output
        return action_log_probs


class MLiteWeightSource(WeightSource):
    """Streams exact HF-named BF16 GPU weights from FSDP2-sharded mLite Qwen4 to vLLM.

    Skips frozen CPU N-gram shards automatically (only GPU parameters are in `state_dict()`).
    """

    def __init__(self, model: nn.Module, dtype: torch.dtype, weight_prefix: str = "") -> None:
        self._model = model
        self._dtype = dtype
        self._prefix = weight_prefix or ""

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @cached_property
    def metadata(self) -> list[ParamMeta]:
        metas: list[ParamMeta] = []
        for name, param in self._model.named_parameters():
            full_name = f"{self._prefix}{name}"
            # Always emit exact inference dtype (BF16) matching FSDP2 param_dtype forward!
            metas.append(
                ParamMeta(
                    name=full_name,
                    dtype=self._dtype,
                    shape=tuple(param.shape),
                )
            )
        return metas

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        self._sync_count = getattr(self, "_sync_count", 0) + 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        for name, param in self._model.named_parameters():
            full_name = f"{self._prefix}{name}"
            tensor = materialize_full_tensor(param.detach())
            if tensor.dtype != self._dtype:
                tensor = tensor.to(self._dtype)
            if rank == 0 and (full_name.endswith("lm_head.weight") or full_name.endswith("layers.0.linear_attn.A_log")):
                logger.info(
                    f"[mLiteWeightSync #{self._sync_count}] {full_name} "
                    f"dtype={tensor.dtype} shape={tuple(tensor.shape)} "
                    f"l2={tensor.float().norm().item():.8f} sum={tensor.float().sum().item():.8f}"
                )
            yield full_name, tensor.contiguous()


def _build_and_load_mlite_qwen4(
    model_path: str,
    *,
    rank: int,
    logprobs_chunk_size: int,
    fp32_master_weights: bool = False,
) -> MLiteQwen4Wrapper:
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    from megatron.lite.model.qwen4.checkpoint import load_ple_only_from_hf, load_qwen4_from_hf
    from megatron.lite.model.qwen4.config import Qwen4Config
    from megatron.lite.model.qwen4.model import Qwen4ForCausalLM

    cfg = Qwen4Config.from_hf_dir(model_path)
    # Rank 0 loads full GPU weights on CPU (FSDP2 broadcasts sharded DTensors to all ranks);
    # ALL ranks share ONE 41 GB PLE N-gram table per node via POSIX /dev/shm mmap!
    if rank == 0:
        model = Qwen4ForCausalLM(cfg)
        stats = load_qwen4_from_hf(model, model_path, device="cpu", pin_ngram_table=True, shared_ple_shm=True)
        if fp32_master_weights:
            model.to(torch.float32)
        logger.info(f"[mLite] Rank 0 loaded Qwen4 on CPU (fp32_master={fp32_master_weights}): {stats}")
    else:
        with torch.device("meta"):
            model = Qwen4ForCausalLM(cfg)
            if fp32_master_weights:
                model.to(torch.float32)
        load_ple_only_from_hf(model, model_path, pin_ngram_table=True, shared_ple_shm=True)
    return MLiteQwen4Wrapper(model, logprobs_chunk_size=logprobs_chunk_size)



class MLitePolicyWorkerBase(FSDPPolicyWorkerBase):
    """Native SkyRL PolicyWorker using mLite Qwen4 + PyTorch FSDP2 (TP=1, BI=1)."""

    def init_model(self, model_path: str, num_training_steps: int = None):
        assert self.cfg.strategy == "mlite"
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
        # Store full FP32 master weights in FSDP2 (zero BF16 ULP swamping at RL LRs)
        # while casting every parameter to exact BF16 during forward (0-bit match with vLLM)!
        from skyrl.train.config import MixedPrecisionConfig
        import copy as _copy
        policy_fsdp_cfg = _copy.deepcopy(self.cfg.policy.fsdp_config)
        policy_fsdp_cfg.mixed_precision = MixedPrecisionConfig(param_dtype="bf16", reduce_dtype="fp32", buffer_dtype="fp32")
        strategy = FSDPStrategy(
            fsdp_config=policy_fsdp_cfg,
            optimizer_config=None if self.cfg.policy.inference_only_init else self.cfg.policy.optimizer_config,
            model_config=self.cfg.policy.model,
            fsdp_strategy="fsdp",
            seed=self.cfg.seed,
            micro_train_batch_size_per_gpu=self.cfg.micro_train_batch_size_per_gpu,
            num_training_steps=num_training_steps,
        )
        strategy.setup_distributed()
        self.strategy = strategy
        self._is_lora = False
        self._is_multimodal_lm_only = False

        rank = dist.get_rank() if dist.is_initialized() else 0
        wrapped_model = _build_and_load_mlite_qwen4(
            model_path,
            rank=rank,
            logprobs_chunk_size=self.cfg.logprobs_chunk_size or 512,
            fp32_master_weights=True,
        )
        if self.cfg.gradient_checkpointing:
            wrapped_model.gradient_checkpointing_enable()

        self.model, self.optimizer, self.scheduler = strategy.prepare(
            (wrapped_model, None, None),
        )
        self._set_expandable_segments(True)
        from skyrl.backends.skyrl_train.utils.profiler import build_profiler_from_policy_cfg
        self.profiler = build_profiler_from_policy_cfg(self.cfg)

    def _build_weight_source(self, dtype: "torch.dtype", backend: str):
        # Qwen4ForCausalLM already emits exact HF names (`model.language_model.*`, `lm_head.weight`)
        # which vLLM Qwen4MoeForConditionalGeneration.load_weights maps natively!
        return MLiteWeightSource(self.model.model, dtype, weight_prefix="")

    def _build_draft_weight_source(self, dtype: "torch.dtype"):
        # Frozen MTP3 drafter in vLLM; target rejection sampling preserves 0-bit exact logprobs.
        return None

    def _set_pad_token_id(self, pad_token_id):
        self.model.model.config.pad_token_id = pad_token_id


class MLiteRefWorkerBase(FSDPRefWorkerBase):
    """Native SkyRL RefWorker using mLite Qwen4 + PyTorch FSDP2 (TP=1, BI=1)."""

    def init_model(self, model_path: str):
        assert self.cfg.strategy == "mlite"
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
        from skyrl.train.config import MixedPrecisionConfig
        import copy as _copy
        ref_fsdp_cfg = _copy.deepcopy(self.cfg.ref.fsdp_config)
        ref_fsdp_cfg.mixed_precision = MixedPrecisionConfig(param_dtype="bf16", reduce_dtype="fp32", buffer_dtype="fp32")
        strategy = FSDPStrategy(
            fsdp_config=ref_fsdp_cfg,
            fsdp_strategy="fsdp",
            seed=self.cfg.seed,
            micro_train_batch_size_per_gpu=self.cfg.micro_train_batch_size_per_gpu,
        )
        strategy.setup_distributed()
        self.strategy = strategy

        rank = dist.get_rank() if dist.is_initialized() else 0
        wrapped_model = _build_and_load_mlite_qwen4(
            model_path,
            rank=rank,
            logprobs_chunk_size=self.cfg.logprobs_chunk_size or 512,
        )
        self.model = strategy.prepare(wrapped_model)
        self.model.eval()
        self._set_expandable_segments(True)


class MLiteCriticWorkerBase(FSDPCriticWorkerBase):
    """Placeholder critic worker for GRPO/DAPO runs (critic unused in DAPO/GRPO)."""
    pass


PolicyWorker = ray.remote(num_gpus=1)(MLitePolicyWorkerBase)
RefWorker = ray.remote(num_gpus=1)(MLiteRefWorkerBase)
CriticWorker = ray.remote(num_gpus=1)(MLiteCriticWorkerBase)
