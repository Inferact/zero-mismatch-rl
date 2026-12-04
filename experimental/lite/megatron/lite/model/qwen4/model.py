"""Qwen4-35B-A3B Megatron-Lite model with exact HF parameter names.

Parameter naming matches HF safetensors 1-to-1:
  - model.language_model.embed_tokens.weight
  - model.language_model.layers.{i}.attn_hyper_connection.{hc_norm,input_mix_weight_down,block_inject_weight,input_mix_weight_up}.weight
  - model.language_model.layers.{i}.mlp_hyper_connection.{...}
  - model.language_model.layers.{i}.ple.{key_proj,value_proj,norm_key,norm_query,norm_conv,conv1d}.weight
    + frozen CPU pinned N-gram table & int64 metadata buffers
  - model.language_model.layers.{i}.linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,conv1d,norm,out_proj}.weight + {A_log,dt_bias}
  - model.language_model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}.weight
    + self_attn.indexer.{index_qk_proj,q_layernorm,k_layernorm}.weight
  - model.language_model.layers.{i}.mlp.{gate.weight, experts.gate_up_proj, experts.down_proj, shared_expert.{gate_proj,up_proj,down_proj}.weight, shared_expert_gate.weight}
  - model.language_model.hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}.weight
  - lm_head.weight

Because every module holds its exact HF parameter name, PyTorch FSDP2 (`fully_shard`)
shards cleanly at TP=1 and `MLiteWeightSource` streams updated weights directly to
vLLM with zero name translation and zero TP all-reduce discrepancy!
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .config import Qwen4Config
from .vllm_ops import (
    chunked_vllm_logprobs,
    gdn_op,
    hc_combine_and_mix_moe_op,
    hc_combine_and_mix_tensor_op,
    hc_combine_op,
    hc_mix_op,
    moe_op,
    ple_op,
    qsa_op,
)


_BI_INITIALIZED = False


def ensure_vllm_batch_invariance() -> None:
    """Enable vLLM's batch-invariant PyTorch matmul/op overrides in the trainer process."""
    global _BI_INITIALIZED
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    if not _BI_INITIALIZED:
        from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

        init_batch_invariance()
        torch.backends.cuda.preferred_blas_library("cublaslt")
        _BI_INITIALIZED = True


class _WeightHolder(nn.Module):
    """Lightweight holder so `state_dict()` emits `<attr>.weight` matching HF keys."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(shape, dtype=dtype))


class Qwen4HyperConnection(nn.Module):
    def __init__(self, cfg: Qwen4Config, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = cfg.hc_count
        self.hc_lowrank = cfg.hc_lowrank
        self.rms_norm_eps = cfg.rms_norm_eps
        self.use_combine = use_combine
        h_hc = cfg.hyper_hidden_size
        self.hc_norm = _WeightHolder((h_hc,))
        self.input_mix_weight_down = _WeightHolder((cfg.hc_lowrank, h_hc))
        if use_combine:
            self.block_inject_weight = _WeightHolder((cfg.hc_count, h_hc))
        else:
            self.block_inject_weight = None
        self.input_mix_weight_up = _WeightHolder((h_hc, cfg.hc_lowrank))

    def mix(self, hidden_states: torch.Tensor):
        return hc_mix_op(
            hidden_states,
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.block_inject_weight.weight if self.block_inject_weight is not None else None,
            self.input_mix_weight_up.weight,
            hc_count=self.hc_count,
            hc_lowrank=self.hc_lowrank,
            rms_norm_eps=self.rms_norm_eps,
            use_combine=self.use_combine,
        )

    def combine_and_mix_tensor(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ):
        assert self.block_inject_weight is not None
        return hc_combine_and_mix_tensor_op(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.block_inject_weight.weight,
            self.input_mix_weight_up.weight,
            hc_count=self.hc_count,
            hc_lowrank=self.hc_lowrank,
            rms_norm_eps=self.rms_norm_eps,
        )

    def combine_and_mix_moe(
        self,
        hidden_states: torch.Tensor,
        routed: torch.Tensor,
        shared: torch.Tensor,
        shared_gate: torch.Tensor,
        prev_injection: torch.Tensor,
    ):
        return hc_combine_and_mix_moe_op(
            hidden_states,
            routed,
            shared,
            shared_gate,
            prev_injection,
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.block_inject_weight.weight if self.block_inject_weight is not None else None,
            self.input_mix_weight_up.weight,
            hc_count=self.hc_count,
            hc_lowrank=self.hc_lowrank,
            rms_norm_eps=self.rms_norm_eps,
            use_combine=self.use_combine,
        )


class Qwen4PLEEmbedding(nn.Module):
    """Frozen CPU-pinned 41 GB N-gram table + int64 hash buffers (never synced to vLLM)."""

    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.cfg = cfg
        num_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
        self.register_buffer(
            "layer_multipliers", torch.zeros(cfg.ngram_size, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes", torch.zeros(num_heads, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "ngram_heads_offsets", torch.zeros(num_heads, dtype=torch.int64), persistent=False
        )
        # CPU-resident contiguous table [total_rows, 128] bf16 (loaded by checkpoint.py)
        self._cpu_ngram_table: torch.Tensor | None = None
        self._uva_ngram_table: torch.Tensor | None = None

    def set_cpu_table(self, table: torch.Tensor) -> None:
        self._cpu_ngram_table = table
        self._uva_ngram_table = None
        if table.is_pinned():
            try:
                from vllm.platforms import current_platform
                if hasattr(current_platform, "get_accelerator_view_from_cpu_tensor"):
                    self._uva_ngram_table = current_platform.get_accelerator_view_from_cpu_tensor(table)
            except Exception:
                self._uva_ngram_table = None

    @torch.no_grad()
    def lookup(self, input_ids: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        from vllm.models.qwen4_exp.common.ops.ple import ple_ngram_ids

        assert self._cpu_ngram_table is not None, "PLE N-gram CPU table was not loaded"
        dev = input_ids.device
        num_reqs = cu_seqlens.numel() - 1
        ctx_width = self.cfg.ngram_size - 1
        ngram_context = torch.full(
            (num_reqs, ctx_width), self.cfg.eos_token_id, dtype=torch.int64, device=dev
        )
        ids = ple_ngram_ids(
            input_ids=input_ids.to(torch.int64),
            query_start_loc=cu_seqlens.to(torch.int32),
            ngram_context=ngram_context,
            layer_multipliers=self.layer_multipliers.to(dev),
            ngram_heads_vocab_sizes=self.ngram_heads_vocab_sizes.to(dev),
            ngram_heads_offsets=self.ngram_heads_offsets.to(dev),
            eos_token_id=self.cfg.eos_token_id,
            heads_per_ngram=self.cfg.heads_per_ngram,
        )  # [T, 16] int64
        t = input_ids.numel()
        if self._uva_ngram_table is not None:
            rows = self._uva_ngram_table.index_select(0, ids.reshape(-1))
            return rows.view(t, self.cfg.ple_embed_dim).contiguous()
        rows_cpu = self._cpu_ngram_table.index_select(0, ids.cpu().reshape(-1))
        return rows_cpu.view(t, self.cfg.ple_embed_dim).to(dev, non_blocking=True)


class Qwen4PLELayer(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.cfg = cfg
        h_hc = cfg.hyper_hidden_size
        self.key_proj = _WeightHolder((h_hc, cfg.ple_embed_dim))
        self.value_proj = _WeightHolder((cfg.hidden_size, cfg.ple_embed_dim))
        self.norm_key = _WeightHolder((h_hc,))
        self.norm_query = _WeightHolder((h_hc,))
        self.norm_conv = _WeightHolder((h_hc,))
        self.conv1d = _WeightHolder((h_hc, 1, cfg.ple_conv_kernel_size))
        self.ple_embedding = Qwen4PLEEmbedding(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        ple_emb = self.ple_embedding.lookup(input_ids, cu_seqlens)
        return ple_op(
            hidden_states,
            ple_emb,
            self.key_proj.weight,
            self.value_proj.weight,
            self.norm_key.weight,
            self.norm_query.weight,
            self.norm_conv.weight,
            self.conv1d.weight,
            cu_seqlens,
            hc_count=self.cfg.hc_count,
            rms_norm_eps=self.cfg.rms_norm_eps,
            dilation=self.cfg.ple_conv_dilation,
        )


class Qwen4LinearAttention(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.cfg = cfg
        k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        qkv_dim = 2 * k_dim + v_dim
        self.in_proj_qkv = _WeightHolder((qkv_dim, cfg.hidden_size))
        self.in_proj_z = _WeightHolder((v_dim, cfg.hidden_size))
        self.in_proj_b = _WeightHolder((cfg.linear_num_value_heads, cfg.hidden_size))
        self.in_proj_a = _WeightHolder((cfg.linear_num_value_heads, cfg.hidden_size))
        self.conv1d = _WeightHolder((qkv_dim, 1, cfg.linear_conv_kernel_dim))
        self.A_log = nn.Parameter(torch.empty((cfg.linear_num_value_heads,), dtype=torch.bfloat16))
        self.dt_bias = nn.Parameter(torch.empty((cfg.linear_num_value_heads,), dtype=torch.bfloat16))
        self.norm = _WeightHolder((cfg.linear_value_head_dim,))
        self.out_proj = _WeightHolder((cfg.hidden_size, v_dim))

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        return gdn_op(
            x,
            self.in_proj_qkv.weight,
            self.in_proj_z.weight,
            self.in_proj_b.weight,
            self.in_proj_a.weight,
            self.conv1d.weight,
            self.A_log,
            self.dt_bias,
            self.norm.weight,
            self.out_proj.weight,
            cu_seqlens,
            num_k_heads=self.cfg.linear_num_key_heads,
            head_k_dim=self.cfg.linear_key_head_dim,
            num_v_heads=self.cfg.linear_num_value_heads,
            head_v_dim=self.cfg.linear_value_head_dim,
            rms_norm_eps=self.cfg.rms_norm_eps,
        )


class Qwen4QSAIndexerWeights(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
        self.index_qk_proj = _WeightHolder((qk_dim, cfg.hidden_size))
        self.q_layernorm = _WeightHolder((cfg.indexer_head_dim,))
        self.k_layernorm = _WeightHolder((cfg.indexer_head_dim,))
        # QSA indexer participates via STE-detached top-k block selection (0 gradient);
        # freeze requires_grad so AdamW weight decay never drifts sparse retrieval weights.
        for _p in self.parameters():
            _p.requires_grad_(False)


class Qwen4QSAAttention(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.cfg = cfg
        q_dim = 2 * cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        o_in = cfg.num_attention_heads * cfg.head_dim
        self.q_proj = _WeightHolder((q_dim, cfg.hidden_size))
        self.k_proj = _WeightHolder((kv_dim, cfg.hidden_size))
        self.v_proj = _WeightHolder((kv_dim, cfg.hidden_size))
        self.o_proj = _WeightHolder((cfg.hidden_size, o_in))
        self.q_norm = _WeightHolder((cfg.head_dim,))
        self.k_norm = _WeightHolder((cfg.head_dim,))
        self.indexer = Qwen4QSAIndexerWeights(cfg)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cos_sin_cache: torch.Tensor,
    ) -> torch.Tensor:
        return qsa_op(
            x,
            self.q_proj.weight,
            self.k_proj.weight,
            self.v_proj.weight,
            self.indexer.index_qk_proj.weight,
            self.q_norm.weight,
            self.k_norm.weight,
            self.indexer.q_layernorm.weight,
            self.indexer.k_layernorm.weight,
            self.o_proj.weight,
            positions,
            cu_seqlens,
            cos_sin_cache,
            num_heads=self.cfg.num_attention_heads,
            num_kv_heads=self.cfg.num_key_value_heads,
            head_dim=self.cfg.head_dim,
            idx_n_heads=self.cfg.indexer_n_heads,
            idx_kv_heads=self.cfg.indexer_kv_heads,
            idx_head_dim=self.cfg.indexer_head_dim,
            compress_ratio=self.cfg.indexer_compress_ratio,
            indexer_budget=self.cfg.indexer_budget,
            mrope_section=self.cfg.mrope_section,
            rms_norm_eps=self.cfg.rms_norm_eps,
        )


class Qwen4ExpertsWeights(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(
            torch.empty((cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size), dtype=torch.bfloat16)
        )
        self.down_proj = nn.Parameter(
            torch.empty((cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size), dtype=torch.bfloat16)
        )


class Qwen4SharedExpertWeights(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.gate_proj = _WeightHolder((cfg.shared_expert_intermediate_size, cfg.hidden_size))
        self.up_proj = _WeightHolder((cfg.shared_expert_intermediate_size, cfg.hidden_size))
        self.down_proj = _WeightHolder((cfg.hidden_size, cfg.shared_expert_intermediate_size))


class Qwen4SparseMoeBlock(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.gate = _WeightHolder((cfg.num_experts, cfg.hidden_size))
        self.experts = Qwen4ExpertsWeights(cfg)
        self.shared_expert = Qwen4SharedExpertWeights(cfg)
        self.shared_expert_gate = _WeightHolder((1, cfg.hidden_size))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return moe_op(
            x,
            self.gate.weight,
            self.experts.gate_up_proj,
            self.experts.down_proj,
            self.shared_expert.gate_proj.weight,
            self.shared_expert.up_proj.weight,
            self.shared_expert.down_proj.weight,
            self.shared_expert_gate.weight,
            num_experts=self.cfg.num_experts,
            top_k=self.cfg.num_experts_per_tok,
            intermediate_size=self.cfg.moe_intermediate_size,
            renormalize=self.cfg.norm_topk_prob,
        )


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen4Config, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_types[layer_idx]
        self.attn_hyper_connection = Qwen4HyperConnection(cfg, use_combine=True)
        self.mlp_hyper_connection = Qwen4HyperConnection(cfg, use_combine=True)

        if (layer_idx + 1) in cfg.ple_layer_ids:
            self.ple: Qwen4PLELayer | None = Qwen4PLELayer(cfg)
        else:
            self.ple = None

        if self.layer_type == "linear_attention":
            self.linear_attn: Qwen4LinearAttention | None = Qwen4LinearAttention(cfg)
            self.self_attn: Qwen4QSAAttention | None = None
        else:
            self.linear_attn = None
            self.self_attn = Qwen4QSAAttention(cfg)

        self.mlp = Qwen4SparseMoeBlock(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_routed: torch.Tensor | None,
        prev_shared: torch.Tensor | None,
        prev_shared_gate: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cos_sin_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ple is not None:
            if prev_routed is not None:
                assert prev_shared is not None and prev_shared_gate is not None and prev_injection is not None
                hidden_states = hc_combine_op(
                    hidden_states,
                    prev_routed,
                    prev_shared,
                    prev_shared_gate,
                    prev_injection,
                    hc_count=self.cfg.hc_count,
                )
                prev_routed = prev_shared = prev_shared_gate = prev_injection = None
            hidden_states = self.ple(hidden_states, input_ids, cu_seqlens)

        if prev_routed is not None:
            assert prev_shared is not None and prev_shared_gate is not None and prev_injection is not None
            hidden_states, block_in, injection = self.attn_hyper_connection.combine_and_mix_moe(
                hidden_states, prev_routed, prev_shared, prev_shared_gate, prev_injection
            )
        else:
            hidden_states, block_in, injection = self.attn_hyper_connection.mix(hidden_states)

        if self.linear_attn is not None:
            attn_out = self.linear_attn(block_in, cu_seqlens)
        else:
            assert self.self_attn is not None
            attn_out = self.self_attn(block_in, positions, cu_seqlens, cos_sin_cache)

        hidden_states, mlp_in, mlp_inj = self.mlp_hyper_connection.combine_and_mix_tensor(
            hidden_states, attn_out, injection
        )
        routed, shared, shared_gate = self.mlp(mlp_in)
        return hidden_states, routed, shared, shared_gate, mlp_inj


class Qwen4LanguageModel(nn.Module):
    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16)
        self.layers = nn.ModuleList([Qwen4DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.hyper_connection_mixer = Qwen4HyperConnection(cfg, use_combine=False)
        self.gradient_checkpointing: bool = False
        self._cos_sin_cache: torch.Tensor | None = None

    def _get_cos_sin_cache(self, max_pos: int, device: torch.device) -> torch.Tensor:
        # Exact match to vLLM RotaryEmbedding._compute_cos_sin_cache: MUST compute on
        # `device` (CUDA), matching vLLM's default-cuda model init (avoids CPU vs GPU
        # libm 1-ULP boundary diffs such as row 3269).
        needed = max(max_pos + 16, 4096)
        if self._cos_sin_cache is None or self._cos_sin_cache.device != device or self._cos_sin_cache.shape[0] < needed:
            max_len = max(needed, 65536)
            rotary_dim = int(self.cfg.head_dim * self.cfg.partial_rotary_factor)
            inv_freq = 1.0 / (
                float(self.cfg.rope_theta)
                ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / float(rotary_dim))
            )
            t = torch.arange(max_len, dtype=torch.float32, device=device)
            freqs = torch.einsum("i,j->ij", t, inv_freq)
            cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
            self._cos_sin_cache = cache.to(dtype=torch.bfloat16).contiguous()
        return self._cos_sin_cache

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        emb = self.embed_tokens(input_ids)
        hidden_states = torch.cat([emb] * self.cfg.hc_count, dim=-1)
        max_pos = int(positions.max().item()) if positions.numel() > 0 else 0
        cos_sin_cache = self._get_cos_sin_cache(max_pos, hidden_states.device)

        prev_routed = prev_shared = prev_shared_gate = prev_inj = None
        for layer in self.layers:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden_states, prev_routed, prev_shared, prev_shared_gate, prev_inj = grad_checkpoint(
                    layer,
                    hidden_states,
                    prev_routed,
                    prev_shared,
                    prev_shared_gate,
                    prev_inj,
                    input_ids,
                    positions,
                    cu_seqlens,
                    cos_sin_cache,
                    use_reentrant=False,
                )
            else:
                hidden_states, prev_routed, prev_shared, prev_shared_gate, prev_inj = layer(
                    hidden_states,
                    prev_routed,
                    prev_shared,
                    prev_shared_gate,
                    prev_inj,
                    input_ids,
                    positions,
                    cu_seqlens,
                    cos_sin_cache,
                )

        assert prev_routed is not None and prev_shared is not None and prev_shared_gate is not None and prev_inj is not None
        _, final_hidden = self.hyper_connection_mixer.combine_and_mix_moe(
            hidden_states, prev_routed, prev_shared, prev_shared_gate, prev_inj
        )
        return final_hidden


class _ModelContainer(nn.Module):
    """Wraps `language_model` so `state_dict()` prefix is `model.language_model.*`."""

    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.language_model = Qwen4LanguageModel(cfg)


class Qwen4ForCausalLM(nn.Module):
    _no_split_modules = ["Qwen4DecoderLayer"]
    """Full Qwen4-35B-A3B text model with exact HF parameter names."""

    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        ensure_vllm_batch_invariance()
        self.config = cfg
        self.model = _ModelContainer(cfg)
        self.lm_head = _WeightHolder((cfg.vocab_size, cfg.hidden_size))

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
        self.model.language_model.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.model.language_model.gradient_checkpointing = False

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            return self.model.language_model(input_ids, positions, cu_seqlens)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        target_ids: torch.Tensor | None = None,
        *,
        temperature: float = 1.0,
        chunk_size: int = 512,
        compute_entropy: bool = False,
        entropy_requires_grad: bool = True,
    ):
        if target_ids is not None:
            return self.forward_logprobs(
                input_ids,
                positions,
                cu_seqlens,
                target_ids,
                temperature=temperature,
                chunk_size=chunk_size,
                compute_entropy=compute_entropy,
                entropy_requires_grad=entropy_requires_grad,
            )
        return self.forward_hidden(input_ids, positions, cu_seqlens)

    def forward_logprobs(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        target_ids: torch.Tensor,
        *,
        temperature: float = 1.0,
        chunk_size: int = 512,
        compute_entropy: bool = False,
        entropy_requires_grad: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute exact vLLM-consistent token logprobs for packed 1D sequences."""
        with torch.amp.autocast("cuda", enabled=False):
            hidden = self.model.language_model(input_ids, positions, cu_seqlens)
            return chunked_vllm_logprobs(
                hidden,
                self.lm_head.weight,
                target_ids,
                temperature=temperature,
                chunk_size=chunk_size,
                compute_entropy=compute_entropy,
                entropy_requires_grad=entropy_requires_grad,
            )
