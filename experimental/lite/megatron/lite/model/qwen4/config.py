"""Configuration dataclass for Qwen4-35B-A3B (text backbone)."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass
class Qwen4Config:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    layer_types: tuple[str, ...] = ()
    hc_count: int = 4
    hc_lowrank: int = 256
    rms_norm_eps: float = 1e-6

    # GDN (linear_attention)
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_num_value_heads: int = 32
    linear_value_head_dim: int = 128

    # QSA (full_attention / indexed_attention)
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    mrope_interleaved: bool = True
    max_position_embeddings: int = 1048576
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_compress_ratio: int = 4
    indexer_budget: int = 2048

    # MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True

    # PLE
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ple_conv_dilation: int = 3
    ngram_size: int = 3
    heads_per_ngram: int = 8
    split_ngram_parts: int = 128

    # Serving/consistency flags
    kv_cache_dtype: str = "nvfp4"
    indexer_kv_dtype: str = "fp8"
    tie_word_embeddings: bool = False
    bos_token_id: int = 248044
    eos_token_id: int = 248044
    pad_token_id: int | None = None
    # Source checkpoint dir (not model math); lets save_pretrained write its config.json.
    name_or_path: str = field(default="", compare=False, repr=False)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def block_topk(self) -> int:
        return self.indexer_budget // self.indexer_compress_ratio

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def save_pretrained(self, save_directory: str | os.PathLike, **kwargs) -> None:
        """HF-style config save used by trainer checkpoint/export hooks.

        Copies the source config.json unchanged when known, so the saved model reloads
        in vLLM / AutoConfig; otherwise writes this dataclass as JSON."""
        os.makedirs(save_directory, exist_ok=True)
        dst = Path(save_directory) / "config.json"
        src = Path(self.name_or_path) / "config.json" if self.name_or_path else None
        if src is not None and src.is_file():
            if not (dst.exists() and os.path.samefile(src, dst)):
                shutil.copyfile(src, dst)
        else:
            with open(dst, "w", encoding="utf-8") as f:
                json.dump({"model_type": "qwen4_mlite", **self.to_dict()}, f, indent=2, default=list)

    @classmethod
    def from_hf_dir(cls, model_dir: str | Path) -> "Qwen4Config":
        cfg_path = Path(model_dir) / "config.json"
        with open(cfg_path, encoding="utf-8") as f:
            raw = json.load(f)
        tc = raw.get("text_config", raw)
        rp = tc.get("rope_parameters", {})
        return cls(
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            layer_types=tuple(tc["layer_types"]),
            hc_count=int(tc.get("hc_count", 4)),
            hc_lowrank=int(tc.get("hc_lowrank", 256)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 2)),
            head_dim=int(tc.get("head_dim", 256)),
            partial_rotary_factor=float(
                rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
            ),
            rope_theta=float(rp.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            mrope_section=tuple(rp.get("mrope_section", (11, 11, 10))),
            mrope_interleaved=bool(rp.get("mrope_interleaved", True)),
            max_position_embeddings=int(tc.get("max_position_embeddings", 1048576)),
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_compress_ratio=int(tc.get("indexer_compress_ratio", 4)),
            indexer_budget=int(tc.get("indexer_budget", 2048)),
            num_experts=int(tc.get("num_experts", 256)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(
                tc.get("shared_expert_intermediate_size", 512)
            ),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            ple_layer_ids=tuple(tc.get("ple_layer_ids", (2,))),
            ple_embed_dim=int(tc.get("ple_embed_dim", 2048)),
            ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
            ple_conv_dilation=int(tc.get("ple_conv_dilation", 3)),
            ngram_size=int(tc.get("ngram_size", 3)),
            heads_per_ngram=int(tc.get("heads_per_ngram", 8)),
            split_ngram_parts=int(tc.get("split_ngram_parts", 128)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", False)),
            bos_token_id=int(tc.get("bos_token_id", 248044)),
            eos_token_id=int(tc.get("eos_token_id", 248044)),
            pad_token_id=tc.get("pad_token_id"),
            name_or_path=str(model_dir),
        )
