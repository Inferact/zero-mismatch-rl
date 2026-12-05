"""Native inference-only DeepSeek V4 vLLM skeleton."""

try:  # needs transformer_engine; Qwen4 only reuses .primitive._recompute
    from megatron.lite.model.deepseek_v4.vllm.model import DeepseekV4Model
    from megatron.lite.model.deepseek_v4.vllm.protocol import ImplConfig, SelectorConfig
    from megatron.lite.model.deepseek_v4.vllm.runtime_metadata import (
        DS4SparseIndexerCompressorMetadataAdapter,
        DS4SparseAttentionMetadataBuilderAdapter,
    )
except ImportError:
    pass

__all__ = [
    "DS4SparseAttentionMetadataBuilderAdapter",
    "DS4SparseIndexerCompressorMetadataAdapter",
    "DeepseekV4Model",
    "ImplConfig",
    "SelectorConfig",
]
