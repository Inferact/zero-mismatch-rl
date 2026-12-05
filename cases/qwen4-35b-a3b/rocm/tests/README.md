# ROCm gate helpers (Qwen4-35B-A3B)

Test-only tools used to validate the ROCm batch-invariant path. Nothing here is imported by the serving or training code.

| path | purpose |
|---|---|
| `gdn/gdn_bi_record.py` | Records the inputs/outputs of the batch-invariant GDN core (`qwen_gdn_bi_rocm.forward_core_bi`) for replay gates, plus an FP64 reference (`gdn_ref`). Eager mode writes `call%06d.pt` + `params.pt`; ring mode is HIP-graph safe (call `save_ring(path)` afterwards). |

Exercised on MI355X in both modes (compiled HIP-graph ring and eager dump): replay of every recorded call against one whole-sequence reference call is bitwise equal.

Usage, in-process engine: call `gdn_bi_record.install(dump_dir=...)` before constructing `LLM(...)`. Multi-process engine: put a `sitecustomize.py` calling `gdn_bi_record.install_from_env()` on `PYTHONPATH` and set `GDN_BI_RECORD_DUMP`, `GDN_BI_RECORD_RING` or `GDN_BI_RECORD_LAYER`.
