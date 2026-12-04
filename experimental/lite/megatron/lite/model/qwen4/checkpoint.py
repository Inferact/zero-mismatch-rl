"""Fast safetensors checkpoint loader for Qwen4-35B-A3B into Qwen4ForCausalLM.

Supports node-local POSIX `/dev/shm` shared-memory mmap for the 41 GB frozen PLE
N-gram table so all trainer ranks on a node share ONE physical RAM copy (41 GB total
per node instead of N_ranks * 41 GB).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open

from .model import Qwen4ForCausalLM

_SHARD_RE = re.compile(r"^(.*\.ple\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight$")


def _load_or_attach_shared_ple_table(
    root: Path,
    ngram_shards: dict[int, tuple[str, str]],
    *,
    pin_ngram_table: bool = True,
    shared_ple_shm: bool = True,
    num_workers: int = 8,
) -> tuple[torch.Tensor, int]:
    """Load the 128 PLE N-gram shards into a shared /dev/shm mmap (once per node) or local RAM."""
    num_shards = len(ngram_shards)
    shard_rows: list[int] = []
    emb_dim: int | None = None
    for si in range(num_shards):
        fname, key = ngram_shards[si]
        with safe_open(str(root / fname), framework="pt", device="cpu") as sf:
            sh = sf.get_slice(key).get_shape()
            shard_rows.append(sh[0])
            emb_dim = sh[1]
    total_rows = sum(shard_rows)
    assert emb_dim is not None
    numel = total_rows * emb_dim
    nbytes = numel * 2  # bfloat16 = 2 bytes

    offsets = [0]
    for r in shard_rows[:-1]:
        offsets.append(offsets[-1] + r)

    file_to_shards: dict[str, list[tuple[int, str, int, int]]] = {}
    for si in range(num_shards):
        fname, key = ngram_shards[si]
        file_to_shards.setdefault(fname, []).append((si, key, offsets[si], shard_rows[si]))

    def _populate(table: torch.Tensor) -> None:
        def _load_file_shards(item):
            fname, entries = item
            with safe_open(str(root / fname), framework="pt", device="cpu") as sf:
                for _, key, off, nrows in entries:
                    table[off : off + nrows].copy_(sf.get_tensor(key))

        with ThreadPoolExecutor(max_workers=min(num_workers, len(file_to_shards))) as pool:
            list(pool.map(_load_file_shards, file_to_shards.items()))

    # Use /dev/shm mmap when available and large enough (shares 1 physical 41GB copy across all ranks!)
    use_shm = shared_ple_shm and os.path.isdir("/dev/shm")
    if use_shm:
        key_hash = hashlib.sha256(f"{os.path.realpath(str(root))}:{total_rows}:{emb_dim}".encode()).hexdigest()[:16]
        shm_path = f"/dev/shm/qwen4_ple_ngram_{key_hash}.bin"
        ready_path = f"/dev/shm/qwen4_ple_ngram_{key_hash}.ready"
        lock_path = f"/dev/shm/.qwen4_ple_ngram_{key_hash}.lock"

        if os.path.isfile(ready_path) and os.path.isfile(shm_path) and os.path.getsize(shm_path) == nbytes:
            storage = torch.UntypedStorage.from_file(shm_path, shared=True, nbytes=nbytes)
            table = torch.empty(0, dtype=torch.bfloat16).set_(storage, 0, (total_rows, emb_dim))
            return table, total_rows

        with open(lock_path, "w") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                if os.path.isfile(ready_path) and os.path.isfile(shm_path) and os.path.getsize(shm_path) == nbytes:
                    storage = torch.UntypedStorage.from_file(shm_path, shared=True, nbytes=nbytes)
                    table = torch.empty(0, dtype=torch.bfloat16).set_(storage, 0, (total_rows, emb_dim))
                    return table, total_rows
                st = os.statvfs("/dev/shm")
                shm_free = st.f_bavail * st.f_frsize
                if shm_free > nbytes + 4 * (1024**3):
                    storage = torch.UntypedStorage.from_file(shm_path, shared=True, nbytes=nbytes)
                    table = torch.empty(0, dtype=torch.bfloat16).set_(storage, 0, (total_rows, emb_dim))
                    _populate(table)
                    with open(ready_path, "w") as rf:
                        rf.write(f"{total_rows} {emb_dim}\n")
                    return table, total_rows
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    # Fallback: private CPU tensor (pinned if requested)
    table = torch.empty((total_rows, emb_dim), dtype=torch.bfloat16, pin_memory=pin_ngram_table)
    _populate(table)
    return table, total_rows


def load_ple_only_from_hf(
    model: Qwen4ForCausalLM,
    model_dir: str | Path,
    *,
    pin_ngram_table: bool = True,
    shared_ple_shm: bool = True,
    num_workers: int = 8,
) -> int:
    """Load/attach only the frozen CPU PLE N-gram table & int64 buffers on any rank."""
    root = Path(model_dir)
    with open(root / "model.safetensors.index.json", encoding="utf-8") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]

    ngram_shards: dict[int, tuple[str, str]] = {}
    ple_buf_keys: dict[str, tuple[str, str]] = {}
    for key, fname in weight_map.items():
        if key.startswith("model.visual.") or key.startswith("mtp."):
            continue
        m = _SHARD_RE.match(key)
        if m:
            ngram_shards[int(m.group(2))] = (fname, key)
        elif ".ple.ple_embedding." in key:
            ple_buf_keys[key.rsplit(".", 1)[-1]] = (fname, key)

    ple_layers = [layer.ple for layer in model.model.language_model.layers if layer.ple is not None]
    if not ple_layers or not ngram_shards:
        return 0

    table, total_rows = _load_or_attach_shared_ple_table(
        root,
        ngram_shards,
        pin_ngram_table=pin_ngram_table,
        shared_ple_shm=shared_ple_shm,
        num_workers=num_workers,
    )
    buf_tensors: dict[str, torch.Tensor] = {}
    for buf_name, (fname, key) in ple_buf_keys.items():
        with safe_open(str(root / fname), framework="pt", device="cpu") as sf:
            buf_tensors[buf_name] = sf.get_tensor(key).to(torch.int64)

    for ple_layer in ple_layers:
        ple_emb = ple_layer.ple_embedding
        for buf_name, t in buf_tensors.items():
            if buf_name in ple_emb._buffers:
                ple_emb._buffers[buf_name] = t.clone()
        ple_emb.set_cpu_table(table)
    return total_rows


def load_qwen4_from_hf(
    model: Qwen4ForCausalLM,
    model_dir: str | Path,
    *,
    device: torch.device | str = "cuda",
    pin_ngram_table: bool = True,
    shared_ple_shm: bool = True,
    num_workers: int = 8,
) -> dict[str, int]:
    """Load HF safetensors directly into Qwen4ForCausalLM parameters + shared CPU PLE table."""
    root = Path(model_dir)
    idx_path = root / "model.safetensors.index.json"
    with open(idx_path, encoding="utf-8") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]

    param_map = dict(model.named_parameters())
    loaded_params: set[str] = set()
    file_to_keys: dict[str, list[str]] = {}

    for key, fname in weight_map.items():
        if key.startswith("model.visual.") or key.startswith("mtp."):
            continue
        if _SHARD_RE.match(key) or ".ple.ple_embedding." in key:
            continue
        if key in param_map:
            file_to_keys.setdefault(fname, []).append(key)

    dev = torch.device(device)
    for fname, keys in sorted(file_to_keys.items()):
        with safe_open(str(root / fname), framework="pt", device=str(dev)) as sf:
            for k in keys:
                p = param_map[k]
                t = sf.get_tensor(k)
                if t.dtype != p.dtype:
                    # Reject unexpected precision-losing downcasts (e.g. FP32 -> BF16)
                    if t.dtype == torch.float32 and p.dtype == torch.bfloat16:
                        raise ValueError(f"Precision-losing downcast for {k}: checkpoint={t.dtype} vs param={p.dtype}")
                    t = t.to(p.dtype)
                assert tuple(t.shape) == tuple(p.shape), f"Shape mismatch for {k}: {t.shape} vs {p.shape}"
                with torch.no_grad():
                    p.copy_(t)
                loaded_params.add(k)

    missing = set(param_map.keys()) - loaded_params
    if missing:
        raise RuntimeError(f"Missing {len(missing)} parameters when loading {model_dir}: {sorted(missing)[:10]}")

    ngram_rows = load_ple_only_from_hf(
        model,
        model_dir,
        pin_ngram_table=pin_ngram_table,
        shared_ple_shm=shared_ple_shm,
        num_workers=num_workers,
    )
    return {"loaded_params": len(loaded_params), "ngram_rows": ngram_rows}
