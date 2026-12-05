"""Crash-safe FSDP checkpoint writes and verification (local filesystems).

1. Each file is written atomically: <file>.tmp -> flush -> fsync -> os.replace -> fsync(dir).
2. Each rank writes done_rank_<r>.json (the sizes of its model/optim/extra shards) after its
   shards; all ranks then barrier before rank 0 saves the HF config.
3. The trainer writes data.pt and trainer_state.pt, runs verify_global_step(), and only then
   writes latest_ckpt_global_step.txt (atomically, last).
4. verify_global_step() checks every rank's model/optim/extra file: present, no .tmp left over,
   size equal to the size the rank recorded after fsync, and a complete torch zip archive.
Cloud paths keep the original io.open_file path.
"""

import json
import os
import zipfile
from contextlib import contextmanager

import torch


def _fsync_dir(d: str) -> None:
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def atomic_open(path: str, mode: str = "wb"):
    tmp = path + ".tmp"
    with open(tmp, mode) as f:
        yield f
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(os.path.dirname(os.path.abspath(path)))


def atomic_torch_save(obj, path: str) -> int:
    with atomic_open(path, "wb") as f:
        torch.save(obj, f)
    return os.path.getsize(path)


def atomic_write_text(path: str, text: str) -> None:
    with atomic_open(path, "w") as f:
        f.write(text)


def rank_files(ckpt_dir: str, world_size: int, rank: int) -> dict:
    return {k: os.path.join(ckpt_dir, f"{k}_world_size_{world_size}_rank_{rank}.pt") for k in ("model", "optim", "extra_state")}


def write_rank_done(ckpt_dir: str, world_size: int, rank: int, sizes: dict) -> None:
    atomic_write_text(os.path.join(ckpt_dir, f"done_rank_{rank}.json"),
                      json.dumps({"rank": rank, "world_size": world_size, "sizes": sizes}))


def verify_model_dir(ckpt_dir: str) -> dict:
    """Verify one model's (policy/critic) FSDP save dir. Raises RuntimeError listing every problem."""
    errs, ranks = [], {}
    fc = os.path.join(ckpt_dir, "fsdp_config.json")
    if not os.path.isfile(fc):
        raise RuntimeError(f"ckpt verify {ckpt_dir}: fsdp_config.json missing")
    ws = int(json.load(open(fc))["world_size"])
    for r in range(ws):
        done = os.path.join(ckpt_dir, f"done_rank_{r}.json")
        if not os.path.isfile(done):
            errs.append(f"rank {r}: done_rank_{r}.json missing")
            continue
        rec = json.load(open(done))["sizes"]
        for k, p in rank_files(ckpt_dir, ws, r).items():
            if os.path.exists(p + ".tmp"):
                errs.append(f"rank {r}: leftover {os.path.basename(p)}.tmp")
            if not os.path.isfile(p):
                errs.append(f"rank {r}: {os.path.basename(p)} missing")
                continue
            sz = os.path.getsize(p)
            if sz != rec.get(k) or sz == 0:
                errs.append(f"rank {r}: {os.path.basename(p)} size {sz} != recorded {rec.get(k)}")
                continue
            try:
                with zipfile.ZipFile(p) as z:  # central directory is at EOF: a truncated file fails here
                    if not z.namelist():
                        errs.append(f"rank {r}: {os.path.basename(p)} empty archive")
            except zipfile.BadZipFile as e:
                errs.append(f"rank {r}: {os.path.basename(p)} not a complete torch archive ({e})")
        ranks[r] = rec
    if not os.path.isfile(os.path.join(ckpt_dir, "huggingface", "config.json")):
        errs.append("huggingface/config.json missing")
    if errs:
        raise RuntimeError(f"ckpt verify FAILED {ckpt_dir}: " + "; ".join(errs))
    return {"world_size": ws, "ranks": ranks}


def verify_global_step(global_step_folder: str, models=("policy",)) -> dict:
    out = {}
    for m in models:
        out[m] = verify_model_dir(os.path.join(global_step_folder, m))
    for f in ("data.pt", "trainer_state.pt"):
        p = os.path.join(global_step_folder, f)
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            raise RuntimeError(f"ckpt verify FAILED {global_step_folder}: {f} missing/empty")
        with zipfile.ZipFile(p):
            pass
    return out
