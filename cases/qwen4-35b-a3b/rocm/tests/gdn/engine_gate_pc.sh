#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -e
# Run inside an image with the in-tree ROCm BI GDN path; the model is mounted at /model, outputs go to $OUT.
cd "$(dirname "$0")"
OUT=${OUT:-/work/out}; mkdir -p $OUT
export PYTHONPATH="$PWD" VLLM_BI_ALLOW_UNSUPPORTED=1 VLLM_BATCH_INVARIANT=1 VLLM_ROCM_USE_AITER=0 HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=/work/vllm_cache
rm -rf /work/dump_r /work/dump_p
python3 engine_gate.py run /work/dump_r 512 --phase2 > $OUT/engine_run_r.log 2>&1
python3 engine_gate.py replay /work/dump_r $OUT/engine_g2_r.json 2>&1 | tail -2
python3 engine_gate.py run /work/dump_p 512 --phase2 --prefix-cache > $OUT/engine_run_p.log 2>&1
python3 engine_gate.py xcmp /work/dump_r /work/dump_p $OUT/engine_g2_pc.json 2>&1 | tail -2
