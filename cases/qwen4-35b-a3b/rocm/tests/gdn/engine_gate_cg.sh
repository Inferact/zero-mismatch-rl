#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -e
# Run inside an image with the in-tree ROCm BI GDN path; the model is mounted at /model, outputs go to $OUT.
cd "$(dirname "$0")"
OUT=${OUT:-/work/out}; mkdir -p $OUT
export PYTHONPATH="$PWD" VLLM_BI_ALLOW_UNSUPPORTED=1 VLLM_BATCH_INVARIANT=1 VLLM_ROCM_USE_AITER=0 HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=/work/vllm_cache
export VLLM_ENABLE_V1_MULTIPROCESSING=0 GDN_BI_RECORD_RING=40000 GDN_BI_GATE_CG=${CG:-FULL_AND_PIECEWISE}
rm -rf /work/dump_g
python3 engine_gate.py run /work/dump_g 512 --compiled > $OUT/engine_run_g.log 2>&1
python3 engine_gate.py replay /work/dump_g $OUT/engine_g2_graph.json 2>&1 | tail -2
