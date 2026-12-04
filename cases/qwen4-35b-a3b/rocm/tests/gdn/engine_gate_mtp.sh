#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -e
# Run inside an image with the in-tree ROCm BI GDN path; the model is mounted at /model, outputs go to $OUT.
cd "$(dirname "$0")"
OUT=${OUT:-/work/out}; mkdir -p $OUT
export PYTHONPATH="$PWD" VLLM_BI_ALLOW_UNSUPPORTED=1 VLLM_BATCH_INVARIANT=1 VLLM_ROCM_USE_AITER=0 HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=/work/vllm_cache
D=/work/dumpmtp_${TAG:-a}; rm -rf $D
python3 engine_gate_mtp.py run $D ${MAXB:-512} ${K:-3} $FLAGS 2>&1 | grep -vE "queue-intercept|^\s*$" > $OUT/engine_mtp_run_${TAG:-a}.log; grep -E "Error|error|gen |dumped|Batch-invariant GDN" $OUT/engine_mtp_run_${TAG:-a}.log | grep -v Warning | head -40
python3 engine_gate_mtp.py replay $D $OUT/engine_mtp_${TAG:-a}.json 2>&1 | tail -5
