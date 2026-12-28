#!/usr/bin/env bash
# OpenAI-compatible API on http://127.0.0.1:8733 (Project Maya's server in front of the native engine).
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$PWD
# Kernels used in production. Any of them can be set to 0 before starting.
for flag in SWA_WMMA SPARSE_FUSED Q5_SUMS Q8_U18 IX_T2 SPARSE_WMMA SWA_SP PREFILL_V2 DRAFT_VOCAB; do
    name=HY4_NATIVE_$flag
    export "$name=${!name:-1}"
done
export HY4_NATIVE_EXPERT_JOB="${HY4_NATIVE_EXPERT_JOB:-512}"
export HY4_NATIVE_IX_SCREEN="${HY4_NATIVE_IX_SCREEN:-65536}"
# Memory kept free for the system. The 512K context does not fit with the built-in 16 GiB.
export HY4_SYS_RESERVE_GIB="${HY4_SYS_RESERVE_GIB:-10}"
cd build/project-maya
exec "$ROOT/build/venv/bin/python" serve/server.py --engine maya --config "$ROOT/build/config.json" --port "${PORT:-8733}"
