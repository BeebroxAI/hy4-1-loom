#!/usr/bin/env bash
# OpenAI-compatible API on http://127.0.0.1:8733 (Project Maya's server in front of the native engine).
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$PWD
# Faster prefill attention (SWA WMMA + fused sparse MLA). Set to 0 to restore exact baseline rounding.
export HY4_NATIVE_SWA_WMMA="${HY4_NATIVE_SWA_WMMA:-1}"
export HY4_NATIVE_SPARSE_FUSED="${HY4_NATIVE_SPARSE_FUSED:-1}"
cd build/project-maya
exec "$ROOT/build/venv/bin/python" serve/server.py --engine maya --config "$ROOT/build/config.json" --port "${PORT:-8733}"
