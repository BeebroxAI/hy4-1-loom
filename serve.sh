#!/usr/bin/env bash
# OpenAI-compatible API on http://127.0.0.1:8733 (Project Maya's server in front of the native engine).
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$PWD
cd build/project-maya
exec "$ROOT/build/venv/bin/python" serve/server.py --engine maya --config "$ROOT/build/config.json" --port "${PORT:-8733}"
