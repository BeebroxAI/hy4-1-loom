#!/usr/bin/env bash
# Fetch the weights and the HTTP server, index them and write the serving config. Safe to run again.
# Usage: ./setup.sh [MODEL_DIR]   (default ~/models/Hy4.1-Flash-Maya-L; needs about 160 GB free on an SSD)
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$PWD
M=$(realpath -m "${1:-$HOME/models/Hy4.1-Flash-Maya-L}"); MAYA=$ROOT/build/project-maya
mkdir -p "$M/dfly21" build
get() { # url dest sha256
    [ -f "$2" ] && { echo "have $2"; return; }
    curl -fL --retry 10 --retry-delay 5 -C - -o "$2.part" "$1"
    echo "$3  $2.part" | sha256sum -c - && mv "$2.part" "$2"
}
G=https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF/resolve/df77c58b2862a40437eb44c5d172c92ec2051ce7/Maya-L
# The last shard of Tencent's BF16 release holds the DFly2.1 drafter.
D=https://huggingface.co/tencent/Hy4.1-flash/resolve/e08355106a4203e212bc512c809912a28d2509ff
get $G/Hy4.1-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf "$M/Hy4.1-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf" d5ba87e833d55151d1281e9ad7952263551362dfbeb1c456395b0d91f087cccb
get $G/Hy4.1-Flash-Maya-L-IQ4_XS-00002-of-00002.gguf "$M/Hy4.1-Flash-Maya-L-IQ4_XS-00002-of-00002.gguf" c05b98537a3753f2084b158a028435f0df41edf52452a21344790a17868def88
get $D/model-00132-of-00132.safetensors "$M/dfly21/model.safetensors" 0017e72ef2670e5b4ac205c8d5538b6ee4c6bd1ae5e94fc5c83c0fb61197e172
[ -d "$MAYA" ] || git clone --depth 1 --branch v1.1.81 https://github.com/mw00/project-maya.git "$MAYA"
[ -d build/venv ] || python3 -m venv build/venv
build/venv/bin/pip install -q numpy jinja2 regex psutil pillow jsonschema requests PyYAML 'tokenizers==0.23.3'
build/venv/bin/python "$MAYA/tools/hy4/pack_gguf.py" --model "$M" --out "$M/hy4-1-loom" --mmproj none --mtp none --drafter none
sed -e "s#@ROOT@#$ROOT#g" -e "s#@MODEL@#$M#g" deploy/config.json.in > build/config.json
echo "Ready. Build with 'make -C native -j3', then run ./serve.sh"
