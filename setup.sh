#!/usr/bin/env bash
# Fetch the weights and the HTTP server, index them and write the serving config. Safe to run again.
# Usage: ./setup.sh [MODEL_DIR]   (default ~/models/Hy4.1-Flash-Maya-L; needs about 160 GB free on an SSD)
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$PWD
M=$(realpath -m "${1:-$HOME/models/Hy4.1-Flash-Maya-L}"); B=$ROOT/build/dfly2-b6; MAYA=$ROOT/build/project-maya
mkdir -p "$M" "$B"
get() { # url dest sha256
    [ -f "$2" ] && { echo "have $2"; return; }
    curl -fL --retry 10 --retry-delay 5 -C - -o "$2.part" "$1"
    echo "$3  $2.part" | sha256sum -c - && mv "$2.part" "$2"
}
G=https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF/resolve/df77c58b2862a40437eb44c5d172c92ec2051ce7/Maya-L
# Trained for Hy4-flash; on Hy4.1-flash it is faster on prose than the model's own DFly2.1 drafter (see README).
D=https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6/resolve/91d837cf0f63738415139af749ae3e6b5dc7f3b6
get $G/Hy4.1-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf "$M/Hy4.1-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf" d5ba87e833d55151d1281e9ad7952263551362dfbeb1c456395b0d91f087cccb
get $G/Hy4.1-Flash-Maya-L-IQ4_XS-00002-of-00002.gguf "$M/Hy4.1-Flash-Maya-L-IQ4_XS-00002-of-00002.gguf" c05b98537a3753f2084b158a028435f0df41edf52452a21344790a17868def88
get ${G%/Maya-L}/vision/mmproj-Hy4.1-Flash.gguf "$M/mmproj-Hy4.1-Flash.gguf" 5fc9852580978978cff90a49485b3ad0d8d4daf6c8970114bcedc4e694895d44
get $D/model.safetensors "$B/model.safetensors" a855de92d19165af9ac4acef3b67302b9d9307c764edb9bf675ba3860e6beb84
[ -d "$MAYA" ] || git clone --depth 1 --branch v1.1.81 https://github.com/mw00/project-maya.git "$MAYA"
[ -d build/venv ] || python3 -m venv build/venv
build/venv/bin/pip install -q numpy jinja2 regex psutil pillow jsonschema requests PyYAML 'tokenizers==0.23.3'
build/venv/bin/python "$MAYA/tools/hy4/pack_gguf.py" --model "$M" --out "$M/hy4-1-loom" --mmproj "$M/mmproj-Hy4.1-Flash.gguf" --mtp none --drafter none
python3 tools/prepare_dfly2_b6.py "$B"
sed -e "s#@ROOT@#$ROOT#g" -e "s#@MODEL@#$M#g" deploy/config.json.in > build/config.json
echo "Ready. Build with 'make -C native -j3', then run ./serve.sh"
