#!/usr/bin/env bash
# Fetch the weights and the HTTP server, index them and write the serving config. Safe to run again.
# Usage: ./setup.sh [MODEL_DIR]   (default ~/models/Hy4-Flash-Maya-L; needs about 160 GB free on an SSD)
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$PWD
M=$(realpath -m "${1:-$HOME/models/Hy4-Flash-Maya-L}"); B=$ROOT/build/dfly2-b6; MAYA=$ROOT/build/project-maya
mkdir -p "$M" "$B"
get() { # url dest sha256
    [ -f "$2" ] && { echo "have $2"; return; }
    curl -fL --retry 10 --retry-delay 5 -C - -o "$2.part" "$1"
    echo "$3  $2.part" | sha256sum -c - && mv "$2.part" "$2"
}
G=https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF/resolve/01d530efc9a6520541bf3f31e902cfe6b833f170/Maya-L
D=https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6/resolve/91d837cf0f63738415139af749ae3e6b5dc7f3b6
get $G/Hy4-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf "$M/Hy4-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf" 5f47ce10c0cb6186ec34036cd5eae47b662b780933abca9f1db0db2770799c17
get $G/Hy4-Flash-Maya-L-IQ4_XS-00002-of-00002.gguf "$M/Hy4-Flash-Maya-L-IQ4_XS-00002-of-00002.gguf" 5819578b52eb1cda0945a716e0575331406d976b6eebc74db8544b3d478ad244
get $D/model.safetensors "$B/model.safetensors" a855de92d19165af9ac4acef3b67302b9d9307c764edb9bf675ba3860e6beb84
[ -d "$MAYA" ] || git clone --depth 1 --branch v1.1.81 https://github.com/mw00/project-maya.git "$MAYA"
[ -d build/venv ] || python3 -m venv build/venv
build/venv/bin/pip install -q numpy jinja2 regex psutil pillow jsonschema requests PyYAML 'tokenizers==0.23.3'
build/venv/bin/python "$MAYA/tools/hy4/pack_gguf.py" --model "$M" --out "$M/hy4-1-loom" --mmproj none --mtp none --drafter none
python3 tools/prepare_dfly2_b6.py "$B"
sed -e "s#@ROOT@#$ROOT#g" -e "s#@PACK@#$M/hy4-1-loom#g" deploy/config.json.in > build/config.json
echo "Ready. Build with 'make -C native -j3', then run ./serve.sh"
