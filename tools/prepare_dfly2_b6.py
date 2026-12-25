#!/usr/bin/env python3
"""Write the index files (hy4.txt, tensors.txt) the engine needs next to AngelSlim's DFly2-B6 weights.

Usage: prepare_dfly2_b6.py DIR, where DIR holds model.safetensors from AngelSlim/Hy4-flash-DFly2-B6.
Reads only the safetensors header; fetch_weights.sh checks the file's sha256."""
import json
from pathlib import Path
import struct
import sys

REVISION = '91d837cf0f63738415139af749ae3e6b5dc7f3b6'
SHA256 = 'a855de92d19165af9ac4acef3b67302b9d9307c764edb9bf675ba3860e6beb84'
PARAMS = '''n_embd 3072
n_vocab 120832
dfly_layers 3
dfly_heads 32
dfly_targets 33,37,41
dfly_mask 120009
dfly_tokens 5
n_expert 128
n_expert_used 3
n_ff_exp 1536
n_expert_shared 1
n_expert_latent 1536
ix_top_k 2048
q_lora 1024
kv_lora 512
rope_dim 64
rope_base 10000000.0
eos 120025
'''


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1]).resolve()
    with open(root / 'model.safetensors', 'rb') as f:
        size, = struct.unpack('<Q', f.read(8))
        header = json.loads(f.read(size))
    header.pop('__metadata__', None)
    rows = ['file 0 model.safetensors']
    for name, t in sorted(header.items(), key=lambda x: x[1]['data_offsets'][0]):
        begin, end = t['data_offsets']
        shape = ' '.join(map(str, reversed(t['shape'])))
        rows.append(f"t {name} {t['dtype']} 0 {8 + size + begin} {end - begin} {shape}")
    (root / 'tensors.txt').write_text('\n'.join(rows) + '\n')
    (root / 'hy4.txt').write_text(f'arch hy4_angelspec_draft\nmodel_dir {root}\nsource AngelSlim/Hy4-flash-DFly2-B6\n'
                                  f'revision {REVISION}\nsha256 {SHA256}\n{PARAMS}')


if __name__ == '__main__':
    main()
