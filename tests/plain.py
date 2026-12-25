#!/usr/bin/env python3
"""One exclusive, warmed token-stream measurement. Input: JSON array of token ID arrays, warm-up first."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time


def gpu_device():
    counters = list(Path('/sys/class/drm').glob('card[0-9]*/device/mem_info_gtt_used'))
    if len(counters) != 1:
        raise RuntimeError(f'Expected one amdgpu GTT counter, found {len(counters)}')
    return counters[0].parent


def memory():
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    used = int((gpu_device() / 'mem_info_gtt_used').read_text())
    return available / 2**30, used / 2**30


def request(proc, ids, count):
    proc.stdin.write(f'GEN {count} temperature=0 spec=0 ' + ','.join(map(str, ids)) + '\n')
    proc.stdin.flush()
    tokens = []
    first = None
    for line in proc.stdout:
        fields = line.split()
        if line.startswith('T '):
            now = time.perf_counter()
            if first is None:
                first = now
            tokens.append(int(fields[1]))
        elif line.startswith('ERR '):
            raise RuntimeError(line.strip())
        elif line.startswith('DONE '):
            if not (int(fields[1]) == len(tokens) == count and int(fields[2]) == len(ids)
                    and fields[5] == 'length' and fields[6:8] == ['0', '0']):
                raise RuntimeError(f'not a full plain decode: {line}')
            free, gtt = memory()
            if free < 16 or gtt > 104:
                raise RuntimeError(f'outside memory reserve: {free=:.1f} {gtt=:.1f}')
            return dict(ids=ids, output=tokens, seconds=now-first, tps=(len(tokens)-1)/(now-first),
                        prefill_ms=float(fields[3]), decode_ms=float(fields[4]),
                        reused=int(fields[8]), free=free, gtt=gtt)
    raise RuntimeError('engine stopped during request')


def measure(a):
    prompts = json.loads(a.ids.read_text())
    if len(prompts) < 7 or a.tokens < 2:
        raise ValueError('need warm-up, six samples, and at least two generated tokens')
    cmd = [str(a.exe.resolve()), '--serve', '--pack', str(a.pack.resolve()), '--max-context', str(a.context)]
    if not a.native:
        cmd += ['--drafting', 'off', '--vision', 'off', '--kv', 'f16']
    env = dict(os.environ, HY4_RAM_HEADROOM_GB='16', HY4_EG_RANDOM='1', HY4_TIMING='1',
               HY4_LT_STORE=str(a.pack.resolve() / 'lt-picks.txt'))
    print(cmd, flush=True)
    rows = []
    with a.output.with_suffix('.log').open('w') as log, subprocess.Popen(
            cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as proc:
        try:
            for line in proc.stdout:
                print(line.rstrip(), file=log, flush=True)
                if line.startswith('INFO engine='):
                    print(line.rstrip(), flush=True)
                    if 'mtp=0' not in line or 'vram_slots=20992' not in line:
                        raise RuntimeError('draft or nonresident model')
                if line.startswith('READY '):
                    if int(line.split()[1]) != a.context:
                        raise RuntimeError('wrong context')
                    break
            else:
                raise RuntimeError('engine not ready: ' + a.output.with_suffix('.log').read_text()[-600:])
            for i, ids in enumerate(prompts):
                row = request(proc, ids, a.tokens)
                print(i, 'warm' if not i else 'timed', round(row['tps'], 3), row['output'][:6], flush=True)
                rows.append(row)
        finally:
            if proc.poll() is None:
                proc.stdin.write('QUIT\n')
                proc.stdin.flush()
                proc.wait()
        if proc.returncode:
            raise RuntimeError(f'engine failed: {proc.returncode}')
    digest = hashlib.sha256(a.exe.read_bytes()).hexdigest()
    a.output.write_text(json.dumps(dict(command=cmd, sha256=digest, rows=rows)) + '\n')
    print('median', statistics.median(r['tps'] for r in rows[1:]), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for arg in ('exe', 'pack', 'ids', 'output'):
        ap.add_argument(arg, type=Path)
    ap.add_argument('--native', action='store_true')
    ap.add_argument('--tokens', type=int, default=64)
    ap.add_argument('--context', type=int, default=524288)
    args = ap.parse_args()
    with open('/var/tmp/halo-gpu.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        available, used = memory()
        if available < 115 or used > 4:
            raise SystemExit(f'GPU not free: {available=:.1f} {used=:.1f}')
        measure(args)
