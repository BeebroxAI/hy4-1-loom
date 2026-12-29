#!/usr/bin/env python3
"""Paired native stream test: exact IDs, stop reason, acceptance and decode rates."""
import argparse
import fcntl
import json
from pathlib import Path
import statistics
import struct
import tempfile
import subprocess
import sys
import time

from plain import memory


def generate(proc, ids, n, mode, options='temperature=0', pictures=None):
    head = 'GENI' if pictures else 'GEN'
    file = f'{pictures} ' if pictures else ''
    proc.stdin.write(f'{head} {n} {options} spec={mode} {file}' + ','.join(map(str, ids)) + '\n')
    proc.stdin.flush()
    tokens = []
    start = end = None
    for line in proc.stdout:
        fields = line.split()
        if line.startswith('T '):
            end = time.perf_counter()
            if start is None:
                start = end
            tokens.append(int(fields[1]))
        elif line.startswith('DONE '):
            accepted, offered = map(int, fields[6:8])
            reason = 'length' if len(tokens) == n else 'stop'
            assert len(tokens) == int(fields[1]) <= n and int(fields[2]) == len(ids)
            assert fields[5] == reason and 120025 not in tokens and 0 <= accepted <= offered
            assert mode != '0' or offered == 0
            free, gtt = memory()
            assert free >= 16 and gtt <= 104, (free, gtt)
            rate = (len(tokens)-1)/(end-start) if len(tokens)>1 else None
            return dict(mode=mode, output=tokens, reason=reason, tps=rate, kept=accepted,
                        offered=offered, free=free, gtt=gtt, decode_ms=float(fields[4]),
                        reused=int(fields[8]), prefill_ms=float(fields[3]))
        else:
            raise RuntimeError(line.strip())
    raise RuntimeError('engine stopped during request')


def sampled(proc, prompt, baseline):
    options = ('temperature=1.1 top_k=48 top_p=0.93 min_p=0.02 penalty_last_n=17 '
               'penalty_repeat=1.05 penalty_freq=0.15 penalty_present=0.12')
    plain = generate(proc, prompt, 32, '0', options+' seed=43')
    draft = generate(proc, prompt, 32, '1', options+' seed=43')
    assert draft['output'] == plain['output'] and draft['offered'] > draft['kept']
    assert generate(proc, prompt, 16, '1', options+' seed=99')['output'] != plain['output'][:16]
    for opts in ('temperature=1 top_k=1', 'temperature=1 top_k=0 min_p=1'):
        assert generate(proc, prompt, 5, '1', opts)['output'] == baseline[:5]
    penalty = 'temperature=0 penalty_last_n=-1 penalty_present=3.0'
    assert generate(proc, prompt, 12, '0', penalty)['output'] == generate(proc, prompt, 12, '1', penalty)['output']
    print('sampled parity', len(plain['output']), 'kept/offered', draft['kept'], draft['offered'],
          'plain/B6 tok/s', round(plain['tps'], 2), round(draft['tps'], 2), flush=True)


def image_cases(proc, prompt):
    # Two pictures, including a one-block image, with the transition inside a prefill tile.
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/'pics'
        ids = [120118, 120120, 120120, 120119, 120118] + [120120]*8 + [120119] + prompt
        raw = (struct.pack('<4siqii', b'MMI1', 2, 1, 32, 32) + bytes([255,0,0])*1024
               + struct.pack('<qii', 5, 96, 64) + bytes([0,0,255])*6144)
        for data, tokens in [(raw[:-1], ids), (raw, ids[1:]), (raw, ids+[120120]),
                             (raw[:16]+struct.pack('<i', 31)+raw[20:], ids)]:
            file.write_bytes(data)
            proc.stdin.write(f'GENI 1 temperature=0 spec=1 {file} ' + ','.join(map(str, tokens)) + '\n')
            proc.stdin.flush()
            assert proc.stdout.readline().startswith('ERR invalid MMI1')
        file.write_bytes(raw)
        opts = 'temperature=0.7 seed=37 top_k=24'
        a = generate(proc, ids, 12, '0', opts, file)
        b = generate(proc, ids, 12, '1', opts, file)
        assert a['output'] and a['output'] == b['output']
        print('multi-image sampled parity', len(a['output']), flush=True)
        assert b['reused'] >= 14
        file.write_bytes(raw[:24] + bytes([0,255,0])*1024 + raw[24+3072:])
        changed = generate(proc, ids, 1, '1', opts, file)
        assert changed['reused'] == 1  # image start marker only, never the first pixel row
        # A question change after the second image leaves 14 shared tokens,
        # cutting a four-token indexer group just after the image end marker.
        follow = generate(proc, ids[:14]+[299,300], 2, '1', opts, file)
        assert follow['reused'] == 14


def prefill_cases(proc, prompts, dump, document=None):
    # SCORE never reads the prefix cache. Compare complete logit rows, not
    # just top-1, across the short-context switch and both tile remainders.
    if document:
        # Alternate order, bracketing the wide and 16-row runs with
        # controls. The 128 switch, final partial tiles and sparse selection
        # all need separate coverage. Warm both plans before taking samples.
        lengths = (1152, 64, 128, 383, 384, 511, 512, 640, 1024, 1152, 2305, 3072)
        times = {16: [], 256: [], 512: [], 1024: []}
    else:
        lengths = (128,129,130,131,132,136,143)
        times = {8: [], 16: []}
    with dump.open('rb') as logits:
        for j, length in enumerate(lengths):
            ids = document[:length] if document else [t for row in prompts[j:]+prompts[:j] for t in row['ids']][:length]
            assert len(ids) == length
            expected = None
            widths = list(times)
            if not j%2: widths.reverse()
            for width in [*widths,widths[0]]:
                proc.stdin.write(f'SCORE {width} '+','.join(map(str,ids))+' 1\n')
                proc.stdin.flush()
                line = proc.stdout.readline()
                assert line.startswith('SCORED 1 '), line
                row = logits.read(120832*4)
                assert len(row) == 120832*4 and (expected is None or row == expected), (length,width)
                expected = row
                rate = len(ids)*1000/float(line.split()[2])
                if j: times[width].append(rate)
                if document: print('Cold width',width,'length',length,'tok/s',round(rate,2),flush=True)
            if document and j and length in (383,384,511,512,640,1152,3072):
                # Exercise the last slot of a wide tile, including sparse B6 picks.
                # Replay all but the final token and compare to greedy output.
                generate(proc,[299],1,'0')
                first = generate(proc,ids,16,'1')
                assert first['reused'] == 0
                replay = generate(proc,ids,16,'0')
                assert replay['reused'] == length-1 and first['output'] == replay['output']
    print('cold prefill exact', {k: round(statistics.median(v),2) for k,v in times.items()},flush=True)
    return times


def wide_cases(proc, document, dump):
    # The first 2,048 tokens precede sparse selection. Use enough input
    # for real 2K and 4K expert tiles, including the final B6 anchor.
    with dump.open('rb') as logits:
        logits.seek(0, 2)
        for length,widths in [(4096,(1024,2048)),(6144,(4096,2048,1024)),(6145,(1024,4096))]:
            ids = document[:length]
            assert len(ids)==length
            expected = None
            for width in widths:
                proc.stdin.write(f'SCORE {width} '+','.join(map(str,ids))+' 1\n')
                proc.stdin.flush()
                line = proc.stdout.readline()
                assert line.startswith('SCORED 1 '), line
                row = logits.read(120832*4)
                assert len(row)==120832*4 and (expected is None or row==expected), (length,width)
                expected = row
                print('Slab',length,width,round(length*1000/float(line.split()[2]),2),flush=True)
            if length==6144:
                generate(proc,[299],1,'0')
                first = generate(proc,ids,12,'1')
                replay = generate(proc,ids,12,'0')
                assert first['reused']==0 and replay['reused']==length-1 and first['output']==replay['output']


def run(args):
    rows = json.loads(args.control.read_text())['rows']
    depth = args.depth or (5 if args.b6 else 7)
    drafter = ['--dfly2-b6', args.b6] if args.b6 else ['--dfly21', args.dfly21]
    command = [args.exe, '--serve', '--pack', args.pack, '--max-context', '524288',
               *drafter, '--draft', str(depth), '--draft-floor', str(args.floor)]
    if args.vision:
        command.append('--vision')
    if args.prefill_ab:
        dump = args.output.with_suffix('.logits')
        command.extend(['--logits',dump])
    if args.prefix_floor is not None:
        command.extend(['--prefix-floor', str(args.prefix_floor)])
    results = []
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            info = proc.stdout.readline()
            if args.vision:
                assert proc.stdout.readline().startswith('INFO vision=hy4 ')
            assert 'dfly2=1' in info and f'draft={depth}' in info and proc.stdout.readline().startswith('READY 524288 '), info
            if args.b6:
                assert 'b6=1' in info
            for invalid in ['GEN 3 temperature=0 spec=bad 1', 'GEN 3 temperature=-1 spec=1 1',
                            'GEN 3 temperature=nan spec=1 1', 'GEN 3 top_p=1.2 spec=1 1',
                            'GEN 3 temperature=1 seed=-1 spec=1 1', 'GEN 3 penalty_repeat=0 spec=1 1',
                            'GEN 524288 temperature=0 spec=1 1', 'GEN 1 temperature=0 spec=1 -1']:
                proc.stdin.write(invalid+'\n')
                proc.stdin.flush()
                assert proc.stdout.readline().startswith('ERR ')
            # STOP can share a pipe read with GEN, or arrive once the first
            # verified token has been sent. Neither may leak to the next turn.
            request = 'GEN 64 temperature=0 spec=1 ' + ','.join(map(str,rows[0]['ids'])) + '\n'
            for queued in (True, False):
                proc.stdin.write(request + ('STOP\n' if queued else ''))
                proc.stdin.flush()
                if not queued:
                    assert proc.stdout.readline().startswith('T ')
                    proc.stdin.write('STOP\n')
                    proc.stdin.flush()
                for line in proc.stdout:
                    if not line.startswith('T '):
                        assert line.startswith('DONE ') and line.split()[5] == 'cancel', line
                        break
            sampled(proc, rows[0]['ids'], rows[0]['output'])
            if args.vision:
                image_cases(proc, rows[0]['ids'])
            if args.prefill_ab:
                document = None
                if args.prefill_doc:
                    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native'))
                    from chat import Chat
                    text = args.prefill_doc.read_text()
                    document = Chat(args.pack).encode([dict(role='user',content=text if args.prefill_wide else text[:18000])])
                times = prefill_cases(proc,rows,dump,document)
                args.output.with_suffix('.prefill.json').write_text(json.dumps(times))
                if args.prefill_wide:
                    wide_cases(proc,document,dump)
                dump.unlink()
            for i, baseline in enumerate(rows):
                modes = ['1'] if args.measure_only else ['0', '1', 'lookup', 'auto']
                sample = {}
                start = i % len(modes)
                for mode in modes[start:] + modes[:start]:
                    result = generate(proc, baseline['ids'], len(baseline['output']), mode)
                    assert result['output'] == baseline['output'], (i,mode,result['output'],baseline['output'])
                    sample[mode] = result
                results.append(sample)
                print('matched', i, {m: (round(r['tps'],3),r['kept'],r['offered']) for m,r in sample.items()},flush=True)
            for m in modes:
                runs = [r[m] for r in results[1:]]
                print('mode',m,'median',statistics.median(r['tps'] for r in runs),
                      'kept',sum(r['kept'] for r in runs),'offered',sum(r['offered'] for r in runs),flush=True)
            assert sum(r['1']['kept'] for r in results)>0
            assert any(r['1']['kept'] < r['1']['offered'] for r in results)
            if not args.measure_only:
                prompt = rows[0]['ids']
                for n in range(1,depth+3):
                    r = generate(proc,prompt,n,'1')
                    assert r['output'] == rows[0]['output'][:n]
                # Cross the short, sliding and sparse boundaries mid-window.
                for size in (126,510,2046):
                    ids = [299]*(size-len(prompt))+prompt
                    ref = generate(proc,ids,16,'0')
                    test = generate(proc,ids,16,'1')
                    assert ref['output'] == test['output'] and ref['reason'] == test['reason']
                    print('boundary',size,len(test['output']),test['kept'],test['offered'],flush=True)
                sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native'))
                from chat import Chat
                chat = Chat(args.pack)
                for text in ['Reply with just the word OK.',
                             'Copy exactly and nothing else: alpha beta gamma delta one two three four five six seven eight nine ten']:
                    ids = chat.encode([dict(role='user',content=text)])
                    ref = generate(proc,ids,48,'0')
                    for mode in ('lookup','1','auto'):
                        r = generate(proc,ids,48,mode)
                        assert ref['output'] == r['output'] and ref['reason'] == r['reason']
                        print('edge',mode,len(r['output']),r['reason'],r['kept'],r['offered'],flush=True)
                        if text.startswith('Reply'):
                            assert r['reason']=='stop'
                        elif mode=='lookup':
                            assert r['kept']>0
        finally:
            if proc.poll() is None:
                proc.stdin.write('QUIT\n')
                proc.stdin.flush()
                proc.wait()
        assert proc.returncode == 0
    args.output.write_text(json.dumps(results)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('exe','pack','control','output'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--floor',type=float,default=0.6)
    parser.add_argument('--prefix-floor', type=float)
    drafter = parser.add_mutually_exclusive_group(required=True)
    drafter.add_argument('--dfly21', type=Path, help="directory with Hy4.1-flash's DFly2.1 shard as model.safetensors")
    drafter.add_argument('--b6', type=Path, help='prepared AngelSlim DFly2-B6 pack')
    parser.add_argument('--depth', type=int, choices=range(1,8))
    parser.add_argument('--vision', action='store_true')
    parser.add_argument('--prefill-ab', action='store_true', help='check and time cold 8/16-wide prompt tiles')
    parser.add_argument('--prefill-doc', type=Path, help='with --prefill-ab, compare 16/256/512/1024 on a real document')
    parser.add_argument('--prefill-wide', action='store_true', help='include real 2K/4K sparse tiles in document parity')
    parser.add_argument('--measure-only', action='store_true', help='time spec=1 against recorded plain outputs')
    args = parser.parse_args()
    with open('/var/tmp/halo-gpu.lock','a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
