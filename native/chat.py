#!/usr/bin/env python3
"""Text chat on the standalone native decoder. Requires tokenizers and Jinja2."""
import argparse
import codecs
import json
from pathlib import Path
import subprocess
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import AddedToken, Regex, Tokenizer, models, pre_tokenizers


def reject(message):
    raise ValueError(message)


class Chat:
    def __init__(self, pack):
        root = Path(pack) / 'tokenizer'
        cfg = json.loads((root / 'tokenizer.json').read_text())
        if cfg['pre'] != 'hy_v4':
            raise ValueError('expected hy_v4 byte BPE')
        vocab = json.loads((root / 'vocab.json').read_text())
        types = json.loads((root / 'token_type.json').read_text())
        merges = [tuple(line.split()) for line in (root / 'merges.txt').read_text().splitlines()]
        self.tokenizer = Tokenizer(models.BPE(vocab, merges))
        self.tokenizer.add_special_tokens([AddedToken(s, normalized=False, special=True)
                                           for s, i in vocab.items() if types[i] in (3, 4)])
        # Three successive isolated splits; digit and CJK runs cannot merge with a word.
        patterns = [r'\p{N}{1,3}', r'[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+',
                    r'''[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+''']
        self.tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            *(pre_tokenizers.Split(Regex(p), 'isolated') for p in patterns),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
        env.globals['raise_exception'] = reject
        env.filters['tojson'] = lambda v, **kwargs: json.dumps(v, ensure_ascii=False, **kwargs)
        self.template = env.from_string((root / 'chat_template.jinja').read_text())
        direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        unmap = {chr(i): i for i in direct}
        unmap.update({chr(256 + j): i for j, i in enumerate(i for i in range(256) if i not in direct)})
        self.pieces = {i: (cfg['aliases'].get(str(i), text).encode() if types[i] in (3, 4) else
                           bytes(unmap[c] for c in text)) for text, i in vocab.items()}

    def encode(self, messages, effort='no_think', tools=None):
        text = self.template.render(messages=messages, tools=tools, add_generation_prompt=True,
                                    reasoning_effort=effort)
        return self.tokenizer.encode(text, add_special_tokens=False).ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pack', type=Path)
    parser.add_argument('prompt', help='user text, or - for a JSON array of messages on stdin')
    parser.add_argument('--reasoning', choices=('no_think', 'high', 'max'), default='no_think')
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--context', type=int, default=524288)
    parser.add_argument('--spec', choices=('0', '1', 'lookup', 'auto'), default='0',
                        help='plain, drafter, suffix lookup, or suffix first then drafter')
    drafter = parser.add_mutually_exclusive_group()
    drafter.add_argument('--dfly21', type=Path, help="directory with Hy4.1-flash's DFly2.1 shard as model.safetensors")
    drafter.add_argument('--dfly2-b6', type=Path, help='prepared AngelSlim B6 directory for Hy4-flash')
    parser.add_argument('--draft', type=int, choices=range(1, 8), help='up to 7 (B6: 5)')
    parser.add_argument('--draft-floor', type=float, default=0.6)
    parser.add_argument('--prefix-floor', type=float, default=0, help='minimum cumulative confidence of the draft prefix')
    parser.add_argument('--temperature', type=float, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--top-k', type=int, default=64)
    parser.add_argument('--top-p', type=float, default=1)
    parser.add_argument('--min-p', type=float, default=0)
    parser.add_argument('--ids-only', action='store_true')
    args = parser.parse_args()
    if bool(args.dfly21 or args.dfly2_b6) != (args.spec in ('1', 'auto')):
        parser.error('--spec 1 and --spec auto need a drafter, and a drafter needs one of them')
    chat = Chat(args.pack)
    messages = json.load(sys.stdin) if args.prompt == '-' else [{'role': 'user', 'content': args.prompt}]
    ids = chat.encode(messages, args.reasoning)
    if args.ids_only:
        print(json.dumps(ids))
        return
    if args.tokens < 1 or len(ids) + args.tokens > args.context:
        parser.error('invalid generation length or context exceeded')
    exe = Path(__file__).resolve().parents[1] / 'build/native/hy4'
    flags = ['--draft-floor', str(args.draft_floor), '--prefix-floor', str(args.prefix_floor)]
    if args.draft:
        flags.extend(['--draft', str(args.draft)])
    if args.dfly21:
        flags.extend(['--dfly21', args.dfly21])
    elif args.dfly2_b6:
        flags.extend(['--dfly2-b6', args.dfly2_b6])
    with subprocess.Popen([exe, '--pack', args.pack, '--serve', '--max-context', str(args.context), *flags],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if line.startswith('READY '):
                break
        else:
            raise RuntimeError('decoder failed to load')
        proc.stdin.write(f'GEN {args.tokens} temperature={args.temperature} seed={args.seed} top_k={args.top_k} '
                         f'top_p={args.top_p} min_p={args.min_p} spec={args.spec} ' + ','.join(map(str, ids)) + '\nQUIT\n')
        proc.stdin.flush()
        decoder = codecs.getincrementaldecoder('utf-8')('replace')
        for line in proc.stdout:
            if line.startswith('T '):
                print(decoder.decode(chat.pieces[int(line.split()[1])]), end='', flush=True)
            elif line.startswith('DONE '):
                print(decoder.decode(b'', final=True))
                return
            elif line.startswith('ERR '):
                raise RuntimeError(line.strip())
        raise RuntimeError('decoder stopped before completion')


if __name__ == '__main__':
    main()
