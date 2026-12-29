#!/usr/bin/env python3
"""Emit HY4 DFly2 row operations, including device-side draft confidence."""

import dense
import mix


class RowKernel(mix.Kernel):
    """Use dense's single-row launch and mix's arithmetic without batch strides."""

    def __init__(self, symbol, groups, threads, **buffers):
        dense.begin(symbol, ' '.join(buffers), groups, threads)
        self.threads = threads
        self.indent = 2
        self.body = []
        self.constants = {}
        self.views = {}
        self.offsets = {}
        self.t = self.bound('%tid', threads)
        self.b = self.bound('%wg', groups)
        for name, dims in buffers.items():
            if dims is not None:
                self.view(name, dims, 'i8' if name == 'q' else 'f32')


def residual(fuse=False):
    dims = '12x256'
    gate = {'gate': dims} if fuse else {}
    k = RowKernel('df_fuse' if fuse else 'df_add', 12, 256, x=dims, y=dims, **gate)
    x, y = k.load('x', k.b, k.t), k.load('y', k.b, k.t)
    value = k.fp('fmaf', y, k.load('gate', k.b, k.t), x) if fuse else k.fp('addf', x, y)
    k.store(value, 'x', k.b, k.t)
    k.finish()


def norm():
    dims = '6x512'
    k = RowKernel('df_norm', 1, 512, x=dims, w=dims, y=dims, **mix.packed(6, 512))
    # All six stripes are loaded before normalization stores, so x may alias y.
    mix.rms_body(k, 6)
    k.finish()


def embed():
    dense.begin('df_embed', 'weight input x', 24)
    # Four GGUF Q8_0 blocks per group, one block per wave.
    print('''  %state = buffer.view %input[%off] : buffer -> view<2xi32>
  %id = view.load %state[1] : view<2xi32> -> i32
  %token0 = index.cast %id : i32 to index
  %token = index.assume %token0 [range(%token0, 0, 120831)] : index
  %c32 = index.constant 32 : index
  %two = index.constant 2 : index
  %block = index.div %tid, %c32 : index
  %lane = index.rem %tid, %c32 : index
  %byte = index.add %lane, %two : index
  %codes = buffer.view %weight[%off] : buffer -> view<120832x24x4x34xi8>
  %scales = buffer.view %weight[%off] : buffer -> view<120832x24x4x17xf16>
  %out = buffer.view %x[%off] : buffer -> view<24x128xf32>
  %half = view.load %scales[%token, %wg, %block, 0] : view<120832x24x4x17xf16> -> f16
  %code = view.load %codes[%token, %wg, %block, %byte] : view<120832x24x4x34xi8> -> i8
  %scale = scalar.extf %half : f16 to f32
  %qf = scalar.sitofp %code : i8 to f32
  %v = scalar.mulf %scale, %qf : f32
  view.store %v, %out[%wg, %tid] : f32, view<24x128xf32>''')
    dense.end()


def confidence():
    # head_pick already found the maximum. Subtract it for stability, making
    # the winner's numerator exactly one even when several tokens tie.
    k = RowKernel('df_conf', 1, 512, logits='59x4x512', winner=None, prob=1)
    k.view('winner', 1, 'i32')
    token = k.bound(k.expr(f"index.cast {k.load('winner', 0)} : i32 to index"), 120832)
    flat = k.expr('buffer.view %logits[%off] : buffer -> view<120832xf32>')
    peak = k.expr(f'view.load {flat}[{token}] : view<120832xf32> -> f32')
    zero = k.const(0.0, 'f32')
    k.emit(f'%partial = scf.for %i = [%zero to {k.const(59)} step {k.const(1)}]'
           f'(%acc = {zero} : f32) -> (f32) {{')
    k.indent += 2
    scores = [k.load('logits', '%i', j, k.t) for j in range(4)]
    a, b, c, d = (k.fp('expf<afn>', k.fp('subf', v, peak)) for v in scores)
    tile = k.fp('addf', k.fp('addf', a, b), k.fp('addf', c, d))
    k.emit(f"scf.yield {k.fp('addf', '%acc', tile)} : f32")
    k.indent -= 2
    k.emit('}')
    total = k.block_sum('%partial')
    with k.when(k.expr(f'index.cmp eq, {k.t}, %zero : index')):
        k.store(k.fp('divf', k.const(1.0, 'f32'), total), 'prob', 0)
    k.finish()


def low_rank():
    # DFly2.1: scale the slot's 128 correction features, pack them for the
    # output projection and read the confidence head over [hidden, features].
    k = RowKernel('d21_low', 1, 128, low=128, gain=1, hidden='24x128', w='25x128', bias=1,
                  prob=1, **mix.packed(1, 128))
    low = k.fp('mulf', k.load('low', k.t), k.load('gain', 0))
    dot = k.const(0.0, 'f32')
    for j in range(24):
        dot = k.fp('fmaf', k.load('hidden', j, k.t), k.load('w', j, k.t), dot)
    total = k.block_sum(k.fp('fmaf', low, k.load('w', 24, k.t), dot))
    prob = k.sigmoid(k.fp('addf', total, k.load('bias', 0)))
    with k.when(k.expr(f'index.cmp eq, {k.t}, %zero : index')):
        k.store(prob, 'prob', 0)
    k.pack([(0, low)])
    k.finish()


def corrected_tiles(rows):
    # Add the rank-128 update to one slot's base logits and keep the best row
    # of each 512. A lane owns a whole row, so no sum crosses lanes.
    tiles = rows // 512
    k = RowKernel(f'd21_tiles_{rows}', tiles, 512, w=None, q=None, d=4, logits=f'{tiles}x512', values=tiles, slots=None)
    k.view('q', '4x32', 'i8')
    k.view('slots', tiles, 'i32')
    codes, scales = f'view<{rows}x4x32xi8>', f'view<{rows}x4xf16>'
    wc = k.expr(f'buffer.view %w[%off] : buffer -> {codes}')
    wd = k.expr(f"buffer.view %w[{k.const(rows*128, 'offset')}] : buffer -> {scales}")
    row = k.bound(k.expr(f'index.madd {k.b}, {k.const(512)}, {k.t} : index'), rows)
    zero2 = k.expr('vector.splati 0 : vector<2xi32>')
    score = k.load('logits', k.b, k.t)
    for j in range(4):
        at = k.const(j)
        w = k.expr(f'vector.load {wc}[{row}, {at}, 0] : {codes} -> vector<32xi8>')
        x = k.expr(f'vector.load %q_v[{at}, 0] : view<4x32xi8> -> vector<32xi8>')
        half = k.expr(f'view.load {wd}[{row}, {at}] : {scales} -> f16')
        acc = zero2
        for i in range(4):
            a = k.expr(f'vector.slice {w}[{8*i}] : vector<32xi8> -> vector<8xi8>')
            b = k.expr(f'vector.slice {x}[{8*i}] : vector<32xi8> -> vector<8xi8>')
            acc = k.expr(f'vector.dot4i<s8s8> {a}, {b}, {acc} : vector<8xi8>, vector<8xi8>, vector<2xi32>')
        lo, hi = (k.expr(f'vector.extract {acc}[{i}] : vector<2xi32> -> i32') for i in (0, 1))
        value = k.expr(f"scalar.sitofp {k.expr(f'scalar.addi {lo}, {hi} : i32')} : i32 to f32")
        scale = k.expr(f'scalar.extf {half} : f16 to f32')
        score = k.fp('fmaf', k.load('d', j), k.fp('mulf', scale, value), score)
    peak = k.expr(f'kernel.workgroup.reduce<maxnumf> {score} : f32')
    win = k.expr(f'scalar.cmpf oeq, {score}, {peak} : f32')
    choice = k.expr(f"scf.select {win}, {k.expr(f'index.cast {row} : index to i32')}, {k.const(rows, 'i32')} : i32")
    best = k.expr(f'kernel.workgroup.reduce<minsi> {choice} : i32')
    with k.when(k.expr(f'index.cmp eq, {k.t}, %zero : index')):
        k.store(peak, 'values', k.b)
        k.store(best, 'slots', k.b)
    k.finish()


if __name__ == '__main__':
    low_rank()
    corrected_tiles(120832)
    dense.qmv(3072, 128)
    residual()
    residual(fuse=True)
    norm()
    embed()
    confidence()
    mix.swiglu(3072)
    mix.swiglu(9216)
    dense.pack(3072)
    mix.swiglu(1536)
    for size in (1536, 4608, 8192):
        dense.pack(size)
    for rows in (32, 576, 1024):
        dense.qmv(6144, rows)
