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


if __name__ == '__main__':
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
