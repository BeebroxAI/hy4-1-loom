#!/usr/bin/env python3
"""Emit the drafter's short vocabulary head: ROWS listed rows instead of all 120,832.

Only proposals use it. Verification still reads the full head, so a token missing from
the list costs acceptance, never correctness.
"""

import dense
from dfly import RowKernel, corrected_tiles

ROWS = 49152
TILES = ROWS // 512


def tiles():
    k = RowKernel('short_tiles', TILES, 512, logits=f'{TILES}x512', values=TILES, slots=None)
    k.view('slots', TILES, 'i32')
    score = k.load('logits', k.b, k.t)
    peak = k.expr(f'kernel.workgroup.reduce<maxnumf> {score} : f32')
    win = k.expr(f'scalar.cmpf oeq, {score}, {peak} : f32')
    at = k.expr(f'index.madd {k.b}, {k.const(512)}, {k.t} : index')
    slot = k.expr(f'index.cast {at} : index to i32')
    choice = k.expr(f"scf.select {win}, {slot}, {k.const(ROWS, 'i32')} : i32")
    best = k.expr(f'kernel.workgroup.reduce<minsi> {choice} : i32')
    with k.when(k.expr(f'index.cmp eq, {k.t}, %zero : index')):
        k.store(peak, 'values', k.b)
        k.store(best, 'slots', k.b)
    k.finish()


def pick():
    # The winning slot becomes a token ID through the list. Entry ROWS holds an
    # invalid ID, so a head without a finite maximum is refused by the host.
    k = RowKernel('short_pick', 1, 512, values=TILES, slots=None, list=None,
                  logits=f'{ROWS // 2048}x4x512', token=None, prob=1)
    k.view('slots', TILES, 'i32')
    k.view('list', ROWS + 1, 'i32')
    k.view('token', 1, 'i32')
    tile = k.bound(k.expr(f'index.rem {k.t}, {k.const(TILES)} : index'), TILES)
    score = k.load('values', tile)
    peak = k.expr(f'kernel.workgroup.reduce<maxnumf> {score} : f32')
    win = k.expr(f'scalar.cmpf oeq, {score}, {peak} : f32')
    choice = k.expr(f"scf.select {win}, {k.load('slots', tile)}, {k.const(ROWS, 'i32')} : i32")
    best = k.expr(f'kernel.workgroup.reduce<minsi> {choice} : i32')
    slot = k.bound(k.expr(f'index.cast {best} : i32 to index'), ROWS + 1)
    zero = k.const(0.0, 'f32')
    k.emit(f'%partial = scf.for %i = [%zero to {k.const(ROWS // 2048)} step {k.const(1)}]'
           f'(%acc = {zero} : f32) -> (f32) {{')
    k.indent += 2
    a, b, c, d = (k.fp('expf<afn>', k.fp('subf', k.load('logits', '%i', j, k.t), peak)) for j in range(4))
    total = k.fp('addf', k.fp('addf', a, b), k.fp('addf', c, d))
    k.emit(f"scf.yield {k.fp('addf', '%acc', total)} : f32")
    k.indent -= 2
    k.emit('}')
    total = k.block_sum('%partial')
    with k.when(k.expr(f'index.cmp eq, {k.t}, %zero : index')):
        k.store(k.load('list', slot), 'token', 0)
        k.store(k.fp('divf', k.const(1.0, 'f32'), total), 'prob', 0)
    k.finish()


def corrected_pick():
    # As short_pick, for DFly2.1: its confidence head already gave the probability.
    k = RowKernel('d21_pick', 1, 128, values=TILES, slots=None, list=None, token=None)
    k.view('slots', TILES, 'i32')
    k.view('list', ROWS + 1, 'i32')
    k.view('token', 1, 'i32')
    tile = k.bound(k.expr(f'index.rem {k.t}, {k.const(TILES)} : index'), TILES)
    score = k.load('values', tile)
    peak = k.expr(f'kernel.workgroup.reduce<maxnumf> {score} : f32')
    win = k.expr(f'scalar.cmpf oeq, {score}, {peak} : f32')
    choice = k.expr(f"scf.select {win}, {k.load('slots', tile)}, {k.const(ROWS, 'i32')} : i32")
    best = k.expr(f'kernel.workgroup.reduce<minsi> {choice} : i32')
    slot = k.bound(k.expr(f'index.cast {best} : i32 to index'), ROWS + 1)
    with k.when(k.expr(f'index.cmp eq, {k.t}, %zero : index')):
        k.store(k.load('list', slot), 'token', 0)
    k.finish()


if __name__ == '__main__':
    corrected_tiles(ROWS)
    corrected_pick()
    dense.qmv(3072, ROWS, palette=True)
    tiles()
    pick()
