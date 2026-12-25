#!/usr/bin/env python3
"""Emit HY4 DFly2-B6 gated prefix attention and latent Q8 packing."""

from dfly import RowKernel


def prefix(slot):
    rows = range(slot + 1)
    k = RowKernel(f'b6_prefix_{slot}', 32, 128, absorbed='32x4x128', rope='32x64',
                  cache=None, rel='32x16', sink=32, gate=32, bias='32x16',
                  context='32x4x128', q='128x128', d='128x4')
    k.view('cache', '6x576', 'f16')
    head, tid = k.b, k.t
    zero = k.const(0.0, 'f32')

    def key(j, col):
        return k.expr(f"scalar.extf {k.load('cache', j, col)} : f16 to f32")

    # Each lane retains four latent columns for both the dot and the value sum.
    cols = [k.expr(f'index.add {tid}, {k.const(i * 128)} : index') for i in range(4)]
    query = [k.load('absorbed', head, i, tid) for i in range(4)]
    values = [[key(j, col) for col in cols] for j in rows]
    context = [k.load('context', head, i, tid) for i in range(4)]
    sink = k.load('sink', head)
    relative = [k.load('rel', head, slot - j) for j in rows]
    logit = k.fp('addf', k.load('gate', head), k.load('bias', head, slot))
    gate = k.fp('tanhf<afn>', logit)

    # Only the first two waves contribute the rotary tail of each dot.
    rotary = [f'%rot{j}' for j in rows]
    types = ', '.join('f32' for _ in rows)
    active = k.expr(f'index.cmp ult, {tid}, {k.const(64)} : index')
    k.emit(f"{', '.join(rotary)} = scf.if {active} -> ({types}) {{")
    k.indent += 2
    r = k.bound(tid, 64)
    rope = k.load('rope', head, r)
    tail = k.expr(f'index.add {r}, {k.const(512)} : index')
    products = [k.fp('mulf', rope, key(j, tail)) for j in rows]
    k.emit(f"scf.yield {', '.join(products)} : {types}")
    k.indent -= 2
    k.emit('} else {')
    k.emit(f"  scf.yield {', '.join(zero for _ in rows)} : {types}")
    k.emit('}')

    # Exchange all wave partials across a single workgroup barrier.
    wave = k.bound(k.expr('kernel.subgroup.id : index'), 4)
    lane = k.expr('kernel.subgroup.lane.id : index')
    totals = []
    for j in rows:
        dot = rotary[j]
        for x, v in zip(query, values[j]):
            dot = k.fp('fmaf', x, v, dot)
        totals.append(k.wave_sum(dot))
        k.shared(f'partial{j}', 4)
    with k.when(k.expr(f'index.cmp eq, {lane}, %zero : index')):
        for j in rows:
            k.store(totals[j], f'partial{j}', wave)
    k.barrier()
    src = k.expr(f'index.rem {lane}, {k.const(4)} : index')
    scores = []
    peak = sink
    for j in rows:
        dot = k.wave_sum(k.load(f'partial{j}', src), 4)
        score = k.fp('fmaf', dot, k.const(0.0625, 'f32'), relative[j])
        scores.append(score)
        peak = k.fp('maxnumf', peak, score)

    def weight(score):
        return k.fp('expf<afn>', k.fp('subf', score, peak))

    # The sink contributes only to the denominator. Fold normalization into
    # the gate so the four latent stripes share one division.
    denom = weight(sink)
    sums = [zero] * 4
    for score, row in zip(scores, values):
        w = weight(score)
        denom = k.fp('addf', denom, w)
        sums = [k.fp('fmaf', w, v, acc) for v, acc in zip(row, sums)]
    factor = k.fp('divf', gate, denom)
    base = k.expr(f'index.mul {head}, {k.const(4)} : index')
    mixed = []
    for i, acc in enumerate(sums):
        stripe = k.expr(f'index.add {base}, {k.const(i)} : index')
        mixed.append((stripe, k.fp('fmaf', factor, acc, context[i])))
    k.pack(mixed)
    k.finish()


if __name__ == '__main__':
    for slot in range(1, 6):
        prefix(slot)
