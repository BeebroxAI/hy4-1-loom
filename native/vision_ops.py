#!/usr/bin/env python3
"""Emit HY4 vision row kernels. Launch one 256-thread group per real output row."""

from dfly import RowKernel


PATCHES = 16384
BLOCKS = PATCHES // 4
DIM = 1152
THREADS = 256


class VisionKernel(RowKernel):
    def __init__(self, op, rows, **buffers):
        super().__init__('vision_' + op, rows, THREADS, **buffers)

    def f(self, value):
        return self.const(float(value), 'f32')

    def bf16(self, value):
        # Add just below half an ulp, plus the retained LSB for ties to even.
        bits = self.expr(f'scalar.bitcast {value} : f32 to i32')
        shift = self.const(16, 'i32')
        hi = self.expr(f'scalar.shrui {bits}, {shift} : i32')
        odd = self.expr(f"scalar.andi {hi}, {self.const(1, 'i32')} : i32")
        bias = self.expr(f"scalar.addi {odd}, {self.const(32767, 'i32')} : i32")
        rounded = self.expr(f'scalar.addi {bits}, {bias} : i32')
        result = self.expr(f'scalar.shrui {rounded}, {shift} : i32')
        return self.expr(f'scalar.trunci {result} : i32 to i16')

    def columns(self, width):
        # Keep the main loop uniform, including for the 208-element MLP tail.
        full = width - width % THREADS
        base = f'%base{len(self.body)}'
        self.emit(f'scf.for {base} = [%zero to {self.const(full)} step {self.const(THREADS)}] {{')
        self.indent += 2
        yield self.bound(self.expr(f'index.add {base}, {self.t} : index'), full)
        self.indent -= 2
        self.emit('}')
        if full != width:
            with self.when(self.expr(f'index.cmp ult, {self.t}, {self.const(width - full)} : index')):
                yield self.bound(self.expr(f'index.add {self.const(full)}, {self.t} : index'), width)

    def tiles(self, rows, width):
        # vision_mm's input layout: tile of 16 rows, K/16, row, K%16.
        self.view('out', f'{rows//16}x{width//16}x16x16', 'i16')

    def tile(self, col):
        c16 = self.const(16)
        return [self.expr(f'index.{op} {v}, {c16} : index') for op, v in
                (('div', self.b), ('div', col), ('rem', self.b), ('rem', col))]

    def block_sum(self, value):
        # hy4_vision.cu uses an XOR butterfly per wave, then adds wave
        # totals in order. Separate LDS slots keep the two norm passes apart.
        waves = THREADS // 32
        buf = f'sums{len(self.body)}'
        self.shared(buf, waves)
        lane = self.expr('kernel.subgroup.lane.id : index')
        wave = self.bound(self.expr('kernel.subgroup.id : index'), waves)
        total = self.wave_sum(value)
        with self.when(self.expr(f'index.cmp eq, {lane}, %zero : index')):
            self.store(total, buf, wave)
        self.barrier()
        total = self.load(buf, 0)
        for i in range(1, waves):
            total = self.fp('addf', total, self.load(buf, i))
        return total

    def output_width(self):
        self.view('shape', 2, 'i32')
        raw = self.load('shape', 1)
        ow = self.expr(f'scalar.assume {raw} [range({raw}, 1, {BLOCKS})] : i32')
        return self.expr(f'index.cast {ow} : i32 to index')


def norm(layer):
    dims = f'{PATCHES}x{DIM}'
    extra = dict(bias=DIM, out=None) if layer else {}
    k = VisionKernel('layernorm' if layer else 'rmsnorm', PATCHES, x=dims, norm=DIM, **extra)
    if layer:
        k.tiles(PATCHES, DIM)

    # Retain all four stripes plus the half-stripe in registers across the
    # reductions. Absent lanes contribute zero *after* mean subtraction too.
    cols = [k.expr(f'index.add {k.t}, {k.const(i)} : index') for i in range(0, DIM, THREADS)]
    values = [k.load('x', k.b, col) for col in cols[:-1]]
    tail = cols[-1]
    active = k.expr(f'index.cmp ult, {tail}, {k.const(DIM)} : index')
    last = k.expr(f'scf.if {active} -> (f32) {{')
    k.indent += 2
    k.emit(f"scf.yield {k.load('x', k.b, k.bound(tail, DIM))} : f32")
    k.indent -= 2
    k.emit('} else {')
    k.emit(f'  scf.yield {k.f(0)} : f32')
    k.emit('}')
    values.append(last)
    if layer:
        partial = values[0]
        for v in values[1:]:
            partial = k.fp('addf', partial, v)
        mean = k.fp('divf', k.block_sum(partial), k.f(DIM))
        values = [k.fp('subf', v, mean) for v in values]
        values[-1] = k.expr(f'scf.select {active}, {values[-1]}, {k.f(0)} : f32')
    inv = k.inv_rms(k.squares(values), DIM)

    def write(col, value):
        z = k.fp('mulf', value, inv)
        w = k.load('norm', col)
        if layer:
            y = k.fp('fmaf', z, w, k.load('bias', col))
            k.store(k.bf16(y), 'out', *k.tile(col))
        else:
            k.store(k.fp('mulf', z, w), 'x', k.b, col)

    for col, value in zip(cols[:-1], values[:-1]):
        write(col, value)
    with k.when(active):
        write(k.bound(tail, DIM), values[-1])
    k.finish()


def erf(k, x):
    # F32 erf for the projector, not the encoder's tanh approximation.
    # Chebyshev-root interpolants in ascending powers about each midpoint:
    # erf(sqrt(s))/sqrt(s)-1 on s=[0,1], then erfc on [1,2] and [2,4].
    # FMA the small correction into x; round erf before GELU's 1 + erf.
    def poly(t, coeffs):
        p = k.f(coeffs[-1])
        for c in reversed(coeffs[:-1]):
            p = k.fp('fmaf', t, p, k.f(c))
        return p

    a = k.fp('minnumf', k.fp('absf', x), k.f(4))  # erf(4) rounds to 1
    p = poly(k.fp('fmaf', a, a, k.f(-0.5)), (
        -0.0345312613301, -0.281072178031, 0.0794099867546, -0.0182838852554,
        0.00348027456585, -0.000561178391584, 7.82955007092e-5, -9.67358723209e-6,
        1.05894093849e-6))
    small = k.fp('fmaf', a, p, a)
    mid = poly(k.fp('subf', a, k.f(1.5)), (
        0.0338948535247, -0.118930286685, 0.178395433117, -0.138752207346,
        0.0445989160424, 0.0148708500355, -0.0193274697857, 0.00470112330513,
        0.00237468961129, -0.00154033984291, 4.35800621145e-5))
    large = poly(k.fp('subf', a, k.f(3)), (
        2.20905514995e-5, -0.000139253065642, 0.000417753813745, -0.000789099283723,
        0.00104448344470, -0.00101656893595, 0.000737526912861, -0.000390439883871,
        0.000136250619781, -1.42925895303e-5, -1.77866571617e-5, 1.13838001361e-5,
        -1.44353928912e-6, -5.89811465501e-7))
    below_two = k.expr(f'scalar.cmpf olt, {a}, {k.f(2)} : f32')
    complement = k.expr(f'scf.select {below_two}, {mid}, {large} : f32')
    outer = k.fp('subf', k.f(1), complement)
    below_one = k.expr(f'scalar.cmpf olt, {a}, {k.f(1)} : f32')
    mag = k.expr(f'scf.select {below_one}, {small}, {outer} : f32')
    neg = k.expr(f'scalar.cmpf olt, {x}, {k.f(0)} : f32')
    return k.expr(f"scf.select {neg}, {k.fp('negf', mag)}, {mag} : f32")


def gelu(k, x, exact):
    if exact:
        act = erf(k, k.fp('mulf', x, k.f(0.70710678118654752)))
    else:
        t = k.fp('mulf', k.fp('mulf', k.f(0.044715), x), x)
        t = k.fp('mulf', k.f(0.79788456080286536), k.fp('fmaf', t, x, x))
        act = k.fp('tanhf<afn>', t)
    return k.fp('mulf', k.fp('mulf', k.f(0.5), x), k.fp('addf', k.f(1), act))


def biased(op, width):
    rows = BLOCKS if op == 'gelu_erf' else PATCHES
    dims = f'{rows}x{width}'
    buffers = dict(h=dims) if op == 'residual' else {}
    buffers.update(x=dims, bias=width)
    if op == 'patch':
        buffers['position'] = dims
    if op.startswith('gelu_'):
        buffers['out'] = None
    k = VisionKernel(op, rows, **buffers)
    if 'out' in buffers:
        k.tiles(rows, width)
    for col in k.columns(width):
        x = k.load('x', k.b, col)
        if op == 'patch':
            # The patch SGEMM accumulates onto position before adding bias.
            x = k.fp('addf', x, k.load('position', k.b, col))
        x = k.fp('addf', x, k.load('bias', col))
        if op == 'residual':
            k.store(k.fp('addf', k.load('h', k.b, col), x), 'h', k.b, col)
        elif 'out' in buffers:
            k.store(k.bf16(gelu(k, x, op == 'gelu_erf')), 'out', *k.tile(col))
        else:
            k.store(x, 'x', k.b, col)
    k.finish()


def merge():
    k = VisionKernel('merge', BLOCKS, x=f'{PATCHES}x{DIM}', shape=None, out=None)
    k.view('out', f'{BLOCKS//16}x{DIM//4}x16x4x4', 'i16')
    ow = k.output_width()
    by = k.expr(f'index.div {k.b}, {ow} : index')
    # Top left = 2 * (b + by * ow); bottom left is another 2 * ow patches.
    pair = k.expr(f'index.madd {by}, {ow}, {k.b} : index')
    top = k.expr(f'index.mul {pair}, {k.const(2)} : index')
    bottom = k.expr(f'index.madd {ow}, {k.const(2)}, {top} : index')
    src = [k.bound(k.expr(f'index.add {row}, {k.const(dx)} : index'), PATCHES)
           for row in (top, bottom) for dx in (0, 1)]
    for col in k.columns(DIM):
        # Read contiguous channels from four patches; write [ic, ky, kx].
        values = [k.load('x', patch, col) for patch in src]
        packed = ', '.join(k.bf16(v) for v in values)
        vec = k.expr(f'vector.from_elements {packed} : vector<4xi16>')
        tile, row = (k.expr(f'index.{op} {k.b}, {k.const(16)} : index') for op in ('div', 'rem'))
        part, quad = (k.expr(f'index.{op} {col}, {k.const(4)} : index') for op in ('div', 'rem'))
        k.emit(f'vector.store {vec}, %out_v[{tile}, {part}, {row}, {quad}, 0] : vector<4xi16>, {k.views["out"][0]}')
    k.finish()


def place():
    width = 3072
    k = VisionKernel('place', 2 * BLOCKS, y=f'{BLOCKS}x{width}', bias=width,
                     newline=width, shape=None, out=f'{2 * BLOCKS}x{width}')
    ow = k.output_width()
    stride = k.expr(f'index.add {ow}, {k.const(1)} : index')
    by = k.expr(f'index.div {k.b}, {stride} : index')
    start = k.expr(f'index.mul {by}, {stride} : index')
    bx = k.expr(f'index.sub {k.b}, {start} : index')
    # Keep the newline path separate: the last newline has no source row.
    is_newline = k.expr(f'index.cmp eq, {bx}, {ow} : index')
    k.emit(f'scf.if {is_newline} {{')
    k.indent += 2
    for col in k.columns(width):
        k.store(k.load('newline', col), 'out', k.b, col)
    k.indent -= 2
    k.emit('} else {')
    k.indent += 2
    src = k.bound(k.expr(f'index.sub {k.b}, {by} : index'), BLOCKS)
    for col in k.columns(width):
        k.store(k.fp('addf', k.load('y', src, col), k.load('bias', col)), 'out', k.b, col)
    k.indent -= 2
    k.emit('}')
    k.finish()


if __name__ == '__main__':
    norm(layer=True)
    norm(layer=False)
    biased('patch', DIM)
    biased('residual', DIM)
    biased('gelu_tanh', 4304)
    biased('gelu_erf', 4 * DIM)
    merge()
    place()
