"""HY4 Flash: exact stable radix top-64, then a seeded categorical draw."""

from dfly import RowKernel


TILES, THREADS, K = 59, 512, 64
VOCAB = TILES * THREADS * 4
PAIRS = TILES * K


class SampleKernel(RowKernel):
    def i(self, x):
        return self.const(x, 'i32') if isinstance(x, int) else x

    def op(self, op, x, y, ty='i32'):
        return self.expr(f'scalar.{op} {self.i(x)}, {self.i(y)} : {ty}')

    def choose(self, test, yes, no, ty='i32'):
        return self.expr(f'scf.select {test}, {self.i(yes)}, {self.i(no)} : {ty}')

    def idx(self, value, n):
        return self.bound(self.expr(f'index.cast {value} : i32 to index'), n)

    def scan(self, value):
        return self.expr(f'kernel.workgroup.scan<addi> {value} '
                         '{direction = forward, mode = exclusive} : i32')


def threshold(k, keys):
    # The crossing bin supplies both the next byte and the number of ties
    # still needed. Reverse bin order so an exclusive scan counts larger keys.
    k.shared('hist', THREADS, 'i32')
    tid = k.expr(f'index.cast {k.t} : index to i32')
    digit = k.op('shli', k.op('subi', 255, tid), 7)
    prefix, need = 0, K
    for shift in (24, 16, 8, 0):
        k.store(k.i(0), 'hist', k.t)
        k.barrier()
        for key in keys:
            part = k.op('shrui', key, shift) if shift else key
            match = k.op('cmpi eq,', k.op('shrui', part, 8), prefix)
            with k.when(match):
                slot = k.idx(k.op('subi', 255, k.op('andi', part, 255)), 256)
                k.expr(f'view.atomic.rmw<addi> {k.i(1)}, %hist_v[{slot}] '
                       f'{{ordering = relaxed, scope = workgroup}} : i32, view<{THREADS}xi32> -> i32')
        k.barrier()
        count = k.load('hist', k.t)
        left = k.op('subi', need, k.scan(count))
        inside = k.op('andi', k.op('cmpi sgt,', left, 0), k.op('cmpi sle,', left, count), 'i1')
        candidate = k.choose(inside, k.op('ori', digit, left), 0)
        packed = k.expr(f'kernel.workgroup.reduce<maxui> {candidate} : i32')
        need = k.op('andi', packed, 127)
        prefix = k.op('ori', k.op('shli', prefix, 8), k.op('shrui', packed, 7))
    return prefix, need


def compact(k, keys, ids, final=False):
    # Threads own contiguous runs, in token order in BOTH rounds. Pack the
    # strict and tied counts into one scan (strictly greater is always <64).
    # Thus ties at either cut retain the lowest ids, even on a flat logit row.
    cut, need = threshold(k, keys)
    counts = [0]
    for key in keys:
        tie = k.choose(k.op('cmpi eq,', key, cut), 128, 0)
        inc = k.choose(k.op('cmpi ugt,', key, cut), 1, tie)
        counts.append(k.op('addi', counts[-1], inc))
    before = k.scan(counts[-1])
    for key, token, prior in zip(keys, ids, counts):
        total = k.op('addi', before, prior)
        ties = k.op('shrui', total, 7)
        accept = k.op('andi', k.op('cmpi eq,', key, cut), k.op('cmpi ult,', ties, need), 'i1')
        with k.when(k.op('ori', k.op('cmpi ugt,', key, cut), accept, 'i1')):
            rank = k.op('addi', k.op('andi', total, 127), k.op('minui', ties, need))
            at = k.idx(rank, K)
            if final:
                k.store(key, 'selected', at)
                k.store(token, 'tokens', at)
            else:
                k.store(key, 'pairs', k.b, at, 0)
                k.store(token, 'pairs', k.b, at, 1)


def adjust(k, score, count, repeat, frequency, presence):
    # Match the host: sign-sensitive repeat, then frequency and presence,
    # with a single rounding to float at the end. Skip division for unseen ids.
    out = f'%adjusted{len(k.body)}'
    k.emit(f"{out} = scf.if {k.op('cmpi ne,', count, 0)} -> (f32) {{")
    k.indent += 2
    x = k.expr(f'scalar.extf {score} : f32 to f64')
    n = k.expr(f'scalar.sitofp {count} : i32 to f64')
    positive = k.op('cmpf ogt,', score, k.const(0.0, 'f32'), 'f32')
    scaled = k.choose(positive, k.op('divf', x, repeat, 'f64'), k.op('mulf', x, repeat, 'f64'), 'f64')
    freq = k.op('mulf', frequency, n, 'f64')
    v = k.op('subf', k.op('subf', scaled, freq, 'f64'), presence, 'f64')
    result = k.expr(f'scalar.fptrunc {v} : f64 to f32')
    k.emit(f'scf.yield {result} : f32')
    k.indent -= 2
    k.emit(f'}} else {{\n    scf.yield {score} : f32\n  }}')
    return out


def tiles(penalize):
    args = {'params': None, 'counts': None} if penalize else {}
    name = 'sample_penalties' if penalize else 'sample_tiles'
    k = SampleKernel(name, TILES, THREADS, logits=None, pairs=None, **args)
    k.view('pairs', f'{TILES}x{K}x2', 'i32')
    shape = f'{TILES}x{THREADS}x4'

    def row(name, ty):
        k.view(name, shape, ty)
        v = k.expr(f'vector.load %{name}_v[{k.b}, {k.t}, 0] : view<{shape}x{ty}> -> vector<4x{ty}>')
        return [k.expr(f'vector.extract {v}[{i}] : vector<4x{ty}> -> {ty}') for i in range(4)]

    scores = row('logits', 'f32')
    if penalize:
        k.view('params', 7, 'f64')
        params = [k.load('params', i) for i in (4, 5, 6)]
        scores = [adjust(k, x, n, *params) for x, n in zip(scores, row('counts', 'i32'))]
    keys = []
    for x in scores:
        # Monotone unsigned IEEE key. Canonicalize signed zero for tie-breaking.
        bits = k.expr(f'scalar.bitcast {x} : f32 to i32')
        raw = k.choose(k.op('cmpi eq,', bits, -2147483648), 0, bits)
        mask = k.choose(k.op('cmpi slt,', raw, 0), -1, -2147483648)
        keys.append(k.op('xori', raw, mask))
    base = k.expr(f'index.mul {k.b}, {k.const(THREADS)} : index')
    pos = k.expr(f'index.add {base}, {k.t} : index')
    first = k.op('shli', k.expr(f'index.cast {pos} : index to i32'), 2)
    compact(k, keys, [k.op('addi', first, i) for i in range(4)])
    k.finish()


def rank_and_weigh(k):
    # Only 64 survivors, still in id order. Each lane computes an exact rank
    # and the peak in one pass. No floating-point workgroup reductions.
    k.emit(f"%weights = buffer.alloca<workgroup> align(16) {k.const(K*8, 'offset')} : buffer")
    k.view('weights', K, 'f64')
    k.shared('order', K, 'i32')
    with k.when(k.expr(f'index.cmp ult, {k.t}, {k.const(K)} : index')):
        lane = k.bound(k.t, K)
        key = k.load('selected', lane)
        token = k.load('tokens', lane)
        k.emit(f'%rank, %peak = scf.for %j = [%zero to {k.const(K)} step {k.const(1)}]'
               f'(%r = {k.i(0)} : i32, %hi = {key} : i32) -> (i32, i32) {{')
        k.indent += 2
        other = k.load('selected', '%j')
        earlier = k.expr(f'index.cmp ult, %j, {lane} : index')
        tie = k.op('andi', k.op('cmpi eq,', other, key), earlier, 'i1')
        ahead = k.op('ori', k.op('cmpi ugt,', other, key), tie, 'i1')
        rank = k.op('addi', '%r', k.choose(ahead, 1, 0))
        best = k.op('maxui', '%hi', other)
        k.emit(f'scf.yield {rank}, {best} : i32, i32')
        k.indent -= 2
        k.emit('}')

        def score(bits):
            mask = k.choose(k.op('cmpi slt,', bits, 0), -2147483648, -1)
            x = k.expr(f"scalar.bitcast {k.op('xori', bits, mask)} : i32 to f32")
            return k.expr(f'scalar.extf {x} : f32 to f64')

        delta = k.op('subf', score(key), score('%peak'), 'f64')
        scaled = k.op('divf', delta, k.load('params', 0), 'f64')
        weight = k.expr(f'scalar.expf<afn> {scaled} : f64')
        idx = k.idx('%rank', K)
        k.store(token, 'order', idx)
        k.store(weight, 'weights', idx)
    k.barrier()


def categorical(k):
    # Preserve the CPU's summation and subtraction order, including keeping
    # the token that crosses the nucleus threshold. Uniform is in [0,1).
    with k.when(k.expr(f'index.cmp eq, {k.t}, %zero : index')):
        end = k.idx(k.load('limit', 0), K+1)
        p, minimum, uniform = (k.load('params', i) for i in (1, 2, 3))
        zero, one = k.const(0.0, 'f64'), k.const(1)
        k.emit(f'''%total = scf.for %i = [%zero to {end} step {one}](%acc = {zero} : f64) -> (f64) {{
      %w = view.load %weights_v[%i] : view<{K}xf64> -> f64
      %sum = scalar.addf %acc, %w : f64
      scf.yield %sum : f64
    }}
    %target = scalar.mulf %total, {p} : f64
    %first = view.load %weights_v[0] : view<{K}xf64> -> f64
    %kept, %last = scf.for %u = [{one} to {end} step {one}](%mass = %first : f64, %last0 = %zero : index) -> (f64, index) {{
      %wu = view.load %weights_v[%u] : view<{K}xf64> -> f64
      %below = scalar.cmpf olt, %mass, %target : f64
      %enough = scalar.cmpf oge, %wu, {minimum} : f64
      %keep = scalar.andi %below, %enough : i1
      %add = scalar.addf %mass, %wu : f64
      %next = scf.select %keep, %add, %mass : f64
      %last1 = scf.select %keep, %u, %last0 : index
      scf.yield %next, %last1 : f64, index
    }}
    %draw = scalar.mulf {uniform}, %kept : f64
    %left, %pick = scf.for %v = [%zero to %last step {one}](%balance = %draw : f64, %chosen = %zero : index) -> (f64, index) {{
      %wv = view.load %weights_v[%v] : view<{K}xf64> -> f64
      %after = scalar.subf %balance, %wv : f64
      %more = scalar.cmpf ogt, %after, {zero} : f64
      %following = index.add %v, {one} : index
      %chosen1 = scf.select %more, %following, %chosen : index
      scf.yield %after, %chosen1 : f64, index
    }}''')
        k.store(k.load('order', k.bound('%pick', K)), 'result', 0)


def draw():
    # No global top-64 id can have 64 better ids in its own tile. Reduce the
    # 59 lists together, padding the last 40 workers below -infinity.
    k = SampleKernel('sample_draw', 1, THREADS, pairs=None, params=None, limit=None, result=None)
    k.view('pairs', f'{PAIRS//8}x8x2', 'i32')
    k.view('params', 7, 'f64')
    k.view('limit', 1, 'i32')
    k.view('result', 1, 'i32')
    k.shared('selected', K, 'i32')
    k.shared('tokens', K, 'i32')
    valid = k.expr(f'index.cmp ult, {k.t}, {k.const(PAIRS//8)} : index')
    row = k.bound(k.expr(f'index.min {k.t}, {k.const(PAIRS//8-1)} : index'), PAIRS//8)
    keys = [k.choose(valid, k.load('pairs', row, i, 0), 0) for i in range(8)]
    ids = [k.load('pairs', row, i, 1) for i in range(8)]
    compact(k, keys, ids, final=True)
    k.barrier()
    rank_and_weigh(k)
    categorical(k)
    k.finish()


if __name__ == '__main__':
    tiles(False)
    tiles(True)
    draw()
