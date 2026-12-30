"""HY4 vision attention on the matrix units, in FP16 with F32 sums.

vision_pack adds the QKV bias and lays keys and values out as 16-key tiles.
vision_attn is one wave32 per 16 queries and head. Both products are transposed
so that one lane owns one query: S' = K Q' gives a lane eight keys of its query,
and Y' = V' P' takes that query's 16 weights. The softmax then needs only one
exchange between the half-waves per 16 keys.
"""

CH = 5                              # 72 channels in fragments of 16
MAX = 16384
KV = f'view<16x1024x{CH}x16x16xf16>'  # head, 16-key tile, channel fragment, row, column
KV_BYTES = 16*1024*CH*16*16*2
KV_AT = KV_BYTES                    # keys, then values, behind the attention output
OUT = 'view<1024x72x16x16xi16>'     # vision_mm's packed input: tile, K/16, row, K%16
F16, F32 = 'vector<16xf16>', 'vector<8xf32>'


def consts(names):
    for n in names:
        print(f'  %c{n} = index.constant {n} : index')


def head(name):
    print(f'''kernel.def export("{name}") @{name}() {{
  %nx = index.constant {MAX//16} : index
  %ny = index.constant 16 : index
  %one = index.constant 1 : index
  %threads = index.constant 32 : index
  kernel.launch.config workgroups(%nx, %ny, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%qkv: buffer, %bias: buffer, %shape: buffer, %out: buffer) {{
  %off = index.constant 0 : offset
  %kat = index.constant {KV_AT} : offset
  %vat = index.constant {KV_AT+KV_BYTES} : offset
  %qkvv = buffer.view %qkv[%off] : buffer -> view<{MAX}x3x16x72xf32>
  %biasv = buffer.view %bias[%off] : buffer -> view<3x16x72xf32>
  %sv = buffer.view %shape[%off] : buffer -> view<1xi32>
  %keys = buffer.view %out[%kat] : buffer -> {KV}
  %vals = buffer.view %out[%vat] : buffer -> {KV}
  %raw = view.load %sv[0] : view<1xi32> -> i32
  %ni = scalar.assume %raw [range(%raw, 4, {MAX})] : i32
  %n = index.cast %ni : i32 to index
  %bx = kernel.workgroup.id<x> : index
  %head = kernel.workgroup.id<y> : index
  %tid = kernel.workitem.id<x> : index''')
    consts((0, 1, 2, 8, 15, 16, 32, 48, 64))
    print('''  %sub = index.rem %tid, %c16 : index
  %half = index.div %tid, %c16 : index
  %base = index.mul %bx, %c16 : index
  %zf = scalar.constant 0.0 : f32
  %zh = scalar.constant 0.0 : f16''')


def row(tag, kind, index, scale=None, last=None, live=None):
    """Load 72 biased channels as five f16 fragments. Channel 72 is the mask."""
    out = []
    for c in range(CH):
        w = 16 if c < 4 else 8
        t = f'{tag}{c}'
        print(f'''  %{t}x = vector.load %qkvv[{index}, {kind}, %head, %c{16*c}] : view<{MAX}x3x16x72xf32> -> vector<{w}xf32>
  %{t}b = vector.load %biasv[{kind}, %head, %c{16*c}] : view<3x16x72xf32> -> vector<{w}xf32>
  %{t}s = vector.addf %{t}x, %{t}b : vector<{w}xf32>''')
        e = []
        for i in range(w):
            v = f'%{t}e{i}'
            print(f'  {v} = vector.extract %{t}s[{i}] : vector<{w}xf32> -> f32')
            if scale:
                print(f'  %{t}m{i} = scalar.mulf {v}, {scale} : f32')
                v = f'%{t}m{i}'
            if live:
                print(f'  %{t}l{i} = scf.select {live}, {v}, %zf : f32')
                v = f'%{t}l{i}'
            print(f'  %{t}h{i} = scalar.fptrunc {v} : f32 to f16')
            e.append(f'%{t}h{i}')
        if w == 8:
            e += [last] + ['%zh']*7
        out.append(e)
    return out


def pack():
    # One wave packs 16 keys: the lower half-wave K, the upper half-wave V.
    head('vision_pack')
    print('''  %key = index.add %base, %sub : index
  %live = index.cmp ult, %key, %n : index
  %nm = index.sub %n, %c1 : index
  %safe = index.min %key, %nm : index
  %kind = index.add %half, %c1 : index
  %oh = scalar.constant 1.0 : f16
  %gone = scf.select %live, %zh, %oh : f16
  %isk = index.cmp eq, %half, %c0 : index
  %odd = index.rem %sub, %c2 : index
  %pair = index.div %sub, %c2 : index
  %upper = index.mul %odd, %c8 : index
  %slot = index.add %upper, %pair : index''')
    e = row('r', '%kind', '%safe', last='%gone', live='%live')
    print('  scf.if %isk {')
    for c in range(CH):
        print(f'''    %kf{c} = vector.from_elements {', '.join(e[c])} : {F16}
    vector.store %kf{c}, %keys[%head, %bx, {c}, %sub, %c0] : {F16}, {KV}''')
    # Values go in as V', with keys in the order the exchange leaves them:
    # the eight even ones first, then the odd ones.
    print('  } else {')
    for c in range(CH):
        for i in range(16):
            v = e[c][i] if c < 4 or i < 8 else '%zh'
            print(f'    view.store {v}, %vals[%head, %bx, {c}, {i}, %slot] : f16, {KV}')
    print('  }\n  kernel.return\n}\n')


def attention():
    head('vision_attn')
    print(f'''  %q = index.add %base, %sub : index
  %outv = buffer.view %out[%off] : buffer -> {OUT}
  %round = index.add %n, %c15 : index
  %tiles = index.div %round, %c16 : index
  %scale = scalar.constant {0.1178511381149292*1.4426950408889634!r} : f32
  %mask = scalar.constant -30000.0 : f16
  %neg = scalar.constant -3.0e38 : f32
  %boost = scalar.constant 10.0 : f32
  %one32 = scalar.constant 1.0 : f32
  %s16 = scalar.constant 16 : i32
  %s1 = scalar.constant 1 : i32
  %rb = scalar.constant 32767 : i32
  %width = scalar.constant 32 : i32
  %lower = index.cmp eq, %half, %c0 : index
  %zeros = vector.splatf 0.0 : {F32}
  %init = vector.fragment<init> %zeros shape [%c16, %c16] : {F32}''')
    # Scores are base-2 logits; padding keys get -30000 through channel 72.
    for c, e in enumerate(row('q', '%c0', '%q', scale='%scale', last='%mask')):
        print(f'''  %qv{c} = vector.from_elements {', '.join(e)} : {F16}
  %rhs{c} = vector.fragment<rhs> %qv{c} shape [%c16, %c16] : {F16}''')
    ty = ', '.join(['f32', 'f32', *[F32]*CH])
    carry = ', '.join(f'%py{c} = %init : {F32}' for c in range(CH))
    print(f'''  %rm, %rd, {', '.join(f'%ry{c}' for c in range(CH))} = scf.for %i = [%c0 to %tiles step %c1](%pm = %neg : f32, %pd = %zf : f32, {carry}) -> ({ty}) {{
    %t = index.assume %i [range(%i, 0, 1023)] : index''')
    for kind, view in (('k', '%keys'), ('v', '%vals')):
        for c in range(CH):
            print(f'''    %{kind}{c} = vector.load {view}[%head, %t, {c}, %sub, %c0] : {KV} -> {F16}
    %{kind}l{c} = vector.fragment<lhs> %{kind}{c} shape [%c16, %c16] : {F16}''')
    prev = '%init'
    for c in range(CH):
        print(f'    %s{c} = vector.mma %kl{c}, %rhs{c}, {prev} : {F16}, {F16}, {F32}')
        prev = f'%s{c}'
    for i in range(8):
        print(f'    %e{i} = vector.extract {prev}[{i}] : {F32} -> f32')
    level = [f'%e{i}' for i in range(8)]
    while len(level) > 1:
        half = len(level)//2
        for j in range(half):
            print(f'    %x{half}_{j} = scalar.maxnumf {level[2*j]}, {level[2*j+1]} : f32')
        level = [f'%x{half}_{j}' for j in range(half)]
    # Weights are relative to the running maximum, boosted to keep small ones
    # above the FP16 subnormals.
    print(f'''    %far, %farok = kernel.subgroup.shuffle<xor> {level[0]}, %s16, %width : f32, i32, i32
    %near = scalar.maxnumf {level[0]}, %far : f32
    %m = scalar.maxnumf %pm, %near : f32
    %grew = scalar.cmpf ogt, %m, %pm : f32
    %lift = scalar.subf %boost, %m : f32''')
    total = '%zf'
    for i in range(8):
        print(f'''    %u{i} = scalar.addf %e{i}, %lift : f32
    %w{i} = scalar.exp2f<afn> %u{i} : f32
    %h{i} = scalar.fptrunc %w{i} : f32 to f16
    %n{i} = scalar.addf {total}, %w{i} : f32''')
        total = f'%n{i}'
    print(f'''    %own = vector.from_elements {', '.join(f'%h{i}' for i in range(8))} : vector<8xf16>
    %ob = vector.bitcast %own : vector<8xf16> to vector<4xi32>''')
    for i in range(4):
        print(f'''    %o{i} = vector.extract %ob[{i}] : vector<4xi32> -> i32
    %f{i}, %fok{i} = kernel.subgroup.shuffle<xor> %o{i}, %s16, %width : i32, i32, i32
    %lo{i} = scf.select %lower, %o{i}, %f{i} : i32
    %hi{i} = scf.select %lower, %f{i}, %o{i} : i32''')
    pairs = ', '.join([f'%lo{i}' for i in range(4)] + [f'%hi{i}' for i in range(4)])
    print(f'''    %pb = vector.from_elements {pairs} : vector<8xi32>
    %pf = vector.bitcast %pb : vector<8xi32> to {F16}
    %pr = vector.fragment<rhs> %pf shape [%c16, %c16] : {F16}
    %any = kernel.subgroup.vote.any %grew : i1''')
    # Rescale the sums only when some query found a new maximum.
    sums = ', '.join(['f32', *[F32]*CH])
    print(f'''    %cd, {', '.join(f'%cy{c}' for c in range(CH))} = scf.if %any -> ({sums}) {{
      %fall = scalar.subf %pm, %m : f32
      %corr = scalar.exp2f<afn> %fall : f32
      %cv = vector.splat %corr : {F32}
      %fd = scalar.mulf %pd, %corr : f32''')
    for c in range(CH):
        print(f'      %fy{c} = vector.mulf %py{c}, %cv : {F32}')
    print(f'''      scf.yield %fd, {', '.join(f'%fy{c}' for c in range(CH))} : {sums}
    }} else {{
      scf.yield %pd, {', '.join(f'%py{c}' for c in range(CH))} : {sums}
    }}
    %d = scalar.addf %cd, {total} : f32''')
    for c in range(CH):
        print(f'''    %ci{c} = vector.fragment<init> %cy{c} shape [%c16, %c16] : {F32}
    %y{c} = vector.mma %vl{c}, %pr, %ci{c} : {F16}, {F16}, {F32}''')
    print(f'''    scf.yield %m, %d, {', '.join(f'%y{c}' for c in range(CH))} : {ty}
  }}''')
    # Each half-wave holds every other channel of its query and half the mass.
    # Heads start at K = 72 h, which is eight channels into a fragment for odd h.
    print('''  %od, %odok = kernel.subgroup.shuffle<xor> %rd, %s16, %width : f32, i32, i32
  %den = scalar.addf %rd, %od : f32
  %inv = scalar.divf %one32, %den : f32
  %c72 = index.constant 72 : index
  %first = index.madd %head, %c72, %half : index''')
    for c in range(CH):
        for i in range(8 if c < 4 else 4):
            t = f'{c}_{i}'
            print(f'''  %ye{t} = vector.extract %ry{c}[{i}] : {F32} -> f32
  %yn{t} = scalar.mulf %ye{t}, %inv : f32
  %yb{t} = scalar.bitcast %yn{t} : f32 to i32
  %yt{t} = scalar.shrui %yb{t}, %s16 : i32
  %yo{t} = scalar.andi %yt{t}, %s1 : i32
  %yr{t} = scalar.addi %yo{t}, %rb : i32
  %yu{t} = scalar.addi %yb{t}, %yr{t} : i32
  %yh{t} = scalar.shrui %yu{t}, %s16 : i32
  %yi{t} = scalar.trunci %yh{t} : i32 to i16
  %yc{t} = index.constant {16*c+2*i} : index
  %yd{t} = index.add %first, %yc{t} : index
  %yk{t} = index.div %yd{t}, %c16 : index
  %ym{t} = index.rem %yd{t}, %c16 : index
  view.store %yi{t}, %outv[%bx, %yk{t}, %sub, %ym{t}] : i16, {OUT}''')
    print('  kernel.return\n}\n')


if __name__ == '__main__':
    pack()
    attention()
