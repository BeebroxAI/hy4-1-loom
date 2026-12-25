"""Emit one wave32 per four HY4 vision queries and head, with no score buffer."""


QKV = 'view<4096x4x3x16x72xf32>'
OUT = 'view<4096x4x16x72xi16>'
VEC = 'vector<8xf32>'


def load(name, block, row, kind):
    # Eight lanes span a head: eight contiguous elements each, plus one tail.
    src = f'%x[{block}, {row}, {kind}, %head'
    print(f'''    %{name}v = vector.load {src}, %col] : {QKV} -> {VEC}
    %{name}t = view.load {src}, %tail] : {QKV} -> f32''')
    if kind != 2:
        for i in range(8):
            print(f'    %{name}_{i} = vector.extract %{name}v[{i}] : {VEC} -> f32')


def butterfly(name, value, steps):
    for step in steps:
        out = f'%{name}_{step}'
        print(f'''    {out}x, {out}ok = kernel.subgroup.shuffle<xor> {value}, %s{step}, %width : f32, i32, i32
    {out} = scalar.addf {value}, {out}x : f32''')
        value = out
    return value


def score(q):
    dot = '%zero'
    for i in range(8):
        print(f'    %dot{q}_{i} = scalar.fmaf %q{q}_{i}, %k_{i}, {dot} : f32')
        dot = f'%dot{q}_{i}'
    print(f'    %dot{q} = scalar.fmaf %q{q}t, %kt, {dot} : f32')
    total = butterfly(f'sum{q}', f'%dot{q}', (4, 2, 1))
    print(f'    %score{q} = scalar.mulf {total}, %scale : f32')


def update(q):
    # Each octet keeps its own maximum, exp sum and unnormalized weighted V.
    print(f'''    %max{q} = scalar.maxnumf %m{q}, %score{q} : f32
    %delta{q} = scalar.subf %m{q}, %max{q} : f32
    %shift{q} = scalar.subf %score{q}, %max{q} : f32
    %corr{q} = scalar.expf<afn> %delta{q} : f32
    %p{q} = scalar.expf<afn> %shift{q} : f32
    %den{q} = scalar.fmaf %l{q}, %corr{q}, %p{q} : f32
    %cv{q} = vector.splat %corr{q} : {VEC}
    %pv{q} = vector.splat %p{q} : {VEC}
    %old{q} = vector.mulf %a{q}, %cv{q} : {VEC}
    %oldtail{q} = scalar.mulf %b{q}, %corr{q} : f32
    %av{q} = vector.fmaf %pv{q}, %vv, %old{q} : {VEC}
    %at{q} = scalar.fmaf %p{q}, %vt, %oldtail{q} : f32''')


def finish(q):
    # All four octets are nonempty. Rescale once to the global max before
    # summing; at least one key contributes weight 1 even for extreme logits.
    print(f'''  %peak{q} = kernel.subgroup.reduce<maxnumf> %mx{q} : f32
  %diff{q} = scalar.subf %mx{q}, %peak{q} : f32
  %weight{q} = scalar.expf<afn> %diff{q} : f32
  %part{q} = scalar.mulf %weight{q}, %mass{q} : f32''')
    den = butterfly(f'denom{q}', f'%part{q}', (16, 8))
    print(f'  %inv{q} = scalar.divf %one, {den} : f32')
    values = []
    for i in range(9):
        tag = f'{q}_{i}'
        src = f'%last{q}'
        if i < 8:
            src = f'%elem{tag}'
            print(f'  {src} = vector.extract %vec{q}[{i}] : {VEC} -> f32')
        print(f'  %scaled{tag} = scalar.mulf {src}, %weight{q} : f32')
        values.append(butterfly(f'num{tag}', f'%scaled{tag}', (16, 8)))
    # Keep shuffles outside the branch. Only one octet writes this head.
    print('  scf.if %writer {')
    for i, value in enumerate(values):
        tag = f'{q}_{i}'
        col = f'%dst{i}' if i < 8 else '%tail'
        # Round finite F32 to BF16, including halfway ties to even.
        print(f'''    %y{tag} = scalar.mulf {value}, %inv{q} : f32
    %bits{tag} = scalar.bitcast %y{tag} : f32 to i32
    %top{tag} = scalar.shrui %bits{tag}, %s16 : i32
    %odd{tag} = scalar.andi %top{tag}, %s1 : i32
    %bias{tag} = scalar.addi %odd{tag}, %bias : i32
    %rnd{tag} = scalar.addi %bits{tag}, %bias{tag} : i32
    %hi{tag} = scalar.shrui %rnd{tag}, %s16 : i32
    %bf{tag} = scalar.trunci %hi{tag} : i32 to i16
    view.store %bf{tag}, %out[%block, {q}, %head, {col}] : i16, {OUT}''')
    print('  }')


def attention():
    # The host launches n/4 groups in X; the static view covers the maximum.
    # Scale is 1.0f / sqrtf(72), including the rounding of the square root.
    print(f'''kernel.def export("vision_attn") @vision_attn() {{
  %groups = index.constant 4096 : index
  %heads = index.constant 16 : index
  %one = index.constant 1 : index
  %threads = index.constant 32 : index
  kernel.launch.config workgroups(%groups, %heads, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%qkv: buffer, %shape: buffer, %output: buffer) {{
  %off = index.constant 0 : offset
  %x = buffer.view %qkv[%off] : buffer -> {QKV}
  %sv = buffer.view %shape[%off] : buffer -> view<1xi32>
  %out = buffer.view %output[%off] : buffer -> {OUT}
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c64 = index.constant 64 : index
  %block = kernel.workgroup.id<x> : index
  %head = kernel.workgroup.id<y> : index
  %tid = kernel.workitem.id<x> : index
  %lane = index.rem %tid, %c8 : index
  %octet = index.div %tid, %c8 : index
  %col = index.mul %lane, %c8 : index
  %tail = index.add %lane, %c64 : index
  %writer = index.cmp eq, %octet, %c0 : index
  %raw = view.load %sv[0] : view<1xi32> -> i32
  %n = scalar.assume %raw [range(%raw, 4, 16384)] : i32
  %tokens = index.cast %n : i32 to index
  %count = index.div %tokens, %c4 : index
  %zero = scalar.constant 0.0 : f32
  %zv = vector.splat %zero : {VEC}
  %one = scalar.constant 1.0 : f32
  %neg = scalar.constant -3.0e38 : f32
  %scale = scalar.constant 0.1178511381149292 : f32
  %bias = scalar.constant 32767 : i32
  %width = scalar.constant 32 : i32''')
    for step in (1, 2, 4, 8, 16):
        print(f'  %s{step} = scalar.constant {step} : i32')
    for q in range(4):
        load(f'q{q}', '%block', q, 0)

    # The wave visits four keys per step, reused for all four queries.
    types = ', '.join([f'f32, f32, {VEC}, f32'] * 4)
    results = ', '.join(f'%mx{q}, %mass{q}, %vec{q}, %last{q}' for q in range(4))
    initial = ', '.join(f'%m{q} = %neg : f32, %l{q} = %zero : f32, %a{q} = %zv : {VEC}, %b{q} = %zero : f32' for q in range(4))
    updated = ', '.join(f'%max{q}, %den{q}, %av{q}, %at{q}' for q in range(4))
    print(f'''  {results} = scf.for %i = [%c0 to %count step %c1]({initial}) -> ({types}) {{
    %key = index.assume %i [range(%i, 0, 4095)] : index''')
    load('k', '%key', '%octet', 1)
    load('v', '%key', '%octet', 2)
    for q in range(4):
        score(q)
    for q in range(4):
        update(q)
    print(f'''    scf.yield {updated} : {types}
  }}''')
    for i in range(8):
        print(f'''  %off{i} = index.constant {i} : index
  %dst{i} = index.add %col, %off{i} : index''')
    for q in range(4):
        finish(q)
    print('  kernel.return\n}\n')


if __name__ == '__main__':
    attention()
