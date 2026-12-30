"""Fixed-shape HY4 GEMVs: GGUF embedding, planar Q8_0 and F32/BF16 projections."""

import struct

PREFILL_ROWS = 4096  # Engram::batch in engram.hpp
WIDE_ROWS = (32, 64, 96, 128, 192, 224, 256, 320, 352, 384, 448, 480, 512, 640, 768, 896, 1024, 2048, 4096)
# (innermost input width, output rows). Shared and routed latent projections
# share a specialization; the text head is not tied to the embedding table.
Q8 = (
    (1024, 8192), (1024, 16384), (1536, 15360),
    (3072, 4608), (3072, 9792), (3072, 13824), (3072, 17984),
    (3072, 120832),
    (8192, 3072), (13824, 3072), (16384, 3072),
)
F32 = (
    (1024, 2048), (3072, 4), (3072, 16), (3072, 128),
    (3072, 512), (12288, 4), (12288, 8),
)
BF16 = ((1024, 2048), (3072, 16), (3072, 128), (3072, 512))
HEADS = ((192, 512), (512, 256))
DRAFT_Q8 = ((3072, 1024), (3072, 576), (3072, 8192), (3072, 9216), (9216, 3072))


def begin(name, buffers, groups, threads=128, *, tokens_per_group=1):
    batched = name == 'embed' or name.startswith(('pack_', 'fmv_', 'bfmv_'))
    args = ', '.join(f'%{arg}: buffer' for arg in buffers.split())
    print(f'''kernel.def export("{name}") @{name}() {{
  %groups = index.constant {groups} : index
  %threads = index.constant {threads} : index
  %one = index.constant 1 : index
  %tokens = index.constant {PREFILL_ROWS//tokens_per_group if batched else 1} : index
  kernel.launch.config workgroups(%groups, %one, %tokens) workgroup_size(%threads, %one, %one) : index
}} launch({args}) {{
  %off = index.constant 0 : offset
  %zero = index.constant 0 : index
  %wg = kernel.workgroup.id<x> : index
  %tid = kernel.workitem.id<x> : index''')
    if batched:
        print('''  %tokenrow = kernel.workgroup.id<z> : index
  %rowbytes = index.constant 131072 : offset
  %foff = index.scale %tokenrow, %rowbytes : index, offset -> offset''')


def end():
    print('  kernel.return\n}\n')


def rows(n, lanes, threads=128, offset='%off', group='%wg', output='%y', *, transpose=False):
    # The 192- and 512-wide matrices pack four or two rows into a wave.
    per_group = threads // lanes
    print(f'''  %lanes = index.constant {lanes} : index
  %rows = index.constant {per_group} : index
  %lane = index.{'div %tid, %rows' if transpose else 'rem %tid, %lanes'} : index
  %local = index.{'rem %tid, %rows' if transpose else 'div %tid, %lanes'} : index
  %base = index.mul {group}, %rows : index
  %r = index.add %base, %local : index
  %row = index.assume %r [range(%r, 0, {n - 1})] : index
  %out_lane = index.rem %tid, %lanes : index
  %leader = index.cmp eq, %out_lane, %zero : index
  %zf = scalar.constant 0.0 : f32
  %width = scalar.constant 32 : i32''')
    if output:
        print(f'  %yv = buffer.view {output}[{offset}] : buffer -> view<{n}xf32>')


def transpose_partial(total, acc):
    # Each four adjacent lanes read neighbouring channels of a K-major
    # panel. Transpose the FP32 partials, not the weight blocks, to restore
    # the original per-channel XOR tree. Pad the LDS pitch by one bank.
    count = len(acc)
    print(f"""  %bytes = index.constant {count*4*33*4} : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %tmp = buffer.view %lds[%off] : buffer -> view<{count}x4x33xf32>
  %waveid = index.div %tid, %lanes : index
  %target = index.add %base, %waveid : index
  %outrow = index.assume %target [range(%target, 0, {total-1})] : index""")
    for t, val in enumerate(acc):
        print(f'  view.store {val}, %tmp[{t}, %local, %lane] : f32, view<{count}x4x33xf32>')
    print('  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
    for t in range(count):
        print(f'  %partial{t} = view.load %tmp[{t}, %waveid, %out_lane] : view<{count}x4x33xf32> -> f32')
    return [f'%partial{t}' for t in range(count)]


def reduce_sum(acc, lanes, name='sum'):
    # Match the descending XOR order of the model's floating-point sums.
    step = lanes // 2
    while step:
        p = f'%{name}{step}'
        print(f'''  {p}_dist = scalar.constant {step} : i32
  {p}_other, {p}_ok = kernel.subgroup.shuffle<xor> {acc}, {p}_dist, %width : f32, i32, i32
  {p} = scalar.addf {acc}, {p}_other : f32''')
        acc = p
        step //= 2
    return acc


def store(n, value, leader='%leader', row='%row'):
    print(f'''  scf.if {leader} {{
    view.store {value}, %yv[{row}] : f32, view<{n}xf32>
  }}''')


def embed():
    begin('embed', 'w state x', 24)
    print('''  %statebytes = index.constant 6464 : offset
  %soff = index.scale %tokenrow, %statebytes : index, offset -> offset
  %sv = buffer.view %state[%soff] : buffer -> view<2xi32>
  %id = view.load %sv[1] : view<2xi32> -> i32
  %token0 = index.cast %id : i32 to index
  %token = index.assume %token0 [range(%token0, 0, 120831)] : index
  %c128 = index.constant 128 : index
  %c32 = index.constant 32 : index
  %two = index.constant 2 : index
  %base = index.mul %wg, %c128 : index
  %at = index.add %base, %tid : index
  %col = index.assume %at [range(%at, 0, 3071)] : index
  %block = index.div %col, %c32 : index
  %lane = index.rem %col, %c32 : index
  %byte = index.add %lane, %two : index
  %wv = buffer.view %w[%off] : buffer -> view<120832x96x34xi8>
  %dv = buffer.view %w[%off] : buffer -> view<120832x96x17xf16>
  %xv = buffer.view %x[%foff] : buffer -> view<4x3072xf32>
  %half = view.load %dv[%token, %block, 0] : view<120832x96x17xf16> -> f16
  %code = view.load %wv[%token, %block, %byte] : view<120832x96x34xi8> -> i8
  %scale = scalar.extf %half : f16 to f32
  %qf = scalar.sitofp %code : i8 to f32
  %v = scalar.mulf %scale, %qf : f32''')
    for stream in range(4):
        print(f'  view.store %v, %xv[{stream}, %col] : f32, view<4x3072xf32>')
    end()


def pack(k):
    begin(f'pack_{k}', 'x q d', k // 128)
    # Biasing by 1.5 * 2^23 rounds [-127,127] to nearest-even, including
    # negative halfway cases. The low byte then holds the two's-complement code.
    print(f'''  %c128 = index.constant 128 : index
  %c32 = index.constant 32 : index
  %base = index.mul %wg, %c128 : index
  %at = index.add %base, %tid : index
  %col = index.assume %at [range(%at, 0, {k - 1})] : index
  %qbytes = index.constant 32768 : offset
  %dbytes = index.constant 4096 : offset
  %qoff = index.scale %tokenrow, %qbytes : index, offset -> offset
  %doff = index.scale %tokenrow, %dbytes : index, offset -> offset
  %xv = buffer.view %x[%foff] : buffer -> view<{k}xf32>
  %qv = buffer.view %q[%qoff] : buffer -> view<{k}xi8>
  %dv = buffer.view %d[%doff] : buffer -> view<{k // 32}xf32>
  %v = view.load %xv[%col] : view<{k}xf32> -> f32
  %abs = scalar.absf %v : f32
  %max = kernel.subgroup.reduce<maxnumf> %abs : f32
  %limit = scalar.constant 127.0 : f32
  %zf = scalar.constant 0.0 : f32
  %onef = scalar.constant 1.0 : f32
  %scale = scalar.divf %max, %limit : f32
  %nz = scalar.cmpf ogt, %scale, %zf : f32
  %divisor = scf.select %nz, %scale, %onef : f32
  %normalized = scalar.divf %v, %divisor : f32
  %bias = scalar.constant 12582912.0 : f32
  %rounded = scalar.addf %normalized, %bias : f32
  %bits = scalar.bitcast %rounded : f32 to i32
  %code = scalar.trunci %bits : i32 to i8
  view.store %code, %qv[%col] : i8, view<{k}xi8>
  %lane = index.rem %tid, %c32 : index
  %first = index.cmp eq, %lane, %zero : index
  scf.if %first {{
    %block = index.div %col, %c32 : index
    view.store %scale, %dv[%block] : f32, view<{k // 32}xf32>
  }}''')
    end()


# Each lane processes three 32-code blocks at K=3072. Store their
# three exact scale indices in one word and keep the 2 KiB table hot.
def palette_weights(total, columns=1):
    print(f'''  %wc = buffer.view %w[%off] : buffer -> view<{total}x96x32xi8>
  %poff = index.constant {total*3072} : offset
  %pw = buffer.view %w[%poff] : buffer -> view<{total}x32xi32>
  %do = index.constant {total*3200} : offset
  %dict = buffer.view %w[%do] : buffer -> view<1024xf16>
  %mask = scalar.constant 1023 : i32''')
    for j in range(columns):
        suffix = j or ''
        print(f'  %word{suffix} = view.load %pw[%row{suffix}, %lane] : view<{total}x32xi32> -> i32')

    def load(p, group, column=0):
        print(f'''    %{p}b = index.assume {group} [range({group}, 0, 95)] : index
    %{p}segment = index.div %{p}b, %lanes : index
    %{p}i = index.cast %{p}segment : index to i32
    %{p}ten = scalar.constant 10 : i32
    %{p}shift = scalar.muli %{p}i, %{p}ten : i32
    %{p}v = scalar.shrui %word{column or ''}, %{p}shift : i32
    %{p}key = scalar.andi %{p}v, %mask : i32
    %{p}idx = index.cast %{p}key : i32 to index
    %{p}index = index.assume %{p}idx [range(%{p}idx, 0, 1023)] : index
    %{p}h = view.load %dict[%{p}index] : view<1024xf16> -> f16
    %{p}w = vector.load %wc[%row{column or ''}, %{p}b, 0] : view<{total}x96x32xi8> -> vector<32xi8>''')
    return load


def attention_panel(total, blocks):
    return (blocks==96 and total in (9792,17984)) or (total==3072 and blocks in (256,512))


def weights(total, blocks, columns=1):
    direct = attention_panel(total, blocks)
    shape = f'{total}x{blocks}'
    if direct:
        shape = f'{total//32}x{blocks}x32'
        print('  %tilecols = index.constant 32 : index')
        for j in range(columns):
            print(f"""  %panel{j} = index.div %row{j or ''}, %tilecols : index
  %within{j} = index.rem %row{j or ''}, %tilecols : index""")
    wc, wd = f'view<{shape}x32xi8>', f'view<{shape}xf16>'
    print(f'''  %wc = buffer.view %w[%off] : buffer -> {wc}
  %scales = index.constant {total*blocks*32} : offset
  %wd = buffer.view %w[%scales] : buffer -> {wd}''')

    def load(p, group, column=0):
        print(f'    %{p}b = index.assume {group} [range({group}, 0, {blocks-1})] : index')
        at = f"%row{column or ''}, %{p}b"
        if direct:
            at = f"%panel{column}, %{p}b, %within{column}"
        print(f'''    %{p}w = vector.load %wc[{at}, 0] : {wc} -> vector<32xi8>
    %{p}h = view.load %wd[{at}] : {wd} -> f16''')
    return load


def qmv(k, n, heads=1, *, depth=None, palette=False):
    blocks = k // 32
    lanes = min(32, 1 << (blocks - 1).bit_length())
    total = n * heads
    name = f'qmv_{k}_{n}' if heads == 1 else f'heads_{k}_{n}_{heads}'
    threads = 32 if palette or (k, n) == (3072, 4608) else 128
    begin('pal_' + name if palette else name, 'w q d y', total * lanes // threads, threads)
    qmv_body(k, n, heads, threads, depth, palette)
    end()


def qmv_body(k, n, heads, threads, depth, palette, group='%wg', *, shared=False):
    blocks = k // 32
    lanes = min(32, 1 << (blocks - 1).bit_length())
    total = n * heads
    direct = attention_panel(total,blocks)
    assert not direct or (threads==128 and not shared)
    rows(total, lanes, threads, group=group, output=None if shared else '%y', transpose=direct)
    load_weight = palette_weights(total) if palette else weights(total, blocks)
    xc = f'view<{heads}x{blocks}x32xi8>'
    xd = f'view<{heads}x{blocks}xf32>'
    print(f'''  %n = index.constant {n} : index
  %head = index.div %row, %n : index
  %xc = buffer.view %q[%off] : buffer -> {xc}
  %xd = buffer.view %d[%off] : buffer -> {xd}
  %zero2 = vector.splati 0 : vector<2xi32>''')

    def load(prefix, group):
        load_weight(prefix, group)
        print(f'''    %{prefix}x = vector.load %xc[%head, %{prefix}b, 0] : {xc} -> vector<32xi8>
    %{prefix}d = view.load %xd[%head, %{prefix}b] : {xd} -> f32''')

    def dot(prefix, acc):
        # Two independent signed dot4 chains, one exact integer sum per block.
        prev = '%zero2'
        for i in range(4):
            v = f'%{prefix}{i}'
            print(f'''    {v}w = vector.slice %{prefix}w[{8*i}] : vector<32xi8> -> vector<8xi8>
    {v}x = vector.slice %{prefix}x[{8*i}] : vector<32xi8> -> vector<8xi8>
    {v}p = vector.dot4i<s8s8> {v}w, {v}x, {prev} : vector<8xi8>, vector<8xi8>, vector<2xi32>''')
            prev = v + 'p'
        print(f'''    %{prefix}lo = vector.extract {prev}[0] : vector<2xi32> -> i32
    %{prefix}hi = vector.extract {prev}[1] : vector<2xi32> -> i32
    %{prefix}int = scalar.addi %{prefix}lo, %{prefix}hi : i32
    %{prefix}float = scalar.sitofp %{prefix}int : i32 to f32
    %{prefix}scale = scalar.extf %{prefix}h : f16 to f32
    %{prefix}term = scalar.mulf %{prefix}scale, %{prefix}float : f32
    %{prefix}acc = scalar.fmaf %{prefix}d, %{prefix}term, {acc} : f32''')
        return f'%{prefix}acc'

    # Issue several groups of loads before the dependent arithmetic, keeping
    # the long down projections rolled to limit live vectors and code size.
    full, tail = divmod(blocks, lanes)
    if depth is None:
        depth = 2
    unroll = depth if full >= 4 else full
    assert not unroll or full % unroll <= 1
    acc = '%zf'
    if unroll:
        loop = full > unroll
        if loop:
            print(f'''  %end = index.constant {full // unroll * unroll * lanes} : index
  %step = index.constant {lanes * unroll} : index
  %bulk = scf.for %i = [%zero to %end step %step](%cur = %zf : f32) -> (f32) {{
    %start = index.add %i, %lane : index''')
            acc = '%cur'
        group = '%start' if loop else '%lane'
        for j in range(unroll):
            if j:
                print(f'    %g{j} = index.add {group}, %lanes : index')
                group = f'%g{j}'
            load(f'a{j}_', group)
        for j in range(unroll):
            acc = dot(f'a{j}_', acc)
        if loop:
            print(f'    scf.yield {acc} : f32\n  }}')
            acc = '%bulk'
            if full % unroll:
                print(f'''  %last = index.constant {(full - 1) * lanes} : index
  %gb = index.add %last, %lane : index''')
                load('last_', '%gb')
                acc = dot('last_', acc)
    if tail:
        print(f'''  %rem = index.constant {tail} : index
  %active = index.cmp ult, %lane, %rem : index
  %part = scf.if %active -> (f32) {{
    %tailbase = index.constant {full * lanes} : index
    %tailgroup = index.add %tailbase, %lane : index''')
        load('tail_', '%tailgroup')
        extra = dot('tail_', acc)
        print(f'''    scf.yield {extra} : f32
  }} else {{
    scf.yield {acc} : f32
  }}''')
        acc = '%part'
    if direct:
        acc, = transpose_partial(total,[acc])
    result = reduce_sum(acc, lanes)
    if shared:
        count = threads // lanes
        print(f'''  %bytes = index.constant {count*4} : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %values = buffer.view %lds[%off] : buffer -> view<{count}xf32>
  scf.if %leader {{
    view.store {result}, %values[%local] : f32, view<{count}xf32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)''')
    else:
        store(total, result, row='%outrow' if direct else '%row')


def blocked_bf16(name, n, k, tokens=8, cols=8):
    # Eight tokens and eight rows per wave share their loads. Keep the original
    # per-lane FMA order and descending XOR tree: a BF16 GEMM can change ties.
    begin(name, 'w x y', n//(4*cols), 128, tokens_per_group=tokens)
    rows(n//cols, 32, output=None)
    print(f"""  %nt = index.constant {tokens} : index
  %nc = index.constant {cols} : index
  %four = index.constant 4 : index
  %base_t = index.mul %tokenrow, %nt : index
  %base_c = index.mul %row, %nc : index
  %start = index.mul %lane, %four : index
  %end = index.constant {k} : index
  %step = index.constant 128 : index
  %wv = buffer.view %w[%off] : buffer -> view<{n}x{k}xi16>
  %xv = buffer.view %x[%off] : buffer -> view<4096x32768xf32>
  %yv = buffer.view %y[%off] : buffer -> view<4096x32768xf32>
  %shift = scalar.constant 16 : i32
  %mask = scalar.constant -65536 : i32""")
    for i in range(max(tokens, cols)):
        print(f'  %j{i} = index.constant {i} : index')
    for i in range(tokens):
        print(f'  %t{i} = index.add %base_t, %j{i} : index')
    for i in range(cols):
        print(f'  %c{i} = index.add %base_c, %j{i} : index')
    tags = [f'{t}_{c}' for t in range(tokens) for c in range(cols)]
    dst = ', '.join('%acc'+s for s in tags)
    args = ', '.join(f'%cur{s} = %zf : f32' for s in tags)
    types = ', '.join('f32' for _ in tags)
    print(f'  {dst} = scf.for %i = [%start to %end step %step]({args}) -> ({types}) {{')
    for c in range(cols):
        print(f"""    %w{c} = vector.load %wv[%c{c}, %i] : view<{n}x{k}xi16> -> vector<4xi16>
    %bits{c} = vector.bitcast %w{c} : vector<4xi16> to vector<2xi32>""")
    for t in range(tokens):
        print(f'    %x{t} = vector.load %xv[%t{t}, %i] : view<4096x32768xf32> -> vector<4xf32>')
    for j in range(4):
        for c in range(cols):
            if not j % 2:
                print(f'    %pair{c}_{j//2} = vector.extract %bits{c}[{j//2}] : vector<2xi32> -> i32')
            op, arg = ('andi', '%mask') if j%2 else ('shli', '%shift')
            print(f"""    %u{c}_{j} = scalar.{op} %pair{c}_{j//2}, {arg} : i32
    %b{c}_{j} = scalar.bitcast %u{c}_{j} : i32 to f32""")
        for t in range(tokens):
            print(f'    %a{t}_{j} = vector.extract %x{t}[{j}] : vector<4xf32> -> f32')
        for t in range(tokens):
            for c in range(cols):
                s = f'{t}_{c}'
                prev = f'%p{j-1}_{s}' if j else '%cur'+s
                print(f'    %p{j}_{s} = scalar.fmaf %b{c}_{j}, %a{t}_{j}, {prev} : f32')
    print('    scf.yield '+', '.join('%p3_'+s for s in tags)+' : '+types+'\n  }')
    sums = [reduce_sum('%acc'+s,32,'fold'+s+'_') for s in tags]
    print('  scf.if %leader {')
    for i, value in enumerate(sums):
        print(f'    view.store {value}, %yv[%t{i//cols}, %c{i%cols}] : f32, view<4096x32768xf32>')
    print('  }')
    end()


def fmv(k, n, *, packed=False):
    threads = 256 if n < 128 else 128
    name = f'{"b" if packed else ""}fmv_{k}_{n}'
    begin(name, 'w x y', n if n < 128 else n // 4, threads)
    fmv_body(k, n, packed, threads)
    end()


def fmv_body(k, n, packed, threads, group='%wg', offset='%foff', weight='%w', output='%y', shared=False):
    # Tall matrices: four adjacent floats per lane. Few outputs: all eight
    # waves cooperate on one row, striding by 256 and folding via LDS.
    small = n < 128
    lanes = 256 if small else 32
    width = 1 if small else 4
    stride = lanes * width
    steps = k // stride
    # Small grids cannot hide memory latency with other resident waves.
    # Issue more independent reads while retaining the serial FMA chain.
    wide_issue = (packed and k == 3072) or (k, n) in ((3072, 512), (12288, 8))
    unroll = 8 if packed and n == 512 else 12 if wide_issue else min(4, steps)
    assert steps % unroll == 0
    rows(n, lanes, threads, offset, group, output)
    wt = 'i16' if packed else 'f32'
    if packed:
        print('  %shift = scalar.constant 16 : i32')
        if not small:
            print('  %mask = scalar.constant -65536 : i32')
    print(f'''  %wv = buffer.view {weight}[%off] : buffer -> view<{n}x{k}x{wt}>
  %xv = buffer.view {'%tmp[%off]' if shared else f'%x[{offset}]'} : buffer -> view<{k}xf32>
  %size = index.constant {width} : index
  %start = index.mul %lane, %size : index
  %end = index.constant {k} : index
  %step = index.constant {stride * unroll} : index
  %acc = scf.for %i = [%zero to %end step %step](%cur = %zf : f32) -> (f32) {{
    %offset = index.add %i, %start : index''')
    for u in range(unroll):
        print(f'''    %skip{u} = index.constant {stride*u} : index
    %pos{u} = index.add %offset, %skip{u} : index
    %at{u} = index.assume %pos{u} [range(%pos{u}, 0, {k - width})] : index
    %w{u} = vector.load %wv[%row, %at{u}] : view<{n}x{k}x{wt}> -> vector<{width}x{wt}>
    %x{u} = vector.load %xv[%at{u}] : view<{k}xf32> -> vector<{width}xf32>''')
    acc = '%cur'
    for u in range(unroll):
        if packed and not small:
            # Issue all load pairs first. Limit unpack lookahead to two
            # vectors so later weight waits don't stall earlier FMAs.
            if u % 2 == 0:
                print('    scf.schedule.fence')
            # Each little-endian word holds two high halves. Restore the
            # original F32 bits without converting or rounding a float.
            print(f'    %pairs{u} = vector.bitcast %w{u} : vector<4xi16> to vector<2xi32>')
        for j in range(width):
            p = f'%f{u}_{j}'
            if not packed:
                print(f'    {p}w = vector.extract %w{u}[{j}] : vector<{width}xf32> -> f32')
            else:
                word = f'%pair{u}_{j // 2}'
                if small:
                    print(f'''    {p}half = vector.extract %w{u}[0] : vector<1xi16> -> i16
    {word} = scalar.extui {p}half : i16 to i32''')
                elif j % 2 == 0:
                    print(f'    {word} = vector.extract %pairs{u}[{j // 2}] : vector<2xi32> -> i32')
                op, arg = ('andi', '%mask') if j % 2 else ('shli', '%shift')
                print(f'''    {p}bits = scalar.{op} {word}, {arg} : i32
    {p}w = scalar.bitcast {p}bits : i32 to f32''')
            print(f'''    {p}x = vector.extract %x{u}[{j}] : vector<{width}xf32> -> f32
    {p} = scalar.fmaf {p}w, {p}x, {acc} : f32''')
            acc = p
    print(f'    scf.yield {acc} : f32\n  }}')
    value = reduce_sum('%acc', 32)
    if small:
        print(f'''  %c32 = index.constant 32 : index
  %c8 = index.constant 8 : index
  %wave = index.div %tid, %c32 : index
  %wlane = index.rem %tid, %c32 : index
  %wlead = index.cmp eq, %wlane, %zero : index
  %bytes = index.constant 32 : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %sums = buffer.view %lds[%off] : buffer -> view<8xf32>
  scf.if %wlead {{
    view.store {value}, %sums[%wave] : f32, view<8xf32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %slot = index.rem %tid, %c8 : index
  %partial = view.load %sums[%slot] : view<8xf32> -> f32''')
        value = reduce_sum('%partial', 8, 'fold')
    store(n, value)


def paired_inputs(name, n, aux, threads, palette):
    # Both matrices consume the same mix_pre result, in Q8 and F32.
    # Schedule independent waves together, keeping each weight stream linear.
    per_group = threads // 32
    begin(name, 'w q d y router x logits', (n + aux) // per_group, threads)
    cut = (aux if palette else n) // per_group
    cmp = 'ult' if palette else 'uge'
    print(f'''  %cut = index.constant {cut} : index
  %is_router = index.cmp {cmp}, %wg, %cut : index
  %second = index.sub %wg, %cut : index
  scf.if %is_router {{''')
    fmv_body(3072, aux, True, threads, '%wg' if palette else '%second', '%off', '%router', '%logits')
    print('  } else {')
    qmv_body(3072, n, 1, threads, 2, palette, '%second' if palette else '%wg')
    print('  }')
    end()


def quantize(heads, count, col, value, width=1, *, head='%bx'):
    # One 32-element activation group occupies a wave for scalar
    # producers, or eight adjacent lanes for the float4 MLA accumulator.
    peak = None
    for i in range(width):
        x = value
        if width > 1:
            x = f'%elt{i}'
            print(f'  {x} = vector.extract {value}[{i}] : vector<4xf32> -> f32')
        print(f'  %abs{i} = scalar.absf {x} : f32')
        if peak:
            print(f'  %peak{i} = scalar.maxnumf {peak}, %abs{i} : f32')
            peak = f'%peak{i}'
        else:
            peak = '%abs0'
    if width == 1:
        print(f'  %amax = kernel.subgroup.reduce<maxnumf> {peak} : f32')
        peak = '%amax'
    else:
        print('  %wave32 = scalar.constant 32 : i32')
        for step in (4, 2, 1):
            print(f'''  %dist{step} = scalar.constant {step} : i32
  %peer{step}, %ok{step} = kernel.subgroup.shuffle<xor> {peak}, %dist{step}, %wave32 : f32, i32, i32
  %peak_{step} = scalar.maxnumf {peak}, %peer{step} : f32''')
            peak = f'%peak_{step}'
    print(f'''  %limit = scalar.constant 127.0 : f32
  %qzero = scalar.constant 0.0 : f32
  %unity = scalar.constant 1.0 : f32
  %scale = scalar.divf {peak}, %limit : f32
  %nz = scalar.cmpf ogt, %scale, %qzero : f32
  %divisor = scf.select %nz, %scale, %unity : f32
  %bias = scalar.constant 12582912.0 : f32
  %group_size = index.constant {32//width} : index
  %where = index.rem {col}, %group_size : index
  %first = index.cmp eq, %where, %c0 : index
  scf.if %first {{
    %block = index.div {col}, %group_size : index
    view.store %scale, %dv[{head}, %block] : f32, view<{heads}x{count//32}xf32>
  }}''')
    for i in range(width):
        x = value if width == 1 else f'%elt{i}'
        print(f'''  %norm{i} = scalar.divf {x}, %divisor : f32
  %round{i} = scalar.addf %norm{i}, %bias : f32
  %bits{i} = scalar.bitcast %round{i} : f32 to i32
  %code{i} = scalar.trunci %bits{i} : i32 to i8
  view.store %code{i}, %codesv[{head}, {col}, {i}] : i8, view<{heads}x{count//width}x{width}xi8>''')


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def frequency(heads, pair_index):
    # The reference rounds theta_scale to float *before* raising it to the
    # pair index.
    step = f32((1e7 if heads == 32 else 1e4) ** (-1 / 32))
    print('  %freq0 = scalar.constant 1.0 : f32')
    for i in range(1, 32):
        print(f'''  %idx{i} = index.constant {i} : index
  %match{i} = index.cmp eq, {pair_index}, %idx{i} : index
  %rate{i} = scalar.constant {f32(step ** i)} : f32
  %freq{i} = scf.select %match{i}, %rate{i}, %freq{i-1} : f32''')
    print('''  %inv_tau = scalar.constant 0.15915494309189535 : f32
  %tau_hi = scalar.constant 6.2831854820251465 : f32
  %tau_lo = scalar.constant -1.748455600074497e-7 : f32
  %turnhalf = scalar.constant 0.5 : f32''')


def turn(pos, a, b, t=''):
    # Retain the rounded product pos*freq and reduce by split 2pi to keep
    # sin/cos accurate even for million-token positions.
    print(f'''  %posf{t} = scalar.sitofp {pos} : i32 to f32
  %angle{t} = scalar.mulf %posf{t}, %freq31 : f32
  %cycles{t} = scalar.fmaf %angle{t}, %inv_tau, %turnhalf : f32
  %n{t} = scalar.fptosi %cycles{t} : f32 to i32
  %nf{t} = scalar.sitofp %n{t} : i32 to f32
  %minus{t} = scalar.negf %nf{t} : f32
  %remainder{t} = scalar.fmaf %minus{t}, %tau_hi, %angle{t} : f32
  %theta{t} = scalar.fmaf %minus{t}, %tau_lo, %remainder{t} : f32
  %cos{t} = scalar.cosf<afn> %theta{t} : f32
  %sin{t} = scalar.sinf<afn> %theta{t} : f32
  %bs{t} = scalar.mulf {b}, %sin{t} : f32
  %bc{t} = scalar.mulf {b}, %cos{t} : f32
  %mbs{t} = scalar.negf %bs{t} : f32
  %ra{t} = scalar.fmaf {a}, %cos{t}, %mbs{t} : f32
  %rb{t} = scalar.fmaf {a}, %sin{t}, %bc{t} : f32''')


def packed_token(groups, token='%tokenrow', emit=print):
    # Where a token's codes and scales go in the layout of wmma_pack: 32-token
    # tiles of K groups, in slabs of 1024 tokens that start where the plain
    # rows of those tokens would. Views are per tile.
    emit(f"""  %pt32 = index.constant 32 : index
  %pt1024 = index.constant 1024 : index
  %pt16 = index.constant 16 : index
  %pt2 = index.constant 2 : index
  %ptslab = index.div {token}, %pt1024 : index
  %ptin = index.rem {token}, %pt1024 : index
  %pttile = index.div %ptin, %pt32 : index
  %ptlocal = index.rem %ptin, %pt32 : index
  %ptstrip = index.div %ptlocal, %pt16 : index
  %ptparity = index.rem %ptlocal, %pt2 : index
  %ptpair = index.rem %ptlocal, %pt16 : index
  %ptreg = index.div %ptpair, %pt2 : index
  %ptcs = index.constant {1024*32768} : offset
  %ptct = index.constant {groups*1024} : offset
  %ptds = index.constant {1024*4096} : offset
  %ptdt = index.constant {groups*128} : offset
  %ptc0 = index.scale %ptslab, %ptcs : index, offset -> offset
  %ptc1 = index.scale %pttile, %ptct : index, offset -> offset
  %ptcodes = index.add %ptc0, %ptc1 : offset
  %ptd0 = index.scale %ptslab, %ptds : index, offset -> offset
  %ptd1 = index.scale %pttile, %ptdt : index, offset -> offset
  %ptscales = index.add %ptd0, %ptd1 : offset""")


if __name__ == '__main__':
    embed()
    blocked_bf16('bfmv_router', 512, 3072)
    blocked_bf16('bfmv_ix_blocked', 2048, 1024)
    pack(24576)
    pack(32768)
    for k, n in Q8:
        qmv(k, n)
    for k in (3072, 6144):
        qmv(k, 3072)
    paired_inputs('ffn_inputs', 4608, 512, 128, False)
    paired_inputs('pal_ffn_inputs', 4608, 512, 64, True)
    paired_inputs('ix_inputs', 9792, 128, 128, False)
    for n in (4608, 120832):
        qmv(3072, n, palette=True)
    qmv(1536, 3072, 2)
    for k, n in HEADS:
        for h in (32, 64):
            qmv(k, n, h)
    for k, n in F32:
        fmv(k, n)
    for k, n in BF16:
        fmv(k, n, packed=True)
