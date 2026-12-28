"""Emit HY4 absorbed MLA for a wave32 GPU."""

import struct
import dense
from dense import quantize
import mix
import swa_matrix

# Keep 4096 rows of rewind history in addition to the live 512-key window.
SWA_RING = 4096 + 512


def begin(name, heads, grid, threads, *, batched=False, queries=1, **buffers):
    symbol = f'{name}_{heads}'
    if batched:
        symbol = 'batched_' + symbol
    else:
        batched = name in ('split', 'store', 'short', 'gate')
    args = ', '.join(f'%{k}: buffer' for k in buffers)
    print(f'''kernel.def export("{symbol}") @{symbol}() {{
  %nx = index.constant {grid[0]} : index
  %ny = index.constant {grid[1]} : index
  %one = index.constant 1 : index
  %tokens = index.constant {dense.PREFILL_ROWS // queries if batched else 1} : index
  %threads = index.constant {threads} : index
  kernel.launch.config workgroups(%nx, %ny, %tokens) workgroup_size(%threads, %one, %one) : index
}} launch({args}) {{
  %off = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c32 = index.constant 32 : index
  %tid = kernel.workitem.id<x> : index''')
    if grid[0] > 1:
        print('  %bx = kernel.workgroup.id<x> : index')
    if grid[1] > 1:
        print('  %by = kernel.workgroup.id<y> : index')
    # Z selects a scratch row. With a sliced base and a single row the
    # drafter still uses offset zero. KV storage and weights stay shared.
    if batched:
        print('  %tokenrow = kernel.workgroup.id<z> : index')
        # Both head counts use the same scratch pitch, including space for
        # the drafter's extra chunk. Within a slot keep the serial layout.
        strides = {'codes': 32768, 'd': 4096, 'state': 6464, 'keys': 2049 * 4,
                   'partials': 32 * 65 * 514 * 4}
    for arg, view in buffers.items():
        if view:
            offset = '%off'
            if batched and arg not in ('cache', 'sinks', 'norm'):
                stride = queries * strides.get(arg, 32768 * 4)
                offset = f'%{arg}off'
                print(f'''  %{arg}bytes = index.constant {stride} : offset
  {offset} = index.scale %tokenrow, %{arg}bytes : index, offset -> offset''')
            print(f'  %{arg}v = buffer.view %{arg}[{offset}] : buffer -> view<{view}>')


def end():
    print('  kernel.return\n}\n')


def position():
    print('''  %pos_raw = view.load %statev[0] : view<2xi32> -> i32
  %pos = scalar.assume %pos_raw [range(%pos_raw, 0, 1048575)] : i32
  %p = index.cast %pos : i32 to index''')


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def rotate(heads, pair_index='%tid'):
    # The reference rounds theta_scale to float *before* raising it to the
    # pair index. Retain the rounded product pos*freq and reduce by split 2pi
    # to keep sin/cos accurate even for million-token positions.
    step = f32((1e7 if heads == 32 else 1e4) ** (-1 / 32))
    print('  %freq0 = scalar.constant 1.0 : f32')
    for i in range(1, 32):
        print(f'''  %idx{i} = index.constant {i} : index
  %match{i} = index.cmp eq, {pair_index}, %idx{i} : index
  %rate{i} = scalar.constant {f32(step ** i)} : f32
  %freq{i} = scf.select %match{i}, %rate{i}, %freq{i-1} : f32''')
    print('''  %posf = scalar.sitofp %pos : i32 to f32
  %angle = scalar.mulf %posf, %freq31 : f32
  %inv_tau = scalar.constant 0.15915494309189535 : f32
  %tau_hi = scalar.constant 6.2831854820251465 : f32
  %tau_lo = scalar.constant -1.748455600074497e-7 : f32
  %half = scalar.constant 0.5 : f32
  %cycles = scalar.fmaf %angle, %inv_tau, %half : f32
  %n = scalar.fptosi %cycles : f32 to i32
  %nf = scalar.sitofp %n : i32 to f32
  %minus = scalar.negf %nf : f32
  %remainder = scalar.fmaf %minus, %tau_hi, %angle : f32
  %theta = scalar.fmaf %minus, %tau_lo, %remainder : f32
  %cos = scalar.cosf<afn> %theta : f32
  %sin = scalar.sinf<afn> %theta : f32
  %a = vector.extract %pair[0] : vector<2xf32> -> f32
  %b = vector.extract %pair[1] : vector<2xf32> -> f32
  %bs = scalar.mulf %b, %sin : f32
  %bc = scalar.mulf %b, %cos : f32
  %mbs = scalar.negf %bs : f32
  %ra = scalar.fmaf %a, %cos, %mbs : f32
  %rb = scalar.fmaf %a, %sin, %bc : f32''')



def split(h):
    begin('split', h, (h, 1), 224, q=f'{h}x4x32x2xf32', codes=f'{h}x192x1xi8', d=f'{h}x6xf32',
          rope=f'{h}x32x2xf32', state='2xi32')
    print('''  %rotary = index.cmp ult, %tid, %c32 : index
  scf.if %rotary {
  %lane = index.assume %tid [range(%tid, 0, 31)] : index''')
    position()
    print(f'  %pair = vector.load %qv[%bx, 3, %lane, 0] : view<{h}x4x32x2xf32> -> vector<2xf32>')
    rotate(h)
    print(f'''  view.store %ra, %ropev[%bx, %lane, 0] : f32, view<{h}x32x2xf32>
  view.store %rb, %ropev[%bx, %lane, 1] : f32, view<{h}x32x2xf32>
  }} else {{
  %raw = index.sub %tid, %c32 : index
  %at = index.assume %raw [range(%raw, 0, 191)] : index
  %src = buffer.view %q[%qoff] : buffer -> view<{h}x256xf32>
  %nope = view.load %src[%bx, %at] : view<{h}x256xf32> -> f32''')
    quantize(h, 192, '%at', '%nope')
    print('  }')
    end()


def warp_sum(start, tag):
    # Same butterfly as Maya, including the order of the five additions.
    v = start
    print(f'  %{tag}_width = scalar.constant 32 : i32')
    for d in (16, 8, 4, 2, 1):
        print(f'''  %{tag}_d{d} = scalar.constant {d} : i32
  %{tag}_x{d}, %{tag}_valid{d} = kernel.subgroup.shuffle<xor> {v}, %{tag}_d{d}, %{tag}_width : f32, i32, i32
  %{tag}{d} = scalar.addf {v}, %{tag}_x{d} : f32''')
        v = f'%{tag}{d}'
    return v


def store(h, capacity):
    begin('b6_store' if capacity == 1 else 'store', h, (1, 1), 256, kv='576xf32', norm='512xf32',
          cache=f'{capacity}x576xf16', state='2xi32')
    store_body(h, capacity)
    end()


def prepare(h, capacity):
    # Query RMS and KV consume disjoint parts of the scalar projection.
    k = mix.Kernel(f'prepare_{h}', 2, 256, x='4x256', w='4x256', y='4x256' if h == 32 else None,
                   **mix.packed(4), kv=None, norm=None, cache=None, state=None)
    with k.when(k.expr(f'index.cmp eq, {k.b}, {k.const(0)} : index')):
        mix.rms_body(k, 4)
    k.emit_body()
    print(f'''  %off = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c32 = index.constant 32 : index
  %tid = kernel.workitem.id<x> : index
  %kvv = buffer.view %kv[%off] : buffer -> view<576xf32>
  %normv = buffer.view %norm[%off] : buffer -> view<512xf32>
  %cachev = buffer.view %cache[%off] : buffer -> view<{capacity}x576xf16>
  %statev = buffer.view %state[%off] : buffer -> view<2xi32>
  %second = index.cmp eq, {k.b}, %c1 : index
  scf.if %second {{''')
    store_body(h, capacity)
    print('  }')
    end()


def store_body(h, capacity):
    position()
    print(f'''  %capacity = index.constant {capacity} : index
  %slot = index.rem %p, %capacity : index
  %c256 = index.constant 256 : index
  %upper = index.add %tid, %c256 : index
  %x0 = view.load %kvv[%tid] : view<576xf32> -> f32
  %x1 = view.load %kvv[%upper] : view<576xf32> -> f32
  %w0 = view.load %normv[%tid] : view<512xf32> -> f32
  %w1 = view.load %normv[%upper] : view<512xf32> -> f32
  %sq = scalar.mulf %x0, %x0 : f32
  %ss = scalar.fmaf %x1, %x1, %sq : f32''')
    s = warp_sum('%ss', 'ws')
    print(f'''  %bytes = index.constant 32 : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %sums = buffer.view %lds[%off] : buffer -> view<8xf32>
  %wave = index.div %tid, %c32 : index
  %lane = index.rem %tid, %c32 : index
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {{
    view.store {s}, %sums[%wave] : f32, view<8xf32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %c8 = index.constant 8 : index
  %sub = index.rem %lane, %c8 : index
  %subtotal = view.load %sums[%sub] : view<8xf32> -> f32''')
    # Each eight-lane group has a copy of the eight wave sums.
    v = '%subtotal'
    for d in (4, 2, 1):
        print(f'''  %other{d}, %ok{d} = kernel.subgroup.shuffle<xor> {v}, %ws_d{d}, %ws_width : f32, i32, i32
  %sum{d} = scalar.addf {v}, %other{d} : f32''')
        v = f'%sum{d}'
    print('''  %invk = scalar.constant 0.001953125 : f32
  %eps = scalar.constant 1.0e-5 : f32
  %stable = scalar.fmaf %sum1, %invk, %eps : f32
  %r = scalar.rsqrtf %stable : f32''')
    for i, index in enumerate(('%tid', '%upper')):
        print(f'''  %scaled{i} = scalar.mulf %x{i}, %r : f32
  %y{i} = scalar.mulf %scaled{i}, %w{i} : f32
  %yh{i} = scalar.fptrunc %y{i} : f32 to f16
  view.store %yh{i}, %cachev[%slot, {index}] : f16, view<{capacity}x576xf16>''')
    print('''  %rot = index.cmp ult, %tid, %c32 : index
  scf.if %rot {
    %c512 = index.constant 512 : index
    %ix = index.madd %lane, %c2, %c512 : index
    %iy = index.add %ix, %c1 : index
    %pair = vector.load %kvv[%ix] : view<576xf32> -> vector<2xf32>''')
    rotate(h)
    print(f'''    %ah = scalar.fptrunc %ra : f32 to f16
    %bh = scalar.fptrunc %rb : f32 to f16
    view.store %ah, %cachev[%slot, %ix] : f16, view<{capacity}x576xf16>
    view.store %bh, %cachev[%slot, %iy] : f16, view<{capacity}x576xf16>
  }}''')


def key_count(h, short=False, draft=False):
    if h == 32:
        bounds = '0, 128' if short else ('1, 2054' if draft else '1, 2048')
        print(f'''  %count_raw = view.load %keysv[0] : view<{2055 if draft else 2049}xi32> -> i32
  %count = scalar.assume %count_raw [range(%count_raw, {bounds})] : i32
  %nk = index.cast %count : i32 to index''')
    else:
        position()
        print('''  %c512 = index.constant 512 : index
  %seen = index.add %p, %c1 : index
  %nk = index.min %seen, %c512 : index''')


def attend(h, capacity, chunks, *, batched=False, variant='attend'):
    cache = f'{capacity}x9x32x2xf16'
    part = f'{h}x{chunks}x514xf32'
    draft = chunks == 65
    group = {'pair': 2, 'quad': 4}.get(variant, 1)
    begin('df_attend' if draft else variant, h, (chunks, h // group), 32, batched=batched,
          qabs=f'{h}x8x32x2xf32', rope=f'{h}x32x2xf32',
          cache=cache, state='2xi32' if h == 64 else None, keys=('2055xi32' if draft else '2049xi32') if h == 32 else None,
          sinks=None, partials=part)
    key_count(h, draft=draft)
    # One row in flight keeps the four-head path within the VGPR budget.
    depth = 2 if group==2 else 1
    attend_chunk(h, cache, part, depth, draft=draft, group=group)
    end()


def fold_helpers():
    # FP32 multiply-add that reads one half of an FP16 pair directly. The
    # conversion is exact, so results match a separate one. Also used by
    # sparse_wmma.py, which is assembled into the same module.
    reg = 'reg<amdgpu.vgpr x1>'
    for half in ('lo', 'hi'):
        print(f'''low.func.def inline target<amdgpu.rdna3_5.core> @mla_fold_{half}(%pair: {reg}, %x: {reg}, %acc: {reg}) -> ({reg}) asm {{
  %r = v_fma_mix_f32_f16{half}_f32_f32 %pair, %x, %acc
  return %r
}}''')


def fold(out, pair, k, x, acc):
    print(f"      {out} = low.invoke @mla_fold_{('lo', 'hi')[k]}({pair}, {x}, {acc}) : (vector<2xf16>, f32, f32) -> (f32)")


def attend_chunk(h, cache, part, depth, *, local=False, draft=False, group=1, twin=False):
    # One wave = one head tile x 32 keys. Lane l owns pairs [64*i + 2*l : +2].
    # The first eight pairs are both K and V; keep the loaded row live across
    # the reduction instead of reading the latent twice.
    head, chunk, lane = ('%bx', '%wave', '%lane') if local else ('%by', '%bx', '%tid')
    heads = (head, head) if twin else (head,)
    shared = local and group>1
    if group>1:
        # All heads of a token share the same gather list; different tokens
        # do not. Convert each latent just once, without reordering softmax.
        print(f'  %span = index.constant {group} : index')
        print(f'  %head0 = index.mul {head}, %span : index')
        for i in range(1,group):
            print(f'  %head{i} = index.add %head{i-1}, %c1 : index')
        heads = tuple(f'%head{i}' for i in range(group))
    # A tile launches enough chunks for its longest row. Use this row's
    # count here and in combine_chunks so surplus chunks are never read.
    print(f'  %start = index.mul {chunk}, %c32 : index')
    if twin:
        # Two adjacent queries share a 32-key chunk until SWA saturates.
        # Afterwards the two ordered recurrences overlap in 31 of 33 keys.
        print("""  %stop0 = index.max %first_count, %start : index
  %stop1 = index.max %last_count, %start : index
  %left0 = index.sub %stop0, %start : index
  %left1 = index.sub %stop1, %start : index
  %nt0 = index.min %left0, %c32 : index
  %nt1 = index.min %left1, %c32 : index
  %nt = index.add %nt1, %shift : index""")
    elif shared:
        # Empty waves must also participate in each LDS handoff.
        print("""  %stop = index.max %nk, %start : index
  %left = index.sub %stop, %start : index
  %nt = index.min %left, %c32 : index""")
    else:
        print("""  %live = index.cmp ult, %start, %nk : index
  scf.if %live {
    %left = index.sub %nk, %start : index
    %nt = index.min %left, %c32 : index""")
    print(f'''
    %zero = scalar.constant 0.0 : f32
    %neg = scalar.constant -3.0e38 : f32
    %z2 = vector.splat %zero : vector<2xf32>
    %score_scale = scalar.constant 0.0625 : f32''')
    if h == 32:
        # Gather the entire position list in one coalesced wave load.
        print(f'''    %entry = index.add %start, {lane} : index
    %entry1 = index.add %entry, %c1 : index
    %key = index.min %entry1, %nk : index
    %mypos = view.load %keysv[%key] : view<{2055 if draft else 2049}xi32> -> i32''')
    else:
        print(f'''    %ring = index.constant {SWA_RING} : index
    %lo = index.sub %seen, {'%first_count' if twin else '%nk'} : index
    %row0 = index.add %lo, %start : index''')
    for g, query_head in enumerate(heads):
        suffix = 'next' if twin and g else ''
        for j in range(9):
            q = 9*g + j
            if j < 8:
                print(f'    %query{q} = vector.load %qabsv{suffix}[{query_head}, {j}, {lane}, 0] : view<{h}x8x32x2xf32> -> vector<2xf32>')
            else:
                print(f'    %query{q} = vector.load %ropev{suffix}[{query_head}, {lane}, 0] : view<{h}x32x2xf32> -> vector<2xf32>')
            for k in range(2):
                print(f'    %q{q}_{k} = vector.extract %query{q}[{k}] : vector<2xf32> -> f32')
    results, init, types = [], [], []
    for g in range(len(heads)):
        results.extend([f'%mx{g}', f'%den{g}'])
        init.extend([f'%m{g} = %neg : f32', f'%l{g} = %zero : f32'])
        types.extend(['f32', 'f32'])
        for i in range(8):
            results.append(f'%o{g}_{i}')
            init.append(f'%acc{g}_{i} = %z2 : vector<2xf32>')
            types.append('vector<2xf32>')
    # Issue independent reads and dot products ahead of the ordered
    # recurrences. The paired wave trades two read slots for another head.
    signature = ', '.join(types)
    print(f'''    %depth = index.constant {depth} : index
    {', '.join(results)} = scf.for %iter = [%c0 to %nt step %depth]({', '.join(init)}) -> ({signature}) {{''')
    for r in range(depth):
        # A partial final group reads a valid row but never commits it.
        print(f'''      %off{r} = index.constant {r} : index
      %at{r} = index.add %iter, %off{r} : index
      %active{r} = index.cmp ult, %at{r}, %nt : index
      %j{r} = scf.select %active{r}, %at{r}, %iter : index''')
        if h == 32:
            print(f'''      %src{r} = index.cast %j{r} : index to i32
      %raw{r} = kernel.subgroup.broadcast %mypos from %src{r} : i32, i32
      %row{r} = scalar.assume %raw{r} [range(%raw{r}, 0, 1048575)] : i32
      %slot{r} = index.cast %row{r} : i32 to index''')
        else:
            print(f'''      %raw{r} = index.add %row0, %j{r} : index
      %abs{r} = index.assume %raw{r} [range(%raw{r}, 0, 1048575)] : index
      %slot{r} = index.rem %abs{r}, %ring : index''')
        for j in range(9):
            print(f'      %half{r}_{j} = vector.load %cachev[%slot{r}, {j}, {lane}, 0] : view<{cache}> -> vector<2xf16>')
    for r in range(depth):
        dots = ['%zero'] * len(heads)
        for j in range(9):
            for k in (1, 0):
                for g, prev in enumerate(dots):
                    dot = f'%dot{r}_{g}_{j}_{k}'
                    fold(dot, f'%half{r}_{j}', k, f'%q{9*g+j}_{k}', prev)
                    dots[g] = dot
        for g, dot in enumerate(dots):
            score = warp_sum(dot, f'dot{r}_{g}_sum')
            if twin:
                if not g:
                    print(f'      %use{r}_0 = index.cmp ult, %at{r}, %nt0 : index')
                else:
                    print(f"""      %past{r} = index.cmp uge, %at{r}, %shift : index
      %use{r}_1 = scalar.andi %past{r}, %active{r} : i1""")
                print(f"""      %rawscore{r}_{g} = scalar.mulf {score}, %score_scale : f32
      %score{r}_{g} = scf.select %use{r}_{g}, %rawscore{r}_{g}, %neg : f32""")
            elif r:
                # Mask padded keys after a valid first key: correction = 1,
                # probability = 0, without 16 selects per accumulator.
                print(f'''      %rawscore{r}_{g} = scalar.mulf {score}, %score_scale : f32
      %score{r}_{g} = scf.select %active{r}, %rawscore{r}_{g}, %neg : f32''')
            else:
                print(f'      %score{r}_{g} = scalar.mulf {score}, %score_scale : f32')
    carry = []
    for g in range(len(heads)):
        m, den = f'%m{g}', f'%l{g}'
        acc = [f'%acc{g}_{i}' for i in range(8)]
        for r in range(depth):
            t = f'{r}_{g}'
            print(f'''      %next{t} = scalar.maxnumf %score{t}, {m} : f32
      %diff{t} = scalar.subf {m}, %next{t} : f32
      %shift{t} = scalar.subf %score{t}, %next{t} : f32
      %corr{t} = scalar.expf<afn> %diff{t} : f32
      %prob{t} = scalar.expf<afn> %shift{t} : f32
      %ls{t} = scalar.fmaf {den}, %corr{t}, %prob{t} : f32
      %cv{t} = vector.splat %corr{t} : vector<2xf32>''')
            for i in range(8):
                print(f'      %old{t}_{i} = vector.mulf {acc[i]}, %cv{t} : vector<2xf32>')
                for k in range(2):
                    print(f'      %old{t}_{i}_{k} = vector.extract %old{t}_{i}[{k}] : vector<2xf32> -> f32')
                    fold(f'%new{t}_{i}_{k}', f'%half{r}_{i}', k, f'%prob{t}', f'%old{t}_{i}_{k}')
                print(f'      %new{t}_{i} = vector.from_elements %new{t}_{i}_0, %new{t}_{i}_1 : vector<2xf32>')
            m, den = f'%next{t}', f'%ls{t}'
            acc = [f'%new{t}_{i}' for i in range(8)]
        carry.extend([m, den, *acc])
    print(f"""      scf.yield {', '.join(carry)} : {signature}
    }}
    %leader = index.cmp eq, {lane}, %c0 : index""")
    if shared:
        parallel_combine(part)
        return
    if twin:
        twin_combine(part)
        return
    print('    scf.if %leader {')
    dests = ('%c0',) if local else heads
    for g, dst in enumerate(dests):
        print(f'''      view.store %mx{g}, %partialsv[{dst}, {chunk}, 0] : f32, view<{part}>
      view.store %den{g}, %partialsv[{dst}, {chunk}, 1] : f32, view<{part}>''')
    print('    }')
    for i in range(8):
        print(f'''    %base{i} = index.constant {(4 if local else 2) + i*64} : index
    %dst{i} = index.madd {lane}, %c2, %base{i} : index''')
        for g, dst in enumerate(dests):
            print(f'    vector.store %o{g}_{i}, %partialsv[{dst}, {chunk}, %dst{i}] : vector<2xf32>, view<{part}>')
    print('  }')


def combine(h, chunks, *, raw=False, batched=False):
    part = f'{h}x{chunks}x514xf32'
    draft = chunks == 65
    name = 'b6_context' if raw else 'df_combine' if draft else 'combine'
    outputs = {'latent': f'{h}x128x4xf32'} if raw else {'codes': f'{h}x128x4xi8', 'd': f'{h}x16xf32'}
    begin(name, h, (h, 1), 128, batched=batched, partials=part, state='2xi32' if h == 64 else None,
          keys=('2055xi32' if draft else '2049xi32') if h == 32 else None, sinks=f'{h}xf32', **outputs)
    key_count(h, draft=draft)
    print('  %lane = index.rem %tid, %c32 : index')
    combine_chunks(h, chunks, part, raw=raw)
    end()


def parallel_combine(part):
    # All sixteen (max, denominator) pairs stay resident. Exchange the
    # value vectors eight chunks at a time so both heads reduce in parallel
    # without exceeding 64 KiB or changing the order of the FP32 FMAs.
    print("""  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c128 = index.constant 128 : index
  %c256 = index.constant 256 : index
  %local = index.rem %wave, %c8 : index
  %firstwaves = index.cmp ult, %wave, %c8 : index
  %writers = index.cmp ult, %tid, %c256 : index
  %wr = index.rem %tid, %c128 : index
  %channel = index.div %tid, %c128 : index
  %side = index.rem %channel, %c2 : index
  %col = index.mul %wr, %c4 : index
  %target0 = index.add %head0, %side : index
  %target = index.assume %target0 [range(%target0, 0, 63)] : index
  scf.if %leader {
    view.store %mx0, %summary[0, %wave, 0] : f32, view<2x16x2xf32>
    view.store %den0, %summary[0, %wave, 1] : f32, view<2x16x2xf32>
    view.store %mx1, %summary[1, %wave, 0] : f32, view<2x16x2xf32>
    view.store %den1, %summary[1, %wave, 1] : f32, view<2x16x2xf32>
  }
  %empty = vector.splat %zero : vector<4xf32>""")
    for half in (0,1):
        if half:
            print('  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
            print('  %lastwaves = index.cmp uge, %wave, %c8 : index')
        print('  scf.if %lastwaves {' if half else '  scf.if %firstwaves {')
        for i in range(8):
            print(f"""    %bias{half}_{i} = index.constant {64*i} : index
    %dst{half}_{i} = index.madd %lane, %c2, %bias{half}_{i} : index""")
            for h in range(2):
                print(f'    vector.store %o{h}_{i}, %partialsv[{h}, %local, %dst{half}_{i}] : vector<2xf32>, view<{part}>')
        print("""  }
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)""")
        if not half:
            print("""  %firstsum, %firstden, %peak1 = scf.if %writers -> (vector<4xf32>, f32, f32) {
    %idx = index.rem %lane, %c16 : index
    %peak = view.load %summary[%side, %idx, 0] : view<2x16x2xf32> -> f32
    %top = kernel.subgroup.reduce<maxnumf> %peak : f32
    %sink = view.load %sinksv[%target] : view<64xf32> -> f32
    %highest = scalar.maxnumf %sink, %top : f32
    %sdiff = scalar.subf %sink, %highest : f32
    %prior = scalar.expf<afn> %sdiff : f32""")
            acc, den, peak = '%empty', '%prior', '%highest'
        else:
            print('  scf.if %writers {')
            acc, den, peak = '%firstsum', '%firstden', '%peak1'
        for i in range(8):
            j = half*8+i
            print(f"""    %max{j} = view.load %summary[%side, {j}, 0] : view<2x16x2xf32> -> f32
    %length{j} = view.load %summary[%side, {j}, 1] : view<2x16x2xf32> -> f32
    %values{j} = vector.load %partialsv[%side, {i}, %col] : view<{part}> -> vector<4xf32>
    %delta{j} = scalar.subf %max{j}, {peak} : f32
    %factor{j} = scalar.expf<afn> %delta{j} : f32
    %fv{j} = vector.splat %factor{j} : vector<4xf32>
    %ds{j} = scalar.fmaf %length{j}, %factor{j}, {den} : f32
    %vs{j} = vector.fmaf %values{j}, %fv{j}, {acc} : vector<4xf32>""")
            acc, den = f'%vs{j}', f'%ds{j}'
        if not half:
            print(f"""    scf.yield {acc}, {den}, {peak} : vector<4xf32>, f32, f32
  }} else {{
    scf.yield %empty, %zero, %zero : vector<4xf32>, f32, f32
  }}""")
    print(f"""    %dv4 = vector.splat {den} : vector<4xf32>
    %context = vector.divf {acc}, %dv4 : vector<4xf32>""")
    quantize(64,512,'%wr','%context',4,head='%target')
    print('  }')


def twin_combine(part):
    print(f"""  %c128 = index.constant 128 : index
  %writer = index.cmp ult, %tid, %c128 : index
  %writer_tid = index.rem %tid, %c128 : index
  scf.for %pass = [%c0 to %c2 step %c1] {{
    %pass1 = index.cmp eq, %pass, %c1 : index
    scf.if %leader {{
      %peak = scf.select %pass1, %mx1, %mx0 : f32
      %denom = scf.select %pass1, %den1, %den0 : f32
      view.store %peak, %partialsv[0, %wave, 0] : f32, view<{part}>
      view.store %denom, %partialsv[0, %wave, 1] : f32, view<{part}>
    }}""")
    for i in range(8):
        print(f"""    %base{i} = index.constant {4 + 64*i} : index
    %dst{i} = index.madd %lane, %c2, %base{i} : index
    %val{i} = scf.select %pass1, %o1_{i}, %o0_{i} : vector<2xf32>
    vector.store %val{i}, %partialsv[0, %wave, %dst{i}] : vector<2xf32>, view<{part}>""")
    print("""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.if %writer {""")
    print("""      %nk = scf.select %pass1, %last_count, %first_count : index
      %row = index.madd %tokenrow, %c2, %pass : index
      %qc = index.constant 32768 : offset
      %dc = index.constant 4096 : offset
      %qo = index.scale %row, %qc : index, offset -> offset
      %do = index.scale %row, %dc : index, offset -> offset
      %codesv = buffer.view %codes[%qo] : buffer -> view<64x128x4xi8>
      %dv = buffer.view %d[%do] : buffer -> view<64x16xf32>""")
    combine_chunks(64, 16, part, local=True, tid='%writer_tid')
    print("""    }
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  }""")


def shared_attention():
    cache, part = f'{SWA_RING}x9x32x2xf16', '2x8x512xf32'
    begin('share2',64,(32,1),512,batched=True,
          qabs='64x8x32x2xf32', rope='64x32x2xf32', cache=cache, state='2xi32',
          keys=None, sinks='64xf32', codes='64x128x4xi8', d='64x16xf32')
    key_count(64)
    print(f"""  %bytes = index.constant {2*8*512*4+2*16*2*4} : offset
  %meta = index.constant {2*8*512*4} : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %partialsv = buffer.view %lds[%off] : buffer -> view<{part}>
  %summary = buffer.view %lds[%meta] : buffer -> view<2x16x2xf32>
  %wave = index.div %tid, %c32 : index
  %lane = index.rem %tid, %c32 : index""")
    attend_chunk(64,cache,part,2,local=True,group=2)
    end()


def twin_attention():
    cache, part = f'{SWA_RING}x9x32x2xf16', '1x16x516xf32'
    begin('twin', 64, (64, 1), 512, batched=True, queries=2,
          qabs='64x8x32x2xf32', rope='64x32x2xf32', cache=cache, state='2xi32',
          keys=None, sinks='64xf32', codes=None, d=None)
    position()
    print(f"""  %pitch = index.constant 131072 : offset
  %qa2 = index.add %qabsoff, %pitch : offset
  %qr2 = index.add %ropeoff, %pitch : offset
  %qabsvnext = buffer.view %qabs[%qa2] : buffer -> view<64x8x32x2xf32>
  %ropevnext = buffer.view %rope[%qr2] : buffer -> view<64x32x2xf32>
  %c512 = index.constant 512 : index
  %seen = index.add %p, %c1 : index
  %later = index.add %p, %c2 : index
  %first_count = index.min %seen, %c512 : index
  %last_count = index.min %later, %c512 : index
  %full = index.cmp uge, %seen, %c512 : index
  %shift = scf.select %full, %c1, %c0 : index
  %bytes = index.constant {16*516*4} : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %partialsv = buffer.view %lds[%off] : buffer -> view<{part}>
  %wave = index.div %tid, %c32 : index
  %lane = index.rem %tid, %c32 : index""")
    attend_chunk(64, cache, part, 2, local=True, twin=True)
    end()


def fused_attention(h, capacity, chunks):
    # All chunks of one head share a workgroup: four waves for a short
    # prefix, or all sixteen waves of a sliding window, including wraps.
    # Each wave writes one chunk. Pad the two statistics to a float4 so
    # the 128 threads can read aligned vectors after the workgroup barrier.
    cache = f'{capacity}x9x32x2xf16'
    part = f'1x{chunks}x516xf32'
    short = chunks == 4
    begin('short' if short else 'flash', h, (h, 1), chunks*32, batched=not short,
          qabs=f'{h}x8x32x2xf32', rope=f'{h}x32x2xf32',
          cache=cache, state='2xi32' if h == 64 else None, keys='2049xi32' if h == 32 else None,
          sinks=f'{h}xf32', codes=f'{h}x128x4xi8', d=f'{h}x16xf32')
    key_count(h, short=short)
    print(f'''  %bytes = index.constant {chunks*516*4} : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %partialsv = buffer.view %lds[%off] : buffer -> view<{part}>
  %wave = index.div %tid, %c32 : index
  %lane = index.rem %tid, %c32 : index''')
    attend_chunk(h, cache, part, 4, local=True)
    print('  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
    if not short:
        # The same four waves combine in chunk order on both paths.
        print('''  %c128 = index.constant 128 : index
  %writer = index.cmp ult, %tid, %c128 : index
  scf.if %writer {
    %writer_tid = index.rem %tid, %c128 : index''')
    combine_chunks(h, chunks, part, local=True, tid='%tid' if short else '%writer_tid')
    if not short:
        print('  }')
    end()


def combine_chunks(h, chunks, part, *, local=False, raw=False, tid='%tid'):
    src = '%c0' if local else '%bx'
    offset = '%c4' if local else '%c2'
    schedule = '' if local else ' pipeline(%c4)'
    allow_empty = local and h == 32
    print('''  %init_zero = scalar.constant 0.0 : f32
  %z4 = vector.splat %init_zero : vector<4xf32>''')
    if allow_empty:
        # With only the sink present the value is zero; no LDS row was written.
        print('''  %has_keys = index.cmp ult, %c0, %nk : index
  %output = scf.if %has_keys -> (vector<4xf32>) {''')
    print(f'''  %c4 = index.constant 4 : index
  %c31 = index.constant 31 : index
  %padded = index.add %nk, %c31 : index
  %num = index.div %padded, %c32 : index
  %used = index.assume %num [range(%num, 1, {chunks})] : index
  %last = index.sub %used, %c1 : index
  %sink = view.load %sinksv[%bx] : view<{h}xf32> -> f32
  %i0 = index.min %lane, %last : index
  %m0 = view.load %partialsv[{src}, %i0, 0] : view<{part}> -> f32''')
    m = '%m0'
    # Keep the 32-head path's pairwise max before the wave reduction,
    # even when every upper lane clamps to the last active chunk.
    if h == 32:
        print(f'''  %nextlane = index.add %lane, %c32 : index
  %i1 = index.min %nextlane, %last : index
  %m1 = view.load %partialsv[{src}, %i1, 0] : view<{part}> -> f32
  %mpair = scalar.maxnumf %m0, %m1 : f32''')
        m = '%mpair'
        if chunks == 65:
            # The target's 2048 picks plus up to six draft positions.
            print(f'''  %mlast = view.load %partialsv[{src}, %last, 0] : view<{part}> -> f32
  %mdraft = scalar.maxnumf %mpair, %mlast : f32''')
            m = '%mdraft'
    print(f'''  %chunkmax = kernel.subgroup.reduce<maxnumf> {m} : f32
  %max = scalar.maxnumf %sink, %chunkmax : f32
  %sdiff = scalar.subf %sink, %max : f32
  %prior = scalar.expf<afn> %sdiff : f32
  %col = index.madd {tid}, %c4, {offset} : index
  %total, %sum = scf.for %chunk = [%c0 to %used step %c1](%acc_den = %prior : f32, %a = %z4 : vector<4xf32>) -> (f32, vector<4xf32>){schedule} {{
    %c = index.assume %chunk [range(%chunk, 0, {chunks-1})] : index
    %chunk_m = view.load %partialsv[{src}, %c, 0] : view<{part}> -> f32
    %chunk_l = view.load %partialsv[{src}, %c, 1] : view<{part}> -> f32
    %v = vector.load %partialsv[{src}, %c, %col] : view<{part}> -> vector<4xf32>
    %factor_diff = scalar.subf %chunk_m, %max : f32
    %factor = scalar.expf<afn> %factor_diff : f32
    %dnext = scalar.fmaf %chunk_l, %factor, %acc_den : f32
    %fv = vector.splat %factor : vector<4xf32>
    %anext = vector.fmaf %v, %fv, %a : vector<4xf32>
    scf.yield %dnext, %anext : f32, vector<4xf32>
  }}
  %denv = vector.splat %total : vector<4xf32>
  %y = vector.divf %sum, %denv : vector<4xf32>''')
    if allow_empty:
        print('''    scf.yield %y : vector<4xf32>
  } else {
    scf.yield %z4 : vector<4xf32>
  }''')
    if raw:
        # Add gated prefix attention to the full-precision context before V-B.
        for j in range(4):
            print(f'''  %val{j} = vector.extract %y[{j}] : vector<4xf32> -> f32
  view.store %val{j}, %latentv[%bx, %tid, {j}] : f32, view<{h}x128x4xf32>''')
    else:
        quantize(h, 512, tid, '%output' if allow_empty else '%y', 4)


def gate(h):
    view = f'{h}x256xf32'
    begin('gate', h, (h, 1), 256, x=view, g=view, codes=f'{h}x256x1xi8', d=f'{h}x8xf32')
    print(f'''  %value = view.load %xv[%bx, %tid] : view<{view}> -> f32
  %logit = view.load %gv[%bx, %tid] : view<{view}> -> f32''')
    gated(h, 256, '%tid')
    end()


def gated(h, width, col):
    print('''  %neg = scalar.negf %logit : f32
  %e = scalar.expf<afn> %neg : f32
  %one_f = scalar.constant 1.0 : f32
  %den = scalar.addf %one_f, %e : f32
  %sigmoid = scalar.divf %one_f, %den : f32
  %result = scalar.mulf %value, %sigmoid : f32''')
    quantize(h, width, col, '%result')


def project_v(h):
    # Two 16-lane dots per wave, two complete activation blocks per group.
    dense.begin(f'project_v_{h}', 'w q d g codes outscale', h*4, 1024)
    dense.qmv_body(512, 256, h, 1024, None, False, shared=True)
    print(f'''  %c0 = index.constant 0 : index
  %bx = index.add %wg, %c0 : index
  %valid = index.cmp ult, %tid, %rows : index
  scf.if %valid {{
    %col = index.assume %tid [range(%tid, 0, 63)] : index
    %value = view.load %values[%col] : view<64xf32> -> f32
    %gv = buffer.view %g[%off] : buffer -> view<{h*4}x64xf32>
    %codesv = buffer.view %codes[%off] : buffer -> view<{h*4}x64x1xi8>
    %dv = buffer.view %outscale[%off] : buffer -> view<{h*4}x2xf32>
    %logit = view.load %gv[%bx, %col] : view<{h*4}x64xf32> -> f32''')
    gated(h*4, 64, '%col')
    print('  }')
    end()


def project_q(h):
    # A 256-wide head spans six quantized blocks and two rotary half-rows.
    dense.begin(f'project_q_{h}', 'w q d codes outscale rope state', h*8, 1024)
    dense.qmv_body(1024, h*256, 1, 1024, None, False, shared=True)
    print(f'''  %c0 = index.constant 0 : index
  %c2 = index.constant 2 : index
  %c6 = index.constant 6 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %hid = index.div %wg, %c8 : index
  %segment = index.rem %wg, %c8 : index
  %rotary = index.cmp uge, %segment, %c6 : index
  scf.if %rotary {{
    %live = index.cmp ult, %tid, %c16 : index
    scf.if %live {{
      %local_pair = index.assume %tid [range(%tid, 0, 15)] : index
      %lane2 = index.mul %local_pair, %c2 : index
      %upper = index.rem %segment, %c2 : index
      %ri = index.madd %upper, %c16, %local_pair : index
      %pair = vector.load %values[%lane2] : view<32xf32> -> vector<2xf32>
      %ropev = buffer.view %rope[%off] : buffer -> view<{h}x32x2xf32>
      %statev = buffer.view %state[%off] : buffer -> view<2xi32>''')
    position()
    rotate(h, '%ri')
    print(f'''      view.store %ra, %ropev[%hid, %ri, 0] : f32, view<{h}x32x2xf32>
      view.store %rb, %ropev[%hid, %ri, 1] : f32, view<{h}x32x2xf32>
    }}
  }} else {{
    %firstwave = index.cmp ult, %tid, %rows : index
    scf.if %firstwave {{
      %value = view.load %values[%lane] : view<32xf32> -> f32
      %seg = index.assume %segment [range(%segment, 0, 5)] : index
      %bx = index.madd %hid, %c6, %seg : index
      %codesv = buffer.view %codes[%off] : buffer -> view<{h*6}x32x1xi8>
      %dv = buffer.view %outscale[%off] : buffer -> view<{h*6}x1xf32>''')
    quantize(h*6, 32, '%lane', '%value')
    print('    }\n  }')
    end()


fold_helpers()
# The correction cache has a separate pointer per slot, but uses absolute RoPE.
store(32, 1)
combine(32, 64, raw=True)
attend(32, 1048576, 65)
combine(32, 65)
for heads, capacity, chunks in ((32, 1048576, 64), (64, SWA_RING, 16)):
    split(heads)
    store(heads, capacity)
    prepare(heads, capacity)
    for batched in (False, True):
        attend(heads, capacity, chunks, batched=batched)
        combine(heads, chunks, batched=batched)
    if heads == 32:
        attend(heads, capacity, chunks, batched=True, variant='pair')
        attend(heads, capacity, chunks, batched=True, variant='quad')
    fused_attention(heads, capacity, 4)
    if heads == 64:
        fused_attention(heads, capacity, chunks)
        twin_attention()
        shared_attention()
        swa_matrix.attention(begin, end, position)
    gate(heads)
    project_q(heads)
    project_v(heads)
import sys as _sys
from fused_mla import emit_fs2_g4_d4_32 as _emit_fs2_g4_d4_32
_emit_fs2_g4_d4_32(_sys.modules[__name__])
