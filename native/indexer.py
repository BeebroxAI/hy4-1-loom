"""Emit HY4 Flash pooled indexing kernels for wave32."""

from dense import PREFILL_ROWS, WIDE_ROWS

POOL = '8192x32x32x4xf32'  # tile, dimension quartet, group in tile, component
Q = '16x32x4xf32'
SCORE = '262144xi32'       # IEEE float bits mapped to unsigned sort keys
KEYS = '2049xi32'          # count, then 511 groups of four and the causal tail


SCORE_ROWS = 16            # attentionRows in hy4.cpp: rows scored per pass


def begin(name, blocks, threads, constants, *, strides=None, row_major=False, **buffers):
    # row_major: rows are the fast launch axis and blocks the slow one, so
    # all rows of a pass use each block's data while it is cached.
    views = {'state': '2xi32', **buffers}
    args = ', '.join(f'%{n}_buf: buffer' for n in views)
    rows = (SCORE_ROWS if row_major else PREFILL_ROWS) if strides else 1
    grid = '%rows, %grid, %unit' if row_major else '%grid, %unit, %rows'
    block_axis, row_axis = ('y', 'x') if row_major else ('x', 'z')
    print(f'''kernel.def export("hy4_ix_{name}") @hy4_ix_{name}() {{
  %grid = index.constant {blocks} : index
  %block = index.constant {threads} : index
  %unit = index.constant 1 : index
  %rows = index.constant {rows} : index
  kernel.launch.config workgroups({grid}) workgroup_size(%block, %unit, %unit) : index
}} launch({args}) {{
  %off = index.constant 0 : offset
  %t = kernel.workitem.id<x> : index''')
    if blocks > 1:
        print(f'  %b = kernel.workgroup.id<{block_axis}> : index')
    if strides:
        print(f'  %zrow = kernel.workgroup.id<{row_axis}> : index')
    for c in constants:
        print(f'  %c{c} = index.constant {c} : index')
    for name, shape in views.items():
        offset = '%off'
        if strides and name in strides:
            offset = f'%{name}off'
            print(f'''  %{name}bytes = index.constant {strides[name]} : offset
  {offset} = index.scale %zrow, %{name}bytes : index, offset -> offset''')
        print(f'  %{name} = buffer.view %{name}_buf[{offset}] : buffer -> view<{shape}>')
    print('''  %pos = view.load %state[0] : view<2xi32> -> i32
  %pp = index.cast %pos : i32 to index
  %p = index.assume %pp [range(%pp, 0, 1048575)] : index''')


def end():
    print('  kernel.return\n}\n')


def dense(wide=False):
    strides = {'state': 6464, 'keys': 2049 * 4} if wide else None
    begin('dense_wide' if wide else 'dense', 8, 256, [0, 1, 256], strides=strides, keys=KEYS)
    print('''  %base = index.mul %b, %c256 : index
  %i = index.add %base, %t : index
  %first = index.cmp eq, %i, %c0 : index
  scf.if %first {
    %one = scalar.constant 1 : i32
    %n = scalar.addi %pos, %one : i32
    view.store %n, %keys[0] : i32, view<2049xi32>
  }
  %live = index.cmp ule, %i, %p : index
  scf.if %live {
    %j = index.add %i, %c1 : index
    %v = index.cast %i : index to i32
    view.store %v, %keys[%j] : i32, view<2049xi32>
  }''')
    end()


def angle():
    # Split 2*pi so range reduction stays accurate through position 1048575.
    print('''    %f = view.load %freq[%pair] : view<32xf32> -> f32
    %pf = scalar.sitofp %rotate_pos : i32 to f32
    %a = scalar.mulf %pf, %f : f32
    %turn = scalar.constant 0.15915494309189535 : f32
    %hi = scalar.constant 6.2831854820251465 : f32
    %lo = scalar.constant -1.7484555314695172e-7 : f32
    %turns = scalar.mulf %a, %turn : f32
    %nearest = scalar.roundf %turns : f32
    %neg = scalar.negf %nearest : f32
    %r0 = scalar.fmaf %neg, %hi, %a : f32
    %r1 = scalar.fmaf %neg, %lo, %r0 : f32
    %cos = scalar.cosf<afn> %r1 : f32
    %sin = scalar.sinf<afn> %r1 : f32''')


def wide_quartet(width, shape):
    # Align to absolute quartets, not tile slots. A multiple-of-four tile
    # finishes width/4 quartets and leaves exactly p%4 rows for the next one.
    # Each group owns a distinct ring bank, even across a wrap.
    print(f'''  %skip = index.rem %p, %c4 : index
  %first = index.div %p, %c4 : index
  %candidate = index.add %first, %b : index
  %bank = index.rem %candidate, %c1152 : index
  %base = index.mul %b, %c4 : index
  %tail = index.cmp eq, %base, %c{width} : index
  scf.if %tail {{
    %last = index.sub %base, %skip : index
    scf.for %j = [%c0 to %skip step %c1] {{
      %row = index.assume %j [range(%j, 0, 2)] : index
      %raw = index.add %last, %row : index
      %slot = index.assume %raw [range(%raw, 0, {width-1})] : index
      %val_tail = view.load %val[%slot, %t] : view<{shape}> -> f32
      %gate_tail = view.load %gate[%slot, %t] : view<{shape}> -> f32
      view.store %val_tail, %ring[%bank, %row, 0, %t] : f32, view<1152x3x2x128xf32>
      view.store %gate_tail, %ring[%bank, %row, 1, %t] : f32, view<1152x3x2x128xf32>
    }}
  }} else {{
    %group = index.assume %candidate [range(%candidate, 0, 262143)] : index
    %start = index.mul %group, %c4 : index
    %rotate_pos = index.cast %start : index to i32''')
    # Reuse pre-tile rows from the ring only for the leading partial
    # quartet. Keep incoming rows in registers while saving them for rewind.
    for j in range(3):
        print(f'''    %idx{j} = index.add %base, %c{j} : index
    %new{j} = index.cmp uge, %idx{j}, %skip : index
    %v{j}, %g{j} = scf.if %new{j} -> (f32, f32) {{
      %raw{j} = index.sub %idx{j}, %skip : index
      %slot{j} = index.assume %raw{j} [range(%raw{j}, 0, {width-1})] : index
      %val{j} = view.load %val[%slot{j}, %t] : view<{shape}> -> f32
      %gate{j} = view.load %gate[%slot{j}, %t] : view<{shape}> -> f32
      view.store %val{j}, %ring[%bank, {j}, 0, %t] : f32, view<1152x3x2x128xf32>
      view.store %gate{j}, %ring[%bank, {j}, 1, %t] : f32, view<1152x3x2x128xf32>
      scf.yield %val{j}, %gate{j} : f32, f32
    }} else {{
      %oldv{j} = view.load %ring[%bank, {j}, 0, %t] : view<1152x3x2x128xf32> -> f32
      %oldg{j} = view.load %ring[%bank, {j}, 1, %t] : view<1152x3x2x128xf32> -> f32
      scf.yield %oldv{j}, %oldg{j} : f32, f32
    }}''')
    print(f'''    %idx3 = index.add %base, %c3 : index
    %raw3 = index.sub %idx3, %skip : index
    %slot3 = index.assume %raw3 [range(%raw3, 0, {width-1})] : index
    %v3 = view.load %val[%slot3, %t] : view<{shape}> -> f32
    %g3 = view.load %gate[%slot3, %t] : view<{shape}> -> f32''')


def single_quartet():
    # Keep the first three inputs of each quartet for the full SWA ring.
    # Row three is consumed directly, including after a partial-prefix hit.
    print('''  %row = index.rem %p, %c4 : index
  %group = index.div %p, %c4 : index
  %bank = index.rem %group, %c1152 : index
  %v3 = view.load %val[%t] : view<128xf32> -> f32
  %g3 = view.load %gate[%t] : view<128xf32> -> f32
  %pending = index.cmp ult, %row, %c3 : index
  scf.if %pending {
    view.store %v3, %ring[%bank, %row, 0, %t] : f32, view<1152x3x2x128xf32>
    view.store %g3, %ring[%bank, %row, 1, %t] : f32, view<1152x3x2x128xf32>
  } else {
    %start = index.mul %group, %c4 : index
    %rotate_pos = index.cast %start : index to i32''')
    for j in range(3):
        print(f'''    %v{j} = view.load %ring[%bank, {j}, 0, %t] : view<1152x3x2x128xf32> -> f32
    %g{j} = view.load %ring[%bank, {j}, 1, %t] : view<1152x3x2x128xf32> -> f32''')


def pool(width=1):
    wide = width > 1
    shape = f'{width}x32768xf32' if wide else '128xf32'
    constants = [0, 2, 3, 4, 32, 64, 1152]
    if wide:
        constants.append(1)
        if width not in constants:
            constants.append(width)
    begin(f'pool_{width}' if wide else 'pool', width // 4 + 1, 128, constants, val=shape, gate=shape,
          ape='4x128xf32', norm='128xf32', freq='32xf32', ring='1152x3x2x128xf32', pooled=POOL)
    if wide:
        wide_quartet(width, shape)
    else:
        single_quartet()
    mx = '%l0'
    for j in range(4):
        print(f'''    %ape{j} = view.load %ape[{j}, %t] : view<4x128xf32> -> f32
    %l{j} = scalar.addf %g{j}, %ape{j} : f32''')
        if j:
            print(f'    %mx{j} = scalar.maxnumf {mx}, %l{j} : f32')
            mx = f'%mx{j}'
    print('    %zero = scalar.constant 0.0 : f32')
    num = den = '%zero'
    for j in range(4):
        print(f'''    %d{j} = scalar.subf %l{j}, {mx} : f32
    %e{j} = scalar.expf<afn> %d{j} : f32
    %num{j} = scalar.fmaf %e{j}, %v{j}, {num} : f32
    %den{j} = scalar.addf %e{j}, {den} : f32''')
        num, den = f'%num{j}', f'%den{j}'
    print('''    %v = scalar.divf %num3, %den3 : f32
    %sq = scalar.mulf %v, %v : f32
    %ss = kernel.workgroup.reduce<addf> %sq : f32
    %inv = scalar.constant 0.0078125 : f32
    %eps = scalar.constant 1.0e-5 : f32
    %mean = scalar.fmaf %ss, %inv, %eps : f32
    %rms = scalar.sqrtf %mean : f32
    %unit_v = scalar.divf %v, %rms : f32
    %w = view.load %norm[%t] : view<128xf32> -> f32
    %x = scalar.mulf %unit_v, %w : f32
    %one = scalar.constant 1 : i32
    %wave = scalar.constant 32 : i32
    %mate, %valid = kernel.subgroup.shuffle<xor> %x, %one, %wave : f32, i32, i32
    %rot = index.cmp uge, %t, %c64 : index
    %y = scf.if %rot -> (f32) {
    %local = index.rem %t, %c64 : index
    %pair = index.div %local, %c2 : index
    %parity = index.rem %t, %c2 : index
    %even = index.cmp eq, %parity, %c0 : index''')
    angle()
    print('''    %opposite = scalar.negf %mate : f32
    %signed = scf.select %even, %opposite, %mate : f32
    %side = scalar.mulf %signed, %sin : f32
    %rr = scalar.fmaf %x, %cos, %side : f32
    scf.yield %rr : f32
    } else {
      scf.yield %x : f32
    }
    %tile = index.div %group, %c32 : index
    %lane = index.rem %group, %c32 : index
    %quartet = index.div %t, %c4 : index
    %comp = index.rem %t, %c4 : index
    view.store %y, %pooled[%tile, %quartet, %lane, %comp] : f32, view<8192x32x32x4xf32>
  }''')
    end()


def rope(wide=False):
    strides = {'state': 6464, 'q': 131072} if wide else None
    begin('rope_wide' if wide else 'rope', 4, 128, [1, 2, 4, 32, 64], strides=strides,
          q='16x128xf32', freq='32xf32')
    print('''    %base = index.mul %b, %c4 : index
    %wave = index.div %t, %c32 : index
    %h = index.add %base, %wave : index
    %pair = index.rem %t, %c32 : index
    %step = index.mul %pair, %c2 : index
    %i = index.add %step, %c64 : index
    %j = index.add %i, %c1 : index
    %x = view.load %q[%h, %i] : view<16x128xf32> -> f32
    %y = view.load %q[%h, %j] : view<16x128xf32> -> f32
    %rotate_pos = index.cast %p : index to i32''')
    angle()
    print('''    %ys = scalar.mulf %y, %sin : f32
    %nys = scalar.negf %ys : f32
    %yc = scalar.mulf %y, %cos : f32
    %xx = scalar.fmaf %x, %cos, %nys : f32
    %yy = scalar.fmaf %x, %sin, %yc : f32
    view.store %xx, %q[%h, %i] : f32, view<16x128xf32>
    view.store %yy, %q[%h, %j] : f32, view<16x128xf32>''')
    end()


def score(wide=False):
    # Pool keys are shared; each query sees only floor(position/4) of them.
    # A launch scores all its rows tile by tile: a pool larger than the
    # last-level cache is streamed once per pass, not once per query.
    strides = {'state': 6464, 'q': 131072, 'proj': 131072, 'score': 262144*4} if wide else None
    begin('score_wide' if wide else 'score', 8192, 32, [0, 1, 4, 32], strides=strides, row_major=True,
          q=Q, proj='16xf32', pooled=POOL, score=SCORE)
    # A wave scores 32 groups. A quartet load per lane is coalesced, and all
    # lanes read the same query. Keep Maya's nested fmaf order within quartets.
    hs = range(16)
    out = ', '.join(f'%dot{h}' for h in hs)
    init = ', '.join(f'%ax{h} = %zero : f32' for h in hs)
    types = ', '.join('f32' for _ in hs)
    print(f'''  %nv = index.div %p, %c4 : index
  %base = index.mul %b, %c32 : index
  %g = index.add %base, %t : index
  %live = index.cmp ult, %g, %nv : index
  scf.if %live {{
    %zero = scalar.constant 0.0 : f32
    %scale = scalar.constant 0.022097086533904076 : f32
    {out} = scf.for %ii = [%c0 to %c32 step %c1]({init}) -> ({types}) {{
      %i = index.assume %ii [range(%ii, 0, 31)] : index
      %kv = vector.load %pooled[%b, %i, %t, 0] : view<{POOL}> -> vector<4xf32>''')
    for j in range(4):
        print(f'      %k{j} = vector.extract %kv[{j}] : vector<4xf32> -> f32')
    for h in hs:
        print(f'      %qv{h} = vector.load %q[{h}, %i, 0] : view<{Q}> -> vector<4xf32>')
        acc = f'%ax{h}'
        for j in reversed(range(4)):
            print(f'''      %q{h}_{j} = vector.extract %qv{h}[{j}] : vector<4xf32> -> f32
      %s{h}_{j} = scalar.fmaf %q{h}_{j}, %k{j}, {acc} : f32''')
            acc = f'%s{h}_{j}'
    result = ', '.join(f'%s{h}_0' for h in hs)
    print(f'      scf.yield {result} : {types}\n    }}')
    acc = '%zero'
    for h in hs:
        print(f'''    %w{h} = view.load %proj[{h}] : view<16xf32> -> f32
    %wt{h} = scalar.mulf %w{h}, %scale : f32
    %relu{h} = scalar.maxnumf %dot{h}, %zero : f32
    %sum{h} = scalar.fmaf %relu{h}, %wt{h}, {acc} : f32''')
        acc = f'%sum{h}'
    print('''    %raw = scalar.bitcast %sum15 : f32 to i32
    %sign = scalar.constant -2147483648 : i32
    %all = scalar.constant -1 : i32
    %z = scalar.constant 0 : i32
    %negative = scalar.cmpi slt, %raw, %z : i32
    %mask = scf.select %negative, %all, %sign : i32
    %key = scalar.xori %raw, %mask : i32
    view.store %key, %score[%g] : i32, view<262144xi32>
  }''')
    end()


def radix(step, prefix, need):
    # Reverse byte order so the exclusive scan counts strictly larger bins.
    # The unique crossing bin contributes (byte, residual rank) to all threads.
    print(f'''  view.store %z, %hist[%t] : i32, view<512xi32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %shift{step} = scalar.constant {24 - step * 8} : i32
  scf.for %j{step} = [%t to %nv step %c512] {{
    %ix{step} = index.assume %j{step} [range(%j{step}, 0, 262143)] : index
    %key{step} = view.load %score[%ix{step}] : view<262144xi32> -> i32
    %part{step} = scalar.shrui %key{step}, %shift{step} : i32
    %upper{step} = scalar.shrui %part{step}, %eight : i32
    %match{step} = scalar.cmpi eq, %upper{step}, {prefix} : i32
    scf.if %match{step} {{
      %byte{step} = scalar.andi %part{step}, %ff : i32
      %rev{step} = scalar.subi %ff, %byte{step} : i32
      %bi{step} = index.cast %rev{step} : i32 to index
      %bin{step} = index.assume %bi{step} [range(%bi{step}, 0, 255)] : index
      %old{step} = view.atomic.rmw<addi> %one, %hist[%bin{step}] {{ordering = relaxed, scope = workgroup}} : i32, view<512xi32> -> i32
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %cnt{step} = view.load %hist[%t] : view<512xi32> -> i32
  %before{step} = kernel.workgroup.scan<addi> %cnt{step} {{direction = forward, mode = exclusive}} : i32
  %left{step} = scalar.subi {need}, %before{step} : i32
  %positive{step} = scalar.cmpi sgt, %left{step}, %z : i32
  %inside{step} = scalar.cmpi sle, %left{step}, %cnt{step} : i32
  %winner{step} = scalar.andi %positive{step}, %inside{step} : i1
  %packed{step} = scalar.ori %high, %left{step} : i32
  %cand{step} = scf.select %winner{step}, %packed{step}, %z : i32
  %win{step} = kernel.workgroup.reduce<maxui> %cand{step} : i32
  %chosen{step} = scalar.shrui %win{step}, %nine : i32
  %need{step} = scalar.andi %win{step}, %top : i32
  %prev{step} = scalar.shli {prefix}, %eight : i32
  %pre{step} = scalar.ori %prev{step}, %chosen{step} : i32''')


def select(wide=False):
    strides = {'state': 6464, 'score': 262144*4, 'keys': 2049*4} if wide else None
    begin('select_wide' if wide else 'select', 1, 512, [0, 1, 2, 3, 4, 511, 512, 2045],
          strides=strides, score=SCORE, keys=KEYS)
    print('''  %bytes = index.constant 2048 : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %hist = buffer.view %lds[%off] : buffer -> view<512xi32>
  %nv = index.div %p, %c4 : index
  %z = scalar.constant 0 : i32
  %one = scalar.constant 1 : i32
  %eight = scalar.constant 8 : i32
  %nine = scalar.constant 9 : i32
  %ff = scalar.constant 255 : i32
  %top = scalar.constant 511 : i32
  %tid = index.cast %t : index to i32
  %digit = scalar.subi %ff, %tid : i32
  %high = scalar.shli %digit, %nine : i32''')
    for step in range(4):
        radix(step, f'%pre{step-1}' if step else '%z', f'%need{step-1}' if step else '%top')
    # Count contiguous ranges to preserve index order. Pack the two counts in
    # one i32: strictly greater <= 510, ties <= 262143. Lowest ties win.
    print('''  %rounded = index.add %nv, %c511 : index
  %per = index.div %rounded, %c512 : index
  %start = index.mul %t, %per : index
  %lo = index.min %start, %nv : index
  %stop = index.add %lo, %per : index
  %hi = index.min %stop, %nv : index
  %eqstep = scalar.constant 512 : i32
  %local = scf.for %ci = [%lo to %hi step %c1](%count = %z : i32) -> (i32) {
    %cg = index.assume %ci [range(%ci, 0, 262143)] : index
    %ck = view.load %score[%cg] : view<262144xi32> -> i32
    %gt = scalar.cmpi ugt, %ck, %pre3 : i32
    %eq = scalar.cmpi eq, %ck, %pre3 : i32
    %val = scf.select %eq, %eqstep, %z : i32
    %inc = scf.select %gt, %one, %val : i32
    %updated = scalar.addi %count, %inc : i32
    scf.yield %updated : i32
  }
  %prior = kernel.workgroup.scan<addi> %local {direction = forward, mode = exclusive} : i32
  %greater = scalar.andi %prior, %top : i32
  %ties = scalar.shrui %prior, %nine : i32
  %accepted = scalar.minui %ties, %need3 : i32
  %first = scalar.addi %greater, %accepted : i32
  %remaining = scalar.subi %need3, %accepted : i32
  %has = scalar.cmpi ne, %local, %z : i32
  scf.if %has {
    %final, %rest = scf.for %si = [%lo to %hi step %c1](%slot = %first : i32, %rem = %remaining : i32) -> (i32, i32) {
      %g = index.assume %si [range(%si, 0, 262143)] : index
      %k = view.load %score[%g] : view<262144xi32> -> i32
      %above = scalar.cmpi ugt, %k, %pre3 : i32
      %equal = scalar.cmpi eq, %k, %pre3 : i32
      %room = scalar.cmpi ne, %rem, %z : i32
      %tie = scalar.andi %equal, %room : i1
      %pick = scalar.ori %above, %tie : i1
      scf.if %pick {
        %idx = index.cast %slot : i32 to index
        %s = index.assume %idx [range(%idx, 0, 510)] : index
        %dest = index.mul %s, %c4 : index
        %src = index.mul %g, %c4 : index''')
    for j in range(4):
        print(f'''        %out{j} = index.add %dest, %c{j+1} : index
        %in{j} = index.add %src, %c{j} : index
        %pos{j} = index.cast %in{j} : index to i32
        view.store %pos{j}, %keys[%out{j}] : i32, view<2049xi32>''')
    print('''      }
      %taken = scf.select %pick, %one, %z : i32
      %used = scf.select %tie, %one, %z : i32
      %next = scalar.addi %slot, %taken : i32
      %left = scalar.subi %rem, %used : i32
      scf.yield %next, %left : i32, i32
    }
  }
  %last = index.rem %p, %c4 : index
  %tail = index.cmp ule, %t, %last : index
  scf.if %tail {
    %u = index.assume %t [range(%t, 0, 3)] : index
    %where = index.add %c2045, %u : index
    %own = index.mul %nv, %c4 : index
    %row = index.add %own, %u : index
    %id = index.cast %row : index to i32
    view.store %id, %keys[%where] : i32, view<2049xi32>
  }
  %leader = index.cmp eq, %t, %c0 : index
  scf.if %leader {
    %n = index.add %c2045, %last : index
    %nk = index.cast %n : index to i32
    view.store %nk, %keys[0] : i32, view<2049xi32>
  }''')
    end()


def extend():
    # Read the last committed target row, never the end of a rejected tile.
    begin('extend', 9, 256, [0, 1, 256, 2048], anchor='2xi32', picks='4096x2049xi32', out='2055xi32')
    print('''  %raw = view.load %anchor[0] : view<2xi32> -> i32
  %base = index.cast %raw : i32 to index
  %sr = view.load %anchor[1] : view<2xi32> -> i32
  %slot0 = index.cast %sr : i32 to index
  %slot = index.assume %slot0 [range(%slot0, 0, 4095)] : index
  %sparse = index.cmp ult, %c2048, %base : index
  %past = scf.if %sparse -> (index) {
    %n = view.load %picks[%slot, 0] : view<4096x2049xi32> -> i32
    %count = index.cast %n : i32 to index
    scf.yield %count : index
  } else {
    scf.yield %base : index
  }
  %seen = index.add %p, %c1 : index
  %local = index.sub %seen, %base : index
  %total = index.add %past, %local : index
  %i = index.madd %b, %c256, %t : index
  %first = index.cmp eq, %i, %c0 : index
  scf.if %first {
    %nk = index.cast %total : index to i32
    view.store %nk, %out[0] : i32, view<2055xi32>
  }
  %live = index.cmp ult, %i, %total : index
  scf.if %live {
    %dest = index.add %i, %c1 : index
    %j = index.assume %dest [range(%dest, 1, 2054)] : index
    %old = index.cmp ult, %i, %past : index
    %lookup = scalar.andi %sparse, %old : i1
    %id = scf.if %lookup -> (i32) {
      %src = index.assume %j [range(%j, 1, 2048)] : index
      %key = view.load %picks[%slot, %src] : view<4096x2049xi32> -> i32
      scf.yield %key : i32
    } else {
      %offset = index.sub %base, %past : index
      %abs = index.add %offset, %i : index
      %key2 = index.cast %abs : index to i32
      scf.yield %key2 : i32
    }
    view.store %id, %out[%j] : i32, view<2055xi32>
  }''')
    end()


if __name__ == '__main__':
    dense()
    pool()
    for wide in (False, True):
        rope(wide)
        score(wide)
        select(wide)
    extend()
    dense(wide=True)
    for width in WIDE_ROWS:
        pool(width)
