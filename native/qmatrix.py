"""Exact Q8 WMMA with K-major 32-channel tiles and transposed activations."""
import dense
from matrix import matmul


def start(name, x, y, args, *, cluster=False):
    print(f"""kernel.def export("{name}") @{name}() {{
  %nx = index.constant {x} : index
  %ny = index.constant {y} : index
  %nt = index.constant 256 : index
  %unit = index.constant 1 : index
  kernel.launch.config workgroups(%nx, %ny, %unit) workgroup_size(%nt, %unit, %unit) : index
}} launch({', '.join('%'+v+': buffer' for v in args.split())}) {{
  %off = index.constant 0 : offset
  %tid = kernel.workitem.id<x> : index
  %{'gx' if cluster else 'bx'} = kernel.workgroup.id<x> : index
  %{'gy' if cluster else 'by'} = kernel.workgroup.id<y> : index""")
    if cluster:
        # Visit four 32-token tiles before advancing the weight tile. Large
        # projections otherwise stream the entire plane once per 32 tokens.
        print(f"""  %four = index.constant 4 : index
  %cols = index.constant {x} : index
  %low = index.rem %gy, %four : index
  %high = index.sub %gy, %low : index
  %order = index.madd %low, %cols, %gx : index
  %col = index.div %order, %four : index
  %mod = index.rem %order, %four : index
  %row = index.add %high, %mod : index
  %bx = index.assume %col [range(%col, 0, {x-1})] : index
  %by = index.assume %row [range(%row, 0, 31)] : index""")
    for i in (0,1,2,8,16,24,32):
        print(f'  %c{i} = index.constant {i} : index')


def pack(k):
    b = k//32
    start(f'wmma_pack_{k}', b//8, 32, 'q d x dx')
    # One wave takes eight consecutive K groups from each of four rows.
    # Interleave the scales by row parity, matching the eight MMA results.
    print(f"""  %qv = buffer.view %q[%off] : buffer -> view<1024x1024x32xi8>
  %dv = buffer.view %d[%off] : buffer -> view<1024x1024xf32>
  %xv = buffer.view %x[%off] : buffer -> view<32x{b}x32x32xi8>
  %sv = buffer.view %dx[%off] : buffer -> view<32x{b}x2x2x8xf32>
  %local = index.div %tid, %c8 : index
  %row = index.madd %by, %c32, %local : index
  %lane = index.rem %tid, %c8 : index
  %k = index.madd %bx, %c8, %lane : index
  %strip = index.div %local, %c16 : index
  %parity = index.rem %local, %c2 : index
  %pair = index.div %local, %c2 : index
  %reg = index.rem %pair, %c8 : index
  %codes = vector.load %qv[%row, %k, 0] : view<1024x1024x32xi8> -> vector<32xi8>
  %scale = view.load %dv[%row, %k] : view<1024x1024xf32> -> f32
  vector.store %codes, %xv[%by, %k, %local, 0] : vector<32xi8>, view<32x{b}x32x32xi8>
  view.store %scale, %sv[%by, %k, %strip, %parity, %reg] : f32, view<32x{b}x2x2x8xf32>
  kernel.return
}}""")


def weights(k, n, palette=False, heads=1):
    # Repack only the current projection, from the exact decode layout. A
    # single extra K group breaks power-of-two conflicts between channel tiles.
    b = k//32
    pitch = b + 1
    shape = f'heads_{k}_{n}_{heads}' if heads>1 else f'{"pal_" if palette else ""}qmv_{k}_{n}'
    n *= heads
    # Six-group heads assign two K groups per row and four row tiles to
    # one workgroup. Other layouts use eight groups per row as before.
    span = 2 if b==6 else 8
    start(f'wmma_weights_{shape}', b//span, n//(256//span), 'w out')
    print(f"""  %span = index.constant {span} : index
  %height = index.constant {256//span} : index
  %y = index.div %tid, %span : index
  %r = index.madd %by, %height, %y : index
  %local = index.rem %r, %c32 : index
  %tile = index.div %r, %c32 : index
  %row = index.assume %r [range(%r, 0, {n-1})] : index
  %subk = index.rem %tid, %span : index
  %kg = index.madd %bx, %span, %subk : index
  %lane = index.rem %kg, %c32 : index
  %lanes = index.constant 32 : index
  %scaleplane = index.constant {n*pitch*32} : offset
  %outv = buffer.view %out[%off] : buffer -> view<{n//32}x{pitch}x32x32xi8>
  %outd = buffer.view %out[%scaleplane] : buffer -> view<{n//32}x{pitch}x32xf16>""")
    load = dense.palette_weights(n) if palette else dense.weights(n,b)
    load('a','%kg')
    print(f"""  vector.store %aw, %outv[%tile, %kg, %local, 0] : vector<32xi8>, view<{n//32}x{pitch}x32x32xi8>
  view.store %ah, %outd[%tile, %kg, %local] : f16, view<{n//32}x{pitch}x32xf16>
  kernel.return
}}""")


def project_whole(n, heads):
    # K=192 is only six groups: one wave sums all of them for its 16 output
    # columns, so nothing crosses LDS. Eight waves share a workgroup.
    k, b, total = 192, 6, n*heads
    start(f'wmma_heads_{k}_{n}_{heads}', total//128, 32, 'w x dx y')
    print(f"""  %sc = index.constant {total*(b+1)*32} : offset
  %wv = buffer.view %w[%off] : buffer -> view<{total//32}x{b+1}x32x32xi8>
  %wd = buffer.view %w[%sc] : buffer -> view<{total//32}x{b+1}x32xf16>
  %xv = buffer.view %x[%off] : buffer -> view<32x{b*heads}x32x32xi8>
  %sv = buffer.view %dx[%off] : buffer -> view<32x{b*heads}x2x2x8xf32>
  %yv = buffer.view %y[%off] : buffer -> view<1024x32768xf32>
  %wave = index.div %tid, %c32 : index
  %thread = index.rem %tid, %c32 : index
  %parity = index.div %thread, %c16 : index
  %lane0 = index.rem %tid, %c16 : index
  %lane1 = index.add %lane0, %c16 : index
  %slot0 = index.madd %bx, %c8, %wave : index
  %slot = index.assume %slot0 [range(%slot0, 0, {total//16-1})] : index
  %tile = index.div %slot, %c2 : index
  %side = index.rem %slot, %c2 : index
  %column = index.madd %side, %c16, %lane0 : index
  %colsperhead = index.constant {n//32} : index
  %head = index.div %tile, %colsperhead : index
  %groups = index.constant {b} : index
  %headbase = index.mul %head, %groups : index
  %schema = encoding.define #encoding.operand<element_format=i8, payload_elements=16, payload_registers=4> : encoding<schema>
  %zeros = vector.splati 0 : vector<8xi32>
  %init = vector.fragment<init> %zeros shape [%c16, %c16] : vector<8xi32>
  %z = scalar.constant 0.0 : f32""")
    # The lower half of the reference XOR tree: distances 4, 2, 1.
    order = (0, 4, 2, 1, 5, 3)
    for g in order:
        print(f"""  %g{g} = index.constant {g} : index
  %xr{g} = index.add %headbase, %g{g} : index
  %xk{g} = index.assume %xr{g} [range(%xr{g}, 0, {b*heads-1})] : index
  %w{g} = vector.load %wv[%tile, %g{g}, %column, 0] : view<{total//32}x{b+1}x32x32xi8> -> vector<32xi8>
  %h{g} = view.load %wd[%tile, %g{g}, %column] : view<{total//32}x{b+1}x32xf16> -> f16
  %scale{g} = scalar.extf %h{g} : f16 to f32""")
        for m in (0,1):
            print(f"""  %x{g}_{m} = vector.load %xv[%by, %xk{g}, %lane{m}, 0] : view<32x{b*heads}x32x32xi8> -> vector<32xi8>
  %dx{g}_{m} = vector.load %sv[%by, %xk{g}, {m}, %parity, 0] : view<32x{b*heads}x2x2x8xf32> -> vector<8xf32>""")
        for m in (0,1):
            dot = matmul(f'{g}{m}', f'%w{g}', f'%x{g}_{m}')
            for i in range(8):
                tag = f'{g}_{8*m+i}'
                print(f"""  %int{tag} = vector.extract {dot}[{i}] : vector<8xi32> -> i32
  %float{tag} = scalar.sitofp %int{tag} : i32 to f32
  %prod{tag} = scalar.mulf %scale{g}, %float{tag} : f32
  %mul{tag} = vector.extract %dx{g}_{m}[{i}] : vector<8xf32> -> f32
  %a{tag} = scalar.fmaf %mul{tag}, %prod{tag}, %z : f32""")
    print("""  %m0 = index.madd %by, %c32, %parity : index
  %n0 = index.madd %tile, %c32, %column : index""")
    for j in range(16):
        print(f"""  %even{j} = scalar.addf %a0_{j}, %a4_{j} : f32
  %evens{j} = scalar.addf %even{j}, %a2_{j} : f32
  %odd{j} = scalar.addf %a1_{j}, %a5_{j} : f32
  %odds{j} = scalar.addf %odd{j}, %a3_{j} : f32
  %sum{j} = scalar.addf %evens{j}, %odds{j} : f32
  %skip{j} = index.constant {2*j} : index
  %to{j} = index.add %m0, %skip{j} : index
  %row{j} = index.assume %to{j} [range(%to{j}, 0, 1023)] : index
  view.store %sum{j}, %yv[%row{j}, %n0] : f32, view<1024x32768xf32>""")
    print('  kernel.return\n}')


def quantize_block(j, value, groups, block):
    # One wave holds one token's 32 columns. Same operations as dense.quantize,
    # stored in the layout that wmma_pack gives the next projection.
    print(f"""  %abs{j} = scalar.absf {value} : f32
  %peak{j} = kernel.subgroup.reduce<maxnumf> %abs{j} : f32
  %step{j} = scalar.divf %peak{j}, %limit : f32
  %nz{j} = scalar.cmpf ogt, %step{j}, %z : f32
  %div{j} = scf.select %nz{j}, %step{j}, %unity : f32
  %norm{j} = scalar.divf {value}, %div{j} : f32
  %round{j} = scalar.addf %norm{j}, %bias : f32
  %bits{j} = scalar.bitcast %round{j} : f32 to i32
  %code{j} = scalar.trunci %bits{j} : i32 to i8
  view.store %code{j}, %codesv[%by, {block}, %token{j}, %thread] : i8, view<32x{groups}x32x32xi8>
  scf.if %first {{
    view.store %step{j}, %scalesv[%by, {block}, %m{j}, %par{j}, %i{j}] : f32, view<32x{groups}x2x2x8xf32>
  }}""")


def fused_output(kind, n, heads):
    # Each output wave takes four tokens and all 32 columns of the tile.
    # gate: value times sigmoid, quantized. split: six blocks a head quantized,
    # the last two rotated by position. Replaces the F32 round trip through
    # memory, the gate_/split_ kernels and wmma_pack of the next projection.
    total = n*heads
    hs = heads if kind == 'gate' else n//256
    groups = total//32 if kind == 'gate' else hs*6
    print(f"""  %codesv = buffer.view %codes[%off] : buffer -> view<32x{groups}x32x32xi8>
  %scalesv = buffer.view %scales[%off] : buffer -> view<32x{groups}x2x2x8xf32>
  %limit = scalar.constant 127.0 : f32
  %unity = scalar.constant 1.0 : f32
  %bias = scalar.constant 12582912.0 : f32
  %first = index.cmp eq, %thread, %c0 : index
  %c4 = index.constant 4 : index
  %half = index.div %thread, %c16 : index
  %t0 = index.mul %wave, %c4 : index""")
    for j in range(4):
        print(f"""  %j{j} = index.constant {j} : index
  %rawtoken{j} = index.add %t0, %j{j} : index
  %token{j} = index.assume %rawtoken{j} [range(%rawtoken{j}, 0, 31)] : index
  %m{j} = index.div %token{j}, %c16 : index
  %in{j} = index.rem %token{j}, %c16 : index
  %i{j} = index.div %in{j}, %c2 : index
  %par{j} = index.rem %in{j}, %c2 : index
  %slot{j} = index.madd %m{j}, %c2, %half : index
  %src{j} = index.madd %par{j}, %c16, %lane0 : index
  %row{j} = index.madd %by, %c32, %token{j} : index""")
        for i in range(8):
            print(f'  %p{j}8_{i} = view.load %lds[%slot{j}, {i}, %i{j}, %src{j}] : view<4x8x8x32xf32> -> f32')
        for d in (4,2,1):
            for i in range(d):
                print(f'  %p{j}{d}_{i} = scalar.addf %p{j}{2*d}_{i}, %p{j}{2*d}_{i+d} : f32')
    if kind == 'gate':
        print(f"""  %gv = buffer.view %g[%off] : buffer -> view<1024x32768xf32>
  %col = index.madd %bx, %c32, %thread : index""")
        for j in range(4):
            print(f"""  %logit{j} = view.load %gv[%row{j}, %col] : view<1024x32768xf32> -> f32
  %neg{j} = scalar.negf %logit{j} : f32
  %e{j} = scalar.expf<afn> %neg{j} : f32
  %den{j} = scalar.addf %unity, %e{j} : f32
  %sig{j} = scalar.divf %unity, %den{j} : f32
  %res{j} = scalar.mulf %p{j}1_0, %sig{j} : f32""")
        for j in range(4):
            quantize_block(j, f'%res{j}', groups, '%bx')
    else:
        print(f"""  %hd = index.div %bx, %c8 : index
  %blk = index.rem %bx, %c8 : index
  %c6 = index.constant 6 : index
  %codesblock = index.cmp ult, %blk, %c6 : index
  scf.if %codesblock {{
  %dst0 = index.madd %hd, %c6, %blk : index
  %dst = index.assume %dst0 [range(%dst0, 0, {groups-1})] : index""")
        for j in range(4):
            quantize_block(j, f'%p{j}1_0', groups, '%dst')
        print(f"""  }} else {{
  %statev = buffer.view %state[%off] : buffer -> view<1024x1616xi32>
  %ropev = buffer.view %rope[%off] : buffer -> view<1024x32768xf32>
  %tail = index.sub %blk, %c6 : index
  %pairbase = index.mul %tail, %c16 : index
  %half2 = index.div %thread, %c2 : index
  %pair0 = index.add %pairbase, %half2 : index
  %pairix = index.assume %pair0 [range(%pair0, 0, 31)] : index
  %oddcol = index.rem %thread, %c2 : index
  %isodd = index.cmp ne, %oddcol, %c0 : index
  %c64 = index.constant 64 : index
  %rot0 = index.madd %tail, %c32, %thread : index
  %rot = index.madd %hd, %c64, %rot0 : index
  %one32 = scalar.constant 1 : i32
  %wave32 = scalar.constant 32 : i32""")
        dense.frequency(hs, '%pairix')
        for j in range(4):
            print(f"""  %pos{j} = view.load %statev[%row{j}, 0] : view<1024x1616xi32> -> i32
  %other{j}, %ok{j} = kernel.subgroup.shuffle<xor> %p{j}1_0, %one32, %wave32 : f32, i32, i32
  %pa{j} = scf.select %isodd, %other{j}, %p{j}1_0 : f32
  %pb{j} = scf.select %isodd, %p{j}1_0, %other{j} : f32""")
            dense.turn(f'%pos{j}', f'%pa{j}', f'%pb{j}', f'_{j}')
            print(f"""  %out{j} = scf.select %isodd, %rb_{j}, %ra_{j} : f32
  view.store %out{j}, %ropev[%row{j}, %rot] : f32, view<1024x32768xf32>""")
        print('  }')


def project(k, n, heads=1, *, tail=False, fuse=None):
    b = k//32
    shape = f'heads_{k}_{n}_{heads}' if heads>1 else f'qmv_{k}_{n}'
    cols = n//32
    n *= heads
    # The clustered permutation is only bijective on complete groups of
    # four 32-row tiles. Use direct indexing on shorter final groups.
    args = {None: 'w x dx y', 'gate': 'w x dx g codes scales', 'split': 'w x dx state rope codes scales'}[fuse]
    prefix = f'{fuse}_' if fuse else 'tail_' if tail else ''
    start(f'wmma_{prefix}{shape}', n//32, 32, args, cluster=not tail and k*n > 32*1024*1024)
    pitch = b if dense.attention_panel(n,b) else b+1
    print(f"""  %sc = index.constant {n*pitch*32} : offset
  %wv = buffer.view %w[%off] : buffer -> view<{n//32}x{pitch}x32x32xi8>
  %wd = buffer.view %w[%sc] : buffer -> view<{n//32}x{pitch}x32xf16>
  %xv = buffer.view %x[%off] : buffer -> view<32x{b*heads}x32x32xi8>
  %sv = buffer.view %dx[%off] : buffer -> view<32x{b*heads}x2x2x8xf32>
  %colsperhead = index.constant {cols} : index
  %head = index.div %bx, %colsperhead : index
  %groups = index.constant {b} : index
  %headbase = index.mul %head, %groups : index
  %wave = index.div %tid, %c32 : index
  %thread = index.rem %tid, %c32 : index
  %parity = index.div %thread, %c16 : index
  %lane0 = index.rem %tid, %c16 : index
  %lane1 = index.add %lane0, %c16 : index
  %schema = encoding.define #encoding.operand<element_format=i8, payload_elements=16, payload_registers=4> : encoding<schema>
  %zeros = vector.splati 0 : vector<8xi32>
  %init = vector.fragment<init> %zeros shape [%c16, %c16] : vector<8xi32>
  %z = scalar.constant 0.0 : f32
  %bytes = index.constant 32768 : offset
  %buf = buffer.alloca<workgroup> align(16) %bytes : buffer
  %lds = buffer.view %buf[%off] : buffer -> view<4x8x8x32xf32>""")
    slots = [(m,c,i) for m in range(2) for c in range(2) for i in range(8)]
    # Fold reference lanes 0+16, 8+24, then the two sums. Keep 8 waves
    # instead of an entire 32-wave group for each 32x32 result.
    offsets = (0,8) if b==16 else (0,16,8,24)

    def load(g, at):
        print(f"""  %raw{g} = index.add %wave, {at} : index
  %k{g} = index.assume %raw{g} [range(%raw{g}, 0, {b-1})] : index
  %ix{g} = index.add %headbase, %k{g} : index
  %xk{g} = index.assume %ix{g} [range(%ix{g}, 0, {b*heads-1})] : index""")
        for p in (0,1):
            tag = f'{g}_{p}'
            print(f"""  %w{tag} = vector.load %wv[%bx, %k{g}, %lane{p}, 0] : view<{n//32}x{pitch}x32x32xi8> -> vector<32xi8>
  %h{tag} = view.load %wd[%bx, %k{g}, %lane{p}] : view<{n//32}x{pitch}x32xf16> -> f16
  %x{tag} = vector.load %xv[%by, %xk{g}, %lane{p}, 0] : view<32x{b*heads}x32x32xi8> -> vector<32xi8>
  %dx{tag} = vector.load %sv[%by, %xk{g}, {p}, %parity, 0] : view<32x{b*heads}x2x2x8xf32> -> vector<8xf32>""")

    def accumulate(g, prev):
        for p in (0,1):
            print(f'  %scale{g}_{p} = scalar.extf %h{g}_{p} : f16 to f32')
        dots = {(m,c):matmul(f'{g}_{m}{c}',f'%w{g}_{c}',f'%x{g}_{m}') for m in (0,1) for c in (0,1)}
        for (m,c),dot in dots.items():
            # Conversions, products and sums in turn, as in gen_direct2.
            cells = [(f'{g}_{j}',j,s[2]) for j,s in enumerate(slots) if s[:2]==(m,c)]
            for tag,j,i in cells:
                print(f"""  %int{tag} = vector.extract {dot}[{i}] : vector<8xi32> -> i32
  %float{tag} = scalar.sitofp %int{tag} : i32 to f32
  %mul{tag} = vector.extract %dx{g}_{m}[{i}] : vector<8xf32> -> f32""")
            print('  scf.schedule.fence')
            for tag,j,i in cells:
                print(f'  %prod{tag} = scalar.mulf %scale{g}_{c}, %float{tag} : f32')
            print('  scf.schedule.fence')
            for tag,j,i in cells:
                if prev:
                    print(f'  %acc{tag} = low.invoke @q8_mac({prev[j]}, %mul{tag}, %prod{tag}) : (f32, f32, f32) -> (f32)')
                else:
                    print(f'  %acc{tag} = scalar.fmaf %mul{tag}, %prod{tag}, %z : f32')
        return [f'%acc{g}_{j}' for j in range(32)]

    def fold(t):
        if t%2:
            for j in range(32):
                print(f'  %half{t}_{j} = scalar.addf {sums[t-1][j]}, {sums[t][j]} : f32')

    sums = [None]*len(offsets)
    ends = [b if off<16 else b//32*32 for off in offsets]
    if b <= 256:
        # Issue each group's loads while the one before it computes. Two
        # groups ahead spills registers.
        groups = [(t,at) for t,off in enumerate(offsets) for at in range(off, off+ends[t], 32) if at < b]
        for g,(t,at) in enumerate(groups):
            print(f'  %skip{g} = index.constant {at} : index')
            if g == 0:
                load(0, '%skip0')
                continue
            load(g, f'%skip{g}')
            print('  scf.schedule.fence')
            before = groups[g-1][0]
            sums[before] = accumulate(g-1, sums[before])
            if before != t:
                fold(before)
        print('  scf.schedule.fence')
        sums[t] = accumulate(g, sums[t])
        fold(t)
    else:
        # Unrolled, these would outgrow the instruction cache.
        typ = ', '.join('f32' for _ in slots)
        for t,off in enumerate(offsets):
            names = [f'%s{t}_{j}' for j in range(32)]
            states = [f'%a{t}_{j}' for j in range(32)]
            print(f"""  %end{t} = index.constant {ends[t]} : index
  {', '.join(names)} = scf.for %i{t} = [%c0 to %end{t} step %c32]({', '.join(a+' = %z : f32' for a in states)}) -> ({typ}) {{
  %at{t} = index.add %i{t}, %c{off} : index""")
            load(t, f'%at{t}')
            print(f"  scf.yield {', '.join(accumulate(t, states))} : {typ}\n  }}")
            sums[t] = names
            fold(t)
    for j,(m,c,i) in enumerate(slots):
        value = f'%half1_{j}'
        if b>16:
            print(f'  %sum{j} = scalar.addf %half1_{j}, %half3_{j} : f32')
            value = f'%sum{j}'
        print(f'  view.store {value}, %lds[{2*m+c}, %wave, {i}, %thread] : f32, view<4x8x8x32xf32>')
    print('  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
    if fuse:
        fused_output(fuse, n//heads, heads)
        print('  kernel.return\n}')
        return
    print("""  %yv = buffer.view %y[%off] : buffer -> view<1024x32768xf32>
  %local = index.div %tid, %c16 : index
  %m0 = index.madd %by, %c32, %local : index
  %m1 = index.add %m0, %c16 : index
  %n0 = index.madd %bx, %c32, %lane0 : index
  %n1 = index.add %n0, %c16 : index""")
    for j in range(4):
        for i in range(8):
            print(f'  %p{j}8_{i} = view.load %lds[{j}, {i}, %wave, %thread] : view<4x8x8x32xf32> -> f32')
        for d in (4,2,1):
            for i in range(d):
                print(f'  %p{j}{d}_{i} = scalar.addf %p{j}{2*d}_{i}, %p{j}{2*d}_{i+d} : f32')
        print(f'  view.store %p{j}1_0, %yv[%m{j//2}, %n{j%2}] : f32, view<1024x32768xf32>')
    print('  kernel.return\n}')


def generate():
    shapes = [(k,n) for k,n in dense.Q8 if n != 120832]
    multi = [(1536,3072,2)] + [(k,n,h) for k,n in dense.HEADS for h in (32,64)]
    for k in sorted({k for k,_ in shapes} | {k*h for k,_,h in multi}):
        pack(k)
    for k,n in shapes:
        if not dense.attention_panel(n,k//32):
            weights(k,n)
        if (k,n)==(3072,4608):
            weights(k,n,True)
        project(k,n)
        if k*n > 32*1024*1024:
            project(k,n,tail=True)
    for k,n,h in multi:
        weights(k,n,heads=h)
        project_whole(n,h) if k==192 else project(k,n,h)
    # The two projections whose outputs are activations of the next one.
    for h in (32, 64):
        project(1024, 256*h, fuse='split')
        project(512, 256, h, fuse='gate')
