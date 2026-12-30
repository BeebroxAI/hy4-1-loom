"""Direct packed SWA 64-head prefill kernel.

Emits batched_values_sp_64 (same transpose/value layout as the promoted
swa_presplit kernel) and batched_matrix_pack_sp_64, which preserves the exact
SWA_SP matrix math but quantizes the 64x512 f32 result into the packed q/d
outputs inside the CTA. This replaces the separate global f32 query store and
pack_32768 launch with an LDS-resident epilogue using the identical arithmetic
(block max/127, zero-scale guard, +12582912.0 round-to-nearest-even, low byte).
"""

import dense

PREFILL_ROWS = 4096


def begin(name, heads, grid, threads, *, batched=False, queries=1, **buffers):
    symbol = f'{name}_{heads}'
    if batched:
        symbol = 'batched_' + symbol
    args = ', '.join(f'%{k}: buffer' for k in buffers)
    print(f'''kernel.def export("{symbol}") @{symbol}() {{
  %nx = index.constant {grid[0]} : index
  %ny = index.constant {grid[1]} : index
  %one = index.constant 1 : index
  %tokens = index.constant {PREFILL_ROWS // queries if batched else 1} : index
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
    if batched:
        print('  %tokenrow = kernel.workgroup.id<z> : index')
        strides = {'codes': 32768, 'qout': 32768, 'dout': 4096, 'state': 6464,
                   'keys': 2049 * 4, 'partials': 32 * 65 * 514 * 4}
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


def presplit_prologue():
    # LDS layout inside %buf (65536 B, reused by scores/probs/residual AFTER scores barrier).
    # Each lane of a fragment load reads its own row. Rows are padded by 16 B so
    # that the 16 lanes do not all hit the same LDS bank.
    #   0..16639      : qhi  [16 x 520 f16], 512 used
    #   16640..33279  : qlo  [16 x 520 f16], 512 used
    #   33280..35583  : rhi  [16 x 72 f16], 64 used
    #   35584..37887  : rlo  [16 x 72 f16], 64 used
    print('''  %bytes = index.constant 65536 : offset
  %buf = buffer.alloca<workgroup> align(16) %bytes : buffer
  %o_qlo = index.constant 16640 : offset
  %o_rhi = index.constant 33280 : offset
  %o_rlo = index.constant 35584 : offset
  %qhi = buffer.view %buf[%off] : buffer -> view<16x520xf16>
  %qlo = buffer.view %buf[%o_qlo] : buffer -> view<16x520xf16>
  %rhi = buffer.view %buf[%o_rhi] : buffer -> view<16x72xf16>
  %rlo = buffer.view %buf[%o_rlo] : buffer -> view<16x72xf16>
  %qh_row = index.div %tid, %c32 : index
  %qh_col0 = index.rem %tid, %c32 : index
  %qh_col = index.mul %qh_col0, %c16 : index
  %qh_gh = index.add %base, %qh_row : index
  %qx = vector.load %qabsv[%qh_gh, %qh_col] : view<64x512xf32> -> vector<16xf32>''')
    for i in range(16):
        print(f'''  %qa{i} = vector.extract %qx[{i}] : vector<16xf32> -> f32
  %qhh{i} = scalar.fptrunc %qa{i} : f32 to f16
  %qw{i} = scalar.extf %qhh{i} : f16 to f32
  %qd{i} = scalar.subf %qa{i}, %qw{i} : f32
  %qlh{i} = scalar.fptrunc %qd{i} : f32 to f16''')
    print('  %qhv = vector.from_elements ' + ', '.join(f'%qhh{i}' for i in range(16)) + ' : vector<16xf16>')
    print('  %qlv = vector.from_elements ' + ', '.join(f'%qlh{i}' for i in range(16)) + ' : vector<16xf16>')
    print('''  vector.store %qhv, %qhi[%qh_row, %qh_col] : vector<16xf16>, view<16x520xf16>
  vector.store %qlv, %qlo[%qh_row, %qh_col] : vector<16xf16>, view<16x520xf16>
  %c64 = index.constant 64 : index
  %c4 = index.constant 4 : index
  %do_rot = index.cmp ult, %tid, %c64 : index
  scf.if %do_rot {
    %rh_row = index.div %tid, %c4 : index
    %rh_col0 = index.rem %tid, %c4 : index
    %rh_col = index.mul %rh_col0, %c16 : index
    %rh_gh = index.add %base, %rh_row : index
    %rx = vector.load %ropev[%rh_gh, %rh_col] : view<64x64xf32> -> vector<16xf32>''')
    for i in range(16):
        print(f'''    %ra{i} = vector.extract %rx[{i}] : vector<16xf32> -> f32
    %rhh{i} = scalar.fptrunc %ra{i} : f32 to f16
    %rw{i} = scalar.extf %rhh{i} : f16 to f32
    %rd{i} = scalar.subf %ra{i}, %rw{i} : f32
    %rlh{i} = scalar.fptrunc %rd{i} : f32 to f16''')
    print('    %rhv = vector.from_elements ' + ', '.join(f'%rhh{i}' for i in range(16)) + ' : vector<16xf16>')
    print('    %rlv = vector.from_elements ' + ', '.join(f'%rlh{i}' for i in range(16)) + ' : vector<16xf16>')
    print('''    vector.store %rhv, %rhi[%rh_row, %rh_col] : vector<16xf16>, view<16x72xf16>
    vector.store %rlv, %rlo[%rh_row, %rh_col] : vector<16xf16>, view<16x72xf16>
  }
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)''')


def score_ps(name, hi_view, lo_view, width, offset, init):
    print(f"""  %len{name} = index.constant {width} : index
  %at{name} = index.constant {offset} : index
  %r{name}0, %r{name}1, %l{name}0, %l{name}1 = scf.for %i{name} = [%c0 to %len{name} step %c32](%p{name}0 = {init[0]} : vector<8xf32>, %p{name}1 = {init[1]} : vector<8xf32>, %tail{name}0 = {init[2]} : vector<8xf32>, %tail{name}1 = {init[3]} : vector<8xf32>) -> (vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>) {{
""", end='')
    # Issue both K16 steps' loads before the first product. This only pays
    # off with the padded LDS rows.
    for u in range(2):
        t = f'{name}{u}'
        print(f"""    %step{t} = index.constant {16*u} : index
    %i{t} = index.add %i{name}, %step{t} : index
    %k{t} = index.add %at{name}, %i{t} : index
    %qh{t} = vector.load %{hi_view}[%sub, %i{t}] : view<16x{width+8}xf16> -> vector<16xf16>
    %ql{t} = vector.load %{lo_view}[%sub, %i{t}] : view<16x{width+8}xf16> -> vector<16xf16>
    %res{t} = vector.fragment<lhs> %ql{t} shape [%c16, %c16] : vector<16xf16>
    %lhs{t} = vector.fragment<lhs> %qh{t} shape [%c16, %c16] : vector<16xf16>""")
        for j in range(2):
            print(f"""    %w{t}_{j} = vector.load %cachev[%key{j}, %k{t}] : view<4608x576xf16> -> vector<16xf16>
    %rhs{t}_{j} = vector.fragment<rhs> %w{t}_{j} shape [%c16, %c16] : vector<16xf16>""")
    print('    scf.schedule.fence')
    acc = [(f'%p{name}{j}', f'%tail{name}{j}') for j in range(2)]
    for u in range(2):
        t = f'{name}{u}'
        for j in range(2):
            print(f"""    %coarse{t}_{j} = vector.mma %lhs{t}, %rhs{t}_{j}, {acc[j][0]} : vector<16xf16>, vector<16xf16>, vector<8xf32>
    %fine{t}_{j} = vector.mma %res{t}, %rhs{t}_{j}, {acc[j][1]} : vector<16xf16>, vector<16xf16>, vector<8xf32>""")
            acc[j] = (f'%coarse{t}_{j}', f'%fine{t}_{j}')
    print(f"""    scf.yield {acc[0][0]}, {acc[1][0]}, {acc[0][1]}, {acc[1][1]} : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>
  }}""")


def emit_values(tag, vpitch):
    begin(f'values_{tag}', 64, (4607, 1), 512, batched=True,
          state='2xi32', cache='4608x576xf16', values=None)
    position()
    print(f"""  %c511 = index.constant 511 : index
  %ring = index.constant 4608 : index
  %raw = index.add %p, %bx : index
  %hi = index.max %raw, %c511 : index
  %past = index.sub %hi, %c511 : index
  %slot = index.rem %past, %ring : index
  %v = view.load %cachev[%slot, %tid] : view<4608x576xf16> -> f16
  %vv = buffer.view %values[%off] : buffer -> view<512x{vpitch}xf16>
  view.store %v, %vv[%tid, %bx] : f16, view<512x{vpitch}xf16>""")
    end()


def emit_matrix_pack(tag, vpitch, ppitch, tiled=False):
    begin(f'matrix_{"tile" if tiled else "pack"}_{tag}', 64, (4, 1), 512, batched=True,
          qabs='64x512xf32', rope='64x64xf32', cache='4608x576xf16',
          state='2xi32', values=None, sinks='64xf32', qout=None if tiled else '32768xi8', dout=None if tiled else '1024xf32')
    position()
    if tiled:
        dense.packed_token(1024)
        print('''  %qoutv = buffer.view %qout[%ptcodes] : buffer -> view<1024x32x32xi8>
  %doutv = buffer.view %dout[%ptscales] : buffer -> view<1024x2x2x8xf32>''')
    print("""  %c16 = index.constant 16 : index
  %c511 = index.constant 511 : index
  %ring = index.constant 4608 : index
  %wave = index.div %tid, %c32 : index
  %lane = index.rem %tid, %c32 : index
  %sub = index.rem %lane, %c16 : index
  %parity = index.div %lane, %c16 : index
  %base = index.mul %bx, %c16 : index
  %head = index.add %base, %sub : index
  %abs = index.max %p, %c511 : index
  %skip = index.sub %abs, %p : index
  %col = index.mul %wave, %c32 : index
  %dim0 = index.add %col, %sub : index
  %dim1 = index.add %dim0, %c16 : index
  %a0 = index.add %p, %dim0 : index
  %a1 = index.add %p, %dim1 : index
  %b0 = index.max %a0, %c511 : index
  %b1 = index.max %a1, %c511 : index
  %pos0 = index.sub %b0, %c511 : index
  %pos1 = index.sub %b1, %c511 : index
  %key0 = index.rem %pos0, %ring : index
  %key1 = index.rem %pos1, %ring : index
  %zeros = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zeros shape [%c16, %c16] : vector<8xf32>""")
    presplit_prologue()
    score_ps('body', 'qhi', 'qlo', 512, 0, ('%init',) * 4)
    score_ps('rot', 'rhi', 'rlo', 64, 512, ('%rbody0', '%rbody1', '%lbody0', '%lbody1'))
    print("""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %scores = buffer.view %buf[%off] : buffer -> view<16x512xf32>""")
    for j in range(2):
        print(f'  %dotprod{j} = vector.addf %rrot{j}, %lrot{j} : vector<8xf32>')
    for i in range(8):
        print(f"""  %pair{i} = index.constant {2 * i} : index
  %row{i} = index.add %parity, %pair{i} : index""")
        for j in range(2):
            print(f"""  %s{i}_{j} = vector.extract %dotprod{j}[{i}] : vector<8xf32> -> f32
  view.store %s{i}_{j}, %scores[%row{i}, %dim{j}] : f32, view<16x512xf32>""")
    print("""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %hid = index.add %base, %wave : index
  %sink = view.load %sinksv[%hid] : view<64xf32> -> f32
  %scale = scalar.constant 0.0625 : f32
  %neg = scalar.constant -3.0e38 : f32
  %zero = scalar.constant 0.0 : f32""")
    mx = '%sink'
    for i in range(16):
        print(f"""  %off{i} = index.constant {32 * i} : index
  %idx{i} = index.add %lane, %off{i} : index
  %live{i} = index.cmp uge, %idx{i}, %skip : index
  %dot{i} = view.load %scores[%wave, %idx{i}] : view<16x512xf32> -> f32
  %raw{i} = scalar.mulf %dot{i}, %scale : f32
  %masked{i} = scf.select %live{i}, %raw{i}, %neg : f32
  %mx{i} = scalar.maxnumf {mx}, %masked{i} : f32""")
        mx = f'%mx{i}'
    print(f"""  %peak = kernel.subgroup.reduce<maxnumf> {mx} : f32
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)""")
    total = '%zero'
    for i in range(16):
        print(f"""  %diff{i} = scalar.subf %masked{i}, %peak : f32
  %exp{i} = scalar.expf<afn> %diff{i} : f32
  %sum{i} = scalar.addf {total}, %exp{i} : f32""")
        total = f'%sum{i}'
    res_off = 16 * ppitch * 2
    print(f"""  %sum = kernel.subgroup.reduce<addf> {total} : f32
  %sd = scalar.subf %sink, %peak : f32
  %sw = scalar.expf<afn> %sd : f32
  %den = scalar.addf %sum, %sw : f32
  %boost = scalar.constant 1024.0 : f32
  %gain = scalar.divf %boost, %den : f32
  %po_r = index.constant {res_off} : offset
  %probs = buffer.view %buf[%off] : buffer -> view<16x{ppitch}xf16>
  %residual = buffer.view %buf[%po_r] : buffer -> view<16x{ppitch}xf16>""")
    for i in range(16):
        print(f"""  %prob{i} = scalar.mulf %exp{i}, %gain : f32
  %ph{i} = scalar.fptrunc %prob{i} : f32 to f16
  %pw{i} = scalar.extf %ph{i} : f16 to f32
  %pd{i} = scalar.subf %prob{i}, %pw{i} : f32
  %pl{i} = scalar.fptrunc %pd{i} : f32 to f16
  view.store %pl{i}, %residual[%wave, %idx{i}] : f16, view<16x{ppitch}xf16>
  view.store %ph{i}, %probs[%wave, %idx{i}] : f16, view<16x{ppitch}xf16>""")
    print(f"""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %c512 = index.constant 512 : index
  %vv = buffer.view %values[%off] : buffer -> view<512x{vpitch}xf16>
  %y0, %y1, %pvlow0, %pvlow1 = scf.for %k = [%c0 to %c512 step %c32](%h0 = %init : vector<8xf32>, %h1 = %init : vector<8xf32>, %l0 = %init : vector<8xf32>, %l1 = %init : vector<8xf32>) -> (vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>) {{
""", end='')
    for u in range(2):
        print(f"""    %kstep{u} = index.constant {16*u} : index
    %kk{u} = index.add %k, %kstep{u} : index
    %offset{u} = index.add %tokenrow, %kk{u} : index
    %x{u} = vector.load %probs[%sub, %kk{u}] : view<16x{ppitch}xf16> -> vector<16xf16>
    %xl{u} = vector.load %residual[%sub, %kk{u}] : view<16x{ppitch}xf16> -> vector<16xf16>
    %res{u} = vector.fragment<lhs> %xl{u} shape [%c16, %c16] : vector<16xf16>
    %lhs{u} = vector.fragment<lhs> %x{u} shape [%c16, %c16] : vector<16xf16>""")
        for j in range(2):
            print(f"""    %v{u}_{j} = vector.load %vv[%dim{j}, %offset{u}] : view<512x{vpitch}xf16> -> vector<16xf16>
    %rhs{u}_{j} = vector.fragment<rhs> %v{u}_{j} shape [%c16, %c16] : vector<16xf16>""")
    print('    scf.schedule.fence')
    acc = [(f'%h{j}', f'%l{j}') for j in range(2)]
    for u in range(2):
        for j in range(2):
            print(f"""    %coarse{u}_{j} = vector.mma %lhs{u}, %rhs{u}_{j}, {acc[j][0]} : vector<16xf16>, vector<16xf16>, vector<8xf32>
    %fine{u}_{j} = vector.mma %res{u}, %rhs{u}_{j}, {acc[j][1]} : vector<16xf16>, vector<16xf16>, vector<8xf32>""")
            acc[j] = (f'%coarse{u}_{j}', f'%fine{u}_{j}')
    print(f"""    scf.yield {acc[0][0]}, {acc[1][0]}, {acc[0][1]}, {acc[1][1]} : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>
  }}
  %unscale = vector.splatf 0.0009765625 : vector<8xf32>
  %upper = index.add %col, %c16 : index
  %full0 = vector.addf %y0, %pvlow0 : vector<8xf32>
  %full1 = vector.addf %y1, %pvlow1 : vector<8xf32>
  %out0 = vector.mulf %full0, %unscale : vector<8xf32>
  %out1 = vector.mulf %full1, %unscale : vector<8xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %lstor = buffer.view %buf[%off] : buffer -> view<16x512xf32>
  vector.fragment.store<result> %out0, %lstor[%c0, %col] shape [%c16, %c16] : vector<8xf32>, view<16x512xf32>
  vector.fragment.store<result> %out1, %lstor[%c0, %upper] shape [%c16, %c16] : vector<8xf32>, view<16x512xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %limit = scalar.constant 127.0 : f32
  %onef = scalar.constant 1.0 : f32
  %bias = scalar.constant 12582912.0 : f32""")
    # Quantize one 32-channel block per head per iteration, identical order
    # and bits to pack_32768: max abs over the warp, scale=max/127, guard
    # zero scale with divisor 1.0, round via +12582912.0, low byte signed.
    for b in range(16):
        print(f"""  %bidx{b} = index.constant {32 * b} : index
  %cidx{b} = index.add %lane, %bidx{b} : index
  %val{b} = view.load %lstor[%wave, %cidx{b}] : view<16x512xf32> -> f32
  %absv{b} = scalar.absf %val{b} : f32
  %max{b} = kernel.subgroup.reduce<maxnumf> %absv{b} : f32
  %scl{b} = scalar.divf %max{b}, %limit : f32
  %nz{b} = scalar.cmpf ogt, %scl{b}, %zero : f32
  %div{b} = scf.select %nz{b}, %scl{b}, %onef : f32
  %norm{b} = scalar.divf %val{b}, %div{b} : f32
  %round{b} = scalar.addf %norm{b}, %bias : f32
  %bits{b} = scalar.bitcast %round{b} : f32 to i32
  %code{b} = scalar.trunci %bits{b} : i32 to i8
  %bc{b} = index.constant {b} : index
  %didx{b} = index.madd %hid, %c16, %bc{b} : index""")
        if tiled:
            print(f"  view.store %code{b}, %qoutv[%didx{b}, %ptlocal, %lane] : i8, view<1024x32x32xi8>")
        else:
            print(f"""  %qcol{b} = index.madd %hid, %c512, %cidx{b} : index
  view.store %code{b}, %qoutv[%qcol{b}] : i8, view<32768xi8>""")
        where, view = (f'%didx{b}, %ptstrip, %ptparity, %ptreg', '1024x2x2x8xf32') if tiled else (f'%didx{b}', '1024xf32')
        print(f"""  %first{b} = index.cmp eq, %lane, %c0 : index
  scf.if %first{b} {{
    view.store %scl{b}, %doutv[{where}] : f32, view<{view}>
  }}""")
    end()


if __name__ == '__main__':
    emit_values('sp', 4640)
    emit_matrix_pack('sp', 4640, 528)
    emit_matrix_pack('sp', 4640, 528, tiled=True)
