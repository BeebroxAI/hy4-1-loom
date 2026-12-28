"""Sparse MLA WMMA v3: Python-unrolled QK, optional Q LDS, batched PV."""
CAP = 1048576


def emit(name, depth, qlds):
    out = []
    w = out.append
    # Query rows are padded by 16 B so the 16 lanes of a fragment load, each
    # reading its own row, do not all hit the same LDS bank.
    lds_bytes = 53760 if qlds else 32768
    sc_byte_off = 37376 if qlds else 0

    w(f'''kernel.def export("{name}") @{name}() {{
  %gx = index.constant 2 : index
  %gy = index.constant 1 : index
  %gz = index.constant 4096 : index
  %t = index.constant 256 : index
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%t, %one, %one) : index
}} launch(%qabs: buffer, %rope: buffer, %cache: buffer, %keys: buffer, %sinks: buffer, %codes: buffer, %d: buffer) {{''')
    for n in range(0, 600):
        w(f'  %ck{n} = index.constant {n} : index')
    K = lambda n: f'%ck{n}'

    w(f'''  %off = index.constant 0 : offset
  %tid = kernel.workitem.id<x> : index
  %bx = kernel.workgroup.id<x> : index
  %tokenrow = kernel.workgroup.id<z> : index
  %qbytes = index.constant 131072 : offset
  %qb = index.scale %tokenrow, %qbytes : index, offset -> offset
  %kbytes = index.constant 8196 : offset
  %kb = index.scale %tokenrow, %kbytes : index, offset -> offset
  %cbytes = index.constant 32768 : offset
  %cb = index.scale %tokenrow, %cbytes : index, offset -> offset
  %dbytes = index.constant 4096 : offset
  %db = index.scale %tokenrow, %dbytes : index, offset -> offset
  %qabsv = buffer.view %qabs[%qb] : buffer -> view<32x512xf32>
  %ropev = buffer.view %rope[%qb] : buffer -> view<32x64xf32>
  %cachev = buffer.view %cache[%off] : buffer -> view<{CAP}x576xf16>
  %keysv = buffer.view %keys[%kb] : buffer -> view<2049xi32>
  %sinksv = buffer.view %sinks[%off] : buffer -> view<32xf32>
  %codesv = buffer.view %codes[%cb] : buffer -> view<8192xi32>
  %dv = buffer.view %d[%db] : buffer -> view<512xf32>

  %bytes = index.constant {lds_bytes} : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %qhiv = buffer.view %lds[%off] : buffer -> view<16x584xf16>
  %qlooff = index.constant 18688 : offset
  %qliv = buffer.view %lds[%qlooff] : buffer -> view<16x584xf16>
  %scoff = index.constant {sc_byte_off} : offset
  %scores = buffer.view %lds[%scoff] : buffer -> view<16x256xf32>
  %yv = buffer.view %lds[%off] : buffer -> view<16x512xf32>

  %nkraw = view.load %keysv[{K(0)}] : view<2049xi32> -> i32
  %nki = index.cast %nkraw : i32 to index
  %nk = index.assume %nki [range(%nki, 1, 2048)] : index
  %lastnk = index.sub %nk, {K(1)} : index

  %wave = index.div %tid, {K(32)} : index
  %lane = index.rem %tid, {K(32)} : index
  %sub = index.rem %lane, {K(16)} : index
  %parity = index.div %lane, {K(16)} : index
  %lane2 = index.mul %lane, {K(2)} : index
  %rA = index.mul %wave, {K(2)} : index
  %rB = index.add %rA, {K(1)} : index
  %hAabs = index.madd %bx, {K(16)}, %rA : index
  %hBabs = index.madd %bx, {K(16)}, %rB : index
  %hsub = index.madd %bx, {K(16)}, %sub : index''')

    if qlds:
        for hname, rname, habs in (('A', '%rA', '%hAabs'), ('B', '%rB', '%hBabs')):
            for b in range(16):
                w(f'''  %c{hname}_{b} = index.add %lane, {K(32*b)} : index
  %qa{hname}_{b} = view.load %qabsv[{habs}, %c{hname}_{b}] : view<32x512xf32> -> f32
  %qah{hname}_{b} = scalar.fptrunc %qa{hname}_{b} : f32 to f16
  %qahf{hname}_{b} = scalar.extf %qah{hname}_{b} : f16 to f32
  %qad{hname}_{b} = scalar.subf %qa{hname}_{b}, %qahf{hname}_{b} : f32
  %qal{hname}_{b} = scalar.fptrunc %qad{hname}_{b} : f32 to f16
  view.store %qah{hname}_{b}, %qhiv[{rname}, %c{hname}_{b}] : f16, view<16x584xf16>
  view.store %qal{hname}_{b}, %qliv[{rname}, %c{hname}_{b}] : f16, view<16x584xf16>''')
            for b in range(2):
                w(f'''  %rc{hname}_{b} = index.add %lane, {K(32*b)} : index
  %rstore{hname}_{b} = index.add %rc{hname}_{b}, {K(512)} : index
  %qr{hname}_{b} = view.load %ropev[{habs}, %rc{hname}_{b}] : view<32x64xf32> -> f32
  %qrh{hname}_{b} = scalar.fptrunc %qr{hname}_{b} : f32 to f16
  %qrhf{hname}_{b} = scalar.extf %qrh{hname}_{b} : f16 to f32
  %qrd{hname}_{b} = scalar.subf %qr{hname}_{b}, %qrhf{hname}_{b} : f32
  %qrl{hname}_{b} = scalar.fptrunc %qrd{hname}_{b} : f32 to f16
  view.store %qrh{hname}_{b}, %qhiv[{rname}, %rstore{hname}_{b}] : f16, view<16x584xf16>
  view.store %qrl{hname}_{b}, %qliv[{rname}, %rstore{hname}_{b}] : f16, view<16x584xf16>''')
        w('  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')

    w(f'''  %z8v = vector.splatf 0.0 : vector<8xf32>
  %qinit = vector.fragment<init> %z8v shape [{K(16)}, {K(16)}] : vector<8xf32>
  %fsneg = scalar.constant -3.0e38 : f32
  %fszero = scalar.constant 0.0 : f32
  %fsscale = scalar.constant 0.0625 : f32
  %z2c = vector.splat %fszero : vector<2xf32>
  %col = index.mul %wave, {K(32)} : index
  %dim0 = index.add %col, %sub : index
  %dim1 = index.add %dim0, {K(16)} : index
  %hA = index.mul %wave, {K(2)} : index
  %hB = index.add %hA, {K(1)} : index''')

    init_pairs = ['%mA = %fsneg : f32', '%mB = %fsneg : f32', '%lA = %fszero : f32', '%lB = %fszero : f32'] + \
                 [f'%a{i} = %z2c : vector<2xf32>' for i in range(16)]
    types = ', '.join(['f32'] * 4 + ['vector<2xf32>'] * 16)
    outs = ', '.join(['%omA', '%omB', '%olA', '%olB'] + [f'%oa{i}' for i in range(16)])
    w(f'  {outs} = scf.for %chunk = [{K(0)} to {K(8)} step {K(1)}]({", ".join(init_pairs)}) -> ({types}) {{')
    w(f'''    %cbase = index.mul %chunk, {K(256)} : index
    %nkrem0 = index.sub %nk, %cbase : index
    %nkrem = index.max %nkrem0, {K(0)} : index
    %valid = index.min %nkrem, {K(256)} : index
    %tidx0 = index.add %cbase, %dim0 : index
    %cidx0 = index.min %tidx0, %lastnk : index
    %tidx1 = index.add %cbase, %dim1 : index
    %cidx1 = index.min %tidx1, %lastnk : index
    %k1idx0 = index.add %cidx0, {K(1)} : index
    %k1idx1 = index.add %cidx1, {K(1)} : index
    %ks0raw = view.load %keysv[%k1idx0] : view<2049xi32> -> i32
    %ks1raw = view.load %keysv[%k1idx1] : view<2049xi32> -> i32
    %ks0i = index.cast %ks0raw : i32 to index
    %ks1i = index.cast %ks1raw : i32 to index
    %ks0 = index.assume %ks0i [range(%ks0i, 0, 1048575)] : index
    %ks1 = index.assume %ks1i [range(%ks1i, 0, 1048575)] : index''')
    c0, c1, f0, f1 = '%qinit', '%qinit', '%qinit', '%qinit'
    # Issue four K16 steps' loads before their products: fewer stalls at long
    # contexts, where key rows come from memory. Six steps spill registers.
    ahead, products = 4, []
    for kk in range(36):
        koff = 16 * kk
        if kk and kk % ahead == 0:
            w('    scf.schedule.fence')
        if qlds:
            w(f'    %lh_{kk} = vector.load %qhiv[%sub, {K(koff)}] : view<16x584xf16> -> vector<16xf16>')
            w(f'    %ll_{kk} = vector.load %qliv[%sub, {K(koff)}] : view<16x584xf16> -> vector<16xf16>')
        else:
            if kk < 32:
                w(f'    %qab_{kk} = vector.load %qabsv[%hsub, {K(koff)}] : view<32x512xf32> -> vector<16xf32>')
            else:
                w(f'    %qab_{kk} = vector.load %ropev[%hsub, {K(koff-512)}] : view<32x64xf32> -> vector<16xf32>')
            ph, pl = [], []
            for j in range(16):
                w(f'''    %qa_{kk}_{j} = vector.extract %qab_{kk}[{j}] : vector<16xf32> -> f32
    %qhf_{kk}_{j} = scalar.fptrunc %qa_{kk}_{j} : f32 to f16
    %qhe_{kk}_{j} = scalar.extf %qhf_{kk}_{j} : f16 to f32
    %qdf_{kk}_{j} = scalar.subf %qa_{kk}_{j}, %qhe_{kk}_{j} : f32
    %qll_{kk}_{j} = scalar.fptrunc %qdf_{kk}_{j} : f32 to f16''')
                ph.append(f'%qhf_{kk}_{j}')
                pl.append(f'%qll_{kk}_{j}')
            w(f'    %lh_{kk} = vector.from_elements {", ".join(ph)} : vector<16xf16>')
            w(f'    %ll_{kk} = vector.from_elements {", ".join(pl)} : vector<16xf16>')
        w(f'''    %lhs_{kk} = vector.fragment<lhs> %lh_{kk} shape [{K(16)}, {K(16)}] : vector<16xf16>
    %res_{kk} = vector.fragment<lhs> %ll_{kk} shape [{K(16)}, {K(16)}] : vector<16xf16>
    %w0_{kk} = vector.load %cachev[%ks0, {K(koff)}] : view<{CAP}x576xf16> -> vector<16xf16>
    %w1_{kk} = vector.load %cachev[%ks1, {K(koff)}] : view<{CAP}x576xf16> -> vector<16xf16>
    %r0_{kk} = vector.fragment<rhs> %w0_{kk} shape [{K(16)}, {K(16)}] : vector<16xf16>
    %r1_{kk} = vector.fragment<rhs> %w1_{kk} shape [{K(16)}, {K(16)}] : vector<16xf16>''')
        products.append(f'''    %nc0_{kk} = vector.mma %lhs_{kk}, %r0_{kk}, {c0} : vector<16xf16>, vector<16xf16>, vector<8xf32>
    %nc1_{kk} = vector.mma %lhs_{kk}, %r1_{kk}, {c1} : vector<16xf16>, vector<16xf16>, vector<8xf32>
    %nf0_{kk} = vector.mma %res_{kk}, %r0_{kk}, {f0} : vector<16xf16>, vector<16xf16>, vector<8xf32>
    %nf1_{kk} = vector.mma %res_{kk}, %r1_{kk}, {f1} : vector<16xf16>, vector<16xf16>, vector<8xf32>''')
        c0, c1, f0, f1 = f'%nc0_{kk}', f'%nc1_{kk}', f'%nf0_{kk}', f'%nf1_{kk}'
        if kk % ahead == ahead - 1:
            w('    scf.schedule.fence')
            for product in products:
                w(product)
            products.clear()
    w(f'''    %dot0 = vector.addf {c0}, {f0} : vector<8xf32>
    %dot1 = vector.addf {c1}, {f1} : vector<8xf32>''')
    for i in range(8):
        w(f'''    %rw{i} = index.add %parity, {K(2*i)} : index
    %d0_{i} = vector.extract %dot0[{i}] : vector<8xf32> -> f32
    %d1_{i} = vector.extract %dot1[{i}] : vector<8xf32> -> f32
    %s0_{i} = scalar.mulf %d0_{i}, %fsscale : f32
    %s1_{i} = scalar.mulf %d1_{i}, %fsscale : f32
    view.store %s0_{i}, %scores[%rw{i}, %dim0] : f32, view<16x256xf32>
    view.store %s1_{i}, %scores[%rw{i}, %dim1] : f32, view<16x256xf32>''')
    w('    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')

    for hname, hidx, mold, lold in (('A', '%hA', '%mA', '%lA'), ('B', '%hB', '%mB', '%lB')):
        for t in range(8):
            w(f'''    %ko{hname}_{t} = index.add %lane, {K(32*t)} : index
    %ok{hname}_{t} = index.cmp ult, %ko{hname}_{t}, %valid : index
    %sc{hname}_{t} = view.load %scores[{hidx}, %ko{hname}_{t}] : view<16x256xf32> -> f32
    %ms{hname}_{t} = scf.select %ok{hname}_{t}, %sc{hname}_{t}, %fsneg : f32''')
        mx = f'%ms{hname}_0'
        for t in range(1, 8):
            w(f'    %mx{hname}_{t} = scalar.maxnumf {mx}, %ms{hname}_{t} : f32')
            mx = f'%mx{hname}_{t}'
        w(f'''    %cm{hname} = kernel.subgroup.reduce<maxnumf> {mx} : f32
    %mn{hname} = scalar.maxnumf {mold}, %cm{hname} : f32
    %md{hname} = scalar.subf {mold}, %mn{hname} : f32
    %corr{hname} = scalar.expf<afn> %md{hname} : f32''')
        ps = []
        for t in range(8):
            w(f'''    %pd{hname}_{t} = scalar.subf %ms{hname}_{t}, %mn{hname} : f32
    %p{hname}_{t} = scalar.expf<afn> %pd{hname}_{t} : f32''')
            ps.append(f'%p{hname}_{t}')
        s = ps[0]
        for t in range(1, 8):
            w(f'    %ps{hname}_{t} = scalar.addf {s}, {ps[t]} : f32')
            s = f'%ps{hname}_{t}'
        w(f'''    %cs{hname} = kernel.subgroup.reduce<addf> {s} : f32
    %lcd{hname} = scalar.mulf {lold}, %corr{hname} : f32
    %ln{hname} = scalar.addf %lcd{hname}, %cs{hname} : f32
    %cv{hname} = vector.splat %corr{hname} : vector<2xf32>''')
        for t in range(8):
            w(f'    view.store %p{hname}_{t}, %scores[{hidx}, %ko{hname}_{t}] : f32, view<16x256xf32>')

    resc = []
    for hname in ('A', 'B'):
        for i in range(8):
            k = i if hname == 'A' else 8 + i
            w(f'    %rs{hname}_{i} = vector.mulf %a{k}, %cv{hname} : vector<2xf32>')
            resc.append(f'%rs{hname}_{i}')
    w('    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')

    pv_init = ', '.join(f'%pa{i} = {v} : vector<2xf32>' for i, v in enumerate(resc))
    pv_types = ', '.join(['vector<2xf32>'] * 16)
    pv_outs = ', '.join(f'%pv{i}' for i in range(16))
    w(f'    {pv_outs} = scf.for %j = [{K(0)} to {K(256)} step {K(depth)}]({pv_init}) -> ({pv_types}) {{')
    for r in range(depth):
        w(f'''      %jraw_{r} = index.add %j, {K(r)} : index
      %j_{r} = index.min %jraw_{r}, {K(255)} : index
      %jglob_{r} = index.add %cbase, %j_{r} : index
      %jk_{r} = index.min %jglob_{r}, %lastnk : index
      %jk1_{r} = index.add %jk_{r}, {K(1)} : index
      %kpraw_{r} = view.load %keysv[%jk1_{r}] : view<2049xi32> -> i32
      %kpi_{r} = index.cast %kpraw_{r} : i32 to index
      %kp_{r} = index.assume %kpi_{r} [range(%kpi_{r}, 0, 1048575)] : index
      %pA_{r} = view.load %scores[%hA, %j_{r}] : view<16x256xf32> -> f32
      %pB_{r} = view.load %scores[%hB, %j_{r}] : view<16x256xf32> -> f32''')
        for i in range(8):
            w(f'''      %vo_{r}_{i} = index.add %lane2, {K(64*i)} : index
      %vh_{r}_{i} = vector.load %cachev[%kp_{r}, %vo_{r}_{i}] : view<{CAP}x576xf16> -> vector<2xf16>''')
    acc_a = [f'%pa{i}' for i in range(8)]
    acc_b = [f'%pa{8+i}' for i in range(8)]
    for r in range(depth):
        for i in range(8):
            # @mla_fold_lo/hi (mla.py) convert the FP16 value inside the multiply-add.
            for side, prob, acc in (('a', '%pA', acc_a), ('b', '%pB', acc_b)):
                n = f'%n{side}_{r}_{i}'
                for k, half in enumerate(('lo', 'hi')):
                    w(f'''      {n}_x{k} = vector.extract {acc[i]}[{k}] : vector<2xf32> -> f32
      {n}_{k} = low.invoke @mla_fold_{half}(%vh_{r}_{i}, {prob}_{r}, {n}_x{k}) : (vector<2xf16>, f32, f32) -> (f32)''')
                w(f'      {n} = vector.from_elements {n}_0, {n}_1 : vector<2xf32>')
                acc[i] = n
    w('      scf.yield ' + ', '.join(acc_a + acc_b) + f' : {pv_types}')
    w('    }')
    w('    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
    carry_out = ['%mnA', '%mnB', '%lnA', '%lnB'] + [f'%pv{i}' for i in range(16)]
    w('    scf.yield ' + ', '.join(carry_out) + f' : {types}')
    w('  }')

    w('  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
    for hname, mfin, lfin, rloc, habs in (('A', '%omA', '%olA', '%rA', '%hAabs'), ('B', '%omB', '%olB', '%rB', '%hBabs')):
        w(f'''  %sink{hname} = view.load %sinksv[{habs}] : view<32xf32> -> f32
  %mx{hname} = scalar.maxnumf {mfin}, %sink{hname} : f32
  %emd{hname} = scalar.subf {mfin}, %mx{hname} : f32
  %esd{hname} = scalar.subf %sink{hname}, %mx{hname} : f32
  %fac{hname} = scalar.expf<afn> %emd{hname} : f32
  %pri{hname} = scalar.expf<afn> %esd{hname} : f32
  %den{hname} = scalar.fmaf {lfin}, %fac{hname}, %pri{hname} : f32
  %num{hname} = scalar.divf %fac{hname}, %den{hname} : f32
  %nrmv{hname} = vector.splat %num{hname} : vector<2xf32>''')
        for i in range(8):
            idx = i if hname == 'A' else 8 + i
            w(f'''  %o{hname}_{i} = vector.mulf %oa{idx}, %nrmv{hname} : vector<2xf32>
  %e{hname}_{i}0 = vector.extract %o{hname}_{i}[0] : vector<2xf32> -> f32
  %e{hname}_{i}1 = vector.extract %o{hname}_{i}[1] : vector<2xf32> -> f32
  %ci{hname}_{i}0 = index.add %lane2, {K(64*i)} : index
  %ci{hname}_{i}1 = index.add %ci{hname}_{i}0, {K(1)} : index
  view.store %e{hname}_{i}0, %yv[{rloc}, %ci{hname}_{i}0] : f32, view<16x512xf32>
  view.store %e{hname}_{i}1, %yv[{rloc}, %ci{hname}_{i}1] : f32, view<16x512xf32>''')

    w(f'''  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %qr = index.div %tid, {K(16)} : index
  %qbk = index.rem %tid, {K(16)} : index
  %ch0 = index.mul %qbk, {K(32)} : index
  %gh = index.madd %bx, {K(16)}, %qr : index
  %didx = index.madd %gh, {K(16)}, %qbk : index
  %qblock = index.mul %gh, {K(512)} : index
  %qbase = index.add %qblock, %ch0 : index
  %qword0 = index.div %qbase, {K(4)} : index''')
    for j in range(32):
        w(f'''  %qidx_{j} = index.add %ch0, {K(j)} : index
  %qv_{j} = view.load %yv[%qr, %qidx_{j}] : view<16x512xf32> -> f32
  %qa_{j} = scalar.absf %qv_{j} : f32''')
    pk = '%qa_0'
    for j in range(1, 32):
        w(f'  %qmax_{j} = scalar.maxnumf {pk}, %qa_{j} : f32')
        pk = f'%qmax_{j}'
    w(f'''  %fsonef = scalar.constant 1.0 : f32
  %c127f = scalar.constant 127.0 : f32
  %qscale = scalar.divf {pk}, %c127f : f32
  %qisnz = scalar.cmpf ogt, %qscale, %fszero : f32
  %qdiv = scf.select %qisnz, %qscale, %fsonef : f32
  %qbias = scalar.constant 12582912.0 : f32
  view.store %qscale, %dv[%didx] : f32, view<512xf32>''')
    for word in range(8):
        for byte in range(4):
            j = word * 4 + byte
            w(f'''  %nrm_{j} = scalar.divf %qv_{j}, %qdiv : f32
  %rnd_{j} = scalar.addf %nrm_{j}, %qbias : f32
  %bts_{j} = scalar.bitcast %rnd_{j} : f32 to i32
  %mask{j} = scalar.constant 255 : i32
  %b{j} = scalar.andi %bts_{j}, %mask{j} : i32''')
            if byte:
                w(f'''  %sh{j} = scalar.constant {8*byte} : i32
  %s{j} = scalar.shli %b{j}, %sh{j} : i32''')
        comb = f'%b{word*4}'
        for byte in range(1, 4):
            j = word * 4 + byte
            w(f'  %or{j} = scalar.ori {comb}, %s{j} : i32')
            comb = f'%or{j}'
        w(f'''  %wo_{word} = index.add %qword0, {K(word)} : index
  view.store {comb}, %codesv[%wo_{word}] : i32, view<8192xi32>''')
    w('  kernel.return\n}\n')
    print('\n'.join(out))


if __name__ == '__main__':
    emit('sparse_wmma_u_d4', 4, True)
    emit('sparse_wmma_u_d8', 8, True)
    emit('sparse_wmma_u_d16', 16, True)
