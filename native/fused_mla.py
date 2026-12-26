"""Single-launch fused sparse MLA prefill kernel (4 heads per wave, 8 waves, depth 4).
Called by mla.py with itself as module M so all mla helpers share one namespace."""


def emit_fs2_g4_d4_32(M):
    CAP = 1048576
    PREDECL = {0: '%c0', 1: '%c1', 2: '%c2', 32: '%c32'}

    def flat_names(pfx, hpw):
        out = []
        for g in range(hpw):
            out += [f'%{pfx}m{g}', f'%{pfx}l{g}'] + [f'%{pfx}a{g}_{i}' for i in range(8)]
        return out

    def flat_types(hpw):
        return (['f32', 'f32'] + ['vector<2xf32>']*8) * hpw

    def emit(name, hpw, waves, gx, depth):
        needed = set(range(0, 70)) | {hpw, waves, depth, 64, 128, 256, 512}
        needed |= {64*i for i in range(8)} | {64*i+1 for i in range(8)} | {4*q for q in range(8)}
        cmap = dict(PREDECL)
        M.begin(name, 32, (gx, 1), waves * 32, batched=True,
                  qabs='32x8x32x2xf32', rope='32x32x2xf32',
                  cache=f'{CAP}x9x32x2xf16', keys='2049xi32',
                  sinks='32xf32', codes='32x128x4xi8', d='32x16xf32')
        M.key_count(32)
        for n in sorted(needed):
            if n not in cmap:
                nm = f'%ck_{n}'
                print(f'  {nm} = index.constant {n} : index')
                cmap[n] = nm
        def K(n):
            assert n in cmap, f"missing const {n}"
            return cmap[n]

        print('  %fsneg = scalar.constant -3.0e38 : f32')
        print('  %fszero = scalar.constant 0.0 : f32')
        print('  %fsz2 = vector.splat %fszero : vector<2xf32>')
        print('  %fsscale = scalar.constant 0.0625 : f32')
        print('  %lane = index.rem %tid, %c32 : index')
        print('  %wave = index.div %tid, %c32 : index')
        print(f'  %lane2 = index.mul %lane, {K(2)} : index')
        if gx > 1:
            print(f'  %bxw = index.mul %bx, {K(waves)} : index')
            print(f'  %hw = index.add %bxw, %wave : index')
        else:
            print(f'  %hw = index.add %wave, {K(0)} : index')
        print(f'  %head_base = index.mul %hw, {K(hpw)} : index')
        print(f'  %nkc31 = index.add %nk, {K(31)} : index')
        print(f'  %numc_raw = index.div %nkc31, {K(32)} : index')
        print(f'  %numc = index.assume %numc_raw [range(%numc_raw, 1, 64)] : index')

        for g in range(hpw):
            if g == 0:
                hg = '%head_base'
            else:
                hg = f'%hg_{g}'
                print(f'  {hg} = index.add %head_base, {K(g)} : index')
            for j in range(9):
                vn = f'%qv{g}_{j}'
                if j < 8:
                    print(f'  {vn} = vector.load %qabsv[{hg}, {j}, %lane, 0] : view<32x8x32x2xf32> -> vector<2xf32>')
                else:
                    print(f'  {vn} = vector.load %ropev[{hg}, %lane, 0] : view<32x32x2xf32> -> vector<2xf32>')
                print(f'  %q{g}_{j}_0 = vector.extract {vn}[0] : vector<2xf32> -> f32')
                print(f'  %q{g}_{j}_1 = vector.extract {vn}[1] : vector<2xf32> -> f32')

        ores = flat_names('ores_', hpw)
        oin = flat_names('oin_', hpw)
        ires = flat_names('ires_', hpw)
        inn = flat_names('in_', hpw)
        tys = flat_types(hpw)
        sig = ', '.join(tys)
        oinit = ', '.join(f'{oin[k]} = {("%fsneg" if k%10==0 else "%fszero" if k%10==1 else "%fsz2")} : {tys[k]}' for k in range(len(tys)))
        print(f'  {", ".join(ores)} = scf.for %blk = [%c0 to %numc step %c1]({oinit}) -> ({sig}) {{')
        print(f'    %ostart = index.mul %blk, {K(32)} : index')
        print(f'    %ostop = index.max %nk, %ostart : index')
        print('    %oleft = index.sub %ostop, %ostart : index')
        print(f'    %ont = index.min %oleft, {K(32)} : index')
        print('    %oentry = index.add %ostart, %lane : index')
        print('    %oentry1 = index.add %oentry, %c1 : index')
        print('    %okey = index.min %oentry1, %nk : index')
        print('    %omypos = view.load %keysv[%okey] : view<2049xi32> -> i32')

        iinit = ', '.join(f'{inn[k]} = {oin[k]} : {tys[k]}' for k in range(len(tys)))
        print(f'    {", ".join(ires)} = scf.for %iter = [%c0 to %ont step {K(depth)}]({iinit}) -> ({sig}) {{')
        # Batch depth loads per r then math per r (exact attend_chunk structure)
        for r in range(depth):
            print(f'      %off{r} = index.constant {r} : index')
            print(f'      %at{r} = index.add %iter, %off{r} : index')
            print(f'      %active{r} = index.cmp ult, %at{r}, %ont : index')
            print(f'      %j{r} = scf.select %active{r}, %at{r}, %iter : index')
            print(f'      %src{r} = index.cast %j{r} : index to i32')
            print(f'      %raw{r} = kernel.subgroup.broadcast %omypos from %src{r} : i32, i32')
            print(f'      %rowa{r} = scalar.assume %raw{r} [range(%raw{r}, 0, 1048575)] : i32')
            print(f'      %slot{r} = index.cast %rowa{r} : i32 to index')
            for j in range(9):
                print(f'      %half{r}_{j} = vector.load %cachev[%slot{r}, {j}, %lane, 0] : view<{CAP}x9x32x2xf16> -> vector<2xf16>')
        for r in range(depth):
            for j in range(9):
                print(f'      %kv{r}_{j} = vector.extf %half{r}_{j} : vector<2xf16> to vector<2xf32>')
                for k in (1, 0):
                    print(f'      %k{r}_{j}_{k} = vector.extract %kv{r}_{j}[{k}] : vector<2xf32> -> f32')
            # dots per head
            for g in range(hpw):
                dots = ['%fszero']
                # build accumulator in python variable
                acc = '%fszero'
                for j in range(9):
                    for k in (1, 0):
                        dn = f'%dot{r}_{g}_{j}_{k}'
                        print(f'      {dn} = scalar.fmaf %q{g}_{j}_{k}, %k{r}_{j}_{k}, {acc} : f32')
                        acc = dn
                s = M.warp_sum(acc, f'ws{r}_{g}')
                if r == 0:
                    print(f'      %score{r}_{g} = scalar.mulf {s}, %fsscale : f32')
                else:
                    print(f'      %rawscore{r}_{g} = scalar.mulf {s}, %fsscale : f32')
                    print(f'      %score{r}_{g} = scf.select %active{r}, %rawscore{r}_{g}, %fsneg : f32')
        # Sequential online softmax over r for each head (tracks updated m, den, acc names in Python)
        mcur = {g: inn[10*g] for g in range(hpw)}
        lcur = {g: inn[10*g+1] for g in range(hpw)}
        acur = {(g, i): inn[10*g+2+i] for g in range(hpw) for i in range(8)}
        for g in range(hpw):
            for r in range(depth):
                t = f'{r}_{g}'
                nm, nl = f'%next{t}', f'%ls{t}'
                print(f'      {nm} = scalar.maxnumf %score{t}, {mcur[g]} : f32')
                print(f'      %diff{t} = scalar.subf {mcur[g]}, {nm} : f32')
                print(f'      %shift{t} = scalar.subf %score{t}, {nm} : f32')
                print(f'      %corr{t} = scalar.expf<afn> %diff{t} : f32')
                print(f'      %prob{t} = scalar.expf<afn> %shift{t} : f32')
                print(f'      {nl} = scalar.fmaf {lcur[g]}, %corr{t}, %prob{t} : f32')
                print(f'      %cv{t} = vector.splat %corr{t} : vector<2xf32>')
                print(f'      %pv{t} = vector.splat %prob{t} : vector<2xf32>')
                for i in range(8):
                    old = f'%old{t}_{i}'
                    new = f'%new{t}_{i}'
                    print(f'      {old} = vector.mulf {acur[(g,i)]}, %cv{t} : vector<2xf32>')
                    print(f'      {new} = vector.fmaf %pv{t}, %kv{r}_{i}, {old} : vector<2xf32>')
                    acur[(g, i)] = new
                mcur[g], lcur[g] = nm, nl
        icarry = []
        for g in range(hpw):
            icarry += [mcur[g], lcur[g]] + [acur[(g, i)] for i in range(8)]
        print(f'      scf.yield {", ".join(icarry)} : {sig}')
        print('    }')
        print(f'    scf.yield {", ".join(ires)} : {sig}')
        print('  }')

        # Post-loop normalization + LDS quantize (reuse validated v1 code pattern with ores names)
        lds_bytes = waves * 512 * 4
        print(f'  %ldsbytes = index.constant {lds_bytes} : offset')
        print('  %lds = buffer.alloca<workgroup> align(16) %ldsbytes : buffer')
        print(f'  %ldsv = buffer.view %lds[%off] : buffer -> view<{waves}x512xf32>')
        print('  %dvflat = buffer.view %d[%doff] : buffer -> view<512xf32>')
        print('  %cflat = buffer.view %codes[%codesoff] : buffer -> view<32768xi8>')
        print('  %q127 = scalar.constant 127.0 : f32')
        print('  %qone = scalar.constant 1.0 : f32')
        print('  %qbias = scalar.constant 12582912.0 : f32')

        for p in range(hpw):
            hg = '%head_base' if p == 0 else f'%hg_{p}'
            im, il = ores[10*p], ores[10*p+1]
            print(f'  %sink_{p} = view.load %sinksv[{hg}] : view<32xf32> -> f32')
            print(f'  %mx_{p} = scalar.maxnumf {im}, %sink_{p} : f32')
            print(f'  %emd_{p} = scalar.subf {im}, %mx_{p} : f32')
            print(f'  %esd_{p} = scalar.subf %sink_{p}, %mx_{p} : f32')
            print(f'  %fac_{p} = scalar.expf<afn> %emd_{p} : f32')
            print(f'  %pri_{p} = scalar.expf<afn> %esd_{p} : f32')
            print(f'  %den_{p} = scalar.fmaf {il}, %fac_{p}, %pri_{p} : f32')
            print(f'  %facv_{p} = vector.splat %fac_{p} : vector<2xf32>')
            print(f'  %denv_{p} = vector.splat %den_{p} : vector<2xf32>')
            print('  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
            for i in range(8):
                ra = ores[10*p + 2 + i]
                print(f'  %sc_{p}_{i} = vector.mulf {ra}, %facv_{p} : vector<2xf32>')
                print(f'  %nm_{p}_{i} = vector.divf %sc_{p}_{i}, %denv_{p} : vector<2xf32>')
                print(f'  %e0_{p}_{i} = vector.extract %nm_{p}_{i}[0] : vector<2xf32> -> f32')
                print(f'  %e1_{p}_{i} = vector.extract %nm_{p}_{i}[1] : vector<2xf32> -> f32')
                print(f'  %ia_{p}_{i}0 = index.add %lane2, {K(64*i)} : index')
                print(f'  %ia_{p}_{i}1 = index.add %lane2, {K(64*i+1)} : index')
                print(f'  view.store %e0_{p}_{i}, %ldsv[%wave, %ia_{p}_{i}0] : f32, view<{waves}x512xf32>')
                print(f'  view.store %e1_{p}_{i}, %ldsv[%wave, %ia_{p}_{i}1] : f32, view<{waves}x512xf32>')
            print('  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
            print(f'  %isq_{p} = index.cmp ult, %lane, {K(16)} : index')
            print(f'  scf.if %isq_{p} {{')
            print(f'    %qh_off_{p} = index.mul {hg}, {K(16)} : index')
            print(f'    %d_idx_{p} = index.add %qh_off_{p}, %lane : index')
            print(f'    %ch0_{p} = index.mul %lane, {K(32)} : index')
            print(f'    %qhb512_{p} = index.mul {hg}, {K(512)} : index')
            print(f'    %cb_{p} = index.add %qhb512_{p}, %ch0_{p} : index')
            vals = []
            for q in range(8):
                print(f'    %coff_{p}_{q} = index.add %ch0_{p}, {K(4*q)} : index')
                print(f'    %vv_{p}_{q} = vector.load %ldsv[%wave, %coff_{p}_{q}] : view<{waves}x512xf32> -> vector<4xf32>')
                for k in range(4):
                    vn = f'%val_{p}_{q}_{k}'
                    print(f'    {vn} = vector.extract %vv_{p}_{q}[{k}] : vector<4xf32> -> f32')
                    vals.append(vn)
            peak = None
            for idx, v in enumerate(vals):
                ab = f'%abs_{p}_{idx}'
                print(f'    {ab} = scalar.absf {v} : f32')
                if peak is None:
                    peak = ab
                else:
                    mp = f'%mxp_{p}_{idx}'
                    print(f'    {mp} = scalar.maxnumf {peak}, {ab} : f32')
                    peak = mp
            print(f'    %scale_{p} = scalar.divf {peak}, %q127 : f32')
            print(f'    %isnz_{p} = scalar.cmpf ogt, %scale_{p}, %fszero : f32')
            print(f'    %divisor_{p} = scf.select %isnz_{p}, %scale_{p}, %qone : f32')
            print(f'    view.store %scale_{p}, %dvflat[%d_idx_{p}] : f32, view<512xf32>')
            for j, v in enumerate(vals):
                print(f'    %nrm_{p}_{j} = scalar.divf {v}, %divisor_{p} : f32')
                print(f'    %rnd_{p}_{j} = scalar.addf %nrm_{p}_{j}, %qbias : f32')
                print(f'    %bts_{p}_{j} = scalar.bitcast %rnd_{p}_{j} : f32 to i32')
                print(f'    %cde_{p}_{j} = scalar.trunci %bts_{p}_{j} : i32 to i8')
                if j == 0:
                    cidx = f'%cb_{p}'
                else:
                    cidx = f'%ci_{p}_{j}'
                    print(f'    {cidx} = index.add %cb_{p}, {K(j)} : index')
                print(f'    view.store %cde_{p}_{j}, %cflat[{cidx}] : i8, view<32768xi8>')
            print('  }')
        M.end()


    emit('fs2_g4_d4', hpw=4, waves=8, gx=1, depth=4)
