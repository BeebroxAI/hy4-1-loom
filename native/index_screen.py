"""Sparse-index selection for deep contexts: screen all pools with FP16 matrix products, score the survivors exactly.

hy4_ix_screen   grid (ceil(rows/8), pools/2048): approximate scores for 8 rows by 16 heads, as 16-bit histogram bins.
                It also derives the row bound S below. Unused rows of the last group are scored and ignored.
hy4_ix_refine   one workgroup per row. Every pool that could still be in the top 511 gets its exact score.
    S = scale * P * sum_h |w_h| (|q_h| + 0.01) bounds every |score|, where P = sqrt(128) max|norm| bounds a pool's
    length: a pool is an RMS-normalised vector times norm, then rotated. FP16 inputs move a score by at most
    B = 1.06/1024 S; the 0.01 covers FP16 denormals, and a query too long for FP16 puts every pool in bin 0, so all are kept.
    Head products are clamped at zero, so scores lie between -(negative-weight part of S) and M, its positive-weight
    part: a range of width S. Histogram (M - approx) * 8192/S. If the 511th largest approx is in bin c, every true
    pick is in a bin <= c+18: 2B is 17 bins, plus one for the bin width. Ties are safe, a dropped pool is strictly
    below the exact cutoff.
    Per row of the score buffer: exact keys at [0,n), pool ids at [131072,131072+n) in rising order, n at [262143].
hy4_ix_select_c hy4_ix_select_r13 over that short list.
The picks equal hy4_ix_score_t4 plus hy4_ix_select_r13 bit for bit, whatever the number of survivors.
Contexts up to 524,288 tokens (131,072 pools).
"""
import contextlib
import io

import index_tiles as it
import indexer as ix
import ix_select

ROWS, HEADS = 8, 16
BATCH = 16                         # rows per launch
PAD = 136                          # 8 unused values per query row avoid LDS bank conflicts
BINS, REACH, HALF = 8192, 18, 131072


def screen(steps=8, waves=8):
    P = print
    qbytes = ROWS*HEADS*PAD*2
    P(f'''kernel.def export("hy4_ix_screen") @hy4_ix_screen() {{
  %gx = index.constant {BATCH//ROWS} : index
  %gy = index.constant {4096//(waves*steps)} : index
  %one = index.constant 1 : index
  %threads = index.constant {waves*32} : index
  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%state: buffer, %q: buffer, %proj: buffer, %pooled: buffer, %score: buffer, %norm: buffer) {{
  %off = index.constant 0 : offset
  %bx = kernel.workgroup.id<x> : index
  %by = kernel.workgroup.id<y> : index
  %tid = kernel.workitem.id<x> : index''')
    for n in sorted({*range(0, 33), 64, 128, 512, ROWS*HEADS, waves*32, waves, steps, *range(0, 128, 16), PAD}):
        P(f'  %c{n} = index.constant {n} : index')
    P(f'''  %rowbase = index.mul %bx, %c{ROWS} : index
  %lane = index.rem %tid, %c32 : index
  %wave = index.div %tid, %c32 : index
  %sub = index.rem %lane, %c16 : index
  %parity = index.div %lane, %c16 : index
  %kv = buffer.view %pooled[%off] : buffer -> view<{ix.HALF_POOL}>
  %bytes = index.constant {qbytes+ROWS*HEADS*4+ROWS*8} : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %ql = buffer.view %lds[%off] : buffer -> view<{ROWS*HEADS}x{PAD}xf16>
  %woff = index.constant {qbytes} : offset
  %wl = buffer.view %lds[%woff] : buffer -> view<{ROWS*HEADS}xf32>
  %boff = index.constant {qbytes+ROWS*HEADS*4} : offset
  %bl = buffer.view %lds[%boff] : buffer -> view<{ROWS}x2xf32>
  %nvw = buffer.view %norm[%off] : buffer -> view<128xf32>
  %scale = scalar.constant 0.022097086533904076 : f32
  %zero = scalar.constant 0.0 : f32
  %qpitch = index.constant 131072 : offset
  %spitch = index.constant 6464 : offset
  %opitch = index.constant 1048576 : offset''')
    for r in range(ROWS):
        P(f'''  %row{r} = index.add %rowbase, %c{r} : index
  %qo{r} = index.scale %row{r}, %qpitch : index, offset -> offset
  %oo{r} = index.scale %row{r}, %opitch : index, offset -> offset
  %qv{r} = buffer.view %q[%qo{r}] : buffer -> view<2048xf32>
  %pv{r} = buffer.view %proj[%qo{r}] : buffer -> view<16xf32>
  %ov{r} = buffer.view %score[%oo{r}] : buffer -> view<{HALF}xi16>''')
    # Positions rise by one per row. Short passes leave the last rows unused, so count from the first one.
    P(f'''  %so = index.scale %rowbase, %spitch : index, offset -> offset
  %sv = buffer.view %state[%so] : buffer -> view<2xi32>
  %pi = view.load %sv[0] : view<2xi32> -> i32
  %pr0 = index.cast %pi : i32 to index
  %pr1 = index.add %pr0, %c{ROWS-1} : index
  %pcap = index.constant 524287 : index
  %pr = index.min %pr1, %pcap : index
  %p = index.assume %pr [range(%pr, 2044, 524287)] : index
  %count = index.div %p, %c4 : index
  %lastpool = index.sub %count, %c1 : index
  %end = index.div %lastpool, %c32 : index''')
    # Fill LDS: every thread copies 2048/threads values of each row.
    per = 2048//(waves*32)
    for u in range(per):
        P(f'''  %v{u}b = index.constant {u*waves*32} : index
  %v{u} = index.add %v{u}b, %tid : index
  %vh{u} = index.div %v{u}, %c128 : index
  %vk{u} = index.rem %v{u}, %c128 : index''')
        for r in range(ROWS):
            P(f'''  %hb{u}_{r} = index.constant {r*HEADS} : index
  %hr{u}_{r} = index.add %hb{u}_{r}, %vh{u} : index
  %qf{u}_{r} = view.load %qv{r}[%v{u}] : view<2048xf32> -> f32
  %qh{u}_{r} = scalar.fptrunc %qf{u}_{r} : f32 to f16
  view.store %qh{u}_{r}, %ql[%hr{u}_{r}, %vk{u}] : f16, view<{ROWS*HEADS}x{PAD}xf16>''')
    P(f'''  %isw = index.cmp ult, %tid, %c16 : index
  scf.if %isw {{''')
    for r in range(ROWS):
        P(f'''    %wa{r} = index.assume %tid [range(%tid, 0, 15)] : index
    %w{r} = view.load %pv{r}[%wa{r}] : view<16xf32> -> f32
    %ws{r} = scalar.mulf %w{r}, %scale : f32
    %wb{r} = index.constant {r*HEADS} : index
    %wi{r} = index.add %wb{r}, %wa{r} : index
    view.store %ws{r}, %wl[%wi{r}] : f32, view<{ROWS*HEADS}xf32>''')
    edges = '\n'.join(f'  %top{r} = view.load %bl[{r}, 0] : view<{ROWS}x2xf32> -> f32\n  %inv{r} = view.load %bl[{r}, 1] : view<{ROWS}x2xf32> -> f32' for r in range(ROWS))
    P(f'''  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
{bound()}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %zv = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zv shape [%c16, %c16] : vector<8xf32>
  %span = index.constant {waves*steps} : index
  %first = index.mul %by, %span : index
  %sub1 = index.add %sub, %c16 : index
  %xor = scalar.constant 16 : i32
  %wsize = scalar.constant 32 : i32
  %high = index.cmp uge, %lane, %c16 : index
  %lastbin = scalar.constant {float(BINS-1)} : f32
{edges}
  scf.for %s = [%c0 to %c{steps} step %c1] {{
    %sw = index.madd %s, %c{waves}, %wave : index
    %tile = index.add %first, %sw : index
    %live = index.cmp ule, %tile, %end : index
    scf.if %live {{
      %tl = index.assume %tile [range(%tile, 0, 4095)] : index
      %base = index.mul %tl, %c32 : index
      %slot = index.add %base, %lane : index''')
    for m in range(2):
        for k in range(8):
            P(f'''      %kp{m}_{k} = vector.load %kv[%tl, %sub{m or ""}, %c{16*k}] : view<{ix.HALF_POOL}> -> vector<16xf16>
      %rh{m}_{k} = vector.fragment<rhs> %kp{m}_{k} shape [%c16, %c16] : vector<16xf16>''')
    for r in range(ROWS):
        P(f'''      %hq{r}b = index.constant {r*HEADS} : index
      %hq{r} = index.add %hq{r}b, %sub : index''')
        acc = ['%init', '%init']
        for k in range(8):
            P(f'''      %lq{r}_{k} = vector.load %ql[%hq{r}, %c{16*k}] : view<{ROWS*HEADS}x{PAD}xf16> -> vector<16xf16>
      %lh{r}_{k} = vector.fragment<lhs> %lq{r}_{k} shape [%c16, %c16] : vector<16xf16>''')
            for m in range(2):
                P(f'      %a{r}_{k}_{m} = vector.mma %lh{r}_{k}, %rh{m}_{k}, {acc[m]} : vector<16xf16>, vector<16xf16>, vector<8xf32>')
                acc[m] = f'%a{r}_{k}_{m}'
        sums = ['%zero', '%zero']
        for i in range(8):
            P(f'''      %wx{r}_{i}b = index.constant {r*HEADS+2*i} : index
      %wx{r}_{i} = index.add %wx{r}_{i}b, %parity : index
      %wv{r}_{i} = view.load %wl[%wx{r}_{i}] : view<{ROWS*HEADS}xf32> -> f32''')
            for m in range(2):
                P(f'''      %d{r}_{i}_{m} = vector.extract {acc[m]}[{i}] : vector<8xf32> -> f32
      %re{r}_{i}_{m} = scalar.maxnumf %d{r}_{i}_{m}, %zero : f32
      %su{r}_{i}_{m} = scalar.fmaf %re{r}_{i}_{m}, %wv{r}_{i}, {sums[m]} : f32''')
                sums[m] = f'%su{r}_{i}_{m}'
        # Lanes 0-15 keep the first 16 pools and lanes 16-31 the others; each needs its partner's 8 heads.
        P(f'''      %mine{r} = scf.select %high, {sums[1]}, {sums[0]} : f32
      %give{r} = scf.select %high, {sums[0]}, {sums[1]} : f32
      %mate{r}, %ok{r} = kernel.subgroup.shuffle<xor> %give{r}, %xor, %wsize : f32, i32, i32
      %sc{r} = scalar.addf %mine{r}, %mate{r} : f32
      %d{r} = scalar.subf %top{r}, %sc{r} : f32
      %x{r} = scalar.mulf %d{r}, %inv{r} : f32
      %xa{r} = scalar.maxnumf %x{r}, %zero : f32
      %xb{r} = scalar.minnumf %xa{r}, %lastbin : f32
      %xi{r} = scalar.fptoui %xb{r} : f32 to i32
      %bin{r} = scalar.trunci %xi{r} : i32 to i16
      view.store %bin{r}, %ov{r}[%slot] : i16, view<{HALF}xi16>''')
    P('    }\n  }')
    ix.end()


def bound():
    """Wave r: bound S and largest score M of row r, stored as (M, BINS/S). An FP16 overflow puts every pool in bin 0."""
    out = ['  %rowi = index.assume %wave [range(%wave, 0, 7)] : index', '  %rb = index.mul %rowi, %c16 : index',
           '  %rh = index.add %rb, %sub : index', '  %c64p = index.mul %parity, %c64 : index']
    prev = '%zero'
    for k in range(4):
        out.append(f'''  %bk{k}o = index.constant {16*k} : index
  %bk{k} = index.add %c64p, %bk{k}o : index
  %bq{k} = vector.load %ql[%rh, %bk{k}] : view<{ROWS*HEADS}x{PAD}xf16> -> vector<16xf16>''')
        for i in range(16):
            out.append(f'''  %be{k}_{i} = vector.extract %bq{k}[{i}] : vector<16xf16> -> f16
  %bx{k}_{i} = scalar.extf %be{k}_{i} : f16 to f32
  %bs{k}_{i} = scalar.fmaf %bx{k}_{i}, %bx{k}_{i}, {prev} : f32''')
            prev = f'%bs{k}_{i}'
    out.append(f'''  %bxor = scalar.constant 16 : i32
  %bsize = scalar.constant 32 : i32
  %bmate, %bok = kernel.subgroup.shuffle<xor> {prev}, %bxor, %bsize : f32, i32, i32
  %bqsum = scalar.addf {prev}, %bmate : f32
  %bn0 = scalar.sqrtf %bqsum : f32
  %bgrow = scalar.constant 1.002 : f32
  %bpad = scalar.constant 0.01 : f32
  %bqn = scalar.fmaf %bn0, %bgrow, %bpad : f32
  %bw = view.load %wl[%rh] : view<{ROWS*HEADS}xf32> -> f32
  %bwa = scalar.absf %bw : f32
  %bwp = scalar.maxnumf %bw, %zero : f32
  %blow = index.cmp eq, %parity, %c0 : index
  %bpa0 = scalar.mulf %bwa, %bqn : f32
  %bpp0 = scalar.mulf %bwp, %bqn : f32
  %bpa = scf.select %blow, %bpa0, %zero : f32
  %bpp = scf.select %blow, %bpp0, %zero : f32
  %bsa = kernel.subgroup.reduce<addf> %bpa : f32
  %bsp = kernel.subgroup.reduce<addf> %bpp : f32''')
    prev = None
    for j in range(4):
        out.append(f'''  %bno{j} = index.constant {32*j} : index
  %bni{j} = index.add %lane, %bno{j} : index
  %bnv{j} = view.load %nvw[%bni{j}] : view<128xf32> -> f32
  %bna{j} = scalar.absf %bnv{j} : f32''')
        if prev: out.append(f'  %bnm{j} = scalar.maxnumf %bna{j}, {prev} : f32')
        prev = f'%bnm{j}' if prev else f'%bna{j}'
    # sqrt(128) max|norm|: the 1/sqrt(2048) of the score is already in the stored weights.
    out.append(f'''  %bnm = kernel.subgroup.reduce<maxnumf> {prev} : f32
  %blen = scalar.constant 11.3146 : f32
  %bns = scalar.mulf %bnm, %blen : f32
  %bs0 = scalar.mulf %bsa, %bns : f32
  %bm0 = scalar.mulf %bsp, %bns : f32
  %btiny = scalar.constant 1.0e-30 : f32
  %bS = scalar.maxnumf %bs0, %btiny : f32
  %bbins = scalar.constant {float(BINS)} : f32
  %binv = scalar.divf %bbins, %bS : f32
  %blead = index.cmp eq, %lane, %c0 : index
  scf.if %blead {{
    view.store %bm0, %bl[%rowi, 0] : f32, view<{ROWS}x2xf32>
    view.store %binv, %bl[%rowi, 1] : f32, view<{ROWS}x2xf32>
  }}''')
    return '\n'.join(out)


def refine():
    P = print
    P('''kernel.def export("hy4_ix_refine") @hy4_ix_refine() {
  %one = index.constant 1 : index
  %rows = index.constant @BATCH@ : index
  %threads = index.constant 512 : index
  kernel.launch.config workgroups(%one, %one, %rows) workgroup_size(%threads, %one, %one) : index
} launch(%state: buffer, %q: buffer, %proj: buffer, %pooled: buffer, %score: buffer) {
  %off = index.constant 0 : offset
  %z = kernel.workgroup.id<z> : index
  %t = kernel.workitem.id<x> : index'''.replace('@BATCH@', str(BATCH)))
    for n in (0, 1, 2, 3, 4, 16, 32, 64, 96, 128, 511, 512): P(f'  %c{n} = index.constant {n} : index')
    P(f'''  %pitch = index.constant 131072 : offset
  %po = index.scale %z, %pitch : index, offset -> offset
  %sp = index.constant 6464 : offset
  %so = index.scale %z, %sp : index, offset -> offset
  %op = index.constant 1048576 : offset
  %oo = index.scale %z, %op : index, offset -> offset
  %sv = buffer.view %state[%so] : buffer -> view<2xi32>
  %qv = buffer.view %q[%po] : buffer -> view<16x128xf32>
  %wv = buffer.view %proj[%po] : buffer -> view<16xf32>
  %pairs = buffer.view %score[%oo] : buffer -> view<{HALF//2}xi32>
  %kv = buffer.view %pooled[%off] : buffer -> view<{ix.FLAT_POOL}>
  %out = buffer.view %score[%oo] : buffer -> view<{ix.SCORE}>
  %bytes = index.constant {BINS*4+18432} : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %hist = buffer.view %lds[%off] : buffer -> view<{BINS}xi32>
  %pos = view.load %sv[0] : view<2xi32> -> i32
  %raw = index.cast %pos : i32 to index
  %p = index.assume %raw [range(%raw, 2044, 524287)] : index
  %nv = index.div %p, %c4 : index
  %zi = scalar.constant 0 : i32
  %low16 = scalar.constant 65535 : i32
  %s16 = scalar.constant 16 : i32
  %nv1 = index.add %nv, %c1 : index
  %np0 = index.div %nv1, %c2 : index
  %npairs = index.assume %np0 [range(%np0, 256, 65536)] : index
  %lastpair = index.sub %npairs, %c1 : index
  %onei = scalar.constant 1 : i32
  %zero = scalar.constant 0.0 : f32
  %all = scalar.constant -1 : i32
  %sign = scalar.constant -2147483648 : i32
  %scale = scalar.constant 0.022097086533904076 : f32''')
    per = BINS//512
    P(f'  %cper = index.constant {per} : index\n  %base = index.mul %t, %cper : index')
    for u in range(per):
        P(f'''  %cu{u} = index.constant {u} : index
  %hi{u} = index.add %base, %cu{u} : index
  view.store %zi, %hist[%hi{u}] : i32, view<{BINS}xi32>''')
    P('''  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.for %j0 = [%t to %npairs step %c512] {
    %j = index.assume %j0 [range(%j0, 0, 65535)] : index
    %two = view.load %pairs[%j] : view<65536xi32> -> i32
    %blo = scalar.andi %two, %low16 : i32
    %bhi = scalar.shrui %two, %s16 : i32
    %bi0 = index.cast %blo : i32 to index
    %bi1 = index.cast %bhi : i32 to index''')
    P(f'''    %bin0 = index.assume %bi0 [range(%bi0, 0, {BINS-1})] : index
    %old0 = view.atomic.rmw<addi> %onei, %hist[%bin0] {{ordering = relaxed, scope = workgroup}} : i32, view<{BINS}xi32> -> i32
    %pj = index.mul %j, %c2 : index
    %pj1 = index.add %pj, %c1 : index
    %both = index.cmp ult, %pj1, %nv : index
    scf.if %both {{
      %bin1 = index.assume %bi1 [range(%bi1, 0, {BINS-1})] : index
      %old1 = view.atomic.rmw<addi> %onei, %hist[%bin1] {{ordering = relaxed, scope = workgroup}} : i32, view<{BINS}xi32> -> i32
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)''')
    tot = '%zi'
    for u in range(per):
        P(f'  %h{u} = view.load %hist[%hi{u}] : view<{BINS}xi32> -> i32\n  %hs{u} = scalar.addi {tot}, %h{u} : i32')
        tot = f'%hs{u}'
    # Crossing bin: smallest bin whose running count reaches 511.
    P(f'''  %before = kernel.workgroup.scan<addi> {tot} {{direction = forward, mode = exclusive}} : i32
  %top = scalar.constant 511 : i32
  %none = scalar.constant {BINS} : i32''')
    best = '%none'
    for u in reversed(range(per)):
        P(f'''  %run{u} = scalar.addi %before, %hs{u} : i32
  %ge{u} = scalar.cmpi sge, %run{u}, %top : i32
  %bn{u} = index.cast %hi{u} : index to i32
  %best{u} = scf.select %ge{u}, %bn{u}, {best} : i32''')
        best = f'%best{u}'
    P(f'''  %cross = kernel.workgroup.reduce<minui> {best} : i32
  %reach = scalar.constant {REACH} : i32
  %limit = scalar.addi %cross, %reach : i32
  %c16383 = index.constant 16383 : index
  %c16384 = index.constant 16384 : index
  %c5 = index.constant 5 : index
  %wbytes = index.constant {BINS*4} : offset
  %words = buffer.view %lds[%wbytes] : buffer -> view<512x9xi32>
  %round = index.add %nv, %c16383 : index
  %nw32 = index.div %round, %c16384 : index
  %nweven = index.div %nw32, %c2 : index
  %nwtwice = index.mul %nweven, %c2 : index
  %nwodd = index.add %nwtwice, %c1 : index
  %nwords = index.assume %nwodd [range(%nwodd, 1, 9)] : index
  %span = index.mul %nwords, %c32 : index
  %start = index.mul %t, %span : index
  %lastpool = index.sub %nv, %c1 : index
  %mine = scf.for %w0 = [%c0 to %nwords step %c1](%n = %zi : i32) -> (i32) {{
    %w = index.assume %w0 [range(%w0, 0, 8)] : index
    %wfirst = index.madd %w, %c32, %start : index
    %word = scf.for %a0 = [%c0 to %c16 step %c1](%bitsin = %zi : i32) -> (i32) {{
      %a2x = index.mul %a0, %c2 : index
      %a1 = index.add %wfirst, %a2x : index
      %a1b = index.add %a1, %c1 : index
      %alive0 = index.cmp ult, %a1, %nv : index
      %alive1 = index.cmp ult, %a1b, %nv : index
      %ap0 = index.div %a1, %c2 : index
      %ap1 = index.min %ap0, %lastpair : index
      %ap = index.assume %ap1 [range(%ap1, 0, 65535)] : index
      %two2 = view.load %pairs[%ap] : view<65536xi32> -> i32
      %lo2 = scalar.andi %two2, %low16 : i32
      %hi2 = scalar.shrui %two2, %s16 : i32
      %in0b = scalar.cmpi ule, %lo2, %limit : i32
      %in1b = scalar.cmpi ule, %hi2, %limit : i32
      %in0 = scalar.andi %in0b, %alive0 : i1
      %in1 = scalar.andi %in1b, %alive1 : i1
      %sh = index.cast %a2x : index to i32
      %twoi = scalar.constant 2 : i32
      %at0 = scalar.shli %onei, %sh : i32
      %at1 = scalar.shli %twoi, %sh : i32
      %bit0 = scf.select %in0, %at0, %zi : i32
      %bit1 = scf.select %in1, %at1, %zi : i32
      %bitsa = scalar.ori %bitsin, %bit0 : i32
      %bitsout = scalar.ori %bitsa, %bit1 : i32
      scf.yield %bitsout : i32
    }}
    view.store %word, %words[%t, %w] : i32, view<512x9xi32>
    %pc = scalar.ctpopi %word : i32
    %nn = scalar.addi %n, %pc : i32
    scf.yield %nn : i32
  }}
  %at = kernel.workgroup.scan<addi> %mine {{direction = forward, mode = exclusive}} : i32
  %count = kernel.workgroup.reduce<addi> %mine : i32
  %most = kernel.subgroup.reduce<maxsi> %mine : i32
  %mosti = index.cast %most : i32 to index
  %steps = index.assume %mosti [range(%mosti, 0, 288)] : index
  %w_init = view.load %words[%t, %c0] : view<512x9xi32> -> i32
  %f1, %f2 = scf.for %e0 = [%c0 to %steps step %c1](%cur = %w_init : i32, %wat = %zi : i32) -> (i32, i32) {{
    %ei = index.cast %e0 : index to i32
    %have = scalar.cmpi slt, %ei, %mine : i32
    %cnext, %wnext = scf.if %have -> (i32, i32) {{
      %c_nz, %w_nz = scf.while(%cw = %cur : i32, %ww = %wat : i32) -> (i32, i32) {{
        %empty = scalar.cmpi eq, %cw, %zi : i32
        scf.condition %empty, %cw, %ww : i1, i32, i32
      }} do(%cw2: i32, %ww2: i32) {{
        %wi2 = scalar.addi %ww2, %onei : i32
        %wx = index.cast %wi2 : i32 to index
        %wy = index.assume %wx [range(%wx, 0, 8)] : index
        %wl = view.load %words[%t, %wy] : view<512x9xi32> -> i32
        scf.yield %wl, %wi2 : i32, i32
      }}
      %tz = scalar.cttzi %c_nz : i32
      %less = scalar.subi %c_nz, %onei : i32
      %rest = scalar.andi %c_nz, %less : i32
      %wzi = index.cast %w_nz : i32 to index
      %wza = index.assume %wzi [range(%wzi, 0, 8)] : index
      %tzi = index.cast %tz : i32 to index
      %pbase = index.madd %wza, %c32, %start : index
      %pid = index.add %pbase, %tzi : index
      %id = index.cast %pid : index to i32
      %sj = scalar.addi %at, %ei : i32
      %si = index.cast %sj : i32 to index
      %sa = index.assume %si [range(%si, 0, 131070)] : index
      %chalf = index.constant {HALF} : index
      %dst = index.add %sa, %chalf : index
      view.store %id, %out[%dst] : i32, view<{ix.SCORE}>
      scf.yield %rest, %w_nz : i32, i32
    }} else {{
      scf.yield %cur, %wat : i32, i32
    }}
    scf.yield %cnext, %wnext : i32, i32
  }}
  kernel.barrier<global> scope(workgroup) ordering(acq_rel)
  %ncr = index.cast %count : i32 to index
  %nc = index.assume %ncr [range(%ncr, 511, 131071)] : index
  %nlast = index.sub %nc, %c1 : index
  %leader = index.cmp eq, %t, %c0 : index
  scf.if %leader {{
    %cslot = index.constant 262143 : index
    view.store %count, %out[%cslot] : i32, view<{ix.SCORE}>
  }}
  %rowbytes = scalar.constant 131072 : i32
  %stepbytes = scalar.constant 16 : i32
  %zrow = index.cast %z : index to i32
  %rowoff = scalar.muli %zrow, %rowbytes : i32
  scf.for %g0 = [%c0 to %nc step %c512] {{
    %gt = index.add %g0, %t : index
    %gl = index.min %gt, %nlast : index
    %gi = index.assume %gl [range(%gl, 0, 131070)] : index
    %half2 = index.constant {HALF} : index
    %from = index.add %gi, %half2 : index
    %idv = view.load %out[%from] : view<{ix.SCORE}> -> i32
    %idr = index.cast %idv : i32 to index
    %pool = index.assume %idr [range(%idr, 0, 131071)] : index
    %tile = index.div %pool, %c32 : index
    %inner = index.rem %pool, %c32 : index''')
    # Same products, order and rounding as index_tiles.score.
    H = range(it.HEADS)
    P('    '+', '.join(f'%dot{h}' for h in H)+' = scf.for %ii = [%c0 to %c32 step %c1]('+', '.join(f'%a{h} = %zero : f32' for h in H)+') -> ('+', '.join('f32' for _ in H)+''') {
      %i = index.assume %ii [range(%ii, 0, 31)] : index
      %i32 = index.cast %i : index to i32
      %io = scalar.muli %i32, %stepbytes : i32
      %qo = scalar.addi %rowoff, %io : i32'''+f'''
      %comp = index.mul %i, %c4 : index
      %kq = vector.load %kv[%tile, %inner, %comp] : view<{ix.FLAT_POOL}> -> vector<4xf32>''')
    for j in range(4): P(f'      %kq_{j} = vector.extract %kq[{j}] : vector<4xf32> -> f32')
    for h in H:
        P(f'      %u{h} = low.invoke @ix_query{h}(%q, %qo) : (buffer, i32) -> (vector<4xf32>)')
        for j in range(4): P(f'      %u{h}_{j} = vector.extract %u{h}[{j}] : vector<4xf32> -> f32')
    for j in reversed(range(4)):
        for h in H:
            P(f"      %m{h}_{j} = low.invoke @ix_mac({f'%a{h}' if j == 3 else f'%m{h}_{j+1}'}, %u{h}_{j}, %kq_{j}) : (f32, f32, f32) -> (f32)")
    P('      scf.yield '+', '.join(f'%m{h}_0' for h in H)+' : '+', '.join('f32' for _ in H)+'\n    }')
    acc = '%zero'
    for h in H:
        P(f'''    %pw{h} = view.load %wv[{h}] : view<16xf32> -> f32
    %pt{h} = scalar.mulf %pw{h}, %scale : f32
    %pr{h} = scalar.maxnumf %dot{h}, %zero : f32
    %ps{h} = scalar.fmaf %pr{h}, %pt{h}, {acc} : f32''')
        acc = f'%ps{h}'
    P(f'''    %livec = index.cmp ult, %gt, %nc : index
    scf.if %livec {{
      %bits = scalar.bitcast {acc} : f32 to i32
      %neg = scalar.cmpi slt, %bits, %zi : i32
      %mask = scf.select %neg, %all, %sign : i32
      %key = scalar.xori %bits, %mask : i32
      view.store %key, %out[%gi] : i32, view<{ix.SCORE}>
    }}
  }}''')
    ix.end()


def select_c():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): ix_select.main()
    s = buf.getvalue()
    def sub(a, b, n=1):
        nonlocal s
        assert s.count(a) == n, (s.count(a), a)
        s = s.replace(a, b)
    sub('hy4_ix_select_r13', 'hy4_ix_select_c', 2)
    sub('  %nv = index.div %p, %c4 : index\n', f'''  %own_groups = index.div %p, %c4 : index
  %nslot = index.constant 262143 : index
  %nraw = view.load %score[%nslot] : view<262144xi32> -> i32
  %nidx = index.cast %nraw : i32 to index
  %nv = index.assume %nidx [range(%nidx, 511, 131071)] : index
''')
    sub('        %src = index.mul %g, %c4 : index', f'''        %chalf = index.constant {HALF} : index
        %gshort = index.assume %g [range(%g, 0, 131070)] : index
        %lslot = index.add %gshort, %chalf : index
        %gidv = view.load %score[%lslot] : view<262144xi32> -> i32
        %gidr = index.cast %gidv : i32 to index
        %gid = index.assume %gidr [range(%gidr, 0, 131071)] : index
        %src = index.mul %gid, %c4 : index''')
    sub('    %own = index.mul %nv, %c4 : index', '    %own = index.mul %own_groups, %c4 : index')
    print(s)


if __name__ == '__main__':
    screen()
    refine()
    select_c()
