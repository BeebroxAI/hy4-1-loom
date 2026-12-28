"""Sparse-index selection for deep contexts: screen all pools with FP16 matrix products, score the survivors exactly.

hy4_ix_screen   grid (rows/8, pools/2048): approximate scores for 8 rows by 16 heads, as sort keys.
hy4_ix_refine   one workgroup per row. Every pool that could still be in the top 511 gets its exact score.
    S = scale * P * sum_h |w_h| (|q_h| + 0.01) bounds every |score|, where P = sqrt(128) max|norm| bounds a pool's
    length: a pool is an RMS-normalised vector times norm, then rotated. FP16 inputs move a score by at most
    B = 1.06/1024 S; the 0.01 covers FP16 denormals, and a query too long for FP16 keeps every pool.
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
PAD = 136                          # 8 unused values per query row avoid LDS bank conflicts
BINS, REACH, HALF = 8192, 18, 131072


def screen(steps=8, waves=8):
    P = print
    qbytes = ROWS*HEADS*PAD*2
    P(f'''kernel.def export("hy4_ix_screen") @hy4_ix_screen() {{
  %gx = index.constant 2 : index
  %gy = index.constant {8192//(waves*steps)} : index
  %one = index.constant 1 : index
  %threads = index.constant {waves*32} : index
  kernel.launch.config workgroups(%gx, %gy, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%state: buffer, %q: buffer, %proj: buffer, %pooled: buffer, %score: buffer) {{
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
  %bytes = index.constant {qbytes+ROWS*HEADS*4} : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %ql = buffer.view %lds[%off] : buffer -> view<{ROWS*HEADS}x{PAD}xf16>
  %woff = index.constant {qbytes} : offset
  %wl = buffer.view %lds[%woff] : buffer -> view<{ROWS*HEADS}xf32>
  %scale = scalar.constant 0.022097086533904076 : f32
  %zero = scalar.constant 0.0 : f32
  %z = scalar.constant 0 : i32
  %all = scalar.constant -1 : i32
  %sign = scalar.constant -2147483648 : i32
  %qpitch = index.constant 131072 : offset
  %spitch = index.constant 6464 : offset
  %opitch = index.constant 1048576 : offset''')
    for r in range(ROWS):
        P(f'''  %row{r} = index.add %rowbase, %c{r} : index
  %qo{r} = index.scale %row{r}, %qpitch : index, offset -> offset
  %oo{r} = index.scale %row{r}, %opitch : index, offset -> offset
  %qv{r} = buffer.view %q[%qo{r}] : buffer -> view<2048xf32>
  %pv{r} = buffer.view %proj[%qo{r}] : buffer -> view<16xf32>
  %ov{r} = buffer.view %score[%oo{r}] : buffer -> view<{ix.SCORE}>''')
    # Positions rise by one per row, so the last row has the most pools.
    P(f'''  %so = index.scale %row{ROWS-1}, %spitch : index, offset -> offset
  %sv = buffer.view %state[%so] : buffer -> view<2xi32>
  %pi = view.load %sv[0] : view<2xi32> -> i32
  %pr = index.cast %pi : i32 to index
  %p = index.assume %pr [range(%pr, 2044, 1048575)] : index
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
    P(f'''  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %zv = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zv shape [%c16, %c16] : vector<8xf32>
  %span = index.constant {waves*steps} : index
  %first = index.mul %by, %span : index
  %sub1 = index.add %sub, %c16 : index
  %xor = scalar.constant 16 : i32
  %wsize = scalar.constant 32 : i32
  %high = index.cmp uge, %lane, %c16 : index
  scf.for %s = [%c0 to %c{steps} step %c1] {{
    %sw = index.madd %s, %c{waves}, %wave : index
    %tile = index.add %first, %sw : index
    %live = index.cmp ule, %tile, %end : index
    scf.if %live {{
      %tl = index.assume %tile [range(%tile, 0, 8191)] : index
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
      %bits{r} = scalar.bitcast %sc{r} : f32 to i32
      %neg{r} = scalar.cmpi slt, %bits{r}, %z : i32
      %mask{r} = scf.select %neg{r}, %all, %sign : i32
      %key{r} = scalar.xori %bits{r}, %mask{r} : i32
      view.store %key{r}, %ov{r}[%slot] : i32, view<{ix.SCORE}>''')
    P('    }\n  }')
    ix.end()


def refine():
    P = print
    P('''kernel.def export("hy4_ix_refine") @hy4_ix_refine() {
  %one = index.constant 1 : index
  %rows = index.constant 16 : index
  %threads = index.constant 512 : index
  kernel.launch.config workgroups(%one, %one, %rows) workgroup_size(%threads, %one, %one) : index
} launch(%state: buffer, %q: buffer, %proj: buffer, %pooled: buffer, %score: buffer, %norm: buffer) {
  %off = index.constant 0 : offset
  %z = kernel.workgroup.id<z> : index
  %t = kernel.workitem.id<x> : index''')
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
  %nvw = buffer.view %norm[%off] : buffer -> view<128xf32>
  %kv = buffer.view %pooled[%off] : buffer -> view<{ix.FLAT_POOL}>
  %out = buffer.view %score[%oo] : buffer -> view<{ix.SCORE}>
  %bytes = index.constant {BINS*4+16384} : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %hist = buffer.view %lds[%off] : buffer -> view<{BINS}xi32>
  %pos = view.load %sv[0] : view<2xi32> -> i32
  %raw = index.cast %pos : i32 to index
  %p = index.assume %raw [range(%raw, 2044, 524287)] : index
  %nv = index.div %p, %c4 : index
  %zi = scalar.constant 0 : i32
  %onei = scalar.constant 1 : i32
  %zero = scalar.constant 0.0 : f32
  %all = scalar.constant -1 : i32
  %sign = scalar.constant -2147483648 : i32
  %scale = scalar.constant 0.022097086533904076 : f32
  %lane = index.rem %t, %c32 : index
  %wave0 = index.div %t, %c32 : index
  %wave = index.assume %wave0 [range(%wave0, 0, 15)] : index
  %first = index.cmp eq, %lane, %c0 : index''')
    # Row bound S: wave h sums head h's squared query, 4 values per lane.
    prev = '%zero'
    for j, o in enumerate((0, 32, 64, 96)):
        P(f'''  %qi{j} = index.add %lane, %c{o} : index
  %qx{j} = view.load %qv[%wave, %qi{j}] : view<16x128xf32> -> f32
  %qq{j} = scalar.fmaf %qx{j}, %qx{j}, {prev} : f32''')
        prev = f'%qq{j}'
    P(f'''  %q2 = kernel.subgroup.reduce<addf> {prev} : f32
  %qn0 = scalar.sqrtf %q2 : f32
  %qpad = scalar.constant 0.01 : f32
  %qn = scalar.addf %qn0, %qpad : f32
  %qmax = kernel.workgroup.reduce<maxnumf> %qn0 : f32
  %f16max = scalar.constant 65000.0 : f32
  %fits16 = scalar.cmpf olt, %qmax, %f16max : f32
  %wh = view.load %wv[%wave] : view<16xf32> -> f32
  %wa = scalar.absf %wh : f32
  %wq = scalar.mulf %wa, %qn : f32
  %part = scf.select %first, %wq, %zero : f32
  %sum = kernel.workgroup.reduce<addf> %part : f32
  %wp = scalar.maxnumf %wh, %zero : f32
  %wpq = scalar.mulf %wp, %qn : f32
  %ppart = scf.select %first, %wpq, %zero : f32
  %psum = kernel.workgroup.reduce<addf> %ppart : f32
  %nidx = index.rem %t, %c128 : index
  %nw = view.load %nvw[%nidx] : view<128xf32> -> f32
  %na = scalar.absf %nw : f32
  %nm = kernel.workgroup.reduce<maxnumf> %na : f32
  %len = scalar.constant 0.25002 : f32
  %ns = scalar.mulf %nm, %len : f32
  %s0 = scalar.mulf %sum, %ns : f32
  %smax = scalar.mulf %psum, %ns : f32
  %tiny = scalar.constant 1.0e-30 : f32
  %S = scalar.maxnumf %s0, %tiny : f32
  %bins = scalar.constant {float(BINS)} : f32
  %inv = scalar.divf %bins, %S : f32
  %lastbin = scalar.constant {float(BINS-1)} : f32''')
    def binof(tag, idx, ind):
        P(f'''{ind}%k{tag} = view.load %out[{idx}] : view<{ix.SCORE}> -> i32
{ind}%kn{tag} = scalar.cmpi slt, %k{tag}, %zi : i32
{ind}%km{tag} = scf.select %kn{tag}, %sign, %all : i32
{ind}%kb{tag} = scalar.xori %k{tag}, %km{tag} : i32
{ind}%f{tag} = scalar.bitcast %kb{tag} : i32 to f32
{ind}%d{tag} = scalar.subf %smax, %f{tag} : f32
{ind}%x{tag} = scalar.mulf %d{tag}, %inv : f32
{ind}%xa{tag} = scalar.maxnumf %x{tag}, %zero : f32
{ind}%xb{tag} = scalar.minnumf %xa{tag}, %lastbin : f32
{ind}%b{tag} = scalar.fptoui %xb{tag} : f32 to i32''')
    per = BINS//512
    P(f'  %cper = index.constant {per} : index\n  %base = index.mul %t, %cper : index')
    for u in range(per):
        P(f'''  %cu{u} = index.constant {u} : index
  %hi{u} = index.add %base, %cu{u} : index
  view.store %zi, %hist[%hi{u}] : i32, view<{BINS}xi32>''')
    P('''  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.for %j0 = [%t to %nv step %c512] {
    %j = index.assume %j0 [range(%j0, 0, 131071)] : index''')
    binof('h', '%j', '    ')
    P(f'''    %bi = index.cast %bh : i32 to index
    %bin = index.assume %bi [range(%bi, 0, {BINS-1})] : index
    %old = view.atomic.rmw<addi> %onei, %hist[%bin] {{ordering = relaxed, scope = workgroup}} : i32, view<{BINS}xi32> -> i32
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
  %limit0 = scalar.addi %cross, %reach : i32
  %limit = scf.select %fits16, %limit0, %none : i32
  %c16383 = index.constant 16383 : index
  %c16384 = index.constant 16384 : index
  %c5 = index.constant 5 : index
  %wbytes = index.constant {BINS*4} : offset
  %words = buffer.view %lds[%wbytes] : buffer -> view<512x8xi32>
  %round = index.add %nv, %c16383 : index
  %nw32 = index.div %round, %c16384 : index
  %nwords = index.assume %nw32 [range(%nw32, 1, 8)] : index
  %span = index.mul %nwords, %c32 : index
  %start = index.mul %t, %span : index
  %lastpool = index.sub %nv, %c1 : index
  %mine = scf.for %w0 = [%c0 to %nwords step %c1](%n = %zi : i32) -> (i32) {{
    %w = index.assume %w0 [range(%w0, 0, 7)] : index
    %wfirst = index.madd %w, %c32, %start : index
    %word = scf.for %a0 = [%c0 to %c32 step %c1](%bitsin = %zi : i32) -> (i32) {{
      %a1 = index.add %wfirst, %a0 : index
      %alive = index.cmp ult, %a1, %nv : index
      %a2 = index.min %a1, %lastpool : index
      %a = index.assume %a2 [range(%a2, 0, 131071)] : index''')
    binof('c', '%a', '      ')
    P(f'''      %inb = scalar.cmpi ule, %bc, %limit : i32
      %in = scalar.andi %inb, %alive : i1
      %sh = index.cast %a0 : index to i32
      %one_at = scalar.shli %onei, %sh : i32
      %bit = scf.select %in, %one_at, %zi : i32
      %bitsout = scalar.ori %bitsin, %bit : i32
      scf.yield %bitsout : i32
    }}
    view.store %word, %words[%t, %w] : i32, view<512x8xi32>
    %pc = scalar.ctpopi %word : i32
    %nn = scalar.addi %n, %pc : i32
    scf.yield %nn : i32
  }}
  %at = kernel.workgroup.scan<addi> %mine {{direction = forward, mode = exclusive}} : i32
  %count = kernel.workgroup.reduce<addi> %mine : i32
  %most = kernel.subgroup.reduce<maxsi> %mine : i32
  %mosti = index.cast %most : i32 to index
  %steps = index.assume %mosti [range(%mosti, 0, 256)] : index
  %w_init = view.load %words[%t, %c0] : view<512x8xi32> -> i32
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
        %wy = index.assume %wx [range(%wx, 0, 7)] : index
        %wl = view.load %words[%t, %wy] : view<512x8xi32> -> i32
        scf.yield %wl, %wi2 : i32, i32
      }}
      %tz = scalar.cttzi %c_nz : i32
      %less = scalar.subi %c_nz, %onei : i32
      %rest = scalar.andi %c_nz, %less : i32
      %wzi = index.cast %w_nz : i32 to index
      %wza = index.assume %wzi [range(%wzi, 0, 7)] : index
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
