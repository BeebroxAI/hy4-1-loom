#!/usr/bin/env python3
"""Exact top-511-group radix select for HY4 Flash prefill (wide rows).

Same launch contract and output as hy4_ix_select_wide in hy4-flash/native/indexer.py.

Algorithm:
  1. One 13-bit histogram pass over all nv completed quartets (8192 bins) gives
     the crossing 13-bit prefix, its residual rank and its exact count.
  2. If that crossing bin fits in LDS (CAP=7168), compact its keys in a second
     pass; resolve the remaining 19 bits (3+8+8) over the compact LDS array.
     Otherwise skip compaction and resolve the same 19 bits over the global
     score array (safe dense fallback, still 5 global scans total).
  3. One dense pass in score-index order counts strictly greater keys and ties
     and emits the 511 groups in descending-score / ascending-index order,
     plus the causal tail. Output is bit-identical to stock select_wide.

Launch contract is identical to stock:
  args: (state, score, keys), one row per workgroup z, 512 threads,
  state row pitch 6464 B, score row pitch 262144*4 B, keys row pitch 2049*4 B.
"""
import sys

HIST_BITS = 13
HIST = 1 << HIST_BITS          # 8192 bins
HIST_MASK = HIST - 1           # 8191
CAP = 7168                     # crossing-bin candidate keys kept in LDS
HIST_BYTES = HIST * 4          # 32768
CAND_OFF = HIST_BYTES          # 32768
CTR_OFF = CAND_OFF + CAP * 4   # 61440
LDS_BYTES = CTR_OFF + 16       # 61456 (<= 65536)


def begin():
    print('''kernel.def export("hy4_ix_select_r13") @hy4_ix_select_r13() {
  %grid = index.constant 1 : index
  %block = index.constant 512 : index
  %unit = index.constant 1 : index
  %rows = index.constant 4096 : index
  kernel.launch.config workgroups(%grid, %unit, %rows) workgroup_size(%block, %unit, %unit) : index
} launch(%state_buf: buffer, %score_buf: buffer, %keys_buf: buffer) {
  %off = index.constant 0 : offset
  %t = kernel.workitem.id<x> : index
  %zrow = kernel.workgroup.id<z> : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c7 = index.constant 7 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %c511 = index.constant 511 : index
  %c512 = index.constant 512 : index
  %c2045 = index.constant 2045 : index
  %c7168 = index.constant 7168 : index
  %cu0 = index.constant 0 : index
  %cu1 = index.constant 1 : index
  %cu2 = index.constant 2 : index
  %cu3 = index.constant 3 : index
  %cu4 = index.constant 4 : index
  %cu5 = index.constant 5 : index
  %cu6 = index.constant 6 : index
  %cu7 = index.constant 7 : index
  %cu8 = index.constant 8 : index
  %cu9 = index.constant 9 : index
  %cu10 = index.constant 10 : index
  %cu11 = index.constant 11 : index
  %cu12 = index.constant 12 : index
  %cu13 = index.constant 13 : index
  %cu14 = index.constant 14 : index
  %cu15 = index.constant 15 : index
  %statebytes = index.constant 6464 : offset
  %stateoff = index.scale %zrow, %statebytes : index, offset -> offset
  %state = buffer.view %state_buf[%stateoff] : buffer -> view<2xi32>
  %scorebytes = index.constant 1048576 : offset
  %scoreoff = index.scale %zrow, %scorebytes : index, offset -> offset
  %score = buffer.view %score_buf[%scoreoff] : buffer -> view<262144xi32>
  %keysbytes = index.constant 8196 : offset
  %keysoff = index.scale %zrow, %keysbytes : index, offset -> offset
  %keys = buffer.view %keys_buf[%keysoff] : buffer -> view<2049xi32>
  %pos = view.load %state[0] : view<2xi32> -> i32
  %pp = index.cast %pos : i32 to index
  %p = index.assume %pp [range(%pp, 0, 1048575)] : index
  %bytes = index.constant 61456 : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %hist = buffer.view %lds[%off] : buffer -> view<8192xi32>
  %candoff = index.constant 32768 : offset
  %cand = buffer.view %lds[%candoff] : buffer -> view<7168xi32>
  %ctroff = index.constant 61440 : offset
  %ctr = buffer.view %lds[%ctroff] : buffer -> view<1xi32>
  %nv = index.div %p, %c4 : index
  %z = scalar.constant 0 : i32
  %one = scalar.constant 1 : i32
  %top = scalar.constant 511 : i32
  %needmask = scalar.constant 1023 : i32
  %packshift = scalar.constant 10 : i32
  %full13 = scalar.constant 8191 : i32
  %cap = scalar.constant 7168 : i32
  %sh19 = scalar.constant 19 : i32
  %sh16 = scalar.constant 16 : i32
  %sh8 = scalar.constant 8 : i32
  %sh3 = scalar.constant 3 : i32
  %sh0 = scalar.constant 0 : i32
  %sh9 = scalar.constant 9 : i32
  %mask7 = scalar.constant 7 : i32
  %mask255 = scalar.constant 255 : i32
  %rev7 = scalar.constant 7 : i32
  %rev255 = scalar.constant 255 : i32
  %eqstep = scalar.constant 512 : i32''')
    # Clear the full 8192-bin histogram: 16 bins per thread.
    print('  %base0 = index.mul %t, %c16 : index')
    for u in range(16):
        cu = f'%cu{u}'
        print(f'  %clr{u} = index.add %base0, {cu} : index')
        print(f'  view.store %z, %hist[%clr{u}] : i32, view<8192xi32>')
    print('''  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.for %j1 = [%t to %nv step %c512] {
    %ix1 = index.assume %j1 [range(%j1, 0, 262143)] : index
    %key1 = view.load %score[%ix1] : view<262144xi32> -> i32
    %part1 = scalar.shrui %key1, %sh19 : i32
    %rev1 = scalar.subi %full13, %part1 : i32
    %bi1 = index.cast %rev1 : i32 to index
    %bin1 = index.assume %bi1 [range(%bi1, 0, 8191)] : index
    %old1 = view.atomic.rmw<addi> %one, %hist[%bin1] {ordering = relaxed, scope = workgroup} : i32, view<8192xi32> -> i32
  }
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)''')
    # Load this thread's 16 bins, sum, scan, find crossing bin.
    for u in range(16):
        cu = f'%cu{u}'
        print(f'  %idx{u} = index.add %base0, {cu} : index')
        print(f'  %h{u} = view.load %hist[%idx{u}] : view<8192xi32> -> i32')
    prev = '%h0'
    for u in range(1, 16):
        print(f'  %sum{u} = scalar.addi {prev}, %h{u} : i32')
        prev = f'%sum{u}'
    print(f'''  %prior1 = kernel.workgroup.scan<addi> {prev} {{direction = forward, mode = exclusive}} : i32''')
    runs = ['%prior1']
    prev = '%prior1'
    for u in range(16):
        print(f'  %run{u+1} = scalar.addi {prev}, %h{u} : i32')
        prev = f'%run{u+1}'
        runs.append(prev)
    prev = '%z'
    for u in range(16):
        print(f'''  %gt{u} = scalar.cmpi sgt, %top, {runs[u]} : i32
  %le{u} = scalar.cmpi sle, %top, {runs[u+1]} : i32
  %win{u} = scalar.andi %gt{u}, %le{u} : i1
  %left{u} = scalar.subi %top, {runs[u]} : i32
  %revidx{u} = index.cast %idx{u} : index to i32
  %high{u} = scalar.shli %revidx{u}, %packshift : i32
  %packed{u} = scalar.ori %high{u}, %left{u} : i32
  %acc{u} = scf.select %win{u}, %packed{u}, {prev} : i32''')
        prev = f'%acc{u}'
    print(f'''  %winred1 = kernel.workgroup.reduce<maxui> {prev} : i32
  %chosen1 = scalar.shrui %winred1, %packshift : i32
  %need13 = scalar.andi %winred1, %needmask : i32
  %pre13 = scalar.subi %full13, %chosen1 : i32
  %chosen1i = index.cast %chosen1 : i32 to index
  %chosen1a = index.assume %chosen1i [range(%chosen1i, 0, 8191)] : index
  %cnt13 = view.load %hist[%chosen1a] : view<8192xi32> -> i32
  %iszero = index.cmp eq, %t, %c0 : index
  scf.if %iszero {{
    view.store %z, %ctr[%c0] : i32, view<1xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %fits = scalar.cmpi sle, %cnt13, %cap : i32
  %cnti0 = index.cast %cnt13 : i32 to index
  %cnti = index.assume %cnti0 [range(%cnti0, 0, 7168)] : index
  scf.if %fits {{
    scf.for %j2 = [%t to %nv step %c512] {{
      %ix2 = index.assume %j2 [range(%j2, 0, 262143)] : index
      %key2 = view.load %score[%ix2] : view<262144xi32> -> i32
      %part2 = scalar.shrui %key2, %sh19 : i32
      %eq2 = scalar.cmpi eq, %part2, %pre13 : i32
      scf.if %eq2 {{
        %slot = view.atomic.rmw<addi> %one, %ctr[%c0] {{ordering = relaxed, scope = workgroup}} : i32, view<1xi32> -> i32
        %si = index.cast %slot : i32 to index
        %sa = index.assume %si [range(%si, 0, 7167)] : index
        view.store %key2, %cand[%sa] : i32, view<7168xi32>
      }}
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)''')
    return


def resolve_pass(tag, prefix_in, need_in, upper_shift, digit_shift, mask_const,
                 rev_const, bits_const, rev_max):
    """Resolve one digit over LDS candidates (fits) or global scores (fallback)."""
    print(f'''  view.store %z, %hist[%t] : i32, view<8192xi32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.if %fits {{
    scf.for %j{tag} = [%t to %cnti step %c512] {{
      %ci{tag} = index.assume %j{tag} [range(%j{tag}, 0, 7167)] : index
      %ck{tag} = view.load %cand[%ci{tag}] : view<7168xi32> -> i32
      %up{tag} = scalar.shrui %ck{tag}, %sh{upper_shift} : i32
      %eq{tag} = scalar.cmpi eq, %up{tag}, {prefix_in} : i32
      scf.if %eq{tag} {{
        %dg{tag} = scalar.shrui %ck{tag}, %sh{digit_shift} : i32
        %dm{tag} = scalar.andi %dg{tag}, {mask_const} : i32
        %rv{tag} = scalar.subi {rev_const}, %dm{tag} : i32
        %ri{tag} = index.cast %rv{tag} : i32 to index
        %ra{tag} = index.assume %ri{tag} [range(%ri{tag}, 0, {rev_max})] : index
        %old{tag}a = view.atomic.rmw<addi> %one, %hist[%ra{tag}] {{ordering = relaxed, scope = workgroup}} : i32, view<8192xi32> -> i32
      }}
    }}
  }} else {{
    scf.for %jg{tag} = [%t to %nv step %c512] {{
      %gi{tag} = index.assume %jg{tag} [range(%jg{tag}, 0, 262143)] : index
      %gk{tag} = view.load %score[%gi{tag}] : view<262144xi32> -> i32
      %gu{tag} = scalar.shrui %gk{tag}, %sh{upper_shift} : i32
      %ge{tag} = scalar.cmpi eq, %gu{tag}, {prefix_in} : i32
      scf.if %ge{tag} {{
        %gd{tag} = scalar.shrui %gk{tag}, %sh{digit_shift} : i32
        %gm{tag} = scalar.andi %gd{tag}, {mask_const} : i32
        %gr{tag} = scalar.subi {rev_const}, %gm{tag} : i32
        %gri{tag} = index.cast %gr{tag} : i32 to index
        %gra{tag} = index.assume %gri{tag} [range(%gri{tag}, 0, {rev_max})] : index
        %old{tag}b = view.atomic.rmw<addi> %one, %hist[%gra{tag}] {{ordering = relaxed, scope = workgroup}} : i32, view<8192xi32> -> i32
      }}
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %cnt{tag} = view.load %hist[%t] : view<8192xi32> -> i32
  %before{tag} = kernel.workgroup.scan<addi> %cnt{tag} {{direction = forward, mode = exclusive}} : i32
  %left{tag} = scalar.subi {need_in}, %before{tag} : i32
  %pos{tag} = scalar.cmpi sgt, %left{tag}, %z : i32
  %ins{tag} = scalar.cmpi sle, %left{tag}, %cnt{tag} : i32
  %win{tag} = scalar.andi %pos{tag}, %ins{tag} : i1
  %tidv{tag} = index.cast %t : index to i32
  %high{tag} = scalar.shli %tidv{tag}, %packshift : i32
  %packed{tag} = scalar.ori %high{tag}, %left{tag} : i32
  %candv{tag} = scf.select %win{tag}, %packed{tag}, %z : i32
  %red{tag} = kernel.workgroup.reduce<maxui> %candv{tag} : i32
  %chosen{tag} = scalar.shrui %red{tag}, %packshift : i32
  %need{tag}o = scalar.andi %red{tag}, %needmask : i32
  %digit{tag} = scalar.subi {rev_const}, %chosen{tag} : i32
  %prevp{tag} = scalar.shli {prefix_in}, %sh{bits_const} : i32
  %pre{tag}o = scalar.ori %prevp{tag}, %digit{tag} : i32''')
    return f'%pre{tag}o', f'%need{tag}o'


def final_dense(pre3, need3):
    print(f'''  %rounded = index.add %nv, %c511 : index
  %per = index.div %rounded, %c512 : index
  %start = index.mul %t, %per : index
  %lo = index.min %start, %nv : index
  %stop = index.add %lo, %per : index
  %hi = index.min %stop, %nv : index
  %local = scf.for %ci = [%lo to %hi step %c1](%count = %z : i32) -> (i32) {{
    %cg = index.assume %ci [range(%ci, 0, 262143)] : index
    %ck = view.load %score[%cg] : view<262144xi32> -> i32
    %gt = scalar.cmpi ugt, %ck, {pre3} : i32
    %eq = scalar.cmpi eq, %ck, {pre3} : i32
    %val = scf.select %eq, %eqstep, %z : i32
    %inc = scf.select %gt, %one, %val : i32
    %updated = scalar.addi %count, %inc : i32
    scf.yield %updated : i32
  }}
  %prior = kernel.workgroup.scan<addi> %local {{direction = forward, mode = exclusive}} : i32
  %greater = scalar.andi %prior, %top : i32
  %ties = scalar.shrui %prior, %sh9 : i32
  %accepted = scalar.minui %ties, {need3} : i32
  %first = scalar.addi %greater, %accepted : i32
  %remaining = scalar.subi {need3}, %accepted : i32
  %has = scalar.cmpi ne, %local, %z : i32
  scf.if %has {{
    %final, %rest = scf.for %si = [%lo to %hi step %c1](%slot = %first : i32, %rem = %remaining : i32) -> (i32, i32) {{
      %g = index.assume %si [range(%si, 0, 262143)] : index
      %k = view.load %score[%g] : view<262144xi32> -> i32
      %above = scalar.cmpi ugt, %k, {pre3} : i32
      %equal = scalar.cmpi eq, %k, {pre3} : i32
      %room = scalar.cmpi ne, %rem, %z : i32
      %tie = scalar.andi %equal, %room : i1
      %pick = scalar.ori %above, %tie : i1
      scf.if %pick {{
        %idx = index.cast %slot : i32 to index
        %s = index.assume %idx [range(%idx, 0, 510)] : index
        %dest = index.mul %s, %c4 : index
        %src = index.mul %g, %c4 : index''')
    for j in range(4):
        print(f'''        %out{j} = index.add %dest, %c{j+1} : index
        %in{j} = index.add %src, %c{j} : index
        %pos{j} = index.cast %in{j} : index to i32
        view.store %pos{j}, %keys[%out{j}] : i32, view<2049xi32>''')
    print(f'''      }}
      %taken = scf.select %pick, %one, %z : i32
      %used = scf.select %tie, %one, %z : i32
      %next = scalar.addi %slot, %taken : i32
      %left2 = scalar.subi %rem, %used : i32
      scf.yield %next, %left2 : i32, i32
    }}
  }}
  %last = index.rem %p, %c4 : index
  %tail = index.cmp ule, %t, %last : index
  scf.if %tail {{
    %u = index.assume %t [range(%t, 0, 3)] : index
    %where = index.add %c2045, %u : index
    %own = index.mul %nv, %c4 : index
    %row = index.add %own, %u : index
    %id = index.cast %row : index to i32
    view.store %id, %keys[%where] : i32, view<2049xi32>
  }}
  %leader = index.cmp eq, %t, %c0 : index
  scf.if %leader {{
    %n = index.add %c2045, %last : index
    %nk = index.cast %n : index to i32
    view.store %nk, %keys[0] : i32, view<2049xi32>
  }}
  kernel.return
}}''')


def main():
    begin()
    pre16, need16 = resolve_pass('a', '%pre13', '%need13', 19, 16, '%mask7', '%rev7', 3, 7)
    pre24, need24 = resolve_pass('b', pre16, need16, 16, 8, '%mask255', '%rev255', 8, 255)
    pre32, need32 = resolve_pass('c', pre24, need24, 8, 0, '%mask255', '%rev255', 8, 255)
    final_dense(pre32, need32)


if __name__ == '__main__':
    main()
