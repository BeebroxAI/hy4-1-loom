"""Share BF16 weights across four tokens and input fragments across output rows.

Without arguments emit every variant; `COLS UNROLL` emits one."""
import sys

import dense


def blocked(cols, unroll):
    assert 8 % unroll == 0 and 512 % cols == 0
    name = f'bfmv_ix_c{cols}_u{unroll}'
    dense.begin(name, 'w x y', 512//cols, 128, tokens_per_group=4)
    dense.rows(2048//cols, 32, output=None)
    print(f'''  %four = index.constant 4 : index
  %cols = index.constant {cols} : index
  %base_t = index.mul %tokenrow, %four : index
  %base_c = index.mul %row, %cols : index
  %start = index.mul %lane, %four : index
  %end = index.constant 1024 : index
  %step = index.constant {128*unroll} : index
  %wv = buffer.view %w[%off] : buffer -> view<2048x1024xi16>
  %xv = buffer.view %x[%off] : buffer -> view<4096x32768xf32>
  %yv = buffer.view %y[%off] : buffer -> view<4096x32768xf32>
  %shift = scalar.constant 16 : i32
  %mask = scalar.constant -65536 : i32''')
    for i in range(max(4,cols)):
        print(f'  %j{i} = index.constant {i} : index')
        if i<4:
            print(f'  %t{i} = index.add %base_t, %j{i} : index')
        if i<cols:
            print(f'  %c{i} = index.add %base_c, %j{i} : index')
    tags = [(t,c) for t in range(4) for c in range(cols)]
    dst = ', '.join(f'%acc{t}_{c}' for t,c in tags)
    args = ', '.join(f'%cur{t}_{c} = %zf : f32' for t,c in tags)
    types = ', '.join('f32' for _ in tags)
    print(f'  {dst} = scf.for %i = [%zero to %end step %step]({args}) -> ({types}) {{')
    for u in range(unroll):
        print(f'''    %skip{u} = index.constant {128*u} : index
    %off{u} = index.add %start, %skip{u} : index
    %pos{u} = index.add %i, %off{u} : index
    %at{u} = index.assume %pos{u} [range(%pos{u}, 0, 1020)] : index''')
        for c in range(cols):
            print(f'    %w{u}_{c} = vector.load %wv[%c{c}, %at{u}] : view<2048x1024xi16> -> vector<4xi16>')
        for t in range(4):
            print(f'    %x{u}_{t} = vector.load %xv[%t{t}, %at{u}] : view<4096x32768xf32> -> vector<4xf32>')
    acc = {(t,c): f'%cur{t}_{c}' for t,c in tags}
    for u in range(unroll):
        if unroll>1:
            print('    scf.schedule.fence')
        for c in range(cols):
            print(f'    %bits{u}_{c} = vector.bitcast %w{u}_{c} : vector<4xi16> to vector<2xi32>')
        for j in range(4):
            for c in range(cols):
                pair = f'%pair{u}_{c}_{j//2}'
                if not j%2:
                    print(f'    {pair} = vector.extract %bits{u}_{c}[{j//2}] : vector<2xi32> -> i32')
                op,arg = ('andi','%mask') if j%2 else ('shli','%shift')
                print(f'''    %u{u}_{c}_{j} = scalar.{op} {pair}, {arg} : i32
    %b{u}_{c}_{j} = scalar.bitcast %u{u}_{c}_{j} : i32 to f32''')
            for t in range(4):
                print(f'    %a{u}_{t}_{j} = vector.extract %x{u}_{t}[{j}] : vector<4xf32> -> f32')
            for t,c in tags:
                out = f'%p{u}_{j}_{t}_{c}'
                print(f'    {out} = scalar.fmaf %b{u}_{c}_{j}, %a{u}_{t}_{j}, {acc[t,c]} : f32')
                acc[t,c] = out
    print('    scf.yield '+', '.join(acc.values())+' : '+types+'\n  }')
    sums = [dense.reduce_sum(f'%acc{t}_{c}',32,f'fold{t}_{c}_') for t,c in tags]
    print('  scf.if %leader {')
    for (t,c), value in zip(tags,sums):
        print(f'    view.store {value}, %yv[%t{t}, %c{c}] : f32, view<4096x32768xf32>')
    print('  }')
    dense.end()


if __name__ == '__main__':
    if len(sys.argv) == 3:
        blocked(int(sys.argv[1]), int(sys.argv[2]))
    else:
        for cols in (1,2,4):
            for unroll in (1,2,4):
                blocked(cols,unroll)
