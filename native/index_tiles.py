"""Prefill only. One lane scores multiple pools, sharing each query load.

Grid (rows, ceil(max_completed_quartets / (32 * tiles)), 1), 32 threads.
Rows may be grouped into longer score/select passes with separate scratch.
"""
import indexer as ix


def score(tiles, heads, rows=128):
    name = f'score_t{tiles}_h{heads}'
    # Use absolute row pitches, including unused space in the query packet.
    print(f'''kernel.def export("hy4_ix_{name}") @hy4_ix_{name}() {{
  %nx = index.constant {rows} : index
  %ny = index.constant {8192//tiles} : index
  %one = index.constant 1 : index
  %threads = index.constant 32 : index
  kernel.launch.config workgroups(%nx, %ny, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%state: buffer, %q: buffer, %proj: buffer, %pooled: buffer, %score: buffer) {{
  %off = index.constant 0 : offset
  %x = kernel.workgroup.id<x> : index
  %y = kernel.workgroup.id<y> : index
  %lane = kernel.workitem.id<x> : index
  %pitch = index.constant 131072 : offset
  %po = index.scale %x, %pitch : index, offset -> offset
  %sp = index.constant 6464 : offset
  %so = index.scale %x, %sp : index, offset -> offset
  %op = index.constant 1048576 : offset
  %oo = index.scale %x, %op : index, offset -> offset
  %sv = buffer.view %state[%so] : buffer -> view<2xi32>
  %qv = buffer.view %q[%po] : buffer -> view<{ix.Q}>
  %wv = buffer.view %proj[%po] : buffer -> view<16xf32>
  %kv = buffer.view %pooled[%off] : buffer -> view<{ix.POOL}>
  %out = buffer.view %score[%oo] : buffer -> view<{ix.SCORE}>
  %pos = view.load %sv[0] : view<2xi32> -> i32
  %raw = index.cast %pos : i32 to index
  %p = index.assume %raw [range(%raw, 2048, 1048575)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c32 = index.constant 32 : index
  %count = index.div %p, %c4 : index
  %nt = index.constant {tiles} : index
  %start = index.mul %y, %nt : index
  %zero = scalar.constant 0.0 : f32
  %scale = scalar.constant 0.022097086533904076 : f32
  %sign = scalar.constant -2147483648 : i32
  %all = scalar.constant -1 : i32
  %z = scalar.constant 0 : i32
  %last = index.sub %count, %c1 : index
  %end0 = index.div %last, %c32 : index
  %end = index.assume %end0 [range(%end0, 15, 8191)] : index''')
    for t in range(tiles):
        # Never speculatively read past the last allocated 128-position tile.
        print(f'''  %step{t} = index.constant {t} : index
  %tile{t} = index.add %start, %step{t} : index
  %g{t} = index.madd %tile{t}, %c32, %lane : index
  %b{t} = index.min %tile{t}, %end : index''')
    sums = ['%zero'] * tiles
    for base in range(0, 16, heads):
        hs = range(base, base+heads)
        ids = [(h,t) for h in hs for t in range(tiles)]
        outs = ', '.join(f'%dot{h}_{t}' for h,t in ids)
        init = ', '.join(f'%a{h}_{t} = %zero : f32' for h,t in ids)
        types = ', '.join(['f32']*len(ids))
        print(f'''  {outs} = scf.for %ii{base} = [%c0 to %c32 step %c1]({init}) -> ({types}) {{
    %i = index.assume %ii{base} [range(%ii{base}, 0, 31)] : index''')
        for t in range(tiles):
            print(f'    %k{t} = vector.load %kv[%b{t}, %i, %lane, 0] : view<{ix.POOL}> -> vector<4xf32>')
            for j in range(4):
                print(f'    %k{t}_{j} = vector.extract %k{t}[{j}] : vector<4xf32> -> f32')
        for h in hs:
            print(f'    %q{h} = vector.load %qv[{h}, %i, 0] : view<{ix.Q}> -> vector<4xf32>')
            for j in reversed(range(4)):
                print(f'    %u{h}_{j} = vector.extract %q{h}[{j}] : vector<4xf32> -> f32')
                for t in range(tiles):
                    prev = f'%a{h}_{t}' if j==3 else f'%d{h}_{t}_{j+1}'
                    print(f'    %d{h}_{t}_{j} = scalar.fmaf %u{h}_{j}, %k{t}_{j}, {prev} : f32')
        vals = ', '.join(f'%d{h}_{t}_0' for h,t in ids)
        print(f'    scf.yield {vals} : {types}\n  }}')
        for h in hs:
            print(f'''  %w{h} = view.load %wv[{h}] : view<16xf32> -> f32
  %wt{h} = scalar.mulf %w{h}, %scale : f32''')
            for t in range(tiles):
                print(f'''  %r{h}_{t} = scalar.maxnumf %dot{h}_{t}, %zero : f32
  %s{h}_{t} = scalar.fmaf %r{h}_{t}, %wt{h}, {sums[t]} : f32''')
                sums[t] = f'%s{h}_{t}'
    for t in range(tiles):
        print(f'''  %live{t} = index.cmp ult, %g{t}, %count : index
  scf.if %live{t} {{
    %bits{t} = scalar.bitcast {sums[t]} : f32 to i32
    %neg{t} = scalar.cmpi slt, %bits{t}, %z : i32
    %mask{t} = scf.select %neg{t}, %all, %sign : i32
    %key{t} = scalar.xori %bits{t}, %mask{t} : i32
    view.store %key{t}, %out[%g{t}] : i32, view<{ix.SCORE}>
  }}''')
    ix.end()


if __name__ == '__main__':
    score(2, 16)
