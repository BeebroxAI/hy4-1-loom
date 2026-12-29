"""HY4 prefill and speculative verification: one planar Q8_0 weight stream per projection."""

import dense


STRIDE = 32768  # codes per q slot, floats per y slot; one d per 32 codes


def qmv(k, n, heads=1, *, width, palette=False):
    _qmv(k, n, heads, width, palette, wide=False)
    if width == 16:
        _qmv(k, n, heads, width, palette, wide=True)


def _wide_begin(name, groups, width, columns):
    # Keep the b16 grid size. Exchange consecutive weight groups for
    # token subtiles so a lane computes columns × width independent dots.
    # Keep each pass over the weight plane local to 256 input rows. The
    # expert plan can still use the full 512/1024 rows for route reuse.
    print(f'''kernel.def export("wide_{name}") @wide_{name}(%tiles: index) {{
  %groups = index.constant {groups} : index
  %threads = index.constant 128 : index
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%groups, %tiles, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%w: buffer, %q: buffer, %d: buffer, %y: buffer, %shift: i32) {{
  %off = index.constant 0 : offset
  %zero = index.constant 0 : index
  %tid = kernel.workitem.id<x> : index
  %bx = kernel.workgroup.id<x> : index
  %by = kernel.workgroup.id<y> : index
  %nx = index.constant {groups} : index
  %bandrows = index.constant 16 : index
  %bandtiles = index.constant {256 // width} : index
  %band = index.div %by, %bandrows : index
  %within = index.rem %by, %bandrows : index
  %start = index.mul %within, %nx : index
  %linear = index.add %start, %bx : index
  %id = index.cast %linear : index to i32
  %cap = scalar.constant 4 : i32
  %bits = scalar.minui %shift, %cap : i32
  %old = scalar.shrui %id, %bits : i32
  %maskrow = scalar.constant {-columns} : i32
  %weight = scalar.andi %old, %maskrow : i32
  %first = scalar.shli %weight, %bits : i32
  %tileid = scalar.subi %id, %first : i32
  %wg = index.cast %weight : i32 to index
  %localtile = index.cast %tileid : i32 to index
  %tile = index.madd %band, %bandtiles, %localtile : index''')
    for arg, stride in (('q', STRIDE), ('d', STRIDE//32*4), ('y', STRIDE*4)):
        print(f'''  %{arg}bytes = index.constant {width*stride} : offset
  %{arg}base = index.scale %tile, %{arg}bytes : index, offset -> offset''')


def _qmv(k, n, heads, width, palette, wide):
    # A 4x4 register tile halves combined code traffic vs a 1x16 tile:
    # 4 activation vectors and 4 weights feed the same 16 accumulators.
    columns = 4 if wide else 1
    outputs = range(width)
    width //= columns
    tokens = range(width)
    types = ', '.join('f32' for _ in outputs)
    blocks = k // 32
    lanes = min(32, 1 << (blocks - 1).bit_length())
    total = n * heads
    name = f'qmv_{k}_{n}' if heads == 1 else f'heads_{k}_{n}_{heads}'
    if palette:
        name = 'pal_' + name
    groups = total * lanes // 128
    if wide:
        _wide_begin(name, groups, width, columns)
    else:
        dense.begin(f'b{width}_{name}', 'w q d y', groups)
    direct = not wide and dense.attention_panel(total, blocks)
    dense.rows(total, lanes, output=None if wide else '%y', transpose=direct)
    assert n % (columns * (128 // lanes)) == 0
    for j in range(1, columns):
        print(f'''  %step{j} = index.constant {j * (128 // lanes)} : index
  %r{j} = index.add %row, %step{j} : index
  %row{j} = index.assume %r{j} [range(%r{j}, 0, {total-1})] : index''')
    load_weight = dense.palette_weights(total, columns) if palette else dense.weights(total, blocks, columns)
    shape = f'{width}x{STRIDE//32}' if wide else f'{heads}x{blocks}'
    xc = f'view<{shape}x32xi8>'
    xd = f'view<{shape}xf32>'
    print(f'''  %n = index.constant {n} : index
  %head = index.div %row, %n : index
  %zero2 = vector.splati 0 : vector<2xi32>''')
    if wide:
        # A single view per plane keeps the tile base live only once.
        print(f'''  %xc = buffer.view %q[%qbase] : buffer -> {xc}
  %xd = buffer.view %d[%dbase] : buffer -> {xd}
  %yv = buffer.view %y[%ybase] : buffer -> view<{width}x{STRIDE}xf32>
  %headblocks = index.constant {blocks} : index
  %headbase = index.mul %head, %headblocks : index''')
    else:
        for t in tokens:
            print(f'''  %qo{t} = index.constant {t*STRIDE} : offset
  %do{t} = index.constant {t*(STRIDE//32)*4} : offset
  %xc{t} = buffer.view %q[%qo{t}] : buffer -> {xc}
  %xd{t} = buffer.view %d[%do{t}] : buffer -> {xd}''')
            if t:
                print(f'''  %yo{t} = index.constant {t*max(total, STRIDE)*4} : offset
  %yv{t} = buffer.view %y[%yo{t}] : buffer -> view<{total}xf32>''')

    def load(p, group):
        # Order the load phases without a hardware barrier: issue weights
        # first and fetch both codes and scales before dependent arithmetic.
        if width > 4:
            print('    scf.schedule.fence')
        for t in group:
            view = '' if wide else str(t)
            at = f'{t}, %{p}block' if wide else f'%head, %{p}b'
            print(f'''    %{p}x{t} = vector.load %xc{view}[{at}, 0] : {xc} -> vector<32xi8>
    %{p}d{t} = view.load %xd{view}[{at}] : {xd} -> f32''')
        if width > 4:
            print('    scf.schedule.fence')

    def dot(p, group, weight):
        # Same two dot4 chains per token as dense.qmv, sharing each weight slice.
        prev = dict.fromkeys(group, '%zero2')
        for i in range(4):
            if group.start == 0:
                print(f'    %{weight}w{i} = vector.slice %{weight}w[{8*i}] : vector<32xi8> -> vector<8xi8>')
            for t in group:
                v = f'%{weight}t{t}_{i}'
                print(f'''    {v}x = vector.slice %{p}x{t}[{8*i}] : vector<32xi8> -> vector<8xi8>
    {v}p = vector.dot4i<s8s8> %{weight}w{i}, {v}x, {prev[t]} : vector<8xi8>, vector<8xi8>, vector<2xi32>''')
                prev[t] = v + 'p'
        return prev

    def accumulate(p, prev, acc, weight, column):
        for t in prev:
            v = f'%{weight}t{t}'
            print(f'''    {v}lo = vector.extract {prev[t]}[0] : vector<2xi32> -> i32
    {v}hi = vector.extract {prev[t]}[1] : vector<2xi32> -> i32
    {v}int = scalar.addi {v}lo, {v}hi : i32
    {v}float = scalar.sitofp {v}int : i32 to f32
    {v}term = scalar.mulf %{weight}scale, {v}float : f32
    {v}acc = scalar.fmaf %{p}d{t}, {v}term, {acc[column*width+t]} : f32''')

    def block(p, group, acc):
        weights = [p + str(j or '') for j in range(columns)]
        for j, weight in enumerate(weights):
            load_weight(weight, group, j)
        if wide:
            print(f'''    %{p}index0 = index.add %headbase, %{p}b : index
    %{p}block = index.assume %{p}index0 [range(%{p}index0, 0, {heads*blocks-1})] : index''')
        # Stage four activation vectors at a time. Issue the next loads
        # before converting and accumulating the first four integer dots.
        load(p, tokens[:4])
        for j, weight in enumerate(weights):
            print(f'    %{weight}scale = scalar.extf %{weight}h : f16 to f32')
            prev = dot(p, tokens[:4], weight)
            for start in range(4, width, 4):
                quartet = tokens[start:start+4]
                load(p, quartet)
                accumulate(p, prev, acc, weight, j)
                prev = dot(p, quartet, weight)
            accumulate(p, prev, acc, weight, j)
        return [f'%{weight}t{t}acc' for weight in weights for t in tokens]

    # Roll K rather than keeping multiple sets of activation blocks live.
    full, tail = divmod(blocks, lanes)
    acc = ['%zf'] * len(outputs)
    if full == 1:
        acc = block('a', '%lane', acc)
    elif full:
        acc = [f'%bulk{t}' for t in outputs]
        init = ', '.join(f'%cur{t} = %zf : f32' for t in outputs)
        print(f'''  %end = index.constant {full*lanes} : index
  {', '.join(acc)} = scf.for %i = [%zero to %end step %lanes]({init}) -> ({types}) {{
    %group = index.add %i, %lane : index''')
        step = block('a', '%group', [f'%cur{t}' for t in outputs])
        print(f"    scf.yield {', '.join(step)} : {types}\n  }}")
    if tail:
        part = [f'%part{t}' for t in outputs]
        print(f'''  %rem = index.constant {tail} : index
  %active = index.cmp ult, %lane, %rem : index
  {', '.join(part)} = scf.if %active -> ({types}) {{
    %tailbase = index.constant {full*lanes} : index
    %tailgroup = index.add %tailbase, %lane : index''')
        extra = block('b', '%tailgroup', acc)
        print(f'''    scf.yield {', '.join(extra)} : {types}
  }} else {{
    scf.yield {', '.join(acc)} : {types}
  }}''')
        acc = part

    if direct:
        acc = dense.transpose_partial(total,acc)
    # Interleave the descending XOR trees so independent shuffles can
    # issue together instead of waiting for each token's reduction in turn.
    step = lanes // 2
    while step:
        print(f'  %dist{step} = scalar.constant {step} : i32')
        for t in outputs:
            print(f'  %other{step}_{t}, %ok{step}_{t} = kernel.subgroup.shuffle<xor> {acc[t]}, %dist{step}, %width : f32, i32, i32')
        for t in outputs:
            print(f'  %sum{step}_{t} = scalar.addf {acc[t]}, %other{step}_{t} : f32')
            acc[t] = f'%sum{step}_{t}'
        step //= 2
    print('  scf.if %leader {')
    for t in outputs:
        if wide:
            print(f'    view.store {acc[t]}, %yv[{t%width}, %row{t//width or ""}] : f32, view<{width}x{STRIDE}xf32>')
        else:
            row = '%outrow' if direct else '%row'
            print(f'    view.store {acc[t]}, %yv{t or ""}[{row}] : f32, view<{total}xf32>')
    print('  }')
    dense.end()


import gen_direct2 as _q8u18

if __name__ == '__main__':
    import draft_head
    import qmatrix
    print(_q8u18.helpers())
    qmatrix.generate()
    for width in (2, 3, 4, 5, 6, 7, 8, 16):
        for k, n in dense.Q8:
            if n != 120832 or width <= 8:
                qmv(k, n, width=width)
        if width <= 7:
            for k, n in dense.DRAFT_Q8:
                qmv(k, n, width=width)
            qmv(3072, draft_head.ROWS, width=width, palette=True)
        if width <= 6:
            qmv(3072, 1536, width=width)
            qmv(1536, 3072, width=width)
        if width <= 8:
            qmv(3072, 120832, width=width, palette=True)
        qmv(3072, 4608, width=width, palette=True)
        qmv(1536, 3072, 2, width=width)
        for k, n in dense.HEADS:
            for h in (32, 64):
                qmv(k, n, h, width=width)

# Opt-in Q8 wave-owned direct variants (HY4_NATIVE_Q8_U18=1).
for _k, _n in ((3072, 17984), (16384, 3072), (3072, 9792)):
    print(_q8u18.emit(_k, _n, wm=1, wn=8, tm=32, ku=4, cluster=False, tag="u18"))
