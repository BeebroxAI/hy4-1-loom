"""HY4 vision projections: Y = X W^T.

X and W are packed as [tile of 16 rows][K/16][16][16] BF16, so a wave streams both
operands. Y stays row-major F32 for the row kernels. The host pads the row count to
one cluster; the static extent is the largest image.
"""

BF16 = ((1152, 3456), (1152, 1152), (1152, 4304), (4304, 1152),
        (4608, 4608), (4608, 3072))
ROWS, COLS, CLUSTER = 2, 4, 4  # fragments per wave; row groups per weight tile
B, V = 'vector<16xbf16>', 'vector<8xf32>'


def projection(k, n):
    name = f'vision_mm_{k}_{n}'
    nx, ny, kt = (n + 16*COLS - 1)//(16*COLS), 16384//(16*ROWS), k//16
    xt, wt = f'view<1024x{kt}x16x16xbf16>', f'view<{n//16}x{kt}x16x16xbf16>'
    print(f'''kernel.def export("{name}") @{name}() {{
  %nx = index.constant {nx} : index
  %ny = index.constant {ny} : index
  %one = index.constant 1 : index
  %threads = index.constant 32 : index
  kernel.launch.config workgroups(%nx, %ny, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%w: buffer, %x: buffer, %y: buffer) {{
  %off = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c16 = index.constant 16 : index
  %end = index.constant {kt} : index
  %cols = index.constant {nx} : index
  %rowsper = index.constant {ROWS} : index
  %colsper = index.constant {COLS} : index
  %cluster = index.constant {CLUSTER} : index
  %gx = kernel.workgroup.id<x> : index
  %gy = kernel.workgroup.id<y> : index
  %tid = kernel.workitem.id<x> : index
  %lane = index.rem %tid, %c16 : index
  %xv = buffer.view %x[%off] : buffer -> {xt}
  %wv = buffer.view %w[%off] : buffer -> {wt}
  %yv = buffer.view %y[%off] : buffer -> view<16384x{n}xf32>
  %zeros = vector.splatf 0.0 : {V}
  %init = vector.fragment<init> %zeros shape [%c16, %c16] : {V}''')
    # Visit a cluster of row groups before advancing the weight tile, which
    # keeps the weights in cache while they are reused.
    print(f'''  %low = index.rem %gy, %cluster : index
  %high = index.sub %gy, %low : index
  %order = index.madd %low, %cols, %gx : index
  %bx0 = index.div %order, %cluster : index
  %mod = index.rem %order, %cluster : index
  %by0 = index.add %high, %mod : index
  %bx = index.assume %bx0 [range(%bx0, 0, {nx-1})] : index
  %by = index.assume %by0 [range(%by0, 0, {ny-1})] : index
  %xt = index.mul %by, %rowsper : index
  %wt = index.mul %bx, %colsper : index''')
    for a in range(ROWS):
        print(f'''  %ao{a} = index.constant {a} : index
  %xr{a} = index.add %xt, %ao{a} : index
  %yr{a} = index.mul %xr{a}, %c16 : index''')
    # The 4304-wide FFN has only one fragment in its last group. Branch
    # outside the reduction so neither loads nor stores require padding.
    tail = n//16 % COLS
    if tail:
        print(f'''  %last = index.constant {nx-1} : index
  %short = index.cmp eq, %bx, %last : index
  scf.if %short {{''')
        wmma(n, xt, wt, tail)
        print('  } else {')
    wmma(n, xt, wt, COLS)
    if tail:
        print('  }')
    print('  kernel.return\n}\n')


def wmma(n, xt, wt, count):
    pairs = [(a, c) for a in range(ROWS) for c in range(count)]
    types = ', '.join([V]*len(pairs))
    results = ', '.join(f'%r{a}_{c}' for a, c in pairs)
    args = ', '.join(f'%s{a}_{c} = %init : {V}' for a, c in pairs)
    for c in range(count):
        print(f'''    %co{c} = index.constant {c} : index
    %wr{c} = index.add %wt, %co{c} : index
    %yc{c} = index.mul %wr{c}, %c16 : index''')
    print(f'    {results} = scf.for %i = [%c0 to %end step %c1]({args}) -> ({types}) pipeline(%c2) {{')
    for a in range(ROWS):
        print(f'''      %x{a} = vector.load %xv[%xr{a}, %i, %lane, %c0] : {xt} -> {B}
      %lhs{a} = vector.fragment<lhs> %x{a} shape [%c16, %c16] : {B}''')
    for c in range(count):
        print(f'''      %w{c} = vector.load %wv[%wr{c}, %i, %lane, %c0] : {wt} -> {B}
      %rhs{c} = vector.fragment<rhs> %w{c} shape [%c16, %c16] : {B}''')
    for a, c in pairs:
        print(f'      %n{a}_{c} = vector.mma %lhs{a}, %rhs{c}, %s{a}_{c} : {B}, {B}, {V}')
    values = ', '.join(f'%n{a}_{c}' for a, c in pairs)
    print(f'      scf.yield {values} : {types}\n    }}')
    for a, c in pairs:
        print(f'    vector.fragment.store<result> %r{a}_{c}, %yv[%yr{a}, %yc{c}] shape [%c16, %c16] : {V}, view<16384x{n}xf32>')


def begin(k, n):
    name = f'vision_mm_{k}_{n}'
    print(f'''kernel.def export("{name}") @{name}() {{
  %nx = index.constant {(n + 63) // 64} : index
  %ny = index.constant 1024 : index
  %one = index.constant 1 : index
  %threads = index.constant 128 : index
  kernel.launch.config workgroups(%nx, %ny, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%w: buffer, %x: buffer, %y: buffer) {{
  %off = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c2 = index.constant 2 : index
  %c16 = index.constant 16 : index
  %c64 = index.constant 64 : index
  %end = index.constant {k} : index
  %bx = kernel.workgroup.id<x> : index
  %by = kernel.workgroup.id<y> : index
  %tid = kernel.workitem.id<x> : index
  %row = index.mul %by, %c16 : index
  %col = index.mul %bx, %c64 : index
  %wv = buffer.view %w[%off] : buffer -> view<{n}x{k}xf32>
  %xv = buffer.view %x[%off] : buffer -> view<16384x{k}xf32>
  %yv = buffer.view %y[%off] : buffer -> view<16384x{n}xf32>''')


def patch():
    # Patch embedding is F32 throughout. Stage 16 X rows and 64 W rows
    # cooperatively in K32 slabs, one float4 per thread per 16 rows. The
    # extra float4 of LDS pitch puts adjacent rows in different bank groups.
    begin(768, 1152)
    print('''  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c32 = index.constant 32 : index
  %bytes = index.constant 11520 : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %stage = buffer.view %lds[%off] : buffer -> view<80x36xf32>
  %packet = index.rem %tid, %c8 : index
  %kc = index.mul %packet, %c4 : index
  %sr = index.div %tid, %c8 : index
  %xr = index.add %row, %sr : index
  %wr = index.add %col, %sr : index
  %rx = index.rem %tid, %c4 : index
  %rw = index.div %tid, %c4 : index
  %zero = scalar.constant 0.0 : f32''')
    # Lane (rx, rw) owns four X rows spaced by 4 and two W rows spaced by 32.
    for i in range(4):
        print(f'''  %step{i} = index.constant {16*i} : index
  %wr{i} = index.add %wr, %step{i} : index
  %sw{i} = index.add %step{i}, %c16 : index
  %sr{i} = index.add %sr, %sw{i} : index
  %xoff{i} = index.constant {4*i} : index
  %x{i} = index.add %rx, %xoff{i} : index
  %r{i} = index.add %row, %x{i} : index''')
    for j in range(2):
        print(f'''  %woff{j} = index.constant {32*j} : index
  %wc{j} = index.add %rw, %woff{j} : index
  %w{j} = index.add %wc{j}, %c16 : index
  %c_out{j} = index.add %col, %wc{j} : index''')
    pairs = [f'{i}{j}' for i in range(4) for j in range(2)]
    types = ', '.join('f32' for p in pairs)
    results = ', '.join(f'%y{p}' for p in pairs)
    outer = ', '.join(f'%sum{p} = %zero : f32' for p in pairs)
    inner = ', '.join(f'%acc{p} = %sum{p} : f32' for p in pairs)
    slab = ', '.join(f'%slab{p}' for p in pairs)
    print(f'''  {results} = scf.for %k = [%c0 to %end step %c32]({outer}) -> ({types}) pipeline(%c2) {{
    %src = index.add %k, %kc : index
    %xx = vector.load %xv[%xr, %src] : view<16384x768xf32> -> vector<4xf32>''')
    for i in range(4):
        print(f'    %ww{i} = vector.load %wv[%wr{i}, %src] : view<1152x768xf32> -> vector<4xf32>')
    print('    vector.store %xx, %stage[%sr, %kc] : vector<4xf32>, view<80x36xf32>')
    for i in range(4):
        print(f'    vector.store %ww{i}, %stage[%sr{i}, %kc] : vector<4xf32>, view<80x36xf32>')
    print(f'''    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    {slab} = scf.for %t = [%c0 to %c32 step %c4]({inner}) -> ({types}) {{''')
    for operand in ('x0', 'x1', 'x2', 'x3', 'w0', 'w1'):
        print(f'      %{operand}v = vector.load %stage[%{operand}, %t] : view<80x36xf32> -> vector<4xf32>')
        for d in range(4):
            print(f'      %{operand}_{d} = vector.extract %{operand}v[{d}] : vector<4xf32> -> f32')
    for d in range(4):
        for p in pairs:
            prev = f'%a{p}_{d-1}' if d else f'%acc{p}'
            print(f'      %a{p}_{d} = scalar.fmaf %x{p[0]}_{d}, %w{p[1]}_{d}, {prev} : f32')
    values = ', '.join(f'%a{p}_3' for p in pairs)
    print(f'''      scf.yield {values} : {types}
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield {slab} : {types}
  }}''')
    for p in pairs:
        print(f'  view.store %y{p}, %yv[%r{p[0]}, %c_out{p[1]}] : f32, view<16384x1152xf32>')
    print('  kernel.return\n}\n')


if __name__ == '__main__':
    for k, n in BF16:
        projection(k, n)
    patch()
