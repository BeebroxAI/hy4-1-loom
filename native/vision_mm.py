"""HY4 vision projections: Y = X W^T, one 16-row by 64-column tile per group."""

BF16 = ((1152, 3456), (1152, 1152), (1152, 4304), (4304, 1152),
        (4608, 4608), (4608, 3072))


def begin(k, n, ty, threads):
    # The host launches only padded_m/16 groups in y. The static extent is
    # the maximum image size, not the number of rows to read or write.
    name = f'vision_mm_{k}_{n}'
    print(f'''kernel.def export("{name}") @{name}() {{
  %nx = index.constant {(n + 63) // 64} : index
  %ny = index.constant 1024 : index
  %one = index.constant 1 : index
  %threads = index.constant {threads} : index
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
  %wv = buffer.view %w[%off] : buffer -> view<{n}x{k}x{ty}>
  %xv = buffer.view %x[%off] : buffer -> view<16384x{k}x{ty}>
  %yv = buffer.view %y[%off] : buffer -> view<16384x{n}xf32>''')


def wmma(k, n, count):
    # Each half-wave presents the same 16 consecutive weight rows. Each
    # fragment reuses X, with a separate F32 recurrence in increasing K order.
    tiles = range(count)
    for j in tiles:
        print(f'''    %skip{j} = index.constant {16*j} : index
    %out{j} = index.add %base, %skip{j} : index
    %wr{j} = index.add %out{j}, %lane : index''')
    types = ', '.join('vector<8xf32>' for j in tiles)
    args = ', '.join(f'%acc{j} = %init : vector<8xf32>' for j in tiles)
    results = ', '.join(f'%result{j}' for j in tiles)
    values = ', '.join(f'%next{j}' for j in tiles)
    print(f'''    {results} = scf.for %i = [%c0 to %end step %c16]({args}) -> ({types}) pipeline(%c2) {{
      %lhs = vector.fragment.load<lhs> %xv[%row, %i] shape [%c16, %c16] : view<16384x{k}xbf16> -> vector<16xbf16>''')
    for j in tiles:
        print(f'      %w{j} = vector.load %wv[%wr{j}, %i] : view<{n}x{k}xbf16> -> vector<16xbf16>')
    for j in tiles:
        print(f'''      %rhs{j} = vector.fragment<rhs> %w{j} shape [%c16, %c16] : vector<16xbf16>
      %next{j} = vector.mma %lhs, %rhs{j}, %acc{j} : vector<16xbf16>, vector<16xbf16>, vector<8xf32>''')
    print(f'      scf.yield {values} : {types}\n    }}')
    for j in tiles:
        print(f'    vector.fragment.store<result> %result{j}, %yv[%row, %out{j}] shape [%c16, %c16] : vector<8xf32>, view<16384x{n}xf32>')


def projection(k, n):
    begin(k, n, 'bf16', 32)
    print('''  %lane = index.rem %tid, %c16 : index
  %zeros = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zeros shape [%c16, %c16] : vector<8xf32>''')
    # The 4304-wide FFN has only one fragment in its last group. Branch
    # outside the reduction so neither loads nor stores require padding.
    tail = n % 64
    if tail:
        print(f'''  %limit = index.constant {n - tail} : index
  %last = index.cmp eq, %col, %limit : index
  scf.if %last {{
    %base = index.constant {n - tail} : index''')
        wmma(k, n, tail // 16)
        print('  } else {')
    print(f'    %base = index.assume %col [range(%col, 0, {n - tail - 64})] : index')
    wmma(k, n, 4)
    if tail:
        print('  }')
    print('  kernel.return\n}\n')


def patch():
    # Patch embedding is F32 throughout. Stage 16 X rows and 64 W rows
    # cooperatively in K32 slabs, one float4 per thread per 16 rows. The
    # extra float4 of LDS pitch puts adjacent rows in different bank groups.
    begin(768, 1152, 'f32', 128)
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
