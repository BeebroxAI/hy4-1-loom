"""HY4 routed GEMVs. Each half-wave consumes 48 groups of 32 GGUF weights."""


# GGML kvalues_iq4nl. Keep codes signed through the dot; apply the integral
# 6-bit group multiplier before conversion to float, as in Maya's sub_dot.
IQ4_TABLE = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def iq4():
    # Force inline: SDK 0.3 otherwise emits a device call for each permute,
    # preventing loads for the later groups from issuing ahead of the dots.
    # Insert each nibble's top bit into bit 2 of its identity byte selector:
    # 0..3 select the low table bank, 4..7 the high bank.
    print('''low.func.def inline target<amdgpu.rdna3_5.core> @expert_lookup(
    %idx: reg<amdgpu.vgpr x1>, %bits: reg<amdgpu.vgpr x1>,
    %mask: reg<amdgpu.vgpr x1>, %order: reg<amdgpu.vgpr x1>,
    %k0: reg<amdgpu.vgpr x1>, %k1: reg<amdgpu.vgpr x1>,
    %k2: reg<amdgpu.vgpr x1>, %k3: reg<amdgpu.vgpr x1>) -> (reg<amdgpu.vgpr x1>) asm {
  %a = v_perm_b32 %k1, %k0, %idx
  %b = v_perm_b32 %k3, %k2, %idx
  %sel = v_bfi_b32 %mask, %bits, %order
  %c = v_perm_b32 %b, %a, %sel
  return %c
}''')
    # Shift header bits 16+2*g directly to scale bits 4..5.
    print('''func.def inline @expert_iq4_codes(%w: buffer, %origin: index, %group: index) -> (vector<32xi8>, i32, f32) {
  %tile = index.constant 96 : index
  %six = index.constant 6 : index
  %major = index.div %origin, %tile : index
  %minor = index.rem %origin, %tile : index
  %channel = index.div %minor, %six : index
  %sb = index.rem %minor, %six : index
  %bytes = index.constant 13056 : offset
  %block = index.scale %major, %bytes : index, offset -> offset
  %hv = buffer.view %w[%block] : buffer -> view<6x16x2xi32>
  %header = vector.load %hv[%sb, %channel, 0] : view<6x16x2xi32> -> vector<2xi32>
  %skip = index.constant 768 : offset
  %base = index.add %block, %skip : offset
  %pv = buffer.view %w[%base] : buffer -> view<6x8x16x4xi32>
  %g = index.assume %group [range(%group, 0, 7)] : index
  %payload = vector.load %pv[%sb, %g, %channel, 0] : view<6x8x16x4xi32> -> vector<4xi32>
  %halves = vector.bitcast %header : vector<2xi32> to vector<4xf16>
  %dh = vector.extract %halves[0] : vector<4xf16> -> f16
  %d = scalar.extf %dh : f16 to f32
  %h = vector.extract %header[0] : vector<2xi32> -> i32
  %l = vector.extract %header[1] : vector<2xi32> -> i32
  %i = index.cast %g : index to i32
  %two = scalar.constant 2 : i32
  %four = scalar.constant 4 : i32
  %fifteen = scalar.constant 15 : i32
  %bias = scalar.constant 12 : i32
  %center = scalar.constant 32 : i32
  %top = scalar.constant 48 : i32
  %ls = scalar.muli %i, %four : i32
  %hs0 = scalar.muli %i, %two : i32
  %hs = scalar.addi %hs0, %bias : i32
  %low = scalar.shrui %l, %ls : i32
  %high = scalar.shrui %h, %hs : i32
  %lo = scalar.andi %low, %fifteen : i32
  %hi = scalar.andi %high, %top : i32
  %raw = scalar.ori %lo, %hi : i32
  %scale = scalar.subi %raw, %center : i32''')
    table = bytes(x & 255 for x in IQ4_TABLE)
    for i in range(4):
        word = int.from_bytes(table[4*i:4*i+4], 'little', signed=True)
        print(f'  %k{i} = scalar.constant {word} : i32')
    print('''  %mask = scalar.constant 117901063 : i32
  %bit = scalar.constant 67372036 : i32
  %order = scalar.constant 50462976 : i32
  %one = scalar.constant 1 : i32
  %five = scalar.constant 5 : i32''')
    for i in range(4):
        print(f'''  %x{i} = vector.extract %payload[{i}] : vector<4xi32> -> i32
  %y{i} = scalar.shrui %x{i}, %four : i32''')
    for i in range(8):
        src, shift = ('x', 'one') if i < 4 else ('y', 'five')
        print(f'''  %idx{i} = scalar.andi %{src}{i%4}, %mask : i32
  %tmp{i} = scalar.shrui %x{i%4}, %{shift} : i32
  %c{i} = low.invoke @expert_lookup(%idx{i}, %tmp{i}, %bit, %order, %k0, %k1, %k2, %k3) : (i32, i32, i32, i32, i32, i32, i32, i32) -> (i32)''')
    print('  %words = vector.from_elements ' + ', '.join(f'%c{i}' for i in range(8)) + ' : vector<8xi32>')
    print('''  %codes = vector.bitcast %words : vector<8xi32> to vector<32xi8>
  func.return %codes, %scale, %d : vector<32xi8>, i32, f32
}''')


def q5():
    # Each lane takes the same byte position from all three scale words.
    # Groups 4..7 splice the upper bits of words 1 and 2 onto word 3's nibbles.
    print('''func.def inline @expert_q5_codes(%w: buffer, %block: index, %group: index) -> (vector<32xi8>, i32, f32, f32) {
  %stride = index.constant 176 : offset
  %origin = index.scale %block, %stride : index, offset -> offset
  %hv = buffer.view %w[%origin] : buffer -> view<4xi32>
  %header = vector.load %hv[0] : view<4xi32> -> vector<4xi32>
  %skip = index.constant 16 : offset
  %base = index.add %origin, %skip : offset
  %pv = buffer.view %w[%base] : buffer -> view<5x8xi32>
  %g = index.assume %group [range(%group, 0, 7)] : index
  %two = index.constant 2 : index
  %one = index.constant 1 : index
  %pair = index.div %g, %two : index
  %page = index.add %pair, %one : index
  %qh = vector.load %pv[0, 0] : view<5x8xi32> -> vector<8xi32>
  %ql = vector.load %pv[%page, 0] : view<5x8xi32> -> vector<8xi32>
  %halves = vector.bitcast %header : vector<4xi32> to vector<8xf16>
  %dh = vector.extract %halves[0] : vector<8xf16> -> f16
  %mh = vector.extract %halves[1] : vector<8xf16> -> f16
  %d = scalar.extf %dh : f16 to f32
  %dm = scalar.extf %mh : f16 to f32
  %a = vector.extract %header[1] : vector<4xi32> -> i32
  %b = vector.extract %header[2] : vector<4xi32> -> i32
  %c = vector.extract %header[3] : vector<4xi32> -> i32
  %i = index.cast %g : index to i32
  %c1 = scalar.constant 1 : i32
  %c2 = scalar.constant 2 : i32
  %c3 = scalar.constant 3 : i32
  %c4 = scalar.constant 4 : i32
  %c8 = scalar.constant 8 : i32
  %c15 = scalar.constant 15 : i32
  %c48 = scalar.constant 48 : i32
  %c63 = scalar.constant 63 : i32
  %pos = scalar.andi %i, %c3 : i32
  %s = scalar.muli %pos, %c8 : i32
  %sa = scalar.shrui %a, %s : i32
  %sb = scalar.shrui %b, %s : i32
  %sc = scalar.shrui %c, %s : i32
  %da = scalar.andi %sa, %c63 : i32
  %ma = scalar.andi %sb, %c63 : i32
  %sl = scalar.andi %sc, %c15 : i32
  %msc = scalar.shrui %sc, %c4 : i32
  %ml = scalar.andi %msc, %c15 : i32
  %sah = scalar.shrui %sa, %c2 : i32
  %sbh = scalar.shrui %sb, %c2 : i32
  %sh = scalar.andi %sah, %c48 : i32
  %mhi = scalar.andi %sbh, %c48 : i32
  %db = scalar.ori %sl, %sh : i32
  %mb = scalar.ori %ml, %mhi : i32
  %early = scalar.cmpi ult, %i, %c4 : i32
  %scale = scf.select %early, %da, %db : i32
  %ms = scf.select %early, %ma, %mb : i32
  %mf = scalar.sitofp %ms : i32 to f32
  %minimum = scalar.mulf %dm, %mf : f32
  %odd = scalar.andi %i, %c1 : i32
  %bits = scalar.muli %odd, %c4 : i32
  %lowShift = vector.splat %bits : vector<8xi32>
  %highShift = vector.splat %i : vector<8xi32>
  %lowMask = vector.splati 252645135 : vector<8xi32>
  %highMask = vector.splati 16843009 : vector<8xi32>
  %four = vector.splati 4 : vector<8xi32>
  %lo0 = vector.shrui %ql, %lowShift : vector<8xi32>
  %hi0 = vector.shrui %qh, %highShift : vector<8xi32>
  %lo = vector.andi %lo0, %lowMask : vector<8xi32>
  %hi1 = vector.andi %hi0, %highMask : vector<8xi32>
  %hi = vector.shli %hi1, %four : vector<8xi32>
  %pack = vector.ori %lo, %hi : vector<8xi32>
  %codes = vector.bitcast %pack : vector<8xi32> to vector<32xi8>
  func.return %codes, %scale, %d, %minimum : vector<32xi8>, i32, f32, f32
}''')


def dot():
    # Independent chains for the two halves also give Q5 its separately
    # rounded minimum terms when the weight operand is all ones.
    print('''func.def inline @expert_dot(%w: vector<32xi8>, %x: vector<32xi8>) -> (i32, i32) {
  %zero = vector.splati 0 : vector<1xi32>''')
    for k in range(8):
        acc = '%zero' if k % 4 == 0 else f'%acc{k-1}'
        print(f'''  %wk{k} = vector.slice %w[{4*k}] : vector<32xi8> -> vector<4xi8>
  %xk{k} = vector.slice %x[{4*k}] : vector<32xi8> -> vector<4xi8>
  %acc{k} = vector.dot4i<s8s8> %wk{k}, %xk{k}, {acc} : vector<4xi8>, vector<4xi8>, vector<1xi32>''')
    print('''  %lo = vector.extract %acc3[0] : vector<1xi32> -> i32
  %hi = vector.extract %acc7[0] : vector<1xi32> -> i32
  func.return %lo, %hi : i32, i32
}''')


def pair_routes(width):
    # One wave per assignment. Match occurrences in flattened (token, slot)
    # order: even ranks own their immediate successor, odd ranks do no work.
    # The plan replaces ids for both projections: -1 skips, low 9 bits are
    # the expert, high bits the partner's index (0 cannot be a successor).
    n = 16 * width
    name = f'b{width}_expert_pair'
    print(f'''kernel.def export("{name}") @{name}() {{
  %one = index.constant 1 : index
  %jobs = index.constant {n} : index
  %wave = index.constant 32 : index
  kernel.launch.config workgroups(%jobs, %one, %one) workgroup_size(%wave, %one, %one) : index
}} launch(%ids: buffer, %plan: buffer) {{
  %off = index.constant 0 : offset
  %iv = buffer.view %ids[%off] : buffer -> view<{n}xi32>
  %pv = buffer.view %plan[%off] : buffer -> view<{n}xi32>
  %wg = kernel.workgroup.id<x> : index
  %job = index.assume %wg [range(%wg, 0, {n-1})] : index
  %id = view.load %iv[%job] : view<{n}xi32> -> i32
  %lane = kernel.workitem.id<x> : index
  %zero = index.constant 0 : index
  %z = scalar.constant 0 : i32
  %one = scalar.constant 1 : i32
  %none = scalar.constant {n} : i32''')
    count, nearest = '%z', '%none'
    for i in range(0, n, 32):
        print(f'''  %start{i} = index.constant {i} : index
  %raw{i} = index.add %start{i}, %lane : index''')
        pos = f'%raw{i}'
        if i + 32 > n:
            # Pad a partial wave with self, neither earlier nor later.
            print(f'''  %end = index.constant {n} : index
  %inside = index.cmp ult, %raw{i}, %end : index
  %padded = scf.select %inside, %raw{i}, %job : index''')
            pos = '%padded'
        print(f'''  %at{i} = index.assume {pos} [range({pos}, 0, {n-1})] : index
  %other{i} = view.load %iv[%at{i}] : view<{n}xi32> -> i32
  %same{i} = scalar.cmpi eq, %id, %other{i} : i32
  %hit{i} = scf.select %same{i}, %at{i}, %job : index
  %before{i} = index.cmp ult, %hit{i}, %job : index
  %after{i} = index.cmp ult, %job, %hit{i} : index
  %index{i} = index.cast %hit{i} : index to i32
  %inc{i} = scf.select %before{i}, %one, %z : i32
  %next{i} = scf.select %after{i}, %index{i}, %none : i32
  %count{i} = scalar.addi {count}, %inc{i} : i32
  %near{i} = scalar.minsi {nearest}, %next{i} : i32''')
        count, nearest = f'%count{i}', f'%near{i}'
    print(f'''  %rank = kernel.subgroup.reduce<addi> {count} : i32
  %successor = kernel.subgroup.reduce<minsi> {nearest} : i32
  %leader = index.cmp eq, %lane, %zero : index
  scf.if %leader {{
    %last = scalar.cmpi eq, %successor, %none : i32
    %mate = scf.select %last, %z, %successor : i32
    %nine = scalar.constant 9 : i32
    %high = scalar.shli %mate, %nine : i32
    %task = scalar.ori %high, %id : i32
    %parity = scalar.andi %rank, %one : i32
    %owner = scalar.cmpi eq, %parity, %z : i32
    %skip = scalar.constant -1 : i32
    %entry = scf.select %owner, %task, %skip : i32
    view.store %entry, %pv[%job] : i32, view<{n}xi32>
  }}
  kernel.return
}}''')


def group_dot(fmt, role, step, tokens):
    block = f'{tokens[0]}{step}'
    w = f'{role}{block}'
    extra = f', %m{w}' if fmt == 'q5' else ''
    types = 'vector<32xi8>, i32, f32' + (', f32' if extra else '')
    print(f'  %codes{w}, %s{w}, %d{w}{extra} = func.call @expert_{fmt}_codes(%w{role}, %at{block}, %group) : (buffer, index, index) -> ({types})')
    for token in tokens:
        t = f'{role}{token}{step}'
        print(f'''  %lo{t}, %hi{t} = func.call @expert_dot(%codes{w}, %x{token}{step}) : (vector<32xi8>, vector<32xi8>) -> (i32, i32)
  %dot{t} = scalar.addi %lo{t}, %hi{t} : i32
  %int{t} = scalar.muli %s{w}, %dot{t} : i32
  %val{t} = scalar.sitofp %int{t} : i32 to f32''')
        if fmt == 'iq4':
            print(f'  %sub{t} = scalar.mulf %d{w}, %val{t} : f32')
        else:
            # Q5 minima share weights, not the two inputs' partial sums.
            first, second = ('hi', 'lo') if role == 'g' else ('lo', 'hi')
            print(f'''  %part{t} = scalar.mulf %m{w}, %sum{first}{token}{step} : f32
  %min{t} = scalar.fmaf %m{w}, %sum{second}{token}{step}, %part{t} : f32
  %neg{t} = scalar.negf %min{t} : f32
  %sub{t} = scalar.fmaf %d{w}, %val{t}, %neg{t} : f32''')


def bucket(width):
    # One CTA visits up to four slabs in order. The carried count is the
    # exclusive offset of this slab, independent of wave scheduling.
    # Exclusive rank within a wave plus the populations of earlier waves
    # compacts that expert's work without atomics or a host round trip.
    name = f'b{width}_expert_bucket'
    threads = min(width, 1024)
    waves = threads // 32
    print(f'''kernel.def export("{name}") @{name}() {{
  %groups = index.constant 512 : index
  %one = index.constant 1 : index
  %nt = index.constant {threads} : index
  kernel.launch.config workgroups(%groups, %one, %one) workgroup_size(%nt, %one, %one) : index
}} launch(%ids: buffer, %plan: buffer) {{
  %off = index.constant 0 : offset
  %bytes = index.constant {4*waves} : offset
  %buf = buffer.alloca<workgroup> align(16) %bytes : buffer
  %counts = buffer.view %buf[%off] : buffer -> view<{waves}xi32>
  %iv = buffer.view %ids[%off] : buffer -> view<{width}x16xi32>
  %pv = buffer.view %plan[%off] : buffer -> view<512x4097xi32>
  %wg = kernel.workgroup.id<x> : index
  %expert = index.assume %wg [range(%wg, 0, 511)] : index
  %id = index.cast %expert : index to i32
  %raw = kernel.workitem.id<x> : index
  %limit = index.constant {width} : index
  %step = index.constant {threads} : index
  %start = index.constant 0 : index
  %initial = scalar.constant 0 : i32
  %result = scf.for %slab = [%start to %limit step %step](%prior = %initial : i32) -> (i32) {{
  %at = index.add %slab, %raw : index
  %t = index.assume %at [range(%at, 0, {width-1})] : index
  %all = vector.load %iv[%t, 0] : view<{width}x16xi32> -> vector<16xi32>
  %zero = scalar.constant 0 : i32
  %one = scalar.constant 1 : i32
  %wave = scalar.constant 32 : i32
  %size = index.constant 32 : index
  %wid = index.div %raw, %size : index
  %w = index.cast %wid : index to i32
  %tid = index.cast %t : index to i32
  %lane = index.rem %t, %size : index
  %z = index.constant 0 : index
  %leader = index.cmp eq, %lane, %z : index''')
    slot = '%zero'
    for i in range(16):
        print(f'''  %id{i} = vector.extract %all[{i}] : vector<16xi32> -> i32
  %match{i} = scalar.cmpi eq, %id{i}, %id : i32
  %key{i} = scalar.constant {i+1} : i32
  %slot{i} = scf.select %match{i}, %key{i}, {slot} : i32''')
        slot = f'%slot{i}'
    print(f'''  %active = scalar.cmpi ne, {slot}, %zero : i32
  %pop0 = scf.select %active, %one, %zero : i32''')
    rank, pop = '%zero', '%pop0'
    for i in (1, 2, 4, 8, 16):
        print(f'''  %bit{i} = scalar.constant {i} : i32
  %mask{i} = scalar.andi %tid, %bit{i} : i32
  %upper{i} = scalar.cmpi ne, %mask{i}, %zero : i32
  %peer{i}, %ok{i} = kernel.subgroup.shuffle<xor> {pop}, %bit{i}, %wave : i32, i32, i32
  %pop{i} = scalar.addi {pop}, %peer{i} : i32
  %inc{i} = scf.select %upper{i}, %peer{i}, %zero : i32
  %prefix{i} = scalar.addi {rank}, %inc{i} : i32''')
        rank, pop = f'%prefix{i}', f'%pop{i}'
    print(f'''  scf.if %leader {{
    view.store {pop}, %counts[%wid] : i32, view<{waves}xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)''')
    total = '%prior'
    print(f'  %localrank = scalar.addi {rank}, %prior : i32')
    rank = '%localrank'
    for i in range(waves):
        print(f'''  %wave{i} = scalar.constant {i} : i32
  %cnt{i} = view.load %counts[{i}] : view<{waves}xi32> -> i32
  %prior{i} = scalar.cmpi slt, %wave{i}, %w : i32
  %plus{i} = scf.select %prior{i}, %cnt{i}, %zero : i32
  %rank{i} = scalar.addi {rank}, %plus{i} : i32
  %total{i} = scalar.addi {total}, %cnt{i} : i32''')
        rank, total = f'%rank{i}', f'%total{i}'
    print(f'''  scf.if %active {{
    %pos = scalar.assume {rank} [range({rank}, 0, {width-1})] : i32
    %ix = index.cast %pos : i32 to index
    %shift = scalar.constant 4 : i32
    %base = scalar.shli %tid, %shift : i32
    %route = scalar.subi {slot}, %one : i32
    %job = scalar.ori %base, %route : i32
    view.store %job, %pv[%expert, %ix] : i32, view<512x4097xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.yield {total} : i32
  }}
  %first = index.cmp eq, %raw, %start : index
  scf.if %first {{
    view.store %result, %pv[%expert, 4096] : i32, view<512x4097xi32>
  }}
  kernel.return
}}''')


def grouped(fmt, gate):
    # Each half-wave stays on a single expert/output row as it traverses
    # that expert's list. Full groups share unpacked weights in registers;
    # tails consume exact pairs/singles rather than padded rows.
    roles = ('g', 'u') if gate else ('',)
    name = f'expert_{"gate" if gate else "down"}_{fmt}_group'
    out = 'hidden' if gate else 'y'
    rows = 1 if gate else 16
    weights = ', '.join(f'%w{r}: buffer' for r in roles)
    print(f'''kernel.def export("{name}") @{name}() {{
  %one = index.constant 1 : index
  %tiles = index.constant 384 : index
  %slots = index.constant 512 : index
  %threads = index.constant 64 : index
  kernel.launch.config workgroups(%tiles, %slots, %one) workgroup_size(%threads, %one, %one) : index
}} launch({weights}, %plan: buffer, %q: buffer, %d: buffer, %{out}: buffer) {{
  %off = index.constant 0 : offset
  %zero = index.constant 0 : index
  %tile = index.constant 4 : index
  %eight = index.constant 8 : index
  %sixteen = index.constant 16 : index
  %width = index.constant 1536 : index
  %six = index.constant 6 : index
  %bx = kernel.workgroup.id<x> : index
  %by = kernel.workgroup.id<y> : index
  %tid = kernel.workitem.id<x> : index
  %expert = index.assume %by [range(%by, 0, 511)] : index
  %qbytes = index.constant 32768 : offset
  %dbytes = index.constant 4096 : offset
  %iv = buffer.view %plan[%off] : buffer -> view<512x4097xi32>
  %raw = view.load %iv[%expert, 4096] : view<512x4097xi32> -> i32
  %count = scalar.assume %raw [range(%raw, 0, 4096)] : i32
  %n = index.cast %count : i32 to index
  %rbase = index.mul %bx, %tile : index
  %local = index.div %tid, %sixteen : index
  %rowraw = index.add %rbase, %local : index
  %row = index.assume %rowraw [range(%rowraw, 0, 1535)] : index
  %lane = index.rem %tid, %sixteen : index
  %group = index.rem %lane, %eight : index
  %sb = index.div %lane, %eight : index
  %first = index.mul %expert, %width : index
  %r = index.add %first, %row : index
  %base = index.madd %r, %six, %sb : index''')
    start = '%zero'
    for tokens in ('abcd', 'ef', 'h'):
        k = len(tokens)
        print(f'''  %step{k} = index.constant {k} : index
  %left{k} = index.rem %n, %step{k} : index
  %end{k} = index.sub %n, %left{k} : index
  scf.for %i{k} = [{start} to %end{k} step %step{k}] {{''')
        for j,t in enumerate(tokens):
            print(f'''    %j{t} = index.constant {j} : index
    %at{t} = index.add %i{k}, %j{t} : index
    %index{t} = index.assume %at{t} [range(%at{t}, 0, 4095)] : index
    %key{t} = view.load %iv[%expert, %index{t}] : view<512x4097xi32> -> i32
    %job{t} = scalar.assume %key{t} [range(%key{t}, 0, 65535)] : i32
    %route{t} = index.cast %job{t} : i32 to index
    %token{t} = index.div %route{t}, %sixteen : index
    %slot{t} = index.rem %route{t}, %sixteen : index
    %qoff{t} = index.scale %token{t}, %qbytes : index, offset -> offset
    %doff{t} = index.scale %token{t}, %dbytes : index, offset -> offset
    %qv{t} = buffer.view %q[%qoff{t}] : buffer -> view<{rows}x48x32xi8>
    %dv{t} = buffer.view %d[%doff{t}] : buffer -> view<{rows}x48xf32>''')
        projection(fmt, gate, roles, out, tokens, grouped=True)
        print('  }')
        start = f'%end{k}'
    print('  kernel.return\n}')

def kernel(fmt, gate, paired=False):
    name = f'expert_{"gate" if gate else "down"}_{fmt}' + ('_pair' if paired else '')
    routes = 'plan' if paired else 'ids'
    out = 'hidden' if gate else 'y'
    roles = ('g', 'u') if gate else ('',)
    weights = ', '.join(f'%w{r}: buffer' for r in roles)
    tile_rows = 4
    print(f'''kernel.def export("{name}") @{name}() {{
  %one = index.constant 1 : index
  %tiles = index.constant {1536 // tile_rows} : index
  %slots = index.constant 16 : index
  %threads = index.constant {16 * tile_rows} : index
  %tokens = index.constant 16 : index
  kernel.launch.config workgroups(%tiles, %slots, %tokens) workgroup_size(%threads, %one, %one) : index
}} launch({weights}, %{routes}: buffer, %q: buffer, %d: buffer, %{out}: buffer) {{
  %off = index.constant 0 : offset
  %zero = index.constant 0 : index
  %tile = index.constant {tile_rows} : index
  %eight = index.constant 8 : index
  %sixteen = index.constant 16 : index
  %width = index.constant 1536 : index
  %six = index.constant 6 : index
  %bx = kernel.workgroup.id<x> : index
  %by = kernel.workgroup.id<y> : index
  %tid = kernel.workitem.id<x> : index
  %slot = index.assume %by [range(%by, 0, 15)] : index
  %tokenrow = kernel.workgroup.id<z> : index
  %ibytes = index.constant 64 : offset
  %qbytes = index.constant 32768 : offset
  %dbytes = index.constant 4096 : offset
  %ioff = index.scale %tokenrow, %ibytes : index, offset -> offset''')
    if paired:
        print('  %iv = buffer.view %plan[%ioff] : buffer -> view<16xi32>')
        print('''  %task = view.load %iv[%slot] : view<16xi32> -> i32
  %skip = scalar.constant -1 : i32
  %active = scalar.cmpi ne, %task, %skip : i32
  scf.if %active {
  %mask = scalar.constant 511 : i32
  %idraw = scalar.andi %task, %mask : i32''')
    rows = 1 if gate else 16
    print('''  %qoff = index.scale %tokenrow, %qbytes : index, offset -> offset
  %doff = index.scale %tokenrow, %dbytes : index, offset -> offset''')
    if not paired:
        print('  %iv = buffer.view %ids[%ioff] : buffer -> view<16xi32>')
    print(f'''  %qv = buffer.view %q[%qoff] : buffer -> view<{rows}x48x32xi8>
  %dv = buffer.view %d[%doff] : buffer -> view<{rows}x48xf32>''')
    if not paired:
        print('  %idraw = view.load %iv[%slot] : view<16xi32> -> i32')
    print('''  %id = scalar.assume %idraw [range(%idraw, 0, 511)] : i32
  %expert = index.cast %id : i32 to index
  %rbase = index.mul %bx, %tile : index
  %local = index.div %tid, %sixteen : index
  %rowraw = index.add %rbase, %local : index
  %row = index.assume %rowraw [range(%rowraw, 0, 1535)] : index
  %lane = index.rem %tid, %sixteen : index
  %group = index.rem %lane, %eight : index
  %sb = index.div %lane, %eight : index
  %first = index.mul %expert, %width : index
  %r = index.add %first, %row : index
  %base = index.madd %r, %six, %sb : index''')
    if paired:
        print('''  %single = scalar.cmpi ule, %task, %mask : i32
  scf.if %single {''')
    projection(fmt, gate, roles, out, ('',))
    if paired:
        print('''  } else {
  %nine = scalar.constant 9 : i32
  %mate = scalar.shrui %task, %nine : i32
  %other = scalar.assume %mate [range(%mate, 1, 255)] : i32
  %job = index.cast %other : i32 to index
  %tokenb = index.div %job, %sixteen : index
  %other_slot = index.rem %job, %sixteen : index
  %slotb = index.assume %other_slot [range(%other_slot, 0, 15)] : index
  %qoffb = index.scale %tokenb, %qbytes : index, offset -> offset
  %doffb = index.scale %tokenb, %dbytes : index, offset -> offset''')
        print(f'''  %qvb = buffer.view %q[%qoffb] : buffer -> view<{rows}x48x32xi8>
  %dvb = buffer.view %d[%doffb] : buffer -> view<{rows}x48xf32>''')
        projection(fmt, gate, roles, out, ('a', 'b'))
        print('  }\n  }')
    print('  kernel.return\n}')


def projection(fmt, gate, roles, out, tokens, grouped=False):
    # The scalar and dual paths are disjoint, wave-uniform branches. The
    # dual path unpacks each group once, with separate dot chains per token.
    rows = 1 if gate else 16
    tag = tokens[0]
    if fmt == 'q5':
        print(f'  %ones{tag} = vector.splati 1 : vector<32xi8>')
    for step in range(3):
        # Bound VGPR lifetimes across independent IQ4 table lookups.
        # These are compiler scheduling fences, not wave barriers.
        if fmt == 'iq4' and (gate or len(tokens) > 1):
            print('  scf.schedule.fence')
        block = f'{tag}{step}'
        print(f'''  %shift{block} = index.constant {16*step} : index
  %kb{block} = index.add %lane, %shift{block} : index
  %skip{block} = index.constant {2*step} : index
  %at{block} = index.add %base, %skip{block} : index''')
        for t in tokens:
            suffix = t if grouped or t != tokens[0] else ''
            src = '0' if gate else '%slot' + suffix
            print(f'''  %x{t}{step} = vector.load %qv{suffix}[{src}, %kb{block}, 0] : view<{rows}x48x32xi8> -> vector<32xi8>
  %dx{t}{step} = view.load %dv{suffix}[{src}, %kb{block}] : view<{rows}x48xf32> -> f32''')
            if fmt == 'q5':
                print(f'''  %sl{t}{step}, %sh{t}{step} = func.call @expert_dot(%ones{tag}, %x{t}{step}) : (vector<32xi8>, vector<32xi8>) -> (i32, i32)
  %sumlo{t}{step} = scalar.sitofp %sl{t}{step} : i32 to f32
  %sumhi{t}{step} = scalar.sitofp %sh{t}{step} : i32 to f32''')
        for role in roles:
            if role == 'u' and fmt == 'iq4':
                print('  scf.schedule.fence')
            group_dot(fmt, role, step, tokens)
    # Gate folds Maya's first XOR16 locally: (lane + 32, lane) then
    # the independently rounded product of lane + 16. Down uses 3 terms in order.
    outputs = [(r + t, t) for t in tokens for r in roles]
    for v, t in outputs:
        print(f'  %p{v}0 = scalar.mulf %dx{t}0, %sub{v}0 : f32')
        if gate:
            print(f'''  %p{v}1 = scalar.mulf %dx{t}1, %sub{v}1 : f32
  %p{v}2 = scalar.fmaf %dx{t}2, %sub{v}2, %p{v}0 : f32
  %a{v}16 = scalar.addf %p{v}2, %p{v}1 : f32''')
        else:
            print(f'''  %p{v}1 = scalar.fmaf %dx{t}1, %sub{v}1, %p{v}0 : f32
  %a{v}16 = scalar.fmaf %dx{t}2, %sub{v}2, %p{v}1 : f32''')
    print(f'  %wave{tag} = scalar.constant 32 : i32')
    for delta in (8, 4, 2, 1):
        print(f'  %xor{tag}{delta} = scalar.constant {delta} : i32')
        for v, _ in outputs:
            print(f'''  %swap{v}{delta}, %valid{v}{delta} = kernel.subgroup.shuffle<xor> %a{v}{2*delta}, %xor{tag}{delta}, %wave{tag} : f32, i32, i32
  %a{v}{delta} = scalar.addf %a{v}{2*delta}, %swap{v}{delta} : f32''')
    print(f'''  %leader{tag} = index.cmp eq, %lane, %zero : index
  %ybytes{tag} = index.constant 131072 : offset''')
    for t in tokens:
        token = '%token' + t if grouped or t != tokens[0] else '%tokenrow'
        print(f'''  %yoff{t} = index.scale {token}, %ybytes{tag} : index, offset -> offset
  %yv{t} = buffer.view %{out}[%yoff{t}] : buffer -> view<16x1536xf32>''')
    print(f'  scf.if %leader{tag} {{')
    if gate:
        print(f'''    %cap{tag} = scalar.constant 10.0 : f32
    %floor{tag} = scalar.constant -10.0 : f32
    %one{tag} = scalar.constant 1.0 : f32''')
    for t in tokens:
        if gate:
            print(f'''    %gv{t} = scalar.minnumf %ag{t}1, %cap{tag} : f32
    %up{t} = scalar.maxnumf %au{t}1, %floor{tag} : f32
    %uv{t} = scalar.minnumf %up{t}, %cap{tag} : f32
    %ng{t} = scalar.negf %gv{t} : f32
    %exp{t} = scalar.expf<afn> %ng{t} : f32
    %den{t} = scalar.addf %one{tag}, %exp{t} : f32
    %silu{t} = scalar.divf %gv{t}, %den{t} : f32
    %h{t} = scalar.mulf %silu{t}, %uv{t} : f32''')
        result = f'%h{t}' if gate else f'%a{t}1'
        slot = '%slot' + t if grouped or t != tokens[0] else '%slot'
        print(f'    view.store {result}, %yv{t}[{slot}, %row] : f32, view<16x1536xf32>')
    print('  }')


def quad_routes(width):
    # As pair_routes, but every fourth occurrence owns its next three.
    # Entry: expert in the low 9 bits, then three 7-bit job indices (0: none).
    n = 16 * width
    assert n <= 128
    name = f'b{width}_expert_quad'
    print(f"""kernel.def export("{name}") @{name}() {{
  %one = index.constant 1 : index
  %jobs = index.constant {n} : index
  %wave = index.constant 32 : index
  kernel.launch.config workgroups(%jobs, %one, %one) workgroup_size(%wave, %one, %one) : index
}} launch(%ids: buffer, %plan: buffer) {{
  %off = index.constant 0 : offset
  %iv = buffer.view %ids[%off] : buffer -> view<{n}xi32>
  %pv = buffer.view %plan[%off] : buffer -> view<{n}xi32>
  %wg = kernel.workgroup.id<x> : index
  %job = index.assume %wg [range(%wg, 0, {n-1})] : index
  %id = view.load %iv[%job] : view<{n}xi32> -> i32
  %lane = kernel.workitem.id<x> : index
  %zero = index.constant 0 : index
  %z = scalar.constant 0 : i32
  %one = scalar.constant 1 : i32
  %none = scalar.constant {n} : i32
  %me = index.cast %job : index to i32""")
    count = '%z'
    blocks = range(0, n, 32)
    for i in blocks:
        print(f"""  %start{i} = index.constant {i} : index
  %raw{i} = index.add %start{i}, %lane : index""")
        pos = f'%raw{i}'
        if i + 32 > n:
            print(f"""  %end = index.constant {n} : index
  %inside = index.cmp ult, %raw{i}, %end : index
  %padded = scf.select %inside, %raw{i}, %job : index""")
            pos = '%padded'
        print(f"""  %at{i} = index.assume {pos} [range({pos}, 0, {n-1})] : index
  %other{i} = view.load %iv[%at{i}] : view<{n}xi32> -> i32
  %same{i} = scalar.cmpi eq, %id, %other{i} : i32
  %hit{i} = scf.select %same{i}, %at{i}, %job : index
  %index{i} = index.cast %hit{i} : index to i32
  %before{i} = scalar.cmpi slt, %index{i}, %me : i32
  %inc{i} = scf.select %before{i}, %one, %z : i32
  %count{i} = scalar.addi {count}, %inc{i} : i32""")
        count = f'%count{i}'
    print(f'  %rank = kernel.subgroup.reduce<addi> {count} : i32')
    last = '%me'
    for m in range(3):
        near = '%none'
        for i in blocks:
            print(f"""  %after{m}_{i} = scalar.cmpi slt, {last}, %index{i} : i32
  %next{m}_{i} = scf.select %after{m}_{i}, %index{i}, %none : i32
  %near{m}_{i} = scalar.minsi {near}, %next{m}_{i} : i32""")
            near = f'%near{m}_{i}'
        print(f'  %succ{m} = kernel.subgroup.reduce<minsi> {near} : i32')
        last = f'%succ{m}'
    print("""  %leader = index.cmp eq, %lane, %zero : index
  scf.if %leader {""")
    task = '%id'
    for m in range(3):
        print(f"""    %gone{m} = scalar.cmpi eq, %succ{m}, %none : i32
    %mate{m} = scf.select %gone{m}, %z, %succ{m} : i32
    %sh{m} = scalar.constant {9 + 7*m} : i32
    %bits{m} = scalar.shli %mate{m}, %sh{m} : i32
    %task{m} = scalar.ori {task}, %bits{m} : i32""")
        task = f'%task{m}'
    print(f"""    %three = scalar.constant 3 : i32
    %part = scalar.andi %rank, %three : i32
    %owner = scalar.cmpi eq, %part, %z : i32
    %skip = scalar.constant -1 : i32
    %entry = scf.select %owner, {task}, %skip : i32
    view.store %entry, %pv[%job] : i32, view<{n}xi32>
  }}
  kernel.return
}}""")


def shared(fmt, gate):
    name = f'expert_{"gate" if gate else "down"}_{fmt}_quad'
    out = 'hidden' if gate else 'y'
    roles = ('g', 'u') if gate else ('',)
    weights = ', '.join(f'%w{r}: buffer' for r in roles)
    rows = 1 if gate else 16
    print(f"""kernel.def export("{name}") @{name}() {{
  %one = index.constant 1 : index
  %tiles = index.constant 384 : index
  %slots = index.constant 16 : index
  %threads = index.constant 64 : index
  %tokens = index.constant 16 : index
  kernel.launch.config workgroups(%tiles, %slots, %tokens) workgroup_size(%threads, %one, %one) : index
}} launch({weights}, %plan: buffer, %q: buffer, %d: buffer, %{out}: buffer) {{
  %off = index.constant 0 : offset
  %zero = index.constant 0 : index
  %tile = index.constant 4 : index
  %eight = index.constant 8 : index
  %sixteen = index.constant 16 : index
  %width = index.constant 1536 : index
  %six = index.constant 6 : index
  %bx = kernel.workgroup.id<x> : index
  %by = kernel.workgroup.id<y> : index
  %tid = kernel.workitem.id<x> : index
  %slot = index.assume %by [range(%by, 0, 15)] : index
  %tokenrow = kernel.workgroup.id<z> : index
  %ibytes = index.constant 64 : offset
  %qbytes = index.constant 32768 : offset
  %dbytes = index.constant 4096 : offset
  %ioff = index.scale %tokenrow, %ibytes : index, offset -> offset
  %iv = buffer.view %plan[%ioff] : buffer -> view<16xi32>
  %task = view.load %iv[%slot] : view<16xi32> -> i32
  %none = scalar.constant -1 : i32
  %active = scalar.cmpi ne, %task, %none : i32
  scf.if %active {{
  %mask = scalar.constant 511 : i32
  %idraw = scalar.andi %task, %mask : i32
  %qoff = index.scale %tokenrow, %qbytes : index, offset -> offset
  %doff = index.scale %tokenrow, %dbytes : index, offset -> offset
  %qv = buffer.view %q[%qoff] : buffer -> view<{rows}x48x32xi8>
  %dv = buffer.view %d[%doff] : buffer -> view<{rows}x48xf32>
  %id = scalar.assume %idraw [range(%idraw, 0, 511)] : i32
  %expert = index.cast %id : i32 to index
  %rbase = index.mul %bx, %tile : index
  %local = index.div %tid, %sixteen : index
  %rowraw = index.add %rbase, %local : index
  %row = index.assume %rowraw [range(%rowraw, 0, 1535)] : index
  %lane = index.rem %tid, %sixteen : index
  %group = index.rem %lane, %eight : index
  %sb = index.div %lane, %eight : index
  %first = index.mul %expert, %width : index
  %r = index.add %first, %row : index
  %base = index.madd %r, %six, %sb : index""")

    def mates(tokens):
        for m, t in enumerate(tokens[1:]):
            print(f"""  %bit{t} = scalar.constant {9 + 7*m} : i32
  %low{t} = scalar.constant 127 : i32
  %down{t} = scalar.shrui %task, %bit{t} : i32
  %part{t} = scalar.andi %down{t}, %low{t} : i32
  %other{t} = scalar.assume %part{t} [range(%part{t}, 0, 127)] : i32
  %job{t} = index.cast %other{t} : i32 to index
  %token{t} = index.div %job{t}, %sixteen : index
  %slot{t} = index.rem %job{t}, %sixteen : index
  %qoff{t} = index.scale %token{t}, %qbytes : index, offset -> offset
  %doff{t} = index.scale %token{t}, %dbytes : index, offset -> offset
  %qv{t} = buffer.view %q[%qoff{t}] : buffer -> view<{rows}x48x32xi8>
  %dv{t} = buffer.view %d[%doff{t}] : buffer -> view<{rows}x48xf32>""")

    cases = (('',), ('a', 'b'), ('c', 'e', 'f'), ('h', 'i', 'j', 'k'))
    for i, tokens in enumerate(cases[:-1]):
        # Members fill from the low bits, so the entry's size gives their number.
        print(f"""  %cap{i}n = scalar.constant {(1 << (9 + 7*i)) - 1} : i32
  %fits{i} = scalar.cmpi ule, %task, %cap{i}n : i32
  scf.if %fits{i} {{""")
        mates(tokens)
        projection(fmt, gate, roles, out, tokens)
        print('  } else {')
    mates(cases[-1])
    projection(fmt, gate, roles, out, cases[-1])
    print('  }\n' * 4 + '  kernel.return\n}')


if __name__ == '__main__':
    import matrix
    from dense import WIDE_ROWS
    iq4()
    q5()
    dot()
    for job in matrix.JOBS:
        matrix.offsets(job)
    matrix.gather()
    matrix.gather(cached=True)
    for fmt in ('iq4', 'q5'):
        kernel(fmt, True)
        kernel(fmt, False)
        kernel(fmt, True, paired=True)
        kernel(fmt, False, paired=True)
        grouped(fmt, True)
        grouped(fmt, False)
        for job in matrix.JOBS:
            for gate in (True, False):
                matrix.kernel(fmt, gate, job)
                if fmt == 'q5':
                    matrix.kernel(fmt, gate, job, cached=True)
    for width in WIDE_ROWS:
        bucket(width)
    for width in (2, 3, 4, 5, 6, 8, 16):
        pair_routes(width)
    for fmt in ('iq4', 'q5'):
        shared(fmt, True)
        shared(fmt, False)
    for width in (3, 4, 5, 6):
        quad_routes(width)
