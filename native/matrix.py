"""Wave32 signed integer WMMA. Each wave preserves a reference K lane.

A block computes 16 rows by 32 gate or 16 down channels. Two K16 integer
operations precede scaling. Never reassociate scaled groups across a reference FMA or
XOR tree, even when each group's integer dot fits in a float.
"""


def matmul(tag, weight, x):
    prev = '%init'
    for i in range(2):
        for side, v in [('lhs', x), ('rhs', weight)]:
            a = f'%{side}{tag}_{i}'
            print(f"""  {a}v = vector.slice {v}[{16*i}] : vector<32xi8> -> vector<16xi8>
  {a}p = vector.bitcast {a}v : vector<16xi8> to vector<4xi32>
  {a} = vector.fragment<{side}> {a}p shape [%c16, %c16] using {{schema = %schema : encoding<schema>}} : vector<4xi32>""")
        print(f'  %dot{tag}_{i} = vector.mma %lhs{tag}_{i}, %rhs{tag}_{i}, {prev} : vector<4xi32>, vector<4xi32>, vector<8xi32>')
        prev = f'%dot{tag}_{i}'
    return prev


def scatter_scale(tag):
    # gfx11: lane % 16 is the output column; lane / 16 the row parity.
    for i in range(8):
        for b in range(2):
            print(f'  %{tag}v{i}_{b} = kernel.subgroup.broadcast %{tag} from %src{2*i+b} : f32, i32')
        print(f'  %{tag}_{i} = scf.select %odd, %{tag}v{i}_1, %{tag}v{i}_0 : f32')


# At most 4096*16 jobs plus one partial fragment per expert. The offset
# table, codes and scales fit in the projection layout scratch (no spill).
SCALE_OFFSET = 2048 + 4608*48*16*32


def activation_tiles(starts='%tiles'):
    print(f"""  %starts = buffer.view {starts}[%off] : buffer -> view<512xi32>
  %qo = index.constant 2048 : offset
  %do = index.constant {SCALE_OFFSET} : offset
  %codes = buffer.view %tiles[%qo] : buffer -> view<4608x48x16x32xi8>
  %scales = buffer.view %tiles[%do] : buffer -> view<4608x48x2x8xf32>""")


JOBS = (128, 512)


def suffix(job):
    return '' if job == 128 else f'_j{job}'


def offsets(job):
    name = 'expert_offsets' + suffix(job)
    # One wave per exclusive prefix. Each lane handles every 32nd count.
    print(f'kernel.def export("{name}") @{name}() {{')
    print("""
  %n = index.constant 512 : index
  %one = index.constant 1 : index
  %wave = index.constant 32 : index
  kernel.launch.config workgroups(%n, %one, %one) workgroup_size(%wave, %one, %one) : index
} launch(%plan: buffer, %q: buffer) {
  %off = index.constant 0 : offset
  %id = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %iv = buffer.view %plan[%off] : buffer -> view<512x4097xi32>
  %starts = buffer.view %q[%off] : buffer -> view<512xi32>
  %workoff = index.constant 8390656 : offset
  %jobs = buffer.view %plan[%workoff] : buffer -> view<1025xi32>
  %c0 = index.constant 0 : index
  %c32 = index.constant 32 : index
  %z = scalar.constant 0 : i32
  %pad = scalar.constant 15 : i32
  %four = scalar.constant 4 : i32
  %padjob = scalar.constant """ + str(job-1) + """ : i32
  %shift = scalar.constant """ + str(job.bit_length()-1) + """ : i32
  %total, %prior = scf.for %i = [%lane to %id step %c32](%s = %z : i32, %j = %z : i32) -> (i32, i32) {
    %ix = index.assume %i [range(%i, 0, 511)] : index
    %len = view.load %iv[%ix, 4096] : view<512x4097xi32> -> i32
    %round = scalar.addi %len, %pad : i32
    %count = scalar.shrui %round, %four : i32
    %sum = scalar.addi %count, %s : i32
    %padded = scalar.addi %len, %padjob : i32
    %tasks = scalar.shrui %padded, %shift : i32
    %next = scalar.addi %j, %tasks : i32
    scf.yield %sum, %next : i32, i32
  }
  %base = kernel.subgroup.reduce<addi> %total : i32
  %prefix = kernel.subgroup.reduce<addi> %prior : i32
  %length = view.load %iv[%id, 4096] : view<512x4097xi32> -> i32
  %p = scalar.addi %length, %padjob : i32
  %pieces = scalar.shrui %p, %shift : i32
  %rank = index.cast %lane : index to i32
  %live = scalar.cmpi slt, %rank, %pieces : i32
  scf.if %live {
    %raw = scalar.addi %prefix, %rank : i32
    %pos = scalar.assume %raw [range(%raw, 0, 1023)] : i32
    %at = index.cast %pos : i32 to index
    %nine = scalar.constant 9 : i32
    %span = scalar.shli %rank, %nine : i32
    %expert = index.cast %id : index to i32
    %task = scalar.ori %span, %expert : i32
    view.store %task, %jobs[%at] : i32, view<1025xi32>
  }
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {
    view.store %base, %starts[%id] : i32, view<512xi32>
    %last = index.constant 511 : index
    %final = index.cmp eq, %id, %last : index
    scf.if %final {
      %end = scalar.addi %prefix, %pieces : i32
      view.store %end, %jobs[1024] : i32, view<1025xi32>
    }
  }
  kernel.return
}""")


# Both sum planes live after the gathered activations in hidden (512 MiB).
# The gate writes a separate plane: its input is still live in other CTAs.
def sums_view(buffer, tag, output=False):
    entries = 4608*48*16
    offset = SCALE_OFFSET + entries*4 + (entries*8 if output else 0)
    assert offset + entries*8 <= 512*1024**2
    print(f"""  %{tag}off = index.constant {offset} : offset
  %{tag} = buffer.view %{buffer}[%{tag}off] : buffer -> view<4608x48x2x2x8xf32>""")


def gather(cached=False):
    # Copy the latent once per route into WMMA order, not once per 32
    # output channels. Pad the final fragment with the expert's first row.
    name = 'expert_gather_sums' if cached else 'expert_gather'
    print(f'kernel.def export("{name}") @{name}() {{')
    print("""
  %groups = index.constant 3 : index
  %experts = index.constant 512 : index
  %nt = index.constant 256 : index
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%groups, %experts, %one) workgroup_size(%nt, %one, %one) : index
} launch(%plan: buffer, %startsbuf: buffer, %q: buffer, %d: buffer, %tiles: buffer) {
  %off = index.constant 0 : offset
  %group = kernel.workgroup.id<x> : index
  %e = kernel.workgroup.id<y> : index
  %tid = kernel.workitem.id<x> : index
  %iv = buffer.view %plan[%off] : buffer -> view<512x4097xi32>
  %qv = buffer.view %q[%off] : buffer -> view<4096x1024x32xi8>
  %dv = buffer.view %d[%off] : buffer -> view<4096x1024xf32>""")
    activation_tiles('%startsbuf')
    if cached:
        sums_view('tiles', 'sums')
    print("""  %c0 = index.constant 0 : index
  %c2 = index.constant 2 : index
  %c16 = index.constant 16 : index
  %lane = index.rem %tid, %c16 : index
  %strip = index.div %tid, %c16 : index
  %k = index.madd %group, %c16, %strip : index
  %odd = index.rem %lane, %c2 : index
  %reg = index.div %lane, %c2 : index
  %raw = view.load %iv[%e, 4096] : view<512x4097xi32> -> i32
  %n = index.cast %raw : i32 to index
  %offset = view.load %starts[%e] : view<512xi32> -> i32
  %base = index.cast %offset : i32 to index
  scf.for %start = [%c0 to %n step %c16] {
    %frag = index.div %start, %c16 : index
    %tile0 = index.add %base, %frag : index
    %tile = index.assume %tile0 [range(%tile0, 0, 4607)] : index
    %j = index.add %start, %lane : index
    %live = index.cmp ult, %j, %n : index
    %safe = scf.select %live, %j, %c0 : index
    %ix = index.assume %safe [range(%safe, 0, 4095)] : index
    %rawid = view.load %iv[%e, %ix] : view<512x4097xi32> -> i32
    %job = scalar.assume %rawid [range(%rawid, 0, 65535)] : i32
    %id = index.cast %job : i32 to index
    %t = index.div %id, %c16 : index
    %x = vector.load %qv[%t, %k, 0] : view<4096x1024x32xi8> -> vector<32xi8>
    %scale = view.load %dv[%t, %k] : view<4096x1024xf32> -> f32
    vector.store %x, %codes[%tile, %k, %lane, 0] : vector<32xi8>, view<4608x48x16x32xi8>
    view.store %scale, %scales[%tile, %k, %odd, %reg] : f32, view<4608x48x2x8xf32>""")
    if cached:
        print("""    %ones = vector.splati 1 : vector<32xi8>
    %lo, %hi = func.call @expert_dot(%ones, %x) : (vector<32xi8>, vector<32xi8>) -> (i32, i32)""")
        for h in range(2):
            print(f"""    %sum{h} = scalar.sitofp %{'hi' if h else 'lo'} : i32 to f32
    view.store %sum{h}, %sums[%tile, %k, %odd, {h}, %reg] : f32, view<4608x48x2x2x8xf32>""")
    print("""  }
  kernel.return
}""")


def kernel(fmt, gate, job, cached=False):
    roles = 'gu' if gate else 'a'
    args = 'wg wu plan inputs tiles' if gate else 'wa plan tiles y'
    if cached and not gate:
        args += ' inputs'
    # Each IQ4 down wave covers four of the original sixteen K lanes.
    # Fold XOR 8 then 4 before LDS. Gate carries two projections, so keep
    # eight waves to avoid spilling. Q5 has per-half minima as well: its down
    # fits in eight waves, its gate needs sixteen.
    lanes = (8 if gate else 4) if fmt == 'iq4' else (16 if gate else 8)
    columns = 32 if gate else 16
    name = f'expert_{"gate" if gate else "down"}_{fmt}_wmma'
    name += suffix(job) + ('_sums' if cached else '')
    print(f"""kernel.def export("{name}") @{name}() {{
  %nx = index.constant {1536//columns} : index
  %ny = index.constant 1024 : index
  %one = index.constant 1 : index
  %threads = index.constant {columns*lanes*2} : index
  kernel.launch.config workgroups(%nx, %ny, %one) workgroup_size(%threads, %one, %one) : index
}} launch({', '.join('%'+s+': buffer' for s in args.split())}) {{
  %off = index.constant 0 : offset
  %tid = kernel.workitem.id<x> : index
  %bx = kernel.workgroup.id<x> : index
  %ownerid = kernel.workgroup.id<y> : index
  %c0 = index.constant 0 : index
  %c6 = index.constant 6 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %lane = index.rem %tid, %c16 : index
  %wid = index.div %tid, %c32 : index
  %lanes = index.constant {lanes} : index
  %wave = index.rem %wid, %lanes : index
  %half = index.div %wid, %lanes : index
  %side = index.mul %half, %c16 : index
  %thread = index.rem %tid, %c32 : index
  %odd = index.cmp uge, %thread, %c16 : index
  %columns = index.constant {columns} : index
  %column = index.add %side, %lane : index
  %row = index.madd %bx, %columns, %column : index
  %group = index.rem %wave, %c8 : index
  %sb = index.div %wave, %c8 : index
  %schema = encoding.define #encoding.operand<element_format=i8, payload_elements=16, payload_registers=4> : encoding<schema>
  %zeros = vector.splati 0 : vector<8xi32>
  %init = vector.fragment<init> %zeros shape [%c16, %c16] : vector<8xi32>
  %bytes = index.constant {columns*lanes*64*len(roles)} : offset
  %buf = buffer.alloca<workgroup> align(16) %bytes : buffer
  %lds = buffer.view %buf[%off] : buffer -> view<{len(roles)}x{columns//16}x{lanes}x8x32xf32>""")
    activation_tiles()
    if cached:
        sums_view('inputs', 'sums', output=not gate)
        if gate:
            sums_view('inputs', 'out_sums', output=True)
    if gate:
        print("""  %qv = buffer.view %inputs[%qo] : buffer -> view<4608x48x16x32xi8>
  %dv = buffer.view %inputs[%do] : buffer -> view<4608x48x2x8xf32>""")
    else:
        print('  %yv = buffer.view %y[%off] : buffer -> view<4096x32768xf32>')
    codes, scales = ('qv','dv') if gate else ('codes','scales')
    for i in range(16):
        print(f'  %src{i} = scalar.constant {i} : i32')

    def products():
        # At most 512 + floor(16*width/job) descriptors; one wave per
        # expert can emit all 32 pieces even with 4096 picks at job=128.
        print("""  %iv = buffer.view %plan[%off] : buffer -> view<512x4097xi32>
  %workoff = index.constant 8390656 : offset
  %jobs = buffer.view %plan[%workoff] : buffer -> view<1025xi32>
  %rawcount = view.load %jobs[1024] : view<1025xi32> -> i32
  %count = index.cast %rawcount : i32 to index
  %present = index.cmp ult, %ownerid, %count : index
  scf.if %present {
  %rawjob = view.load %jobs[%ownerid] : view<1025xi32> -> i32
  %job = scalar.assume %rawjob [range(%rawjob, 0, 16383)] : i32
  %task = index.cast %job : i32 to index
  %c512 = index.constant 512 : index
  %span = index.constant """ + str(job) + """ : index
  %by = index.rem %task, %c512 : index
  %piece = index.div %task, %c512 : index
  %begin = index.mul %piece, %span : index
  %jobend = index.add %begin, %span : index
  %ne = view.load %iv[%by, 4096] : view<512x4097xi32> -> i32
  %population = index.cast %ne : i32 to index
  %n = index.min %jobend, %population : index
  %c1536 = index.constant 1536 : index
  %global = index.madd %by, %c1536, %row : index
  %base = index.madd %global, %c6, %sb : index""")
        # The whole workgroup owns a single expert and output tile. Hold
        # decoded codes, multipliers and minima across all 16-token visits.
        superblocks = (0, 2, 4) if lanes==16 else (0, 2, 4, 1, 3, 5)
        if lanes==4:
            print("""  %four = index.constant 4 : index
  %upper = index.add %group, %four : index""")
            superblocks *= 2
        for s, sb in enumerate(superblocks):
            print(f"""  %skip{s} = index.constant {sb} : index
  %at{s} = index.add %base, %skip{s} : index""")
            for role in roles:
                p = role+str(s)
                extra = f', %m{p}' if fmt == 'q5' else ''
                types = 'vector<32xi8>, i32, f32'+(', f32' if extra else '')
                group = '%group' if s<6 else '%upper'
                print(f'  %w{p}, %s{p}, %d{p}{extra} = func.call @expert_{fmt}_codes(%w{role}, %at{s}, {group}) : (buffer, index, index) -> ({types})')
                # The 6-bit multiplier times FP16 is exact in FP32, as is the
                # scaled dot (below 2**24 for both formats). Fold it once per
                # weight, not eight times per token fragment.
                print(f"""  %factor{p} = scalar.sitofp %s{p} : i32 to f32
  %weight{p} = scalar.mulf %d{p}, %factor{p} : f32""")
        print("""  %first = view.load %starts[%by] : view<512xi32> -> i32
  %origin = index.cast %first : i32 to index
  scf.for %start = [%begin to %n step %c16] {
  %frag = index.div %start, %c16 : index
  %tile0 = index.add %origin, %frag : index
  %tile = index.assume %tile0 [range(%tile0, 0, 4607)] : index
  %parity = index.div %thread, %c16 : index""")
        sums = {}
        def activation(s, sb):
            print(f"""  %offset{s} = index.constant {8*sb + (4 if s>=6 else 0)} : index
  %k{s} = index.add %wave, %offset{s} : index""")
            print(f"""  %x{s} = vector.load %{codes}[%tile, %k{s}, %lane, 0] : view<4608x48x16x32xi8> -> vector<32xi8>
  %dx{s} = vector.load %{scales}[%tile, %k{s}, %parity, 0] : view<4608x48x2x8xf32> -> vector<8xf32>""")

        # Share each activation across both projections. The IQ4 gate must fit
        # in 192 VGPRs, so that two of its workgroups can run where one did:
        # finish one block's sum before the next, and load one K fragment at a
        # time. Its down kernel gains nothing from that; there, loading two
        # fragments at a time is faster.
        tight = gate and fmt=='iq4'
        order = (0, 2, 1, 3, 5, 4) if tight else range(len(superblocks))
        burst = 1 if tight else 2
        for at, s in enumerate(order):
            sb = superblocks[s]
            if fmt=='iq4':
                if at and tight:
                    print('  scf.schedule.fence')
                if at%burst==0:
                    for j in order[at:at+burst]:
                        activation(j, superblocks[j])
                    print('  scf.schedule.fence')
            else:
                if cached and gate and s%3==2:
                    # Q5 gate needs <=192 VGPRs to fit its 32-wave CTA.
                    # Delay the third fragment until the first pair retires.
                    print('  scf.schedule.fence')
                activation(s, sb)
            for i in range(8):
                print(f'  %dx{s}_{i} = vector.extract %dx{s}[{i}] : vector<8xf32> -> f32')
            if cached:
                for h, half in enumerate(('lo', 'hi')):
                    tag = f'sum{half}{s}'
                    print(f'  %{tag} = vector.load %sums[%tile, %k{s}, %parity, {h}, 0] : view<4608x48x2x2x8xf32> -> vector<8xf32>')
                    for i in range(8):
                        print(f'  %{tag}_{i} = vector.extract %{tag}[{i}] : vector<8xf32> -> f32')
            elif fmt == 'q5':
                print(f"""  %ones{s} = vector.splati 1 : vector<32xi8>
  %lo{s}, %hi{s} = func.call @expert_dot(%ones{s}, %x{s}) : (vector<32xi8>, vector<32xi8>) -> (i32, i32)""")
                for h in ('lo','hi'):
                    print(f'  %sum{h}{s} = scalar.sitofp %{h}{s} : i32 to f32')
                    scatter_scale(f'sum{h}{s}')
            for role in roles:
                p = role+str(s)
                if tight and role=='u':
                    print('  scf.schedule.fence')
                prod = matmul(p, '%w'+p, f'%x{s}')
                for i in range(8):
                    t = f'{p}_{i}'
                    print(f'  %dot{t}i = vector.extract {prod}[{i}] : vector<8xi32> -> i32')
                    if fmt == 'iq4':
                        print(f"""  %f{t} = scalar.sitofp %dot{t}i : i32 to f32
  %v{t} = scalar.mulf %weight{p}, %f{t} : f32""")
                    else:
                        print(f"  %f{t} = scalar.sitofp %dot{t}i : i32 to f32")
                        first, second = ('hi','lo') if role=='g' else ('lo','hi')
                        print(f"""  %one{t} = scalar.mulf %m{p}, %sum{first}{s}_{i} : f32
  %both{t} = scalar.fmaf %m{p}, %sum{second}{s}_{i}, %one{t} : f32
  %neg{t} = scalar.negf %both{t} : f32
  %v{t} = scalar.fmaf %weight{p}, %f{t}, %neg{t} : f32""")
                    if s%3==0 or gate and s%3==1:
                        print(f'  %p{t} = scalar.mulf %dx{s}_{i}, %v{t} : f32')
                    else:
                        prev = s-2 if gate else s-1
                        print(f'  %p{t} = scalar.fmaf %dx{s}_{i}, %v{t}, %p{role}{prev}_{i} : f32')
                    # The block's last fragment in issue order adds up both chains.
                    if s%3==(1 if tight else 2):
                        value = f'%p{t}'
                        if gate:
                            block = s-s%3
                            print(f'  %a{t} = scalar.addf %p{role}{block+2}_{i}, %p{role}{block+1}_{i} : f32')
                            value = f'%a{t}'
                        if at%6==5:
                            print(f'  %fold{t} = scalar.addf {sums[role,i]}, {value} : f32')
                            value = f'%fold{t}'
                            if s==11:
                                print(f'  %pair{t} = scalar.addf {sums[role,i,0]}, {value} : f32')
                                value = f'%pair{t}'
                            elif lanes==4:
                                sums[role,i,0] = value
                        sums[role,i] = value
        return sums

    sums = products()
    # One thread per token/channel folds the original descending XOR tree.
    print("""  %rot = index.add %thread, %side : index
  %bank = index.rem %rot, %c32 : index""")
    for j,r in enumerate(roles):
        for i in range(8):
            print(f'  view.store {sums[r,i]}, %lds[{j}, %half, %wave, {i}, %bank] : f32, view<{len(roles)}x{columns//16}x{lanes}x8x32xf32>')
    print('  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
    # Q5 has twice as many K waves as output writers. IQ4 gate uses
    # all threads, including padded rows for down's full-fragment loads.
    if lanes==16:
        print("""  %writers = index.mul %columns, %c16 : index
  %writer = index.cmp ult, %tid, %writers : index
  scf.if %writer {
  %owner = index.rem %tid, %writers : index
  %local = index.div %owner, %columns : index""")
    elif lanes==4:
        print("""  %halfrow = index.div %tid, %columns : index
  scf.for %offset = [%c0 to %c16 step %c8] {
    %local0 = index.add %halfrow, %offset : index
    %local = index.assume %local0 [range(%local0, 0, 15)] : index""")
    else:
        print('  %local = index.div %tid, %columns : index')
    if not gate:
        print("""  %dst = index.add %start, %local : index
  %valid = index.cmp ult, %dst, %n : index
  scf.if %valid {""")
    print("""
  %slotcol = index.rem %tid, %columns : index
  %slice = index.div %slotcol, %c16 : index
  %two = index.constant 2 : index
  %reg = index.div %local, %two : index
  %pair = index.rem %local, %two : index
  %rotated = index.madd %pair, %c16, %slotcol : index
  %source = index.rem %rotated, %c32 : index""")
    for j,r in enumerate(roles):
        for i in range(lanes):
            print(f'    %s{r}{lanes}_{i} = view.load %lds[{j}, %slice, {i}, %reg, %source] : view<{len(roles)}x{columns//16}x{lanes}x8x32xf32> -> f32')
        for delta in (d for d in (8,4,2,1) if d<lanes):
            for i in range(delta):
                print(f'    %s{r}{delta}_{i} = scalar.addf %s{r}{delta*2}_{i}, %s{r}{delta*2}_{i+delta} : f32')

    def scatter():
        if gate:
            print("""      %cap = scalar.constant 10.0 : f32
      %floor = scalar.constant -10.0 : f32
      %one = scalar.constant 1.0 : f32
      %gv = scalar.minnumf %sg1_0, %cap : f32
      %up = scalar.maxnumf %su1_0, %floor : f32
      %uv = scalar.minnumf %up, %cap : f32
      %ng = scalar.negf %gv : f32
      %exp = scalar.expf<afn> %ng : f32
      %den = scalar.addf %one, %exp : f32
      %silu = scalar.divf %gv, %den : f32
      %h = scalar.mulf %silu, %uv : f32
      %abs = scalar.absf %h : f32
      %max = kernel.subgroup.reduce<maxnumf> %abs : f32
      %limit = scalar.constant 127.0 : f32
      %zero = scalar.constant 0.0 : f32
      %scale = scalar.divf %max, %limit : f32
      %nz = scalar.cmpf ogt, %scale, %zero : f32
      %divisor = scf.select %nz, %scale, %one : f32
      %normalized = scalar.divf %h, %divisor : f32
      %bias = scalar.constant 12582912.0 : f32
      %rounded = scalar.addf %normalized, %bias : f32
      %bits = scalar.bitcast %rounded : f32 to i32
      %code = scalar.trunci %bits : i32 to i8
      view.store %code, %codes[%tile, %bx, %local, %thread] : i8, view<4608x48x16x32xi8>
      %leader = index.cmp eq, %thread, %c0 : index""")
            if cached:
                # The rounded float's bit pattern minus the bias bits is
                # exactly the signed int8 code, including negative values.
                print("""      %biasbits = scalar.bitcast %bias : f32 to i32
      %signed = scalar.subi %bits, %biasbits : i32""")
                # Integer sums of each 16-lane half. The compiler expands a
                # subgroup add into about a thousand instructions here.
                total = '%signed'
                print('      %wave32 = scalar.constant 32 : i32')
                for d in (8, 4, 2, 1):
                    print(f"""      %hop{d} = scalar.constant {d} : i32
      %far{d}, %farok{d} = kernel.subgroup.shuffle<xor> {total}, %hop{d}, %wave32 : i32, i32, i32
      %total{d} = scalar.addi {total}, %far{d} : i32""")
                    total = f'%total{d}'
                print("""      %hop16 = scalar.constant 16 : i32
      %hisum, %hisumok = kernel.subgroup.shuffle<xor> %total1, %hop16, %wave32 : i32, i32, i32
      %lof = scalar.sitofp %total1 : i32 to f32
      %hif = scalar.sitofp %hisum : i32 to f32""")
            print("""      scf.if %leader {
        view.store %scale, %scales[%tile, %bx, %pair, %reg] : f32, view<4608x48x2x8xf32>""")
            if cached:
                for h, half in enumerate(('lo', 'hi')):
                    print(f'        view.store %{half}f, %out_sums[%tile, %bx, %pair, {h}, %reg] : f32, view<4608x48x2x2x8xf32>')
            print('      }')
        else:
            print("""      %dest = index.assume %dst [range(%dst, 0, 4095)] : index
      %addr = view.load %iv[%by, %dest] : view<512x4097xi32> -> i32
      %target = scalar.assume %addr [range(%addr, 0, 65535)] : i32
      %id = index.cast %target : i32 to index
      %outrow = index.div %id, %c16 : index
      %route = index.rem %id, %c16 : index
      %outcol = index.madd %route, %c1536, %row : index
      view.store %sa1_0, %yv[%outrow, %outcol] : f32, view<4096x32768xf32>
    }""")
        if lanes!=8:
            print('  }')
        print("""
  %next = index.add %start, %c16 : index
  %again = index.cmp ult, %next, %n : index
  scf.if %again {
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  }""")

    scatter()
    print('  }\n  }\n  kernel.return\n}')
