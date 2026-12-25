"""Opt-in compensated FP16 WMMA prefill for the 64-head SWA layers."""


def transpose(begin, end, position):
    # Make the last 511 cache positions followed by this entire tile a
    # linear stream. This avoids a split PV load at the physical ring wrap.
    begin('values',64,(4607,1),512,batched=True,state='2xi32',cache='4608x576xf16',values=None)
    position()
    print("""  %c511 = index.constant 511 : index
  %ring = index.constant 4608 : index
  %raw = index.add %p, %bx : index
  %hi = index.max %raw, %c511 : index
  %past = index.sub %hi, %c511 : index
  %slot = index.rem %past, %ring : index
  %v = view.load %cachev[%slot, %tid] : view<4608x576xf16> -> f16
  %vv = buffer.view %values[%off] : buffer -> view<512x4608xf16>
  view.store %v, %vv[%tid, %bx] : f16, view<512x4608xf16>""")
    end()


def score(name, source, width, offset, init):
    # Both key halves use the same query fragment. Keep the 64 rotary
    # dimensions separate so neither Q view includes scratch-row padding.
    print(f"""  %len{name} = index.constant {width} : index
  %at{name} = index.constant {offset} : index
  %r{name}0, %r{name}1, %l{name}0, %l{name}1 = scf.for %i{name} = [%c0 to %len{name} step %c16](%p{name}0 = {init[0]} : vector<8xf32>, %p{name}1 = {init[1]} : vector<8xf32>, %tail{name}0 = {init[2]} : vector<8xf32>, %tail{name}1 = {init[3]} : vector<8xf32>) -> (vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>) {{
    %k{name} = index.add %at{name}, %i{name} : index
    %x{name} = vector.load %{source}v[%head, %i{name}] : view<64x{width}xf32> -> vector<16xf32>""")
    for i in range(16):
        print(f"""    %a{name}_{i} = vector.extract %x{name}[{i}] : vector<16xf32> -> f32
    %q{name}_{i} = scalar.fptrunc %a{name}_{i} : f32 to f16
    %wide{name}_{i} = scalar.extf %q{name}_{i} : f16 to f32
    %diff{name}_{i} = scalar.subf %a{name}_{i}, %wide{name}_{i} : f32
    %low{name}_{i} = scalar.fptrunc %diff{name}_{i} : f32 to f16""")
    items = ', '.join(f'%q{name}_{i}' for i in range(16))
    low = ', '.join(f'%low{name}_{i}' for i in range(16))
    print(f"""    %qh{name} = vector.from_elements {items} : vector<16xf16>
    %ql{name} = vector.from_elements {low} : vector<16xf16>
    %res{name} = vector.fragment<lhs> %ql{name} shape [%c16, %c16] : vector<16xf16>
    %lhs{name} = vector.fragment<lhs> %qh{name} shape [%c16, %c16] : vector<16xf16>""")
    for j in range(2):
        t = name+str(j)
        print(f"""    %w{t} = vector.load %cachev[%key{j}, %k{name}] : view<4608x576xf16> -> vector<16xf16>
    %rhs{t} = vector.fragment<rhs> %w{t} shape [%c16, %c16] : vector<16xf16>
    %coarse{t} = vector.mma %lhs{name}, %rhs{t}, %p{t} : vector<16xf16>, vector<16xf16>, vector<8xf32>
    %fine{t} = vector.mma %res{name}, %rhs{t}, %tail{t} : vector<16xf16>, vector<16xf16>, vector<8xf32>""")
    print(f"""    scf.yield %coarse{name}0, %coarse{name}1, %fine{name}0, %fine{name}1 : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>
  }}""")


def attention(begin, end, position):
    transpose(begin,end,position)
    # A CTA owns 16 heads of one query. Each of its 16 waves computes
    # 32 keys, normalizes one head, then produces 32 value channels.
    begin('matrix',64,(4,1),512,batched=True,qabs='64x512xf32',rope='64x64xf32',
          cache='4608x576xf16',state='2xi32',values=None,sinks='64xf32',out='64x512xf32')
    position()
    print("""  %c16 = index.constant 16 : index
  %c511 = index.constant 511 : index
  %ring = index.constant 4608 : index
  %wave = index.div %tid, %c32 : index
  %lane = index.rem %tid, %c32 : index
  %sub = index.rem %lane, %c16 : index
  %parity = index.div %lane, %c16 : index
  %base = index.mul %bx, %c16 : index
  %head = index.add %base, %sub : index
  %abs = index.max %p, %c511 : index
  %skip = index.sub %abs, %p : index
  %col = index.mul %wave, %c32 : index
  %dim0 = index.add %col, %sub : index
  %dim1 = index.add %dim0, %c16 : index
  %a0 = index.add %p, %dim0 : index
  %a1 = index.add %p, %dim1 : index
  %b0 = index.max %a0, %c511 : index
  %b1 = index.max %a1, %c511 : index
  %pos0 = index.sub %b0, %c511 : index
  %pos1 = index.sub %b1, %c511 : index
  %key0 = index.rem %pos0, %ring : index
  %key1 = index.rem %pos1, %ring : index
  %zeros = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zeros shape [%c16, %c16] : vector<8xf32>
  %bytes = index.constant 65536 : offset
  %buf = buffer.alloca<workgroup> align(16) %bytes : buffer
  %split = index.constant 32768 : offset
  %scores = buffer.view %buf[%off] : buffer -> view<16x512xf32>
  %probs = buffer.view %buf[%split] : buffer -> view<16x512xf16>
  %loff = index.constant 49152 : offset
  %residual = buffer.view %buf[%loff] : buffer -> view<16x512xf16>""")
    # Accumulate low terms separately: adding them to a growing FP32
    # partial after each MMA discards useful bits and serializes the pair.
    score('body','qabs',512,0,('%init',)*4)
    score('rot','rope',64,512,('%rbody0','%rbody1','%lbody0','%lbody1'))
    for j in range(2):
        print(f'  %dotprod{j} = vector.addf %rrot{j}, %lrot{j} : vector<8xf32>')
    for i in range(8):
        print(f"""  %pair{i} = index.constant {2*i} : index
  %row{i} = index.add %parity, %pair{i} : index""")
        for j in range(2):
            print(f"""  %s{i}_{j} = vector.extract %dotprod{j}[{i}] : vector<8xf32> -> f32
  view.store %s{i}_{j}, %scores[%row{i}, %dim{j}] : f32, view<16x512xf32>""")
    print("""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %hid = index.add %base, %wave : index
  %sink = view.load %sinksv[%hid] : view<64xf32> -> f32
  %scale = scalar.constant 0.0625 : f32
  %neg = scalar.constant -3.0e38 : f32
  %zero = scalar.constant 0.0 : f32""")
    mx = '%sink'
    for i in range(16):
        print(f"""  %off{i} = index.constant {32*i} : index
  %idx{i} = index.add %lane, %off{i} : index
  %live{i} = index.cmp uge, %idx{i}, %skip : index
  %dot{i} = view.load %scores[%wave, %idx{i}] : view<16x512xf32> -> f32
  %raw{i} = scalar.mulf %dot{i}, %scale : f32
  %masked{i} = scf.select %live{i}, %raw{i}, %neg : f32
  %mx{i} = scalar.maxnumf {mx}, %masked{i} : f32""")
        mx = f'%mx{i}'
    print(f'  %peak = kernel.subgroup.reduce<maxnumf> {mx} : f32')
    total = '%zero'
    for i in range(16):
        print(f"""  %diff{i} = scalar.subf %masked{i}, %peak : f32
  %exp{i} = scalar.expf<afn> %diff{i} : f32
  %sum{i} = scalar.addf {total}, %exp{i} : f32""")
        total = f'%sum{i}'
    print(f"""  %sum = kernel.subgroup.reduce<addf> {total} : f32
  %sd = scalar.subf %sink, %peak : f32
  %sw = scalar.expf<afn> %sd : f32
  %den = scalar.addf %sum, %sw : f32
  %boost = scalar.constant 1024.0 : f32
  %gain = scalar.divf %boost, %den : f32""")
    for i in range(16):
        # Scale probabilities before splitting: a 1/512 probability has a
        # subnormal residual in FP16. Undo the exact power of two after PV.
        print(f"""  %prob{i} = scalar.mulf %exp{i}, %gain : f32
  %ph{i} = scalar.fptrunc %prob{i} : f32 to f16
  %pw{i} = scalar.extf %ph{i} : f16 to f32
  %pd{i} = scalar.subf %prob{i}, %pw{i} : f32
  %pl{i} = scalar.fptrunc %pd{i} : f32 to f16
  view.store %pl{i}, %residual[%wave, %idx{i}] : f16, view<16x512xf16>
  view.store %ph{i}, %probs[%wave, %idx{i}] : f16, view<16x512xf16>""")
    print("""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %c512 = index.constant 512 : index
  %vv = buffer.view %values[%off] : buffer -> view<512x4608xf16>
  %y0, %y1, %pvlow0, %pvlow1 = scf.for %k = [%c0 to %c512 step %c16](%h0 = %init : vector<8xf32>, %h1 = %init : vector<8xf32>, %l0 = %init : vector<8xf32>, %l1 = %init : vector<8xf32>) -> (vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>) {
    %offset = index.add %tokenrow, %k : index
    %x = vector.load %probs[%sub, %k] : view<16x512xf16> -> vector<16xf16>
    %xl = vector.load %residual[%sub, %k] : view<16x512xf16> -> vector<16xf16>
    %res = vector.fragment<lhs> %xl shape [%c16, %c16] : vector<16xf16>
    %lhs = vector.fragment<lhs> %x shape [%c16, %c16] : vector<16xf16>""")
    for j in range(2):
        print(f"""    %v{j} = vector.load %vv[%dim{j}, %offset] : view<512x4608xf16> -> vector<16xf16>
    %rhs{j} = vector.fragment<rhs> %v{j} shape [%c16, %c16] : vector<16xf16>
    %coarse{j} = vector.mma %lhs, %rhs{j}, %h{j} : vector<16xf16>, vector<16xf16>, vector<8xf32>
    %fine{j} = vector.mma %res, %rhs{j}, %l{j} : vector<16xf16>, vector<16xf16>, vector<8xf32>""")
    print("""    scf.yield %coarse0, %coarse1, %fine0, %fine1 : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>
  }
  %unscale = vector.splatf 0.0009765625 : vector<8xf32>
  %upper = index.add %col, %c16 : index
  %full0 = vector.addf %y0, %pvlow0 : vector<8xf32>
  %full1 = vector.addf %y1, %pvlow1 : vector<8xf32>
  %out0 = vector.mulf %full0, %unscale : vector<8xf32>
  %out1 = vector.mulf %full1, %unscale : vector<8xf32>
  vector.fragment.store<result> %out0, %outv[%base, %col] shape [%c16, %c16] : vector<8xf32>, view<64x512xf32>
  vector.fragment.store<result> %out1, %outv[%base, %upper] shape [%c16, %c16] : vector<8xf32>, view<64x512xf32>""")
    end()
