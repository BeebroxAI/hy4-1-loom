#!/usr/bin/env python3
"""Emit DFly2-B6 sigmoid routing and selected planar Q8 expert kernels."""

import dense
import experts
import mix


def route():
    k = mix.Kernel('b6_route', 1, 128, logits=128, bias=128, ids=3, weights=3)
    k.shared('prob', 128)
    k.shared('scores', 32)
    k.shared('candidates', 32, 'i32')
    p = k.sigmoid(k.load('logits', k.t))
    k.store(p, 'prob', k.t)
    score = k.fp('addf', p, k.load('bias', k.t))
    expert = k.expr(f'index.cast {k.t} : index to i32')
    # The best eight of each wave fill one final wave without padding. Both
    # sorts break ties by original expert ID, including across wave boundaries.
    score, expert = mix.sort_wave(k, score, expert, False)
    lane = k.bound(k.expr('kernel.subgroup.lane.id : index'), 32)
    wave = k.bound(k.expr('kernel.subgroup.id : index'), 4)
    with k.when(k.expr(f'index.cmp ult, {lane}, {k.const(8)} : index')):
        dst = k.bound(k.expr(f'index.madd {wave}, {k.const(8)}, {lane} : index'), 32)
        k.store(score, 'scores', dst)
        k.store(expert, 'candidates', dst)
    k.barrier()
    with k.when(k.expr(f'index.cmp eq, {wave}, {k.const(0)} : index')):
        _, expert = mix.sort_wave(k, k.load('scores', lane), k.load('candidates', lane), False)
        pick = k.bound(k.expr(f'index.cast {expert} : i32 to index'), 128)
        keep = k.expr(f'index.cmp ult, {lane}, {k.const(3)} : index')
        p = k.expr(f"scf.select {keep}, {k.load('prob', pick)}, {k.const(0.0, 'f32')} : f32")
        den = k.fp('addf', k.wave_sum(p, 4), k.const(1e-20, 'f32'))
        with k.when(keep):
            slot = k.bound(lane, 3)
            weight = k.fp('divf', k.fp('mulf', k.const(3.998, 'f32'), p), den)
            k.store(expert, 'ids', slot)
            k.store(weight, 'weights', slot)
    k.finish()


def block(roles, src, inputs, planes, idx, tag, init):
    # One aligned 32-code block per active lane. Gate and up reuse the
    # activation vector; both weight planes share the bank's scale offset.
    print(f'''  %{tag}b = index.assume {idx} [range({idx}, 0, 47)] : index
  %{tag}x = vector.load %qv[{src}, %{tag}b, 0] : view<{inputs}x48x32xi8> -> vector<32xi8>
  %{tag}d = view.load %dv[{src}, %{tag}b] : view<{inputs}x48xf32> -> f32''')
    for plane, role in enumerate(roles):
        at = f'%expert, {plane}, %row, %{tag}b'
        print(f'''  %{tag}{role}w = vector.load %wc[{at}, 0] : view<128x{planes}x1536x48x32xi8> -> vector<32xi8>
  %{tag}{role}h = view.load %wd[{at}] : view<128x{planes}x1536x48xf16> -> f16''')
    for role in roles:
        v = f'%{tag}{role}'
        acc = f'%a{role}acc' if init else '%zf'
        print(f'''  {v}lo, {v}hi = func.call @expert_dot({v}w, %{tag}x) : (vector<32xi8>, vector<32xi8>) -> (i32, i32)
  {v}dot = scalar.addi {v}lo, {v}hi : i32
  {v}value = scalar.sitofp {v}dot : i32 to f32
  {v}scale = scalar.extf {v}h : f16 to f32
  {v}term = scalar.mulf {v}scale, {v}value : f32
  {v}acc = scalar.fmaf %{tag}d, {v}term, {acc} : f32''')


def projection(gate):
    name, out = ('b6_gate', 'hidden') if gate else ('b6_down', 'down')
    roles = ('g', 'u') if gate else ('y',)
    planes = len(roles)
    inputs, src = (1, '0') if gate else (3, '%slot')
    print(f'''kernel.def export("{name}") @{name}() {{
  %one = index.constant 1 : index
  %groups = index.constant 384 : index
  %slots = index.constant 3 : index
  %tokens = index.constant 8 : index
  %threads = index.constant 128 : index
  kernel.launch.config workgroups(%groups, %slots, %tokens) workgroup_size(%threads, %one, %one) : index
}} launch(%bank: buffer, %ids: buffer, %q: buffer, %d: buffer, %{out}: buffer) {{
  %zero = index.constant 0 : index
  %off = index.constant 0 : offset
  %wg = kernel.workgroup.id<x> : index
  %tid = kernel.workitem.id<x> : index
  %by = kernel.workgroup.id<y> : index
  %slot = index.assume %by [range(%by, 0, 2)] : index
  %token = kernel.workgroup.id<z> : index
  %ibytes = index.constant 64 : offset
  %qbytes = index.constant 32768 : offset
  %dbytes = index.constant 4096 : offset
  %ybytes = index.constant 131072 : offset
  %ioff = index.scale %token, %ibytes : index, offset -> offset
  %qoff = index.scale %token, %qbytes : index, offset -> offset
  %doff = index.scale %token, %dbytes : index, offset -> offset
  %yoff = index.scale %token, %ybytes : index, offset -> offset
  %iv = buffer.view %ids[%ioff] : buffer -> view<3xi32>
  %qv = buffer.view %q[%qoff] : buffer -> view<{inputs}x48x32xi8>
  %dv = buffer.view %d[%doff] : buffer -> view<{inputs}x48xf32>
  %yv = buffer.view %{out}[%yoff] : buffer -> view<3x1536xf32>
  %idraw = view.load %iv[%slot] : view<3xi32> -> i32
  %id = scalar.assume %idraw [range(%idraw, 0, 127)] : i32
  %expert = index.cast %id : i32 to index
  %scales = index.constant {128 * planes * 1536 * 1536} : offset
  %wc = buffer.view %bank[%off] : buffer -> view<128x{planes}x1536x48x32xi8>
  %wd = buffer.view %bank[%scales] : buffer -> view<128x{planes}x1536x48xf16>''')
    dense.rows(1536, 32, output=None)
    block(roles, src, inputs, planes, '%lane', 'a', False)
    # As in dense.qmv, lanes 0..15 fold blocks 32..47 before the XOR tree.
    values = ', '.join(f'%{r}part' for r in roles)
    types = ', '.join('f32' for _ in roles)
    print(f'''  %tail = index.constant 16 : index
  %active = index.cmp ult, %lane, %tail : index
  {values} = scf.if %active -> ({types}) {{
  %extra = index.add %lane, %lanes : index''')
    block(roles, src, inputs, planes, '%extra', 'b', True)
    print(f'''  scf.yield {', '.join(f'%b{r}acc' for r in roles)} : {types}
  }} else {{
  scf.yield {', '.join(f'%a{r}acc' for r in roles)} : {types}
  }}''')
    for r in roles:
        dense.reduce_sum(f'%{r}part', 32, name=r)
    print('  scf.if %leader {')
    if gate:
        print('''    %cap = scalar.constant 10.0 : f32
    %floor = scalar.constant -10.0 : f32
    %one = scalar.constant 1.0 : f32
    %g = scalar.minnumf %g1, %cap : f32
    %up = scalar.maxnumf %u1, %floor : f32
    %u = scalar.minnumf %up, %cap : f32
    %neg = scalar.negf %g : f32
    %exp = scalar.expf<afn> %neg : f32
    %den = scalar.addf %one, %exp : f32
    %silu = scalar.divf %g, %den : f32
    %y1 = scalar.mulf %silu, %u : f32''')
    print('''    view.store %y1, %yv[%slot, %row] : f32, view<3x1536xf32>
  }''')
    dense.end()


def reduce_experts():
    k = mix.Kernel('b6_reduce', 6, 256, down='3x6x256', weights=3, **mix.packed(6))
    parts = [k.load('down', j, k.b, k.t) for j in range(3)]
    weights = [k.load('weights', j) for j in range(3)]
    result = k.const(0.0, 'f32')
    for w, part in zip(weights, parts):
        result = k.fp('fmaf', w, part, result)
    k.pack([(k.b, result)])
    k.finish()


if __name__ == '__main__':
    route()
    experts.dot()
    projection(True)
    projection(False)
    reduce_experts()
