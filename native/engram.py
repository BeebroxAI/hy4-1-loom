"""HY4 EnGram: 16 normalized E4M3FN rows, Q8 GEMV (host), four HC gates."""
from dense import PREFILL_ROWS, quantize


def begin(name, blocks, threads, args):
    buffers = ', '.join(f'%{arg}: buffer' for arg in args.split())
    print(f'''kernel.def export("hy4_engram_{name}") @hy4_engram_{name}() {{
  %one = index.constant 1 : index
  %blocks = index.constant {blocks} : index
  %threads = index.constant {threads} : index
  %tokens = index.constant {PREFILL_ROWS} : index
  kernel.launch.config workgroups(%blocks, %one, %tokens) workgroup_size(%threads, %one, %one) : index
}} launch({buffers}) {{
  %off = index.constant 0 : offset
  %group = kernel.workgroup.id<x> : index
  %thread = kernel.workitem.id<x> : index
  %slot_z = kernel.workgroup.id<z> : index
  %packet = index.constant 6464 : offset
  %rowoff = index.scale %slot_z, %packet : index, offset -> offset
  %flag_bytes = index.constant 1536 : offset
  %flag_offset = index.add %rowoff, %flag_bytes : offset
  %flag = buffer.view %rows[%flag_offset] : buffer -> view<1xi32>
  %valid = view.load %flag[0] : view<1xi32> -> i32
  %eps = scalar.constant 1.1920928955078125e-7 : f32
  %zero = scalar.constant 0.0 : f32''')


def butterfly(names, width, prefix):
    # Keep the 16,8,4,2,1 xor reduction order used by the reference.
    src = prefix
    while width > 1:
        width //= 2
        dst = f'{prefix}{width}_'
        for name in names:
            print(f'  %other_{dst}{name}, %ok_{dst}{name} = kernel.subgroup.shuffle<xor> %{src}{name}, %i{width}, %i32 : f32, i32, i32')
        for name in names:
            print(f'  %{dst}{name} = scalar.addf %{src}{name}, %other_{dst}{name} : f32')
        src = dst


def reduce_sums(names, waves):
    # All statistics cross waves in a single LDS exchange. Repeat the partials
    # in each power-of-two lane group so every thread obtains the same total.
    width = 1 << (waves - 1).bit_length()
    shape = f'view<{len(names)}x{waves}xf32>'
    for i in [1, 2, 4, 8, 16, 32]:
        print(f'  %i{i} = scalar.constant {i} : i32')
    print(f'''  %nbytes = index.constant {len(names) * waves * 4} : offset
  %scratch = buffer.alloca<workgroup> align(16) %nbytes : buffer
  %parts = buffer.view %scratch[%off] : buffer -> {shape}
  %z = index.constant 0 : index
  %wave_width = index.constant 32 : index
  %wave = index.div %thread, %wave_width : index
  %lane = index.rem %thread, %wave_width : index
  %leader = index.cmp eq, %lane, %z : index''')
    butterfly(names, 32, 'local_')
    print('  scf.if %leader {')
    for i, name in enumerate(names):
        print(f'    view.store %local_1_{name}, %parts[{i}, %wave] : f32, {shape}')
    print(f'''  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %span = index.constant {width} : index
  %slot = index.rem %thread, %span : index''')
    if width == waves:
        for i, name in enumerate(names):
            print(f'  %sum_{name} = view.load %parts[{i}, %slot] : {shape} -> f32')
    else:
        print(f'''  %last = index.constant {waves - 1} : index
  %in_range = index.cmp ule, %slot, %last : index
  %src = index.min %slot, %last : index''')
        for i, name in enumerate(names):
            print(f'''  %part_{name} = view.load %parts[{i}, %src] : {shape} -> f32
  %sum_{name} = scf.select %in_range, %part_{name}, %zero : f32''')
    butterfly(names, width, 'sum_')


def rms(names, dim):
    print(f'  %dim = scalar.constant {dim}.0 : f32')
    for name in names:
        print(f'''  %mean_{name} = scalar.divf %sum_1_{name}, %dim : f32
  %stable_{name} = scalar.addf %mean_{name}, %eps : f32
  %inv_{name} = scalar.rsqrtf %stable_{name} : f32''')


begin('rows', 16, 96, 'rows norm codes scales')
# Rebias a normal E4M3FN magnitude to f32; subnormals have unit 2^-9.
print('''  %payload = buffer.view %rows[%rowoff] : buffer -> view<16x96xi8>
  %qbytes = index.constant 32768 : offset
  %dbytes = index.constant 4096 : offset
  %qoff = index.scale %slot_z, %qbytes : index, offset -> offset
  %doff = index.scale %slot_z, %dbytes : index, offset -> offset
  %ln = buffer.view %norm[%off] : buffer -> view<16x96xf32>
  %codesv = buffer.view %codes[%qoff] : buffer -> view<16x96x1xi8>
  %dv = buffer.view %scales[%doff] : buffer -> view<16x3xf32>
  %c0 = index.constant 0 : index
  %bx = index.add %group, %c0 : index
  %raw = view.load %payload[%group, %thread] : view<16x96xi8> -> i8
  %weight = view.load %ln[%group, %thread] : view<16x96xf32> -> f32
  %byte = scalar.extui %raw : i8 to i32
  %mask = scalar.constant 127 : i32
  %sign = scalar.constant 128 : i32
  %threshold = scalar.constant 8 : i32
  %shift = scalar.constant 20 : i32
  %rebias = scalar.constant 1006632960 : i32
  %nan_bits = scalar.constant 2143289344 : i32
  %unit = scalar.constant 0.001953125 : f32
  %mag = scalar.andi %byte, %mask : i32
  %negative = scalar.cmpi uge, %byte, %sign : i32
  %subnormal = scalar.cmpi ult, %mag, %threshold : i32
  %is_nan = scalar.cmpi eq, %mag, %mask : i32
  %high = scalar.shli %mag, %shift : i32
  %bits = scalar.addi %high, %rebias : i32
  %normal = scalar.bitcast %bits : i32 to f32
  %mantissa = scalar.sitofp %mag : i32 to f32
  %small = scalar.mulf %mantissa, %unit : f32
  %abs = scf.select %subnormal, %small, %normal : f32
  %neg = scalar.negf %abs : f32
  %num = scf.select %negative, %neg, %abs : f32
  %nan = scalar.bitcast %nan_bits : i32 to f32
  %v = scf.select %is_nan, %nan, %num : f32
  %local_v = scalar.mulf %v, %v : f32''')
reduce_sums('v', 3)
rms('v', 96)
print('''  %normalized = scalar.mulf %v, %inv_v : f32
  %weighted = scalar.mulf %normalized, %weight : f32
  %live = scalar.sitofp %valid : i32 to f32
  %out = scalar.mulf %weighted, %live : f32''')
quantize(16, 96, '%thread', '%out')
print('''  kernel.return
}
''')

# One workgroup per stream. Each thread holds six channels across the reduction;
# biased V is shared across streams, but no cross-workgroup barrier is needed.
begin('mix', 4, 512, 'hidden projection bias gate gamma hc_scale rows')
print('''  %fbytes = index.constant 131072 : offset
  %foff = index.scale %slot_z, %fbytes : index, offset -> offset
  %x = buffer.view %hidden[%foff] : buffer -> view<4x6x512xf32>
  %kv = buffer.view %projection[%foff] : buffer -> view<5x6x512xf32>
  %b = buffer.view %bias[%off] : buffer -> view<5x6x512xf32>
  %g = buffer.view %gate[%off] : buffer -> view<4x6x512xf32>
  %pre = buffer.view %gamma[%off] : buffer -> view<6x512xf32>
  %hc = buffer.view %hc_scale[%off] : buffer -> view<4x6x512xf32>''')
for j in range(6):
    print(f'''  %x{j} = view.load %x[%group, {j}, %thread] : view<4x6x512xf32> -> f32
  %k0_{j} = view.load %kv[%group, {j}, %thread] : view<5x6x512xf32> -> f32
  %bk{j} = view.load %b[%group, {j}, %thread] : view<5x6x512xf32> -> f32
  %g{j} = view.load %g[%group, {j}, %thread] : view<4x6x512xf32> -> f32
  %v0_{j} = view.load %kv[4, {j}, %thread] : view<5x6x512xf32> -> f32
  %bv{j} = view.load %b[4, {j}, %thread] : view<5x6x512xf32> -> f32
  %k{j} = scalar.addf %k0_{j}, %bk{j} : f32
  %v{j} = scalar.addf %v0_{j}, %bv{j} : f32
  %xk{j} = scalar.mulf %x{j}, %k{j} : f32''')
    for name, a, b in [('x', 'x', 'x'), ('k', 'k', 'k'), ('v', 'v', 'v'), ('d', 'xk', 'g')]:
        prev = f'%acc_{name}{j - 1}' if j else '%zero'
        dst = f'%acc_{name}{j}' if j < 5 else f'%local_{name}'
        print(f'  {dst} = scalar.fmaf %{a}{j}, %{b}{j}, {prev} : f32')
reduce_sums('xkvd', 16)
rms('xkv', 3072)
print('''  %root_dim = scalar.sqrtf %dim : f32
  %dx = scalar.mulf %sum_1_d, %inv_x : f32
  %dk = scalar.mulf %dx, %inv_k : f32
  %dot = scalar.divf %dk, %root_dim : f32
  %floor = scalar.constant 1.0e-6 : f32
  %absolute = scalar.absf %dot : f32
  %clamp = scalar.maxnumf %absolute, %floor : f32
  %mag = scalar.sqrtf %clamp : f32
  %negative = scalar.cmpf olt, %dot, %zero : f32
  %minus_mag = scalar.negf %mag : f32
  %signed_mag = scf.select %negative, %minus_mag, %mag : f32
  %sigmoid = scalar.logisticf<afn> %signed_mag : f32
  %live = scalar.cmpi eq, %valid, %i1 : i32
  scf.if %live {''')
for j in range(6):
    print(f'''    %pre{j} = view.load %pre[{j}, %thread] : view<6x512xf32> -> f32
    %hc{j} = view.load %hc[%group, {j}, %thread] : view<4x6x512xf32> -> f32
    %nv{j} = scalar.mulf %v{j}, %inv_v : f32
    %sig{j} = scalar.mulf %nv{j}, %pre{j} : f32
    %gate{j} = scalar.addf %sigmoid, %hc{j} : f32
    %out{j} = scalar.fmaf %sig{j}, %gate{j}, %x{j} : f32
    view.store %out{j}, %x[%group, {j}, %thread] : f32, view<4x6x512xf32>''')
print('''  }
  kernel.return
}''')
