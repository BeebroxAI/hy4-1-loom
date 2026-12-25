#!/usr/bin/env python3
"""Emit fixed-shape HY4 hyperconnection, routing and FFN kernels."""

from contextlib import contextmanager
import dense


def packed(rows, threads=256, prefix=""):
    return {prefix + "q": f"{rows}x{threads}", prefix + "d": f"{rows}x{threads // 32}"}


class Kernel:
    def __init__(self, symbol, groups, threads, **buffers):
        self.threads = threads
        self.indent = 2
        self.body = []
        self.constants = {}
        self.views = {}
        args = ", ".join(f"%{arg}: buffer" for arg in buffers)
        print(f'''kernel.def export("{symbol}") @{symbol}() {{
  %one = index.constant 1 : index
  %ng = index.constant {groups} : index
  %nt = index.constant {threads} : index
  %tokens = index.constant {dense.PREFILL_ROWS} : index
  kernel.launch.config workgroups(%ng, %one, %tokens) workgroup_size(%nt, %one, %one) : index
}} launch({args}) {{''')
        token = self.expr("kernel.workgroup.id<z> : index")
        self.off = self.expr(f"index.scale {token}, {self.const(131072, 'offset')} : index, offset -> offset")
        self.offsets = {}
        strides = {"ids": 64, "q": 32768, "lq": 32768, "d": 4096, "ld": 4096}
        for name, dims in buffers.items():
            if dims is None:
                continue
            if name in strides:
                stride = self.const(strides[name], "offset")
                offset = self.expr(f"index.scale {token}, {stride} : index, offset -> offset")
            elif name in ("norm", "base", "bias", "scale", "w"):
                offset = self.const(0, "offset")
            else:
                offset = self.off
            self.offsets[name] = offset
            ty = "i32" if name == "ids" else "i8" if name in ("q", "lq") else "f32"
            self.view(name, dims, ty)
        self.t = self.bound(self.expr("kernel.workitem.id<x> : index"), threads)
        if groups > 1:
            self.b = self.bound(self.expr("kernel.workgroup.id<x> : index"), groups)

    def emit(self, text):
        self.body.append(" " * self.indent + text)

    def expr(self, operation):
        name = f"%v{len(self.body)}"
        self.emit(f"{name} = {operation}")
        return name

    def const(self, value, ty="index"):
        return self.constants.setdefault((value, ty), f"%k{len(self.constants)}")

    def emit_body(self):
        for (value, ty), name in self.constants.items():
            op = "index" if ty in ("offset", "index") else "scalar"
            print(f"  {name} = {op}.constant {value} : {ty}")
        print(*self.body, sep="\n")

    def finish(self):
        self.emit_body()
        print("  kernel.return\n}\n")

    def bound(self, value, count):
        return self.expr(f"index.assume {value} [range({value}, 0, {count - 1})] : index")

    @contextmanager
    def when(self, condition):
        self.emit(f"scf.if {condition} {{")
        self.indent += 2
        yield
        self.indent -= 2
        self.emit("}")

    def view(self, name, dims, ty):
        shape = f"view<{dims}x{ty}>"
        self.views[name] = (shape, ty)
        offset = self.offsets.get(name, self.const(0, "offset"))
        self.emit(f"%{name}_v = buffer.view %{name}[{offset}] : buffer -> {shape}")

    def shared(self, name, size, ty="f32"):
        self.emit(f"%{name} = buffer.alloca<workgroup> align(16) {self.const(4 * size, 'offset')} : buffer")
        self.view(name, size, ty)

    def barrier(self):
        self.emit("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")

    def address(self, name, indices):
        args = ", ".join(self.const(i) if isinstance(i, int) else i for i in indices)
        return f"%{name}_v[{args}]"

    def load(self, name, *indices):
        shape, ty = self.views[name]
        return self.expr(f"view.load {self.address(name, indices)} : {shape} -> {ty}")

    def store(self, value, name, *indices):
        shape, ty = self.views[name]
        self.emit(f"view.store {value}, {self.address(name, indices)} : {ty}, {shape}")

    def fp(self, op, *args):
        return self.expr(f"scalar.{op} {', '.join(args)} : f32")

    def shuffle(self, value, step, ty="f32"):
        name = f"%s{len(self.body)}"
        self.emit(f"{name}, {name}_valid = kernel.subgroup.shuffle<xor> {value}, "
                  f"{self.const(step, 'i32')}, {self.const(32, 'i32')} : {ty}, i32, i32")
        return name

    def wave_sum(self, v, width=32):
        while width > 1:
            width //= 2
            v = self.fp("addf", v, self.shuffle(v, width))
        return v

    def block_sum(self, v):
        # Match Maya's descending XOR tree, then replicate the wave totals
        # over a full wave instead of padding the second reduction with zeros.
        waves = self.threads // 32
        buf = f"sums{len(self.body)}"
        self.shared(buf, waves)
        lane = self.expr("kernel.subgroup.lane.id : index")
        wave = self.bound(self.expr("kernel.subgroup.id : index"), waves)
        total = self.wave_sum(v)
        with self.when(self.expr(f"index.cmp eq, {lane}, {self.const(0)} : index")):
            self.store(total, buf, wave)
        self.barrier()
        slot = self.bound(self.expr(f"index.rem {lane}, {self.const(waves)} : index"), waves)
        return self.wave_sum(self.load(buf, slot), waves)

    def inv_rms(self, partial, width):
        mean = self.fp("divf", self.block_sum(partial), self.const(float(width), "f32"))
        return self.fp("rsqrtf", self.fp("addf", mean, self.const(1e-5, "f32")))

    def squares(self, values):
        ss = self.const(0.0, "f32")
        for v in values:
            ss = self.fp("fmaf", v, v, ss)
        return ss

    def pack(self, rows, prefix=""):
        # Match dense.pack: one aligned Q8 block per wave, exact divisions,
        # then round to nearest-even with the 1.5 * 2^23 bias.
        scales = []
        for j, v in rows:
            mag = self.fp("absf", v)
            maximum = self.expr(f"kernel.subgroup.reduce<maxnumf> {mag} : f32")
            scale = self.fp("divf", maximum, self.const(127.0, "f32"))
            nz = self.expr(f"scalar.cmpf ogt, {scale}, {self.const(0.0, 'f32')} : f32")
            divisor = self.expr(f"scf.select {nz}, {scale}, {self.const(1.0, 'f32')} : f32")
            rounded = self.fp("addf", self.fp("divf", v, divisor), self.const(12582912.0, "f32"))
            bits = self.expr(f"scalar.bitcast {rounded} : f32 to i32")
            code = self.expr(f"scalar.trunci {bits} : i32 to i8")
            self.store(code, prefix + "q", j, self.t)
            scales.append((j, scale))
        lane = self.expr("kernel.subgroup.lane.id : index")
        wave = self.bound(self.expr("kernel.subgroup.id : index"), self.threads // 32)
        with self.when(self.expr(f"index.cmp eq, {lane}, {self.const(0)} : index")):
            for j, scale in scales:
                self.store(scale, prefix + "d", j, wave)

    def normalize(self, values, weights):
        inv = self.inv_rms(self.squares(values), len(values) * self.threads)
        normalized = []
        for j, (v, w) in enumerate(zip(values, weights)):
            v = self.fp("mulf", self.fp("mulf", v, inv), w)
            normalized.append(v)
            if "y" in self.views:
                self.store(v, "y", j, self.t)
        if "q" in self.views:
            self.pack(enumerate(normalized))

    def sigmoid(self, x, numerator=None):
        one = self.const(1.0, "f32")
        exp = self.fp("expf<afn>", self.fp("negf", x))
        return self.fp("divf", numerator or one, self.fp("addf", one, exp))


def rms(width):
    threads = min(width, 256)
    rows = width // threads
    dims = f"{rows}x{threads}"
    outputs = packed(rows, threads) if width == 1024 else {}
    k = Kernel(f"rms_{width}", 1, threads, x=dims, w=dims, y=dims, **outputs)
    rms_body(k, rows)
    k.finish()


def rms_body(k, rows):
    values = [k.load("x", i, k.t) for i in range(rows)]
    weights = [k.load("w", i, k.t) for i in range(rows)]
    k.normalize(values, weights)


def mix(head=False, keep_float=True):
    # The preceding F32 matvec uses raw x. Its inverse RMS scales every
    # logit before the two learned scale/bias pairs and sigmoid gates.
    count = 4 if head else 8
    name = ('mix_feature' if keep_float else 'mix_final') if head else ('mix_pre' if keep_float else 'mix_packed')
    k = Kernel(name, 1, 512, x="4x6x512", logits=count,
               scale=count // 4, base=count, norm="6x512",
               **(({"y": "6x512"} if keep_float else {}) if head else {"y": "6x512" if keep_float else None, "post": 4}),
               **packed(6, 512))
    values = [[k.load("x", s, j, k.t) for s in range(4)] for j in range(6)]
    weights = [k.load("norm", j, k.t) for j in range(6)]
    stream = k.bound(k.expr(f"index.rem {k.t}, {k.const(4)} : index"), 4)
    lgt, bias, scale = k.load("logits", stream), k.load("base", stream), k.load("scale", 0)
    ss = [k.squares(row) for row in values]
    partial = ss[0]
    for sub in ss[1:]:
        partial = k.fp("addf", partial, sub)
    inv = k.inv_rms(partial, 12288)
    eps = k.const(1e-6, "f32")
    score = k.fp("fmaf", k.fp("mulf", lgt, inv), scale, bias)
    gate = k.fp("addf", k.sigmoid(score), eps)
    pre = [k.expr(f"kernel.subgroup.broadcast {gate} from {k.const(j, 'i32')} : f32, i32")
           for j in range(4)]
    if not head:
        with k.when(k.expr(f"index.cmp ult, {k.t}, {k.const(4)} : index")):
            p = k.bound(k.expr(f"index.add {stream}, {k.const(4)} : index"), 8)
            logit = k.fp("mulf", k.load("logits", p), inv)
            score = k.fp("fmaf", logit, k.load("scale", 1), k.load("base", p))
            post = k.fp("fmaf", k.sigmoid(score), k.const(2.0, "f32"), eps)
            k.store(post, "post", stream)
    cur = []
    for row in values:
        v = k.const(0.0, "f32")
        for g, x in zip(pre, row):
            v = k.fp("fmaf", g, x, v)
        cur.append(v)
    k.normalize(cur, weights)
    k.finish()


def mix_post(ffn=False, project=False):
    inputs = ("routed", "shared") if ffn else ("delta",)
    name = "mix_post_ffn" if ffn else "mix_post"
    extra = {"w": "8x4x12x256", "hc": 8} if project else {}
    k = Kernel(name + ("_hc" if project else ""), 8 if project else 12, 256, x="4x12x256",
               **dict.fromkeys(inputs, "12x256"), norm="12x256", post=4, out="4x12x256", **extra)
    if project:
        post_hc(k, inputs)
        k.finish()
        return
    values = [k.load("x", s, k.b, k.t) for s in range(4)]
    y = k.load(inputs[0], k.b, k.t)
    if ffn:
        y = k.fp("addf", y, k.load("shared", k.b, k.t))
    w = k.load("norm", k.b, k.t)
    factors = [k.load("post", s) for s in range(4)]
    inv = post_inverse(k, inputs)
    value = k.fp("mulf", k.fp("mulf", y, inv), w)
    for s, (x, factor) in enumerate(zip(values, factors)):
        k.store(k.fp("fmaf", value, factor, x), "out", s, k.b, k.t)
    k.finish()


def post_inverse(k, inputs):
    ffn = len(inputs) == 2
    tiles = [k.expr(f"buffer.view %{name}[{k.off}] : buffer -> view<3x256x4xf32>") for name in inputs]
    ss = k.const(0.0, "f32")
    for j in range(3):
        vecs = [k.expr(f"vector.load {tile}[{k.const(j)}, {k.t}, {k.const(0)}] : view<3x256x4xf32> -> vector<4xf32>")
                for tile in tiles]
        # Round each routed + shared sum to f32 before the original square tree.
        row = []
        for i in range(4):
            parts = [k.expr(f"vector.extract {vec}[{k.const(i)}] : vector<4xf32> -> f32") for vec in vecs]
            row.append(k.fp("addf", *parts) if ffn else parts[0])
        ss = k.fp("addf", ss, k.squares(row))
    return k.inv_rms(ss, 3072)


def post_hc(k, inputs):
    # Each group computes one HC dot product on the updated residual in
    # registers. A single owner writes each stripe for the following mix.
    factors = [k.load("post", s) for s in range(4)]
    inv = post_inverse(k, inputs)
    delta = []
    for j in range(12):
        y = k.load(inputs[0], j, k.t)
        if len(inputs) == 2:
            y = k.fp("addf", y, k.load("shared", j, k.t))
        delta.append(k.fp("mulf", k.fp("mulf", y, inv), k.load("norm", j, k.t)))
    dot = k.const(0.0, "f32")
    for start in (0, 2):
        if start:
            k.emit("scf.schedule.fence")
        pairs = [(s, j, k.load("w", k.b, s, j, k.t), k.load("x", s, j, k.t))
                 for s in (start, start + 1) for j in range(12)]
        k.emit("scf.schedule.fence")
        for s, j, w, x in pairs:
            y = k.fp("fmaf", delta[j], factors[s], x)
            dot = k.fp("fmaf", w, y, dot)
            with k.when(k.expr(f"index.cmp eq, {k.b}, {k.const(j % 8)} : index")):
                k.store(y, "out", s, j, k.t)
    dot = k.block_sum(dot)
    with k.when(k.expr(f"index.cmp eq, {k.t}, {k.const(0)} : index")):
        k.store(dot, "hc", k.b)


def sort_wave(k, score, expert, merge):
    # Sort 32 fresh candidates, or merge two sorted, opposite-order top-16s.
    lane = k.expr(f"index.cast {k.t} : index to i32")
    for size in ([32] if merge else [2, 4, 8, 16, 32]):
        stride = size
        while stride > 1:
            stride //= 2
            peer = k.shuffle(score, stride)
            other = k.shuffle(expert, stride, "i32")
            better = k.expr(f"scalar.cmpf ogt, {peer}, {score} : f32")
            equal = k.expr(f"scalar.cmpf oeq, {peer}, {score} : f32")
            lower = k.expr(f"scalar.cmpi slt, {other}, {expert} : i32")
            tie = k.expr(f"scalar.andi {equal}, {lower} : i1")
            before = k.expr(f"scalar.ori {better}, {tie} : i1")
            bit = k.expr(f"scalar.andi {lane}, {k.const(stride, 'i32')} : i32")
            reverse = k.expr(f"scalar.cmpi ne, {bit}, {k.const(0, 'i32')} : i32")
            if size < 32:
                group = k.expr(f"scalar.andi {lane}, {k.const(size, 'i32')} : i32")
                up = k.expr(f"scalar.cmpi ne, {group}, {k.const(0, 'i32')} : i32")
                reverse = k.expr(f"scalar.xori {reverse}, {up} : i1")
            take = k.expr(f"scalar.xori {before}, {reverse} : i1")
            score = k.expr(f"scf.select {take}, {peer}, {score} : f32")
            expert = k.expr(f"scf.select {take}, {other}, {expert} : i32")
    return score, expert


def route():
    # One group selects experts while six independent groups quantize
    # shared and routed inputs from the contiguous gate/up/latent plane.
    k = Kernel("route_pack", 7, 512, logits=512, bias=512, ids=16, weights=16,
               gate="9x512", **packed(3, 512), **packed(3, 512, "l"))
    with k.when(k.expr(f"index.cmp eq, {k.b}, {k.const(0)} : index")):
        select_experts(k)
    with k.when(k.expr(f"index.cmp ne, {k.b}, {k.const(0)} : index")):
        i = k.bound(k.expr(f"index.sub {k.b}, {k.const(1)} : index"), 6)
        j = k.bound(k.expr(f"index.rem {i}, {k.const(3)} : index"), 3)
        with k.when(k.expr(f"index.cmp ult, {i}, {k.const(3)} : index")):
            g = k.load("gate", j, k.t)
            u = k.load("gate", k.bound(k.expr(f"index.add {j}, {k.const(3)} : index"), 9), k.t)
            k.pack([(j, k.fp("mulf", k.sigmoid(g, g), u))])
        with k.when(k.expr(f"index.cmp uge, {i}, {k.const(3)} : index")):
            z = k.load("gate", k.bound(k.expr(f"index.add {j}, {k.const(6)} : index"), 9), k.t)
            k.pack([(j, z)], prefix="l")
    k.finish()


def select_experts(k):
    lane = k.bound(k.expr("kernel.subgroup.lane.id : index"), 32)
    first = k.expr(f"index.cmp ult, {lane}, {k.const(16)} : index")
    # Reverse odd lists in LDS so the next wave can read a bitonic pair
    # contiguously. Each stage has its own output, requiring one barrier.
    wave = k.bound(k.expr("kernel.subgroup.id : index"), 16)
    base = k.expr(f"index.mul {wave}, {k.const(16)} : index")
    parity = k.expr(f"index.rem {wave}, {k.const(2)} : index")
    flip = k.expr(f"index.cmp ne, {parity}, {k.const(0)} : index")
    prob = k.sigmoid(k.load("logits", k.t))
    score = k.fp("addf", prob, k.load("bias", k.t))
    expert = k.expr(f"index.cast {k.t} : index to i32")
    for n in (512, 256, 128, 64, 32):
        if n > 32:
            k.shared(f"sc{n // 2}", n // 2)
            k.shared(f"id{n // 2}", n // 2, "i32")
        with k.when(k.expr(f"index.cmp ult, {k.t}, {k.const(n)} : index")):
            if n < 512:
                idx = k.bound(k.t, n)
                score, expert = k.load(f"sc{n}", idx), k.load(f"id{n}", idx)
            score, expert = sort_wave(k, score, expert, n < 512)
            if n > 32:
                with k.when(first):
                    rev = k.expr(f"index.sub {k.const(15)}, {lane} : index")
                    local = k.expr(f"scf.select {flip}, {rev}, {lane} : index")
                    dst = k.bound(k.expr(f"index.add {base}, {local} : index"), n // 2)
                    k.store(score, f"sc{n // 2}", dst)
                    k.store(expert, f"id{n // 2}", dst)
            else:
                valid = k.expr(f"scalar.assume {expert} [range({expert}, 0, 511)] : i32")
                pick = k.expr(f"index.cast {valid} : i32 to index")
                unbiased = k.sigmoid(k.load("logits", pick))
                p = k.expr(f"scf.select {first}, {unbiased}, {k.const(0.0, 'f32')} : f32")
                den = k.fp("maxnumf", k.wave_sum(p, 16), k.const(6.103515625e-5, "f32"))
                with k.when(first):
                    rank = k.bound(lane, 16)
                    weight = k.fp("mulf", k.fp("divf", p, den), k.const(3.997999906539917, "f32"))
                    k.store(expert, "ids", rank)
                    k.store(weight, "weights", rank)
        if n > 32:
            k.barrier()


def swiglu(width):
    rows = width // 256
    dims = f"{rows}x256"
    k = Kernel(f"swiglu_{width}", rows, 256, gate=dims, up=dims, **packed(rows))
    g, u = k.load("gate", k.b, k.t), k.load("up", k.b, k.t)
    k.pack([(k.b, k.fp("mulf", k.sigmoid(g, g), u))])
    k.finish()


def reduce_experts():
    k = Kernel("reduce_experts", 6, 256, x="16x6x256", weights=16, **packed(6))
    parts = [k.load("x", j, k.b, k.t) for j in range(16)]
    weights = [k.load("weights", j) for j in range(16)]
    result = k.const(0.0, "f32")
    for w, part in zip(weights, parts):
        result = k.fp("fmaf", w, part, result)
    k.pack([(k.b, result)])
    k.finish()


def index_pair():
    # Share a normalized index key across four projection rows in LDS.
    # Both matrices are independent until the following pool update.
    k = Kernel('ix_pair', 64, 128, src=128, norm=128, v=None, g=None, vy=None, gy=None)
    x, w = k.load('src', k.t), k.load('norm', k.t)
    y = k.fp('mulf', k.fp('mulf', x, k.inv_rms(k.squares([x]), 128)), w)
    k.shared('tmp', 128)
    k.store(y, 'tmp', k.t)
    k.barrier()
    k.emit_body()
    print(f'''  %off = index.constant 0 : offset
  %zero = index.constant 0 : index
  %tid = kernel.workitem.id<x> : index
  %wg = kernel.workgroup.id<x> : index
  %half = index.constant 32 : index
  %lower = index.cmp ult, %wg, %half : index
  %ix = index.rem %wg, %half : index
  scf.if %lower {{''')
    dense.fmv_body(128, 128, False, 128, '%ix', k.off, '%v', '%vy', shared=True)
    print('  } else {')
    dense.fmv_body(128, 128, False, 128, '%ix', k.off, '%g', '%gy', shared=True)
    print('  }')
    dense.end()


if __name__ == "__main__":
    mix()
    mix(keep_float=False)
    mix_post()
    mix_post(ffn=True)
    mix_post(project=True)
    mix_post(ffn=True, project=True)
    mix(head=True)
    mix(head=True, keep_float=False)
    rms(1024)
    index_pair()
    route()
    swiglu(13824)
    reduce_experts()
