"""Round-2 direct-load 2D wave-owned Q8 WMMA variants."""
import io, os, sys
import contextlib
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

with contextlib.redirect_stdout(io.StringIO()):
    from matrix import matmul as _mm


def _mm_lines(tag, w, x):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        prod = _mm(tag, w, x)
    return buf.getvalue().splitlines(), prod


def helpers():
    # The accumulator-tied form lets the compiler pair two multiply-adds.
    reg = "reg<amdgpu.vgpr x1>"
    return f"""low.func.def inline target<amdgpu.rdna3_5.core> @q8_mac(%acc: {reg}, %a: {reg}, %b: {reg}) -> ({reg}) asm {{
  %r = v_fmac_f32 %acc, %a, %b
  return %r
}}
"""


def emit(k, n, *, wm, wn, tm=32, ku=1, cluster=False, tag=""):
    b = k // 32
    tn = 32
    bm, bn = tn * wm, tm * wn
    nx, ny = 1024 // bn, n // bm
    assert wm * wn == 8 and 1024 % bn == 0 and n % bm == 0 and b % ku == 0 and tm in (16, 32)
    pitch = b if ((n == 9792 or n == 17984) and b == 96) or (n == 3072 and b in (256, 512)) else b + 1
    name = f"w2_{tag}_{k}_{n}"

    body = []
    p = body.append
    p("  %off = index.constant 0 : offset")
    p("  %c16 = index.constant 16 : index")
    p("  %schema = encoding.define #encoding.operand<element_format=i8, payload_elements=16, payload_registers=4> : encoding<schema>")
    p("  %zeros = vector.splati 0 : vector<8xi32>")
    p("  %init = vector.fragment<init> %zeros shape [%c16, %c16] : vector<8xi32>")
    p("  %zf = scalar.constant 0.0 : f32")
    p(f"  %wv = buffer.view %w[%off] : buffer -> view<{n//32}x{pitch}x32x32xi8>")
    p(f"  %sco = index.constant {n*pitch*32} : offset")
    p(f"  %wd = buffer.view %w[%sco] : buffer -> view<{n//32}x{pitch}x32xf16>")
    p(f"  %xv = buffer.view %x[%off] : buffer -> view<32x{b}x32x32xi8>")
    p(f"  %sv = buffer.view %dx[%off] : buffer -> view<32x{b}x2x2x8xf32>")
    p(f"  %yv = buffer.view %y[%off] : buffer -> view<1024x32768xf32>")

    p("  %tid = kernel.workitem.id<x> : index")
    p("  %gx = kernel.workgroup.id<x> : index")
    p("  %gy = kernel.workgroup.id<y> : index")
    if cluster and ny % 4 == 0:
        p("  %gy4 = index.rem %gy, %k4 : index")
        p("  %gyh = index.sub %gy, %gy4 : index")
        p("  %gord = index.madd %gy4, %knx, %gx : index")
        p("  %bx = index.div %gord, %k4 : index")
        p("  %gmod = index.rem %gord, %k4 : index")
        p("  %by = index.add %gyh, %gmod : index")
        for v in (4, nx):
            pass
    else:
        p("  %bx = index.add %gx, %k0 : index")
        p("  %by = index.add %gy, %k0 : index")
    p("  %wave = index.div %tid, %k32 : index")
    p("  %lane = index.rem %tid, %k32 : index")
    p("  %wrow = index.div %wave, %kwn : index")
    p("  %wcol = index.rem %wave, %kwn : index")
    p("  %parity = index.div %lane, %k16 : index")
    p("  %l0 = index.rem %lane, %k16 : index")
    p("  %l1 = index.add %l0, %k16 : index")
    # Wave token start in slab = bx*bn + wcol*tm -> 32-token tile index tt = tok_start/32 and sub-half s = (tok_start/16)%2
    p("  %tok_start = index.madd %bx, %kbn, %wcol : index") if False else None
    p("  %tok_a = index.mul %bx, %kbn : index")
    p("  %tok_b = index.madd %wcol, %ktm, %tok_a : index")
    p("  %tt = index.div %tok_b, %k32 : index")
    p("  %sub_half = index.rem %wcol, %k2 : index")  # for tm=16: token offset%32 is 0 or 16
    if tm == 32:
        p("  %sub0 = %l0_x : index".replace("%l0_x", "%l0") if False else "  %sub0 = index.add %l0, %k0 : index")
        p("  %sub1 = index.add %l0, %k16 : index")
    else:
        p("  %sub0 = index.madd %sub_half, %k16, %l0 : index")
    p("  %ct = index.madd %by, %kbm32, %wrow : index")
    p("  %tok0 = index.mul %tt, %k32 : index")

    mcount = tm // 16
    nacc = mcount * 8 * 2
    types = ", ".join("f32" for _ in range(nacc))
    ba = ", ".join(f"%lc{i} = %zf : f32" for i in range(nacc))
    lhs = ", ".join(f"%lr{i}" for i in range(nacc))
    p(f"  {lhs} = scf.for %k = [%k0 to %kb step %kku]({ba}) -> ({types}) {{")

    for u in range(ku):
        p(f"    %ku_{u} = index.add %k, %k{u} : index")
        for c in range(2):
            lp = "%l0" if c == 0 else "%l1"
            p(f"    %w_{u}_{c} = vector.load %wv[%ct, %ku_{u}, {lp}, 0] : view<{n//32}x{pitch}x32x32xi8> -> vector<32xi8>")
            p(f"    %h_{u}_{c} = view.load %wd[%ct, %ku_{u}, {lp}] : view<{n//32}x{pitch}x32xf16> -> f16")
            p(f"    %ws_{u}_{c} = scalar.extf %h_{u}_{c} : f16 to f32")
        for fm in range(mcount):
            lp = "%sub0" if (tm == 16 or fm == 0) else "%sub1"
            dxp = "%sub_half" if tm == 16 else f"%kc_{fm}"
            # %sv dim 2 is p (0 or 1): for tm=32 fm=0 -> 0, fm=1 -> 1; for tm=16 use %sub_half (index 0/1 -> constant index via select not allowed in view? view index accepts any index SSA!)
            p(f"    %x_{u}_{fm} = vector.load %xv[%tt, %ku_{u}, {lp}, 0] : view<32x{b}x32x32xi8> -> vector<32xi8>")
            p(f"    %dx_{u}_{fm} = vector.load %sv[%tt, %ku_{u}, {dxp}, %parity, 0] : view<32x{b}x2x2x8xf32> -> vector<8xf32>")
        for fm in range(mcount):
            for c in range(2):
                mlines, prod = _mm_lines(f"{fm}{c}u{u}", f"%w_{u}_{c}", f"%x_{u}_{fm}")
                for ln in mlines:
                    p("    " + ln.strip())
                # Issue the conversions, products and sums of a fragment in
                # turn: they pair better and need fewer registers.
                cells = [(fm * 2 + c) * 8 + i for i in range(8)]
                for i, slot in enumerate(cells):
                    p(f"    %dxe_{u}_{slot} = vector.extract %dx_{u}_{fm}[{i}] : vector<8xf32> -> f32")
                    p(f"    %di_{u}_{slot} = vector.extract {prod}[{i}] : vector<8xi32> -> i32")
                    p(f"    %df_{u}_{slot} = scalar.sitofp %di_{u}_{slot} : i32 to f32")
                p("    scf.schedule.fence")
                for slot in cells:
                    p(f"    %pr_{u}_{slot} = scalar.mulf %ws_{u}_{c}, %df_{u}_{slot} : f32")
                p("    scf.schedule.fence")
                for slot in cells:
                    prev = f"%lc{slot}" if u == 0 else f"%nu_{u-1}_{slot}"
                    p(f"    %nu_{u}_{slot} = low.invoke @q8_mac({prev}, %dxe_{u}_{slot}, %pr_{u}_{slot}) : (f32, f32, f32) -> (f32)")
    p(f"    scf.yield {', '.join(f'%nu_{ku-1}_{i}' for i in range(nacc))} : {types}")
    p("  }")

    for fm in range(mcount):
        for c in range(2):
            for e in range(8):
                slot = (fm * 2 + c) * 8 + e
                r_off = fm * 16 + 2 * e
                p(f"  %row_{slot} = index.add %tok0, %k_{r_off} : index")  # replaced below
                body[-1] = f"  %row_o_{slot} = index.add %k_{r_off}, %parity : index"
                p(f"  %row_{slot} = index.add %tok0, %row_o_{slot} : index")
                p(f"  %col_o_{slot} = index.add %k_{c*16}, %l0 : index")
                p(f"  %col_{slot} = index.add %ct32, %col_o_{slot} : index")  # %ct32 outside loop
                p(f"  view.store %lr{slot}, %yv[%row_{slot}, %col_{slot}] : f32, view<1024x32768xf32>")
    p("  kernel.return\n}")

    # Insert %ct32 before loop:
    txt = "\n".join(body)
    txt = txt.replace(f"  {lhs} = scf.for", f"  %ct32 = index.mul %ct, %k32 : index\n  {lhs} = scf.for")

    # Replace symbolic %kN and %kn etc. constants
    repl = {
        "kbm32": str(bm // 32), "kbn": str(bn), "ktm": str(tm), "knx": str(nx),
        "kwn": str(wn), "kku": str(ku), "kb": str(b),
        "0": "0", "1": "1", "2": "2", "4": "4", "16": "16", "32": "32",
    }
    def sub_sym(m):
        t = m.group(1)
        if t in repl:
            return "%kc_" + repl[t]
        if t.startswith("k_"):
            return "%kc_" + t[2:]
        if t.startswith("k") and t[1:].isdigit():
            return "%kc_" + t[1:]
        raise ValueError("unmapped constant %" + t)
    txt = re.sub(r"%(kbm32|kbn|ktm|knx|kwn|kku|kb|k_\d+|k\d+|k0|k1|k2|k4|k16|k32)\b", sub_sym, txt)
    refs = sorted({int(m.group(1)) for m in re.finditer(r"%kc_(\d+)\b", txt)} | {0, 1, 4, 16, 32})
    hdr = [
        f'kernel.def export("{name}") @{name}() {{',
        f"  %c_nx = index.constant {nx} : index",
        f"  %c_ny = index.constant {ny} : index",
        "  %c_one = index.constant 1 : index",
        "  %c_nt = index.constant 256 : index",
        "  kernel.launch.config workgroups(%c_nx, %c_ny, %c_one) workgroup_size(%c_nt, %c_one, %c_one) : index",
        '} launch(%w: buffer, %x: buffer, %dx: buffer, %y: buffer) {',
    ] + [f"  %kc_{v} = index.constant {v} : index" for v in refs]

    # Auto bounds assume on view index SSA vars:
    out, counter = [], 0
    for line in ("\n".join(hdr) + "\n" + txt).splitlines():
        if any(op in line for op in ("view.load ", "view.store ", "vector.load ", "vector.store ")) and "[" in line and "view<" in line:
            dims_s = line.split("view<", 1)[1].split(">", 1)[0].split("x")
            dims = [int(d) if d.isdigit() else None for d in dims_s]
            m = re.search(r"%[A-Za-z0-9_]+\[([^\]]*)\]", line)
            if m:
                args = [a.strip() for a in m.group(1).split(",")]
                new_args = []
                for i, a in enumerate(args):
                    if a.startswith("%kc_") or a in ("0",):
                        new_args.append(a)
                    else:
                        d = dims[i] if i < len(dims) else 1024
                        counter += 1
                        out.append(f"  %vb{counter} = index.assume {a} [range({a}, 0, {d-1})] : index")
                        new_args.append(f"%vb{counter}")
                line = line[:m.start(1)] + ", ".join(new_args) + line[m.end(1):]
        out.append(line)
    return "\n".join(out) + "\n"


def suite():
    for k, n in [(3072, 17984), (16384, 3072), (3072, 9792), (8192, 3072), (1024, 16384)]:
        # A: wm=1, wn=8, tm=32, no cluster (r1 winner for 3072)
        print(emit(k, n, wm=1, wn=8, tm=32, ku=1, cluster=False, tag="w18"))
        # B: wm=1, wn=8, tm=32, ku=2
        print(emit(k, n, wm=1, wn=8, tm=32, ku=2, cluster=False, tag="u18"))
        # C: wm=2, wn=4, tm=32, ku=2, no cluster
        print(emit(k, n, wm=2, wn=4, tm=32, ku=2, cluster=False, tag="u24"))
        # D: wm=2, wn=4, tm=32, ku=2, cluster
        print(emit(k, n, wm=2, wn=4, tm=32, ku=2, cluster=True, tag="c24"))
        # E: wm=1, wn=8, tm=16 (16 accs/lane), ku=2
        print(emit(k, n, wm=1, wn=8, tm=16, ku=2, cluster=False, tag="m16"))


if __name__ == "__main__":
    suite()
