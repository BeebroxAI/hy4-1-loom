// Draft and verification windows of up to eight rows against the single-row kernels, and DFly2.1's
// correction kernels against the host. Run with the native module directory as argv[1], on an idle gfx1151.
#include "../native/device.hpp"
#include <random>

using namespace native;

int main(int argc, char** argv) try {
    require(argc == 2, "usage: native_rows MODULE_DIR");
    setenv("HY4_NATIVE_DRAFT_VOCAB", "1", 1);
    Device gpu(argv[1]);
    std::mt19937 rng(41);
    auto launch = [&](const string& name, unsigned x, unsigned threads, std::initializer_list<Ptr> args, unsigned y = 1, unsigned rows = 1) {
        Dispatch cmd{gpu.resolve(name), x, y, threads, Size::Fixed, {}, name};
        cmd.rows = rows;
        std::copy(args.begin(), args.end(), cmd.args.begin());
        cmd.launch(gpu.stream, 0);
    };
    auto up = [&](Ptr p, const auto& v) { check(hipMemcpy(p, v.data(), v.size()*sizeof(v[0]), hipMemcpyHostToDevice), "upload"); };
    auto down = [&](auto& v, Ptr p) { gpu.finish(); check(hipMemcpy(v.data(), p, v.size()*sizeof(v[0]), hipMemcpyDeviceToHost), "download"); };
    auto at = [](Ptr p, size_t bytes) -> Ptr { return static_cast<char*>(p)+bytes; };
    auto codes = [&](size_t n) { std::vector<int8_t> v(n); for (auto& x : v) x = int(rng()%255)-127; return v; };
    constexpr int limit = 8, stride = 32768, vocab = 120832;
    const auto inputs = codes(limit*stride);
    std::vector<float> scales(limit*1024);
    for (auto& s : scales) s = (1+rng()%1000)*1e-4f;
    Ptr q = gpu.alloc(inputs.size()), d = gpu.alloc(scales.size()*4);
    up(q, inputs); up(d, scales);
    Ptr weight = gpu.alloc(size_t(vocab)*3300), one = gpu.alloc(vocab*4), many = gpu.alloc(size_t(limit)*vocab*4);

    struct Shape { int k, n, h; bool palette; int from, to; };
    std::vector<Shape> shapes;
    for (auto [k, n] : {std::pair{1024,8192},{1024,16384},{1536,15360},{3072,4608},{3072,9792},{3072,13824},{3072,17984},{8192,3072},{13824,3072},{16384,3072}})
        shapes.push_back({k, n, 1, false, 2, 8});
    for (int h : {32, 64}) shapes.push_back({192, 512, h, false, 2, 8}), shapes.push_back({512, 256, h, false, 2, 8});
    shapes.push_back({1536, 3072, 2, false, 2, 8});
    shapes.push_back({3072, 4608, 1, true, 2, 8});
    shapes.push_back({3072, vocab, 1, true, 2, 8});
    for (auto [k, n] : {std::pair{3072,1024},{3072,576},{3072,8192},{3072,9216},{9216,3072}}) shapes.push_back({k, n, 1, false, 2, 7});
    shapes.push_back({3072, 49152, 1, true, 2, 7});
    int compared = 0;
    for (const auto& s : shapes) {
        const size_t total = size_t(s.n)*s.h, blocks = total*(s.k/32);
        up(weight, codes(blocks*32));
        auto halves = [&](size_t n) { std::vector<_Float16> v(n); for (auto& x : v) x = _Float16((1+rng()%2000)*1e-6f); return v; };
        if (s.palette) {
            std::vector<unsigned> words(total*32);
            for (auto& w : words) w = rng() & 0x3fffffff;
            up(at(weight, total*3072), words);
            up(at(weight, total*3200), halves(1024));
        } else up(at(weight, blocks*32), halves(blocks));
        const string shape = to_string(s.k)+"_"+to_string(s.n), heads = "heads_"+shape+"_"+to_string(s.h);
        const string single = s.palette ? "pal_qmv_"+shape : s.h > 1 ? heads : "qmv_"+shape;
        const bool thin = s.palette || (s.k == 3072 && s.n == 4608);
        const unsigned lanes = std::min(32u, std::bit_ceil(unsigned(s.k/32))), groups = total*lanes/128;
        std::vector<std::vector<float>> want(limit, std::vector<float>(total));
        for (int t = 0; t < s.to; ++t) {
            // Draft-only shapes have no single-row kernel: their two-row one is the reference.
            const bool pair = s.to == 7;
            if (pair && t == s.to-1) { launch("b2_"+single, groups, 128, {weight, at(q, (t-1)*stride), at(d, (t-1)*4096), many}); down(want[t], at(many, std::max<size_t>(total, stride)*4)); continue; }
            if (pair) launch("b2_"+single, groups, 128, {weight, at(q, t*stride), at(d, t*4096), many});
            else launch(single, thin ? total : groups, thin ? 32 : 128, {weight, at(q, t*stride), at(d, t*4096), one});
            down(want[t], pair ? many : one);
        }
        for (int width = s.from; width <= s.to; ++width) {
            launch("b"+to_string(width)+"_"+single, groups, 128, {weight, q, d, many});
            std::vector<float> got(total);
            for (int t = 0; t < width; ++t) {
                down(got, at(many, t*std::max<size_t>(total, stride)*4));
                require(!std::memcmp(got.data(), want[t].data(), total*4), "row differs: b"+to_string(width)+"_"+single+" row "+to_string(t));
            }
            ++compared;
        }
    }
    std::cout << "projection kernels equal to single rows: " << compared << std::endl;

    // Shared expert reads: the schedule, then every routed output.
    constexpr size_t expertBlocks = size_t(512)*1536*6;
    Ptr ids = gpu.alloc(limit*64), plan = gpu.alloc(limit*64), out = gpu.alloc(size_t(limit)*stride*4), ref = gpu.alloc(size_t(limit)*stride*4);
    for (const string fmt : {"iq4", "q5"}) {
        const size_t bytes = expertBlocks*(fmt == "iq4" ? 136 : 176);
        std::vector<uint8_t> raw(bytes);
        for (auto& b : raw) b = rng();
        for (size_t b = 0; b < expertBlocks; ++b) { _Float16 v = _Float16((1+rng()%900)*1e-6f), m = _Float16((rng()%900)*1e-6f);
            const size_t size = bytes/expertBlocks; std::memcpy(&raw[b*size], &v, 2); if (fmt == "q5") std::memcpy(&raw[b*size+2], &m, 2); }
        Ptr g = gpu.alloc(bytes), u = gpu.alloc(bytes);
        up(g, raw); std::rotate(raw.begin(), raw.begin()+bytes/2, raw.end()); up(u, raw);
        for (int range : {16, 24, 64, 512}) for (int width : {3, 6, 7, 8}) {
            std::vector<int> picks(limit*16), pool(512);
            for (int i = 0; i < 512; ++i) pool[i] = i;
            for (int t = 0; t < width; ++t) { std::shuffle(pool.begin(), pool.begin()+range, rng); std::copy_n(pool.begin(), 16, picks.begin()+t*16); }
            up(ids, picks);
            launch("b"+to_string(width)+"_expert_quad", width*16, 32, {ids, plan});
            std::vector<int> got(limit*16);
            down(got, plan);
            for (int j = 0; j < width*16; ++j) {
                int rank = 0;
                for (int i = 0; i < j; ++i) rank += picks[i] == picks[j];
                int want = rank%4 ? -1 : picks[j], shift = 9;
                for (int i = j+1; want >= 0 && i < width*16 && shift < 30; ++i) if (picks[i] == picks[j]) want |= i << shift, shift += 7;
                require(got[j] == want, "expert schedule differs at width "+to_string(width)+" job "+to_string(j));
            }
            for (bool gate : {true, false}) {
                const string name = string("expert_")+(gate ? "gate_" : "down_")+fmt;
                if (gate) { launch(name, 384, 64, {g, u, ids, q, d, ref}, 16, width); launch(name+"_quad", 384, 64, {g, u, plan, q, d, out}, 16, width); }
                else { launch(name, 384, 64, {g, ids, q, d, ref}, 16, width); launch(name+"_quad", 384, 64, {g, plan, q, d, out}, 16, width); }
                const size_t row = gate ? 3072 : 16*1536;
                std::vector<float> a(row), b(row);
                for (int t = 0; t < width; ++t) {
                    down(a, at(ref, size_t(t)*stride*4)); down(b, at(out, size_t(t)*stride*4));
                    require(!std::memcmp(a.data(), b.data(), row*4), "shared expert output differs: "+name+" width "+to_string(width));
                }
            }
        }
    }
    std::cout << "shared experts equal to single jobs at 3, 6, 7 and 8 rows" << std::endl;

    // DFly2.1: features, confidence, corrected winner and its token.
    std::uniform_real_distribution<float> unit(-1, 1);
    for (int trial = 0; trial < 12; ++trial) for (int rows : {49152, vocab}) {
        std::vector<float> low(128), hidden(3072), w(3200), gain{1+trial*0.05f}, bias{trial*0.1f-0.5f}, base(rows), prob(1), gotD(4);
        for (auto& x : low) x = trial == 1 ? 0 : unit(rng);
        for (auto& x : hidden) x = unit(rng);
        for (auto& x : w) x = unit(rng)*0.05f;
        for (auto& x : base) x = trial == 2 ? 1.0f : unit(rng)*4;
        const auto matrix = codes(size_t(rows)*128);
        std::vector<_Float16> factor(size_t(rows)*4);
        for (auto& x : factor) x = _Float16(rng()%2000*1e-6f);
        if (trial == 2) std::fill(factor.begin(), factor.end(), _Float16(0));
        Ptr pl = gpu.alloc(512), ph = gpu.alloc(3072*4), pw = gpu.alloc(3200*4), pg = gpu.alloc(4), pb = gpu.alloc(4), pp = gpu.alloc(4);
        up(pl, low); up(ph, hidden); up(pw, w); up(pg, gain); up(pb, bias); up(many, base);
        up(weight, matrix); up(at(weight, size_t(rows)*128), factor);
        Ptr qs = gpu.alloc(128), ds = gpu.alloc(16), best = gpu.alloc(236*4), slots = gpu.alloc(236*4), token = gpu.alloc(4), list = gpu.alloc((rows+1)*4);
        launch("d21_low", 1, 128, {pl, pg, ph, pw, pb, pp, qs, ds});
        std::vector<int8_t> gotQ(128);
        down(prob, pp); down(gotQ, qs); down(gotD, ds);
        double z = bias[0];
        for (int i = 0; i < 3072; ++i) z += double(hidden[i])*w[i];
        for (int i = 0; i < 128; ++i) z += double(low[i])*gain[0]*w[3072+i];
        require(std::abs(prob[0]-1/(1+std::exp(-z))) < 1e-5, "confidence differs");
        for (int b = 0; b < 4; ++b) {
            float peak = 0;
            for (int i = 0; i < 32; ++i) peak = std::max(peak, std::abs(low[b*32+i]*gain[0]));
            require(gotD[b] == peak/127.0f, "feature scale differs");
            for (int i = 0; i < 32; ++i) require(gotQ[b*32+i] == (peak ? int(std::nearbyint(low[b*32+i]*gain[0]/gotD[b])) : 0), "feature code differs");
        }
        launch("d21_tiles_"+to_string(rows), rows/512, 512, {weight, qs, ds, many, best, slots});
        float top = -1e30f; int winner = -1;
        for (int r = 0; r < rows; ++r) {
            float v = base[r];
            for (int b = 0; b < 4; ++b) {
                int sum = 0;
                for (int i = 0; i < 32; ++i) sum += int(matrix[size_t(r)*128+b*32+i])*gotQ[b*32+i];
                v = std::fma(gotD[b], float(factor[size_t(r)*4+b])*float(sum), v);
            }
            if (v > top) top = v, winner = r;
        }
        std::vector<int> ids21(rows+1), got(1);
        for (int r = 0; r < rows; ++r) ids21[r] = vocab-1-r;
        ids21[rows] = -1;
        up(list, ids21);
        if (rows == vocab) launch("head_pick", 1, 256, {best, slots, token});
        else launch("d21_pick", 1, 128, {best, slots, list, token});
        down(got, token);
        require(got[0] == (rows == vocab ? winner : ids21[winner]), "corrected winner differs, trial "+to_string(trial));
    }
    std::cout << "DFly2.1 correction equal to host, 49,152 and 120,832 rows" << std::endl;
    std::cout << "PASS" << std::endl;
} catch (const std::exception& e) {
    std::cerr << "native_rows: " << e.what() << '\n';
    return 1;
}
