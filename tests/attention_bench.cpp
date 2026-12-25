// Time the two prompt attention kernels at engine shapes and hash their output.
// Usage: attention_bench MODULE_DIR, on an idle gfx1151. Equal hashes mean equal bits.
#include "../native/device.hpp"
#include <numeric>

using namespace native;
int main(int argc, char** argv) try {
    require(argc == 2, "usage: attention_bench MODULE_DIR");
    Device gpu(argv[1]);
    constexpr unsigned rows = 512, pos = 8192, capacity = pos + rows, ring = 4608;
    constexpr unsigned stride = 32768, packet = 6464 / 4, nkeys = 2049, part = 32 * 65 * 514;
    unsigned seed = 41;
    auto sample = [&] {
        seed = seed * 1664525u + 1013904223u;
        return (int(seed >> 22) - 512) / 512.f;
    };
    auto fill = [&]<class T>(size_t n, T) {
        std::vector<T> v(n);
        for (auto& x : v) x = T(sample());
        Ptr p = gpu.alloc(n * sizeof(T));
        check(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice), "upload");
        return p;
    };
    Ptr query = fill(size_t(rows) * stride, 0.f), rope = fill(size_t(rows) * stride, 0.f), sinks = fill(64, 0.f);
    Ptr cache = fill(size_t(capacity) * 576, _Float16(0)), window = fill(size_t(ring) * 576, _Float16(0));
    std::vector<int> state(rows * packet), picks(rows * nkeys);
    for (unsigned z = 0; z < rows; ++z) {
        const unsigned p = pos + z;
        state[z * packet] = p;
        auto k = picks.begin() + z * nkeys;
        k[0] = 2045 + p % 4;
        std::iota(k + 1, k + 2045, 4 * (z * 31 % (p / 4 - 510)));
        std::iota(k + 2045, k + 1 + k[0], p - p % 4);
    }
    Ptr input = gpu.alloc(state.size() * 4), keys = gpu.alloc(picks.size() * 4);
    check(hipMemcpy(input, state.data(), state.size() * 4, hipMemcpyHostToDevice), "state");
    check(hipMemcpy(keys, picks.data(), picks.size() * 4, hipMemcpyHostToDevice), "keys");
    Ptr partial = gpu.alloc(size_t(4) * part * 4), q = gpu.alloc(rows * stride), d = gpu.alloc(rows * stride / 8);
    auto at = [](Ptr p, size_t bytes) { return static_cast<char*>(p) + bytes; };
    auto launch = [&](const char* name, unsigned x, unsigned y, unsigned z, unsigned threads, std::initializer_list<Ptr> args) {
        Dispatch cmd{gpu.resolve(name), x, y, threads, Size::Fixed, {}, name};
        cmd.rows = z;
        std::copy(args.begin(), args.end(), cmd.args.begin());
        cmd.launch(gpu.stream, 0);
    };
    auto hash = [&] {
        std::vector<unsigned char> v(rows * stride + rows * stride / 8);
        check(hipMemcpy(v.data(), q, rows * stride, hipMemcpyDeviceToHost), "codes");
        check(hipMemcpy(v.data() + rows * stride, d, rows * stride / 8, hipMemcpyDeviceToHost), "scales");
        uint64_t h = 1469598103934665603ull;
        for (auto c : v) h = (h ^ c) * 1099511628211ull;
        return h;
    };
    auto run = [&](const string& name, auto body) {
        check(hipMemsetAsync(q, 0, rows * stride, gpu.stream), "clear codes");
        check(hipMemsetAsync(d, 0, rows * stride / 8, gpu.stream), "clear scales");
        body();
        gpu.finish();
        std::vector<double> ms;
        for (int j = 0; j < 7; ++j) {
            const auto start = Clock::now();
            body();
            gpu.finish();
            ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        }
        std::sort(ms.begin(), ms.end());
        std::cout << name << " median_ms " << ms[3] << " min_ms " << ms[0] << " hash " << std::hex << hash() << std::dec << std::endl;
    };
    run("sliding", [&] { launch("batched_share2_64", 32, 1, rows, 512, {query, rope, window, input, keys, sinks, q, d}); });
    run("full", [&] {
        for (unsigned z = 0; z < rows; z += 4) {
            Ptr in = at(input, z * packet * 4), list = at(keys, z * nkeys * 4);
            launch("batched_quad_32", 64, 8, 4, 32, {at(query, size_t(z) * stride * 4), at(rope, size_t(z) * stride * 4),
                                                     cache, in, list, sinks, partial});
            launch("batched_combine_32", 32, 1, 4, 128, {partial, in, list, sinks, at(q, z * stride), at(d, z * stride / 8)});
        }
    });
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
