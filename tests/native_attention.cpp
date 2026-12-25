// Run with the native module directory as argv[1], on an idle gfx1151.
#include "../native/device.hpp"
#include <cmath>
#include <numeric>

using namespace native;
int main(int argc, char** argv) try {
    require(argc == 2, "usage: native_attention MODULE_DIR");
    Device gpu(argv[1]);
    auto launch = [&](string name, unsigned x, unsigned y, unsigned rows, unsigned threads,
                      std::initializer_list<Ptr> args) {
        Dispatch cmd{gpu.resolve(name), x, y, threads, Size::Fixed, {}, name};
        cmd.rows = rows;
        std::copy(args.begin(), args.end(), cmd.args.begin());
        cmd.launch(gpu.stream, 0);
    };
    auto upload = [](Ptr p, const auto& v) {
        check(hipMemcpy(p, v.data(), v.size() * sizeof(v[0]), hipMemcpyHostToDevice), "upload");
    };
    auto download = [](Ptr p, auto& v) {
        check(hipMemcpy(v.data(), p, v.size() * sizeof(v[0]), hipMemcpyDeviceToHost), "download");
    };
    constexpr unsigned batch = 16, ring = 4608, stride = 32768, packet = 6464 / 4;
    constexpr unsigned part = 32 * 65 * 514, nkeys = 2049;
    // Distinct per-slot and per-head values, including the rotary dimensions.
    unsigned seed = 41;
    auto sample = [&] {
        seed = seed * 1664525u + 1013904223u;
        return (int(seed >> 22) - 512) / 512.f;
    };
    auto floats = [&](unsigned n) {
        std::vector<float> v(n);
        std::generate(v.begin(), v.end(), sample);
        Ptr p = gpu.alloc(n * 4);
        upload(p, v);
        return p;
    };
    Ptr query = floats(batch * stride), rope = floats(batch * stride), kv = floats(batch * stride);
    Ptr norm = floats(512), sinks = floats(64);
    std::vector<_Float16> initial((ring + batch) * 576);
    std::generate(initial.begin(), initial.end(), sample);
    Ptr cache = gpu.alloc(initial.size() * 2), partial = gpu.alloc(batch * part * 4);
    Ptr input = gpu.alloc(batch * packet * 4), keys = gpu.alloc(batch * nkeys * 4);
    Ptr q = gpu.alloc(batch * stride), d = gpu.alloc(batch * stride / 8);
    Ptr values = gpu.alloc(512*ring*2), tmp = gpu.alloc(batch*stride*4);
    std::vector<int> state(batch * packet), picks(batch * nkeys);
    std::vector<int8_t> expected(batch * stride), actual(batch * stride);
    std::vector<float> expectedD(batch * stride / 32), actualD(batch * stride / 32);

    // Exercise a new chunk, SWA saturation, both halves of the full max
    // reduction, sparse tails of 1..4 keys, and a physical ring wrap.
    struct Tile { unsigned pos, width; };
    for (unsigned h : {32u, 64u}) for (auto [pos, width] : {
            Tile{128, 2}, Tile{157, 6}, Tile{159, 2}, Tile{479, 4}, Tile{509, 8}, Tile{510, 2}, Tile{1022, 5},
            Tile{2015, 3}, Tile{2045, 8}, Tile{152, batch}, Tile{360, batch}, Tile{ring - 3, batch}}) {
        const string suffix = "_" + to_string(h);
        const string where = suffix + " at " + to_string(pos) + " width " + to_string(width);
        for (unsigned z = 0; z < width; ++z) {
            unsigned p = pos + z;
            state[z * packet] = p;
            auto k = picks.begin() + z * nkeys;
            if (p < 2048) {
                k[0] = p + 1;
                std::iota(k + 1, k + 1 + k[0], 0);
            } else {
                // 511 selected groups followed by the causal suffix.
                k[0] = 2045 + p % 4;
                std::iota(k + 1, k + 2045, 4 * (z * 31 % (p / 4 - 510)));
                std::iota(k + 2045, k + 1 + k[0], p - p % 4);
            }
        }
        upload(input, state);
        upload(keys, picks);
        for (string variant : {"serial","attend",h==32 ? "pair" : "flash","twin","quad","share2","matrix"}) {
            if (variant=="share2" && h!=64) continue;
            if (variant=="matrix" && h!=64) continue;
            if (variant=="quad" && h!=32) continue;
            if (variant=="twin" && (h!=64 || width%2)) continue;
            const bool tiled = variant!="serial";
            upload(cache, initial);
            // A stale or extra chunk must not contribute, and padding in
            // shorter output rows and inactive slots must stay untouched.
            check(hipMemsetAsync(partial, 0xff, batch * part * 4, gpu.stream), "poison partials");
            check(hipMemsetAsync(q, 0x80, batch * stride, gpu.stream), "poison codes");
            check(hipMemsetAsync(d, 0xff, batch * stride / 8, gpu.stream), "poison scales");
            const unsigned rows = tiled ? width : 1;
            const string prefix = tiled ? "batched_" : "";
            for (unsigned z = 0; z < width; z += rows) {
                auto row = [z](Ptr p, unsigned bytes) { return static_cast<char*>(p) + z * bytes; };
                Ptr packetRow = row(input, packet * 4), picked = row(keys, nkeys * 4);
                unsigned chunks = std::min(h == 32 ? 64u : 16u, (pos + z + rows + 31) / 32);
                launch("store" + suffix, 1, 1, rows, 256, {row(kv, stride * 4), norm, cache, packetRow});
                auto run = [&] {
                    if (variant=="matrix") {
                        launch("batched_values_64",rows+511,1,1,512,{packetRow,cache,values});
                        launch("batched_matrix_64",4,1,rows,512,{query,rope,cache,packetRow,values,sinks,tmp});
                        launch("pack_32768",256,1,rows,128,{tmp,q,d});
                        return;
                    }
                    if (variant=="flash" || variant=="twin" || variant=="share2") {
                        launch("batched_"+variant+"_64",variant=="share2" ? h/2 : h,1,variant=="twin" ? rows/2 : rows,512,{row(query,stride*4),row(rope,stride*4),cache,
                            packetRow,picked,sinks,row(q,stride),row(d,stride/8)});
                        return;
                    }
                    unsigned span = variant=="quad" ? 4 : variant=="pair" ? 2 : 1;
                    launch(prefix + (tiled ? variant : "attend") + suffix, chunks, h/span, rows, 32,
                           {row(query, stride * 4), row(rope, stride * 4), cache, packetRow, picked, sinks, partial});
                    launch(prefix + "combine" + suffix, h, 1, rows, 128,
                           {partial, packetRow, picked, sinks, row(q, stride), row(d, stride / 8)});
                };
                run();
                if (tiled && width==batch) {
                    gpu.finish(); auto start=Clock::now();
                    for (int j=0; j<16; ++j) run();
                    gpu.finish();
                    std::cout << "MLA " << h << " " << variant << " "
                              << std::chrono::duration<double,std::micro>(Clock::now()-start).count()/16 << " us" << std::endl;
                }
            }
            gpu.finish();
            download(q, tiled ? actual : expected);
            download(d, tiled ? actualD : expectedD);
            if (variant=="matrix") {
                double sq=0, energy=0;
                for (unsigned i=0;i<width*stride;++i) {
                    double ref = expected[i]*expectedD[i/32];
                    double diff = actual[i]*actualD[i/32]-ref;
                    sq += diff*diff;
                    energy += ref*ref;
                }
                double err = std::sqrt(sq/energy);
                std::cout << "SWA relative L2 " << pos << " " << width << " " << err << std::endl;
                require(err < .0005, "compensated matrix attention error"+where);
                require(std::equal(actual.begin()+width*stride,actual.end(),expected.begin()+width*stride),
                        "matrix overrun"+where);
            } else if (tiled) {
                require(actual == expected, variant+" attention codes differ" + where);
                require(!std::memcmp(expectedD.data(), actualD.data(), actualD.size()*4), variant+" scales differ" + where);
            }
            if (h == 64 && pos + width > ring) {
                // Catch matching but wrong physical moduli in both paths.
                std::vector<_Float16> stored(initial.size());
                download(cache, stored);
                for (unsigned i = 0; i < ring; ++i) {
                    bool changed = std::memcmp(&initial[i * 576], &stored[i * 576], 576 * 2) != 0;
                    require(changed == ((i + ring - pos) % ring < width), "SWA write mismatch" + where);
                }
            }
        }
        for (unsigned z = 0; z < width; ++z) {
            auto start = actualD.begin() + z * stride / 32;
            require(std::all_of(start, start + h * 16, [](float x) { return std::isfinite(x); }),
                    "nonfinite attention scale" + where);
        }
    }
    std::cout << "GPU: batched MLA matches serial across chunk, selection and SWA boundaries\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
