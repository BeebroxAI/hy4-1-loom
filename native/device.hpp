#include <cstdlib>
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>
#include <fcntl.h>
// After the standard headers: HIP defines __noinline__ as a macro, which
// breaks the attribute of that name in GCC 16's <format>.
#include <hip/hip_runtime_api.h>

namespace native {
namespace fs = std::filesystem;
using Ptr = void*;
using std::string;
using std::to_string;
using Clock = std::chrono::steady_clock;

inline void require(bool test, const string& msg) {
    if (!test) throw std::runtime_error(msg);
}
inline void check(hipError_t e, const char* op) {
    if (e != hipSuccess) throw std::runtime_error(string(op) + ": " + hipGetErrorString(e));
}
inline void release(hipError_t e) {
    if (e != hipSuccess) std::cerr << hipGetErrorString(e) << '\n';
}

// All model arithmetic is compiled from Loom. HIP only owns device memory,
// copies, and submission. Build the two dispatch lists once per model.
struct Device {
    hipStream_t stream{};
    Ptr sampleScratch{};
    std::vector<hipModule_t> modules;
    std::vector<Ptr> allocations;
    std::map<string, hipFunction_t> symbols;
    explicit Device(const fs::path& path, bool vision = false) {
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
        auto load = [&](const string& unit) {
            hipModule_t m;
            check(hipModuleLoad(&m, (path / (unit + ".hsaco")).c_str()), unit.c_str());
            modules.push_back(m);
        };
        for (auto unit : {"dense", "experts", "engram", "indexer", "mla", "mix", "select", "batch", "dfly", "b6_moe", "b6_prefix"})
            load(unit);
        load("sample");
        if (const char* v2 = std::getenv("HY4_NATIVE_PREFILL_V2"); v2 && string(v2) != "0") load("prefill_v2");
        if (const char* head = std::getenv("HY4_NATIVE_DRAFT_VOCAB"); head && string(head) != "0") load("draft_head");
        if (vision) for (auto unit : {"vision_mm", "vision_attn", "vision_ops"}) load(unit);
    }
    Device(const Device&) = delete;
    ~Device() {
        release(hipStreamSynchronize(stream));
        for (Ptr p : allocations) release(hipFree(p));
        for (auto m : modules) release(hipModuleUnload(m));
        release(hipStreamDestroy(stream));
    }
    hipFunction_t resolve(const string& name) {
        auto& fn = symbols[name];
        if (!fn) {
            for (auto m : modules) {
                hipError_t rc = hipModuleGetFunction(&fn, m, name.c_str());
                if (rc == hipSuccess) break;
                fn = nullptr;
            }
            require(fn != nullptr, "missing Loom kernel: " + name);
        }
        return fn;
    }
    Ptr alloc(size_t bytes) {
        Ptr p;
        check(hipMalloc(&p, bytes), "device allocation");
        allocations.push_back(p);
        return p;
    }
    void finish() const { check(hipStreamSynchronize(stream), "device synchronization"); }
};

// Keep quantized weights resident in one slab per layer. Q8 projections
// separate codes from scales at upload, without expanding either one.
struct Tensor {
    string type;
    size_t off, bytes;
    int k, n = 1, heads = 1;
    Ptr data{};
    bool compact = false;
    char* scales{};
    int joinedRows{};
    bool palette = false;
};
// K-major panels shared by GEMV, multi-row verification and WMMA. Each
// staging read starts on a 32-channel boundary; scales follow code order.
inline size_t attentionBlock(size_t b, size_t groups) {
    return (b/(32*groups)*32 + b%32)*groups + b/32%groups;
}

struct Weights {
    std::map<string, Tensor> w;
    fs::path table;
    size_t tableOffset{};
    static constexpr int layers = 42;
    // IQ4 stays at 136 bytes per superblock. Each K group of a 16-channel
    // WMMA fragment is contiguous; the six scale headers use the same order.
    static constexpr size_t iqTile = 16 * 6 * 136;
    static void alignIQ4(char* dst, const char* src, size_t bytes) {
        require(bytes % iqTile == 0, "incomplete IQ4 tile");
        for (size_t i = 0; i < bytes; i += iqTile) {
            for (size_t j = 0; j < 96; ++j) {
                const size_t k = j % 6, channel = j / 6;
                const char* block = src + i + j*136;
                std::memcpy(dst + i + (16*k + channel)*8, block, 8);
                for (size_t g=0; g<8; ++g)
                    std::memcpy(dst + i + 768 + ((8*k+g)*16 + channel)*16, block + 8 + g*16, 16);
            }
        }
    }
    // Encode the scale plane only when every half bit pattern can be
    // represented. Outlier matrices use the original planar kernel.
    static bool encodeScales(char* dst, const std::vector<uint16_t>& scales) {
        std::array<uint16_t, 65536> index{};
        std::array<uint16_t, 1024> table{};
        unsigned used = 0;
        std::vector<uint32_t> words(scales.size()/3);
        for (size_t j = 0; j < scales.size(); ++j) {
            auto& id = index[scales[j]];
            if (!id) {
                if (used == table.size()) {
                    check(hipMemcpy(dst, scales.data(), scales.size()*2, hipMemcpyHostToDevice), "Q8 scales");
                    return false;
                }
                table[used++] = scales[j];
                id = used;
            }
            words[j/96*32 + j%32] |= uint32_t(id-1) << (10*(j/32%3));
        }
        check(hipMemcpy(dst, words.data(), words.size()*4, hipMemcpyHostToDevice), "Q8 indices");
        check(hipMemcpy(dst + words.size()*4, table.data(), sizeof(table), hipMemcpyHostToDevice), "Q8 table");
        return true;
    }
    Weights(Device& device, const fs::path& pack, int context, size_t draftGiB = 0) {
        std::ifstream config(pack / "hy4.txt");
        std::map<string, string> params;
        for (string l; std::getline(config, l); ) {
            auto space = l.find(' ');
            if (space != string::npos) params[l.substr(0, space)] = l.substr(space + 1);
        }
        require(params["arch"] == "hy_v4_flash" && params["n_layer"] == "42" && params["n_embd"] == "3072" &&
                params["n_expert_used"] == "16" && params["n_expert"] == "512" && params["n_vocab"] == "120832" &&
                params["n_swa"] == "512" && params["ix_top_k"] == "2048" && params["ix_kpool"] == "4" &&
                !params["model_dir"].empty(), "expected a HY4-Flash Maya-L pack");
        std::ifstream manifest(pack / "tensors.txt");
        std::map<int, fs::path> shards;
        std::array<std::vector<Tensor*>, layers + 1> groups;
        for (string l; std::getline(manifest, l); ) {
            std::istringstream row(l);
            string tag, name, fmt;
            int shard;
            row >> tag;
            if (tag == "file") {
                row >> shard >> name;
                shards[shard] = fs::path(params.at("model_dir")) / name;
                continue;
            }
            if (tag != "t") continue;
            size_t off, bytes;
            int k;
            require(bool(row >> name >> fmt >> shard >> off >> bytes >> k), "invalid tensor row");
            if (name == "per_layer_token_embd.weight") {
                require(fmt == "F8_E4M3" && k == 96, "bad lookup table");
                table = shards.at(shard);
                tableOffset = off;
            }
            if (shard != 0) continue;
            Tensor t{fmt, off, bytes, k};
            row >> t.n >> t.heads;
            // These F32 GEMVs have an exact high-half path. Check the
            // actual bits before selecting it; not all packs are BF16.
            t.compact = fmt == "F32" && t.heads == 1 &&
                ((k == 3072 && (t.n == 512 || t.n == 128 || t.n == 16)) ||
                 (k == 1024 && t.n == 2048));
            require(k > 0 && t.n > 0 && t.heads > 0 && t.k <= 120832 && t.n <= 120832 && t.heads <= 512,
                    "bad dimensions: " + name);
            const size_t count = size_t(k) * t.n * t.heads;
            size_t expected = fmt == "Q8_0" ? count / 32 * 34 : fmt == "F32" ? count * 4 :
                              fmt == "IQ4_XS" ? count / 256 * 136 : fmt == "Q5_K" ? count / 256 * 176 : 0;
            require(expected && bytes == expected && off % 4 == 0, "unsupported tensor: " + name);
            const unsigned il = name.starts_with("blk.") ? std::stoul(name.substr(4)) : layers;
            auto [it, ok] = w.emplace(name, t);
            require(ok && il <= layers, "invalid layer: " + name);
            groups.at(il).push_back(&it->second);
        }
        require(!table.empty(), "missing engram table");
        const auto& file = shards.at(0);
        const size_t size = fs::file_size(file);
        const size_t budget = size + 12ull * context * 1280 + ((1ull + draftGiB) << 30);
        size_t free, total;
        check(hipMemGetInfo(&free, &total), "GPU memory");
        std::ifstream mem("/proc/meminfo");
        string key, unit; size_t kb = 0;
        while (mem >> key >> kb >> unit && key != "MemAvailable:") {}
        size_t reserveGiB = 16;
        if (const char* e = std::getenv("HY4_SYS_RESERVE_GIB")) reserveGiB = size_t(std::stoul(e));
        require(free > budget && key == "MemAvailable:" && kb * 1024 > budget + (reserveGiB << 30),
                "insufficient GPU memory or system reserve");
        std::ifstream data(file, std::ios::binary);
        constexpr size_t block = 16 << 20;
        std::vector<char> staging(block), packed(block);
        for (size_t layer = 0; layer < groups.size(); ++layer) {
            auto& group = groups[layer];
            require(!group.empty(), "missing layer");
            size_t start = size, end = 0;
            for (auto t : group) {
                require(t->off <= size && t->bytes <= size - t->off, "truncated shard");
                start = std::min(start, t->off); end = std::max(end, t->off + t->bytes);
            }
            require(end - start <= (3ull << 30), "noncontiguous GGUF layer");
            size_t slab = 0;
            for (auto t : group) slab += (t->bytes + 255) & ~size_t{255};
            auto* p = static_cast<char*>(device.alloc(slab));
            // Scatter directly into joined code and scale planes. The two
            // FFN outputs use different inputs, like a two-head projection.
            auto join = [&](int width, std::initializer_list<std::pair<string,int>> parts) {
                string prefix = "blk." + to_string(layer) + ".";
                int rows = 0;
                for (auto& [name, n] : parts) rows += n;
                auto* scales = p + width * rows;
                int first = 0;
                for (auto& [name, n] : parts) {
                    auto& t = w.at(prefix + name + ".weight");
                    require(t.type == "Q8_0" && t.k == width && t.n == n && t.heads == 1, "invalid projection: " + name);
                    t.data = p + width * first;
                    t.scales = scales + (width/16) * first;
                    first += n;
                }
                p = scales + (width/16) * rows;
                w.at(prefix + parts.begin()->first + ".weight").joinedRows = rows;
            };
            char* attentionBegin = p;
            char* attentionEnd = p;
            if (layer < layers) {
                int heads = get("blk." + to_string(layer) + ".attn_k_b.weight").heads;
                require(heads == 32 || heads == 64, "invalid attention head count");
                join(3072, {{"attn_q_a",1024}, {"attn_kv_a_mqa",576}, {"attn_gate",heads*256}});
                attentionEnd = p;
                if (layer) {
                    join(3072, {{"ffn_gate_shexp",1536}, {"ffn_up_shexp",1536}, {"ffn_routed_down",1536}});
                    join(1536, {{"ffn_down_shexp",3072}, {"ffn_routed_up",3072}});
                }
            }
            // The vocabulary and shared FFN use three scale IDs per lane.
            // Joined attention uses one K-major layout for all batch sizes.
            struct Plane {
                Tensor& tensor;
                char* dst;
                std::vector<uint16_t> scales;
            };
            std::vector<Plane> planes;
            auto collect = [&](const string& name) {
                auto& t = w.at(name + ".weight");
                int rows = t.joinedRows ? t.joinedRows : t.n;
                require(t.k == 3072 && t.type == "Q8_0" && t.heads == 1 && rows >= 32, "invalid palette matrix");
                planes.push_back({t, t.scales, std::vector<uint16_t>(size_t(rows)*96)});
            };
            string prefix = "blk." + to_string(layer) + ".";
            if (layer==layers) collect("output");
            if (layer && layer < layers) collect(prefix + "ffn_gate_shexp");
            for (auto t : group) {
                if (!t->data) {
                    t->data = p;
                    p += (t->bytes + 255) & ~size_t{255};
                }
                auto* dst = static_cast<char*>(t->data);
                data.seekg(t->off);
                const bool split = t->type == "Q8_0" && t != &get("token_embd.weight");
                const bool direct = split && ((dst>=attentionBegin && dst<attentionEnd) ||
                                             t->k==8192 || t->k==16384);
                require(!direct || t->n%32==0, "incomplete Q8 attention panel");
                const size_t tile = direct ? size_t(t->k)*34 : 34;
                const bool iq4 = t->type == "IQ4_XS";
                const size_t unit = iq4 ? iqTile : split ? tile : 1;
                const size_t step = block / unit * unit;
                for (size_t i = 0; i < t->bytes; i += step) {
                    size_t n = std::min(step, t->bytes - i);
                    require(bool(data.read(staging.data(), n)), "GGUF read failed");
                    if (iq4) {
                        alignIQ4(packed.data(), staging.data(), n);
                        check(hipMemcpy(dst + i, packed.data(), n, hipMemcpyHostToDevice), "IQ4 transfer");
                        continue;
                    }
                    if (t->compact) {
                        require(n == t->bytes, "compact projection exceeds staging buffer");
                        for (size_t j = 0; j < n; j += 4) {
                            if (staging[j] || staging[j+1]) {
                                t->compact = false;
                                break;
                            }
                            std::memcpy(packed.data() + j/2, staging.data() + j + 2, 2);
                        }
                        if (t->compact) {
                            check(hipMemcpy(dst, packed.data(), n/2, hipMemcpyHostToDevice), "BF16 transfer");
                            continue;
                        }
                    }
                    if (!split) {
                        check(hipMemcpy(dst + i, staging.data(), n, hipMemcpyHostToDevice), "weight transfer");
                        continue;
                    }
                    // Each wave now reads two aligned 16-byte vectors per
                    // lane plus one contiguous cache line of half scales.
                    const size_t blocks = n / 34, first = i / 34;
                    char* codes = packed.data();
                    char* scales = codes + blocks * 32;
                    for (size_t b = 0; b < blocks; ++b) {
                        const size_t src = direct ? attentionBlock(b, t->k/32) : b;
                        std::memcpy(codes + b * 32, staging.data() + src * 34 + 2, 32);
                        std::memcpy(scales + b * 2, staging.data() + src * 34, 2);
                    }
                    check(hipMemcpy(dst + first * 32, codes, blocks * 32, hipMemcpyHostToDevice), "Q8 weights");
                    auto* scaleBase = t->scales ? t->scales : dst + t->bytes / 34 * 32;
                    bool collected = false;
                    for (auto& plane : planes) {
                        if (&plane.tensor == t && !plane.dst) plane.dst = scaleBase;
                        if (!plane.dst || scaleBase < plane.dst || scaleBase >= plane.dst + plane.scales.size()*2) continue;
                        auto at = (scaleBase - plane.dst)/2 + first;
                        std::memcpy(plane.scales.data()+at, scales, blocks*2);
                        collected = true;
                        break;
                    }
                    if (!collected) check(hipMemcpy(scaleBase + first * 2, scales, blocks * 2, hipMemcpyHostToDevice), "Q8 scales");
                }
            }
            for (auto& plane : planes) plane.tensor.palette = encodeScales(plane.dst, plane.scales);
        }
    }
    const Tensor& get(const string& name) const {
        auto it = w.find(name);
        if (it == w.end()) throw std::runtime_error("missing tensor: " + name);
        return it->second;
    }
};

enum class Size { Fixed, Chunks, Pools, Pools128, Pools2048 };
struct Dispatch {
    hipFunction_t fn;
    unsigned x, y, threads;
    Size extent;
    std::array<Ptr, 10> args{};
    string name;
    unsigned slot = 0, rows = 1;
    // Launched only while from <= pos < until.
    unsigned from = 0, until = ~0u;
    unsigned projectionK = 0, projectionN = 0, projectionHeads = 1;
    void launch(hipStream_t stream, unsigned pos, bool absolute = false) {
        if (!absolute) pos += slot;
        if (pos < from || pos >= until) return;
        unsigned gx = x, gy = y, gz = rows;
        if (extent == Size::Chunks) gx = std::min(x, (pos + rows + 31) / 32);
        // Pool tiles are the slow axis: every row scores a tile while it is cached.
        if (extent == Size::Pools) gx = rows, gy = ((pos + rows - 1) / 4 + 31) / 32, gz = 1;
        // 4-tile score kernel consumes 128 pool groups per workgroup.
        if (extent == Size::Pools128) gx = rows, gy = ((pos + rows - 1) / 4 + 127) / 128, gz = 1;
        // Index screening: 8 rows and 2,048 pools per workgroup.
        if (extent == Size::Pools2048) gx = (rows + 7) / 8, gy = ((pos + rows - 1) / 4 + 2047) / 2048, gz = 1;
        Ptr params[10];
        for (int i = 0; i < 10; ++i) params[i] = &args[i];
        check(hipModuleLaunchKernel(fn, gx, gy, gz, threads, 1, 1, 0, stream, params, nullptr), name.c_str());
    }
};
} // namespace native
