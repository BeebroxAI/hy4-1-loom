#pragma once
#include "device.hpp"

namespace native {
namespace dfly {
struct Block {
    _Float16 scale;
    int8_t codes[32];
};
static_assert(sizeof(Block) == 34);

struct Plane {
    char* data;
    size_t blocks;
    void put(size_t index, const Block& block) const {
        std::memcpy(data + index * 32, block.codes, 32);
        std::memcpy(data + blocks * 32 + index * 2, &block.scale, 2);
    }
};

// Each head stores 192 key rows followed by 256 value rows. Only keys
// change quantization groups: transpose one 32x32 tile at a time.
inline void splitKV(const Block* src, Plane keys, Plane values) {
    constexpr int stride = 512 / 32;
    for (int h = 0; h < 32; ++h, src += (192 + 256) * stride) {
        for (int b = 0; b < 256 * stride; ++b)
            values.put(h * 256 * stride + b, src[192 * stride + b]);
        for (int row = 0; row < 192; row += 32) {
            for (int col = 0; col < 512; col += 32) {
                float tile[32][32];
                for (int r = 0; r < 32; ++r) {
                    const auto& block = src[(row + r) * stride + col / 32];
                    const float scale = block.scale;
                    for (int c = 0; c < 32; ++c) tile[c][r] = scale * block.codes[c];
                }
                for (int c = 0; c < 32; ++c) {
                    float peak = 0;
                    for (float x : tile[c]) peak = std::max(peak, std::fabs(x));
                    // Maya rounds the stored scale to half, but computes
                    // the codes with the reciprocal of the full F32 scale.
                    const float d = peak / 127.0f, inv = d ? 1.0f / d : 0.0f;
                    Block out;
                    out.scale = static_cast<_Float16>(d);
                    for (int r = 0; r < 32; ++r) out.codes[r] = std::lround(tile[c][r] * inv);
                    keys.put(((h * 512 + col + c) * 192 + row) / 32, out);
                }
            }
        }
    }
}
} // namespace dfly

inline void loadDraft(Weights& weights, Device& gpu, const fs::path& pack) {
    std::ifstream config(pack / "hy4.txt");
    std::map<string, string> params;
    for (string line; std::getline(config, line); ) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto space = line.find(' ');
        if (space != string::npos) params[line.substr(0, space)] = line.substr(space + 1);
    }
    require(params["dfly_layers"] == "5" && params["dfly_heads"] == "32" && params["dfly_ff"] == "9216" &&
            params["dfly_mask"] == "120009" && params["dfly_targets"] == "25,29,33,37,41" &&
            !params["model_dir"].empty(), "expected a HY4-Flash DFly2 pack");

    const string top = "model.dfly_layers.";
    struct Entry { Tensor tensor; std::ifstream* file{}; };
    std::map<string, Entry> entries;
    auto expect = [&](const string& name, int k, int n = 1) {
        const size_t count = size_t(k) * n;
        entries.emplace(top + name, Entry{Tensor{n == 1 ? "F32" : "Q8_0", 0,
                                                 n == 1 ? count * 4 : count / 32 * 34, k, n}});
    };
    for (int i = 0; i < 5; ++i) {
        const string p = to_string(i) + ".", a = p + "self_attn.";
        expect(p + "input_layernorm.weight", 3072);
        expect(p + "post_attention_layernorm.weight", 3072);
        expect(p + "mlp.down_proj.weight", 9216, 3072);
        expect(p + "mlp.gate_proj.weight", 3072, 9216);
        expect(p + "mlp.up_proj.weight", 3072, 9216);
        expect(a + "kv_a_layernorm.weight", 512);
        expect(a + "kv_a_proj_with_mqa.weight", 3072, 576);
        expect(a + "kv_b_proj.weight", 512, 32 * (192 + 256));
        expect(a + "learnable_sink_param", 32);
        expect(a + "linear_gate.weight", 3072, 8192);
        expect(a + "o_proj.weight", 8192, 3072);
        expect(a + "post_proj_norm.weight", 3072);
        expect(a + "q_a_layernorm.weight", 1024);
        expect(a + "q_a_proj.weight", 3072, 1024);
        expect(a + "q_b_proj.weight", 1024, 8192);
    }
    expect("final_norm.weight", 3072);
    expect("hidden_correction.down_proj.weight", 3072, 3072);
    expect("hidden_correction.embed_norm.weight", 3072);
    expect("hidden_correction.gate_proj.weight", 6144, 3072);
    expect("hidden_correction.hidden_norm.weight", 3072);
    expect("hidden_correction.up_proj.weight", 6144, 3072);
    expect("mtp_fusion.eh_proj.weight", 6144, 3072);
    expect("mtp_fusion.enorm.weight", 3072);
    expect("mtp_fusion.gate", 3072);
    expect("mtp_fusion.hnorm.weight", 3072);
    expect("confidence_head.proj.bias", 1);
    expect("confidence_head.proj.weight", 3072);

    struct Shard { fs::path path; std::ifstream file; size_t size{}; };
    std::map<int, Shard> shards;
    std::ifstream manifest(pack / "tensors.txt");
    require(bool(manifest), "cannot open tensors.txt");
    for (string line; std::getline(manifest, line); ) {
        std::istringstream row(line);
        string tag, name, fmt;
        int shard;
        row >> tag;
        if (tag == "file") {
            require(bool(row >> shard >> name) && !shards.contains(shard), "invalid shard row");
            shards[shard].path = fs::path(params.at("model_dir")) / name;
            continue;
        }
        if (tag != "t" || !(row >> name) || !name.starts_with(top)) continue;
        auto it = entries.find(name);
        require(it != entries.end() && !it->second.file, "unknown or duplicate draft tensor: " + name);
        auto& t = it->second.tensor;
        size_t bytes;
        int k, n = 1;
        require(bool(row >> fmt >> shard >> t.off >> bytes >> k) && shards.contains(shard), "bad draft row: " + name);
        if (!(row >> std::ws).eof()) require(bool(row >> n), "bad draft shape: " + name);
        require((row >> std::ws).eof() && fmt == t.type && k == t.k && n == t.n && bytes == t.bytes && t.off % 4 == 0,
                "invalid draft tensor: " + name);
        auto& source = shards.at(shard);
        if (!source.file.is_open()) {
            source.file.open(source.path, std::ios::binary);
            require(bool(source.file), "cannot open draft shard: " + source.path.string());
            source.size = fs::file_size(source.path);
        }
        require(t.off <= source.size && bytes <= source.size - t.off, "truncated draft tensor: " + name);
        it->second.file = &source.file;
    }
    auto aligned = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    size_t slab = 0;
    for (const auto& [name, entry] : entries) {
        if (!entry.file && name.starts_with("model.dfly_layers.confidence_head.")) continue;
        require(entry.file, "missing draft tensor: " + name);
        slab += aligned(entry.tensor.bytes);
    }
    auto* next = static_cast<char*>(gpu.alloc(slab));
    auto store = [&](const string& name, Tensor t) {
        t.data = next;
        if (t.type == "Q8_0") t.scales = next + t.bytes / 34 * 32;
        require(weights.w.emplace(name, t).second, "duplicate weight: " + name);
        next += aligned(t.bytes);
    };

    // An integral number of output panels, also large enough for KV.
    constexpr size_t blocks = 4 * 256 * 8192 / 32;
    constexpr size_t chunk = blocks * sizeof(dfly::Block);
    auto src = std::make_unique_for_overwrite<dfly::Block[]>(blocks);
    auto packed = std::make_unique_for_overwrite<char[]>(chunk);
    for (auto& [name, entry] : entries) {
        if (!entry.file) continue;
        auto& t = entry.tensor;
        auto& file = *entry.file;
        file.seekg(t.off);
        auto* dst = next;
        if (name.ends_with(".self_attn.kv_b_proj.weight")) {
            require(bool(file.read(reinterpret_cast<char*>(src.get()), t.bytes)), "draft KV read failed");
            constexpr size_t kb = 32 * 512 * 192 / 32, vb = 32 * 256 * 512 / 32;
            static_assert((kb + vb) <= blocks && kb * 34 % 256 == 0);
            dfly::splitKV(src.get(), {packed.get(), kb}, {packed.get() + kb * 34, vb});
            const string a = name.substr(0, name.rfind('.') - string("kv_b_proj").size());
            store(a + "k_b.weight", Tensor{"Q8_0", t.off, kb * 34, 192, 512, 32});
            store(a + "v_b.weight", Tensor{"Q8_0", t.off + 192 * 512 / 32 * 34, vb * 34, 512, 256, 32});
            check(hipMemcpy(dst, packed.get(), t.bytes, hipMemcpyHostToDevice), "draft KV transfer");
            continue;
        }
        store(name, t);
        if (t.type == "F32") {
            require(bool(file.read(packed.get(), t.bytes)), "draft F32 read failed");
            check(hipMemcpy(dst, packed.get(), t.bytes, hipMemcpyHostToDevice), "draft F32 transfer");
            continue;
        }
        for (size_t i = 0; i < t.bytes; i += chunk) {
            const size_t bytes = std::min(chunk, t.bytes - i);
            require(bool(file.read(reinterpret_cast<char*>(src.get()), bytes)), "draft Q8 read failed");
            dfly::Plane plane{packed.get(), bytes / 34};
            for (size_t b = 0; b < plane.blocks; ++b) {
                const size_t index = t.k==8192 ? attentionBlock(b, 8192/32) : b;
                plane.put(b, src[index]);
            }
            check(hipMemcpy(dst + i / 34 * 32, plane.data, plane.blocks * 32, hipMemcpyHostToDevice), "draft Q8 codes");
            check(hipMemcpy(dst + t.bytes / 34 * 32 + i / 34 * 2, plane.data + plane.blocks * 32,
                            plane.blocks * 2, hipMemcpyHostToDevice), "draft Q8 scales");
        }
    }
}
} // namespace native
