#pragma once
#include "device.hpp"
#include <bit>
#include <thread>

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

inline float expand(uint16_t bits) {
    return std::bit_cast<float>(uint32_t(bits) << 16);
}

inline bool quantize(const uint16_t* src, dfly::Plane dst, size_t index) {
    // Absolute BF16 bit patterns sort by magnitude, with Inf/NaN last.
    uint16_t peak = 0;
    for (int i = 0; i < 32; ++i) peak = std::max(peak, uint16_t(src[i] & 0x7fff));
    if (peak >= 0x7f80) return false;
    const float d = expand(peak) / 127.0f;
    dfly::Block out;
    out.scale = static_cast<_Float16>(d);
    if (!std::isfinite(float(out.scale))) return false;
    const float inv = out.scale == 0 ? 0.0f : 1.0f / d;
    for (int i = 0; i < 32; ++i) {
        // Vectorizable round-to-nearest, ties away from zero (GGUF Q8_0).
        const float x = expand(src[i]) * inv;
        const int whole = int(x);
        const float frac = x - whole;
        out.codes[i] = whole + (frac >= 0.5f) - (frac <= -0.5f);
    }
    dst.put(index, out);
    return true;
}

inline bool splitKV(const uint16_t* src, dfly::Plane keys, dfly::Plane values) {
    for (int h = 0; h < 32; ++h, src += (192 + 256) * 512) {
        for (int b = 0; b < 256 * 512 / 32; ++b) {
            if (!quantize(src + 192 * 512 + b * 32, values, h * 256 * 512 / 32 + b)) return false;
        }
        // Form each key group directly from BF16, not a dequantized row.
        for (int row = 0; row < 192; row += 32) {
            for (int col = 0; col < 512; col += 32) {
                uint16_t tile[32][32];
                for (int r = 0; r < 32; ++r)
                    for (int c = 0; c < 32; ++c) tile[c][r] = src[(row + r) * 512 + col + c];
                for (int c = 0; c < 32; ++c)
                    if (!quantize(tile[c], keys, ((h * 512 + col + c) * 192 + row) / 32)) return false;
            }
        }
    }
    return true;
}

inline bool packQ8(const uint16_t* src, dfly::Plane dst, bool attentionOutput) {
    // One 1 Mi-element slice per worker at full staging size. All writes
    // (including the scale plane) are partitioned by destination index.
    constexpr size_t slice = (1 << 20) / 32;
    const size_t count = (dst.blocks + slice - 1) / slice;
    std::array<bool, 8> valid{};
    auto convert = [&](size_t i) {
        const size_t end = std::min((i + 1) * slice, dst.blocks);
        for (size_t b = i * slice; b < end; ++b) {
            const size_t index = attentionOutput ? attentionBlock(b, 8192/32) : b;
            if (!quantize(src + index * 32, dst, b)) return;
        }
        valid[i] = true;
    };
    {
        std::array<std::jthread, 7> workers;
        for (size_t i = 1; i < count; ++i) workers[i - 1] = std::jthread(convert, i);
        convert(0);
    }
    return std::all_of(valid.begin(), valid.begin() + count, [](bool ok) { return ok; });
}
} // namespace dfly

// Read a drafter released as BF16 safetensors into planar Q8_0 and F32. Both
// files are laid out F32 then BF16, each sorted by name, without gaps.
inline void loadPinned(Weights& weights, Device& gpu, const fs::path& path, std::map<string, Tensor>& entries,
                       uint64_t headerBytes) {
    std::ifstream file(path, std::ios::binary);
    uint64_t header;
    require(bool(file.read(reinterpret_cast<char*>(&header), sizeof(header))) && header == headerBytes,
            "invalid draft safetensors header: " + path.string());

    // Pinned safetensors layout: F32 then BF16, each sorted by name. Check
    // every absolute offset (including same-shape swaps) before allocating.
    auto aligned = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    std::vector<std::map<string, Tensor>::value_type*> ordered;
    size_t end = sizeof(header) + header, slab = 0;
    for (const char* type : {"F32", "BF16"}) {
        for (auto& entry : entries) {
            auto& [name, t] = entry;
            if (t.type != type) continue;
            require(!t.off || t.off == end, "misplaced draft tensor: " + name);
            t.off = end;
            end += t.bytes;
            const size_t count = size_t(t.k) * t.n * t.heads;
            slab += aligned(t.type == "F32" || t.n == 1 ? count * 4 : count / 32 * 34);
            ordered.push_back(&entry);
        }
    }
    require(end == fs::file_size(path), "wrong draft safetensors size");
    file.seekg(sizeof(header) + header);
    auto* next = static_cast<char*>(gpu.alloc(slab));
    auto store = [&](const string& name, Tensor t) -> const Tensor& {
        t.data = next;
        if (t.type == "Q8_0") t.scales = next + t.bytes / 34 * 32;
        next += aligned(t.bytes);
        auto [it, ok] = weights.w.emplace(name, std::move(t));
        require(ok, "duplicate draft weight: " + name);
        return it->second;
    };

    // A multiple of 32 attention channels, or a full KV projection. Reuse
    // the packed buffer for the smaller F32 tensors and expanded vectors.
    constexpr size_t chunk = 4 * 256 * 8192;
    auto src = std::make_unique_for_overwrite<uint16_t[]>(chunk);
    auto floats = std::make_unique_for_overwrite<float[]>(chunk / 32 * 34 / sizeof(float));
    auto* packed = reinterpret_cast<char*>(floats.get());
    for (auto* entry : ordered) {
        const auto& [name, t] = *entry;
        auto read = [&](void* data, size_t bytes) {
            require(bool(file.read(static_cast<char*>(data), bytes)), "draft read failed: " + name);
        };
        const size_t count = size_t(t.k) * t.n * t.heads;
        if (t.type == "F32" || t.n == 1) {
            if (t.type == "F32") {
                read(floats.get(), t.bytes);
            } else {
                read(src.get(), t.bytes);
                for (size_t i = 0; i < count; ++i) floats[i] = dfly::expand(src[i]);
            }
            for (size_t i = 0; i < count; ++i)
                if (!std::isfinite(floats[i])) throw std::runtime_error("nonfinite draft tensor: " + name);
            const auto& dst = store(name, Tensor{"F32", t.off, count * 4, t.k, t.n});
            check(hipMemcpy(dst.data, floats.get(), dst.bytes, hipMemcpyHostToDevice), "draft F32 transfer");
            continue;
        }
        if (name.ends_with(".kv_b_proj.weight")) {
            constexpr size_t kb = 32 * 512 * 192 / 32, vb = 32 * 256 * 512 / 32;
            static_assert((kb + vb) * 32 <= chunk && kb * 34 % 256 == 0);
            read(src.get(), t.bytes);
            require(dfly::splitKV(src.get(), {packed, kb}, {packed + kb * 34, vb}), "invalid draft KV: " + name);
            const string prefix = name.substr(0, name.rfind("kv_b_proj.weight"));
            const auto& keys = store(prefix + "k_b.weight", Tensor{"Q8_0", t.off, kb * 34, 192, 512, 32});
            store(prefix + "v_b.weight", Tensor{"Q8_0", t.off + 192 * 512 * 2, vb * 34, 512, 256, 32});
            check(hipMemcpy(keys.data, packed, (kb + vb) * 34, hipMemcpyHostToDevice), "draft KV transfer");
            continue;
        }
        const auto& dst = store(name, Tensor{"Q8_0", t.off, count / 32 * 34, t.k, t.n, t.heads});
        for (size_t i = 0; i < count; i += chunk) {
            const size_t n = std::min(chunk, count - i);
            read(src.get(), n * 2);
            require(dfly::packQ8(src.get(), {packed, n / 32}, t.k == 8192), "invalid draft Q8 input: " + name);
            check(hipMemcpy(static_cast<char*>(dst.data) + i, packed, n, hipMemcpyHostToDevice), "draft Q8 codes");
            check(hipMemcpy(dst.scales + i / 16, packed + n, n / 16, hipMemcpyHostToDevice), "draft Q8 scales");
        }
    }
}

inline void loadB6(Weights& weights, Device& gpu, const fs::path& pack) {
    std::ifstream config(pack / "hy4.txt");
    require(bool(config), "cannot open B6 hy4.txt");
    std::map<string, string> params;
    for (string line; std::getline(config, line); ) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto space = line.find(' ');
        require(space != string::npos && params.emplace(line.substr(0, space), line.substr(space + 1)).second,
                "invalid B6 metadata: " + line);
    }
    const fs::path dir = params["model_dir"];
    params.erase("model_dir");
    require(config.eof() && !dir.empty() && params == std::map<string, string>{
        {"arch", "hy4_angelspec_draft"}, {"source", "AngelSlim/Hy4-flash-DFly2-B6"},
        {"revision", "91d837cf0f63738415139af749ae3e6b5dc7f3b6"},
        {"sha256", "a855de92d19165af9ac4acef3b67302b9d9307c764edb9bf675ba3860e6beb84"},
        {"n_embd", "3072"}, {"n_vocab", "120832"}, {"dfly_layers", "3"}, {"dfly_heads", "32"},
        {"dfly_targets", "33,37,41"}, {"dfly_mask", "120009"}, {"dfly_tokens", "5"},
        {"n_expert", "128"}, {"n_expert_used", "3"}, {"n_ff_exp", "1536"}, {"n_expert_shared", "1"},
        {"n_expert_latent", "1536"}, {"ix_top_k", "2048"}, {"q_lora", "1024"}, {"kv_lora", "512"},
        {"rope_dim", "64"}, {"rope_base", "10000000.0"}, {"eos", "120025"}
    }, "expected the AngelSlim HY4-Flash DFly2-B6 pack");

    std::map<string, Tensor> entries;
    auto expect = [&](const string& name, const string& type, int k, int n = 1, int heads = 1) {
        const size_t bytes = size_t(k) * n * heads * (type == "F32" ? 4 : 2);
        entries.emplace("model." + name, Tensor{type, 0, bytes, k, n, heads});
    };
    auto attention = [&](const string& a) {
        expect(a + "kv_a_layernorm.weight", "BF16", 512);
        expect(a + "kv_b_proj.weight", "BF16", 512, 32 * (192 + 256));
        expect(a + "learnable_sink_param", "F32", 32);
        expect(a + "o_proj.weight", "BF16", 8192, 3072);
        expect(a + "q_a_layernorm.weight", "BF16", 1024);
        expect(a + "q_b_proj.weight", "BF16", 1024, 8192);
    };
    for (int i = 0; i < 3; ++i) {
        const string p = "layers." + to_string(i) + ".", a = p + "self_attn.", m = p + "mlp.";
        expect(p + "input_layernorm.weight", "BF16", 3072);
        expect(p + "post_attention_layernorm.weight", "BF16", 3072);
        attention(a);
        expect(a + "kv_a_proj_with_mqa.weight", "BF16", 3072, 576);
        expect(a + "linear_gate.weight", "BF16", 3072, 8192);
        expect(a + "post_proj_norm.weight", "BF16", 3072);
        expect(a + "q_a_proj.weight", "BF16", 3072, 1024);
        expect(m + "combine_output_norm.weight", "BF16", 3072);
        expect(m + "expert_bias", "F32", 128);
        expect(m + "experts.down_proj", "BF16", 1536, 1536, 128);
        expect(m + "experts.gate_up_proj", "BF16", 1536, 3072, 128);
        expect(m + "gate.weight", "F32", 3072, 128);
        expect(m + "routed_expert_down_proj.weight", "BF16", 3072, 1536);
        expect(m + "routed_expert_up_proj.weight", "BF16", 1536, 3072);
        expect(m + "shared_experts.down_proj.weight", "BF16", 1536, 3072);
        expect(m + "shared_experts.gate_proj.weight", "BF16", 3072, 1536);
        expect(m + "shared_experts.up_proj.weight", "BF16", 3072, 1536);
    }
    const string a = "hidden_correction.attention.";
    attention(a);
    expect(a + "block_gate.weight", "BF16", 6144, 32);
    expect(a + "block_gate_bias", "F32", 16, 32);
    expect(a + "block_rel_bias", "F32", 16, 32);
    expect(a + "block_sink", "F32", 32);
    expect(a + "kv_in.weight", "BF16", 6144, 576);
    expect(a + "q_in.weight", "BF16", 6144, 1024);
    expect("hidden_correction.down_proj.weight", "BF16", 3072, 3072);
    expect("hidden_correction.embed_norm.weight", "BF16", 3072);
    expect("hidden_correction.gate_proj.weight", "BF16", 6144, 3072);
    expect("hidden_correction.hidden_norm.weight", "BF16", 3072);
    expect("hidden_correction.up_proj.weight", "BF16", 6144, 3072);
    expect("mtp_fusion.eh_proj.weight", "BF16", 6144, 3072);
    expect("mtp_fusion.enorm.weight", "BF16", 3072);
    expect("mtp_fusion.gate", "BF16", 3072);
    expect("mtp_fusion.hnorm.weight", "BF16", 3072);
    expect("norm.weight", "BF16", 3072);

    std::ifstream manifest(pack / "tensors.txt");
    require(bool(manifest), "cannot open B6 tensors.txt");
    bool haveFile = false;
    for (string line; std::getline(manifest, line); ) {
        std::istringstream row(line);
        string tag, name, fmt;
        int shard;
        row >> tag;
        if (tag == "file") {
            require(!haveFile && bool(row >> shard >> name) && shard == 0 && name == "model.safetensors" &&
                    (row >> std::ws).eof(), "invalid B6 shard");
            haveFile = true;
            continue;
        }
        require(tag == "t" && bool(row >> name) && entries.contains(name), "invalid B6 row: " + line);
        auto& t = entries.at(name);
        int k, n = 1, heads = 1;
        size_t bytes;
        require(!t.off && bool(row >> fmt >> shard >> t.off >> bytes >> k) &&
                (t.n == 1 || bool(row >> n)) && (t.heads == 1 || bool(row >> heads)) && (row >> std::ws).eof() &&
                fmt == t.type && shard == 0 && t.off && bytes == t.bytes && k == t.k && n == t.n && heads == t.heads,
                "invalid or duplicate B6 tensor: " + name);
    }
    require(manifest.eof() && haveFile, "missing or unreadable B6 manifest");
    loadPinned(weights, gpu, dir / "model.safetensors", entries, 10368);
}

// Tencent's DFly2.1 shard of Hy4.1-flash (model-00132-of-00132.safetensors).
inline void loadDFly21(Weights& weights, Device& gpu, const fs::path& pack) {
    std::map<string, Tensor> entries;
    auto expect = [&](const string& name, int k, int n = 1) {
        entries.emplace("model.dfly_layers." + name, Tensor{"BF16", 0, size_t(k) * n * 2, k, n});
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
    expect("confidence_head.proj.bias", 1);
    expect("confidence_head.proj.weight", 3200);
    const string c = "logit_correction.";
    expect(c + "down_proj.weight", 3072, 128);
    expect(c + "embed_norm.weight", 3072);
    expect(c + "gate_proj.weight", 6144, 3072);
    expect(c + "hidden_norm.weight", 3072);
    expect(c + "out_proj.weight", 128, 120832);
    expect(c + "slot_scale", 7);
    expect(c + "up_proj.weight", 6144, 3072);
    expect("mtp_fusion.eh_proj.weight", 6144, 3072);
    expect("mtp_fusion.enorm.weight", 3072);
    expect("mtp_fusion.gate", 3072);
    expect("mtp_fusion.gate1", 3072);
    expect("mtp_fusion.gate2", 3072);
    expect("mtp_fusion.hnorm.weight", 3072);
    loadPinned(weights, gpu, pack / "model.safetensors", entries, 11056);
}
} // namespace native
