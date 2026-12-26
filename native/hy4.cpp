#include "device.hpp"
#include "engram.hpp"
#include "dfly_weights.hpp"
#include "b6_weights.hpp"
#include "sampling.hpp"
#include "vision.hpp"
#include <bit>
#include <cstdlib>
#include <charconv>
#include <poll.h>
#include <sys/resource.h>
#include <span>

namespace native {
constexpr int vocab = 120832;
constexpr unsigned indexedLimit = 2048;
constexpr int denseDepth = 3, maxDraft = 5, eos = 120025;
struct Layer { Ptr cache{}, ring{}, pooled{}, picks{}; };
constexpr int batch = Engram::batch;
static_assert(batch == 4096); // One complete SWA rewind span, excluding the live window.
constexpr unsigned attentionRows = 16;
constexpr std::array<unsigned, 26> prefillWidths{2, 3, 4, 5, 6, 8, 16, 32, 64, 96, 128, 192, 224, 256,
    320, 352, 384, 448, 480, 512, 640, 768, 896, 1024, 2048, batch};
struct Input {
    alignas(64) int pos;
    int token;
    int next;
    int start, source;
    float probability;
    alignas(64) std::array<unsigned char, (Engram::bytes + 63) / 64 * 64> rows[4];
};
static_assert(sizeof(Input) == 6464); // Z stride in mla.py

// The frontend serializes requests, but can send STOP before DONE. Keep
// incomplete lines and pipelined CLI commands (including QUIT) in order.
class Requests {
    string buffer;
    bool more() {
        char data[16384];
        ssize_t n;
        do n = read(STDIN_FILENO, data, sizeof data); while (n < 0 && errno == EINTR);
        if (n < 0) throw std::system_error(errno, std::generic_category());
        buffer.append(data, size_t(n));
        return n != 0;
    }
public:
    bool next(string& line) {
        size_t start = 0;
        for (;;) {
            size_t end = buffer.find('\n', start);
            if (end != string::npos) {
                line.assign(buffer, 0, end);
                buffer.erase(0, end + 1);
                return line != "QUIT";
            }
            start = buffer.size();
            if (!more()) return false;
        }
    }
    bool cancelled() {
        if (buffer.size() < 5) {
            pollfd fd{STDIN_FILENO, POLLIN, 0};
            if (poll(&fd, 1, 0) > 0) more();
        }
        if (!buffer.starts_with("STOP\n")) return false;
        buffer.erase(0, 5);
        return true;
    }
};

// Coherent UMA input: each hash slice has its own cache lines, so readers
// can fill later slices while the GPU consumes earlier ones.
struct Staging {
    Input* host{};
    Ptr device{};
    Staging() {
        check(hipHostMalloc(reinterpret_cast<Ptr*>(&host), batch * sizeof(Input), hipHostMallocMapped | hipHostMallocCoherent), "mapped input");
        check(hipHostGetDevicePointer(&device, host, 0), "input address");
    }
    ~Staging() { release(hipHostFree(host)); }
};

class Decoder {
    Device gpu;
    Weights weights;
    Staging staging;
    Engram eg;
    int capacity;
    Layer layers[Weights::layers];
    struct Plan {
        std::vector<Dispatch> ops;
        size_t rows[4]{}, head = 0;
    };
    struct Plans {
        Plan single, prefill[prefillWidths.size()];
        Plan verify[maxDraft];
    } shortContext, early, sparse;
    struct DraftPlan {
        Plan work;
        size_t feature, end[maxDraft];
    } draft[maxDraft];
    const bool dfly, b6;
    const int depth;
    unsigned lastSlot = 0;
    Plan* plan{};
    std::vector<int> history;
    // The full-attention layers retain all rows, but each SWA layer has a
    // bounded rewind window. Track even writes from rejected proposals.
    static constexpr unsigned ringRows = 4608, windowRows = 512;
    static_assert(batch + windowRows <= ringRows);
    // FP16 Q and probability fragments change reduction precision. Keep
    // the exact causal kernel unless explicitly requested for prefill.
    const bool matrixSwa = std::getenv("HY4_NATIVE_SWA_WMMA") &&
        std::string_view(std::getenv("HY4_NATIVE_SWA_WMMA")) == "1";
    const bool sparseFused = std::getenv("HY4_NATIVE_SPARSE_FUSED") && std::string(std::getenv("HY4_NATIVE_SPARSE_FUSED")) != "0";
    size_t written = 0;
    std::vector<uint8_t> imageKey;
    size_t imageStart = SIZE_MAX;
    // Only scratch and the input packet are token-relative. KV, pool state
    // and weights are shared. Strides match the tiled projection kernels.
    std::map<Ptr, size_t> strides;
    Ptr scratch(size_t bytes) {
        Ptr p = gpu.alloc(batch * bytes);
        strides.emplace(p, bytes);
        return p;
    }
    Ptr floats(size_t n) { return scratch(std::max<size_t>(32768, n) * sizeof(float)); }
    Ptr input = staging.device, x = floats(12288), residual = slice(x,12288);
    Ptr q = scratch(32768), d = scratch(1024 * sizeof(float));
    Ptr gate = floats(16384), up = floats(16384);
    Ptr slice(Ptr base, int offset) {
        Ptr ptr = static_cast<float*>(base) + offset;
        strides.emplace(ptr, strides.at(base));
        return ptr;
    }
    // Small independent tensors share a pitched allocation, not storage.
    // Preserve the kernels' 32K float row stride and vector alignment.
    Ptr packet = floats(32768);
    unsigned used = 0;
    Ptr field(unsigned n) {
        unsigned start = used;
        used += (n + 15) & ~15u;
        require(used <= 32768, "prefill scratch row overflow");
        return slice(packet, start);
    }
    Ptr post = field(4), hc = field(8);
    Ptr act = field(3072), delta = field(3072);
    // Two 512 MiB planes. Query is consumed by split before K writes
    // absorbed, which attention consumes before V writes up. QA retains
    // the independent attention gate until the FFN starts.
    Ptr query = up, qa = gate, kv = slice(qa, 1024), attGate = slice(qa, 1600), qr = field(1024);
    Ptr rope = field(4096), absorbed = up;
    // Attention intermediates are ~4 MiB/query. Recycle a small tile while
    // the layer's projections and routed FFN operate on the full prompt block.
    Ptr partial = gpu.alloc(attentionRows * 32 * 65 * 514 * sizeof(float));
    Ptr keys = scratch(2049 * sizeof(int)), sinksFreq = gpu.alloc(32 * sizeof(float));
    Ptr ixK = field(128), ixVal = field(128), ixGate = field(128);
    Ptr ixQ = field(2048), ixProj = field(16), scores = gpu.alloc(attentionRows * 262144 * sizeof(int));
    Ptr router = field(512), ids = scratch(16 * sizeof(int)), scales = field(16);
    // Per-expert routes and counts followed by 1024 task descriptors and a count.
    Ptr routes = gpu.alloc((512 * (batch + 1) + 1025) * sizeof(int));
    Ptr hidden = gate, down = up;
    Ptr latentQ = scratch(32768), latentD = scratch(4096);
    static constexpr size_t matrixBytes = 2048+(batch+512)*48*16*36;
    static constexpr unsigned projectionRows = 1024;
    Ptr matrixW = gpu.alloc(matrixBytes), matrixX = gpu.alloc(projectionRows*32768), matrixD = gpu.alloc(projectionRows*1024*4);
    Ptr shared = field(6144), routed = slice(shared, 3072);
    // Only verification needs simultaneous vocabulary rows. Cold prefill
    // computes one last-row distribution regardless of the input width.
    Ptr logits = gpu.alloc((maxDraft+1)*vocab*sizeof(float)), best = field(236);
    Ptr indices = gpu.alloc(236 * sizeof(int));
    // Every verification row returns its own winner in the coherent packet.
    Ptr result = static_cast<char*>(input) + offsetof(Input, next);
    string prefix;
    bool timing = std::getenv("HY4_NATIVE_TIMING") != nullptr;
    double waitMs = 0;
    // Per prompt under HY4_NATIVE_TIMING: host Engram staging and the wait
    // for the next tile's prefetch. "steps" also reports every prompt tile.
    double stageMs = 0, prefetchMs = 0, readMsStart = 0;
    const bool stepTiming = timing && std::string_view(std::getenv("HY4_NATIVE_TIMING")) == "steps";
    uint64_t hitStart{}, readStart{};
    unsigned drained = 0;
    long faults = 0;
    static long majorFaults() {
        rusage usage{};
        if (getrusage(RUSAGE_THREAD, &usage)) throw std::system_error(errno, std::generic_category());
        return usage.ru_majflt;
    }
    // HY4_NATIVE_PROFILE lists prefill, verify and decode (anything else
    // means decode). Each mode records one step per position threshold in
    // HY4_NATIVE_PROFILE_POS, so one process can profile several depths.
    const char* profile = std::getenv("HY4_NATIVE_PROFILE");
    std::vector<unsigned> profileAt = [] {
        std::vector<unsigned> at;
        const char* list = std::getenv("HY4_NATIVE_PROFILE_POS");
        for (std::istringstream in(list ? list : "0"); in.good();) {
            string item;
            std::getline(in, item, ',');
            if (!item.empty()) at.push_back(unsigned(std::stoul(item)));
        }
        std::sort(at.begin(), at.end());
        return at;
    }();
    size_t profileNext[3]{};

    void op(const string& name, unsigned groups, unsigned threads, std::initializer_list<Ptr> buffers,
            unsigned y = 1, Size extent = Size::Fixed) {
        Dispatch cmd{gpu.resolve(name), groups, y, threads, extent, {}, name};
        require(buffers.size() <= cmd.args.size(), "argument overflow");
        std::copy(buffers.begin(), buffers.end(), cmd.args.begin());
        plan->ops.emplace_back(std::move(cmd));
    }
    const Tensor& weight(const string& name) const { return weights.get(prefix + name + ".weight"); }
    Ptr f(const string& name, size_t count) const {
        const auto& t = weight(name);
        require(t.type == "F32" && t.bytes == count * 4, "bad F32: " + prefix + name);
        return t.data;
    }
    void mv(const string& name, int k, int n, Ptr out, int h = 1, bool latentInput = false) {
        const auto& t = weight(name);
        const bool validRows = t.joinedRows ? t.joinedRows == n*h : (t.n == n && t.heads == h);
        require(t.type == "Q8_0" && t.k == k && validRows, "bad Q8: " + prefix + name);
        string shape = to_string(k) + "_" + to_string(n);
        Ptr codes = latentInput ? latentQ : q, scalesIn = latentInput ? latentD : d;
        if (t.palette) op("pal_qmv_" + shape, n, 32, {t.data, codes, scalesIn, out});
        else if (k == 3072 && n == 4608) op("qmv_" + shape, n, 32, {t.data, codes, scalesIn, out});
        else if (h == 1) op("qmv_" + shape, n / 4, 128, {t.data, codes, scalesIn, out});
        else op("heads_" + shape + "_" + to_string(h), n * h / (k == 192 ? 16 : k == 512 ? 8 : 4),
                128, {t.data, codes, scalesIn, out});
        if (n != vocab) {
            plan->ops.back().projectionK = k;
            plan->ops.back().projectionN = n;
            plan->ops.back().projectionHeads = h;
        }
    }
    void linear(const string& name, int k, int n, Ptr src, Ptr out) {
        op(string(weight(name).compact ? "bfmv_" : "fmv_") + to_string(k) + "_" + to_string(n),
           n < 128 ? n : n / 4, n < 128 ? 256 : 128,
           {f(name, k * n), src, out});
    }
    void mix(const string& stage, Ptr src, bool keepFloat) {
        string base = "hc_" + stage;
        op(keepFloat ? "mix_pre" : "mix_packed", 1, 512,
           {src, hc, f(base + "_scale", 2), f(base + "_base", 8), f(stage + "_norm", 3072), act, post, q, d});
    }
    void inject(int i) {
        Ptr rows = static_cast<char*>(input) + offsetof(Input, rows) + (i / 10) * sizeof(staging.host->rows[0]);
        strides.emplace(rows, sizeof(Input));
        op("hy4_engram_rows", 16, 96, {rows, f("engram_lookup_norm", 1536), q, d});
        mv("engram_kv", 1536, 15360, up);
        op("hy4_engram_mix", 4, 512, {x, up, f("engram_kv_b", 15360), f("engram_gate", 12288),
            f("engram_pre_gamma", 3072), f("engram_hc_scale", 12288), rows});
    }
    void index(Layer& l, bool select) {
        op("ix_pair", 64, 128, {ixK, f("indexer.k_norm", 128), f("indexer_compressor_value", 128 * 128),
                               f("indexer_compressor_gate", 128 * 128), ixVal, ixGate});
        op("hy4_ix_pool", 1, 128, {input, ixVal, ixGate, f("indexer_compressor_ape", 512),
            f("indexer_compressor_norm", 128), sinksFreq, l.ring, l.pooled});
        if (!select) return;
        linear("indexer.attn_q_b", 1024, 2048, qr, ixQ);
        linear("indexer.proj", 3072, 16, act, ixProj);
        op("hy4_ix_rope", 4, 128, {input, ixQ, sinksFreq});
        op("hy4_ix_score", 1, 32, {input, ixQ, ixProj, l.pooled, scores}, 1, Size::Pools);
        op("hy4_ix_select", 1, 512, {input, scores, l.picks});
    }
    void attention(Layer& l, int h, bool select, bool fused, bool tiled) {
        mix("attn", x, l.pooled != nullptr);
        if (!tiled && l.pooled && weight("indexer.attn_k").compact) {
            op("ix_inputs", (9792 + 128)/4, 128,
               {weight("attn_q_a").data, q, d, qa, f("indexer.attn_k", 3072 * 128), act, ixK});
        } else {
            mv("attn_q_a", 3072, 1600 + h * 256, qa);
            if (l.pooled) linear("indexer.attn_k", 3072, 128, act, ixK);
        }
        const string suffix = "_" + to_string(h);
        Ptr qNorm = f("attn_q_a_norm", 1024), kvNorm = f("attn_kv_a_norm", 512);
        if (tiled) op("rms_1024", 1, 256, {qa, qNorm, qr, q, d});
        else op("prepare" + suffix, 2, 256, {qa, qNorm, qr, q, d, kv, kvNorm, l.cache, input});
        if (tiled) {
            mv("attn_q_b", 1024, h * 256, query);
            op("split" + suffix, h, 224, {query, q, d, rope, input});
        } else {
            op("project_q" + suffix, h * 8, 1024,
               {weight("attn_q_b").data, q, d, latentQ, latentD, rope, input});
        }
        mv("attn_k_b", 192, 512, absorbed, h, !tiled);
        if (tiled) op("store" + suffix, 1, 256, {kv, kvNorm, l.cache, input});
        if (l.pooled) index(l, select);
        Ptr sinks = f("attn_sinks", h);
        Ptr selected = select && l.pooled ? l.picks : keys;
        if (fused) {
            op("short" + suffix, h, 128, {absorbed, rope, l.cache, input, selected, sinks, q, d});
        } else {
            op("attend" + suffix, h == 32 ? 64 : 16, 32, {absorbed, rope, l.cache, input, selected, sinks, partial}, h, Size::Chunks);
            op("combine" + suffix, h, 128, {partial, input, selected, sinks, q, d});
        }
        if (tiled) {
            mv("attn_v_b", 512, 256, up, h);
            op("gate" + suffix, h, 256, {up, attGate, q, d});
        } else {
            op("project_v" + suffix, h * 4, 1024,
               {weight("attn_v_b").data, q, d, attGate, latentQ, latentD});
        }
        mv("attn_output", h * 256, 3072, delta, 1, !tiled);
        op("mix_post_hc", 8, 256, {x, delta, f("post_attention_norm", 3072), post, residual,
                                    f("hc_ffn_fn", 12288 * 8), hc});
    }
    static bool hasEngram(int i) { return i % 10 == 1 && i < 40; }
    void feedForward(int i, bool tiled) {
        mix("ffn", residual, i != 0);
        if (!i) {
            mv("ffn_gate", 3072, 13824, gate);
            mv("ffn_up", 3072, 13824, up);
            op("swiglu_13824", 54, 256, {gate, up, q, d});
            mv("ffn_down", 13824, 3072, delta);
            op("mix_post", 12, 256, {residual, delta, f("post_ffw_norm", 3072), post, x});
        } else {
            const auto& inputWeights = weight("ffn_gate_shexp");
            if (!tiled && weight("ffn_gate_inp").compact) {
                unsigned threads = inputWeights.palette ? 64 : 128;
                op(inputWeights.palette ? "pal_ffn_inputs" : "ffn_inputs", 5120 * 32 / threads, threads,
                   {inputWeights.data, q, d, gate, f("ffn_gate_inp", 3072 * 512), act, router});
            } else {
                mv("ffn_gate_shexp", 3072, 4608, gate);
                linear("ffn_gate_inp", 3072, 512, act, router);
            }
            const auto& bias = weights.get(prefix + "exp_probs_b.bias");
            require(bias.type == "F32" && bias.k == 512, "bad router bias");
            op("route_pack", 7, 512, {router, bias.data, ids, scales, gate, q, d, latentQ, latentD});
            const auto& g = weight("ffn_gate_exps");
            const auto& u = weight("ffn_up_exps");
            const auto& w = weight("ffn_down_exps");
            for (auto t : {&g, &u, &w}) require(t->type == g.type && t->n == 1536 && t->k == 1536 && t->heads == 512 &&
                (g.type == "IQ4_XS" || g.type == "Q5_K"), "unsupported expert layout");
            const string type = g.type == "IQ4_XS" ? "iq4" : "q5";
            op("expert_gate_" + type, 384, 64, {g.data, u.data, ids, latentQ, latentD, hidden}, 16);
            // Keep the shared activation in q,d until both outputs are
            // ready. The gate no longer needs latentQ/D after this point.
            op("pack_24576", 192, 128, {hidden, latentQ, latentD});
            op("expert_down_" + type, 384, 64, {w.data, ids, latentQ, latentD, down}, 16);
            op("reduce_experts", 6, 256, {down, scales, static_cast<char*>(q)+1536, static_cast<float*>(d)+48});
            mv("ffn_down_shexp", 1536, 3072, shared, 2);
            Ptr norm = f("post_ffw_norm", 3072);
            if (i + 1 < Weights::layers && !hasEngram(i + 1)) {
                const auto& next = weights.get("blk." + to_string(i+1) + ".hc_attn_fn.weight");
                require(next.type == "F32" && next.bytes == 12288 * 8 * sizeof(float), "invalid HC projection");
                op("mix_post_ffn_hc", 8, 256, {residual, routed, shared, norm, post, x, next.data, hc});
            } else {
                op("mix_post_ffn", 12, 256, {residual, routed, shared, norm, post, x});
            }
        }
    }
    void build(Plans& plans, bool select, bool fused) {
        Plan tiled;
        schedule(tiled, select, fused, true);
        for (size_t j = 0; j < prefillWidths.size(); ++j) {
            unsigned width = prefillWidths[j];
            if (!fused || width <= 128) tile(tiled, plans.prefill[j], width, false, fused, select);
        }
        for (int k = 1; k <= depth; ++k) tile(tiled, plans.verify[k-1], k+1, true);
        schedule(plans.single, select, fused, false);
    }
    void schedule(Plan& dest, bool select, bool fused, bool tiled) {
        plan = &dest;
        const auto& token = weight("token_embd");
        require(token.type == "Q8_0" && token.k == 3072 && token.n == vocab, "invalid embedding");
        op("embed", 24, 128, {token.data, input, x});
        if (!select) op("hy4_ix_dense", 8, 256, {input, keys});
        for (int i = 0; i < Weights::layers; ++i) {
            prefix = "blk." + to_string(i) + ".";
            int h = weight("attn_k_b").heads;
            Layer& l = layers[i];
            if (!l.cache) {
                l.cache = gpu.alloc(size_t(h == 32 ? capacity : ringRows) * 576 * 2);
                l.picks = dfly && i >= (b6 ? 33 : 25) && i%4 == 1 ? scratch(2049 * sizeof(int)) : keys;
                if (h == 32 && capacity > int(indexedLimit)) {
                    l.ring = gpu.alloc((ringRows / 4) * 3 * 256 * sizeof(float));
                    l.pooled = gpu.alloc(size_t((capacity + 127) / 128) * 32 * 128 * sizeof(float));
                }
            }
            if (hasEngram(i)) {
                dest.rows[i / 10] = dest.ops.size();
                inject(i);
            }
            // Engram changes x, so its HC logits cannot be projected in
            // the prior FFN's residual update. Layer zero starts at embed.
            if (!i || hasEngram(i)) linear("hc_attn_fn", 12288, 8, x, hc);
            attention(l, h, select, fused, tiled);
            feedForward(i, tiled);
        }
        prefix.clear();
        dest.head = dest.ops.size();
        linear("output_hc_fn", 12288, 4, x, hc);
        if (dfly) op("mix_feature", 1, 512, {x, hc, f("output_hc_scale", 1), f("output_hc_base", 4), f("output_norm", 3072), act, q, d});
        else op("mix_final", 1, 512, {x, hc, f("output_hc_scale", 1), f("output_hc_base", 4), f("output_norm", 3072), q, d});
        mv("output", 3072, vocab, logits);
        op("head_tiles", 236, 512, {logits, best, indices});
        op("head_pick", 1, 256, {best, indices, result});
    }
    Ptr row(Ptr buffer, unsigned slot) const {
        if (buffer == logits) return static_cast<float*>(logits) + (slot % (maxDraft+1))*vocab;
        return static_cast<char*>(buffer) + slot * strides.at(buffer);
    }
    void tile(const Plan& source, Plan& dest, unsigned width, bool verify = false,
              bool shortWindow = false, bool saturated = false) {
        const bool wide = width >= 32;
        auto emit = [&](size_t first, size_t end, unsigned slot, unsigned rows = 1) {
            for (size_t j = first; j < end; ++j) {
                Dispatch cmd = source.ops[j];
                if (rows > 1) {
                    cmd.name = cmd.name.starts_with("hy4_ix_") ? cmd.name + "_wide" : "batched_" + cmd.name;
                    if (wide && cmd.name == "batched_attend_32") {
                        cmd.name = "batched_quad_32";
                        cmd.y /= 4;
                    }
                    cmd.fn = gpu.resolve(cmd.name);
                    cmd.rows = rows;
                }
                cmd.slot = slot;
                for (auto& arg : cmd.args) {
                    if (arg == logits) { arg = row(logits, slot); continue; }
                    if (auto it = strides.find(arg); it != strides.end())
                        arg = static_cast<char*>(arg) + slot * it->second;
                }
                dest.ops.push_back(std::move(cmd));
            }
        };
        size_t first = 0;
        for (int section = 0; section <= 4 + int(verify); ++section) {
            const size_t end = section < 4 ? source.rows[section] : section == 4 ? source.head : source.ops.size();
            for (size_t i = first; i < end; ++i) {
                const auto& op = source.ops[i];
                const auto& name = op.name;
                // Pool writes are causal: scores read only the completed
                // quartets preceding the query. Score up to 16 rows a pass,
                // verification windows included, sharing one read of the pool.
                bool sparseIndex = name == "hy4_ix_rope";
                bool attention = name.starts_with("attend_");
                bool pool = wide && name == "hy4_ix_pool";
                bool denseKeys = wide && name == "hy4_ix_dense";
                bool gemv = name.starts_with("qmv_") || name.starts_with("heads_") || name.starts_with("pal_qmv_");
                bool independent = name.starts_with("fmv_") || name.starts_with("bfmv_") || name.starts_with("pack_") ||
                    name.starts_with("rms_") || name.starts_with("mix_") || name.starts_with("expert_") ||
                    name.starts_with("split_") || name.starts_with("gate_") ||
                    attention || name.starts_with("store_") || name == "ix_pair" || name.starts_with("short_") ||
                    name.starts_with("swiglu_") || name == "route_pack" || name == "reduce_experts";
                independent |= name.starts_with("hy4_engram_");
                if (!gemv && !independent && !pool && !denseKeys && !sparseIndex) continue;
                for (unsigned slot = 0; slot < width; ++slot) emit(first, i, slot);
                const unsigned k = op.projectionK, h = op.projectionHeads, n = op.projectionN*h;
                // Input and output attention panels need no layout pass.
                const bool direct = (k==3072 && (n==9792 || n==17984)) || k==8192 || k==16384;
                if (k && width >= (direct ? 32u : 96u)) {
                    require(k*h<=32768 && n*(k/32+1)*34 <= matrixBytes, "WMMA projection exceeds scratch");
                    const string pack = "wmma_pack_" + to_string(k*h);
                    const bool tail = width%128 && k*n > 32*1024*1024;
                    const string project = string(tail ? "wmma_tail_" : "wmma_") +
                        (h>1 ? name : "qmv_" + to_string(k) + "_" + to_string(n));
                    // The same panel is used by decode and verification.
                    Ptr packed = direct ? op.args[0] : matrixW;
                    if (!direct) {
                        const unsigned span = k==192 ? 2 : 8;
                        const string layout = "wmma_weights_" + name;
                        dest.ops.push_back({gpu.resolve(layout), k/(32*span), n/(256/span), 256, Size::Fixed,
                                            {op.args[0], matrixW}, layout});
                    }
                    // Reuse a single weight layout across all 1024-row slabs.
                    unsigned rows = std::min(width, projectionRows);
                    for (unsigned base=0; base<width; base+=rows) {
                        dest.ops.push_back({gpu.resolve(pack), k*h/256, rows/32, 256, Size::Fixed,
                                            {row(op.args[1],base), row(op.args[2],base), matrixX, matrixD}, pack});
                        dest.ops.push_back({gpu.resolve(project), n/32, rows/32, 256, Size::Fixed,
                                            {packed, matrixX, matrixD, row(op.args[3],base)}, project});
                    }
                    first = i+1;
                    continue;
                }
                if (sparseIndex) {
                    require(i+2 < end && source.ops[i+1].name == "hy4_ix_score" &&
                            source.ops[i+2].name == "hy4_ix_select", "incomplete sparse index");
                    for (unsigned base = 0; base < width; base += attentionRows)
                        emit(i, i+3, base, std::min(attentionRows, width-base));
                    i += 2;
                    first = i+1;
                    continue;
                }
                if (attention) {
                    require(i+1 < end && source.ops[i+1].name.starts_with("combine_"), "unpaired attention");
                    if (wide && name == "attend_64" && matrixSwa) {
                        dest.ops.push_back({gpu.resolve("batched_values_64"),width+511,1,512,Size::Fixed,
                                            {input,op.args[2],matrixW},"batched_values_64"});
                        dest.ops.push_back({gpu.resolve("batched_matrix_64"),4,1,512,Size::Fixed,
                                            {absorbed,rope,op.args[2],input,matrixW,op.args[5],query},"batched_matrix_64",0,width});
                        dest.ops.push_back({gpu.resolve("pack_32768"),256,1,128,Size::Fixed,
                                            {query,q,d},"pack_32768",0,width});
                    } else if (wide && name == "attend_64" && !shortWindow) {
                        // Parallel head reduction wins even during ramp-up
                        // on full 128-row tiles. Pair rows for short tails.
                        const bool heads = saturated || width>=128;
                        auto& cmd = dest.ops.emplace_back(op);
                        cmd.name = heads ? "batched_share2_64" : "batched_twin_64";
                        cmd.fn = gpu.resolve(cmd.name);
                        cmd.x = heads ? 32 : 64;
                        cmd.y = 1;
                        cmd.rows = heads ? width : width/2;
                        cmd.threads = 512;
                        cmd.extent = Size::Fixed;
                        cmd.args[6] = q;
                        cmd.args[7] = d;
                    } else if (wide && name == "attend_32" && sparseFused) {
                        dest.ops.push_back({gpu.resolve("batched_fs2_g4_d4_32"), 1, 1, 256, Size::Fixed,
                                            {op.args[0], op.args[1], op.args[2], op.args[4], op.args[5], q, d},
                                            "batched_fs2_g4_d4_32", 0, width});
                    } else {
                        // Partial results take up to 4.2 MB a row. Keep a pass
                        // inside the 32 MB cache until combine has read them.
                        const unsigned span = !wide ? attentionRows : saturated ? 4 : 8;
                        for (unsigned base = 0; base < width; base += span)
                            emit(i, i+2, base, std::min(span, width-base));
                    }
                    ++i;
                    first = i+1;
                    continue;
                }
                // Group once per layer. Scatter to the original (token,slot)
                // destinations so the weighted reduction retains its exact order.
                const bool pairGate = name.starts_with("expert_gate_");
                const bool matrixExperts = width>=384;
                // Three or more rows often pick the same expert: up to four
                // jobs then share one read of its weights.
                const char* sharing = wide ? "_group" : width >= 3 && width <= 6 ? "_quad" : "_pair";
                if (pairGate) {
                    string schedule = "b" + to_string(width) + (wide ? "_expert_bucket" : string("_expert") + sharing);
                    dest.ops.push_back({gpu.resolve(schedule), wide ? 512u : width*16, 1, wide ? std::min(width,1024u) : 32u,
                                        Size::Fixed, {ids, routes}, schedule});
                    if (matrixExperts) dest.ops.push_back({gpu.resolve("expert_offsets"),512,1,32,Size::Fixed,
                                                      {routes,matrixW},"expert_offsets"});
                    // The gate projection is dead after route_pack. Reuse its
                    // plane for inputs; matrixW holds offsets and gate output.
                    if (matrixExperts) dest.ops.push_back({gpu.resolve("expert_gather"),3,512,256,Size::Fixed,
                                                      {routes,matrixW,latentQ,latentD,hidden},"expert_gather"});
                }
                if (matrixExperts && name=="pack_24576") {
                    first = i+1;
                    continue;
                }
                auto& cmd = dest.ops.emplace_back(op);
                if (wide && name=="bfmv_3072_512") {
                    cmd.name = "bfmv_router";
                    cmd.fn = gpu.resolve(cmd.name);
                    cmd.x = 32;
                    cmd.rows = width/4;
                } else if (gemv) {
                    cmd.name = (wide ? "wide_" : "b" + to_string(width) + "_") + name;
                    if (wide) {
                        cmd.y = width / 16;
                        cmd.args[4] = reinterpret_cast<Ptr>(uintptr_t(std::countr_zero(cmd.y)));
                    }
                    cmd.fn = gpu.resolve(cmd.name);
                    if (cmd.threads == 32) {
                        cmd.x /= 4;
                        cmd.threads = 128;
                    }
                } else if (pool || denseKeys) {
                    cmd.name += pool ? "_" + to_string(width) : "_wide";
                    cmd.fn = gpu.resolve(cmd.name);
                    if (pool) cmd.x = width / 4 + 1;
                    else cmd.rows = width;
                } else {
                    cmd.rows = width;
                    if (pairGate || name.starts_with("expert_down_")) {
                        if (matrixExperts) {
                            cmd.name += "_wmma";
                            cmd.x = pairGate ? 48 : 96;
                            cmd.threads = name.ends_with("iq4") ? (pairGate ? 512 : 128) : (pairGate ? 1024 : 512);
                            if (pairGate) cmd.args = {op.args[0],op.args[1],routes,hidden,matrixW};
                            else cmd.args = {op.args[0], routes, matrixW, down};
                        } else cmd.name += sharing;
                        cmd.fn = gpu.resolve(cmd.name);
                        cmd.args[pairGate ? 2 : 1] = routes;
                        if (wide) {
                            cmd.y = matrixExperts ? 512+width/8 : 512;
                            cmd.rows = 1;
                        }
                    }
                }
                first = i + 1;
            }
            for (unsigned slot = 0; slot < width; ++slot) emit(first, end, slot);
            first = end;
            if (section < 4) dest.rows[section] = dest.ops.size();
            if (section == 4) dest.head = dest.ops.size();
        }
        if (!verify) emit(source.head, source.ops.size(), width - 1);
    }

    // The correction query reads only committed trunk positions. The local
    // block has its own sink, relative bias, and a per-head gate before V-B.
    void correctAttention(int slot, Ptr lists, Ptr block) {
        prefix = "model.hidden_correction.attention.";
        Ptr state = row(input,slot);
        mv("kv_in", 6144, 576, kv);
        op("b6_store_32", 1, 256, {kv, f("kv_a_layernorm",512), static_cast<char*>(block)+slot*576*2, state});
        if (!slot) return;
        mv("block_gate", 6144, 32, attGate);
        mv("q_in", 6144, 1024, qa);
        op("rms_1024", 1, 256, {qa, f("q_a_layernorm",1024), qr, q, d});
        op("project_q_32", 256, 1024, {weight("q_b_proj").data, q, d, latentQ, latentD, rope, state});
        mv("k_b", 192, 512, absorbed, 32, true);
        Ptr sink = weights.get(prefix+"learnable_sink_param").data;
        op("attend_32", 64, 32, {absorbed, rope, layers[41].cache, state, lists, sink, partial}, 32, Size::Chunks);
        // The correction's two FFN projections live across this attention.
        // Its raw context must not overwrite block_gate in the QA plane.
        op("b6_context_32", 32, 128, {partial, state, lists, sink, matrixD});
        op("b6_prefix_"+to_string(slot), 32, 128, {absorbed, rope, block,
           weights.get(prefix+"block_rel_bias").data, weights.get(prefix+"block_sink").data, attGate,
           weights.get(prefix+"block_gate_bias").data, matrixD, q, d});
        mv("v_b", 512, 256, query, 32);
        op("pack_8192", 64, 128, {query, q, d});
        mv("o_proj", 8192, 3072, residual);
        op("df_add", 12, 256, {delta, residual});
    }
    // Both drafters write only beyond the committed KV prefix. Verification
    // replaces the temporary rows in order before the target reads them.
    void buildDraft(int width, Ptr lists, Ptr block) {
        auto& program = draft[width-2];
        plan = &program.work;
        const string top = b6 ? "model." : "model.dfly_layers.";
        const string layerBase = b6 ? "model.layers." : top;
        auto batched = [&] { plan->ops.back().rows = width; };
        const auto token = weight("token_embd").data;
        auto norm = [&](Ptr src, const string& name, Ptr dst, int slot = 0) {
            op("df_norm", 1, 512, {src, f(name,3072), dst, row(q,slot), row(d,slot)});
        };
        auto pair = [&](Ptr a, const string& an, Ptr b, const string& bn) {
            norm(a, an, residual);
            op("df_norm", 1, 512, {b, f(bn,3072), residual, static_cast<char*>(q)+3072, static_cast<float*>(d)+96});
        };
        // Joint draft projections have the same planar layout and per-row
        // arithmetic as target verification, but independent Q, KV and gates.
        auto project = [&](const string& name, Ptr out) {
            const auto& t = weight(name);
            string kernel = t.heads == 1 ? "qmv_" : "heads_";
            kernel += to_string(t.k) + "_" + to_string(t.n);
            if (t.heads != 1) kernel += "_" + to_string(t.heads);
            op("b" + to_string(width) + "_" + kernel, t.n*t.heads/(t.k == 192 ? 16 : t.k == 512 ? 8 : 4),
               128, {t.data, q, d, out});
        };
        prefix = top + "mtp_fusion.";
        for (int s = 0; s < width; ++s) op("df_embed", 24, 128, {token, row(input,s), row(x,s)});
        pair(x, "enorm", act, "hnorm");
        program.feature = plan->ops.size()-1;
        mv("eh_proj", 6144, 3072, delta);
        op("df_fuse", 12, 256, {x, delta, weights.get(prefix+"gate").data});
        for (int i = 0; i < (b6 ? 3 : 5); ++i) {
            Layer& target = layers[(b6 ? 33 : 25)+4*i];
            prefix = layerBase + to_string(i) + ".";
            for (int s = 0; s < width; ++s) norm(row(x,s), "input_layernorm", row(residual,s), s);
            prefix += "self_attn.";
            project("q_a_proj", qa);
            project("kv_a_proj_with_mqa", kv);
            project("linear_gate", attGate);
            op("rms_1024", 1, 256, {qa, f("q_a_layernorm",1024), qr, q, d});
            batched();
            project("q_b_proj", query);
            for (int s = 0; s < width; ++s)
                op("split_32", 32, 224, {row(query,s), row(q,s), row(d,s), row(rope,s), row(input,s)});
            project("k_b", absorbed);
            Ptr sinks = weights.get(prefix+"learnable_sink_param").data;
            for (int s = 0; s < width; ++s) {
                Ptr state = row(input,s);
                op("store_32", 1, 256, {row(kv,s), f("kv_a_layernorm",512), target.cache, state});
                op("hy4_ix_extend", 9, 256, {state, static_cast<char*>(input)+offsetof(Input,start), target.picks, lists});
                op("df_attend_32", 65, 32, {row(absorbed,s), row(rope,s), target.cache, state, lists, sinks, partial}, 32, Size::Chunks);
                plan->ops.back().slot = s;
                op("df_combine_32", 32, 128, {partial, state, lists, sinks, row(q,s), row(d,s)});
            }
            project("v_b", up);
            for (int s = 0; s < width; ++s)
                op("gate_32", 32, 256, {row(up,s), row(attGate,s), row(q,s), row(d,s)});
            project("o_proj", delta);
            prefix = layerBase + to_string(i) + ".";
            for (int s = 0; s < width; ++s) {
                norm(row(delta,s), "self_attn.post_proj_norm", row(delta,s), s);
                op("df_add", 12, 256, {row(x,s), row(delta,s)});
                norm(row(x,s), "post_attention_layernorm", row(residual,s), s);
            }
            prefix += "mlp.";
            if (b6) {
                // Route from the normalized float input. The three selected
                // experts share a 1536-wide latent, not the shared FFN input.
                linear("gate", 3072, 128, residual, router);
                batched();
                op("b6_route", 1, 128, {router, weights.get(prefix+"expert_bias").data, ids, scales});
                batched();
                project("shared_experts.gate_proj", gate);
                project("shared_experts.up_proj", up);
                project("routed_expert_down_proj", delta);
                op("swiglu_1536", 6, 256, {gate, up, q, d});
                batched();
                project("shared_experts.down_proj", shared);
                op("pack_1536", 12, 128, {delta, q, d});
                batched();
                op("b6_gate", 384, 128, {weights.get(prefix+"experts.gate_up_proj").data, ids, q, d, hidden}, 3);
                batched();
                op("pack_4608", 36, 128, {hidden, q, d});
                batched();
                op("b6_down", 384, 128, {weights.get(prefix+"experts.down_proj").data, ids, q, d, down}, 3);
                batched();
                op("b6_reduce", 6, 256, {down, scales, q, d});
                batched();
                project("routed_expert_up_proj", delta);
                for (int s = 0; s < width; ++s) {
                    op("df_add", 12, 256, {row(delta,s), row(shared,s)});
                    norm(row(delta,s), "combine_output_norm", row(delta,s), s);
                }
            } else {
                project("gate_proj", gate);
                project("up_proj", up);
                op("swiglu_9216", 36, 256, {gate, up, q, d});
                batched();
                project("down_proj", delta);
            }
            for (int s = 0; s < width; ++s) op("df_add", 12, 256, {row(x,s), row(delta,s)});
        }
        if (b6) {
            // Reconstruct layer 41's exact accepted prefix, without any of
            // the six local keys. Slot zero is the correction anchor only.
            op("hy4_ix_extend", 9, 256, {row(input,batch-1), static_cast<char*>(input)+offsetof(Input,start), layers[41].picks, lists});
            prefix = top;
            op("df_embed", 24, 128, {token, input, up});
            norm(x, "norm", delta);
            prefix += "hidden_correction.";
            pair(delta, "hidden_norm", up, "embed_norm");
            correctAttention(0, lists, block);
        }
        // Hidden correction is causal: each slot embeds the preceding pick.
        // Point the embedding reader at the previous result's {token,next}.
        for (int s = 0; s < width-1; ++s) {
            prefix = top;
            Ptr state = s ? static_cast<char*>(row(input,s-1))+offsetof(Input,token) : input;
            op("df_embed", 24, 128, {token, state, up});
            norm(row(x,s+1), b6 ? "norm" : "final_norm", delta);
            prefix += "hidden_correction.";
            pair(delta, "hidden_norm", up, "embed_norm");
            // Single-row draft operations do not use WMMA projection scratch.
            mv("gate_proj", 6144, 3072, matrixW);
            mv("up_proj", 6144, 3072, matrixX);
            if (b6) {
                correctAttention(s+1, lists, block);
                prefix = top + "hidden_correction.";
            }
            op("swiglu_3072", 12, 256, {matrixW, matrixX, q, d});
            mv("down_proj", 3072, 3072, residual);
            op("df_add", 12, 256, {delta, residual});
            op("pack_3072", 24, 128, {delta, q, d});
            prefix.clear();
            mv("output", 3072, vocab, logits);
            op("head_tiles", 236, 512, {logits, best, indices});
            op("head_pick", 1, 256, {best, indices, row(result,s)});
            op("df_conf", 1, 512, {logits, row(result,s), static_cast<char*>(row(input,s))+offsetof(Input,probability)});
            program.end[s] = plan->ops.size();
        }
    }
public:
    size_t reused = 0;
    std::unique_ptr<Vision> vision;
    Decoder(const fs::path& modules, const fs::path& pack, int context, bool enableDraft, const fs::path& b6Pack,
            int limit, bool images) :
        gpu(modules, images), weights(gpu, pack, context, 3 + (images ? 2 : 0) +
                                    (!b6Pack.empty() ? 4 : enableDraft ? 1 : 0)),
        eg(pack.string(), weights.table.string(), weights.tableOffset), capacity(context),
        dfly(enableDraft), b6(!b6Pack.empty()), depth(limit) {
        float freq[32];
        for (int i = 0; i < 32; ++i) freq[i] = powf(powf(1e7f, -2.f / 64), float(i));
        check(hipMemcpy(sinksFreq, freq, sizeof(freq), hipMemcpyHostToDevice), "position frequencies");
        history.reserve(capacity);
        strides.emplace(input, sizeof(Input));
        strides.emplace(result, sizeof(Input));
        build(shortContext, false, true);
        if (context > 128) build(early, false, false);
        if (context > int(indexedLimit)) build(sparse, true, false);
        if (dfly) {
            if (b6) loadB6(weights, gpu, b6Pack);
            else loadDraft(weights, gpu, pack);
            Ptr lists = gpu.alloc((indexedLimit+maxDraft+2) * sizeof(int));
            Ptr block = b6 ? gpu.alloc((maxDraft+1)*576*2) : nullptr;
            for (int n = 2; n <= depth+1; ++n) buildDraft(n, lists, block);
        }
        if (images) {
            vision = std::make_unique<Vision>(gpu, pack);
            eg.mask(vision->pad);
        }
        auto start = Clock::now();
        auto bytes = eg.warmFirst();
        if (timing) std::cerr << "Engram mapped " << bytes << " bytes in "
                              << std::chrono::duration<double>(Clock::now()-start).count() << " s\n";
    }
    int step(std::span<const int> tokens, bool predict, bool verify = false, Pictures* images = nullptr,
             unsigned padding = 0, std::span<const int> lookahead = {}) {
        const unsigned pos = history.size();
        const unsigned rows = tokens.size()+padding;
        written = std::max(written, size_t(pos)+rows);
        if (images) {
            for (size_t s = 0; s < tokens.size(); ++s)
                if (tokens[s] == vision->pad) images->embed(*vision, pos+s, row(x,s));
        }
        const auto staged = timing ? Clock::now() : Clock::time_point{};
        for (size_t slot = 0; slot < rows; ++slot) {
            Input& host = staging.host[slot];
            host.pos = int(history.size());
            host.token = slot<tokens.size() ? tokens[slot] : 0;
            history.push_back(host.token);
            for (int m = 0; m < 4; ++m) eg.prepare(1 + 10 * m, history, host.rows[m].data(), slot, rows);
        }
        // As with rejected draft rows, only the real prefix is committed.
        // written includes the suffix for the SWA/indexer rewind limit.
        if (padding) history.resize(pos+tokens.size());
        eg.submit(rows);
        const auto launched = timing ? Clock::now() : Clock::time_point{};
        const double wait0 = waitMs, prefetch0 = prefetchMs;
        if (timing) stageMs += std::chrono::duration<double, std::milli>(launched-staged).count();
        const bool tiled = rows != 1;
        auto& plans = pos + rows <= 128 ? shortContext : pos < indexedLimit ? early : sparse;
        auto& current = !tiled ? plans.single : verify ? plans.verify[rows-2] :
                        plans.prefill[std::lower_bound(prefillWidths.begin(), prefillWidths.end(), rows) - prefillWidths.begin()];
        const size_t count = predict ? current.ops.size() : current.head;
        // Optional one-shot event breakdown during warm-up, never timed samples.
        std::vector<hipEvent_t> events;
        const std::string_view wanted = profile ? profile : "";
        const bool named = wanted.find("prefill") != wanted.npos || wanted.find("verify") != wanted.npos;
        const int mode = !predict ? (pos >= 128 && wanted.find("prefill") != wanted.npos ? 0 : -1) :
                         verify && tiled ? (wanted.find("verify") != wanted.npos ? 1 : -1) :
                         !tiled && (!named || wanted.find("decode") != wanted.npos) ? 2 : -1;
        if (profile && mode >= 0 && profileNext[mode] < profileAt.size() && pos >= profileAt[profileNext[mode]]) {
            while (profileNext[mode] < profileAt.size() && pos >= profileAt[profileNext[mode]]) ++profileNext[mode];
            events.resize(count + 1);
            for (auto& ev : events) check(hipEventCreate(&ev), "create profile event");
        }
        size_t start = 0;
        for (int section = 0; section <= 4; ++section) {
            size_t end = section < 4 ? current.rows[section] : count;
            for (size_t i = start; i < end; ++i) {
                if (!events.empty()) check(hipEventRecord(events[i], gpu.stream), "profile start");
                auto& cmd = current.ops[i];
                if (images && cmd.name == "embed" && staging.host[cmd.slot].token == vision->pad) continue;
                if (padding && i>=current.head) {
                    // Rebase just the five single-row head operations. Keep
                    // logits, the sampled token and B6 taps on the real slot.
                    Dispatch head = plans.single.ops[plans.single.head+i-current.head];
                    head.slot = tokens.size()-1;
                    for (auto& arg : head.args)
                        if (arg==logits || strides.contains(arg)) arg = row(arg,head.slot);
                    head.launch(gpu.stream,pos);
                } else cmd.launch(gpu.stream, pos);
            }
            if (section < 4) {
                auto before = timing ? Clock::now() : Clock::time_point{};
                eg.wait(section);
                if (timing) {
                    waitMs += std::chrono::duration<double, std::milli>(Clock::now() - before).count();
                    auto state = hipStreamQuery(gpu.stream);
                    if (state == hipSuccess) ++drained;
                    else if (state != hipErrorNotReady) check(state, "Engram queue state");
                }
            }
            start = end;
        }
        if (!events.empty()) check(hipEventRecord(events.back(), gpu.stream), "profile end");
        // All four reader queues are now idle. Overlap the next tile's
        // page misses with queued GPU work; drain even before cancellation.
        if (!lookahead.empty()) eg.prefetch(lookahead, history.size());
        gpu.finish();
        if (!lookahead.empty()) {
            const auto before = timing ? Clock::now() : Clock::time_point{};
            eg.finishPrefetch();
            if (timing) prefetchMs += std::chrono::duration<double, std::milli>(Clock::now()-before).count();
        }
        if (stepTiming && tiled && !verify)
            std::cerr << "step rows=" << rows << " pos=" << pos << " ms="
                      << std::chrono::duration<double, std::milli>(Clock::now()-staged).count() << " stage_ms="
                      << std::chrono::duration<double, std::milli>(launched-staged).count()
                      << " engram_wait_ms=" << waitMs-wait0 << " prefetch_rows="
                      << (lookahead.empty() ? 0 : lookahead.size()-history.size())
                      << " prefetch_wait_ms=" << prefetchMs-prefetch0 << '\n';
        lastSlot = tokens.size()-1;
        int next = predict ? staging.host[lastSlot].next : -1;
        if (!events.empty()) {
            std::map<string, double> times;
            for (size_t i = 0; i < count; ++i) {
                float ms;
                check(hipEventElapsedTime(&ms, events[i], events[i+1]), "elapsed");
                times[current.ops[i].name] += ms;
            }
            for (auto ev : events) release(hipEventDestroy(ev));
            for (const auto& [name, ms] : times) std::cerr << "profile " << name << ' ' << ms << '\n';
            std::cerr << "profile_rows " << tokens.size() << " pos " << pos << ' '
                      << (mode == 0 ? "prefill" : mode == 1 ? "verify" : "decode") << '\n';
        }
        if (predict && (next < 0 || next >= vocab)) throw std::runtime_error("invalid logits");
        return next;
    }
    int prefill(std::span<const int> prompt, int width = batch, Requests* requests = nullptr,
                Pictures* images = nullptr, bool progress = false) {
        const auto started = progress ? Clock::now() : Clock::time_point{};
        const auto total = prompt.size();
        reused = 0;
        stageMs = prefetchMs = waitMs = 0;
        const uint64_t hits0 = eg.hits(), reads0 = eg.reads();
        const double read0 = eg.readMs();
        const long faults0 = timing ? majorFaults() : 0;
        if (requests) {
            // Replay the final token for fresh logits and B6 taps. Partial
            // indexer quartets have the same retention horizon as SWA rows.
            auto stop = std::mismatch(prompt.begin(), prompt.end()-1, history.begin(), history.end());
            reused = size_t(stop.first-prompt.begin());
            if (!images || imageKey.empty() || images->key != imageKey) {
                reused = std::min(reused, imageStart);
                if (images) reused = std::min(reused, images->first());
            }
            if (images) reused = images->checkpoint(reused);
            if (written > ringRows && written-ringRows+windowRows > reused) reused = 0;
            if (images) images->resume(reused);
        }
        if (!reused) written = 0;
        history.resize(reused);
        const auto fullPrompt = prompt;
        prompt = prompt.subspan(reused);
        imageStart = images ? images->first() : SIZE_MAX;
        imageKey = images ? std::move(images->key) : std::vector<uint8_t>{};
        int next = -1;
        size_t reportAt = reused + 128;
        // A resumed prompt may start off the wider tile boundaries.
        while (!prompt.empty()) {
            if (requests && requests->cancelled()) return -1;
            size_t room = prompt.size();
            if (history.size() < indexedLimit) {
                room = std::min(room, indexedLimit-history.size());
                // Only cross the short-attention boundary when a larger
                // projection tile can actually consume the prefix.
                if (history.size() < 128 && std::min(room,size_t(width)) < 192)
                    room = std::min(room, 128-history.size());
            }
            room = std::min(room, size_t(width));
            const auto upper = std::upper_bound(prefillWidths.begin(), prefillWidths.end(), room);
            size_t n = upper == prefillWidths.begin() ? 1 : upper[-1];
            // Finish a ragged prompt in one causal tile instead of launching
            // several small plans. Never cross a cache or selection boundary.
            unsigned padding = 0;
            if (room==prompt.size() && room!=n && upper!=prefillWidths.end() &&
                *upper>=384 && *upper<=unsigned(width) && *upper-room<=31 &&
                history.size()+*upper <= (history.size()<indexedLimit ? std::min(unsigned(capacity),indexedLimit) : unsigned(capacity))) {
                padding = *upper-room;
                n = room;
            }
            std::span<const int> lookahead;
            const size_t ahead = std::min(prompt.size()-n, size_t(width));
            if (n>=128 && ahead>=128)
                lookahead = fullPrompt.first(history.size()+n+ahead);
            next = step(prompt.first(n), prompt.size() == n, false, images, padding, lookahead);
            prompt = prompt.subspan(n);
            if (progress && history.size() >= reportAt) {
                const double ms = std::chrono::duration<double,std::milli>(Clock::now()-started).count();
                std::cout << "PP " << history.size() << ' ' << total << ' ' << ms << ' '
                          << 1000*(history.size()-reused)/ms << ' ' << reused << std::endl;
                reportAt = history.size()+128;
            }
        }
        if (timing && total > reused+1)
            std::cerr << "prefill rows=" << total-reused << " stage_ms=" << stageMs << " engram_wait_ms=" << waitMs
                      << " prefetch_wait_ms=" << prefetchMs << " hits=" << eg.hits()-hits0 << " reads=" << eg.reads()-reads0
                      << " read_ms=" << eg.readMs()-read0 << " major_faults=" << majorFaults()-faults0 << '\n';
        waitMs = stageMs = 0;
        drained = 0;
        if (timing) faults = majorFaults();
        hitStart = eg.hits();
        readStart = eg.reads();
        readMsStart = eg.readMs();
        return next;
    }
    int decode(int token) { return step({&token, 1}, true); }
    int pick(Sampler& sampler, unsigned slot, size_t prefix) {
        return sampler.pick(gpu, row(logits,slot), std::span(history).first(prefix), staging.host[slot].next);
    }
    int firstPick(Sampler& sampler) { return pick(sampler, lastSlot, history.size()); }
    struct Stats {
        int offered = 0, accepted = 0, copies = 0, rounds = 0;
        double draftMs = 0, verifyMs = 0;
        // Rounds, accepted drafts and verification time by window rows.
        int widthRounds[maxDraft+2]{}, widthKept[maxDraft+2]{};
        double widthMs[maxDraft+2]{};
    };
    // A previous occurrence of the current suffix can supply a free window
    // on code edits. Bound the search independently of the context limit.
    int lookup(int token, int limit, int* out) const {
        const int n = int(history.size());
        int longest = 3, found = 0;
        for (int end = n-2; end >= std::max(3,n-4096); --end) {
            if (history[end] != token) continue;
            int len = 1;
            while (len <= end && len < 24 && history[end-len] == history[n-len]) ++len;
            if (len <= longest) continue;
            longest = len;
            found = std::min(limit, n-1-end);
            std::copy_n(history.data()+end+1, found, out);
            if (len == 24) break;
        }
        return found;
    }
    struct Confidence { float token, prefix; };
    int propose(int token, int limit, Confidence floor, int* out) {
        auto& program = draft[limit-1];
        auto* host = staging.host;
        host->start = history.size();
        host->source = lastSlot;
        host[batch-1].pos = host->start - 1;
        for (int i = 0; i <= limit; ++i) {
            host[i].pos = host->start + i;
            host[i].token = i ? 120009 : token;
        }
        program.work.ops[program.feature].args[0] = row(act,lastSlot);
        // Avoid streaming another vocabulary head after a low-confidence
        // pick. Preserve the dense drafter's single-submit behavior.
        size_t dispatched = 0;
        int count = 0;
        float confidence = 1;
        while (count < limit) {
            const size_t end = b6 ? program.end[count] : program.work.ops.size();
            if (dispatched < end) {
                while (dispatched < end) program.work.ops[dispatched++].launch(gpu.stream, host->start);
                gpu.finish();
            }
            const auto& p = host[count];
            require(p.next >= 0 && p.next < vocab && p.probability >= 0 && p.probability <= 1, "invalid draft");
            // A later position only saves a round if every earlier pick
            // survives. Stop before paying for another head or verify row.
            confidence *= p.probability;
            if (p.probability < floor.token || confidence < floor.prefix) break;
            out[count++] = p.next;
            if (p.next == eos) break;
        }
        return count;
    }
    // Return the accepted prefix followed by exactly one target pick (the
    // correction on rejection, the bonus otherwise). No proposal is streamed
    // before verification. Rows after the prefix are unreachable on rewind.
    int advance(int token, std::span<int> out, const string& spec, Confidence floor, Stats& stats, Sampler& sampler) {
        const int pos = int(history.size());
        const int end = pos < 128 ? 128 : pos < int(indexedLimit) ? int(indexedLimit) : capacity;
        const int limit = std::min(int(out.size()), end-pos)-1;
        if (spec == "spec=0" || limit == 0) {
            decode(token);
            out[0] = firstPick(sampler);
            return 1;
        }
        int window[maxDraft+1] = {token};
        const auto start = Clock::now();
        int k = spec == "spec=1" ? 0 : lookup(token, limit, window+1);
        if (k) ++stats.copies;
        else if (spec != "spec=lookup") k = propose(token, limit, floor, window+1);
        const auto verify = Clock::now();
        for (int i = 1; i <= k; ++i) if (window[i] == eos) k = i;
        step({window, size_t(k+1)}, true, true);
        int keep = 0;
        for (;;) {
            // B6 and lookup propose point masses. A target draw equal to
            // the proposal accepts it; otherwise that same draw is already
            // distributed as the residual. Never sample a discarded suffix.
            int t = pick(sampler, keep, pos+keep+1);
            require(t >= 0 && t < vocab, "invalid verification pick");
            out[keep] = t;
            if (t == eos || keep == k || t != window[keep+1]) break;
            ++keep;
        }
        history.resize(pos + 1 + keep);
        lastSlot = keep;
        ++stats.rounds;
        stats.offered += k;
        stats.accepted += keep;
        const double verifyMs = std::chrono::duration<double,std::milli>(Clock::now()-verify).count();
        stats.draftMs += std::chrono::duration<double,std::milli>(verify-start).count();
        stats.verifyMs += verifyMs;
        ++stats.widthRounds[k+1];
        stats.widthKept[k+1] += keep;
        stats.widthMs[k+1] += verifyMs;
        return keep+1;
    }
    void metrics() const {
        if (timing) std::cerr << "decode host_wait_ms=" << waitMs << " stage_ms=" << stageMs << " hits=" << eg.hits()-hitStart
                              << " reads=" << eg.reads()-readStart << " read_ms=" << eg.readMs()-readMsStart
                              << " queue_drains=" << drained << " major_faults=" << majorFaults()-faults << '\n';
    }
    void writeLogits(std::ostream& out) {
        std::vector<float> values(vocab);
        check(hipMemcpy(values.data(), row(logits,lastSlot), vocab * sizeof(float), hipMemcpyDeviceToHost), "read logits");
        out.write(reinterpret_cast<const char*>(values.data()), vocab * sizeof(float));
    }
};

static std::vector<int> parseIds(std::string_view text) {
    std::vector<int> ids;
    for (;;) {
        auto end = text.find(',');
        auto field = text.substr(0, end);
        int id;
        auto parsed = std::from_chars(field.data(), field.data() + field.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != field.data()+field.size() || id < 0 || id >= vocab) return {};
        ids.push_back(id);
        if (end == text.npos) return ids;
        text.remove_prefix(end+1);
    }
}

static void serve(Decoder& model, int ctx, std::ofstream& dump, bool dfly, bool b6, int depth,
                  Decoder::Confidence floor, bool frontend) {
    std::cout << "INFO engine=loom-hy4 mtp=0 dfly2=" << dfly << " vram_slots=20992 expert_slots=20992"
              << " draft=" << (dfly ? depth : 0) << " b6=" << b6 << " lookup=1 sampling=1\n";
    if (model.vision) model.vision->info(std::cout);
    std::cout << "READY " << ctx << " stop" << std::endl;
    Requests requests;
    for (string line; requests.next(line);) {
        if (line == "STOP") continue; // late cancellation, already sent DONE
        std::istringstream read(line);
        string cmd, spec, ids, extra, file;
        int count;
        read >> cmd;
        if (cmd == "SCORE" && dump.is_open()) {
            int width;
            string forced;
            require(bool(read >> width >> ids >> forced) && (width == 1 ||
                    std::ranges::binary_search(prefillWidths, width)), "invalid SCORE");
            auto prompt = parseIds(ids), target = parseIds(forced);
            require(!prompt.empty() && !target.empty() && prompt.size()+target.size() <= size_t(ctx), "invalid score sequence");
            auto start = Clock::now();
            model.prefill(prompt, width);
            auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            for (size_t j = 0; j < target.size(); ++j) {
                if (j) model.decode(target[j-1]);
                model.writeLogits(dump);
            }
            dump.flush();
            require(bool(dump), "logit write failed");
            std::cout << "SCORED " << target.size() << ' ' << ms << std::endl;
            continue;
        }
        // The HTTP frontend omits spec for default drafting and numbers its
        // windows including the anchor. Its spec=1 is plain, unlike the CLI.
        int window = depth+1;
        Sampler sampler;
        auto thresholds = floor;
        bool valid = bool(read >> count) && (cmd == "GEN" || (cmd == "GENI" && model.vision));
        while (valid && read >> ids) {
            const auto eq = ids.find('=');
            if (eq == string::npos) break;
            std::string_view key(ids.data(), eq), v(ids.data()+eq+1, ids.size()-eq-1);
            if (key == "spec") {
                if (frontend) valid = number(v, window) && window >= 1 && window <= depth+1;
                else spec = ids;
            } else if (key == "spec_min_p" || key == "spec_cum") {
                auto& p = key == "spec_min_p" ? thresholds.token : thresholds.prefix;
                valid = number(v, p) && p >= 0 && p <= 1;
            } else valid = sampler.option(key, v);
        }
        if (frontend) spec = dfly && window > 1 ? "spec=1" : "spec=0";
        if (valid && cmd == "GENI") {
            file = std::move(ids);
            valid = bool(read >> ids);
        }
        if (!valid || !read || count < 1 || count > ctx || read >> extra || !sampler.start(vocab,true) ||
            !(spec == "spec=0" || spec == "spec=lookup" || (dfly && (spec == "spec=1" || spec == "spec=auto")))) {
            std::cout << "ERR invalid generation options, draft window or image mode" << std::endl;
            continue;
        }
        auto prompt = parseIds(ids);
        Pictures pictures;
        if (cmd == "GENI" && !pictures.open(file, prompt, *model.vision)) {
            std::cout << "ERR invalid MMI1 file or image token spans" << std::endl;
            continue;
        }
        if (prompt.empty() || prompt.size() + count > size_t(ctx)) {
            std::cout << "ERR invalid prompt or context exceeded" << std::endl;
            continue;
        }
        auto start = Clock::now();
        int pending[maxDraft+1];
        pending[0] = model.prefill(prompt, batch, &requests, cmd == "GENI" ? &pictures : nullptr, frontend);
        if (pending[0] >= 0) pending[0] = model.firstPick(sampler);
        auto first = Clock::now();
        Decoder::Stats stats;
        int n = 0, used = 0, available = 1;
        bool cancel = pending[0] < 0;
        while (!cancel && pending[used] != eos) {
            if (requests.cancelled()) { cancel = true; break; }
            int token = pending[used++];
            if (token == sampler.thinkEnd) sampler.thinkBudget = 0;
            std::cout << "T " << token << std::endl;
            if (++n == count) break;
            if (used == available) {
                int room = std::min(count-n, window);
                if (sampler.thinkBudget) room = std::min(room, std::max(1, sampler.thinkBudget-n));
                available = model.advance(token, {pending, size_t(room)}, spec, thresholds, stats, sampler);
                if (n == sampler.thinkBudget) pending[0] = sampler.thinkEnd;
                used = 0;
            }
        }
        // The HTTP frontend ends a turn on the stop token itself; without it
        // a finished answer is reported as cut off by its token limit.
        if (frontend && !cancel && n < count) std::cout << "T " << eos << std::endl;
        using Ms = std::chrono::duration<double, std::milli>;
        model.metrics();
        if (stats.rounds) {
            std::cerr << "spec rounds=" << stats.rounds << " lookup=" << stats.copies
                      << " draft_ms=" << stats.draftMs << " verify_ms=" << stats.verifyMs << " widths=";
            for (int w = 1; w <= maxDraft+1; ++w)
                std::cerr << (w > 1 ? "," : "") << stats.widthRounds[w] << ':' << stats.widthKept[w] << ':' << stats.widthMs[w];
            std::cerr << '\n';
        }
        std::cout << "DONE " << n << ' ' << prompt.size() << ' ' << Ms(first - start).count() << ' '
                  << Ms(Clock::now() - first).count() << (cancel ? " cancel " : n == count ? " length " : " stop ")
                  << stats.accepted << ' ' << stats.offered << ' ' << model.reused << " 0 0" << std::endl;
    }
}
} // namespace native

int main(int argc, char** argv) try {
    std::string pack;
    std::ofstream dump;
    int ctx = 524288;
    bool dfly = false, frontend = false, images = false;
    std::string rgb, size, output;
    std::string b6Pack;
    int depth = -1;
    native::Decoder::Confidence floor{0.6f, 0.f};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack = argv[++i];
        else if (a == "--max-context" && i + 1 < argc) ctx = std::stoi(argv[++i]);
        else if (a == "--dfly2") dfly = true;
        else if (a == "--dfly2-b6" && i + 1 < argc) {
            b6Pack = argv[++i];
            native::require(!b6Pack.empty(), "expected a B6 pack directory");
        }
        else if (a == "--draft" && i + 1 < argc) {
            depth = std::stoi(argv[++i]);
            native::require(depth >= 1, "invalid draft depth");
        }
        else if (a == "--draft-floor" && i + 1 < argc) floor.token = std::stof(argv[++i]);
        else if (a == "--prefix-floor" && i + 1 < argc) floor.prefix = std::stof(argv[++i]);
        else if (a == "--frontend") frontend = true;
        else if (a == "--vision") images = true;
        else if (a == "--encode-image" && i + 1 < argc) rgb = argv[++i];
        else if (a == "--size" && i + 1 < argc) size = argv[++i];
        else if (a == "--dump-image" && i + 1 < argc) output = argv[++i];
        else if (a == "--logits" && i + 1 < argc) {
            dump.open(argv[++i], std::ios::binary);
            native::require(bool(dump), "cannot open logit output");
        }
        else if (a != "--serve") throw std::runtime_error("usage: hy4 --pack DIR (--encode-image RGB --size WxH --dump-image FILE | --serve [--frontend] [--vision] [--max-context N] [--dfly2 | --dfly2-b6 DIR] [--draft 1..3 (B6: 1..5)] [--draft-floor 0..1] [--prefix-floor 0..1])");
    }
    native::require(!pack.empty() && ctx >= 2 && ctx <= 1048576, "invalid pack or context");
    const bool b6 = !b6Pack.empty();
    native::require(!b6 || !dfly, "select only one drafter");
    const int limit = b6 ? native::maxDraft : native::denseDepth;
    if (depth < 0) depth = limit;
    native::require(depth <= limit && floor.token >= 0 && floor.token <= 1 && floor.prefix >= 0 && floor.prefix <= 1,
                    "invalid draft depth or confidence");
    const auto modules = std::filesystem::canonical("/proc/self/exe").parent_path();
    if (!rgb.empty()) {
        native::Device gpu(modules, true);
        native::Vision(gpu, pack).dump(rgb, size, output);
        return 0;
    }
    native::Decoder model(modules, pack, ctx, dfly || b6, b6Pack, depth, images);
    native::serve(model, ctx, dump, dfly || b6, b6, depth, floor, frontend);
} catch (const std::exception& e) {
    std::cerr << "hy4: " << e.what() << '\n';
    return 1;
}
