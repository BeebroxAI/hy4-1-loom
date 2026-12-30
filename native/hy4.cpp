#include "device.hpp"
#include "engram.hpp"
#include "dfly_weights.hpp"
#include "dfly_weights.hpp"
#include "sampling.hpp"
#include "vision.hpp"
#include <bit>
#include <cstdlib>
#include <charconv>
#include <poll.h>
#include <sys/resource.h>
#include <span>

namespace native {

inline size_t envSize(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::stoull(v) : 0;
}constexpr int vocab = 120832;
constexpr unsigned indexedLimit = 2048;
constexpr int b6Depth = 5, maxDraft = 7, eos = 120025;
struct Layer { Ptr cache{}, ring{}, pooled{}, picks{}, half{}, flat{}; };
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
    bool available() {
        // A token list can span many pipe reads. Don't run a decode round
        // for every fragment, or block an active peer on an incomplete line.
        pollfd fd{STDIN_FILENO, POLLIN, 0};
        size_t start = 0;
        while (buffer.find('\n',start)==string::npos) {
            if (poll(&fd,1,0)<=0) return false;
            start = buffer.size();
            if (!more()) buffer += "\nQUIT\n";
        }
        return true;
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
    Layer banks[2][Weights::layers];
    unsigned active = 0;
    Layer* layers = banks[0];
    struct Plan {
        std::vector<Dispatch> ops;
        // Without a prediction, nothing reads what follows the last KV and pool write.
        size_t rows[4]{}, commit = 0, head = 0;
    };
    struct Plans {
        Plan single, prefill[prefillWidths.size()];
        Plan verify[maxDraft];
    } shortContext[2], early[2], sparse[2];
    struct DraftPlan {
        Plan work;
        size_t feature, end[maxDraft];
    } draft[2][maxDraft];
    struct Session {
        std::vector<int> parked;
        size_t written = 0;
        unsigned anchor = 0;
        Ptr feature{};
        size_t listed = 0; // history rows whose tokens the draft head has seen
    } sessions[2];
    // The drafter can read a short vocabulary head: frequent tokens plus the
    // latest unlisted ones of the context. Verification always reads all rows.
    struct DraftVocab {
        static constexpr int rows = 49152, recent = 4096;
        static constexpr size_t codes = 3072, scales = 128, table = 2048;
        static constexpr size_t rank = 128, rankScales = 8; // DFly2.1 output correction
        Ptr weight{}, correction{}, device{};
        int* list{};
        std::vector<int> slot; // token to listed row, or -1
        int next = rows-recent;
        ~DraftVocab() { if (list) release(hipHostFree(list)); }
    } shortHead;
    void loadDraftVocab(const fs::path& file) {
        auto& s = shortHead;
        const auto& t = weights.get("output.weight");
        require(t.palette && t.k == int(s.codes) && t.n == vocab, "draft vocabulary needs a palette head");
        check(hipHostMalloc(reinterpret_cast<Ptr*>(&s.list), (s.rows+1)*sizeof(int),
                            hipHostMallocMapped | hipHostMallocCoherent), "draft vocabulary");
        check(hipHostGetDevicePointer(&s.device, s.list, 0), "draft vocabulary address");
        s.slot.assign(vocab, -1);
        const size_t row = s.codes+s.scales;
        std::vector<char> all(vocab*row+s.table), some(s.rows*row+s.table);
        check(hipMemcpy(all.data(), t.data, all.size(), hipMemcpyDeviceToHost), "read vocabulary head");
        std::ifstream in(file);
        for (int i = 0; i < s.rows; ++i) {
            int id;
            require(in >> id && id >= 0 && id < vocab && s.slot[id] < 0, "invalid draft vocabulary: " + file.string());
            s.list[i] = id;
            s.slot[id] = i;
            std::memcpy(some.data()+i*s.codes, all.data()+id*s.codes, s.codes);
            std::memcpy(some.data()+s.rows*s.codes+i*s.scales, all.data()+vocab*s.codes+id*s.scales, s.scales);
        }
        s.list[s.rows] = -1;
        std::memcpy(some.data()+s.rows*row, all.data()+vocab*row, s.table);
        s.weight = gpu.alloc(some.size());
        check(hipMemcpy(s.weight, some.data(), some.size(), hipMemcpyHostToDevice), "write draft head");
        if (!b6) {
            s.correction = gpu.alloc(s.rows*(s.rank+s.rankScales));
            for (int i = 0; i < s.rows; ++i) listRow(s.correction, correctionHead(), i, s.list[i], s.rank, s.rankScales);
            gpu.finish();
        }
    }
    Ptr correctionHead() const { return weights.get("model.dfly_layers.logit_correction.out_proj.weight").data; }
    // Both heads store all code rows, then all scale rows.
    void listRow(Ptr dst, Ptr src, size_t at, size_t token, size_t codes, size_t scales) {
        auto* to = static_cast<char*>(dst);
        auto* from = static_cast<char*>(src);
        check(hipMemcpyAsync(to+at*codes, from+token*codes, codes, hipMemcpyDeviceToDevice, gpu.stream), "list codes");
        check(hipMemcpyAsync(to+shortHead.rows*codes+at*scales, from+vocab*codes+token*scales, scales,
                             hipMemcpyDeviceToDevice, gpu.stream), "list scales");
    }
    // Called with the stream idle, so the mapped list has no reader. Newest
    // tokens first: a huge prompt cannot need more than the recent rows.
    void listContext(int token) {
        auto& s = shortHead;
        auto& seen = sessions[active].listed;
        std::vector<int> fresh;
        auto want = [&](int t) {
            if (s.slot[t] >= 0 || fresh.size() == size_t(s.recent)) return;
            s.slot[t] = s.rows;
            fresh.push_back(t);
        };
        want(token);
        for (size_t i = history.size(); i > seen; --i) want(history[i-1]);
        seen = history.size();
        Ptr head = weights.get("output.weight").data;
        for (int t : fresh) {
            const size_t at = s.next;
            s.next = s.next+1 == s.rows ? s.rows-s.recent : s.next+1;
            s.slot[s.list[at]] = -1;
            s.list[at] = t;
            s.slot[t] = int(at);
            listRow(s.weight, head, at, t, s.codes, s.scales);
            if (s.correction) listRow(s.correction, correctionHead(), at, t, s.rank, s.rankScales);
        }
    }
    std::map<Ptr,Ptr> secondBank;
    std::map<std::array<unsigned,4>,Plan> jointPlans;
    std::ofstream trace;
    Ptr tracedIds{};
    static constexpr unsigned routeLayers = Weights::layers-1;
    void activate(unsigned id) {
        if (active == id) return;
        auto& old = sessions[active];
        old.parked.swap(history);
        old.written = written;
        old.anchor = lastSlot;
        active = id;
        layers = banks[id];
        auto& next = sessions[id];
        history.swap(next.parked);
        written = next.written;
        lastSlot = next.anchor;
    }
    void saveAnchor() {
        check(hipMemcpyAsync(sessions[active].feature, row(act,lastSlot), 3072*sizeof(float),
                             hipMemcpyDeviceToDevice, gpu.stream), "save draft feature");
    }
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
    const bool swaSp = std::getenv("HY4_NATIVE_SWA_SP") &&
        std::string_view(std::getenv("HY4_NATIVE_SWA_SP")) == "1";
    const char* ejEnv = std::getenv("HY4_NATIVE_EXPERT_JOB");
    const bool bigJobs = ejEnv && std::string_view(ejEnv) == "512";
    const bool q5Sums = std::getenv("HY4_NATIVE_Q5_SUMS") && std::string_view(std::getenv("HY4_NATIVE_Q5_SUMS")) == "1";
    const bool q8U18 = std::getenv("HY4_NATIVE_Q8_U18") && std::string_view(std::getenv("HY4_NATIVE_Q8_U18")) == "1";
    const bool sparseFused = std::getenv("HY4_NATIVE_SPARSE_FUSED") && std::string(std::getenv("HY4_NATIVE_SPARSE_FUSED")) != "0";
    const bool ixTiles = std::getenv("HY4_NATIVE_IX_T2") && std::string_view(std::getenv("HY4_NATIVE_IX_T2")) == "1";
    // Prompt position from which full passes screen the index first; 0 = never.
    const unsigned screenFrom = [this] {
        const size_t at = envSize("HY4_NATIVE_IX_SCREEN");
        return unsigned(at && capacity <= 524288 ? std::max<size_t>(at, 8192) : 0);
    }();
    // One to 15 rows (decode, draft checks, prompt tails) cost the screen as
    // much as 16, so they switch later.
    const unsigned screenFewFrom = screenFrom ? std::max(screenFrom, 98304u) : 0;
    const bool sparseWmma = std::getenv("HY4_NATIVE_SPARSE_WMMA") && std::string_view(std::getenv("HY4_NATIVE_SPARSE_WMMA")) == "1";
    // Bit-exact prefill kernels, one bit per session bank so a single
    // process can compare both plans on the same weights.
    const size_t prefillV2 = envSize("HY4_NATIVE_PREFILL_V2");
    bool anyCacheAllocated = false;
    double draftSegMs[16]{};
    int draftSegCount[16]{}, draftCalls = 0, draftSyncs = 0;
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
    // Activations that one matrix projection hands straight to the next.
    Ptr handX = gpu.alloc(projectionRows*16384), handD = gpu.alloc(projectionRows*512*4);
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
    // Deep contexts: approximate scores for all pools, then exact ones for
    // every pool that can make the cut. Args are those of hy4_ix_score.
    void screen(Plan& dest, Dispatch& score, unsigned slot, unsigned rows, unsigned from) {
        const auto& a = score.args;
        dest.ops.push_back({gpu.resolve("hy4_ix_screen"), 2, 1, 256, Size::Pools2048,
                            {a[0],a[1],a[2],a[5],a[4],a[7]}, "hy4_ix_screen", slot, rows, from});
        dest.ops.push_back({gpu.resolve("hy4_ix_refine"), 1, 1, 512, Size::Fixed,
                            {a[0],a[1],a[2],a[6],a[4]}, "hy4_ix_refine", slot, rows, from});
        score.until = from;
    }
    void screenedSelect(Plan& dest, Dispatch& select, unsigned from) {
        Dispatch list = select;
        list.name = "hy4_ix_select_c";
        list.fn = gpu.resolve(list.name);
        list.from = from;
        select.until = from;
        dest.ops.push_back(std::move(list));
    }
    void index(Layer& l, bool select, bool tiled) {
        op("ix_pair", 64, 128, {ixK, f("indexer.k_norm", 128), f("indexer_compressor_value", 128 * 128),
                               f("indexer_compressor_gate", 128 * 128), ixVal, ixGate});
        op("hy4_ix_pool", 1, 128, {input, ixVal, ixGate, f("indexer_compressor_ape", 512),
            f("indexer_compressor_norm", 128), sinksFreq, l.ring, l.pooled, l.half, l.flat});
        if (!select) return;
        linear("indexer.attn_q_b", 1024, 2048, qr, ixQ);
        linear("indexer.proj", 3072, 16, act, ixProj);
        op("hy4_ix_rope", 4, 128, {input, ixQ, sinksFreq});
        // The last three are for the screened version of full prompt passes.
        op("hy4_ix_score", 1, 32, {input, ixQ, ixProj, l.pooled, scores, l.half, l.flat,
            f("indexer_compressor_norm", 128)}, 1, Size::Pools);
        op("hy4_ix_select", 1, 512, {input, scores, l.picks});
        if (tiled || !screenFewFrom || !ixTiles) return;
        Dispatch pick = std::move(plan->ops.back());
        plan->ops.pop_back();
        Dispatch score = std::move(plan->ops.back());
        plan->ops.pop_back();
        screen(*plan, score, 0, 1, screenFewFrom);
        plan->ops.push_back(std::move(score));
        screenedSelect(*plan, pick, screenFewFrom);
        plan->ops.push_back(std::move(pick));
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
        if (l.pooled) index(l, select, tiled);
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
                const bool firstCache = !anyCacheAllocated;
                anyCacheAllocated = true;
                if (firstCache && envSize("HY4_L2_SKEW_MB")) gpu.alloc(envSize("HY4_L2_SKEW_MB") << 20);
                const size_t cpad = (h == 32 ? envSize("HY4_CACHE_PAD_MB") : 0) << 20;
                l.cache = gpu.alloc(size_t(h == 32 ? capacity : ringRows) * 576 * 2 + cpad);
                l.picks = dfly && i >= (b6 ? 33 : 25) && i%4 == 1 ? scratch(2049 * sizeof(int)) : keys;
                if (h == 32 && capacity > int(indexedLimit)) {
                    l.ring = gpu.alloc((ringRows / 4) * 3 * 256 * sizeof(float));
                    if (envSize("HY4_POOL_SKEW_MB")) gpu.alloc(envSize("HY4_POOL_SKEW_MB") << 20);
                    l.pooled = gpu.alloc(size_t((capacity + 127) / 128) * 32 * 128 * sizeof(float) +
                                         (envSize("HY4_POOL_PAD_KB") << 10));
                    // The same pool with each entry contiguous, in FP16 and FP32.
                    l.half = gpu.alloc(size_t((capacity + 7 + 127) / 128) * 32 * 128 * 2);  // screening rounds up to 8 rows
                    l.flat = gpu.alloc(size_t((capacity + 127) / 128) * 32 * 128 * sizeof(float));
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
    // Input and output attention panels need no layout pass.
    static bool directPanel(const Dispatch& op) {
        const unsigned k = op.projectionK, n = op.projectionN*op.projectionHeads;
        return (k==3072 && (n==9792 || n==17984)) || k==8192 || k==16384;
    }
    static bool matrixWidth(const Dispatch& op, unsigned width) {
        return op.projectionK && width >= (directPanel(op) ? 32u : 96u);
    }
    // The same panel is used by decode and verification. Others are laid out in scratch.
    Ptr matrixWeights(Plan& dest, const Dispatch& op, Ptr scratchW) {
        if (directPanel(op)) return op.args[0];
        const unsigned k = op.projectionK, h = op.projectionHeads, n = op.projectionN*h;
        require(k*h<=32768 && n*(k/32+1)*34 <= matrixBytes/2, "WMMA projection exceeds scratch");
        const unsigned span = k==192 ? 2 : 8;
        const string layout = "wmma_weights_" + op.name;
        dest.ops.push_back({gpu.resolve(layout), k/(32*span), n/(256/span), 256, Size::Fixed, {op.args[0], scratchW}, layout});
        return scratchW;
    }
    void matrixProject(Plan& dest, const Dispatch& op, unsigned width, unsigned rows, unsigned base, Ptr packed, Ptr codes, Ptr steps) {
        const unsigned k = op.projectionK, h = op.projectionHeads, n = op.projectionN*h;
        const bool u18 = q8U18 && rows == 1024 && ((k == 3072 && (n == 17984 || n == 9792)) || (k == 16384 && n == 3072));
        const string shape = to_string(k) + "_" + to_string(n);
        const bool tail = width%128 && k*n > 32*1024*1024;
        const string name = u18 ? "w2_u18_" + shape : string(tail ? "wmma_tail_" : "wmma_") + (h>1 ? op.name : "qmv_" + shape);
        dest.ops.push_back({gpu.resolve(name), u18 ? 4u : k==192 ? n/128 : n/32, u18 ? n/32 : rows/32, 256, Size::Fixed,
                            {packed, codes, steps, row(op.args[3],base)}, name});
    }
    void tile(const Plan& source, Plan& dest, unsigned width, bool verify = false,
              bool shortWindow = false, bool saturated = false, unsigned split = 0, unsigned sparseMask = 0) {
        const bool wide = width >= 32;
        const bool v2 = wide && !verify && (prefillV2 >> active & 1);
        auto emit = [&](size_t first, size_t end, unsigned slot, unsigned rows = 1) {
            for (size_t j = first; j < end; ++j) {
                Dispatch cmd = source.ops[j];
                if (split) {
                    const bool second = slot >= split;
                    if (second) for (auto& arg : cmd.args)
                        if (auto it = secondBank.find(arg); it != secondBank.end()) arg = it->second;
                    if (!(sparseMask & (1u << second))) {
                        if (cmd.name == "attend_32" || cmd.name == "short_32") cmd.args[4] = keys;
                        if (cmd.name == "combine_32") cmd.args[2] = keys;
                    }
                }
                // Four pool tiles per wave only pay off on full passes.
                // Shorter ones and verification use score_wide.
                if (ixTiles && !verify && cmd.name == "hy4_ix_score" && rows == attentionRows) {
                    cmd.name = "hy4_ix_score_t4";
                    cmd.fn = gpu.resolve(cmd.name);
                    cmd.extent = Size::Pools128;
                    cmd.rows = rows;
                    cmd.slot = slot;
                    for (auto& arg : cmd.args) {
                        if (auto it = strides.find(arg); it != strides.end())
                            arg = static_cast<char*>(arg) + slot * it->second;
                    }
                    if (screenFrom) screen(dest, cmd, slot, rows, screenFrom);
                    dest.ops.push_back(std::move(cmd));
                    continue;
                }
                if (rows > 1) {
                    if (v2 && cmd.name == "hy4_ix_select") cmd.name = "hy4_ix_select_r13";
                    else if (cmd.name.starts_with("hy4_ix_")) cmd.name += "_wide";
                    else if (!cmd.name.starts_with("store_") && !cmd.name.starts_with("short_"))
                        cmd.name = "batched_" + cmd.name;
                    if (wide && cmd.name == "batched_attend_32") {
                        cmd.name = "batched_quad_32";
                        cmd.y /= 4;
                    }
                    cmd.fn = gpu.resolve(cmd.name);
                    cmd.rows = rows;
                }
                // Joint checks of two sessions have two positions and keep the full scoring.
                const unsigned screenAt = split || !ixTiles ? 0 : !verify && rows == attentionRows ? screenFrom : screenFewFrom;
                cmd.slot = slot;
                for (auto& arg : cmd.args) {
                    if (arg == logits) { arg = row(logits, slot); continue; }
                    if (auto it = strides.find(arg); it != strides.end())
                        arg = static_cast<char*>(arg) + slot * it->second;
                }
                if (screenAt && cmd.name.starts_with("hy4_ix_score")) screen(dest, cmd, slot, rows, screenAt);
                if (screenAt && cmd.name.starts_with("hy4_ix_select")) screenedSelect(dest, cmd, screenAt);
                dest.ops.push_back(std::move(cmd));
            }
        };
        // A mixed batch uses the sparse source plan. Supply dense key lists
        // only on the short side; sparse scoring must never see <511 groups.
        if (split && sparseMask && sparseMask != 3) {
            for (unsigned s=0; s<width; ++s) if (!(sparseMask & (1u << (s>=split))))
                dest.ops.push_back({gpu.resolve("hy4_ix_dense"),8,1,256,Size::Fixed,
                                    {row(input,s),row(keys,s)},"hy4_ix_dense",s});
        }
        size_t first = 0, tiledInput = 0;   // projection whose input is already packed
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
                independent |= name.starts_with("hy4_engram_") || name == "embed";
                if (!gemv && !independent && !pool && !denseKeys && !sparseIndex) continue;
                for (unsigned slot = 0; slot < width; ++slot) emit(first, i, slot);
                if (matrixWidth(op, width)) {
                    // Two projections write activations of a later one: queries
                    // (split) and values (gate). Those chains run a slab at a time.
                    const bool fuse = !verify && i+2 < end && matrixWidth(source.ops[i+2], width) &&
                        (source.ops[i+1].name.starts_with("split_") || source.ops[i+1].name.starts_with("gate_"));
                    const Ptr packed = matrixWeights(dest, op, matrixW);
                    const Dispatch* mid = fuse ? &source.ops[i+1] : nullptr;
                    const Dispatch* next = fuse ? &source.ops[i+2] : nullptr;
                    const Ptr packed2 = fuse ? matrixWeights(dest, *next, static_cast<char*>(matrixW) + matrixBytes/2) : nullptr;
                    // Reuse a single weight layout across all 1024-row slabs.
                    const unsigned rows = std::min(width, projectionRows);
                    const bool ready = tiledInput && tiledInput == i;
                    for (unsigned base=0; base<width; base+=rows) {
                        const unsigned inputs = op.projectionK*op.projectionHeads;
                        const string pack = "wmma_pack_" + to_string(inputs);
                        const Ptr codes = ready ? row(op.args[1],base) : matrixX, steps = ready ? row(op.args[2],base) : matrixD;
                        if (!ready) dest.ops.push_back({gpu.resolve(pack), inputs/256, rows/32, 256, Size::Fixed,
                                            {row(op.args[1],base), row(op.args[2],base), matrixX, matrixD}, pack});
                        if (!fuse) {
                            matrixProject(dest, op, width, rows, base, packed, codes, steps);
                            continue;
                        }
                        const bool split = mid->name.starts_with("split_");
                        const string name = string(split ? "wmma_split_" : "wmma_gate_") + op.name;
                        Dispatch cmd{gpu.resolve(name), op.projectionN*op.projectionHeads/32, rows/32, 256, Size::Fixed,
                                     {packed, codes, steps}, name};
                        if (split) {
                            cmd.args[3] = row(mid->args[4],base);
                            cmd.args[4] = row(mid->args[3],base);
                            cmd.args[5] = handX;
                            cmd.args[6] = handD;
                        } else {
                            cmd.args[3] = row(mid->args[1],base);
                            cmd.args[4] = handX;
                            cmd.args[5] = handD;
                        }
                        dest.ops.push_back(std::move(cmd));
                        matrixProject(dest, *next, width, rows, base, packed2, handX, handD);
                    }
                    if (fuse) i += 2;
                    first = i+1;
                    continue;
                }
                if (sparseIndex) {
                    require(i+2 < end && source.ops[i+1].name == "hy4_ix_score" &&
                            source.ops[i+2].name == "hy4_ix_select", "incomplete sparse index");
                    if (split) {
                        if (sparseMask & 1) emit(i,i+3,0,split);
                        if (sparseMask & 2) emit(i,i+3,split,width-split);
                    } else {
                        emit(i, i+1, 0, width);
                        for (unsigned base = 0; base < width; base += attentionRows)
                            emit(i+1, i+3, base, std::min(attentionRows, width-base));
                    }
                    i += 2;
                    first = i+1;
                    continue;
                }
                if (attention) {
                    require(i+1 < end && source.ops[i+1].name.starts_with("combine_"), "unpaired attention");
                    if (wide && name == "attend_64" && matrixSwa) {
                        if (swaSp) {
                            dest.ops.push_back({gpu.resolve("batched_values_sp_64"),width+511,1,512,Size::Fixed,
                                                {input,op.args[2],matrixW},"batched_values_sp_64"});
                            if (v2) {
                                // Write the value projection's packed input directly.
                                tiledInput = i+2 < end && matrixWidth(source.ops[i+2], width) ? i+2 : 0;
                                const string name = tiledInput ? "batched_matrix_tile_sp_64" : "batched_matrix_pack_sp_64";
                                dest.ops.push_back({gpu.resolve(name),4,1,512,Size::Fixed,
                                                    {absorbed,rope,op.args[2],input,matrixW,op.args[5],q,d},name,0,width});
                                ++i;
                                first = i+1;
                                continue;
                            }
                            dest.ops.push_back({gpu.resolve("batched_matrix_sp_64"),4,1,512,Size::Fixed,
                                                {absorbed,rope,op.args[2],input,matrixW,op.args[5],query},"batched_matrix_sp_64",0,width});
                        } else {
                            dest.ops.push_back({gpu.resolve("batched_values_64"),width+511,1,512,Size::Fixed,
                                                {input,op.args[2],matrixW},"batched_values_64"});
                            dest.ops.push_back({gpu.resolve("batched_matrix_64"),4,1,512,Size::Fixed,
                                                {absorbed,rope,op.args[2],input,matrixW,op.args[5],query},"batched_matrix_64",0,width});
                        }
                        dest.ops.push_back({gpu.resolve("pack_32768"),256,1,128,Size::Fixed,
                                            {query,q,d},"pack_32768",0,width});
                    } else if ((wide || (verify && !split)) && name == "attend_64" && !shortWindow) {
                        // Parallel head reduction wins even during ramp-up
                        // on full 128-row tiles. Pair rows for short tails.
                        // Verification uses it to keep partials in LDS: written
                        // to memory, they slow the output projection after it.
                        const bool heads = verify || saturated || width>=128;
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
                    } else if (wide && name == "attend_32" && sparseWmma) {
                        dest.ops.push_back({gpu.resolve("sparse_wmma_u_d16"), 2, 1, 256, Size::Fixed,
                                            {op.args[0], op.args[1], op.args[2], op.args[4], op.args[5], q, d},
                                            "sparse_wmma_u_d16", 0, width});
                    } else if (wide && name == "attend_32" && sparseFused) {
                        dest.ops.push_back({gpu.resolve("batched_fs2_g4_d4_32"), 1, 1, 256, Size::Fixed,
                                            {op.args[0], op.args[1], op.args[2], op.args[4], op.args[5], q, d},
                                            "batched_fs2_g4_d4_32", 0, width});
                    } else {
                        // Partial results take up to 4.2 MB a row. Keep a pass
                        // inside the 32 MB cache until combine has read them.
                        // Verification halves four or more rows, so less is
                        // left to write back during the output projection.
                        const unsigned span = wide ? (saturated ? 4 : 8) :
                            verify && width > 3 ? (width+1)/2 : attentionRows;
                        if (split) {
                            emit(i,i+2,0,split);
                            emit(i,i+2,split,width-split);
                        } else for (unsigned base = 0; base < width; base += span)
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
                const char* sharing = wide ? "_group" : width >= 3 && width <= 8 ? "_quad" : "_pair";
                if (pairGate) {
                    string schedule = "b" + to_string(width) + (wide ? "_expert_bucket" : string("_expert") + sharing);
                    dest.ops.push_back({gpu.resolve(schedule), wide ? 512u : width*16, 1, wide ? std::min(width,1024u) : 32u,
                                        Size::Fixed, {ids, routes}, schedule});
                    const string jobSuf = (matrixExperts && bigJobs) ? "_j512" : "";
                    if (matrixExperts) dest.ops.push_back({gpu.resolve("expert_offsets" + jobSuf),512,1,32,Size::Fixed,
                                                      {routes,matrixW},"expert_offsets" + jobSuf});
                    // The gate projection is dead after route_pack. Reuse its
                    // plane for inputs; matrixW holds offsets and gate output.
                    const bool sumsQ5 = q5Sums && !name.ends_with("iq4");
                    const string gatherName = (bigJobs && sumsQ5) ? "expert_gather_sums" : "expert_gather";
                    if (matrixExperts) dest.ops.push_back({gpu.resolve(gatherName),3,512,256,Size::Fixed,
                                                      {routes,matrixW,latentQ,latentD,hidden},gatherName});
                }
                if (matrixExperts && name=="pack_24576") {
                    first = i+1;
                    continue;
                }
                if (split && (name.starts_with("store_") || name.starts_with("short_"))) {
                    emit(i,i+1,0,split);
                    emit(i,i+1,split,width-split);
                    first = i+1;
                    continue;
                }
                // The residual update writes 0.4 MB a row that the next mix reads
                // back. Alternate them while those rows are still in cache.
                const unsigned mixRows = 256;
                if (!verify && width > mixRows && (name == "mix_post_hc" || name == "mix_post_ffn_hc") && i+1 < end &&
                    (source.ops[i+1].name == "mix_pre" || source.ops[i+1].name == "mix_packed")) {
                    for (unsigned base = 0; base < width; base += mixRows) for (size_t j : {i, i+1}) {
                        auto& part = dest.ops.emplace_back(source.ops[j]);
                        for (auto& arg : part.args) if (strides.contains(arg)) arg = row(arg, base);
                        part.rows = std::min(mixRows, width-base);
                    }
                    first = ++i + 1;
                    continue;
                }
                auto& cmd = dest.ops.emplace_back(op);
                if (wide && (name=="bfmv_3072_512" || (v2 && name=="bfmv_1024_2048"))) {
                    // Wide steps are multiples of 32 rows; eight share a wave.
                    const bool router = name=="bfmv_3072_512";
                    cmd.name = router ? "bfmv_router" : "bfmv_ix_blocked";
                    cmd.fn = gpu.resolve(cmd.name);
                    cmd.x = router ? 16 : 64;
                    cmd.y = 1;
                    cmd.threads = 128;
                    cmd.rows = width/8;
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
                            const bool sumsUse = bigJobs && q5Sums && !name.ends_with("iq4");
                            cmd.name += string("_wmma") + (bigJobs ? "_j512" : "") + (sumsUse ? "_sums" : "");
                            cmd.x = pairGate ? 48 : 96;
                            cmd.threads = name.ends_with("iq4") ? (pairGate ? 512 : 128) : (pairGate ? 1024 : 256);
                            if (pairGate) cmd.args = {op.args[0],op.args[1],routes,hidden,matrixW};
                            else cmd.args = {op.args[0], routes, matrixW, down, sumsUse ? hidden : nullptr};
                        } else cmd.name += sharing;
                        cmd.fn = gpu.resolve(cmd.name);
                        cmd.args[pairGate ? 2 : 1] = routes;
                        if (wide) {
                            cmd.y = matrixExperts ? (bigJobs ? 512+width/32 : 512+width/8) : 512;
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
        dest.commit = std::find_if(dest.ops.rbegin(), dest.ops.rend(), [](const Dispatch& op) {
            return op.name.starts_with("store_") || op.name.starts_with("hy4_ix_pool");
        }).base() - dest.ops.begin();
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
    // DFly2.1 proposes from the anchor row itself, so N proposals need N rows.
    // The block is causal: a second row never changes the first proposal.
    void buildDraft(int count, Ptr lists, Ptr block) {
        const int width = b6 ? count+1 : std::max(count, 2);
        auto& program = draft[active][count-1];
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
            string kernel = t.palette ? "pal_qmv_" : t.heads == 1 ? "qmv_" : "heads_";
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
        for (int s = 1; !b6 && s < std::min(width, 3); ++s)
            op("df_fuse", 12, 256, {row(x,s), delta, weights.get(prefix+"gate"+to_string(s)).data});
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
        if (!b6) {
            correctLogits(program, width, count);
            return;
        }
        {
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
            norm(row(x,s+1), "norm", delta);
            prefix += "hidden_correction.";
            pair(delta, "hidden_norm", up, "embed_norm");
            // Single-row draft operations do not use WMMA projection scratch.
            mv("gate_proj", 6144, 3072, matrixW);
            mv("up_proj", 6144, 3072, matrixX);
            correctAttention(s+1, lists, block);
            prefix = top + "hidden_correction.";
            op("swiglu_3072", 12, 256, {matrixW, matrixX, q, d});
            mv("down_proj", 3072, 3072, residual);
            op("df_add", 12, 256, {delta, residual});
            op("pack_3072", 24, 128, {delta, q, d});
            prefix.clear();
            Ptr probability = static_cast<char*>(row(input,s))+offsetof(Input,probability);
            if (shortHead.weight) {
                op("pal_qmv_3072_" + to_string(shortHead.rows), shortHead.rows, 32, {shortHead.weight, q, d, logits});
                op("short_tiles", shortHead.rows/512, 512, {logits, best, indices});
                op("short_pick", 1, 512, {best, indices, shortHead.device, logits, row(result,s), probability});
            } else {
                mv("output", 3072, vocab, logits);
                op("head_tiles", 236, 512, {logits, best, indices});
                op("head_pick", 1, 256, {best, indices, row(result,s)});
                op("df_conf", 1, 512, {logits, row(result,s), probability});
            }
            program.end[s] = plan->ops.size();
        }
    }
    // DFly2.1 reads the vocabulary head once for the whole block. Each proposal
    // then adds a rank-128 update that depends on the token before it.
    void correctLogits(DraftPlan& program, int width, int count) {
        const string top = "model.dfly_layers.";
        auto norm = [&](Ptr src, const string& name, Ptr dst, Ptr codes, Ptr scale) {
            op("df_norm", 1, 512, {src, f(name,3072), dst, codes, scale});
        };
        prefix = top;
        for (int s = 0; s < width; ++s) norm(row(x,s), "final_norm", row(delta,s), row(q,s), row(d,s));
        const int rows = shortHead.weight ? shortHead.rows : vocab;
        op("b"+to_string(width)+"_pal_qmv_3072_"+to_string(rows), rows/4, 128,
           {shortHead.weight ? shortHead.weight : weights.get("output.weight").data, q, d, logits});
        prefix = top + "logit_correction.";
        for (int s = 0; s < count; ++s) {
            Ptr state = s ? static_cast<char*>(row(input,s-1))+offsetof(Input,token) : input;
            op("df_embed", 24, 128, {weights.get("token_embd.weight").data, state, up});
            norm(row(delta,s), "hidden_norm", residual, q, d);
            norm(up, "embed_norm", residual, static_cast<char*>(q)+3072, static_cast<float*>(d)+96);
            mv("gate_proj", 6144, 3072, matrixW);
            mv("up_proj", 6144, 3072, matrixX);
            op("swiglu_3072", 12, 256, {matrixW, matrixX, q, d});
            mv("down_proj", 3072, 128, residual);
            op("d21_low", 1, 128, {residual, static_cast<float*>(weights.get(prefix+"slot_scale").data)+s, row(delta,s),
                weights.get(top+"confidence_head.proj.weight").data, weights.get(top+"confidence_head.proj.bias").data,
                static_cast<char*>(row(input,s))+offsetof(Input,probability), q, d});
            op("d21_tiles_"+to_string(rows), rows/512, 512,
               {shortHead.weight ? shortHead.correction : correctionHead(), q, d, static_cast<float*>(logits)+size_t(s)*rows, best, indices});
            if (shortHead.weight) op("d21_pick", 1, 128, {best, indices, shortHead.device, row(result,s)});
            else op("head_pick", 1, 256, {best, indices, row(result,s)});
            program.end[s] = plan->ops.size();
        }
        prefix.clear();
    }
public:
    size_t reused = 0;
    std::unique_ptr<Vision> vision;
    Decoder(const fs::path& modules, const fs::path& pack, int context, const fs::path& drafter, bool prefixDrafter,
            int limit, bool images, bool dual) :
        gpu(modules, images), weights(gpu, pack, context * (dual ? 2 : 1), 3 + (images ? 2 : 0) +
                                    (drafter.empty() ? 0 : prefixDrafter ? 4 : 1)),
        eg(pack.string(), weights.table.string(), weights.tableOffset), capacity(context),
        dfly(!drafter.empty()), b6(prefixDrafter), depth(limit) {
        float freq[32];
        for (int i = 0; i < 32; ++i) freq[i] = powf(powf(1e7f, -2.f / 64), float(i));
        check(hipMemcpy(sinksFreq, freq, sizeof(freq), hipMemcpyHostToDevice), "position frequencies");
        strides.emplace(input, sizeof(Input));
        strides.emplace(result, sizeof(Input));
        for (unsigned id = 0; id < (dual ? 2u : 1u); ++id) {
            activate(id);
            history.reserve(capacity);
            build(shortContext[id], false, true);
            if (context > 128) build(early[id], false, false);
            if (context > int(indexedLimit)) build(sparse[id], true, false);
            if (dual) sessions[id].feature = gpu.alloc(3072*sizeof(float));
        }
        if (dual) for (int i=0; i<Weights::layers; ++i) {
            auto& a = banks[0][i]; auto& b = banks[1][i];
            secondBank.emplace(a.cache,b.cache);
            if (a.ring) secondBank.emplace(a.ring,b.ring);
            if (a.pooled) {
                secondBank.emplace(a.pooled,b.pooled);
                secondBank.emplace(a.half,b.half);
                secondBank.emplace(a.flat,b.flat);
            }
            if (a.picks != keys) secondBank.emplace(a.picks,b.picks);
        }
        activate(0);
        if (dfly) {
            if (b6) loadB6(weights, gpu, drafter);
            else loadDFly21(weights, gpu, drafter);
            if (envSize("HY4_NATIVE_DRAFT_VOCAB")) loadDraftVocab(modules/"draft_vocab.txt");
            Ptr lists = gpu.alloc((indexedLimit+maxDraft+2) * sizeof(int));
            Ptr block = b6 ? gpu.alloc((b6Depth+1)*576*2) : nullptr;
            for (unsigned id = 0; id < (dual ? 2u : 1u); ++id) {
                activate(id);
                for (int n = 1; n <= depth; ++n) buildDraft(n, lists, block);
            }
            activate(0);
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
        auto& plans = pos + rows <= 128 ? shortContext[active] : pos < indexedLimit ? early[active] : sparse[active];
        auto& current = !tiled ? plans.single : verify ? plans.verify[rows-2] :
                        plans.prefill[std::lower_bound(prefillWidths.begin(), prefillWidths.end(), rows) - prefillWidths.begin()];
        const size_t count = predict ? current.ops.size() : tiled ? current.commit : current.head;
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
                if (images && cmd.name == "embed") {
                    // Picture rows are already in place.
                    for (unsigned s = cmd.slot; s < cmd.slot+cmd.rows; ++s) if (staging.host[s].token != vision->pad) {
                        Dispatch one = cmd;
                        one.rows = 1;
                        one.args[1] = row(input,s);
                        one.args[2] = row(x,s);
                        one.launch(gpu.stream, pos);
                    }
                    continue;
                }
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
    struct Tile { size_t n; unsigned padding; };
    Tile nextTile(size_t remaining, unsigned width) const {
        size_t room = std::min(remaining, size_t(width));
        if (history.size() < indexedLimit) {
            room = std::min(room, indexedLimit-history.size());
            if (history.size() < 128 && room < 192) room = std::min(room,128-history.size());
        }
        auto upper = std::upper_bound(prefillWidths.begin(), prefillWidths.end(), room);
        size_t n = upper == prefillWidths.begin() ? 1 : upper[-1];
        const unsigned end = history.size()<indexedLimit ? std::min(unsigned(capacity),indexedLimit) : unsigned(capacity);
        if (room==remaining && room!=n && upper!=prefillWidths.end() && *upper>=384 &&
            *upper<=width && *upper-room<=31 && history.size()+*upper <= end)
            return {room,unsigned(*upper-room)};
        return {n,0};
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
        sessions[active].listed = std::min(sessions[active].listed, reused);
        const auto fullPrompt = prompt;
        prompt = prompt.subspan(reused);
        imageStart = images ? images->first() : SIZE_MAX;
        imageKey = images ? std::move(images->key) : std::vector<uint8_t>{};
        int next = -1;
        size_t reportAt = reused + 128;
        // A resumed prompt may start off the wider tile boundaries.
        while (!prompt.empty()) {
            if (requests && requests->cancelled()) return -1;
            auto [n,padding] = nextTile(prompt.size(),width);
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
        ++draftCalls;
        if (shortHead.weight) listContext(token);
        auto& program = draft[active][limit-1];
        auto* host = staging.host;
        host->start = history.size();
        host->source = lastSlot;
        host[batch-1].pos = host->start - 1;
        for (int i = 0; i <= limit; ++i) {
            host[i].pos = host->start + i;
            host[i].token = i ? 120009 : token;
        }
        program.work.ops[program.feature].args[0] = sessions[active].feature ? sessions[active].feature : row(act,lastSlot);
        // Avoid paying for another correction after a low-confidence pick.
        size_t dispatched = 0;
        int count = 0;
        float confidence = 1;
        while (count < limit) {
            const size_t end = program.end[count];
            if (dispatched < end) {
                const auto segStart = Clock::now();
                while (dispatched < end) program.work.ops[dispatched++].launch(gpu.stream, host->start);
                gpu.finish();
                const double segMs = std::chrono::duration<double, std::milli>(Clock::now()-segStart).count();
                draftSegMs[std::min(count, 15)] += segMs;
                draftSegCount[std::min(count, 15)] += 1;
                draftSyncs += 1;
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
            // The drafters and lookup propose point masses. A target draw equal to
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
    struct Stream {
        Sampler sampler;
        std::vector<int> prompt;
        unsigned id = 0, count = 0, sent = 0, cached = 0, joint = 0, solo = 0;
        int token = -1;
        bool draftEnabled = true, started = false, done = false;
        Stats stats;
        Clock::time_point start = Clock::now(), first;
        void finish(const char* reason) {
            using Ms = std::chrono::duration<double,std::milli>;
            const auto now = Clock::now();
            if (token < 0) first = now;
            std::cout << "DONE " << id << ' ' << reason << ' ' << sent << ' ' << cached << ' '
                      << Ms(first-start).count() << ' ' << Ms(now-first).count() << ' ' << joint << ' '
                      << solo << ' ' << stats.accepted << ' ' << stats.offered << std::endl;
            done = true;
        }
        void send(int t) {
            require(t>=0 && t<vocab,"invalid dual pick");
            if (token<0) first = Clock::now();
            token = t;
            if (t==eos) return finish("stop");
            std::cout << "T " << id << ' ' << t << std::endl;
            if (++sent == count) finish("length");
        }
    };
    void fill(Stream& s, unsigned width) {
        activate(s.id);
        if (!s.started) {
            auto hit = std::mismatch(s.prompt.begin(),s.prompt.end()-1,history.begin(),history.end());
            s.cached = hit.first-s.prompt.begin();
            if (written>ringRows && written-ringRows+windowRows>s.cached) s.cached = 0;
            if (!s.cached) written = 0;
            history.resize(s.cached);
            sessions[active].listed = std::min(sessions[active].listed, size_t(s.cached));
            s.started = true;
        }
        auto rest = std::span(s.prompt).subspan(history.size());
        auto [n,pad] = nextTile(rest.size(),width);
        const bool last = n==rest.size();
        step(rest.first(n),last,false,nullptr,pad);
        if (last) {
            s.send(firstPick(s.sampler));
            if (!s.done && s.draftEnabled) saveAnchor();
        }
    }
    void alone(Stream& s, Confidence floor) {
        activate(s.id);
        int next[maxDraft+1];
        unsigned room = std::min(s.count-s.sent,unsigned(depth+1));
        int n = advance(s.token,{next,room},s.draftEnabled ? "spec=1" : "spec=0",floor,s.stats,s.sampler);
        ++s.solo;
        for (int i=0; i<n && !s.done; ++i) s.send(next[i]);
        if (!s.done && s.draftEnabled) saveAnchor();
    }
    // Compare the live KV rows and complete pool tiles of two sessions that
    // hold the same tokens. Any difference in a layer's output reaches the
    // next layer's keys, so this checks the whole trunk bit for bit.
    void compareBanks() {
        activate(0);
        const size_t n = history.size();
        require(n && history == sessions[1].parked, "sessions hold different tokens");
        std::vector<char> a, b;
        auto same = [&](Ptr x, Ptr y, size_t bytes) {
            a.resize(bytes); b.resize(bytes);
            check(hipMemcpy(a.data(),x,bytes,hipMemcpyDeviceToHost),"compare bank 0");
            check(hipMemcpy(b.data(),y,bytes,hipMemcpyDeviceToHost),"compare bank 1");
        };
        constexpr size_t rowBytes = 576*2;
        size_t bytes = 0;
        int bad = 0, firstBad = -1;
        for (int i=0; i<Weights::layers; ++i) {
            auto &x = banks[0][i], &y = banks[1][i];
            bool ok = true;
            if (x.pooled) {
                same(x.cache,y.cache,n*rowBytes);
                ok = a==b;
                bytes += a.size();
                if (n>=128) {
                    same(x.pooled,y.pooled,n/128*32*128*sizeof(float));
                    ok &= a==b;
                    bytes += a.size();
                }
            } else {
                same(x.cache,y.cache,ringRows*rowBytes);
                for (size_t p = n>windowRows ? n-windowRows : 0; p<n; ++p)
                    ok &= !std::memcmp(a.data()+p%ringRows*rowBytes,b.data()+p%ringRows*rowBytes,rowBytes);
                bytes += std::min<size_t>(n,windowRows)*rowBytes;
            }
            if (!ok) { ++bad; if (firstBad<0) firstBad = i; }
        }
        std::cout << "CMP " << n << ' ' << bytes << ' ' << bad << ' ' << firstBad << std::endl;
    }
    void capture(bool on) {
        if (!on) { trace.close(); return; }
        if (!tracedIds) tracedIds = gpu.alloc(routeLayers*6*16*sizeof(int));
        trace.open("dual_routes.bin",std::ios::binary);
        require(bool(trace),"route capture open");
    }
    // Share projections and routed FFNs only. Each cache-bearing dispatch
    // uses its own positions, cache bank and a contiguous slice of scratch.
    void together(Stream& a, Stream& b, Confidence floor) {
        Stream* stream[] = {&a,&b};
        unsigned pos[2], width[2], mask = 0;
        int window[2][maxDraft+1];
        for (auto s : stream) {
            activate(s->id);
            const unsigned p = pos[active] = history.size();
            if (p>=indexedLimit) mask |= 1u<<active;
            const unsigned end = p<128 ? 128 : p<indexedLimit ? indexedLimit : unsigned(capacity);
            width[active] = std::min({end-p,s->count-s->sent,s->draftEnabled ? 3u : 1u});
        }
        // Give unused rows to the peer. Never cross a plan boundary, even
        // for proposals that will subsequently be rejected.
        for (auto s : stream) {
            const unsigned id = s->id, p = pos[id];
            const unsigned end = p<128 ? 128 : p<indexedLimit ? indexedLimit : unsigned(capacity);
            unsigned room = std::min({end-p,s->count-s->sent,6-width[1-id]});
            window[id][0] = s->token;
            activate(id);
            width[id] = 1;
            if (s->draftEnabled && room>1) width[id] += propose(s->token,room-1,floor,window[id]+1);
        }
        const unsigned split = width[0], rows = split+width[1];
        const bool shortBoth = pos[0]+split<=128 && pos[1]+width[1]<=128;
        activate(0);
        auto& current = jointPlans[{split,rows,mask,unsigned(shortBoth)}];
        if (current.ops.empty()) {
            Plan source;
            schedule(source,mask!=0,shortBoth,true);
            tile(source,current,rows,true,shortBoth,false,split,mask);
        }
        for (unsigned id : {0u,1u}) {
            activate(id);
            for (unsigned j=0; j<width[id]; ++j) {
                unsigned slot = (id ? split : 0)+j;
                auto& host = staging.host[slot];
                host.pos = history.size();
                host.token = window[id][j];
                history.push_back(host.token);
                for (int m=0; m<4; ++m) eg.prepare(1+10*m,history,host.rows[m].data(),slot,rows);
            }
            written = std::max(written,history.size());
        }
        eg.submit(rows);
        unsigned captured = 0;
        size_t i = 0;
        for (int section=0; section<=4; ++section) {
            const size_t end = section<4 ? current.rows[section] : current.ops.size();
            for (; i<end; ++i) {
                auto& cmd = current.ops[i];
                // Grid extents use absolute session positions, not scratch offsets.
                unsigned p = cmd.slot<split ? pos[0]+cmd.slot : pos[1]+(cmd.slot-split);
                cmd.launch(gpu.stream,p,true);
                if (trace.is_open() && cmd.name=="route_pack") {
                    require(captured<routeLayers,"too many route layers");
                    check(hipMemcpyAsync(static_cast<int*>(tracedIds)+captured++*rows*16,ids,rows*16*sizeof(int),
                                         hipMemcpyDeviceToDevice,gpu.stream),"capture routes");
                }
            }
            if (section<4) eg.wait(section);
        }
        gpu.finish();
        if (trace.is_open()) {
            require(captured==routeLayers,"missing route layer");
            int picked[routeLayers*6*16];
            const size_t bytes = captured*rows*16*sizeof(int);
            check(hipMemcpy(picked,tracedIds,bytes,hipMemcpyDeviceToHost),"read routes");
            const unsigned header[] = {split,rows};
            trace.write(reinterpret_cast<const char*>(header),sizeof(header));
            trace.write(reinterpret_cast<const char*>(picked),bytes);
            require(bool(trace),"route capture write");
        }
        for (auto s : stream) {
            const unsigned id = s->id, base = id ? split : 0;
            activate(id);
            unsigned keep = 0;
            ++s->joint;
            s->stats.offered += width[id]-1;
            for (;;) {
                int t = pick(s->sampler,base+keep,pos[id]+keep+1);
                s->send(t);
                if (s->done || keep+1==width[id] || t!=window[id][keep+1]) break;
                ++keep;
                ++s->stats.accepted;
            }
            history.resize(pos[id]+1+keep);
            lastSlot = base+keep;
            if (!s->done && s->draftEnabled) saveAnchor();
        }
    }
    void metrics() const {
        if (timing && draftCalls) {
            std::cerr << "draftseg calls=" << draftCalls << " syncs=" << draftSyncs;
            for (int c = 0; c < 16; ++c)
                if (draftSegCount[c])
                    std::cerr << " s" << c << "=" << draftSegMs[c] << "ms/" << draftSegCount[c];
            std::cerr << '\n';
        }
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

// Tagged native protocol. Admission and cancellation occur only at completed
// GPU work boundaries. No two host threads ever submit to the same scratch.
static void serveDual(Decoder& model, int ctx, Decoder::Confidence floor) {
    Requests requests;
    std::unique_ptr<Decoder::Stream> slots[2];
    std::cout << "READY " << ctx << " dual" << std::endl;
    unsigned turn = 0;
    for (;;) {
        for (auto& s : slots) if (s && s->done) s.reset();
        while ((!slots[0] && !slots[1]) || requests.available()) {
            string line;
            if (!requests.next(line)) return;
            std::istringstream read(line);
            string cmd, field, extra;
            unsigned id;
            if (!(read>>cmd>>id) || id>1) { std::cout << "ERR slot" << std::endl; continue; }
            if (cmd=="CMP" && !slots[0] && !slots[1] && !(read>>extra)) {
                model.compareBanks();
                continue;
            }
            if (cmd=="TRACE" && !slots[0] && !slots[1] && !(read>>extra)) {
                model.capture(id);
                std::cout << "TRACE " << id << std::endl;
                continue;
            }
            if (cmd=="STOP" && !(read>>extra)) {
                if (slots[id]) { slots[id]->finish("cancel"); slots[id].reset(); }
                continue;
            }
            if (cmd!="GEN" || slots[id]) { std::cout << "ERR " << id << " busy or invalid" << std::endl; continue; }
            auto s = std::make_unique<Decoder::Stream>();
            s->id = id;
            bool ok = bool(read>>s->count) && s->count && s->count<=unsigned(ctx);
            while (ok && read>>field) {
                auto eq = field.find('=');
                if (eq==string::npos) break;
                std::string_view key(field.data(),eq), value(field.data()+eq+1,field.size()-eq-1);
                if (key=="spec") { ok = value=="0" || value=="1"; s->draftEnabled = value=="1"; }
                else ok = !key.starts_with("think_") && s->sampler.option(key,value);
            }
            if (ok && read && !(read>>extra)) s->prompt = parseIds(field);
            if (s->prompt.empty() || s->prompt.size()+s->count>size_t(ctx) || !s->sampler.start(vocab,true)) {
                std::cout << "ERR " << id << " options or context" << std::endl;
                continue;
            }
            slots[id] = std::move(s);
        }
        auto a = slots[0].get(), b = slots[1].get();
        if (!a || !b) {
            auto& only = *(a ? a : b);
            if (only.token<0) model.fill(only,batch);
            else model.alone(only,floor);
        } else if (a->token>=0 && b->token>=0) model.together(*a,*b,floor);
        else if (a->token<0 && b->token<0) {
            auto& current = *slots[turn++%2];
            model.fill(current,512);
            // Give the peer a chance to finish prefill before spending a
            // full solo draft window on a possibly very short answer.
            if (current.token>=0) turn = 0;
        } else {
            auto& ready = *(a->token>=0 ? a : b);
            auto& waiting = *(a->token<0 ? a : b);
            if (!waiting.started) turn = 0;
            if (turn++%2) model.alone(ready,floor);
            else model.fill(waiting,64);
        }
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
    bool b6 = false, frontend = false, images = false, dual = false;
    std::string rgb, size, output;
    std::string drafter;
    int depth = -1;
    native::Decoder::Confidence floor{0.6f, 0.f};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack = argv[++i];
        else if (a == "--max-context" && i + 1 < argc) ctx = std::stoi(argv[++i]);
        else if ((a == "--dfly21" || a == "--dfly2-b6") && i + 1 < argc) {
            native::require(drafter.empty(), "select only one drafter");
            b6 = a == "--dfly2-b6";
            drafter = argv[++i];
            native::require(!drafter.empty(), "expected a drafter directory");
        }
        else if (a == "--draft" && i + 1 < argc) {
            depth = std::stoi(argv[++i]);
            native::require(depth >= 1, "invalid draft depth");
        }
        else if (a == "--draft-floor" && i + 1 < argc) floor.token = std::stof(argv[++i]);
        else if (a == "--prefix-floor" && i + 1 < argc) floor.prefix = std::stof(argv[++i]);
        else if (a == "--frontend") frontend = true;
        else if (a == "--dual") dual = true;
        else if (a == "--vision") images = true;
        else if (a == "--encode-image" && i + 1 < argc) rgb = argv[++i];
        else if (a == "--size" && i + 1 < argc) size = argv[++i];
        else if (a == "--dump-image" && i + 1 < argc) output = argv[++i];
        else if (a == "--logits" && i + 1 < argc) {
            dump.open(argv[++i], std::ios::binary);
            native::require(bool(dump), "cannot open logit output");
        }
        else if (a != "--serve") throw std::runtime_error("usage: hy4 --pack DIR (--encode-image RGB --size WxH --dump-image FILE | --serve [--frontend] [--vision] [--max-context N] [--dfly21 DIR | --dfly2-b6 DIR] [--draft 1..7 (B6: 1..5)] [--draft-floor 0..1] [--prefix-floor 0..1])");
    }
    native::require(!pack.empty() && ctx >= 2 && ctx <= 1048576, "invalid pack or context");
    const int limit = b6 ? native::b6Depth : native::maxDraft;
    if (depth < 0) depth = limit;
    native::require(depth <= limit && floor.token >= 0 && floor.token <= 1 && floor.prefix >= 0 && floor.prefix <= 1,
                    "invalid draft depth or confidence");
    const auto modules = std::filesystem::canonical("/proc/self/exe").parent_path();
    if (!rgb.empty()) {
        native::Device gpu(modules, true);
        native::Vision(gpu, pack).dump(rgb, size, output);
        return 0;
    }
    native::require(!dual || (b6 && !images && !frontend && !dump.is_open() && ctx <= 262144 && depth == 5),
                    "--dual requires B6 depth 5, native text protocol and <=262144 tokens per slot");
    native::Decoder model(modules, pack, ctx, drafter, b6, depth, images, dual);
    if (dual) native::serveDual(model, ctx, floor);
    else native::serve(model, ctx, dump, !drafter.empty(), b6, depth, floor, frontend);
} catch (const std::exception& e) {
    std::cerr << "hy4: " << e.what() << '\n';
    return 1;
}
