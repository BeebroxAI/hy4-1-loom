#pragma once
#include "device.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace native {
template<class T> bool number(std::string_view s, T& value) {
    const auto end = s.data()+s.size();
    const auto result = std::from_chars(s.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end && std::isfinite(value);
}

class Sampler {
    double temperature = 0, topP = 1, minP = 0, repeat = 1, frequency = 0, presence = 0;
    int topK = 64, last = 64;
    uint64_t seed = 0;
    std::mt19937_64 rng;
    static constexpr int tiles = 59, tileSize = 2048, width = 64;
    int vocabulary = 0;
    // One coherent packet per active request. Only the CPU writes counts;
    // the device reads them directly on Strix and writes back one token.
    struct Packet {
        double params[7];
        int limit, result;
        int counts[tiles * tileSize];
    };
    struct FreeHost {
        void operator()(Packet* p) const { release(hipHostFree(p)); }
    };
    std::unique_ptr<Packet, FreeHost> host;
    Packet* device{};
    bool appendOnly = false;
    size_t counted = 0;
    std::vector<float> readback;
    std::vector<int> order;
    std::vector<double> mass;
    std::unordered_map<int, int> counts;
    bool penalized() const { return last && (repeat != 1 || frequency || presence); }
    void updateCounts(std::span<const int> history) {
        auto begin = [&](size_t n) { return last < 0 || n <= size_t(last) ? 0 : n - last; };
        auto* counts = host->counts;
        const auto first = begin(history.size());
        if (!appendOnly || !counted) {
            std::fill_n(counts, vocabulary, 0);
            for (int id : history.subspan(first)) ++counts[id];
        } else {
            // Only committed prefixes reach the decoder's sampler. Skip a
            // gap entirely if the new penalty window is disjoint.
            for (size_t i = begin(counted); i < std::min(first, counted); ++i) --counts[history[i]];
            for (int id : history.subspan(std::max(first, counted))) ++counts[id];
        }
        counted = history.size();
    }
public:
    int thinkBudget = 0, thinkEnd = -1;
    bool option(std::string_view k, std::string_view v) {
        if (k == "temperature") return number(v, temperature) && temperature >= 0;
        if (k == "seed") return number(v, seed);
        if (k == "top_k") return number(v, topK) && topK >= 0;
        if (k == "top_p") return number(v, topP) && topP >= 0 && topP <= 1;
        if (k == "min_p") return number(v, minP) && minP >= 0 && minP <= 1;
        if (k == "penalty_repeat") return number(v, repeat) && repeat > 0;
        if (k == "penalty_last_n") return number(v, last) && last >= -1;
        if (k == "penalty_freq") return number(v, frequency);
        if (k == "penalty_present") return number(v, presence);
        if (k == "think_budget") return number(v, thinkBudget) && thinkBudget > 0;
        if (k == "think_end") return number(v, thinkEnd) && thinkEnd >= 0;
        return false;
    }
    bool start(int vocab, bool committedPrefixes = false) {
        if ((thinkBudget > 0) != (thinkEnd >= 0) || thinkEnd >= vocab) return false;
        vocabulary = vocab;
        appendOnly = committedPrefixes;
        counted = 0;
        if (temperature) rng.seed(seed ? seed : std::random_device{}());
        return true;
    }
    int pick(Device& gpu, Ptr deviceRow, std::span<const int> history, int greedy) {
        if (!temperature && !penalized()) return greedy;
        if (vocabulary != tiles * tileSize || (temperature && (!topK || topK > width))) {
            readback.resize(vocabulary);
            check(hipMemcpyAsync(readback.data(), deviceRow, vocabulary * sizeof(float),
                                 hipMemcpyDeviceToHost, gpu.stream), "sampling logits");
            gpu.finish();
            return draw(readback, history);
        }
        if (!host) {
            Ptr mapped;
            check(hipHostMalloc(&mapped, sizeof(Packet), hipHostMallocMapped | hipHostMallocCoherent), "sampling packet");
            host.reset(static_cast<Packet*>(mapped));
            check(hipHostGetDevicePointer(&mapped, host.get(), 0), "sampling address");
            device = static_cast<Packet*>(mapped);
        }
        // Serialized on the model stream; no request retains any candidates.
        if (!gpu.sampleScratch) gpu.sampleScratch = gpu.alloc(tiles * width * 2 * sizeof(int));
        if (penalized()) updateCounts(history);
        const double uniform = temperature ? std::uniform_real_distribution<double>()(rng) : 0;
        const double params[] = {temperature ? temperature : 1, topP, minP, uniform, repeat, frequency, presence};
        std::copy_n(params, 7, host->params);
        host->limit = temperature ? topK : 1;
        const char* name = penalized() ? "sample_penalties" : "sample_tiles";
        Dispatch candidates{gpu.resolve(name), tiles, 1, 512, Size::Fixed,
                            {deviceRow, gpu.sampleScratch, device->params, device->counts}, name};
        Dispatch sample{gpu.resolve("sample_draw"), 1, 1, 512, Size::Fixed,
                        {gpu.sampleScratch, device->params, &device->limit, &device->result}, "sample_draw"};
        candidates.launch(gpu.stream, 0);
        sample.launch(gpu.stream, 0);
        gpu.finish();
        return host->result;
    }

    // In-place CPU oracle and the exact fallback for wider or unbounded top-k.
    int draw(std::span<float> logits, std::span<const int> history) {
        if (penalized()) {
            counts.clear();
            if (last > 0 && history.size() > size_t(last)) history = history.last(last);
            for (int id : history) ++counts[id];
            for (auto [id, n] : counts) {
                float& x = logits[id];
                x = (x > 0 ? x / repeat : x * repeat) - frequency*n - presence;
            }
        }
        if (!temperature) return std::max_element(logits.begin(), logits.end()) - logits.begin();
        order.resize(logits.size());
        mass.resize(topK ? std::min(size_t(topK), logits.size()) : logits.size());
        std::iota(order.begin(), order.end(), 0);
        auto higher = [&](int a, int b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        };
        if (mass.size() == order.size()) std::sort(order.begin(), order.end(), higher);
        else std::partial_sort(order.begin(), order.begin()+mass.size(), order.end(), higher);
        double total = 0;
        for (size_t i = 0; i < mass.size(); ++i)
            total += mass[i] = std::exp((double(logits[order[i]]) - logits[order[0]]) / temperature);
        double kept = 0;
        size_t n = 0;
        do {
            kept += mass[n++];
        } while (n < mass.size() && kept < total * topP && mass[n] >= minP);
        double u = std::uniform_real_distribution<double>(0, kept)(rng);
        for (size_t i = 0; i+1 < n; ++i) if ((u -= mass[i]) <= 0) return order[i];
        return order[n-1];
    }
};
} // namespace native
