// Pass the native module directory as argv[1]. No weights or Decoder needed.
#include "../native/sampling.hpp"

using namespace native;
using Options = std::initializer_list<std::pair<std::string_view, std::string_view>>;
constexpr int vocab = 120832;

int main(int argc, char** argv) try {
    require(argc == 2, "usage: native_sample MODULE_DIR");
    Device gpu(argv[1]);
    Ptr deviceRow = gpu.alloc(vocab * sizeof(float));
    Sampler inactive;
    require(inactive.option("penalty_last_n", "0") && inactive.option("penalty_repeat", "2") &&
            inactive.start(vocab) && inactive.pick(gpu, nullptr, {}, 81) == 81, "inactive greedy pick");

    std::vector<float> logits(vocab), row(vocab);
    auto compare = [&](string name, Options options, std::vector<int> history, int draws = 24) {
        Sampler reference, sampler;
        for (auto [key, value] : options) {
            require(reference.option(key, value) && sampler.option(key, value), name + ": option " + string(key));
        }
        require(reference.start(vocab) && sampler.start(vocab, true), name + ": sampler start");
        check(hipMemcpy(deviceRow, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice), "test logits");
        const int greedy = std::max_element(logits.begin(), logits.end()) - logits.begin();
        std::vector<double> times;
        for (int i = 0; i < draws; ++i) {
            row = logits;
            const int expected = reference.draw(row, history);
            auto start = Clock::now();
            const int actual = sampler.pick(gpu, deviceRow, history, greedy);
            if (i) times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
            require(actual == expected, name + " draw " + to_string(i) + ": CPU " + to_string(expected) +
                    ", GPU " + to_string(actual));
            history.push_back(expected);
        }
        std::sort(times.begin(), times.end());
        std::cout << name << ": " << draws << " matched, median " << times[times.size()/2] << " us\n";
    };

    // Both radix cuts cross a large tie, and -0 must rank exactly like +0.
    for (int i = 0; i < vocab; ++i) logits[i] = i % 2 ? 0.f : -0.f;
    compare("flat", {{"temperature", "1"}, {"seed", "382"}}, {}, 64);
    // All global winners can be in one tile, even in the same three waves.
    std::fill(logits.begin(), logits.end(), -30.f);
    for (int i = 0; i < 96; ++i) logits[vocab-1-i] = (i % 19) * 0.125f;
    compare("cluster", {{"temperature", "1.1"}, {"top_k", "64"}, {"seed", "313"}}, {});
    compare("top-p", {{"temperature", "0.7"}, {"top_k", "37"}, {"top_p", "0.61"}, {"seed", "91"}}, {});
    compare("min-p", {{"temperature", "0.63"}, {"min_p", "0.67"}, {"top_p", "0.99"}, {"seed", "91"}}, {});

    // Signed near-ties distributed over every tile and both ends of the row.
    std::mt19937 rng(31);
    for (float& x : logits) x = -1.f - float(rng() % 65536) * 0.0001f;
    logits[0] = logits[2047] = logits[2048] = logits.back() = -0.75f;
    const std::vector<int> tail{0, 2047, 2047, 2048, vocab-1, 0, 2048};
    compare("negative", {{"temperature", "0.3"}, {"seed", "1"}}, tail);
    compare("negative-other-seed", {{"temperature", "0.3"}, {"seed", "18446744073709551615"}}, tail);
    compare("sliding", {{"temperature", "0.35"}, {"top_k", "11"}, {"seed", "3"}, {"penalty_repeat", "1.32"},
                        {"penalty_last_n", "5"}, {"penalty_freq", "0.01"}, {"penalty_present", "0.1"}}, tail);
    compare("greedy-penalties", {{"penalty_repeat", "1.25"}, {"penalty_last_n", "4"}}, tail, 8);
    for (float& x : logits) x += 2.f;
    std::vector<int> longHistory(65536);
    std::iota(longHistory.begin(), longHistory.end(), 0);
    longHistory.insert(longHistory.end(), tail.begin(), tail.end());
    compare("whole-history", {{"temperature", "0.21"}, {"seed", "810"}, {"penalty_last_n", "-1"},
                              {"penalty_repeat", "1.25"}, {"penalty_freq", "0.1"}, {"penalty_present", "0.1"}}, longHistory);
    compare("frequency-boost", {{"temperature", "0.28"}, {"seed", "9"}, {"penalty_freq", "-0.09"},
                                {"penalty_last_n", "-1"}, {"top_p", "0.81"}, {"min_p", "0.13"}}, tail);
    compare("k=1", {{"temperature", "1"}, {"top_k", "1"}, {"seed", "77"}}, tail, 3);
    compare("p=0", {{"temperature", "1"}, {"top_p", "0"}, {"seed", "77"}}, tail, 3);
    compare("wide fallback", {{"temperature", "1"}, {"top_k", "65"}, {"seed", "11"}}, tail, 3);
    compare("unbounded fallback", {{"temperature", "1"}, {"top_k", "0"}, {"seed", "11"}}, tail, 3);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
