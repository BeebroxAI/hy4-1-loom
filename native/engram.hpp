#pragma once

#include <atomic>
#include <bitset>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <exception>
#include <limits>
#include <memory>
#include <semaphore>
#include <span>
#include <thread>
#include <stdexcept>
#include <string>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

class Engram {
    static constexpr int modules = 4, order = 3, heads = 8, dim = 96;
    static constexpr int cols = (order - 1) * heads;
public:
    static constexpr int batch = 4096;
private:
    int fd;
    uint64_t base;
    int32_t pad, layers[modules];
    std::vector<int32_t> token_map;
    uint64_t mult[modules][order], primes[modules][cols], offsets[modules][cols];
    void* window = MAP_FAILED;
    size_t windowBytes = 0;
    uint64_t windowStart = 0;

    void read_row(uint64_t row, uint8_t* dst) const {
        const auto start = static_cast<off_t>(base + row * dim);
        for (int done = 0; done < dim;) {
            const ssize_t n = ::pread(fd, dst + done, dim - done, start + done);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) throw std::system_error(errno, std::generic_category(), "Engram pread");
            if (!n) throw std::runtime_error("Truncated Engram tensor");
            done += static_cast<int>(n);
        }
    }

    // Each (module, column) owns a disjoint shard of the direct-mapped cache.
    // Tags are row + 1 (zero = empty). Only touch payload pages on demand.
    static constexpr int lines = 1 << 14;
    struct Bank {
        uint32_t tags[lines]{};
        uint8_t data[lines][dim];
    };
    static_assert(sizeof(Bank) * modules * cols <= (128u << 20));
    std::unique_ptr<Bank[]> cache;

    struct Read {
        uint32_t row;
        uint8_t* dst;
    };
    struct Column {
        Read misses[batch];
        int count = 0;
        uint64_t reads = 0;
        double readMs = 0;
        std::exception_ptr error;
    };
    struct Stage {
        Column columns[cols];
        alignas(64) std::atomic<int> remaining{0};
    } stages[modules];
    std::bitset<modules * batch> prepared;
    unsigned pending = 0;
    uint64_t lookups = 0;

    // One permit per nonempty column. All readers draw from the same
    // layer-ordered queue; a hot column never holds up a cold one.
    int queue[modules * cols];
    std::atomic<int> next{0};
    std::counting_semaphore<modules * cols + cols> ready{0};
    std::atomic<bool> stopping{false};
    const uint64_t page = ::sysconf(_SC_PAGESIZE);
    std::jthread readers[cols];

    void serve(std::stop_token stop) {
        // Wake the entire pool even on partial construction.
        std::stop_callback wake(stop, [this] {
            if (!stopping.exchange(true)) ready.release(cols);
        });
        for (;;) {
            ready.acquire();
            if (stopping.load()) return;
            const int index = queue[next.fetch_add(1, std::memory_order_relaxed)];
            Stage& stage = stages[index / cols];
            Column& job = stage.columns[index % cols];
            Bank& bank = cache[index];
            const auto started = std::chrono::steady_clock::now();
            // Queue every cold page of the column before the first blocking
            // read, so the device serves them at its full queue depth.
            for (int i = 0; i < job.count; ++i) {
                const auto row = job.misses[i].row;
                if (bank.tags[row % lines] != row + 1)
                    ::posix_fadvise(fd, static_cast<off_t>(base + uint64_t(row) * dim), dim, POSIX_FADV_WILLNEED);
            }
            for (int i = 0; i < job.count; ++i) {
                const auto [row, dst] = job.misses[i];
                const auto line = row % lines;
                // Earlier slots in this job may have filled the same row.
                if (bank.tags[line] != row + 1) {
                    bank.tags[line] = 0;
                    ++job.reads;
                    try {
                        read_row(row, bank.data[line]);
                    } catch (const std::exception&) {
                        job.error = std::current_exception();
                        continue;
                    }
                    bank.tags[line] = row + 1;
                }
                if (dst) std::memcpy(dst, bank.data[line], dim);
            }
            job.readMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            job.count = 0;
            if (stage.remaining.fetch_sub(1) == 1) stage.remaining.notify_one();
        }
    }

    void finish(int m) {
        auto& remaining = stages[m].remaining;
        for (int n; (n = remaining.load()) != 0;) remaining.wait(n);
        pending &= ~(1u << m);
    }

public:
    // Contiguous E4M3FN payload followed by the current token's uint32 validity flag.
    static constexpr std::size_t bytes = cols * dim + sizeof(uint32_t);
    void mask(int id) { token_map.at(id) = -1; }

    Engram(const std::string& packdir, const std::string& shardpath, uint64_t tensor_byte_offset)
        : base(tensor_byte_offset) {
        const std::string path = packdir + "/engram.bin";
        std::ifstream in(path, std::ios::binary);
        auto read = [&](void* dest, std::size_t size) {
            if (!in.read(static_cast<char*>(dest), size)) throw std::runtime_error("Cannot read " + path);
        };
        char magic[4];
        int32_t h[7];
        read(magic, sizeof magic);
        read(h, sizeof h);
        if (std::memcmp(magic, "HYE1", 4) || h[0] != 120832 || h[1] != modules || h[2] != order ||
            h[3] != heads || h[4] != dim || h[6] <= 0)
            throw std::runtime_error("Unexpected HY4 Engram geometry in " + path);
        pad = h[5];
        token_map.resize(h[0]);
        read(token_map.data(), token_map.size() * sizeof(int32_t));
        read(layers, sizeof layers);
        read(mult, sizeof mult);
        read(primes, sizeof primes);
        read(offsets, sizeof offsets);
        const auto rows = static_cast<uint64_t>(h[6]);
        for (int m = 0; m < modules; ++m)
            for (int c = 0; c < cols; ++c)
                if (!primes[m][c] || primes[m][c] > rows || offsets[m][c] > rows - primes[m][c])
                    throw std::runtime_error("Invalid Engram hash range in " + path);
        if (base > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
            rows * dim - 1 > std::numeric_limits<off_t>::max() - base)
            throw std::runtime_error("Invalid Engram tensor offset");

        cache = std::make_unique_for_overwrite<Bank[]>(modules * cols);
        for (auto& reader : readers)
            reader = std::jthread([this](std::stop_token stop) { serve(stop); });
        fd = ::open(shardpath.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), shardpath);
        // Each hash head reads only 96 bytes from a separate region of the shard.
        ::posix_fadvise(fd, static_cast<off_t>(base), rows * dim, POSIX_FADV_RANDOM);
    }
    ~Engram() {
        for (auto& reader : readers) reader.request_stop();
        for (auto& reader : readers) reader.join();
        if (window != MAP_FAILED) ::munmap(window, windowBytes);
        ::close(fd);
    }
    Engram(const Engram&) = delete;
    Engram& operator=(const Engram&) = delete;

    // The first injection has only one layer of GPU work to hide I/O.
    // Warm that range after KV allocation, not the entire 59 GiB table.
    // File pages remain clean and reclaimable: no pinning or private copy.
    size_t warmFirst() {
        uint64_t lo = offsets[0][0], hi = lo;
        for (int c = 0; c < cols; ++c) {
            lo = std::min(lo, offsets[0][c]);
            hi = std::max(hi, offsets[0][c] + primes[0][c]);
        }
        windowStart = (base + lo * dim) / page * page;
        windowBytes = base + hi * dim - windowStart;
        struct stat st{};
        if (::fstat(fd, &st)) throw std::system_error(errno, std::generic_category(), "Engram stat");
        if (uint64_t(st.st_size) < windowStart + windowBytes || windowBytes > (16ull << 30))
            throw std::runtime_error("Invalid first Engram span");
        window = ::mmap(nullptr, windowBytes, PROT_READ, MAP_SHARED, fd, windowStart);
        if (window == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "Engram window");
        ::madvise(window, windowBytes, MADV_SEQUENTIAL);
        if (::madvise(window, windowBytes, MADV_POPULATE_READ))
            throw std::system_error(errno, std::generic_category(), "Engram warm");
        ::madvise(window, windowBytes, MADV_RANDOM);
        return windowBytes;
    }

    // The warm span is clean page cache and is reclaimed under pressure.
    bool resident(uint32_t row) const {
        if (window == MAP_FAILED) return false;
        const uint64_t byte = base + uint64_t(row) * dim - windowStart, first = byte / page * page;
        unsigned char in[2]{};
        return !::mincore(static_cast<uint8_t*>(window) + first, byte + dim - first, in)
            && (in[0] & 1) && (byte + dim <= first + page || (in[1] & 1));
    }

    // A null destination warms the cache only. Never stage uncommitted
    // lookahead into the coherent packets that the GPU is still reading.
    void prepare(int il, std::span<const int> history, void* out, int slot = 0, int count = 1) {
        if (pending || slot < 0 || slot >= batch) throw std::invalid_argument("Invalid Engram slot");
        int m = 0;
        while (m < modules && layers[m] != il) ++m;
        if (m == modules) throw std::invalid_argument("Not an Engram layer: " + std::to_string(il));
        if (history.empty()) throw std::invalid_argument("Engram requires a current token");
        const auto bit = slot * modules + m;
        if (prepared.test(bit)) throw std::invalid_argument("Duplicate Engram slot");
        prepared.set(bit);
        auto* dst = static_cast<uint8_t*>(out);
        uint64_t hash = 0;
        for (std::size_t age = 0; age < order; ++age) {
            const int token = age < history.size() ? history[history.size() - 1 - age] : -1;
            const int32_t id = static_cast<std::size_t>(token) < token_map.size() ? token_map[token] : -1;
            hash ^= static_cast<uint64_t>(id < 0 ? pad : id) * mult[m][age];
            if (!age) {
                const uint32_t valid = id >= 0;
                if (dst) std::memcpy(dst + cols * dim, &valid, sizeof valid);
                continue;
            }
            for (int h = 0; h < heads; ++h) {
                const int c = static_cast<int>(age - 1) * heads + h;
                const auto row = static_cast<uint32_t>(offsets[m][c] + hash % primes[m][c]);
                Bank& bank = cache[m * cols + c];
                // Decode copies the first module's rows straight from the
                // warm span while they are resident: no first-layer wakeup.
                // Reclaimed pages and wide prompts go to the column readers,
                // which overlap the reads with queued GPU work instead of
                // faulting serially before submission.
                if (bank.tags[row % lines] == row + 1) {
                    if (dst) std::memcpy(dst + c * dim, bank.data[row % lines], dim);
                } else if (dst && m == 0 && count < 32 && resident(row)) {
                    const auto byte = base + uint64_t(row) * dim - windowStart;
                    std::memcpy(dst + c * dim, static_cast<const uint8_t*>(window) + byte, dim);
                } else {
                    Column& job = stages[m].columns[c];
                    job.misses[job.count++] = {row, dst ? dst + c * dim : nullptr};
                }
            }
        }
    }

    void submit(int count = 1) {
        if (count < 1 || count > batch || prepared.count() != size_t(modules * count)
            || (prepared >> (modules * count)).any())
            throw std::invalid_argument("Incomplete Engram batch");
        prepared.reset();
        pending = (1u << modules) - 1;
        lookups += count * modules * cols;
        int n = 0;
        for (int m = 0; m < modules; ++m) {
            const int start = n;
            for (int c = 0; c < cols; ++c)
                if (stages[m].columns[c].count) queue[n++] = m * cols + c;
            stages[m].remaining.store(n - start, std::memory_order_relaxed);
        }
        if (n) {
            next.store(0, std::memory_order_relaxed);
            ready.release(n);
        }
    }

    void prefetch(std::span<const int> prompt, size_t start) {
        const int count = int(prompt.size()-start);
        for (int s=0; s<count; ++s)
            for (int m=0; m<modules; ++m)
                prepare(layers[m], prompt.first(start+s+1), nullptr, s, count);
        submit(count);
    }

    void finishPrefetch() {
        for (int m=0; m<modules; ++m) wait(m);
    }

    void wait(int m) {
        if (m < 0 || m >= modules || !(pending & (1u << m)))
            throw std::invalid_argument("Invalid Engram wait");
        finish(m);
        for (auto& job : stages[m].columns) {
            if (!job.error) continue;
            // No reader may touch the caller's buffers after an error.
            for (int i = 0; i < modules; ++i)
                if (pending & (1u << i)) finish(i);
            auto error = job.error;
            for (auto& stage : stages)
                for (auto& column : stage.columns) column.error = nullptr;
            std::rethrow_exception(error);
        }
    }

    // Query between batches, after all waits. Only the owning reader counts
    // misses; hits need neither a counter update nor a trip through the pool.
    uint64_t reads() const {
        uint64_t n = 0;
        for (const auto& stage : stages)
            for (const auto& column : stage.columns) n += column.reads;
        return n;
    }
    uint64_t hits() const {
        return lookups - reads();
    }
    // Reader busy time summed over columns; divide by reads() for the mean latency.
    double readMs() const {
        double ms = 0;
        for (const auto& stage : stages)
            for (const auto& column : stage.columns) ms += column.readMs;
        return ms;
    }
};
