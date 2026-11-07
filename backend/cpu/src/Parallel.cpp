#include "kansai/backend/cpu/Parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <pthread.h>
#include <sys/sysctl.h>
#endif

namespace kan::cpu {
namespace {

inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("pause" ::: "memory");
#endif
}

thread_local bool tl_in_parallel = false;
// pool_stats(): jobs run on the pool, and jobs run inline on one core because another thread held the pool
std::atomic<int64_t> g_pool_jobs{0}, g_contended{0};

int default_threads() {
    if (const char* e = std::getenv("KANSAI_THREADS")) {
        int v = std::atoi(e);
        if (v >= 1) return v;
    }
#if defined(__APPLE__)
    int n = 0;
    size_t sz = sizeof(n);
    if (sysctlbyname("hw.logicalcpu", &n, &sz, nullptr, 0) == 0 && n > 0) return n;
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}

class Pool {
public:
    static Pool& get() {
        static Pool* p = new Pool();   // intentionally leaked: workers may outlive static destruction
        return *p;
    }
    int threads() const { return static_cast<int>(workers_.size()) + 1; }

    void run(int64_t n, void (*fn)(void*, int64_t), void* ctx) {
        // One job at a time; a concurrent caller (or nested region), or a job too large to encode, runs inline.
        const bool own = tl_in_parallel || workers_.empty() || n >= kMaxChunks;
        if (own || !job_mutex_.try_lock()) {
            if (!own) g_contended.fetch_add(1, std::memory_order_relaxed);
            for (int64_t i = 0; i < n; ++i) fn(ctx, i);
            return;
        }
        g_pool_jobs.fetch_add(1, std::memory_order_relaxed);
        fn_.store(fn, std::memory_order_relaxed);
        ctx_.store(ctx, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        const uint64_t gen = ((state_.load(std::memory_order_relaxed) >> kGenShift) + 1) & kGenMask;
        // Publish: generation, chunk count and next index live in ONE word, so a worker can claim a
        // chunk and verify it belongs to the generation it saw in a single atomic step.
        state_.store((gen << kGenShift) | (static_cast<uint64_t>(n) << kIdxBits), std::memory_order_release);
        if (sleepers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mutex_);
            sleep_cv_.notify_all();
        }
        tl_in_parallel = true;
        work(gen);
        tl_in_parallel = false;
        while (done_.load(std::memory_order_acquire) < n) cpu_relax();
        job_mutex_.unlock();
    }

private:
    Pool() {
        int total = default_threads();
        for (int i = 1; i < total; ++i) workers_.emplace_back([this] { loop(); });
        for (auto& t : workers_) t.detach();
    }

    // Claim and run chunks of generation `gen` until none are left. fn_/ctx_ are read only AFTER a chunk is
    // claimed: a successful claim proves the job is still live, and a live job's parameters cannot change
    // (the next job is posted only after every chunk of this one has completed).
    void work(uint64_t gen) {
        for (;;) {
            uint64_t s = state_.load(std::memory_order_acquire);
            if (((s >> kGenShift) & kGenMask) != gen) return;          // the job this thread saw is over
            const uint64_t idx = s & kIdxMask;
            const uint64_t n = (s >> kIdxBits) & kIdxMask;
            if (idx >= n) return;
            if (!state_.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) continue;
            void (*fn)(void*, int64_t) = fn_.load(std::memory_order_relaxed);
            void* ctx = ctx_.load(std::memory_order_relaxed);
            fn(ctx, static_cast<int64_t>(idx));
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    void loop() {
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        tl_in_parallel = true;
        uint64_t seen = 0;
        for (;;) {
            // spin for a while waiting for the next generation ...
            auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us_);
            uint64_t g;
            int spins = 0;
            while ((g = (state_.load(std::memory_order_acquire) >> kGenShift) & kGenMask) == seen) {
                cpu_relax();
                if ((++spins & 255) == 0 && std::chrono::steady_clock::now() > deadline) {
                    // ... then sleep until woken
                    std::unique_lock<std::mutex> lk(sleep_mutex_);
                    sleepers_.fetch_add(1, std::memory_order_acq_rel);
                    sleep_cv_.wait(lk, [&] { return ((state_.load(std::memory_order_acquire) >> kGenShift) & kGenMask) != seen; });
                    sleepers_.fetch_sub(1, std::memory_order_acq_rel);
                    spins = 0;
                    deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us_);
                }
            }
            seen = g;
            // The job parameters were published before the state: re-read them for this generation.
            work(g);
        }
    }

    std::vector<std::thread> workers_;
    std::mutex job_mutex_;
    // state word: [ generation : 24 | chunk count : 20 | next chunk index : 20 ]
    static constexpr int kIdxBits = 20, kGenShift = 40;
    static constexpr uint64_t kIdxMask = (1ull << kIdxBits) - 1, kGenMask = (1ull << 24) - 1;
    static constexpr int64_t kMaxChunks = 1 << kIdxBits;
    std::atomic<uint64_t> state_{0};
    std::atomic<void (*)(void*, int64_t)> fn_{nullptr};
    std::atomic<void*> ctx_{nullptr};
    std::atomic<int64_t> done_{0};
    std::mutex sleep_mutex_;
    std::condition_variable sleep_cv_;
    std::atomic<int> sleepers_{0};
    const int spin_us_ = 150;
};

}  // namespace

namespace detail {
void parallel_run(int64_t n, void (*fn)(void*, int64_t), void* ctx) { Pool::get().run(n, fn, ctx); }
}  // namespace detail

int parallel_threads() { return Pool::get().threads(); }

std::pair<int64_t, int64_t> pool_stats() { return {g_pool_jobs.load(), g_contended.load()}; }

}  // namespace kan::cpu
