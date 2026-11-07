#pragma once
// A small parallel-for over [0, n) used by the packed-weight and LLM kernels.
//
// Decoding a token runs ~100 short parallel regions back to back (every
// matmul of every layer). Waking sleeping threads through libdispatch or a
// condition variable costs tens of microseconds each time -- as much as the
// work of a small matmul -- so this uses a persistent pool whose workers
// SPIN briefly after finishing a job before they sleep: back-to-back regions
// are picked up within a microsecond or two, and an idle process burns no
// CPU. Iterations are claimed dynamically (an idle thread takes the next
// index), which balances load across the performance and efficiency cores
// of an Apple Silicon chip; a static split would wait on the slowest core.
//
// Re-entrant: a parallel_for called from inside a parallel region, or while
// another thread is already running one (multi-threaded callers), simply
// runs serially on the calling thread.

#include <cstdint>
#include <type_traits>
#include <utility>

namespace kan::cpu {

namespace detail {
void parallel_run(int64_t n, void (*fn)(void*, int64_t), void* ctx);
}

template <class F>
void parallel_for(int64_t n, F&& f) {
    if (n <= 0) return;
    if (n == 1) { f(int64_t{0}); return; }
    using Fn = std::remove_reference_t<F>;  // F is a reference type when called with a named lambda
    detail::parallel_run(n, [](void* c, int64_t i) { (*static_cast<Fn*>(c))(i); }, const_cast<void*>(static_cast<const void*>(&f)));
}

// Number of threads (workers + the caller) a parallel_for can use. Set the
// KANSAI_THREADS environment variable before the first use to override.
int parallel_threads();

// (jobs run on the pool, jobs run inline on the calling thread because another thread held the pool) since start
std::pair<int64_t, int64_t> pool_stats();

}  // namespace kan::cpu
