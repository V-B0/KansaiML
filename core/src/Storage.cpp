#include "kansai/Storage.hpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>
#include <new>
#include <unistd.h>

namespace kan {

namespace {

size_t page_size() {
    static const size_t sz = static_cast<size_t>(getpagesize());
    return sz;
}

std::atomic<size_t> g_held{0}, g_peak{0};
void held_add(size_t n) {
    size_t now = g_held.fetch_add(n) + n, peak = g_peak.load();
    while (now > peak && !g_peak.compare_exchange_weak(peak, now)) {}
}
void os_free(void* p, size_t n) {
    std::free(p);
    g_held.fetch_sub(n);
}
// bytes of owned storages alive (including those waiting for queued GPU work), and the most there have been at once
std::atomic<size_t> g_live{0}, g_live_peak{0};
void live_add(size_t n) {
    size_t now = g_live.fetch_add(n) + n, peak = g_live_peak.load();
    while (now > peak && !g_live_peak.compare_exchange_weak(peak, now)) {}
}

size_t round_up_to_page(size_t n) {
    size_t p = page_size();
    return ((n + p - 1) / p) * p;
}

// Large blocks freed by tensors are kept and handed to the next tensor of exactly the same size. A training step
// allocates the same large buffers (activations, attention scores, logits and their gradients) every step;
// returning them to the OS and asking again costs a page fault per 16 KB page on every first write, which measured
// as the main cost of attention's score matrices. The cache holds at most the larger of 2 GiB and the most memory
// live tensors have held at once, so all of a training step's buffers are recycled (measured: with a 2 GiB cap and a
// 5 GiB step, freeing and reallocating the rest cost ~0.12 s a step); on a miss it first releases cached blocks, so
// cache and live tensors together never hold more than that. KANSAI_CACHE_MB fixes the cap instead (0 turns the
// cache off). A block keeps its GPU buffer (the wrap of exactly this memory), so the next tensor to get it neither
// waits to wrap it again nor pays for releasing it.
class BlockCache {
public:
    static BlockCache& get() {
        static BlockCache* c = new BlockCache();   // intentionally leaked: tensors may be freed during static destruction
        return *c;
    }
    void* take(size_t nbytes, void** handle) {
        if (nbytes < kMinBlock || limit_ == 0) return nullptr;
        std::lock_guard<std::mutex> lock(mu_);
        auto it = free_.find(nbytes);
        if (it == free_.end() || it->second.empty()) {
            const size_t cap = limit(), need = g_live.load() + nbytes;   // a fresh block: keep live + cached within the cap
            trim_to(need >= cap ? 0 : cap - need);
            return nullptr;
        }
        Block b = it->second.back();
        it->second.pop_back();
        cached_ -= nbytes;
        *handle = b.handle;
        return b.p;
    }
    bool give(void* p, size_t nbytes, void* handle) {
        if (nbytes < kMinBlock || limit_ == 0) return false;
        std::lock_guard<std::mutex> lock(mu_);
        // Over the cap: make room by releasing other cached blocks, so the newest sizes (the ones the current
        // workload uses) are the ones kept.
        const size_t cap = limit();
        if (nbytes > cap) return false;
        trim_to(cap - nbytes);
        free_[nbytes].push_back({p, handle});
        cached_ += nbytes;
        return true;
    }

private:
    BlockCache() {
        size_t mb = 2048;
        if (const char* e = std::getenv("KANSAI_CACHE_MB")) { mb = static_cast<size_t>(std::strtoull(e, nullptr, 10)); fixed_ = true; }
        limit_ = mb << 20;
    }
    size_t limit() const { return fixed_ ? limit_ : std::max(limit_, g_live_peak.load()); }
    // release cached blocks, smallest sizes first, until at most `target` bytes are cached (mu_ held)
    void trim_to(size_t target) {
        while (cached_ > target && !free_.empty()) {
            auto it = free_.begin();
            while (!it->second.empty() && cached_ > target) {
                Block b = it->second.back();
                if (b.handle && gpu_hooks::release_handle) gpu_hooks::release_handle(b.handle);
                os_free(b.p, it->first);
                it->second.pop_back();
                cached_ -= it->first;
            }
            if (it->second.empty()) free_.erase(it);
        }
    }
    static constexpr size_t kMinBlock = size_t{1} << 20;
    struct Block { void* p; void* handle; };
    std::mutex mu_;
    std::map<size_t, std::vector<Block>> free_;
    size_t cached_ = 0, limit_ = 0;
    bool fixed_ = false;
};

} // namespace

Storage::Storage(size_t nbytes) : data_(nullptr), nbytes_(0) {
    // Always allocate at least one page, even for a zero-byte request,
    // so a Storage never wraps a null/zero-length region -- Metal's
    // NoCopy buffer wrapping (backend/metal) needs a real, non-empty,
    // page-aligned block to point at regardless of the tensor's logical
    // size.
    nbytes_ = round_up_to_page(nbytes > 0 ? nbytes : 1);
    if ((data_ = BlockCache::get().take(nbytes_, &gpu_handle_)) == nullptr) {
        if (posix_memalign(&data_, page_size(), nbytes_) != 0) {
            throw std::bad_alloc();
        }
        held_add(nbytes_);
    }
    live_add(nbytes_);
}

Storage::Storage(void* external, size_t nbytes, std::function<void()> release)
    : data_(external), nbytes_(nbytes), release_(std::move(release)) {
    if (!release_) release_ = [] {};   // owns_memory() must read false for external storage
}

namespace {
// the GPU buffer (if any) goes with the block into the cache, or is released before the memory it wraps is freed
void free_memory(void* data, size_t nbytes, const std::function<void()>& release, void* gpu_handle) {
    if (release) {
        release();
        return;
    }
    g_live.fetch_sub(nbytes);
    if (!BlockCache::get().give(data, nbytes, gpu_handle)) {
        if (gpu_handle && gpu_hooks::release_handle) gpu_hooks::release_handle(gpu_handle);
        os_free(data, nbytes);
    }
}

struct Deferred {
    void* data;
    size_t nbytes;
    std::function<void()> release;
    void* gpu_handle;
    int64_t seq;   // free once this command buffer has completed
};
// intentionally leaked, like the block cache: storages may be freed during static destruction
std::mutex& g_deferred_mu = *new std::mutex;
std::vector<Deferred>& g_deferred = *new std::vector<Deferred>;
size_t g_deferred_bytes = 0;   // their total size (guarded by g_deferred_mu)

// The most memory dead storages may hold while they wait for queued GPU work (KANSAI_GPU_BACKLOG_MB, default 256;
// 0 means no limit). The CPU queues a whole training step ahead of the GPU, so without a limit every buffer freed
// during the step stays held until the GPU catches up: about as much again as the live tensors. Past the limit, the
// thread freeing a storage waits until the GPU has finished the older half of that backlog. The GPU still has the
// newer half queued, so it keeps working meanwhile.
size_t backlog_limit() {
    static const size_t lim = [] {
        size_t mb = 256;
        if (const char* e = std::getenv("KANSAI_GPU_BACKLOG_MB")) mb = static_cast<size_t>(std::strtoull(e, nullptr, 10));
        return mb << 20;
    }();
    return lim;
}
thread_local bool tl_backlog_wait = false;
}  // namespace

namespace gpu_hooks {
std::atomic<int64_t> completed{0};
void (*wait)(int64_t seq) = nullptr;
void (*release_handle)(void*) = nullptr;
void (*wait_guard)(void (*wait)(int64_t), int64_t seq) = nullptr;

void run_deferred_frees() {
    const int64_t done = completed.load(std::memory_order_acquire);
    std::vector<Deferred> ready;
    {
        std::lock_guard<std::mutex> lock(g_deferred_mu);
        auto keep = std::partition(g_deferred.begin(), g_deferred.end(), [&](const Deferred& d) { return d.seq > done; });
        ready.assign(std::make_move_iterator(keep), std::make_move_iterator(g_deferred.end()));
        g_deferred.erase(keep, g_deferred.end());
        for (const Deferred& d : ready) g_deferred_bytes -= d.nbytes;
    }
    for (auto& d : ready) free_memory(d.data, d.nbytes, d.release, d.gpu_handle);
}
}  // namespace gpu_hooks

Storage::~Storage() {
    if (gpu_busy()) {
        // queued GPU work may still read or write this memory: free it once that work has completed
        size_t pending;
        int64_t wait_for = 0;
        {
            std::lock_guard<std::mutex> lock(g_deferred_mu);
            g_deferred.push_back({data_, nbytes_, std::move(release_), gpu_handle_, gpu_seq_});
            pending = g_deferred.size();
            g_deferred_bytes += nbytes_;
            if (backlog_limit() && g_deferred_bytes > backlog_limit() && !tl_backlog_wait) {
                // the command buffer by which the older half of the backlog (by bytes) can be freed
                std::vector<std::pair<int64_t, size_t>> by_seq;
                by_seq.reserve(g_deferred.size());
                for (const Deferred& d : g_deferred) by_seq.emplace_back(d.seq, d.nbytes);
                std::sort(by_seq.begin(), by_seq.end());
                size_t acc = 0;
                for (const auto& [seq, n] : by_seq) {
                    acc += n;
                    wait_for = seq;
                    if (acc * 2 >= g_deferred_bytes) break;
                }
            }
        }
        if (wait_for > 0 && gpu_hooks::wait) {   // the wait frees what has completed (run_deferred_frees)
            tl_backlog_wait = true;
            gpu_hooks::wait(wait_for);
            tl_backlog_wait = false;
            return;
        }
        // without a wait nothing else frees them: every so often, free those whose GPU work has completed, so a long
        // queue of short-lived buffers doesn't pile up until the next wait
        if (pending % 32 == 0) gpu_hooks::run_deferred_frees();
        return;
    }
    free_memory(data_, nbytes_, release_, gpu_handle_);
}

size_t storage_bytes_held() { return g_held.load(); }
size_t storage_bytes_peak() { return g_peak.load(); }
void reset_storage_peak() { g_peak.store(g_held.load()); }

} // namespace kan
