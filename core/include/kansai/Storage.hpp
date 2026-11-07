#pragma once
#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>

namespace kan {

// Owns a single raw, ref-counted heap allocation. No dtype/shape knowledge —
// that lives one layer up, in TensorData.
//
// Always page-aligned (the constructor rounds the requested size up to
// the system page size and allocates via posix_memalign) -- not for any
// CPU-side reason, but so backend/metal can wrap this exact memory with
// MTLDevice::newBufferWithBytesNoCopy instead of copying it into a
// separate GPU-visible buffer first. Apple Silicon's unified memory
// means CPU and GPU already share the same physical RAM; a page-aligned
// CPU allocation is genuinely GPU-visible with zero copying, not just
// in principle. nbytes() reports the actual (rounded-up) allocation
// size, not the originally requested one -- Metal's NoCopy wrapping
// needs the real size, and the only other consumer (StoragePool's
// free-list size check) only becomes more permissive by seeing the
// true, possibly-larger figure.
//
// The cost: every Storage now consumes at least one full page (16KB on
// Apple Silicon), even for a handful of floats. Negligible for
// realistic tensor sizes; a real (if small in absolute terms) floor for
// code that allocates many tiny tensors.
// Queued GPU work and the CPU: the GPU path (core/src/Compute.cpp) queues its kernels without waiting. Its command
// buffers are numbered in order and complete in order; every op stamps its buffer's number into each storage it uses
// (gpu_seq_slot), and `completed` is the newest buffer known to have completed. A CPU access to a storage the GPU has
// used waits only for that storage's last use (`wait`), not for later work. A storage the GPU has used keeps its GPU
// buffer in its own slot, released through `release_handle`; if it dies before its last use has completed, its
// memory is freed only afterwards (run_deferred_frees, called after every wait).
//
// `wait_guard`, if set, wraps every wait: the Python bindings use it to release the interpreter lock while a thread
// waits for the GPU, so other Python threads (another training replica, a data loader) keep running meanwhile.
namespace gpu_hooks {
extern std::atomic<int64_t> completed;
extern void (*wait)(int64_t seq);
extern void (*release_handle)(void*);
extern void (*wait_guard)(void (*wait)(int64_t), int64_t seq);
void run_deferred_frees();
}  // namespace gpu_hooks

// Bytes of memory owned storages hold from the OS (live, waiting for queued GPU work, or kept by the block cache), now
// and at their peak since the last reset_storage_peak(): what the process really holds, whichever processor touches it.
size_t storage_bytes_held();
size_t storage_bytes_peak();
void reset_storage_peak();

class Storage {
public:
    explicit Storage(size_t nbytes);

    // Wraps memory this Storage does NOT own the allocation of (an
    // mmap'd checkpoint file, most importantly: a billion-parameter
    // model's weights are "loaded" by mapping the file, not by reading
    // it into freshly malloc'd buffers -- the OS pages bytes in only as
    // they're actually touched, and clean file-backed pages can be
    // dropped again under memory pressure instead of swapped). `release`
    // runs exactly once, when the last reference to this Storage goes
    // away (typically: drop a shared_ptr to the mapping). The pointer
    // need NOT be page-aligned, and nbytes() reports exactly `nbytes`
    // -- so such a Storage must stay on the CPU path: Metal's NoCopy
    // wrapping requires the page alignment the owning constructor above
    // guarantees (and throws loudly, not silently, if given anything
    // else). Treat the memory as read-only unless you know the mapping
    // is writable.
    Storage(void* external, size_t nbytes, std::function<void()> release);

    ~Storage();

    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    // CPU access: waits for queued GPU work first, if this storage has been used on the GPU. One that has not cannot
    // be touched by queued work: memory queued work still uses is not freed, so not recycled, until that work completes.
    void* data() { sync(); return data_; }
    const void* data() const { sync(); return data_; }
    // For GPU dispatch, and for writing a storage the GPU has never seen: the pointer without waiting.
    void* data_nosync() const { return data_; }
    // This storage's GPU buffer, for queuing GPU work on it (which marks it used on the GPU): created by the GPU
    // backend on first use, and kept with recycled memory (the block cache) or released with it.
    void** gpu_handle_slot() { gpu_used_ = true; return &gpu_handle_; }
    // The number of the command buffer that last used this storage, stamped as each op is queued.
    int64_t* gpu_seq_slot() { return &gpu_seq_; }
    // True while queued GPU work may still use this storage.
    bool gpu_busy() const { return gpu_used_ && gpu_seq_ > gpu_hooks::completed.load(std::memory_order_acquire); }
    size_t nbytes() const { return nbytes_; }

    bool owns_memory() const { return !release_; }

    // Set once a second tensor views this memory (Tensor::reshape returns a view). A memory planner must not
    // recycle aliased storage when one of the tensors dies: the other may still be live.
    void mark_aliased() { aliased_ = true; }
    bool aliased() const { return aliased_; }

private:
    void sync() const {
        if (gpu_busy() && gpu_hooks::wait) gpu_hooks::wait(gpu_seq_);
    }
    void* gpu_handle_ = nullptr;
    bool gpu_used_ = false;
    int64_t gpu_seq_ = 0;
    bool aliased_ = false;
    void* data_;
    size_t nbytes_;
    std::function<void()> release_;   // non-empty <=> external memory
};

using StoragePtr = std::shared_ptr<Storage>;

} // namespace kan
