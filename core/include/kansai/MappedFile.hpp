#pragma once
#include "kansai/Tensor.hpp"

#include <memory>
#include <string>

namespace kan {

// A read-only memory mapping of a file -- how checkpoints "load".
//
// Mapping a multi-gigabyte weights file costs microseconds and no RAM
// up front: the OS pages bytes in only as tensors are actually touched,
// and because the pages are clean and file-backed it can evict them
// again under memory pressure instead of swapping. Tensors created from
// the mapping (tensor()) alias it directly -- no copy -- and keep the
// mapping alive for as long as any of them exists.
//
// Mapped tensors are READ-ONLY by contract (writing through one faults).
// Their pointers are not page-aligned, so they cannot be handed to the
// Metal backend's zero-copy wrapping; they are CPU-path tensors.
class MappedFile : public std::enable_shared_from_this<MappedFile> {
public:
    static std::shared_ptr<MappedFile> open(const std::string& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    const std::string& path() const { return path_; }

    StoragePtr storage(size_t offset, size_t nbytes);
    Tensor tensor(size_t offset, DType dtype, std::vector<int64_t> shape);

    // Hint the OS: the byte range will be read soon (prefetch) / is no
    // longer needed (drop from the page cache sooner).
    void will_need(size_t offset, size_t nbytes);
    void dont_need(size_t offset, size_t nbytes);

    // Stronger than those hints, and what a model larger than RAM needs:
    // read the byte range into the page cache now, with plain reads, so
    // later touches don't fault / drop the whole pages inside the range
    // from the page cache. dont_need leaves file pages resident on macOS.
    void prefetch(size_t offset, size_t nbytes);
    void evict(size_t offset, size_t nbytes);

private:
    MappedFile() = default;
    uint8_t* data_ = nullptr;
    size_t size_ = 0;
    std::string path_;
};

}  // namespace kan
