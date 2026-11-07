#include "kansai/MappedFile.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace kan {

std::shared_ptr<MappedFile> MappedFile::open(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("map_file: cannot open '" + path + "': " + std::strerror(errno));
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("map_file: fstat failed for '" + path + "'");
    }
    size_t size = static_cast<size_t>(st.st_size);
    if (size == 0) {
        ::close(fd);
        throw std::runtime_error("map_file: '" + path + "' is empty");
    }
    void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);   // the mapping stays valid after the descriptor is closed
    if (p == MAP_FAILED) throw std::runtime_error("map_file: mmap failed for '" + path + "': " + std::strerror(errno));
    std::shared_ptr<MappedFile> mf(new MappedFile());
    mf->data_ = static_cast<uint8_t*>(p);
    mf->size_ = size;
    mf->path_ = path;
    return mf;
}

MappedFile::~MappedFile() {
    if (data_) ::munmap(data_, size_);
}

StoragePtr MappedFile::storage(size_t offset, size_t nbytes) {
    if (offset > size_ || nbytes > size_ - offset)
        throw std::runtime_error("map_file: requested range [" + std::to_string(offset) + ", +" +
                                 std::to_string(nbytes) + ") is outside the " + std::to_string(size_) +
                                 "-byte file");
    std::shared_ptr<MappedFile> keep = shared_from_this();
    return std::make_shared<Storage>(data_ + offset, nbytes, [keep]() mutable { keep.reset(); });
}

Tensor MappedFile::tensor(size_t offset, DType dtype, std::vector<int64_t> shape) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    size_t nbytes = static_cast<size_t>(n) * dtype_size(dtype);
    return Tensor::from_storage(storage(offset, nbytes), dtype, std::move(shape));
}

void MappedFile::will_need(size_t offset, size_t nbytes) {
    if (offset >= size_) return;
    size_t page = static_cast<size_t>(getpagesize());
    size_t start = offset - offset % page;
    size_t len = std::min(nbytes + (offset - start), size_ - start);
    ::madvise(data_ + start, len, MADV_WILLNEED);
}

void MappedFile::dont_need(size_t offset, size_t nbytes) {
    if (offset >= size_) return;
    size_t page = static_cast<size_t>(getpagesize());
    size_t start = (offset + page - 1) / page * page;       // only whole pages inside the range
    size_t end = std::min(offset + nbytes, size_) / page * page;
    if (end > start) ::madvise(data_ + start, end - start, MADV_DONTNEED);
}

void MappedFile::prefetch(size_t offset, size_t nbytes) {
    if (offset >= size_) return;
    int fd = ::open(path_.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("prefetch: cannot open '" + path_ + "': " + std::strerror(errno));
    const size_t chunk = size_t(8) << 20;
    std::unique_ptr<char[]> buf(new char[chunk]);
    size_t end = std::min(offset + nbytes, size_);
    while (offset < end) {
        ssize_t got = ::pread(fd, buf.get(), std::min(chunk, end - offset), static_cast<off_t>(offset));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) break;
        offset += static_cast<size_t>(got);
    }
    ::close(fd);
}

void MappedFile::evict(size_t offset, size_t nbytes) {
    if (offset >= size_) return;
    size_t page = static_cast<size_t>(getpagesize());
    size_t start = (offset + page - 1) / page * page;       // only whole pages inside the range
    size_t end = std::min(offset + nbytes, size_) / page * page;
    if (end <= start) return;
    int fd = ::open(path_.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("evict: cannot open '" + path_ + "': " + std::strerror(errno));
    // MS_INVALIDATE drops pages through a shared mapping; this object's own mapping is private
    void* p = ::mmap(nullptr, end - start, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(start));
    ::close(fd);
    if (p == MAP_FAILED) return;
    ::msync(p, end - start, MS_INVALIDATE);
    ::munmap(p, end - start);
}

}  // namespace kan
