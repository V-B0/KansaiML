#pragma once
#include "kansai/Tensor.hpp"
#include "kansai/backend/cpu/Quant.hpp"

#include <memory>
#include <string>
#include <vector>

namespace kan {

// A compressed weight matrix (see backend/cpu/Quant.hpp for the formats
// and layout) that is USED while still compressed: matmul() runs the
// packed kernels directly and never builds a float32 copy of the matrix.
// That -- not the on-disk size -- is what lets a model whose float32
// weights would not fit in RAM run at all, and it is also what makes
// autoregressive decoding fast: decoding is memory-bandwidth-bound (every
// token re-reads every weight), so reading 4.25 bits per weight instead
// of 32 is up to a ~7x higher ceiling on tokens/second.
//
// Copies are cheap (shared immutable state). The matrix is FROZEN:
// there is no gradient for the weight itself, only for the activations
// flowing through it (what fine-tuning with low-rank adapters over a
// quantized base model needs).
class PackedWeight {
public:
    PackedWeight() = default;

    // Quantize a 2-D (rows x cols) float32 / float16 / bfloat16 tensor.
    // `group` is ignored for F16 / BF16. Reads the source in place --
    // pass a memory-mapped half-precision tensor and no float32 copy of
    // the matrix is ever made.
    static PackedWeight quantize(const Tensor& w, cpu::QFormat fmt, int group = 64, bool clip_search = true);

    // Adopt already-packed buffers (a saved compressed checkpoint, which
    // may itself be memory-mapped). `scales` may be null for F16 / BF16.
    static PackedWeight from_buffers(cpu::QFormat fmt, int64_t rows, int64_t cols, int group, StoragePtr data,
                                     StoragePtr scales);

    // Stack several packed matrices with the same number of columns into one
    // logical matrix (rows concatenated). The parts may be in DIFFERENT
    // formats -- a GGUF layer's q/k/v projections are often Q4_K, Q4_K and
    // Q6_K -- and each is computed by its own kernel into its slice of the
    // output, so a fused projection costs a few kernel launches, not one
    // dequantized copy.
    static PackedWeight concat(const std::vector<PackedWeight>& parts);
    bool is_composite() const { return !impl_->parts.empty(); }
    const std::vector<PackedWeight>& parts() const { return impl_->parts; }

    // Rows `ids` expanded to float32 [ids.size(), cols] -- the embedding-table lookup of a
    // quantized embedding, without ever expanding the table.
    Tensor gather_rows(const std::vector<int64_t>& ids) const;

    // A new matrix whose row i is this matrix's row ids[i] (copies the packed rows; used to undo
    // the row permutation GGUF applies to Llama-architecture q/k weights).
    PackedWeight take_rows(const std::vector<int64_t>& ids) const;

    bool defined() const { return static_cast<bool>(impl_); }
    cpu::QFormat format() const { return impl_->fmt; }
    int64_t rows() const { return impl_->rows; }
    int64_t cols() const { return impl_->cols; }
    int group() const { return impl_->group; }
    cpu::PackedView view() const;

    // Bytes the packed representation occupies (data + scales).
    size_t nbytes() const;
    double bits_per_weight() const;

    // Back to float32 (rows x cols). For tests / inspection; never needed
    // on the inference path.
    Tensor dequantize() const;

    // x (..., cols) @ W^T -> (..., rows). Differentiable w.r.t. x only.
    Tensor matmul(const Tensor& x) const;

    // The raw buffers, as tensors that SHARE the storage (uint8 data;
    // float16 scales, or an empty tensor when the format has none) --
    // what serialization writes out.
    Tensor data_tensor() const;
    Tensor scales_tensor() const;

private:
    struct Impl {
        cpu::QFormat fmt;
        int64_t rows, cols;
        int group;
        StoragePtr data, scales;
        std::vector<PackedWeight> parts;   // non-empty: a row-wise concatenation (see concat)
    };
    std::shared_ptr<Impl> impl_;
};

cpu::QFormat parse_qformat(const std::string& name);
const char* qformat_name(cpu::QFormat fmt);

}  // namespace kan
