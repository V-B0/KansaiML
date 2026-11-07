#include "kansai/backend/cpu/Ops.hpp"
#include "kansai/backend/cpu/FixedGemm.hpp"
#include "kansai/backend/cpu/Parallel.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef KANSAI_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#elif defined(KANSAI_USE_CBLAS)
#include <cblas.h>  // OpenBLAS or another CBLAS, on Linux
#endif

namespace kan::cpu {

void fill(float* x, float value, int64_t n) {
    std::fill(x, x + n, value);
}

void copy(const float* src, float* dst, int64_t n) {
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
}

void add(const float* a, const float* b, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}

void sub(const float* a, const float* b, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] - b[i];
}

void mul(const float* a, const float* b, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
}

void add_bias_broadcast(const float* x, const float* bias, float* out, int64_t batch, int64_t features) {
    for (int64_t i = 0; i < batch; ++i)
        for (int64_t j = 0; j < features; ++j)
            out[i * features + j] = x[i * features + j] + bias[j];
}

void sum_over_batch(const float* grad_out, float* grad_bias, int64_t batch, int64_t features) {
    std::fill(grad_bias, grad_bias + features, 0.0f);
    for (int64_t i = 0; i < batch; ++i)
        for (int64_t j = 0; j < features; ++j)
            grad_bias[j] += grad_out[i * features + j];
}

namespace {
enum class BinOp { Add, Sub, Mul, Gt, Lt, Eq };

// Broadcast strides for one operand (`shape`, rank `rank`) against the
// output (`out_shape`, rank `out_rank >= rank`), right-aligned: output
// axis i (0-indexed from the left) corresponds to this operand's own
// axis i - (out_rank - rank), if that's >= 0 -- else the operand has no
// such axis at all (an implicit leading size-1). The returned stride
// for an axis this operand broadcasts along (no such axis, or a size-1
// axis stretching to something bigger) is 0, so every output position
// along that axis reads the same single source element -- the standard
// stride-0 broadcast trick, avoiding materializing a larger buffer.
void broadcast_strides(const int64_t* shape, int64_t rank, int64_t out_rank, int64_t* strides_out) {
    std::vector<int64_t> own_strides(static_cast<size_t>(rank));
    if (rank > 0) {
        own_strides[static_cast<size_t>(rank - 1)] = 1;
        for (int64_t i = rank - 2; i >= 0; --i)
            own_strides[static_cast<size_t>(i)] = own_strides[static_cast<size_t>(i + 1)] * shape[i + 1];
    }
    int64_t offset = out_rank - rank;
    for (int64_t i = 0; i < out_rank; ++i) {
        int64_t j = i - offset;
        // j < 0: this operand has no such axis at all -- broadcast (stride 0).
        // shape[j] == 1: broadcasting a size-1 axis (stride 0 either way -- if
        // out_shape[i] is also 1 the decomposed coordinate there is always 0
        // regardless of stride, and if out_shape[i] is bigger, 0 is exactly
        // the "always read the one element" stride this needs).
        strides_out[i] = (j < 0 || shape[j] == 1) ? 0 : own_strides[static_cast<size_t>(j)];
    }
}

// Below this many output elements a broadcast kernel stays on the calling
// thread; above it, rows are split across the pool. Every output element is
// computed independently (and every reduced element accumulates its inputs
// in the same order), so results do not depend on the thread count.
constexpr int64_t kParallelMin = int64_t{1} << 16;
constexpr int64_t kChunkElems = int64_t{1} << 14;

// A broadcast iteration space with adjacent axes merged wherever both
// operands step through them contiguously (or both broadcast them), and
// size-1 axes dropped. The last axis is the inner loop; its strides are
// always 0 or 1, so the inner loop is a plain contiguous or splat loop.
// The old kernel decomposed every output index with one division per axis;
// this pays that only once per row.
struct Coalesced {
    std::vector<int64_t> shape, sa, sb;
    int64_t inner() const { return shape.back(); }
    int64_t rows() const {
        int64_t r = 1;
        for (size_t d = 0; d + 1 < shape.size(); ++d) r *= shape[d];
        return r;
    }
    void row_offsets(int64_t r, int64_t& oa, int64_t& ob) const {
        oa = ob = 0;
        for (int64_t d = static_cast<int64_t>(shape.size()) - 2; d >= 0; --d) {
            int64_t c = r % shape[d];
            r /= shape[d];
            oa += c * sa[d];
            ob += c * sb[d];
        }
    }
};

Coalesced coalesce(const int64_t* shape, int64_t rank, const int64_t* sa, const int64_t* sb) {
    Coalesced c;
    for (int64_t i = 0; i < rank; ++i) {
        if (shape[i] == 1) continue;
        if (!c.shape.empty() && c.sa.back() == sa[i] * shape[i] && c.sb.back() == sb[i] * shape[i]) {
            c.shape.back() *= shape[i];
            c.sa.back() = sa[i];
            c.sb.back() = sb[i];
        } else {
            c.shape.push_back(shape[i]);
            c.sa.push_back(sa[i]);
            c.sb.push_back(sb[i]);
        }
    }
    if (c.shape.empty()) {
        c.shape.push_back(1);
        c.sa.push_back(0);
        c.sb.push_back(0);
    }
    return c;
}

void contiguous_strides(const int64_t* shape, int64_t rank, int64_t* strides) {
    int64_t s = 1;
    for (int64_t i = rank - 1; i >= 0; --i) {
        strides[i] = s;
        s *= shape[i];
    }
}

// Runs body(row_begin, row_end) over [0, rows), in parallel when the whole
// iteration has at least kParallelMin elements.
template <class F>
void for_row_chunks(int64_t rows, int64_t inner, F&& body) {
    if (rows * inner < kParallelMin || rows == 1) {
        body(int64_t{0}, rows);
        return;
    }
    int64_t per = std::max<int64_t>(1, kChunkElems / std::max<int64_t>(1, inner));
    int64_t chunks = (rows + per - 1) / per;
    parallel_for(chunks, [&](int64_t t) { body(t * per, std::min(rows, (t + 1) * per)); });
}

template <BinOp OP>
inline float bin(float a, float b) {
    if constexpr (OP == BinOp::Add) return a + b;
    else if constexpr (OP == BinOp::Sub) return a - b;
    else if constexpr (OP == BinOp::Mul) return a * b;
    else if constexpr (OP == BinOp::Gt) return a > b ? 1.0f : 0.0f;
    else if constexpr (OP == BinOp::Lt) return a < b ? 1.0f : 0.0f;
    else return a == b ? 1.0f : 0.0f;
}

template <BinOp OP>
void broadcast_rows(const Coalesced& c, const float* a, const float* b, float* out) {
    const int64_t n = c.inner(), ia = c.sa.back(), ib = c.sb.back();
    for_row_chunks(c.rows(), n, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            int64_t oa, ob;
            c.row_offsets(r, oa, ob);
            const float* pa = a + oa;
            const float* pb = b + ob;
            float* po = out + r * n;
            if (ia && ib)
                for (int64_t j = 0; j < n; ++j) po[j] = bin<OP>(pa[j], pb[j]);
            else if (ia) {
                const float bv = pb[0];
                for (int64_t j = 0; j < n; ++j) po[j] = bin<OP>(pa[j], bv);
            } else if (ib) {
                const float av = pa[0];
                for (int64_t j = 0; j < n; ++j) po[j] = bin<OP>(av, pb[j]);
            } else {
                const float v = bin<OP>(pa[0], pb[0]);
                for (int64_t j = 0; j < n; ++j) po[j] = v;
            }
        }
    });
}

void broadcast_binary(const float* a, const int64_t* a_shape, int64_t a_rank,
                       const float* b, const int64_t* b_shape, int64_t b_rank,
                       const int64_t* out_shape, int64_t out_rank, float* out, BinOp op) {
    std::vector<int64_t> a_strides(static_cast<size_t>(out_rank));
    std::vector<int64_t> b_strides(static_cast<size_t>(out_rank));
    broadcast_strides(a_shape, a_rank, out_rank, a_strides.data());
    broadcast_strides(b_shape, b_rank, out_rank, b_strides.data());
    Coalesced c = coalesce(out_shape, out_rank, a_strides.data(), b_strides.data());
    switch (op) {
        case BinOp::Add: broadcast_rows<BinOp::Add>(c, a, b, out); break;
        case BinOp::Sub: broadcast_rows<BinOp::Sub>(c, a, b, out); break;
        case BinOp::Mul: broadcast_rows<BinOp::Mul>(c, a, b, out); break;
        case BinOp::Gt: broadcast_rows<BinOp::Gt>(c, a, b, out); break;
        case BinOp::Lt: broadcast_rows<BinOp::Lt>(c, a, b, out); break;
        case BinOp::Eq: broadcast_rows<BinOp::Eq>(c, a, b, out); break;
    }
}
} // namespace

void add_broadcast(const float* a, const int64_t* a_shape, int64_t a_rank,
                    const float* b, const int64_t* b_shape, int64_t b_rank,
                    const int64_t* out_shape, int64_t out_rank, float* out) {
    broadcast_binary(a, a_shape, a_rank, b, b_shape, b_rank, out_shape, out_rank, out, BinOp::Add);
}

void sub_broadcast(const float* a, const int64_t* a_shape, int64_t a_rank,
                    const float* b, const int64_t* b_shape, int64_t b_rank,
                    const int64_t* out_shape, int64_t out_rank, float* out) {
    broadcast_binary(a, a_shape, a_rank, b, b_shape, b_rank, out_shape, out_rank, out, BinOp::Sub);
}

void mul_broadcast(const float* a, const int64_t* a_shape, int64_t a_rank,
                    const float* b, const int64_t* b_shape, int64_t b_rank,
                    const int64_t* out_shape, int64_t out_rank, float* out) {
    broadcast_binary(a, a_shape, a_rank, b, b_shape, b_rank, out_shape, out_rank, out, BinOp::Mul);
}

void greater_broadcast(const float* a, const int64_t* a_shape, int64_t a_rank,
                        const float* b, const int64_t* b_shape, int64_t b_rank,
                        const int64_t* out_shape, int64_t out_rank, float* out) {
    broadcast_binary(a, a_shape, a_rank, b, b_shape, b_rank, out_shape, out_rank, out, BinOp::Gt);
}

void less_broadcast(const float* a, const int64_t* a_shape, int64_t a_rank,
                     const float* b, const int64_t* b_shape, int64_t b_rank,
                     const int64_t* out_shape, int64_t out_rank, float* out) {
    broadcast_binary(a, a_shape, a_rank, b, b_shape, b_rank, out_shape, out_rank, out, BinOp::Lt);
}

void equal_broadcast(const float* a, const int64_t* a_shape, int64_t a_rank,
                      const float* b, const int64_t* b_shape, int64_t b_rank,
                      const int64_t* out_shape, int64_t out_rank, float* out) {
    broadcast_binary(a, a_shape, a_rank, b, b_shape, b_rank, out_shape, out_rank, out, BinOp::Eq);
}

void reduce_to_shape(const float* grad, const int64_t* grad_shape, int64_t grad_rank,
                      const int64_t* target_shape, int64_t target_rank, float* out) {
    std::vector<int64_t> grad_strides(static_cast<size_t>(grad_rank));
    if (grad_rank > 0) {
        grad_strides[static_cast<size_t>(grad_rank - 1)] = 1;
        for (int64_t i = grad_rank - 2; i >= 0; --i)
            grad_strides[static_cast<size_t>(i)] = grad_strides[static_cast<size_t>(i + 1)] * grad_shape[i + 1];
    }
    std::vector<int64_t> target_strides(static_cast<size_t>(target_rank));
    if (target_rank > 0) {
        target_strides[static_cast<size_t>(target_rank - 1)] = 1;
        for (int64_t i = target_rank - 2; i >= 0; --i)
            target_strides[static_cast<size_t>(i)] = target_strides[static_cast<size_t>(i + 1)] * target_shape[i + 1];
    }

    int64_t offset = grad_rank - target_rank;
    int64_t target_numel = 1;
    for (int64_t i = 0; i < target_rank; ++i) target_numel *= target_shape[i];
    std::fill(out, out + target_numel, 0.0f);

    // Target stride per grad axis, 0 on every axis that is summed away. Each
    // target element accumulates its grad elements in increasing grad order,
    // starting from 0 -- exactly the order of the original one-element-at-a-
    // time loop, so results are bit-identical to it and independent of the
    // thread count (threads own disjoint target elements).
    std::vector<int64_t> ts(static_cast<size_t>(grad_rank));
    for (int64_t d = 0; d < grad_rank; ++d) {
        int64_t td = d - offset;
        ts[d] = (td < 0 || target_shape[td] == 1) ? 0 : target_strides[td];
    }
    Coalesced c = coalesce(grad_shape, grad_rank, grad_strides.data(), ts.data());
    const int64_t n = c.inner(), it = c.sb.back(), rows = c.rows();

    auto do_rows = [&](int64_t r0, int64_t r1, int64_t j0, int64_t j1) {
        for (int64_t r = r0; r < r1; ++r) {
            int64_t og, ot;
            c.row_offsets(r, og, ot);
            const float* g = grad + r * n;
            float* o = out + ot;
            if (it) {
                for (int64_t j = j0; j < j1; ++j) o[j] += g[j];
            } else {
                float acc = o[0];
                for (int64_t j = 0; j < n; ++j) acc += g[j];
                o[0] = acc;
            }
        }
    };
    if (rows * n < kParallelMin) {
        do_rows(0, rows, 0, n);
    } else if (c.shape.size() >= 2 && c.sb[0] != 0) {
        // The outermost axis is kept: each of its indices owns a disjoint
        // block of the target.
        const int64_t outer = c.shape[0], per_outer = rows / outer;
        const int64_t per = std::max<int64_t>(1, kChunkElems / std::max<int64_t>(1, per_outer * n));
        parallel_for((outer + per - 1) / per, [&](int64_t t) {
            int64_t o0 = t * per, o1 = std::min(outer, (t + 1) * per);
            do_rows(o0 * per_outer, o1 * per_outer, 0, n);
        });
    } else if (c.shape.size() == 2 && it) {
        // (reduced rows, kept columns), e.g. a bias gradient: split the columns.
        const int64_t per = std::max<int64_t>(64, (n + 31) / 32);
        parallel_for((n + per - 1) / per, [&](int64_t t) { do_rows(0, rows, t * per, std::min(n, (t + 1) * per)); });
    } else {
        do_rows(0, rows, 0, n);
    }
}

void relu_fwd(const float* x, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

void relu_bwd(const float* x, const float* grad_out, float* grad_in, int64_t n) {
    for (int64_t i = 0; i < n; ++i) grad_in[i] = x[i] > 0.0f ? grad_out[i] : 0.0f;
}

void sqrt_fwd(const float* x, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = std::sqrt(x[i]);
}

void sqrt_bwd(const float* out, const float* grad_out, float* grad_in, int64_t n) {
    for (int64_t i = 0; i < n; ++i) grad_in[i] = 0.5f * grad_out[i] / out[i];
}

void reciprocal_fwd(const float* x, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = 1.0f / x[i];
}

void reciprocal_bwd(const float* out, const float* grad_out, float* grad_in, int64_t n) {
    for (int64_t i = 0; i < n; ++i) grad_in[i] = -grad_out[i] * out[i] * out[i];
}

void exp_fwd(const float* x, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = std::exp(x[i]);
}

void log_fwd(const float* x, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = std::log(x[i]);
}

void tanh_fwd(const float* x, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = std::tanh(x[i]);
}

void tanh_bwd(const float* out, const float* grad_out, float* grad_in, int64_t n) {
    for (int64_t i = 0; i < n; ++i) grad_in[i] = grad_out[i] * (1.0f - out[i] * out[i]);
}

void sigmoid_fwd(const float* x, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = 1.0f / (1.0f + std::exp(-x[i]));
}

void sigmoid_bwd(const float* out, const float* grad_out, float* grad_in, int64_t n) {
    for (int64_t i = 0; i < n; ++i) grad_in[i] = grad_out[i] * out[i] * (1.0f - out[i]);
}

namespace {
constexpr float kInvSqrt2 = 0.7071067811865476f;       // 1/sqrt(2)
constexpr float kInvSqrt2Pi = 0.3989422804014327f;      // 1/sqrt(2*pi)
} // namespace

// erf and exp cost ~10 ns per element on one core, so GELU is split across
// the pool for large tensors (elements are independent: same results).
void gelu_fwd(const float* x, float* out, int64_t n) {
    for_row_chunks((n + kChunkElems - 1) / kChunkElems, kChunkElems, [&](int64_t c0, int64_t c1) {
        for (int64_t i = c0 * kChunkElems, e = std::min(n, c1 * kChunkElems); i < e; ++i) {
            float xi = x[i];
            float cdf = 0.5f * (1.0f + std::erf(xi * kInvSqrt2));
            out[i] = xi * cdf;
        }
    });
}

void gelu_bwd(const float* x, const float* grad_out, float* grad_in, int64_t n) {
    for_row_chunks((n + kChunkElems - 1) / kChunkElems, kChunkElems, [&](int64_t c0, int64_t c1) {
        for (int64_t i = c0 * kChunkElems, e = std::min(n, c1 * kChunkElems); i < e; ++i) {
            float xi = x[i];
            float cdf = 0.5f * (1.0f + std::erf(xi * kInvSqrt2));
            float pdf = kInvSqrt2Pi * std::exp(-0.5f * xi * xi);
            grad_in[i] = grad_out[i] * (cdf + xi * pdf);
        }
    });
}

void leaky_relu_fwd(const float* x, float* out, int64_t n, float negative_slope) {
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] > 0.0f ? x[i] : negative_slope * x[i];
}

void leaky_relu_bwd(const float* x, const float* grad_out, float* grad_in, int64_t n, float negative_slope) {
    for (int64_t i = 0; i < n; ++i) grad_in[i] = x[i] > 0.0f ? grad_out[i] : negative_slope * grad_out[i];
}

void max_along_dim(const float* x, const int64_t* shape, int64_t ndim, int64_t dim, float* out) {
    int64_t outer = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= shape[i];
    int64_t inner = 1;
    for (int64_t i = dim + 1; i < ndim; ++i) inner *= shape[i];
    int64_t dim_size = shape[dim];

    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t in = 0; in < inner; ++in) {
            float best = x[o * dim_size * inner + 0 * inner + in];
            for (int64_t d = 1; d < dim_size; ++d) {
                float v = x[o * dim_size * inner + d * inner + in];
                if (v > best) best = v;
            }
            out[o * inner + in] = best;
        }
    }
}

void broadcast_to_shape(const float* x, const int64_t* x_shape, int64_t x_rank,
                         const int64_t* target_shape, int64_t target_rank, float* out) {
    std::vector<int64_t> x_strides(static_cast<size_t>(target_rank));
    broadcast_strides(x_shape, x_rank, target_rank, x_strides.data());

    std::vector<int64_t> target_strides(static_cast<size_t>(target_rank));
    if (target_rank > 0) {
        target_strides[static_cast<size_t>(target_rank - 1)] = 1;
        for (int64_t i = target_rank - 2; i >= 0; --i)
            target_strides[static_cast<size_t>(i)] = target_strides[static_cast<size_t>(i + 1)] * target_shape[i + 1];
    }

    Coalesced c = coalesce(target_shape, target_rank, x_strides.data(), target_strides.data());
    const int64_t n = c.inner(), ix = c.sa.back();
    for_row_chunks(c.rows(), n, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            int64_t ox, oo;
            c.row_offsets(r, ox, oo);
            float* po = out + r * n;
            if (ix) std::memcpy(po, x + ox, static_cast<size_t>(n) * sizeof(float));
            else std::fill(po, po + n, x[ox]);
        }
    });
}

void matmul(const float* a, const float* b, float* out, int64_t M, int64_t K, int64_t N) {
#if defined(KANSAI_USE_ACCELERATE) || defined(KANSAI_USE_CBLAS)
    if (!fixed_order()) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                    1.0f, a, static_cast<int>(K), b, static_cast<int>(N),
                    0.0f, out, static_cast<int>(N));
        return;
    }
#endif
    fixed_gemm(a, K, 1, b, N, 1, out, M, K, N);
}

void matmul_nt(const float* a, const float* b, float* out, int64_t rows, int64_t reduce, int64_t cols) {
#if defined(KANSAI_USE_ACCELERATE) || defined(KANSAI_USE_CBLAS)
    if (!fixed_order()) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(rows), static_cast<int>(cols), static_cast<int>(reduce),
                    1.0f, a, static_cast<int>(reduce), b, static_cast<int>(reduce),
                    0.0f, out, static_cast<int>(cols));
        return;
    }
#endif
    fixed_gemm(a, reduce, 1, b, 1, reduce, out, rows, reduce, cols);
}

void matmul_tn(const float* a, const float* b, float* out, int64_t reduce, int64_t rows, int64_t cols) {
#if defined(KANSAI_USE_ACCELERATE) || defined(KANSAI_USE_CBLAS)
    if (!fixed_order()) {
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    static_cast<int>(rows), static_cast<int>(cols), static_cast<int>(reduce),
                    1.0f, a, static_cast<int>(rows), b, static_cast<int>(cols),
                    0.0f, out, static_cast<int>(cols));
        return;
    }
#endif
    fixed_gemm(a, 1, rows, b, cols, 1, out, rows, reduce, cols);
}

namespace {
// Shared by batched_matmul/_nt/_tn below: for every index in the
// broadcast output batch shape, the element offset into a's own (and
// b's own) batch region -- reusing broadcast_strides (above), the same
// stride-0-for-a-broadcast-axis trick add/sub/mul's own broadcasting
// kernels already share. Computed once, up front, rather than
// re-decomposing the batch coordinate inside each of the three
// functions' own per-item loop.
struct BatchOffsets {
    std::vector<int64_t> a_offsets, b_offsets;
};

BatchOffsets compute_batch_offsets(const int64_t* a_batch_shape, int64_t a_batch_rank,
                                    const int64_t* b_batch_shape, int64_t b_batch_rank,
                                    const int64_t* out_batch_shape, int64_t out_batch_rank) {
    std::vector<int64_t> a_strides(static_cast<size_t>(out_batch_rank));
    std::vector<int64_t> b_strides(static_cast<size_t>(out_batch_rank));
    broadcast_strides(a_batch_shape, a_batch_rank, out_batch_rank, a_strides.data());
    broadcast_strides(b_batch_shape, b_batch_rank, out_batch_rank, b_strides.data());

    std::vector<int64_t> out_strides(static_cast<size_t>(out_batch_rank));
    if (out_batch_rank > 0) {
        out_strides[static_cast<size_t>(out_batch_rank - 1)] = 1;
        for (int64_t i = out_batch_rank - 2; i >= 0; --i)
            out_strides[static_cast<size_t>(i)] = out_strides[static_cast<size_t>(i + 1)] * out_batch_shape[i + 1];
    }

    int64_t num_batches = 1;
    for (int64_t i = 0; i < out_batch_rank; ++i) num_batches *= out_batch_shape[i];

    BatchOffsets result;
    result.a_offsets.resize(static_cast<size_t>(num_batches));
    result.b_offsets.resize(static_cast<size_t>(num_batches));
    std::vector<int64_t> coord(static_cast<size_t>(out_batch_rank));
    for (int64_t idx = 0; idx < num_batches; ++idx) {
        int64_t rem = idx;
        for (int64_t d = 0; d < out_batch_rank; ++d) {
            coord[d] = rem / out_strides[d];
            rem %= out_strides[d];
        }
        int64_t aoff = 0, boff = 0;
        for (int64_t d = 0; d < out_batch_rank; ++d) {
            aoff += coord[d] * a_strides[d];
            boff += coord[d] * b_strides[d];
        }
        result.a_offsets[static_cast<size_t>(idx)] = aoff;
        result.b_offsets[static_cast<size_t>(idx)] = boff;
    }
    return result;
}
} // namespace

namespace {
// The products of a batched matmul are independent (attention runs batch x heads of them), so several run at once
// on the pool's threads; each one is the same GEMM call as before, so results do not change.
template <class F>
void for_each_batch(int64_t count, int64_t macs_each, F&& f) {
    if (count > 1 && count * macs_each >= (int64_t{1} << 20)) parallel_for(count, f);
    else
        for (int64_t i = 0; i < count; ++i) f(i);
}
}  // namespace

void batched_matmul(const float* a, const int64_t* a_batch_shape, int64_t a_batch_rank,
                     const float* b, const int64_t* b_batch_shape, int64_t b_batch_rank,
                     const int64_t* out_batch_shape, int64_t out_batch_rank,
                     int64_t M, int64_t K, int64_t N, float* out) {
    auto offs = compute_batch_offsets(a_batch_shape, a_batch_rank, b_batch_shape, b_batch_rank,
                                       out_batch_shape, out_batch_rank);
    for_each_batch(static_cast<int64_t>(offs.a_offsets.size()), M * K * N, [&](int64_t idx) {
        matmul(a + offs.a_offsets[idx] * M * K, b + offs.b_offsets[idx] * K * N,
               out + static_cast<int64_t>(idx) * M * N, M, K, N);
    });
}

void batched_matmul_nt(const float* a, const int64_t* a_batch_shape, int64_t a_batch_rank,
                        const float* b, const int64_t* b_batch_shape, int64_t b_batch_rank,
                        const int64_t* out_batch_shape, int64_t out_batch_rank,
                        int64_t rows, int64_t reduce, int64_t cols, float* out) {
    auto offs = compute_batch_offsets(a_batch_shape, a_batch_rank, b_batch_shape, b_batch_rank,
                                       out_batch_shape, out_batch_rank);
    for_each_batch(static_cast<int64_t>(offs.a_offsets.size()), rows * reduce * cols, [&](int64_t idx) {
        matmul_nt(a + offs.a_offsets[idx] * rows * reduce, b + offs.b_offsets[idx] * cols * reduce,
                  out + static_cast<int64_t>(idx) * rows * cols, rows, reduce, cols);
    });
}

void batched_matmul_tn(const float* a, const int64_t* a_batch_shape, int64_t a_batch_rank,
                        const float* b, const int64_t* b_batch_shape, int64_t b_batch_rank,
                        const int64_t* out_batch_shape, int64_t out_batch_rank,
                        int64_t reduce, int64_t rows, int64_t cols, float* out) {
    auto offs = compute_batch_offsets(a_batch_shape, a_batch_rank, b_batch_shape, b_batch_rank,
                                       out_batch_shape, out_batch_rank);
    for_each_batch(static_cast<int64_t>(offs.a_offsets.size()), reduce * rows * cols, [&](int64_t idx) {
        matmul_tn(a + offs.a_offsets[idx] * reduce * rows, b + offs.b_offsets[idx] * reduce * cols,
                  out + static_cast<int64_t>(idx) * rows * cols, reduce, rows, cols);
    });
}

void index_select_bytes(const void* x, const int64_t* shape, int64_t ndim, int64_t dim,
                        const int64_t* indices, int64_t num_indices, void* out, int64_t esize) {
    int64_t outer = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= shape[i];
    int64_t inner = 1;
    for (int64_t i = dim + 1; i < ndim; ++i) inner *= shape[i];
    int64_t dim_size = shape[dim];
    const char* xb = static_cast<const char*>(x);
    char* ob = static_cast<char*>(out);
    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t n = 0; n < num_indices; ++n) {
            const char* src = xb + (o * dim_size * inner + indices[n] * inner) * esize;
            char* dst = ob + (o * num_indices * inner + n * inner) * esize;
            std::memcpy(dst, src, static_cast<size_t>(inner * esize));
        }
    }
}

void index_select(const float* x, const int64_t* shape, int64_t ndim, int64_t dim,
                   const int64_t* indices, int64_t num_indices, float* out) {
    index_select_bytes(x, shape, ndim, dim, indices, num_indices, out, 4);
}

void index_select_bwd(const float* grad_out, const int64_t* shape, int64_t ndim, int64_t dim,
                       const int64_t* indices, int64_t num_indices, float* grad_in) {
    int64_t outer = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= shape[i];
    int64_t inner = 1;
    for (int64_t i = dim + 1; i < ndim; ++i) inner *= shape[i];
    int64_t dim_size = shape[dim];

    std::fill(grad_in, grad_in + outer * dim_size * inner, 0.0f);
    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t n = 0; n < num_indices; ++n) {
            const float* src = grad_out + o * num_indices * inner + n * inner;
            float* dst = grad_in + o * dim_size * inner + indices[n] * inner;
            for (int64_t j = 0; j < inner; ++j) dst[j] += src[j];
        }
    }
}

float reduce_sum(const float* x, int64_t n) {
    float acc = 0.0f;
    for (int64_t i = 0; i < n; ++i) acc += x[i];
    return acc;
}

void axpy_(float* out, const float* x, float alpha, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] += alpha * x[i];
}

void im2col(const float* x, float* col, int64_t C, int64_t H, int64_t W,
            int64_t kH, int64_t kW, int64_t stride, int64_t padding,
            int64_t Hout, int64_t Wout) {
    int64_t HWout = Hout * Wout;
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t kh = 0; kh < kH; ++kh) {
            for (int64_t kw = 0; kw < kW; ++kw) {
                float* row = col + ((c * kH + kh) * kW + kw) * HWout;
                for (int64_t oh = 0; oh < Hout; ++oh) {
                    int64_t ih = oh * stride + kh - padding;
                    for (int64_t ow = 0; ow < Wout; ++ow) {
                        int64_t iw = ow * stride + kw - padding;
                        row[oh * Wout + ow] =
                            (ih >= 0 && ih < H && iw >= 0 && iw < W) ? x[(c * H + ih) * W + iw] : 0.0f;
                    }
                }
            }
        }
    }
}

void col2im(const float* dcol, float* dx, int64_t C, int64_t H, int64_t W,
            int64_t kH, int64_t kW, int64_t stride, int64_t padding,
            int64_t Hout, int64_t Wout) {
    std::fill(dx, dx + C * H * W, 0.0f);
    int64_t HWout = Hout * Wout;
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t kh = 0; kh < kH; ++kh) {
            for (int64_t kw = 0; kw < kW; ++kw) {
                const float* row = dcol + ((c * kH + kh) * kW + kw) * HWout;
                for (int64_t oh = 0; oh < Hout; ++oh) {
                    int64_t ih = oh * stride + kh - padding;
                    for (int64_t ow = 0; ow < Wout; ++ow) {
                        int64_t iw = ow * stride + kw - padding;
                        if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                            dx[(c * H + ih) * W + iw] += row[oh * Wout + ow];
                        }
                    }
                }
            }
        }
    }
}

void add_bias_nchw(const float* x, const float* bias, float* out, int64_t N, int64_t C, int64_t HW) {
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            const float* xrow = x + (n * C + c) * HW;
            float* orow = out + (n * C + c) * HW;
            float bv = bias[c];
            for (int64_t i = 0; i < HW; ++i) orow[i] = xrow[i] + bv;
        }
    }
}

void sum_over_batch_and_spatial(const float* dy, float* db, int64_t N, int64_t C, int64_t HW) {
    std::fill(db, db + C, 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            const float* row = dy + (n * C + c) * HW;
            float s = 0.0f;
            for (int64_t i = 0; i < HW; ++i) s += row[i];
            db[c] += s;
        }
    }
}

void maxpool2d_fwd(const float* x, float* out, int64_t* argmax,
                    int64_t N, int64_t C, int64_t H, int64_t W,
                    int64_t kernel_size, int64_t stride,
                    int64_t Hout, int64_t Wout) {
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            const float* xin = x + (n * C + c) * H * W;
            float* oout = out + (n * C + c) * Hout * Wout;
            int64_t* aout = argmax + (n * C + c) * Hout * Wout;
            for (int64_t oh = 0; oh < Hout; ++oh) {
                for (int64_t ow = 0; ow < Wout; ++ow) {
                    float best = -std::numeric_limits<float>::infinity();
                    int64_t best_idx = -1;
                    for (int64_t kh = 0; kh < kernel_size; ++kh) {
                        int64_t ih = oh * stride + kh;
                        for (int64_t kw = 0; kw < kernel_size; ++kw) {
                            int64_t iw = ow * stride + kw;
                            float v = xin[ih * W + iw];
                            if (v > best) {
                                best = v;
                                best_idx = ih * W + iw;
                            }
                        }
                    }
                    oout[oh * Wout + ow] = best;
                    aout[oh * Wout + ow] = best_idx;
                }
            }
        }
    }
}

void maxpool2d_bwd(const float* grad_out, const int64_t* argmax, float* grad_in,
                    int64_t N, int64_t C, int64_t H, int64_t W,
                    int64_t Hout, int64_t Wout) {
    std::fill(grad_in, grad_in + N * C * H * W, 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            const float* gout = grad_out + (n * C + c) * Hout * Wout;
            const int64_t* aout = argmax + (n * C + c) * Hout * Wout;
            float* gin = grad_in + (n * C + c) * H * W;
            for (int64_t i = 0; i < Hout * Wout; ++i) {
                gin[aout[i]] += gout[i];
            }
        }
    }
}

namespace {
// Row-major strides for `shape` (ndim entries): stride[ndim-1] = 1,
// stride[i] = stride[i+1] * shape[i+1]. Shared by transpose's own
// input- and output-side coordinate math.
void row_major_strides(const int64_t* shape, int64_t ndim, int64_t* strides) {
    strides[ndim - 1] = 1;
    for (int64_t i = ndim - 2; i >= 0; --i) strides[i] = strides[i + 1] * shape[i + 1];
}
} // namespace

namespace {
// Permuted-stride copy: out is contiguous with out_shape; input is read
// at strides in_strides[d] (already permuted to match out's axes). An
// odometer over the output coordinates -- no per-element division, and
// the innermost axis runs as a tight strided loop -- replaces the old
// per-element coordinate decomposition (a divide per axis per element),
// which made transposing a few hundred thousand elements cost
// milliseconds.
template <typename T>
void strided_copy(const T* x, const int64_t* out_shape, const int64_t* in_strides, int64_t ndim, T* out) {
    int64_t n = 1;
    for (int64_t i = 0; i < ndim; ++i) n *= out_shape[i];
    if (n == 0) return;
    if (ndim == 0) { out[0] = x[0]; return; }
    int64_t inner = out_shape[ndim - 1];
    int64_t inner_stride = in_strides[ndim - 1];
    std::vector<int64_t> coord(static_cast<size_t>(ndim), 0);
    int64_t in_off = 0;
    int64_t out_off = 0;
    int64_t outer_count = n / inner;
    for (int64_t it = 0; it < outer_count; ++it) {
        const T* src = x + in_off;
        T* dst = out + out_off;
        if (inner_stride == 1) {
            for (int64_t i = 0; i < inner; ++i) dst[i] = src[i];
        } else {
            for (int64_t i = 0; i < inner; ++i) dst[i] = src[i * inner_stride];
        }
        out_off += inner;
        // advance the odometer over axes [0, ndim-2]
        for (int64_t d = ndim - 2; d >= 0; --d) {
            ++coord[d];
            in_off += in_strides[d];
            if (coord[d] < out_shape[d]) break;
            in_off -= in_strides[d] * out_shape[d];
            coord[d] = 0;
        }
    }
}
}  // namespace

void transpose_bytes(const void* x, const int64_t* shape, int64_t ndim,
                     int64_t dim0, int64_t dim1, void* out, int64_t esize) {
    std::vector<int64_t> strides(static_cast<size_t>(ndim));
    row_major_strides(shape, ndim, strides.data());
    std::vector<int64_t> out_shape(shape, shape + ndim);
    std::swap(out_shape[dim0], out_shape[dim1]);
    std::vector<int64_t> in_strides(strides);
    std::swap(in_strides[dim0], in_strides[dim1]);   // out axis d reads input axis perm(d)
    switch (esize) {
        case 1: strided_copy(static_cast<const uint8_t*>(x), out_shape.data(), in_strides.data(), ndim, static_cast<uint8_t*>(out)); break;
        case 2: strided_copy(static_cast<const uint16_t*>(x), out_shape.data(), in_strides.data(), ndim, static_cast<uint16_t*>(out)); break;
        case 4: strided_copy(static_cast<const uint32_t*>(x), out_shape.data(), in_strides.data(), ndim, static_cast<uint32_t*>(out)); break;
        case 8: strided_copy(static_cast<const uint64_t*>(x), out_shape.data(), in_strides.data(), ndim, static_cast<uint64_t*>(out)); break;
        default: throw std::runtime_error("transpose: unsupported element size");
    }
}

void transpose(const float* x, const int64_t* shape, int64_t ndim,
               int64_t dim0, int64_t dim1, float* out) {
    int64_t n = 1;
    for (int64_t i = 0; i < ndim; ++i) n *= shape[i];
    if (n < kParallelMin) {
        transpose_bytes(x, shape, ndim, dim0, dim1, out, 4);
        return;
    }
    // Large tensors (attention's head split and merge): rows of the output in parallel, each row a contiguous
    // copy whenever the swapped axes leave the innermost axis in place.
    std::vector<int64_t> in_strides(static_cast<size_t>(ndim)), out_shape(shape, shape + ndim),
        out_strides(static_cast<size_t>(ndim));
    contiguous_strides(shape, ndim, in_strides.data());
    std::swap(out_shape[dim0], out_shape[dim1]);
    std::swap(in_strides[dim0], in_strides[dim1]);
    contiguous_strides(out_shape.data(), ndim, out_strides.data());
    Coalesced c = coalesce(out_shape.data(), ndim, in_strides.data(), out_strides.data());
    const int64_t inner = c.inner(), is = c.sa.back();
    for_row_chunks(c.rows(), inner, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            int64_t oi, oo;
            c.row_offsets(r, oi, oo);
            float* po = out + r * inner;
            if (is == 1) std::memcpy(po, x + oi, static_cast<size_t>(inner) * sizeof(float));
            else
                for (int64_t j = 0; j < inner; ++j) po[j] = x[oi + j * is];
        }
    });
}

void slice_bytes(const void* x, const int64_t* shape, int64_t ndim,
                 int64_t dim, int64_t start, int64_t stop, void* out, int64_t esize) {
    int64_t outer = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= shape[i];
    int64_t inner = 1;
    for (int64_t i = dim + 1; i < ndim; ++i) inner *= shape[i];
    int64_t dim_size = shape[dim];
    int64_t size = stop - start;
    const char* xb = static_cast<const char*>(x);
    char* ob = static_cast<char*>(out);
    for (int64_t o = 0; o < outer; ++o) {
        const char* src = xb + (o * dim_size * inner + start * inner) * esize;
        char* dst = ob + (o * size * inner) * esize;
        std::memcpy(dst, src, static_cast<size_t>(size * inner * esize));
    }
}

void slice(const float* x, const int64_t* shape, int64_t ndim,
           int64_t dim, int64_t start, int64_t stop, float* out) {
    slice_bytes(x, shape, ndim, dim, start, stop, out, 4);
}

void scatter_range_bytes(const void* x, const int64_t* full_shape, int64_t ndim,
                         int64_t dim, int64_t start, int64_t stop, void* out, int64_t esize) {
    int64_t outer = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= full_shape[i];
    int64_t inner = 1;
    for (int64_t i = dim + 1; i < ndim; ++i) inner *= full_shape[i];
    int64_t dim_size = full_shape[dim];
    int64_t size = stop - start;
    const char* xb = static_cast<const char*>(x);
    char* ob = static_cast<char*>(out);
    for (int64_t o = 0; o < outer; ++o) {
        const char* src = xb + (o * size * inner) * esize;
        char* dst = ob + (o * dim_size * inner + start * inner) * esize;
        std::memcpy(dst, src, static_cast<size_t>(size * inner * esize));
    }
}

void scatter_range(const float* x, const int64_t* full_shape, int64_t ndim,
                    int64_t dim, int64_t start, int64_t stop, float* out) {
    scatter_range_bytes(x, full_shape, ndim, dim, start, stop, out, 4);
}

} // namespace kan::cpu
