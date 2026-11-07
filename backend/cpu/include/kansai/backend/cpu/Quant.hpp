#pragma once
// Packed (compressed) weight matrices and the kernels that use them
// WITHOUT ever expanding the matrix back to float32.
//
// A weight matrix W is (rows = output features N, cols = input features
// K), row-major, the layout every Hugging Face checkpoint uses
// (`nn.Linear.weight`), and the matmul is y = x @ W^T. Quantization runs
// along K in groups of `group` consecutive weights sharing one float16
// scale:
//
//   F16 / BF16   2 bytes/weight raw, no scales        16 bits/weight
//   Q8           int8, w = q * scale                   8 + 16/group
//   Q4           4-bit uniform: w = (q-8) * scale      4 + 16/group
//   Q4NL         4-bit NON-uniform ("NormalFloat"): the 16 codes are
//                the quantiles of a normal distribution, matching the
//                bell-shaped distribution trained weights actually
//                have, so the same 4 bits buy lower error than a
//                uniform grid. w = lut[q]/127 * scale. Same kernel and
//                speed as Q4 -- only the 16-entry int8 lookup table
//                differs.
//
// Bits/weight at group=64: Q8 8.25, Q4/Q4NL 4.25.
//
// 4-bit layout: a 32-weight block is 16 bytes; the LOW nibbles hold
// weights 0..15 of the block and the HIGH nibbles weights 16..31 (the
// llama.cpp Q4_0 arrangement). Unpacking is then two vector ops and
// each half lines up with a contiguous run of the activation vector.

#include "kansai/backend/cpu/Cast.hpp"

#include <cstdint>

namespace kan::cpu {

// Q2K..Q6K are llama.cpp / GGUF's "K-quant" formats, read in their own
// on-disk block layout (256 weights per block, scales inside the block;
// see KQuant.hpp). They are what Ollama and llama.cpp model files hold, and
// are used directly -- nothing is converted when a GGUF is loaded.
// Q80 is GGUF's Q8_0, also read in place: 32 weights per block, each block
// a float16 scale followed by 32 int8 codes (34 bytes, 8.5 bits/weight).
enum class QFormat : uint8_t { F16 = 0, BF16 = 1, Q8 = 2, Q4 = 3, Q4NL = 4, Q3K = 5, Q4K = 6, Q5K = 7, Q6K = 8, Q2K = 9, Q80 = 10 };

inline bool qformat_has_scales(QFormat f) { return f == QFormat::Q8 || f == QFormat::Q4 || f == QFormat::Q4NL; }
inline bool qformat_is_kquant(QFormat f) { return f >= QFormat::Q3K && f <= QFormat::Q2K; }

// Bytes of packed data for ONE row of `cols` weights.
int64_t packed_row_bytes(QFormat fmt, int64_t cols);
// Number of float16 scales for the whole matrix (0 for F16 / BF16).
int64_t packed_scale_count(QFormat fmt, int64_t rows, int64_t cols, int group);
// Validates rows/cols/group for a format; returns an error string or nullptr.
const char* packed_check(QFormat fmt, int64_t cols, int group);

struct PackedView {
    QFormat fmt;
    int64_t rows;
    int64_t cols;
    int group;
    const uint8_t* data;      // rows * packed_row_bytes
    const uint16_t* scales;   // rows * (cols / group) float16, or nullptr
};

// Quantize `rows x cols` weights (read from `src` in `src_type`: float32,
// float16 or bfloat16 -- straight from a memory-mapped checkpoint, never
// materializing a float32 copy) into the packed layout. `clip_search`
// tries a few shrunken scales per group and keeps the one with the
// lowest squared error (it can only reduce error, at the cost of
// quantizing a few times slower; irrelevant to inference speed).
void quantize_rows(const void* src, Elem src_type, int64_t rows, int64_t cols, QFormat fmt, int group,
                   bool clip_search, uint8_t* data, uint16_t* scales);

// Expand `nrows` rows starting at `row0` into float32 (nrows x cols).
void dequantize_rows(const PackedView& w, int64_t row0, int64_t nrows, float* out);

// y[N] = W x for a single activation vector (the autoregressive-decode
// shape): memory-bandwidth-bound, so it reads the packed bytes once and
// converts in registers. Parallel over rows.
void packed_gemv(const PackedView& w, const float* x, float* y);

// Single-vector products of the 4-/8-bit formats normally round the
// activation vector to int8 (blocks of 32, one scale each) so the dot
// products run as integer SDOT -- ~2-3x faster, since without it the
// kernel is bound by float conversion, not memory. Costs <0.5% relative
// error per product (the activation rounding). Turn off for the exact
// float32-activation kernels (what the unit tests compare against).
void set_packed_int8_activations(bool on);
bool packed_int8_activations();
// When on, packed_gemm computes every row exactly as packed_gemv computes it alone, so a prompt run in one call and
// run one token at a time give the same bits (with fixed-order float products, kansai.use_batch_invariant()).
void set_batch_invariant(bool on);
bool batch_invariant();

// Y[S x N] = X[S x K] W^T for S activation rows: S == 1 takes the gemv
// path; larger S dequantizes row tiles (in parallel) and hands each to
// the platform sgemm, so the dequantization cost is amortized over S.
void packed_gemm(const PackedView& w, const float* X, int64_t S, float* Y, int64_t ldy = -1);

// out[S x K] = G[S x N] W -- the transposed product (the gradient of the
// activations through a frozen packed weight, what QLoRA-style
// fine-tuning needs). Same tiling as packed_gemm.
// `ldg` is G's row stride (default w.rows); with accumulate the result is ADDED to `out`.
void packed_gemm_t(const PackedView& w, const float* G, int64_t S, float* out, int64_t ldg = -1, bool accumulate = false);

// The 16-entry int8 codebook of a 4-bit format (uniform: -8..7;
// NormalFloat: round(127 * nf4)). Exposed for tests.
const int8_t* q4_codebook(QFormat fmt);

}  // namespace kan::cpu
