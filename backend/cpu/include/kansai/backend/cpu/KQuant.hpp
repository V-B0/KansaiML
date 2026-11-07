#pragma once
// GGUF K-quant weight formats (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K): 256 weights per
// super-block, with per-sub-block integer scales (and, for Q4_K / Q5_K,
// Q2_K, minimums) packed inside the block next to the codes, and the block's two
// float16 super-scales. A matrix row is K/256 consecutive blocks.
//
//   block bytes   layout
//   Q2_K   84     scales[16] qs[64] d(f16) dmin(f16)        2.625 bits/weight
//   Q3_K  110     hmask[32] qs[64] scales[12] d(f16)        3.4375 bits/weight
//   Q4_K  144     d(f16) dmin(f16) scales[12] qs[128]       4.5
//   Q5_K  176     d(f16) dmin(f16) scales[12] qh[32] qs[128] 5.5
//   Q6_K  210     ql[128] qh[64] scales[16](int8) d(f16)    6.5625
//
// The dot-product kernels quantize the activation vector to int8 in blocks
// of 256 (one float scale and sixteen per-16 sums each -- the sums handle
// the minimum terms) and accumulate with integer SDOT instructions.

#include "kansai/backend/cpu/Quant.hpp"

namespace kan::cpu {

int64_t kquant_block_bytes(QFormat f);
// Expand one row of `cols` weights (cols a multiple of 256) to float32.
void kquant_dequant_row(QFormat f, const uint8_t* row, int64_t cols, float* out);
// y[N] = W x using int8 activations (llama.cpp's Q8_K scheme). Parallel over rows.
void kquant_gemv(const PackedView& w, const float* x, float* y);
// Y[S][N] = X[S][K] W^T for a handful of activation rows (2..kMaxMultiRows): each weight
// block is decoded ONCE and dotted with all S rows, so the cost stays close to one
// gemv -- this is what makes speculative decoding / short chunks nearly free.
constexpr int kMaxMultiRows = 8;
void kquant_gemm_small(const PackedView& w, const float* X, int64_t S, float* Y, int64_t ldy);

// Enable/disable the I8MM (SMMLA) multi-row kernels (on by default where the CPU has them).
void set_kquant_i8mm(bool on);

// Quantize one row of `cols` float32 weights to Q4_K, Q5_K, Q6_K or Q8_0 (packed_row_bytes(f, cols) bytes) as ggml's
// reference quantizers do, with every operation rounded on its own: the same bytes on any IEEE-754 machine
// (KQuantize.cpp, built with -ffp-contract=off).
void kquant_quantize_row(QFormat f, const float* x, int64_t cols, uint8_t* out);

}  // namespace kan::cpu
