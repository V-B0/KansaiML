#pragma once
// Matrix products in a fixed order, so that every machine computes the same bits.
//
// Every output is one chain of fused multiply-adds over k in increasing order, starting from +0:
//     out[i][j] = fma(A[i][K-1], B[K-1][j], ... fma(A[i][1], B[1][j], fma(A[i][0], B[0][j], 0.0f)))
// IEEE 754 rounds each fma exactly once, so the chain has one correct answer, whatever the chip. Tiling, threads and
// vector width only decide which outputs are computed side by side, never the order inside one: the vectors run
// across j, and a block of k left for later resumes from the float32 value it stopped at. Accelerate, OpenBLAS and
// MPS pick their own order, which may change with the chip, the thread count or the library version.

#include <cstdint>

namespace kan::cpu {

// out (M x N, row-major) = A (M x K) times B (K x N), where A(i, k) = a[i * a_rs + k * a_cs] and
// B(k, j) = b[k * b_rs + j * b_cs]. So a plain product passes (K, 1) and (N, 1); a transposed operand swaps its pair.
void fixed_gemm(const float* a, int64_t a_rs, int64_t a_cs, const float* b, int64_t b_rs, int64_t b_cs, float* out,
                int64_t M, int64_t K, int64_t N);

// The same chain one output at a time, with std::fma: the definition, for tests.
void fixed_gemm_reference(const float* a, int64_t a_rs, int64_t a_cs, const float* b, int64_t b_rs, int64_t b_cs,
                          float* out, int64_t M, int64_t K, int64_t N);

// When on, matmul, matmul_nt, matmul_tn and their batched forms use fixed_gemm. Off by default where a BLAS
// library is linked; builds without one always use fixed_gemm. Set KANSAI_FIXED_ORDER=1 to start with it on.
bool fixed_order();
void set_fixed_order(bool on);

// Whether fixed_gemm runs on SME, the matrix unit of the M4 and later: on where the chip has it, unless
// KANSAI_FIXED_SME=0. The bits are the same either way; tests switch it to compare the two.
bool fixed_sme_available();
bool fixed_sme();
void set_fixed_sme(bool on);

}  // namespace kan::cpu
