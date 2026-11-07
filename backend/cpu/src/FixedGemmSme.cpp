// The fixed-order chains of FixedGemm.cpp through SME, the matrix unit of Apple's M4 and later. FMOPA adds x[i] * y[j]
// to every element of a 16 x 16 tile of ZA with one rounding, as std::fma does, so each output gets the same chain over
// k as on the NEON path, and the same bits. Built with +sme for this file alone; FixedGemm.cpp calls it only on a chip
// that reports FEAT_SME. Nothing here calls out of streaming mode.
#if defined(__aarch64__) && defined(__ARM_FEATURE_SME)
#include <arm_sme.h>
#include <cstdint>

namespace kan::cpu::sme {

// Tiles of 32 x 32, held in ZA's four 16 x 16 tiles: 0 = rows 0-15 x columns 0-15, 1 = rows 0-15 x 16-31,
// 2 = rows 16-31 x 0-15, 3 = rows 16-31 x 16-31. Ap holds panels of 32 rows (Ap[k * 32 + r]), Bp panels of 32
// columns (Bp[k * 32 + j]), each `depth` deep, of which kc steps are used. For row panels [p0, p1) and column panels
// [q0, q1), the tile at out + (32 p) * ldc + 32 q, cut to `rows` x `cols` from its corner, becomes its value if
// `resume`, else 0, plus the panels' product.
__arm_new("za") __arm_locally_streaming
void tiles(const float* Ap, const float* Bp, int64_t depth, int64_t kc, float* out, int64_t ldc, bool resume,
           int64_t rows, int64_t cols, int64_t p0, int64_t p1, int64_t q0, int64_t q1) {
    const svbool_t all = svptrue_b32();
    for (int64_t q = q0; q < q1; ++q) {
        const int64_t nr = cols - 32 * q < 32 ? cols - 32 * q : 32;
        const svbool_t left = svwhilelt_b32(int64_t{0}, nr), right = svwhilelt_b32(int64_t{16}, nr);
        for (int64_t p = p0; p < p1; ++p) {
            const int64_t mr = rows - 32 * p < 32 ? rows - 32 * p : 32;
            float* c = out + 32 * p * ldc + 32 * q;
            svzero_za();
            if (resume)
                for (int64_t r = 0; r < mr; ++r) {
                    const uint32_t s = static_cast<uint32_t>(r & 15);
                    if (r < 16) {
                        svld1_hor_za32(0, s, left, c + r * ldc);
                        svld1_hor_za32(1, s, right, c + r * ldc + 16);
                    } else {
                        svld1_hor_za32(2, s, left, c + r * ldc);
                        svld1_hor_za32(3, s, right, c + r * ldc + 16);
                    }
                }
            const float* A = Ap + p * 32 * depth;
            const float* B = Bp + q * 32 * depth;
            for (int64_t k = 0; k < kc; ++k, A += 32, B += 32) {
                const svfloat32_t x0 = svld1_f32(all, A), x1 = svld1_f32(all, A + 16);
                const svfloat32_t y0 = svld1_f32(all, B), y1 = svld1_f32(all, B + 16);
                svmopa_za32_f32_m(0, all, all, x0, y0);
                svmopa_za32_f32_m(1, all, all, x0, y1);
                svmopa_za32_f32_m(2, all, all, x1, y0);
                svmopa_za32_f32_m(3, all, all, x1, y1);
            }
            for (int64_t r = 0; r < mr; ++r) {
                const uint32_t s = static_cast<uint32_t>(r & 15);
                if (r < 16) {
                    svst1_hor_za32(0, s, left, c + r * ldc);
                    svst1_hor_za32(1, s, right, c + r * ldc + 16);
                } else {
                    svst1_hor_za32(2, s, left, c + r * ldc);
                    svst1_hor_za32(3, s, right, c + r * ldc + 16);
                }
            }
        }
    }
}

}  // namespace kan::cpu::sme
#endif
