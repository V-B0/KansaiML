#include "kansai/backend/cpu/FixedGemm.hpp"
#include "kansai/backend/cpu/Parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

// Layout (as in BLIS and GotoBLAS): both operands are copied into panels whose k runs down the rows, A in panels of
// MR rows and B in panels of NR columns, and a micro-kernel computes one MR x NR tile of the output, holding it in
// registers for KC steps of k. Copying changes no values. Each operand is packed for all of k at once (in chunks of
// bounded size), and each parallel task takes its own tiles through the k blocks in increasing order, so every
// output's chain is resumed in order by the one thread that owns it, with no waiting between blocks. On a chip with SME
// (M4 and later) the tiles are 32 x 32 and run on the matrix unit (FixedGemmSme.cpp), with the same chains.
//
// This file must not be built with -ffast-math, which would let the compiler reorder or split the chains.

namespace kan::cpu {
#if defined(KANSAI_HAS_SME)
namespace sme {
void tiles(const float* Ap, const float* Bp, int64_t depth, int64_t kc, float* out, int64_t ldc, bool resume,
           int64_t rows, int64_t cols, int64_t p0, int64_t p1, int64_t q0, int64_t q1);
}
#endif
namespace {

constexpr int64_t MR = 8, NR = 12;          // one NEON tile: 8 rows x 12 columns = 24 registers of accumulators
constexpr int64_t KC = 512;                 // k steps per block: an A panel (16 KB) and a B panel (24 KB) sit in L1
constexpr int64_t PACK_FLOATS = int64_t{1} << 22;  // each packed operand holds at most about 16 MB at a time
constexpr int64_t ROW_PANELS = 8, COL_PANELS = 8;  // a parallel task: at most 64 rows x 96 columns

std::atomic<bool> g_fixed{[] {
    const char* e = std::getenv("KANSAI_FIXED_ORDER");
    return e && e[0] == '1';
}()};

// Only Apple's report is read so far; elsewhere (Linux on Arm) the NEON path runs, with the same bits.
bool chip_has_sme() {
#if defined(KANSAI_HAS_SME) && defined(__APPLE__)
    int v = 0;
    size_t n = sizeof(v);
    return sysctlbyname("hw.optional.arm.FEAT_SME", &v, &n, nullptr, 0) == 0 && v == 1;
#else
    return false;
#endif
}
const bool g_sme_available = chip_has_sme();
std::atomic<bool> g_sme{g_sme_available && !(std::getenv("KANSAI_FIXED_SME") && std::getenv("KANSAI_FIXED_SME")[0] == '0')};

// Tile (MR x NR at c, row stride ldc) = its value if `resume`, else 0, plus A panel times B panel over kc steps.
#if defined(__aarch64__)
void micro(const float* A, const float* B, int64_t kc, float* c, int64_t ldc, bool resume) {
#define KAN_ROW(r) float32x4_t c##r##0, c##r##1, c##r##2;
    KAN_ROW(0) KAN_ROW(1) KAN_ROW(2) KAN_ROW(3) KAN_ROW(4) KAN_ROW(5) KAN_ROW(6) KAN_ROW(7)
#undef KAN_ROW
    if (resume) {
#define KAN_LOAD(r) c##r##0 = vld1q_f32(c + r * ldc); c##r##1 = vld1q_f32(c + r * ldc + 4); c##r##2 = vld1q_f32(c + r * ldc + 8);
        KAN_LOAD(0) KAN_LOAD(1) KAN_LOAD(2) KAN_LOAD(3) KAN_LOAD(4) KAN_LOAD(5) KAN_LOAD(6) KAN_LOAD(7)
#undef KAN_LOAD
    } else {
        const float32x4_t z = vdupq_n_f32(0.0f);
#define KAN_ZERO(r) c##r##0 = z; c##r##1 = z; c##r##2 = z;
        KAN_ZERO(0) KAN_ZERO(1) KAN_ZERO(2) KAN_ZERO(3) KAN_ZERO(4) KAN_ZERO(5) KAN_ZERO(6) KAN_ZERO(7)
#undef KAN_ZERO
    }
    for (int64_t k = 0; k < kc; ++k, A += MR, B += NR) {
        const float32x4x2_t a = vld1q_f32_x2(A);
        const float32x4x3_t b = vld1q_f32_x3(B);
        const float32x4_t a0 = a.val[0], a1 = a.val[1], b0 = b.val[0], b1 = b.val[1], b2 = b.val[2];
        // c + b * a[lane], rounded once: the same value as std::fma(a[lane], b, c) in each lane.
#define KAN_FMA(r, a, lane) c##r##0 = vfmaq_laneq_f32(c##r##0, b0, a, lane); \
                            c##r##1 = vfmaq_laneq_f32(c##r##1, b1, a, lane); \
                            c##r##2 = vfmaq_laneq_f32(c##r##2, b2, a, lane);
        KAN_FMA(0, a0, 0) KAN_FMA(1, a0, 1) KAN_FMA(2, a0, 2) KAN_FMA(3, a0, 3)
        KAN_FMA(4, a1, 0) KAN_FMA(5, a1, 1) KAN_FMA(6, a1, 2) KAN_FMA(7, a1, 3)
#undef KAN_FMA
    }
#define KAN_STORE(r) vst1q_f32(c + r * ldc, c##r##0); vst1q_f32(c + r * ldc + 4, c##r##1); vst1q_f32(c + r * ldc + 8, c##r##2);
    KAN_STORE(0) KAN_STORE(1) KAN_STORE(2) KAN_STORE(3) KAN_STORE(4) KAN_STORE(5) KAN_STORE(6) KAN_STORE(7)
#undef KAN_STORE
}
#else
// Elsewhere the same chains in plain C++. std::fma is exact everywhere, but fast only where the compiler may use a
// hardware fma (x86-64 needs -mfma or -march=haswell or later).
void micro(const float* A, const float* B, int64_t kc, float* c, int64_t ldc, bool resume) {
    float t[MR][NR];
    for (int64_t r = 0; r < MR; ++r)
        for (int64_t j = 0; j < NR; ++j) t[r][j] = resume ? c[r * ldc + j] : 0.0f;
    for (int64_t k = 0; k < kc; ++k, A += MR, B += NR)
        for (int64_t r = 0; r < MR; ++r)
            for (int64_t j = 0; j < NR; ++j) t[r][j] = std::fma(A[r], B[j], t[r][j]);
    for (int64_t r = 0; r < MR; ++r)
        for (int64_t j = 0; j < NR; ++j) c[r * ldc + j] = t[r][j];
}
#endif

#if defined(__aarch64__)
// Four rows of four floats, transposed in place: afterwards r_i holds element i of each row.
inline void transpose4(float32x4_t& r0, float32x4_t& r1, float32x4_t& r2, float32x4_t& r3) {
    const float32x4x2_t t01 = vtrnq_f32(r0, r1), t23 = vtrnq_f32(r2, r3);
    r0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
    r1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
    r2 = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
    r3 = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
}
#endif

// One panel: `lines` rows of A (or columns of B), line l's k-th value at src[l * gap + k * step], for k < kc, into
// P[k * W + l]; lines past `lines` are zeros.
template <int64_t W>
void pack(const float* src, int64_t gap, int64_t step, int64_t lines, int64_t kc, float* P) {
    if (lines == W && gap == 1) {  // the lines lie side by side: each k is one run of W floats
        for (int64_t k = 0; k < kc; ++k) std::memcpy(P + k * W, src + k * step, sizeof(float) * W);
        return;
    }
#if defined(__aarch64__)
    if (lines == W && step == 1 && W % 4 == 0) {  // each line runs along k: transpose it in blocks of 4 x 4
        int64_t k = 0;
        for (; k + 4 <= kc; k += 4)
            for (int64_t l = 0; l < W; l += 4) {
                const float* s0 = src + l * gap + k;
                float32x4_t r0 = vld1q_f32(s0), r1 = vld1q_f32(s0 + gap), r2 = vld1q_f32(s0 + 2 * gap), r3 = vld1q_f32(s0 + 3 * gap);
                transpose4(r0, r1, r2, r3);
                float* d = P + k * W + l;
                vst1q_f32(d, r0); vst1q_f32(d + W, r1); vst1q_f32(d + 2 * W, r2); vst1q_f32(d + 3 * W, r3);
            }
        for (; k < kc; ++k)
            for (int64_t l = 0; l < W; ++l) P[k * W + l] = src[l * gap + k];
        return;
    }
#endif
    for (int64_t k = 0; k < kc; ++k) {
        int64_t l = 0;
        for (; l < lines; ++l) P[k * W + l] = src[l * gap + k * step];
        for (; l < W; ++l) P[k * W + l] = 0.0f;
    }
}

int64_t ceil_div(int64_t x, int64_t y) { return (x + y - 1) / y; }

// pack(p) for every panel p < count, a few panels per parallel task.
template <class F>
void pack_panels(int64_t count, F&& pack) {
    const int64_t per = std::max<int64_t>(1, count / (4 * parallel_threads()));
    parallel_for(ceil_div(count, per), [&](int64_t t) {
        for (int64_t p = t * per; p < std::min(count, (t + 1) * per); ++p) pack(p);
    });
}

// The loops around the tiles, for panels PM rows by PN columns, each panel packed for all K steps. tiles(Ap, Bp, K, kc,
// resume, c, ldc, rows, cols, p0, p1, q0, q1) computes row panels [p0, p1) and column panels [q0, q1) of the block
// whose corner is at c (rows x cols), over the kc steps from where Ap and Bp point.
template <int64_t PM, int64_t PN, class Tiles>
void drive(const float* a, int64_t a_rs, int64_t a_cs, const float* b, int64_t b_rs, int64_t b_cs, float* out,
           int64_t M, int64_t K, int64_t N, Tiles&& tiles) {
    // Per thread, kept between calls: a batched product calls this from several pool threads at once.
    thread_local std::vector<float> a_buf, b_buf;
    const int64_t m_step = std::max(PM, PACK_FLOATS / K / PM * PM), n_step = std::max(PN, PACK_FLOATS / K / PN * PN);
    for (int64_t m0 = 0; m0 < M; m0 += m_step) {
        const int64_t m1 = std::min(M, m0 + m_step), row_panels = ceil_div(m1 - m0, PM);
        a_buf.resize(static_cast<size_t>(row_panels * PM * K));
        float* Ap = a_buf.data();
        pack_panels(row_panels, [&](int64_t p) {
            const int64_t i0 = m0 + p * PM;
            pack<PM>(a + i0 * a_rs, a_rs, a_cs, std::min(PM, m1 - i0), K, Ap + p * PM * K);
        });
        for (int64_t n0 = 0; n0 < N; n0 += n_step) {
            const int64_t n1 = std::min(N, n0 + n_step), col_panels = ceil_div(n1 - n0, PN);
            b_buf.resize(static_cast<size_t>(col_panels * PN * K));
            float* Bp = b_buf.data();
            pack_panels(col_panels, [&](int64_t q) {
                const int64_t j0 = n0 + q * PN;
                pack<PN>(b + j0 * b_cs, b_cs, b_rs, std::min(PN, n1 - j0), K, Bp + q * PN * K);
            });
            // Tasks of up to 64 rows x 96 columns, smaller until every thread has about four, so that slower cores
            // don't hold up the rest.
            int64_t rp = std::max<int64_t>(1, ROW_PANELS * MR / PM), cp = std::max<int64_t>(1, COL_PANELS * NR / PN);
            while (ceil_div(row_panels, rp) * ceil_div(col_panels, cp) < 4 * parallel_threads() && (rp > 1 || cp > 1)) {
                if (rp >= cp) rp = (rp + 1) / 2;
                else cp = (cp + 1) / 2;
            }
            const int64_t col_groups = ceil_div(col_panels, cp);
            parallel_for(ceil_div(row_panels, rp) * col_groups, [&](int64_t task) {
                const int64_t g = task / col_groups, h = task % col_groups;
                for (int64_t k0 = 0; k0 < K; k0 += KC)
                    tiles(Ap + k0 * PM, Bp + k0 * PN, K, std::min(KC, K - k0), k0 > 0, out + m0 * N + n0, N, m1 - m0,
                          n1 - n0, g * rp, std::min(row_panels, (g + 1) * rp), h * cp, std::min(col_panels, (h + 1) * cp));
            });
        }
    }
}

void neon_tiles(const float* Ap, const float* Bp, int64_t depth, int64_t kc, bool resume, float* out, int64_t ldc,
                int64_t rows, int64_t cols, int64_t p0, int64_t p1, int64_t q0, int64_t q1) {
    for (int64_t q = q0; q < q1; ++q) {
        const int64_t nr = std::min(NR, cols - q * NR);
        for (int64_t p = p0; p < p1; ++p) {
            const int64_t mr = std::min(MR, rows - p * MR);
            float* c = out + p * MR * ldc + q * NR;
            if (mr == MR && nr == NR) {
                micro(Ap + p * MR * depth, Bp + q * NR * depth, kc, c, ldc, resume);
                continue;
            }
            // An edge tile runs the same chains on a full-size copy; only its real part is kept.
            float t[MR * NR] = {};
            if (resume)
                for (int64_t r = 0; r < mr; ++r) std::memcpy(t + r * NR, c + r * ldc, sizeof(float) * nr);
            micro(Ap + p * MR * depth, Bp + q * NR * depth, kc, t, NR, resume);
            for (int64_t r = 0; r < mr; ++r) std::memcpy(c + r * ldc, t + r * NR, sizeof(float) * nr);
        }
    }
}

}  // namespace

bool fixed_order() { return g_fixed.load(std::memory_order_relaxed); }
void set_fixed_order(bool on) { g_fixed.store(on, std::memory_order_relaxed); }
bool fixed_sme_available() { return g_sme_available; }
bool fixed_sme() { return g_sme.load(std::memory_order_relaxed); }
void set_fixed_sme(bool on) { g_sme.store(on && g_sme_available, std::memory_order_relaxed); }

void fixed_gemm(const float* a, int64_t a_rs, int64_t a_cs, const float* b, int64_t b_rs, int64_t b_cs, float* out,
                int64_t M, int64_t K, int64_t N) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        std::fill(out, out + M * N, 0.0f);
        return;
    }
#if defined(KANSAI_HAS_SME)
    if (fixed_sme()) {
        drive<32, 32>(a, a_rs, a_cs, b, b_rs, b_cs, out, M, K, N,
                      [](const float* Ap, const float* Bp, int64_t depth, int64_t kc, bool resume, float* c, int64_t ldc,
                         int64_t rows, int64_t cols, int64_t p0, int64_t p1, int64_t q0, int64_t q1) {
                          sme::tiles(Ap, Bp, depth, kc, c, ldc, resume, rows, cols, p0, p1, q0, q1);
                      });
        return;
    }
#endif
    drive<MR, NR>(a, a_rs, a_cs, b, b_rs, b_cs, out, M, K, N, neon_tiles);
}

void fixed_gemm_reference(const float* a, int64_t a_rs, int64_t a_cs, const float* b, int64_t b_rs, int64_t b_cs,
                          float* out, int64_t M, int64_t K, int64_t N) {
    for (int64_t i = 0; i < M; ++i)
        for (int64_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) acc = std::fma(a[i * a_rs + k * a_cs], b[k * b_rs + j * b_cs], acc);
            out[i * N + j] = acc;
        }
}

}  // namespace kan::cpu
