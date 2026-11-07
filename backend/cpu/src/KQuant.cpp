#include "kansai/backend/cpu/KQuant.hpp"
#include "kansai/backend/cpu/Cast.hpp"
#include "kansai/backend/cpu/Parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace kan::cpu {

namespace {

constexpr int QK = 256;
std::atomic<bool> g_use_i8mm{true};

inline float rd_f16(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return f16_to_f32(h);
}

// Scale/min pair j (0..7) of a Q4_K / Q5_K block's 12 packed 6-bit bytes.
inline void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}


// All eight (scale, min) pairs of a Q4_K / Q5_K block at once: bytes 0..7 of `out` are the scales,
// bytes 8..15 the mins. The same unpacking as scale_min_k4, done on 32-bit words (about 12 operations
// instead of 8 calls with branches -- this was the hot spot of the multi-row kernels).
inline void unpack_scales_k4(const uint8_t* q12, uint8_t* sc, uint8_t* mn) {
    constexpr uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
    uint32_t u[4];
    std::memcpy(u, q12, 12);
    u[3] = ((u[2] >> 4) & k2) | (((u[1] >> 6) & k3) << 4);
    const uint32_t aux = u[1] & k1;
    u[1] = (u[2] & k2) | (((u[0] >> 6) & k3) << 4);
    u[2] = aux;
    u[0] &= k1;
    std::memcpy(sc, &u[0], 8);
    std::memcpy(mn, &u[2], 8);
}

// The sixteen signed 6-bit scales of a Q3_K block, from its 12 packed bytes.
inline void scales_q3k(const uint8_t* b, int8_t* out) {
    for (int j = 0; j < 4; ++j) {
        out[j]      = static_cast<int8_t>(((b[j] & 15)      | (((b[8 + j] >> 0) & 3) << 4)) - 32);
        out[4 + j]  = static_cast<int8_t>(((b[4 + j] & 15)  | (((b[8 + j] >> 2) & 3) << 4)) - 32);
        out[8 + j]  = static_cast<int8_t>(((b[j] >> 4)      | (((b[8 + j] >> 4) & 3) << 4)) - 32);
        out[12 + j] = static_cast<int8_t>(((b[4 + j] >> 4)  | (((b[8 + j] >> 6) & 3) << 4)) - 32);
    }
}

}  // namespace

int64_t kquant_block_bytes(QFormat f) {
    switch (f) {
        case QFormat::Q2K: return 84;
        case QFormat::Q3K: return 110;
        case QFormat::Q4K: return 144;
        case QFormat::Q5K: return 176;
        case QFormat::Q6K: return 210;
        default: return 0;
    }
}

// ---------------------------------------------------------------------
// Dequantization (the definition each kernel below is tested against)
// ---------------------------------------------------------------------

void kquant_dequant_row(QFormat f, const uint8_t* row, int64_t cols, float* out) {
    const int64_t nb = cols / QK;
    const int64_t bb = kquant_block_bytes(f);
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = row + i * bb;
        float* y = out + i * QK;
        switch (f) {
            case QFormat::Q4K: {
                const float d = rd_f16(b), mn = rd_f16(b + 2);
                const uint8_t* sc = b + 4;
                const uint8_t* q = b + 16;
                int is = 0;
                for (int j = 0; j < QK; j += 64) {
                    uint8_t s1, m1, s2, m2;
                    scale_min_k4(is + 0, sc, &s1, &m1);
                    scale_min_k4(is + 1, sc, &s2, &m2);
                    const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
                    for (int l = 0; l < 32; ++l) y[l] = d1 * (q[l] & 0xF) - mm1;
                    for (int l = 0; l < 32; ++l) y[32 + l] = d2 * (q[l] >> 4) - mm2;
                    y += 64; q += 32; is += 2;
                }
                break;
            }
            case QFormat::Q5K: {
                const float d = rd_f16(b), mn = rd_f16(b + 2);
                const uint8_t* sc = b + 4;
                const uint8_t* qh = b + 16;
                const uint8_t* ql = b + 48;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < QK; j += 64) {
                    uint8_t s1, m1, s2, m2;
                    scale_min_k4(is + 0, sc, &s1, &m1);
                    scale_min_k4(is + 1, sc, &s2, &m2);
                    const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
                    for (int l = 0; l < 32; ++l) y[l] = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mm1;
                    for (int l = 0; l < 32; ++l) y[32 + l] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - mm2;
                    y += 64; ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
                }
                break;
            }
            case QFormat::Q6K: {
                const uint8_t* ql = b;
                const uint8_t* qh = b + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
                const float d = rd_f16(b + 208);
                for (int n = 0; n < QK; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l] = d * sc[is] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128; ql += 64; qh += 32; sc += 8;
                }
                break;
            }
            case QFormat::Q3K: {
                const uint8_t* hm = b;
                const uint8_t* q = b + 32;
                int8_t sc[16];
                scales_q3k(b + 96, sc);
                const float d_all = rd_f16(b + 108);
                int is = 0;
                uint8_t m = 1;
                for (int n = 0; n < QK; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * sc[is++];
                        for (int l = 0; l < 16; ++l) *y++ = dl * (static_cast<int>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                        dl = d_all * sc[is++];
                        for (int l = 0; l < 16; ++l) *y++ = dl * (static_cast<int>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                        shift += 2;
                        m <<= 1;
                    }
                    q += 32;
                }
                break;
            }
            case QFormat::Q2K: {
                const uint8_t* sc = b;
                const uint8_t* q = b + 16;
                const float d = rd_f16(b + 80), mn = rd_f16(b + 82);
                int is = 0;
                for (int n = 0; n < QK; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d * (sc[is] & 0xF), ml = mn * (sc[is] >> 4);
                        ++is;
                        for (int l = 0; l < 16; ++l) *y++ = dl * ((q[l] >> shift) & 3) - ml;
                        dl = d * (sc[is] & 0xF);
                        ml = mn * (sc[is] >> 4);
                        ++is;
                        for (int l = 0; l < 16; ++l) *y++ = dl * ((q[l + 16] >> shift) & 3) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
                break;
            }
            default:
                throw std::runtime_error("kquant_dequant_row: not a K-quant format");
        }
    }
}

// ---------------------------------------------------------------------
// int8 activations (Q8_K): per 256 block a float scale, the int8 codes, and
// the sums of each 16 codes (the minimum terms of Q4_K / Q5_K need them).
// ---------------------------------------------------------------------

namespace {

struct Q8K {
    float d;
    int8_t qs[QK];
    int16_t bsums[QK / 16];
};

void quantize_q8k(const float* x, int64_t K, Q8K* out) {
    for (int64_t b = 0; b < K / QK; ++b) {
        const float* xb = x + b * QK;
        Q8K& o = out[b];
#if defined(__ARM_NEON)
        float32x4_t m = vdupq_n_f32(0.f);
        for (int i = 0; i < QK; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(xb + i)));
        const float amax = vmaxvq_f32(m);
        const float iscale = amax > 0.f ? 127.0f / amax : 0.f;
        o.d = amax / 127.0f;
        for (int g = 0; g < QK / 16; ++g) {
            const float* xg = xb + g * 16;
            const int32x4_t a0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xg), iscale));
            const int32x4_t a1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xg + 4), iscale));
            const int32x4_t a2 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xg + 8), iscale));
            const int32x4_t a3 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xg + 12), iscale));
            const int8x16_t q = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(a0), vqmovn_s32(a1))),
                                            vqmovn_s16(vcombine_s16(vqmovn_s32(a2), vqmovn_s32(a3))));
            vst1q_s8(o.qs + g * 16, q);
            o.bsums[g] = static_cast<int16_t>(vaddlvq_s8(q));
        }
#else
        float amax = 0.f;
        for (int i = 0; i < QK; ++i) amax = std::max(amax, std::fabs(xb[i]));
        const float iscale = amax > 0.f ? 127.0f / amax : 0.f;
        o.d = amax / 127.0f;
        for (int g = 0; g < QK / 16; ++g) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) {
                int v = static_cast<int>(std::nearbyint(xb[g * 16 + i] * iscale));
                v = std::max(-127, std::min(127, v));
                o.qs[g * 16 + i] = static_cast<int8_t>(v);
                sum += v;
            }
            o.bsums[g] = static_cast<int16_t>(sum);
        }
#endif
    }
}

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#define KAN_KQUANT_NEON 1

inline int8x16_t as_s8(uint8x16_t v) { return vreinterpretq_s8_u8(v); }

// ---- Q4_K ----
template <int S>
inline void dot_q4k(const uint8_t* row, int64_t nb, const Q8K* const* x, float* out) {
    float sum[S];
    for (int s = 0; s < S; ++s) sum[s] = 0.f;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int32x4_t zero = vdupq_n_s32(0);
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = row + i * 144;
        const float d = rd_f16(b), dmin = rd_f16(b + 2);
        uint8_t sc[8], mn[8];
        unpack_scales_k4(b + 4, sc, mn);
        const uint8_t* qs = b + 16;
        int32x4_t acc[S];
        for (int s = 0; s < S; ++s) acc[s] = zero;
        for (int c = 0; c < 4; ++c) {
            const uint8x16_t v0 = vld1q_u8(qs + 32 * c), v1 = vld1q_u8(qs + 32 * c + 16);
            const int8x16_t lo0 = as_s8(vandq_u8(v0, m4)), lo1 = as_s8(vandq_u8(v1, m4));
            const int8x16_t hi0 = as_s8(vshrq_n_u8(v0, 4)), hi1 = as_s8(vshrq_n_u8(v1, 4));
            for (int s = 0; s < S; ++s) {
                const int8_t* xq = x[s][i].qs + 64 * c;
                int32x4_t p0 = vdotq_s32(vdotq_s32(zero, lo0, vld1q_s8(xq)), lo1, vld1q_s8(xq + 16));
                int32x4_t p1 = vdotq_s32(vdotq_s32(zero, hi0, vld1q_s8(xq + 32)), hi1, vld1q_s8(xq + 48));
                acc[s] = vmlaq_n_s32(acc[s], p0, sc[2 * c]);
                acc[s] = vmlaq_n_s32(acc[s], p1, sc[2 * c + 1]);
            }
        }
        const int16x8_t mnv = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mn)));
        for (int s = 0; s < S; ++s) {
            // minimum term: sum_j m_j * (sum of the sub-block's 32 activation codes)
            const int16x8_t bs = vpaddq_s16(vld1q_s16(x[s][i].bsums), vld1q_s16(x[s][i].bsums + 8));
            const int32x4_t mvec = vmlal_high_s16(vmull_s16(vget_low_s16(mnv), vget_low_s16(bs)), mnv, bs);
            const float xd = x[s][i].d;
            // The block's integer totals are exact; the float sequence below is the SAME in every kernel
            // (single-row, multi-row, SMMLA), so their results are bit-identical.
            sum[s] = std::fmaf(static_cast<float>(vaddvq_s32(acc[s])), d * xd, sum[s]);
            sum[s] = std::fmaf(-static_cast<float>(vaddvq_s32(mvec)), dmin * xd, sum[s]);
        }
    }
    for (int s = 0; s < S; ++s) out[s] = sum[s];
}

// ---- Q5_K ----
template <int S>
inline void dot_q5k(const uint8_t* row, int64_t nb, const Q8K* const* x, float* out) {
    float sum[S];
    for (int s = 0; s < S; ++s) sum[s] = 0.f;
    const uint8x16_t m4 = vdupq_n_u8(0x0F), one = vdupq_n_u8(1);
    const int32x4_t zero = vdupq_n_s32(0);
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = row + i * 176;
        const float d = rd_f16(b), dmin = rd_f16(b + 2);
        uint8_t sc[8], mn[8];
        unpack_scales_k4(b + 4, sc, mn);
        const uint8x16_t qh0 = vld1q_u8(b + 16), qh1 = vld1q_u8(b + 32);
        const uint8_t* qs = b + 48;
        int32x4_t acc[S];
        for (int s = 0; s < S; ++s) acc[s] = zero;
        // chunk c uses bit 2c of qh for its low nibbles and bit 2c+1 for its high nibbles
        auto bit = [&](uint8x16_t qh, int k) { return vshlq_n_u8(vandq_u8(vshlq_u8(qh, vdupq_n_s8(static_cast<int8_t>(-k))), one), 4); };
        for (int c = 0; c < 4; ++c) {
            const uint8x16_t v0 = vld1q_u8(qs + 32 * c), v1 = vld1q_u8(qs + 32 * c + 16);
            const int8x16_t lo0 = as_s8(vorrq_u8(vandq_u8(v0, m4), bit(qh0, 2 * c)));
            const int8x16_t lo1 = as_s8(vorrq_u8(vandq_u8(v1, m4), bit(qh1, 2 * c)));
            const int8x16_t hi0 = as_s8(vorrq_u8(vshrq_n_u8(v0, 4), bit(qh0, 2 * c + 1)));
            const int8x16_t hi1 = as_s8(vorrq_u8(vshrq_n_u8(v1, 4), bit(qh1, 2 * c + 1)));
            for (int s = 0; s < S; ++s) {
                const int8_t* xq = x[s][i].qs + 64 * c;
                int32x4_t p0 = vdotq_s32(vdotq_s32(zero, lo0, vld1q_s8(xq)), lo1, vld1q_s8(xq + 16));
                int32x4_t p1 = vdotq_s32(vdotq_s32(zero, hi0, vld1q_s8(xq + 32)), hi1, vld1q_s8(xq + 48));
                acc[s] = vmlaq_n_s32(acc[s], p0, sc[2 * c]);
                acc[s] = vmlaq_n_s32(acc[s], p1, sc[2 * c + 1]);
            }
        }
        const int16x8_t mnv = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mn)));
        for (int s = 0; s < S; ++s) {
            // minimum term: sum_j m_j * (sum of the sub-block's 32 activation codes)
            const int16x8_t bs = vpaddq_s16(vld1q_s16(x[s][i].bsums), vld1q_s16(x[s][i].bsums + 8));
            const int32x4_t mvec = vmlal_high_s16(vmull_s16(vget_low_s16(mnv), vget_low_s16(bs)), mnv, bs);
            const float xd = x[s][i].d;
            // The block's integer totals are exact; the float sequence below is the SAME in every kernel
            // (single-row, multi-row, SMMLA), so their results are bit-identical.
            sum[s] = std::fmaf(static_cast<float>(vaddvq_s32(acc[s])), d * xd, sum[s]);
            sum[s] = std::fmaf(-static_cast<float>(vaddvq_s32(mvec)), dmin * xd, sum[s]);
        }
    }
    for (int s = 0; s < S; ++s) out[s] = sum[s];
}

// ---- Q6_K ----
template <int S>
inline void dot_q6k(const uint8_t* row, int64_t nb, const Q8K* const* x, float* out) {
    float sum[S];
    for (int s = 0; s < S; ++s) sum[s] = 0.f;
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m3 = vdupq_n_u8(3);
    const int8x16_t off = vdupq_n_s8(32);
    const int32x4_t zero = vdupq_n_s32(0);
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = row + i * 210;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
        const float d = rd_f16(b + 208);
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        int32x4_t acc[S];
        for (int s = 0; s < S; ++s) acc[s] = zero;
        for (int h = 0; h < 2; ++h) {            // two halves of 128 weights
            for (int half16 = 0; half16 < 2; ++half16) {   // l = 0..15, then 16..31
                const int l0 = half16 * 16;
                const uint8x16_t a = vld1q_u8(ql + l0), a32 = vld1q_u8(ql + 32 + l0), hq = vld1q_u8(qh + l0);
                const int8x16_t q1 = vsubq_s8(as_s8(vorrq_u8(vandq_u8(a, m4), vshlq_n_u8(vandq_u8(hq, m3), 4))), off);
                const int8x16_t q2 = vsubq_s8(as_s8(vorrq_u8(vandq_u8(a32, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(hq, 2), m3), 4))), off);
                const int8x16_t q3 = vsubq_s8(as_s8(vorrq_u8(vshrq_n_u8(a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(hq, 4), m3), 4))), off);
                const int8x16_t q4 = vsubq_s8(as_s8(vorrq_u8(vshrq_n_u8(a32, 4), vshlq_n_u8(vshrq_n_u8(hq, 6), 4))), off);
                const int is = h * 8 + half16;
                for (int s = 0; s < S; ++s) {
                    const int8_t* xq = x[s][i].qs + h * 128 + l0;
                    acc[s] = vmlaq_n_s32(acc[s], vdotq_s32(zero, q1, vld1q_s8(xq)), sc[is]);
                    acc[s] = vmlaq_n_s32(acc[s], vdotq_s32(zero, q2, vld1q_s8(xq + 32)), sc[is + 2]);
                    acc[s] = vmlaq_n_s32(acc[s], vdotq_s32(zero, q3, vld1q_s8(xq + 64)), sc[is + 4]);
                    acc[s] = vmlaq_n_s32(acc[s], vdotq_s32(zero, q4, vld1q_s8(xq + 96)), sc[is + 6]);
                }
            }
            ql += 64;
            qh += 32;
        }
        for (int s = 0; s < S; ++s) sum[s] = std::fmaf(static_cast<float>(vaddvq_s32(acc[s])), d * x[s][i].d, sum[s]);
    }
    for (int s = 0; s < S; ++s) out[s] = sum[s];
}

// ---- Q3_K ----
template <int S>
inline void dot_q3k(const uint8_t* row, int64_t nb, const Q8K* const* x, float* out) {
    float sum[S];
    for (int s = 0; s < S; ++s) sum[s] = 0.f;
    const uint8x16_t m3 = vdupq_n_u8(3), four = vdupq_n_u8(4);
    const int32x4_t zero = vdupq_n_s32(0);
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = row + i * 110;
        int8_t sc[16];
        scales_q3k(b + 96, sc);
        const float d = rd_f16(b + 108);
        const uint8x16_t hm0 = vld1q_u8(b), hm1 = vld1q_u8(b + 16);
        const uint8_t* q = b + 32;
        int32x4_t acc[S];
        for (int s = 0; s < S; ++s) acc[s] = zero;
        int is = 0;
        for (int h = 0; h < 2; ++h) {
            const uint8x16_t qa = vld1q_u8(q), qb = vld1q_u8(q + 16);
            for (int j = 0; j < 4; ++j) {
                const int bitpos = h * 4 + j;                    // hmask bit consumed by this (half, shift) pair
                const uint8x16_t mbit = vdupq_n_u8(static_cast<uint8_t>(1u << bitpos));
                const int8x16_t sh = vdupq_n_s8(static_cast<int8_t>(-2 * j));
                // value = ((q >> 2j) & 3) - (hmask bit set ? 0 : 4)
                const uint8x16_t va = vandq_u8(vshlq_u8(qa, sh), m3);
                const uint8x16_t vb = vandq_u8(vshlq_u8(qb, sh), m3);
                const uint8x16_t ca = vandq_u8(vceqq_u8(vandq_u8(hm0, mbit), vdupq_n_u8(0)), four);
                const uint8x16_t cb = vandq_u8(vceqq_u8(vandq_u8(hm1, mbit), vdupq_n_u8(0)), four);
                const int8x16_t wa = vsubq_s8(as_s8(va), as_s8(ca));
                const int8x16_t wb = vsubq_s8(as_s8(vb), as_s8(cb));
                for (int s = 0; s < S; ++s) {
                    const int8_t* xq = x[s][i].qs + h * 128 + j * 32;
                    acc[s] = vmlaq_n_s32(acc[s], vdotq_s32(zero, wa, vld1q_s8(xq)), sc[is]);
                    acc[s] = vmlaq_n_s32(acc[s], vdotq_s32(zero, wb, vld1q_s8(xq + 16)), sc[is + 1]);
                }
                is += 2;
            }
            q += 32;
        }
        for (int s = 0; s < S; ++s) sum[s] = std::fmaf(static_cast<float>(vaddvq_s32(acc[s])), d * x[s][i].d, sum[s]);
    }
    for (int s = 0; s < S; ++s) out[s] = sum[s];
}

// ---- Q2_K ----
template <int S>
inline void dot_q2k(const uint8_t* row, int64_t nb, const Q8K* const* x, float* out) {
    float sum[S];
    for (int s = 0; s < S; ++s) sum[s] = 0.f;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int32x4_t zero = vdupq_n_s32(0);
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b = row + i * 84;
        const uint8_t* sc = b;
        const uint8_t* q = b + 16;
        const float d = rd_f16(b + 80), dmin = rd_f16(b + 82);
        int32x4_t acc[S];
        for (int s = 0; s < S; ++s) acc[s] = zero;
        for (int h = 0; h < 2; ++h) {
            const uint8x16_t qa = vld1q_u8(q), qb = vld1q_u8(q + 16);
            for (int j = 0; j < 4; ++j) {
                const int8x16_t sh = vdupq_n_s8(static_cast<int8_t>(-2 * j));
                const int8x16_t wa = as_s8(vandq_u8(vshlq_u8(qa, sh), m3));
                const int8x16_t wb = as_s8(vandq_u8(vshlq_u8(qb, sh), m3));
                const int is = h * 8 + j * 2;
                for (int s = 0; s < S; ++s) {
                    const int8_t* xq = x[s][i].qs + h * 128 + j * 32;
                    acc[s] = vmlaq_n_s32(acc[s], vdotq_s32(zero, wa, vld1q_s8(xq)), sc[is] & 0xF);
                    acc[s] = vmlaq_n_s32(acc[s], vdotq_s32(zero, wb, vld1q_s8(xq + 16)), sc[is + 1] & 0xF);
                }
            }
            q += 32;
        }
        for (int s = 0; s < S; ++s) {
            // minimum term: sum_g m_g * (sum of sub-block g's 16 activation codes)
            int32_t mt = 0;
            for (int g = 0; g < QK / 16; ++g) mt += (sc[g] >> 4) * x[s][i].bsums[g];
            const float xd = x[s][i].d;
            sum[s] = std::fmaf(static_cast<float>(vaddvq_s32(acc[s])), d * xd, sum[s]);
            sum[s] = std::fmaf(-static_cast<float>(mt), dmin * xd, sum[s]);
        }
    }
    for (int s = 0; s < S; ++s) out[s] = sum[s];
}

template <int S>
inline void dot_row(QFormat f, const uint8_t* row, int64_t nb, const Q8K* const* x, float* out) {
    switch (f) {
        case QFormat::Q4K: dot_q4k<S>(row, nb, x, out); break;
        case QFormat::Q5K: dot_q5k<S>(row, nb, x, out); break;
        case QFormat::Q6K: dot_q6k<S>(row, nb, x, out); break;
        case QFormat::Q3K: dot_q3k<S>(row, nb, x, out); break;
        case QFormat::Q2K: dot_q2k<S>(row, nb, x, out); break;
        default: break;
    }
}


// ---------------------------------------------------------------------
// I8MM (SMMLA) kernels: two weight rows x two activation rows per instruction (32 MACs, twice what
// SDOT does), with the activation rows pre-interleaved in 8-deep pairs. Compiled with the i8mm
// target feature on these functions only and selected at run time, so the binary still runs on
// chips without it.
// ---------------------------------------------------------------------

#if defined(__aarch64__) && defined(__APPLE__)
#include <sys/sysctl.h>
#define KAN_KQUANT_MM 1
#define KAN_I8MM __attribute__((target("i8mm")))

bool cpu_has_i8mm() {
    static const bool has = [] {
        int v = 0;
        size_t sz = sizeof(v);
        return sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &sz, nullptr, 0) == 0 && v == 1;
    }();
    return has;
}

// Everything the SMMLA kernel needs about an activation PAIR (rows 2p, 2p+1) for one 256-block, laid out
// for direct vector loads: the codes interleaved in 8-deep chunks [a[8t..8t+8), b[8t..8t+8)], the two
// block scales as {xa, xb, xa, xb}, and the eight 32-sums of the codes (they feed the minimum terms of
// Q4_K / Q5_K) split as sum = 64*hi + lo with hi, lo in int8 so that term is also two SMMLAs.
struct PairBlock {
    int8_t qs[512];
    float xd[4];
    int8_t mh[16];   // [hi of a (8), hi of b (8)]
    int8_t ml[16];
};

void build_pair(const Q8K* a, const Q8K* b, int64_t nb, PairBlock* out) {
    for (int64_t i = 0; i < nb; ++i) {
        PairBlock& o = out[i];
        for (int t = 0; t < QK / 8; ++t) {
            std::memcpy(o.qs + t * 16, a[i].qs + 8 * t, 8);
            std::memcpy(o.qs + t * 16 + 8, b[i].qs + 8 * t, 8);
        }
        o.xd[0] = a[i].d; o.xd[1] = b[i].d; o.xd[2] = a[i].d; o.xd[3] = b[i].d;
        for (int r = 0; r < 2; ++r) {
            const Q8K& q = r == 0 ? a[i] : b[i];
            for (int j = 0; j < 8; ++j) {
                const int bs = q.bsums[2 * j] + q.bsums[2 * j + 1];
                const int lo = ((bs + 32) & 63) - 32;
                o.ml[r * 8 + j] = static_cast<int8_t>(lo);
                o.mh[r * 8 + j] = static_cast<int8_t>((bs - lo) >> 6);
            }
        }
    }
}

// SP activation pairs against two Q4_K weight rows. out[w][s] for w in {0,1}, s in 0..2*SP-1.
template <int SP>
KAN_I8MM void dot2_q4k_mm(const uint8_t* row0, const uint8_t* row1, int64_t nb, const PairBlock* const* xp,
                          float (*out)[2 * SP]) {
    float32x4_t sumv[SP];
    for (int p = 0; p < SP; ++p) sumv[p] = vdupq_n_f32(0.f);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int32x4_t zero = vdupq_n_s32(0);
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b0 = row0 + i * 144;
        const uint8_t* b1 = row1 + i * 144;
        const float d0 = rd_f16(b0), dm0 = rd_f16(b0 + 2), d1 = rd_f16(b1), dm1 = rd_f16(b1 + 2);
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        unpack_scales_k4(b0 + 4, sc0, mn0);
        unpack_scales_k4(b1 + 4, sc1, mn1);
        const uint8_t* q0 = b0 + 16;
        const uint8_t* q1 = b1 + 16;
        int32x4_t blk[SP];
        for (int p = 0; p < SP; ++p) blk[p] = zero;
        for (int c = 0; c < 4; ++c) {
            const uint8x16_t u00 = vld1q_u8(q0 + 32 * c), u01 = vld1q_u8(q0 + 32 * c + 16);
            const uint8x16_t u10 = vld1q_u8(q1 + 32 * c), u11 = vld1q_u8(q1 + 32 * c + 16);
            // sub-block 2c: low nibbles; sub-block 2c+1: high nibbles
            for (int half = 0; half < 2; ++half) {
                const int j = 2 * c + half;
                int8x16_t w00, w01, w10, w11;
                if (half == 0) {
                    w00 = vreinterpretq_s8_u8(vandq_u8(u00, m4)); w01 = vreinterpretq_s8_u8(vandq_u8(u01, m4));
                    w10 = vreinterpretq_s8_u8(vandq_u8(u10, m4)); w11 = vreinterpretq_s8_u8(vandq_u8(u11, m4));
                } else {
                    w00 = vreinterpretq_s8_u8(vshrq_n_u8(u00, 4)); w01 = vreinterpretq_s8_u8(vshrq_n_u8(u01, 4));
                    w10 = vreinterpretq_s8_u8(vshrq_n_u8(u10, 4)); w11 = vreinterpretq_s8_u8(vshrq_n_u8(u11, 4));
                }
                // four 8-deep steps: low/high halves of the two 16-deep vectors, the two rows side by side
                const int8x16_t W0 = vcombine_s8(vget_low_s8(w00), vget_low_s8(w10));
                const int8x16_t W1 = vcombine_s8(vget_high_s8(w00), vget_high_s8(w10));
                const int8x16_t W2 = vcombine_s8(vget_low_s8(w01), vget_low_s8(w11));
                const int8x16_t W3 = vcombine_s8(vget_high_s8(w01), vget_high_s8(w11));
                const int32x4_t scv = vcombine_s32(vdup_n_s32(sc0[j]), vdup_n_s32(sc1[j]));
                for (int p = 0; p < SP; ++p) {
                    const int8_t* xb = xp[p][i].qs + j * 64;
                    int32x4_t t = vmmlaq_s32(zero, W0, vld1q_s8(xb));
                    t = vmmlaq_s32(t, W1, vld1q_s8(xb + 16));
                    t = vmmlaq_s32(t, W2, vld1q_s8(xb + 32));
                    t = vmmlaq_s32(t, W3, vld1q_s8(xb + 48));
                    blk[p] = vmlaq_s32(blk[p], t, scv);
                }
            }
        }
        const float dd[4] = {d0, d0, d1, d1};
        const float dm[4] = {dm0, dm0, dm1, dm1};
        const float32x4_t dv = vld1q_f32(dd), dmv = vld1q_f32(dm);
        const int8x16_t M = vcombine_s8(vld1_s8(reinterpret_cast<const int8_t*>(mn0)), vld1_s8(reinterpret_cast<const int8_t*>(mn1)));
        for (int p = 0; p < SP; ++p) {
            const PairBlock& xb = xp[p][i];
            const float32x4_t xdv = vld1q_f32(xb.xd);
            // minimum term: sum_j m_j * (32-sum_j) = 64 * (m . hi) + (m . lo), both as one SMMLA each
            const int32x4_t mt = vmlaq_n_s32(vmmlaq_s32(zero, M, vld1q_s8(xb.ml)), vmmlaq_s32(zero, M, vld1q_s8(xb.mh)), 64);
            sumv[p] = vfmaq_f32(sumv[p], vcvtq_f32_s32(blk[p]), vmulq_f32(dv, xdv));
            sumv[p] = vfmsq_f32(sumv[p], vcvtq_f32_s32(mt), vmulq_f32(dmv, xdv));
        }
    }
    for (int p = 0; p < SP; ++p) {
        out[0][2 * p] = vgetq_lane_f32(sumv[p], 0);
        out[0][2 * p + 1] = vgetq_lane_f32(sumv[p], 1);
        out[1][2 * p] = vgetq_lane_f32(sumv[p], 2);
        out[1][2 * p + 1] = vgetq_lane_f32(sumv[p], 3);
    }
}

// SP activation pairs against two Q6_K weight rows (no minimum terms: just scaled 6-bit codes).
template <int SP>
KAN_I8MM void dot2_q6k_mm(const uint8_t* row0, const uint8_t* row1, int64_t nb, const PairBlock* const* xp,
                          float (*out)[2 * SP]) {
    float32x4_t sumv[SP];
    for (int p = 0; p < SP; ++p) sumv[p] = vdupq_n_f32(0.f);
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m3 = vdupq_n_u8(3);
    const int8x16_t off = vdupq_n_s8(32);
    const int32x4_t zero = vdupq_n_s32(0);
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* b[2] = {row0 + i * 210, row1 + i * 210};
        const int8_t* sc[2] = {reinterpret_cast<const int8_t*>(b[0] + 192), reinterpret_cast<const int8_t*>(b[1] + 192)};
        const float dd[4] = {rd_f16(b[0] + 208), rd_f16(b[0] + 208), rd_f16(b[1] + 208), rd_f16(b[1] + 208)};
        int32x4_t blk[SP];
        for (int p = 0; p < SP; ++p) blk[p] = zero;
        for (int h = 0; h < 2; ++h) {
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                int8x16_t q[2][4];
                for (int r = 0; r < 2; ++r) {
                    const uint8_t* ql = b[r] + 64 * h;
                    const uint8_t* qh = b[r] + 128 + 32 * h;
                    const uint8x16_t a = vld1q_u8(ql + l0), a32 = vld1q_u8(ql + 32 + l0), hq = vld1q_u8(qh + l0);
                    q[r][0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a, m4), vshlq_n_u8(vandq_u8(hq, m3), 4))), off);
                    q[r][1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a32, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(hq, 2), m3), 4))), off);
                    q[r][2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(hq, 4), m3), 4))), off);
                    q[r][3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a32, 4), vshlq_n_u8(vshrq_n_u8(hq, 6), 4))), off);
                }
                const int is = h * 8 + half16;
                for (int g = 0; g < 4; ++g) {   // g-th 32-wide quarter of this 128 half: depth h*128 + 32g + l0 .. +16
                    const int8x16_t Wa = vcombine_s8(vget_low_s8(q[0][g]), vget_low_s8(q[1][g]));
                    const int8x16_t Wb = vcombine_s8(vget_high_s8(q[0][g]), vget_high_s8(q[1][g]));
                    const int32x4_t scv = vcombine_s32(vdup_n_s32(sc[0][is + 2 * g]), vdup_n_s32(sc[1][is + 2 * g]));
                    const int xoff = (h * 128 + 32 * g + l0) / 8 * 16;
                    for (int p = 0; p < SP; ++p) {
                        const int8_t* xb = xp[p][i].qs + xoff;
                        int32x4_t t = vmmlaq_s32(zero, Wa, vld1q_s8(xb));
                        t = vmmlaq_s32(t, Wb, vld1q_s8(xb + 16));
                        blk[p] = vmlaq_s32(blk[p], t, scv);
                    }
                }
            }
        }
        const float32x4_t dv = vld1q_f32(dd);
        for (int p = 0; p < SP; ++p)
            sumv[p] = vfmaq_f32(sumv[p], vcvtq_f32_s32(blk[p]), vmulq_f32(dv, vld1q_f32(xp[p][i].xd)));
    }
    for (int p = 0; p < SP; ++p) {
        out[0][2 * p] = vgetq_lane_f32(sumv[p], 0);
        out[0][2 * p + 1] = vgetq_lane_f32(sumv[p], 1);
        out[1][2 * p] = vgetq_lane_f32(sumv[p], 2);
        out[1][2 * p + 1] = vgetq_lane_f32(sumv[p], 3);
    }
}

template <int SP>
void gemm_rows_mm(const PackedView& w, const std::vector<std::vector<Q8K>>& xq, int64_t S, float* Y, int64_t ldy) {
    const int64_t nb = w.cols / QK;
    const int64_t row_bytes = nb * kquant_block_bytes(w.fmt);
    std::vector<std::vector<PairBlock>> pairs(SP);
    const PairBlock* xp[SP];
    for (int p = 0; p < SP; ++p) {
        pairs[p].resize(static_cast<size_t>(nb));
        build_pair(xq[2 * p].data(), xq[2 * p + 1].data(), nb, pairs[p].data());
        xp[p] = pairs[p].data();
    }
    const int64_t npairs = w.rows / 2;
    const int64_t chunk = std::max<int64_t>(4, std::min<int64_t>(32, npairs / 64));
    parallel_for((npairs + chunk - 1) / chunk, [&](int64_t c) {
        const int64_t e = std::min(npairs, (c + 1) * chunk);
        for (int64_t rp = c * chunk; rp < e; ++rp) {
            float out[2][2 * SP];
            if (w.fmt == QFormat::Q6K)
                dot2_q6k_mm<SP>(w.data + 2 * rp * row_bytes, w.data + (2 * rp + 1) * row_bytes, nb, xp, out);
            else
                dot2_q4k_mm<SP>(w.data + 2 * rp * row_bytes, w.data + (2 * rp + 1) * row_bytes, nb, xp, out);
            for (int s = 0; s < S; ++s) {
                Y[s * ldy + 2 * rp] = out[0][s];
                Y[s * ldy + 2 * rp + 1] = out[1][s];
            }
        }
    });
}
#endif  // __aarch64__ && __APPLE__

template <int S>
void gemm_rows(const PackedView& w, const std::vector<std::vector<Q8K>>& xq, float* Y, int64_t ldy) {
    const int64_t nb = w.cols / QK;
    const int64_t row_bytes = nb * kquant_block_bytes(w.fmt);
    const Q8K* xp[S];
    for (int s = 0; s < S; ++s) xp[s] = xq[s].data();
    const int64_t chunk = std::max<int64_t>(8, std::min<int64_t>(64, w.rows / 64));
    parallel_for((w.rows + chunk - 1) / chunk, [&](int64_t c) {
        const int64_t r1 = std::min(w.rows, (c + 1) * chunk);
        float out[S];
        for (int64_t r = c * chunk; r < r1; ++r) {
            dot_row<S>(w.fmt, w.data + r * row_bytes, nb, xp, out);
            for (int s = 0; s < S; ++s) Y[s * ldy + r] = out[s];
        }
    });
}
#endif  // NEON + dotprod

}  // namespace

void set_kquant_i8mm(bool on) { g_use_i8mm.store(on); }

// y = W x with the exact float32 activations, via the dequantized row (slow; the reference path).
static void gemm_exact(const PackedView& w, const float* X, int64_t S, float* Y, int64_t ldy) {
    const int64_t row_bytes = (w.cols / QK) * kquant_block_bytes(w.fmt);
    const int64_t chunk = std::max<int64_t>(8, std::min<int64_t>(64, w.rows / 64));
    parallel_for((w.rows + chunk - 1) / chunk, [&](int64_t c) {
        std::vector<float> row(static_cast<size_t>(w.cols));
        const int64_t r1 = std::min(w.rows, (c + 1) * chunk);
        for (int64_t r = c * chunk; r < r1; ++r) {
            kquant_dequant_row(w.fmt, w.data + r * row_bytes, w.cols, row.data());
            for (int64_t s = 0; s < S; ++s) {
                const float* x = X + s * w.cols;
                double acc = 0.0;
                for (int64_t k = 0; k < w.cols; ++k) acc += static_cast<double>(row[k]) * x[k];
                Y[s * ldy + r] = static_cast<float>(acc);
            }
        }
    });
}

void kquant_gemm_small(const PackedView& w, const float* X, int64_t S, float* Y, int64_t ldy) {
    if (S < 1 || S > kMaxMultiRows) throw std::runtime_error("kquant_gemm_small: S out of range");
#if defined(KAN_KQUANT_NEON)
    if (packed_int8_activations()) {
        std::vector<std::vector<Q8K>> xq(static_cast<size_t>(S + (S & 1)));
        for (int64_t s = 0; s < S; ++s) {
            xq[s].resize(static_cast<size_t>(w.cols / QK));
            quantize_q8k(X + s * w.cols, w.cols, xq[s].data());
        }
#if defined(KAN_KQUANT_MM)
        if (S >= 2 && (w.fmt == QFormat::Q4K || w.fmt == QFormat::Q6K) && (w.rows % 2 == 0) && g_use_i8mm.load() && cpu_has_i8mm()) {
            if (S & 1) xq[S].assign(static_cast<size_t>(w.cols / QK), Q8K{});   // zero pad row
            switch ((S + 1) / 2) {
                case 1: gemm_rows_mm<1>(w, xq, S, Y, ldy); break;
                case 2: gemm_rows_mm<2>(w, xq, S, Y, ldy); break;
                case 3: gemm_rows_mm<3>(w, xq, S, Y, ldy); break;
                case 4: gemm_rows_mm<4>(w, xq, S, Y, ldy); break;
            }
            return;
        }
#endif
        switch (S) {
            case 1: gemm_rows<1>(w, xq, Y, ldy); break;
            case 2: gemm_rows<2>(w, xq, Y, ldy); break;
            case 3: gemm_rows<3>(w, xq, Y, ldy); break;
            case 4: gemm_rows<4>(w, xq, Y, ldy); break;
            case 5: gemm_rows<5>(w, xq, Y, ldy); break;
            case 6: gemm_rows<6>(w, xq, Y, ldy); break;
            case 7: gemm_rows<7>(w, xq, Y, ldy); break;
            case 8: gemm_rows<8>(w, xq, Y, ldy); break;
        }
        return;
    }
#endif
    gemm_exact(w, X, S, Y, ldy);
}

void kquant_gemv(const PackedView& w, const float* x, float* y) { kquant_gemm_small(w, x, 1, y, w.rows); }

}  // namespace kan::cpu
