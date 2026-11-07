#include <cstdlib>
#include <atomic>
#include "kansai/backend/cpu/Quant.hpp"
#include "kansai/backend/cpu/KQuant.hpp"
#include "kansai/backend/cpu/Parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#ifdef KANSAI_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#elif defined(KANSAI_USE_CBLAS)
#include <cblas.h>  // OpenBLAS or another CBLAS, on Linux
#endif

namespace kan::cpu {

namespace {

// NormalFloat-4 codebook: the 16 quantile-based code values of a standard
// normal distribution, normalized to [-1, 1] (QLoRA / bitsandbytes NF4),
// stored as round(127 * value) so the kernel can look them up with a
// single int8 table-lookup instruction. The tests re-derive the float
// values from the inverse normal CDF and check this table against them.
constexpr int8_t kNf4[16] = {-127, -88, -67, -50, -36, -23, -12, 0, 10, 20, 31, 43, 56, 71, 92, 127};
constexpr int8_t kUniform4[16] = {-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7};

inline float half_round(float v) { return f16_to_f32(f32_to_f16(v)); }

}  // namespace

const int8_t* q4_codebook(QFormat fmt) { return fmt == QFormat::Q4NL ? kNf4 : kUniform4; }

int64_t packed_row_bytes(QFormat fmt, int64_t cols) {
    switch (fmt) {
        case QFormat::F16: case QFormat::BF16: return cols * 2;
        case QFormat::Q8: return cols;
        case QFormat::Q4: case QFormat::Q4NL: return cols / 2;
        case QFormat::Q2K: case QFormat::Q3K: case QFormat::Q4K: case QFormat::Q5K: case QFormat::Q6K:
            return cols / 256 * kquant_block_bytes(fmt);
        case QFormat::Q80: return cols / 32 * 34;
    }
    return 0;
}

int64_t packed_scale_count(QFormat fmt, int64_t rows, int64_t cols, int group) {
    return qformat_has_scales(fmt) ? rows * (cols / group) : 0;
}

const char* packed_check(QFormat fmt, int64_t cols, int group) {
    if (cols <= 0) return "cols must be positive";
    if (qformat_is_kquant(fmt)) return cols % 256 ? "cols must be a multiple of 256 for K-quant formats" : nullptr;
    if (fmt == QFormat::Q80) return cols % 32 ? "cols must be a multiple of 32 for Q8_0" : nullptr;
    if (!qformat_has_scales(fmt)) return nullptr;
    if (group != 32 && group != 64 && group != 128 && group != 256) return "group must be 32, 64, 128 or 256";
    if (cols % group != 0) return "cols must be a multiple of the group size";
    return nullptr;
}

// ---------------------------------------------------------------------
// Quantization
// ---------------------------------------------------------------------

namespace {

constexpr float kClipMultipliers[] = {1.00f, 0.97f, 0.94f, 0.91f, 0.88f, 0.85f, 0.82f, 0.79f, 0.76f};
constexpr int kNumClip = sizeof(kClipMultipliers) / sizeof(float);

// One group of `n` floats -> Q8. Returns the (float16-rounded) scale.
uint16_t quantize_group_q8(const float* x, int64_t n, int8_t* q) {
    float amax = 0.0f;
    for (int64_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    float d = amax / 127.0f;
    uint16_t d_bits = f32_to_f16(d);
    float dh = f16_to_f32(d_bits);
    if (!(dh > 0.0f) || !std::isfinite(dh)) {
        std::memset(q, 0, static_cast<size_t>(n));
        return d_bits;
    }
    float inv = 1.0f / dh;
    for (int64_t i = 0; i < n; ++i) {
        float v = std::nearbyint(x[i] * inv);
        q[i] = static_cast<int8_t>(std::min(127.0f, std::max(-127.0f, v)));
    }
    return d_bits;
}

// One group -> uniform Q4 (codes 0..15, w = (q-8)*d). d is chosen so the
// largest-magnitude weight lands exactly on code 0 (the Q4_0 trick:
// preserves the biggest weight exactly instead of wasting a code).
uint16_t quantize_group_q4(const float* x, int64_t n, bool clip_search, uint8_t* q) {
    float amax_signed = 0.0f, amax = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        float a = std::fabs(x[i]);
        if (a > amax) { amax = a; amax_signed = x[i]; }
    }
    if (amax == 0.0f) {
        std::memset(q, 8, static_cast<size_t>(n));
        return 0;
    }
    float d0 = amax_signed / -8.0f;
    float best_err = INFINITY;
    uint16_t best_bits = 0;
    uint8_t cand[256];
    int ncand = clip_search ? kNumClip : 1;
    for (int c = 0; c < ncand; ++c) {
        uint16_t bits = f32_to_f16(d0 * kClipMultipliers[c]);
        float dh = f16_to_f32(bits);
        if (!(std::fabs(dh) > 0.0f) || !std::isfinite(dh)) continue;
        float inv = 1.0f / dh;
        float err = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            float v = std::nearbyint(x[i] * inv + 8.0f);
            v = std::min(15.0f, std::max(0.0f, v));
            cand[i] = static_cast<uint8_t>(v);
            float e = (v - 8.0f) * dh - x[i];
            err += e * e;
        }
        if (err < best_err) {
            best_err = err;
            best_bits = bits;
            std::memcpy(q, cand, static_cast<size_t>(n));
        }
    }
    return best_bits;
}

// One group -> NormalFloat Q4 (w = kNf4[q]/127 * scale ... stored scale is
// already scale/127 so the kernel computes kNf4[q] * stored_scale).
uint16_t quantize_group_q4nl(const float* x, int64_t n, bool clip_search, uint8_t* q) {
    float amax = 0.0f;
    for (int64_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    if (amax == 0.0f) {
        std::memset(q, 7, static_cast<size_t>(n));   // code 7 is the exact zero
        return 0;
    }
    float mid[15];
    for (int j = 0; j < 15; ++j) mid[j] = 0.5f * (static_cast<float>(kNf4[j]) + static_cast<float>(kNf4[j + 1]));
    float best_err = INFINITY;
    uint16_t best_bits = 0;
    uint8_t cand[256];
    int ncand = clip_search ? kNumClip : 1;
    for (int c = 0; c < ncand; ++c) {
        uint16_t bits = f32_to_f16(amax / 127.0f * kClipMultipliers[c]);
        float dh = f16_to_f32(bits);
        if (!(dh > 0.0f) || !std::isfinite(dh)) continue;
        float inv = 1.0f / dh;
        float err = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            float t = x[i] * inv;
            int code = 0;
            for (int j = 0; j < 15; ++j) code += (t > mid[j]) ? 1 : 0;
            cand[i] = static_cast<uint8_t>(code);
            float e = static_cast<float>(kNf4[code]) * dh - x[i];
            err += e * e;
        }
        if (err < best_err) {
            best_err = err;
            best_bits = bits;
            std::memcpy(q, cand, static_cast<size_t>(n));
        }
    }
    return best_bits;
}

}  // namespace

void quantize_rows(const void* src, Elem src_type, int64_t rows, int64_t cols, QFormat fmt, int group,
                   bool clip_search, uint8_t* data, uint16_t* scales) {
    if (qformat_is_kquant(fmt) || fmt == QFormat::Q80) throw std::runtime_error("GGUF block formats can only be loaded from GGUF files, not produced");
    const int64_t row_bytes = packed_row_bytes(fmt, cols);
    const int64_t src_row_bytes = cols * elem_size(src_type);
    const int64_t ngroups = qformat_has_scales(fmt) ? cols / group : 0;
    const char* srcb = static_cast<const char*>(src);

    if (!qformat_has_scales(fmt)) {   // F16 / BF16: just a (possibly converting) copy
        Elem dst_type = fmt == QFormat::F16 ? Elem::F16 : Elem::BF16;
        parallel_for(rows, [&](int64_t r) {
            cast(srcb + r * src_row_bytes, src_type, data + r * row_bytes, dst_type, cols);
        });
        return;
    }

    // Chunk rows so each parallel task does a meaningful amount of work.
    const int64_t rows_per_task = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, cols / 64));
    const int64_t ntasks = (rows + rows_per_task - 1) / rows_per_task;
    parallel_for(ntasks, [&](int64_t task) {
        std::vector<float> rowf(static_cast<size_t>(cols));
        std::vector<uint8_t> codes(static_cast<size_t>(group));
        std::vector<int8_t> codes8(static_cast<size_t>(group));
        int64_t r0 = task * rows_per_task, r1 = std::min(rows, r0 + rows_per_task);
        for (int64_t r = r0; r < r1; ++r) {
            cast(srcb + r * src_row_bytes, src_type, rowf.data(), Elem::F32, cols);
            uint8_t* drow = data + r * row_bytes;
            uint16_t* srow = scales + r * ngroups;
            for (int64_t g = 0; g < ngroups; ++g) {
                const float* x = rowf.data() + g * group;
                if (fmt == QFormat::Q8) {
                    srow[g] = quantize_group_q8(x, group, codes8.data());
                    std::memcpy(drow + g * group, codes8.data(), static_cast<size_t>(group));
                } else {
                    srow[g] = fmt == QFormat::Q4 ? quantize_group_q4(x, group, clip_search, codes.data())
                                                 : quantize_group_q4nl(x, group, clip_search, codes.data());
                    // pack 32-weight blocks: byte j = lo nibble (weight j) | hi nibble (weight j+16)
                    uint8_t* out = drow + g * (group / 2);
                    for (int b = 0; b < group / 32; ++b) {
                        const uint8_t* q = codes.data() + b * 32;
                        for (int j = 0; j < 16; ++j)
                            out[b * 16 + j] = static_cast<uint8_t>((q[j] & 0x0F) | (q[j + 16] << 4));
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------
// Dequantization (row tiles -> float32)
// ---------------------------------------------------------------------

namespace {

void dequant_row(const PackedView& w, int64_t r, float* out) {
    const int64_t cols = w.cols;
    const uint8_t* row = w.data + r * packed_row_bytes(w.fmt, cols);
    switch (w.fmt) {
        case QFormat::F16:
            cast(row, Elem::F16, out, Elem::F32, cols);
            return;
        case QFormat::BF16:
            cast(row, Elem::BF16, out, Elem::F32, cols);
            return;
        case QFormat::Q8: {
            const uint16_t* sc = w.scales + r * (cols / w.group);
            const int8_t* q = reinterpret_cast<const int8_t*>(row);
            for (int64_t g = 0; g < cols / w.group; ++g) {
                float d = f16_to_f32(sc[g]);
                const int8_t* qg = q + g * w.group;
                float* og = out + g * w.group;
                for (int i = 0; i < w.group; ++i) og[i] = static_cast<float>(qg[i]) * d;
            }
            return;
        }
        case QFormat::Q2K: case QFormat::Q3K: case QFormat::Q4K: case QFormat::Q5K: case QFormat::Q6K:
            kquant_dequant_row(w.fmt, row, cols, out);
            return;
        case QFormat::Q80:
            for (int64_t b = 0; b < cols / 32; ++b) {
                const uint8_t* block = row + b * 34;
                uint16_t d16;
                std::memcpy(&d16, block, 2);
                const float d = f16_to_f32(d16);
                const int8_t* q = reinterpret_cast<const int8_t*>(block + 2);
                float* og = out + b * 32;
                for (int i = 0; i < 32; ++i) og[i] = static_cast<float>(q[i]) * d;
            }
            return;
        case QFormat::Q4:
        case QFormat::Q4NL: {
            const int8_t* lut = q4_codebook(w.fmt);
            const uint16_t* sc = w.scales + r * (cols / w.group);
            for (int64_t g = 0; g < cols / w.group; ++g) {
                float d = f16_to_f32(sc[g]);
                const uint8_t* bytes = row + g * (w.group / 2);
                float* og = out + g * w.group;
                for (int b = 0; b < w.group / 32; ++b) {
                    for (int j = 0; j < 16; ++j) {
                        uint8_t byte = bytes[b * 16 + j];
                        og[b * 32 + j] = static_cast<float>(lut[byte & 0x0F]) * d;
                        og[b * 32 + 16 + j] = static_cast<float>(lut[byte >> 4]) * d;
                    }
                }
            }
            return;
        }
    }
}

}  // namespace

void dequantize_rows(const PackedView& w, int64_t row0, int64_t nrows, float* out) {
    parallel_for((nrows + 7) / 8, [&](int64_t t) {
        int64_t a = t * 8, b = std::min(nrows, a + 8);
        for (int64_t i = a; i < b; ++i) dequant_row(w, row0 + i, out + i * w.cols);
    });
}

// ---------------------------------------------------------------------
// Row dot products: y = <W[r,:], x>, reading packed bytes, converting in
// registers.
// ---------------------------------------------------------------------

namespace {

#if defined(__ARM_NEON)

inline float32x4_t fma_i8x16(float32x4_t acc, int8x16_t w, const float* x) {
    int16x8_t lo = vmovl_s8(vget_low_s8(w));
    int16x8_t hi = vmovl_s8(vget_high_s8(w));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(x));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(x + 4));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(x + 8));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(x + 12));
    return acc;
}

float dot_q8(const int8_t* q, const uint16_t* sc, const float* x, int64_t K, int G) {
    float32x4_t racc = vdupq_n_f32(0.0f);
    for (int64_t g = 0; g < K / G; ++g) {
        float32x4_t gacc = vdupq_n_f32(0.0f);
        for (int b = 0; b < G; b += 16) {
            gacc = fma_i8x16(gacc, vld1q_s8(q), x);
            q += 16; x += 16;
        }
        racc = vfmaq_n_f32(racc, gacc, f16_to_f32(sc[g]));
    }
    return vaddvq_f32(racc);
}

float dot_q4(const uint8_t* q, const uint16_t* sc, const float* x, int64_t K, int G, int8x16_t lut) {
    float32x4_t racc = vdupq_n_f32(0.0f);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (int64_t g = 0; g < K / G; ++g) {
        float32x4_t gacc = vdupq_n_f32(0.0f);
        for (int b = 0; b < G; b += 32) {
            uint8x16_t p = vld1q_u8(q);
            q += 16;
            gacc = fma_i8x16(gacc, vqtbl1q_s8(lut, vandq_u8(p, mask)), x);
            gacc = fma_i8x16(gacc, vqtbl1q_s8(lut, vshrq_n_u8(p, 4)), x + 16);
            x += 32;
        }
        racc = vfmaq_n_f32(racc, gacc, f16_to_f32(sc[g]));
    }
    return vaddvq_f32(racc);
}

float dot_f16(const uint16_t* w, const float* x, int64_t K) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    int64_t i = 0;
    for (; i + 8 <= K; i += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(w + i));
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h)), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h)), vld1q_f32(x + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < K; ++i) s += f16_to_f32(w[i]) * x[i];
    return s;
}

float dot_bf16(const uint16_t* w, const float* x, int64_t K) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    int64_t i = 0;
    for (; i + 8 <= K; i += 8) {
        uint16x8_t h = vld1q_u16(w + i);
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16)), vld1q_f32(x + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < K; ++i) s += bf16_to_f32(w[i]) * x[i];
    return s;
}

#else   // portable scalar fallbacks

float dot_q8(const int8_t* q, const uint16_t* sc, const float* x, int64_t K, int G) {
    float s = 0.0f;
    for (int64_t g = 0; g < K / G; ++g) {
        float gs = 0.0f;
        for (int i = 0; i < G; ++i) gs += static_cast<float>(q[g * G + i]) * x[g * G + i];
        s += gs * f16_to_f32(sc[g]);
    }
    return s;
}

float dot_q4_scalar(const uint8_t* q, const uint16_t* sc, const float* x, int64_t K, int G, const int8_t* lut) {
    float s = 0.0f;
    for (int64_t g = 0; g < K / G; ++g) {
        float gs = 0.0f;
        for (int b = 0; b < G / 32; ++b)
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = q[g * (G / 2) + b * 16 + j];
                gs += static_cast<float>(lut[byte & 0x0F]) * x[g * G + b * 32 + j];
                gs += static_cast<float>(lut[byte >> 4]) * x[g * G + b * 32 + 16 + j];
            }
        s += gs * f16_to_f32(sc[g]);
    }
    return s;
}

float dot_f16(const uint16_t* w, const float* x, int64_t K) {
    float s = 0.0f;
    for (int64_t i = 0; i < K; ++i) s += f16_to_f32(w[i]) * x[i];
    return s;
}
float dot_bf16(const uint16_t* w, const float* x, int64_t K) {
    float s = 0.0f;
    for (int64_t i = 0; i < K; ++i) s += bf16_to_f32(w[i]) * x[i];
    return s;
}

#endif

}  // namespace

// ---------------------------------------------------------------------
// int8-activation path (decode). The activation vector is quantized once
// per call to int8 in blocks of 32 (one float scale per block); the dot
// product against the 4-/8-bit weight codes is then pure integer SDOT
// (16 multiply-accumulates per instruction), and floating point is touched
// once per 32 weights instead of once per weight. This is the llama.cpp
// Q8 activation scheme: it moves the kernel from compute-bound to
// memory-bandwidth-bound, at the price of rounding x to 8 bits.
// ---------------------------------------------------------------------

namespace {

std::atomic<bool> g_int8_activations{true};
// Batch invariance: each row of a packed product computed exactly as it is alone (KANSAI_BATCH_INVARIANT=1 to start on).
std::atomic<bool> g_batch_invariant{std::getenv("KANSAI_BATCH_INVARIANT") && std::getenv("KANSAI_BATCH_INVARIANT")[0] == '1'};

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#define KAN_HAVE_I8DOT 1

void quantize_activations(const float* x, int64_t K, int8_t* q, float* scales) {
    for (int64_t b = 0; b < K / 32; ++b) {
        const float* xb = x + b * 32;
        float32x4_t m = vabsq_f32(vld1q_f32(xb));
        for (int i = 4; i < 32; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(xb + i)));
        float amax = vmaxvq_f32(m);
        float d = amax / 127.0f;
        scales[b] = d;
        float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int i = 0; i < 32; i += 8) {
            int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + i), inv));
            int32x4_t c = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + i + 4), inv));
            int16x8_t h = vcombine_s16(vqmovn_s32(a), vqmovn_s32(c));
            vst1_s8(q + b * 32 + i, vqmovn_s16(h));
        }
    }
}

// R rows at once so each activation block is loaded once and R independent
// dependency chains keep the SDOT pipelines busy.
template <int R>
inline void dot_q4_i8(const uint8_t* const* rows, const uint16_t* const* sc, const int8_t* xq, const float* xs,
                      int64_t K, int G, int8x16_t lut, float* out) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const uint8_t* q[R];
    float32x4_t racc[R];
    for (int r = 0; r < R; ++r) { q[r] = rows[r]; racc[r] = vdupq_n_f32(0.0f); }
    const int64_t ngroups = K / G;
    for (int64_t g = 0; g < ngroups; ++g) {
        float32x4_t gacc[R];
        for (int r = 0; r < R; ++r) gacc[r] = vdupq_n_f32(0.0f);
        for (int b = 0; b < G; b += 32) {
            const int8x16_t x0 = vld1q_s8(xq);
            const int8x16_t x1 = vld1q_s8(xq + 16);
            const float xscale = *xs++;
            xq += 32;
            for (int r = 0; r < R; ++r) {
                uint8x16_t p = vld1q_u8(q[r]);
                q[r] += 16;
                int32x4_t a = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p, mask)), x0);
                a = vdotq_s32(a, vqtbl1q_s8(lut, vshrq_n_u8(p, 4)), x1);
                gacc[r] = vfmaq_n_f32(gacc[r], vcvtq_f32_s32(a), xscale);
            }
        }
        for (int r = 0; r < R; ++r) racc[r] = vfmaq_n_f32(racc[r], gacc[r], f16_to_f32(sc[r][g]));
    }
    for (int r = 0; r < R; ++r) out[r] = vaddvq_f32(racc[r]);
}

template <int R>
inline void dot_q8_i8(const int8_t* const* rows, const uint16_t* const* sc, const int8_t* xq, const float* xs,
                      int64_t K, int G, float* out) {
    const int8_t* q[R];
    float32x4_t racc[R];
    for (int r = 0; r < R; ++r) { q[r] = rows[r]; racc[r] = vdupq_n_f32(0.0f); }
    const int64_t ngroups = K / G;
    for (int64_t g = 0; g < ngroups; ++g) {
        float32x4_t gacc[R];
        for (int r = 0; r < R; ++r) gacc[r] = vdupq_n_f32(0.0f);
        for (int b = 0; b < G; b += 32) {
            const int8x16_t x0 = vld1q_s8(xq);
            const int8x16_t x1 = vld1q_s8(xq + 16);
            const float xscale = *xs++;
            xq += 32;
            for (int r = 0; r < R; ++r) {
                int32x4_t a = vdotq_s32(vdupq_n_s32(0), vld1q_s8(q[r]), x0);
                a = vdotq_s32(a, vld1q_s8(q[r] + 16), x1);
                q[r] += 32;
                gacc[r] = vfmaq_n_f32(gacc[r], vcvtq_f32_s32(a), xscale);
            }
        }
        for (int r = 0; r < R; ++r) racc[r] = vfmaq_n_f32(racc[r], gacc[r], f16_to_f32(sc[r][g]));
    }
    for (int r = 0; r < R; ++r) out[r] = vaddvq_f32(racc[r]);
}

template <int R>
inline void rows_i8(const PackedView& w, int64_t r, const int8_t* xq, const float* xs, int8x16_t lut, float* y) {
    const int64_t row_bytes = packed_row_bytes(w.fmt, w.cols);
    const int64_t ngroups = w.cols / w.group;
    const uint8_t* rows[R];
    const uint16_t* sc[R];
    for (int i = 0; i < R; ++i) {
        rows[i] = w.data + (r + i) * row_bytes;
        sc[i] = w.scales + (r + i) * ngroups;
    }
    if (w.fmt == QFormat::Q8)
        dot_q8_i8<R>(reinterpret_cast<const int8_t* const*>(rows), sc, xq, xs, w.cols, w.group, y + r);
    else
        dot_q4_i8<R>(rows, sc, xq, xs, w.cols, w.group, lut, y + r);
}


// S activation vectors (S <= 8) against one row: the weight block is loaded and decoded once and dotted with
// every activation vector -- decoding a few tokens at once (speculative drafts, short chat prompts) without
// dequantizing the matrix.
template <int S>
inline void dot_ms(QFormat fmt, const uint8_t* row, const uint16_t* sc, const int8_t* const* xq0,
                   const float* const* xs0, int64_t K, int G, int8x16_t lut, float* out) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8_t* xq[S];
    const float* xs[S];
    float32x4_t racc[S];
    for (int s = 0; s < S; ++s) { xq[s] = xq0[s]; xs[s] = xs0[s]; racc[s] = vdupq_n_f32(0.f); }
    const bool q8 = fmt == QFormat::Q8;
    const int8_t* q8p = reinterpret_cast<const int8_t*>(row);
    const uint8_t* q4p = row;
    for (int64_t g = 0; g < K / G; ++g) {
        float32x4_t gacc[S];
        for (int s = 0; s < S; ++s) gacc[s] = vdupq_n_f32(0.f);
        for (int b = 0; b < G; b += 32) {
            int8x16_t w0, w1;
            if (q8) {
                w0 = vld1q_s8(q8p);
                w1 = vld1q_s8(q8p + 16);
                q8p += 32;
            } else {
                const uint8x16_t p = vld1q_u8(q4p);
                q4p += 16;
                w0 = vqtbl1q_s8(lut, vandq_u8(p, mask));
                w1 = vqtbl1q_s8(lut, vshrq_n_u8(p, 4));
            }
            for (int s = 0; s < S; ++s) {
                int32x4_t a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xq[s])), w1, vld1q_s8(xq[s] + 16));
                gacc[s] = vfmaq_n_f32(gacc[s], vcvtq_f32_s32(a), *xs[s]++);
                xq[s] += 32;
            }
        }
        const float d = f16_to_f32(sc[g]);
        for (int s = 0; s < S; ++s) racc[s] = vfmaq_n_f32(racc[s], gacc[s], d);
    }
    for (int s = 0; s < S; ++s) out[s] = vaddvq_f32(racc[s]);
}

template <int S>
void gemm_small_rows(const PackedView& w, const std::vector<std::vector<int8_t>>& xq,
                     const std::vector<std::vector<float>>& xs, float* Y, int64_t ldy, int8x16_t lut) {
    const int64_t row_bytes = packed_row_bytes(w.fmt, w.cols);
    const int64_t ngroups = w.cols / w.group;
    const int8_t* xp[S];
    const float* sp[S];
    for (int s = 0; s < S; ++s) { xp[s] = xq[s].data(); sp[s] = xs[s].data(); }
    const int64_t chunk = std::max<int64_t>(8, std::min<int64_t>(64, w.rows / 64));
    parallel_for((w.rows + chunk - 1) / chunk, [&](int64_t c) {
        const int64_t r1 = std::min(w.rows, (c + 1) * chunk);
        float out[S];
        for (int64_t r = c * chunk; r < r1; ++r) {
            dot_ms<S>(w.fmt, w.data + r * row_bytes, w.scales + r * ngroups, xp, sp, w.cols, w.group, lut, out);
            for (int s = 0; s < S; ++s) Y[s * ldy + r] = out[s];
        }
    });
}

// Y[S x N] for 2 <= S <= 16 activation rows, in groups of up to 8 (a group reads the weights once).
void gemm_small_i8(const PackedView& w, const float* X, int64_t S, float* Y, int64_t ldy) {
    const int8x16_t lut = (w.fmt == QFormat::Q4 || w.fmt == QFormat::Q4NL) ? vld1q_s8(q4_codebook(w.fmt)) : vdupq_n_s8(0);
    for (int64_t s0 = 0; s0 < S; s0 += 8) {
        const int64_t n = std::min<int64_t>(8, S - s0);
        std::vector<std::vector<int8_t>> xq(static_cast<size_t>(n));
        std::vector<std::vector<float>> xs(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            xq[i].resize(static_cast<size_t>(w.cols));
            xs[i].resize(static_cast<size_t>(w.cols / 32));
            quantize_activations(X + (s0 + i) * w.cols, w.cols, xq[i].data(), xs[i].data());
        }
        float* Yb = Y + s0 * ldy;
        switch (n) {
            case 1: gemm_small_rows<1>(w, xq, xs, Yb, ldy, lut); break;
            case 2: gemm_small_rows<2>(w, xq, xs, Yb, ldy, lut); break;
            case 3: gemm_small_rows<3>(w, xq, xs, Yb, ldy, lut); break;
            case 4: gemm_small_rows<4>(w, xq, xs, Yb, ldy, lut); break;
            case 5: gemm_small_rows<5>(w, xq, xs, Yb, ldy, lut); break;
            case 6: gemm_small_rows<6>(w, xq, xs, Yb, ldy, lut); break;
            case 7: gemm_small_rows<7>(w, xq, xs, Yb, ldy, lut); break;
            case 8: gemm_small_rows<8>(w, xq, xs, Yb, ldy, lut); break;
        }
    }
}

#endif  // __ARM_NEON && __ARM_FEATURE_DOTPROD

}  // namespace

void set_packed_int8_activations(bool on) { g_int8_activations.store(on); }
void set_batch_invariant(bool on) { g_batch_invariant.store(on); }
bool batch_invariant() { return g_batch_invariant.load(); }
bool packed_int8_activations() {
#if defined(KAN_HAVE_I8DOT)
    return g_int8_activations.load();
#else
    return false;
#endif
}

void packed_gemv(const PackedView& w, const float* x, float* y) {
    if (qformat_is_kquant(w.fmt)) { kquant_gemv(w, x, y); return; }
    const int64_t K = w.cols;
    const int64_t row_bytes = packed_row_bytes(w.fmt, K);
    const int64_t ngroups = qformat_has_scales(w.fmt) ? K / w.group : 0;
    const int64_t chunk = std::max<int64_t>(8, std::min<int64_t>(64, w.rows / 64));
    const int64_t nchunks = (w.rows + chunk - 1) / chunk;

#if defined(__ARM_NEON)
    const int8x16_t lut = (w.fmt == QFormat::Q4 || w.fmt == QFormat::Q4NL) ? vld1q_s8(q4_codebook(w.fmt))
                                                                         : vdupq_n_s8(0);
#endif
#if defined(KAN_HAVE_I8DOT)
    if (packed_int8_activations() && qformat_has_scales(w.fmt) && K % 32 == 0) {
        std::vector<int8_t> xq(static_cast<size_t>(K));
        std::vector<float> xs(static_cast<size_t>(K / 32));
        quantize_activations(x, K, xq.data(), xs.data());
        parallel_for(nchunks, [&](int64_t c) {
            int64_t r = c * chunk, r1 = std::min(w.rows, r + chunk);
            for (; r + 4 <= r1; r += 4) rows_i8<4>(w, r, xq.data(), xs.data(), lut, y);
            for (; r < r1; ++r) rows_i8<1>(w, r, xq.data(), xs.data(), lut, y);
        });
        return;
    }
#endif
    parallel_for(nchunks, [&](int64_t c) {
        int64_t r0 = c * chunk, r1 = std::min(w.rows, r0 + chunk);
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t* row = w.data + r * row_bytes;
            const uint16_t* sc = w.scales ? w.scales + r * ngroups : nullptr;
            float v = 0.0f;
            switch (w.fmt) {
                case QFormat::F16: v = dot_f16(reinterpret_cast<const uint16_t*>(row), x, K); break;
                case QFormat::BF16: v = dot_bf16(reinterpret_cast<const uint16_t*>(row), x, K); break;
                case QFormat::Q8: v = dot_q8(reinterpret_cast<const int8_t*>(row), sc, x, K, w.group); break;
                case QFormat::Q80:
                    for (int64_t b = 0; b < K / 32; ++b) {
                        const uint8_t* block = row + b * 34;
                        uint16_t d16;
                        std::memcpy(&d16, block, 2);
                        const int8_t* q = reinterpret_cast<const int8_t*>(block + 2);
                        const float* xb = x + b * 32;
                        float s = 0.0f;
                        for (int i = 0; i < 32; ++i) s += static_cast<float>(q[i]) * xb[i];
                        v += s * f16_to_f32(d16);
                    }
                    break;
                case QFormat::Q4:
                case QFormat::Q4NL:
#if defined(__ARM_NEON)
                    v = dot_q4(row, sc, x, K, w.group, lut);
#else
                    v = dot_q4_scalar(row, sc, x, K, w.group, q4_codebook(w.fmt));
#endif
                    break;
            }
            y[r] = v;
        }
    });
}

// ---------------------------------------------------------------------
// Matrix-matrix products via dequantized row tiles
// ---------------------------------------------------------------------

namespace {

int64_t tile_rows(int64_t cols, int64_t rows) {
    int64_t t = (2 * 1024 * 1024) / std::max<int64_t>(1, cols);   // ~8 MB of float32 scratch
    t = std::max<int64_t>(32, std::min<int64_t>(512, t));
    return std::min(t, rows);
}

void sgemm_nt(int64_t M, int64_t N, int64_t K, const float* A, int64_t lda, const float* B, int64_t ldb, float* C,
              int64_t ldc, float beta) {
#if defined(KANSAI_USE_ACCELERATE) || defined(KANSAI_USE_CBLAS)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(M), static_cast<int>(N),
                static_cast<int>(K), 1.0f, A, static_cast<int>(lda), B, static_cast<int>(ldb), beta, C,
                static_cast<int>(ldc));
#else
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            float s = 0.0f;
            for (int64_t k = 0; k < K; ++k) s += A[m * lda + k] * B[n * ldb + k];
            C[m * ldc + n] = (beta == 0.0f ? 0.0f : beta * C[m * ldc + n]) + s;
        }
#endif
}

void sgemm_nn(int64_t M, int64_t N, int64_t K, const float* A, int64_t lda, const float* B, int64_t ldb, float* C,
              int64_t ldc, float beta) {
#if defined(KANSAI_USE_ACCELERATE) || defined(KANSAI_USE_CBLAS)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(M), static_cast<int>(N),
                static_cast<int>(K), 1.0f, A, static_cast<int>(lda), B, static_cast<int>(ldb), beta, C,
                static_cast<int>(ldc));
#else
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            float s = 0.0f;
            for (int64_t k = 0; k < K; ++k) s += A[m * lda + k] * B[k * ldb + n];
            C[m * ldc + n] = (beta == 0.0f ? 0.0f : beta * C[m * ldc + n]) + s;
        }
#endif
}

}  // namespace

void packed_gemm(const PackedView& w, const float* X, int64_t S, float* Y, int64_t ldy) {
    if (ldy < 0) ldy = w.rows;
    if (S == 1) {
        packed_gemv(w, X, Y);
        return;
    }
    if (batch_invariant()) {
        // Every row gets the arithmetic it gets alone (packed_gemv). The K-quant kernels give each row the same float
        // sequence for 1 to kMaxMultiRows rows at a time (KQuant.cpp), so they run in groups of that many; every
        // other format runs one row at a time, through packed_gemv itself.
        if (qformat_is_kquant(w.fmt)) {
            for (int64_t s0 = 0; s0 < S; s0 += kMaxMultiRows)
                kquant_gemm_small(w, X + s0 * w.cols, std::min<int64_t>(kMaxMultiRows, S - s0), Y + s0 * ldy, ldy);
        } else {
            for (int64_t s = 0; s < S; ++s) packed_gemv(w, X + s * w.cols, Y + s * ldy);
        }
        return;
    }
    if (qformat_is_kquant(w.fmt) && S <= kMaxMultiRows && packed_int8_activations()) {
        kquant_gemm_small(w, X, S, Y, ldy);
        return;
    }
#if defined(KAN_HAVE_I8DOT)
    if (S <= 16 && qformat_has_scales(w.fmt) && w.cols % 32 == 0 && packed_int8_activations()) {
        gemm_small_i8(w, X, S, Y, ldy);
        return;
    }
#endif
    const int64_t N = w.rows, K = w.cols;
    const int64_t TN = tile_rows(K, N);
    std::vector<float> scratch(static_cast<size_t>(TN * K));
    for (int64_t n0 = 0; n0 < N; n0 += TN) {
        int64_t nb = std::min(TN, N - n0);
        dequantize_rows(w, n0, nb, scratch.data());
        sgemm_nt(S, nb, K, X, K, scratch.data(), K, Y + n0, ldy, 0.0f);
    }
}

void packed_gemm_t(const PackedView& w, const float* G, int64_t S, float* out, int64_t ldg, bool accumulate) {
    if (ldg < 0) ldg = w.rows;
    const int64_t N = w.rows, K = w.cols;
    if (!accumulate) std::memset(out, 0, static_cast<size_t>(S * K) * sizeof(float));
    const int64_t TN = tile_rows(K, N);
    std::vector<float> scratch(static_cast<size_t>(TN * K));
    for (int64_t n0 = 0; n0 < N; n0 += TN) {
        int64_t nb = std::min(TN, N - n0);
        dequantize_rows(w, n0, nb, scratch.data());
        sgemm_nn(S, K, nb, G + n0, ldg, scratch.data(), K, out, K, 1.0f);
    }
}

}  // namespace kan::cpu
