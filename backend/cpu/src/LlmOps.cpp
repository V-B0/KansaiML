#include "kansai/backend/cpu/LlmOps.hpp"
#include "kansai/backend/cpu/Parallel.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifdef KANSAI_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace kan::cpu {

namespace {

// e[i] = exp(-x[i]) for a chunk, vectorized where the platform has a vector math library.
inline void neg_exp(const float* x, float* e, int n) {
#ifdef KANSAI_USE_ACCELERATE
    // vvexpf takes its length by pointer; negate first into e, then exponentiate in place.
    for (int i = 0; i < n; ++i) e[i] = -x[i];
    int nn = n;
    vvexpf(e, e, &nn);
#else
    for (int i = 0; i < n; ++i) e[i] = std::exp(-x[i]);
#endif
}

constexpr int kChunk = 1024;

}  // namespace

void silu_fwd(const float* x, float* out, int64_t n) {
    float e[kChunk];
    for (int64_t off = 0; off < n; off += kChunk) {
        int m = static_cast<int>(std::min<int64_t>(kChunk, n - off));
        neg_exp(x + off, e, m);
        for (int i = 0; i < m; ++i) out[off + i] = x[off + i] / (1.0f + e[i]);
    }
}

void silu_bwd(const float* x, const float* g, float* gin, int64_t n) {
    float e[kChunk];
    for (int64_t off = 0; off < n; off += kChunk) {
        int m = static_cast<int>(std::min<int64_t>(kChunk, n - off));
        neg_exp(x + off, e, m);
        for (int i = 0; i < m; ++i) {
            float s = 1.0f / (1.0f + e[i]);
            gin[off + i] = g[off + i] * s * (1.0f + x[off + i] * (1.0f - s));
        }
    }
}

void swiglu_fwd(const float* gate, const float* up, float* out, int64_t n) {
    float e[kChunk];
    for (int64_t off = 0; off < n; off += kChunk) {
        int m = static_cast<int>(std::min<int64_t>(kChunk, n - off));
        neg_exp(gate + off, e, m);
        for (int i = 0; i < m; ++i) out[off + i] = gate[off + i] / (1.0f + e[i]) * up[off + i];
    }
}

void swiglu_bwd(const float* gate, const float* up, const float* g, float* ggate, float* gup, int64_t n) {
    float e[kChunk];
    for (int64_t off = 0; off < n; off += kChunk) {
        int m = static_cast<int>(std::min<int64_t>(kChunk, n - off));
        neg_exp(gate + off, e, m);
        for (int i = 0; i < m; ++i) {
            float x = gate[off + i];
            float s = 1.0f / (1.0f + e[i]);
            float silu = x * s;
            gup[off + i] = g[off + i] * silu;
            ggate[off + i] = g[off + i] * up[off + i] * s * (1.0f + x * (1.0f - s));
        }
    }
}

void rms_norm_fwd(const float* x, const float* w, float* out, float* inv_rms, int64_t rows, int64_t d, float eps) {
    auto do_rows = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float* xr = x + r * d;
            float ss = 0.0f;
            for (int64_t i = 0; i < d; ++i) ss += xr[i] * xr[i];
            float inv = 1.0f / std::sqrt(ss / static_cast<float>(d) + eps);
            inv_rms[r] = inv;
            float* orow = out + r * d;
            for (int64_t i = 0; i < d; ++i) orow[i] = xr[i] * inv * w[i];
        }
    };
    if (rows >= 64) {
        const int64_t per = 16;
        parallel_for((rows + per - 1) / per, [&](int64_t t) { do_rows(t * per, std::min(rows, (t + 1) * per)); });
    } else {
        do_rows(0, rows);
    }
}

void rms_norm_bwd(const float* x, const float* w, const float* inv_rms, const float* g, float* gx, float* gw,
                  int64_t rows, int64_t d) {
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = x + r * d;
        const float* gr = g + r * d;
        float* gxr = gx + r * d;
        float inv = inv_rms[r];
        float dot = 0.0f;   // sum_i g_i * w_i * x_i
        for (int64_t i = 0; i < d; ++i) dot += gr[i] * w[i] * xr[i];
        float coeff = inv * inv * inv * dot / static_cast<float>(d);
        for (int64_t i = 0; i < d; ++i) {
            gxr[i] = inv * gr[i] * w[i] - xr[i] * coeff;
            gw[i] += gr[i] * xr[i] * inv;
        }
    }
}

void rope_fwd(const float* x, const float* cos, const float* sin, float* out, int64_t outer, int64_t S, int64_t hd,
              int64_t pos_offset) {
    const int64_t h = hd / 2;
    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t s = 0; s < S; ++s) {
            const float* xr = x + (o * S + s) * hd;
            float* orow = out + (o * S + s) * hd;
            const float* c = cos + (pos_offset + s) * h;
            const float* sn = sin + (pos_offset + s) * h;
            for (int64_t j = 0; j < h; ++j) {
                float a = xr[j], b = xr[j + h];
                orow[j] = a * c[j] - b * sn[j];
                orow[j + h] = b * c[j] + a * sn[j];
            }
        }
    }
}

void rope_bwd(const float* g, const float* cos, const float* sin, float* gin, int64_t outer, int64_t S, int64_t hd,
              int64_t pos_offset) {
    const int64_t h = hd / 2;
    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t s = 0; s < S; ++s) {
            const float* gr = g + (o * S + s) * hd;
            float* gi = gin + (o * S + s) * hd;
            const float* c = cos + (pos_offset + s) * h;
            const float* sn = sin + (pos_offset + s) * h;
            for (int64_t j = 0; j < h; ++j) {
                float ga = gr[j], gb = gr[j + h];
                gi[j] = ga * c[j] + gb * sn[j];
                gi[j + h] = gb * c[j] - ga * sn[j];
            }
        }
    }
}

void causal_softmax_fwd(const float* x, float* out, int64_t rows, int64_t T, int64_t S, int64_t offset) {
    auto do_row = [&](int64_t r) {
        const float* xr = x + r * T;
        float* orow = out + r * T;
        int64_t valid = std::min<int64_t>(T, offset + (r % S) + 1);
        float mx = xr[0];
        for (int64_t j = 1; j < valid; ++j) mx = std::max(mx, xr[j]);
        float sum = 0.0f;
        for (int64_t j = 0; j < valid; ++j) { float e = std::exp(xr[j] - mx); orow[j] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int64_t j = 0; j < valid; ++j) orow[j] *= inv;
        for (int64_t j = valid; j < T; ++j) orow[j] = 0.0f;
    };
    if (rows * T >= 32768) {
        const int64_t per = 8;
        parallel_for((rows + per - 1) / per, [&](int64_t t) {
            for (int64_t r = t * per, e = std::min(rows, (t + 1) * per); r < e; ++r) do_row(r);
        });
    } else {
        for (int64_t r = 0; r < rows; ++r) do_row(r);
    }
}

void causal_softmax_bwd(const float* y, const float* g, float* gx, int64_t rows, int64_t T) {
    for (int64_t r = 0; r < rows; ++r) {
        const float* yr = y + r * T;
        const float* gr = g + r * T;
        float dot = 0.0f;
        for (int64_t j = 0; j < T; ++j) dot += gr[j] * yr[j];
        for (int64_t j = 0; j < T; ++j) gx[r * T + j] = yr[j] * (gr[j] - dot);
    }
}

namespace {

inline float dot_f32(const float* a, const float* b, int64_t n) {
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + i), vld1q_f32(b + i));
        a1 = vfmaq_f32(a1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.f;
    for (int64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

// y += w * x
inline void axpy_f32(float* y, const float* x, float w, int64_t n) {
#if defined(__ARM_NEON)
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vld1q_f32(x + i), w));
    for (; i < n; ++i) y[i] += w * x[i];
#else
    for (int64_t i = 0; i < n; ++i) y[i] += w * x[i];
#endif
}

// out = (optionally rms-normalized) head vector, rotated by position p
inline void norm_rope_head(const float* x, const float* norm_w, float eps, const float* cos_t, const float* sin_t,
                           int64_t p, int64_t hd, float* out) {
    const int64_t h = hd / 2;
    float inv = 1.0f;
    if (norm_w) {
        float ss = dot_f32(x, x, hd);
        inv = 1.0f / std::sqrt(ss / static_cast<float>(hd) + eps);
    }
    const float* c = cos_t + p * h;
    const float* sn = sin_t + p * h;
    for (int64_t j = 0; j < h; ++j) {
        float a = x[j], b = x[j + h];
        if (norm_w) { a = a * inv * norm_w[j]; b = b * inv * norm_w[j + h]; }
        out[j] = a * c[j] - b * sn[j];
        out[j + h] = b * c[j] + a * sn[j];
    }
}

// softmax(q . K[0..valid)^T) V[0..valid) for one query vector -> o[hd]. `sc` is scratch (>= valid + 4).
void attend_one(const float* q, const float* K, const float* V, int64_t valid, int64_t hd, float* sc, float* o) {
#if defined(__ARM_NEON)
    // scores, four keys at a time: four independent FMA chains, one pairwise-add reduction
    int64_t j = 0;
    for (; j + 4 <= valid; j += 4) {
        const float* k0 = K + j * hd;
        float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
        for (int64_t d = 0; d < hd; d += 4) {
            float32x4_t qd = vld1q_f32(q + d);
            a0 = vfmaq_f32(a0, qd, vld1q_f32(k0 + d));
            a1 = vfmaq_f32(a1, qd, vld1q_f32(k0 + hd + d));
            a2 = vfmaq_f32(a2, qd, vld1q_f32(k0 + 2 * hd + d));
            a3 = vfmaq_f32(a3, qd, vld1q_f32(k0 + 3 * hd + d));
        }
        vst1q_f32(sc + j, vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)));
    }
    for (; j < valid; ++j) sc[j] = dot_f32(q, K + j * hd, hd);
#else
    for (int64_t j = 0; j < valid; ++j) sc[j] = dot_f32(q, K + j * hd, hd);
#endif
    float mx = sc[0];
    for (int64_t j = 1; j < valid; ++j) mx = std::max(mx, sc[j]);
    float sum = 0.f;
#ifdef KANSAI_USE_ACCELERATE
    {
        for (int64_t j = 0; j < valid; ++j) sc[j] -= mx;
        int nn = static_cast<int>(valid);
        vvexpf(sc, sc, &nn);
        for (int64_t j = 0; j < valid; ++j) sum += sc[j];
    }
#else
    for (int64_t j = 0; j < valid; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
#endif
    const float inv = 1.0f / sum;
#if defined(__ARM_NEON)
    if (hd % 64 == 0) {
        // weighted sum of V rows with the accumulators held in registers (64 output dims per pass)
        for (int64_t c = 0; c < hd; c += 64) {
            float32x4_t acc[16];
            for (int i = 0; i < 16; ++i) acc[i] = vdupq_n_f32(0.f);
            for (int64_t jj = 0; jj < valid; ++jj) {
                const float w = sc[jj];
                const float* v = V + jj * hd + c;
                for (int i = 0; i < 16; ++i) acc[i] = vfmaq_n_f32(acc[i], vld1q_f32(v + 4 * i), w);
            }
            for (int i = 0; i < 16; ++i) vst1q_f32(o + c + 4 * i, vmulq_n_f32(acc[i], inv));
        }
        return;
    }
#endif
    std::fill(o, o + hd, 0.0f);
    for (int64_t jj = 0; jj < valid; ++jj) axpy_f32(o, V + jj * hd, sc[jj], hd);
    for (int64_t d = 0; d < hd; ++d) o[d] *= inv;
}

}  // namespace

void decode_attention(const float* qkv, int64_t B, int64_t S, int64_t nh, int64_t nkv, int64_t hd, float* kcache,
                      float* vcache, int64_t max_len, int64_t pos, const float* q_cos, const float* q_sin,
                      const float* k_cos, const float* k_sin, const float* q_norm, const float* k_norm, float eps,
                      float* qbuf, float* out) {
    const int64_t width = (nh + 2 * nkv) * hd;
    const int64_t group = nh / nkv;
    const int64_t T = pos + S;

    // Region 1: split qkv; norm + rotate q (-> qbuf[b, h, s]) and k (-> cache); copy v into the cache.
    const int64_t heads = nh + 2 * nkv;
    parallel_for(B * S * heads, [&](int64_t task) {
        int64_t hh = task % heads;
        int64_t s = (task / heads) % S;
        int64_t b = task / (heads * S);
        const float* src = qkv + (b * S + s) * width + hh * hd;
        if (hh < nh) {
            norm_rope_head(src, q_norm, eps, q_cos, q_sin, pos + s, hd, qbuf + ((b * nh + hh) * S + s) * hd);
        } else if (hh < nh + nkv) {
            int64_t kv = hh - nh;
            norm_rope_head(src, k_norm, eps, k_cos, k_sin, pos + s, hd, kcache + ((b * nkv + kv) * max_len + pos + s) * hd);
        } else {
            int64_t kv = hh - nh - nkv;
            std::copy(src, src + hd, vcache + ((b * nkv + kv) * max_len + pos + s) * hd);
        }
    });

    // Region 2: one task per (b, head, s): softmax(q K^T) V over the visible positions.
    parallel_for(B * nh * S, [&](int64_t task) {
        int64_t s = task % S;
        int64_t hh = (task / S) % nh;
        int64_t b = task / (S * nh);
        const float* q = qbuf + ((b * nh + hh) * S + s) * hd;
        int64_t kv = hh / group;
        const float* K = kcache + (b * nkv + kv) * max_len * hd;
        const float* V = vcache + (b * nkv + kv) * max_len * hd;
        const int64_t valid = pos + s + 1;
        thread_local std::vector<float> scores;
        if (static_cast<int64_t>(scores.size()) < T + 4) scores.resize(static_cast<size_t>(T + 4));
        float* sc = scores.data();
        float* o = out + (b * S + s) * nh * hd + hh * hd;
        attend_one(q, K, V, valid, hd, sc, o);
    });
}

}  // namespace kan::cpu
