// Float32 -> GGUF K-quant / Q8_0 rows, the way ggml's reference quantizers (quantize_row_*_ref, used by
// llama-quantize when no importance matrix is given) compute them. Ported from ggml (MIT licence, see
// python/kansai/THIRD_PARTY_NOTICES.txt).
//
// This file is compiled with -ffp-contract=off, and float16 conversion is always the software one, so every
// operation is rounded on its own as written: the same input gives the same bytes on any IEEE-754 machine,
// whatever the compiler, CPU or thread count. ggml's own build lets the compiler fuse a*b + c into one rounding
// where the target has fused multiply-add (arm64 does; baseline x86-64 doesn't), which is why its output
// differs between platforms.

#include "kansai/backend/cpu/KQuant.hpp"
#include "kansai/backend/cpu/Cast.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace kan::cpu {

namespace {

constexpr int QK = 256;
constexpr float kGroupMaxEps = 1e-15f;

inline int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i;
    std::memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}

inline void put_f16(uint8_t* p, float f) {
    uint16_t h = f32_to_f16_soft(f);
    std::memcpy(p, &h, 2);
}
inline float get_f16(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return f16_to_f32_soft(h);
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

float make_qkx2_quants(int n, int nmax, const float* x, const float* weights, uint8_t* L, float* the_min,
                       uint8_t* Laux, float rmin, float rdelta, int nstep, bool use_mad) {
    float min = x[0], max = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = nmax / (max - min);
    float scale = 1 / iscale;
    float best_error = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * (x[i] - min));
        L[i] = static_cast<uint8_t>(std::max(0, std::min(nmax, l)));
        float diff = scale * L[i] + min - x[i];
        diff = use_mad ? std::fabs(diff) : diff * diff;
        best_error += weights[i] * diff;
    }
    if (nstep < 1) {
        *the_min = -min;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = std::max(0, std::min(nmax, nearest_int(iscale * (x[i] - min))));
            Laux[i] = static_cast<uint8_t>(l);
            float w = weights[i];
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = use_mad ? std::fabs(diff) : diff * diff;
                cur_error += weights[i] * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

float make_qx_quants(int n, int nmax, const float* x, int8_t* L, int rmse_type) {
    float max = 0, amax = 0;
    for (int i = 0; i < n; ++i) {
        float ax = std::fabs(x[i]);
        if (ax > amax) {
            amax = ax;
            max = x[i];
        }
    }
    if (amax < kGroupMaxEps) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.f;
    }
    float iscale = -nmax / max;
    auto weight = [&](float v) { return rmse_type == 1 ? v * v : rmse_type == 2 ? 1.f : rmse_type == 3 ? std::fabs(v) : std::sqrt(std::fabs(v)); };
    float sumlx = 0, suml2 = 0;
    for (int i = 0; i < n; ++i) {
        int l = std::max(-nmax, std::min(nmax - 1, nearest_int(iscale * x[i])));
        L[i] = static_cast<int8_t>(l + nmax);
        float w = weight(x[i]);
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    float scale = suml2 ? sumlx / suml2 : 0.0f;
    float best = scale * sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) continue;
        iscale = -(nmax + 0.1f * is) / max;
        sumlx = suml2 = 0;
        for (int i = 0; i < n; ++i) {
            int l = std::max(-nmax, std::min(nmax - 1, nearest_int(iscale * x[i])));
            float w = weight(x[i]);
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        if (suml2 > 0 && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; ++i) {
                int l = nearest_int(iscale * x[i]);
                L[i] = static_cast<int8_t>(nmax + std::max(-nmax, std::min(nmax - 1, l)));
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    return scale;
}

// Q4_K and Q5_K share everything but the code width (nmax 15 or 31) and the search's rmin and steps.
void quantize_k4k5(const float* x, uint8_t* blk, int nmax, float rmin, int nstep, bool five) {
    uint8_t L[QK], Laux[32];
    float weights[32], mins[QK / 32], scales[QK / 32];
    float max_scale = 0, max_min = 0;
    for (int j = 0; j < QK / 32; ++j) {
        float sum_x2 = 0;
        for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
        float av_x = std::sqrt(sum_x2 / 32);
        for (int l = 0; l < 32; ++l) weights[l] = av_x + std::fabs(x[32 * j + l]);
        scales[j] = make_qkx2_quants(32, nmax, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, rmin, 0.1f, nstep, false);
        if (scales[j] > max_scale) max_scale = scales[j];
        if (mins[j] > max_min) max_min = mins[j];
    }
    uint8_t* sc12 = blk + 4;
    std::memset(sc12, 0, 12);
    float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f;
    float inv_min = max_min > 0 ? 63.f / max_min : 0.f;
    for (int j = 0; j < QK / 32; ++j) {
        uint8_t ls = static_cast<uint8_t>(std::min(63, nearest_int(inv_scale * scales[j])));
        uint8_t lm = static_cast<uint8_t>(std::min(63, nearest_int(inv_min * mins[j])));
        if (j < 4) {
            sc12[j] = ls;
            sc12[j + 4] = lm;
        } else {
            sc12[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            sc12[j - 4] |= ((ls >> 4) << 6);
            sc12[j - 0] |= ((lm >> 4) << 6);
        }
    }
    put_f16(blk, max_scale / 63.f);
    put_f16(blk + 2, max_min / 63.f);
    for (int j = 0; j < QK / 32; ++j) {
        uint8_t sc, m;
        get_scale_min_k4(j, sc12, &sc, &m);
        const float d = get_f16(blk) * sc;
        if (!d) continue;
        const float dm = get_f16(blk + 2) * m;
        for (int ii = 0; ii < 32; ++ii) {
            int l = nearest_int((x[32 * j + ii] + dm) / d);
            L[32 * j + ii] = static_cast<uint8_t>(std::max(0, std::min(nmax, l)));
        }
    }
    if (!five) {
        uint8_t* q = blk + 16;
        for (int j = 0; j < QK; j += 64) {
            for (int l = 0; l < 32; ++l) q[l] = L[j + l] | (L[j + l + 32] << 4);
            q += 32;
        }
        return;
    }
    uint8_t* qh = blk + 16;
    uint8_t* ql = blk + 48;
    std::memset(qh, 0, QK / 8);
    uint8_t m1 = 1, m2 = 2;
    for (int n = 0; n < QK; n += 64) {
        for (int j = 0; j < 32; ++j) {
            int l1 = L[n + j];
            if (l1 > 15) { l1 -= 16; qh[j] |= m1; }
            int l2 = L[n + j + 32];
            if (l2 > 15) { l2 -= 16; qh[j] |= m2; }
            ql[j] = static_cast<uint8_t>(l1 | (l2 << 4));
        }
        m1 <<= 2;
        m2 <<= 2;
        ql += 32;
    }
}

void quantize_q6k(const float* x, uint8_t* blk) {
    int8_t L[QK];
    float scales[QK / 16];
    float max_scale = 0, max_abs_scale = 0;
    for (int ib = 0; ib < QK / 16; ++ib) {
        const float scale = make_qx_quants(16, 32, x + 16 * ib, L + 16 * ib, 1);
        scales[ib] = scale;
        const float abs_scale = std::fabs(scale);
        if (abs_scale > max_abs_scale) {
            max_abs_scale = abs_scale;
            max_scale = scale;
        }
    }
    std::memset(blk, 0, 210);
    if (max_abs_scale < kGroupMaxEps) return;           // d = 0 too
    uint8_t* ql = blk;
    uint8_t* qh = blk + 128;
    int8_t* sc = reinterpret_cast<int8_t*>(blk + 192);
    float iscale = -128.f / max_scale;
    put_f16(blk + 208, 1 / iscale);
    for (int ib = 0; ib < QK / 16; ++ib) sc[ib] = static_cast<int8_t>(std::min(127, nearest_int(iscale * scales[ib])));
    for (int j = 0; j < QK / 16; ++j) {
        float d = get_f16(blk + 208) * sc[j];
        if (!d) continue;
        for (int ii = 0; ii < 16; ++ii) {
            int l = std::max(-32, std::min(31, nearest_int(x[16 * j + ii] / d)));
            L[16 * j + ii] = static_cast<int8_t>(l + 32);
        }
    }
    for (int j = 0; j < QK; j += 128) {
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = L[j + l + 0] & 0xF, q2 = L[j + l + 32] & 0xF, q3 = L[j + l + 64] & 0xF, q4 = L[j + l + 96] & 0xF;
            ql[l + 0] = q1 | (q3 << 4);
            ql[l + 32] = q2 | (q4 << 4);
            qh[l] = static_cast<uint8_t>((L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) | ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
        }
        ql += 64;
        qh += 32;
    }
}

void quantize_q80(const float* x, uint8_t* blk) {       // 32 weights: d(f16) then 32 int8
    float amax = 0;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f / d : 0.0f;
    put_f16(blk, d);
    for (int j = 0; j < 32; ++j) blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(std::round(x[j] * id)));
}

}  // namespace

void kquant_quantize_row(QFormat f, const float* x, int64_t cols, uint8_t* out) {
    if (f == QFormat::Q80) {
        if (cols % 32) throw std::runtime_error("kquant_quantize_row: Q8_0 needs a multiple of 32 columns");
        for (int64_t b = 0; b < cols / 32; ++b) quantize_q80(x + 32 * b, out + 34 * b);
        return;
    }
    if (cols % QK) throw std::runtime_error("kquant_quantize_row: K-quants need a multiple of 256 columns");
    const int64_t nb = cols / QK, bytes = kquant_block_bytes(f);
    for (int64_t b = 0; b < nb; ++b) {
        const float* xb = x + QK * b;
        uint8_t* yb = out + bytes * b;
        switch (f) {
            case QFormat::Q4K: quantize_k4k5(xb, yb, 15, -1.f, 20, false); break;
            case QFormat::Q5K: quantize_k4k5(xb, yb, 31, -0.5f, 15, true); break;
            case QFormat::Q6K: quantize_q6k(xb, yb); break;
            default: throw std::runtime_error("kquant_quantize_row: this format has no quantizer yet (Q4_K, Q5_K, Q6_K and Q8_0 do)");
        }
    }
}

}  // namespace kan::cpu
