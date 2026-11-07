#include "kansai/backend/cpu/TrainOps.hpp"
#include "kansai/backend/cpu/Parallel.hpp"
#include "kansai/backend/cpu/Cast.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// No fused multiply-adds in this file: the compositions these kernels replace
// round every product and sum separately (each was its own kernel), and the
// fused versions must do the same to give the same bits.
#pragma clang fp contract(off)

namespace kan::cpu {
namespace {

constexpr int64_t kParallelMin = int64_t{1} << 15;  // elements
constexpr int64_t kChunkElems = int64_t{1} << 14;

// body(r0, r1) over [0, rows) in chunks of about kChunkElems elements.
template <class F>
void rows_parallel(int64_t rows, int64_t n, F&& body) {
    if (rows * n < kParallelMin || rows == 1) {
        body(int64_t{0}, rows);
        return;
    }
    int64_t per = std::max<int64_t>(1, kChunkElems / std::max<int64_t>(1, n));
    parallel_for((rows + per - 1) / per, [&](int64_t t) { body(t * per, std::min(rows, (t + 1) * per)); });
}

}  // namespace

void softmax_rows_fwd(const float* x, float* out, int64_t rows, int64_t n, bool has_scale, float scale,
                      const float* mask, int64_t mask_rows) {
    rows_parallel(rows, n, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float* xr = x + r * n;
            float* yr = out + r * n;
            const float* mr = mask ? mask + (r % mask_rows) * n : nullptr;
            // z = x * scale + mask, staged in the output row
            for (int64_t j = 0; j < n; ++j) {
                float z = xr[j];
                if (has_scale) z = z * scale;
                if (mr) z = z + mr[j];
                yr[j] = z;
            }
            float m = yr[0];
            for (int64_t j = 1; j < n; ++j)
                if (yr[j] > m) m = yr[j];
            float s = 0.0f;
            for (int64_t j = 0; j < n; ++j) {
                yr[j] = std::exp(yr[j] - m);
                s += yr[j];
            }
            const float inv = 1.0f / s;
            for (int64_t j = 0; j < n; ++j) yr[j] = yr[j] * inv;
        }
    });
}

void softmax_rows_bwd(const float* y, const float* dy, float* dx, int64_t rows, int64_t n, bool has_scale,
                      float scale) {
    rows_parallel(rows, n, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float* yr = y + r * n;
            const float* gr = dy + r * n;
            float* dr = dx + r * n;
            double dot = 0.0;
            for (int64_t j = 0; j < n; ++j) dot += static_cast<double>(gr[j]) * yr[j];
            const float d = static_cast<float>(dot);
            for (int64_t j = 0; j < n; ++j) {
                float v = yr[j] * (gr[j] - d);
                dr[j] = has_scale ? v * scale : v;
            }
        }
    });
}

void layer_norm_fwd(const float* x, const float* w, const float* b, float* out, float* mean, float* rstd,
                    int64_t rows, int64_t n, float eps) {
    const float inv_n = 1.0f / static_cast<float>(n);
    rows_parallel(rows, n, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float* xr = x + r * n;
            float* yr = out + r * n;
            float s = 0.0f;
            for (int64_t j = 0; j < n; ++j) s += xr[j];
            const float mu = s * inv_n;
            float s2 = 0.0f;
            for (int64_t j = 0; j < n; ++j) {
                float c = xr[j] - mu;
                float sq = c * c;
                s2 += sq;
            }
            const float var = s2 * inv_n;
            const float sd = std::sqrt(var + eps);
            const float rs = 1.0f / sd;
            for (int64_t j = 0; j < n; ++j) {
                float c = xr[j] - mu;
                float nrm = c * rs;
                float sc = nrm * w[j];
                yr[j] = sc + b[j];
            }
            mean[r] = mu;
            rstd[r] = rs;
        }
    });
}

void layer_norm_bwd(const float* x, const float* w, const float* mean, const float* rstd, const float* dy,
                    float* dx, float* dw, float* db, int64_t rows, int64_t n) {
    // dx row by row. dw and db are column sums over rows: each fixed block of
    // rows writes its own partial sums, and the partials are added in block
    // order, so the result does not depend on how blocks map to threads.
    constexpr int64_t kBlock = 256;
    const int64_t blocks = (rows + kBlock - 1) / kBlock;
    const bool need_wb = dw || db;
    std::vector<float> pw(need_wb ? static_cast<size_t>(blocks * n) : 0), pb(pw.size());
    const double inv_n = 1.0 / static_cast<double>(n);
    auto do_block = [&](int64_t blk) {
        float* bw = need_wb ? pw.data() + blk * n : nullptr;
        float* bb = need_wb ? pb.data() + blk * n : nullptr;
        if (need_wb) {
            std::fill(bw, bw + n, 0.0f);
            std::fill(bb, bb + n, 0.0f);
        }
        for (int64_t r = blk * kBlock, e = std::min(rows, (blk + 1) * kBlock); r < e; ++r) {
            const float* xr = x + r * n;
            const float* gr = dy + r * n;
            float* dr = dx + r * n;
            const float mu = mean[r], rs = rstd[r];
            double sg = 0.0, sgx = 0.0;
            for (int64_t j = 0; j < n; ++j) {
                float xh = (xr[j] - mu) * rs;
                float g = gr[j] * w[j];
                sg += g;
                sgx += static_cast<double>(g) * xh;
                if (need_wb) {
                    bw[j] += gr[j] * xh;
                    bb[j] += gr[j];
                }
            }
            const float a = static_cast<float>(sg * inv_n), c = static_cast<float>(sgx * inv_n);
            for (int64_t j = 0; j < n; ++j) {
                float xh = (xr[j] - mu) * rs;
                float g = gr[j] * w[j];
                dr[j] = rs * (g - a - xh * c);
            }
        }
    };
    if (rows * n < kParallelMin) {
        for (int64_t blk = 0; blk < blocks; ++blk) do_block(blk);
    } else {
        parallel_for(blocks, [&](int64_t blk) { do_block(blk); });
    }
    if (need_wb) {
        if (dw) std::fill(dw, dw + n, 0.0f);
        if (db) std::fill(db, db + n, 0.0f);
        for (int64_t blk = 0; blk < blocks; ++blk)
            for (int64_t j = 0; j < n; ++j) {
                if (dw) dw[j] += pw[blk * n + j];
                if (db) db[j] += pb[blk * n + j];
            }
    }
}

double cross_entropy_fwd(const float* logits, const int64_t* targets, float* lse, int64_t rows, int64_t V) {
    std::vector<double> per_row(static_cast<size_t>(rows));
    rows_parallel(rows, V, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float* xr = logits + r * V;
            float m = xr[0];
            for (int64_t j = 1; j < V; ++j)
                if (xr[j] > m) m = xr[j];
            double s = 0.0;
            for (int64_t j = 0; j < V; ++j) s += std::exp(static_cast<double>(xr[j] - m));
            const double l = std::log(s) + m;
            lse[r] = static_cast<float>(l);
            per_row[r] = l - xr[targets[r]];
        }
    });
    double total = 0.0;
    for (int64_t r = 0; r < rows; ++r) total += per_row[r];
    return total / static_cast<double>(rows);
}

void cross_entropy_bwd(const float* logits, const int64_t* targets, const float* lse, float g, float* dlogits,
                       int64_t rows, int64_t V) {
    const float k = g / static_cast<float>(rows);
    rows_parallel(rows, V, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float* xr = logits + r * V;
            float* dr = dlogits + r * V;
            const float l = lse[r];
            for (int64_t j = 0; j < V; ++j) dr[j] = std::exp(xr[j] - l) * k;
            dr[targets[r]] -= k;
        }
    });
}

void adam_step(float* p, const float* g, float* m, float* v, int64_t n, float b1, float one_minus_b1, float b2,
               float one_minus_b2, float eps, float lr_over_bc1, float inv_bc2, bool decay, float decay_alpha) {
    rows_parallel((n + kChunkElems - 1) / kChunkElems, kChunkElems, [&](int64_t c0, int64_t c1) {
        for (int64_t i = c0 * kChunkElems, e = std::min(n, c1 * kChunkElems); i < e; ++i) {
            float pi = p[i];
            // the decay is `p.add_(p, alpha)`, i.e. axpy_ (`out += alpha * x`), which the compiler fuses
            if (decay) pi = std::fma(decay_alpha, pi, pi);
            const float gi = g[i];
            float t1 = m[i] * b1, t2 = gi * one_minus_b1;
            const float mi = t1 + t2;
            float t3 = v[i] * b2, gg = gi * gi, t4 = gg * one_minus_b2;
            const float vi = t3 + t4;
            float vh = vi * inv_bc2;
            float den = std::sqrt(vh) + eps;
            float rd = 1.0f / den;
            float u = (mi * rd) * lr_over_bc1;
            p[i] = pi - u;  // axpy_ with alpha = -1: -1 * u is exact, so fused or not this is pi - u
            m[i] = mi;
            v[i] = vi;
        }
    });
}

namespace {
uint64_t mix64(uint64_t z) {   // splitmix64's finalizer: a counter-based generator, the same bits on any thread count
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
// float32 -> bfloat16 rounding up with probability (dropped bits) / 2^16, from 16 random bits; non-finite values round
// to nearest
uint16_t bf16_stochastic(float f, uint32_t r16) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return f32_to_bf16(f);
    uint32_t t = u + (r16 & 0xffffu);
    if ((t & 0x7f800000u) == 0x7f800000u && (u & 0x7f800000u) != 0x7f800000u) return f32_to_bf16(f);   // no overflow to inf
    return static_cast<uint16_t>(t >> 16);
}
}  // namespace

void adam_step_mixed(void* p, int p_elem, const void* g, int g_elem, void* m, int m_elem, void* v, int v_elem, float* master,
                     void* comp, int64_t n, float b1, float one_minus_b1, float b2, float one_minus_b2, float eps,
                     float lr_over_bc1, float inv_bc2, bool decay, float decay_alpha, ParamRounding rounding, uint64_t seed) {
    const Elem pe = static_cast<Elem>(p_elem), ge = static_cast<Elem>(g_elem), me = static_cast<Elem>(m_elem),
               ve = static_cast<Elem>(v_elem);
    const int64_t ps = elem_size(pe), gs = elem_size(ge), ms = elem_size(me), vs = elem_size(ve);
    char* pb = static_cast<char*>(p);
    const char* gb = static_cast<const char*>(g);
    char* mb = static_cast<char*>(m);
    char* vb = static_cast<char*>(v);
    char* cb = static_cast<char*>(comp);
    const bool kahan = rounding == ParamRounding::Kahan && !master && pe != Elem::F32 && comp;
    rows_parallel((n + kChunkElems - 1) / kChunkElems, kChunkElems, [&](int64_t c0, int64_t c1) {
        constexpr int64_t B = 1024;
        float pf[B], gf[B], mf[B], vf[B], cf[B];
        for (int64_t s = c0 * kChunkElems, e = std::min(n, c1 * kChunkElems); s < e; s += B) {
            const int64_t k = std::min(B, e - s);
            if (master) std::memcpy(pf, master + s, static_cast<size_t>(k) * 4);
            else cast(pb + s * ps, pe, pf, Elem::F32, k);
            if (kahan) cast(cb + s * ps, pe, cf, Elem::F32, k);
            cast(gb + s * gs, ge, gf, Elem::F32, k);
            cast(mb + s * ms, me, mf, Elem::F32, k);
            cast(vb + s * vs, ve, vf, Elem::F32, k);
            for (int64_t j = 0; j < k; ++j) {
                // adam_step's arithmetic, operation for operation (Kahan: on the true value p + comp)
                float pi = kahan ? pf[j] + cf[j] : pf[j];
                if (decay) pi = std::fma(decay_alpha, pi, pi);
                const float gi = gf[j];
                float t1 = mf[j] * b1, t2 = gi * one_minus_b1;
                const float mi = t1 + t2;
                float t3 = vf[j] * b2, gg = gi * gi, t4 = gg * one_minus_b2;
                const float vi = t3 + t4;
                float vh = vi * inv_bc2;
                float den = std::sqrt(vh) + eps;
                float rd = 1.0f / den;
                float u = (mi * rd) * lr_over_bc1;
                pf[j] = pi - u;
                mf[j] = mi;
                vf[j] = vi;
            }
            if (master) {
                std::memcpy(master + s, pf, static_cast<size_t>(k) * 4);
                if (pe != Elem::F32) cast(pf, Elem::F32, pb + s * ps, pe, k);
                else std::memcpy(pb + s * ps, pf, static_cast<size_t>(k) * 4);
            } else if (pe == Elem::F32) {
                std::memcpy(pb + s * ps, pf, static_cast<size_t>(k) * 4);
            } else if (rounding == ParamRounding::Stochastic && pe == Elem::BF16) {
                uint16_t* out = reinterpret_cast<uint16_t*>(pb + s * ps);
                for (int64_t j = 0; j < k; ++j)
                    out[j] = bf16_stochastic(pf[j], static_cast<uint32_t>(mix64(seed ^ static_cast<uint64_t>(s + j)) >> 48));
            } else if (kahan) {
                // p = nearest(true value); comp = nearest(true value - p), what p leaves out
                cast(pf, Elem::F32, pb + s * ps, pe, k);
                cast(pb + s * ps, pe, cf, Elem::F32, k);
                for (int64_t j = 0; j < k; ++j) cf[j] = pf[j] - cf[j];
                cast(cf, Elem::F32, cb + s * ps, pe, k);
            } else {
                cast(pf, Elem::F32, pb + s * ps, pe, k);
            }
            cast(mf, Elem::F32, mb + s * ms, me, k);
            cast(vf, Elem::F32, vb + s * vs, ve, k);
        }
    });
}

}  // namespace kan::cpu
