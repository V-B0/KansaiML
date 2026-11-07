#include "kansai/backend/metal/TrainKernels.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <tuple>
#include <vector>
#include <chrono>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {

NSString* const kSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

// float32 <-> float16 / bfloat16 (kind 1 / 2, cpu::Elem's values), round to nearest even: bit for bit the CPU's
// conversions in Cast.hpp, so a value is the same whichever side converted it.
inline float bf16_f32(ushort b) { return as_type<float>(uint(b) << 16); }
inline ushort f32_bf16(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x0040u);   // NaN -> quiet NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}
inline float f16_f32(ushort h) {
    uint sign = (uint(h) & 0x8000u) << 16, e = (uint(h) >> 10) & 0x1fu, man = uint(h) & 0x3ffu, u;
    if (e == 0) {
        if (man == 0) {
            u = sign;
        } else {   // subnormal half -> normal float
            int k = -1;
            do { ++k; man <<= 1; } while ((man & 0x400u) == 0);
            u = sign | (uint(127 - 15 - k) << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        u = sign | 0x7f800000u | (man << 13);
    } else {
        u = sign | ((e + 112u) << 23) | (man << 13);
    }
    return as_type<float>(u);
}
inline ushort f32_f16(float f) {
    uint u = as_type<uint>(f), sign = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return ushort(sign | 0x7e00u | ((a >> 13) & 0x3ffu));   // NaN
    if (a >= 0x477ff000u) return ushort(sign | 0x7c00u);                          // rounds to >= 65520: inf
    if (a < 0x38800000u) {                                                        // subnormal half or zero
        if (a < 0x33000000u) return ushort(sign);
        uint e = a >> 23, man = (a & 0x7fffffu) | 0x800000u, shift = 126 - e;
        uint h = man >> shift, rem = man & ((1u << shift) - 1u), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (h & 1u))) ++h;
        return ushort(sign | h);
    }
    uint r = a - 0x38000000u, h = r >> 13, rem = r & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return ushort(sign | h);
}
// Element kinds of a kernel's tensor operands: 0 float32, 1 float16, 2 bfloat16 (DType's values). They are function
// constants: a pipeline built without them (every float32 pipeline in st()) has every kind 0, which reduces each LD,
// ST and CP below to the plain float access the kernel always made; a low-precision pipeline is built with the kinds
// set (pipe() on the host). Arithmetic is float32 throughout, the same expressions for every kind, so a kernel run on
// float16/bfloat16 operands gives the float32 kernel's result on the upcast inputs, rounded once when stored.
constant uint KA_ [[function_constant(10)]];
constant uint KB_ [[function_constant(11)]];
constant uint KC_ [[function_constant(12)]];
constant uint KD_ [[function_constant(13)]];
constant uint KA = is_function_constant_defined(KA_) ? KA_ : 0;
constant uint KB = is_function_constant_defined(KB_) ? KB_ : 0;
constant uint KC = is_function_constant_defined(KC_) ? KC_ : 0;
constant uint KD = is_function_constant_defined(KD_) ? KD_ : 0;
// ACC: the kernel adds a gradient already accumulated (layer_norm_bwd_dx's acc, dx's kind) to its own, rounded as an
// add after it would round them: RND(acc + RND(own)). Off (undefined) in every float32 pipeline.
constant bool ACC_ [[function_constant(14)]];
constant bool ACC = is_function_constant_defined(ACC_) ? ACC_ : false;
// element i of a buffer of kind k (declared float*: the address of element i depends on k)
inline float LD(device const float* p, uint k, ulong i) {
    if (k == 0) return p[i];
    const ushort h = ((device const ushort*)p)[i];
    return k == 2 ? bf16_f32(h) : f16_f32(h);
}
inline void ST(device float* p, uint k, ulong i, float v) {
    if (k == 0) p[i] = v;
    else ((device ushort*)p)[i] = k == 2 ? f32_bf16(v) : f32_f16(v);
}
// v rounded to kind k, as a float
inline float RND(uint k, float v) { return k == 0 ? v : (k == 2 ? bf16_f32(f32_bf16(v)) : f16_f32(f32_f16(v))); }
// one element copied between kinds; between two buffers of one low-precision kind, its bits unchanged
inline void CP(device float* d, uint kd, ulong di, device const float* s, uint ks, ulong si) {
    if (kd == ks && kd != 0) ((device ushort*)d)[di] = ((device const ushort*)s)[si];
    else ST(d, kd, di, LD(s, ks, si));
}

constant uint TG = 256;   // threads per threadgroup in every row kernel (the host dispatches exactly this many)

// Tree reductions over one threadgroup, fixed order (the same result every run).
inline float tg_max(threadgroup float* r, float v, uint t) {
    r[t] = v; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG / 2; s > 0; s >>= 1) { if (t < s) r[t] = max(r[t], r[t + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }
    float out = r[0]; threadgroup_barrier(mem_flags::mem_threadgroup); return out;
}
inline float tg_sum(threadgroup float* r, float v, uint t) {
    r[t] = v; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG / 2; s > 0; s >>= 1) { if (t < s) r[t] = r[t] + r[t + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float out = r[0]; threadgroup_barrier(mem_flags::mem_threadgroup); return out;
}

// The row kernels: one SIMD group (32 threads) per row, RPG rows per threadgroup; reductions are SIMD-group sums and
// maxima (a fixed order, no barriers). Softmax and cross-entropy keep a running maximum and a sum rescaled to it, so
// a row is read twice and written once.
constant uint RPG = 8;
inline void online_max_sum(thread float& m, thread float& s, float z) {
    if (z > m) { s = s * exp(m - z) + 1.0f; m = z; } else if (z != -INFINITY) { s += exp(z - m); }
}
inline float row_max_sum(float m, float s, thread float& M) {   // combines the lanes: returns the row's sum, at max M
    M = simd_max(m);
    return simd_sum(m == -INFINITY ? 0.0f : s * exp(m - M));
}

struct SoftmaxArgs { uint n; uint mask_rows; float scale; uint has_scale; uint has_mask; uint rows; };

kernel void softmax_fwd(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], device const float* mask [[buffer(2)]],
                        constant SoftmaxArgs& a [[buffer(3)]], uint gid [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // kinds: x KA, y KB, mask KC
    const uint row = gid * RPG + sg;
    if (row >= a.rows) return;
    const ulong r0 = (ulong)row * a.n, m0 = (ulong)(a.has_mask ? row % a.mask_rows : 0) * a.n;
    float m = -INFINITY, s = 0.0f;
    for (uint j = lane; j < a.n; j += 32) {
        float z = LD(x, KA, r0 + j);
        if (a.has_scale) z = z * a.scale;
        if (a.has_mask) z = z + LD(mask, KC, m0 + j);
        online_max_sum(m, s, z);
    }
    float M;
    const float inv = 1.0f / row_max_sum(m, s, M);
    for (uint j = lane; j < a.n; j += 32) {
        float z = LD(x, KA, r0 + j);
        if (a.has_scale) z = z * a.scale;
        if (a.has_mask) z = z + LD(mask, KC, m0 + j);
        ST(y, KB, r0 + j, exp(z - M) * inv);
    }
}

kernel void softmax_bwd(device const float* y [[buffer(0)]], device const float* dy [[buffer(1)]], device float* dx [[buffer(2)]],
                        constant SoftmaxArgs& a [[buffer(3)]], uint gid [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // kinds: y KA, dy KB, dx KC
    const uint row = gid * RPG + sg;
    if (row >= a.rows) return;
    const ulong r0 = (ulong)row * a.n;
    float d = 0.0f;
    for (uint j = lane; j < a.n; j += 32) d += LD(dy, KB, r0 + j) * LD(y, KA, r0 + j);
    d = simd_sum(d);
    for (uint j = lane; j < a.n; j += 32) {
        float v = LD(y, KA, r0 + j) * (LD(dy, KB, r0 + j) - d);
        ST(dx, KC, r0 + j, a.has_scale ? v * a.scale : v);
    }
}

struct LnArgs { uint n; float eps; uint rows; uint block; };

kernel void layer_norm_fwd(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* b [[buffer(2)]],
                           device float* y [[buffer(3)]], device float* mean [[buffer(4)]], device float* rstd [[buffer(5)]],
                           constant LnArgs& a [[buffer(6)]], uint gid [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // kinds: x KA, w KB, b KC, y KD (mean and rstd float32)
    const uint row = gid * RPG + sg;
    if (row >= a.rows) return;
    const ulong r0 = (ulong)row * a.n;
    float s = 0.0f;
    for (uint j = lane; j < a.n; j += 32) s += LD(x, KA, r0 + j);
    const float mu = simd_sum(s) / float(a.n);
    float s2 = 0.0f;
    for (uint j = lane; j < a.n; j += 32) { float c = LD(x, KA, r0 + j) - mu; s2 += c * c; }
    const float rs = 1.0f / sqrt(simd_sum(s2) / float(a.n) + a.eps);
    for (uint j = lane; j < a.n; j += 32) ST(y, KD, r0 + j, (LD(x, KA, r0 + j) - mu) * rs * LD(w, KB, j) + LD(b, KC, j));
    if (lane == 0) { mean[row] = mu; rstd[row] = rs; }
}

kernel void layer_norm_bwd_dx(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* mean [[buffer(2)]],
                              device const float* rstd [[buffer(3)]], device const float* dy [[buffer(4)]], device float* dx [[buffer(5)]],
                              constant LnArgs& a [[buffer(6)]], device const float* acc [[buffer(7)]], uint gid [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // kinds: x KA, w KB, dy KC, dx KD
    const uint row = gid * RPG + sg;
    if (row >= a.rows) return;
    const ulong r0 = (ulong)row * a.n;
    const float mu = mean[row], rs = rstd[row];
    float sg_ = 0.0f, sgx = 0.0f;
    for (uint j = lane; j < a.n; j += 32) {
        float xh = (LD(x, KA, r0 + j) - mu) * rs; float g = LD(dy, KC, r0 + j) * LD(w, KB, j); sg_ += g; sgx += g * xh;
    }
    const float ag = simd_sum(sg_) / float(a.n), cg = simd_sum(sgx) / float(a.n);
    for (uint j = lane; j < a.n; j += 32) {
        float xh = (LD(x, KA, r0 + j) - mu) * rs; float g = LD(dy, KC, r0 + j) * LD(w, KB, j);
        float v = rs * (g - ag - xh * cg);
        if (ACC) v = RND(KD, LD(acc, KD, r0 + j) + RND(KD, v));
        ST(dx, KD, r0 + j, v);
    }
}

// one thread per (block of rows, column): partial sums of dy * xhat and dy over the block, in row order
kernel void layer_norm_bwd_wb(device const float* x [[buffer(0)]], device const float* mean [[buffer(1)]], device const float* rstd [[buffer(2)]],
                              device const float* dy [[buffer(3)]], device float* pw [[buffer(4)]], device float* pb [[buffer(5)]],
                              constant LnArgs& a [[buffer(6)]], uint2 id [[thread_position_in_grid]]) {
    // kinds: x KA, dy KC (the partial sums float32)
    uint j = id.x, blk = id.y;
    if (j >= a.n) return;
    uint r0 = blk * a.block, r1 = min(a.rows, r0 + a.block);
    float sw = 0.0f, sb = 0.0f;
    for (uint r = r0; r < r1; ++r) {
        float g = LD(dy, KC, (ulong)r * a.n + j); sw += g * ((LD(x, KA, (ulong)r * a.n + j) - mean[r]) * rstd[r]); sb += g;
    }
    pw[(ulong)blk * a.n + j] = sw; pb[(ulong)blk * a.n + j] = sb;
}

// erf with |error| < 1.2e-7 (Numerical Recipes' erfc, Chebyshev fit); Metal has no erf
inline float erf_(float x) {
    float z = fabs(x), t = 1.0f / (1.0f + 0.5f * z);
    float rr = t * exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f +
               t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.0f ? 1.0f - rr : rr - 1.0f;
}

kernel void gelu_fwd(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;   // kinds: x KA, y KB
    float v = LD(x, KA, i);
    ST(y, KB, i, v * (0.5f * (1.0f + erf_(v * 0.7071067811865476f))));
}

kernel void gelu_bwd(device const float* x [[buffer(0)]], device const float* dy [[buffer(1)]], device float* dx [[buffer(2)]],
                     constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;   // kinds: x KA, dy KB, dx KC
    float v = LD(x, KA, i);
    float cdf = 0.5f * (1.0f + erf_(v * 0.7071067811865476f));
    float pdf = 0.3989422804014327f * exp(-0.5f * v * v);
    ST(dx, KC, i, LD(dy, KB, i) * (cdf + v * pdf));
}

// Llama-family blocks, any kinds (the float32 expressions of backend/cpu/src/LlmOps.cpp, row sums by SIMD group).
// rms_norm_fwd: kinds x KA, w KB, y KC; inv (float32) receives each row's 1 / rms
struct RmsArgs { uint n; float eps; uint rows; uint block; };
kernel void rms_norm_fwd(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* y [[buffer(2)]],
                         device float* inv [[buffer(3)]], constant RmsArgs& a [[buffer(4)]], uint gid [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid * RPG + sg;
    if (row >= a.rows) return;
    const ulong r0 = (ulong)row * a.n;
    float ss = 0.0f;
    for (uint j = lane; j < a.n; j += 32) { const float v = LD(x, KA, r0 + j); ss += v * v; }
    const float iv = 1.0f / sqrt(simd_sum(ss) / float(a.n) + a.eps);
    for (uint j = lane; j < a.n; j += 32) ST(y, KC, r0 + j, LD(x, KA, r0 + j) * iv * LD(w, KB, j));
    if (lane == 0) inv[row] = iv;
}
// kinds: x KA, w KB, dy KC, dx KD
kernel void rms_norm_bwd_dx(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* inv [[buffer(2)]],
                            device const float* dy [[buffer(3)]], device float* dx [[buffer(4)]], constant RmsArgs& a [[buffer(5)]],
                            uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid * RPG + sg;
    if (row >= a.rows) return;
    const ulong r0 = (ulong)row * a.n;
    float dot = 0.0f;   // sum_i g_i * w_i * x_i
    for (uint j = lane; j < a.n; j += 32) dot += LD(dy, KC, r0 + j) * LD(w, KB, j) * LD(x, KA, r0 + j);
    dot = simd_sum(dot);
    const float iv = inv[row], coeff = iv * iv * iv * dot / float(a.n);
    for (uint j = lane; j < a.n; j += 32)
        ST(dx, KD, r0 + j, iv * LD(dy, KC, r0 + j) * LD(w, KB, j) - LD(x, KA, r0 + j) * coeff);
}
// partial sums of the weight's gradient over blocks of rows, in row order (kinds: x KA, dy KC)
kernel void rms_norm_bwd_w(device const float* x [[buffer(0)]], device const float* inv [[buffer(1)]], device const float* dy [[buffer(2)]],
                           device float* pw [[buffer(3)]], constant RmsArgs& a [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
    const uint j = id.x, blk = id.y;
    if (j >= a.n) return;
    const uint r0 = blk * a.block, r1 = min(a.rows, r0 + a.block);
    float sw = 0.0f;
    for (uint r = r0; r < r1; ++r) sw += LD(dy, KC, (ulong)r * a.n + j) * LD(x, KA, (ulong)r * a.n + j) * inv[r];
    pw[(ulong)blk * a.n + j] = sw;
}
// silu(gate) * up: kinds gate KA, up KB, y KC
kernel void swiglu_fwd(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]], device float* y [[buffer(2)]],
                       constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float g = LD(gate, KA, i);
    ST(y, KC, i, g / (1.0f + exp(-g)) * LD(up, KB, i));
}
// kinds: gate KA, up KB, dy KC, dgate and dup KD
kernel void swiglu_bwd(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]], device const float* dy [[buffer(2)]],
                       device float* dgate [[buffer(3)]], device float* dup [[buffer(4)]], constant uint& n [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float x = LD(gate, KA, i), s = 1.0f / (1.0f + exp(-x)), silu = x * s, g = LD(dy, KC, i);
    ST(dup, KD, i, g * silu);
    ST(dgate, KD, i, g * LD(up, KB, i) * s * (1.0f + x * (1.0f - s)));
}
// The same two kernels four elements per thread, when every operand is one 2-byte kind (KA) and n is a multiple of 4
// (the host checks): 8-byte loads and stores, and each element's arithmetic written exactly as above.
inline float4 LD4(device const float* p, uint k, ulong i) {
    const ushort4 h = ((device const ushort4*)p)[i];
    return k == 2 ? float4(bf16_f32(h.x), bf16_f32(h.y), bf16_f32(h.z), bf16_f32(h.w))
                  : float4(f16_f32(h.x), f16_f32(h.y), f16_f32(h.z), f16_f32(h.w));
}
inline void ST4(device float* p, uint k, ulong i, float4 v) {
    ((device ushort4*)p)[i] = k == 2 ? ushort4(f32_bf16(v.x), f32_bf16(v.y), f32_bf16(v.z), f32_bf16(v.w))
                                     : ushort4(f32_f16(v.x), f32_f16(v.y), f32_f16(v.z), f32_f16(v.w));
}
kernel void swiglu_fwd4(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]], device float* y [[buffer(2)]],
                        constant uint& n4 [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n4) return;
    const float4 gv = LD4(gate, KA, i), uv = LD4(up, KA, i);
    float4 r;
    for (uint q = 0; q < 4; ++q) {
        const float g = gv[q];
        r[q] = g / (1.0f + exp(-g)) * uv[q];
    }
    ST4(y, KA, i, r);
}
kernel void swiglu_bwd4(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]], device const float* dy [[buffer(2)]],
                        device float* dgate [[buffer(3)]], device float* dup [[buffer(4)]], constant uint& n4 [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= n4) return;
    const float4 xv = LD4(gate, KA, i), uv = LD4(up, KA, i), gv = LD4(dy, KA, i);
    float4 du, dg;
    for (uint q = 0; q < 4; ++q) {
        const float x = xv[q], s = 1.0f / (1.0f + exp(-x)), silu = x * s, g = gv[q];
        du[q] = g * silu;
        dg[q] = g * uv[q] * s * (1.0f + x * (1.0f - s));
    }
    ST4(dup, KA, i, du);
    ST4(dgate, KA, i, dg);
}
// rotary embedding (rotate-half) of x viewed as (outer, S, H, hd), row (o, s, h) at position pos_offset + s; one thread
// per pair (j, j + hd/2); inverse rotates back (backward). Kinds: x KA, out KB; cos and sin float32 (max_pos, hd/2).
struct RopeArgs { uint S, H, hd, pos_offset, inverse, pairs; };
kernel void rope(device const float* x [[buffer(0)]], device const float* cs [[buffer(1)]], device const float* sn [[buffer(2)]],
                 device float* out [[buffer(3)]], constant RopeArgs& a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.pairs) return;
    const uint h2 = a.hd / 2, j = i % h2, row = i / h2, s = (row / a.H) % a.S;
    const ulong base = (ulong)row * a.hd;
    const float c = cs[(a.pos_offset + s) * h2 + j], si = sn[(a.pos_offset + s) * h2 + j];
    const float xa = LD(x, KA, base + j), xb = LD(x, KA, base + j + h2);
    if (a.inverse) {
        ST(out, KB, base + j, xa * c + xb * si);
        ST(out, KB, base + j + h2, xb * c - xa * si);
    } else {
        ST(out, KB, base + j, xa * c - xb * si);
        ST(out, KB, base + j + h2, xb * c + xa * si);
    }
}

kernel void cast_to_f32(device const ushort* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                        constant uint& kind [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    y[i] = kind == 2 ? bf16_f32(x[i]) : f16_f32(x[i]);
}
kernel void cast_from_f32(device const float* x [[buffer(0)]], device ushort* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                          constant uint& kind [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    y[i] = kind == 2 ? f32_bf16(x[i]) : f32_f16(x[i]);
}

kernel void ce_fwd(device const float* x [[buffer(0)]], device const int* tg [[buffer(1)]], device float* lse [[buffer(2)]],
                   device float* loss [[buffer(3)]], constant uint& V [[buffer(4)]], constant uint& rows [[buffer(5)]],
                   uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid * RPG + sg;
    if (row >= rows) return;   // kinds: x KA (lse and loss float32)
    const ulong r0 = (ulong)row * V;
    float m = -INFINITY, s = 0.0f;
    for (uint j = lane; j < V; j += 32) online_max_sum(m, s, LD(x, KA, r0 + j));
    float M;
    const float l = log(row_max_sum(m, s, M)) + M;
    if (lane == 0) { lse[row] = l; loss[row] = l - LD(x, KA, r0 + tg[row]); }
}

// the mean of n values (the cross-entropy loss), fixed order
kernel void mean_all(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], constant uint& n [[buffer(2)]],
                     uint t [[thread_position_in_threadgroup]]) {
    threadgroup float r[TG];
    float s = 0.0f;
    for (uint i = t; i < n; i += TG) s += x[i];
    float total = tg_sum(r, s, t);
    if (t == 0) out[0] = total / float(n);
}

kernel void ce_bwd(device const float* x [[buffer(0)]], device const int* tg [[buffer(1)]], device const float* lse [[buffer(2)]],
                   device float* d [[buffer(3)]], constant uint& V [[buffer(4)]], constant float& k [[buffer(5)]],
                   constant uint& rows [[buffer(6)]], uint gid [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid * RPG + sg;
    if (row >= rows) return;   // kinds: x KA, d KB
    const ulong r0 = (ulong)row * V;
    float l = lse[row]; int target = tg[row];
    for (uint j = lane; j < V; j += 32) ST(d, KB, r0 + j, exp(LD(x, KA, r0 + j) - l) * k - (int(j) == target ? k : 0.0f));
}

// Gradient clipping to a global L2 norm. sumsq: threadgroup k sums the squares of elements [k CLIP_CHUNK, (k + 1)
// CLIP_CHUNK) of one gradient into part[base + k]; clip_coef adds up the parts (fixed order) into the norm and the scale
// factor min(1, max_norm / (norm + 1e-6)); scale_by multiplies a gradient by that factor.
constant uint CLIP_CHUNK = TG * 16;
kernel void sumsq(device const float* g [[buffer(0)]], device float* part [[buffer(1)]], constant uint& n [[buffer(2)]],
                  constant uint& base [[buffer(3)]], uint k [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float r[TG];
    uint end = min((k + 1) * CLIP_CHUNK, n);
    float s = 0.0f;
    for (uint i = k * CLIP_CHUNK + t; i < end; i += TG) s = fma(g[i], g[i], s);
    s = tg_sum(r, s, t);
    if (t == 0) part[base + k] = s;
}
kernel void clip_coef(device const float* part [[buffer(0)]], device float* out [[buffer(1)]], constant uint& n [[buffer(2)]],
                      constant float& max_norm [[buffer(3)]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float r[TG];
    float s = 0.0f;
    for (uint i = t; i < n; i += TG) s += part[i];
    float total = tg_sum(r, s, t);
    if (t == 0) { float norm = sqrt(total); out[0] = norm; out[1] = min(1.0f, max_norm / (norm + 1e-6f)); }
}
// x += alpha * y in place (x and y may be the same buffer)
kernel void axpy(device float* x [[buffer(0)]], device const float* y [[buffer(1)]], constant float& alpha [[buffer(2)]],
                 constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] = x[i] + alpha * y[i];
}
kernel void scale_by(device float* g [[buffer(0)]], device const float* c [[buffer(1)]], constant uint& n [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) g[i] = g[i] * c[1];
}
// the same two for a float16 (kind 1) or bfloat16 (kind 2) gradient: squares summed in float32, scaled and rounded back
kernel void sumsq_h(device const ushort* g [[buffer(0)]], device float* part [[buffer(1)]], constant uint& n [[buffer(2)]],
                    constant uint& base [[buffer(3)]], constant uint& kind [[buffer(4)]], uint k [[threadgroup_position_in_grid]],
                    uint t [[thread_position_in_threadgroup]]) {
    threadgroup float r[TG];
    uint end = min((k + 1) * CLIP_CHUNK, n);
    float s = 0.0f;
    for (uint i = k * CLIP_CHUNK + t; i < end; i += TG) { float x = kind == 2 ? bf16_f32(g[i]) : f16_f32(g[i]); s = fma(x, x, s); }
    s = tg_sum(r, s, t);
    if (t == 0) part[base + k] = s;
}
kernel void scale_by_h(device ushort* g [[buffer(0)]], device const float* c [[buffer(1)]], constant uint& n [[buffer(2)]],
                       constant uint& kind [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float x = (kind == 2 ? bf16_f32(g[i]) : f16_f32(g[i])) * c[1];
    g[i] = kind == 2 ? f32_bf16(x) : f32_f16(x);
}
// x += alpha * y for float16/bfloat16 x and y of one kind (Tensor::add_ on a low-precision tensor), in float32
kernel void axpy_h(device ushort* x [[buffer(0)]], device const ushort* y [[buffer(1)]], constant float& alpha [[buffer(2)]],
                   constant uint& n [[buffer(3)]], constant uint& kind [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float a = kind == 2 ? bf16_f32(x[i]) : f16_f32(x[i]), b = kind == 2 ? bf16_f32(y[i]) : f16_f32(y[i]);
    float r = fma(alpha, b, a);
    x[i] = kind == 2 ? f32_bf16(r) : f32_f16(r);
}

struct AdamArgs { uint n; float b1, omb1, b2, omb2, eps, lr_bc1, inv_bc2, decay_alpha; uint decay; };

kernel void adam(device float* p [[buffer(0)]], device const float* g [[buffer(1)]], device float* m [[buffer(2)]], device float* v [[buffer(3)]],
                 constant AdamArgs& a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    float pi = p[i];
    if (a.decay) pi = fma(a.decay_alpha, pi, pi);
    float gi = g[i];
    float mi = m[i] * a.b1 + gi * a.omb1;
    float vi = v[i] * a.b2 + (gi * gi) * a.omb2;
    float u = (mi * (1.0f / (sqrt(vi * a.inv_bc2) + a.eps))) * a.lr_bc1;
    p[i] = pi - u; m[i] = mi; v[i] = vi;
}

// adam's arithmetic for parameters, gradients and moments of kinds 0 float32 / 1 float16 / 2 bfloat16 (the CPU's
// adam_step_mixed): with a float32 master the update runs on it; otherwise mode 0 rounds the parameter to nearest,
// 1 stochastically (bfloat16, the CPU's counter-based bits for (seed, element)), 2 keeps a Kahan error term in comp.
struct AdamMixArgs { uint n; float b1, omb1, b2, omb2, eps, lr_bc1, inv_bc2, decay_alpha; uint decay, pk, gk, mk, vk, mode, has_master, seed_lo, seed_hi; };
inline float ld_k(device const uchar* b, uint k, uint i) {
    return k == 0 ? ((device const float*)b)[i] : (k == 2 ? bf16_f32(((device const ushort*)b)[i]) : f16_f32(((device const ushort*)b)[i]));
}
inline void st_k(device uchar* b, uint k, uint i, float x) {
    if (k == 0) ((device float*)b)[i] = x;
    else ((device ushort*)b)[i] = k == 2 ? f32_bf16(x) : f32_f16(x);
}
inline ulong mix64(ulong z) {
    z += 0x9e3779b97f4a7c15ul;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31);
}
inline ushort bf16_sr(float f, uint r16) {
    uint u = as_type<uint>(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return f32_bf16(f);
    uint t = u + (r16 & 0xffffu);
    if ((t & 0x7f800000u) == 0x7f800000u) return f32_bf16(f);
    return ushort(t >> 16);
}
kernel void adam_mixed(device uchar* p [[buffer(0)]], device const uchar* g [[buffer(1)]], device uchar* m [[buffer(2)]],
                       device uchar* v [[buffer(3)]], device float* master [[buffer(4)]], device uchar* comp [[buffer(5)]],
                       constant AdamMixArgs& a [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    const bool kahan = a.mode == 2 && a.has_master == 0 && a.pk != 0;
    float pi = a.has_master ? master[i] : ld_k(p, a.pk, i);
    if (kahan) pi = pi + ld_k(comp, a.pk, i);
    if (a.decay) pi = fma(a.decay_alpha, pi, pi);
    float gi = ld_k(g, a.gk, i);
    float mi = ld_k(m, a.mk, i) * a.b1 + gi * a.omb1;
    float vi = ld_k(v, a.vk, i) * a.b2 + (gi * gi) * a.omb2;
    float u = (mi * (1.0f / (sqrt(vi * a.inv_bc2) + a.eps))) * a.lr_bc1;
    float np = pi - u;
    if (a.has_master) { master[i] = np; st_k(p, a.pk, i, np); }
    else if (a.pk == 0) ((device float*)p)[i] = np;
    else if (a.mode == 1 && a.pk == 2) {
        ulong seed = (ulong(a.seed_hi) << 32) | ulong(a.seed_lo);
        ((device ushort*)p)[i] = bf16_sr(np, uint(mix64(seed ^ ulong(i)) >> 48));
    } else if (kahan) {
        st_k(p, a.pk, i, np);
        st_k(comp, a.pk, i, np - ld_k(p, a.pk, i));
    } else st_k(p, a.pk, i, np);
    st_k(m, a.mk, i, mi);
    st_k(v, a.vk, i, vi);
}

struct NdArgs { uint rank; uint op; uint shape[8]; uint sa[8]; uint sb[8]; };

// The N-d kernels run on a 3-D grid over the output: x the last axis, y the one before, z the rest flattened (only z
// is split back into indices, by division: none at all up to three axes, after the host has merged what it can).
inline uint2 nd_offsets(constant NdArgs& a, uint3 g) {
    const int r = int(a.rank);
    uint ox = 0, oy = 0;
    if (r >= 1) { ox = g.x * a.sa[r - 1]; oy = g.x * a.sb[r - 1]; }
    if (r >= 2) { ox += g.y * a.sa[r - 2]; oy += g.y * a.sb[r - 2]; }
    uint rem = g.z;
    for (int d = r - 3; d >= 0; --d) { uint c = rem % a.shape[d]; rem /= a.shape[d]; ox += c * a.sa[d]; oy += c * a.sb[d]; }
    return uint2(ox, oy);
}
inline ulong nd_out(constant NdArgs& a, uint3 g) {
    const int r = int(a.rank);
    const uint nx = r >= 1 ? a.shape[r - 1] : 1, ny = r >= 2 ? a.shape[r - 2] : 1;
    return ((ulong)g.z * ny + g.y) * nx + g.x;
}

kernel void broadcast_binary(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]], device float* out [[buffer(2)]],
                             constant NdArgs& a [[buffer(3)]], uint3 g [[thread_position_in_grid]]) {
    uint2 o = nd_offsets(a, g);   // kinds: x KA, y KB, out KC
    float u = LD(x, KA, o.x), w = LD(y, KB, o.y);
    ST(out, KC, nd_out(a, g), a.op == 0 ? u + w : (a.op == 1 ? u - w : u * w));
}

// one thread per element of the reduced output: sums its inputs in increasing input order (the CPU kernel's order)
struct ReduceArgs { uint rank; uint n_out; uint n_red; uint shape[8]; uint stride[8]; uint reduced[8]; };
kernel void reduce_to(device const float* g [[buffer(0)]], device float* out [[buffer(1)]], constant ReduceArgs& a [[buffer(2)]],
                      uint t [[thread_position_in_grid]]) {
    if (t >= a.n_out) return;
    uint rem = t, base = 0;
    for (int d = int(a.rank) - 1; d >= 0; --d) {
        if (a.reduced[d]) continue;
        uint c = rem % a.shape[d]; rem /= a.shape[d]; base += c * a.stride[d];
    }
    float acc = 0.0f;
    for (uint r = 0; r < a.n_red; ++r) {
        uint rr = r, off = base;
        for (int d = int(a.rank) - 1; d >= 0; --d) {
            if (!a.reduced[d]) continue;
            uint c = rr % a.shape[d]; rr /= a.shape[d]; off += c * a.stride[d];
        }
        acc += LD(g, KA, off);   // kinds: g KA, out KB
    }
    ST(out, KB, t, acc);
}

// out[j] = the sum over the R rows of a contiguous (R, N) g (a bias's gradient: many rows into few outputs): pass 1
// sums chunks of `rows_per` rows in parallel into part (P, N), pass 2 adds each column's P chunks in order. Fixed
// order, so the same result every run.
struct ColArgs { uint R, N, P, rows_per; };
kernel void colsum_part(device const float* g [[buffer(0)]], device float* part [[buffer(1)]], constant ColArgs& a [[buffer(2)]],
                        uint2 id [[thread_position_in_grid]]) {
    if (id.x >= a.N || id.y >= a.P) return;
    uint r0 = id.y * a.rows_per, r1 = min(r0 + a.rows_per, a.R);
    float s = 0.0f;
    for (uint i = r0; i < r1; ++i) s += LD(g, KA, (ulong)i * a.N + id.x);   // kinds: g KA (part float32)
    part[(ulong)id.y * a.N + id.x] = s;
}
kernel void colsum_final(device const float* part [[buffer(0)]], device float* out [[buffer(1)]], constant ColArgs& a [[buffer(2)]],
                         uint j [[thread_position_in_grid]]) {
    if (j >= a.N) return;
    float s = 0.0f;
    for (uint p = 0; p < a.P; ++p) s += part[(ulong)p * a.N + j];
    ST(out, KB, j, s);   // kinds: out KB
}

// out[i, :] = x[idx[i], :]
kernel void gather_rows(device const float* x [[buffer(0)]], device const int* idx [[buffer(1)]], device float* out [[buffer(2)]],
                        constant uint& D [[buffer(3)]], constant uint& n [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
    if (id.y >= n || id.x >= D) return;   // kinds: x KA, out KB
    CP(out, KB, (ulong)id.y * D + id.x, x, KA, (ulong)idx[id.y] * D + id.x);
}

// out[v, :] = sum of g[order[k], :] for k in [start[v], start[v + 1]) -- the rows that selected v, in increasing order
kernel void scatter_rows(device const float* g [[buffer(0)]], device const int* order [[buffer(1)]], device const int* start [[buffer(2)]],
                         device float* out [[buffer(3)]], constant uint& D [[buffer(4)]], constant uint& V [[buffer(5)]],
                         uint2 id [[thread_position_in_grid]]) {
    if (id.y >= V || id.x >= D) return;
    float acc = 0.0f;
    for (int k = start[id.y]; k < start[id.y + 1]; ++k) acc += LD(g, KA, (ulong)order[k] * D + id.x);   // kinds: g KA, out KB
    ST(out, KB, (ulong)id.y * D + id.x, acc);
}

kernel void strided_copy(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], constant NdArgs& a [[buffer(2)]],
                         uint3 g [[thread_position_in_grid]]) {
    CP(out, KB, nd_out(a, g), x, KA, nd_offsets(a, g).x);   // kinds: x KA, out KB
}

// C = op(A) @ op(B) in the fixed order of the CPU's fixed_gemm (backend/cpu/src/FixedGemm.cpp): every output is fma
// over k = 0, 1, ..., K - 1 from 0, rounded once per step, so it gets the same bits. A threadgroup computes a 64 x 64
// tile and each of its 256 threads a 4 x 4 block, taking A and B through threadgroup memory 16 k steps at a time.
// Rows and columns past the edge are loaded as zeros and never stored; steps past K are never taken.
struct FixedGemmArgs { uint M, N, K, ta, tb, vec; };   // vec: M, N and K are multiples of 4
constant uint FG = 64, FK = 16;
kernel void fixed_gemm(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]],
                       constant FixedGemmArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]]) {
    threadgroup float4 As[FK][FG / 4], Bs[FK][FG / 4];   // [k][row / 4] and [k][column / 4], read 4 at a time
    threadgroup float* as = (threadgroup float*)As;        // and written one float at a time
    threadgroup float* bs = (threadgroup float*)Bs;
    A += (ulong)tg.z * a.M * a.K;
    B += (ulong)tg.z * a.K * a.N;
    C += (ulong)tg.z * a.M * a.N;
    const uint m0 = tg.y * FG, n0 = tg.x * FG, tx = t % 16, ty = t / 16;
    float acc[4][4];
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (uint k0 = 0; k0 < a.K; k0 += FK) {
        for (uint e = t; e < FG * FK; e += 256) {   // reads run along memory: k for A as stored, rows for A transposed
            const uint r = a.ta ? e % FG : e / FK, kk = a.ta ? e / FG : e % FK, i = m0 + r, k = k0 + kk;
            as[kk * FG + r] = i < a.M && k < a.K ? (a.ta ? A[(ulong)k * a.M + i] : A[(ulong)i * a.K + k]) : 0.0f;
        }
        for (uint e = t; e < FG * FK; e += 256) {
            const uint c = a.tb ? e / FK : e % FG, kk = a.tb ? e % FK : e / FG, j = n0 + c, k = k0 + kk;
            bs[kk * FG + c] = j < a.N && k < a.K ? (a.tb ? B[(ulong)j * a.K + k] : B[(ulong)k * a.N + j]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint steps = min(FK, a.K - k0);
        for (uint kk = 0; kk < steps; ++kk) {
            const float4 x = As[kk][ty], y = Bs[kk][tx];
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j) acc[i][j] = fma(x[i], y[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; ++i) {
        const uint r = m0 + ty * 4 + i;
        if (r >= a.M) break;
        for (uint j = 0; j < 4; ++j) {
            const uint c = n0 + tx * 4 + j;
            if (c < a.N) C[(ulong)r * a.N + c] = acc[i][j];
        }
    }
}

// The same chains for larger products: a 128 x 128 tile per threadgroup, 8 x 8 outputs per thread (rows ty*4.. and
// 64 + ty*4.., columns likewise), so each value read from threadgroup memory feeds twice as many fma's.
constant uint FGB = 128;
kernel void fixed_gemm_128(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]],
                           constant FixedGemmArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                           uint t [[thread_index_in_threadgroup]]) {
    threadgroup float4 As[FK][FGB / 4], Bs[FK][FGB / 4];
    threadgroup float* as = (threadgroup float*)As;
    threadgroup float* bs = (threadgroup float*)Bs;
    A += (ulong)tg.z * a.M * a.K;
    B += (ulong)tg.z * a.K * a.N;
    C += (ulong)tg.z * a.M * a.N;
    const uint m0 = tg.y * FGB, n0 = tg.x * FGB, tx = t % 16, ty = t / 16;
    float4 acc[8][2];   // acc[i][h]: row i of the thread's 8, columns h * 64 + tx * 4 .. + 3
    for (uint i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = float4(0.0f);
    for (uint k0 = 0; k0 < a.K; k0 += FK) {
        if (a.vec) {   // 4 floats per load; a group of 4 is either all inside the matrix or all outside
            for (uint e = t; e < FGB * FK / 4; e += 256) {
                if (a.ta) {
                    const uint kk = e / 32, r = (e % 32) * 4, i = m0 + r, k = k0 + kk;
                    As[kk][r / 4] = i < a.M && k < a.K ? *(device const float4*)(A + (ulong)k * a.M + i) : float4(0.0f);
                } else {
                    const uint r = e / 4, kq = (e % 4) * 4, i = m0 + r, k = k0 + kq;
                    const float4 v = i < a.M && k < a.K ? *(device const float4*)(A + (ulong)i * a.K + k) : float4(0.0f);
                    for (uint q = 0; q < 4; ++q) as[(kq + q) * FGB + r] = v[q];
                }
                if (a.tb) {
                    const uint c = e / 4, kq = (e % 4) * 4, j = n0 + c, k = k0 + kq;
                    const float4 v = j < a.N && k < a.K ? *(device const float4*)(B + (ulong)j * a.K + k) : float4(0.0f);
                    for (uint q = 0; q < 4; ++q) bs[(kq + q) * FGB + c] = v[q];
                } else {
                    const uint kk = e / 32, c = (e % 32) * 4, j = n0 + c, k = k0 + kk;
                    Bs[kk][c / 4] = j < a.N && k < a.K ? *(device const float4*)(B + (ulong)k * a.N + j) : float4(0.0f);
                }
            }
        } else {
            for (uint e = t; e < FGB * FK; e += 256) {
                const uint r = a.ta ? e % FGB : e / FK, kk = a.ta ? e / FGB : e % FK, i = m0 + r, k = k0 + kk;
                as[kk * FGB + r] = i < a.M && k < a.K ? (a.ta ? A[(ulong)k * a.M + i] : A[(ulong)i * a.K + k]) : 0.0f;
            }
            for (uint e = t; e < FGB * FK; e += 256) {
                const uint c = a.tb ? e / FK : e % FGB, kk = a.tb ? e % FK : e / FGB, j = n0 + c, k = k0 + kk;
                bs[kk * FGB + c] = j < a.N && k < a.K ? (a.tb ? B[(ulong)j * a.K + k] : B[(ulong)k * a.N + j]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint steps = min(FK, a.K - k0);
        for (uint kk = 0; kk < steps; ++kk) {
            const float4 x0 = As[kk][ty], x1 = As[kk][16 + ty], y0 = Bs[kk][tx], y1 = Bs[kk][16 + tx];
            // fma on float4 is four scalar fma's: each output's chain is unchanged
#define KAN_ROW(i, xi) acc[i][0] = fma(float4(xi), y0, acc[i][0]); acc[i][1] = fma(float4(xi), y1, acc[i][1]);
            KAN_ROW(0, x0.x) KAN_ROW(1, x0.y) KAN_ROW(2, x0.z) KAN_ROW(3, x0.w)
            KAN_ROW(4, x1.x) KAN_ROW(5, x1.y) KAN_ROW(6, x1.z) KAN_ROW(7, x1.w)
#undef KAN_ROW
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 8; ++i) {
        const uint r = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
        if (r >= a.M) continue;
        for (uint h = 0; h < 2; ++h)
            for (uint j = 0; j < 4; ++j) {
                const uint c = n0 + h * 64 + tx * 4 + j;
                if (c < a.N) C[(ulong)r * a.N + c] = acc[i][h][j];
            }
    }
}

// Is the GPU's 8 x 8 matrix unit the fixed chain? Apple doesn't document how simdgroup_multiply_accumulate rounds or
// orders its sums. fixed_gemm_check runs it over k blocks in order for one 8 x 8 output, and chain_check computes the
// same output as a scalar fma chain; matrix_unit_matches_fixed_chain() compares both with the CPU's. If the unit
// matches on every GPU, a kernel built on it could be exact at MPS's speed; a first one ran at ~600 GFLOP/s.
// The check: one 8 x 8 output over K = 8 * blocks, by the matrix unit and by a scalar fma chain.
kernel void fixed_gemm_check(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]],
                             constant uint& K [[buffer(3)]]) {
    simdgroup_float8x8 c = simdgroup_float8x8(0.0f), x, y;
    for (uint k0 = 0; k0 < K; k0 += 8) {
        simdgroup_load(x, A + k0, K);
        simdgroup_load(y, B + k0 * 8, 8);
        simdgroup_multiply_accumulate(c, x, y, c);
    }
    simdgroup_store(c, C, 8);
}
kernel void chain_check(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]],
                        constant uint& K [[buffer(3)]], uint s [[thread_index_in_simdgroup]]) {
    for (uint e = s; e < 64; e += 32) {
        float acc = 0.0f;
        for (uint k = 0; k < K; ++k) acc = fma(A[(e / 8) * K + k], B[k * 8 + e % 8], acc);
        C[e] = acc;
    }
}
)MSL";

// The low-precision GEMM (stream_gemm_lp). Its own library: it needs Metal 3.1 (bfloat), and building it apart
// leaves kSource's float32 kernels compiled exactly as before.
NSString* const kLowpGemmSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;
constant uint TA [[function_constant(0)]];
constant uint TB [[function_constant(1)]];
constant uint OUTK [[function_constant(2)]];   // C's kind: 0 float32, else the operands' kind
// The epilogue (low-precision C only), the ops Linear layers follow a product with, each rounded as the separate op
// rounds it: the product rounded to C's kind; + bias[column], rounded; GELU, rounded (its input, the pre-activation,
// stored to Pre for backward when EPI_PRE); + R[row, column] (a residual), rounded. So C has the separate ops' bits.
constant bool EPI_BIAS [[function_constant(3)]];
constant bool EPI_GELU [[function_constant(4)]];
constant bool EPI_RES [[function_constant(5)]];
constant bool EPI_PRE [[function_constant(6)]];
// two more parts, for LoRA's projections: the rounded product times a constant (a.scale), rounded, as mul rounds it,
// before anything else; and a second residual R2 added after R, rounded
constant bool EPI_SCALE [[function_constant(7)]];
constant bool EPI_RES2 [[function_constant(8)]];
// an operand's elements times a.in_scale, rounded to T's kind, as they are loaded: the bits of a separate mul followed by
// the product (LoRA's backward: dv = g * scale feeds two products and needn't be written out)
constant bool LP_ASCALE [[function_constant(9)]];
constant bool LP_BSCALE [[function_constant(10)]];
// M and N are multiples of the tile and K of BK: no load, k step or store needs a bounds check
constant bool LP_ALIGNED [[function_constant(11)]];
// the rounding of kSource's f32_bf16 / f32_f16 (and the CPU's): round to nearest even
inline ushort f32_bf16(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}
inline ushort f32_f16(float f) {
    uint u = as_type<uint>(f), sign = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return ushort(sign | 0x7e00u | ((a >> 13) & 0x3ffu));
    if (a >= 0x477ff000u) return ushort(sign | 0x7c00u);
    if (a < 0x38800000u) {
        if (a < 0x33000000u) return ushort(sign);
        uint e = a >> 23, man = (a & 0x7fffffu) | 0x800000u, shift = 126 - e;
        uint h = man >> shift, rem = man & ((1u << shift) - 1u), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (h & 1u))) ++h;
        return ushort(sign | h);
    }
    uint r = a - 0x38000000u, h = r >> 13, rem = r & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return ushort(sign | h);
}
struct GArgs { uint M, N, K; float scale, in_scale; uint swz; };
constant uint BK = 16, PAD = 8;   // k per tile (16 measured fastest: 32 was 5-12 % slower, 8 much slower)
// kSource's erf_ and gelu_fwd expression, unchanged: the epilogue's GELU must round as that kernel does
inline float erf_(float x) {
    float z = fabs(x), t = 1.0f / (1.0f + 0.5f * z);
    float rr = t * exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f +
               t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.0f ? 1.0f - rr : rr - 1.0f;
}
inline float gelu_(float v) { return v * (0.5f * (1.0f + erf_(v * 0.7071067811865476f))); }   // k per tile; padding (elements) after each row of a tile in threadgroup memory
// a R x Cc tile of a matrix stored with rows of ld elements, from row r0 and column c0, into threadgroup memory (rows
// of Cc + PAD); rows from rmax and columns from cmax read as zero. 128 threads, 4 elements (8 bytes) per read: the
// host guarantees ld and cmax are multiples of 4.
template <typename T> inline float rt_(float v);
// The load is split in two so the next tile's reads are in flight while the current one is multiplied: fetch_tile
// reads into registers, store_tile writes them to threadgroup memory. sc: each element times s, rounded to T's kind
// (exact in T, so storing it back as T changes nothing), applied in store_tile so the fetch doesn't wait for its data.
// Out-of-range elements are zeros (scaled zeros under sc, which reach only outputs that are never stored).
// chk false: the tile lies inside the matrix (LP_ALIGNED), so nothing is checked
template <typename T, uint R, uint Cc>
inline void fetch_tile(thread vec<T, 4>* v, device const T* src, ulong ld, uint r0, uint c0, uint rmax, uint cmax, uint t,
                       bool chk) {
    constexpr uint PER_ROW = Cc / 4, STEPS = (R * Cc) / (4 * 128);
    #pragma unroll
    for (uint i = 0; i < STEPS; ++i) {
        const uint e = i * 128 + t, r = e / PER_ROW, c = (e % PER_ROW) * 4;
        v[i] = (!chk || (r0 + r < rmax && c0 + c < cmax)) ? *(device const vec<T, 4>*)(src + (ulong)(r0 + r) * ld + c0 + c)
                                                          : vec<T, 4>(T(0));
    }
}
template <typename T, uint R, uint Cc>
inline void store_tile(threadgroup T* dst, thread const vec<T, 4>* v, uint t, bool sc = false, float s = 1.0f) {
    constexpr uint PER_ROW = Cc / 4, STEPS = (R * Cc) / (4 * 128);
    #pragma unroll
    for (uint i = 0; i < STEPS; ++i) {
        const uint e = i * 128 + t, r = e / PER_ROW, c = (e % PER_ROW) * 4;
        vec<T, 4> x = v[i];
        if (sc) {
            #pragma unroll
            for (uint q = 0; q < 4; ++q) x[q] = T(rt_<T>(float(x[q]) * s));
        }
        *(threadgroup vec<T, 4>*)(dst + r * (Cc + PAD) + c) = x;
    }
}
// C = op(A) @ op(B), a BM x BN tile per threadgroup: 4 SIMD groups (2 x 2), each BM/2 x BN/2 of 8 x 8 fragments with
// float32 accumulators. k runs 0, 1, ..., K - 1 in order through every accumulator; steps past K are never taken
// (K is a multiple of 8), and rows and columns past the edge are zeros that reach only outputs never stored.
// v rounded to T's kind, as a float (exact), and T's bits of a float
template <typename T> inline float rt_(float v);
template <> inline float rt_<bfloat>(float v) { return as_type<float>(uint(f32_bf16(v)) << 16); }
template <> inline float rt_<half>(float v) { return float(as_type<half>(f32_f16(v))); }
#define rt(v) rt_<T>(v)
#define bits_t(v) (is_same<T, bfloat>::value ? f32_bf16(v) : f32_f16(v))
// one output's epilogue, each step rounded as the separate op rounds it; returns the bits stored
template <typename T>
inline ushort lp_epi(float x, uint col, ulong idx, constant GArgs& a, device const T* bias, device const T* R,
                     device ushort* Pre, device const T* R2) {
    if (EPI_BIAS || EPI_GELU || EPI_RES || EPI_SCALE || EPI_RES2) {
        x = rt(x);
        if (EPI_SCALE) x = rt(x * a.scale);
        if (EPI_BIAS) x = rt(x + float(bias[col]));
        if (EPI_GELU) {
            if (EPI_PRE) Pre[idx] = bits_t(x);
            x = rt(gelu_(x));
        }
        if (EPI_RES) x = rt(float(R[idx]) + x);
        if (EPI_RES2) x = rt(float(R2[idx]) + x);
    }
    return bits_t(x);
}
template <typename T, uint BM, uint BN>
kernel void gemm_lp(device const T* A [[buffer(0)]], device const T* B [[buffer(1)]], device uchar* C [[buffer(2)]],
                    constant GArgs& a [[buffer(3)]], device const T* bias [[buffer(4)]], device const T* R [[buffer(5)]],
                    device ushort* Pre [[buffer(6)]], device const T* R2 [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint FRM = BM / 16, FRN = BN / 16, SUBM = BM / 2, SUBN = BN / 2;
    constexpr uint NVA = (BM * BK) / (4 * 128), NVB = (BN * BK) / (4 * 128);
    threadgroup T As[BM * (BK + PAD)];   // [m][k], or [k][m] when TA (BK * (BM + PAD) fits)
    threadgroup T Bs[BN * (BK + PAD)];   // [k][n], or [n][k] when TB (BK * (BN + PAD) fits)
    A += (ulong)tg.z * a.M * a.K;
    B += (ulong)tg.z * a.K * a.N;
    // the grid is swizzled: 2^swz consecutive threadgroups take 2^swz row blocks of one column block, so a block of B
    // is read from memory once and reused from cache; which threadgroup computes a tile changes no output's bits
    const uint tx = tg.x >> a.swz, ty = (tg.y << a.swz) + (tg.x & ((1u << a.swz) - 1u));
    const uint m0 = ty * BM, n0 = tx * BN, sm = (sg / 2) * SUBM, sn = (sg % 2) * SUBN;
    if (m0 >= a.M) return;               // the last group's rows past M: the whole threadgroup leaves, before any barrier
    // each lane holds two neighbouring elements of each 8 x 8 fragment: row fm, columns fn and fn + 1
    const uint q = lane / 4, fm = (q & 4) + ((lane / 2) % 4), fn = (q & 2) * 2 + (lane % 2) * 2;
    simdgroup_float8x8 acc[FRM][FRN];
    #pragma unroll
    for (uint i = 0; i < FRM; ++i)
        #pragma unroll
        for (uint j = 0; j < FRN; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    vec<T, 4> ra[NVA], rb[NVB];
#define LP_FETCH(k)                                                                         \
    if (TA) fetch_tile<T, BK, BM>(ra, A, a.M, k, m0, a.K, a.M, t, !LP_ALIGNED);             \
    else    fetch_tile<T, BM, BK>(ra, A, a.K, m0, k, a.M, a.K, t, !LP_ALIGNED);             \
    if (TB) fetch_tile<T, BN, BK>(rb, B, a.K, n0, k, a.N, a.K, t, !LP_ALIGNED);             \
    else    fetch_tile<T, BK, BN>(rb, B, a.N, k, n0, a.K, a.N, t, !LP_ALIGNED);
    LP_FETCH(0)
    for (uint k0 = 0; k0 < a.K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (TA) store_tile<T, BK, BM>(As, ra, t, LP_ASCALE, a.in_scale);
        else    store_tile<T, BM, BK>(As, ra, t, LP_ASCALE, a.in_scale);
        if (TB) store_tile<T, BN, BK>(Bs, rb, t, LP_BSCALE, a.in_scale);
        else    store_tile<T, BK, BN>(Bs, rb, t, LP_BSCALE, a.in_scale);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + BK < a.K) { LP_FETCH(k0 + BK) }   // the next tile's reads overlap this tile's products
#undef LP_FETCH
        const uint ksteps = min(BK, a.K - k0);
        #pragma unroll
        for (uint kb = 0; kb < BK; kb += 8) {
            if (!LP_ALIGNED && kb >= ksteps) break;
            simdgroup_matrix<T, 8, 8> af[FRM], bf[FRN];
            #pragma unroll
            for (uint i = 0; i < FRM; ++i) {
                if (TA) simdgroup_load(af[i], As + kb * (BM + PAD) + sm + i * 8, BM + PAD, ulong2(0, 0), true);
                else    simdgroup_load(af[i], As + (sm + i * 8) * (BK + PAD) + kb, BK + PAD);
            }
            #pragma unroll
            for (uint j = 0; j < FRN; ++j) {
                if (TB) simdgroup_load(bf[j], Bs + (sn + j * 8) * (BK + PAD) + kb, BK + PAD, ulong2(0, 0), true);
                else    simdgroup_load(bf[j], Bs + kb * (BN + PAD) + sn + j * 8, BN + PAD);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < FRM; ++i)
                #pragma unroll
                for (uint j = 0; j < FRN; ++j) simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
    }
    #pragma unroll
    for (uint i = 0; i < FRM; ++i)
        #pragma unroll
        for (uint j = 0; j < FRN; ++j) {
            const auto v = acc[i][j].thread_elements();
            const uint r = m0 + sm + i * 8 + fm, c = n0 + sn + j * 8 + fn;
            if (!LP_ALIGNED && r >= a.M) continue;
            const ulong o = (ulong)tg.z * a.M * a.N + (ulong)r * a.N + c;
            if (LP_ALIGNED) {   // both outputs inside, and o even (N and c are): one store for the lane's pair
                if (OUTK == 0) *(device float2*)((device float*)C + o) = float2(v[0], v[1]);
                else *(device ushort2*)((device ushort*)C + o) = ushort2(lp_epi<T>(v[0], c, o, a, bias, R, Pre, R2),
                                                                          lp_epi<T>(v[1], c + 1, o + 1, a, bias, R, Pre, R2));
                continue;
            }
            for (uint h = 0; h < 2; ++h) {
                if (c + h >= a.N) break;
                if (OUTK == 0) ((device float*)C)[o + h] = v[h];
                else ((device ushort*)C)[o + h] = lp_epi<T>(v[h], c + h, o + h, a, bias, R, Pre, R2);
            }
        }
}
#define KAN_GEMM(T, BM, BN, NAME) template [[host_name(NAME)]] kernel void gemm_lp<T, BM, BN>(device const T*, \
    device const T*, device uchar*, constant GArgs&, device const T*, device const T*, device ushort*, device const T*, uint3, \
    uint, uint, uint);
KAN_GEMM(bfloat, 64, 64, "gemm_bf16_64")
KAN_GEMM(bfloat, 32, 32, "gemm_bf16_32")
KAN_GEMM(half, 64, 64, "gemm_f16_64")
KAN_GEMM(half, 32, 32, "gemm_f16_32")
)MSL";

// Fused attention (attention_fwd / attention_bwd): softmax(Q K^T * scale + mask) V a block of keys at a time, with a
// running row maximum and sum, so the (Tq x Tk) scores are never stored; backward recomputes them a block at a time
// from the rows' log-sum-exps (FlashAttention-2). Each SIMD group owns its rows: scores, probabilities and their
// row statistics stay in its registers, and the threadgroup shares only the tiles it loads. Compiled once per
// (dtype, head size) with macros T (float, half or bfloat), TKIND (0, 1, 2), D (the head size, a multiple of 16, at
// most 128), QF (query rows per SIMD group in the forward, 16 or 8) and BB (the block of the backward's inner loop,
// 32 or 16 rows).
NSString* const kAttnSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;
constant bool CAUSAL [[function_constant(0)]];      // key j is kept for query i only if j <= i
constant bool HAS_MASK [[function_constant(1)]];    // an additive mask, (mask_rows x Tk), row (bh * Tq + i) % mask_rows
constant uint MASK_KIND [[function_constant(2)]];   // its dtype: 0 float32, 1 float16, 2 bfloat16

constant uint NT = 128;          // threads per threadgroup in the backward: 4 SIMD groups
constant uint NTF = 32 * SGF;    // in the forward: SGF SIMD groups
constant uint KF = 32;           // keys per block in the forward
constant uint RB = 8;            // rows per SIMD group in the backward (32 per threadgroup)
constant uint SD = D + 4;        // row stride of the (rows x D) tiles in threadgroup memory
constant uint ND = D / 8;        // fragments across D

// H: query heads interleaved in each row (1 for (slices, T, D) operands); HK: key/value heads (H for ordinary
// attention; fewer for grouped-query attention, each shared by H / HK query heads); RQ, RK: the row strides of the
// query-side (q, o, dO, dQ) and key-side (k, v, dK, dV) operands. Query slice bh = (batch, head h) starts at
// (bh / H) T RQ + h D, and reads key/value head h / (H / HK): (batch, T, heads, D) operands, the projections' outputs
// as they come, are read and written in place.
struct AttnArgs { uint Tq, Tk, mask_rows; float scale; uint H, RQ, RK, HK; };
inline ulong slice_base(uint bh, uint rows, uint rs, constant AttnArgs& a) { return (ulong)(bh / a.H) * rows * rs + (ulong)(bh % a.H) * D; }
inline ulong kv_base(uint bh, constant AttnArgs& a) {
    return (ulong)(bh / a.H) * a.Tk * a.RK + (ulong)((bh % a.H) / (a.H / a.HK)) * D;
}

inline ushort f32_bf16(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}
inline ushort f32_f16(float f) {
    uint u = as_type<uint>(f), sign = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return ushort(sign | 0x7e00u | ((a >> 13) & 0x3ffu));
    if (a >= 0x477ff000u) return ushort(sign | 0x7c00u);
    if (a < 0x38800000u) {
        if (a < 0x33000000u) return ushort(sign);
        uint e = a >> 23, man = (a & 0x7fffffu) | 0x800000u, shift = 126 - e;
        uint h = man >> shift, rem = man & ((1u << shift) - 1u), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (h & 1u))) ++h;
        return ushort(sign | h);
    }
    uint r = a - 0x38000000u, h = r >> 13, rem = r & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return ushort(sign | h);
}
// float -> T, rounded to nearest even as the CPU rounds
inline T to_t(float v) {
#if TKIND == 2
    return as_type<bfloat>(f32_bf16(v));
#elif TKIND == 1
    return as_type<half>(f32_f16(v));
#else
    return v;
#endif
}
inline float mask_at(device const uchar* m, ulong i) {
    if (MASK_KIND == 0) return ((device const float*)m)[i];
    const ushort h = ((device const ushort*)m)[i];
    return MASK_KIND == 2 ? as_type<float>(uint(h) << 16) : float(as_type<half>(h));
}
inline bool kept(uint i, uint j, constant AttnArgs& a) { return i < a.Tq && j < a.Tk && !(CAUSAL && j > i); }
// the softmax's input for score s: s * scale + mask, the composition's own expression
inline float logit(float s, uint bh, uint i, uint j, device const uchar* mask, constant AttnArgs& a) {
    float z = s * a.scale;
    if (HAS_MASK) z = z + mask_at(mask, (ulong)((((ulong)bh * a.Tq + i) % a.mask_rows)) * a.Tk + j);
    return z;
}
// A lane's two elements of each 8 x 8 fragment: row frag_row, columns frag_col and frag_col + 1. A row's eight
// elements are on the four lanes that differ in bits 0 and 3, so a row's reduction is two shuffles.
inline uint frag_row(uint lane) { const uint q = lane / 4; return (q & 4) + ((lane / 2) % 4); }
inline uint frag_col(uint lane) { const uint q = lane / 4; return (q & 2) * 2 + (lane % 2) * 2; }
inline float row_max(float v) { v = max(v, simd_shuffle_xor(v, 1)); return max(v, simd_shuffle_xor(v, 8)); }
inline float row_sum(float v) { v += simd_shuffle_xor(v, 1); return v + simd_shuffle_xor(v, 8); }

// R rows of D elements (rows rs apart) from row r0 of src (rows from rmax read as zero) into a tile of row stride SD
template <uint R, uint NTH = NT>
inline void load_tile(threadgroup T* dst, device const T* src, uint r0, uint rmax, uint t, uint rs) {
    constexpr uint V = D / 4;
    for (uint e = t; e < R * V; e += NTH) {
        const uint r = e / V, c = (e % V) * 4;
        vec<T, 4> x = vec<T, 4>(T(0));
        if (r0 + r < rmax) x = *(device const vec<T, 4>*)(src + (ulong)(r0 + r) * rs + c);
        *(threadgroup vec<T, 4>*)(dst + r * SD + c) = x;
    }
}
// s (R x C, fragments) = A[rows a0..] (R x D) @ B[rows b0..]^T (C x D), both tiles of stride SD, k in order
template <uint NR, uint NC>
inline void scores(thread simdgroup_float8x8 (&s)[NR][NC], threadgroup const T* A, uint a0, threadgroup const T* B, uint b0) {
    for (uint i = 0; i < NR; ++i) for (uint j = 0; j < NC; ++j) s[i][j] = simdgroup_float8x8(0.0f);
    for (uint k = 0; k < D; k += 8) {
        simdgroup_matrix<T, 8, 8> x[NR], y[NC];
        for (uint i = 0; i < NR; ++i) simdgroup_load(x[i], A + (a0 + 8 * i) * SD + k, SD);
        for (uint j = 0; j < NC; ++j) simdgroup_load(y[j], B + (b0 + 8 * j) * SD + k, SD, ulong2(0, 0), true);
        for (uint i = 0; i < NR; ++i) for (uint j = 0; j < NC; ++j) simdgroup_multiply_accumulate(s[i][j], x[i], y[j], s[i][j]);
    }
}
// acc (R x D) += p (R x C, fragments) @ X[rows x0..] (C x D, tile of stride SD), k in order
template <uint NR, uint NC>
inline void accumulate(thread simdgroup_float8x8 (&acc)[NR][ND], thread simdgroup_matrix<T, 8, 8> (&p)[NR][NC],
                       threadgroup const T* X, uint x0) {
    for (uint k = 0; k < NC; ++k) {
        simdgroup_matrix<T, 8, 8> x[ND];
        for (uint j = 0; j < ND; ++j) simdgroup_load(x[j], X + (x0 + 8 * k) * SD + 8 * j, SD);
        for (uint i = 0; i < NR; ++i) for (uint j = 0; j < ND; ++j) simdgroup_multiply_accumulate(acc[i][j], p[i][k], x[j], acc[i][j]);
    }
}
// stores acc * mul (R x D) into dst's rows rbase.. ; rows from rmax are not stored
template <uint NR>
inline void store_acc(thread simdgroup_float8x8 (&acc)[NR][ND], device T* dst, uint rbase, uint rmax, float mul, uint lane, uint rs) {
    const uint fm = frag_row(lane), fn = frag_col(lane);
    for (uint i = 0; i < NR; ++i) {
        const uint r = rbase + 8 * i + fm;
        if (r >= rmax) continue;
        for (uint j = 0; j < ND; ++j) {
            thread auto& e = acc[i][j].thread_elements();
            dst[(ulong)r * rs + 8 * j + fn] = to_t(e[0] * mul);
            dst[(ulong)r * rs + 8 * j + fn + 1] = to_t(e[1] * mul);
        }
    }
}

kernel void attn_fwd(device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
                     device T* O [[buffer(3)]], device float* L [[buffer(4)]], device const uchar* mask [[buffer(5)]],
                     constant AttnArgs& a [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NR = QF / 8, NK = KF / 8;
    threadgroup T Qs[SGF * QF * SD], Ks[KF * SD], Vs[KF * SD];
    const uint bh = g.y, i0 = g.x * SGF * QF, r0 = sg * QF;   // this SIMD group's queries: i0 + r0 ..
    Q += slice_base(bh, a.Tq, a.RQ, a); K += kv_base(bh, a); V += kv_base(bh, a);
    load_tile<SGF * QF, NTF>(Qs, Q, i0, a.Tq, t, a.RQ);
    const uint fm = frag_row(lane), fn = frag_col(lane);
    float m[NR], l[NR];
    simdgroup_float8x8 o[NR][ND];
    for (uint i = 0; i < NR; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
        for (uint j = 0; j < ND; ++j) o[i][j] = simdgroup_float8x8(0.0f);
    }
    const uint jend = CAUSAL ? min(a.Tk, i0 + SGF * QF) : a.Tk;   // causal: the blocks past the diagonal add nothing
    for (uint j0 = 0; j0 < jend; j0 += KF) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_tile<KF, NTF>(Ks, K, j0, a.Tk, t, a.RK);
        load_tile<KF, NTF>(Vs, V, j0, a.Tk, t, a.RK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (CAUSAL && j0 > i0 + r0 + QF - 1) continue;   // none of these keys is visible to this group's queries
        simdgroup_float8x8 s[NR][NK];
        scores<NR, NK>(s, Qs, r0, Ks, 0);
        simdgroup_matrix<T, 8, 8> p[NR][NK];
        for (uint i = 0; i < NR; ++i) {   // the block's probabilities against the running maximum
            const uint row = i0 + r0 + 8 * i + fm;
            float z[NK][2], mx = -INFINITY;
            for (uint j = 0; j < NK; ++j) {
                thread auto& e = s[i][j].thread_elements();
                for (uint h = 0; h < 2; ++h) {
                    const uint col = j0 + 8 * j + fn + h;
                    z[j][h] = kept(row, col, a) ? logit(e[h], bh, row, col, mask, a) : -INFINITY;
                    mx = max(mx, z[j][h]);
                }
            }
            const float m_new = max(m[i], row_max(mx));
            const float al = m[i] == -INFINITY ? 0.0f : exp(m[i] - m_new);
            float sum = 0.0f;
            for (uint j = 0; j < NK; ++j) {
                thread auto& pe = p[i][j].thread_elements();
                for (uint h = 0; h < 2; ++h) {
                    const float pv = z[j][h] == -INFINITY ? 0.0f : exp(z[j][h] - m_new);
                    sum += pv;
                    pe[h] = to_t(pv);
                }
            }
            l[i] = l[i] * al + row_sum(sum);
            m[i] = m_new;
            for (uint j = 0; j < ND; ++j) {
                thread auto& e = o[i][j].thread_elements();
                e[0] *= al;
                e[1] *= al;
            }
        }
        accumulate<NR, NK>(o, p, Vs, 0);
    }
    for (uint i = 0; i < NR; ++i) {   // divide each row by its sum
        const float inv = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
        for (uint j = 0; j < ND; ++j) {
            thread auto& e = o[i][j].thread_elements();
            e[0] *= inv;
            e[1] *= inv;
        }
    }
    O += slice_base(bh, a.Tq, a.RQ, a);
    store_acc<NR>(o, O, i0 + r0, a.Tq, 1.0f, lane, a.RQ);
    for (uint i = 0; i < NR; ++i) {
        const uint row = i0 + r0 + 8 * i + fm;
        if ((lane & 9u) == 0 && row < a.Tq) L[(ulong)bh * a.Tq + row] = l[i] > 0.0f ? m[i] + log(l[i]) : -INFINITY;
    }
}

// Dd[row] = sum over c of dO[row, c] * O[row, c], one SIMD group per row
kernel void attn_bwd_pre(device const T* O [[buffer(0)]], device const T* dO [[buffer(1)]], device float* Dd [[buffer(2)]],
                         constant uint& rows [[buffer(3)]], constant AttnArgs& a [[buffer(4)]], uint gid [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid * 4 + sg;   // slice row / Tq, query row % Tq
    if (row >= rows) return;
    const ulong base = slice_base(row / a.Tq, a.Tq, a.RQ, a) + (ulong)(row % a.Tq) * a.RQ;
    float s = 0.0f;
    for (uint c = lane; c < D; c += 32) s += float(dO[base + c]) * float(O[base + c]);
    s = simd_sum(s);
    if (lane == 0) Dd[row] = s;
}

// dK and dV for 32 keys (RB per SIMD group) of one key/value slice, over every query head sharing it (in order) and
// every block of BB queries that can see them. The scores are computed transposed (keys x queries), so P^T and dS^T
// are in registers in the layout the products need.
kernel void attn_bwd_dkv(device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
                         device const T* dO [[buffer(3)]], device const float* L [[buffer(4)]], device const float* Dd [[buffer(5)]],
                         device const uchar* mask [[buffer(6)]], device T* dK [[buffer(7)]], device T* dV [[buffer(8)]],
                         constant AttnArgs& a [[buffer(9)]], uint2 g [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NR = RB / 8, NQ = BB / 8;
    threadgroup T Ks[4 * RB * SD], Vs[4 * RB * SD], Qs[BB * SD], dOs[BB * SD];
    threadgroup float Ls[BB], Ds[BB];
    const uint G = a.H / a.HK, kvs = g.y, j0 = g.x * 4 * RB, r0 = sg * RB;   // this SIMD group's keys: j0 + r0 ..
    const uint bh0 = (kvs / a.HK) * a.H + (kvs % a.HK) * G;   // the first query slice reading this key/value slice
    K += kv_base(bh0, a); V += kv_base(bh0, a);
    load_tile<4 * RB>(Ks, K, j0, a.Tk, t, a.RK);
    load_tile<4 * RB>(Vs, V, j0, a.Tk, t, a.RK);
    const uint fm = frag_row(lane), fn = frag_col(lane);
    simdgroup_float8x8 dk[NR][ND], dv[NR][ND];
    for (uint i = 0; i < NR; ++i) for (uint j = 0; j < ND; ++j) dk[i][j] = dv[i][j] = simdgroup_float8x8(0.0f);
    const uint istart = CAUSAL ? (j0 / BB) * BB : 0;   // causal: earlier queries don't see these keys
    for (uint gq = 0; gq < G; ++gq) {
    const uint bh = bh0 + gq;
    device const T* Qh = Q + slice_base(bh, a.Tq, a.RQ, a);
    device const T* dOh = dO + slice_base(bh, a.Tq, a.RQ, a);
    device const float* Lh = L + (ulong)bh * a.Tq;
    device const float* Ddh = Dd + (ulong)bh * a.Tq;
    for (uint i0 = istart; i0 < a.Tq; i0 += BB) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_tile<BB>(Qs, Qh, i0, a.Tq, t, a.RQ);
        load_tile<BB>(dOs, dOh, i0, a.Tq, t, a.RQ);
        if (t < BB) {
            Ls[t] = i0 + t < a.Tq ? Lh[i0 + t] : -INFINITY;
            Ds[t] = i0 + t < a.Tq ? Ddh[i0 + t] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (CAUSAL && i0 + BB - 1 < j0 + r0) continue;   // these queries all come before this group's keys
        simdgroup_float8x8 st[NR][NQ], dpt[NR][NQ];
        scores<NR, NQ>(st, Ks, r0, Qs, 0);    // S^T = K Q^T
        scores<NR, NQ>(dpt, Vs, r0, dOs, 0);  // dP^T = V dO^T
        simdgroup_matrix<T, 8, 8> pt[NR][NQ], dst[NR][NQ];
        for (uint i = 0; i < NR; ++i) {
            const uint key = j0 + r0 + 8 * i + fm;
            for (uint j = 0; j < NQ; ++j) {
                thread auto& se = st[i][j].thread_elements();
                thread auto& de = dpt[i][j].thread_elements();
                thread auto& pe = pt[i][j].thread_elements();
                thread auto& dse = dst[i][j].thread_elements();
                for (uint h = 0; h < 2; ++h) {
                    const uint c = 8 * j + fn + h, qi = i0 + c;
                    float pv = 0.0f, ds = 0.0f;
                    if (kept(qi, key, a) && Ls[c] != -INFINITY) {
                        pv = exp(logit(se[h], bh, qi, key, mask, a) - Ls[c]);
                        ds = pv * (de[h] - Ds[c]);
                    }
                    pe[h] = to_t(pv);
                    dse[h] = to_t(ds);
                }
            }
        }
        accumulate<NR, NQ>(dv, pt, dOs, 0);   // dV += P^T dO
        accumulate<NR, NQ>(dk, dst, Qs, 0);   // dK += dS^T Q
    }
    }
    dK += kv_base(bh0, a); dV += kv_base(bh0, a);
    store_acc<NR>(dk, dK, j0 + r0, a.Tk, a.scale, lane, a.RK);
    store_acc<NR>(dv, dV, j0 + r0, a.Tk, 1.0f, lane, a.RK);
}

// dQ for 32 queries (RB per SIMD group), over every block of BB keys they see
kernel void attn_bwd_dq(device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
                        device const T* dO [[buffer(3)]], device const float* L [[buffer(4)]], device const float* Dd [[buffer(5)]],
                        device const uchar* mask [[buffer(6)]], device T* dQ [[buffer(7)]], constant AttnArgs& a [[buffer(9)]],
                        uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NR = RB / 8, NK = BB / 8;
    threadgroup T Qs[4 * RB * SD], dOs[4 * RB * SD], Ks[BB * SD], Vs[BB * SD];
    const uint bh = g.y, i0 = g.x * 4 * RB, r0 = sg * RB;   // this SIMD group's queries: i0 + r0 ..
    Q += slice_base(bh, a.Tq, a.RQ, a); dO += slice_base(bh, a.Tq, a.RQ, a);
    K += kv_base(bh, a); V += kv_base(bh, a);
    load_tile<4 * RB>(Qs, Q, i0, a.Tq, t, a.RQ);
    load_tile<4 * RB>(dOs, dO, i0, a.Tq, t, a.RQ);
    const uint fm = frag_row(lane), fn = frag_col(lane);
    float lr[NR], dr[NR];
    for (uint i = 0; i < NR; ++i) {
        const uint row = i0 + r0 + 8 * i + fm;
        lr[i] = row < a.Tq ? L[(ulong)bh * a.Tq + row] : -INFINITY;
        dr[i] = row < a.Tq ? Dd[(ulong)bh * a.Tq + row] : 0.0f;
    }
    simdgroup_float8x8 dq[NR][ND];
    for (uint i = 0; i < NR; ++i) for (uint j = 0; j < ND; ++j) dq[i][j] = simdgroup_float8x8(0.0f);
    const uint jend = CAUSAL ? min(a.Tk, i0 + 4 * RB) : a.Tk;
    for (uint j0 = 0; j0 < jend; j0 += BB) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_tile<BB>(Ks, K, j0, a.Tk, t, a.RK);
        load_tile<BB>(Vs, V, j0, a.Tk, t, a.RK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (CAUSAL && j0 > i0 + r0 + RB - 1) continue;
        simdgroup_float8x8 s[NR][NK], dp[NR][NK];
        scores<NR, NK>(s, Qs, r0, Ks, 0);    // S = Q K^T
        scores<NR, NK>(dp, dOs, r0, Vs, 0);  // dP = dO V^T
        simdgroup_matrix<T, 8, 8> ds[NR][NK];
        for (uint i = 0; i < NR; ++i) {
            const uint row = i0 + r0 + 8 * i + fm;
            for (uint j = 0; j < NK; ++j) {
                thread auto& se = s[i][j].thread_elements();
                thread auto& de = dp[i][j].thread_elements();
                thread auto& dse = ds[i][j].thread_elements();
                for (uint h = 0; h < 2; ++h) {
                    const uint col = j0 + 8 * j + fn + h;
                    float v = 0.0f;
                    if (kept(row, col, a) && lr[i] != -INFINITY)
                        v = exp(logit(se[h], bh, row, col, mask, a) - lr[i]) * (de[h] - dr[i]);
                    dse[h] = to_t(v);
                }
            }
        }
        accumulate<NR, NK>(dq, ds, Ks, 0);   // dQ += dS K
    }
    dQ += slice_base(bh, a.Tq, a.RQ, a);
    store_acc<NR>(dq, dQ, i0 + r0, a.Tq, a.scale, lane, a.RQ);
}
)MSL";

struct State {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* pipes = nil;
    id<MTLLibrary> lib = nil;   // for the low-precision pipelines, built on demand (pipe())
    bool ok = false;
};

// Runs fixed_gemm_check and chain_check on the same operands, 160 times (K from 8 to 256; normal values, and values
// spread over 2^-70 to 2^20 with signed zeros and subnormal products), and also against a scalar std::fma chain on
// the CPU: true if every output agrees bit for bit.
bool mma_matches_chain(State& r) {
    std::mt19937 rng(20261104);
    std::normal_distribution<float> normal;
    std::uniform_int_distribution<int> scale(-70, 20);
    std::uniform_real_distribution<float> unit;
    for (int K : {8, 16, 64, 256})
        for (int kind = 0; kind < 2; ++kind)
            for (int rep = 0; rep < 20; ++rep) {
                std::vector<float> A(8 * K), B(K * 8), ref(64);
                for (auto* v : {&A, &B})
                    for (auto& x : *v) {
                        x = normal(rng);
                        if (kind) x = unit(rng) < 0.1f ? (v == &A ? -0.0f : 0.0f) : std::ldexp(x, scale(rng));
                    }
                for (int e = 0; e < 64; ++e) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) acc = std::fma(A[(e / 8) * K + k], B[k * 8 + e % 8], acc);
                    ref[e] = acc;
                }
                id<MTLBuffer> bA = [r.device newBufferWithBytes:A.data() length:A.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bB = [r.device newBufferWithBytes:B.data() length:B.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> out[2] = {[r.device newBufferWithLength:256 options:MTLResourceStorageModeShared],
                                        [r.device newBufferWithLength:256 options:MTLResourceStorageModeShared]};
                const uint32_t k32 = static_cast<uint32_t>(K);
                id<MTLCommandBuffer> cb = [r.queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                for (int w = 0; w < 2; ++w) {
                    [e setComputePipelineState:r.pipes[w ? @"chain_check" : @"fixed_gemm_check"]];
                    [e setBuffer:bA offset:0 atIndex:0];
                    [e setBuffer:bB offset:0 atIndex:1];
                    [e setBuffer:out[w] offset:0 atIndex:2];
                    [e setBytes:&k32 length:4 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted || std::memcmp(out[0].contents, ref.data(), 256) != 0 ||
                    std::memcmp(out[1].contents, ref.data(), 256) != 0)
                    return false;
            }
    return true;
}

State& st() {
    static State s = [] {
        State r;
        @autoreleasepool {
            r.device = MTLCreateSystemDefaultDevice();
            if (!r.device) return r;
            r.queue = [r.device newCommandQueue];
            MTLCompileOptions* opt = [MTLCompileOptions new];
            opt.fastMathEnabled = NO;   // exact-ish exp/log/sqrt, no reassociation: the CPU path is the reference
            NSError* err = nil;
            id<MTLLibrary> lib = [r.device newLibraryWithSource:kSource options:opt error:&err];
            if (!lib) {
                NSLog(@"kansai train kernels failed to compile: %@", err);
                return r;
            }
            r.lib = lib;
            r.pipes = [NSMutableDictionary new];
            for (NSString* name in @[@"softmax_fwd", @"softmax_bwd", @"layer_norm_fwd", @"layer_norm_bwd_dx", @"layer_norm_bwd_wb",
                                     @"gelu_fwd", @"gelu_bwd", @"ce_fwd", @"ce_bwd", @"adam", @"broadcast_binary", @"strided_copy", @"reduce_to", @"gather_rows", @"scatter_rows",
                                     @"mean_all", @"sumsq", @"clip_coef", @"scale_by", @"colsum_part", @"colsum_final", @"axpy", @"fixed_gemm", @"fixed_gemm_128", @"fixed_gemm_check",
                                     @"chain_check", @"cast_to_f32", @"cast_from_f32", @"sumsq_h", @"scale_by_h", @"axpy_h", @"adam_mixed",
                                     @"rms_norm_fwd", @"rms_norm_bwd_dx", @"rms_norm_bwd_w", @"swiglu_fwd", @"swiglu_bwd", @"rope"]) {
                // no constant values: the kernels' kind constants are undefined, so every kind is 0 (float32)
                id<MTLFunction> f = [lib newFunctionWithName:name constantValues:[MTLFunctionConstantValues new] error:&err];
                id<MTLComputePipelineState> p = f ? [r.device newComputePipelineStateWithFunction:f error:&err] : nil;
                if (!p) return r;
                r.pipes[name] = p;
            }
            r.ok = true;
        }
        return r;
    }();
    return s;
}

// guards the stream below and the MPS kernel cache; this state is intentionally leaked (storages, and the waits
// they trigger, may still come during static destruction)
std::mutex& g_mu = *new std::mutex;

// The stream: ops are encoded into `cur`; every kCommitEvery ops it is committed (the GPU starts on it while the CPU
// keeps encoding) and kept in `committed` until a wait collects it. Command buffers are numbered 1, 2, ... as they
// are opened; one queue runs them in that order, so "buffer n has completed" means every buffer up to n has.
constexpr int kCommitEvery = 8;
struct Stream {
    id<MTLCommandBuffer> cur = nil;
    int64_t cur_seq = 0;                      // the open buffer's number (valid while cur != nil)
    int64_t opened = 0;                       // the newest buffer's number
    std::deque<std::pair<int64_t, id<MTLCommandBuffer>>> committed;
    int ops = 0;
    std::atomic<int64_t>* completed = nullptr;   // the caller's counter: the last buffer known to have completed
};
Stream& g_stream = *new Stream;

void record_busy(double busy_s);

void mark_completed(int64_t seq) {
    std::atomic<int64_t>* c = g_stream.completed;
    if (!c) return;
    int64_t now = c->load(std::memory_order_relaxed);
    while (seq > now && !c->compare_exchange_weak(now, seq, std::memory_order_release, std::memory_order_relaxed)) {}
}

id<MTLCommandBuffer> current() {
    if (!g_stream.cur) {
        g_stream.cur = [st().queue commandBuffer];
        g_stream.cur_seq = ++g_stream.opened;
        const int64_t seq = g_stream.cur_seq;
        [g_stream.cur addCompletedHandler:^(id<MTLCommandBuffer> b) {
            record_busy(b.GPUEndTime - b.GPUStartTime);
            if (b.status == MTLCommandBufferStatusCompleted) mark_completed(seq);
        }];
    }
    return g_stream.cur;
}

void commit_current() {
    if (!g_stream.cur) return;
    [g_stream.cur commit];
    g_stream.committed.emplace_back(g_stream.cur_seq, g_stream.cur);
    g_stream.cur = nil;
    g_stream.ops = 0;
}

void after_encode(const char* name);

// The storage's own GPU buffer: created once (wrapping its memory in place) and kept in its slot, so every op on the
// same memory uses the same MTLBuffer and Metal orders them. Called while an op is being encoded into the open buffer:
// stamps that buffer's number into the storage, the last GPU use a CPU access must wait for.
id<MTLBuffer> wrap(const kan::metal::Buf& b) {
    if (b.seq) *b.seq = g_stream.cur_seq;
    if (b.slot && *b.slot) return (__bridge id<MTLBuffer>)(*b.slot);
    id<MTLBuffer> buf = [st().device newBufferWithBytesNoCopy:const_cast<void*>(b.ptr) length:b.bytes
                                                       options:MTLResourceStorageModeShared deallocator:nil];
    if (!buf) throw std::runtime_error("kan::metal: could not wrap a buffer (not page-aligned?)");
    if (b.slot) *b.slot = (__bridge_retained void*)buf;
    return buf;
}

// Encodes kernels through `fn(encoder)` into the stream as one op named `name`; returns without waiting.
template <class F>
void run(const char* name, F&& fn) {
    State& s = st();
    if (!s.ok) throw std::runtime_error("kan::metal: training kernels are not available");
    std::lock_guard<std::mutex> lock(g_mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = [current() computeCommandEncoder];
        try {
            fn(enc);
        } catch (...) {   // (a pipeline that failed to build): the encoder must still be ended
            [enc endEncoding];
            throw;
        }
        [enc endEncoding];
        after_encode(name);
    }
}

// The pipeline of kernel `name` for operands of kinds ka..kd (0 float32, 1 float16, 2 bfloat16; their meaning per
// kernel is in its comment): the float32 pipeline when every kind is 0, else one specialized on the kinds (function
// constants 10-13), built the first time it is asked for. Called while encoding, so under g_mu.
id<MTLComputePipelineState> pipe(NSString* name, int ka, int kb = 0, int kc = 0, int kd = 0, bool acc = false) {
    if (!(ka | kb | kc | kd) && !acc) return st().pipes[name];
    static auto& cache = *new std::map<std::string, id<MTLComputePipelineState>>;
    const std::string key = std::string(name.UTF8String) + ":" + std::to_string(ka) + std::to_string(kb) + std::to_string(kc) +
                            std::to_string(kd) + (acc ? "+acc" : "");
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
    const uint32_t k[4] = {static_cast<uint32_t>(ka), static_cast<uint32_t>(kb), static_cast<uint32_t>(kc), static_cast<uint32_t>(kd)};
    for (NSUInteger i = 0; i < 4; ++i) [cv setConstantValue:&k[i] type:MTLDataTypeUInt atIndex:10 + i];
    if (acc) {
        const bool on = true;
        [cv setConstantValue:&on type:MTLDataTypeBool atIndex:14];
    }
    NSError* err = nil;
    id<MTLFunction> f = [st().lib newFunctionWithName:name constantValues:cv error:&err];
    id<MTLComputePipelineState> p = f ? [st().device newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!p) throw std::runtime_error("kan::metal: could not build the low-precision pipeline " + key);
    cache[key] = p;
    return p;
}

void rows_dispatch(id<MTLComputeCommandEncoder> enc, NSString* name, int64_t rows) {
    [enc setComputePipelineState:st().pipes[name]];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// the row kernels: one SIMD group per row, 8 rows (256 threads) per threadgroup
void simd_rows_dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, int64_t rows) {
    [enc setComputePipelineState:p];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((rows + 7) / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
void simd_rows_dispatch(id<MTLComputeCommandEncoder> enc, NSString* name, int64_t rows) { simd_rows_dispatch(enc, st().pipes[name], rows); }

void elems_dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, int64_t n) {
    [enc setComputePipelineState:p];
    NSUInteger tg = std::min<NSUInteger>(256, p.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(n), 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}
void elems_dispatch(id<MTLComputeCommandEncoder> enc, NSString* name, int64_t n) { elems_dispatch(enc, st().pipes[name], n); }

struct SoftmaxArgs { uint32_t n, mask_rows; float scale; uint32_t has_scale, has_mask, rows; };
struct LnArgs { uint32_t n; float eps; uint32_t rows, block; };
struct AdamArgs { uint32_t n; float b1, omb1, b2, omb2, eps, lr_bc1, inv_bc2, decay_alpha; uint32_t decay; };
struct NdArgs { uint32_t rank, op, shape[8], sa[8], sb[8]; };

// The kernels' axes, with size-1 axes dropped and neighbours merged wherever every operand steps through both as
// one (outer stride = inner stride x inner size; the output is contiguous): a same-shape op becomes one axis and a
// bias add two, so the per-element index arithmetic (an integer divide per axis) mostly disappears.
NdArgs nd(const int64_t* shape, int64_t rank, const int64_t* sa, const int64_t* sb, int op) {
    if (rank > 8) throw std::runtime_error("kan::metal: more than 8 axes");
    int64_t sh[8], a_[8], b_[8], r = 0;
    for (int64_t d = 0; d < rank; ++d) {
        if (shape[d] == 1) continue;
        const int64_t bs = sb ? sb[d] : 0;
        if (r > 0 && a_[r - 1] == sa[d] * shape[d] && b_[r - 1] == bs * shape[d]) {   // merge into the axis before
            sh[r - 1] *= shape[d]; a_[r - 1] = sa[d]; b_[r - 1] = bs;
            continue;
        }
        sh[r] = shape[d]; a_[r] = sa[d]; b_[r] = bs; ++r;
    }
    NdArgs a{};
    a.rank = static_cast<uint32_t>(r);
    a.op = static_cast<uint32_t>(op);
    for (int64_t d = 0; d < r; ++d) {
        a.shape[d] = static_cast<uint32_t>(sh[d]);
        a.sa[d] = static_cast<uint32_t>(a_[d]);
        a.sb[d] = static_cast<uint32_t>(b_[d]);
    }
    return a;
}

// the 3-D grid of the N-d kernels (see nd_offsets): x the last axis, y the one before, z the rest
void nd_dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, const NdArgs& a) {
    const int r = static_cast<int>(a.rank);
    NSUInteger nx = r >= 1 ? a.shape[r - 1] : 1, ny = r >= 2 ? a.shape[r - 2] : 1, nz = 1;
    for (int d = 0; d < r - 2; ++d) nz *= a.shape[d];
    [enc setComputePipelineState:p];
    const NSUInteger tx = std::min<NSUInteger>(nx, 256), ty = std::max<NSUInteger>(1, std::min<NSUInteger>(ny, 256 / tx));
    [enc dispatchThreads:MTLSizeMake(nx, ny, nz) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
}
}  // namespace

namespace kan::metal {

bool train_kernels_available() { return st().ok; }

namespace {
std::mutex& g_stats_mu = *new std::mutex;
GpuStats g_stats;
// profiling mode: every op in its own command buffer, its GPU time added to its name's total (guarded by g_stats_mu)
std::atomic<bool> g_profiling{false};
auto& g_prof = *new std::map<std::string, std::pair<double, int64_t>>;
}  // namespace
}  // namespace kan::metal

namespace {
void record_busy(double busy_s) {
    std::lock_guard<std::mutex> lock(kan::metal::g_stats_mu);
    kan::metal::g_stats.busy_s += busy_s;
}

void after_encode(const char* name) {
    {
        std::lock_guard<std::mutex> lock(kan::metal::g_stats_mu);
        ++kan::metal::g_stats.calls;
    }
    if (kan::metal::g_profiling.load()) {
        [g_stream.cur addCompletedHandler:^(id<MTLCommandBuffer> b) {
            std::lock_guard<std::mutex> lock(kan::metal::g_stats_mu);
            auto& e = kan::metal::g_prof[name];
            e.first += b.GPUEndTime - b.GPUStartTime;
            ++e.second;
        }];
        commit_current();
        return;
    }
    if (++g_stream.ops >= kCommitEvery) commit_current();
}
}  // namespace

namespace kan::metal {

void install(std::atomic<int64_t>* completed) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_stream.completed = completed;
}

void wait_until(int64_t seq, void (*after)()) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (seq > g_stream.opened) seq = g_stream.opened;
    const int64_t done = g_stream.completed ? g_stream.completed->load(std::memory_order_acquire) : 0;
    if (seq <= done) {   // already complete (so committed, not open): only drop what has finished
        while (!g_stream.committed.empty() && g_stream.committed.front().first <= done) g_stream.committed.pop_front();
        if (after) after();
        return;
    }
    auto t0 = std::chrono::steady_clock::now();
    if (g_stream.cur && g_stream.cur_seq <= seq) commit_current();
    bool failed = false;
    while (!g_stream.committed.empty() && g_stream.committed.front().first <= seq) {
        auto [n, c] = g_stream.committed.front();
        [c waitUntilCompleted];
        failed |= c.status != MTLCommandBufferStatusCompleted;
        g_stream.committed.pop_front();
        if (!failed) mark_completed(n);   // the completion handler may not have run yet
    }
    {
        std::lock_guard<std::mutex> l2(g_stats_mu);
        g_stats.wall_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ++g_stats.flushes;
    }
    if (after) after();
    if (failed) throw std::runtime_error("kan::metal: a queued GPU command buffer failed");
}

int64_t encoded_seq() {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_stream.opened;
}

void release_handle(void* handle) {
    if (handle) CFRelease(handle);
}

void stream_gemm(Buf A, bool trans_a, Buf B, bool trans_b, Buf C, int64_t M, int64_t N, int64_t K, int64_t batch) {
    State& s = st();
    if (!s.ok) throw std::runtime_error("kan::metal: training kernels are not available");
    static auto& kernels = *new std::map<std::tuple<bool, bool, int64_t, int64_t, int64_t>, MPSMatrixMultiplication*>;
    std::lock_guard<std::mutex> lock(g_mu);
    @autoreleasepool {
        current();   // open the buffer first: wrapping stamps its number
        const NSUInteger ar = static_cast<NSUInteger>(trans_a ? K : M), ac = static_cast<NSUInteger>(trans_a ? M : K);
        const NSUInteger br = static_cast<NSUInteger>(trans_b ? N : K), bc = static_cast<NSUInteger>(trans_b ? K : N);
        const NSUInteger nb = static_cast<NSUInteger>(batch);
        auto desc = [&](NSUInteger r, NSUInteger c) {
            return [MPSMatrixDescriptor matrixDescriptorWithRows:r columns:c matrices:nb rowBytes:c * sizeof(float)
                                                     matrixBytes:r * c * sizeof(float) dataType:MPSDataTypeFloat32];
        };
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:wrap(A) descriptor:desc(ar, ac)];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:wrap(B) descriptor:desc(br, bc)];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:wrap(C) descriptor:desc(static_cast<NSUInteger>(M), static_cast<NSUInteger>(N))];
        auto key = std::make_tuple(trans_a, trans_b, M, N, K);
        MPSMatrixMultiplication* g = kernels[key];
        if (!g) {
            g = [[MPSMatrixMultiplication alloc] initWithDevice:s.device transposeLeft:trans_a transposeRight:trans_b
                                                     resultRows:static_cast<NSUInteger>(M) resultColumns:static_cast<NSUInteger>(N)
                                                interiorColumns:static_cast<NSUInteger>(K) alpha:1.0 beta:0.0];
            kernels[key] = g;
        }
        g.batchStart = 0;
        g.batchSize = nb;
        [g encodeToCommandBuffer:current() leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        after_encode("gemm");
    }
}

void stream_fixed_gemm(Buf A, bool trans_a, Buf B, bool trans_b, Buf C, int64_t M, int64_t N, int64_t K, int64_t batch) {
    struct { uint32_t M, N, K, ta, tb, vec; } a{static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                                                trans_a ? 1u : 0u, trans_b ? 1u : 0u, M % 4 == 0 && N % 4 == 0 && K % 4 == 0 ? 1u : 0u};
    run("fixed_gemm", [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(A) offset:0 atIndex:0];
        [e setBuffer:wrap(B) offset:0 atIndex:1];
        [e setBuffer:wrap(C) offset:0 atIndex:2];
        [e setBytes:&a length:sizeof(a) atIndex:3];
        const int64_t tile = M >= 128 && N >= 128 ? 128 : 64;   // both give the same bits
        [e setComputePipelineState:st().pipes[tile == 128 ? @"fixed_gemm_128" : @"fixed_gemm"]];
        [e dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((N + tile - 1) / tile), static_cast<NSUInteger>((M + tile - 1) / tile),
                                            static_cast<NSUInteger>(batch))
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
}

bool matrix_unit_matches_fixed_chain() {
    State& s = st();
    if (!s.ok) return false;
    std::lock_guard<std::mutex> lock(g_mu);
    static const bool same = [&] {
        @autoreleasepool {
            return mma_matches_chain(s);
        }
    }();
    return same;
}

namespace {
// stream_gemm_lp's library and pipelines, built on first use (g_lp_mu guards them)
std::mutex& g_lp_mu = *new std::mutex;
id<MTLLibrary> g_lp_lib = nil;
auto& g_lp_pipes = *new std::map<std::tuple<int, int, int, int, int, int>, id<MTLComputePipelineState>>;

// epi: the epilogue's parts, bits 1 bias, 2 GELU, 4 residual, 8 store the pre-activation, 16 scale, 32 second residual;
// and 64 / 128, A's / B's elements scaled as they're loaded
id<MTLComputePipelineState> lp_pipe(int kind, bool ta, bool tb, int outk, int tile, int epi = 0) {
    std::lock_guard<std::mutex> lock(g_lp_mu);
    if (!g_lp_lib) {
        if (@available(macOS 14.0, *)) {
            MTLCompileOptions* opt = [MTLCompileOptions new];
            opt.fastMathEnabled = NO;
            opt.languageVersion = MTLLanguageVersion3_1;
            NSError* err = nil;
            g_lp_lib = [st().device newLibraryWithSource:kLowpGemmSource options:opt error:&err];
        }
        if (!g_lp_lib) return nil;
    }
    const auto key = std::make_tuple(kind, ta ? 1 : 0, tb ? 1 : 0, outk, tile, epi);
    auto it = g_lp_pipes.find(key);
    if (it != g_lp_pipes.end()) return it->second;
    MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
    const uint32_t c[3] = {ta ? 1u : 0u, tb ? 1u : 0u, outk ? 1u : 0u};
    for (NSUInteger i = 0; i < 3; ++i) [cv setConstantValue:&c[i] type:MTLDataTypeUInt atIndex:i];
    const bool e[9] = {(epi & 1) != 0, (epi & 2) != 0, (epi & 4) != 0, (epi & 8) != 0, (epi & 16) != 0, (epi & 32) != 0,
                       (epi & 64) != 0, (epi & 128) != 0, (epi & 256) != 0};
    for (NSUInteger i = 0; i < 9; ++i) [cv setConstantValue:&e[i] type:MTLDataTypeBool atIndex:3 + i];
    NSString* name = [NSString stringWithFormat:@"gemm_%s_%d", kind == 2 ? "bf16" : "f16", tile];
    NSError* err = nil;
    id<MTLFunction> f = [g_lp_lib newFunctionWithName:name constantValues:cv error:&err];
    id<MTLComputePipelineState> p = f ? [st().device newComputePipelineStateWithFunction:f error:&err] : nil;
    g_lp_pipes[key] = p;
    return p;
}

// a 64 x 64 tile per threadgroup, or 32 x 32 when 64s would leave the GPU mostly idle (a 256 x 256 weight gradient)
int lp_tile(int64_t M, int64_t N, int64_t batch) { return ((M + 63) / 64) * ((N + 63) / 64) * batch < 64 ? 32 : 64; }

// gemm_lp's LP_ALIGNED bit (256 of the pipeline's epilogue bits): M and N multiples of the tile, K of BK (16)
int lp_aligned(int64_t M, int64_t N, int64_t K, int tile) { return M % tile == 0 && N % tile == 0 && K % 16 == 0 ? 256 : 0; }

// log2 of the row blocks one column block's threadgroups take in a row (gemm_lp's swizzle), never more rows than
// there are
uint32_t lp_swizzle(int64_t mt, int64_t nt) {
    int s = nt >= 4 ? 3 : 0;
    while (s > 0 && (int64_t{1} << s) > mt) --s;
    return static_cast<uint32_t>(s);
}

void encode_gemm_lp(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, id<MTLBuffer> A, id<MTLBuffer> B, id<MTLBuffer> C,
                    int64_t M, int64_t N, int64_t K, int64_t batch, int tile, id<MTLBuffer> bias = nil, id<MTLBuffer> res = nil,
                    id<MTLBuffer> pre = nil, id<MTLBuffer> res2 = nil, float scale = 1.0f, float in_scale = 1.0f) {
    const int64_t mt = (M + tile - 1) / tile, nt = (N + tile - 1) / tile;
    const uint32_t swz = lp_swizzle(mt, nt);
    const struct { uint32_t M, N, K; float scale, in_scale; uint32_t swz; } a{static_cast<uint32_t>(M), static_cast<uint32_t>(N),
                                                                             static_cast<uint32_t>(K), scale, in_scale, swz};
    [e setComputePipelineState:p];
    [e setBuffer:A offset:0 atIndex:0];
    [e setBuffer:B offset:0 atIndex:1];
    [e setBuffer:C offset:0 atIndex:2];
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:bias ? bias : A offset:0 atIndex:4];   // unused buffers are bound to A (never read)
    [e setBuffer:res ? res : A offset:0 atIndex:5];
    [e setBuffer:pre ? pre : C offset:0 atIndex:6];
    [e setBuffer:res2 ? res2 : A offset:0 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(nt << swz), static_cast<NSUInteger>((mt + (1 << swz) - 1) >> swz),
                                        static_cast<NSUInteger>(batch))
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

bool lp_shape_ok(bool ta, bool tb, int64_t M, int64_t N, int64_t K, int64_t batch) {
    if (M <= 0 || N <= 0 || K <= 0 || batch <= 0 || K % 8 != 0) return false;
    if ((ta && M % 4 != 0) || (!tb && N % 4 != 0)) return false;   // the contiguous dimension of A and of B
    return static_cast<double>(batch) * M * std::max(N, K) < 4.0e9 && static_cast<double>(batch) * K * N < 4.0e9;
}

uint16_t host_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
float host_bf16_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t host_f16(float f) {
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}
float host_f16_f32(uint16_t b) {
    _Float16 h;
    std::memcpy(&h, &b, 2);
    return static_cast<float>(h);
}

// Runs the kernel on test products and compares each output with a CPU fma chain over k in order from +0 (its
// float32 bits, and its bits rounded to the operands' kind): both kinds, both tiles, every transpose, float32 and
// low-precision outputs, edges, a batch, normal values, cancelling sums, exact zeros of both signs and (bfloat16)
// products far below float32's smallest subnormal, which round at every step.
bool lp_check() {
    std::mt19937 rng(20261105);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> pick(0, 9);
    struct Case { int64_t M, N, K, batch; bool ta, tb; };
    const Case cases[] = {{64, 64, 64, 1, false, false}, {72, 40, 48, 2, true, false}, {36, 100, 136, 1, false, true},
                          {128, 132, 256, 1, true, true}, {8, 8, 8, 3, false, false}, {200, 68, 72, 1, false, false},
                          {128, 256, 64, 1, false, false}, {64, 128, 48, 2, true, true}};
    for (int kind = 1; kind <= 2; ++kind)
        for (const Case& c : cases)
            for (int tile : {32, 64})
                for (int outk = 0; outk <= 1; ++outk) {
                    id<MTLComputePipelineState> p = lp_pipe(kind, c.ta, c.tb, outk, tile, lp_aligned(c.M, c.N, c.K, tile));
                    if (!p) return false;
                    const int64_t na = c.batch * c.M * c.K, nb = c.batch * c.K * c.N, nc = c.batch * c.M * c.N;
                    std::vector<uint16_t> a16(na), b16(nb);
                    std::vector<float> a32(na), b32(nb);
                    auto gen = [&](int64_t i, std::vector<uint16_t>& h, std::vector<float>& f) {
                        float v = nd(rng);
                        const int r = pick(rng);
                        if (r == 0) v = 0.0f;
                        else if (r == 1) v = -0.0f;
                        else if (r == 2 && kind == 2) v *= 0x1p-80f;   // products of two of these underflow float32
                        else if (r == 3) v = std::round(v * 8.0f);     // small integers: sums that cancel exactly
                        h[i] = kind == 2 ? host_bf16(v) : host_f16(v);
                        f[i] = kind == 2 ? host_bf16_f32(h[i]) : host_f16_f32(h[i]);
                    };
                    for (int64_t i = 0; i < na; ++i) gen(i, a16, a32);
                    for (int64_t i = 0; i < nb; ++i) gen(i, b16, b32);
                    id<MTLDevice> dev = st().device;
                    id<MTLBuffer> A = [dev newBufferWithBytes:a16.data() length:na * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> B = [dev newBufferWithBytes:b16.data() length:nb * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> C = [dev newBufferWithLength:nc * 4 options:MTLResourceStorageModeShared];
                    id<MTLCommandBuffer> cb = [st().queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    encode_gemm_lp(e, p, A, B, C, c.M, c.N, c.K, c.batch, tile);
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) return false;
                    const float* got32 = static_cast<const float*>(C.contents);
                    const uint16_t* got16 = static_cast<const uint16_t*>(C.contents);
                    for (int64_t z = 0; z < c.batch; ++z)
                        for (int64_t i = 0; i < c.M; ++i)
                            for (int64_t j = 0; j < c.N; ++j) {
                                float acc = 0.0f;
                                for (int64_t k = 0; k < c.K; ++k) {
                                    const float x = c.ta ? a32[z * c.M * c.K + k * c.M + i] : a32[z * c.M * c.K + i * c.K + k];
                                    const float y = c.tb ? b32[z * c.K * c.N + j * c.K + k] : b32[z * c.K * c.N + k * c.N + j];
                                    acc = std::fma(x, y, acc);
                                }
                                const int64_t o = z * c.M * c.N + i * c.N + j;
                                if (outk == 0 ? std::memcmp(&acc, got32 + o, 4) != 0
                                              : (kind == 2 ? host_bf16(acc) : host_f16(acc)) != got16[o])
                                    return false;
                            }
                }
    return true;
}

}  // namespace

bool low_precision_gemm_matches_chain() {
    if (!st().ok) return false;
    static const bool ok = [] {
        @autoreleasepool {
            return lp_check();
        }
    }();
    return ok;
}

bool stream_gemm_lp(Buf A, bool trans_a, Buf B, bool trans_b, Buf C, int64_t M, int64_t N, int64_t K, int64_t batch,
                    const GemmEpilogue* epi) {
    if (A.kind != B.kind || (A.kind != 1 && A.kind != 2) || (C.kind != 0 && C.kind != A.kind)) return false;
    if (!lp_shape_ok(trans_a, trans_b, M, N, K, batch) || !low_precision_gemm_matches_chain()) return false;
    int ebits = 0;
    if (epi) {
        if (C.kind == 0) return false;   // an epilogue rounds to C's low-precision kind
        if (epi->bias.ptr) ebits |= 1;
        if (epi->gelu) ebits |= 2;
        if (epi->residual.ptr) ebits |= 4;
        if (epi->pre.ptr) ebits |= 8;
        if (epi->scaled) ebits |= 16;
        if (epi->residual2.ptr) ebits |= 32;
        if (epi->scale_a) ebits |= 64;
        if (epi->scale_b) ebits |= 128;
        for (const Buf* b : {&epi->bias, &epi->residual, &epi->pre, &epi->residual2})
            if (b->ptr && b->kind != A.kind) return false;
        if (epi->pre.ptr && !epi->gelu) return false;
    }
    const int tile = lp_tile(M, N, batch);
    id<MTLComputePipelineState> p = lp_pipe(A.kind, trans_a, trans_b, C.kind, tile, ebits | lp_aligned(M, N, K, tile));
    if (!p) return false;
    run((ebits & 63) ? "gemm_lp_epilogue" : ebits ? "gemm_lp_scaled" : "gemm_lp", [&](id<MTLComputeCommandEncoder> e) {
        encode_gemm_lp(e, p, wrap(A), wrap(B), wrap(C), M, N, K, batch, tile, (ebits & 1) ? wrap(epi->bias) : nil,
                       (ebits & 4) ? wrap(epi->residual) : nil, (ebits & 8) ? wrap(epi->pre) : nil,
                       (ebits & 32) ? wrap(epi->residual2) : nil, epi ? epi->scale : 1.0f, epi ? epi->in_scale : 1.0f);
    });
    return true;
}

namespace {
// attention's libraries, one per (kind, head size), with their forward rows per SIMD group (QF) and backward block
// (BB), 0 when nothing fits; and their pipelines
struct AttnLib { id<MTLLibrary> lib = nil; int qf = 0, bb = 0; };
// SIMD groups per threadgroup in the forward, each with QF queries sharing the threadgroup's K and V tiles (8 and 16
// groups were no faster on the M4 Pro: a group's time goes to reading fragments from threadgroup memory, not to loads)
constexpr int kAttnFwdGroups = 4;
std::mutex& g_attn_mu = *new std::mutex;
auto& g_attn_libs = *new std::map<std::pair<int, int64_t>, AttnLib>;
auto& g_attn_pipes = *new std::map<std::tuple<int, int64_t, std::string, bool, bool, int>, id<MTLComputePipelineState>>;

// the largest QF (16 or 8) and BB (32 or 16) whose kernels' threadgroup memory fits: the forward holds Q (4 QF rows),
// K and V (32 each); the backward 32 rows of two operands and BB of two others (plus 2 BB floats)
void attn_sizes(int kind, int64_t d, int& qf, int& bb) {
    const size_t s = kind == 0 ? 4 : 2, row = static_cast<size_t>(d + 4) * s, limit = st().device.maxThreadgroupMemoryLength;
    qf = bb = 0;
    for (int q : {8, 16})   // 8 first: 16 rows per group ran the forward 2.6x slower (more registers per thread)
        if (!qf && (static_cast<size_t>(kAttnFwdGroups) * q + 64) * row <= limit) qf = q;
    for (int b : {32, 16})
        if (!bb && (64 + 2 * b) * row + 8 * b <= limit) bb = b;
    if (!qf || !bb) qf = bb = 0;
}

id<MTLComputePipelineState> attn_pipe(int kind, int64_t d, const char* fn, bool causal, bool has_mask, int mask_kind, int& qf_out) {
    std::lock_guard<std::mutex> lock(g_attn_mu);
    auto lk = std::make_pair(kind, d);
    auto it = g_attn_libs.find(lk);
    if (it == g_attn_libs.end()) {
        AttnLib entry;
        int qf = 0, bb = 0;
        attn_sizes(kind, d, qf, bb);
        if (qf) {
            if (@available(macOS 14.0, *)) {
                MTLCompileOptions* opt = [MTLCompileOptions new];
                opt.fastMathEnabled = NO;
                opt.languageVersion = MTLLanguageVersion3_1;
                opt.preprocessorMacros = @{@"T": kind == 2 ? @"bfloat" : kind == 1 ? @"half" : @"float", @"TKIND": @(kind),
                                           @"D": @(d), @"QF": @(qf), @"BB": @(bb), @"SGF": @(kAttnFwdGroups)};
                NSError* err = nil;
                entry.lib = [st().device newLibraryWithSource:kAttnSource options:opt error:&err];
                if (!entry.lib) NSLog(@"kansai attention kernels failed to compile: %@", err);
                else { entry.qf = qf; entry.bb = bb; }
            }
        }
        it = g_attn_libs.emplace(lk, entry).first;
    }
    qf_out = it->second.qf;
    if (!it->second.lib) return nil;
    const auto key = std::make_tuple(kind, d, std::string(fn), causal, has_mask, mask_kind);
    auto pit = g_attn_pipes.find(key);
    if (pit != g_attn_pipes.end()) return pit->second;
    MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
    const bool c0 = causal, c1 = has_mask;
    const uint32_t c2 = static_cast<uint32_t>(mask_kind);
    [cv setConstantValue:&c0 type:MTLDataTypeBool atIndex:0];
    [cv setConstantValue:&c1 type:MTLDataTypeBool atIndex:1];
    [cv setConstantValue:&c2 type:MTLDataTypeUInt atIndex:2];
    NSError* err = nil;
    id<MTLFunction> f = [it->second.lib newFunctionWithName:@(fn) constantValues:cv error:&err];
    id<MTLComputePipelineState> p = f ? [st().device newComputePipelineStateWithFunction:f error:&err] : nil;
    g_attn_pipes[key] = p;
    return p;
}

struct AttnArgsHost { uint32_t Tq, Tk, mask_rows; float scale; uint32_t H, RQ, RK, HK; };

bool attn_fits(int kind, int64_t bh, int64_t tq, int64_t tk, int64_t d) {
    if (kind < 0 || kind > 2 || d % 8 != 0 || d < 8 || d > 128 || bh < 1 || tq < 1 || tk < 1) return false;
    return static_cast<double>(bh) * std::max(tq, tk) * d < 4.0e9 && static_cast<double>(bh) * tq < 4.0e9;
}
}  // namespace

bool attention_fwd(Buf q, Buf k, Buf v, Buf o, Buf lse, Buf mask, int64_t bh, int64_t tq, int64_t tk, int64_t d, float scale,
                   bool causal, int64_t mask_rows, int64_t heads, int64_t kv_heads) {
    if (kv_heads < 1) kv_heads = heads;
    if (heads < 1 || bh % heads != 0 || heads % kv_heads != 0) return false;
    if (!st().ok || !attn_fits(q.kind, bh, tq, tk, d) || k.kind != q.kind || v.kind != q.kind || o.kind != q.kind) return false;
    const bool has_mask = mask.ptr != nullptr;
    int qf = 0;
    id<MTLComputePipelineState> p = attn_pipe(q.kind, d, "attn_fwd", causal, has_mask, has_mask ? mask.kind : 0, qf);
    if (!p) return false;
    const AttnArgsHost a{static_cast<uint32_t>(tq), static_cast<uint32_t>(tk), static_cast<uint32_t>(has_mask ? mask_rows : 1), scale,
                         static_cast<uint32_t>(heads), static_cast<uint32_t>(heads * d), static_cast<uint32_t>(kv_heads * d),
                         static_cast<uint32_t>(kv_heads)};
    run("attention_fwd", [&](id<MTLComputeCommandEncoder> e) {
        Buf bs[] = {q, k, v, o, lse, has_mask ? mask : q};
        for (int i = 0; i < 6; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        [e setBytes:&a length:sizeof(a) atIndex:6];
        [e setComputePipelineState:p];
        const int64_t rows = static_cast<int64_t>(kAttnFwdGroups) * qf;
        [e dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((tq + rows - 1) / rows), static_cast<NSUInteger>(bh), 1)
            threadsPerThreadgroup:MTLSizeMake(32 * kAttnFwdGroups, 1, 1)];
    });
    return true;
}

bool attention_bwd(Buf q, Buf k, Buf v, Buf o, Buf dout, Buf lse, Buf dd, Buf mask, Buf dq, Buf dk, Buf dv, int64_t bh, int64_t tq,
                   int64_t tk, int64_t d, float scale, bool causal, int64_t mask_rows, int64_t heads, int64_t kv_heads) {
    if (kv_heads < 1) kv_heads = heads;
    if (!st().ok || !attn_fits(q.kind, bh, tq, tk, d) || heads < 1 || bh % heads != 0 || heads % kv_heads != 0) return false;
    for (const Buf* b : {&k, &v, &o, &dout, &dq, &dk, &dv})
        if (b->kind != q.kind) return false;
    const bool has_mask = mask.ptr != nullptr;
    const int mk = has_mask ? mask.kind : 0;
    int qf = 0;
    id<MTLComputePipelineState> pre = attn_pipe(q.kind, d, "attn_bwd_pre", causal, has_mask, mk, qf);
    id<MTLComputePipelineState> pkv = attn_pipe(q.kind, d, "attn_bwd_dkv", causal, has_mask, mk, qf);
    id<MTLComputePipelineState> pq = attn_pipe(q.kind, d, "attn_bwd_dq", causal, has_mask, mk, qf);
    if (!pre || !pkv || !pq) return false;
    const AttnArgsHost a{static_cast<uint32_t>(tq), static_cast<uint32_t>(tk), static_cast<uint32_t>(has_mask ? mask_rows : 1), scale,
                         static_cast<uint32_t>(heads), static_cast<uint32_t>(heads * d), static_cast<uint32_t>(kv_heads * d),
                         static_cast<uint32_t>(kv_heads)};
    const uint32_t rows = static_cast<uint32_t>(bh * tq);
    run("attention_bwd", [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(o) offset:0 atIndex:0];
        [e setBuffer:wrap(dout) offset:0 atIndex:1];
        [e setBuffer:wrap(dd) offset:0 atIndex:2];
        [e setBytes:&rows length:sizeof(rows) atIndex:3];
        [e setBytes:&a length:sizeof(a) atIndex:4];
        [e setComputePipelineState:pre];
        [e dispatchThreadgroups:MTLSizeMake((rows + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        Buf bs[] = {q, k, v, dout, lse, dd, has_mask ? mask : q, dk, dv};
        for (int i = 0; i < 9; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        [e setBytes:&a length:sizeof(a) atIndex:9];
        [e setComputePipelineState:pkv];
        // one threadgroup per 32 keys of each key/value slice (bh / (heads / kv_heads) of them)
        [e dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((tk + 31) / 32), static_cast<NSUInteger>(bh / (heads / kv_heads)), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e setBuffer:wrap(dq) offset:0 atIndex:7];
        [e setComputePipelineState:pq];
        [e dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((tq + 31) / 32), static_cast<NSUInteger>(bh), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });
    return true;
}

GpuStats gpu_stats() {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    return g_stats;
}

void reset_gpu_stats() {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    g_stats = GpuStats{};
    g_prof.clear();
}
void set_gpu_profiling(bool on) { g_profiling.store(on); }
std::vector<std::tuple<std::string, double, int64_t>> gpu_profile() {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    std::vector<std::tuple<std::string, double, int64_t>> out;
    for (auto& [k, v] : g_prof) out.emplace_back(k, v.first, v.second);
    return out;
}

void record_gpu_call(double wall_s, double busy_s) {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    ++g_stats.calls;
    g_stats.wall_s += wall_s;
    g_stats.busy_s += busy_s;
}

void softmax_rows_fwd(Buf x, Buf out, int64_t rows, int64_t n, bool has_scale, float scale, Buf mask, int64_t mask_rows) {
    SoftmaxArgs a{static_cast<uint32_t>(n), static_cast<uint32_t>(mask_rows > 0 ? mask_rows : 1), scale, has_scale ? 1u : 0u,
                  mask.ptr ? 1u : 0u, static_cast<uint32_t>(rows)};
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(x) offset:0 atIndex:0];
        [e setBuffer:wrap(out) offset:0 atIndex:1];
        [e setBuffer:wrap(mask.ptr ? mask : x) offset:0 atIndex:2];
        [e setBytes:&a length:sizeof(a) atIndex:3];
        simd_rows_dispatch(e, pipe(@"softmax_fwd", x.kind, out.kind, mask.ptr ? mask.kind : 0), rows);
    });
}

void softmax_rows_bwd(Buf y, Buf dy, Buf dx, int64_t rows, int64_t n, bool has_scale, float scale) {
    SoftmaxArgs a{static_cast<uint32_t>(n), 1, scale, has_scale ? 1u : 0u, 0, static_cast<uint32_t>(rows)};
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(y) offset:0 atIndex:0];
        [e setBuffer:wrap(dy) offset:0 atIndex:1];
        [e setBuffer:wrap(dx) offset:0 atIndex:2];
        [e setBytes:&a length:sizeof(a) atIndex:3];
        simd_rows_dispatch(e, pipe(@"softmax_bwd", y.kind, dy.kind, dx.kind), rows);
    });
}

void layer_norm_fwd(Buf x, Buf w, Buf b, Buf out, Buf mean, Buf rstd, int64_t rows, int64_t n, float eps) {
    LnArgs a{static_cast<uint32_t>(n), eps, static_cast<uint32_t>(rows), 0};
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        Buf bs[] = {x, w, b, out, mean, rstd};
        for (int i = 0; i < 6; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        [e setBytes:&a length:sizeof(a) atIndex:6];
        simd_rows_dispatch(e, pipe(@"layer_norm_fwd", x.kind, w.kind, b.kind, out.kind), rows);
    });
}

void layer_norm_bwd(Buf x, Buf w, Buf mean, Buf rstd, Buf dy, Buf dx, Buf pw, Buf pb, int64_t rows, int64_t n, int64_t block,
                    Buf acc) {
    LnArgs a{static_cast<uint32_t>(n), 0.0f, static_cast<uint32_t>(rows), static_cast<uint32_t>(block)};
    const int64_t blocks = (rows + block - 1) / block;
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        Buf bs[] = {x, w, mean, rstd, dy, dx};
        for (int i = 0; i < 6; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        [e setBytes:&a length:sizeof(a) atIndex:6];
        [e setBuffer:wrap(acc.ptr ? acc : dx) offset:0 atIndex:7];   // (dx when there's none: never read)
        simd_rows_dispatch(e, pipe(@"layer_norm_bwd_dx", x.kind, w.kind, dy.kind, dx.kind, acc.ptr != nullptr), rows);
        if (pw.ptr) {
            Buf cs[] = {x, mean, rstd, dy, pw, pb};
            for (int i = 0; i < 6; ++i) [e setBuffer:wrap(cs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
            [e setBytes:&a length:sizeof(a) atIndex:6];
            [e setComputePipelineState:pipe(@"layer_norm_bwd_wb", x.kind, 0, dy.kind)];
            [e dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(n), static_cast<NSUInteger>(blocks), 1)
                threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, static_cast<NSUInteger>(n)), 1, 1)];
        }
    });
}

struct RmsArgsHost { uint32_t n; float eps; uint32_t rows, block; };

void rms_norm_fwd(Buf x, Buf w, Buf y, Buf inv, int64_t rows, int64_t n, float eps) {
    const RmsArgsHost a{static_cast<uint32_t>(n), eps, static_cast<uint32_t>(rows), 0};
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        Buf bs[] = {x, w, y, inv};
        for (int i = 0; i < 4; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        [e setBytes:&a length:sizeof(a) atIndex:4];
        simd_rows_dispatch(e, pipe(@"rms_norm_fwd", x.kind, w.kind, y.kind), rows);
    });
}

void rms_norm_bwd(Buf x, Buf w, Buf inv, Buf dy, Buf dx, Buf pw, int64_t rows, int64_t n, int64_t block) {
    const RmsArgsHost a{static_cast<uint32_t>(n), 0.0f, static_cast<uint32_t>(rows), static_cast<uint32_t>(block)};
    const int64_t blocks = (rows + block - 1) / block;
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        Buf bs[] = {x, w, inv, dy, dx};
        for (int i = 0; i < 5; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        [e setBytes:&a length:sizeof(a) atIndex:5];
        simd_rows_dispatch(e, pipe(@"rms_norm_bwd_dx", x.kind, w.kind, dy.kind, dx.kind), rows);
        if (pw.ptr) {
            Buf cs[] = {x, inv, dy, pw};
            for (int i = 0; i < 4; ++i) [e setBuffer:wrap(cs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
            [e setBytes:&a length:sizeof(a) atIndex:4];
            [e setComputePipelineState:pipe(@"rms_norm_bwd_w", x.kind, 0, dy.kind)];
            [e dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(n), static_cast<NSUInteger>(blocks), 1)
                threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, static_cast<NSUInteger>(n)), 1, 1)];
        }
    });
}

void swiglu_fwd(Buf gate, Buf up, Buf y, int64_t n) {
    const uint32_t un = static_cast<uint32_t>(n);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(gate) offset:0 atIndex:0];
        [e setBuffer:wrap(up) offset:0 atIndex:1];
        [e setBuffer:wrap(y) offset:0 atIndex:2];
        if (gate.kind != 0 && up.kind == gate.kind && y.kind == gate.kind && n % 4 == 0) {   // four per thread, the same bits
            const uint32_t n4 = un / 4;
            [e setBytes:&n4 length:sizeof(n4) atIndex:3];
            elems_dispatch(e, pipe(@"swiglu_fwd4", gate.kind), n / 4);
            return;
        }
        [e setBytes:&un length:sizeof(un) atIndex:3];
        elems_dispatch(e, pipe(@"swiglu_fwd", gate.kind, up.kind, y.kind), n);
    });
}

void swiglu_bwd(Buf gate, Buf up, Buf dy, Buf dgate, Buf dup, int64_t n) {
    const uint32_t un = static_cast<uint32_t>(n);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        Buf bs[] = {gate, up, dy, dgate, dup};
        for (int i = 0; i < 5; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        if (gate.kind != 0 && up.kind == gate.kind && dy.kind == gate.kind && dgate.kind == gate.kind && dup.kind == gate.kind &&
            n % 4 == 0) {   // four per thread, the same bits
            const uint32_t n4 = un / 4;
            [e setBytes:&n4 length:sizeof(n4) atIndex:5];
            elems_dispatch(e, pipe(@"swiglu_bwd4", gate.kind), n / 4);
            return;
        }
        [e setBytes:&un length:sizeof(un) atIndex:5];
        elems_dispatch(e, pipe(@"swiglu_bwd", gate.kind, up.kind, dy.kind, dgate.kind), n);
    });
}

void rope(Buf x, Buf cos, Buf sin, Buf out, int64_t rows, int64_t S, int64_t H, int64_t hd, int64_t pos_offset, bool inverse) {
    const struct { uint32_t S, H, hd, pos_offset, inverse, pairs; } a{
        static_cast<uint32_t>(S), static_cast<uint32_t>(H), static_cast<uint32_t>(hd), static_cast<uint32_t>(pos_offset),
        inverse ? 1u : 0u, static_cast<uint32_t>(rows * (hd / 2))};
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        Buf bs[] = {x, cos, sin, out};
        for (int i = 0; i < 4; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        [e setBytes:&a length:sizeof(a) atIndex:4];
        elems_dispatch(e, pipe(@"rope", x.kind, out.kind), rows * (hd / 2));
    });
}

void gelu_fwd(Buf x, Buf out, int64_t n) {
    uint32_t un = static_cast<uint32_t>(n);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(x) offset:0 atIndex:0];
        [e setBuffer:wrap(out) offset:0 atIndex:1];
        [e setBytes:&un length:sizeof(un) atIndex:2];
        elems_dispatch(e, pipe(@"gelu_fwd", x.kind, out.kind), n);
    });
}

void cast_to_f32(Buf x, Buf out, int64_t n, int kind) {
    uint32_t un = static_cast<uint32_t>(n), uk = static_cast<uint32_t>(kind);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(x) offset:0 atIndex:0];
        [e setBuffer:wrap(out) offset:0 atIndex:1];
        [e setBytes:&un length:sizeof(un) atIndex:2];
        [e setBytes:&uk length:sizeof(uk) atIndex:3];
        elems_dispatch(e, @"cast_to_f32", n);
    });
}

void cast_from_f32(Buf x, Buf out, int64_t n, int kind) {
    uint32_t un = static_cast<uint32_t>(n), uk = static_cast<uint32_t>(kind);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(x) offset:0 atIndex:0];
        [e setBuffer:wrap(out) offset:0 atIndex:1];
        [e setBytes:&un length:sizeof(un) atIndex:2];
        [e setBytes:&uk length:sizeof(uk) atIndex:3];
        elems_dispatch(e, @"cast_from_f32", n);
    });
}

void gelu_bwd(Buf x, Buf dy, Buf dx, int64_t n) {
    uint32_t un = static_cast<uint32_t>(n);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(x) offset:0 atIndex:0];
        [e setBuffer:wrap(dy) offset:0 atIndex:1];
        [e setBuffer:wrap(dx) offset:0 atIndex:2];
        [e setBytes:&un length:sizeof(un) atIndex:3];
        elems_dispatch(e, pipe(@"gelu_bwd", x.kind, dy.kind, dx.kind), n);
    });
}

void cross_entropy_fwd(Buf logits, Buf targets, Buf lse, Buf loss, Buf mean, int64_t rows, int64_t V) {
    uint32_t uv = static_cast<uint32_t>(V), ur = static_cast<uint32_t>(rows);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        Buf bs[] = {logits, targets, lse, loss};
        for (int i = 0; i < 4; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        [e setBytes:&uv length:sizeof(uv) atIndex:4];
        [e setBytes:&ur length:sizeof(ur) atIndex:5];
        simd_rows_dispatch(e, pipe(@"ce_fwd", logits.kind), rows);
        [e setBuffer:wrap(loss) offset:0 atIndex:0];
        [e setBuffer:wrap(mean) offset:0 atIndex:1];
        [e setBytes:&ur length:sizeof(ur) atIndex:2];
        rows_dispatch(e, @"mean_all", 1);
    });
}

void cross_entropy_bwd(Buf logits, Buf targets, Buf lse, float k, Buf dlogits, int64_t rows, int64_t V) {
    uint32_t uv = static_cast<uint32_t>(V), ur = static_cast<uint32_t>(rows);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        Buf bs[] = {logits, targets, lse, dlogits};
        for (int i = 0; i < 4; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        [e setBytes:&uv length:sizeof(uv) atIndex:4];
        [e setBytes:&k length:sizeof(k) atIndex:5];
        [e setBytes:&ur length:sizeof(ur) atIndex:6];
        simd_rows_dispatch(e, pipe(@"ce_bwd", logits.kind, dlogits.kind), rows);
    });
}

int64_t clip_parts(const int64_t* ns, int64_t count) {
    constexpr int64_t chunk = 256 * 16;   // CLIP_CHUNK
    int64_t parts = 0;
    for (int64_t i = 0; i < count; ++i) parts += (ns[i] + chunk - 1) / chunk;
    return parts;
}

void clip_grad_norm(const Buf* grads, const int64_t* ns, int64_t count, float max_norm, Buf parts, Buf out) {
    constexpr int64_t chunk = 256 * 16;
    const uint32_t n_parts = static_cast<uint32_t>(clip_parts(ns, count));
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:st().pipes[@"sumsq"]];
        [e setBuffer:wrap(parts) offset:0 atIndex:1];
        uint32_t base = 0;
        for (int64_t i = 0; i < count; ++i) {
            const uint32_t un = static_cast<uint32_t>(ns[i]), groups = static_cast<uint32_t>((ns[i] + chunk - 1) / chunk);
            [e setBuffer:wrap(grads[i]) offset:0 atIndex:0];
            [e setBytes:&un length:sizeof(un) atIndex:2];
            [e setBytes:&base length:sizeof(base) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            base += groups;
        }
        [e setBuffer:wrap(parts) offset:0 atIndex:0];
        [e setBuffer:wrap(out) offset:0 atIndex:1];
        [e setBytes:&n_parts length:sizeof(n_parts) atIndex:2];
        [e setBytes:&max_norm length:sizeof(max_norm) atIndex:3];
        rows_dispatch(e, @"clip_coef", 1);
        for (int64_t i = 0; i < count; ++i) {
            const uint32_t un = static_cast<uint32_t>(ns[i]);
            [e setBuffer:wrap(grads[i]) offset:0 atIndex:0];
            [e setBuffer:wrap(out) offset:0 atIndex:1];
            [e setBytes:&un length:sizeof(un) atIndex:2];
            elems_dispatch(e, @"scale_by", ns[i]);
        }
    });
}

void clip_grad_norm_kinds(const Buf* grads, const int* kinds, const int64_t* ns, int64_t count, float max_norm, Buf parts, Buf out) {
    constexpr int64_t chunk = 256 * 16;
    const uint32_t n_parts = static_cast<uint32_t>(clip_parts(ns, count));
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        uint32_t base = 0;
        for (int64_t i = 0; i < count; ++i) {
            const uint32_t un = static_cast<uint32_t>(ns[i]), groups = static_cast<uint32_t>((ns[i] + chunk - 1) / chunk);
            const uint32_t uk = static_cast<uint32_t>(kinds[i]);
            [e setComputePipelineState:st().pipes[kinds[i] == 0 ? @"sumsq" : @"sumsq_h"]];
            [e setBuffer:wrap(grads[i]) offset:0 atIndex:0];
            [e setBuffer:wrap(parts) offset:0 atIndex:1];
            [e setBytes:&un length:sizeof(un) atIndex:2];
            [e setBytes:&base length:sizeof(base) atIndex:3];
            if (kinds[i]) [e setBytes:&uk length:sizeof(uk) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            base += groups;
        }
        [e setBuffer:wrap(parts) offset:0 atIndex:0];
        [e setBuffer:wrap(out) offset:0 atIndex:1];
        [e setBytes:&n_parts length:sizeof(n_parts) atIndex:2];
        [e setBytes:&max_norm length:sizeof(max_norm) atIndex:3];
        rows_dispatch(e, @"clip_coef", 1);
        for (int64_t i = 0; i < count; ++i) {
            const uint32_t un = static_cast<uint32_t>(ns[i]), uk = static_cast<uint32_t>(kinds[i]);
            [e setBuffer:wrap(grads[i]) offset:0 atIndex:0];
            [e setBuffer:wrap(out) offset:0 atIndex:1];
            [e setBytes:&un length:sizeof(un) atIndex:2];
            if (kinds[i]) [e setBytes:&uk length:sizeof(uk) atIndex:3];
            elems_dispatch(e, kinds[i] == 0 ? @"scale_by" : @"scale_by_h", ns[i]);
        }
    });
}

void axpy_h(Buf x, Buf y, float alpha, int64_t n, int kind) {
    uint32_t un = static_cast<uint32_t>(n), uk = static_cast<uint32_t>(kind);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(x) offset:0 atIndex:0];
        [e setBuffer:wrap(y) offset:0 atIndex:1];
        [e setBytes:&alpha length:sizeof(alpha) atIndex:2];
        [e setBytes:&un length:sizeof(un) atIndex:3];
        [e setBytes:&uk length:sizeof(uk) atIndex:4];
        elems_dispatch(e, @"axpy_h", n);
    });
}

void adam_mixed(Buf p, int pk, Buf g, int gk, Buf m, int mk, Buf v, int vk, const Buf* master, const Buf* comp, int64_t n,
                float b1, float one_minus_b1, float b2, float one_minus_b2, float eps, float lr_over_bc1, float inv_bc2,
                bool decay, float decay_alpha, int mode, uint64_t seed) {
    struct { uint32_t n; float b1, omb1, b2, omb2, eps, lr_bc1, inv_bc2, decay_alpha; uint32_t decay, pk, gk, mk, vk, mode, has_master, seed_lo, seed_hi; } a{
        static_cast<uint32_t>(n), b1, one_minus_b1, b2, one_minus_b2, eps, lr_over_bc1, inv_bc2, decay_alpha, decay ? 1u : 0u,
        static_cast<uint32_t>(pk), static_cast<uint32_t>(gk), static_cast<uint32_t>(mk), static_cast<uint32_t>(vk),
        static_cast<uint32_t>(mode), master ? 1u : 0u, static_cast<uint32_t>(seed & 0xffffffffu), static_cast<uint32_t>(seed >> 32)};
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        Buf bs[] = {p, g, m, v, master ? *master : p, comp ? *comp : p};   // unused slots get p (never read)
        for (int i = 0; i < 6; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        [e setBytes:&a length:sizeof(a) atIndex:6];
        elems_dispatch(e, @"adam_mixed", n);
    });
}

void adam_step(Buf p, Buf g, Buf m, Buf v, int64_t n, float b1, float one_minus_b1, float b2, float one_minus_b2, float eps,
               float lr_over_bc1, float inv_bc2, bool decay, float decay_alpha) {
    AdamArgs a{static_cast<uint32_t>(n), b1, one_minus_b1, b2, one_minus_b2, eps, lr_over_bc1, inv_bc2, decay_alpha, decay ? 1u : 0u};
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        Buf bs[] = {p, g, m, v};
        for (int i = 0; i < 4; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        [e setBytes:&a length:sizeof(a) atIndex:4];
        elems_dispatch(e, @"adam", n);
    });
}

void broadcast_binary(Buf a, const int64_t* a_strides, Buf b, const int64_t* b_strides, Buf out, const int64_t* shape,
                      int64_t rank, int op) {
    NdArgs args = nd(shape, rank, a_strides, b_strides, op);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(a) offset:0 atIndex:0];
        [e setBuffer:wrap(b) offset:0 atIndex:1];
        [e setBuffer:wrap(out) offset:0 atIndex:2];
        [e setBytes:&args length:sizeof(args) atIndex:3];
        nd_dispatch(e, pipe(@"broadcast_binary", a.kind, b.kind, out.kind), args);
    });
}

void reduce_to(Buf g, const int64_t* shape, const int64_t* strides, const bool* reduced, int64_t rank, Buf out) {
    if (rank > 8) throw std::runtime_error("kan::metal: more than 8 axes");
    struct { uint32_t rank, n_out, n_red, shape[8], stride[8], reduced[8]; } a{};
    a.rank = static_cast<uint32_t>(rank);
    int64_t n_out = 1, n_red = 1;
    for (int64_t d = 0; d < rank; ++d) {
        a.shape[d] = static_cast<uint32_t>(shape[d]); a.stride[d] = static_cast<uint32_t>(strides[d]); a.reduced[d] = reduced[d];
        (reduced[d] ? n_red : n_out) *= shape[d];
    }
    a.n_out = static_cast<uint32_t>(n_out); a.n_red = static_cast<uint32_t>(n_red);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(g) offset:0 atIndex:0];
        [e setBuffer:wrap(out) offset:0 atIndex:1];
        [e setBytes:&a length:sizeof(a) atIndex:2];
        elems_dispatch(e, pipe(@"reduce_to", g.kind, out.kind), n_out);
    });
}

void axpy(Buf x, Buf y, float alpha, int64_t n) {
    uint32_t un = static_cast<uint32_t>(n);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(x) offset:0 atIndex:0];
        [e setBuffer:wrap(y) offset:0 atIndex:1];
        [e setBytes:&alpha length:sizeof(alpha) atIndex:2];
        [e setBytes:&un length:sizeof(un) atIndex:3];
        elems_dispatch(e, @"axpy", n);
    });
}

void column_sums(Buf g, Buf part, Buf out, int64_t R, int64_t N, int64_t P, int64_t rows_per) {
    struct { uint32_t R, N, P, rows_per; } a{static_cast<uint32_t>(R), static_cast<uint32_t>(N), static_cast<uint32_t>(P),
                                              static_cast<uint32_t>(rows_per)};
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:pipe(@"colsum_part", g.kind)];
        [e setBuffer:wrap(g) offset:0 atIndex:0];
        [e setBuffer:wrap(part) offset:0 atIndex:1];
        [e setBytes:&a length:sizeof(a) atIndex:2];
        [e dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(N), static_cast<NSUInteger>(P), 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256, static_cast<NSUInteger>(N)), 1, 1)];
        [e setBuffer:wrap(part) offset:0 atIndex:0];
        [e setBuffer:wrap(out) offset:0 atIndex:1];
        [e setBytes:&a length:sizeof(a) atIndex:2];
        elems_dispatch(e, pipe(@"colsum_final", 0, out.kind), N);
    });
}

void gather_rows(Buf x, Buf idx, Buf out, int64_t n, int64_t D) {
    uint32_t ud = static_cast<uint32_t>(D), un = static_cast<uint32_t>(n);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(x) offset:0 atIndex:0];
        [e setBuffer:wrap(idx) offset:0 atIndex:1];
        [e setBuffer:wrap(out) offset:0 atIndex:2];
        [e setBytes:&ud length:sizeof(ud) atIndex:3];
        [e setBytes:&un length:sizeof(un) atIndex:4];
        [e setComputePipelineState:pipe(@"gather_rows", x.kind, out.kind)];
        [e dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(D), static_cast<NSUInteger>(n), 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(128, static_cast<NSUInteger>(D)), 1, 1)];
    });
}

void scatter_rows(Buf g, Buf order, Buf start, Buf out, int64_t V, int64_t D) {
    uint32_t ud = static_cast<uint32_t>(D), uv = static_cast<uint32_t>(V);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        Buf bs[] = {g, order, start, out};
        for (int i = 0; i < 4; ++i) [e setBuffer:wrap(bs[i]) offset:0 atIndex:static_cast<NSUInteger>(i)];
        [e setBytes:&ud length:sizeof(ud) atIndex:4];
        [e setBytes:&uv length:sizeof(uv) atIndex:5];
        [e setComputePipelineState:pipe(@"scatter_rows", g.kind, out.kind)];
        [e dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(D), static_cast<NSUInteger>(V), 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(128, static_cast<NSUInteger>(D)), 1, 1)];
    });
}

void strided_copy(Buf x, const int64_t* x_strides, Buf out, const int64_t* shape, int64_t rank) {
    NdArgs args = nd(shape, rank, x_strides, nullptr, 0);
    run(__func__, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:wrap(x) offset:0 atIndex:0];
        [e setBuffer:wrap(out) offset:0 atIndex:1];
        [e setBytes:&args length:sizeof(args) atIndex:2];
        nd_dispatch(e, pipe(@"strided_copy", x.kind, out.kind), args);
    });
}

}  // namespace kan::metal
