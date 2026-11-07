#include "kansai/backend/cpu/Cast.hpp"
#include "kansai/backend/cpu/Parallel.hpp"
#include <algorithm>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace kan::cpu {

namespace {

// Largest finite positive code of each fp8 format, and the decode tables.
struct Fp8Tables {
    float e4m3[256];
    float e5m2[256];
    // value of each FINITE POSITIVE code, ascending (code order == value order)
    float e4m3_pos[127];   // codes 0x00..0x7E (0x7F is NaN)
    float e5m2_pos[124];   // codes 0x00..0x7B (0x7C is inf, 0x7D..0x7F NaN)

    Fp8Tables() {
        for (int c = 0; c < 256; ++c) {
            // E4M3FN: bias 7, 3 mantissa bits, exponent 15 with mantissa 7 = NaN, no infinity
            int s = c >> 7, e = (c >> 3) & 0xF, m = c & 7;
            float v;
            if (e == 0xF && m == 7) {
                v = std::numeric_limits<float>::quiet_NaN();
            } else if (e == 0) {
                v = std::ldexp(static_cast<float>(m), -9);          // m/8 * 2^-6
            } else {
                v = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
            }
            e4m3[c] = s ? -v : v;

            // E5M2: bias 15, 2 mantissa bits, IEEE-style inf/nan
            int e2 = (c >> 2) & 0x1F, m2 = c & 3;
            float w;
            if (e2 == 0x1F) {
                w = (m2 == 0) ? std::numeric_limits<float>::infinity()
                              : std::numeric_limits<float>::quiet_NaN();
            } else if (e2 == 0) {
                w = std::ldexp(static_cast<float>(m2), -16);        // m/4 * 2^-14
            } else {
                w = std::ldexp(1.0f + static_cast<float>(m2) / 4.0f, e2 - 15);
            }
            e5m2[c] = s ? -w : w;
        }
        for (int c = 0; c < 127; ++c) e4m3_pos[c] = e4m3[c];
        for (int c = 0; c < 124; ++c) e5m2_pos[c] = e5m2[c];
    }
};

const Fp8Tables& tables() {
    static const Fp8Tables t;
    return t;
}

uint8_t encode_fp8_positive(float ax, const float* pos, int ncodes) {
    // pos[0..ncodes-1] ascending; returns the code of the nearest value, ties to even.
    if (ax >= pos[ncodes - 1]) return static_cast<uint8_t>(ncodes - 1);  // saturate
    int lo = 0, hi = ncodes - 1;  // invariant: pos[lo] <= ax < pos[hi]
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (pos[mid] <= ax) lo = mid; else hi = mid;
    }
    if (ax == pos[lo]) return static_cast<uint8_t>(lo);
    float midpoint = 0.5f * (pos[lo] + pos[hi]);   // exact: both are short dyadic rationals
    if (ax < midpoint) return static_cast<uint8_t>(lo);
    if (ax > midpoint) return static_cast<uint8_t>(hi);
    return static_cast<uint8_t>((lo & 1) == 0 ? lo : hi);
}

}  // namespace

float fp8_to_f32(uint8_t code, Elem fmt) {
    return fmt == Elem::E4M3 ? tables().e4m3[code] : tables().e5m2[code];
}

uint8_t f32_to_fp8(float f, Elem fmt) {
    const Fp8Tables& t = tables();
    uint8_t sign = std::signbit(f) ? 0x80 : 0x00;
    if (std::isnan(f)) return fmt == Elem::E4M3 ? static_cast<uint8_t>(sign | 0x7F)
                                                : static_cast<uint8_t>(sign | 0x7E);
    float ax = std::fabs(f);
    if (fmt == Elem::E4M3) {
        return static_cast<uint8_t>(sign | encode_fp8_positive(ax, t.e4m3_pos, 127));
    }
    if (std::isinf(f)) return static_cast<uint8_t>(sign | 0x7C);
    return static_cast<uint8_t>(sign | encode_fp8_positive(ax, t.e5m2_pos, 124));
}

namespace {

constexpr int64_t kChunk = 1024;

// Load n elements of `type` starting at element offset `off` into doubles.
void load_double(const void* src, Elem type, int64_t off, int64_t n, double* out) {
    switch (type) {
        case Elem::F32: { auto p = static_cast<const float*>(src) + off; for (int64_t i = 0; i < n; ++i) out[i] = p[i]; break; }
        case Elem::F64: { auto p = static_cast<const double*>(src) + off; for (int64_t i = 0; i < n; ++i) out[i] = p[i]; break; }
        case Elem::F16: { auto p = static_cast<const uint16_t*>(src) + off; for (int64_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]); break; }
        case Elem::BF16: { auto p = static_cast<const uint16_t*>(src) + off; for (int64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]); break; }
        case Elem::E4M3: { auto p = static_cast<const uint8_t*>(src) + off; for (int64_t i = 0; i < n; ++i) out[i] = fp8_to_f32(p[i], Elem::E4M3); break; }
        case Elem::E5M2: { auto p = static_cast<const uint8_t*>(src) + off; for (int64_t i = 0; i < n; ++i) out[i] = fp8_to_f32(p[i], Elem::E5M2); break; }
        case Elem::I8: { auto p = static_cast<const int8_t*>(src) + off; for (int64_t i = 0; i < n; ++i) out[i] = p[i]; break; }
        case Elem::U8: { auto p = static_cast<const uint8_t*>(src) + off; for (int64_t i = 0; i < n; ++i) out[i] = p[i]; break; }
        case Elem::I32: { auto p = static_cast<const int32_t*>(src) + off; for (int64_t i = 0; i < n; ++i) out[i] = p[i]; break; }
        case Elem::I64: { auto p = static_cast<const int64_t*>(src) + off; for (int64_t i = 0; i < n; ++i) out[i] = static_cast<double>(p[i]); break; }
    }
}

template <typename Int>
inline Int saturating_trunc(double d) {
    if (std::isnan(d)) return 0;
    constexpr double lo = static_cast<double>(std::numeric_limits<Int>::min());
    constexpr double hi = static_cast<double>(std::numeric_limits<Int>::max());
    if (d <= lo) return std::numeric_limits<Int>::min();
    if (d >= hi) return std::numeric_limits<Int>::max();
    return static_cast<Int>(d);   // C++ conversion truncates toward zero
}

void store_double(const double* in, Elem type, void* dst, int64_t off, int64_t n) {
    switch (type) {
        case Elem::F32: { auto p = static_cast<float*>(dst) + off; for (int64_t i = 0; i < n; ++i) p[i] = static_cast<float>(in[i]); break; }
        case Elem::F64: { auto p = static_cast<double*>(dst) + off; for (int64_t i = 0; i < n; ++i) p[i] = in[i]; break; }
        case Elem::F16: { auto p = static_cast<uint16_t*>(dst) + off; for (int64_t i = 0; i < n; ++i) p[i] = f32_to_f16(static_cast<float>(in[i])); break; }
        case Elem::BF16: { auto p = static_cast<uint16_t*>(dst) + off; for (int64_t i = 0; i < n; ++i) p[i] = f32_to_bf16(static_cast<float>(in[i])); break; }
        case Elem::E4M3: { auto p = static_cast<uint8_t*>(dst) + off; for (int64_t i = 0; i < n; ++i) p[i] = f32_to_fp8(static_cast<float>(in[i]), Elem::E4M3); break; }
        case Elem::E5M2: { auto p = static_cast<uint8_t*>(dst) + off; for (int64_t i = 0; i < n; ++i) p[i] = f32_to_fp8(static_cast<float>(in[i]), Elem::E5M2); break; }
        case Elem::I8: { auto p = static_cast<int8_t*>(dst) + off; for (int64_t i = 0; i < n; ++i) p[i] = saturating_trunc<int8_t>(in[i]); break; }
        case Elem::U8: { auto p = static_cast<uint8_t*>(dst) + off; for (int64_t i = 0; i < n; ++i) p[i] = saturating_trunc<uint8_t>(in[i]); break; }
        case Elem::I32: { auto p = static_cast<int32_t*>(dst) + off; for (int64_t i = 0; i < n; ++i) p[i] = saturating_trunc<int32_t>(in[i]); break; }
        case Elem::I64: { auto p = static_cast<int64_t*>(dst) + off; for (int64_t i = 0; i < n; ++i) p[i] = saturating_trunc<int64_t>(in[i]); break; }
    }
}

}  // namespace

void cast(const void* src, Elem st, void* dst, Elem dt, int64_t n) {
    if (n <= 0) return;
    // Large conversions between float32 and the 16-bit floats (the activations of a bfloat16 model, every op) run
    // across threads in chunks; each element's conversion is the same either way.
    constexpr int64_t kPar = int64_t{1} << 16, kChunk = int64_t{1} << 15;
    const bool f16ish = (st == Elem::F32 && (dt == Elem::F16 || dt == Elem::BF16)) ||
                        (dt == Elem::F32 && (st == Elem::F16 || st == Elem::BF16));
    if (f16ish && n >= kPar) {
        const int64_t ss = elem_size(st), ds = elem_size(dt);
        parallel_for((n + kChunk - 1) / kChunk, [&](int64_t c) {
            const int64_t a = c * kChunk, m = std::min(kChunk, n - a);
            cast_serial(static_cast<const char*>(src) + a * ss, st, static_cast<char*>(dst) + a * ds, dt, m);
        });
        return;
    }
    cast_serial(src, st, dst, dt, n);
}

void cast_serial(const void* src, Elem st, void* dst, Elem dt, int64_t n) {
    if (n <= 0) return;
    if (st == dt) {
        std::memcpy(dst, src, static_cast<size_t>(n * elem_size(st)));
        return;
    }

    // Fast paths: the conversions that dominate real use (weights in
    // half/bfloat16 <-> the float32 the compute kernels run in).
    if (st == Elem::F32 && dt == Elem::F16) {
        auto s = static_cast<const float*>(src); auto d = static_cast<uint16_t*>(dst);
        for (int64_t i = 0; i < n; ++i) d[i] = f32_to_f16(s[i]);
        return;
    }
    if (st == Elem::F16 && dt == Elem::F32) {
        auto s = static_cast<const uint16_t*>(src); auto d = static_cast<float*>(dst);
        for (int64_t i = 0; i < n; ++i) d[i] = f16_to_f32(s[i]);
        return;
    }
    if (st == Elem::F32 && dt == Elem::BF16) {
        auto s = static_cast<const float*>(src); auto d = static_cast<uint16_t*>(dst);
        for (int64_t i = 0; i < n; ++i) d[i] = f32_to_bf16(s[i]);
        return;
    }
    if (st == Elem::BF16 && dt == Elem::F32) {
        auto s = static_cast<const uint16_t*>(src); auto d = static_cast<float*>(dst);
        for (int64_t i = 0; i < n; ++i) d[i] = bf16_to_f32(s[i]);
        return;
    }
    if (st == Elem::F32 && dt == Elem::F64) {
        auto s = static_cast<const float*>(src); auto d = static_cast<double*>(dst);
        for (int64_t i = 0; i < n; ++i) d[i] = s[i];
        return;
    }
    if (st == Elem::F64 && dt == Elem::F32) {
        auto s = static_cast<const double*>(src); auto d = static_cast<float*>(dst);
        for (int64_t i = 0; i < n; ++i) d[i] = static_cast<float>(s[i]);
        return;
    }

    // General path: through a chunk of doubles (exact for every source
    // type except |int64| > 2^53, where the double intermediate rounds).
    double tmp[kChunk];
    for (int64_t off = 0; off < n; off += kChunk) {
        int64_t m = std::min<int64_t>(kChunk, n - off);
        load_double(src, st, off, m, tmp);
        store_double(tmp, dt, dst, off, m);
    }
}

}  // namespace kan::cpu
