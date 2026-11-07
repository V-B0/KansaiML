#pragma once
// Element-type conversions: float32 <-> float16 / bfloat16 / float64 /
// fp8 (E4M3FN, E5M2) / the integer types, plus the scalar converters the
// quantization kernels (Quant.cpp) reuse to read half-precision source
// weights straight out of a memory-mapped checkpoint without ever
// materializing a float32 copy.
//
// `Elem` mirrors kan::DType value-for-value (core/include/kansai/DType.hpp
// static_asserts it) -- this backend library sits BELOW core in the
// dependency order, so it can't include core's header; it owns its own
// copy of the enum and core checks the two never drift.

#include <cstdint>
#include <cstring>

namespace kan::cpu {

enum class Elem : uint8_t {
    F32 = 0,
    F16,
    BF16,
    F64,
    E4M3,
    E5M2,
    I8,
    U8,
    I32,
    I64,
};

inline int64_t elem_size(Elem e) {
    switch (e) {
        case Elem::F32: return 4;
        case Elem::F16: return 2;
        case Elem::BF16: return 2;
        case Elem::F64: return 8;
        case Elem::E4M3: return 1;
        case Elem::E5M2: return 1;
        case Elem::I8: return 1;
        case Elem::U8: return 1;
        case Elem::I32: return 4;
        case Elem::I64: return 8;
    }
    return 0;
}

// ---------------------------------------------------------------------
// Scalar converters. All round-to-nearest-even where rounding happens.
// ---------------------------------------------------------------------

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);  // NaN -> quiet NaN
    u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even
    return static_cast<uint16_t>(u >> 16);
}

// Portable software float16 <-> float32 (also the reference the
// hardware-instruction versions are checked against in the tests).
inline float f16_to_f32_soft(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) {
            u = sign;
        } else {  // subnormal half -> normal float
            int e = -1;
            do { ++e; man <<= 1; } while ((man & 0x400u) == 0);
            u = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (man << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_f16_soft(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u | ((abs_u >> 13) & 0x3ffu));  // NaN
    if (abs_u >= 0x477ff000u) {  // rounds to >= 65520 -> inf (65504 is the largest finite half)
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (abs_u < 0x38800000u) {  // below the smallest normal half (2^-14): subnormal or zero
        if (abs_u < 0x33000000u) return static_cast<uint16_t>(sign);  // < 2^-25: rounds to 0 (tie at exactly 2^-25 goes to even = 0)
        uint32_t exp = abs_u >> 23;                  // biased float exponent, 102..112
        uint32_t man = (abs_u & 0x7fffffu) | 0x800000u;  // implicit leading 1
        uint32_t shift = 126 - exp;                  // = 113 - exp + 13
        uint32_t half = man >> shift;
        uint32_t rem = man & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    // normal half: rebias exponent (127 -> 15), drop 13 mantissa bits with RNE
    uint32_t r = abs_u - 0x38000000u;
    uint32_t half = r >> 13;
    uint32_t rem = r & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
}

#if defined(__ARM_FP16_FORMAT_IEEE)
inline float f16_to_f32(uint16_t h) {
    __fp16 x;
    std::memcpy(&x, &h, 2);
    return static_cast<float>(x);
}
inline uint16_t f32_to_f16(float f) {
    __fp16 x = static_cast<__fp16>(f);
    uint16_t h;
    std::memcpy(&h, &x, 2);
    return h;
}
#else
inline float f16_to_f32(uint16_t h) { return f16_to_f32_soft(h); }
inline uint16_t f32_to_f16(float f) { return f32_to_f16_soft(f); }
#endif

// fp8: decode via table, encode via nearest-value search over the table
// (positive codes are monotonic in value, so a binary search finds the
// bracketing pair; exact ties go to the even code, i.e. round-to-
// nearest-even). Encoding SATURATES finite overflow to +/- the largest
// finite value (E4M3FN has no infinity to overflow into; for weight
// storage a clamp is the useful behavior for E5M2 too). NaN stays NaN;
// +/-inf stays +/-inf in E5M2 and saturates in E4M3FN.
float fp8_to_f32(uint8_t code, Elem fmt);   // fmt: E4M3 or E5M2
uint8_t f32_to_fp8(float f, Elem fmt);

// ---------------------------------------------------------------------
// Bulk conversion. Any element type to any other. Float->int conversions
// truncate toward zero and saturate (NaN -> 0), matching numpy's
// astype for in-range values; int->float and float->float are exact
// where the destination can represent the value, else round-to-
// nearest-even.
// ---------------------------------------------------------------------
void cast(const void* src, Elem src_type, void* dst, Elem dst_type, int64_t n);
// The same on the calling thread only (cast splits large float32 <-> 16-bit conversions across threads).
void cast_serial(const void* src, Elem src_type, void* dst, Elem dst_type, int64_t n);

}  // namespace kan::cpu
