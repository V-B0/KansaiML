#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace kan {

// Every element type a Tensor's Storage can hold. Float32 stays the
// ONE type the autograd engine and the full op library compute in;
// everything else is either a storage format (fp16 / bf16 / fp8 -- half
// to a quarter of float32's memory, the lever that lets a large model
// fit at all) or a plain integer/double container. See Tensor.hpp's
// own comment on dtype dispatch for exactly which ops accept which.
//
// Float32 is deliberately value 0: it is the default dtype of
// everything in this codebase that predates dtypes.
enum class DType : uint8_t {
    Float32 = 0,
    Float16,      // IEEE-754 binary16: 1 sign, 5 exponent, 10 mantissa
    BFloat16,     // brain float: float32's range, 7 mantissa bits
    Float64,      // IEEE-754 binary64
    Float8E4M3,   // OCP E4M3FN: 4 exp, 3 mantissa, no inf, max 448
    Float8E5M2,   // OCP E5M2:   5 exp, 2 mantissa, has inf/nan, max 57344
    Int8,
    UInt8,
    Int32,
    Int64,
};

inline size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::Float32: return 4;
        case DType::Float16: return 2;
        case DType::BFloat16: return 2;
        case DType::Float64: return 8;
        case DType::Float8E4M3: return 1;
        case DType::Float8E5M2: return 1;
        case DType::Int8: return 1;
        case DType::UInt8: return 1;
        case DType::Int32: return 4;
        case DType::Int64: return 8;
    }
    return 0;
}

inline const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::Float32: return "float32";
        case DType::Float16: return "float16";
        case DType::BFloat16: return "bfloat16";
        case DType::Float64: return "float64";
        case DType::Float8E4M3: return "float8_e4m3";
        case DType::Float8E5M2: return "float8_e5m2";
        case DType::Int8: return "int8";
        case DType::UInt8: return "uint8";
        case DType::Int32: return "int32";
        case DType::Int64: return "int64";
    }
    return "?";
}

inline DType dtype_from_name(const std::string& n) {
    if (n == "float32" || n == "float" || n == "f32") return DType::Float32;
    if (n == "float16" || n == "half" || n == "f16") return DType::Float16;
    if (n == "bfloat16" || n == "bf16") return DType::BFloat16;
    if (n == "float64" || n == "double" || n == "f64") return DType::Float64;
    if (n == "float8_e4m3" || n == "fp8_e4m3" || n == "e4m3") return DType::Float8E4M3;
    if (n == "float8_e5m2" || n == "fp8_e5m2" || n == "e5m2") return DType::Float8E5M2;
    if (n == "int8") return DType::Int8;
    if (n == "uint8") return DType::UInt8;
    if (n == "int32") return DType::Int32;
    if (n == "int64") return DType::Int64;
    throw std::runtime_error("unknown dtype name: " + n);
}

inline bool dtype_is_floating(DType dt) {
    switch (dt) {
        case DType::Float32: case DType::Float16: case DType::BFloat16: case DType::Float64:
        case DType::Float8E4M3: case DType::Float8E5M2:
            return true;
        default:
            return false;
    }
}

// Floating types that are STORAGE formats whose arithmetic happens in
// float32 (half the width or less): ops given one of these upcast,
// compute in float32, and cast the result back.
inline bool dtype_is_lowp_float(DType dt) {
    return dt == DType::Float16 || dt == DType::BFloat16 || dt == DType::Float8E4M3 ||
           dt == DType::Float8E5M2;
}

// Result dtype of combining two tensors elementwise. Floats beat ints;
// among floats: float64 > float32 > the 16-bit/8-bit formats, and two
// DIFFERENT low-precision formats (fp16 + bf16, e4m3 + e5m2) promote to
// float32 -- neither can represent the other's range/precision, the
// same rule every mainstream framework uses.
inline DType promote_types(DType a, DType b) {
    if (a == b) return a;
    bool fa = dtype_is_floating(a), fb = dtype_is_floating(b);
    if (fa && !fb) return a;
    if (fb && !fa) return b;
    if (!fa && !fb) {
        // int / int: widest wins; uint8 + int8 -> int32 (neither contains the other)
        if (dtype_size(a) != dtype_size(b)) return dtype_size(a) > dtype_size(b) ? a : b;
        return DType::Int32;
    }
    if (a == DType::Float64 || b == DType::Float64) return DType::Float64;
    if (a == DType::Float32 || b == DType::Float32) return DType::Float32;
    // two different low-precision floats
    return DType::Float32;
}

} // namespace kan
