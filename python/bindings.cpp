#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/tuple.h>

#include "kansai/Fused.hpp"
#include "kansai/GradOps.hpp"
#include "kansai/MappedFile.hpp"
#include "kansai/Packed.hpp"
#include "kansai/Sampling.hpp"
#include "kansai/backend/cpu/FixedGemm.hpp"
#include "kansai/backend/cpu/KQuant.hpp"
#include "kansai/backend/cpu/Parallel.hpp"
#include <atomic>
#include "kansai/StoragePool.hpp"
#include "kansai/Tensor.hpp"
#include "kansai/TrainOps.hpp"
#include "kansai/Compute.hpp"
#ifdef KANSAI_HAS_METAL
#include "kansai/MetalOps.hpp"
#include "kansai/backend/metal/TrainKernels.hpp"
#endif

namespace nb = nanobind;
using namespace kan;

namespace {
// Accepts either a DType member or its string name ("float16", "bf16",
// "half", ...). Anything else is a clear TypeError, not a silent default.
DType parse_dtype(nb::handle h) {
    if (nb::isinstance<nb::str>(h)) return dtype_from_name(nb::cast<std::string>(h));
    DType d;
    if (nb::try_cast<DType>(h, d)) return d;
    throw nb::type_error("dtype must be a kansai.DType or a dtype name string");
}

DType parse_dtype_or(nb::handle h, DType fallback) {
    if (h.is_none()) return fallback;
    return parse_dtype(h);
}

// Class indices from a list of ints, or (fast) from any C-contiguous integer buffer such as a numpy array.
std::vector<int64_t> index_vector(nb::handle h) {
    if (PyObject_CheckBuffer(h.ptr())) {
        Py_buffer view;
        if (PyObject_GetBuffer(h.ptr(), &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) == 0) {
            std::string fmt = view.format ? view.format : "B";
            if (!fmt.empty() && (fmt[0] == '<' || fmt[0] == '=' || fmt[0] == '@')) fmt = fmt.substr(1);
            int64_t n = view.itemsize ? static_cast<int64_t>(view.len / view.itemsize) : 0;
            std::vector<int64_t> out(static_cast<size_t>(n));
            bool ok = true;
            auto copy_as = [&](auto tag) {
                using T = decltype(tag);
                const T* src = static_cast<const T*>(view.buf);
                for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = static_cast<int64_t>(src[i]);
            };
            if ((fmt == "q" || fmt == "l") && view.itemsize == 8) copy_as(int64_t{});
            else if ((fmt == "i" || fmt == "l") && view.itemsize == 4) copy_as(int32_t{});
            else if (fmt == "I" && view.itemsize == 4) copy_as(uint32_t{});
            else if (fmt == "H" && view.itemsize == 2) copy_as(uint16_t{});
            else if (fmt == "h" && view.itemsize == 2) copy_as(int16_t{});
            else ok = false;
            PyBuffer_Release(&view);
            if (ok) return out;
            throw nb::type_error(("class indices: unsupported buffer format '" + fmt + "' (use an integer array)").c_str());
        }
        PyErr_Clear();
    }
    return nb::cast<std::vector<int64_t>>(h);
}
}  // namespace

NB_MODULE(_core, m) {
    // A wait for the GPU releases the interpreter lock (if this thread holds it), so other Python threads run
    // meanwhile; not while the interpreter is shutting down.
    kan::gpu_hooks::wait_guard = [](void (*wait)(int64_t), int64_t seq) {
        if (Py_IsInitialized() && !_Py_IsFinalizing() && PyGILState_Check()) {
            nb::gil_scoped_release release;
            wait(seq);
        } else {
            wait(seq);
        }
    };

    m.doc() = "Kansai core tensor engine (Milestone 0 — CPU only)";

    nb::enum_<DType>(m, "DType")
        .value("float32", DType::Float32)
        .value("float16", DType::Float16)
        .value("bfloat16", DType::BFloat16)
        .value("float64", DType::Float64)
        .value("float8_e4m3", DType::Float8E4M3)
        .value("float8_e5m2", DType::Float8E5M2)
        .value("int8", DType::Int8)
        .value("uint8", DType::UInt8)
        .value("int32", DType::Int32)
        .value("int64", DType::Int64);
    m.def("dtype_size", [](nb::object dt) { return dtype_size(parse_dtype(dt)); }, nb::arg("dtype"));
    m.def("promote_types", [](nb::object a, nb::object b) { return promote_types(parse_dtype(a), parse_dtype(b)); },
          nb::arg("a"), nb::arg("b"));

    nb::class_<Tensor>(m, "Tensor")
        .def("__repr__", [](const Tensor& t) {
            std::string s = "Tensor(shape=[";
            for (size_t i = 0; i < t.shape().size(); ++i) {
                if (i) s += ", ";
                s += std::to_string(t.shape()[i]);
            }
            s += "], requires_grad=";
            s += (t.requires_grad() ? "True" : "False");
            s += ")";
            return s;
        })
        .def_prop_ro("shape", [](const Tensor& t) { return t.shape(); })
        .def_prop_ro("requires_grad", &Tensor::requires_grad)
        .def_prop_ro("grad", [](const Tensor& t) -> std::optional<Tensor> { return t.grad(); })
        // Deliberately private-ish (a leading underscore, not a public
        // property/setter): `requires_grad` itself stays read-only from
        // Python for everything except this one low-level escape hatch,
        // which kansai.checkpoint (python/kansai/__init__.py) needs to
        // mark a freshly `detach()`-ed recomputation input as a real
        // autograd leaf again, without a full data round trip through
        // tolist()/from_flat just to flip one flag.
        .def("_set_requires_grad", &Tensor::set_requires_grad, nb::arg("requires_grad"))
        .def("numel", &Tensor::numel)
        .def("silu", &Tensor::silu, nb::call_guard<nb::gil_scoped_release>())
        .def("swiglu", &Tensor::swiglu, nb::arg("up"), nb::call_guard<nb::gil_scoped_release>())
        .def("rms_norm", &Tensor::rms_norm, nb::arg("weight"), nb::arg("eps") = 1e-6f,
             nb::call_guard<nb::gil_scoped_release>())
        .def("rope", &Tensor::rope, nb::arg("cos"), nb::arg("sin"), nb::arg("pos_offset") = 0, nb::arg("heads") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def("slice_assign_", &Tensor::slice_assign_, nb::arg("dim"), nb::arg("start"), nb::arg("src"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("causal_softmax", &Tensor::causal_softmax, nb::arg("S"), nb::arg("offset") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def_static("causal_mask", &Tensor::causal_mask, nb::arg("S"), nb::arg("T"), nb::arg("offset") = 0)
        .def_static("argmax_rows", &Tensor::argmax_rows, nb::arg("logits"), nb::call_guard<nb::gil_scoped_release>())
        .def_static("token_nll", &Tensor::token_nll, nb::arg("logits"), nb::arg("targets"),
                    nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("dtype", &Tensor::dtype)
        .def_prop_ro("nbytes", &Tensor::nbytes)
        // Flat list of Python numbers: ints for integer dtypes, exact
        // doubles for float64, float32-widened floats for everything else
        // (a float16/bfloat16/fp8 value is exactly representable in
        // float32, so no information is lost).
        .def("tolist", [](const Tensor& t) -> nb::object {
            switch (t.dtype()) {
                case DType::Int8: case DType::UInt8: case DType::Int32: case DType::Int64:
                    return nb::cast(t.to_vector_i64());
                case DType::Float64:
                    return nb::cast(t.to_vector_f64());
                default:
                    return nb::cast(t.to_vector());
            }
        })
        .def("tobytes", [](const Tensor& t) {
            std::string b = t.to_bytes();
            return nb::bytes(b.data(), b.size());
        })
        .def("to", [](const Tensor& t, nb::object dt) {
            DType d = parse_dtype(dt);
            nb::gil_scoped_release release;
            return t.to(d);
        }, nb::arg("dtype"))
        // Two C++ overloads (scalar-only implicit ones() seed, or an
        // explicit grad_output matching this tensor's own shape) collapse
        // into one Python method with an optional argument, the same
        // `tensor.backward(gradient=None)` shape every other framework
        // exposes -- kansai.checkpoint (python/kansai/__init__.py) is
        // what actually needs the explicit-seed form, to backpropagate
        // a recomputed segment starting from whatever gradient flowed in
        // from downstream rather than from 1.
        .def(
            "backward",
            [](Tensor& t, std::optional<Tensor> grad_output) {
                // pure C++ apart from custom gradients, which take the GIL back themselves (attach_custom_grad):
                // releasing it lets two Python threads run their backward passes at the same time
                nb::gil_scoped_release release;
                if (grad_output.has_value())
                    t.backward(*grad_output);
                else
                    t.backward();
            },
            nb::arg("grad_output") = nb::none())
        .def("zero_grad", &Tensor::zero_grad)
        // call_guard<gil_scoped_release> on every compute-heavy method
        // below: each is pure C++ number-crunching on its own Tensor's
        // buffers (Accelerate calls or hand-written loops), touching no
        // Python object once inside, so releasing the GIL for the
        // duration is safe -- and is exactly what lets kir.run's "cpu"
        // dispatch and kir.run_metal's "metal" dispatch actually overlap
        // when driven from separate Python threads (see
        // distributed.py's dtensor_run/dtensor_grad, the reason this
        // was added). Left off zero_grad/tolist/etc.: trivial, not on
        // any hot path this matters for.
        .def("add_", &Tensor::add_, nb::arg("other"), nb::arg("alpha") = 1.0f,
             nb::call_guard<nb::gil_scoped_release>())
        .def("detach", &Tensor::detach, nb::call_guard<nb::gil_scoped_release>())
        .def("add", &Tensor::add, nb::arg("other"), nb::call_guard<nb::gil_scoped_release>())
        .def("sub", &Tensor::sub, nb::arg("other"), nb::call_guard<nb::gil_scoped_release>())
        .def("mul", &Tensor::mul, nb::arg("other"), nb::call_guard<nb::gil_scoped_release>())
        .def("gt", &Tensor::gt, nb::arg("other"), nb::call_guard<nb::gil_scoped_release>())
        .def("lt", &Tensor::lt, nb::arg("other"), nb::call_guard<nb::gil_scoped_release>())
        .def("eq", &Tensor::eq, nb::arg("other"), nb::call_guard<nb::gil_scoped_release>())
        .def("matmul", &Tensor::matmul, nb::arg("other"), nb::call_guard<nb::gil_scoped_release>())
        .def("relu", &Tensor::relu, nb::call_guard<nb::gil_scoped_release>())
        // sum/mean are each overloaded in C++ (full reduction vs
        // along-one-axis), so &Tensor::sum/&Tensor::mean alone is
        // ambiguous to the compiler -- an explicit member-function-
        // pointer cast picks one; registering both under the same
        // Python name lets nanobind resolve by argument count at call
        // time (t.sum() vs t.sum(1)/t.sum(1, True)), same as any other
        // overloaded nanobind binding.
        .def("sum", static_cast<Tensor (Tensor::*)() const>(&Tensor::sum), nb::call_guard<nb::gil_scoped_release>())
        .def("sum", static_cast<Tensor (Tensor::*)(int64_t, bool) const>(&Tensor::sum),
             nb::arg("dim"), nb::arg("keepdim") = false, nb::call_guard<nb::gil_scoped_release>())
        .def("mean", static_cast<Tensor (Tensor::*)() const>(&Tensor::mean), nb::call_guard<nb::gil_scoped_release>())
        .def("mean", static_cast<Tensor (Tensor::*)(int64_t, bool) const>(&Tensor::mean),
             nb::arg("dim"), nb::arg("keepdim") = false, nb::call_guard<nb::gil_scoped_release>())
        .def("max", &Tensor::max, nb::arg("dim"), nb::arg("keepdim") = false,
             nb::call_guard<nb::gil_scoped_release>())
        .def("conv2d", &Tensor::conv2d, nb::arg("weight"), nb::arg("bias"), nb::arg("stride"), nb::arg("padding"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("max_pool2d", &Tensor::max_pool2d, nb::arg("kernel_size"), nb::arg("stride"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("reshape", &Tensor::reshape, nb::arg("shape"), nb::call_guard<nb::gil_scoped_release>())
        .def("transpose", &Tensor::transpose, nb::arg("dim0"), nb::arg("dim1"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("slice", &Tensor::slice, nb::arg("dim"), nb::arg("start"), nb::arg("stop"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("sqrt", &Tensor::sqrt, nb::call_guard<nb::gil_scoped_release>())
        .def("reciprocal", &Tensor::reciprocal, nb::call_guard<nb::gil_scoped_release>())
        .def("div", &Tensor::div, nb::arg("other"), nb::call_guard<nb::gil_scoped_release>())
        .def("exp", &Tensor::exp, nb::call_guard<nb::gil_scoped_release>())
        .def("log", &Tensor::log, nb::call_guard<nb::gil_scoped_release>())
        .def("tanh", &Tensor::tanh, nb::call_guard<nb::gil_scoped_release>())
        .def("sigmoid", &Tensor::sigmoid, nb::call_guard<nb::gil_scoped_release>())
        .def("gelu", &Tensor::gelu, nb::call_guard<nb::gil_scoped_release>())
        .def("leaky_relu", &Tensor::leaky_relu, nb::arg("negative_slope") = 0.01f,
             nb::call_guard<nb::gil_scoped_release>())
        .def("softmax", &Tensor::softmax, nb::arg("dim"), nb::call_guard<nb::gil_scoped_release>())
        .def("cross_entropy", &Tensor::cross_entropy, nb::arg("targets"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("cross_entropy_index", [](const Tensor& logits, nb::handle targets) {
            std::vector<int64_t> t = index_vector(targets);
            nb::gil_scoped_release r;
            return cross_entropy_index(logits, t);
        }, nb::arg("targets"))
        .def("index_select", &Tensor::index_select, nb::arg("dim"), nb::arg("indices"),
             nb::call_guard<nb::gil_scoped_release>())
        .def("__add__", &Tensor::add)
        .def("__sub__", &Tensor::sub)
        .def("__mul__", &Tensor::mul)
        .def("__matmul__", &Tensor::matmul)
        .def("__truediv__", &Tensor::div);

    m.def("zeros", [](std::vector<int64_t> shape, bool requires_grad, nb::object dtype) {
        return Tensor::empty(std::move(shape), parse_dtype_or(dtype, DType::Float32), requires_grad);
    }, nb::arg("shape"), nb::arg("requires_grad") = false, nb::arg("dtype") = nb::none());
    m.def("ones", [](std::vector<int64_t> shape, bool requires_grad, nb::object dtype) {
        DType d = parse_dtype_or(dtype, DType::Float32);
        Tensor t = Tensor::ones(std::move(shape), false);
        if (d != DType::Float32) t = t.to(d);
        t.set_requires_grad(requires_grad);
        return t;
    }, nb::arg("shape"), nb::arg("requires_grad") = false, nb::arg("dtype") = nb::none());
    m.def("randn", [](std::vector<int64_t> shape, float std, bool requires_grad, uint64_t seed, nb::object dtype) {
        DType d = parse_dtype_or(dtype, DType::Float32);
        if (d == DType::Float32) return Tensor::randn(std::move(shape), std, requires_grad, seed);
        Tensor t = Tensor::randn(std::move(shape), std, false, seed).to(d);
        t.set_requires_grad(requires_grad);
        return t;
    }, nb::arg("shape"), nb::arg("std") = 1.0f, nb::arg("requires_grad") = false, nb::arg("seed") = 0,
       nb::arg("dtype") = nb::none());
    m.def("from_flat", [](std::vector<float> data, std::vector<int64_t> shape, bool requires_grad, nb::object dtype) {
        DType d = parse_dtype_or(dtype, DType::Float32);
        Tensor t = Tensor::from_flat(std::move(data), std::move(shape), false);
        if (d != DType::Float32) t = t.to(d);
        t.set_requires_grad(requires_grad);
        return t;
    }, nb::arg("data"), nb::arg("shape"), nb::arg("requires_grad") = false, nb::arg("dtype") = nb::none());
    // Raw bytes (bytes / bytearray / memoryview / any C-contiguous buffer,
    // numpy arrays included) -> Tensor of `dtype`. Copies.
    m.def("from_bytes", [](nb::object buf, nb::object dtype, std::vector<int64_t> shape) {
        DType d = parse_dtype(dtype);
        Py_buffer view;
        if (PyObject_GetBuffer(buf.ptr(), &view, PyBUF_SIMPLE) != 0) throw nb::python_error();
        int64_t n = 1;
        for (auto v : shape) n *= v;
        size_t need = static_cast<size_t>(n) * dtype_size(d);
        if (static_cast<size_t>(view.len) != need) {
            PyBuffer_Release(&view);
            throw std::runtime_error("from_bytes: buffer is " + std::to_string(view.len) + " bytes but " +
                                     dtype_name(d) + " x shape needs " + std::to_string(need));
        }
        Tensor t = Tensor::from_raw(view.buf, d, std::move(shape));
        PyBuffer_Release(&view);
        return t;
    }, nb::arg("data"), nb::arg("dtype"), nb::arg("shape"));
    m.def("cat", &Tensor::cat, nb::arg("tensors"), nb::arg("dim"), nb::call_guard<nb::gil_scoped_release>());

    m.def("fused_bias_relu", &fused_bias_relu, nb::arg("x"), nb::arg("bias"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("fused_sub_square", &fused_sub_square, nb::arg("a"), nb::arg("b"),
          nb::call_guard<nb::gil_scoped_release>());

    // kir.grad()'s own backward-only vocabulary -- these run on the
    // "cpu" side of a distributed backward pass (dtensor_grad), same
    // reasoning for releasing the GIL as the Tensor methods above.
    m.def("relu_backward", &relu_backward, nb::arg("input"), nb::arg("grad_output"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("sum_axis0", &sum_axis0, nb::arg("grad_output"), nb::call_guard<nb::gil_scoped_release>());
    m.def("broadcast_scalar", &broadcast_scalar, nb::arg("grad_output"), nb::arg("shape"), nb::arg("scale"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("matmul_nt", &matmul_nt, nb::arg("a"), nb::arg("b"), nb::call_guard<nb::gil_scoped_release>());
    m.def("matmul_tn", &matmul_tn, nb::arg("a"), nb::arg("b"), nb::call_guard<nb::gil_scoped_release>());
    m.def("batched_matmul_nt", &batched_matmul_nt, nb::arg("a"), nb::arg("b"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("batched_matmul_tn", &batched_matmul_tn, nb::arg("a"), nb::arg("b"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("reduce_to_shape", &reduce_to_shape, nb::arg("grad"), nb::arg("target_shape"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("broadcast_to_shape", &broadcast_to_shape, nb::arg("grad"), nb::arg("target_shape"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("gelu_backward", &gelu_backward, nb::arg("input"), nb::arg("grad_output"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("fused_softmax", [](const Tensor& x, nb::object scale, std::optional<Tensor> mask) {
        bool has_scale = !scale.is_none();
        float sc = has_scale ? nb::cast<float>(scale) : 1.0f;
        nb::gil_scoped_release r;
        return fused_softmax(x, has_scale, sc, mask ? &*mask : nullptr);
    }, nb::arg("x"), nb::arg("scale") = nb::none(), nb::arg("mask") = nb::none());
    m.def("lora_linear", [](const Tensor& x, const Tensor& w, std::optional<Tensor> bias, const Tensor& a, const Tensor& b,
                            const Tensor& scale, std::optional<Tensor> residual) {
        nb::gil_scoped_release r;
        return lora_linear(x, w, bias ? &*bias : nullptr, a, b, scale, residual ? &*residual : nullptr);
    }, nb::arg("x"), nb::arg("w"), nb::arg("bias").none(), nb::arg("a"), nb::arg("b"), nb::arg("scale"),
       nb::arg("residual") = nb::none());
    m.def("set_fold_gradients", &set_fold_gradients, nb::arg("on"));
    m.def("fold_gradients", &fold_gradients);
    m.def("linear", [](const Tensor& x, const Tensor& w, std::optional<Tensor> bias, bool gelu, std::optional<Tensor> residual) {
        nb::gil_scoped_release r;
        return linear(x, w, bias ? &*bias : nullptr, gelu, residual ? &*residual : nullptr);
    }, nb::arg("x"), nb::arg("w"), nb::arg("bias") = nb::none(), nb::arg("gelu") = false, nb::arg("residual") = nb::none());
    m.def("attention", [](const Tensor& q, const Tensor& k, const Tensor& v, float scale, std::optional<Tensor> mask, bool causal,
                          int64_t heads, int64_t kv_heads) {
        nb::gil_scoped_release r;
        return attention(q, k, v, scale, mask ? &*mask : nullptr, causal, heads, kv_heads);
    }, nb::arg("q"), nb::arg("k"), nb::arg("v"), nb::arg("scale"), nb::arg("mask") = nb::none(), nb::arg("causal") = false,
       nb::arg("heads") = 0, nb::arg("kv_heads") = 0);
    m.def("set_gpu_compute", &set_gpu_compute, nb::arg("on"));
    m.def("gpu_compute", &gpu_compute);
    m.def("gpu_dispatches", &gpu_dispatches);
    m.def("gpu_sync", &gpu_sync, nb::call_guard<nb::gil_scoped_release>());
    // (command buffers opened, the newest known to have completed)
#ifdef KANSAI_HAS_METAL
    m.def("gpu_progress", []() { return nb::make_tuple(metal::encoded_seq(), kan::gpu_hooks::completed.load()); });
#else
    m.def("gpu_progress", []() { return nb::make_tuple(int64_t(0), kan::gpu_hooks::completed.load()); });
#endif
    m.def("pool_stats", []() { auto s = kan::cpu::pool_stats(); return nb::make_tuple(s.first, s.second); });
    m.def("storage_bytes", []() { return nb::make_tuple(kan::storage_bytes_held(), kan::storage_bytes_peak()); });
    m.def("reset_storage_peak", &kan::reset_storage_peak);
    // (norm, factor) as a 2-element tensor still on the GPU, or None when GPU compute is off (the caller clips on the CPU)
    m.def("gpu_clip_grad_norm", [](const std::vector<Tensor>& grads, float max_norm) -> std::optional<Tensor> {
        Tensor nc;
        if (!gpu_clip_grad_norm(grads, max_norm, nc)) return std::nullopt;
        return nc;
    });
    m.def("set_thread_gpu_compute", &set_thread_gpu_compute, nb::arg("mode"));
    // whether float16/bfloat16 products on the GPU run natively (Compute.hpp's gpu_gemm_lp): its kernel built and
    // gave the CPU's in-order fma chain bit for bit on its test products
    m.def("gpu_low_precision_gemm_exact", &gpu_low_precision_gemm_exact);
#ifdef KANSAI_HAS_METAL
    m.def("gpu_stats", []() { auto g = metal::gpu_stats(); return nb::make_tuple(g.calls, g.wall_s, g.busy_s, g.flushes); });
    m.def("reset_gpu_stats", &metal::reset_gpu_stats);
    m.def("set_gpu_profiling", &metal::set_gpu_profiling);
    m.def("gpu_matrix_unit_matches_fixed_chain", &metal::matrix_unit_matches_fixed_chain);
    m.def("gpu_profile", &metal::gpu_profile);
#else
    // no GPU in this build: nothing ever ran on one
    m.def("gpu_stats", []() { return nb::make_tuple(int64_t(0), 0.0, 0.0, int64_t(0)); });
#endif
    m.def("set_backward_profiling", &set_backward_profiling, nb::arg("on"));
    m.def("backward_profile", &backward_profile);
    m.def("layer_norm", &layer_norm, nb::arg("x"), nb::arg("weight"), nb::arg("bias"), nb::arg("eps"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("adam_step_", &adam_step_, nb::arg("p"), nb::arg("grad"), nb::arg("m"), nb::arg("v"), nb::arg("beta1"),
          nb::arg("one_minus_beta1"), nb::arg("beta2"), nb::arg("one_minus_beta2"), nb::arg("eps"),
          nb::arg("lr_over_bc1"), nb::arg("inv_bc2"), nb::arg("decay"), nb::arg("decay_alpha"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("adam_step_mixed_",
          [](Tensor& p, const Tensor& grad, Tensor& m_, Tensor& v, std::optional<Tensor> master, std::optional<Tensor> comp,
             float b1, float omb1, float b2, float omb2, float eps, float lr_over_bc1, float inv_bc2, bool decay,
             float decay_alpha, int rounding, uint64_t seed) {
              Tensor* mp = master ? &*master : nullptr;
              Tensor* cp = comp ? &*comp : nullptr;
              adam_step_mixed_(p, grad, m_, v, mp, cp, b1, omb1, b2, omb2, eps, lr_over_bc1, inv_bc2, decay, decay_alpha,
                               rounding, seed);
          },
          nb::arg("p"), nb::arg("grad"), nb::arg("m"), nb::arg("v"), nb::arg("master").none(), nb::arg("comp").none(),
          nb::arg("beta1"), nb::arg("one_minus_beta1"), nb::arg("beta2"), nb::arg("one_minus_beta2"), nb::arg("eps"),
          nb::arg("lr_over_bc1"), nb::arg("inv_bc2"), nb::arg("decay"), nb::arg("decay_alpha"), nb::arg("rounding"),
          nb::arg("seed"), nb::call_guard<nb::gil_scoped_release>());
    m.def("leaky_relu_backward", &leaky_relu_backward, nb::arg("input"), nb::arg("grad_output"),
          nb::arg("negative_slope"), nb::call_guard<nb::gil_scoped_release>());
    m.def("index_select_backward", &index_select_backward, nb::arg("grad_output"), nb::arg("dim"),
          nb::arg("indices"), nb::arg("input_shape"), nb::call_guard<nb::gil_scoped_release>());
    m.def("conv2d_backward_bias", &conv2d_backward_bias, nb::arg("grad_output"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("conv2d_backward_weight", &conv2d_backward_weight, nb::arg("x"), nb::arg("grad_output"),
          nb::arg("weight_shape"), nb::arg("stride"), nb::arg("padding"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("conv2d_backward_input", &conv2d_backward_input, nb::arg("weight"), nb::arg("grad_output"),
          nb::arg("x_shape"), nb::arg("stride"), nb::arg("padding"), nb::call_guard<nb::gil_scoped_release>());

    // -- compressed weights ------------------------------------------------
    nb::class_<PackedWeight>(m, "PackedWeight")
        .def_static("quantize", [](const Tensor& w, const std::string& fmt, int group, bool clip_search) {
            nb::gil_scoped_release release;
            return PackedWeight::quantize(w, parse_qformat(fmt), group, clip_search);
        }, nb::arg("weight"), nb::arg("format") = "q4", nb::arg("group") = 64, nb::arg("clip_search") = true)
        .def_static("from_tensors", [](const std::string& fmt, int64_t rows, int64_t cols, int group,
                                        const Tensor& data, std::optional<Tensor> scales) {
            if (data.dtype() != DType::UInt8) throw std::runtime_error("from_tensors: data must be a uint8 tensor");
            // Validate against the tensors' LOGICAL sizes: a Storage reports its page-rounded allocation,
            // which can be larger than what the tensor actually holds.
            cpu::QFormat qf = parse_qformat(fmt);
            if (const char* err = cpu::packed_check(qf, cols, group)) throw std::runtime_error(std::string("from_tensors: ") + err);
            if (data.nbytes() < static_cast<size_t>(rows * cpu::packed_row_bytes(qf, cols)))
                throw std::runtime_error("from_tensors: data buffer too small for the stated shape");
            int64_t need_scales = cpu::packed_scale_count(qf, rows, cols, group);
            if (need_scales > 0 && (!scales.has_value() || scales->dtype() != DType::Float16 ||
                                     scales->numel() < need_scales))
                throw std::runtime_error("from_tensors: scales buffer too small (or not float16) for the stated shape");
            StoragePtr sc = scales.has_value() && scales->numel() > 0 ? scales->storage_ptr() : nullptr;
            return PackedWeight::from_buffers(parse_qformat(fmt), rows, cols, group, data.storage_ptr(), sc);
        }, nb::arg("format"), nb::arg("rows"), nb::arg("cols"), nb::arg("group"), nb::arg("data"),
           nb::arg("scales") = nb::none())
        .def_prop_ro("format", [](const PackedWeight& p) { return std::string(qformat_name(p.format())); })
        .def_prop_ro("shape", [](const PackedWeight& p) { return std::vector<int64_t>{p.rows(), p.cols()}; })
        .def_prop_ro("group", &PackedWeight::group)
        .def_prop_ro("nbytes", &PackedWeight::nbytes)
        .def_prop_ro("bits_per_weight", &PackedWeight::bits_per_weight)
        .def("dequantize", &PackedWeight::dequantize, nb::call_guard<nb::gil_scoped_release>())
        .def("matmul", &PackedWeight::matmul, nb::arg("x"), nb::call_guard<nb::gil_scoped_release>())
        .def_static("concat", &PackedWeight::concat, nb::arg("parts"))
        .def_prop_ro("is_composite", &PackedWeight::is_composite)
        .def("take_rows", &PackedWeight::take_rows, nb::arg("ids"), nb::call_guard<nb::gil_scoped_release>())
        .def("gather_rows", &PackedWeight::gather_rows, nb::arg("ids"), nb::call_guard<nb::gil_scoped_release>())
        .def("data_tensor", &PackedWeight::data_tensor)
        .def("scales_tensor", &PackedWeight::scales_tensor);
    m.def("q4_codebook", [](const std::string& fmt) {
        const int8_t* t = cpu::q4_codebook(parse_qformat(fmt));
        return std::vector<int>(t, t + 16);
    }, nb::arg("format"));
    m.def("decode_attention", [](const Tensor& qkv, Tensor& k_cache, Tensor& v_cache, const Tensor& q_cos,
                                 const Tensor& q_sin, const Tensor& k_cos, const Tensor& k_sin, int64_t nh,
                                 int64_t nkv, int64_t hd, int64_t pos, std::optional<Tensor> q_norm,
                                 std::optional<Tensor> k_norm, float eps) {
        nb::gil_scoped_release release;
        return Tensor::decode_attention(qkv, k_cache, v_cache, q_cos, q_sin, k_cos, k_sin, nh, nkv, hd, pos,
                                        q_norm ? &*q_norm : nullptr, k_norm ? &*k_norm : nullptr, eps);
    }, nb::arg("qkv"), nb::arg("k_cache"), nb::arg("v_cache"), nb::arg("q_cos"), nb::arg("q_sin"), nb::arg("k_cos"),
       nb::arg("k_sin"), nb::arg("nh"), nb::arg("nkv"), nb::arg("hd"), nb::arg("pos"), nb::arg("q_norm") = nb::none(),
       nb::arg("k_norm") = nb::none(), nb::arg("eps") = 1e-6f);
    // Stress test of the thread pool: `jobs` parallel regions of pseudo-random sizes, each index of each
    // region must run exactly once. Returns the number of violations (0 when correct).
    m.def("parallel_selftest", [](int jobs, uint64_t seed) {
        nb::gil_scoped_release release;
        int64_t errors = 0;
        uint64_t x = seed * 2862933555777941757ull + 3037000493ull;
        for (int j = 0; j < jobs; ++j) {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            int64_t n = 1 + static_cast<int64_t>((x >> 33) % 300);
            std::vector<std::atomic<int>> hits(static_cast<size_t>(n));
            for (auto& h : hits) h.store(0);
            std::atomic<int64_t> sum{0};
            cpu::parallel_for(n, [&](int64_t i) {
                hits[static_cast<size_t>(i)].fetch_add(1);
                // a little real work so chunks overlap in time
                int64_t acc = 0;
                for (int64_t k = 0; k < (i % 7) * 20; ++k) acc += k ^ i;
                sum.fetch_add(i + (acc & 0));
            });
            for (auto& h : hits) if (h.load() != 1) ++errors;
            if (sum.load() != n * (n - 1) / 2) ++errors;
        }
        return errors;
    }, nb::arg("jobs"), nb::arg("seed") = 1);
    m.def("parallel_threads", []() { return cpu::parallel_threads(); });
    m.def("set_fixed_order", [](bool on) { cpu::set_fixed_order(on); }, nb::arg("on"));
    m.def("fixed_order", []() { return cpu::fixed_order(); });
    m.def("fixed_sme_available", []() { return cpu::fixed_sme_available(); });
    m.def("fixed_sme", []() { return cpu::fixed_sme(); });
    m.def("set_fixed_sme", [](bool on) { cpu::set_fixed_sme(on); }, nb::arg("on"));
    // The fixed-order chain one output at a time, for tests: "nn" is a @ b, "nt" a @ b.T, "tn" a.T @ b (2-D, float32).
    m.def("fixed_matmul_reference", [](const Tensor& a, const Tensor& b, const std::string& layout) {
        if (a.ndim() != 2 || b.ndim() != 2) throw std::runtime_error("fixed_matmul_reference: 2-D operands only");
        const int64_t a0 = a.shape()[0], a1 = a.shape()[1], b0 = b.shape()[0], b1 = b.shape()[1];
        int64_t M, K, N, ars, acs, brs, bcs;
        if (layout == "nn") { M = a0; K = a1; N = b1; ars = a1; acs = 1; brs = b1; bcs = 1; if (b0 != K) throw std::runtime_error("shapes"); }
        else if (layout == "nt") { M = a0; K = a1; N = b0; ars = a1; acs = 1; brs = 1; bcs = b1; if (b1 != K) throw std::runtime_error("shapes"); }
        else if (layout == "tn") { M = a1; K = a0; N = b1; ars = 1; acs = a1; brs = b1; bcs = 1; if (b0 != K) throw std::runtime_error("shapes"); }
        else throw std::runtime_error("fixed_matmul_reference: layout is nn, nt or tn");
        Tensor out = Tensor::uninitialized({M, N});
        nb::gil_scoped_release r;
        cpu::fixed_gemm_reference(a.data_ptr(), ars, acs, b.data_ptr(), brs, bcs, out.data_ptr(), M, K, N);
        return out;
    }, nb::arg("a"), nb::arg("b"), nb::arg("layout") = "nn");
    m.def("set_kquant_i8mm", [](bool on) { cpu::set_kquant_i8mm(on); }, nb::arg("on"));
    // float32 rows (any C-contiguous buffer of rows * cols floats) -> GGUF Q4_K / Q5_K / Q6_K / Q8_0 bytes, the way
    // ggml's reference quantizers compute them, rounded the same way on any machine. Rows run in parallel.
    m.def("kquant_quantize", [](const std::string& fmt, nb::object buf, int64_t rows, int64_t cols) {
        cpu::QFormat f = parse_qformat(fmt);
        if (f != cpu::QFormat::Q4K && f != cpu::QFormat::Q5K && f != cpu::QFormat::Q6K && f != cpu::QFormat::Q80)
            throw std::runtime_error("kquant_quantize: only gguf_q4_k, gguf_q5_k, gguf_q6_k and gguf_q8_0 have a quantizer");
        if (cols % (f == cpu::QFormat::Q80 ? 32 : 256))
            throw std::runtime_error("kquant_quantize: cols must be a multiple of the format's block (256, or 32 for Q8_0)");
        Py_buffer view;
        if (PyObject_GetBuffer(buf.ptr(), &view, PyBUF_SIMPLE) != 0) throw nb::python_error();
        if (view.len != rows * cols * 4) {
            PyBuffer_Release(&view);
            throw std::runtime_error("kquant_quantize: buffer is " + std::to_string(view.len) + " bytes, not rows * cols float32");
        }
        const int64_t rb = cpu::packed_row_bytes(f, cols);
        std::string out(static_cast<size_t>(rows * rb), '\0');
        const float* x = static_cast<const float*>(view.buf);
        uint8_t* y = reinterpret_cast<uint8_t*>(out.data());
        try {
            nb::gil_scoped_release release;
            cpu::parallel_for(rows, [&](int64_t r) { cpu::kquant_quantize_row(f, x + r * cols, cols, y + r * rb); });
        } catch (...) {
            PyBuffer_Release(&view);
            throw;
        }
        PyBuffer_Release(&view);
        return nb::bytes(out.data(), out.size());
    }, nb::arg("fmt"), nb::arg("x"), nb::arg("rows"), nb::arg("cols"));
    m.def("set_packed_int8_activations", [](bool on) { cpu::set_packed_int8_activations(on); }, nb::arg("on"));
    m.def("packed_int8_activations", []() { return cpu::packed_int8_activations(); });
    m.def("set_batch_invariant", [](bool on) { cpu::set_batch_invariant(on); }, nb::arg("on"));
    m.def("batch_invariant", []() { return cpu::batch_invariant(); });
    // out[rows[i]] += weights[i] * y[i], for (n, D) rows of a mixture of experts.
    m.def("rows_add_weighted", [](Tensor& out, const Tensor& y, const std::vector<int64_t>& rows, const std::vector<float>& weights) {
        if (out.ndim() != 2 || y.ndim() != 2 || out.shape()[1] != y.shape()[1] || y.shape()[0] != static_cast<int64_t>(rows.size()) ||
            rows.size() != weights.size())
            throw std::runtime_error("rows_add_weighted: shapes don't match");
        const int64_t D = out.shape()[1];
        float* o = out.data_ptr();
        const float* v = y.data_ptr();
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i] < 0 || rows[i] >= out.shape()[0]) throw std::runtime_error("rows_add_weighted: row out of range");
            float* to = o + rows[i] * D;
            const float* from = v + static_cast<int64_t>(i) * D;
            for (int64_t d = 0; d < D; ++d) to[d] += weights[i] * from[d];
        }
    }, nb::arg("out"), nb::arg("y"), nb::arg("rows"), nb::arg("weights"), nb::call_guard<nb::gil_scoped_release>());
    m.def("packed_matmul", [](const Tensor& x, const PackedWeight& w) {
        nb::gil_scoped_release release;
        return w.matmul(x);
    }, nb::arg("x"), nb::arg("weight"));

    // -- sampling ------------------------------------------------------------
    nb::class_<Sampler>(m, "Sampler")
        .def(nb::init<uint64_t>(), nb::arg("seed") = 0)
        .def("sample", [](Sampler& s, const Tensor& logits, int64_t vocab, float temperature, int top_k, float top_p,
                          float min_p, float repetition_penalty, const std::vector<int64_t>& history) {
            SamplingParams p;
            p.temperature = temperature; p.top_k = top_k; p.top_p = top_p; p.min_p = min_p;
            p.repetition_penalty = repetition_penalty;
            nb::gil_scoped_release release;
            return s.sample(logits, vocab, p, history);
        }, nb::arg("logits"), nb::arg("vocab"), nb::arg("temperature") = 0.8f, nb::arg("top_k") = 40,
           nb::arg("top_p") = 0.95f, nb::arg("min_p") = 0.0f, nb::arg("repetition_penalty") = 1.0f,
           nb::arg("history") = std::vector<int64_t>{})
        .def("distribution", [](Sampler& s, const Tensor& logits, int64_t vocab, float temperature, int top_k, float top_p,
                                float min_p, float repetition_penalty, const std::vector<int64_t>& history) {
            SamplingParams p;
            p.temperature = temperature; p.top_k = top_k; p.top_p = top_p; p.min_p = min_p;
            p.repetition_penalty = repetition_penalty;
            Dist d;
            {
                nb::gil_scoped_release release;
                d = s.distribution(logits, vocab, p, history);
            }
            return std::make_pair(d.ids, d.probs);
        }, nb::arg("logits"), nb::arg("vocab"), nb::arg("temperature") = 0.8f, nb::arg("top_k") = 40,
           nb::arg("top_p") = 0.95f, nb::arg("min_p") = 0.0f, nb::arg("repetition_penalty") = 1.0f,
           nb::arg("history") = std::vector<int64_t>{})
        .def("draw", [](Sampler& s, const std::vector<int32_t>& ids, const std::vector<double>& probs) {
            if (ids.size() != probs.size() || ids.empty()) throw std::runtime_error("draw: ids and probs must match and be non-empty");
            return s.draw(Dist{ids, probs});
        }, nb::arg("ids"), nb::arg("probs"))
        .def("uniform", &Sampler::uniform);

    // -- memory-mapped files -----------------------------------------------
    nb::class_<MappedFile>(m, "MappedFile")
        .def_prop_ro("size", &MappedFile::size)
        .def_prop_ro("path", &MappedFile::path)
        .def("tensor", [](MappedFile& f, size_t offset, nb::object dtype, std::vector<int64_t> shape) {
            return f.tensor(offset, parse_dtype(dtype), std::move(shape));
        }, nb::arg("offset"), nb::arg("dtype"), nb::arg("shape"))
        .def("read", [](MappedFile& f, size_t offset, size_t nbytes) {
            if (offset > f.size() || nbytes > f.size() - offset) throw std::runtime_error("read: range outside file");
            return nb::bytes(reinterpret_cast<const char*>(f.data()) + offset, nbytes);
        }, nb::arg("offset"), nb::arg("nbytes"))
        .def("will_need", &MappedFile::will_need, nb::arg("offset"), nb::arg("nbytes"))
        .def("dont_need", &MappedFile::dont_need, nb::arg("offset"), nb::arg("nbytes"))
        .def("prefetch", &MappedFile::prefetch, nb::arg("offset"), nb::arg("nbytes"), nb::call_guard<nb::gil_scoped_release>())
        .def("evict", &MappedFile::evict, nb::arg("offset"), nb::arg("nbytes"), nb::call_guard<nb::gil_scoped_release>());
    m.def("map_file", &MappedFile::open, nb::arg("path"));

    nb::class_<StoragePool>(m, "StoragePool")
        .def(nb::init<>())
        .def("num_free", &StoragePool::num_free)
        .def("num_allocated", &StoragePool::num_allocated);

    // set_active_pool takes the pool as a raw C++ pointer for
    // Tensor::zeros() to consult (see Tensor.cpp) -- so this module also
    // holds a real Python reference (`g_active_pool_pyref`) for as long
    // as a pool is active, or the pointer could dangle the moment
    // Python's own last reference to the pool object went away. Always
    // goes through kir.pooled() (a context manager) on the Python side,
    // which guarantees clear_active_pool() runs even if the wrapped
    // code raises.
    static nb::object g_active_pool_pyref;

    m.def("set_active_pool", [](nb::object pool_obj) {
        set_active_pool(nb::cast<StoragePool*>(pool_obj));
        g_active_pool_pyref = pool_obj;
    });
    m.def("clear_active_pool", []() {
        set_active_pool(nullptr);
        g_active_pool_pyref = nb::object();
    });
    m.def("release_to_pool", [](StoragePool& pool, const Tensor& t) {
        // Storage that another tensor still uses (a reshape view, or the tensor a view was taken from) is not
        // recycled: handing it out again would overwrite the other tensor's values.
        if (t.storage_ptr()->aliased()) return;
        pool.release(t.storage_ptr());
    });

    // Backs kansai.no_grad() (python/kansai/__init__.py) -- a plain
    // bool, no pointer-lifetime dance like g_active_pool_pyref above
    // needs, since there's no object whose lifetime this has to keep
    // alive. Always toggled through that context manager on the Python
    // side, which guarantees the enabled flag is restored even if the
    // wrapped code raises.
    m.def("set_grad_enabled", &set_grad_enabled, nb::arg("enabled"));
    m.def("grad_enabled", &grad_enabled);

    // Attaches a GradNode whose backward_fn is a PYTHON callable --
    // every other op in this codebase attaches a GradNode from C++
    // with a C++ closure; this is the one general escape hatch letting
    // Python-level code (kansai.checkpoint, python/kansai/__init__.py)
    // do the same. `backward_fn` must accept one Tensor (grad_output,
    // matching `output`'s own shape) and return a list of Tensors, one
    // per entry in `inputs`, in the same order -- the exact contract
    // GradNode::backward_fn already has in C++ (Tensor.hpp), just
    // callable from the other side of the language boundary. The
    // closure re-acquires the GIL before calling back into Python --
    // needed defensively even though today's one caller (Tensor::backward,
    // never releasing the GIL itself) never actually invokes this with
    // it already released, since nothing guarantees that stays true of
    // every future caller.
    m.def("attach_custom_grad", [](Tensor& output, std::vector<Tensor> inputs, nb::callable backward_fn) {
        auto node = std::make_shared<GradNode>();
        node->name = "custom";
        node->inputs = std::move(inputs);
        node->backward_fn = [backward_fn](const Tensor& grad_output) -> std::vector<Tensor> {
            nb::gil_scoped_acquire gil;
            nb::object result = backward_fn(grad_output);
            return nb::cast<std::vector<Tensor>>(result);
        };
        output.set_grad_node(node);
        output.set_requires_grad(true);
    }, nb::arg("output"), nb::arg("inputs"), nb::arg("backward_fn"));

#ifdef KANSAI_HAS_METAL
    // Every one of these blocks on waitUntilCompleted internally (see
    // backend/metal/MetalOps.mm) -- without releasing the GIL here,
    // that wait would hold the GIL for its entire duration, and a
    // concurrent "cpu"-device Python thread could never even resume its
    // own bytecode, let alone overlap its own Accelerate call, during
    // that time. Metal's command queue is documented thread-safe for
    // concurrent command-buffer creation/submission (Apple's Metal Best
    // Practices Guide), so releasing the GIL here doesn't introduce a
    // new race -- state() (backend/metal/MetalOps.mm) is a function-
    // local static, whose first-call initialization C++11 already
    // guarantees is thread-safe.
    m.def("metal_available", &metal_available);
    m.def("metal_matmul", &metal_matmul, nb::arg("a"), nb::arg("b"), nb::call_guard<nb::gil_scoped_release>());
    m.def("metal_matmul_mps", &metal_matmul_mps, nb::arg("a"), nb::arg("b"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("metal_bias_relu", &metal_bias_relu, nb::arg("x"), nb::arg("bias"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("metal_add_bias", &metal_add_bias, nb::arg("x"), nb::arg("bias"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("metal_add", &metal_add, nb::arg("a"), nb::arg("b"), nb::call_guard<nb::gil_scoped_release>());
    m.def("metal_sub", &metal_sub, nb::arg("a"), nb::arg("b"), nb::call_guard<nb::gil_scoped_release>());
    m.def("metal_mul", &metal_mul, nb::arg("a"), nb::arg("b"), nb::call_guard<nb::gil_scoped_release>());
    m.def("metal_relu", &metal_relu, nb::arg("x"), nb::call_guard<nb::gil_scoped_release>());
    m.def("metal_fused_sub_square", &metal_fused_sub_square, nb::arg("a"), nb::arg("b"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("metal_sum", &metal_sum, nb::arg("x"), nb::call_guard<nb::gil_scoped_release>());
    m.def("metal_mean", &metal_mean, nb::arg("x"), nb::call_guard<nb::gil_scoped_release>());
    m.def("metal_elementwise_chain", &metal_elementwise_chain, nb::arg("x"), nb::arg("kinds"), nb::arg("biases"),
          nb::call_guard<nb::gil_scoped_release>());
    m.def("metal_conv2d", &metal_conv2d, nb::arg("x"), nb::arg("weight"), nb::arg("bias"),
          nb::arg("stride"), nb::arg("padding"), nb::call_guard<nb::gil_scoped_release>());
#else
    m.def("metal_available", []() { return false; });
#endif
}
