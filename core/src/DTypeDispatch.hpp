#pragma once
// Internal (not installed) helpers for the dtype dispatch rule every
// Tensor op in Tensor.cpp follows -- see the comment in Tensor.hpp:
//
//   * Float32 operands: the existing kernels, untouched.
//   * float16 / bfloat16 / fp8 operands: the float32 op runs on float32
//     copies of the inputs and its result is rounded once to the promoted
//     input dtype (lowp_apply below). For the backward pass the graph keeps
//     only the inputs themselves, in their own 2-byte (or 1-byte) dtypes --
//     never the float32 copies or the float32 op's own saved tensors -- so a
//     model whose activations are bfloat16 stores them at half float32's
//     size. Backward makes float32 copies again, reruns the float32 op with
//     gradients on, and returns each input's gradient in that input's own
//     dtype. Every value is therefore exactly what the float32 op gives on
//     the upcast inputs, rounded once: deterministic, and the same in exact
//     (fixed-order) mode as the float32 op is.
//   * float64 and integer operands: arithmetic is NOT implemented (they
//     are storage/conversion dtypes for now) and the op throws a clear
//     error instead of quietly computing in float32 and handing back a
//     result that only LOOKS like double precision.
//
// The cost of keeping only the inputs is one extra forward of the op during
// backward. Matrix products, where that would be expensive, have their own
// path in Tensor::matmul (no recomputation).
//
// With GPU compute on, the ops a transformer uses (matmul, add, sub, gelu,
// transpose, index_select, layer_norm, fused_softmax, cross_entropy_index)
// skip the float32 copies: the GPU kernels read and write each operand in
// its own dtype and compute in float32 (Compute.hpp), which gives the same
// values -- the float32 op on the upcast inputs, rounded once -- without a
// conversion pass. A product there is the in-order float32 fma chain
// (gpu_gemm_lp), the fixed-order product's bits. Wherever a kernel can't run
// the op takes the path above, and a gradient comes from float32 copies
// (lowp_recompute_grads).

#include "kansai/Tensor.hpp"

#include <memory>
#include <string>
#include <vector>

namespace kan::detail {

inline void require_computable(DType dt, const char* op) {
    if (dt == DType::Float64)
        throw std::runtime_error(std::string(op) + ": float64 arithmetic is not implemented (float64 supports "
                                 "storage and conversion only) -- convert with .to(float32)");
    if (!dtype_is_floating(dt))
        throw std::runtime_error(std::string(op) + ": arithmetic on " + dtype_name(dt) +
                                 " tensors is not supported -- convert with .to(float32)");
}

// Sets grad mode for a scope and restores it after.
struct GradMode {
    bool prev;
    explicit GradMode(bool on) : prev(grad_enabled()) { set_grad_enabled(on); }
    ~GradMode() { set_grad_enabled(prev); }
    GradMode(const GradMode&) = delete;
    GradMode& operator=(const GradMode&) = delete;
};

// A float32 tensor with t's values and no graph: t's own storage when t is already float32.
inline Tensor f32_value(const Tensor& t) {
    if (t.dtype() == DType::Float32) return t.detach();
    GradMode off(false);
    return t.to(DType::Float32);
}

// t in dtype dt, with no graph.
inline Tensor value_as(const Tensor& t, DType dt) {
    if (t.dtype() == dt) return t;
    GradMode off(false);
    return t.to(dt);
}

// The gradients of the float32 op f for inputs `ins` (any float dtypes) and upstream gradient g: f rerun with gradients
// on, on float32 copies, and each input's gradient rounded to that input's dtype (g itself, as a placeholder, for an
// input that needs none). lowp_apply's backward; also the fallback of the native GPU paths when a kernel can't run.
template <class F>
std::vector<Tensor> lowp_recompute_grads(const std::vector<Tensor>& ins, const Tensor& g, F f) {
    std::vector<Tensor> c;
    c.reserve(ins.size());
    for (const Tensor& t : ins) {
        Tensor u = f32_value(t);
        u.set_requires_grad(t.requires_grad());
        c.push_back(u);
    }
    {
        GradMode on(true);   // also for backward: a leaf keeps its gradient only with gradients on
        Tensor y32 = f(c);
        y32.backward(f32_value(g));
    }
    std::vector<Tensor> grads;
    grads.reserve(ins.size());
    for (size_t i = 0; i < ins.size(); ++i) {
        if (!ins[i].requires_grad()) {
            grads.push_back(g);   // placeholder: never read
            continue;
        }
        auto gi = c[i].grad();
        Tensor gt = gi ? *gi : Tensor::zeros(ins[i].shape());
        grads.push_back(value_as(gt, ins[i].dtype()));
    }
    return grads;
}

// Runs the float32 op f on float32 copies of `ins` and returns its result rounded to out_dt. When an input needs a
// gradient and f's result is differentiable, the result gets one graph node that keeps only `ins`; its backward
// recomputes f in float32 and returns each input's gradient in that input's own dtype.
template <class F>
Tensor lowp_apply(const std::vector<Tensor>& ins, DType out_dt, const char* op, F f) {
    bool need = false;
    for (const Tensor& t : ins) need = need || t.requires_grad();
    need = need && grad_enabled();
    Tensor y;
    bool differentiable = false;
    {
        std::vector<Tensor> c;
        c.reserve(ins.size());
        for (const Tensor& t : ins) {
            Tensor u = f32_value(t);
            // gradients on only to learn whether f's result is differentiable (comparisons, say, never are)
            if (need && t.requires_grad()) u.set_requires_grad(true);
            c.push_back(u);
        }
        GradMode mode(need);
        Tensor y32 = f(c);
        differentiable = need && y32.requires_grad();
        y = value_as(y32, out_dt);
        if (y.impl_ptr() == y32.impl_ptr()) y = y32.detach();   // out_dt float32: a view without f's graph
    }
    if (differentiable) {
        auto node = std::make_shared<GradNode>();
        node->name = std::string(op) + " (low precision)";
        node->inputs = ins;
        node->backward_fn = [ins, f](const Tensor& g) -> std::vector<Tensor> { return lowp_recompute_grads(ins, g, f); };
        y.set_grad_node(node);
        y.set_requires_grad(true);
    }
    return y;
}

// Like lowp_apply, for float32 ops whose backward keeps no tensor values, only shapes or indices (add, sub, cat,
// slice): f runs once, with gradients on, on float32 copies; its node's backward is kept and the copies are dropped.
// Backward converts the upstream gradient to float32, runs that backward and rounds each gradient to its input's
// dtype. Nothing is recomputed. Only for ops whose float32 backward is known to capture no tensor.
template <class F>
Tensor lowp_apply_shapes(const std::vector<Tensor>& ins, DType out_dt, const char* op, F f) {
    bool need = false;
    for (const Tensor& t : ins) need = need || t.requires_grad();
    if (!(need && grad_enabled())) return lowp_apply(ins, out_dt, op, f);
    std::function<std::vector<Tensor>(const Tensor&)> bwd;
    Tensor y;
    {
        std::vector<Tensor> c;
        c.reserve(ins.size());
        for (const Tensor& t : ins) {
            Tensor u = f32_value(t);
            if (t.requires_grad()) u.set_requires_grad(true);
            c.push_back(u);
        }
        GradMode on(true);
        Tensor y32 = f(c);
        if (auto n32 = y32.grad_node()) bwd = n32->backward_fn;
        y = value_as(y32, out_dt);
        if (y.impl_ptr() == y32.impl_ptr()) y = y32.detach();
    }
    if (!bwd) return y;
    std::vector<DType> dts;
    std::vector<bool> rg;
    for (const Tensor& t : ins) {
        dts.push_back(t.dtype());
        rg.push_back(t.requires_grad());
    }
    auto node = std::make_shared<GradNode>();
    node->name = std::string(op) + " (low precision)";
    node->inputs = ins;
    node->backward_fn = [bwd, dts, rg](const Tensor& g) -> std::vector<Tensor> {
        GradMode off(false);
        std::vector<Tensor> gr = bwd(f32_value(g));
        for (size_t i = 0; i < gr.size() && i < dts.size(); ++i)
            if (rg[i]) gr[i] = value_as(gr[i], dts[i]);
        return gr;
    };
    y.set_grad_node(node);
    y.set_requires_grad(true);
    return y;
}

// Like lowp_apply, with an explicit backward instead of a recomputed forward: bwd(ins, g32) gets the inputs in their
// own dtypes and the upstream gradient in float32, and returns float32 gradients (a placeholder for an input that
// needs none); each is rounded to its input's dtype.
template <class F, class B>
Tensor lowp_apply_vjp(const std::vector<Tensor>& ins, DType out_dt, const char* op, F f, B bwd) {
    bool need = false;
    for (const Tensor& t : ins) need = need || t.requires_grad();
    need = need && grad_enabled();
    Tensor y;
    {
        GradMode off(false);
        std::vector<Tensor> c;
        c.reserve(ins.size());
        for (const Tensor& t : ins) c.push_back(f32_value(t));
        Tensor y32 = f(c);
        y = value_as(y32, out_dt);
        if (y.impl_ptr() == y32.impl_ptr()) y = y32.detach();
    }
    if (!need) return y;
    std::vector<bool> rg;
    for (const Tensor& t : ins) rg.push_back(t.requires_grad());
    auto node = std::make_shared<GradNode>();
    node->name = std::string(op) + " (low precision)";
    node->inputs = ins;
    node->backward_fn = [ins, bwd, rg](const Tensor& g) -> std::vector<Tensor> {
        GradMode off(false);
        std::vector<Tensor> gr = bwd(ins, f32_value(g));
        for (size_t i = 0; i < gr.size() && i < ins.size(); ++i)
            if (rg[i]) gr[i] = value_as(gr[i], ins[i].dtype());
        return gr;
    };
    y.set_grad_node(node);
    y.set_requires_grad(true);
    return y;
}

template <class F>
Tensor promote_unary(const Tensor& x, const char* op, F f) {
    require_computable(x.dtype(), op);
    return lowp_apply({x}, x.dtype(), op, [f](const std::vector<Tensor>& c) { return f(c[0]); });
}

template <class F>
Tensor promote_binary(const Tensor& a, const Tensor& b, const char* op, F f) {
    require_computable(a.dtype(), op);
    require_computable(b.dtype(), op);
    DType out = promote_types(a.dtype(), b.dtype());
    return lowp_apply({a, b}, out, op, [f](const std::vector<Tensor>& c) { return f(c[0], c[1]); });
}

// For ops whose result is float32 regardless of operand precision
// (comparisons produce 1.0/0.0; cross_entropy returns a float32 loss).
template <class F>
Tensor promote_binary_to_f32(const Tensor& a, const Tensor& b, const char* op, F f) {
    require_computable(a.dtype(), op);
    require_computable(b.dtype(), op);
    return lowp_apply({a, b}, DType::Float32, op, [f](const std::vector<Tensor>& c) { return f(c[0], c[1]); });
}

}  // namespace kan::detail
