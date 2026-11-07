#include "kansai/TrainOps.hpp"
#include "kansai/backend/cpu/TrainOps.hpp"
#include "kansai/Compute.hpp"
#include "DTypeDispatch.hpp"

#include <memory>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <optional>
#include <string>

namespace kan {

namespace {

void require_f32(const Tensor& t, const char* op) {
    if (t.dtype() != DType::Float32)
        throw std::runtime_error(std::string(op) + ": float32 tensors only (got " + dtype_name(t.dtype()) + ")");
}

// Rows of a mask that broadcasts over the leading axes of x, or 0 if it does not.
int64_t mask_rows_for(const Tensor& x, const Tensor& mask) {
    std::vector<int64_t> ms = mask.shape();
    while (ms.size() > 1 && ms[0] == 1) ms.erase(ms.begin());
    const auto& xs = x.shape();
    if (ms.empty() || ms.size() > xs.size()) return 0;
    for (size_t i = 0; i < ms.size(); ++i)
        if (ms[ms.size() - 1 - i] != xs[xs.size() - 1 - i]) return 0;
    return mask.numel() / xs.back();
}

}  // namespace

Tensor fused_softmax(const Tensor& x, bool has_scale, float scale, const Tensor* mask) {
    if (x.dtype() != DType::Float32 || (mask && mask->dtype() != DType::Float32)) {
        // Low precision: the float32 kernel on float32 copies, rounded once to x's dtype. Its gradient comes from the
        // saved (rounded) output, as float32's does from its output, with no recomputed forward.
        detail::require_computable(x.dtype(), "fused_softmax");
        if (x.ndim() < 1 || (mask && (mask_rows_for(x, *mask) == 0 || (mask->requires_grad() && grad_enabled())))) {
            std::vector<Tensor> ins{x};
            if (mask) ins.push_back(*mask);
            const bool has_mask = mask != nullptr;
            return detail::lowp_apply(ins, x.dtype(), "fused_softmax", [has_scale, scale, has_mask](const std::vector<Tensor>& c) {
                return fused_softmax(c[0], has_scale, scale, has_mask ? &c[1] : nullptr);
            });
        }
        const int64_t n = x.shape().back();
        const int64_t rows = n ? x.numel() / n : 0;
        // with GPU compute on, the kernel reads and writes x's dtype itself (the same float32 arithmetic, the
        // result rounded once); otherwise float32's op on float32 copies
        Tensor y = Tensor::uninitialized(x.shape(), x.dtype());
        bool native;
        {
            detail::GradMode off(false);
            native = gpu_softmax_fwd(x, y, rows, n, has_scale, scale, mask, mask ? mask_rows_for(x, *mask) : 0);
            if (!native) {
                Tensor mask32;
                if (mask) mask32 = detail::f32_value(*mask);
                y = detail::value_as(fused_softmax(detail::f32_value(x), has_scale, scale, mask ? &mask32 : nullptr), x.dtype());
            }
        }
        if (x.requires_grad() && grad_enabled()) {
            auto node = std::make_shared<GradNode>();
            node->name = "softmax (low precision)";
            node->inputs = {x};
            Tensor yv = y.detach();   // a view without the node: capturing y itself would be a reference cycle
            DType xdt = x.dtype();
            node->backward_fn = [yv, rows, n, has_scale, scale, xdt](const Tensor& g) -> std::vector<Tensor> {
                detail::GradMode off(false);
                Tensor dxn = Tensor::uninitialized(yv.shape(), xdt);
                if (gpu_softmax_bwd(yv, g, dxn, rows, n, has_scale, scale)) return {dxn};
                Tensor y32 = detail::f32_value(yv), g32 = detail::f32_value(g);
                Tensor dx = Tensor::uninitialized(y32.shape());
                if (!gpu_softmax_bwd(y32, g32, dx, rows, n, has_scale, scale))
                    cpu::softmax_rows_bwd(y32.data_ptr(), g32.data_ptr(), dx.data_ptr(), rows, n, has_scale, scale);
                return {detail::value_as(dx, xdt)};
            };
            y.set_grad_node(node);
            y.set_requires_grad(true);
        }
        return y;
    }
    if (x.ndim() < 1) throw std::runtime_error("fused_softmax: needs at least one axis");
    int64_t mrows = 0;
    if (mask) {
        require_f32(*mask, "fused_softmax (mask)");
        mrows = mask_rows_for(x, *mask);
        if (mrows == 0 || (mask->requires_grad() && grad_enabled())) {
            // general broadcast or a learned mask: the composition handles both
            Tensor z = has_scale ? x.mul(Tensor::from_flat({scale}, {1})) : x;
            return z.add(*mask).softmax(static_cast<int64_t>(x.ndim()) - 1);
        }
    }
    const int64_t n = x.shape().back();
    const int64_t rows = n ? x.numel() / n : 0;
    Tensor out = Tensor::uninitialized(x.shape());
    if (!gpu_softmax_fwd(x, out, rows, n, has_scale, scale, mask, mrows))
        cpu::softmax_rows_fwd(x.data_ptr(), out.data_ptr(), rows, n, has_scale, scale, mask ? mask->data_ptr() : nullptr,
                              mrows);
    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "softmax";
        node->inputs = {x};
        // A detached view of the output (same storage, no grad node): capturing `out` itself would make the
        // node own the tensor that owns the node, a reference cycle that never frees.
        Tensor y = out.detach();
        node->backward_fn = [y, rows, n, has_scale, scale](const Tensor& g) -> std::vector<Tensor> {
            Tensor dx = Tensor::uninitialized(y.shape());
            if (!gpu_softmax_bwd(y, g, dx, rows, n, has_scale, scale))
                cpu::softmax_rows_bwd(y.data_ptr(), g.data_ptr(), dx.data_ptr(), rows, n, has_scale, scale);
            return {dx};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

namespace {
// the (tq, tk) additive mask of a causal attention: 0 where j <= i, -inf above
Tensor causal_mask(int64_t tq, int64_t tk) {
    std::vector<float> m(static_cast<size_t>(tq * tk));
    for (int64_t i = 0; i < tq; ++i)
        for (int64_t j = 0; j < tk; ++j) m[static_cast<size_t>(i * tk + j)] = j <= i ? 0.0f : -INFINITY;
    return Tensor::from_flat(m, {tq, tk});
}

// attention as separate ops: the reference the fused kernel replaces
Tensor attention_composed(const Tensor& q, const Tensor& k, const Tensor& v, float scale, const Tensor* mask, bool causal) {
    const int64_t nd = k.ndim();
    Tensor s = q.matmul(k.transpose(nd - 2, nd - 1));
    Tensor m;
    if (causal) {
        m = causal_mask(q.shape()[q.ndim() - 2], k.shape()[nd - 2]);
        if (mask) m = mask->add(m);
    } else if (mask) {
        m = *mask;
    }
    return fused_softmax(s, true, scale, (causal || mask) ? &m : nullptr).matmul(v);
}
}  // namespace

namespace {
// (..., t, heads * d) -> (..., heads, t, d), and back: the head split and merge of MultiHeadAttention
Tensor split_heads(const Tensor& x, int64_t heads) {
    std::vector<int64_t> s = x.shape();
    const int64_t last = s.back();
    s.back() = heads;
    s.push_back(last / heads);
    const int64_t nd = static_cast<int64_t>(s.size());
    return x.reshape(s).transpose(nd - 3, nd - 2);
}
Tensor merge_heads(const Tensor& x) {
    const int64_t nd = x.ndim();
    Tensor t = x.transpose(nd - 3, nd - 2);
    std::vector<int64_t> s(t.shape().begin(), t.shape().end() - 2);
    s.push_back(t.shape()[nd - 2] * t.shape()[nd - 1]);
    return t.reshape(s);
}
// each key/value head repeated for the heads / kv_heads query heads that read it: (..., kv, t, d) -> (..., heads, t, d)
Tensor repeat_kv(const Tensor& x, int64_t heads, int64_t kv_heads) {
    if (kv_heads == heads) return x;
    std::vector<int64_t> idx;
    for (int64_t h = 0; h < heads; ++h) idx.push_back(h / (heads / kv_heads));
    return x.index_select(x.ndim() - 3, idx);
}
Tensor attention_composed_heads(const Tensor& q, const Tensor& k, const Tensor& v, float scale, const Tensor* mask, bool causal,
                                int64_t heads, int64_t kv_heads) {
    if (heads <= 0) return attention_composed(q, k, v, scale, mask, causal);
    const int64_t kv = kv_heads > 0 ? kv_heads : heads;
    return merge_heads(attention_composed(split_heads(q, heads), repeat_kv(split_heads(k, kv), heads, kv),
                                          repeat_kv(split_heads(v, kv), heads, kv), scale, mask, causal));
}
}  // namespace

Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, float scale, const Tensor* mask, bool causal, int64_t heads,
                 int64_t kv_heads) {
    if (q.ndim() < 2 || k.ndim() != q.ndim() || v.ndim() != q.ndim())
        throw std::runtime_error("attention: q, k and v must have the same number of axes, at least 2");
    const int64_t nd = q.ndim(), tq = q.shape()[nd - 2], last = q.shape()[nd - 1], tk = k.shape()[nd - 2];
    if (kv_heads < 0 || (kv_heads > 0 && (heads <= 0 || heads % kv_heads != 0)))
        throw std::runtime_error("attention: kv_heads must divide heads");
    const int64_t kv_last = kv_heads > 0 ? last / heads * kv_heads : last;
    if (k.shape()[nd - 1] != kv_last || v.shape()[nd - 2] != tk || v.shape()[nd - 1] != kv_last ||
        !std::equal(q.shape().begin(), q.shape().end() - 2, k.shape().begin()) ||
        !std::equal(q.shape().begin(), q.shape().end() - 2, v.shape().begin()))
        throw std::runtime_error("attention: q (..., Tq, d), k and v (..., Tk, d) with equal leading axes");
    if (k.dtype() != q.dtype() || v.dtype() != q.dtype())
        throw std::runtime_error("attention: q, k and v must have one dtype");
    if (heads < 0 || (heads > 0 && last % heads != 0))
        throw std::runtime_error("attention: the last axis must be heads * d");
    const int64_t d = heads > 0 ? last / heads : last;
    // the scores' logical shape, (..., [heads,] tq, tk), which a mask broadcasts against
    std::vector<int64_t> sshape(q.shape().begin(), q.shape().end() - 2);
    if (heads > 0) sshape.push_back(heads);
    sshape.push_back(tq);
    sshape.push_back(tk);
    int64_t mrows = 0;
    if (mask) {
        std::vector<int64_t> ms = mask->shape();
        while (ms.size() > 1 && ms[0] == 1) ms.erase(ms.begin());
        bool ok = !ms.empty() && ms.size() <= sshape.size();
        for (size_t i = 0; ok && i < ms.size(); ++i) ok = ms[ms.size() - 1 - i] == sshape[sshape.size() - 1 - i];
        mrows = ok ? mask->numel() / tk : 0;
    }
    const bool fused_ok = !(mask && (mrows == 0 || (mask->requires_grad() && grad_enabled())));
    if (fused_ok) {
        Tensor o = Tensor::uninitialized(q.shape(), q.dtype());
        Tensor lse = Tensor::uninitialized({q.numel() / std::max<int64_t>(1, d)});
        if (gpu_attention_fwd(q, k, v, o, lse, mask, mrows, scale, causal, heads, kv_heads)) {
            if ((q.requires_grad() || k.requires_grad() || v.requires_grad()) && grad_enabled()) {
                auto node = std::make_shared<GradNode>();
                node->name = "attention (fused)";
                node->inputs = {q, k, v};
                Tensor qs = q, ks = k, vs = v, os = o.detach();   // a view without the node: no reference cycle
                std::optional<Tensor> ms = mask ? std::optional<Tensor>(*mask) : std::nullopt;
                node->backward_fn = [qs, ks, vs, os, lse, ms, mrows, scale, causal, heads, kv_heads](const Tensor& g) -> std::vector<Tensor> {
                    detail::GradMode off(false);
                    Tensor gd = detail::value_as(g, qs.dtype());
                    Tensor dq = Tensor::uninitialized(qs.shape(), qs.dtype()), dk = Tensor::uninitialized(ks.shape(), ks.dtype()),
                           dv = Tensor::uninitialized(vs.shape(), vs.dtype());
                    if (gpu_attention_bwd(qs, ks, vs, os, gd, lse, ms ? &*ms : nullptr, mrows, scale, causal, dq, dk, dv, heads, kv_heads))
                        return {dq, dk, dv};
                    // GPU compute was turned off since the forward: the composition's gradients
                    return detail::lowp_recompute_grads({qs, ks, vs}, g, [ms, scale, causal, heads, kv_heads](const std::vector<Tensor>& c) {
                        return attention_composed_heads(c[0], c[1], c[2], scale, ms ? &*ms : nullptr, causal, heads, kv_heads);
                    });
                };
                o.set_grad_node(node);
                o.set_requires_grad(true);
            }
            return o;
        }
    }
    return attention_composed_heads(q, k, v, scale, mask, causal, heads, kv_heads);
}

namespace {
// linear as separate ops, in the order nn.Linear, GELU and a residual connection apply them
Tensor linear_composed(const Tensor& x, const Tensor& w, const Tensor* bias, bool gelu, const Tensor* residual) {
    Tensor y = x.matmul(w);
    if (bias) y = y.add(*bias);
    if (gelu) y = y.gelu();
    if (residual) y = residual->add(y);
    return y;
}
}  // namespace

Tensor linear(const Tensor& x, const Tensor& w, const Tensor* bias, bool gelu, const Tensor* residual) {
    if (!bias && !gelu && !residual) return x.matmul(w);   // nothing to fuse
    const DType d = x.dtype();
    const bool lowp = d == DType::Float16 || d == DType::BFloat16;
    if (lowp && gpu_compute() && w.ndim() == 2 && x.ndim() >= 1 && x.shape().back() == w.shape()[0]) {
        std::vector<int64_t> os = x.shape();
        os.back() = w.shape()[1];
        const bool need = (x.requires_grad() || w.requires_grad() || (bias && bias->requires_grad()) ||
                           (residual && residual->requires_grad())) && grad_enabled();
        Tensor y = Tensor::uninitialized(os, d);
        Tensor pre = gelu && need ? Tensor::uninitialized(os, d) : Tensor();
        const bool shapes_ok = !residual || residual->shape() == os;
        if (shapes_ok && gpu_linear_lp(x, w, bias, gelu, residual, y, gelu && need ? &pre : nullptr)) {
            if (need) {
                auto node = std::make_shared<GradNode>();
                node->name = gelu ? "linear + gelu (fused)" : "linear (fused)";
                node->inputs = {x, w};
                if (bias) node->inputs.push_back(*bias);
                if (residual) node->inputs.push_back(*residual);
                Tensor xs = x, ws = w;
                std::optional<Tensor> bs = bias ? std::optional<Tensor>(*bias) : std::nullopt;
                std::optional<Tensor> rs = residual ? std::optional<Tensor>(*residual) : std::nullopt;
                // px, pw: x's and w's gradients accumulated so far (null: none), added in the products' epilogues
                auto grads = [xs, ws, bs, rs, gelu, pre](const Tensor& g, const Tensor* px, const Tensor* pw, char* fx,
                                                         char* fw) -> std::vector<Tensor> {
                    detail::GradMode off(false);
                    // Where a kernel can't run: the separate ops replayed in the operands' own dtypes and their own
                    // backward run, each with its own fallback -- the gradients the unfused graph gives, bit for bit.
                    const auto fallback = [&]() {
                        std::vector<Tensor> ins{xs, ws};
                        if (bs) ins.push_back(*bs);
                        if (rs) ins.push_back(*rs);
                        std::vector<Tensor> c;
                        for (const Tensor& t : ins) {
                            Tensor u = t.detach();
                            u.set_requires_grad(t.requires_grad());
                            c.push_back(u);
                        }
                        {
                            detail::GradMode on(true);   // also for backward: leaves keep gradients only with them on
                            Tensor yr = linear_composed(c[0], c[1], bs ? &c[2] : nullptr, gelu, rs ? &c[bs ? 3 : 2] : nullptr);
                            yr.backward(g);
                        }
                        std::vector<Tensor> grads;
                        for (size_t i = 0; i < c.size(); ++i) {
                            auto gi = c[i].grad();
                            grads.push_back(!ins[i].requires_grad() ? g : gi ? *gi : Tensor::zeros(ins[i].shape()));
                        }
                        return grads;
                    };
                    // the gradient at the product's output: through GELU from its saved input, as gelu's node does
                    Tensor dh = detail::value_as(g, xs.dtype());
                    if (gelu) {
                        Tensor t = Tensor::uninitialized(pre.shape(), pre.dtype());
                        if (!gpu_gelu_bwd(pre, dh, t)) return fallback();
                        dh = t;
                    }
                    const int64_t K = ws.shape()[0], N = ws.shape()[1], M = K ? xs.numel() / K : 0;
                    std::vector<Tensor> out{dh, dh};
                    bool folded_x = false, folded_w = false;
                    if (xs.requires_grad()) {   // dh @ w^T
                        Tensor t = Tensor::uninitialized(xs.shape(), xs.dtype());
                        if (px && gpu_gemm_lp_acc(dh, false, ws, true, t, M, K, N, 1, *px)) folded_x = true;
                        else if (!gpu_gemm_lp(dh, false, ws, true, t, M, K, N)) return fallback();
                        out[0] = t;
                    }
                    if (ws.requires_grad()) {   // x^T @ dh
                        Tensor t = Tensor::uninitialized(ws.shape(), ws.dtype());
                        if (pw && gpu_gemm_lp_acc(xs, true, dh, false, t, K, N, M, 1, *pw)) folded_w = true;
                        else if (!gpu_gemm_lp(xs, true, dh, false, t, K, N, M)) return fallback();
                        out[1] = t;
                    }

                    if (bs) {   // dh summed down to the bias's shape
                        Tensor t = bs->requires_grad() ? Tensor::uninitialized(bs->shape(), bs->dtype()) : dh;
                        if (bs->requires_grad() && !gpu_reduce_to(dh, t)) return fallback();
                        out.push_back(t);
                    }
                    if (rs) out.push_back(detail::value_as(g, rs->dtype()));   // the residual's: g itself
                    if (fx) *fx = folded_x;
                    if (fw) *fw = folded_w;
                    return out;
                };
                node->backward_fn = [grads](const Tensor& g) { return grads(g, nullptr, nullptr, nullptr, nullptr); };
                node->backward_acc_fn = [grads](const Tensor& g, const std::vector<Tensor>& partial, std::vector<char>& folded) {
                    return grads(g, partial[0].impl_ptr() ? &partial[0] : nullptr, partial[1].impl_ptr() ? &partial[1] : nullptr,
                                 &folded[0], &folded[1]);
                };
                y.set_grad_node(node);
                y.set_requires_grad(true);
            }
            return y;
        }
    }
    return linear_composed(x, w, bias, gelu, residual);
}

namespace {
// a LoRA projection as separate ops, as kansai.hf.Projection composes them
Tensor lora_composed(const Tensor& x, const Tensor& w, const Tensor* bias, const Tensor& a, const Tensor& b, const Tensor& scale,
                     const Tensor* residual) {
    Tensor y = linear(x, w, bias, false, nullptr).add(x.matmul(a).matmul(b).mul(scale));
    return residual ? residual->add(y) : y;
}
}  // namespace

Tensor lora_linear(const Tensor& x, const Tensor& w, const Tensor* bias, const Tensor& a, const Tensor& b, const Tensor& scale,
                   const Tensor* residual) {
    const DType d = x.dtype();
    const bool lowp = d == DType::Float16 || d == DType::BFloat16;
    bool fits = lowp && gpu_compute() && w.ndim() == 2 && a.ndim() == 2 && b.ndim() == 2 && x.ndim() >= 1 && scale.numel() == 1;
    for (const Tensor* t : {&w, &a, &b, &scale, bias, residual}) fits = fits && (!t || t->dtype() == d);
    if (fits) fits = x.shape().back() == w.shape()[0] && a.shape()[0] == w.shape()[0] && b.shape()[0] == a.shape()[1] &&
                     b.shape()[1] == w.shape()[1] && !scale.requires_grad();
    std::vector<int64_t> os = x.shape(), us = x.shape();
    if (fits) {
        os.back() = w.shape()[1];
        us.back() = a.shape()[1];
        fits = !residual || residual->shape() == os;
    }
    if (fits) {
        const int64_t K = w.shape()[0], N = w.shape()[1], r = a.shape()[1], rows = K ? x.numel() / K : 0;
        const float sc = scale.to_vector()[0];   // a constant the GPU never writes: no wait
        Tensor u = Tensor::uninitialized(us, d), t = Tensor::uninitialized(os, d), y = Tensor::uninitialized(os, d);
        // u = x A; t = round(round(u B) * scale); y = residual + (round(round(x W) + bias) + t): the separate ops' roundings
        if (gpu_gemm_lp(x, false, a, false, u, rows, r, K) && gpu_gemm_lp_epi(u, false, b, false, t, rows, N, r, nullptr, nullptr, nullptr, &sc) &&
            gpu_gemm_lp_epi(x, false, w, false, y, rows, N, K, bias, &t, residual, nullptr)) {
            const bool need = (x.requires_grad() || w.requires_grad() || a.requires_grad() || b.requires_grad() ||
                               (bias && bias->requires_grad()) || (residual && residual->requires_grad())) && grad_enabled();
            if (need) {
                auto node = std::make_shared<GradNode>();
                node->name = "lora_linear (fused)";
                // inputs in this order: x, w, a, b, [bias], [residual]
                node->inputs = {x, w, a, b};
                if (bias) node->inputs.push_back(*bias);
                if (residual) node->inputs.push_back(*residual);
                std::optional<Tensor> bs = bias ? std::optional<Tensor>(*bias) : std::nullopt;
                std::optional<Tensor> rs = residual ? std::optional<Tensor>(*residual) : std::nullopt;
                Tensor xs = x, ws = w, as = a, bv = b, sv = scale;
                auto grads = [xs, ws, as, bv, sv, bs, rs, u, K, N, r, rows](const Tensor& g, const std::vector<Tensor>* partial,
                                                                              std::vector<char>* folded) -> std::vector<Tensor> {
                    detail::GradMode off(false);
                    const auto part = [&](size_t i) -> const Tensor* {
                        return partial && (*partial)[i].impl_ptr() ? &(*partial)[i] : nullptr;
                    };
                    const auto fallback = [&]() {   // the separate ops replayed and differentiated, each with its own fallback
                        std::vector<Tensor> ins{xs, ws, as, bv};
                        if (bs) ins.push_back(*bs);
                        if (rs) ins.push_back(*rs);
                        std::vector<Tensor> c;
                        for (const Tensor& t : ins) {
                            Tensor v = t.detach();
                            v.set_requires_grad(t.requires_grad());
                            c.push_back(v);
                        }
                        {
                            detail::GradMode on(true);
                            Tensor yr = lora_composed(c[0], c[1], bs ? &c[4] : nullptr, c[2], c[3], sv, rs ? &c[bs ? 5 : 4] : nullptr);
                            yr.backward(g);
                        }
                        std::vector<Tensor> out;
                        for (size_t i = 0; i < c.size(); ++i) {
                            auto gi = c[i].grad();
                            out.push_back(!ins[i].requires_grad() ? g : gi ? *gi : Tensor::zeros(ins[i].shape()));
                        }
                        if (folded) std::fill(folded->begin(), folded->end(), 0);
                        return out;
                    };
                    const DType dt = xs.dtype();
                    if (g.dtype() != dt) return fallback();
                    std::vector<Tensor> out(4 + (bs ? 1 : 0) + (rs ? 1 : 0), g);
                    std::vector<char> f(out.size(), 0);
                    // the adapter's branch first, as the separate graph's walk reaches it first: dv = g * scale. Its two
                    // products (dv B^T and u^T dv, each with a side of rank r) fold the mul into their loads, with the
                    // mul's rounding; dv is written out only for a product the narrow kernel can't take.
                    const float sc = sv.to_vector()[0];   // a constant the GPU never writes: no wait
                    std::optional<Tensor> dv;
                    auto dv_ready = [&]() -> const Tensor* {
                        if (!dv) {
                            Tensor t = Tensor::uninitialized(g.shape(), dt);
                            if (!gpu_broadcast_binary(g, sv, t, 2)) return nullptr;
                            dv = t;
                        }
                        return &*dv;
                    };
                    Tensor du = Tensor::uninitialized(u.shape(), dt);
                    if (!gpu_gemm_lp_scaled(g, false, bv, true, du, rows, r, N, 0, sc, nullptr)) {
                        const Tensor* d = dv_ready();
                        if (!d || !gpu_gemm_lp(*d, false, bv, true, du, rows, r, N)) return fallback();
                    }
                    if (bv.requires_grad()) {   // u^T dv
                        Tensor t = Tensor::uninitialized(bv.shape(), dt);
                        const Tensor* p = part(3);
                        if (!gpu_gemm_lp_scaled(u, true, g, false, t, r, N, rows, 1, sc, p)) {
                            const Tensor* d = dv_ready();
                            if (!d || (p ? !gpu_gemm_lp_acc(u, true, *d, false, t, r, N, rows, 1, *p)
                                         : !gpu_gemm_lp(u, true, *d, false, t, r, N, rows)))
                                return fallback();
                        }
                        out[3] = t;
                        f[3] = p != nullptr;
                    }
                    if (as.requires_grad()) {   // x^T du
                        Tensor t = Tensor::uninitialized(as.shape(), dt);
                        const Tensor* p = part(2);
                        if (p ? !gpu_gemm_lp_acc(xs, true, du, false, t, K, r, rows, 1, *p) : !gpu_gemm_lp(xs, true, du, false, t, K, r, rows))
                            return fallback();
                        out[2] = t;
                        f[2] = p != nullptr;
                    }
                    if (xs.requires_grad()) {   // du a^T [+ partial], then + g w^T: the two contributions in the walk's order
                        Tensor t1 = Tensor::uninitialized(xs.shape(), dt), t2 = Tensor::uninitialized(xs.shape(), dt);
                        const Tensor* p = part(0);
                        if (p ? !gpu_gemm_lp_acc(du, false, as, true, t1, rows, K, r, 1, *p) : !gpu_gemm_lp(du, false, as, true, t1, rows, K, r))
                            return fallback();
                        if (!gpu_gemm_lp_acc(g, false, ws, true, t2, rows, K, N, 1, t1)) return fallback();
                        out[0] = t2;
                        f[0] = p != nullptr;
                    }
                    if (ws.requires_grad()) {   // x^T g
                        Tensor t = Tensor::uninitialized(ws.shape(), dt);
                        const Tensor* p = part(1);
                        if (p ? !gpu_gemm_lp_acc(xs, true, g, false, t, K, N, rows, 1, *p) : !gpu_gemm_lp(xs, true, g, false, t, K, N, rows))
                            return fallback();
                        out[1] = t;
                        f[1] = p != nullptr;
                    }
                    if (bs && bs->requires_grad()) {
                        Tensor t = Tensor::uninitialized(bs->shape(), dt);
                        if (!gpu_reduce_to(g, t)) return fallback();
                        out[4] = t;
                    }
                    if (rs) out[bs ? 5 : 4] = detail::value_as(g, rs->dtype());   // the residual's: g itself
                    if (folded) *folded = f;
                    return out;
                };
                node->backward_fn = [grads](const Tensor& g) { return grads(g, nullptr, nullptr); };
                node->backward_acc_fn = [grads](const Tensor& g, const std::vector<Tensor>& partial, std::vector<char>& folded) {
                    return grads(g, &partial, &folded);
                };
                y.set_grad_node(node);
                y.set_requires_grad(true);
            }
            return y;
        }
    }
    return lora_composed(x, w, bias, a, b, scale, residual);
}

Tensor layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps) {
    if (x.dtype() != DType::Float32 || weight.dtype() != DType::Float32 || bias.dtype() != DType::Float32) {
        for (const Tensor* t : {&x, &weight, &bias}) detail::require_computable(t->dtype(), "layer_norm");
        const DType out_dt = promote_types(x.dtype(), promote_types(weight.dtype(), bias.dtype()));
        // Low precision: float32's kernels on float32 copies, the output rounded once; backward from the saved input
        // and the float32 row statistics, with no recomputed forward.
        const int64_t n = x.ndim() ? x.shape().back() : 0;
        if (x.ndim() < 1 || weight.numel() != n || bias.numel() != n)
            throw std::runtime_error("layer_norm: weight and bias must have the last axis' size");
        const int64_t rows = n ? x.numel() / n : 0;
        Tensor y = Tensor::uninitialized(x.shape(), out_dt), mean = Tensor::uninitialized({rows}), rstd = Tensor::uninitialized({rows});
        if (!gpu_layer_norm_fwd(x, weight, bias, y, mean, rstd, rows, n, eps)) {   // native: each operand in its own dtype
            detail::GradMode off(false);
            Tensor x32 = detail::f32_value(x), w32 = detail::f32_value(weight), b32 = detail::f32_value(bias);
            Tensor out32 = Tensor::uninitialized(x.shape());
            if (!gpu_layer_norm_fwd(x32, w32, b32, out32, mean, rstd, rows, n, eps))
                cpu::layer_norm_fwd(x32.data_ptr(), w32.data_ptr(), b32.data_ptr(), out32.data_ptr(), mean.data_ptr(),
                                    rstd.data_ptr(), rows, n, eps);
            y = detail::value_as(out32, out_dt);
        }
        if ((x.requires_grad() || weight.requires_grad() || bias.requires_grad()) && grad_enabled()) {
            auto node = std::make_shared<GradNode>();
            node->name = "layer_norm (low precision)";
            node->inputs = {x, weight, bias};
            bool rw = weight.requires_grad(), rb = bias.requires_grad();
            Tensor xs = x, ws = weight;
            const DType bdt = bias.dtype();
            // px: x's gradient accumulated so far (null: none), added in the kernel when it can (*fx then set)
            auto grads = [xs, ws, bdt, mean, rstd, rows, n, rw, rb](const Tensor& g, const Tensor* px, char* fx) -> std::vector<Tensor> {
                detail::GradMode off(false);
                {   // native: dx and the weight's and bias's gradients written in their own dtypes
                    Tensor dx = Tensor::uninitialized(xs.shape(), xs.dtype());
                    Tensor dw = rw ? Tensor::uninitialized({n}, ws.dtype()) : g;
                    Tensor db = rb ? Tensor::uninitialized({n}, bdt) : g;
                    bool ok = px && gpu_layer_norm_bwd(xs, ws, mean, rstd, g, dx, rw ? &dw : nullptr, rb ? &db : nullptr, rows, n, px);
                    if (ok) *fx = 1;
                    else ok = gpu_layer_norm_bwd(xs, ws, mean, rstd, g, dx, rw ? &dw : nullptr, rb ? &db : nullptr, rows, n);
                    if (ok) {
                        // (a reshape only where the shape differs: a view would make the leaf's gradient a copy)
                        if (rw && dw.shape() != ws.shape()) dw = dw.reshape(ws.shape());
                        if (rb && db.shape() != ws.shape()) db = db.reshape(ws.shape());
                        return {dx, dw, db};
                    }
                }
                Tensor x32 = detail::f32_value(xs), w32 = detail::f32_value(ws), g32 = detail::f32_value(g);
                Tensor dx = Tensor::uninitialized(xs.shape());
                Tensor dw = rw ? Tensor::uninitialized({n}) : g;
                Tensor db = rb ? Tensor::uninitialized({n}) : g;
                if (!gpu_layer_norm_bwd(x32, w32, mean, rstd, g32, dx, rw ? &dw : nullptr, rb ? &db : nullptr, rows, n))
                    cpu::layer_norm_bwd(x32.data_ptr(), w32.data_ptr(), mean.data_ptr(), rstd.data_ptr(), g32.data_ptr(),
                                        dx.data_ptr(), rw ? dw.data_ptr() : nullptr, rb ? db.data_ptr() : nullptr, rows, n);
                if (rw) dw = detail::value_as(dw.reshape(ws.shape()), ws.dtype());
                if (rb) db = detail::value_as(db.reshape(ws.shape()), bdt);
                return {detail::value_as(dx, xs.dtype()), dw, db};
            };
            node->backward_fn = [grads](const Tensor& g) { return grads(g, nullptr, nullptr); };
            node->backward_acc_fn = [grads](const Tensor& g, const std::vector<Tensor>& partial, std::vector<char>& folded) {
                return grads(g, partial[0].impl_ptr() ? &partial[0] : nullptr, &folded[0]);
            };
            y.set_grad_node(node);
            y.set_requires_grad(true);
        }
        return y;
    }
    require_f32(x, "layer_norm");
    require_f32(weight, "layer_norm (weight)");
    require_f32(bias, "layer_norm (bias)");
    if (x.ndim() < 1) throw std::runtime_error("layer_norm: needs at least one axis");
    const int64_t n = x.shape().back();
    if (weight.numel() != n || bias.numel() != n)
        throw std::runtime_error("layer_norm: weight and bias must have the last axis' size (" + std::to_string(n) + ")");
    const int64_t rows = n ? x.numel() / n : 0;
    Tensor out = Tensor::uninitialized(x.shape());
    Tensor mean = Tensor::uninitialized({rows});
    Tensor rstd = Tensor::uninitialized({rows});
    if (!gpu_layer_norm_fwd(x, weight, bias, out, mean, rstd, rows, n, eps))
        cpu::layer_norm_fwd(x.data_ptr(), weight.data_ptr(), bias.data_ptr(), out.data_ptr(), mean.data_ptr(),
                            rstd.data_ptr(), rows, n, eps);
    if ((x.requires_grad() || weight.requires_grad() || bias.requires_grad()) && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "layer_norm";
        node->inputs = {x, weight, bias};
        bool rw = weight.requires_grad(), rb = bias.requires_grad();
        node->backward_fn = [x, weight, mean, rstd, rows, n, rw, rb](const Tensor& g) -> std::vector<Tensor> {
            Tensor dx = Tensor::uninitialized(x.shape());
            Tensor dw = rw ? Tensor::uninitialized({n}) : g;   // g: placeholder the walk skips
            Tensor db = rb ? Tensor::uninitialized({n}) : g;
            if (!gpu_layer_norm_bwd(x, weight, mean, rstd, g, dx, rw ? &dw : nullptr, rb ? &db : nullptr, rows, n))
                cpu::layer_norm_bwd(x.data_ptr(), weight.data_ptr(), mean.data_ptr(), rstd.data_ptr(), g.data_ptr(),
                                    dx.data_ptr(), rw ? dw.data_ptr() : nullptr, rb ? db.data_ptr() : nullptr, rows, n);
            if (rw) dw = dw.reshape(weight.shape());
            if (rb) db = db.reshape(weight.shape());
            return {dx, dw, db};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor cross_entropy_index(const Tensor& logits, const std::vector<int64_t>& targets) {
    if (logits.dtype() != DType::Float32) {
        // a float32 loss from low-precision logits; their gradient comes back in their own dtype
        detail::require_computable(logits.dtype(), "cross_entropy_index");
        if (logits.ndim() != 2) throw std::runtime_error("cross_entropy_index: logits must be (N, classes)");
        const int64_t rows = logits.shape()[0], V = logits.shape()[1];
        if (static_cast<int64_t>(targets.size()) != rows || rows == 0)
            throw std::runtime_error("cross_entropy_index: one target per row needed");
        for (int64_t t : targets)
            if (t < 0 || t >= V) throw std::runtime_error("cross_entropy_index: target out of range");
        // float32's kernels on a float32 copy of the logits (dropped after each pass); the row log-sum-exps are kept
        // in float32, so backward needs no recomputed forward
        Tensor lse = Tensor::uninitialized({rows});
        Tensor out = Tensor::zeros({1}, false);
        if (!gpu_cross_entropy_fwd(logits, targets, lse, out)) {   // native: the logits read in their own dtype
            Tensor l32 = detail::f32_value(logits);
            if (!gpu_cross_entropy_fwd(l32, targets, lse, out))
                out.data_ptr()[0] = static_cast<float>(cpu::cross_entropy_fwd(l32.data_ptr(), targets.data(), lse.data_ptr(), rows, V));
        }
        if (logits.requires_grad() && grad_enabled()) {
            auto node = std::make_shared<GradNode>();
            node->name = "cross_entropy_index (low precision)";
            node->inputs = {logits};
            Tensor ls = logits;
            node->backward_fn = [ls, targets, lse, rows, V](const Tensor& g) -> std::vector<Tensor> {
                detail::GradMode off(false);
                Tensor g32 = detail::f32_value(g);
                const float k = g32.data_ptr()[0] / static_cast<float>(rows);
                {
                    Tensor dn = Tensor::uninitialized(ls.shape(), ls.dtype());
                    if (gpu_cross_entropy_bwd(ls, targets, lse, k, dn)) return {dn};
                }
                Tensor l32 = detail::f32_value(ls);
                Tensor d = Tensor::uninitialized(ls.shape());
                if (!gpu_cross_entropy_bwd(l32, targets, lse, k, d))
                    cpu::cross_entropy_bwd(l32.data_ptr(), targets.data(), lse.data_ptr(), g32.data_ptr()[0], d.data_ptr(),
                                           rows, V);
                l32 = Tensor();
                return {detail::value_as(d, ls.dtype())};
            };
            out.set_grad_node(node);
            out.set_requires_grad(true);
        }
        return out;
    }
    if (logits.ndim() != 2) throw std::runtime_error("cross_entropy_index: logits must be (N, classes)");
    const int64_t rows = logits.shape()[0], V = logits.shape()[1];
    if (static_cast<int64_t>(targets.size()) != rows)
        throw std::runtime_error("cross_entropy_index: " + std::to_string(targets.size()) + " targets for " +
                                 std::to_string(rows) + " rows");
    for (int64_t t : targets)
        if (t < 0 || t >= V) throw std::runtime_error("cross_entropy_index: target out of range");
    if (rows == 0) throw std::runtime_error("cross_entropy_index: no rows");
    Tensor lse = Tensor::uninitialized({rows});
    Tensor out = Tensor::zeros({1}, false);
    if (!gpu_cross_entropy_fwd(logits, targets, lse, out))
        out.data_ptr()[0] = static_cast<float>(cpu::cross_entropy_fwd(logits.data_ptr(), targets.data(), lse.data_ptr(), rows, V));
    if (logits.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "cross_entropy_index";
        node->inputs = {logits};
        node->backward_fn = [logits, targets, lse, rows, V](const Tensor& g) -> std::vector<Tensor> {
            Tensor d = Tensor::uninitialized(logits.shape());
            const float k = g.data_ptr()[0] / static_cast<float>(rows);
            if (!gpu_cross_entropy_bwd(logits, targets, lse, k, d))
                cpu::cross_entropy_bwd(logits.data_ptr(), targets.data(), lse.data_ptr(), g.data_ptr()[0], d.data_ptr(),
                                       rows, V);
            return {d};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

void adam_step_(Tensor& p, const Tensor& grad, Tensor& m, Tensor& v, float b1, float one_minus_b1, float b2,
                float one_minus_b2, float eps, float lr_over_bc1, float inv_bc2, bool decay, float decay_alpha) {
    for (const Tensor* t : {static_cast<const Tensor*>(&p), &grad, static_cast<const Tensor*>(&m), static_cast<const Tensor*>(&v)})
        require_f32(*t, "adam_step_");
    const int64_t n = p.numel();
    if (grad.numel() != n || m.numel() != n || v.numel() != n)
        throw std::runtime_error("adam_step_: parameter, gradient and moments must have the same size");
    if (!gpu_adam_step(p, grad, m, v, b1, one_minus_b1, b2, one_minus_b2, eps, lr_over_bc1, inv_bc2, decay, decay_alpha))
        cpu::adam_step(p.data_ptr(), grad.data_ptr(), m.data_ptr(), v.data_ptr(), n, b1, one_minus_b1, b2, one_minus_b2,
                       eps, lr_over_bc1, inv_bc2, decay, decay_alpha);
}

void adam_step_mixed_(Tensor& p, const Tensor& grad, Tensor& m, Tensor& v, Tensor* master, Tensor* comp, float b1,
                      float one_minus_b1, float b2, float one_minus_b2, float eps, float lr_over_bc1, float inv_bc2,
                      bool decay, float decay_alpha, int rounding, uint64_t seed) {
    const auto ok = [](DType d) { return d == DType::Float32 || d == DType::Float16 || d == DType::BFloat16; };
    for (const Tensor* t : {static_cast<const Tensor*>(&p), &grad, static_cast<const Tensor*>(&m), static_cast<const Tensor*>(&v)})
        if (!ok(t->dtype()))
            throw std::runtime_error(std::string("adam_step_mixed_: float32, float16 or bfloat16 only (got ") +
                                     dtype_name(t->dtype()) + ")");
    const int64_t n = p.numel();
    if (grad.numel() != n || m.numel() != n || v.numel() != n)
        throw std::runtime_error("adam_step_mixed_: parameter, gradient and moments must have the same size");
    if (master && (master->dtype() != DType::Float32 || master->numel() != n))
        throw std::runtime_error("adam_step_mixed_: master must be float32 with the parameter's size");
    if (rounding < 0 || rounding > 2) throw std::runtime_error("adam_step_mixed_: rounding must be 0, 1 or 2");
    if (rounding == 1 && !master && p.dtype() == DType::Float16)
        throw std::runtime_error("adam_step_mixed_: stochastic rounding is for bfloat16 parameters (use a float32 master "
                                 "or Kahan for float16)");
    if (rounding == 2 && !master && p.dtype() != DType::Float32 &&
        (!comp || comp->dtype() != p.dtype() || comp->numel() != n))
        throw std::runtime_error("adam_step_mixed_: Kahan rounding needs comp, with the parameter's dtype and size");
    if (gpu_adam_mixed(p, grad, m, v, master, comp, b1, one_minus_b1, b2, one_minus_b2, eps, lr_over_bc1, inv_bc2, decay,
                       decay_alpha, rounding, seed))
        return;
    cpu::adam_step_mixed(p.raw_data(), static_cast<int>(p.dtype()), grad.raw_data(), static_cast<int>(grad.dtype()),
                         m.raw_data(), static_cast<int>(m.dtype()), v.raw_data(), static_cast<int>(v.dtype()),
                         master ? master->data_ptr() : nullptr, comp ? comp->raw_data() : nullptr, n, b1, one_minus_b1, b2,
                         one_minus_b2, eps, lr_over_bc1, inv_bc2, decay, decay_alpha,
                         static_cast<cpu::ParamRounding>(rounding), seed);
}

}  // namespace kan
