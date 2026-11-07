// Tensor methods for the building blocks of Llama-family decoders. The
// numerics live in backend/cpu/LlmOps.cpp; this file is shape checking,
// dtype dispatch and the GradNodes.

#include "DTypeDispatch.hpp"
#include "kansai/Tensor.hpp"
#include "kansai/Compute.hpp"
#include "kansai/backend/cpu/Cast.hpp"
#include "kansai/backend/cpu/LlmOps.hpp"
#include "kansai/backend/cpu/Ops.hpp"
#include "kansai/backend/cpu/Parallel.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace kan {

namespace {
bool lowp(DType d) { return d == DType::Float16 || d == DType::BFloat16; }
}  // namespace

Tensor Tensor::silu() const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "silu", [=](const Tensor& t) { return t.silu(); });
    const Tensor& x = *this;
    Tensor out = Tensor::zeros(x.shape(), false);
    cpu::silu_fwd(x.data_ptr(), out.data_ptr(), x.numel());
    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "silu";
        node->inputs = {x};
        node->backward_fn = [x](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor gx = Tensor::zeros(x.shape(), false);
            cpu::silu_bwd(x.data_ptr(), grad_output.data_ptr(), gx.data_ptr(), x.numel());
            return {gx};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::swiglu(const Tensor& up) const {
    if (lowp(dtype()) && up.dtype() == dtype() && up.shape() == shape() && gpu_compute()) {
        // natively on the GPU: read and written in their own dtype, the float32 expression in between
        Tensor y = Tensor::uninitialized(shape(), dtype());
        if (gpu_swiglu_fwd(*this, up, y)) {
            if ((requires_grad() || up.requires_grad()) && grad_enabled()) {
                auto node = std::make_shared<GradNode>();
                node->name = "swiglu (low precision)";
                node->inputs = {*this, up};
                Tensor gate = *this, upv = up;
                node->backward_fn = [gate, upv](const Tensor& g) -> std::vector<Tensor> {
                    detail::GradMode off(false);
                    Tensor dg = Tensor::uninitialized(gate.shape(), gate.dtype()), du = Tensor::uninitialized(gate.shape(), gate.dtype());
                    if (gpu_swiglu_bwd(gate, upv, g, dg, du)) return {dg, du};
                    return detail::lowp_recompute_grads({gate, upv}, g, [](const std::vector<Tensor>& c) { return c[0].swiglu(c[1]); });
                };
                y.set_grad_node(node);
                y.set_requires_grad(true);
            }
            return y;
        }
    }
    if (dtype() != DType::Float32 || up.dtype() != DType::Float32)
        return detail::promote_binary(*this, up, "swiglu", [](const Tensor& a, const Tensor& b) { return a.swiglu(b); });
    const Tensor& gate = *this;
    if (gate.shape() != up.shape()) throw std::runtime_error("swiglu: gate and up must have the same shape");
    Tensor out = Tensor::zeros(gate.shape(), false);
    cpu::swiglu_fwd(gate.data_ptr(), up.data_ptr(), out.data_ptr(), gate.numel());
    if ((gate.requires_grad() || up.requires_grad()) && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "swiglu";
        node->inputs = {gate, up};
        node->backward_fn = [gate, up](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor gg = Tensor::zeros(gate.shape(), false);
            Tensor gu = Tensor::zeros(gate.shape(), false);
            cpu::swiglu_bwd(gate.data_ptr(), up.data_ptr(), grad_output.data_ptr(), gg.data_ptr(), gu.data_ptr(),
                            gate.numel());
            return {gg, gu};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::rms_norm(const Tensor& weight, float eps) const {
    if (lowp(dtype()) && (lowp(weight.dtype()) || weight.dtype() == DType::Float32) && gpu_compute() && ndim() >= 1 &&
        weight.ndim() == 1 && weight.shape()[0] == shape().back()) {
        // natively on the GPU: x, the weight and the output in their own dtypes, the row statistics in float32
        const int64_t d = shape().back(), rows = numel() / std::max<int64_t>(d, 1);
        const DType out_dt = promote_types(dtype(), weight.dtype());
        Tensor y = Tensor::uninitialized(shape(), out_dt), inv = Tensor::uninitialized({rows});
        if (gpu_rms_norm_fwd(*this, weight, y, inv, rows, d, eps)) {
            if ((requires_grad() || weight.requires_grad()) && grad_enabled()) {
                auto node = std::make_shared<GradNode>();
                node->name = "rms_norm (low precision)";
                node->inputs = {*this, weight};
                Tensor xs = *this, ws = weight;
                node->backward_fn = [xs, ws, inv, rows, d, eps](const Tensor& g) -> std::vector<Tensor> {
                    detail::GradMode off(false);
                    Tensor dx = Tensor::uninitialized(xs.shape(), xs.dtype());
                    Tensor dw = ws.requires_grad() ? Tensor::uninitialized(ws.shape(), ws.dtype()) : g;
                    if (gpu_rms_norm_bwd(xs, ws, inv, g, dx, ws.requires_grad() ? &dw : nullptr, rows, d)) return {dx, dw};
                    return detail::lowp_recompute_grads({xs, ws}, g, [eps](const std::vector<Tensor>& c) { return c[0].rms_norm(c[1], eps); });
                };
                y.set_grad_node(node);
                y.set_requires_grad(true);
            }
            return y;
        }
    }
    if (dtype() != DType::Float32 || weight.dtype() != DType::Float32)
        return detail::promote_binary(*this, weight, "rms_norm",
                                      [eps](const Tensor& a, const Tensor& b) { return a.rms_norm(b, eps); });
    const Tensor& x = *this;
    if (x.ndim() < 1) throw std::runtime_error("rms_norm: input must have at least one dimension");
    int64_t d = x.shape().back();
    if (weight.ndim() != 1 || weight.shape()[0] != d)
        throw std::runtime_error("rms_norm: weight must be 1-D with length equal to the last dim of x");
    int64_t rows = x.numel() / std::max<int64_t>(d, 1);
    Tensor out = Tensor::zeros(x.shape(), false);
    std::vector<float> inv_rms(static_cast<size_t>(rows));
    cpu::rms_norm_fwd(x.data_ptr(), weight.data_ptr(), out.data_ptr(), inv_rms.data(), rows, d, eps);
    if ((x.requires_grad() || weight.requires_grad()) && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "rms_norm";
        node->inputs = {x, weight};
        node->backward_fn = [x, weight, inv_rms, rows, d](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor gx = Tensor::zeros(x.shape(), false);
            Tensor gw = Tensor::zeros(weight.shape(), false);
            cpu::rms_norm_bwd(x.data_ptr(), weight.data_ptr(), inv_rms.data(), grad_output.data_ptr(), gx.data_ptr(),
                              gw.data_ptr(), rows, d);
            return {gx, gw};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::rope(const Tensor& cos, const Tensor& sin, int64_t pos_offset, int64_t heads) const {
    if (heads > 0) {   // [..., S, heads * hd]: each head rotated at its row's position
        if (ndim() < 2 || shape().back() % heads != 0) throw std::runtime_error("rope: the last axis must be heads * head_dim");
        const int64_t hd = shape().back() / heads, S = shape()[ndim() - 2];
        if (lowp(dtype()) && gpu_compute() && hd % 2 == 0 && cos.dtype() == DType::Float32 && cos.ndim() == 2 &&
            cos.shape()[1] == hd / 2 && cos.shape()[0] >= pos_offset + S && sin.shape() == cos.shape() && pos_offset >= 0) {
            Tensor out = Tensor::uninitialized(shape(), dtype());
            if (gpu_rope(*this, cos, sin, out, S, heads, hd, pos_offset, false)) {
                if (requires_grad() && grad_enabled()) {
                    auto node = std::make_shared<GradNode>();
                    node->name = "rope (low precision)";
                    node->inputs = {*this};
                    node->backward_fn = [cos, sin, S, heads, hd, pos_offset](const Tensor& g) -> std::vector<Tensor> {
                        detail::GradMode off(false);
                        Tensor gx = Tensor::uninitialized(g.shape(), g.dtype());
                        if (gpu_rope(g, cos, sin, gx, S, heads, hd, pos_offset, true)) return {gx};
                        return {g.rope(cos, sin, pos_offset, heads)};   // unreachable in practice; see the CPU path below
                    };
                    out.set_grad_node(node);
                    out.set_requires_grad(true);
                }
                return out;
            }
        }
        // elsewhere: move the heads in front of the positions, rotate, and move them back
        std::vector<int64_t> s4(shape().begin(), shape().end() - 1);
        s4.push_back(heads);
        s4.push_back(hd);
        const int64_t nd = static_cast<int64_t>(s4.size());
        Tensor t = reshape(s4).transpose(nd - 3, nd - 2).rope(cos, sin, pos_offset).transpose(nd - 3, nd - 2);
        return t.reshape(shape());
    }
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "rope", [=](const Tensor& t) { return t.rope(cos, sin, pos_offset); });
    const Tensor& x = *this;
    if (x.ndim() < 2) throw std::runtime_error("rope: input must be shaped [..., S, head_dim]");
    int64_t hd = x.shape().back();
    int64_t S = x.shape()[x.ndim() - 2];
    if (hd % 2 != 0) throw std::runtime_error("rope: head_dim must be even");
    if (cos.dtype() != DType::Float32 || sin.dtype() != DType::Float32 || cos.ndim() != 2 || sin.ndim() != 2 ||
        cos.shape()[1] != hd / 2 || sin.shape()[1] != hd / 2 || cos.shape()[0] < pos_offset + S ||
        sin.shape()[0] < pos_offset + S || pos_offset < 0)
        throw std::runtime_error("rope: cos/sin must be float32 [max_pos, head_dim/2] covering positions [" +
                                 std::to_string(pos_offset) + ", " + std::to_string(pos_offset + S) + ")");
    int64_t outer = x.numel() / (S * hd);
    Tensor out = Tensor::zeros(x.shape(), false);
    cpu::rope_fwd(x.data_ptr(), cos.data_ptr(), sin.data_ptr(), out.data_ptr(), outer, S, hd, pos_offset);
    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "rope";
        node->inputs = {x};
        auto shape = x.shape();
        node->backward_fn = [shape, cos, sin, outer, S, hd, pos_offset](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor gx = Tensor::zeros(shape, false);
            cpu::rope_bwd(grad_output.data_ptr(), cos.data_ptr(), sin.data_ptr(), gx.data_ptr(), outer, S, hd,
                          pos_offset);
            return {gx};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

void Tensor::slice_assign_(int64_t dim, int64_t start, const Tensor& src_in) {
    if (requires_grad() && grad_enabled())
        throw std::runtime_error("slice_assign_: refusing to overwrite a tensor that requires grad (this is a "
                                 "cache-write primitive with no autograd)");
    int64_t nd = ndim();
    if (dim < 0 || dim >= nd) throw std::runtime_error("slice_assign_: dim out of range");
    Tensor src = src_in.dtype() == dtype() ? src_in : src_in.to(dtype());
    if (src.ndim() != nd) throw std::runtime_error("slice_assign_: rank mismatch");
    for (int64_t d = 0; d < nd; ++d)
        if (d != dim && src.shape()[d] != shape()[d])
            throw std::runtime_error("slice_assign_: shape mismatch on a non-assigned dim");
    int64_t len = src.shape()[dim];
    if (start < 0 || start + len > shape()[dim])
        throw std::runtime_error("slice_assign_: range [" + std::to_string(start) + ", " +
                                 std::to_string(start + len) + ") is outside the destination's extent " +
                                 std::to_string(shape()[dim]));
    if (len == 0) return;
    cpu::scatter_range_bytes(src.raw_data(), shape().data(), nd, dim, start, start + len, raw_data(),
                             static_cast<int64_t>(dtype_size(dtype())));
}

Tensor Tensor::causal_softmax(int64_t S, int64_t offset) const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "causal_softmax", [=](const Tensor& t) { return t.causal_softmax(S, offset); });
    const Tensor& x = *this;
    if (x.ndim() < 2) throw std::runtime_error("causal_softmax: input must be at least 2-D [..., rows, T]");
    int64_t T = x.shape().back();
    int64_t R = x.shape()[x.ndim() - 2];
    if (S <= 0 || R % S != 0) throw std::runtime_error("causal_softmax: row count must be a multiple of S");
    if (offset < 0) throw std::runtime_error("causal_softmax: negative offset");
    int64_t rows = x.numel() / std::max<int64_t>(T, 1);
    Tensor out = Tensor::zeros(x.shape(), false);
    cpu::causal_softmax_fwd(x.data_ptr(), out.data_ptr(), rows, T, S, offset);
    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "causal_softmax";
        node->inputs = {x};
        // A detached view of the output (same storage, no grad node), as in softmax: capturing `out` itself made
        // the node own the tensor that owns the node, a cycle that never freed (found fine-tuning Kimi K2, FT1).
        Tensor y = out.detach();
        node->backward_fn = [y, rows, T](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor gx = Tensor::zeros(y.shape(), false);
            cpu::causal_softmax_bwd(y.data_ptr(), grad_output.data_ptr(), gx.data_ptr(), rows, T);
            return {gx};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::decode_attention(const Tensor& qkv, Tensor& k_cache, Tensor& v_cache, const Tensor& q_cos,
                                const Tensor& q_sin, const Tensor& k_cos, const Tensor& k_sin, int64_t nh,
                                int64_t nkv, int64_t hd, int64_t pos, const Tensor* q_norm, const Tensor* k_norm,
                                float eps) {
    auto need_f32 = [](const Tensor& t, const char* what) {
        if (t.dtype() != DType::Float32)
            throw std::runtime_error(std::string("decode_attention: ") + what + " must be float32");
    };
    need_f32(qkv, "qkv"); need_f32(k_cache, "k_cache"); need_f32(v_cache, "v_cache");
    need_f32(q_cos, "q_cos"); need_f32(q_sin, "q_sin"); need_f32(k_cos, "k_cos"); need_f32(k_sin, "k_sin");
    if (grad_enabled() && (qkv.requires_grad() || k_cache.requires_grad() || v_cache.requires_grad()))
        throw std::runtime_error("decode_attention is inference-only (no gradient)");
    if (nh <= 0 || nkv <= 0 || nh % nkv != 0 || hd <= 0 || hd % 2 != 0)
        throw std::runtime_error("decode_attention: invalid head configuration");
    if (qkv.ndim() != 3 || qkv.shape()[2] != (nh + 2 * nkv) * hd)
        throw std::runtime_error("decode_attention: qkv must be [B, S, (nh + 2*nkv)*hd]");
    int64_t B = qkv.shape()[0], S = qkv.shape()[1];
    if (k_cache.ndim() != 4 || v_cache.shape() != k_cache.shape() || k_cache.shape()[0] != B ||
        k_cache.shape()[1] != nkv || k_cache.shape()[3] != hd)
        throw std::runtime_error("decode_attention: caches must be [B, nkv, max_len, hd] and match each other");
    int64_t max_len = k_cache.shape()[2];
    if (pos < 0 || pos + S > max_len) throw std::runtime_error("decode_attention: positions exceed the cache length");
    for (const Tensor* t : {&q_cos, &q_sin, &k_cos, &k_sin})
        if (t->ndim() != 2 || t->shape()[1] != hd / 2 || t->shape()[0] < pos + S)
            throw std::runtime_error("decode_attention: cos/sin tables must be [>= pos+S, hd/2]");
    const float* qn = nullptr;
    const float* kn = nullptr;
    if (q_norm || k_norm) {
        if (!q_norm || !k_norm || q_norm->dtype() != DType::Float32 || k_norm->dtype() != DType::Float32 ||
            q_norm->numel() != hd || k_norm->numel() != hd)
            throw std::runtime_error("decode_attention: q_norm and k_norm must both be float32 [hd]");
        qn = q_norm->data_ptr();
        kn = k_norm->data_ptr();
    }
    Tensor qbuf = Tensor::zeros({B * nh * S * hd}, false);
    Tensor out = Tensor::zeros({B, S, nh * hd}, false);
    cpu::decode_attention(qkv.data_ptr(), B, S, nh, nkv, hd, k_cache.data_ptr(), v_cache.data_ptr(), max_len, pos,
                          q_cos.data_ptr(), q_sin.data_ptr(), k_cos.data_ptr(), k_sin.data_ptr(), qn, kn, eps,
                          qbuf.data_ptr(), out.data_ptr());
    return out;
}

Tensor Tensor::causal_mask(int64_t S, int64_t T, int64_t offset) {
    Tensor m = Tensor::zeros({S, T}, false);
    float* p = m.data_ptr();
    for (int64_t i = 0; i < S; ++i)
        for (int64_t j = offset + i + 1; j < T; ++j) p[i * T + j] = -1e30f;
    return m;
}

Tensor Tensor::token_nll(const Tensor& logits_in, const std::vector<int64_t>& targets) {
    Tensor logits = logits_in.dtype() == DType::Float32 ? logits_in : logits_in.to(DType::Float32);
    if (logits.ndim() != 2) throw std::runtime_error("token_nll: logits must be 2-D (N, V)");
    int64_t N = logits.shape()[0], V = logits.shape()[1];
    if (static_cast<int64_t>(targets.size()) != N) throw std::runtime_error("token_nll: one target per row required");
    for (int64_t t : targets)
        if (t < 0 || t >= V) throw std::runtime_error("token_nll: target outside [0, V)");
    Tensor out = Tensor::zeros({N}, false);
    const float* L = logits.data_ptr();
    float* o = out.data_ptr();
    cpu::parallel_for(N, [&](int64_t i) {
        const float* row = L + i * V;
        float mx = row[0];
        for (int64_t j = 1; j < V; ++j) mx = std::max(mx, row[j]);
        double sum = 0.0;
        for (int64_t j = 0; j < V; ++j) sum += std::exp(static_cast<double>(row[j]) - mx);
        o[i] = static_cast<float>(std::log(sum) + mx - row[targets[i]]);
    });
    return out;
}

std::vector<int64_t> Tensor::argmax_rows(const Tensor& logits_in) {
    if (logits_in.dtype() != DType::Float32) throw std::runtime_error("argmax_rows: float32 logits required");
    if (logits_in.ndim() < 1) throw std::runtime_error("argmax_rows: need at least one dimension");
    const int64_t V = logits_in.shape().back();
    if (V <= 0) throw std::runtime_error("argmax_rows: empty rows");
    const int64_t rows = logits_in.numel() / V;
    std::vector<int64_t> out(static_cast<size_t>(rows));
    const float* L = logits_in.data_ptr();
    cpu::parallel_for(rows, [&](int64_t r) {
        const float* row = L + r * V;
        int64_t best = 0;
        float bv = row[0];
        for (int64_t j = 1; j < V; ++j)
            if (row[j] > bv) { bv = row[j]; best = j; }
        out[static_cast<size_t>(r)] = best;
    });
    return out;
}

}  // namespace kan
