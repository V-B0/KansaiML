#include "kansai/Tensor.hpp"
#include "kansai/TrainOps.hpp"
#include "kansai/Compute.hpp"
#include "kansai/backend/cpu/Cast.hpp"
#include "kansai/backend/cpu/Ops.hpp"
#include "DTypeDispatch.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <tuple>
#include <cstring>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace kan {

static int64_t numel_of(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

// Declared in Tensor.hpp (shared with GradOps.cpp -- see that
// declaration's own comment for why this moved out of being `static`
// here). NumPy-style right-aligned broadcasting: pads the shorter
// shape with implicit leading 1s, then each aligned pair of dims must
// either match or one of them must be 1 -- the standard rule, used
// here (rather than the fixed "(batch, features) + (features,)" bias
// case add() already special-cased before this existed) for any OTHER
// shape mismatch add/sub/mul now accept. Throws on an incompatible
// pair rather than silently picking one side, the same "fail loud"
// stance every other shape check in this file already takes.
std::vector<int64_t> broadcast_shapes(const std::vector<int64_t>& a, const std::vector<int64_t>& b,
                                       const char* op_name) {
    int64_t ra = static_cast<int64_t>(a.size()), rb = static_cast<int64_t>(b.size());
    int64_t out_rank = ra > rb ? ra : rb;
    std::vector<int64_t> out(static_cast<size_t>(out_rank));
    for (int64_t i = 0; i < out_rank; ++i) {
        int64_t ai = i - (out_rank - ra);
        int64_t bi = i - (out_rank - rb);
        int64_t av = (ai >= 0) ? a[ai] : 1;
        int64_t bv = (bi >= 0) ? b[bi] : 1;
        if (av != bv && av != 1 && bv != 1)
            throw std::runtime_error(std::string(op_name) + ": shapes are not broadcast-compatible");
        out[i] = av > bv ? av : bv;
    }
    return out;
}


// DType <-> cpu::Elem must agree numerically; backend/cpu can't include
// core's DType.hpp (it sits below core), so core pins the mapping here.
static_assert(static_cast<int>(DType::Float32) == static_cast<int>(cpu::Elem::F32), "DType/Elem drift");
static_assert(static_cast<int>(DType::Float16) == static_cast<int>(cpu::Elem::F16), "DType/Elem drift");
static_assert(static_cast<int>(DType::BFloat16) == static_cast<int>(cpu::Elem::BF16), "DType/Elem drift");
static_assert(static_cast<int>(DType::Float64) == static_cast<int>(cpu::Elem::F64), "DType/Elem drift");
static_assert(static_cast<int>(DType::Float8E4M3) == static_cast<int>(cpu::Elem::E4M3), "DType/Elem drift");
static_assert(static_cast<int>(DType::Float8E5M2) == static_cast<int>(cpu::Elem::E5M2), "DType/Elem drift");
static_assert(static_cast<int>(DType::Int8) == static_cast<int>(cpu::Elem::I8), "DType/Elem drift");
static_assert(static_cast<int>(DType::UInt8) == static_cast<int>(cpu::Elem::U8), "DType/Elem drift");
static_assert(static_cast<int>(DType::Int32) == static_cast<int>(cpu::Elem::I32), "DType/Elem drift");
static_assert(static_cast<int>(DType::Int64) == static_cast<int>(cpu::Elem::I64), "DType/Elem drift");

static cpu::Elem elem_of(DType dt) { return static_cast<cpu::Elem>(dt); }

void dtype_error(DType actual) {
    throw std::runtime_error(std::string("this operation requires a float32 tensor, got ") +
                              dtype_name(actual) + " (convert with .to(float32))");
}

int64_t Tensor::numel() const { return numel_of(impl_->shape); }

namespace {
thread_local StoragePool* g_active_pool = nullptr;
// Backs no_grad() (Tensor.hpp): thread_local for the same reason
// g_active_pool above is -- distributed.py's DeviceMesh dispatches
// real, concurrently-overlapping threads (see its own docstring), so
// a plain global here would race between them; each thread gets its
// own no_grad state instead, defaulting to grad-tracking enabled.
thread_local bool g_grad_enabled = true;
}

void set_active_pool(StoragePool* pool) { g_active_pool = pool; }

bool grad_enabled() { return g_grad_enabled; }
void set_grad_enabled(bool enabled) { g_grad_enabled = enabled; }

std::shared_ptr<GradNode> Tensor::grad_node() const { return impl_->grad_node; }
namespace {
// how a node's inputs refer to a tensor: a leaf that needs a gradient as itself, anything else by its storage-free twin
Tensor graph_handle(const Tensor& t) {
    TensorData* d = t.impl_ptr();
    if (!d || !d->storage) return t;                              // empty, or already a twin
    if (!d->grad_node && d->requires_grad) return t;              // a leaf whose .grad the backward walk sets
    if (!d->graph_twin) {
        auto twin = std::make_shared<TensorData>();
        twin->shape = d->shape;
        twin->dtype = d->dtype;
        twin->requires_grad = d->requires_grad;
        twin->grad_node = d->grad_node;
        d->graph_twin = twin;
    }
    return Tensor(d->graph_twin);
}
}  // namespace

void Tensor::set_grad_node(std::shared_ptr<GradNode> node) {
    if (node)
        for (Tensor& in : node->inputs) in = graph_handle(in);
    impl_->grad_node = std::move(node);
}

// ---------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------

Tensor Tensor::zeros(std::vector<int64_t> shape, bool requires_grad) {
    auto data = std::make_shared<TensorData>();
    data->shape = std::move(shape);
    int64_t n = numel_of(data->shape);
    size_t nbytes = static_cast<size_t>(n) * sizeof(float);
    data->storage = g_active_pool ? g_active_pool->acquire(nbytes)
                                   : std::make_shared<Storage>(nbytes);
    cpu::fill(static_cast<float*>(data->storage->data_nosync()), 0.0f, n);   // fresh memory: no GPU wait
    data->requires_grad = requires_grad;
    return Tensor(data);
}

Tensor Tensor::uninitialized(std::vector<int64_t> shape) {
    auto data = std::make_shared<TensorData>();
    data->shape = std::move(shape);
    size_t nbytes = static_cast<size_t>(numel_of(data->shape)) * sizeof(float);
    data->storage = g_active_pool ? g_active_pool->acquire(nbytes) : std::make_shared<Storage>(nbytes);
    return Tensor(data);
}

Tensor Tensor::uninitialized(std::vector<int64_t> shape, DType dt) {
    auto data = std::make_shared<TensorData>();
    data->shape = std::move(shape);
    data->dtype = dt;
    size_t nbytes = static_cast<size_t>(numel_of(data->shape)) * dtype_size(dt);
    data->storage = g_active_pool ? g_active_pool->acquire(nbytes) : std::make_shared<Storage>(nbytes);
    return Tensor(data);
}

Tensor Tensor::ones(std::vector<int64_t> shape, bool requires_grad) {
    Tensor t = zeros(std::move(shape), requires_grad);
    cpu::fill(t.data_ptr(), 1.0f, t.numel());
    return t;
}

Tensor Tensor::randn(std::vector<int64_t> shape, float std, bool requires_grad, uint64_t seed) {
    Tensor t = zeros(std::move(shape), requires_grad);
    std::mt19937 rng(seed ? seed : std::random_device{}());
    std::normal_distribution<float> dist(0.0f, std);
    float* p = t.data_ptr();
    for (int64_t i = 0; i < t.numel(); ++i) p[i] = dist(rng);
    return t;
}

Tensor Tensor::from_flat(std::vector<float> values, std::vector<int64_t> shape, bool requires_grad) {
    Tensor t = zeros(std::move(shape), requires_grad);
    if (static_cast<int64_t>(values.size()) != t.numel())
        throw std::runtime_error("from_flat: data length does not match shape");
    cpu::copy(values.data(), t.data_ptr(), t.numel());
    return t;
}


Tensor Tensor::empty(std::vector<int64_t> shape, DType dt, bool requires_grad) {
    if (dt == DType::Float32) return zeros(std::move(shape), requires_grad);
    auto data = std::make_shared<TensorData>();
    data->shape = std::move(shape);
    data->dtype = dt;
    size_t nbytes = static_cast<size_t>(numel_of(data->shape)) * dtype_size(dt);
    data->storage = g_active_pool ? g_active_pool->acquire(nbytes) : std::make_shared<Storage>(nbytes);
    std::memset(data->storage->data_nosync(), 0, nbytes);   // fresh memory: no GPU wait
    data->requires_grad = requires_grad;
    return Tensor(data);
}

Tensor Tensor::from_raw(const void* src, DType dt, std::vector<int64_t> shape) {
    Tensor t = empty(std::move(shape), dt, false);
    if (t.nbytes() > 0) std::memcpy(t.storage_ptr()->data_nosync(), src, t.nbytes());   // fresh memory: no GPU wait
    return t;
}

Tensor Tensor::from_storage(StoragePtr storage, DType dt, std::vector<int64_t> shape) {
    size_t need = static_cast<size_t>(numel_of(shape)) * dtype_size(dt);
    if (!storage || storage->nbytes() < need)
        throw std::runtime_error("from_storage: storage is smaller than shape * dtype requires");
    auto data = std::make_shared<TensorData>();
    data->shape = std::move(shape);
    data->dtype = dt;
    data->storage = std::move(storage);
    return Tensor(data);
}

Tensor Tensor::to(DType dt) const {
    if (dt == dtype()) return *this;
    Tensor out = Tensor::uninitialized(shape(), dt);
    if (!gpu_cast(*this, out)) cpu::cast(raw_data(), elem_of(dtype()), out.raw_data(), elem_of(dt), numel());
    if (requires_grad() && grad_enabled() && dtype_is_floating(dt) && dtype_is_floating(dtype())) {
        auto node = std::make_shared<GradNode>();
        node->name = "to";
        node->inputs = {*this};
        DType src_dt = dtype();
        node->backward_fn = [src_dt](const Tensor& grad_output) -> std::vector<Tensor> {
            return {grad_output.to(src_dt)};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

std::vector<double> Tensor::to_vector_f64() const {
    std::vector<double> out(static_cast<size_t>(numel()));
    cpu::cast(raw_data(), elem_of(dtype()), out.data(), cpu::Elem::F64, numel());
    return out;
}

std::vector<int64_t> Tensor::to_vector_i64() const {
    std::vector<int64_t> out(static_cast<size_t>(numel()));
    cpu::cast(raw_data(), elem_of(dtype()), out.data(), cpu::Elem::I64, numel());
    return out;
}

std::string Tensor::to_bytes() const {
    return std::string(static_cast<const char*>(raw_data()), nbytes());
}

Tensor Tensor::zeros_like(const Tensor& other) { return zeros(other.shape(), false); }
Tensor Tensor::ones_like(const Tensor& other) { return ones(other.shape(), false); }

// ---------------------------------------------------------------------
// Gradient bookkeeping
// ---------------------------------------------------------------------

std::optional<Tensor> Tensor::grad() const {
    if (!impl_->grad) return std::nullopt;
    return Tensor(impl_->grad);
}

void Tensor::zero_grad() { impl_->grad = nullptr; }

static void require_float_dtype_for_add(DType dt) {
    if (!dtype_is_floating(dt) || dt == DType::Float64)
        throw std::runtime_error(std::string("add_: unsupported dtype ") + dtype_name(dt));
}

void Tensor::add_(const Tensor& other, float alpha) {
    if (other.numel() != numel())
        throw std::runtime_error("add_: size mismatch");
    if (dtype() == DType::Float32 && other.dtype() == DType::Float32) {
        if (gpu_axpy(*this, other, alpha)) return;
        cpu::axpy_(data_ptr(), other.data_ptr(), alpha, numel());
        return;
    }
    // Mixed / low-precision in-place update (a bfloat16 parameter being
    // stepped by an optimizer): read-modify-write through float32 in
    // chunks, rounding to the destination dtype once per element. No
    // stochastic rounding -- a bfloat16 parameter can lose updates
    // smaller than its ulp, the standard reason real recipes keep a
    // float32 master copy.
    require_float_dtype_for_add(dtype());
    require_float_dtype_for_add(other.dtype());
    if (gpu_axpy_lowp(*this, other, alpha)) return;
    constexpr int64_t kChunk = 4096;
    float a[kChunk], b[kChunk];
    int64_t n = numel();
    int64_t es_this = static_cast<int64_t>(dtype_size(dtype()));
    int64_t es_other = static_cast<int64_t>(dtype_size(other.dtype()));
    char* this_bytes = static_cast<char*>(raw_data());
    const char* other_bytes = static_cast<const char*>(other.raw_data());
    for (int64_t off = 0; off < n; off += kChunk) {
        int64_t m = std::min<int64_t>(kChunk, n - off);
        cpu::cast(this_bytes + off * es_this, elem_of(dtype()), a, cpu::Elem::F32, m);
        cpu::cast(other_bytes + off * es_other, elem_of(other.dtype()), b, cpu::Elem::F32, m);
        cpu::axpy_(a, b, alpha, m);
        cpu::cast(a, cpu::Elem::F32, this_bytes + off * es_this, elem_of(dtype()), m);
    }
}

Tensor Tensor::detach() const {
    auto data = std::make_shared<TensorData>();
    data->storage = impl_->storage;
    data->shape = impl_->shape;
    data->dtype = impl_->dtype;
    data->requires_grad = false;
    // grad and grad_node both default-null (never copied) -- that's
    // exactly what "cut from the graph" means.
    return Tensor(data);
}

std::vector<float> Tensor::to_vector() const {
    std::vector<float> out(static_cast<size_t>(numel()));
    cpu::cast(raw_data(), elem_of(dtype()), out.data(), cpu::Elem::F32, numel());
    return out;
}

// ---------------------------------------------------------------------
// Ops — each computes the forward value with a raw cpu:: kernel, then (if
// any input requires grad) attaches a GradNode whose backward_fn is the
// op's vector-Jacobian product.
// ---------------------------------------------------------------------

namespace {
// a + b (or a - b) when either is float16/bfloat16: the float32 result rounded once to the promoted dtype. Same shape
// and dtype (a residual connection): the gradients are g and g (or -g), with no conversion of g. Otherwise float32's
// own backward, which keeps only shapes, runs on the upstream gradient (lowp_apply_shapes).
// With GPU compute on: the GPU's kernel reads each operand and writes the result in their own dtypes (the float32
// arithmetic, rounded once), and backward sums the gradient down to a broadcast operand's shape the same way; where a
// kernel can't run, the float32 op's gradients from float32 copies (lowp_recompute_grads). Empty for broadcasting
// subtraction and for shapes where both operands broadcast.
std::optional<Tensor> lowp_gpu_add_sub(const Tensor& a, const Tensor& b, bool sub, DType out) {
    const bool same = a.shape() == b.shape();
    if (sub && !same) return std::nullopt;
    const std::vector<int64_t> os = same ? a.shape() : broadcast_shapes(a.shape(), b.shape(), "add");
    if (os != a.shape() && os != b.shape()) return std::nullopt;
    Tensor y = Tensor::uninitialized(os, out);
    if (!gpu_broadcast_binary(a, b, y, sub ? 1 : 0)) return std::nullopt;
    const bool ra = a.requires_grad(), rb = b.requires_grad();
    if ((ra || rb) && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = sub ? "sub (low precision)" : "add (low precision)";
        node->inputs = {a, b};
        // the gradients depend on the operands' shapes and dtypes, never their values: keep only those, so the node
        // doesn't hold its inputs alive until backward (a LoRA projection's sums would otherwise all stay resident)
        const std::vector<int64_t> as = a.shape(), bs = b.shape();
        const DType adt = a.dtype(), bdt = b.dtype();
        node->backward_fn = [as, bs, adt, bdt, ra, rb, sub](const Tensor& g) -> std::vector<Tensor> {
            detail::GradMode off(false);
            // an operand's gradient: g where it has g's shape, else g summed down to its shape; in its own dtype
            auto one = [&](const std::vector<int64_t>& shape, DType dt, bool neg) -> std::optional<Tensor> {
                if (shape == g.shape() && !neg) return detail::value_as(g, dt);
                Tensor t = Tensor::uninitialized(shape, dt);
                if (shape == g.shape()) {
                    if (gpu_broadcast_binary(g, Tensor::from_flat({-1.0f}, {1}), t, 2)) return t;   // -g, exact
                    return std::nullopt;
                }
                if (gpu_reduce_to(g, t)) return t;
                return std::nullopt;
            };
            std::optional<Tensor> ga = ra ? one(as, adt, false) : std::optional<Tensor>(g);
            std::optional<Tensor> gb = rb ? one(bs, bdt, sub) : std::optional<Tensor>(g);
            if (ga && gb) return {*ga, *gb};
            // the float32 op's gradients, from stand-ins of the operands' shapes (their values don't enter)
            Tensor za = Tensor::zeros(as, false), zb = Tensor::zeros(bs, false);
            if (adt != DType::Float32) za = za.to(adt);
            if (bdt != DType::Float32) zb = zb.to(bdt);
            za.set_requires_grad(ra);
            zb.set_requires_grad(rb);
            return detail::lowp_recompute_grads({za, zb}, g, [sub](const std::vector<Tensor>& c) {
                return sub ? c[0].sub(c[1]) : c[0].add(c[1]);
            });
        };
        y.set_grad_node(node);
        y.set_requires_grad(true);
    }
    return y;
}

Tensor lowp_add_sub(const Tensor& a, const Tensor& b, bool sub) {
    const char* op = sub ? "sub" : "add";
    detail::require_computable(a.dtype(), op);
    detail::require_computable(b.dtype(), op);
    const DType out = promote_types(a.dtype(), b.dtype());
    if (gpu_compute())
        if (auto y = lowp_gpu_add_sub(a, b, sub, out)) return *y;
    if (a.shape() == b.shape() && a.dtype() == b.dtype() && a.dtype() == out) {
        Tensor y;
        {
            detail::GradMode off(false);
            Tensor a32 = detail::f32_value(a), b32 = detail::f32_value(b);
            y = detail::value_as(sub ? a32.sub(b32) : a32.add(b32), out);
        }
        const bool ra = a.requires_grad(), rb = b.requires_grad();
        if ((ra || rb) && grad_enabled()) {
            auto node = std::make_shared<GradNode>();
            node->name = sub ? "sub (low precision)" : "add (low precision)";
            node->inputs = {a, b};
            node->backward_fn = [out, sub, rb](const Tensor& g) -> std::vector<Tensor> {
                detail::GradMode off(false);
                Tensor ga = detail::value_as(g, out), gb = ga;
                if (sub && rb) gb = detail::value_as(detail::f32_value(g).mul(Tensor::from_flat({-1.0f}, {1})), out);
                return {ga, gb};
            };
            y.set_grad_node(node);
            y.set_requires_grad(true);
        }
        return y;
    }
    return detail::lowp_apply_shapes({a, b}, out, op, [sub](const std::vector<Tensor>& c) {
        return sub ? c[0].sub(c[1]) : c[0].add(c[1]);
    });
}
}  // namespace

Tensor Tensor::add(const Tensor& other) const {
    if (dtype() != DType::Float32 || other.dtype() != DType::Float32)
        return lowp_add_sub(*this, other, false);
    const Tensor& a = *this;
    const Tensor& b = other;

    // Three paths, fastest first: the fixed 2D bias case (its own
    // dedicated kernel, and what elementwise_fusion/the Metal backend's
    // fused_bias_relu/add_bias specifically pattern-match -- unchanged,
    // since real fused/GPU fast paths depend on this exact shape check
    // staying exactly what it was), an exact shape match (the other
    // pre-existing fast path), and -- new -- any other broadcast-
    // compatible shape pair, via the general kernel. See
    // broadcast_shapes's own comment for the rule; it throws if the
    // shapes don't broadcast at all.
    bool bias_broadcast = (b.ndim() == 1 && a.ndim() == 2 && a.shape()[1] == b.shape()[0]);
    bool exact = (a.shape() == b.shape());
    bool general_broadcast = !bias_broadcast && !exact;

    std::vector<int64_t> out_shape = general_broadcast ? broadcast_shapes(a.shape(), b.shape(), "add") : a.shape();

    Tensor out = Tensor::uninitialized(out_shape);
    if (gpu_broadcast_binary(a, b, out, 0)) {
    } else if (bias_broadcast)
        cpu::add_bias_broadcast(a.data_ptr(), b.data_ptr(), out.data_ptr(), a.shape()[0], a.shape()[1]);
    else if (exact)
        cpu::add(a.data_ptr(), b.data_ptr(), out.data_ptr(), a.numel());
    else
        cpu::add_broadcast(a.data_ptr(), a.shape().data(), a.ndim(), b.data_ptr(), b.shape().data(), b.ndim(),
                            out_shape.data(), static_cast<int64_t>(out_shape.size()), out.data_ptr());

    if ((a.requires_grad() || b.requires_grad()) && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "add";
        node->inputs = {a, b};
        auto a_shape = a.shape();
        auto b_shape = b.shape();
        bool ra = a.requires_grad(), rb = b.requires_grad();
        node->backward_fn = [bias_broadcast, general_broadcast, a_shape, b_shape, ra, rb](
                                 const Tensor& grad_output) -> std::vector<Tensor> {
            if (bias_broadcast) {
                Tensor grad_b = Tensor::zeros({grad_output.shape()[1]}, false);
                if (!gpu_reduce_to(grad_output, grad_b))
                    cpu::sum_over_batch(grad_output.data_ptr(), grad_b.data_ptr(), grad_output.shape()[0], grad_output.shape()[1]);
                return {grad_output, grad_b};
            }
            if (!general_broadcast) return {grad_output, grad_output};

            // General case: whichever operand didn't already have
            // grad_output's own shape got there by broadcasting, so its
            // gradient is grad_output summed back down over every axis
            // that broadcast -- reduce_to_shape is a no-op (single full
            // pass, no actual reduction) when a shape already matches,
            // but skip it outright in that case anyway rather than pay
            // for a copy neither operand needs.
            // (an operand that needs no gradient gets grad_output as a placeholder, which the walk skips)
            Tensor grad_a = (a_shape == grad_output.shape() || !ra)
                                 ? grad_output
                                 : Tensor::uninitialized(a_shape);
            if (ra && a_shape != grad_output.shape())
                if (!gpu_reduce_to(grad_output, grad_a)) cpu::reduce_to_shape(grad_output.data_ptr(), grad_output.shape().data(), grad_output.ndim(),
                                      a_shape.data(), static_cast<int64_t>(a_shape.size()), grad_a.data_ptr());
            Tensor grad_b = (b_shape == grad_output.shape() || !rb)
                                 ? grad_output
                                 : Tensor::uninitialized(b_shape);
            if (rb && b_shape != grad_output.shape())
                if (!gpu_reduce_to(grad_output, grad_b)) cpu::reduce_to_shape(grad_output.data_ptr(), grad_output.shape().data(), grad_output.ndim(),
                                      b_shape.data(), static_cast<int64_t>(b_shape.size()), grad_b.data_ptr());
            return {grad_a, grad_b};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::sub(const Tensor& other) const {
    if (dtype() != DType::Float32 || other.dtype() != DType::Float32)
        return lowp_add_sub(*this, other, true);
    const Tensor& a = *this;
    const Tensor& b = other;

    bool exact = (a.shape() == b.shape());
    std::vector<int64_t> out_shape = exact ? a.shape() : broadcast_shapes(a.shape(), b.shape(), "sub");

    Tensor out = Tensor::uninitialized(out_shape);
    if (gpu_broadcast_binary(a, b, out, 1)) {
    } else if (exact)
        cpu::sub(a.data_ptr(), b.data_ptr(), out.data_ptr(), a.numel());
    else
        cpu::sub_broadcast(a.data_ptr(), a.shape().data(), a.ndim(), b.data_ptr(), b.shape().data(), b.ndim(),
                            out_shape.data(), static_cast<int64_t>(out_shape.size()), out.data_ptr());

    if ((a.requires_grad() || b.requires_grad()) && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "sub";
        node->inputs = {a, b};
        auto a_shape = a.shape();
        auto b_shape = b.shape();
        bool ra = a.requires_grad(), rb = b.requires_grad();
        node->backward_fn = [exact, a_shape, b_shape, ra, rb](const Tensor& grad_output) -> std::vector<Tensor> {
            // (an operand that needs no gradient gets grad_output as a placeholder, which the walk skips)
            if (!rb) {
                Tensor grad_a = (a_shape == grad_output.shape()) ? grad_output : Tensor::uninitialized(a_shape);
                if (a_shape != grad_output.shape())
                    if (!gpu_reduce_to(grad_output, grad_a)) cpu::reduce_to_shape(grad_output.data_ptr(), grad_output.shape().data(), grad_output.ndim(),
                                          a_shape.data(), static_cast<int64_t>(a_shape.size()), grad_a.data_ptr());
                return {grad_a, grad_output};
            }
            Tensor neg = Tensor::zeros(grad_output.shape(), false);
            cpu::axpy_(neg.data_ptr(), grad_output.data_ptr(), -1.0f, grad_output.numel());
            if (exact) return {grad_output, neg};

            Tensor grad_a = (a_shape == grad_output.shape() || !ra) ? grad_output : Tensor::uninitialized(a_shape);
            if (ra && a_shape != grad_output.shape())
                if (!gpu_reduce_to(grad_output, grad_a)) cpu::reduce_to_shape(grad_output.data_ptr(), grad_output.shape().data(), grad_output.ndim(),
                                      a_shape.data(), static_cast<int64_t>(a_shape.size()), grad_a.data_ptr());
            Tensor grad_b = (b_shape == neg.shape()) ? neg : Tensor::uninitialized(b_shape);
            if (b_shape != neg.shape())
                if (!gpu_reduce_to(neg, grad_b)) cpu::reduce_to_shape(neg.data_ptr(), neg.shape().data(), neg.ndim(),
                                      b_shape.data(), static_cast<int64_t>(b_shape.size()), grad_b.data_ptr());
            return {grad_a, grad_b};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::mul(const Tensor& other) const {
    if ((dtype() != DType::Float32 || other.dtype() != DType::Float32) && gpu_compute() && other.dtype() == dtype() &&
        !other.requires_grad()) {
        // x * c for a float16/bfloat16 x and a constant c of its dtype that broadcasts to x's shape (a LoRA's scale, say):
        // natively on the GPU, the gradient g * c the same way -- the float32 op's values, rounded once, as before
        std::vector<int64_t> os;
        bool fits = true;
        try {
            os = broadcast_shapes(shape(), other.shape(), "mul");
        } catch (const std::exception&) {
            fits = false;
        }
        if (fits && os == shape()) {
            Tensor y = Tensor::uninitialized(os, dtype());
            if (gpu_broadcast_binary(*this, other, y, 2)) {
                if (requires_grad() && grad_enabled()) {
                    auto node = std::make_shared<GradNode>();
                    node->name = "mul (low precision)";
                    node->inputs = {*this, other};
                    // keeps the constant only: g * c needs no value of x
                    Tensor cv = other;
                    const std::vector<int64_t> xs = shape();
                    const DType xdt = dtype();
                    node->backward_fn = [cv, xs, xdt](const Tensor& g) -> std::vector<Tensor> {
                        detail::GradMode off(false);
                        Tensor gx = Tensor::uninitialized(xs, xdt);
                        if (g.dtype() == xdt && gpu_broadcast_binary(g, cv, gx, 2)) return {gx, g};
                        return {detail::value_as(detail::f32_value(g).mul(detail::f32_value(cv)), xdt), g};
                    };
                    y.set_grad_node(node);
                    y.set_requires_grad(true);
                }
                return y;
            }
        }
    }
    if (dtype() != DType::Float32 || other.dtype() != DType::Float32)
        return detail::promote_binary(*this, other, "mul", [](const Tensor& a, const Tensor& b) { return a.mul(b); });
    const Tensor& a = *this;
    const Tensor& b = other;

    bool exact = (a.shape() == b.shape());
    std::vector<int64_t> out_shape = exact ? a.shape() : broadcast_shapes(a.shape(), b.shape(), "mul");

    Tensor out = Tensor::uninitialized(out_shape);
    if (gpu_broadcast_binary(a, b, out, 2)) {
    } else if (exact)
        cpu::mul(a.data_ptr(), b.data_ptr(), out.data_ptr(), a.numel());
    else
        cpu::mul_broadcast(a.data_ptr(), a.shape().data(), a.ndim(), b.data_ptr(), b.shape().data(), b.ndim(),
                            out_shape.data(), static_cast<int64_t>(out_shape.size()), out.data_ptr());

    if ((a.requires_grad() || b.requires_grad()) && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "mul";
        node->inputs = {a, b};
        bool ra = a.requires_grad(), rb = b.requires_grad();
        node->backward_fn = [a, b, exact, out_shape, ra, rb](const Tensor& grad_output) -> std::vector<Tensor> {
            // An operand that needs no gradient gets grad_output as a placeholder, which the walk skips.
            if (exact) {
                Tensor grad_a = grad_output, grad_b = grad_output;
                if (ra) {
                    grad_a = Tensor::uninitialized(a.shape());
                    if (!gpu_broadcast_binary(grad_output, b, grad_a, 2))
                        cpu::mul(grad_output.data_ptr(), b.data_ptr(), grad_a.data_ptr(), a.numel());
                }
                if (rb) {
                    grad_b = Tensor::uninitialized(b.shape());
                    if (!gpu_broadcast_binary(grad_output, a, grad_b, 2))
                        cpu::mul(grad_output.data_ptr(), a.data_ptr(), grad_b.data_ptr(), a.numel());
                }
                return {grad_a, grad_b};
            }

            // General case: d/da(a*b) = grad_output * b, d/db(a*b) =
            // grad_output * a -- computed at the full broadcast shape
            // first (mul_broadcast handles b or a broadcasting up to
            // grad_output's own shape, exactly the forward op's own
            // logic run again), then reduced down to each operand's
            // real shape.
            Tensor grad_a = grad_output, grad_b = grad_output;
            if (ra) {
                Tensor grad_a_full = Tensor::uninitialized(out_shape);
                if (!gpu_broadcast_binary(grad_output, b, grad_a_full, 2))
                    cpu::mul_broadcast(grad_output.data_ptr(), grad_output.shape().data(), grad_output.ndim(),
                                        b.data_ptr(), b.shape().data(), b.ndim(),
                                        out_shape.data(), static_cast<int64_t>(out_shape.size()), grad_a_full.data_ptr());
                grad_a = (a.shape() == out_shape) ? grad_a_full : Tensor::uninitialized(a.shape());
                if (a.shape() != out_shape)
                    if (!gpu_reduce_to(grad_a_full, grad_a)) cpu::reduce_to_shape(grad_a_full.data_ptr(), out_shape.data(), static_cast<int64_t>(out_shape.size()),
                                          a.shape().data(), a.ndim(), grad_a.data_ptr());
            }
            if (rb) {
                Tensor grad_b_full = Tensor::uninitialized(out_shape);
                if (!gpu_broadcast_binary(grad_output, a, grad_b_full, 2))
                    cpu::mul_broadcast(grad_output.data_ptr(), grad_output.shape().data(), grad_output.ndim(),
                                        a.data_ptr(), a.shape().data(), a.ndim(),
                                        out_shape.data(), static_cast<int64_t>(out_shape.size()), grad_b_full.data_ptr());
                grad_b = (b.shape() == out_shape) ? grad_b_full : Tensor::uninitialized(b.shape());
                if (b.shape() != out_shape)
                    if (!gpu_reduce_to(grad_b_full, grad_b)) cpu::reduce_to_shape(grad_b_full.data_ptr(), out_shape.data(), static_cast<int64_t>(out_shape.size()),
                                          b.shape().data(), b.ndim(), grad_b.data_ptr());
            }
            return {grad_a, grad_b};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

namespace {
Tensor compare(const Tensor& a, const Tensor& b, const char* op_name,
               void (*broadcast_kernel)(const float*, const int64_t*, int64_t, const float*, const int64_t*,
                                         int64_t, const int64_t*, int64_t, float*)) {
    if (a.dtype() != DType::Float32 || b.dtype() != DType::Float32)
        return detail::promote_binary_to_f32(a, b, op_name, [=](const Tensor& x, const Tensor& y) {
            return compare(x, y, op_name, broadcast_kernel);
        });
    bool exact = (a.shape() == b.shape());
    std::vector<int64_t> out_shape = exact ? a.shape() : broadcast_shapes(a.shape(), b.shape(), op_name);
    Tensor out = Tensor::zeros(out_shape, false);
    broadcast_kernel(a.data_ptr(), a.shape().data(), a.ndim(), b.data_ptr(), b.shape().data(), b.ndim(),
                      out_shape.data(), static_cast<int64_t>(out_shape.size()), out.data_ptr());
    return out;
}
} // namespace

Tensor Tensor::gt(const Tensor& other) const { return compare(*this, other, "gt", cpu::greater_broadcast); }
Tensor Tensor::lt(const Tensor& other) const { return compare(*this, other, "lt", cpu::less_broadcast); }
Tensor Tensor::eq(const Tensor& other) const { return compare(*this, other, "eq", cpu::equal_broadcast); }

namespace {
// The gradients of a.matmul(b) for the upstream gradient g, all float32, in Tensor::matmul's three shape cases: two
// matrices; (..., M, K) @ (K, N); and the batched product with broadcasting. An operand that needs no gradient gets g
// as a placeholder, except in the batched case, which computes both.
std::vector<Tensor> matmul_grads(const Tensor& a, const Tensor& b, const Tensor& g, bool ra, bool rb) {
    if (a.ndim() == 2 && b.ndim() == 2) {
        int64_t M = a.shape()[0], K = a.shape()[1], N = b.shape()[1];
        Tensor grad_a = g, grad_b = g;  // placeholders for operands needing no gradient
        if (ra) {
            grad_a = Tensor::uninitialized({M, K});
            if (!gpu_gemm(g, false, b, true, grad_a, M, K, N))
                cpu::matmul_nt(g.data_ptr(), b.data_ptr(), grad_a.data_ptr(), M, N, K);
        }
        if (rb) {
            grad_b = Tensor::uninitialized({K, N});
            if (!gpu_gemm(a, true, g, false, grad_b, K, N, M))
                cpu::matmul_tn(a.data_ptr(), g.data_ptr(), grad_b.data_ptr(), M, K, N);
        }
        return {grad_a, grad_b};
    }
    if (b.ndim() == 2 && a.ndim() > 2) {
        int64_t K = a.shape().back(), N = b.shape()[1];
        int64_t rows = K ? a.numel() / K : 0;
        Tensor grad_a = g, grad_b = g;  // g: placeholder for an operand that needs no gradient
        if (ra) {
            grad_a = Tensor::uninitialized(a.shape());
            if (!gpu_gemm(g, false, b, true, grad_a, rows, K, N))
                cpu::matmul_nt(g.data_ptr(), b.data_ptr(), grad_a.data_ptr(), rows, N, K);
        }
        if (rb) {
            grad_b = Tensor::uninitialized({K, N});
            if (!gpu_gemm(a, true, g, false, grad_b, K, N, rows))
                cpu::matmul_tn(a.data_ptr(), g.data_ptr(), grad_b.data_ptr(), rows, K, N);
        }
        return {grad_a, grad_b};
    }
    int64_t M = a.shape()[a.ndim() - 2], K = a.shape()[a.ndim() - 1], N = b.shape()[b.ndim() - 1];
    std::vector<int64_t> a_batch(a.shape().begin(), a.shape().end() - 2);
    std::vector<int64_t> b_batch(b.shape().begin(), b.shape().end() - 2);
    std::vector<int64_t> out_batch = broadcast_shapes(a_batch, b_batch, "matmul");
    int64_t nbatch = 1;
    for (int64_t d : out_batch) nbatch *= d;
    const bool a_full = a_batch == out_batch, b_full = b_batch == out_batch;
    const auto& a_shape = a.shape();
    const auto& b_shape = b.shape();
    // grad_a_full (out_batch,M,K) = g (out_batch,M,N) @ b(out_batch,K,N)^T, at the FULL broadcast batch shape first,
    // reduced down to a's own (possibly smaller) batch shape afterward: the same "compute at the broadcast shape,
    // then reduce_to_shape" pattern general add/sub/mul broadcasting uses.
    std::vector<int64_t> full_a_shape = out_batch;
    full_a_shape.push_back(M);
    full_a_shape.push_back(K);
    Tensor grad_a_full = Tensor::uninitialized(full_a_shape);
    if (!(b_full && gpu_gemm(g, false, b, true, grad_a_full, M, K, N, nbatch)))
        cpu::batched_matmul_nt(g.data_ptr(), out_batch.data(), static_cast<int64_t>(out_batch.size()), b.data_ptr(),
                               b_batch.data(), static_cast<int64_t>(b_batch.size()), out_batch.data(),
                               static_cast<int64_t>(out_batch.size()), M, N, K, grad_a_full.data_ptr());

    std::vector<int64_t> full_b_shape = out_batch;
    full_b_shape.push_back(K);
    full_b_shape.push_back(N);
    Tensor grad_b_full = Tensor::uninitialized(full_b_shape);
    if (!(a_full && gpu_gemm(a, true, g, false, grad_b_full, K, N, M, nbatch)))
        cpu::batched_matmul_tn(a.data_ptr(), a_batch.data(), static_cast<int64_t>(a_batch.size()), g.data_ptr(),
                               out_batch.data(), static_cast<int64_t>(out_batch.size()), out_batch.data(),
                               static_cast<int64_t>(out_batch.size()), M, K, N, grad_b_full.data_ptr());

    Tensor grad_a = (a_shape == full_a_shape) ? grad_a_full : Tensor::zeros(a_shape, false);
    if (a_shape != full_a_shape)
        if (!gpu_reduce_to(grad_a_full, grad_a))
            cpu::reduce_to_shape(grad_a_full.data_ptr(), full_a_shape.data(), static_cast<int64_t>(full_a_shape.size()),
                                 a_shape.data(), a.ndim(), grad_a.data_ptr());
    Tensor grad_b = (b_shape == full_b_shape) ? grad_b_full : Tensor::zeros(b_shape, false);
    if (b_shape != full_b_shape)
        if (!gpu_reduce_to(grad_b_full, grad_b))
            cpu::reduce_to_shape(grad_b_full.data_ptr(), full_b_shape.data(), static_cast<int64_t>(full_b_shape.size()),
                                 b_shape.data(), b.ndim(), grad_b.data_ptr());
    return {grad_a, grad_b};
}
}  // namespace

namespace {
// A float16/bfloat16 product on the GPU, read and written in the operands' dtype (gpu_gemm_lp), for the shapes Linear
// layers and attention use: two matrices, (..., M, K) @ (K, N) folded into one product, and batched products whose
// leading axes are equal. Each output is the in-order float32 fma chain on the upcast operands, rounded once, and each
// gradient likewise. Empty where it doesn't apply (other shapes or dtypes, a product small enough for the CPU, a GPU
// without the kernel); a gradient that can't run natively comes from float32 copies, as before.
std::optional<Tensor> lowp_gpu_matmul(const Tensor& a, const Tensor& b) {
    if (a.dtype() != b.dtype() || a.ndim() < 2 || b.ndim() < 2) return std::nullopt;
    const int64_t K = a.shape().back(), N = b.shape().back();
    if (b.shape()[b.ndim() - 2] != K) return std::nullopt;   // the float32 path reports the error
    int64_t M = 0, batch = 1;
    if (b.ndim() == 2) {
        M = K ? a.numel() / K : 0;
    } else {
        if (a.ndim() != b.ndim() || !std::equal(a.shape().begin(), a.shape().end() - 2, b.shape().begin())) return std::nullopt;
        M = a.shape()[a.ndim() - 2];
        batch = M * K ? a.numel() / (M * K) : 0;
    }
    std::vector<int64_t> os = a.shape();
    os.back() = N;
    Tensor y = Tensor::uninitialized(os, a.dtype());
    if (!gpu_gemm_lp(a, false, b, false, y, M, N, K, batch)) return std::nullopt;
    const bool ra = a.requires_grad(), rb = b.requires_grad();
    if ((ra || rb) && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "matmul (low precision)";
        node->inputs = {a, b};
        Tensor av = a, bv = b;
        // pa, pb: the gradients accumulated so far for a and b (undefined: none, or don't fold); a product that adds
        // one in its epilogue sets fa / fb
        auto grads = [av, bv, ra, rb, M, N, K, batch](const Tensor& g, const Tensor* pa, const Tensor* pb, char* fa,
                                                      char* fb) -> std::vector<Tensor> {
            detail::GradMode off(false);
            Tensor ga = g, gb = g;   // g: placeholder for an operand that needs no gradient
            bool need_a = ra, need_b = rb;
            const bool same = g.dtype() == av.dtype();
            if (need_a) {   // g @ b^T
                Tensor t = Tensor::uninitialized(av.shape(), av.dtype());
                if (same && pa && gpu_gemm_lp_acc(g, false, bv, true, t, M, K, N, batch, *pa)) {
                    ga = t; need_a = false; *fa = 1;
                } else if (same && gpu_gemm_lp(g, false, bv, true, t, M, K, N, batch)) {
                    ga = t; need_a = false;
                }
            }
            if (need_b) {   // a^T @ g
                Tensor t = Tensor::uninitialized(bv.shape(), bv.dtype());
                if (same && pb && gpu_gemm_lp_acc(av, true, g, false, t, K, N, M, batch, *pb)) {
                    gb = t; need_b = false; *fb = 1;
                } else if (same && gpu_gemm_lp(av, true, g, false, t, K, N, M, batch)) {
                    gb = t; need_b = false;
                }
            }
            if (need_a || need_b) {
                auto grads = matmul_grads(detail::f32_value(av), detail::f32_value(bv), detail::f32_value(g), need_a, need_b);
                if (need_a) ga = detail::value_as(grads[0], av.dtype());
                if (need_b) gb = detail::value_as(grads[1], bv.dtype());
            }
            return {ga, gb};
        };
        node->backward_fn = [grads](const Tensor& g) { return grads(g, nullptr, nullptr, nullptr, nullptr); };
        node->backward_acc_fn = [grads](const Tensor& g, const std::vector<Tensor>& partial, std::vector<char>& folded) {
            const Tensor* pa = partial[0].impl_ptr() ? &partial[0] : nullptr;
            const Tensor* pb = partial[1].impl_ptr() ? &partial[1] : nullptr;
            return grads(g, pa, pb, &folded[0], &folded[1]);
        };
        y.set_grad_node(node);
        y.set_requires_grad(true);
    }
    return y;
}
}  // namespace

Tensor Tensor::matmul(const Tensor& other) const {
    if (dtype() != DType::Float32 || other.dtype() != DType::Float32) {
        if (gpu_compute())
            if (auto y = lowp_gpu_matmul(*this, other)) return *y;
        // Low precision: the float32 product of float32 copies, rounded once to the promoted dtype. The graph keeps
        // the operands in their own dtypes; backward computes both gradients from float32 copies of them directly
        // (no recomputed forward, unlike lowp_apply) and rounds each to its operand's dtype.
        detail::require_computable(dtype(), "matmul");
        detail::require_computable(other.dtype(), "matmul");
        const DType out_dt = promote_types(dtype(), other.dtype());
        Tensor y;
        {
            detail::GradMode off(false);
            y = detail::value_as(detail::f32_value(*this).matmul(detail::f32_value(other)), out_dt);
        }
        const bool ra = requires_grad(), rb = other.requires_grad();
        if ((ra || rb) && grad_enabled()) {
            auto node = std::make_shared<GradNode>();
            node->name = "matmul (low precision)";
            node->inputs = {*this, other};
            Tensor a = *this, b = other;
            node->backward_fn = [a, b, ra, rb](const Tensor& g) -> std::vector<Tensor> {
                detail::GradMode off(false);
                auto grads = matmul_grads(detail::f32_value(a), detail::f32_value(b), detail::f32_value(g), ra, rb);
                return {ra ? detail::value_as(grads[0], a.dtype()) : g, rb ? detail::value_as(grads[1], b.dtype()) : g};
            };
            y.set_grad_node(node);
            y.set_requires_grad(true);
        }
        return y;
    }
    const Tensor& a = *this;
    const Tensor& b = other;

    if (a.ndim() == 2 && b.ndim() == 2) {
        // The common case keeps its own exact, unchanged fast path --
        // no batch-broadcast bookkeeping, no behavior change from
        // before batched matmul existed.
        if (a.shape()[1] != b.shape()[0])
            throw std::runtime_error("matmul: incompatible shapes");

        int64_t M = a.shape()[0], K = a.shape()[1], N = b.shape()[1];
        Tensor out = Tensor::uninitialized({M, N});
        if (!gpu_gemm(a, false, b, false, out, M, N, K)) cpu::matmul(a.data_ptr(), b.data_ptr(), out.data_ptr(), M, K, N);

        if ((a.requires_grad() || b.requires_grad()) && grad_enabled()) {
            auto node = std::make_shared<GradNode>();
            node->name = "matmul";
            node->inputs = {a, b};
            bool ra = a.requires_grad(), rb = b.requires_grad();
            node->backward_fn = [a, b, ra, rb](const Tensor& grad_output) -> std::vector<Tensor> {
                return matmul_grads(a, b, grad_output, ra, rb);
            };
            out.set_grad_node(node);
            out.set_requires_grad(true);
        }
        return out;
    }

    // Batched path: at least one operand has rank > 2. The trailing two
    // dims of each are the real matrix dims (M,K) and (K,N); everything
    // before that broadcasts via the same NumPy-style rule add/sub/mul's
    // own broadcast_shapes already implements (a rank-2 operand simply
    // has an empty/rank-0 batch shape, which broadcasts against any
    // batch shape by reading its one matrix repeatedly -- the "a shared
    // weight applied across a batch" case).
    if (a.ndim() < 2 || b.ndim() < 2)
        throw std::runtime_error("matmul: both operands must be at least 2D");

    // (..., M, K) @ (K, N), every Linear layer on a batch of sequences: the leading axes fold into one
    // (rows, K) @ (K, N) product. Forward and both gradients are then single large GEMMs; the weight gradient
    // a^T @ g sums over all rows inside the GEMM instead of per-batch products reduced afterwards.
    if (b.ndim() == 2 && a.ndim() > 2) {
        int64_t K = a.shape().back(), N = b.shape()[1];
        if (b.shape()[0] != K) throw std::runtime_error("matmul: inner dimensions don't match");
        int64_t rows = K ? a.numel() / K : 0;
        std::vector<int64_t> out_shape = a.shape();
        out_shape.back() = N;
        Tensor out = Tensor::uninitialized(out_shape);
        if (!gpu_gemm(a, false, b, false, out, rows, N, K)) cpu::matmul(a.data_ptr(), b.data_ptr(), out.data_ptr(), rows, K, N);
        if ((a.requires_grad() || b.requires_grad()) && grad_enabled()) {
            auto node = std::make_shared<GradNode>();
            node->name = "matmul";
            node->inputs = {a, b};
            bool ra = a.requires_grad(), rb = b.requires_grad();
            node->backward_fn = [a, b, ra, rb](const Tensor& g) -> std::vector<Tensor> {
                return matmul_grads(a, b, g, ra, rb);
            };
            out.set_grad_node(node);
            out.set_requires_grad(true);
        }
        return out;
    }

    int64_t M = a.shape()[a.ndim() - 2], Ka = a.shape()[a.ndim() - 1];
    int64_t Kb = b.shape()[b.ndim() - 2], N = b.shape()[b.ndim() - 1];
    if (Ka != Kb)
        throw std::runtime_error("matmul: inner dimensions don't match");
    int64_t K = Ka;

    std::vector<int64_t> a_batch(a.shape().begin(), a.shape().end() - 2);
    std::vector<int64_t> b_batch(b.shape().begin(), b.shape().end() - 2);
    std::vector<int64_t> out_batch = broadcast_shapes(a_batch, b_batch, "matmul");

    std::vector<int64_t> out_shape = out_batch;
    out_shape.push_back(M);
    out_shape.push_back(N);

    Tensor out = Tensor::uninitialized(out_shape);
    // No broadcast between the batch axes (attention's per-head products): one batched GEMM on the GPU when enabled.
    int64_t nbatch = 1;
    for (int64_t d : out_batch) nbatch *= d;
    const bool a_full = a_batch == out_batch, b_full = b_batch == out_batch;
    if (!(a_full && b_full && gpu_gemm(a, false, b, false, out, M, N, K, nbatch)))
        cpu::batched_matmul(a.data_ptr(), a_batch.data(), static_cast<int64_t>(a_batch.size()), b.data_ptr(),
                             b_batch.data(), static_cast<int64_t>(b_batch.size()), out_batch.data(),
                             static_cast<int64_t>(out_batch.size()), M, K, N, out.data_ptr());

    if ((a.requires_grad() || b.requires_grad()) && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "matmul";
        node->inputs = {a, b};
        node->backward_fn = [a, b](const Tensor& grad_output) -> std::vector<Tensor> {
            return matmul_grads(a, b, grad_output, true, true);
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::relu() const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "relu", [=](const Tensor& t) { return t.relu(); });
    const Tensor& x = *this;
    Tensor out = Tensor::zeros(x.shape(), false);
    cpu::relu_fwd(x.data_ptr(), out.data_ptr(), x.numel());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "relu";
        node->inputs = {x};
        node->backward_fn = [x](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(x.shape(), false);
            cpu::relu_bwd(x.data_ptr(), grad_output.data_ptr(), grad_x.data_ptr(), x.numel());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::sum() const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "sum", [=](const Tensor& t) { return t.sum(); });
    const Tensor& x = *this;
    Tensor out = Tensor::zeros({1}, false);
    out.data_ptr()[0] = cpu::reduce_sum(x.data_ptr(), x.numel());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "sum";
        node->inputs = {x};
        node->backward_fn = [x](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(x.shape(), false);
            cpu::fill(grad_x.data_ptr(), grad_output.data_ptr()[0], grad_x.numel());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::conv2d(const Tensor& weight, const Tensor& bias, int64_t stride, int64_t padding) const {
    if (dtype() != DType::Float32 || weight.dtype() != DType::Float32 || bias.dtype() != DType::Float32) {
        detail::require_computable(dtype(), "conv2d");
        detail::require_computable(weight.dtype(), "conv2d");
        detail::require_computable(bias.dtype(), "conv2d");
        DType out_dt = promote_types(dtype(), weight.dtype());
        return to(DType::Float32).conv2d(weight.to(DType::Float32), bias.to(DType::Float32), stride, padding).to(out_dt);
    }
    const Tensor& x = *this;
    if (x.ndim() != 4)
        throw std::runtime_error("conv2d: input must be 4D (N, Cin, H, W)");
    if (weight.ndim() != 4)
        throw std::runtime_error("conv2d: weight must be 4D (Cout, Cin, kH, kW)");

    int64_t N = x.shape()[0], Cin = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
    int64_t Cout = weight.shape()[0], Cin_w = weight.shape()[1], kH = weight.shape()[2], kW = weight.shape()[3];
    if (Cin != Cin_w)
        throw std::runtime_error("conv2d: input and weight channel counts don't match");
    if (bias.numel() != Cout)
        throw std::runtime_error("conv2d: bias must have Cout elements");

    int64_t Hout = (H + 2 * padding - kH) / stride + 1;
    int64_t Wout = (W + 2 * padding - kW) / stride + 1;
    if (Hout <= 0 || Wout <= 0)
        throw std::runtime_error("conv2d: kernel/stride/padding produce a non-positive output size");
    int64_t HWout = Hout * Wout;
    int64_t colRows = Cin * kH * kW;

    Tensor out = Tensor::zeros({N, Cout, Hout, Wout}, false);

    // One im2col + one matmul per batch item -- reusing the exact matmul
    // kernel (Accelerate-backed on this platform) every other op in this
    // codebase already goes through, rather than a hand-written
    // convolution inner loop.
    std::vector<float> col(static_cast<size_t>(colRows * HWout));
    for (int64_t n = 0; n < N; ++n) {
        const float* xn = x.data_ptr() + n * Cin * H * W;
        float* yn = out.data_ptr() + n * Cout * HWout;
        cpu::im2col(xn, col.data(), Cin, H, W, kH, kW, stride, padding, Hout, Wout);
        cpu::matmul(weight.data_ptr(), col.data(), yn, Cout, colRows, HWout);
    }
    cpu::add_bias_nchw(out.data_ptr(), bias.data_ptr(), out.data_ptr(), N, Cout, HWout);

    if ((x.requires_grad() || weight.requires_grad() || bias.requires_grad()) && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "conv2d";
        node->inputs = {x, weight, bias};
        node->backward_fn = [x, weight, N, Cin, H, W, Cout, kH, kW, stride, padding, Hout, Wout, HWout,
                              colRows](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros({N, Cin, H, W}, false);
            Tensor grad_w = Tensor::zeros({Cout, Cin, kH, kW}, false);
            Tensor grad_b = Tensor::zeros({Cout}, false);

            cpu::sum_over_batch_and_spatial(grad_output.data_ptr(), grad_b.data_ptr(), N, Cout, HWout);

            std::vector<float> col(static_cast<size_t>(colRows * HWout));
            std::vector<float> dcol(static_cast<size_t>(colRows * HWout));
            std::vector<float> grad_w_step(static_cast<size_t>(Cout * colRows));

            for (int64_t n = 0; n < N; ++n) {
                const float* xn = x.data_ptr() + n * Cin * H * W;
                const float* dyn = grad_output.data_ptr() + n * Cout * HWout;
                float* dxn = grad_x.data_ptr() + n * Cin * H * W;

                // grad_w's im2col needs the SAME col matrix the forward
                // pass built for this batch item -- recomputed here
                // (not cached from forward) to keep this closure's only
                // captured state the inputs themselves, matching every
                // other op's backward_fn in this file.
                cpu::im2col(xn, col.data(), Cin, H, W, kH, kW, stride, padding, Hout, Wout);

                // grad_w += dy_flat(Cout,HWout) @ col(colRows,HWout)^T -> (Cout,colRows)
                cpu::matmul_nt(dyn, col.data(), grad_w_step.data(), Cout, HWout, colRows);
                cpu::axpy_(grad_w.data_ptr(), grad_w_step.data(), 1.0f, Cout * colRows);

                // dcol = weight_flat(Cout,colRows)^T @ dy_flat(Cout,HWout) -> (colRows,HWout)
                cpu::matmul_tn(weight.data_ptr(), dyn, dcol.data(), Cout, colRows, HWout);
                cpu::col2im(dcol.data(), dxn, Cin, H, W, kH, kW, stride, padding, Hout, Wout);
            }

            return {grad_x, grad_w, grad_b};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::max_pool2d(int64_t kernel_size, int64_t stride) const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "max_pool2d", [=](const Tensor& t) { return t.max_pool2d(kernel_size, stride); });
    const Tensor& x = *this;
    if (x.ndim() != 4)
        throw std::runtime_error("max_pool2d: input must be 4D (N, C, H, W)");

    int64_t N = x.shape()[0], C = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
    int64_t Hout = (H - kernel_size) / stride + 1;
    int64_t Wout = (W - kernel_size) / stride + 1;
    if (Hout <= 0 || Wout <= 0)
        throw std::runtime_error("max_pool2d: kernel_size/stride produce a non-positive output size");

    Tensor out = Tensor::zeros({N, C, Hout, Wout}, false);
    // Shared (not copied) into the backward_fn closure below -- cheap
    // (a refcount bump, not an N*C*Hout*Wout-sized copy) and correct,
    // since nothing else ever mutates this buffer after forward fills it.
    auto argmax = std::make_shared<std::vector<int64_t>>(static_cast<size_t>(N * C * Hout * Wout));
    cpu::maxpool2d_fwd(x.data_ptr(), out.data_ptr(), argmax->data(), N, C, H, W, kernel_size, stride, Hout, Wout);

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "max_pool2d";
        node->inputs = {x};
        auto x_shape = x.shape();
        node->backward_fn = [x_shape, argmax, N, C, H, W, Hout, Wout](
                                 const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(x_shape, false);
            cpu::maxpool2d_bwd(grad_output.data_ptr(), argmax->data(), grad_x.data_ptr(), N, C, H, W, Hout, Wout);
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::mean() const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "mean", [=](const Tensor& t) { return t.mean(); });
    const Tensor& x = *this;
    Tensor out = Tensor::zeros({1}, false);
    int64_t n = x.numel();
    out.data_ptr()[0] = cpu::reduce_sum(x.data_ptr(), n) / static_cast<float>(n);

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "mean";
        node->inputs = {x};
        node->backward_fn = [x, n](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(x.shape(), false);
            cpu::fill(grad_x.data_ptr(), grad_output.data_ptr()[0] / static_cast<float>(n), grad_x.numel());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::sqrt() const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "sqrt", [=](const Tensor& t) { return t.sqrt(); });
    const Tensor& x = *this;
    Tensor out = Tensor::zeros(x.shape(), false);
    cpu::sqrt_fwd(x.data_ptr(), out.data_ptr(), x.numel());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "sqrt";
        node->inputs = {x};
        // Captures a plain std::vector snapshot of out's VALUES, not
        // `out` itself -- see this file's own note by Tensor::exp's
        // fix for why: capturing `out` here would make this closure
        // (owned by out's own GradNode, which out.impl_ owns) hold a
        // reference back to out.impl_, a genuine shared_ptr cycle
        // nothing ever breaks. Semantically identical (out's values
        // never change after construction) at the cost of one extra
        // copy, the same trade sqrt_bwd's siblings below all make now.
        auto out_shape = out.shape();
        auto out_vals = out.to_vector();
        node->backward_fn = [out_shape, out_vals](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(out_shape, false);
            cpu::sqrt_bwd(out_vals.data(), grad_output.data_ptr(), grad_x.data_ptr(), grad_x.numel());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::reciprocal() const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "reciprocal", [=](const Tensor& t) { return t.reciprocal(); });
    const Tensor& x = *this;
    Tensor out = Tensor::zeros(x.shape(), false);
    cpu::reciprocal_fwd(x.data_ptr(), out.data_ptr(), x.numel());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "reciprocal";
        node->inputs = {x};
        // See sqrt()'s own fix above for why this is out.to_vector(),
        // not out itself: capturing `out` (which out's OWN GradNode
        // ends up owned by) creates a shared_ptr cycle refcounting
        // never breaks -- a real, permanent per-call leak this
        // project's own memory-scaling investigation caught.
        auto out_shape = out.shape();
        auto out_vals = out.to_vector();
        node->backward_fn = [out_shape, out_vals](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(out_shape, false);
            cpu::reciprocal_bwd(out_vals.data(), grad_output.data_ptr(), grad_x.data_ptr(), grad_x.numel());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::div(const Tensor& other) const {
    return this->mul(other.reciprocal());
}

Tensor Tensor::exp() const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "exp", [=](const Tensor& t) { return t.exp(); });
    const Tensor& x = *this;
    Tensor out = Tensor::zeros(x.shape(), false);
    cpu::exp_fwd(x.data_ptr(), out.data_ptr(), x.numel());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "exp";
        node->inputs = {x};
        // d/dx exp(x) = exp(x) = out -- exp's own vjp is exactly a
        // multiply by its own forward output, no dedicated bwd kernel
        // needed. Captures out.to_vector() (a plain data copy), NOT
        // `out` itself: `out`'s own GradNode -- this very closure --
        // is owned by out.impl_, so capturing `out` here would put a
        // second reference to out.impl_ INSIDE the closure that
        // out.impl_ itself owns: a genuine shared_ptr cycle (TensorData
        // -> GradNode -> captured Tensor -> the same TensorData)
        // nothing in this project ever breaks -- every differentiable
        // exp() call leaked its entire output permanently until this
        // fix (found via this project's own memory-scaling
        // investigation: softmax, used in every attention layer,
        // composes exp() internally, and Adam/AdamW's sqrt() call --
        // same bug, fixed alongside this one -- meant every training
        // step using either optimizer had been leaking this whole
        // project).
        auto out_shape = out.shape();
        auto out_vals = out.to_vector();
        node->backward_fn = [out_shape, out_vals](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(out_shape, false);
            cpu::mul(grad_output.data_ptr(), out_vals.data(), grad_x.data_ptr(), grad_x.numel());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::log() const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "log", [=](const Tensor& t) { return t.log(); });
    const Tensor& x = *this;
    Tensor out = Tensor::zeros(x.shape(), false);
    cpu::log_fwd(x.data_ptr(), out.data_ptr(), x.numel());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "log";
        node->inputs = {x};
        node->backward_fn = [x](const Tensor& grad_output) -> std::vector<Tensor> {
            // d/dx log(x) = 1/x -- composed from the existing
            // reciprocal kernel + mul rather than its own bwd kernel.
            Tensor recip_x = Tensor::zeros(x.shape(), false);
            cpu::reciprocal_fwd(x.data_ptr(), recip_x.data_ptr(), x.numel());
            Tensor grad_x = Tensor::zeros(x.shape(), false);
            cpu::mul(grad_output.data_ptr(), recip_x.data_ptr(), grad_x.data_ptr(), x.numel());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::tanh() const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "tanh", [=](const Tensor& t) { return t.tanh(); });
    const Tensor& x = *this;
    Tensor out = Tensor::zeros(x.shape(), false);
    cpu::tanh_fwd(x.data_ptr(), out.data_ptr(), x.numel());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "tanh";
        node->inputs = {x};
        // See exp()'s own fix above for the shared_ptr cycle this
        // avoids by capturing out.to_vector() rather than out itself.
        auto out_shape = out.shape();
        auto out_vals = out.to_vector();
        node->backward_fn = [out_shape, out_vals](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(out_shape, false);
            cpu::tanh_bwd(out_vals.data(), grad_output.data_ptr(), grad_x.data_ptr(), grad_x.numel());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::sigmoid() const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "sigmoid", [=](const Tensor& t) { return t.sigmoid(); });
    const Tensor& x = *this;
    Tensor out = Tensor::zeros(x.shape(), false);
    cpu::sigmoid_fwd(x.data_ptr(), out.data_ptr(), x.numel());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "sigmoid";
        node->inputs = {x};
        // See exp()'s own fix above for the shared_ptr cycle this
        // avoids by capturing out.to_vector() rather than out itself.
        auto out_shape = out.shape();
        auto out_vals = out.to_vector();
        node->backward_fn = [out_shape, out_vals](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(out_shape, false);
            cpu::sigmoid_bwd(out_vals.data(), grad_output.data_ptr(), grad_x.data_ptr(), grad_x.numel());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::gelu() const {
    if (dtype() != DType::Float32)
    {
        // low precision: gelu's gradient from the saved input, with no recomputed forward
        detail::require_computable(dtype(), "gelu");
        if (gpu_compute()) {   // natively on the GPU: read and written in x's dtype, float32 arithmetic
            Tensor y = Tensor::uninitialized(shape(), dtype());
            if (gpu_gelu_fwd(*this, y)) {
                if (requires_grad() && grad_enabled()) {
                    auto node = std::make_shared<GradNode>();
                    node->name = "gelu (low precision)";
                    node->inputs = {*this};
                    Tensor x = *this;
                    node->backward_fn = [x](const Tensor& g) -> std::vector<Tensor> {
                        detail::GradMode off(false);
                        Tensor dx = Tensor::uninitialized(x.shape(), x.dtype());
                        if (gpu_gelu_bwd(x, g, dx)) return {dx};
                        Tensor x32 = detail::f32_value(x), g32 = detail::f32_value(g);
                        Tensor d32 = Tensor::uninitialized(x32.shape());
                        cpu::gelu_bwd(x32.data_ptr(), g32.data_ptr(), d32.data_ptr(), x32.numel());
                        return {detail::value_as(d32, x.dtype())};
                    };
                    y.set_grad_node(node);
                    y.set_requires_grad(true);
                }
                return y;
            }
        }
        return detail::lowp_apply_vjp(
            {*this}, dtype(), "gelu", [](const std::vector<Tensor>& c) { return c[0].gelu(); },
            [](const std::vector<Tensor>& ins, const Tensor& g32) -> std::vector<Tensor> {
                Tensor x32 = detail::f32_value(ins[0]);
                Tensor dx = Tensor::uninitialized(x32.shape());
                if (!gpu_gelu_bwd(x32, g32, dx)) cpu::gelu_bwd(x32.data_ptr(), g32.data_ptr(), dx.data_ptr(), x32.numel());
                return {dx};
            });
    }
    const Tensor& x = *this;
    Tensor out = Tensor::uninitialized(x.shape());
    if (!gpu_gelu_fwd(x, out)) cpu::gelu_fwd(x.data_ptr(), out.data_ptr(), x.numel());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "gelu";
        node->inputs = {x};
        node->backward_fn = [x](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::uninitialized(x.shape());
            if (!gpu_gelu_bwd(x, grad_output, grad_x))
                cpu::gelu_bwd(x.data_ptr(), grad_output.data_ptr(), grad_x.data_ptr(), x.numel());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::leaky_relu(float negative_slope) const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "leaky_relu", [=](const Tensor& t) { return t.leaky_relu(negative_slope); });
    const Tensor& x = *this;
    Tensor out = Tensor::zeros(x.shape(), false);
    cpu::leaky_relu_fwd(x.data_ptr(), out.data_ptr(), x.numel(), negative_slope);

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "leaky_relu";
        node->inputs = {x};
        node->backward_fn = [x, negative_slope](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(x.shape(), false);
            cpu::leaky_relu_bwd(x.data_ptr(), grad_output.data_ptr(), grad_x.data_ptr(), x.numel(), negative_slope);
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::sum(int64_t dim, bool keepdim) const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "sum", [=](const Tensor& t) { return t.sum(dim, keepdim); });
    const Tensor& x = *this;
    int64_t nd = x.ndim();
    if (dim < 0 || dim >= nd)
        throw std::runtime_error("sum(dim): dim out of range");

    auto reduced_shape = x.shape();
    reduced_shape[dim] = 1;

    Tensor out = Tensor::zeros(reduced_shape, false);
    if (!gpu_reduce_to(x, out)) cpu::reduce_to_shape(x.data_ptr(), x.shape().data(), nd, reduced_shape.data(), nd, out.data_ptr());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "sum_dim";
        node->inputs = {x};
        auto x_shape = x.shape();
        node->backward_fn = [x_shape, reduced_shape, nd](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(x_shape, false);
            Tensor g_kept = grad_output.reshape(reduced_shape);
            if (!gpu_broadcast_to(g_kept, grad_x))
                cpu::broadcast_to_shape(grad_output.data_ptr(), reduced_shape.data(), nd,
                                     x_shape.data(), nd, grad_x.data_ptr());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }

    if (keepdim) return out;
    auto squeezed = x.shape();
    squeezed.erase(squeezed.begin() + dim);
    return out.reshape(squeezed);
}

Tensor Tensor::mean(int64_t dim, bool keepdim) const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "mean", [=](const Tensor& t) { return t.mean(dim, keepdim); });
    const Tensor& x = *this;
    int64_t nd = x.ndim();
    if (dim < 0 || dim >= nd)
        throw std::runtime_error("mean(dim): dim out of range");
    int64_t dim_size = x.shape()[dim];

    // Composed from sum(dim) [above] + an existing broadcast-mul by a
    // shape-[1] scalar -- no dedicated kernel or backward of its own;
    // both already-autograd-aware ops carry the gradient correctly.
    Tensor summed = x.sum(dim, true);
    Tensor scale = Tensor::from_flat(std::vector<float>{1.0f / static_cast<float>(dim_size)},
                                      std::vector<int64_t>{1}, false);
    Tensor result = summed.mul(scale);

    if (keepdim) return result;
    auto squeezed = x.shape();
    squeezed.erase(squeezed.begin() + dim);
    return result.reshape(squeezed);
}

Tensor Tensor::max(int64_t dim, bool keepdim) const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "max", [=](const Tensor& t) { return t.max(dim, keepdim); });
    const Tensor& x = *this;
    int64_t nd = x.ndim();
    if (dim < 0 || dim >= nd)
        throw std::runtime_error("max(dim): dim out of range");

    auto reduced_shape = x.shape();
    reduced_shape[dim] = 1;
    Tensor out = Tensor::zeros(reduced_shape, false);
    cpu::max_along_dim(x.data_ptr(), x.shape().data(), nd, dim, out.data_ptr());
    // Deliberately no GradNode attached here, regardless of
    // x.requires_grad() -- see this method's own declaration in
    // Tensor.hpp for why a gradient through max(dim) isn't needed (or
    // provided).

    if (keepdim) return out;
    auto squeezed = x.shape();
    squeezed.erase(squeezed.begin() + dim);
    return out.reshape(squeezed);
}

Tensor Tensor::softmax(int64_t dim) const {
    if (dtype() != DType::Float32)
        return detail::promote_unary(*this, "softmax", [=](const Tensor& t) { return t.softmax(dim); });
    const Tensor& x = *this;
    // The last axis (attention scores, logits) goes through one fused kernel with the same forward arithmetic as
    // the composition below, and a single backward node; other axes use the composition.
    if (dim == ndim() - 1) return fused_softmax(x, false, 1.0f, nullptr);
    Tensor m = x.max(dim, true);
    Tensor shifted = x.sub(m);
    Tensor exp_shifted = shifted.exp();
    Tensor denom = exp_shifted.sum(dim, true);
    return exp_shifted.div(denom);
}

Tensor Tensor::cross_entropy(const Tensor& targets) const {
    if (dtype() != DType::Float32 || targets.dtype() != DType::Float32)
        return detail::promote_binary_to_f32(*this, targets, "cross_entropy",
                                             [](const Tensor& a, const Tensor& b) { return a.cross_entropy(b); });
    const Tensor& logits = *this;
    if (logits.ndim() != 2 || logits.shape() != targets.shape())
        throw std::runtime_error("cross_entropy: logits and targets must both be (batch, classes) and the same shape");

    // logsumexp(logits, dim=1) - sum(logits * targets, dim=1), never
    // softmax(logits).log() -- see this method's own declaration in
    // Tensor.hpp for why the log-sum-exp form is the numerically stable
    // one and the naive composition isn't.
    Tensor m = logits.max(1, true);
    Tensor shifted = logits.sub(m);
    Tensor lse = shifted.exp().sum(1, true).log().add(m);
    Tensor picked = logits.mul(targets).sum(1, true);
    Tensor per_example = lse.sub(picked);
    return per_example.mean();
}

Tensor Tensor::index_select(int64_t dim, const std::vector<int64_t>& indices) const {
    if (dtype() != DType::Float32) {
        int64_t nd0 = ndim();
        if (dim < 0 || dim >= nd0)
            throw std::runtime_error("index_select: dim out of range");
        for (int64_t idx : indices)
            if (idx < 0 || idx >= shape()[dim])
                throw std::runtime_error("index_select: index out of range for dim of size " +
                                          std::to_string(shape()[dim]));
        auto os = shape();
        os[dim] = static_cast<int64_t>(indices.size());
        Tensor moved = Tensor::uninitialized(os, dtype());
        // rows of a table on the GPU (an embedding, bits unchanged) with GPU compute on: nothing waits for it
        if (!(dim == 0 && nd0 == 2 && gpu_compute() && gpu_index_select0(*this, indices, moved)))
            cpu::index_select_bytes(raw_data(), shape().data(), nd0, dim, indices.data(),
                                    static_cast<int64_t>(indices.size()), moved.raw_data(),
                                    static_cast<int64_t>(dtype_size(dtype())));
        if (requires_grad() && grad_enabled()) {
            // the rows' gradients summed in float32 (float32's own kernel and order), then rounded to the table's dtype
            detail::require_computable(dtype(), "index_select");
            auto node = std::make_shared<GradNode>();
            node->name = "index_select (low precision)";
            node->inputs = {*this};
            auto x_shape = shape();
            DType xdt = dtype();
            node->backward_fn = [x_shape, dim, indices, nd0, xdt](const Tensor& g) -> std::vector<Tensor> {
                detail::GradMode off(false);
                if (dim == 0 && nd0 == 2) {   // natively on the GPU: float32 sums, written in the table's dtype
                    Tensor gn = Tensor::uninitialized(x_shape, xdt);
                    if (gpu_index_select0_bwd(g, indices, gn)) return {gn};
                }
                Tensor g32 = detail::f32_value(g);
                Tensor gx = Tensor::zeros(x_shape, false);
                if (!(dim == 0 && nd0 == 2 && gpu_index_select0_bwd(g32, indices, gx)))
                    cpu::index_select_bwd(g32.data_ptr(), x_shape.data(), nd0, dim, indices.data(),
                                          static_cast<int64_t>(indices.size()), gx.data_ptr());
                return {detail::value_as(gx, xdt)};
            };
            moved.set_grad_node(node);
            moved.set_requires_grad(true);
        }
        return moved;
    }
    const Tensor& x = *this;
    int64_t nd = x.ndim();
    if (dim < 0 || dim >= nd)
        throw std::runtime_error("index_select: dim out of range");
    int64_t dim_size = x.shape()[dim];
    for (int64_t idx : indices)
        if (idx < 0 || idx >= dim_size)
            throw std::runtime_error("index_select: index out of range for dim of size " +
                                      std::to_string(dim_size));

    auto out_shape = x.shape();
    out_shape[dim] = static_cast<int64_t>(indices.size());
    Tensor out = Tensor::zeros(out_shape, false);
    if (!(dim == 0 && nd == 2 && gpu_index_select0(x, indices, out)))
        cpu::index_select(x.data_ptr(), x.shape().data(), nd, dim, indices.data(),
                       static_cast<int64_t>(indices.size()), out.data_ptr());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "index_select";
        node->inputs = {x};
        auto x_shape = x.shape();
        node->backward_fn = [x_shape, dim, indices, nd](const Tensor& grad_output) -> std::vector<Tensor> {
            Tensor grad_x = Tensor::zeros(x_shape, false);
            if (!(dim == 0 && nd == 2 && gpu_index_select0_bwd(grad_output, indices, grad_x)))
                cpu::index_select_bwd(grad_output.data_ptr(), x_shape.data(), nd, dim, indices.data(),
                                   static_cast<int64_t>(indices.size()), grad_x.data_ptr());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::reshape(std::vector<int64_t> new_shape) const {
    if (dtype() != DType::Float32) {
        if (numel_of(new_shape) != numel())
            throw std::runtime_error("reshape: number of elements must match");
        if (requires_grad() && grad_enabled()) {
            // a view of the same bytes, as for float32; its gradient is the upstream gradient viewed back
            impl_->storage->mark_aliased();
            Tensor out = Tensor::from_storage(impl_->storage, dtype(), std::move(new_shape));
            auto node = std::make_shared<GradNode>();
            node->name = "reshape (low precision)";
            node->inputs = {*this};
            auto orig_shape = shape();
            node->backward_fn = [orig_shape](const Tensor& g) -> std::vector<Tensor> {
                return {Tensor::from_storage(g.storage_ptr(), g.dtype(), orig_shape)};
            };
            out.set_grad_node(node);
            out.set_requires_grad(true);
            return out;
        }
        Tensor moved = Tensor::empty(std::move(new_shape), dtype());
        if (nbytes() > 0) std::memcpy(moved.raw_data(), raw_data(), nbytes());
        return moved;
    }
    const Tensor& x = *this;
    int64_t n = numel_of(new_shape);
    if (n != x.numel())
        throw std::runtime_error("reshape: number of elements must match");

    // A view: the same storage under a new shape (Kansai tensors are always contiguous, so any reshape is one).
    // Writing through either tensor in place (add_) is visible in both, as with views in other frameworks;
    // Tensor::backward copies a parameter's gradient when its storage is shared, so in-place gradient clipping
    // never scales one buffer twice.
    x.impl_->storage->mark_aliased();
    Tensor out = Tensor::from_storage(x.impl_->storage, DType::Float32, std::move(new_shape));

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "reshape";
        node->inputs = {x};
        auto orig_shape = x.shape();
        node->backward_fn = [orig_shape](const Tensor& grad_output) -> std::vector<Tensor> {
            return {Tensor::from_storage(grad_output.impl_->storage, DType::Float32, orig_shape)};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::transpose(int64_t dim0, int64_t dim1) const {
    if (dtype() != DType::Float32) {
        int64_t nd0 = ndim();
        if (dim0 < 0 || dim0 >= nd0 || dim1 < 0 || dim1 >= nd0)
            throw std::runtime_error("transpose: dim out of range");
        auto os = shape();
        std::swap(os[dim0], os[dim1]);
        Tensor moved = Tensor::uninitialized(os, dtype());
        // with GPU compute on, float16/bfloat16 are moved there (bits unchanged), so nothing waits for the GPU
        if (!(gpu_compute() && gpu_transpose(*this, dim0, dim1, moved)))
            cpu::transpose_bytes(raw_data(), shape().data(), nd0, dim0, dim1, moved.raw_data(),
                                 static_cast<int64_t>(dtype_size(dtype())));
        if (requires_grad() && grad_enabled()) {
            // the gradient is the upstream gradient transposed back, moved as bytes in its own dtype
            auto node = std::make_shared<GradNode>();
            node->name = "transpose (low precision)";
            node->inputs = {*this};
            auto x_shape = shape();
            node->backward_fn = [x_shape, os, dim0, dim1, nd0](const Tensor& g) -> std::vector<Tensor> {
                Tensor gx = Tensor::uninitialized(x_shape, g.dtype());
                if (!(gpu_compute() && gpu_transpose(g, dim0, dim1, gx)))
                    cpu::transpose_bytes(g.raw_data(), os.data(), nd0, dim0, dim1, gx.raw_data(),
                                         static_cast<int64_t>(dtype_size(g.dtype())));
                return {gx};
            };
            moved.set_grad_node(node);
            moved.set_requires_grad(true);
        }
        return moved;
    }
    const Tensor& x = *this;
    int64_t nd = x.ndim();
    if (dim0 < 0 || dim0 >= nd || dim1 < 0 || dim1 >= nd)
        throw std::runtime_error("transpose: dim out of range");

    auto out_shape = x.shape();
    std::swap(out_shape[dim0], out_shape[dim1]);
    Tensor out = Tensor::uninitialized(out_shape);
    if (!gpu_transpose(x, dim0, dim1, out)) cpu::transpose(x.data_ptr(), x.shape().data(), nd, dim0, dim1, out.data_ptr());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "transpose";
        node->inputs = {x};
        auto x_shape = x.shape();
        node->backward_fn = [x_shape, out_shape, dim0, dim1, nd](const Tensor& grad_output) -> std::vector<Tensor> {
            // transpose swapping the same two axes is its own inverse:
            // applying it again to grad_output (shaped like `out`, i.e.
            // x_shape with dim0/dim1 already swapped) restores x's
            // original shape and element order.
            Tensor grad_x = Tensor::uninitialized(x_shape);
            if (!gpu_transpose(grad_output, dim0, dim1, grad_x))
                cpu::transpose(grad_output.data_ptr(), out_shape.data(), nd, dim0, dim1, grad_x.data_ptr());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::slice(int64_t dim, int64_t start, int64_t stop) const {
    if (dtype() != DType::Float32) {
        if (requires_grad() && grad_enabled())
            return detail::lowp_apply_shapes({*this}, dtype(), "slice",
                                             [=](const std::vector<Tensor>& c) { return c[0].slice(dim, start, stop); });
        int64_t nd0 = ndim();
        if (dim < 0 || dim >= nd0)
            throw std::runtime_error("slice: dim out of range");
        if (start < 0 || stop > shape()[dim] || start >= stop)
            throw std::runtime_error("slice: invalid [start, stop) range");
        auto os = shape();
        os[dim] = stop - start;
        Tensor moved = Tensor::empty(os, dtype());
        cpu::slice_bytes(raw_data(), shape().data(), nd0, dim, start, stop, moved.raw_data(),
                         static_cast<int64_t>(dtype_size(dtype())));
        return moved;
    }
    const Tensor& x = *this;
    int64_t nd = x.ndim();
    if (dim < 0 || dim >= nd)
        throw std::runtime_error("slice: dim out of range");
    if (start < 0 || stop > x.shape()[dim] || start >= stop)
        throw std::runtime_error("slice: invalid [start, stop) range");

    auto out_shape = x.shape();
    out_shape[dim] = stop - start;
    Tensor out = Tensor::zeros(out_shape, false);
    cpu::slice(x.data_ptr(), x.shape().data(), nd, dim, start, stop, out.data_ptr());

    if (x.requires_grad() && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "slice";
        node->inputs = {x};
        auto x_shape = x.shape();
        node->backward_fn = [x_shape, dim, start, stop, nd](const Tensor& grad_output) -> std::vector<Tensor> {
            // Zero everywhere except the range that was actually read --
            // that range never received a contribution from anywhere
            // else, and grad_x is fresh (Tensor::zeros), so this is a
            // plain scatter, not an accumulate.
            Tensor grad_x = Tensor::zeros(x_shape, false);
            cpu::scatter_range(grad_output.data_ptr(), x_shape.data(), nd, dim, start, stop, grad_x.data_ptr());
            return {grad_x};
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

Tensor Tensor::cat(const std::vector<Tensor>& tensors, int64_t dim) {
    if (tensors.empty())
        throw std::runtime_error("cat: need at least one tensor");
    {
        bool any_non_f32 = false;
        for (const auto& t : tensors) any_non_f32 = any_non_f32 || t.dtype() != DType::Float32;
        if (any_non_f32) {
            DType dt0 = tensors[0].dtype();
            bool needs_grad = false;
            for (const auto& t : tensors) {
                if (t.dtype() != dt0) throw std::runtime_error("cat: all tensors must share one dtype");
                needs_grad = needs_grad || t.requires_grad();
            }
            int64_t nd0 = tensors[0].ndim();
            if (dim < 0 || dim >= nd0) throw std::runtime_error("cat: dim out of range");
            if (needs_grad && grad_enabled())
                return detail::lowp_apply_shapes(tensors, dt0, "cat",
                                          [dim](const std::vector<Tensor>& c) { return cat(c, dim); });
            auto os = tensors[0].shape();
            int64_t total0 = 0;
            for (const auto& t : tensors) {
                if (t.ndim() != nd0) throw std::runtime_error("cat: all tensors must have the same rank");
                for (int64_t d = 0; d < nd0; ++d)
                    if (d != dim && t.shape()[d] != os[d])
                        throw std::runtime_error("cat: shapes must match on every dim except `dim`");
                total0 += t.shape()[dim];
            }
            os[dim] = total0;
            Tensor moved = Tensor::empty(os, dt0);
            int64_t off0 = 0;
            for (const auto& t : tensors) {
                cpu::scatter_range_bytes(t.raw_data(), os.data(), nd0, dim, off0, off0 + t.shape()[dim],
                                         moved.raw_data(), static_cast<int64_t>(dtype_size(dt0)));
                off0 += t.shape()[dim];
            }
            return moved;
        }
    }
    int64_t nd = tensors[0].ndim();
    if (dim < 0 || dim >= nd)
        throw std::runtime_error("cat: dim out of range");

    auto out_shape = tensors[0].shape();
    int64_t total = 0;
    for (const auto& t : tensors) {
        if (t.ndim() != nd)
            throw std::runtime_error("cat: all tensors must have the same rank");
        for (int64_t d = 0; d < nd; ++d) {
            if (d != dim && t.shape()[d] != out_shape[d])
                throw std::runtime_error("cat: shapes must match on every dim except `dim`");
        }
        total += t.shape()[dim];
    }
    out_shape[dim] = total;

    Tensor out = Tensor::zeros(out_shape, false);
    int64_t offset = 0;
    bool any_grad = false;
    for (const auto& t : tensors) {
        cpu::scatter_range(t.data_ptr(), out_shape.data(), nd, dim, offset, offset + t.shape()[dim],
                            out.data_ptr());
        offset += t.shape()[dim];
        any_grad = any_grad || t.requires_grad();
    }

    if (any_grad && grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->name = "cat";
        node->inputs = tensors;
        std::vector<int64_t> sizes;
        sizes.reserve(tensors.size());
        for (const auto& t : tensors) sizes.push_back(t.shape()[dim]);
        node->backward_fn = [sizes, dim](const Tensor& grad_output) -> std::vector<Tensor> {
            // The inverse of cat's own forward: each input's own
            // gradient is exactly the slice of grad_output at the same
            // offset that input was written to -- reusing Tensor::slice
            // directly rather than a separate backward-only kernel.
            std::vector<Tensor> grads;
            grads.reserve(sizes.size());
            int64_t off = 0;
            for (auto sz : sizes) {
                grads.push_back(grad_output.slice(dim, off, off + sz));
                off += sz;
            }
            return grads;
        };
        out.set_grad_node(node);
        out.set_requires_grad(true);
    }
    return out;
}

// ---------------------------------------------------------------------
// backward() — standard reverse-mode: topo-sort the graph reachable from
// this tensor, seed its own gradient with ones, then walk in reverse
// order accumulating gradients into every parent (grad_map handles
// tensors reused as inputs to more than one op).
// ---------------------------------------------------------------------

namespace {
// Backward profiler: when on, every node's backward_fn is timed and summed by op name.
bool g_bwd_profile = false;
std::unordered_map<std::string, std::pair<double, int64_t>> g_bwd_times;
}  // namespace

void set_backward_profiling(bool on) {
    g_bwd_profile = on;
    if (on) g_bwd_times.clear();
}

std::vector<std::tuple<std::string, double, int64_t>> backward_profile() {
    std::vector<std::tuple<std::string, double, int64_t>> out;
    for (const auto& [name, tc] : g_bwd_times) out.emplace_back(name, tc.first, tc.second);
    std::sort(out.begin(), out.end(), [](const auto& x, const auto& y) { return std::get<1>(x) > std::get<1>(y); });
    return out;
}

void Tensor::backward() {
    if (numel() != 1)
        throw std::runtime_error("backward() only supported on scalar (numel==1) tensors");
    backward(Tensor::ones_like(*this));
}

namespace {
std::atomic<bool> g_fold_grads{true};
}  // namespace
void set_fold_gradients(bool on) { g_fold_grads.store(on); }
bool fold_gradients() { return g_fold_grads.load(); }

void Tensor::backward(const Tensor& grad_output_seed) {
    if (grad_output_seed.shape() != shape())
        throw std::runtime_error("backward: grad_output shape must match this tensor's own shape");

    std::vector<Tensor> topo;
    std::unordered_set<TensorData*> visited;

    std::function<void(const Tensor&)> visit;
    visit = [&](const Tensor& t) {
        TensorData* key = t.impl_ptr();
        if (visited.count(key)) return;
        visited.insert(key);
        if (auto node = t.grad_node()) {
            for (const Tensor& inp : node->inputs) visit(inp);
        }
        topo.push_back(t);
    };
    visit(*this);

    std::unordered_map<TensorData*, Tensor> grad_map;
    grad_map[impl_ptr()] = grad_output_seed;
    std::unordered_set<TensorData*> leaf_grads;

    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        Tensor t = *it;
        auto found = grad_map.find(t.impl_ptr());
        if (found == grad_map.end()) continue;
        Tensor grad_output = found->second;
        // Every contribution to t's gradient has arrived (its consumers come earlier in this reverse order), and
        // nothing reads it after this step: dropping the map's handle frees it once its node is done, so the
        // backward pass holds only the gradients still in flight instead of every intermediate one until the end.
        grad_map.erase(found);

        auto node = t.grad_node();
        if (!node) {
            if (t.requires_grad() && grad_enabled()) {
                if (auto existing = t.grad()) {
                    t.impl_->grad = existing->add(grad_output).impl_;
                } else {
                    // A leaf's gradient gets its own buffer if the incoming one is shared (a reshape view, or the
                    // same tensor handed to two leaves by add's backward): optimizers and clip_grad_norm_ update
                    // .grad in place, and must not change another tensor's values.
                    bool shared = grad_output.impl_->storage.use_count() > 1 ||
                                  !leaf_grads.insert(grad_output.impl_ptr()).second;
                    if (shared && grad_output.dtype() == DType::Float32) {
                        Tensor own = Tensor::uninitialized(grad_output.shape());
                        if (!gpu_copy(grad_output, own)) cpu::copy(grad_output.data_ptr(), own.data_ptr(), grad_output.numel());
                        leaf_grads.insert(own.impl_ptr());
                        t.impl_->grad = own.impl_;
                    } else if (shared) {   // the same for a float16/bfloat16 gradient (bits unchanged)
                        Tensor own = Tensor::uninitialized(grad_output.shape(), grad_output.dtype());
                        if (!gpu_copy(grad_output, own) && grad_output.nbytes() > 0)
                            std::memcpy(own.raw_data(), grad_output.raw_data(), grad_output.nbytes());
                        leaf_grads.insert(own.impl_ptr());
                        t.impl_->grad = own.impl_;
                    } else {
                        t.impl_->grad = grad_output.impl_;
                    }
                }
            }
            continue;
        }

        std::vector<Tensor> grads_in;
        std::vector<char> folded;
        const auto run_node = [&]() -> std::vector<Tensor> {
            if (node->backward_acc_fn && g_fold_grads) {   // offer the gradients accumulated so far (GradNode)
                const size_t n = node->inputs.size();
                std::vector<Tensor> partial(n);
                bool any = false;
                for (size_t i = 0; i < n; ++i) {
                    if (!node->inputs[i].requires_grad()) continue;
                    TensorData* key = node->inputs[i].impl_ptr();
                    bool twice = false;
                    for (size_t j = 0; j < n; ++j) twice = twice || (j != i && node->inputs[j].impl_ptr() == key);
                    auto pf = twice ? grad_map.end() : grad_map.find(key);
                    if (pf != grad_map.end()) {
                        partial[i] = pf->second;
                        any = true;
                    }
                }
                if (any) {
                    folded.assign(n, 0);
                    return node->backward_acc_fn(grad_output, partial, folded);
                }
            }
            return node->backward_fn(grad_output);
        };
        if (g_bwd_profile) {
            auto t0 = std::chrono::steady_clock::now();
            grads_in = run_node();
            auto& slot = g_bwd_times[node->name];
            slot.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            slot.second += 1;
        } else {
            grads_in = run_node();
        }
        for (size_t i = 0; i < node->inputs.size(); ++i) {
            // An input that does not require a gradient (a constant, a mask, an eps tensor) has no path to any
            // parameter; ops may return a placeholder for it instead of computing a gradient nobody reads.
            if (!node->inputs[i].requires_grad()) continue;
            TensorData* pkey = node->inputs[i].impl_ptr();
            if (!folded.empty() && folded[i]) {   // the node already added the accumulated gradient
                grad_map[pkey] = grads_in[i];
                continue;
            }
            auto pfound = grad_map.find(pkey);
            if (pfound == grad_map.end())
                grad_map[pkey] = grads_in[i];
            else
                grad_map[pkey] = pfound->second.add(grads_in[i]);
        }
    }
}

} // namespace kan
