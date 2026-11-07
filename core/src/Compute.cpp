#include "kansai/Compute.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <initializer_list>

#include "kansai/backend/cpu/FixedGemm.hpp"

#ifdef KANSAI_HAS_METAL
#include "kansai/backend/metal/MetalOps.hpp"
#include "kansai/backend/metal/TrainKernels.hpp"
#endif

namespace kan {

namespace {
bool g_gpu = false;
thread_local int tl_gpu = -1;
std::atomic<int64_t> g_dispatches{0};
bool active() { return tl_gpu < 0 ? g_gpu : tl_gpu == 1; }
// Below this many multiply-adds the CPU's GEMM is cheaper than encoding one on the GPU (and waiting for its result).
constexpr double kMinMacs = 1 << 16;

// float32, float16 or bfloat16 in owned storage (page-aligned; tensors start at its base). The "any kind" kernels in
// TrainKernels.hpp take all three; the rest (MPS's GEMM, Adam, axpy, clipping) only float32 (wrappable32).
bool wrappable(const Tensor& t) {
    StoragePtr s = t.storage_ptr();
    const DType d = t.dtype();
    return s && s->owns_memory() && (d == DType::Float32 || d == DType::Float16 || d == DType::BFloat16);
}
bool wrappable32(const Tensor& t) { return wrappable(t) && t.dtype() == DType::Float32; }
int kind_of(DType d) { return d == DType::Float16 ? 1 : d == DType::BFloat16 ? 2 : 0; }

#ifdef KANSAI_HAS_METAL
// A tensor's storage as the GPU sees it: its memory (without waiting), its size, and its GPU-buffer slot.
metal::Buf buf(const Tensor& t) {
    StoragePtr s = t.storage_ptr();
    return {s->data_nosync(), s->nbytes(), s->gpu_handle_slot(), s->gpu_seq_slot(), kind_of(t.dtype())};
}

// The GPU stream's hooks into Storage (see Storage.hpp): installed the first time GPU compute is turned on.
void after_wait() { gpu_hooks::run_deferred_frees(); }
void wait_seq(int64_t seq) { metal::wait_until(seq, &after_wait); }
void guarded_wait(int64_t seq) {
    if (gpu_hooks::wait_guard) gpu_hooks::wait_guard(&wait_seq, seq);
    else wait_seq(seq);
}
void install_hooks() {
    static std::once_flag once;
    std::call_once(once, [] {
        metal::install(&gpu_hooks::completed);
        gpu_hooks::release_handle = &metal::release_handle;
        gpu_hooks::wait = &guarded_wait;
    });
}
#endif
}  // namespace

void set_gpu_compute(bool on) {
#ifdef KANSAI_HAS_METAL
    if (on && !metal::available()) throw std::runtime_error("set_gpu_compute: no Metal device on this system");
    if (on) install_hooks();
    g_gpu = on;
#else
    if (on) throw std::runtime_error("set_gpu_compute: this build has no Metal backend");
    g_gpu = false;
#endif
}

void set_thread_gpu_compute(int mode) {
#ifdef KANSAI_HAS_METAL
    if (mode == 1 && !metal::available()) throw std::runtime_error("set_thread_gpu_compute: no Metal device on this system");
    if (mode == 1) install_hooks();
#else
    if (mode == 1) throw std::runtime_error("set_thread_gpu_compute: this build has no Metal backend");
#endif
    tl_gpu = mode < 0 ? -1 : (mode ? 1 : 0);
}

bool gpu_compute() { return active(); }
int64_t gpu_dispatches() { return g_dispatches; }

void gpu_sync() {
    if (gpu_hooks::wait) gpu_hooks::wait(INT64_MAX);   // everything queued so far
}

bool gpu_gemm(const Tensor& A, bool trans_a, const Tensor& B, bool trans_b, Tensor& C, int64_t M, int64_t N, int64_t K,
              int64_t batch) {
#ifdef KANSAI_HAS_METAL
    if (!active() || static_cast<double>(M) * N * K * batch < kMinMacs) return false;
    if (!wrappable32(A) || !wrappable32(B) || !wrappable32(C)) return false;
    if (cpu::fixed_order()) metal::stream_fixed_gemm(buf(A), trans_a, buf(B), trans_b, buf(C), M, N, K, batch);
    else metal::stream_gemm(buf(A), trans_a, buf(B), trans_b, buf(C), M, N, K, batch);
    ++g_dispatches;
    return true;
#else
    (void)A; (void)trans_a; (void)B; (void)trans_b; (void)C; (void)M; (void)N; (void)K; (void)batch;
    return false;
#endif
}

bool gpu_gemm_lp(const Tensor& A, bool trans_a, const Tensor& B, bool trans_b, Tensor& C, int64_t M, int64_t N, int64_t K,
                 int64_t batch) {
#ifdef KANSAI_HAS_METAL
    // the float32 path's threshold, so a product runs where its float32 counterpart would (smaller ones: the CPU)
    if (!active() || static_cast<double>(M) * N * K * batch < kMinMacs || !metal::train_kernels_available()) return false;
    if (!wrappable(A) || !wrappable(B) || !wrappable(C) || A.dtype() != B.dtype() || A.dtype() == DType::Float32) return false;
    if (C.dtype() != DType::Float32 && C.dtype() != A.dtype()) return false;
    if (!metal::stream_gemm_lp(buf(A), trans_a, buf(B), trans_b, buf(C), M, N, K, batch)) return false;
    ++g_dispatches;
    return true;
#else
    (void)A; (void)trans_a; (void)B; (void)trans_b; (void)C; (void)M; (void)N; (void)K; (void)batch;
    return false;
#endif
}

bool gpu_gemm_lp_acc(const Tensor& A, bool trans_a, const Tensor& B, bool trans_b, Tensor& C, int64_t M, int64_t N, int64_t K,
                     int64_t batch, const Tensor& R) {
#ifdef KANSAI_HAS_METAL
    if (!active() || static_cast<double>(M) * N * K * batch < kMinMacs || !metal::train_kernels_available()) return false;
    if (!wrappable(A) || !wrappable(B) || !wrappable(C) || !wrappable(R)) return false;
    const DType d = A.dtype();
    if (d == DType::Float32 || B.dtype() != d || C.dtype() != d || R.dtype() != d || R.numel() != C.numel()) return false;
    metal::GemmEpilogue e;
    e.residual = buf(R);
    if (!metal::stream_gemm_lp(buf(A), trans_a, buf(B), trans_b, buf(C), M, N, K, batch, &e)) return false;
    ++g_dispatches;
    return true;
#else
    (void)A; (void)trans_a; (void)B; (void)trans_b; (void)C; (void)M; (void)N; (void)K; (void)batch; (void)R;
    return false;
#endif
}

bool gpu_gemm_lp_scaled(const Tensor& A, bool trans_a, const Tensor& B, bool trans_b, Tensor& C, int64_t M, int64_t N, int64_t K,
                        int which, float scale, const Tensor* R) {
#ifdef KANSAI_HAS_METAL
    if (!active() || static_cast<double>(M) * N * K < kMinMacs || !metal::train_kernels_available()) return false;
    const DType d = A.dtype();
    if (d == DType::Float32 || B.dtype() != d || C.dtype() != d) return false;
    if (!wrappable(A) || !wrappable(B) || !wrappable(C) || (R && (!wrappable(*R) || R->dtype() != d || R->numel() != C.numel())))
        return false;
    metal::GemmEpilogue e;
    if (R) e.residual = buf(*R);
    (which == 0 ? e.scale_a : e.scale_b) = true;
    e.in_scale = scale;
    if (!metal::stream_gemm_lp(buf(A), trans_a, buf(B), trans_b, buf(C), M, N, K, 1, &e)) return false;
    ++g_dispatches;
    return true;
#else
    (void)A; (void)trans_a; (void)B; (void)trans_b; (void)C; (void)M; (void)N; (void)K; (void)which; (void)scale; (void)R;
    return false;
#endif
}

bool gpu_gemm_lp_epi(const Tensor& A, bool trans_a, const Tensor& B, bool trans_b, Tensor& C, int64_t M, int64_t N, int64_t K,
                     const Tensor* bias, const Tensor* residual, const Tensor* residual2, const float* scale) {
#ifdef KANSAI_HAS_METAL
    if (!active() || static_cast<double>(M) * N * K < kMinMacs || !metal::train_kernels_available()) return false;
    const DType d = A.dtype();
    if (d == DType::Float32 || B.dtype() != d || C.dtype() != d) return false;
    for (const Tensor* t : {&A, &B, static_cast<const Tensor*>(&C), bias, residual, residual2})
        if (t && (!wrappable(*t) || t->dtype() != d)) return false;
    if ((bias && bias->numel() != N) || (residual && residual->numel() != C.numel()) || (residual2 && residual2->numel() != C.numel()))
        return false;
    metal::GemmEpilogue e;
    if (bias) e.bias = buf(*bias);
    if (residual) e.residual = buf(*residual);
    if (residual2) e.residual2 = buf(*residual2);
    if (scale) {
        e.scaled = true;
        e.scale = *scale;
    }
    if (!metal::stream_gemm_lp(buf(A), trans_a, buf(B), trans_b, buf(C), M, N, K, 1, &e)) return false;
    ++g_dispatches;
    return true;
#else
    (void)A; (void)trans_a; (void)B; (void)trans_b; (void)C; (void)M; (void)N; (void)K; (void)bias; (void)residual;
    (void)residual2; (void)scale;
    return false;
#endif
}

bool gpu_linear_lp(const Tensor& x, const Tensor& w, const Tensor* bias, bool gelu, const Tensor* residual, Tensor& y, Tensor* pre) {
#ifdef KANSAI_HAS_METAL
    if (!active() || !metal::train_kernels_available() || x.ndim() < 1 || w.ndim() != 2) return false;
    const DType d = x.dtype();
    if (d == DType::Float32 || w.dtype() != d || y.dtype() != d) return false;
    for (const Tensor* t : {&x, &w, static_cast<const Tensor*>(&y), bias, residual, static_cast<const Tensor*>(pre)})
        if (t && (!wrappable(*t) || t->dtype() != d)) return false;
    const int64_t K = w.shape()[0], N = w.shape()[1];
    if (x.shape().back() != K || y.shape().back() != N) return false;
    const int64_t M = K ? x.numel() / K : 0;
    if (y.numel() != M * N || (bias && bias->numel() != N) || (residual && residual->numel() != M * N) || (pre && pre->numel() != M * N))
        return false;
    if (static_cast<double>(M) * N * K < kMinMacs) return false;
    metal::GemmEpilogue e;
    if (bias) e.bias = buf(*bias);
    if (residual) e.residual = buf(*residual);
    if (pre) e.pre = buf(*pre);
    e.gelu = gelu;
    if (!metal::stream_gemm_lp(buf(x), false, buf(w), false, buf(y), M, N, K, 1, &e)) return false;
    ++g_dispatches;
    return true;
#else
    (void)x; (void)w; (void)bias; (void)gelu; (void)residual; (void)y; (void)pre;
    return false;
#endif
}

bool gpu_low_precision_gemm_exact() {
#ifdef KANSAI_HAS_METAL
    return metal::available() && metal::low_precision_gemm_matches_chain();
#else
    return false;
#endif
}

#ifdef KANSAI_HAS_METAL
namespace {
// Minimum elements for a kernel to go to the GPU. GPU ops are queued, not waited for, so an op costs the GPU only
// its encoding (microseconds) and its run time; a CPU op in the middle of queued GPU work costs a full wait. The
// thresholds are therefore low: only tiny ops (scalars, small parameter tensors) stay on the CPU.
constexpr int64_t kMinRowsWork = int64_t{1} << 12;     // softmax, cross-entropy
constexpr int64_t kMinGelu = int64_t{1} << 12;
constexpr int64_t kMinStreaming = int64_t{1} << 12;    // LayerNorm, broadcast, transpose, Adam

bool ready(std::initializer_list<const Tensor*> ts, int64_t work, int64_t min_work) {
    if (!active() || work < min_work || !metal::train_kernels_available()) return false;
    for (const Tensor* t : ts)
        if (t && !wrappable(*t)) return false;
    return true;
}
metal::Buf none() { return {nullptr, 0}; }
bool ready32(std::initializer_list<const Tensor*> ts, int64_t work, int64_t min_work) {
    for (const Tensor* t : ts)
        if (t && t->dtype() != DType::Float32) return false;
    return ready(ts, work, min_work);
}
metal::Buf buf_any(const Tensor& t) {   // any dtype (the int32 targets)
    StoragePtr s = t.storage_ptr();
    return {s->data_nosync(), s->nbytes(), s->gpu_handle_slot(), s->gpu_seq_slot()};
}
}  // namespace

bool gpu_softmax_fwd(const Tensor& x, Tensor& out, int64_t rows, int64_t n, bool has_scale, float scale, const Tensor* mask,
                     int64_t mask_rows) {
    if (!ready({&x, &out, mask}, rows * n, kMinRowsWork)) return false;
    metal::softmax_rows_fwd(buf(x), buf(out), rows, n, has_scale, scale, mask ? buf(*mask) : none(), mask_rows);
    ++g_dispatches;
    return true;
}

bool gpu_softmax_bwd(const Tensor& y, const Tensor& dy, Tensor& dx, int64_t rows, int64_t n, bool has_scale, float scale) {
    if (!ready({&y, &dy, &dx}, rows * n, kMinRowsWork)) return false;
    metal::softmax_rows_bwd(buf(y), buf(dy), buf(dx), rows, n, has_scale, scale);
    ++g_dispatches;
    return true;
}

bool gpu_layer_norm_fwd(const Tensor& x, const Tensor& w, const Tensor& b, Tensor& out, Tensor& mean, Tensor& rstd,
                        int64_t rows, int64_t n, float eps) {
    if (mean.dtype() != DType::Float32 || rstd.dtype() != DType::Float32) return false;
    if (!ready({&x, &w, &b, &out, &mean, &rstd}, rows * n, kMinStreaming)) return false;
    metal::layer_norm_fwd(buf(x), buf(w), buf(b), buf(out), buf(mean), buf(rstd), rows, n, eps);
    ++g_dispatches;
    return true;
}

namespace {
bool reduce_to_min(const Tensor& grad, Tensor& out, int64_t min_work);   // below
}  // namespace

bool gpu_layer_norm_bwd(const Tensor& x, const Tensor& w, const Tensor& mean, const Tensor& rstd, const Tensor& dy, Tensor& dx,
                        Tensor* dw, Tensor* db, int64_t rows, int64_t n, const Tensor* acc) {
    if (acc && (acc->dtype() != dx.dtype() || acc->numel() != dx.numel() || dx.dtype() == DType::Float32 || !wrappable(*acc)))
        return false;
    if (mean.dtype() != DType::Float32 || rstd.dtype() != DType::Float32) return false;
    if (!ready({&x, &w, &mean, &rstd, &dy, &dx, dw, db}, rows * n, kMinStreaming)) return false;
    constexpr int64_t kBlock = 256;
    const int64_t blocks = (rows + kBlock - 1) / kBlock;
    const bool wb = dw || db;
    Tensor pw = Tensor::uninitialized({wb ? blocks : 1, wb ? n : 1}), pb = Tensor::uninitialized({wb ? blocks : 1, wb ? n : 1});
    metal::layer_norm_bwd(buf(x), buf(w), buf(mean), buf(rstd), buf(dy), buf(dx), wb ? buf(pw) : none(), wb ? buf(pb) : none(),
                          rows, n, kBlock, acc ? buf(*acc) : none());
    ++g_dispatches;
    // the per-block partial sums, added in block order, on the GPU too, however few (they are not on the CPU yet)
    if (dw && !reduce_to_min(pw, *dw, 1)) throw std::runtime_error("gpu_layer_norm_bwd: could not reduce the weight gradient on the GPU");
    if (db && !reduce_to_min(pb, *db, 1)) throw std::runtime_error("gpu_layer_norm_bwd: could not reduce the bias gradient on the GPU");
    return true;
}

bool gpu_rms_norm_fwd(const Tensor& x, const Tensor& w, Tensor& y, Tensor& inv, int64_t rows, int64_t n, float eps) {
    if (inv.dtype() != DType::Float32 || !ready({&x, &w, &y, &inv}, rows * n, kMinStreaming)) return false;
    metal::rms_norm_fwd(buf(x), buf(w), buf(y), buf(inv), rows, n, eps);
    ++g_dispatches;
    return true;
}

bool gpu_rms_norm_bwd(const Tensor& x, const Tensor& w, const Tensor& inv, const Tensor& dy, Tensor& dx, Tensor* dw, int64_t rows,
                      int64_t n) {
    if (inv.dtype() != DType::Float32 || !ready({&x, &w, &inv, &dy, &dx, dw}, rows * n, kMinStreaming)) return false;
    constexpr int64_t kBlock = 256;
    const int64_t blocks = (rows + kBlock - 1) / kBlock;
    Tensor pw = Tensor::uninitialized({dw ? blocks : 1, dw ? n : 1});
    metal::rms_norm_bwd(buf(x), buf(w), buf(inv), buf(dy), buf(dx), dw ? buf(pw) : none(), rows, n, kBlock);
    ++g_dispatches;
    if (dw && !reduce_to_min(pw, *dw, 1)) throw std::runtime_error("gpu_rms_norm_bwd: could not reduce the weight gradient on the GPU");
    return true;
}

bool gpu_swiglu_fwd(const Tensor& gate, const Tensor& up, Tensor& y) {
    if (gate.numel() != up.numel() || y.numel() != gate.numel() || !ready({&gate, &up, &y}, gate.numel(), kMinGelu)) return false;
    metal::swiglu_fwd(buf(gate), buf(up), buf(y), gate.numel());
    ++g_dispatches;
    return true;
}

bool gpu_swiglu_bwd(const Tensor& gate, const Tensor& up, const Tensor& dy, Tensor& dgate, Tensor& dup) {
    if (dgate.dtype() != dup.dtype() || !ready({&gate, &up, &dy, &dgate, &dup}, gate.numel(), kMinGelu)) return false;
    metal::swiglu_bwd(buf(gate), buf(up), buf(dy), buf(dgate), buf(dup), gate.numel());
    ++g_dispatches;
    return true;
}

bool gpu_rope(const Tensor& x, const Tensor& cos, const Tensor& sin, Tensor& out, int64_t S, int64_t H, int64_t hd, int64_t pos_offset,
              bool inverse) {
    if (cos.dtype() != DType::Float32 || sin.dtype() != DType::Float32 || hd % 2 != 0) return false;
    if (!ready({&x, &cos, &sin, &out}, x.numel(), kMinStreaming)) return false;
    metal::rope(buf(x), buf(cos), buf(sin), buf(out), x.numel() / hd, S, H, hd, pos_offset, inverse);
    ++g_dispatches;
    return true;
}

bool gpu_gelu_fwd(const Tensor& x, Tensor& out) {
    if (!ready({&x, &out}, x.numel(), kMinGelu)) return false;
    metal::gelu_fwd(buf(x), buf(out), x.numel());
    ++g_dispatches;
    return true;
}

bool gpu_gelu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx) {
    if (!ready({&x, &dy, &dx}, x.numel(), kMinGelu)) return false;
    metal::gelu_bwd(buf(x), buf(dy), buf(dx), x.numel());
    ++g_dispatches;
    return true;
}

namespace {
Tensor int32_targets(const std::vector<int64_t>& targets) {
    Tensor t = Tensor::empty({static_cast<int64_t>(targets.size())}, DType::Int32);
    auto* p = static_cast<int32_t*>(t.storage_ptr()->data_nosync());   // fresh memory: no GPU wait
    for (size_t i = 0; i < targets.size(); ++i) p[i] = static_cast<int32_t>(targets[i]);
    return t;
}
}  // namespace

bool gpu_cross_entropy_fwd(const Tensor& logits, const std::vector<int64_t>& targets, Tensor& lse, Tensor& mean_out) {
    if (lse.dtype() != DType::Float32 || mean_out.dtype() != DType::Float32) return false;
    if (!ready({&logits, &lse, &mean_out}, logits.numel(), kMinRowsWork)) return false;
    const int64_t rows = logits.shape()[0], V = logits.shape()[1];
    Tensor t32 = int32_targets(targets), loss = Tensor::uninitialized({rows});
    metal::cross_entropy_fwd(buf(logits), buf_any(t32), buf(lse), buf(loss), buf(mean_out), rows, V);   // the mean too: no wait
    ++g_dispatches;
    return true;
}

bool gpu_axpy(Tensor& x, const Tensor& y, float alpha) {
    if (x.numel() != y.numel() || !ready32({&x, &y}, x.numel(), 1)) return false;   // any size: a CPU write would wait
    metal::axpy(buf(x), buf(y), alpha, x.numel());
    ++g_dispatches;
    return true;
}

bool gpu_clip_grad_norm(const std::vector<Tensor>& grads, float max_norm, Tensor& norm_coef) {
    std::vector<metal::Buf> bs;
    std::vector<int64_t> ns;
    bool lowp = false;
    for (const Tensor& g : grads) lowp = lowp || g.dtype() == DType::Float16 || g.dtype() == DType::BFloat16;
    if (lowp) {   // float16/bfloat16 gradients (any mix with float32): squares summed in float32 on the GPU
        if (!active() || !metal::train_kernels_available()) return false;
        std::vector<int> kinds;
        for (const Tensor& g : grads) {
            StoragePtr st = g.storage_ptr();
            const DType d = g.dtype();
            if (!st || !st->owns_memory() || !(d == DType::Float32 || d == DType::Float16 || d == DType::BFloat16)) return false;
            bs.push_back(buf_any(g));
            ns.push_back(g.numel());
            kinds.push_back(static_cast<int>(d));
        }
        Tensor parts = Tensor::uninitialized({std::max<int64_t>(1, metal::clip_parts(ns.data(), static_cast<int64_t>(ns.size())))});
        norm_coef = Tensor::uninitialized({2});
        metal::clip_grad_norm_kinds(bs.data(), kinds.data(), ns.data(), static_cast<int64_t>(ns.size()), max_norm, buf(parts),
                                    buf(norm_coef));
        ++g_dispatches;
        return true;
    }
    for (const Tensor& g : grads) {
        if (!ready32({&g}, 1, 1)) return false;
        bs.push_back(buf(g));
        ns.push_back(g.numel());
    }
    Tensor parts = Tensor::uninitialized({std::max<int64_t>(1, metal::clip_parts(ns.data(), static_cast<int64_t>(ns.size())))});
    norm_coef = Tensor::uninitialized({2});
    metal::clip_grad_norm(bs.data(), ns.data(), static_cast<int64_t>(ns.size()), max_norm, buf(parts), buf(norm_coef));
    ++g_dispatches;
    return true;
}

bool gpu_cross_entropy_bwd(const Tensor& logits, const std::vector<int64_t>& targets, const Tensor& lse, float k, Tensor& d) {
    if (lse.dtype() != DType::Float32) return false;
    if (!ready({&logits, &lse, &d}, logits.numel(), kMinRowsWork)) return false;
    Tensor t32 = int32_targets(targets);
    metal::cross_entropy_bwd(buf(logits), buf_any(t32), buf(lse), k, buf(d), logits.shape()[0],
                             logits.shape()[1]);
    ++g_dispatches;
    return true;
}

bool gpu_adam_mixed(Tensor& p, const Tensor& g, Tensor& m, Tensor& v, Tensor* master, Tensor* comp, float b1, float one_minus_b1,
                    float b2, float one_minus_b2, float eps, float lr_over_bc1, float inv_bc2, bool decay, float decay_alpha,
                    int rounding, uint64_t seed) {
    if (!active() || !metal::train_kernels_available()) return false;
    for (const Tensor* t : {static_cast<const Tensor*>(&p), &g, static_cast<const Tensor*>(&m), static_cast<const Tensor*>(&v),
                            static_cast<const Tensor*>(master), static_cast<const Tensor*>(comp)}) {
        if (!t) continue;
        StoragePtr st = t->storage_ptr();
        if (!st || !st->owns_memory()) return false;
    }
    metal::Buf mb = master ? buf_any(*master) : metal::Buf{nullptr, 0}, cb = comp ? buf_any(*comp) : metal::Buf{nullptr, 0};
    metal::adam_mixed(buf_any(p), static_cast<int>(p.dtype()), buf_any(g), static_cast<int>(g.dtype()), buf_any(m),
                      static_cast<int>(m.dtype()), buf_any(v), static_cast<int>(v.dtype()), master ? &mb : nullptr,
                      comp ? &cb : nullptr, p.numel(), b1, one_minus_b1, b2, one_minus_b2, eps, lr_over_bc1, inv_bc2, decay,
                      decay_alpha, rounding, seed);
    ++g_dispatches;
    return true;
}

namespace {
// slices, head size and row length of attention operands: (..., t, d) when heads is 0, (..., t, heads * d) otherwise
bool attn_dims(const Tensor& q, const Tensor& k, int64_t heads, int64_t& bh, int64_t& tq, int64_t& tk, int64_t& d) {
    const int64_t last = q.shape().back();
    tq = q.shape()[q.ndim() - 2];
    tk = k.shape()[k.ndim() - 2];
    const int64_t h = heads > 0 ? heads : 1;
    if (last % h != 0) return false;
    d = last / h;
    bh = q.numel() / std::max<int64_t>(1, tq * last) * h;
    return true;
}
}  // namespace

bool gpu_attention_fwd(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& o, Tensor& lse, const Tensor* mask,
                       int64_t mask_rows, float scale, bool causal, int64_t heads, int64_t kv_heads) {
    if (!active() || !metal::train_kernels_available() || q.ndim() < 2) return false;
    for (const Tensor* t : {&q, &k, &v, static_cast<const Tensor*>(&o), static_cast<const Tensor*>(&lse), mask})
        if (t && !wrappable(*t)) return false;
    if (lse.dtype() != DType::Float32) return false;
    int64_t bh, tq, tk, d;
    if (!attn_dims(q, k, heads, bh, tq, tk, d)) return false;
    if (!metal::attention_fwd(buf(q), buf(k), buf(v), buf(o), buf(lse), mask ? buf(*mask) : none(), bh, tq, tk, d, scale, causal,
                              mask_rows, heads > 0 ? heads : 1, heads > 0 && kv_heads > 0 ? kv_heads : 0))
        return false;
    ++g_dispatches;
    return true;
}

bool gpu_attention_bwd(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& o, const Tensor& dout, const Tensor& lse,
                       const Tensor* mask, int64_t mask_rows, float scale, bool causal, Tensor& dq, Tensor& dk, Tensor& dv,
                       int64_t heads, int64_t kv_heads) {
    if (!active() || !metal::train_kernels_available() || q.ndim() < 2) return false;
    for (const Tensor* t : {&q, &k, &v, &o, &dout, &lse, mask, static_cast<const Tensor*>(&dq), static_cast<const Tensor*>(&dk),
                            static_cast<const Tensor*>(&dv)})
        if (t && !wrappable(*t)) return false;
    int64_t bh, tq, tk, d;
    if (!attn_dims(q, k, heads, bh, tq, tk, d)) return false;
    Tensor dd = Tensor::uninitialized({bh * tq});
    if (!metal::attention_bwd(buf(q), buf(k), buf(v), buf(o), buf(dout), buf(lse), buf(dd), mask ? buf(*mask) : none(), buf(dq),
                              buf(dk), buf(dv), bh, tq, tk, d, scale, causal, mask_rows, heads > 0 ? heads : 1,
                              heads > 0 && kv_heads > 0 ? kv_heads : 0))
        return false;
    ++g_dispatches;
    return true;
}

bool gpu_axpy_lowp(Tensor& x, const Tensor& y, float alpha) {
    const DType d = x.dtype();
    if (!(d == DType::Float16 || d == DType::BFloat16) || y.dtype() != d || x.numel() != y.numel()) return false;
    if (!active() || x.numel() < kMinStreaming || !metal::train_kernels_available()) return false;
    for (const Tensor* t : {static_cast<const Tensor*>(&x), &y}) {
        StoragePtr st = t->storage_ptr();
        if (!st || !st->owns_memory()) return false;
    }
    metal::axpy_h(buf_any(x), buf_any(y), alpha, x.numel(), static_cast<int>(d));
    ++g_dispatches;
    return true;
}

bool gpu_adam_step(Tensor& p, const Tensor& g, Tensor& m, Tensor& v, float b1, float one_minus_b1, float b2, float one_minus_b2,
                   float eps, float lr_over_bc1, float inv_bc2, bool decay, float decay_alpha) {
    if (!ready32({&p, &g, &m, &v}, p.numel(), 1)) return false;   // every parameter: a small one on the CPU would cost a wait
    metal::adam_step(buf(p), buf(g), buf(m), buf(v), p.numel(), b1, one_minus_b1, b2, one_minus_b2, eps, lr_over_bc1, inv_bc2,
                     decay, decay_alpha);
    ++g_dispatches;
    return true;
}

namespace {
// element strides of `shape` broadcast against `out_shape` (right-aligned, 0 on broadcast axes)
std::vector<int64_t> bstrides(const std::vector<int64_t>& shape, const std::vector<int64_t>& out_shape) {
    std::vector<int64_t> own(shape.size()), out(out_shape.size(), 0);
    int64_t acc = 1;
    for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) { own[i] = acc; acc *= shape[i]; }
    const int64_t off = static_cast<int64_t>(out_shape.size() - shape.size());
    for (int64_t i = 0; i < static_cast<int64_t>(out_shape.size()); ++i) {
        int64_t j = i - off;
        out[i] = (j < 0 || shape[j] == 1) ? 0 : own[j];
    }
    return out;
}
}  // namespace

bool gpu_broadcast_binary(const Tensor& a, const Tensor& b, Tensor& out, int op) {
    if (out.ndim() > 8 || !ready({&a, &b, &out}, out.numel(), kMinStreaming)) return false;
    auto sa = bstrides(a.shape(), out.shape()), sb = bstrides(b.shape(), out.shape());
    metal::broadcast_binary(buf(a), sa.data(), buf(b), sb.data(), buf(out), out.shape().data(), out.ndim(), op);
    ++g_dispatches;
    return true;
}

bool gpu_transpose(const Tensor& x, int64_t dim0, int64_t dim1, Tensor& out) {
    if (x.ndim() > 8 || !ready({&x, &out}, x.numel(), kMinStreaming)) return false;
    std::vector<int64_t> st = bstrides(x.shape(), x.shape());
    std::swap(st[dim0], st[dim1]);
    metal::strided_copy(buf(x), st.data(), buf(out), out.shape().data(), out.ndim());
    ++g_dispatches;
    return true;
}
namespace {
std::vector<int64_t> contiguous(const std::vector<int64_t>& shape) {
    std::vector<int64_t> st(shape.size());
    int64_t acc = 1;
    for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) { st[i] = acc; acc *= shape[i]; }
    return st;
}
Tensor int32_tensor(const std::vector<int32_t>& v) {
    Tensor t = Tensor::empty({static_cast<int64_t>(std::max<size_t>(v.size(), 1))}, DType::Int32);
    if (!v.empty()) std::memcpy(t.storage_ptr()->data_nosync(), v.data(), v.size() * 4);   // fresh memory: no GPU wait
    return t;
}
}  // namespace

namespace {
bool reduce_to_min(const Tensor& grad, Tensor& out, int64_t min_work) {
    if (grad.ndim() > 8 || grad.ndim() < out.ndim() || !ready({&grad, &out}, grad.numel(), min_work)) return false;
    const auto& gs = grad.shape(); const auto& os = out.shape();
    const int64_t r = grad.ndim(), off = r - out.ndim();
    std::vector<int64_t> st = contiguous(gs);
    bool red[8] = {};
    int64_t n_out = 1;
    for (int64_t d = 0; d < r; ++d) {
        int64_t j = d - off;
        red[d] = (j < 0 || os[j] == 1) && gs[d] != 1;
        if (!red[d]) n_out *= gs[d];
    }
    if (n_out != out.numel()) return false;
    // reduced axes all before the kept ones (a bias's gradient): grad is a contiguous (rows, n_out), summed down its
    // columns in parallel chunks -- one thread per output would leave most of the GPU idle
    const int64_t rows = grad.numel() / std::max<int64_t>(1, n_out);
    bool leading = true, seen_kept = false;
    for (int64_t d = 0; d < r; ++d) {
        if (gs[d] == 1) continue;
        if (!red[d]) seen_kept = true;
        else if (seen_kept) leading = false;
    }
    if (leading && rows >= 256 && n_out < 16384) {
        const int64_t want = std::max<int64_t>(1, 16384 / n_out);                          // ~16K threads in pass 1
        const int64_t rows_per = std::max<int64_t>(32, (rows + want - 1) / want), P = (rows + rows_per - 1) / rows_per;
        Tensor part = Tensor::uninitialized({P, n_out});
        metal::column_sums(buf(grad), buf(part), buf(out), rows, n_out, P, rows_per);
        ++g_dispatches;
        return true;
    }
    metal::reduce_to(buf(grad), gs.data(), st.data(), red, r, buf(out));
    ++g_dispatches;
    return true;
}
}  // namespace

bool gpu_reduce_to(const Tensor& grad, Tensor& out) { return reduce_to_min(grad, out, kMinStreaming); }

bool gpu_broadcast_to(const Tensor& x, Tensor& out) {
    if (out.ndim() > 8 || !ready({&x, &out}, out.numel(), kMinStreaming)) return false;
    auto st = bstrides(x.shape(), out.shape());
    metal::strided_copy(buf(x), st.data(), buf(out), out.shape().data(), out.ndim());
    ++g_dispatches;
    return true;
}

bool gpu_cast(const Tensor& src, Tensor& dst) {
    const auto lowp = [](DType d) { return d == DType::Float16 || d == DType::BFloat16; };
    const bool to32 = dst.dtype() == DType::Float32 && lowp(src.dtype());
    const bool from32 = src.dtype() == DType::Float32 && lowp(dst.dtype());
    if (!(to32 || from32) || src.numel() != dst.numel()) return false;
    if (!active() || !metal::train_kernels_available()) return false;
    // small tensors convert on the CPU, unless queued GPU work still writes the source (a bias's gradient, say): the
    // CPU would have to wait for it
    if (src.numel() < kMinStreaming && !(src.storage_ptr() && src.storage_ptr()->gpu_busy())) return false;
    for (const Tensor* t : {&src, static_cast<const Tensor*>(&dst)}) {
        StoragePtr s = t->storage_ptr();
        if (!s || !s->owns_memory()) return false;
    }
    if (to32) metal::cast_to_f32(buf_any(src), buf_any(dst), src.numel(), static_cast<int>(src.dtype()));
    else metal::cast_from_f32(buf_any(src), buf_any(dst), src.numel(), static_cast<int>(dst.dtype()));
    ++g_dispatches;
    return true;
}

bool gpu_copy(const Tensor& src, Tensor& dst) {
    // any size while queued GPU work still writes the source: a CPU copy would wait for it
    const bool busy = src.storage_ptr() && src.storage_ptr()->gpu_busy();
    if (src.numel() != dst.numel() || src.ndim() > 8 || !ready({&src, &dst}, src.numel(), busy ? 1 : kMinStreaming)) return false;
    auto st = contiguous(src.shape());
    metal::strided_copy(buf(src), st.data(), buf(dst), src.shape().data(), src.ndim());
    ++g_dispatches;
    return true;
}

bool gpu_index_select0(const Tensor& x, const std::vector<int64_t>& idx, Tensor& out) {
    if (x.ndim() != 2 || !ready({&x, &out}, static_cast<int64_t>(idx.size()) * x.shape()[1], kMinStreaming)) return false;
    std::vector<int32_t> i32(idx.begin(), idx.end());
    Tensor ti = int32_tensor(i32);
    metal::gather_rows(buf(x), buf_any(ti), buf(out), static_cast<int64_t>(idx.size()), x.shape()[1]);
    ++g_dispatches;
    return true;
}

bool gpu_index_select0_bwd(const Tensor& grad, const std::vector<int64_t>& idx, Tensor& out) {
    if (out.ndim() != 2 || !ready({&grad, &out}, out.numel(), kMinStreaming)) return false;
    const int64_t V = out.shape()[0], D = out.shape()[1];
    // CSR of the rows that chose each v, in increasing order (the CPU kernel's accumulation order), from host data
    std::vector<int32_t> start(static_cast<size_t>(V) + 1, 0), order(idx.size());
    for (int64_t v : idx) ++start[static_cast<size_t>(v) + 1];
    for (int64_t v = 0; v < V; ++v) start[v + 1] += start[v];
    std::vector<int32_t> fill(start.begin(), start.end() - 1);
    for (size_t i = 0; i < idx.size(); ++i) order[fill[static_cast<size_t>(idx[i])]++] = static_cast<int32_t>(i);
    Tensor to = int32_tensor(order), ts = int32_tensor(start);
    metal::scatter_rows(buf(grad), buf_any(to), buf_any(ts), buf(out), V, D);
    ++g_dispatches;
    return true;
}
#else
bool gpu_reduce_to(const Tensor&, Tensor&) { return false; }
bool gpu_broadcast_to(const Tensor&, Tensor&) { return false; }
bool gpu_copy(const Tensor&, Tensor&) { return false; }
bool gpu_cast(const Tensor&, Tensor&) { return false; }
bool gpu_index_select0(const Tensor&, const std::vector<int64_t>&, Tensor&) { return false; }
bool gpu_index_select0_bwd(const Tensor&, const std::vector<int64_t>&, Tensor&) { return false; }
bool gpu_softmax_fwd(const Tensor&, Tensor&, int64_t, int64_t, bool, float, const Tensor*, int64_t) { return false; }
bool gpu_softmax_bwd(const Tensor&, const Tensor&, Tensor&, int64_t, int64_t, bool, float) { return false; }
bool gpu_layer_norm_fwd(const Tensor&, const Tensor&, const Tensor&, Tensor&, Tensor&, Tensor&, int64_t, int64_t, float) { return false; }
bool gpu_layer_norm_bwd(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, Tensor&, Tensor*, Tensor*, int64_t,
                        int64_t, const Tensor*) { return false; }
bool gpu_rms_norm_fwd(const Tensor&, const Tensor&, Tensor&, Tensor&, int64_t, int64_t, float) { return false; }
bool gpu_rms_norm_bwd(const Tensor&, const Tensor&, const Tensor&, const Tensor&, Tensor&, Tensor*, int64_t, int64_t) { return false; }
bool gpu_swiglu_fwd(const Tensor&, const Tensor&, Tensor&) { return false; }
bool gpu_swiglu_bwd(const Tensor&, const Tensor&, const Tensor&, Tensor&, Tensor&) { return false; }
bool gpu_rope(const Tensor&, const Tensor&, const Tensor&, Tensor&, int64_t, int64_t, int64_t, int64_t, bool) { return false; }
bool gpu_gelu_fwd(const Tensor&, Tensor&) { return false; }
bool gpu_gelu_bwd(const Tensor&, const Tensor&, Tensor&) { return false; }
bool gpu_cross_entropy_fwd(const Tensor&, const std::vector<int64_t>&, Tensor&, Tensor&) { return false; }
bool gpu_clip_grad_norm(const std::vector<Tensor>&, float, Tensor&) { return false; }
bool gpu_axpy(Tensor&, const Tensor&, float) { return false; }
bool gpu_cross_entropy_bwd(const Tensor&, const std::vector<int64_t>&, const Tensor&, float, Tensor&) { return false; }
bool gpu_adam_step(Tensor&, const Tensor&, Tensor&, Tensor&, float, float, float, float, float, float, float, bool, float) { return false; }
bool gpu_adam_mixed(Tensor&, const Tensor&, Tensor&, Tensor&, Tensor*, Tensor*, float, float, float, float, float, float, float, bool,
                    float, int, uint64_t) { return false; }
bool gpu_axpy_lowp(Tensor&, const Tensor&, float) { return false; }
bool gpu_attention_fwd(const Tensor&, const Tensor&, const Tensor&, Tensor&, Tensor&, const Tensor*, int64_t, float, bool, int64_t,
                       int64_t) {
    return false;
}
bool gpu_attention_bwd(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor*, int64_t,
                       float, bool, Tensor&, Tensor&, Tensor&, int64_t, int64_t) { return false; }
bool gpu_broadcast_binary(const Tensor&, const Tensor&, Tensor&, int) { return false; }
bool gpu_transpose(const Tensor&, int64_t, int64_t, Tensor&) { return false; }
#endif

}  // namespace kan
