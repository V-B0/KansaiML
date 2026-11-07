#pragma once
#include <cstdint>

// Fused training kernels: each replaces a chain of small broadcast ops (and the
// temporaries between them) with one pass per row. Rows are independent and
// every reduction runs in a fixed order, so results do not depend on the
// thread count. Where a kernel replaces an existing composition, it performs
// the same float operations in the same order, so its forward result is
// bit-identical to the composition it replaces (tests/test_train_kernels.py).
namespace kan::cpu {

// out = softmax(x * scale + mask) over the last axis of a (rows, n) block.
// `scale` is applied only when has_scale (multiplying by 1.0f is exact anyway,
// but the flag keeps the arithmetic identical to the unscaled composition).
// `mask`, if non-null, holds mask_rows rows of n; row r uses mask row
// r % mask_rows (a (seq_q, seq_k) mask shared by every batch and head).
void softmax_rows_fwd(const float* x, float* out, int64_t rows, int64_t n, bool has_scale, float scale,
                      const float* mask, int64_t mask_rows);
// dx = (y * (dy - sum(dy * y))) * scale, per row.
void softmax_rows_bwd(const float* y, const float* dy, float* dx, int64_t rows, int64_t n, bool has_scale,
                      float scale);

// LayerNorm over the last axis, the same arithmetic as the composition
// mean -> sub -> square -> mean -> +eps -> sqrt -> reciprocal -> mul -> *w -> +b.
// Writes the per-row mean and reciprocal std for the backward pass.
void layer_norm_fwd(const float* x, const float* w, const float* b, float* out, float* mean, float* rstd,
                    int64_t rows, int64_t n, float eps);
// dx, and dw/db summed over rows (dw/db may be null when not needed).
void layer_norm_bwd(const float* x, const float* w, const float* mean, const float* rstd, const float* dy,
                    float* dx, float* dw, float* db, int64_t rows, int64_t n);

// Mean cross-entropy of (rows, V) logits against integer targets. Writes each
// row's log-sum-exp for the backward pass; returns the mean loss.
double cross_entropy_fwd(const float* logits, const int64_t* targets, float* lse, int64_t rows, int64_t V);
// dlogits = g * (softmax(logits) - onehot(target)) / rows.
void cross_entropy_bwd(const float* logits, const int64_t* targets, const float* lse, float g, float* dlogits,
                       int64_t rows, int64_t V);

// One Adam / AdamW step in place on (p, m, v), the same arithmetic as the
// composed step in python/kansai/optim.py: optional decoupled decay
// p += decay_alpha * p, then m = m*b1 + g*(1-b1), v = v*b2 + g*g*(1-b2),
// p -= (m / (sqrt(v * inv_bc2) + eps)) * lr_over_bc1.
void adam_step(float* p, const float* g, float* m, float* v, int64_t n, float b1, float one_minus_b1, float b2,
               float one_minus_b2, float eps, float lr_over_bc1, float inv_bc2, bool decay, float decay_alpha);

// How adam_step_mixed stores the updated parameter when it isn't float32.
enum class ParamRounding : int {
    Nearest = 0,      // round to nearest even (an update below half the parameter's ulp is lost)
    Stochastic = 1,   // bfloat16 only: round up with probability equal to the remainder's share of an ulp, using bits
                      // from a counter-based hash of (seed, element index), so a step replays bit for bit
    Kahan = 2,        // keep the rounding error in `comp` (the parameter's dtype) and add it back next step
};

// adam_step's arithmetic on parameters, gradients and moments of any of float32 / float16 / bfloat16 (`*_elem`, Cast.hpp
// values): each value is read as float32, updated exactly as adam_step does, and stored back rounded to nearest even
// (the moments) or as `rounding` says (the parameter). With `master` (float32, n values) the update runs on master,
// which is the parameter's true value, and p receives master rounded to nearest. Thread count doesn't change a bit.
void adam_step_mixed(void* p, int p_elem, const void* g, int g_elem, void* m, int m_elem, void* v, int v_elem, float* master,
                     void* comp, int64_t n, float b1, float one_minus_b1, float b2, float one_minus_b2, float eps,
                     float lr_over_bc1, float inv_bc2, bool decay, float decay_alpha, ParamRounding rounding, uint64_t seed);

}  // namespace kan::cpu
