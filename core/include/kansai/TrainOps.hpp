#pragma once
#include "kansai/Tensor.hpp"

#include <cstdint>
#include <vector>

// Fused training ops (one autograd node each, instead of a chain of small
// broadcast ops). Float32 only; each falls back to, or is checked against,
// the composition it replaces.
namespace kan {

// softmax(x * scale + mask) over the last axis. `scale` is applied only when
// `has_scale`; `mask` (optional, must not require a gradient) is additive and
// broadcasts over the leading axes: its shape, without leading 1s, must equal
// the trailing axes of x (e.g. a (1, 1, T, S) causal mask for (B, H, T, S)
// scores). Any other mask shape uses the composed path.
Tensor fused_softmax(const Tensor& x, bool has_scale, float scale, const Tensor* mask);

// Scaled dot-product attention: softmax(q k^T * scale + mask) v over the last two axes, for q (..., Tq, d) and k, v
// (..., Tk, d) with equal leading axes and one dtype. `causal` keeps key j for query i only if j <= i (top-left);
// `mask` (optional, must not require a gradient) is additive, broadcast as for fused_softmax. With GPU compute on and
// a head size the kernel takes (a multiple of 16, up to 128; up to 64 in float32), one fused kernel computes it a
// block of keys at a time without storing the (Tq x Tk) scores, and backward recomputes them a block at a time
// (FlashAttention-2, deterministic): memory O(T) instead of O(T^2). Its values differ from the composition's by
// rounding (the probabilities are rounded to q's dtype before they multiply v; the composition also rounds the
// scores). Otherwise, and for a mask needing a gradient, it is the composition q.matmul(k^T), fused_softmax, matmul v.
// heads > 0: q (..., Tq, heads * d), k and v (..., Tk, heads * d) -- the projections' outputs as they come -- and the
// result in that layout too (..., Tq, heads * d): the fused kernel reads and writes it in place, with no head split or
// merge; the scores' logical shape, which a mask broadcasts against, is (..., heads, Tq, Tk).
// kv_heads > 0 (needs heads > 0): grouped-query attention, k and v (..., Tk, kv_heads * d), each key/value head shared
// by heads / kv_heads consecutive query heads.
Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, float scale, const Tensor* mask, bool causal,
                 int64_t heads = 0, int64_t kv_heads = 0);

// A Linear layer and what commonly follows it: [residual +] [gelu(] x.matmul(w) [+ bias] [)] for x (..., K) and w
// (K, N). With GPU compute on and float16/bfloat16 operands of one dtype, one product computes it, its epilogue
// rounding each step as the separate op would, so values and gradients have the separate ops' bits (the gradients
// come from the same kernels: GELU's from the saved pre-activation, the bias's summed down, the product's from two
// products). Otherwise it is those separate ops.
Tensor linear(const Tensor& x, const Tensor& w, const Tensor* bias, bool gelu, const Tensor* residual);

// A projection with a LoRA adapter: [residual +] ((x.matmul(w) [+ bias]) + x.matmul(a).matmul(b).mul(scale)), scale a
// constant of x's dtype. With GPU compute on in float16/bfloat16: three products, the scale and both sums in their
// epilogues with the separate ops' rounding, one node whose gradients are the separate graph's (same kernels, same
// order of sums, folding into a gradient already accumulated as that graph would). Otherwise those separate ops.
Tensor lora_linear(const Tensor& x, const Tensor& w, const Tensor* bias, const Tensor& a, const Tensor& b, const Tensor& scale,
                   const Tensor* residual);

// LayerNorm over the last axis with weight and bias of shape (n,).
Tensor layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps);

// Mean cross-entropy of (N, V) logits against N integer class indices;
// returns a shape-[1] tensor, like Tensor::cross_entropy.
Tensor cross_entropy_index(const Tensor& logits, const std::vector<int64_t>& targets);

// One in-place Adam/AdamW step on a float32 parameter and its moments; see
// cpu::adam_step for the exact arithmetic.
void adam_step_(Tensor& p, const Tensor& grad, Tensor& m, Tensor& v, float b1, float one_minus_b1, float b2,
                float one_minus_b2, float eps, float lr_over_bc1, float inv_bc2, bool decay, float decay_alpha);

// adam_step_'s update for a parameter, gradient or moments that aren't all float32 (each may be float32, float16 or
// bfloat16): values are read as float32, updated with adam_step_'s exact arithmetic, and stored back rounded. With
// `master` (float32, the parameter's shape) the update runs on master, the parameter's true value, and p receives it
// rounded to nearest. Otherwise `rounding` decides how p is stored: 0 to nearest even, 1 stochastically (bfloat16 only,
// from a counter-based hash of `seed` and the element index, so a step replays bit for bit), 2 with a Kahan error term
// kept in `comp` (p's dtype and shape). Runs on the CPU.
void adam_step_mixed_(Tensor& p, const Tensor& grad, Tensor& m, Tensor& v, Tensor* master, Tensor* comp, float b1,
                      float one_minus_b1, float b2, float one_minus_b2, float eps, float lr_over_bc1, float inv_bc2,
                      bool decay, float decay_alpha, int rounding, uint64_t seed);

}  // namespace kan
