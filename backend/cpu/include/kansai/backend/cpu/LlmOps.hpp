#pragma once
// Kernels for the building blocks of Llama-family transformer decoders:
// RMSNorm, SiLU / SwiGLU, rotary position embeddings. Plain float32,
// raw-pointer, each with the matching backward.

#include <cstdint>

namespace kan::cpu {

// y = x * sigmoid(x)
void silu_fwd(const float* x, float* out, int64_t n);
void silu_bwd(const float* x, const float* grad_out, float* grad_in, int64_t n);

// y = silu(gate) * up  -- the gated feed-forward activation (SwiGLU), fused
// so the intermediate silu(gate) is never written out.
void swiglu_fwd(const float* gate, const float* up, float* out, int64_t n);
void swiglu_bwd(const float* gate, const float* up, const float* grad_out, float* grad_gate, float* grad_up,
                int64_t n);

// Root-mean-square layer norm over the last axis (length d), `rows` rows:
//   inv_rms[r] = 1 / sqrt(mean(x[r]^2) + eps);  y[r] = x[r] * inv_rms[r] * w
// No mean subtraction, no bias (unlike LayerNorm). inv_rms is saved for backward.
void rms_norm_fwd(const float* x, const float* w, float* out, float* inv_rms, int64_t rows, int64_t d, float eps);
// grad_w is ACCUMULATED into (caller zero-initializes); grad_x is overwritten.
void rms_norm_bwd(const float* x, const float* w, const float* inv_rms, const float* grad_out, float* grad_x,
                  float* grad_w, int64_t rows, int64_t d);

// Rotary position embedding, "rotate-half" convention (the Hugging Face
// Llama / Qwen layout, where the head dimension is split into two halves
// that are rotated against each other -- NOT interleaved even/odd pairs).
// x is viewed as [outer, S, hd]; position of row s is pos_offset + s;
// cos/sin are [max_pos, hd/2] tables. For j < hd/2:
//   out[j]      = x[j]      * cos[p][j] - x[j+hd/2] * sin[p][j]
//   out[j+hd/2] = x[j+hd/2] * cos[p][j] + x[j]      * sin[p][j]
void rope_fwd(const float* x, const float* cos, const float* sin, float* out, int64_t outer, int64_t S,
              int64_t hd, int64_t pos_offset);
// The transpose of that rotation (rotation by -theta).
void rope_bwd(const float* grad_out, const float* cos, const float* sin, float* grad_in, int64_t outer, int64_t S,
              int64_t hd, int64_t pos_offset);

// Causal softmax over the last axis (length T) of `rows` rows, with the
// attention mask applied inside the kernel. Row r belongs to query position
// s = r % S (rows are laid out [..., group, S] -- grouped-query attention
// folds the query heads of one KV group into the row axis) and may attend to
// columns j <= offset + s; later columns come out exactly 0 and are never
// read. Skipping the masked half is why this beats softmax(scores + mask).
void causal_softmax_fwd(const float* x, float* out, int64_t rows, int64_t T, int64_t S, int64_t offset);
// dx = y * (dy - sum(dy * y)); masked entries have y == 0 so they get 0.
void causal_softmax_bwd(const float* y, const float* grad_out, float* grad_in, int64_t rows, int64_t T);

// Fused attention for a few query positions (autoregressive decode, S small),
// from the output of the fused qkv projection to the attention context:
//   qkv      [B, S, (nh + 2*nkv) * hd]  (q heads, then k heads, then v heads)
//   k/v cache [B, nkv, max_len, hd]     written in place at positions pos .. pos+S-1
//   out      [B, S, nh * hd]            ready for the output projection
// Per head: optional RMSNorm (q_norm / k_norm, hd weights, Qwen3), rotary
// embedding (rotate-half, tables [>= pos+S, hd/2]; q_cos/q_sin may carry the
// 1/sqrt(hd) attention scale), then softmax(q . K^T) V over the cached
// positions j <= pos + s, with grouped-query sharing (head h reads kv head
// h / (nh / nkv)). Replaces ~20 small ops (slices, transposes, ropes, cache
// writes, score matmul, softmax, value matmul) by two parallel regions.
// Inference only. `qbuf` is scratch of B * nh * S * hd floats.
void decode_attention(const float* qkv, int64_t B, int64_t S, int64_t nh, int64_t nkv, int64_t hd, float* kcache,
                      float* vcache, int64_t max_len, int64_t pos, const float* q_cos, const float* q_sin,
                      const float* k_cos, const float* k_sin, const float* q_norm, const float* k_norm, float eps,
                      float* qbuf, float* out);

}  // namespace kan::cpu
