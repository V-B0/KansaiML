#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

// GPU kernels for training (the counterparts of backend/cpu/TrainOps.hpp and the broadcast/transpose kernels), run
// in place on host memory: Apple Silicon's CPU and GPU share it, so a buffer is wrapped, not copied. Every pointer is
// the start of a page-aligned allocation of `bytes` bytes (every owned kan::Storage is one). Each call encodes one or
// two kernels into the stream (below) and returns; results are visible to the CPU after flush(). Fast math off; row
// reductions use a fixed tree, so results are the same from run to run (they differ from the CPU kernels by float
// rounding).
namespace kan::metal {

struct Buf {
    const void* ptr;
    size_t bytes;
    void** slot = nullptr;   // the owning storage's GPU-buffer slot: the buffer is created once and reused
    int64_t* seq = nullptr;  // the owning storage's last-use slot: each op stamps the number of its command buffer
    int kind = 0;            // its elements: 0 float32, 1 float16, 2 bfloat16 (DType's values). The kernels marked
                             // "any kind" below load and store each operand in its own kind and compute in float32.
};

// The GPU stream. Every kernel below, and stream_gemm, is *encoded* into the open command buffer and returns at once;
// the buffer is committed every few ops, without waiting. Buffers are numbered 1, 2, ... in the order they are opened
// and complete in that order (one queue), and every op stamps its buffer's number into each storage it uses.
// install() gives the stream a counter it keeps at the newest buffer known to have completed. wait_until(n) commits
// what it must and waits until buffer n has completed (later work keeps running), then calls `after` (still holding
// the stream's lock); n beyond the newest buffer means everything.
void install(std::atomic<int64_t>* completed);
void wait_until(int64_t seq, void (*after)());
int64_t encoded_seq();   // the newest buffer's number (0 before the first op)
void release_handle(void* handle);

// C = op(A) @ op(B) for `batch` products laid out one after another (after op: A is M x K, B is K x N): MPS's GEMM,
// encoded into the stream.
void stream_gemm(Buf A, bool trans_a, Buf B, bool trans_b, Buf C, int64_t M, int64_t N, int64_t K, int64_t batch);
// The same product in the fixed order of the CPU's fixed_gemm (backend/cpu/FixedGemm.hpp): the same bits.
void stream_fixed_gemm(Buf A, bool trans_a, Buf B, bool trans_b, Buf C, int64_t M, int64_t N, int64_t K, int64_t batch);
// Whether this GPU's 8 x 8 matrix unit (simdgroup_multiply_accumulate), run over k blocks in order, gives the fixed
// chain bit for bit on 160 test products, normal and extreme values; computed once, on the first call. A diagnostic:
// stream_fixed_gemm doesn't use the unit.
bool matrix_unit_matches_fixed_chain();
// C = op(A) @ op(B) for float16 or bfloat16 A and B (one kind) and C float32 or that kind, read and written in those
// kinds, on the GPU's 8 x 8 matrix unit: products of float16/bfloat16 values are exact in float32, and the unit adds
// them to a float32 accumulator over k = 0, 1, ..., K - 1 in order, from 0, rounding at each step -- the fixed chain
// of stream_fixed_gemm on the upcast inputs, rounded once to C's kind. That is checked on first use against a CPU fma
// chain (low_precision_gemm_matches_chain); where it doesn't hold, or the library needs a newer macOS, or K isn't a
// multiple of 8 (or the contiguous dimension of A or B one of 4), this returns false and encodes nothing.
// An epilogue for stream_gemm_lp (C of the operands' low-precision kind; every Buf of that kind; ptr null = absent):
// C = [residual +] [gelu(] product [+ bias] [)], each step rounded to the kind as the separate op rounds it, so C has
// the separate ops' bits. bias is indexed by column; residual (and pre) are laid out like C; pre receives GELU's
// input (the rounded product plus bias) for backward.
// scaled: first the rounded product times `scale`, rounded (as mul rounds it); residual2: a second residual, added after
// `residual` (LoRA's projections: residual2 + (base + adapter term)).
// scale_a / scale_b: an operand's elements times `in_scale`, rounded to the kind, as they are loaded: the bits of a
// separate mul followed by the product (LoRA's backward: g * scale isn't written out).
struct GemmEpilogue {
    Buf bias{nullptr, 0}, residual{nullptr, 0}, pre{nullptr, 0}, residual2{nullptr, 0};
    bool gelu = false, scaled = false, scale_a = false, scale_b = false;
    float scale = 1.0f, in_scale = 1.0f;
};
bool stream_gemm_lp(Buf A, bool trans_a, Buf B, bool trans_b, Buf C, int64_t M, int64_t N, int64_t K, int64_t batch,
                    const GemmEpilogue* epi = nullptr);
// Whether stream_gemm_lp's kernel built and gave the CPU's fma chain bit for bit on its test products (computed once).
bool low_precision_gemm_matches_chain();
// Fused attention over bh independent (batch x head) slices: O = softmax(Q K^T * scale + mask) V, with Q (bh, tq, d),
// K and V (bh, tk, d), all one kind (any), never storing the (tq x tk) scores; lse (bh * tq, float32) receives each
// row's log-sum-exp for backward. `causal` keeps key j for query i only if j <= i; `mask`, if given (ptr non-null,
// any kind), is added to the scaled scores, row (slice * tq + i) % mask_rows of a (mask_rows, tk) matrix. Each block
// of keys updates a running row maximum and sum; the probabilities are rounded to the operands' kind before they
// multiply V (as FlashAttention does). d must be a multiple of 16, at most 128 (64 for float32). Returns false, with
// nothing encoded, if it doesn't fit or the kernels can't build.
// heads: 1 for (bh, t, d) operands; H for (bh / H, t, H, d) operands -- a projection's output as it comes, each row
// holding every head -- read and written in that layout (o, and the gradients, take their operand's layout).
// kv_heads (0: heads): grouped-query attention, k and v holding kv_heads heads per row, each shared by
// heads / kv_heads query heads (bh counts query slices).
bool attention_fwd(Buf q, Buf k, Buf v, Buf o, Buf lse, Buf mask, int64_t bh, int64_t tq, int64_t tk, int64_t d, float scale,
                   bool causal, int64_t mask_rows, int64_t heads = 1, int64_t kv_heads = 0);
// Its gradients dq, dk, dv (the operands' kind) from o, the upstream gradient dout and lse; dd (bh * tq float32) is
// scratch. The scores are recomputed a block at a time: one kernel accumulates dK and dV per key block, another dQ
// per query block, each in a fixed order, so the result is the same every run (no atomics).
bool attention_bwd(Buf q, Buf k, Buf v, Buf o, Buf dout, Buf lse, Buf dd, Buf mask, Buf dq, Buf dk, Buf dv, int64_t bh, int64_t tq,
                   int64_t tk, int64_t d, float scale, bool causal, int64_t mask_rows, int64_t heads = 1, int64_t kv_heads = 0);

bool train_kernels_available();

// Profiling of the training path: `calls` counts the ops encoded, `wall_s` the time the CPU spent waiting in flush(),
// `busy_s` the GPU's own busy time (each command buffer's GPUEndTime - GPUStartTime, added when it completes).
struct GpuStats {
    int64_t calls = 0, flushes = 0;
    double wall_s = 0, busy_s = 0;
};
GpuStats gpu_stats();
void reset_gpu_stats();
void record_gpu_call(double wall_s, double busy_s);
// Profiling mode (slower: no batching): every op is committed on its own and its GPU time added to the total of the
// function that queued it (MPS products count as "gemm"); gpu_profile() lists (name, GPU seconds, ops). Cleared by
// reset_gpu_stats().
void set_gpu_profiling(bool on);
std::vector<std::tuple<std::string, double, int64_t>> gpu_profile();

// Any kind (Buf::kind; the float32 result on the upcast operands, rounded once to the output's kind):
// softmax_rows_fwd/bwd, layer_norm_fwd/bwd (mean, rstd, pw and pb float32), gelu_fwd/bwd, cross_entropy_fwd/bwd
// (logits and dlogits; lse, loss and mean float32), broadcast_binary, strided_copy, reduce_to, column_sums (part
// float32), gather_rows and scatter_rows. A copy between operands of one low-precision kind keeps the bits. Every
// other kernel here takes float32 only (or its own `kind` argument).
void softmax_rows_fwd(Buf x, Buf out, int64_t rows, int64_t n, bool has_scale, float scale, Buf mask, int64_t mask_rows);
void softmax_rows_bwd(Buf y, Buf dy, Buf dx, int64_t rows, int64_t n, bool has_scale, float scale);
void layer_norm_fwd(Buf x, Buf w, Buf b, Buf out, Buf mean, Buf rstd, int64_t rows, int64_t n, float eps);
// dx, plus per-block partial sums of dw and db (blocks of `block` rows, written to pw/pb as (blocks, n)), which the
// caller adds up in block order.
// acc (ptr non-null; dx's kind): a gradient already accumulated for x, added to dx and rounded as acc.add(dx) rounds.
void layer_norm_bwd(Buf x, Buf w, Buf mean, Buf rstd, Buf dy, Buf dx, Buf pw, Buf pb, int64_t rows, int64_t n,
                    int64_t block, Buf acc = Buf{nullptr, 0});
// float32 <-> float16 (kind 1) / bfloat16 (kind 2), round to nearest even, bit-identical to the CPU's conversions
void cast_to_f32(Buf x, Buf out, int64_t n, int kind);
// clip_grad_norm with each gradient's kind (0 float32, 1 float16, 2 bfloat16): squares summed in float32
void clip_grad_norm_kinds(const Buf* grads, const int* kinds, const int64_t* ns, int64_t count, float max_norm, Buf parts, Buf out);
// x += alpha * y, both float16 (kind 1) or both bfloat16 (kind 2), computed in float32
void axpy_h(Buf x, Buf y, float alpha, int64_t n, int kind);
// Adam for parameters, gradients and moments of any kind (see the CPU's adam_step_mixed); master / comp may be null
void adam_mixed(Buf p, int pk, Buf g, int gk, Buf m, int mk, Buf v, int vk, const Buf* master, const Buf* comp, int64_t n,
                float b1, float one_minus_b1, float b2, float one_minus_b2, float eps, float lr_over_bc1, float inv_bc2,
                bool decay, float decay_alpha, int mode, uint64_t seed);
void cast_from_f32(Buf x, Buf out, int64_t n, int kind);
// Llama-family blocks, any kind: RMSNorm over rows of n (inv: each row's 1 / rms, float32; pw: (blocks, n) float32
// partial sums of the weight's gradient, ptr null to skip), silu(gate) * up, and the rotary embedding of x viewed as
// (rows / (S H), S, H, hd) -- rows = outer * S * H -- at positions pos_offset + s (inverse: rotated back, its backward).
void rms_norm_fwd(Buf x, Buf w, Buf y, Buf inv, int64_t rows, int64_t n, float eps);
void rms_norm_bwd(Buf x, Buf w, Buf inv, Buf dy, Buf dx, Buf pw, int64_t rows, int64_t n, int64_t block);
void swiglu_fwd(Buf gate, Buf up, Buf y, int64_t n);
void swiglu_bwd(Buf gate, Buf up, Buf dy, Buf dgate, Buf dup, int64_t n);
void rope(Buf x, Buf cos, Buf sin, Buf out, int64_t rows, int64_t S, int64_t H, int64_t hd, int64_t pos_offset, bool inverse);
void gelu_fwd(Buf x, Buf out, int64_t n);
void gelu_bwd(Buf x, Buf dy, Buf dx, int64_t n);
// per-row log-sum-exp and loss (logsumexp - logit[target]), and the mean loss in mean[0]
void cross_entropy_fwd(Buf logits, Buf targets_i32, Buf lse, Buf loss, Buf mean, int64_t rows, int64_t V);
void cross_entropy_bwd(Buf logits, Buf targets_i32, Buf lse, float k, Buf dlogits, int64_t rows, int64_t V);
// Clips `count` gradients (ns[i] floats each) to a global L2 norm of at most max_norm without the CPU: out (2 floats)
// receives the norm and the factor min(1, max_norm / (norm + 1e-6)) every gradient is multiplied by. `parts` holds
// clip_parts(ns, count) floats of scratch.
int64_t clip_parts(const int64_t* ns, int64_t count);
void clip_grad_norm(const Buf* grads, const int64_t* ns, int64_t count, float max_norm, Buf parts, Buf out);
void adam_step(Buf p, Buf g, Buf m, Buf v, int64_t n, float b1, float one_minus_b1, float b2, float one_minus_b2, float eps,
               float lr_over_bc1, float inv_bc2, bool decay, float decay_alpha);
// out = a op b with NumPy broadcasting already resolved into per-axis element strides (0 on broadcast axes) over
// the output shape; at most 8 axes. op: 0 add, 1 sub, 2 mul.
void broadcast_binary(Buf a, const int64_t* a_strides, Buf b, const int64_t* b_strides, Buf out, const int64_t* shape,
                      int64_t rank, int op);
// out (contiguous, `shape`) = x read with `x_strides` (a permutation of x's own strides); at most 8 axes.
void strided_copy(Buf x, const int64_t* x_strides, Buf out, const int64_t* shape, int64_t rank);
// out (the kept axes, in order) = g summed over the axes marked `reduced`; g is contiguous with `strides`.
void reduce_to(Buf g, const int64_t* shape, const int64_t* strides, const bool* reduced, int64_t rank, Buf out);
// x += alpha * y, n floats, in place (x and y may be the same buffer)
void axpy(Buf x, Buf y, float alpha, int64_t n);
// out[j] = sum over i of g[i, j] for a contiguous (R, N) g: P chunks of rows_per rows summed in parallel into part
// (P x N floats), then added in order
void column_sums(Buf g, Buf part, Buf out, int64_t R, int64_t N, int64_t P, int64_t rows_per);
// embedding lookup: out[i, :] = x[idx[i], :] (idx int32)
void gather_rows(Buf x, Buf idx, Buf out, int64_t n, int64_t D);
// its gradient: out[v, :] = sum of g[order[k], :], k in [start[v], start[v + 1]) (int32 CSR, rows in increasing order)
void scatter_rows(Buf g, Buf order, Buf start, Buf out, int64_t V, int64_t D);

}  // namespace kan::metal
