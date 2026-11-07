#pragma once
#include "kansai/Tensor.hpp"

#include <cstdint>
#include <vector>

// Where training ops compute. Apple Silicon's CPU and GPU share memory, so there are no GPU tensors and no copies:
// with GPU compute on, an op whose work is large enough runs its kernel on the GPU directly on the tensors' own
// buffers and waits for it; everything else runs on the CPU as before. Results agree with the CPU path to float
// rounding (different kernels sum in a different order), not bit for bit.
namespace kan {

// Turns GPU compute on or off for the whole process; turning it on throws if there is no Metal device.
void set_gpu_compute(bool on);
// Overrides the process-wide switch for the calling thread only: 1 on, 0 off, -1 follow the process (the default).
// Lets one thread train on the CPU while another trains with GPU compute, at the same time.
void set_thread_gpu_compute(int mode);
// Whether GPU compute is on for the calling thread.
bool gpu_compute();
// How many ops have run on the GPU in this process (for tests and profiling).
int64_t gpu_dispatches();
// Waits for all queued GPU work (it is otherwise waited for automatically when the CPU touches tensor memory).
void gpu_sync();

// C = op(A) @ op(B) for `batch` products laid out one after another (after op: A is M x K, B is K x N, C is M x N).
// Runs on the GPU and returns true when GPU compute is on, the product is large enough to be worth a dispatch, and
// all three tensors own page-aligned memory; otherwise does nothing and returns false (the caller uses the CPU).
bool gpu_gemm(const Tensor& A, bool trans_a, const Tensor& B, bool trans_b, Tensor& C, int64_t M, int64_t N, int64_t K,
              int64_t batch = 1);
// The same product for float16 or bfloat16 A and B (one dtype), C float32 or that dtype, read and written in those
// dtypes (metal::stream_gemm_lp): each output is the float32 fma chain over k in order on the upcast inputs -- the
// fixed-order product's bits -- rounded once to C's dtype. False (nothing done) when GPU compute is off, the dtypes
// or shape don't fit (K a multiple of 8, A's and B's contiguous dimension of 4), or this GPU's matrix unit failed the
// check against that chain.
bool gpu_gemm_lp(const Tensor& A, bool trans_a, const Tensor& B, bool trans_b, Tensor& C, int64_t M, int64_t N, int64_t K,
                 int64_t batch = 1);
// y = [residual +] [gelu(] x @ w [+ bias] [)] for float16/bfloat16 x (..., K), w (K, N), bias (N), residual and y
// (..., N), all one dtype: one product whose epilogue rounds each step as the separate op does (the same bits as
// x.matmul(w).add(bias).gelu() and residual.add(...)); pre, if given (with gelu), receives GELU's input. False when it
// doesn't apply (GPU compute off, other dtypes or shapes, a product small enough for the CPU).
bool gpu_linear_lp(const Tensor& x, const Tensor& w, const Tensor* bias, bool gelu, const Tensor* residual, Tensor& y, Tensor* pre);
// C = R + (the product, rounded): gpu_gemm_lp with a gradient already accumulated added in its epilogue, rounded as
// R.add(product) rounds -- the same bits as the product followed by that add. R: C's dtype and size.
bool gpu_gemm_lp_acc(const Tensor& A, bool trans_a, const Tensor& B, bool trans_b, Tensor& C, int64_t M, int64_t N, int64_t K,
                     int64_t batch, const Tensor& R);
// C = [residual2 +] [residual +] ([the rounded product * scale] [+ bias]), each step rounded as the separate op
// rounds it (gpu_gemm_lp with metal::GemmEpilogue's parts); every tensor of A's float16/bfloat16 dtype.
bool gpu_gemm_lp_epi(const Tensor& A, bool trans_a, const Tensor& B, bool trans_b, Tensor& C, int64_t M, int64_t N, int64_t K,
                     const Tensor* bias, const Tensor* residual, const Tensor* residual2, const float* scale);
// gpu_gemm_lp (or, with R, gpu_gemm_lp_acc) with one operand's elements multiplied by `scale` and rounded to the dtype
// first (which: 0 A, 1 B), the same bits as that mul followed by the product, without writing the scaled operand out.
// False, with nothing done, where gpu_gemm_lp would be.
bool gpu_gemm_lp_scaled(const Tensor& A, bool trans_a, const Tensor& B, bool trans_b, Tensor& C, int64_t M, int64_t N, int64_t K,
                        int which, float scale, const Tensor* R);
// Whether gpu_gemm_lp is available here: its kernel built and gave the CPU's fma chain bit for bit on its test products.
bool gpu_low_precision_gemm_exact();

// The training kernels. Each returns true if it ran on the GPU (GPU compute on, enough work, every tensor owns
// page-aligned memory) and false if the caller should run the CPU kernel instead. Tensors may be float32, float16 or
// bfloat16 in any mix, except where noted (statistics such as LayerNorm's mean and rstd and cross-entropy's lse are
// float32; gpu_axpy, gpu_adam_step and gpu_gemm take float32 only): each kernel loads its operands in their own
// dtypes, computes exactly as for float32 and rounds each result once to its output's dtype. The thresholds are where
// the GPU stops losing to the threaded CPU kernels once its ~0.1 ms round trip is counted.
// dst = src converted, float32 <-> float16 / bfloat16, on the GPU (round to nearest even, bit-identical to the CPU's
// conversion); false if GPU compute is off, the tensors are small, or the pair isn't one of those.
bool gpu_cast(const Tensor& src, Tensor& dst);
// adam_step_mixed_ on the GPU (master / comp may be null); see core/include/kansai/TrainOps.hpp
bool gpu_adam_mixed(Tensor& p, const Tensor& g, Tensor& m, Tensor& v, Tensor* master, Tensor* comp, float b1, float one_minus_b1,
                    float b2, float one_minus_b2, float eps, float lr_over_bc1, float inv_bc2, bool decay, float decay_alpha,
                    int rounding, uint64_t seed);
// Fused attention on the GPU (metal::attention_fwd / attention_bwd): q (..., tq, d), k and v (..., tk, d) of one dtype,
// o like q, lse float32 with one value per row of q; mask (any float dtype) is added to the scaled scores, row
// (slice * tq + i) % mask_rows. False (nothing done) when GPU compute is off or the shapes or dtypes don't fit.
// heads > 0: q (..., tq, heads * d), k and v (..., tk, heads * d) -- the projections' outputs, every head in each row --
// with o and the gradients in the same layout.
// kv_heads > 0 (with heads > 0): grouped-query attention, k and v (..., tk, kv_heads * d).
bool gpu_attention_fwd(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& o, Tensor& lse, const Tensor* mask,
                       int64_t mask_rows, float scale, bool causal, int64_t heads = 0, int64_t kv_heads = 0);
bool gpu_attention_bwd(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& o, const Tensor& dout, const Tensor& lse,
                       const Tensor* mask, int64_t mask_rows, float scale, bool causal, Tensor& dq, Tensor& dk, Tensor& dv,
                       int64_t heads = 0, int64_t kv_heads = 0);
// x += alpha * y for float16/bfloat16 x and y of the same dtype, on the GPU
bool gpu_axpy_lowp(Tensor& x, const Tensor& y, float alpha);
bool gpu_softmax_fwd(const Tensor& x, Tensor& out, int64_t rows, int64_t n, bool has_scale, float scale, const Tensor* mask,
                     int64_t mask_rows);
bool gpu_softmax_bwd(const Tensor& y, const Tensor& dy, Tensor& dx, int64_t rows, int64_t n, bool has_scale, float scale);
bool gpu_layer_norm_fwd(const Tensor& x, const Tensor& w, const Tensor& b, Tensor& out, Tensor& mean, Tensor& rstd,
                        int64_t rows, int64_t n, float eps);
// dw / db may be null when not needed
// acc: a float16/bfloat16 gradient already accumulated for x (dx's dtype and size), added to dx as acc.add(dx) would
bool gpu_layer_norm_bwd(const Tensor& x, const Tensor& w, const Tensor& mean, const Tensor& rstd, const Tensor& dy, Tensor& dx,
                        Tensor* dw, Tensor* db, int64_t rows, int64_t n, const Tensor* acc = nullptr);
// Llama-family blocks (metal::rms_norm_fwd/bwd, swiglu_fwd/bwd, rope): inv float32, one value per row; dw may be
// null; rope rotates x viewed as (outer, S, H, hd), back when inverse.
bool gpu_rms_norm_fwd(const Tensor& x, const Tensor& w, Tensor& y, Tensor& inv, int64_t rows, int64_t n, float eps);
bool gpu_rms_norm_bwd(const Tensor& x, const Tensor& w, const Tensor& inv, const Tensor& dy, Tensor& dx, Tensor* dw, int64_t rows,
                      int64_t n);
bool gpu_swiglu_fwd(const Tensor& gate, const Tensor& up, Tensor& y);
bool gpu_swiglu_bwd(const Tensor& gate, const Tensor& up, const Tensor& dy, Tensor& dgate, Tensor& dup);
bool gpu_rope(const Tensor& x, const Tensor& cos, const Tensor& sin, Tensor& out, int64_t S, int64_t H, int64_t hd, int64_t pos_offset,
              bool inverse);
bool gpu_gelu_fwd(const Tensor& x, Tensor& out);
bool gpu_gelu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx);
// the mean loss in mean_out[0] (written on the GPU: nothing waits for it)
bool gpu_cross_entropy_fwd(const Tensor& logits, const std::vector<int64_t>& targets, Tensor& lse, Tensor& mean_out);
// Clips the gradients to a global L2 norm of at most max_norm on the GPU (each one, however small); norm_coef gets the
// norm and the factor applied, min(1, max_norm / (norm + 1e-6)). The gradients are scaled in place.
bool gpu_clip_grad_norm(const std::vector<Tensor>& grads, float max_norm, Tensor& norm_coef);
// x += alpha * y in place (Tensor::add_), any size, while GPU compute is on
bool gpu_axpy(Tensor& x, const Tensor& y, float alpha);
bool gpu_cross_entropy_bwd(const Tensor& logits, const std::vector<int64_t>& targets, const Tensor& lse, float k, Tensor& d);
bool gpu_adam_step(Tensor& p, const Tensor& g, Tensor& m, Tensor& v, float b1, float one_minus_b1, float b2, float one_minus_b2,
                   float eps, float lr_over_bc1, float inv_bc2, bool decay, float decay_alpha);
// out = a op b (0 add, 1 sub, 2 mul), NumPy broadcasting over out's shape
bool gpu_broadcast_binary(const Tensor& a, const Tensor& b, Tensor& out, int op);
bool gpu_transpose(const Tensor& x, int64_t dim0, int64_t dim1, Tensor& out);
// out = grad summed down to out's shape (NumPy broadcasting in reverse): in the CPU kernel's summation order, except
// when many rows sum into few outputs (a bias's gradient), which are summed in parallel chunks (a fixed order too)
bool gpu_reduce_to(const Tensor& grad, Tensor& out);
// out = x broadcast up to out's shape
bool gpu_broadcast_to(const Tensor& x, Tensor& out);
bool gpu_copy(const Tensor& src, Tensor& dst);
// rows of a 2-D x (embedding lookup), and its gradient (V rows; each sums the rows that chose it, in order)
bool gpu_index_select0(const Tensor& x, const std::vector<int64_t>& idx, Tensor& out);
bool gpu_index_select0_bwd(const Tensor& grad, const std::vector<int64_t>& idx, Tensor& out);

}  // namespace kan
