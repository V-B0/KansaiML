# Kansai devlog

The engineering diary: every design decision, every benchmark actually
run, every bug found and how, in the order it happened. See
[README.md](README.md) for the project overview, build instructions, and
current status at a glance -- this file is the detailed record behind it.

Milestone 0 (Phase 1) is done: a CPU-only tensor engine with working
reverse-mode autograd, proven by training a 2-layer MLP on XOR. Phase 2
(KIR) is done -- see below. A real Metal (Phase 3) backend now also
exists, on the same terms: real GPU kernels, tested, benchmarked
honestly.

## What's here

- `core/` — `Tensor`, `Storage`, `StoragePool` (the memory planner's
  pooled allocator), and the autograd engine (`GradNode` +
  `Tensor::backward()`, a tape-based reverse-mode implementation)
- `backend/cpu/` — raw float-buffer kernels (Accelerate-backed `matmul`
  on macOS, portable triple-loop fallback elsewhere)
- `backend/metal/` — a real Metal compute backend: a hand-written,
  16x16-tiled MSL `matmul` (compiled at runtime via
  `MTLDevice::newLibraryWithSource`, dispatched through
  `MTLComputeCommandEncoder`) plus `bias_relu` (fused) and `add_bias`;
  `matmul_mps` (Apple's `MPSMatrixMultiplication`) is what actually
  reaches parity with Accelerate and is `run_metal`'s default matmul --
  see the Phase 3 section for the honest comparison between all three
- `python/` — nanobind bindings (`_core`) plus `kansai.nn` (now including
  `Conv2d`) / `kansai.optim`
- `python/kansai/kir.py` — KIR prototype: `Graph`/`Node` schema, an
  operator-overload tracer (`kir.trace`, `kir.jit`), a reference
  interpreter (`kir.run`), dead code elimination
  (`kir.dead_code_elimination`), pattern-matched elementwise fusion
  (`kir.elementwise_fusion`, `kir.run_fused`), a memory planner
  (`kir.plan_memory`, `kir.run_planned`), and source-transform autograd
  (`kir.grad`, `kir.find_constant`)
- `tests/test_xor.py` — the Milestone 0 acceptance test
- `tests/test_kir_trace.py` — the Phase 2 tracing smoke test: trace/replay
  parity with eager, DCE correctness (including on an unused
  placeholder), and a full XOR training loop run entirely through the
  jit'd forward pass
- `tests/test_kir_fusion.py` — the Phase 2 fusion smoke test:
  correctness on both known fused patterns plus a timing benchmark
  proving the fused path is actually faster, not just numerically equal
- `tests/test_grad_check.py` — numerical gradient checking (central
  differences) for matmul and the Linear+ReLU forward shape, against
  first principles rather than "training still converges"
- `tests/test_kir_memory_planner.py` — plan correctness (no
  overlapping-liveness nodes share a slot), safety across many pooled
  runs with fresh random inputs, the pool actually converging instead of
  growing, the forward-only safety guard, and a timing benchmark at a
  scale where pooling is measured to actually win (see below for where
  it doesn't)
- `tests/test_kir_grad.py` — source-transform autograd: numerical
  gradient checks against central differences with the eager engine
  never involved, an exact cross-check against the eager engine as an
  independent second implementation, and a full XOR training loop where
  `.backward()` is never called at all
- `tests/test_metal_backend.py` — Phase 3: kernel correctness against
  CPU, `run_metal` correctness end-to-end on the fused Linear->ReLU->
  Linear graph, a size-sweep benchmark against Accelerate (see below for
  the honest result), and the batched-elementwise-chain benchmark on a
  real (not synthetic) chained graph
- `tests/test_conv2d.py` — Conv2d: forward checked against an
  independent direct/naive nested-loop reference (not just a
  self-consistency check), backward checked numerically, a tiny conv
  net trained by ordinary SGD to a real, checkable near-zero-loss target
  (not a threshold picked by guessing -- see the file for why an
  earlier classification-shaped target had an unreachable ~0.365
  theoretical floor), and KIR trace/run/run_planned integration

## Phase 2 status

Built: the KIR node/graph schema, a tracer (`kir.trace`), a naive
interpreter (`kir.run`), `kir.jit` (shape-specialized trace + cache +
replay), and dead code elimination as the first optimization pass. The
interpreter dispatches back to the real, autograd-tracked `Tensor` ops in
traced order, so `backward()` and the optimizer work through a jit'd
forward pass exactly as they do in eager mode — verified by training XOR
to convergence through `kir.jit(model.__call__)` instead of calling
`model(x)` directly.

This is a Python-side prototype of the schema, not the production IR —
per the project plan, KIR is meant to live in C++ as the real contract
between the frontend and every backend. Prototyping the tracing and pass
semantics here first, cheaply, is what de-risks that C++ implementation.

Elementwise fusion is also built (`kir.elementwise_fusion` +
`kir.run_fused`): it recognizes two chains -- `bias_add -> relu` (every
Linear layer's forward epilogue) and `sub -> mul(self)` (the diff*diff
core of MSE loss) -- and replaces each match with a single node that
runs a dedicated, straight-line C++ kernel in one pass instead of two or
three. It's a small, explicit lookup table of known patterns, not a
general "fuse any elementwise chain" compiler, and that was a real
finding, not a design choice made up front: a first version *was*
general, compiling arbitrary chains to a tiny per-element bytecode
interpreted by a generic stack machine. It was correct but measured
~7x *slower* than running the ops unfused, because interpreting a
bytecode per element can't be auto-vectorized, and for ops this cheap
(a single flop each) that dispatch overhead swamps the memory bandwidth
it was supposed to save. The pattern-matched version -- each recognized
chain gets its own plain, vectorizable loop, same style as the unfused
kernels -- measures a genuine ~2.2x speedup on a 2M-element benchmark
(`tests/test_kir_fusion.py`). Forward-only, deliberately: a fused
node's output carries no `grad_node`, so it's for inference/benchmarking
paths, not for dropping into a training loop as-is.

Layout optimization is also built, in a scoped-down form worth being
explicit about: the roadmap's original "layout optimizer" bullet meant
NCHW ↔ NHWC, which has no material to work with yet -- Kansai has no
`Conv2d` or 4D tensor at all (it was listed in Phase 1's roadmap but
never actually built in Milestone 0). What *is* real and load-bearing
today: `matmul`'s backward pass used to materialize a full transposed
copy of one operand (`transpose2d`) before its two gradient matmuls --
an extra allocation and a full read+write pass over memory for
something BLAS already does for free via its transpose flag. Replaced
with `matmul_nt`/`matmul_tn` (backend/cpu/Ops.hpp), which read the
original buffer directly (`CblasTrans`, or the portable fallback's
swapped indexing) -- same underlying principle as NCHW/NHWC layout
optimization (avoid physically moving data; choose how it's *read*
instead), just applied to where it actually matters in this codebase.
Measured ~7x faster for a single grad_a computation at a
Linear(512→512)-at-batch-256 size (a standalone benchmark, since the
old code path no longer exists to compare against in-repo). Correctness
is verified by `test_grad_check.py`'s numerical gradient check, which
is a stronger guarantee than comparing against the old implementation
would have been -- it validates the new kernels from first principles.

The memory planner is also built, and it's the one optimization this
session where the honest story is genuinely mixed rather than a clean
win. `kir.plan_memory(graph)` does real liveness analysis (each node's
last-use index) plus a greedy slot assignment (same family as
linear-scan register allocation) -- on the traced Linear->ReLU->Linear
forward, 5 nodes need a buffer but only 1 slot is ever concurrently
live, since it's a strict chain with no branching. `kir.run_planned`
executes a graph pooling every intermediate through a `StoragePool`
(backend: a first-fit free list) instead of malloc'ing fresh per node,
releasing each buffer the instant its last consumer (per the plan) has
run. Every op reaches the pool completely transparently -- the pool
hooks into `Tensor::zeros()`, the one place every op already builds its
output, so `add`/`matmul`/`relu`/etc needed zero changes.

Measured, not assumed: at the tiny XOR scale, pooling is a net *loss*
(~0.8-0.95x) -- the Python-level release bookkeeping plus its handful of
extra nanobind calls per run costs more than the malloc/free it avoids
for a few dozen floats. It crosses over, measured, around feature-dim
~1000 at batch 128: large enough that a fresh buffer's page faults
(touching never-before-mapped memory) cost more than this function's
own fixed per-call overhead, so reusing an already-resident buffer wins
outright -- 1.25-1.28x measured at dim 1024-2048. Same lesson as
elementwise fusion's first (bytecode-interpreter) attempt, applied
without needing to relearn it: measure the actual crossover, because
"avoids work" doesn't automatically mean "faster" once there's fixed
overhead on the path doing the avoiding.

Forward-only and enforced, not just documented: `run_planned` asserts
every input has `requires_grad=False`, refusing to run rather than risk
a pooled buffer getting reused while a `GradNode` still expects to read
it during a later `.backward()` -- silent memory corruption is a far
worse failure mode than a wrong forward value, so this is a hard check.
The graph's own output is deliberately never auto-released (the
function can't know how long the caller wants to keep it); the caller
calls `core.release_to_pool(pool, result)` once done with it, same as
any pooled allocator -- forgetting to do so was the first bug this pass
actually tripped over during testing (the output alone re-mallocing
every call, since nothing told the pool it was free).

Source-transform autograd is also built now: `kir.grad(graph, wrt)`
returns a *new* Graph computing gradients, not a tape replayed at
runtime -- the last of the project's original design decisions that was
still open. Every op in the forward graph is re-embedded into the new
graph first (so vjp rules have primal values available -- relu's needs
its input's sign, mul's needs the other operand), then walked in
reverse applying one vjp rule per op, accumulating cotangents into any
node with more than one consumer -- the same algorithm
`Tensor::backward()` already runs over the eager tape, just building
graph nodes here instead of executing real ops. `kir.find_constant`
locates the node holding a specific parameter Tensor, for building the
`wrt` list. A handful of ops needed exposing as first-class,
forward-only primitives to make this possible: `matmul_nt`/`matmul_tn`
(the same transpose-avoiding kernels the layout optimization built, now
also reachable from a *graph*, not just Tensor::matmul's own C++
backward closure), `relu_backward`, `sum_axis0` (bias-add's vjp), and
`broadcast_scalar` (sum/mean's vjp -- spreading a scalar cotangent back
out to a shape). A graph with more than one requested gradient returns
them packed into a `"tuple"` node, unpacked into a real Python tuple by
`run()`/`run_fused()`'s dispatch loops.

Verified three ways, each a stronger claim than the last:
numerically, against central differences, with the eager engine never
invoked anywhere in the check (`kir.trace` -> `kir.grad` -> `kir.run`,
start to finish); exactly, cross-checked against the eager engine as an
independent second implementation of the same math (both came back
identical to the bit -- unsurprising once you notice both paths
bottom out in the very same `matmul_nt`/`matmul_tn`/etc. kernels, but
worth having as a check that isn't just "close enough"); and
practically, training XOR to convergence with `.backward()` never
called anywhere in the loop -- gradients come entirely from running the
graph `kir.grad()` built once, ahead of time.

The honest cost, measured rather than left implicit: a training step
through `kir.grad()` takes about 1.6x as long as eager `backward()`,
because the backward graph recomputes the *entire* forward pass
internally (vjp rules need primal values, and this doesn't yet share
them with a separately-run forward graph) on top of the general
overhead of a Python-level graph interpreter versus calling eager
`Tensor` methods directly. A joint forward+backward graph sharing primal
computation would remove the doubled forward pass; not built here.

Must run on an *unfused*, *unplanned* graph, in that order deliberately:
apply `elementwise_fusion`/`plan_memory` to `grad()`'s result afterward
if wanted, never before, since the vjp rules are written against the
unfused op vocabulary. And a `grad()`-produced (multi-output, `"tuple"`)
graph doesn't work with `run_planned` yet -- see that function's own
docstring for the specific, understood hazard (a returned gradient's
buffer could be handed to a later node before the caller reads it) and
why it fails loudly (`KeyError`) rather than unsafely.

Not yet built: an actual layout optimizer once there's a layout-
sensitive op (Conv2d) for one to work on, and differentiating through
the backward graph itself (higher-order gradients).

Known limitations:

- `kir.jit` bakes any non-traced operand (a Module's weight/bias) into
  the graph as a constant node holding a *reference* to that Tensor.
  This stays correct across a training loop only because `SGD.step()`
  mutates parameters in place — a functional/immutable parameter-update
  scheme would break it silently. Solving that properly (weights as
  their own kind of graph input, not a baked-in constant) is later
  Phase 2 work.
- `Linear`'s weight init draws from `random_device` unless given an
  explicit `seed`. With plain SGD and ReLU, an unlucky init can push
  every hidden unit permanently negative within the first ~20 steps
  ("dying ReLU": all-zero gradient forever after, loss stuck predicting
  the batch mean). A 20-trial sweep at `lr=0.5` failed on 10 of them;
  `lr=0.1` failed on 0/20 over 1000 steps but still 1/50 -- real, if
  rare. `tests/test_xor.py` and `test_kir_trace.py` pass explicit,
  swept-and-verified seeds for exactly this reason: a smoke test that
  passes or fails by the luck of an unseeded RNG isn't actually testing
  anything reliably.
- Numerically gradient-checking a ReLU network is inherently fragile
  right at a near-zero pre-activation: perturbing by +/-EPS can flip the
  ReLU gate on only one side of the central difference, producing a
  large discrepancy that reflects the check, not the engine. Found this
  directly: `test_grad_check.py` originally shared one `random.seed(0)`
  across two unrelated test blocks, and adding the matmul check before
  the Linear+ReLU one silently shifted the second block's values onto
  exactly this boundary with zero changes to that block's own code.
  Fixed by giving each block its own `random.Random(seed)` instance —
  no shared global RNG state across unrelated sections — plus an
  explicit assertion that no pre-activation sits within 0.05 of zero,
  so a future coincidence like this fails with a clear message instead
  of a confusing gradient mismatch.

## Phase 3 status: a real Metal backend

`backend/metal/` runs actual GPU compute on this machine's own GPU --
MSL shaders (`matmul`, `bias_relu`, `add_bias`, and more added as the
backend's op coverage grew, see below), compiled at runtime via
`MTLDevice::newLibraryWithSource` (this machine has only Command Line
Tools, not full Xcode, so the offline `metal`/`metallib` compilers
aren't available -- runtime compilation doesn't need them), dispatched
through `MTLComputeCommandEncoder`. `kir.run_metal(graph, *args)` takes
an *already-fused* graph (`elementwise_fusion`'s output) and dispatches
`matmul` and `fused_bias_relu` to Metal, a plain bias-broadcast `add`
(a layer's unactivated final output) to `metal_add_bias`, and
everything else (the loss computation -- tiny, and not what this
demonstrates) to CPU. Correctness is verified at the kernel level and
end-to-end on the real Linear->ReLU->Linear graph, matching CPU to
within expected floating-point reduction-order differences (GPU and CPU
sum in different orders; exact bit-for-bit agreement was never the
right bar).

The honest performance result: **Metal loses to Accelerate at every
size tested**, from 64x64 up to 2048x2048 for matmul (0.00x-0.19x) and
from 0.1M to 16.8M elements for a single fused bias+relu kernel call
(0.03x-0.67x) -- though the gap consistently narrows as size grows in
both cases, which is the interesting part. Two real, separate causes,
not one:

1. **Accelerate is exceptional on Apple Silicon.** It uses the AMX
   matrix coprocessor -- a specialized hardware matrix-multiply unit --
   not just NEON/AVX-style vectorization. Beating it needs a seriously
   optimized GPU kernel (shared-memory tiling, register blocking) or
   Apple's own MPSGraph, which likely exploits its own specialized
   hardware paths. The naive kernel here (one GPU thread per output
   element, no tiling at all) was never going to be competitive on raw
   matmul FLOPs -- proving the pipeline and the correctness was the
   actual goal of writing it by hand instead of reaching for MPSGraph
   immediately. Still true, still the single biggest lever left on the
   matmul path -- not addressed by the batching below, which is about
   the elementwise kernels specifically.
2. **The original dispatch design paid real, avoidable overhead on
   every call**: `newBufferWithBytes` copies host memory into a new
   Metal buffer for every argument, and each op got its own command
   buffer plus a blocking `waitUntilCompleted` -- no overlap, no
   batching multiple ops into one command buffer before synchronizing
   once. For the elementwise kernels (bandwidth-bound, no tiling needed
   to be competitive in principle) this was very likely the dominant
   cost, not the compute itself -- which the next section fixes.

### Batching the elementwise kernels into one command buffer

Fixed: `metal::run_elementwise_chain` (backend/metal) encodes a whole
sequence of `bias_relu`/`add_bias` steps into ONE command buffer with
ONE `waitUntilCompleted`, each step's output staying resident on the GPU
and feeding directly into the next step's input -- a new encoder per
step (ended before the next begins), which is the standard way to chain
several dispatches without an explicit fence, since Metal's automatic
hazard tracking makes each step's writes visible to the next step's
reads within one command buffer. Only the first upload and the final
download ever touch host memory, however long the chain.

Measured on an isolated synthetic chain (N steps of alternating
bias_relu/add_bias, nothing else involved): **4-10x faster** than
calling the equivalent stepwise functions N times, depending on batch
size and chain length -- confirming the per-call round trip really was
the dominant cost, not the compute.

Wiring this into `kir.run_metal` needed a second, independent fix, not
just calling the new function: `elementwise_fusion`'s greedy single-use
grouping absorbs a layer's `add,relu` pair *and* the next layer's
unactivated `add` into one three-member group whenever nothing else
consumes the first layer's output, and the fusion pass used to require
a group to match one whole known pattern (`("add","relu")` or
`("sub","mul")`) -- a 3-member group matched neither, so *nothing* in
it got fused at all, silently, for any graph shaped like two chained
layers. Confirmed this directly on a real traced graph before fixing
it, not assumed. Fixed by having `elementwise_fusion` greedily segment
a group into a *sequence* of known 2-node patterns (`_segment_group`)
instead of requiring the whole group to match one shape -- a group
longer than a single recognized pair now fuses each recognizable pair
inside it, chained to whatever's on either side, rather than being
rejected wholesale. `run_metal` then batches any run of consecutive
`fused_bias_relu`/bias-broadcast-`add` nodes it finds (there can be
more than one such run per graph, separated by matmuls, each batched
independently) into a single `metal_elementwise_chain` call.

Measured on the real, now-correctly-fused graph (one matmul feeding a
fused bias+relu immediately followed by another layer's bias-add, batch
128, dim 512): **1.22x** -- smaller than the isolated benchmark's
4-10x, because savings scale with how long the elementwise-only run is,
and this graph has only a two-step run bookended by one matmul (whose
own cost dominates and isn't touched by this fix). A deeper network
with more consecutive elementwise steps between matmuls -- or fusing
matmul itself into the same command buffer -- would show a larger
share of the isolated benchmark's win; not attempted here.

### Tiling the matmul kernel

Fixed, partially: the naive kernel (one GPU thread per output element,
reading full rows of A and columns of B straight from device memory
every time) meant every thread in a threadgroup was independently
re-fetching the *same* data its neighbors were already fetching -- no
reuse at all, purely global-memory-bandwidth bound. `matmul_kernel` now
stages one 16x16 tile of A and one of B into threadgroup (on-chip
shared) memory per step, synchronizes once via `threadgroup_barrier` so
every thread has finished writing before any thread reads, then has all
256 threads in the group reuse those two tiles for 256 multiply-adds
each before moving to the next tile along K -- cutting global memory
traffic by roughly 16x compared to the naive version. Boundary tiles (M,
K, or N not a multiple of 16) are handled by zero-padding an
out-of-range read and masking an out-of-range write, verified directly
against CPU at several non-tile-aligned sizes (17x15x19, 100x50x77,
even 1x1x1), not just the round numbers.

Dispatch had to change alongside the kernel, not just the shader source:
`dispatchThreadgroups:threadsPerThreadgroup:` (a fixed 16x16 per group)
replaced `dispatchThreads:`, deliberately -- the tiled kernel needs
*every* threadgroup to be the full 16x16 even at the M/N boundary, since
every thread must participate in loading the shared tile (only its own
output write is masked); `dispatchThreads`'s non-uniform threadgroup
sizing at boundaries would have handed some boundary groups fewer
threads than 256, leaving part of the shared tile never written by
anyone.

The shader source itself is generated via `[NSString stringWithFormat:]`
now rather than a bare string literal, so the tile size is one real
number substituted into the MSL text rather than a C preprocessor
`#define` that a raw string literal would never have expanded in the
first place (the offline symptom: Metal's compiler would have seen the
literal text `KANSAI_MATMUL_TILE` as an undefined identifier) --
including remembering to escape the two literal `%` (modulo) operators
already in the bias kernels as `%%`, since `stringWithFormat:` treats
every unescaped `%` as its own format specifier.

Measured: tiling gets Metal to **0.22x** at 2048x2048 (up from 0.19x
untiled) -- roughly 15-27% faster than the naive kernel across the
sizes tested, but still 4-5x *slower* than Accelerate everywhere, not
competitive. Single-level tiling with one output element per thread
closes only part of the gap to a specialized, AMX-backed CPU BLAS
implementation. The next section is what actually closes it.

### Reaching parity: MPSMatrixMultiplication

`metal::matmul_mps` calls Apple's own `MPSMatrixMultiplication`
(Metal Performance Shaders) instead of the hand-written kernel --
still genuinely "the Metal backend" (MPS dispatches as Metal compute
through the same command-buffer machinery this project already uses),
just Apple's professionally-tuned GEMM instead of reinventing one by
hand. This was always the documented next step (see "Tiling the matmul
kernel" above) once hand-tiling alone proved insufficient, not a
change of plan.

Measured, warmed up first (see below for why that matters): **MPS
reaches parity with Accelerate around 2048x2048 (0.85x) and wins outright
at 4096x4096 (1.12x) and beyond (1.23x at 8192x8192)** -- a real
crossover, not a rounding-error win. Head to head against the hand-tiled
kernel, MPS wins everywhere measured except a wash at the smallest size
(64x64, 0.99x) -- up to **4.1x faster** at 4096x4096 -- so it replaced
the hand-tiled kernel as `run_metal`'s default matmul dispatch; the
hand-tiled kernel stays available under its own name (`metal_matmul`,
`core.metal_matmul`) as the "written by hand" reference and for direct
comparison, not deleted.

The honest caveat, not swept under the rug: this crossover is
size-shaped, not universal. Large, roughly square matrices are where MPS
wins -- the realistic shape a Linear layer's forward pass actually
produces (a *small* batch dimension against *large* feature dimensions,
e.g. 128x4096 @ 4096x4096) still loses to Accelerate, **0.35x**,
because a thin M dimension means less total work to amortize the fixed
per-call dispatch overhead (buffer creation, command buffer, blocking
wait) against, regardless of how large K and N are. `run_metal` uses
MPS unconditionally rather than switching between kernels by shape,
since it's still a strict upgrade over the hand-tiled kernel at every
size measured, including this one (1.54x faster than hand-tiled at this
exact shape) -- "competitive with Accelerate" and "the best of the
options this backend has" are different claims, and this section is
honest about which one is true where.

Caught before it produced a misleading number: MPS (like most libraries
of its kind) pays a one-time kernel-selection/compilation cost on its
*first* call at a new problem shape. An early, un-warmed benchmark run
produced a 1024x1024 result *slower* than both its 512x512 and 2048x2048
neighbors -- caught by noticing the non-monotonic shape, not by
assuming the first number was right. Every benchmark here now makes one
untimed warm-up call at each exact shape before starting the timed loop,
standard practice for any kernel library with first-use compilation,
applied because it was needed, not on principle alone.

Register blocking, double-buffering, or a larger tile in the hand-tiled
kernel remain real options for anyone who wants to keep pushing the
hand-written path specifically rather than leaning on MPS. Given CUDA
is physically impossible on this machine (no NVIDIA GPU exists to
target) and Vulkan would mean testing against the very same GPU through
an extra translation layer (MoltenVK), Metal was the only backend that
could be verified end-to-end on real hardware in this pass.

### Eliminating the copy: `newBufferWithBytesNoCopy`

The remaining overhead in every Metal call up to this point was
architectural, not computational: `newBufferWithBytes` copies host
memory into a *separate* Metal-owned buffer on every single call, and
the result gets copied *back* to host memory (`memcpy` from
`buf_out.contents`) after every dispatch too -- on Apple Silicon, where
CPU and GPU already share the same physical RAM, both copies are pure
waste, an artifact of the implementation rather than anything the
hardware actually requires.

`newBufferWithBytesNoCopy:length:options:deallocator:` wraps existing
host memory directly, with two hard requirements: the pointer must be
page-aligned, and the caller keeps owning the memory (`deallocator:nil`
here, since a `kan::Tensor`'s `Storage` already manages that lifetime;
letting Metal *also* try to free it would double-free). `Storage`
(`core/Storage.cpp`) didn't meet the first requirement before -- plain
`malloc` on this platform aligns to 16 bytes, not the page size -- so
its allocator now goes through `posix_memalign`, rounding every request
up to at least one full page. That's a real, if small in absolute
terms, cost: every tensor now has a floor of one page (16KB on Apple
Silicon) regardless of how few bytes it logically needs. `nbytes()` was
changed to report that actual (rounded-up) size rather than the
originally requested one -- the only other consumer, `StoragePool`'s
free-list size check, only becomes *more* permissive by seeing the true
figure, so nothing broke there.

With every `Storage` guaranteed page-aligned, every Metal function
(`matmul`, `matmul_mps`, `bias_relu`, `add_bias`,
`run_elementwise_chain`) now wraps its input *and output* buffers
directly via a shared `wrap_no_copy` helper instead of allocating and
copying. The output side removes the trailing `memcpy` entirely -- the
GPU writes straight into the `Tensor`'s own memory, and
`waitUntilCompleted` is exactly the synchronization point that makes
those writes safe to read from the CPU immediately after. In
`run_elementwise_chain` specifically, only the *first* input and the
*last* step's output touch NoCopy wrapping; the intermediate buffers
between steps are pure GPU scratch with no corresponding host tensor,
so there's nothing for them to wrap.

Measured before touching any Metal code: applying only the page-aligned
`Storage` change and rerunning the existing suite caught a real, if
minor, thing on its own -- a benchmark assertion (`batching should be
faster on the real graph`) that had been sitting right at the noise
floor started failing intermittently (confirmed by rerunning the exact
same comparison three times with no code change in between: 0.90x,
1.01x, 1.07x). Not a regression from this work, but a pre-existing
fragility this work's rebuild happened to surface; fixed by taking the
median of five repeated trials instead of one, the standard fix for a
benchmark this close to sub-millisecond noise -- not by loosening the
threshold.

Measured after NoCopy: the whole matmul comparison moved, not just the
weak point.

| Shape | Before (copy) | After (NoCopy) |
|---|---|---|
| 512x512 | 0.21-0.40x | 0.38-0.40x |
| 2048x2048 | 0.76-0.85x | **1.08-1.60x** |
| 4096x4096 | 1.09-1.15x | **1.50-1.57x** |
| 128x4096 @ 4096x4096 (realistic layer) | **0.32-0.35x** | **1.28-1.31x** |

That last row is the one that matters most: the realistic thin-batch
shape a Linear layer's forward pass actually produces was the backend's
one clear weak point two commits ago, losing to Accelerate by 3x. It
now *wins*. That's exactly consistent with the diagnosis at the time --
a thin batch dimension means less compute to amortize *fixed* dispatch
overhead against, and this change is precisely what removed that fixed
cost (two copies per call, gone) rather than adding more compute
throughput. The elementwise batching benchmark moved too (1.27x on this
run, consistent with the 1.1-1.3x range measured previously) --
expected, since eliminating the copies helps every call along that path
equally, not just matmul's.

Not attempted here: extending NoCopy (or the page-alignment it depends
on) to any future backend that doesn't share Metal's unified-memory
assumption -- a discrete GPU with real host/device memory separation
would need actual transfers regardless of alignment, and this
optimization is specific to Apple Silicon's architecture, not a general
technique that would carry over unmodified to, say, a hypothetical CUDA
backend.

## Conv2d

`Tensor::conv2d` (NCHW, `(N,Cin,H,W)` input against `(Cout,Cin,kH,kW)`
weight) is real, not a stub: forward is im2col (unfold each batch
item's input into a `(Cin*kH*kW, Hout*Wout)` patch matrix) followed by
one `matmul` call per batch item -- the same Accelerate-backed kernel
every other op in this codebase already uses, rather than a
hand-written convolution inner loop. Backward reuses the same
transpose-avoiding `matmul_nt`/`matmul_tn` the layout-optimization work
built for `Tensor::matmul`'s own backward, plus `col2im` (im2col's
inverse: a scatter-*add*, since overlapping patches at stride < kernel
size means multiple output positions contribute to the same input
pixel) for the gradient wrt the input.

Correctness is checked two genuinely independent ways on purpose, not
one: forward against a direct, textbook nested-loop convolution with no
im2col or matmul anywhere in it (a self-consistency check like
gradient-checking the *same* forward implementation would never catch
an indexing bug -- both sides would reflect the identical mistake), then
backward against central differences. A tiny `nn.Conv2d` then trains by
ordinary SGD on a task with a *known, exactly representable* target (a
3x3 filter regressing each non-overlapping patch to its own pixel sum,
representable exactly by an all-ones kernel and zero bias) rather than a
threshold picked by guessing: it converges to essentially zero loss and
the learned weight comes out as `[1,1,1,1,1,1,1,1,1]`, exactly the
kernel that reproduces a sum. An earlier version of that same sanity
check used a sign-classification target instead, whose achievable MSE
for any linear (activation-free) model turns out to be ~0.365 by a
symmetry argument -- an assertion threshold below that would have failed
regardless of whether conv2d's gradients were correct, which is exactly
the kind of test that looks like it's checking correctness while
actually just checking whether the target was reachable at all.

KIR integration: `kir.trace` records `conv2d` as a first-class node, and
`kir.run`/`kir.run_planned`/`kir.run_metal` all dispatch it correctly
(verified against eager -- see below for the `run_metal` path
specifically). Not wired into `elementwise_fusion`: no known fused
pattern involves conv2d, so there's nothing to gain from pretending
otherwise. It simply has no case for `"conv2d"`, so a graph containing
one raises a clear `KeyError` there rather than silently mishandling it.

NCHW only, deliberately: no layout optimizer exists yet to choose
between NCHW and NHWC, so there was nothing to gain from supporting
both from day one. Conv2d existing now is what actually gives that
optimizer something to work on -- building it was the whole point of
the "an actual layout optimizer once there's a layout-sensitive op"
line in this README's own earlier Phase 2 section. Not attempted here;
a natural next step whenever it's worth picking up.

## Phase 3 complete: full op coverage and Metal Conv2d

Two gaps remained in `run_metal` after the NoCopy work above: it fell
back to CPU for `sub`/`mul`/`sum`/`mean`/`relu` (the loss computation,
mostly -- `sub -> mul -> mean`, or the `fused_sub_square` shape of it,
plus a solo `relu` wherever one isn't part of a `fused_bias_relu`
pair), and Conv2d had no Metal path at all -- `kir.run_metal` would
`KeyError` outright on a `"conv2d"` node. Both are now closed.

**Elementwise/reduction coverage:** new MSL kernels for `add`, `sub`,
`mul`, `relu` (plain same-shape ops, no broadcast -- the bias-broadcast
cases were already covered by `bias_relu`/`add_bias`), `fused_sub_square`
(the Metal-side twin of the CPU backend's own fused sub-then-square),
and `reduce_sum` (`sum`/`mean` share one kernel via a `scale` parameter
-- 1.0 for sum, `1/n` for mean). The reduction kernel does a grid-stride
accumulation into 256 partial sums followed by a threadgroup-memory tree
reduction; verified correct specifically at n = 255, 256, and 257 to
catch an off-by-one at that fixed 256-thread boundary, with an
n-scaled tolerance for the comparison against CPU (`1e-6 * n`) since
floating-point reduction-order error grows with n by construction, not
by bug. With this, a complete `matmul -> fused_bias_relu -> matmul ->
add -> fused_sub_square -> mean` forward+loss graph now runs
end-to-end on Metal with zero CPU fallback, verified to match
`kir.run()` bit-for-bit on a real run (`cpu=0.358105, metal=0.358105`
-- exact match here, rather than the reduction-order tolerance
elsewhere, because both sides happened to reduce in the same order for
this particular graph shape).

**Metal Conv2d (`metal_conv2d`):** the same im2col+matmul structure as
`Tensor::conv2d` itself, not a separate design -- im2col stays on CPU
(a pure memory-layout unfold, not FLOP-heavy, so there was nothing to
gain from a GPU version of it) and the actual GEMM per batch item goes
through `metal_matmul_mps`, followed by one Metal kernel
(`add_bias_nchw`) for the per-output-channel bias broadcast. That
broadcast needed its own kernel rather than reusing `add_bias`:
`add_bias` broadcasts a bias across the *last* dimension of a 2D
`(batch, features)` tensor, whereas Conv2d's bias broadcasts across the
*channel* dimension of a 4D `(N, C, H, W)` tensor flattened to `(N, C,
HW)` -- a different indexing pattern, not an optional generalization of
the same one.

One page-alignment subtlety caught before it became a runtime bug: the
im2col scratch buffer can't be a plain `std::vector<float>`, because
`metal_matmul_mps` NoCopy-wraps every buffer it's handed (see the
NoCopy section above), which requires page-aligned memory that
`std::vector`'s allocator doesn't guarantee. Using `Tensor::zeros` for
the scratch buffer instead sidesteps the problem entirely -- it's
already page-aligned via `Storage`'s own `posix_memalign`-based
allocator, the same one every other tensor in this codebase goes
through, so the fix cost nothing beyond reusing what already existed.

Correctness: checked directly (`metal_conv2d` vs eager CPU `conv2d`)
across six shapes spanning stride/padding/channel-count combinations,
max error 7.6e-6; and through `kir.run_metal`'s new `"conv2d"` dispatch
case on a traced graph, matching eager to 2.4e-7. No dedicated
register-blocked or tiled Metal convolution kernel exists -- im2col
reduces the whole problem to the same `matmul_mps` call path already
proven correct and reasonably fast, which was the pragmatic choice here
just as it was for the CPU backend; a hand-optimized direct-convolution
kernel remains a possible future lever, not attempted.

With both gaps closed, Phase 3 is complete: every op this codebase's
KIR vocabulary has, Conv2d included, now has a working, tested Metal
dispatch path with no silent CPU fallback inside `run_metal`.

## Phase 4, started: DeviceMesh / DTensor

Deferred for most of this project's history on purpose: DeviceMesh only
means something once there's more than one real backend to shard
across, and until Metal reached genuine parity with Accelerate, this
would have been a data model with nothing real underneath it. It has
something real underneath it now.

What "device" actually means here needed pinning down before writing
any code, because the obvious mental model (a mesh spans separate
memory spaces, sharding moves bytes between them) is simply false on
this hardware. Every `kansai.Tensor` already lives in one page-aligned,
CPU-resident allocation, and Metal's own NoCopy path (the previous
entry) computes directly on that same memory rather than moving
anything anywhere. So `DeviceMesh(["cpu", "metal"])`'s two entries don't
name physical locations -- they name which backend's *interpreter*
processes a given shard's graph: `kir.run` for `"cpu"`,
`kir.run_metal` for `"metal"`. Splitting and gathering
(`python/kansai/distributed.py`'s `_split_tensor`/`_concat_tensors`) go
through `tolist()`/`from_flat()` precisely because there's no native
slice/concat kernel yet, not because there's a network to simulate --
the same "prototype the semantics in Python first" approach `kir.py`
itself took for the IR before any of this had a C++ implementation.

`DTensor.from_tensor(tensor, mesh, placement)` splits (`Shard(dim)`) or
replicates (`Replicate()`) a tensor across the mesh; `dtensor_run(graph,
output_placement, *dtensor_args)` runs a `kir.trace`d graph once per
mesh device, feeding each device its own shard and dispatching to that
device's real backend -- fusing the graph first for the `"metal"` shard
specifically, matching `run_metal`'s own existing contract, since
nothing about DTensor changes what that interpreter requires. Verified
against the same bar as everything else in this project: gather a batch
sharded across `["cpu", "metal"]` through a Linear+ReLU forward (weights
replicated, batch split -- the actual shape of data-parallel training)
and it matches running the identical graph unsharded through `kir.run`
exactly, and a fully `Replicate()`'d run produces bit-identical results
on both the CPU shard and the Metal shard independently. The split/
concat mechanics are checked separately too, including a genuinely
uneven split (7 rows across 3 pieces -> 3, 2, 2, not just the
evenly-divisible case that's easy to get right by accident) and a split
along a non-leading dimension, to exercise the outer/inner stride
bookkeeping rather than only the simplest case.

Two limitations stated up front rather than discovered later:

- **`dtensor_run` itself is forward-only**, same as fusion/pooling/
  `run_metal` before it -- no `grad_node` is attached to anything it
  computes. Distributed *backward* is handled separately, by
  `dtensor_grad` -- see the next section for why that needed its own
  design rather than being a small addition to `dtensor_run`.
- **No real concurrency.** `dtensor_run` dispatches to each device in a
  plain Python loop, one after another. Nothing in this codebase's
  nanobind bindings releases the GIL, so even calling the CPU and Metal
  paths from separate Python threads wouldn't overlap today -- true
  concurrent dispatch would mean releasing the GIL specifically around
  the blocking Metal calls (which already do their own synchronous
  `waitUntilCompleted`), a real, separate piece of work, not something
  this module gets for free by existing.

Also stated as a real, current constraint rather than glossed over:
`dtensor_run` traces its graph once, against one representative shard
shape, so every argument's shards need to match that shape -- true
whenever the sharded dimension divides evenly across the mesh, silently
*not* handled otherwise (tracing a separate graph per differently-shaped
shard is unattempted future work). The test suite's own batch size (8,
split 4+4 across two devices) was chosen specifically to satisfy this,
not by accident.

## Distributed gradients

`dtensor_grad(graph, wrt, wrt_placements, *dtensor_args)` closes the gap
the previous section left open on purpose: distributed *backward*, with
auto-inserted collectives, on the same two real backends `dtensor_run`
already proves forward. Design: build `kir.grad(graph, wrt)` once (an
*unfused* graph, per `kir.grad`'s own contract), run it per mesh device
against that device's own shard exactly the way `dtensor_run` runs the
forward graph, then combine each `wrt` entry's per-device *local*
gradient into the one true answer via the collective its own placement
calls for -- all-reduce (sum) for `Replicate()`, all-gather (concat) for
`Shard(dim)`. This needed adding `"tuple"` and `"broadcast_scalar"`
handling to `run_metal` first: a multi-`wrt` `kir.grad()` graph ends in a
`"tuple"` node, and `sum`/`mean`'s vjp rules emit `"broadcast_scalar"`,
neither of which `run_metal` had ever needed a case for before nothing
had run a backward graph through it. Without that fix `run_metal` would
`KeyError` outright on any distributed backward pass; `matmul_nt`,
`matmul_tn`, `relu_backward`, and `sum_axis0` (the rest of `grad()`'s
backward-only vocabulary) still have no dedicated Metal kernel and fall
through to the existing CPU `_OP_TABLE`, exactly the same fallback path
every other unrecognized op already used -- writing Metal kernels for
those is real, unattempted future work, not a gap this quietly hides.

Correctness bar: the gradient computed from N devices each seeing 1/N of
a batch, combined by these collectives, must equal the gradient computed
from one device seeing the whole batch at once -- the standard
data-parallel-training claim, checked directly against `kir.grad()` run
on the unsharded graph (not re-proving `kir.grad()` vs eager agreement,
which `test_kir_grad.py` already covers on its own). Verified on a
Linear+ReLU model, batch `Shard(0)`'d across `["cpu", "metal"]` with
weight/bias `Replicate()`'d (baked into the graph as `constant` nodes,
found via `find_constant()` on the original tensor objects -- the
ordinary data-parallel shape), for both a `wrt` list of three entries
(weight, bias, and the sharded input itself, to exercise both
collectives together) and a single-entry `wrt` (`kir.grad()` returns a
plain graph rather than a `"tuple"`-rooted one in that case, a genuinely
different code path worth its own check) -- all matching the full-batch
reference to within floating-point noise.

The loss-scaling question every real data-parallel implementation has to
face -- does summing per-device gradients silently need a `1/len(mesh)`
correction when the loss is `mean()`-reduced rather than `sum()`-reduced
-- got checked empirically rather than assumed either way, and the
answer turned out more interesting than either guess: no correction is
needed, for a reason specific to how this codebase's vjp rules work.
`_vjp_mean` bakes its normalizing constant in as a plain Python float
computed from `graph`'s own trace-time shape, and `graph` here is the
same graph whose tracing convention `dtensor_run` already established --
traced once against the full logical batch, never a single shard's
shape. So a `mean()` loss traced against a full 8-row batch bakes in
`scale = 1/8` regardless of which device later runs the backward graph,
and every device's local gradient -- computed against only its own
4-row shard -- already carries that full-batch `1/8`, not a per-shard
`1/4`. Summing two such quarters-of-the-truth back together lands
exactly on the true full-batch gradient with nothing left to correct.
An earlier draft of this section assumed the opposite (that summing a
`mean()`-based per-shard gradient would over-count by exactly
`len(mesh)`, the textbook data-parallel gotcha) and wrote a test
specifically to demonstrate that factor -- the test's own measured
ratio came back `1.0000`, not `2.0000`, which is what actually caught
the wrong assumption before it shipped as a false caveat in the
docstring. `tests/test_distributed_grad.py` keeps the corrected,
verified version of that check: both a `sum()`-loss and a `mean()`-loss
graph, run distributed, matching their own full-batch `kir.grad()`
reference exactly.

## Quantization

`python/kansai/quantize.py`: post-training int8 weight quantization,
inference-shaped and deliberately standalone -- the same "prototype the
semantics before committing to a real kernel" approach this project
already took twice (`kir.py`'s IR before any C++ backend existed;
`distributed.py`'s `_split_tensor`/`_concat_tensors` before a native
slice/concat kernel). Nothing in `Tensor`/`Storage`/`DType` changes:
`core/include/kansai/DType.hpp` still only ever declares `Float32`, and
`Tensor::data_ptr()` is unconditionally `float*` at hundreds of call
sites across this codebase -- retrofitting a second storage width into
that class would be invasive surgery on working code for a feature
nothing else yet depends on. A `QTensor` is instead a small, separate
Python type: an int8 payload (a plain list -- there's no int8 `Storage`
to hold it in) plus one float `scale`, converted back to an ordinary
`core.Tensor` (`dequantize()`) at the one point it actually needs to
enter a real kernel.

Symmetric, per-tensor quantization, not asymmetric/affine: `q =
round(x / scale)`, `scale = max(|x|) / 127`, no zero-point. The right
fit for what this actually quantizes -- trained weights, roughly
zero-centered by construction, both before training (sampled from a
zero-mean Gaussian) and typically after -- and the simpler of the two
standard schemes, the same "start simple, prove correctness first"
choice this project made for Metal's own first matmul kernel before
MPS. Asymmetric quantization would matter for post-ReLU activations
(all ≥ 0, wasting half of symmetric int8's range) -- not attempted,
since nothing here quantizes activations.

`qlinear(x, qweight, bias)` dequantizes the weight back to float32 and
runs the ordinary Accelerate-backed `matmul`+`add` underneath --
proving quantization's numerical correctness honestly rather than
pretending there's a real int8 GEMM kernel underneath (there isn't).
The claim this actually supports is memory footprint, not FLOPs: a
`QTensor` measures at exactly 4.00x smaller than the equivalent float32
tensor (1 byte/element vs 4, checked directly, not assumed from the
byte-width arithmetic alone), with zero speed claim attached -- a true
int8 GEMM kernel (feeding int8 operands directly into a hardware
int8 dot-product path, skipping the dequantize-then-float32-matmul
round trip entirely) is real, substantial, unattempted future work,
the same honest gap this project already left open for a Metal
convolution kernel and for concurrent multi-device dispatch.

Correctness, checked three separate ways: round-trip quantize/
dequantize error is bounded by the known quantization step (`scale/2`,
not just "looks close"), checked at 1000 random values, plus an exact
check that `0.0` quantizes to `q=0` precisely (what makes the
zero-point-free scheme valid at all); the 4x memory ratio is measured
directly rather than assumed from the byte-width math; and `QLinear`
(built from an already-trained `nn.Linear`, quantizing its weight once
at construction -- bias stays float32, since it's a tiny vector nowhere
near where the memory win matters, and keeping it exact avoids stacking
a second error source on the weight's own) is dropped into the exact
XOR model and training run `test_xor.py` already uses, and its
quantized predictions still classify XOR correctly (`[0, 1, 1, 0]`),
with a measured max prediction error of ~0.007 against the float32
model's own output -- the same "does it still actually work" bar
`test_xor.py`'s and `test_conv2d.py`'s own end-to-end sanity checks
already hold themselves to, not a new one invented for this feature.

Not attempted, stated up front: per-channel scales (one scale per
output channel/feature instead of one for the whole tensor -- a real
refinement that shrinks error further, not a prerequisite for this to
be useful); activation quantization; quantization-aware training
(continuing to train through int8 weights, rather than quantizing only
after training finishes); and, as above, an actual int8 GEMM kernel.

## Concurrent dispatch

Every earlier section of this Phase 4 work stated the same limitation:
`dtensor_run`/`dtensor_grad` dispatch to each mesh device in a plain
Python loop, one after another, because nanobind didn't release the
GIL around any binding in this codebase -- so even driving "cpu" and
"metal" from separate Python threads wouldn't have overlapped their
execution; the GIL would serialize them exactly as if they were one
loop. Closed now, on both ends of that gap.

`python/bindings.cpp`: every compute-heavy binding the "cpu" and
"metal" dispatch paths actually call -- the plain `Tensor` methods
(`add`, `sub`, `mul`, `matmul`, `relu`, `sum`, `mean`, `conv2d`), the
backward-only ops `kir.grad`'s vjp rules emit (`matmul_nt`, `matmul_tn`,
`relu_backward`, `sum_axis0`, `broadcast_scalar`), and every `metal_*`
function -- now carries `nb::call_guard<nb::gil_scoped_release>()`.
Each one is pure C++ number-crunching on the buffers it's handed (an
Accelerate call, a hand-written loop, or a Metal dispatch's own
synchronous `waitUntilCompleted`), touching no Python object once
inside, so releasing the GIL for that duration is safe -- and it's
exactly what lets another Python thread's own such call proceed
concurrently instead of waiting on the GIL. Checked before relying on
it, not assumed: Metal's command queue is documented thread-safe for
concurrent command-buffer creation from multiple threads (Apple's own
Metal Best Practices Guide), `state()`'s (`backend/metal/MetalOps.mm`)
one-time lazy initialization is a function-local `static`, which
C++11 already guarantees is thread-safe against concurrent first
callers, and the CPU backend's kernels touch only the buffers passed
to them -- no shared mutable state for two threads to race on. The one
real exception, stated rather than glossed over: `kir.run_planned`'s
`StoragePool` is a genuinely shared, non-thread-safe free-list;
`dtensor_run`/`dtensor_grad` never use pooling, and combining pooled
execution with concurrent dispatch is unverified, unattempted future
work, not silently assumed safe by this change.

`python/kansai/distributed.py`: a new `_run_parallel(work_fns)` runs
each device's work on its own `threading.Thread` and returns results in
device order (re-raising any thread's exception from the main thread
afterward, rather than losing it the way an uncaught exception in a
`threading.Thread` target normally would). `dtensor_run` and
`dtensor_grad` both build their per-device closures up front, fuse the
graph for the "metal" device up front too (not lazily inside a thread,
where two "metal" entries in the same mesh racing the same
`is None` check would be exactly the kind of unsynchronized-shared-
state bug the rest of this change explicitly doesn't extend to), then
dispatch through `_run_parallel` instead of a plain `for` loop.

Measured, not just argued: `tests/test_distributed_concurrency.py`
times a 4096×4096 matmul, split 2048+2048 rows across `["cpu",
"metal"]`, three ways -- "cpu" alone, "metal" alone, and through
`dtensor_run`'s real concurrent dispatch -- and checks the concurrent
wall time against the naive (serial) sum of the other two. First
attempt used a smaller (2048×2048, split 1024+1024) shape, where each
call lands in the single-digit milliseconds; three back-to-back runs
of that version came back 1.49x, then failed at 1.15x, then failed at
0.90x (concurrent dispatch measured *slower* than serial) -- at that
scale, thread creation and OS scheduling overhead is a large enough
fraction of the total time to swamp the actual concurrency signal, the
same kind of noise-floor problem the elementwise-batching benchmark hit
earlier in this project, fixed the same way: not by loosening the
assertion, but by sizing the workload so real compute dominates over
fixed overhead. At 4096×4096 (tens of milliseconds per call), seven
repeated trials came back 27.12-27.35ms for the concurrent path against
a 41.5-41.8ms naive serial sum -- three independent full runs of the
test measured 1.52x, 1.53x, 1.53x, consistent to within noise. The
concurrent time (~27ms) landing close to "cpu alone"'s own solo time
(~25.8ms) rather than partway between it and the naive sum is the
clearest sign of what's actually happening: "metal"'s ~15.7ms leg is
almost entirely hidden inside "cpu"'s own leg's duration, close to the
best case two genuinely concurrent, unequal-duration tasks can achieve.

## Serialization

`python/kansai/serialize.py`: `save(module, path)` / `load(module,
path)`, closing the last item on this project's original Phase 4
roadmap. Scope drawn deliberately narrow, the same way quantization's
scope was: parameter *values* only, not architecture. Reconstructing a
model's hyperparameters (layer sizes, how a Sequential's children
compose) from a saved file is a real, separate, harder problem needing
a stable schema for describing structure itself, not just numbers -- so
the contract matches PyTorch's own `state_dict`/`load_state_dict` split:
the caller constructs the model first (with constructor arguments a
training script already has), then `load()` fills in the numbers. The
other real option here -- serializing a traced KIR `Graph`'s own
structure, nodes/edges/attrs, for a jit'd model -- is harder still (a
stable node-id/op-name schema) and unattempted, stated as such rather
than silently folded into this.

Getting from `Module` to a named, loadable set of tensors needed one
small prerequisite: `parameters()` only ever returned a flat, order-
dependent list, with no name attached to tell a saved tensor apart from
which attribute it came from. `Module.named_parameters()` (new) does
the identical recursion `parameters()` already did over `vars(self)`,
just keeping the dotted attribute path instead of discarding it --
`"layers.0.weight"` for a `Sequential`'s first sub-layer's weight, the
same shape of name PyTorch's own `named_parameters()` produces for the
same reason. `parameters()` itself is now defined in terms of it
(`[t for _, t in self.named_parameters()]`) rather than duplicating the
recursion -- a small, genuine simplification, not scope creep.

File format, invented for this project rather than reused wholesale,
but structurally close to a well-known one on purpose: a length-
prefixed JSON header (`{name: {shape, dtype, offset, nbytes}}`)
followed by one flat data blob, the same two-part shape HuggingFace's
`safetensors` uses -- NOT claimed binary-compatible with it, since this
omits things the real spec requires (8-byte offset alignment, an
`__metadata__` key) that nothing here needs. Deliberately not pickle,
PyTorch's own historical default and the reason loading an arbitrary
`.pt` file off the internet is a real, well-known security concern
(unpickling can execute arbitrary code as a side effect of reconstructing
an object graph). `json.loads` parses data, never executes it, and the
tensor payload is unpacked as raw floats via Python's `array` module,
not deserialized as objects -- the worst a corrupted or adversarial file
can do here is fail a loud, specific check, never run code.

Loading a value back into an already-constructed `Module` needed a
second small design decision: `Tensor` exposes no generic in-place
"overwrite my own data" operation (only `add_`, not a natural fit for
"replace this parameter's value" without an awkward subtract-then-add),
so `load()` reassigns the attribute directly (`setattr`) rather than
mutating the existing `Tensor` object -- walking the dotted name back
down through the module tree (`_set_by_path`, the exact inverse of how
`named_parameters()` built that name) to find where. Correct, but with
a real, stated consequence worth surfacing rather than discovering by
surprise: an optimizer built from `model.parameters()` *before* a
`load()` call still holds the OLD `Tensor` objects by identity in its
own params list, so it would keep updating parameters the model's
forward pass no longer uses after the load replaced them. `load()`
before constructing an optimizer, not after -- the same ordering
PyTorch's own `load_state_dict` requires for the identical reason.

Checked in `tests/test_serialize.py`: a round trip through
`save()`/`load()` reproduces a trained model's parameters bit-for-bit
(float32 through raw bytes and back is lossless, not approximate -- any
deviation at all would be a real bug) and its forward-pass output
exactly, for both the trained XOR `Sequential` model and a `Conv2d`
(confirming this isn't special-cased to one layer type); four distinct
failure modes -- a shape mismatch, a checkpoint missing a parameter the
model expects, a checkpoint carrying one the model doesn't, and
corrupted magic bytes -- are each rejected with a specific, useful error
rather than a silent wrong load or a crash three layers down inside
`json`/`array`; and the file's actual byte size is checked against what
the header independently predicts, not just trusted to be right because
nothing crashed.

Not attempted, stated up front: architecture/hyperparameter
serialization and KIR `Graph` serialization (both above), any form of
versioned migration between checkpoint format revisions (there's only
ever been the one, `"KAN1"`), and a C++ bulk reader/writer -- this goes
through `Tensor.tolist()`/`core.from_flat()` the same "prototype in
Python first" way `quantize.py`'s (de)quantization already does, fine at
this project's own model sizes, a real un-optimized cost (one Python
float object per element, both directions) at a size large enough for
that to matter. (`distributed.py`'s split/concat used to be in this same
category -- see the next section for why that's no longer true.)

## General tensor ops: reshape, transpose, slice, cat

Every op this codebase had before now computed *values*; none of them
could reorganize a tensor's own *shape*. That gap was real and repeatedly
self-documented, not discovered late: `distributed.py`'s own
`_split_tensor`/`_concat_tensors` went through `tolist()`/`from_flat()`
specifically because "Kansai has no slice op yet," stated in that
function's own docstring three separate times across this project's
history. Closed now with four new ops, all added at every layer this
codebase's other ops already go through -- `backend/cpu` kernels,
`Tensor` methods with real `GradNode` backward functions, nanobind
bindings (GIL-released, like every other compute-heavy one), KIR tracing
(`TraceValue` methods plus a module-level `kir.cat`), all four
interpreters (`run`, `run_fused`, `run_planned`, `run_metal`), and
`kir.grad`'s vjp rules -- not a special, second-class op category bolted
on beside the real ones.

**`reshape`** is a pure reinterpretation: row-major reshape never
reorders a single byte, it only moves where the shape boundaries fall
across the same flat sequence, so the "kernel" is literally `cpu::copy`
(a `memcpy`) into a freshly shaped buffer. Its own backward is exactly
itself, run again with the original shape.

**`transpose(dim0, dim1)`** is the opposite case: a genuine data
permutation, not a metadata change, because this codebase has no stride
concept at all -- every `Tensor` is always fully packed row-major, so
swapping any two axes (not just the trailing two of a 2D matrix)
requires actually moving every element. The new `cpu::transpose` kernel
computes this generically for any rank: decompose each flat input index
into N-D coordinates via that shape's own row-major strides, swap the
two coordinates at `dim0`/`dim1`, recompute the output's flat index from
*its* strides (the same shape with those two sizes swapped), write.
O(n) with one coordinate decomposition per element -- correct and
general, not vectorized or blocked; a real, unattempted lever if this
ever shows up as a bottleneck. Verified specifically at a 3D transpose
across *non-adjacent* axes (`dim0=0, dim1=2` on a `(2,3,4)` tensor), not
just the easy trailing-two-axes case a naive implementation could get
right by accident. Backward: swapping the same two axes is its own
inverse, so transpose's own backward is transpose again, same `dim0`/
`dim1`, applied to the cotangent.

**`slice(dim, start, stop)`** extracts a contiguous sub-range along one
axis -- the exact outer/inner/dim_size block-copy math
`distributed.py`'s own `_split_tensor` already had in Python, ported to
C++ (`cpu::slice`) for native speed. Its backward needed a real design
choice: rather than inventing a new backward-only "unslice" IR
primitive, it's built from existing ops -- `cat` the incoming gradient
back together with zero `constant` nodes padding out whatever `slice`
dropped on either side (skipping a padding piece entirely wherever it
would be zero-sized, i.e. `start == 0` or `stop` reaches the dimension's
full size). All three shapes of that logic -- padding on both sides,
one side only, or neither -- are exercised directly in
`tests/test_shape_ops.py`, not just the common middle case.

**`cat(tensors, dim)`** is the mirror image of `slice`, and reuses the
same primitive in the opposite direction: `cpu::scatter_range` (shared
with `slice`'s own backward) writes each input into its own disjoint
offset of the output -- disjoint by construction, so this is always a
plain write, never an accumulate. `cat`'s own backward is, in turn,
built from `slice`: each input's gradient is exactly the range of the
cotangent at the offset that input was originally written to. Three ops
(`transpose`'s self-inverse, `slice`↔`cat`'s mutual inverse via a shared
`scatter_range` kernel) covering four gradient rules, not four
independent backward kernels -- the same "reuse a forward-shaped op as
its own vjp building block" instinct `Conv2d`'s backward already applied
(`matmul_nt`/`matmul_tn` instead of a dedicated `conv2d_backward`).

All four **copy**, none of them **view**: no `Tensor` shares another's
`Storage`. A real zero-copy view -- meaningful for `reshape` especially,
since its data literally doesn't move -- would need `StoragePool`'s
pooling to become aware of aliased buffers (two `Tensor`s sharing one
`Storage` with different lifetimes); today the pool's release logic
assumes exclusive ownership tied to one node's liveness, and handing a
view's buffer back to the free list while another `Tensor` still aliases
it would be a silent correctness bug, not a missing optimization. Real,
unattempted future work, not assumed safe.

No Metal kernels for any of the four yet, on purpose, matching Conv2d's
own history (CPU first, Metal added later in a separate pass): all four
fall back to the CPU implementation inside `run_metal`, the same honest
fallback path `matmul_nt`/`matmul_tn`/`relu_backward`/`sum_axis0`/
`broadcast_scalar` already use there for the exact same reason. Verified
end-to-end anyway, on both backends: `tests/test_shape_ops.py` runs
every op's full stack -- forward value, eager backward against central
differences (the same gold-standard bar `test_grad_check.py` holds every
other op to), and the complete KIR path (`trace` → all four interpreters
→ `kir.grad`) checked against eager -- with Metal-path checks included
wherever `core.metal_available()`.

**A concrete proof this was worth building, not just an abstract
capability**: `distributed.py`'s `_split_tensor`/`_concat_tensors` are
now three lines apiece (`tensor.slice(dim, offset, offset + size)` in a
loop; `core.cat(tensors, dim)`), replacing roughly sixty lines of
manual outer/inner/stride bookkeeping over Python lists -- the exact
gap this module's own docstring called out as a known, stated
limitation across three separate places in this project's history,
closed by the first real consumer of the new ops rather than staying a
demo capability with nothing depending on it. Every distributed test
(`test_distributed.py`, `test_distributed_grad.py`,
`test_distributed_concurrency.py`) still passes unchanged against this
refactor, including the concurrency benchmark's own ~1.53x measurement
-- confirming the native ops didn't just work in isolation, they slot
into an existing, real caller with no behavior change.

Not attempted in this pass, stated up front at the time: general
NumPy-style broadcasting for `add`/`sub`/`mul` (still exactly one
hardcoded pattern, the `(batch, features) + (features,)` bias case) --
a separate, also-substantial piece of work touching the elementwise
kernels and their vjp rules rather than shape/layout, deliberately
scoped out rather than rushed alongside this. Done in the very next
piece of work -- see the next section.

## Broadcasting

`add`, `sub`, `mul` now accept any right-aligned, NumPy-compatible pair
of shapes -- before this, `add` supported exactly one broadcast shape
(the `(batch, features) + (features,)` bias case, hardcoded), and
`sub`/`mul` supported none at all: any other shape mismatch was a hard
error. The design question that mattered most here wasn't "how to
broadcast" (the standard right-align-and-stretch-size-1-dims rule,
same as NumPy/PyTorch), it was "how to add it without breaking or
slowing down the fast paths that already depend on the OLD, narrower
bias-broadcast shape check" -- `elementwise_fusion`'s pattern match into
`fused_bias_relu`, and `run_metal`'s own batched dispatch into
`metal_add_bias`/`metal_elementwise_chain`, both real, measured,
already-shipped performance wins that specifically recognize that one
2D shape.

The answer: three paths in `Tensor::add`, fastest-checked first --
the fixed bias case (`cpu::add_bias_broadcast`, its own dedicated
kernel, completely unchanged), an exact shape match (`cpu::add`, also
unchanged), and, new, a general fallback (`cpu::add_broadcast`) taken
only when neither of the first two applies. `sub`/`mul` get two paths
each (exact match, then the new general fallback -- they never had a
bias-specific case to preserve). The general kernels use the standard
stride-0 broadcast trick: a `broadcast_strides` helper computes, per
operand, a 0 stride for any axis that operand doesn't have or holds as
size 1 while the output is bigger there, so a single generic N-D
coordinate-decomposition loop (the same shape as `transpose`'s own, see
the previous section) reads the *same* source element for every output
position along a broadcast axis instead of materializing a larger
buffer.

Backward needed a genuinely new general primitive:
`reduce_to_shape(grad, target_shape)` sums a gradient back down to a
smaller shape, summing over every axis the smaller shape doesn't have
at all or holds as size 1 -- the exact inverse of how that shape
broadcast up to begin with, and a strict generalization of the old
`sum_axis0` (a fixed "sum over axis 0 of a 2D tensor" case; verified to
produce bit-identical results to it on the bias shape, and kept
alongside it rather than replacing it, since nothing needed it to
change). `mul`'s broadcast backward composes two primitives rather than
needing a third: `d/da(a*b) = grad_output * b` computed at the *full*
output shape first (via `mul_broadcast` again -- broadcasting `b` up
exactly the way the forward pass itself did), then `reduce_to_shape`
brings it back down to `a`'s own shape. Exposed as first-class KIR ops
too (`reduce_to_shape` joins `sum_axis0`/`matmul_nt`/`matmul_tn` in
`GradOps`, dispatched in `run`/`run_fused`/`run_metal` -- not
`run_planned`, which already excludes `grad()`-produced graphs entirely,
same as `tuple`/`broadcast_scalar`), so `kir.grad`'s `_vjp_add`/
`_vjp_sub`/`_vjp_mul` could be *simplified*, not just extended: each
now just compares an operand's own shape against the output's, calling
`reduce_to_shape` only when they differ, uniformly across the bias
case, the general case, and plain same-shape ops -- no separate
bias-specific branch left in any of the three.

A real bug surfaced and fixed during this work, not discovered later
by a user: `run_metal`'s `_metal_elementwise_kind` decided whether an
`"add"` node was "the bias case" by checking only *whether the two
input shapes differed at all* -- true for the bias case, but now also
true for a general broadcast like `(3,1) + (1,4)`, which would have
been silently misrouted through `metal_add_bias`'s kernel (built for a
completely different indexing scheme) rather than actually erroring or
computing the right answer. Caught by `tests/test_broadcasting.py`
itself failing on first run, not by inspection -- the fix tightens that
check to the exact same shape predicate `elementwise_fusion`'s own
(already-correct) `_fusable` uses, and a matching fix in `run_metal`'s
plain `add`/`sub`/`mul` dispatch (fall back to the CPU eager op for any
shape `metal_add`/`metal_sub`/`metal_mul` — none of which have a
broadcasting Metal kernel yet — can't handle directly).

Verified at the same bar as the ops in the previous section: forward
values (including a rank-mismatch case, `(2,3,4) + (4,)`, that the OLD
bias check's fixed "a must be exactly 2D" requirement could never have
accepted), eager backward against central differences for a genuine
2-way broadcast where *neither* operand already has the output's shape
(a case the old bias logic never exercised, since one side, the batch
dimension, always already matched), the full KIR path, and -- the
regression check that actually caught the `_metal_elementwise_kind` bug
above -- confirmation that the bias-broadcast case still takes the
exact same fused/Metal fast paths it always did, not just that it still
computes the right numbers.

## sqrt, reciprocal, div, and Adam

Kansai had no way to take a square root or divide two tensors at all --
not a gap anyone had hit yet, because nothing before this needed either
one: SGD's entire update is one `add_` call. Adam's update rule needs
both (`sqrt` for the second-moment normalizer, division to apply it),
so implementing Adam meant adding real elementwise ops first, not
Adam-specific shortcuts.

`sqrt`/`reciprocal` are ordinary new elementwise ops, following the
exact same recipe as every op before them: `backend/cpu` kernels
(`sqrt_fwd`/`sqrt_bwd`, `reciprocal_fwd`/`reciprocal_bwd` -- each
backward kernel takes the forward op's own *output*, not its input,
since `d/dx sqrt(x) = 0.5/sqrt(x) = 0.5/out` and `d/dx(1/x) = -1/x^2 =
-out^2` -- reusing `out` avoids recomputing the sqrt/reciprocal a second
time), `Tensor` methods with real `GradNode` backward closures, GIL-
released nanobind bindings, `TraceValue` methods, an `_OP_TABLE` entry
each, and `kir.grad` vjp rules. Unlike `reshape`/`transpose`/`slice`/
`cat`, neither needs any attrs (a shape, a pair of dims, a range) --
just one Tensor in, one Tensor out -- so neither needed special-casing
in any interpreter's dispatch loop at all: `_OP_TABLE` alone is enough,
and `run_metal` picks them up through its own existing CPU-fallback path
for free, the same one `matmul_nt`/`matmul_tn`/`relu_backward`/
`sum_axis0`/`broadcast_scalar` already use.

`div` isn't its own primitive at all: `Tensor::div(other)` is exactly
`this->mul(other.reciprocal())`, both at the eager level and in
`TraceValue`'s own tracing -- so a traced `.div(...)` call records a
`"reciprocal"` node followed by a `"mul"` node, never a `"div"` node,
and needs no dedicated backward rule or interpreter dispatch case of
its own: `mul`'s and `reciprocal`'s own already-correct chain rules
compose into the right answer automatically. A real, honest cost (two
elementwise passes -- reciprocal then multiply -- instead of one fused
division kernel) for skipping an entire new op category; a dedicated
`div` kernel is real, unattempted future work if this ever shows up as
a bottleneck.

**Adam** (`python/kansai/optim.py`): the standard per-parameter
first/second-moment running-average optimizer (Kingma & Ba, 2014) --
what essentially every real training recipe reaches for by default,
where plain SGD (the only optimizer this project had before) needs a
hand-tuned schedule and often momentum on top to converge at a
comparable rate. No weight decay -- this is the original paper's
algorithm, not AdamW's decoupled-decay variant, which stays a real,
separate, unattempted addition rather than an undocumented option
folded into the same class (PyTorch ships them as two distinct classes
for exactly this reason: silently changing what "Adam" computes by
adding a decay term would be a correctness surprise, not a
convenience).

Implemented entirely in Python over existing Tensor ops -- `mul`,
`add`, `sub`, `sqrt`, `div`, and general broadcasting for the scalar
hyperparameters (`beta1`, `1-beta2`, `eps`, and the folded
learning-rate/bias-correction terms, each built once per `step()` call
as a shape-`[1]` tensor that broadcasts against any parameter's own
shape) -- rather than a dedicated C++ optimizer kernel. The same
"prototype in Python first" tradeoff `distributed.py`'s split/concat
and `quantize.py`'s (de)quantization already made, and only possible at
all now that `sqrt`/`div` exist: several separate elementwise passes
per parameter per step, each its own allocation, instead of one fused
kernel -- correct and clear before fast, the same call this project's
history has made every time the two traded off against each other.

Verified two genuinely independent ways: step-by-step against a
from-scratch Adam re-implementation in plain Python (no `kansai.Tensor`
anywhere in it, so it can't share a bug with the implementation under
test), across five steps with a fixed, known gradient sequence -- long
enough that the running averages' accumulation over time and the bias
correction terms are both actually exercised, not just a first step
where `m`/`v` start at zero and a subtly wrong implementation might
still happen to agree -- matching to float32 precision every step; and
practically, training the exact same XOR model `test_xor.py` trains
with SGD, converging to the same near-zero loss bar with Adam instead,
confirming this is a genuine drop-in optimizer on a real model, not
just a formula that matches in isolation.

## More activations, softmax, cross_entropy

`relu` was this project's only activation until now. Added: `tanh`,
`sigmoid`, `gelu` (each an ordinary new elementwise op, backend kernel +
`Tensor` method + `GradNode` backward + KIR integration, same recipe
`sqrt`/`reciprocal` already established), `leaky_relu` (the first
activation that takes a real parameter -- `negative_slope` -- so it
needed the attrs-based interpreter dispatch `reshape`/`transpose`/
`conv2d` already established, not the simpler no-attrs `_OP_TABLE`-only
path `tanh`/`sigmoid`/`gelu` get away with), and `sum(dim)`/`mean(dim)`/
`max(dim)` -- reduction along ONE axis, the real new capability this
section actually needed, since `sum()`/`mean()` before this only ever
reduced to a full scalar.

`gelu` is the *exact* formulation (`x * Phi(x)`, `Phi` the standard
normal CDF, via C++11's `std::erf`), not the tanh-based approximation
some frameworks default to -- there was nothing to gain from
approximating when the exact form is a one-line standard-library call.
Its backward needs the ORIGINAL input, not just the output (unlike
`tanh`/`sigmoid`, whose derivatives are cheaply expressible in terms of
their own output alone), and isn't cheaply composable from other
existing ops either, so it gets a dedicated `gelu_backward` op -- the
same shape `relu_backward` already has, for the identical reason.
`leaky_relu_backward` follows the same pattern.

`sum(dim, keepdim)`'s forward turned out to need no new kernel at all:
it's exactly `reduce_to_shape` (built for general broadcasting's own
backward, previous section) called with a target shape equal to the
input's own shape but with `dim`'s extent set to 1 -- summing "down to
a shape with one axis collapsed" is precisely what that kernel already
does. Its backward *does* need something new -- `broadcast_to_shape`,
the direct inverse, spreading a reduced-shape cotangent back out along
the axis that got summed over, sharing the same `broadcast_strides`
helper `reduce_to_shape` itself uses internally. `mean(dim)` needed
nothing new at all: it's `sum(dim)` scaled by a shape-`[1]` broadcast
constant (the same scalar-broadcast idiom Adam's own hyperparameters
use), so its gradient falls out of `sum(dim)`'s and the broadcasting
`mul`'s own chain rules automatically.

`max(dim)` is forward-only, **on purpose, not by omission** -- this is
the one design choice in this section worth dwelling on. Max's own true
gradient is an argmax-scatter (1 at the winning position, 0 elsewhere),
but nothing here needs it: softmax's numerical-stability max-
subtraction trick is mathematically constant-shift-invariant --
`softmax(x) == softmax(x - c)` for *any* constant `c`, gradient
included -- so `max(x)`'s own gradient is providably irrelevant to
softmax's true gradient, and every real framework detaches it from the
graph for exactly this reason, not merely as a convenience. Enforced at
both levels: the eager `Tensor::max(dim)` never attaches a `GradNode`
regardless of the input's `requires_grad`, and `kir.grad`'s own
`_vjp_max_dim` explicitly returns a zero rather than raising or being
left out of `_VJP_RULES` entirely -- a graph that happens to ask for
this node's gradient gets a defined, correct (zero) answer instead of a
`KeyError`.

**`softmax(dim)`** and **`cross_entropy(logits, targets)`** are pure
compositions -- `max(dim)` → `sub` → `exp` → `sum(dim)` → `div` for
softmax, adding `log` for cross-entropy's log-sum-exp -- with no
dedicated kernel, `GradNode`, KIR op, or vjp rule of their own at all;
every op they're built from already has one. `cross_entropy` takes
ONE-HOT targets, not a class-index vector -- Kansai has no integer
gather/indexing op yet, so one-hot is what makes this expressible from
existing ops at all (converting a class-index label vector to one-hot
is the caller's own job, a plain Python loop, not something this
needed a kernel for). Computed via the log-sum-exp identity
(`logsumexp(logits) - sum(logits * targets)`), **never**
`softmax(logits).log()` -- the textbook-unstable way to compute this,
since softmax can legitimately underflow to exactly `0.0` in float32
before `log` ever sees it, producing `-inf` and then `NaN` once
multiplied by zero for a masked-out class. Verified directly: softmax
on logits as large as `[1000, 1001, 1002]` stays finite and still sums
to 1 (a naive `exp()` on those values would overflow float32 outright).

Verified at the same three levels the rest of this project's ops are
held to, plus one more specific to this section: `cross_entropy`
checked against an independent from-scratch Python re-implementation of
log-sum-exp (not Kansai's own `softmax().log()` composed a second time,
which could share a bug with the real implementation), and a genuine
practical test -- a 3-class classifier (three separated 2D Gaussian
blobs), trained with `Linear → ReLU → Linear → cross_entropy` and
`Adam`, reaching 100% classification accuracy. The first classification
task (as opposed to regression, XOR included) this project has ever
trained end to end.

## LayerNorm, BatchNorm1d

Both normalize (subtract a mean, divide by a standard deviation, then
apply a learnable per-feature scale and shift) -- they differ only in
*which axis* the mean/variance are computed over, and that difference
turned out to matter for how cheaply each could be built.

**`LayerNorm`** normalizes over the last axis only -- `(..., num_features)`
for any leading shape, the common case every transformer's own
LayerNorm actually uses (the embedding dimension alone, not several
axes jointly). It's a pure composition of ops that already existed
before this section started (`mean(dim)`, `sub`, `mul`, `div`, `sqrt`,
`add`, all already broadcasting-aware): no new kernel, `GradNode`, KIR
op, or vjp rule anywhere. That composability paid off immediately --
`LayerNorm` traces, fuses, dispatches to Metal, and differentiates
through `kir.grad` exactly like any other op, verified the same way
softmax/cross_entropy were, with no extra plumbing required to make any
of that true.

**`BatchNorm1d`** normalizes over the batch axis instead, per feature --
`(batch, num_features)` input only; `BatchNorm2d` for conv activations
(normalizing per-*channel* across `N`, `H`, and `W` jointly) is real,
unattempted future work, needing a multi-axis reduction `mean(dim)`
doesn't do in one call today (a transpose+reshape detour around it is
possible, just not built here). Two things make it a genuinely
different, harder problem than `LayerNorm`, not just "the same idea
with `dim=0`":

1. **Train/eval mode is real, load-bearing state**, not a convenience
   flag. Training mode normalizes by the *current batch's* own mean/
   variance; eval mode normalizes by a *running* mean/variance
   accumulated via an exponential moving average across every training
   batch seen so far -- because a single example at inference time has
   no batch statistics of its own to normalize by. This needed real
   infrastructure that didn't exist before: `Module.train(mode)`/
   `Module.eval()`, recursing into every reachable sub-`Module` the same
   way `named_parameters()` already does, with a class-level `training =
   True` default so it works without any subclass needing its own
   `__init__` to set it (none of them call `super().__init__()` today).
2. **The running-stats update has to NOT be part of the autograd
   graph**, or every training step would grow it indefinitely. Kansai
   has no `detach()` to cut a value out of an active graph, so this
   goes through `tolist()`/`from_flat()` for exactly that value --
   round-tripping through plain Python floats is what actually breaks
   the graph, not an incidental implementation detail. The differentiable
   path (this batch's own normalization, needed for `x`'s and `weight`/
   `bias`'s gradients) and the non-differentiable path (folding this
   batch's statistics into the running buffers) are genuinely separate
   pieces of the same `forward()` call, computed from the same `mean`/
   `var` tensors but consumed completely differently.
   `running_mean`/`running_var` are buffers, not parameters -- plain
   `requires_grad=False` attributes, invisible to `named_parameters()`
   on purpose, so no gradient ever reaches them and no optimizer ever
   steps them. The variance folded into `running_var` gets the standard
   unbiased (`n/(n-1)`) correction; the variance actually used to
   normalize *this* batch stays biased (divide by `n`) -- two different
   numbers from the same computation, matching the convention every
   real BatchNorm implementation uses, not a simplification.

One direct, honest consequence of point 2: `BatchNorm1d` in training
mode is **not** `kir.trace()`-able. Tracing calls `.tolist()` on a
`TraceValue`, which carries no real data (shape/dtype only, by design --
that's the entire point of tracing), so it fails outright with an
`AttributeError` rather than silently tracing something wrong. Checked
directly, not just asserted: `kir.trace()` on a graph containing a
training-mode `BatchNorm1d` raises exactly that error. `LayerNorm` has
no such restriction, and its own KIR-path test (`trace` → all
interpreters → `kir.grad`) proves it.

Verified: forward values for both against a from-scratch manual
normalization (not Kansai's own `mean()`/`var` composed a second time),
backward against central differences for both (`BatchNorm1d`'s check
uses a *fresh* instance per finite-difference evaluation, since reusing
one would let one evaluation's running-stats update -- a real,
intentional side effect of a training-mode forward pass -- contaminate
the next and corrupt the estimate itself, not just be untidy);
`running_mean`/`running_var` actually change after a training-mode
forward pass, and eval mode measurably normalizes by those running
statistics rather than by a fresh batch's own (checked by feeding a
single wildly-out-of-distribution example after training on unrelated
data and confirming the output is *not* trivially near zero, which
normalizing by that example's own -- degenerate, single-point --
statistics would produce); `Module.train()`/`eval()` recursing correctly
through a `Sequential`; and, practically, the same 3-class Gaussian-blob
classifier from the previous section trained twice more -- once with a
`LayerNorm` layer, once with a `BatchNorm1d` layer -- both reaching 100%
accuracy, confirming each is a genuine working layer in a real training
loop, not just forward-correct in isolation.

## A real end-to-end benchmark: MNIST

Every check in this project up to this point trained on XOR, a tiny
synthetic conv net, or a hand-generated 2D Gaussian-blob classifier --
each real in its own way (genuine gradients, genuine convergence), but
each also small and synthetic enough that "the framework can train a
real dataset end to end" was still an inference from smaller pieces,
not something directly demonstrated. `examples/mnist/` closes that gap:
real MNIST (60,000 training images, 10,000 held-out test images, actual
handwritten digits 0-9, downloaded from the same mirror torchvision
itself uses -- the original yann.lecun.com host has been unreliable for
years), a real mini-batch training loop, and a real test-set accuracy
number, using the same toolchain the rest of this devlog already proved
piece by piece: `Linear`, `BatchNorm1d`, `ReLU`, `cross_entropy`, `Adam`.

Deliberately kept separate from `tests/`: this needs network access (to
download MNIST on first run) and takes tens of seconds, both properties
the actual test suite -- fast, deterministic, no external dependencies
-- is built around avoiding. `examples/mnist/download_mnist.py` parses
the standard IDX ubyte format directly (stdlib `struct`/`gzip`/`array`
only, no `numpy`, matching this project's own "built from scratch"
identity even in an example script that isn't part of the framework
itself) and caches the downloaded files under `examples/mnist/data/`
(gitignored, so the ~11MB compressed dataset never enters git history).
One real, stated simplification in `train_mnist.py`: the training set is
shuffled once before training starts, not re-shuffled every epoch --
Kansai has no gather/index-select op, so a genuine per-epoch reshuffle
would mean rebuilding the full flat 60000x784 dataset every epoch
instead of once; MNIST's own canonical file order isn't sorted by class
already, so sequential mini-batches after the one shuffle still see a
reasonable mix of digits each batch, a defensible middle ground for a
benchmark script, not silently passed off as full per-epoch shuffling.

Model: `Linear(784→256) → BatchNorm1d → ReLU → Linear(256→64) → ReLU →
Linear(64→10)`, trained with `Adam` (`lr=1e-3`) and `cross_entropy`,
batch size 128, 15 epochs. Measured, one real run on this machine:
**97.58% test accuracy** (10,000 held-out images the model never
trained on) in **31.7 seconds** total (≈2.1s/epoch, 468 batches/epoch)
-- a perfectly ordinary result for a small MLP on MNIST (nowhere near
the ~99.7% a tuned CNN reaches, and not trying to be -- the point of
this benchmark is proving the training loop is real end to end, not
chasing a leaderboard number), reached with zero hyperparameter search.
Test accuracy is evaluated with `model.eval()` (so `BatchNorm1d`
normalizes by its running statistics, not the test batch's own -- see
the previous section for why that distinction is load-bearing here, not
cosmetic) against the full 10,000-image test set, batched only to keep
any one matmul at a modest size, not because a single 10000×784 matmul
would actually trouble Accelerate.

## detach()

`BatchNorm1d`'s running-stats update (previous section) went through
`tolist()`/`from_flat()` specifically because Kansai had no way to cut a
value out of an active autograd graph -- the batch mean/variance it
needs to fold into `running_mean`/`running_var` are differentiable
(needed for `x`'s own gradient), and folding them in *without* first
breaking that connection would grow the graph across every training
step. `Tensor::detach()` closes that gap directly: a new `Tensor`
sharing the original's `Storage` (a real view -- O(1), no data copy,
the same refcounted sharing `Storage` was already built for) but with
`requires_grad=false` and no `grad_node`. `BatchNorm1d` now uses it
directly (`mean.detach()`, real `Tensor` ops to fold into the running
buffers) instead of round-tripping through Python floats -- cleaner and
faster, with the exact same numerical result (checked: the normalization
test suite's own numbers are unchanged before and after this refactor).

Eager-only, on purpose: no `TraceValue.detach()`, no KIR op. The reason
isn't laziness -- it's that `detach()` wouldn't actually fix
`BatchNorm1d`'s own `kir.trace()`-ability even if it existed there too.
The real obstacle is that updating `self.running_mean`/`self.running_var`
is a Python-level attribute *reassignment*, a side effect a traced graph
has no way to express regardless of whether the value feeding it is
detached -- so extending tracing support to `detach()` would still leave
`BatchNorm1d` untraceable in training mode, for a different, deeper
reason already documented in the previous section. Not attempted where
it wouldn't actually solve the stated problem.

Verified beyond the BatchNorm1d refactor itself: `detach()` preserves
values exactly; it's a genuine *view*, not a copy (checked directly --
mutating through a detached handle via `add_` is visible on the
original, since they share `Storage`); a computation built entirely
from detached tensors never requires grad; and, the sharpest check,
detaching *mid-graph* cuts gradient flow through exactly that one path
while leaving any other path to the same leaf tensor intact -- `loss =
p.mul(q).detach().mul(q).sum()` correctly gives `q` a gradient (through
its own undetached path) while `p` gets none at all (its only path to
`loss` runs through the detached tensor).

## AvgPool2d, MaxPool2d, Dropout

Conv2d existed with nothing to reduce its own spatial output beyond
`stride`, and nothing in this codebase could regularize a layer's
activations at all -- three real gaps for anything CNN-shaped, closed
together since two of the three turned out to need no new C++ at all.

**`AvgPool2d`** is a pure composition, the same payoff `LayerNorm` and
`softmax`/`cross_entropy` already got from being one: `(N, C, H, W)`
reshaped to `(N, C, H/k, k, W/k, k)` -- a real row-major reshape, not a
relayout, verified against a hand-computed 4×4 example specifically to
confirm decomposing `H` this way lands `kh` exactly inside one pooling
window before relying on it -- then `mean(dim)` over the two `k`-sized
axes, one at a time (mean over a 2D window separates into two
sequential 1D means exactly, not an approximation). No new kernel,
`GradNode`, or KIR work; it traces, fuses, and differentiates through
`kir.grad` for free. Scoped to the exact-tiling case
(`stride == kernel_size`, `H`/`W` divisible by it) on purpose -- the
common case, and the one the reshape trick can express at all.

**`MaxPool2d`** could not take the same shortcut, and almost did by
mistake -- this section's one real design trap, caught before it
shipped rather than after. `max(dim)` already existed (built for
softmax's numerical-stability trick, see its own section above) and is
*deliberately* non-differentiable: softmax's max-subtraction is
provably gradient-irrelevant, so `max(dim)` never attaches a
`GradNode`, by design. `MaxPool2d` needs the OPPOSITE: a real,
argmax-routed gradient -- the whole reason a pooling layer's max is
usually worth taking at all is that it stays part of a trainable
network. Reusing `max(dim)` here would have silently given every model
using `MaxPool2d` a zero gradient at that layer, a correctness bug that
would only show up as "this network doesn't learn," not a crash. Built
instead as its own dedicated kernel pair (`maxpool2d_fwd`/`_bwd`):
forward records, per output position, the flat index of the winning
input element (ties broken toward the first-encountered max, the
standard convention); backward scatters the incoming gradient to
exactly that recorded position and nowhere else in the window --
checked directly, not just inferred from a passing central-difference
check: of a 4×4 input pooled 2×2, exactly 4 of 16 gradient entries come
back nonzero, one per window. Eager-only -- no `TraceValue.max_pool2d`
exists, so `kir.trace()` on a graph using it fails immediately with a
clear `AttributeError` rather than silently doing something wrong;
extending KIR support is real, unattempted future work, not something
this section needed to unblock the eager training path (backend/cpu's
`stride` support is already general, independent of `kernel_size`, so
overlapping windows work too, not just the exact-tiling case).

**`Dropout`** needed no new kernel or `GradNode` either: inverted
dropout (survivors scaled by `1/(1-p)`, so eval mode -- see
`Module.train()`/`eval()` -- is a plain identity, not a separate
rescale) is exactly `x.mul(mask)` for a random `{0, 1/(1-p)}` mask built
as an ordinary `requires_grad=False` `Tensor` -- `mul`'s own already-
correct backward routes the gradient through that same mask for free,
which *is* dropout's true gradient. Mask generation goes through
stdlib `random`, not a kernel -- fine at this project's own scale, a
real, stated cost (one Python-level draw per element, every training-
mode forward call) at a size large enough for that to matter, a real
C++ RNG-based kernel being unattempted future work. `kir.trace()`-able,
with a real caveat stated plainly rather than glossed over: tracing
bakes ONE fixed mask into the graph as a constant, correct for a single
traced run but not for a cached graph re-run multiple times (each call
would reuse that same mask, silently defeating dropout's own point) --
not a concern for this project's own eager training loops, which call
`forward()` fresh (and so draw a fresh mask) every time.

Verified: forward values for both pooling layers against hand-computed
references (including `MaxPool2d` with overlapping windows,
`stride < kernel_size`, not just the exact-tiling case `AvgPool2d` is
scoped to); backward for all three against central differences;
`AvgPool2d`'s full KIR path; `MaxPool2d`'s and `BatchNorm1d`-style
eager-only limitation confirmed to fail cleanly, not silently;
`Dropout`'s zero-fraction and survivor-scaling checked statistically
over 2000 elements (close to, not exactly, the expected ratios -- a
statistical check, correctly not held to exact-match tolerance); and,
practically, a real small CNN (`Conv2d → ReLU → MaxPool2d → Linear →
cross_entropy`) trained on a synthetic 3-class image task, reaching
100% accuracy -- proving `MaxPool2d`'s gradient composes correctly
through a real `Conv2d` backward, not just in isolation.

## Batched matmul

`matmul` required both operands to be exactly 2D -- the single biggest
concrete gap standing between this project and multi-head attention,
which fundamentally needs `(batch, heads, seq, d_k) @ (batch, heads,
d_k, seq)`. Closed by treating every dimension except the trailing two
as a NumPy-style broadcastable "batch" shape -- the exact same right-
aligned rule `add`/`sub`/`mul`'s own general broadcasting already
established two sections back, just applied to the dims *before* the
actual `M`/`K`/`N` matrix contraction instead of to the whole shape. A
rank-2 operand (the ordinary case) has an empty, rank-0 batch shape,
which broadcasts against any other batch shape by reading its one
matrix repeatedly -- "a shared weight matrix applied across an entire
batch" falls out of the general rule for free, not as a special case.

Reuses everything broadcasting already built rather than duplicating
it: `broadcast_strides` (the stride-0-for-a-broadcast-axis trick,
`backend/cpu`) drives three new batch-aware wrappers
(`batched_matmul`/`_nt`/`_tn`), each just an outer loop over every
broadcast batch index calling the EXISTING 2D `matmul`/`matmul_nt`/
`matmul_tn` once per item -- no new GEMM logic, only broadcast-aware
indexing around the same Accelerate-backed kernel every other op
already uses. Backward computes `grad_a`/`grad_b` at the *full*
broadcast batch shape first (via the same batched `_nt`/`_tn` calls),
then reduces down to whichever operand's own batch shape was smaller
via `reduce_to_shape` -- the identical "compute broadcast, then reduce"
pattern general `add`/`sub`/`mul` broadcasting's own backward already
uses, not a new one invented for this. The exact 2D+2D case keeps its
own original code path completely unchanged -- no batch-broadcast
bookkeeping, no behavior change, checked directly as a regression.

A real bug surfaced and fixed during this work, the same way the
`_metal_elementwise_kind` broadcasting bug was caught during the
broadcasting section: `run_metal`'s own `"matmul"` dispatch called
`metal_matmul_mps` (Metal's own GEMM, 2D-only) *unconditionally* --
correct before batched matmul existed, a guaranteed crash afterward on
anything with a batch dimension. Caught before it shipped by the test
suite's own `run_metal` check on a 4D input, not discovered by a user
later; fixed with the same honest CPU fallback `reshape`/`transpose`/
`leaky_relu`/etc. already use in `run_metal` for ops without a Metal
kernel of their own.

One real, stated gap this does NOT close, on purpose: `kir.grad`'s own
`_vjp_matmul` still emits `"matmul_nt"`/`"matmul_tn"` nodes, and
`core.matmul_nt`/`matmul_tn` (the `GradOps`-level functions those nodes
call) are themselves still 2D-only -- extending them to batched form
would need their own `batched_matmul_nt`/`_tn`-equivalent exposed all
the way through `GradOps`/bindings/KIR, real, separate work not
attempted here. This is the *same* pre-existing gap `conv2d` already
had with `kir.grad` (never fixed either, stated honestly at the time),
not a new one introduced by this section -- eager `.backward()`
differentiates a batched matmul correctly right now (verified
extensively below); `kir.grad` on a graph containing one fails with a
clear error instead of silently computing something wrong.

Verified: forward values against an independent from-scratch nested-
loop matmul (not Kansai's own matmul called a different way, which
could share a bug with the implementation under test) for the matching-
batch case, the real 4D attention shape specifically, and both
broadcast directions (a shared 2D weight across a batch, and a batch
dimension of size 1 stretching to match the other operand's); backward
against central differences for both the matching-batch and the
broadcast case; the full KIR forward path (`trace` → `run`/`run_fused`/
`run_metal`, the last of which is exactly where the bug above was
caught); and `kir.grad`'s documented gap confirmed to fail cleanly.

## MultiHeadAttention

The capstone this whole recent stretch of sections was actually
building toward: standard scaled dot-product multi-head attention --
`softmax(Q W_q (K W_k)^T / sqrt(d_k)) (V W_v) W_o`, split across
`num_heads` independent heads -- general cross-attention (`query`,
`key`, `value` can be different tensors with different sequence
lengths; ordinary self-attention is just `mha(x, x, x)`).

Only reachable now because two things landed together in this same
session: batched matmul (previous section) and `softmax(dim)` (several
sections back). `Q`/`K`/`V` here are genuinely 4D --
`(batch, num_heads, seq, d_k)` -- and every matmul inside (`Q @ K^T`,
`weights @ V`) is a REAL batched matmul over `(batch, num_heads)`, not
a Python-level loop calling 2D matmul once per head. Splitting and
merging heads is `reshape` + `transpose` (already existing, already
correct for this exact use before today); the `1/sqrt(d_k)` scale
reuses the same shape-`[1]`-broadcast-constant idiom `Adam`/
`BatchNorm1d` already established. The entire class is a pure
composition -- no new kernel, `GradNode`, or KIR work of its own,
compounding the same payoff `LayerNorm`/`softmax`/`AvgPool2d` each got
individually, now all at once in one real, useful layer.

The optional `mask` is ADDITIVE (broadcast-added to the raw scores
before `softmax`), not a boolean selection -- a real design constraint,
not a stylistic choice: Kansai has no `where`/comparison-op/boolean-
masking primitive yet (a real, stated gap in this project's own feature
inventory), so an additive mask is what makes masking possible AT ALL
right now, using only `add`, which already exists and is already
broadcasting-aware. Using an actual `-inf` for masked positions was
deliberately avoided in favor of a large negative finite number -- the
textbook `-inf` choice produces `NaN` the instant every score in a row
is masked (`softmax`'s numerator becomes `exp(-inf - (-inf))`, an
indeterminate `0/0` after the max-subtraction step), a real numerical
trap most naive attention implementations don't think to check for
until it actually happens.

Eager-only in practice, though not by an enforced restriction the way
`BatchNorm1d`'s training path or `MaxPool2d` are: nothing here refuses
to trace, but `kir.grad`'s own matmul vjp rule is 2D-only (this
project's own stated, pre-existing gap, same as `conv2d`'s), so
differentiating a graph built from this via `kir.grad` would hit that
limitation. Eager `.backward()` is unaffected, and is what every check
below actually verifies.

Verified: output shapes for self-attention and cross-attention
(different query/key sequence lengths, confirming this isn't secretly
self-attention-only); forward values against a from-scratch single-head
(`num_heads=1`) attention implementation in plain Python -- not
Kansai's own ops called a different way, which could share a bug with
the real implementation; backward against central differences,
checked for the input AND confirmed that all four projection weights
(`w_q`/`w_k`/`w_v`/`w_o`) actually receive a gradient, not just the
easiest one to check; an additive causal mask confirmed to zero
attention to every future position while each row's weights still sum
to exactly 1 (not inferred from "the loss looks reasonable" -- read
directly off the attention weights themselves); and, practically, a
small attention-based sequence classifier (`MultiHeadAttention` →
mean-pool → `Linear` → `cross_entropy`) trained on a synthetic task --
each sequence carries a class-specific "marker" vector planted at a
RANDOM position among distractors, so the model has to find it
regardless of where it lands -- reaching 100% accuracy.

## index_select and Embedding

Kansai had no way to pick tensor rows (or any-dim slices) out by an
arbitrary list of positions -- every existing op picks a tensor apart
by shape (`reshape`/`transpose`/`slice`/`cat`) or by value (`add`/
`mul`/...), never by a caller-supplied, possibly-repeating list of
indices. That's exactly what a token-embedding lookup table needs, so
it's the concrete gap that had to close first: `Embedding.forward` IS
`index_select` plus a `reshape`.

`indices` is a plain `std::vector<int64_t>` / Python `list[int]`, not a
`core.Tensor` -- a deliberate design choice, not an oversight. Two
reasons converge on it: Kansai's `DType` enum is `float32`-only (there
is no integer dtype to hold indices in even if this wanted to be a
Tensor), and an index into a lookup table isn't a differentiable
quantity in the first place -- it's discrete, wouldn't have a sensible
gradient, and `slice`'s own `dim`/`start`/`stop` already established
the precedent of plain-int-not-Tensor parameters for exactly this kind
of non-differentiable shape/position argument.

New kernels, one pair: `cpu::index_select` (an `outer`/`dim_size`/
`inner` decomposition around `dim`, a `memcpy` per selected slice --
the same three-way split `reduce_to_shape`/`broadcast_to_shape`
already use for N-D axis-aware iteration) and `cpu::index_select_bwd`,
its exact inverse -- except an ACCUMULATE (`+=`), not a plain
overwrite, because `indices` can repeat. That accumulation is the one
real subtlety here: selecting row 2 twice must give row 2 twice the
gradient, not the same as selecting it once, or a token appearing
twice in one training batch would silently only get credit for one of
its two occurrences. Not composable from `slice`/`cat` at all -- both
assume disjoint, contiguous ranges, and a scatter-add over a
repeating index list isn't expressible that way -- so, like `gelu`/
`leaky_relu`'s backward, it gets its own dedicated `GradOps`-exposed
op (`index_select_backward`) rather than being built from existing
pieces.

KIR integration follows the same `attrs`-based pattern every non-
Tensor-parameterized op needs: `TraceValue.index_select` validates
`dim`/`indices` up front (the same bounds check the eager path makes,
so a bad index fails at trace time, not silently downstream) and emits
an `index_select` node carrying `dim`/`indices` as attrs; `run`/
`run_fused`/`run_metal`/`run_planned` each got a dispatch case (three
near-identical, one with `run_planned`'s own separate `elif`-chain
convention, same as every other attrs-based op before it); and
`_vjp_index_select` builds a backward-graph node out of the new
`index_select_backward` op, itself needing its own interpreter
dispatch in `run`/`run_fused`/`run_metal` (not `run_planned`, which
never sees `kir.grad`-produced graphs). Checked at the full usual bar,
INCLUDING through the traced backward graph, not just eager: forward
values (row selection with repeats, column selection), eager backward
against central differences with the repeated-index accumulation
explicitly asserted (not just "central diff matches" -- the literal
expected per-row gradient), all four interpreters, `kir.grad` matching
eager exactly, and `kir.grad`'s output run through `run_metal` too
(confirming the accumulation survives Metal dispatch, not only the
CPU path) -- plus out-of-range rejection.

`nn.Embedding(vocab_size, embed_dim, seed)` is then almost nothing on
top: a `(vocab_size, embed_dim)` weight (same `1/sqrt(fan_in)` init
scale `Linear`/`Conv2d` already use), and `forward(token_ids)` that
flattens a plain (possibly nested) Python list of ints via a small
`_flatten_ids` helper (mirroring `kansai.__init__`'s own `_flatten`,
just producing `int`s instead of `float`s and keeping the nesting
shape around), calls `weight.index_select(0, flat_ids)`, and
`reshape`s the result back to the input's own nesting shape with
`embed_dim` appended -- a flat `(seq_len,)` id list gives `(seq_len,
embed_dim)`, a `(batch, seq_len)` nested list gives `(batch, seq_len,
embed_dim)`. Zero new kernels, zero new `GradNode` logic -- the same
"reuse composition" payoff `LayerNorm`/`AvgPool2d`/`softmax` each got
individually.

Verified: forward values against a manual per-row lookup for both a
flat and a `(batch, seq_len)`-nested id list; backward gradient
ACCUMULATION when the same token id repeats within one batch (id 3
used twice among four positions correctly gets gradient `2.0` in every
component, not `1.0`, with every unused row's gradient confirmed
exactly zero) plus the same check against central differences taken
directly on the weight tensor (token ids themselves can't be
perturbed, being non-differentiable, so the numerical check has to go
through the weight instead); and, practically, a small "does this
sequence contain the marker token" binary classifier (`Embedding` →
mean-pool over the sequence → `Linear` → `cross_entropy`) trained with
`Adam` on synthetic sequences -- a marker token planted at a random
position in half the sequences, pure distractor tokens filling the
rest, forcing the model to actually learn individual token identity
through the embedding table rather than any positional or count-based
shortcut -- reaching 100% test accuracy.

## Comparison ops and where

`MultiHeadAttention`'s own `mask` argument had to be strictly
additive, a real, explicitly stated limitation at the time it shipped:
Kansai had no `where`/comparison-op/boolean-masking primitive at all,
so an additive mask was the only way to make masking possible. That
gap closes here.

Three new comparison kernels -- `gt`/`lt`/`eq` -- slot into
`broadcast_binary`'s existing `BinOp` switch (`backend/cpu/src/
Ops.cpp`) right alongside `Add`/`Sub`/`Mul`, reusing the exact same
general-broadcasting machinery (`broadcast_strides`, the stride-0-for-
a-broadcast-axis trick) `add`/`sub`/`mul`'s own broadcast kernels
already established -- no new broadcasting logic, just three new
per-element comparisons (`1.0f`/`0.0f`) dropped into the same switch
statement. `Tensor::gt/lt/eq` follow the exact-shape-fast-path-vs-
general-broadcast shape every other binary op uses, with one
deliberate, permanent difference: they never attach a `GradNode`, even
when an operand requires grad. A comparison is a step function of its
inputs -- its true gradient is zero (or undefined right at the
boundary) everywhere, not "whatever the usual chain rule would give
if this were differentiable," so it's correct to never wire a
backward path at all, not an oversight to fix later.

KIR integration follows the by-now-established binary-op pattern
(`TraceValue.gt/lt/eq`, `_OP_TABLE` entries) -- but with a twist
worth noting: none of the four interpreters needed a single new
dispatch line. `gt`/`lt`/`eq` take no attrs (same as `add`/`sub`/
`mul`), so `run`/`run_fused`/`run_planned`'s shared `_OP_TABLE`
fallback already covers them for free, and `run_metal` (which has no
Metal comparison kernel) falls through to that exact same `_OP_TABLE`
CPU path automatically too -- the same honest fallback `reshape`/
`transpose`/`slice`/`cat` already take, just without even needing the
explicit `if node.op == ...` line those needed (they carry attrs;
comparisons don't). `_vjp_compare` gives `kir.grad` a defined answer
rather than a `KeyError` if a differentiated graph happens to touch a
comparison node -- an explicit zero for BOTH operands, the identical
"deliberate zero" pattern `_vjp_max_dim` already established for
`max(dim)`, not a new kind of special case.

`where(cond, a, b)` is the real payoff, and needed literally nothing
new: it's `b + cond * (a - b)`, an algebraic rearrangement of the
more obvious `cond*a + (1-cond)*b` chosen specifically to avoid
needing a `ones_like(cond)` -- which would have meant either a new
kernel or new KIR plumbing. Written that way, `where` only calls
`sub`/`mul`/`add`, which already exist, identically, on both eager
`Tensor` and traced `TraceValue` -- so `kansai.where`, one plain
Python function living in `kansai/__init__.py` (not a C++ method, not
a KIR node type at all), works unmodified whether it's called on real
Tensors or inside a `kir.trace`'d graph. Gradient flows into `a`/`b`
through their ordinary `sub`/`mul`/`add` vjps with zero special-
casing needed for `where` itself; gradient into `cond` is exactly
zero, inherited automatically from `gt`/`lt`/`eq`'s own vjp.

Verified: `gt`/`lt`/`eq` forward at both exact-matching and general-
broadcast shapes, and the non-differentiability itself (`requires_grad`
confirmed to stay `False` on a comparison's output even when its input
requires grad) plus rejection of a genuinely non-broadcastable shape
pair; `where`'s forward against a manual selection and backward
confirming gradient lands on `a` at exactly the positions its branch
was taken, on `b` at exactly the complementary positions, and NEVER on
`cond`; the combined `gt`+`where` pattern through the full KIR path --
`trace`, all four interpreters, and `kir.grad` -- confirming that same
gradient routing (zero into the compared values, correct into whichever
branch) survives tracing exactly, not just eager; and, practically,
fitting a genuinely piecewise-linear function (slope `2` for `x>0`,
slope `-1` for `x<=0`) by training `where(x>0, w_pos*x, w_neg*x)` with
`Adam` -- a task that only converges to the two correct slopes if
gradient is actually routed through whichever branch each individual
example took, and it does, landing on `w_pos=2.0000`, `w_neg=-1.0000`
to four decimal places.

## AdamW

`Adam`'s own docstring had said, since the day it shipped, that it
deliberately didn't implement weight decay -- a real, separate,
explicitly-flagged gap, not an oversight. Closed here as its own
class, `AdamW(Adam)`, not a flag on `Adam` itself, for the same reason
PyTorch keeps them separate: silently changing what "Adam" computes by
adding an undocumented decay term would be a correctness surprise for
anyone already relying on it, not a convenience.

Decoupled decay (Loshchilov & Hutter, 2019), not the more naive L2-
regularization approach: L2 would fold `weight_decay * p` into the
gradient itself before Adam's own moment estimates ever see it, so it
gets divided by `sqrt(v_hat)` along with the real gradient -- a
parameter with a large gradient ends up decayed LESS, backwards from
what "weight decay" is supposed to mean. Decoupled decay shrinks the
parameter directly instead, `p *= (1 - lr * weight_decay)`, entirely
outside the moment machinery -- same order of operations PyTorch's own
`AdamW` uses (decay against the pre-step parameter, then the ordinary
Adam update on the now-decayed value).

Implementation is almost nothing on top of `Adam`: subclasses it
rather than duplicating the moment bookkeeping, and the one new line
is `p.add_(p, alpha=-lr*weight_decay)` before calling `super().step()`
-- exactly `p *= (1 - lr*weight_decay)`, expressed through the
existing `axpy_`-backed `add_` (safe to alias a tensor against itself:
`axpy_` is a plain elementwise loop, `p[i] += alpha*p[i]`, no cross-
index dependency). Zero new kernels, same "reuse what already exists"
call every optimizer and composed layer in this project has made.

Verified: with `weight_decay=0`, `AdamW.step()` produces the IDENTICAL
parameter trajectory to plain `Adam.step()` given the same gradient
sequence, step by step -- confirming the subclass changes nothing
about the inherited update at the boundary condition where it
shouldn't; the decay term isolated on its own, using a gradient that's
a genuine Tensor (not `None` -- decay only applies when `p.grad` is
set) but analytically exactly zero everywhere, so `Adam`'s own update
contributes nothing (`m`/`v` stay at zero, `0/eps = 0`) and decay is
provably the ONLY thing moving the parameter -- checked against the
closed form `p₀ · (1 − lr·weight_decay)^steps` after 10 steps, and
confirmed to leave the parameter completely unchanged when
`weight_decay=0`; and, practically, `AdamW` trains the same XOR model
`test_adam.py` trains with plain `Adam`, to the identical convergence
bar.

## Packaging and CI

Two real, previously-confirmed-absent gaps: nothing made Kansai
`pip install`-able, and nothing ran the test suite automatically. Both
close here, and neither was left as "config that looks plausible" --
each was actually run and its real output checked, the same bar every
feature above is held to.

`pyproject.toml` uses `scikit-build-core` (nanobind's own recommended
build backend for exactly this CMake+nanobind combination) rather than
a hand-rolled `setup.py`. The existing `python/CMakeLists.txt` already
had a `set_target_properties(... LIBRARY_OUTPUT_DIRECTORY
".../python/kansai")` line that drops the compiled extension straight
into the source tree for the no-install local-dev workflow the
Quickstart already documented -- left completely unchanged, since
that's a real, working path people already rely on. Packaging needed
one new, additive line instead: `install(TARGETS _core LIBRARY
DESTINATION kansai)`, which only fires when `cmake --install` actually
runs (i.e. only inside `scikit-build-core`'s own wheel-build step, a
plain `cmake --build build` never touches it) -- so the two paths
coexist without either one changing the other's behavior.

Actually verified rather than assumed correct: built a real wheel
(`python3 -m build --wheel`) in a from-scratch isolated venv, installed
it into a SEPARATE clean venv with no relationship to the source tree
at all, then ran `import kansai` and a full XOR training loop
(`Sequential` → `AdamW` → convergence) from `/tmp`, nowhere near the
repository -- confirming the wheel is real and self-contained, not
just "the build didn't error." It converged to loss `5.1e-15` and
`core.metal_available()` reported `True` even from the installed
wheel, off the source tree entirely.

CI is one GitHub Actions workflow (`.github/workflows/tests.yml`) with
two jobs, both on `macos-14` -- GitHub's Apple Silicon (M1) runner, the
ONLY target this project has ever built or run on; a Linux or Intel
runner would be testing a platform nothing here has ever been verified
against, so it isn't used. The `test` job configures and builds via
plain CMake, then runs every `tests/test_*.py` file exactly as a
developer would locally. The `build-wheel` job repeats the exact
manual verification above, automatically, on every push: build the
wheel, `pip install` it, import it from outside the checkout, and
train XOR to convergence -- so a packaging regression (a missing
`install()` rule, a wrong `wheel.packages` path, anything that would
make the *published* package broken even while the source-tree dev
workflow kept working) gets caught by CI itself, not discovered by the
first person who actually tries to `pip install` it. Every existing
test file already gates its own Metal-path assertions behind
`if core.metal_available()` (established well before this session,
back when Metal support first landed), so the suite stays meaningful
whether or not the CI runner's sandboxed GPU access reports available
-- no CI-specific skip logic had to be added anywhere for this to
work correctly.

## Gradient clipping and LR schedulers

The first slice of a broader push: close the remaining gaps standing
between this project and training something real (a small transformer
on actual text, not synthetic data) rather than continuing to add
isolated ops. Gradient clipping and learning-rate schedules are the
two training-loop utilities every serious setup reaches for and this
project had neither of -- clipping in particular matters specifically
because the next real target is attention-based training, a genuinely
common source of the occasional huge-gradient batch that can wreck
Adam's moment estimates for the rest of a run if nothing bounds it.

`clip_grad_norm_(params, max_norm)` computes ONE global L2 norm across
every parameter's gradient combined, not each parameter clipped to its
own norm independently -- clipping per-parameter would change the
relative scale between parameters and distort the update direction,
not just its magnitude, which defeats the point. If the combined norm
exceeds `max_norm`, every gradient is scaled down by the identical
factor so the combined norm becomes exactly `max_norm`; left completely
untouched otherwise. No new kernel, and no new plumbing to expose a
`.grad` setter either (there isn't one, deliberately -- `.grad` is
read-only, populated only by `backward()`): the existing `axpy_`-backed
`add_`, aliased against its own tensor (`g.add_(g, alpha=clip_coef -
1.0)`, computing exactly `g *= clip_coef`), is the same self-aliasing
trick AdamW's own decoupled decay already established, applied here to
`.grad` instead of the parameter itself.

`StepLR` and `CosineAnnealingLR` both just read and write
`optimizer.lr` directly -- every optimizer class (`SGD`/`Adam`/
`AdamW`) already re-reads `self.lr` fresh inside its own `step()`
rather than caching it once at construction, so external mutation
between steps was ALREADY the mechanism a schedule needs; neither
scheduler required touching the optimizer classes at all.
`CosineAnnealingLR` follows the standard half-cosine SGDR schedule
(Loshchilov & Hutter -- the same authors as `AdamW`), the pairing most
commonly used with transformer training in practice, and clamps its
own progress at `T_max` so calling `step()` past the schedule's end
pins `lr` at `eta_min` rather than the cosine argument overshooting
past π and the rate climbing back up.

Verified: `clip_grad_norm_`'s returned norm against a hand-computed
value; that clipping actually rescales a gradient to land at EXACTLY
`max_norm` (checked by recomputing the norm after clipping, not just
trusting the formula) while preserving its direction exactly; that a
norm already within bounds is left completely untouched; that the
norm combines correctly across MULTIPLE parameters at once, not
clipped one at a time (confirmed with a two-parameter case where only
their combined vector has the expected norm); and the all-`None`-grad
case returns `0` rather than erroring. `StepLR` against the exact
expected step sequence across several decay boundaries.
`CosineAnnealingLR` against the closed-form formula at every point
across a full schedule, including both endpoints (`base_lr` before any
`step()`, exactly `eta_min` at `T_max`) and the post-`T_max` pin.
Practically: training a model with `Adam` + `clip_grad_norm_` +
`CosineAnnealingLR` together, with hyperparameters chosen so clipping
is CONFIRMED to actually engage on the very first step (initial
gradient norm 2.95 against `max_norm=0.5`, not a silent no-op) and
`lr` is confirmed to have actually reached `eta_min` by the end of
training, while the model still reaches loss `~0` -- proving the three
pieces compose correctly together, not just individually.

## Dataset and DataLoader

Every training loop in this project up to now -- `test_embedding.py`'s
`MarkerClassifier`, `test_optim_utils.py`'s practical check,
`examples/mnist/train_mnist.py` -- had been writing the same
"shuffle a list of indices, slice it into chunks" boilerplate by hand.
`python/kansai/data.py` is that pattern extracted once, and closes it
for real training loops going forward, the next real target being
attention-based training on actual text.

Map-style only: a `Dataset` is anything with `__len__`/`__getitem__`
(the base class exists to document intent and give a clear
`NotImplementedError` rather than a confusing `TypeError` -- `DataLoader`
itself only ever calls `len(dataset)`/`dataset[i]`, so a plain list
already satisfies the whole interface, no subclassing required).
Deliberately no multi-process worker pool, no pinned memory, no custom
samplers -- Kansai has no threading/IPC infrastructure that would make
out-of-process workers meaningful (`distributed.py`'s own concurrent
dispatch is real threads across `DeviceMesh` devices, a different
problem), and nothing in this project's own training loops has ever
been slow enough for data loading to be the bottleneck. Adding that
plumbing now would be exactly the premature generality this project's
own conventions avoid.

`_default_collate` stops at "grouped into per-field Python lists," not
built into a `Tensor` -- a batch of `(x, y)` tuples becomes
`(list_of_x, list_of_y)` via `zip(*items)`, the exact shape every
training loop above already builds by hand. Deliberately NOT forced
further into a `core.Tensor`: different model inputs need different
shapes from the identical loader (a flat `Tensor` for a `Linear`
layer's features, a plain nested list of ints for `nn.Embedding`'s
token ids -- see `Tensor::index_select`'s own doc comment for why
indices are plain ints, never a `Tensor`), so committing to one
Tensor-construction convention inside the loader would be wrong for
half of what it needs to feed.

`DataLoader(dataset, batch_size, shuffle, seed, drop_last)` reshuffles
on every fresh `__iter__()` call (matching PyTorch's own per-epoch
reshuffle semantics: two consecutive `for batch in loader:` loops over
the same instance get two different orderings, both covering every
example) using its OWN `random.Random(seed)` instance, not the global
`random` module -- so a fixed seed makes a run reproducible completely
independent of whatever else in the process has called `random.*`.

Verified: `shuffle=False` batch order matches manual slicing exactly
(the baseline every other test's own hand-rolled batching loop already
implicitly trusted); `shuffle=True` reproducibility across two
independently constructed loaders sharing a seed, confirmed
independent of the global `random` module's state by deliberately
perturbing it in between and getting the identical order anyway;
every example visited exactly once per epoch (a set-equality check
against `range(n)`, not just "output looks shuffled"); successive
epochs from the SAME loader instance reshuffle rather than repeat;
`drop_last`'s effect on both the trailing partial batch and `__len__()`;
`_default_collate`'s tuple-transposition and plain-value cases; and,
practically, retraining `test_embedding.py`'s own marker-token
classifier through a real `Dataset`/`DataLoader` instead of its
original hand-rolled batching, to the identical 100% test-accuracy
bar -- a genuine drop-in replacement for a real `Embedding`-based
model, not just correct in isolation.

## Closing kir.grad's batched matmul gap

A real, previously and repeatedly documented gap (`MultiHeadAttention`'s
own docstring, `test_batched_matmul.py`'s own module docstring,
`TraceValue.matmul`'s own comment): `kir.grad`'s `_vjp_matmul` was
2D-only, emitting `matmul_nt`/`matmul_tn` nodes that themselves only
ever handled 2D operands. Every matmul inside `MultiHeadAttention` is
genuinely batched over `(batch, heads)`, so tracing an attention
forward and differentiating it via `kir.grad` -- as opposed to eager
`.backward()`, which was always fine -- hit that wall directly. Closed
now, cleanly, with no change to the existing 2D case at all.

Two new GradOps-exposed ops, `batched_matmul_nt`/`batched_matmul_tn`,
sit alongside the existing 2D-only `matmul_nt`/`matmul_tn` rather than
replacing them: thin wrappers around the SAME `cpu::batched_matmul_nt`/
`_tn` kernels `Tensor::matmul`'s own eager batched backward already
calls directly (`core/src/Tensor.cpp`) -- this is that exact
computation, exposed as a first-class KIR-visible op the same reason
the plain 2D `matmul_nt`/`matmul_tn` were originally exposed that way,
just generalized to accept two operands with DIFFERENT batch shapes
(broadcasting them together internally, the same NumPy-style rule the
forward op itself uses) rather than assuming they already match.

One small, deliberate refactor made this possible without duplicating
logic: `broadcast_shapes` (the NumPy-style right-aligned broadcasting
rule `add`/`sub`/`mul`/`matmul`'s own batch-dim broadcasting all share)
was `static` inside `Tensor.cpp`, invisible outside that one
translation unit. Moved to a plain free-function declaration in
`Tensor.hpp` instead -- zero behavior change, just visibility -- so
`GradOps.cpp`'s two new functions could call the IDENTICAL
implementation rather than re-deriving the same rule a second time
and risking the two drifting apart later.

`kir.py`'s `_vjp_matmul` now picks between two paths using the exact
same 2D-shape check `TraceValue.matmul`'s own forward pass already
uses to pick its own two paths: rank-2-on-both-sides keeps the
ORIGINAL, completely unchanged `matmul_nt`/`matmul_tn` vjp (a real
regression guard, not just an assumption -- checked directly, see
below); anything batched computes `grad_a`/`grad_b` at the full
broadcast batch shape via the two new ops, then reduces each down to
its own operand's actual shape via `reduce_to_shape` -- the identical
"compute at the broadcast shape, then reduce" pattern `_vjp_add`/
`_vjp_mul`'s own general-broadcasting vjps already established for
elementwise ops, now extended to matmul's batch dims specifically.
Both new ops needed zero interpreter-specific dispatch code in `run`/
`run_fused`/`run_metal` -- attrs-free binary ops already fall through
every interpreter's shared `_OP_TABLE`, the same reason `gt`/`lt`/`eq`
needed none either.

Verified directly against eager `.backward()`, not assumed correct
from the construction alone: a matching-batch case (`(2,3,4)@(2,4,3)`),
a broadcast case (a shared `(5,3)` weight matmul'd against a
`(2,4,5)`-batched input -- the case that actually exercises
`reduce_to_shape` on the smaller operand's gradient, not just the
easy matching-rank path), both matching eager's own gradient to exact
zero difference, including through `run_metal`; and a plain-2D
regression confirming the ORIGINAL case still routes through the
untouched `matmul_nt`/`matmul_tn` path, not accidentally rerouted
through the new batched ops. Then, the actual payoff: tracing a full
`MultiHeadAttention.forward` call (every batched matmul, transpose,
reshape, and composed `softmax` inside it) and differentiating the
traced graph via `kir.grad` now produces the IDENTICAL gradient eager
`.backward()` does, to exact zero difference -- the concrete use case
this whole gap was blocking, now genuinely closed rather than merely
worked around. `Conv2d`'s own analogous `kir.grad` gap is a real,
separate, unattempted piece of work -- not touched here.

## TransformerBlock

Only reachable now because `kir.grad`'s own batched-matmul gap (closed
immediately before this) is the last real blocker a full transformer
block would have hit -- eager training was always fine, but tracing a
block and differentiating it via `kir.grad` needed that fix first.

`x = x + attn(LN(x))`, `x = x + ffn(LN(x))` -- pre-LN (`LayerNorm`
BEFORE each sublayer, not after, the original "Attention Is All You
Need" placement), the choice essentially every transformer since GPT-2
has converged on specifically because it trains stably without the
careful learning-rate warmup schedule post-LN needs to avoid diverging
early. At the scale this project trains at, that's one less thing to
get right just to match a stylistic choice the field itself has moved
past. `d_ff` (the feed-forward hidden width) is left as an explicit,
required constructor argument rather than defaulted to the
conventional `4 * d_model` -- silently picking a width tied to
`d_model` is exactly the hidden-default shape this project's own
conventions avoid.

Pure composition, zero new kernel/`GradNode`/KIR work of its own:
every piece (`LayerNorm`, `MultiHeadAttention`, `Linear`, `GELU`, `add`
for both residuals) already existed -- this is those five pieces wired
into the standard block shape, the same "nothing but existing
primitives" payoff `LayerNorm`/`softmax`/`AvgPool2d`/`MultiHeadAttention`
itself each already got individually, now one level up.

Verified: output shape; that BOTH residual connections are wired
correctly -- proven STRUCTURALLY rather than inferred from "training
seems to work," by zeroing exactly the two sublayers' own output
projections (`attn.w_o`, `fc2`'s weight and bias) so each branch
contributes EXACTLY zero regardless of everything upstream, and
confirming the block's output equals its input to exact equality (not
approximately) while `d(sum(output))/d(input)` comes out exactly
all-ones -- the real signature of an identity-plus-something residual
path, not a coincidence of matching shapes; backward against central
differences for the input, with every parameter across both sublayers
confirmed to receive a gradient; the full KIR path including
`kir.grad` matching eager exactly; a causal mask confirmed to make
each position's output genuinely INDEPENDENT of every LATER position's
input token -- checked by perturbing a future token and confirming
every earlier position's own output doesn't move AT ALL (exact
equality), the actual behavioral guarantee a causal mask has to
provide, not just "the loss looks reasonable" -- while confirming the
perturbed position's own output DOES change, so the mask isn't
silently blocking everything; and, practically, stacking two
`TransformerBlock`s into a tiny causal model trained to predict the
FIRST token's identity at every later position in the sequence -- a
task a per-position-only network provably cannot solve (position 0's
identity isn't locally visible anywhere else without looking back
through attention) -- reaching 100% per-position accuracy.

## A real, permanent memory leak (found by actually training something)

Every previous benchmark in this project (MNIST, XOR, the marker-token
classifier) trains for at most a few hundred steps. Training the tiny
Shakespeare transformer below for real -- thousands of steps, not
hundreds -- surfaced something none of those ever ran long enough to
catch: a genuine, permanent, unbounded memory leak. The first full run
got SIGKILLed partway through; `ps`/`ru_maxrss` sampling during a
shorter reproduction showed resident memory climbing tens of MB per
training step with no ceiling, eventually exceeding the machine's
available memory.

Bisected by isolating pieces of the model one at a time (`Embedding`
alone, `LayerNorm` alone, the FFN alone -- all flat; `MultiHeadAttention`
alone -- leaked) and then isolating THAT down to its individual
composed ops (batched matmul, transpose, softmax -- only `softmax`
leaked) and finally softmax's own composition (`max` -> `sub` -> `exp`
-> `sum(dim)` -> `div` -- only `exp` leaked), confirmed with `gc`
disabled entirely to rule out Python-level cyclic-garbage deferral as
the explanation (the growth was identical either way, and identical
whether `gc.collect()` was called every step or never -- the tell that
this wasn't reclaimable Python garbage at all).

The actual bug, once isolated to `exp()`: `Tensor::exp` (and, the same
copy-pasted pattern, `sqrt`/`reciprocal`/`tanh`/`sigmoid`) attached a
`GradNode` whose `backward_fn` closure captured `out` -- the SAME
`Tensor` that `GradNode` was about to be attached to via
`out.set_grad_node(node)` immediately after. That closure capturing
`out` by value creates a genuine `std::shared_ptr` CYCLE: `out.impl_`
(the `TensorData`) owns the `GradNode`; the `GradNode`'s own
`backward_fn` closure owns a copy of `out`, which owns the SAME
`TensorData` again. `shared_ptr` reference counting cannot break a
cycle -- nothing in this project ever did -- and, critically, this is
a pure C++-side cycle, invisible to Python's own cyclic garbage
collector too (it only walks `PyObject` reference graphs, never the
`shared_ptr` graph opaque to it inside a native extension), which is
exactly why `gc.collect()` never helped: there was nothing for it to
collect. Every differentiable call to any of these five ops leaked its
entire output, permanently, for the life of the process. `softmax`
composes `exp()` internally (used in every attention layer's own
softmax), and `Adam`/`AdamW` call `sqrt()` on every single optimizer
step -- meaning this had been leaking during literally every training
loop in this project's history, the whole time, just too slowly and
in runs too short for any existing test to notice.

The fix: each of the five now captures `out.to_vector()` -- a plain,
already-existing helper that copies the output's values into an
ordinary `std::vector<float>` with no link back to any `TensorData` or
`GradNode` at all -- instead of capturing `out` itself. Semantically
identical (none of these outputs are ever mutated after construction,
so a snapshot taken at construction time is exactly as valid as
reading `out.data_ptr()` later) at the cost of one small copy per
differentiable call, an unambiguously correct trade against a leak
that was, left unfixed, going to make training anything beyond a toy
size impossible on this framework.

Verified: the full existing test suite (unrelated to this bug at all,
since eager forward/backward VALUES were never wrong -- only the
graph's own memory was ever leaked) still passes exactly; a new
dedicated regression test (`tests/test_memory_leak.py`) drives each of
the five ops, plus `softmax`, for 4,000 iterations each and asserts
`ru_maxrss` growth stays under a generous 40MB threshold -- at the
bug's own measured rate, that many iterations would have added
hundreds of MB, not tens; and, practically, the actual tiny-Shakespeare
training run below, which reliably got SIGKILLed before this fix, now
runs 2,000 steps to completion without incident.

## tinyshakespeare: the real end-to-end capstone

`examples/tinyshakespeare/` is the actual claim every piece landed this
session -- `Embedding`, comparison ops/`where`, `AdamW`,
`clip_grad_norm_`, `CosineAnnealingLR`, `Dataset`/`DataLoader`, the
`kir.grad` batched-matmul fix, `TransformerBlock`, and now the memory
leak fix above -- has to back up TOGETHER, on real text, not MNIST,
not a synthetic marker-token task. `download_shakespeare.py` fetches
and caches the actual ~1.1MB "tiny Shakespeare" corpus;
`train_shakespeare.py` trains a small decoder-only, character-level
transformer (`Embedding` for tokens + a second `Embedding` for learned
positions, summed -> N `TransformerBlock`s under one shared causal
mask -> `LayerNorm` -> `Linear` back to vocabulary logits) via
`AdamW` + `clip_grad_norm_` + `CosineAnnealingLR`, on real
`Dataset`/`DataLoader`-batched training windows.

Deliberately small (277,601 parameters: 3 layers, `d_model=96`, 4
heads, `d_ff=256`, `block_size=48`) -- the point is finding out where a
from-scratch framework genuinely breaks at a real, if modest, scale,
honestly, not producing a publishable language model. It found exactly
one real break (the memory leak above), fixed it, and otherwise
trained cleanly: 2,000 steps in 562s (0.281s/step) on Apple Silicon
CPU, training loss falling from 3.12 to 2.01, held-out validation loss
(on the corpus's own final ~50K held-out characters, never seen in a
training window) falling from 2.35 to 2.10 (perplexity 10.5 -> 8.28)
against a random-uniform baseline of `ln(65) = 4.17`. Sampled
generations at this size are legibly English-adjacent -- real word
shapes, plausible capitalization and line breaks, character names in
roughly the right places -- without being coherent, exactly what a
277K-parameter character-level model trained for a couple thousand
steps should honestly produce, reported as observed rather than
cherry-picked or smoothed over.

## Metal vs CPU: an honest scaling benchmark

Before pursuing "make eager mode dispatch to Metal automatically" (the
Metal GPU backend is currently reachable ONLY through the explicit
`kir.trace()` + `run_metal()` path, not from ordinary `nn.Module`
forward calls), actually measured whether it would help at the scales
this project has validated so far, rather than assuming a GPU backend
is automatically a win. Traced a single `TransformerBlock` forward pass
and ran it through `run_metal` against the identical computation run
eagerly on CPU/Accelerate, across a range of batch sizes:

| batch | eager CPU | `run_metal` | speedup |
|---|---|---|---|
| 48 | 30.72ms | 32.16ms | 0.96x |
| 128 | 82.28ms | 85.86ms | 0.96x |
| 256 | 165.32ms | 165.19ms | 1.00x |
| 512 | 328.95ms | 332.15ms | 0.99x |

No real speedup at ANY of these sizes -- outputs matched to exact
equality (`0.00e+00` max diff), so the Metal path is correct, just not
faster here. This is a genuinely useful, honest finding rather than a
disappointing one: Apple Silicon's Accelerate framework (AMX
coprocessor + NEON SIMD) is already highly competitive with GPU
dispatch for matrix sizes in this range, and the crossover point where
Metal would actually win is a substantially larger model or batch than
anything this project has trained end-to-end. Given this, investing in
automatic eager-mode Metal dispatch -- a large, invasive change
touching every op's dispatch path -- isn't currently justified by any
real workload this project has validated; the CPU/Accelerate path
alone is already a solid, competitive story on Mac at these scales.
Revisit if/when a larger model actually needs it.

## no_grad()

A gap this session's own `estimate_val_loss` (in
`examples/tinyshakespeare/train_shakespeare.py`) ran directly into:
every validation call built a full backward graph that `.backward()`
was never going to be called on, immediately discarded -- correct, but
real, needless work Kansai had no way to avoid, since it had no
equivalent of `torch.no_grad()` at all.

Implemented as a single per-thread bool (`grad_enabled`, `thread_local`
in `core/src/Tensor.cpp` for the identical reason `g_active_pool`
already is one -- `distributed.py`'s `DeviceMesh` dispatches real,
concurrently-overlapping threads that must never share this kind of
state) that every one of the ~25 `if (x.requires_grad())`-style checks
across every op now also requires before attaching a `GradNode`.
Exposed as `kansai.no_grad()`, a reentrant Python context manager
(`contextlib.contextmanager` around `core.set_grad_enabled`, restoring
whatever state was active before the block rather than unconditionally
re-enabling tracking -- so a `no_grad()` nested inside another one
doesn't leak tracking back on when the inner block exits).

Verified: ops run inside the block produce `requires_grad=False`
outputs; grad-tracking is restored after the block exits, including
when it raises (a real `try/finally`, not just the happy path); nested
blocks restore correctly (the specific case a naive "always re-enable
on exit" implementation would get wrong); ordinary graph-building and
`.backward()` are completely unaffected outside the block; and,
practically, that wrapping a real forward pass in `no_grad()` produces
the IDENTICAL computed value as without it -- this only suppresses
graph bookkeeping, never changes what forward actually computes. Both
`estimate_val_loss` and `generate` in the tinyshakespeare capstone now
use it. (A real bug caught applying this: wrapping `generate`'s
sampling loop body in a `with` block without re-indenting the
`ids.append(next_id)` line after it would have silently generated only
ONE token total instead of the requested count -- caught by checking
the actual output length against the requested token count, not just
that the call didn't crash.)

## Closing kir.grad's conv2d gap

The last of the two previously-documented `kir.grad` scope gaps (batched
matmul was the other, closed earlier this session) -- `conv2d` had NO
vjp rule in `_VJP_RULES` at all, so tracing a `conv2d` forward and
differentiating it via `kir.grad` was a hard error; eager `.backward()`
was always fine.

Closed via three independent GradOps-backed ops --
`conv2d_backward_bias`/`_weight`/`_input` -- rather than one fused op:
this project's graph has no multi-output node at all (every node has
exactly one output), the same reason matmul's own vjp is two separate
ops (`matmul_nt`/`matmul_tn`) rather than one. Each recomputes `im2col`
independently rather than sharing the single pass `Tensor::conv2d`'s
own eager `backward_fn` closure fuses everything into -- a real,
deliberate "correct and clear before fused" cost, the same trade
Adam's own un-fused multi-pass implementation already made.
`conv2d_backward_weight`/`_input` each take `stride`/`padding` as KIR
attrs and read their own output SHAPE (`weight_shape`/`x_shape`)
straight from the node's own `node.shape` rather than as a separate
attr -- the same trick `reduce_to_shape` already uses, since the
output's shape and the "what shape am I computing a gradient for" info
are exactly the same thing here.

Verified: each of the three new ops checked directly against
`Tensor::conv2d`'s own eager backward closure's output, to exact
equality (matmul's own backward kernels being reused correctly, not
just "some gradient came out"); the full KIR path -- `kir.trace`,
all four interpreters (`run`/`run_fused`/`run_planned`/`run_metal`),
and `kir.grad` -- checked against `test_conv2d.py`'s own already
central-difference-verified eager `.grad` values (not re-deriving
correctness, just confirming the traced path reaches the identical
numbers), including `kir.grad`'s own output run back through
`run_metal` specifically (conv2d's backward ops have no dedicated
Metal kernel, so this exercises the CPU-fallback path `run_metal`
already uses for reshape/transpose/etc., now proven correct for these
three as well).

## SGD momentum

Continuing to fill ecosystem gaps: plain `SGD` (a single `add_` per
step, unchanged as the `momentum=0` default) had no momentum at all --
a real, previously-missing piece of the optimizer vocabulary next to
`Adam`/`AdamW`, since without it SGD needs an impractically small,
carefully hand-tuned learning rate to converge at any reasonable speed
on anything but a toy problem.

Classic heavy-ball momentum (`buf = momentum*buf + grad`) plus its
Nesterov variant (`grad + momentum*buf` used as the actual update
instead of `buf` directly), `buf` initialized to `grad` itself -- not
zero -- on the first step a parameter's gradient is seen, PyTorch's
own convention: starting from zero would make the first several
steps' effective update artificially small while `buf` "warms up"
toward the true running average, especially at a high momentum like
0.9.

Verified: `momentum=0` is a byte-for-byte regression against the
original single-`add_` SGD; both the plain and Nesterov trajectories
match a from-scratch pure-Python re-implementation of the recurrence
(not a self-consistency check against the same Tensor ops this
project's own implementation uses) over several steps of a fixed
constant gradient; and, practically, on a genuinely ill-conditioned
loss surface (curvature 100x steeper along one axis than the other,
where plain gradient descent is textbook-known to oscillate rather
than progress), momentum reaches under a third of plain SGD's loss at
the same step budget and learning rate, and Nesterov beats plain
momentum again on top of that -- not just "the formula type-checks,"
a real, measured speed difference on the exact kind of surface
momentum exists to fix.

## BatchNorm2d

Closes a gap `BatchNorm1d`'s own docstring had flagged from the start:
`Conv2d` existed with no matching normalization layer for its own
`(N, C, H, W)` activations, real, unattempted future work needing a
multi-axis reduction `mean(dim)` can't do in one call (it only reduces
ONE axis per call; normalizing per-channel means reducing over N, H,
*and* W jointly).

Closed via the "transpose+reshape detour" that same docstring already
sketched: `transpose(1,2).transpose(2,3)` moves C to the last axis
(`(N,C,H,W) -> (N,H,W,C)` -- two calls since `Tensor.transpose` only
swaps two axes at a time), `reshape([N*H*W, C])` flattens N/H/W into
one leading axis (valid because `transpose` always returns a fresh,
fully-packed tensor in its new shape's layout, never a lazy view --
see its own doc comment), which turns this into EXACTLY
`BatchNorm1d`'s own `(batch, num_features)` case with `batch=N*H*W`,
`num_features=C`. `BatchNorm2d` subclasses `BatchNorm1d` and overrides
ONLY `forward()` to wrap that permutation around an unmodified call to
the inherited one -- reusing every word of training/eval-mode
splitting, running-stat bookkeeping, and the eager-only limitation
that class's own docstring already documents, zero new kernels, zero
new KIR nodes, zero duplicated logic.

A genuinely subtle testing pitfall surfaced (and worth recording,
since it's easy to fall into again): checking backward with `.sum()`
of the output as the loss initially looked like a serious bug --
central differences disagreed with the analytical gradient by roughly
3 orders of magnitude. The actual explanation is a mathematical
identity, not a bug: `sum_i (x_i - mean)/std` is EXACTLY 0 for any x
with nonzero variance (mean-subtraction makes the sum telescope to
zero, algebraically, always) -- so `.sum()` of any batch-normalized
output is a CONSTANT function of the input, and its true gradient
really is exactly zero. Sum-of-squares is the same trap one level up
(unit-variance normalization makes `sum_i normalized_i^2` exactly `n`,
the population-variance identity, also constant in x). Both being
constant means an implementation with a real bug and a correct one
would produce IDENTICAL (both near-zero) results under either check --
a completely uninformative test that happens to "pass" either way. The
actual gradient check (`tests/test_batchnorm2d.py`) uses a
position-WEIGHTED sum instead -- different, fixed, non-uniform weights
per element before summing, breaking the symmetry that made the
simpler losses degenerate, since it depends on more than the
normalized distribution's first and second moments.

Verified: forward (training mode) against a manual per-CHANNEL
mean/variance computed over N, H, AND W jointly (the actual thing this
layer has to get right that `BatchNorm1d`'s own per-column-over-batch
case never exercises); backward against central differences using the
position-weighted loss above, with a fresh `BatchNorm2d` instance per
perturbed evaluation (reusing one would let one evaluation's
running-stats update contaminate the next); eval mode confirmed to use
running statistics rather than a fresh (near-zero-variance)
out-of-distribution batch's own; and, practically, a real
`Conv2d` -> `BatchNorm2d` -> `ReLU` -> `Linear` network trained on a
synthetic two-blob image classification task reaches 100% accuracy.

## Verifying serialize.py against every newer layer type

Not a new feature -- a real gap in test COVERAGE closed: `save`/`load`
predate `Embedding`, `TransformerBlock`, `MultiHeadAttention`, and
`BatchNorm2d` entirely, and go purely through `Module.named_parameters()`'s
own generic recursion (see `serialize.py`'s own docstring), never
anything layer-specific -- so the mechanism SHOULD already work with
all of them without any change. "Should, in principle" isn't the same
claim as "does, checked" -- so it got checked directly: a model
composing `Embedding` + two `TransformerBlock`s (each nesting
`MultiHeadAttention`/`LayerNorm`/`Linear`/`GELU`) + `LayerNorm` +
`Linear`, trained/initialized, saved, and loaded into a freshly (and
differently) seeded instance, with the loaded model's forward output
matching the original's to exact equality.

Also specifically checked `BatchNorm2d`'s `running_mean`/`running_var`
-- buffers, not parameters, so entirely OUTSIDE `named_parameters()`'s
own scope and never touched by `save`/`load` at all, the same
deliberate boundary every real framework's own `state_dict` convention
draws. Confirmed by training real running statistics into one
instance, saving, loading into a fresh instance, and checking its
eval-mode output does NOT match the original -- proving the buffers
were correctly left at the fresh instance's own defaults rather than
silently (and wrongly) restored alongside `weight`/`bias`.

## Gradient checkpointing

The memory-scaling story this session's own investigation opened up
(the reference-cycle leak, the honest tinyshakespeare-large run) needed
one more real lever: activation checkpointing, the standard trade of
extra compute for less memory that every serious training setup at
real depth eventually reaches for. Kansai's eager autograd holds every
intermediate activation live (via each op's own `GradNode`/`backward_fn`
closure) until `backward()` finally consumes it -- for a deep stack,
that's one full set of activations PER LAYER, all simultaneously
resident. Checkpointing collapses a wrapped segment to O(1): keep only
its input and output, recompute everything in between from scratch the
moment backward actually needs it.

Needed three new primitives, none checkpoint-specific on their own:

- **`Tensor::backward(grad_output)`** -- the general explicit-seed form.
  `backward()` was scalar-only, implicit `ones()` seed; checkpointing's
  own recomputation needs to backpropagate from whatever gradient
  actually flowed in from downstream, not from 1. The old zero-arg
  version is now just `backward(Tensor::ones_like(*this))` -- same
  behavior, expressed as the one-argument case of the general one.
- **`Tensor::_set_requires_grad`** -- exposed to Python (the C++ method
  already existed, every op already calls it internally) so
  checkpointing's recomputation can turn a freshly `detach()`-ed copy
  back into a real autograd leaf without a full data round trip through
  `tolist()`/`from_flat()` just to flip one flag.
- **`core.attach_custom_grad(output, inputs, backward_fn)`** -- the
  general "attach a `GradNode` whose backward is a PYTHON callable"
  escape hatch. Every existing op attaches its own `GradNode` from C++
  with a C++ closure; this is the first (and so far only) way
  Python-level code can do the same. The closure re-acquires the GIL
  before calling back into Python (`.backward()` never releases it
  today, so this is defensive, not currently load-bearing).

`kansai.checkpoint(fn, *inputs)` composes these: the first call runs
under `no_grad()` (no graph at all, every intermediate eligible for
collection the instant `fn` returns), then registers a single custom
`GradNode` against the ORIGINAL `inputs` -- not detached copies, which
would sever the graph's own topological walk right at the checkpoint
boundary and silently lose whatever gradient chain existed upstream.
When backward reaches that node, its closure re-detaches fresh leaf
copies, re-runs `fn` on them (a real, small graph just for this one
segment), and calls the new explicit-seed `backward()` to get real
gradients for the recomputed leaves.

A real scare along the way, resolved rather than papered over: an
early version of `attach_custom_grad` reliably printed nanobind's
"leaked instances" warning at interpreter shutdown -- exactly the
shape of the reference-cycle bug this session had already found and
fixed once. Investigated with the same rigor: `gc.collect()` fully
reclaimed everything (unlike the true leak, where it never helped at
all); running the SAME calls thousands of times inside a function
(locals properly scoped, not left as module-level globals) with `gc`
explicitly DISABLED produced completely flat memory, no growth
whatsoever. The actual explanation: an ad-hoc top-level test SCRIPT
leaves its own last-used variables bound as module globals until
interpreter shutdown, and nanobind's leak check fires before Python's
own final teardown clears them -- a script-structure artifact, not a
cycle in the binding. Confirmed by moving the real test's own body
into a `main()` function (scoped locals, freed the ordinary way on
return): the warning disappeared entirely, with no other change.

Verified: forward and backward through a checkpointed call match a
non-checkpointed call on the identical computation to exact equality,
for both a single checkpoint and a chain of 8 in a row (confirming the
gradient hand-off survives multiple checkpoint boundaries, not just
one in isolation); an input that doesn't require grad gets a correctly
omitted gradient; 3,000 repeated iterations with `gc` disabled stay
completely flat (the same rigorous bar the original leak investigation
established); and, the actual point of the feature, checkpointing a
real 40-layer stack measurably uses substantially less peak memory
than running the identical stack without it (multiple x fewer MB of
new resident memory, not just "technically less").

## LinearWarmup and Conv1d

Two more ecosystem gaps, continuing the same push.

**`LinearWarmup`**: the "warmup then decay" pairing virtually every
real transformer training recipe uses, previously missing entirely --
`CosineAnnealingLR` existed, but nothing ramped `lr` up from 0 first.
Composes with any existing scheduler by construction ORDER, not
inheritance: construct the optimizer at its target peak `lr`,
construct the AFTER scheduler first (so it captures that peak as its
own `base_lr` before warmup ever touches `optimizer.lr`), then wrap
`LinearWarmup` around both. Verified: the ramp matches the exact
expected linear sequence, lands EXACTLY on the target `lr` at the
warmup boundary (not approximately), and hands off to a wrapped
`CosineAnnealingLR` correctly for every step past that, matching its
own closed-form values.

**`Conv1d`**: `(N, Cin, L)` sequence data (audio, time-series, genomic
sequences), for the same reason `AvgPool2d` needed no new kernel --
1D convolution is exactly 2D convolution with the height axis pinned
at 1, so this reuses `Conv2d`'s own kernel, backward, and KIR support
entirely via reshape. The one place this needed real, deliberate
handling rather than falling out "for free": `Tensor::conv2d` takes a
single scalar `stride`/`padding` for BOTH spatial axes, but the dummy
height axis must stay exactly 1 while `padding` should apply to the
length axis only. Resolved by manually zero-padding the length axis
(via `cat`) before calling `conv2d` with `padding=0` on the
already-padded input, rather than fighting `Conv2d`'s own argument.

That manual `cat` surfaced a genuinely subtle wrinkle every OTHER pure
composition in this codebase (`LayerNorm`, `AvgPool2d`, `BatchNorm2d`)
had quietly avoided: binary ops (`add`/`sub`/`mul`/`div`) automatically
coerce a freshly-built real `core.Tensor` constant against a
`TraceValue` via `TraceValue._coerce` (LayerNorm's own `eps_t =
core.from_flat(...)` relies on exactly this, invisibly), but `cat` is
module-level and n-ary -- no single `self` to hang that coercion off
of -- so `core.cat`/`kir.cat` each require every argument to already
be the SAME kind of object. `Conv1d.forward` branches explicitly on
`isinstance(x, core.Tensor)` for this one line, the first op in this
codebase that needed to.

Verified: forward against a direct nested-loop reference independent
of `Conv2d`'s own implementation; backward against central differences
with weight/bias confirmed to receive real gradients; the full KIR
path -- all four interpreters plus `kir.grad`, including `run_metal` --
for BOTH the `padding>0` branch (exercising the `cat`-under-tracing
fix specifically) and the `padding=0` branch; and, practically, a
small `Conv1d`-based sequence classifier (detecting a short "spike"
pattern anywhere in a 1D signal) trains to 100% accuracy.

## The larger tinyshakespeare run: results

`train_shakespeare_large.py` (introduced above, alongside `SGD`
momentum) finished its real run: 2,000 steps in 4,014.8s (2.007s/step
average) on Apple Silicon CPU, training loss falling from 2.83 to
1.53, held-out validation perplexity falling from 8.07 (step 500) to
**6.27** final -- meaningfully better than `train_shakespeare.py`'s
own 277K-parameter run (8.28 final perplexity), exactly the direction
more capacity should move it, not asserted but actually observed. No
crash, no memory growth beyond what the pre-run 150-step check already
predicted, at any point across the full 67-minute run -- the leak fix
holding cleanly at 7.6x the original capstone's scale, under real,
sustained load, not just a short synthetic probe.

Sample generations at this size are a real, visible step up from the
smaller model's own samples: recognizable character-name FRAGMENTS
emerging on their own ("WARWICK:", "Second Messer:" -- Shakespeare
history-play character names this model was never told about
explicitly, only ever seeing them as characters in the training text),
more consistent verse-like line structure, and noticeably fewer of the
smaller model's run-on garbled tokens -- while still, honestly, not
coherent prose. Reported exactly as observed, the same standard this
capstone's own docstring commits to: a real, if modest, capacity
increase produces a real, if modest, quality increase, and nothing
more should be claimed than that.

## More floats, and weights that stay compressed

The goal of this stretch: run a language model with billions of
parameters on this machine (an M4 Pro, 24 GB), which float32 alone rules
out -- TinyLlama's 1.1B parameters are 4.4 GB, a 7B model 28 GB. Two
pieces of groundwork, then a model runtime on top.

**Ten dtypes, one compute type.** `DType` grew from `float32` to
`float32`, `float16`, `bfloat16`, `float64`, `float8_e4m3`,
`float8_e5m2`, `int8`, `uint8`, `int32`, `int64`. The design decision
that kept this tractable: float32 stays the *only* compute and autograd
dtype. Everything else is a storage format. Every compute op promotes a
low-precision operand with `to(float32)` (itself differentiable), runs
the existing float32 kernel and casts back when the inputs were all
low-precision; float64 and integer arithmetic raise a clear error rather
than silently computing in float32; data-movement ops (`reshape`,
`transpose`, `slice`, `cat`, `index_select`, ...) are byte-generic and
never convert. `data_ptr()` throws on non-float32 tensors, so a kernel
can't be handed the wrong width by accident. `tests/test_dtypes.py`
checks decoding exhaustively -- all 65,536 float16 and bfloat16
bit patterns and all 256 of each fp8 format decode to the right value
(against a reference that shares no code with the converters) -- and
encoding against a brute-force nearest-representable search over
~20-85k samples per format (random values plus ties, boundaries, subnormals),
including ties-to-even, subnormals, saturation (fp8 saturates, float16
and bfloat16 overflow to infinity like IEEE) and NaN. One test bug worth
recording: the first encode reference wrongly saturated float16
overflow; the converter was right and the reference was wrong.

**Packed weights.** `PackedWeight` stores a weight matrix as 16-bit
(`f16`/`bf16`), 8-bit (`q8`) or 4-bit (`q4` uniform, `q4nl` NormalFloat)
codes with one float16 scale per group of 32-256 weights (4.25 bits per
weight at group 64). The point is that it is *used* compressed:
`packed_matmul` never builds a float32 copy of the matrix. Decoding one
token reads every weight once, so it is memory-bandwidth-bound and
reading 4.25 instead of 32 bits per weight raises the ceiling by up to
7x. The 4-bit layout (32 weights in 16 bytes, low nibbles then high
nibbles) lets NEON unpack a block with two vector ops, and the 16-entry
codebook is applied with a table lookup (`vqtbl1q_s8`); NormalFloat only
swaps the table, so it is the same speed as uniform 4-bit and measurably
lower error on bell-shaped weights (the table is the quantiles of a
normal distribution, derived and cross-checked in the tests rather than
copied). A scale search per group tries a few shrunken scales and keeps
the one with the lowest squared error. For prefill (more than one row of
activations) tiles of the matrix are dequantized in parallel and handed to
Accelerate's `sgemm`; `packed_gemm_t` computes the gradient with respect
to the activations, so adapters over a quantized base (QLoRA) are
possible even though they aren't built yet. `tests/test_packed.py`
checks every format against float64 references: error bounds that follow
from the format (one step for the uniform 4-bit grid -- the first
version of that test had the wrong bound, because the signed grid
reaches -8 but only +7), exact round trips of weights built from codes,
all the shape/group/dtype rejections, gradients through the frozen
weight.

**Memory-mapped checkpoints.** `MappedFile` maps a file and hands out
tensors that alias the mapping (zero copy; the mapping lives as long as
any tensor does), and `Storage` learned to wrap external memory.
Quantizing straight out of a bfloat16 mapping means the process never
holds a float32 copy of anything: peak memory while loading a
checkpoint equals the compressed model, measured with the OS's own
`phys_footprint` rather than max-RSS (which counts clean file pages and
looks 5x worse than reality). A bug caught by a test: `from_tensors`
accepted a 10-byte buffer because `Storage::nbytes()` reports the page-
rounded allocation; it now validates against the tensor's logical size.

## A Llama-family runtime, and what it was checked against

On top of that: `python/kansai/llm/`. New differentiable ops --
`silu`, `swiglu` (fused), `rms_norm`, `rope` (rotate-half layout, with a
position offset for decoding), `causal_softmax`, `slice_assign_` (KV-cache
writes) and `token_nll` -- each with a forward checked against the
definition and a backward against central differences, plus the
properties that make them what they are (RMSNorm is invariant to input
scale, RoPE preserves norms, is the identity at position 0, is inverted
by negating sin, and makes q.k depend only on the relative position; a
decode step with a position offset equals that row of the full-sequence
rotation). The model fuses q/k/v into one matrix and gate/up into one
(quantization is per row, so a fused matrix is bit-identical to its
parts), does grouped-query attention by folding each KV group's query
heads into the sequence axis (one batched matmul scores a whole group;
the cache is never replicated), computes logits only for the last
position, and supports Qwen2's qkv biases, tied embeddings, Qwen3's
per-head q/k norms, and Llama-3 rope scaling.

*Verification.* `tests/test_llm_model.py` writes a random bfloat16
checkpoint in real safetensors format, loads it through the whole
pipeline and compares full-sequence logits against an independent
float64 numpy implementation (its own softmax, RoPE, per-head attention
loop) for three architectures: separate head with GQA, Qwen2-style
(biases, tied head, head_dim != hidden/heads), Qwen3-style (q/k norm,
one KV head, rope scaling). The bfloat16 path agrees to ~5e-7 relative;
for the quantized formats the reference is run on the *dequantized*
weights -- the exact function the compressed model should compute --
and agrees to the same ~5e-7, which is what proves the packed kernels
and the fusion are wired right (comparing against the unquantized model
only shows the quantization error, ~1-3% for q8 and 14-30% on these tiny
random models for 4 bits). Incremental decoding through the KV cache,
prefill in uneven chunks, and batching all match the one-shot reference.
Then the real thing, against Hugging Face `transformers` in float32:

- TinyLlama-1.1B-Chat: tokenizer ids identical; bfloat16 logits agree to
  2e-6 relative (2.5e-6 decoding token by token); greedy generations of
  three chat prompts match token for token in `bf16` and `q8`; chat
  template text and ids identical.
- Qwen2.5-1.5B-Instruct (byte-level BPE, qkv biases, tied head): same
  checks, bfloat16 logits within 9e-6 (1.2e-5 token by token); greedy
  generations match in `bf16` and `q8`. The first comparison *looked*
  like a divergence after 5 tokens in both -- it turned out to be the
  reference: Qwen's `generation_config.json` carries a repetition
  penalty of 1.05 that Hugging Face's `generate` applies even with
  `do_sample=False`. Kansai's logits at the diverging position matched
  Hugging Face's to 2e-4; with the penalty disabled in the reference the
  texts are identical.

The tokenizer reads `tokenizer.json` directly (no `tokenizers`,
`sentencepiece` or `regex`): rank-ordered BPE with a heap and linked
list, byte-level and SentencePiece-style (`▁`, byte fallback) variants,
added/special tokens, and the pre-tokenizer regexes -- which use `\p{L}`
and `\p{N}`, unsupported by Python's `re`, so they are translated to
explicit Unicode ranges built from `unicodedata` (a character class
containing a property escape becomes an alternation or a lookahead).
`tests/test_tokenizer.py` pins merge priority, round trips of arbitrary
text, special tokens, byte fallback and streaming detokenization across
split multi-byte characters on hand-built vocabularies.

## Making decode fast

Decoding speed on TinyLlama `q4nl`, measured at each step (tokens/s,
~300 tokens of context unless noted), because several guesses were
wrong:

| Step | tok/s |
|---|---|
| First working version | 44 |
| `softmax(scores + mask)` replaced by a fused causal softmax | prefill 4.7x faster (116 -> 546 tok/s); the generic softmax and broadcast-add had been 80% of prefill |
| int8-activation `sdot` kernels | 58 |
| Spinning thread pool instead of `dispatch_apply` | 106 |
| Fused decode attention (qkv -> context in one kernel) | 146 |
| Attention inner loops (4 keys at a time, register-held V accumulators) | at 1k context: 100 -> 131 |

*The 4-bit kernel was compute-bound, not bandwidth-bound.* Profiling the
first version: every projection ran at ~90 G weights/s regardless of
size, because converting 4-bit codes to float32 and multiplying costs
~30 instructions per 32 weights. Quantizing the activation vector to
int8 per block of 32 turns the inner loop into table-lookup + two `sdot`
(16 multiply-adds each) + one convert: ~2x faster in isolation, with the
rounding of x as the only added error. `tests/test_int8_kernels.py`
checks it two ways: the kernel equals a float64 product with a numpy
re-implementation of the activation rounding (so every integer lane,
block scale and group scale is placed correctly, across formats, group
sizes and row counts that exercise the 4-row blocking and its tail), and
differs from the exact float32 kernel by no more than the provable bound
sum|w|*scale/2. The flag is on for single-vector products only; prefill
keeps float32 activations.

*Then dispatch overhead became the wall.* A 2048x2048 projection took 69 us
through `dispatch_apply` and a decoded token runs ~90 projections. A persistent pool whose workers spin
for 150 us after a job before sleeping (re-entrancy- and
multi-caller-safe: nested or concurrent calls just run inline) took that
projection to 19 us and the whole decode from 58 to 106 tok/s.
Spin time mattered in the other direction too: at 1 ms of spinning,
prefill got slower because the idle workers competed with Accelerate's
own threads for the cores; 150 us fixed it. The pool also sustains
~250-350 G weights/s on mid-size matrices (up to ~190 GB/s, cache-
resident) and ~150 GB/s on matrices larger than the cache, close to what
this CPU can pull from memory.

*Fused attention for short chunks.* `decode_attention` goes from the
fused projection's output to the attention context in two parallel
regions (norm+rotate q and k, write the cache; then softmax(qK^T)V per
head), replacing ~20 small ops per layer. It is used for chunks of up to 8
tokens; longer prefill chunks keep batched matmuls, where Accelerate's
matrix units beat any loop written here. It is checked against a
from-scratch Python loop and the cache contents are verified to be
exactly the new rows with older rows untouched.

## What quantization costs

Perplexity over the first 30,000 characters of tinyshakespeare
(512-token windows; 9,861 / 8,159 scored tokens). An unusual corpus for
these models, so read it as a *relative* measure:

| | TinyLlama-1.1B | Qwen2.5-1.5B |
|---|---|---|
| bfloat16 | 21.896 | 30.539 |
| `q8` (8.25 bits/weight) | 21.908 | 30.553 |
| `q4nl` g64 (4.25 bits) | 22.671 (+3.5%) | 33.348 (+9.2%) |
| `q4` g64 (uniform) | 23.786 (+8.6%) | 35.958 (+17.7%) |
| `q4nl` g32 | 22.381 | 33.635 |
| `q4nl` g128 | 23.115 | 34.111 |
| `q4nl`, first+last 2 layers `q8` | 22.433 | 32.632 |
| `q4nl`, first+last 3 layers `q8` | 22.223 | 32.346 |

8-bit is lossless for practical purposes; NormalFloat 4-bit beats uniform
4-bit by a clear margin on real weights (5-21% lower relative weight
error per matrix, most on heavy-tailed ones -- kurtosis over 100 in some
attention matrices -- and 3.5% vs 8.6% perplexity loss on TinyLlama), and
per byte of extra precision the layers nearest the embedding and head
recover the most. Qwen2.5-1.5B is much
more sensitive than TinyLlama. Which tensor types matter: an experiment
quantizing each of qkv/o/gate_up/down at 8 bits while the rest stayed at 4
showed no single culprit (ppl 32.1-32.9 vs 33.35 all-4-bit), so error is
spread evenly; the cheap fix that works is `edge_layers`. On Qwen the
smaller group (g32) was not better than g64 at model level even though
the per-matrix weight error is lower -- noise at this scale, not a
quantizer defect (per-layer errors were checked and all go the expected
way). Round-to-nearest 4-bit is the floor here; calibration-based methods
(GPTQ/AWQ-style) would do better and are not implemented.

Memory (dirty footprint after a 500-token prompt, KV cache included):
TinyLlama `q4nl` 670 MiB, `q8` 1.1 GiB; Qwen2.5-1.5B `q4nl` 936 MiB, `q8`
1.5 GiB. A saved compressed Qwen2.5-1.5B (1.4 GB file) maps in 5 ms and
generates at a footprint of 127 MiB, because the weights are clean file
pages; the logits are bit-identical to quantizing the original checkpoint
fresh.

*Honest limits.* Only 1.1B and 1.5B models were run for real; larger
Llama-family models use the same code but are untested here. Supported
architectures are Llama/Mistral/Qwen2/Qwen3-shaped SwiGLU decoders
(no Gemma, Phi, MoE, sliding-window attention); `rope_scaling` types other
than default/linear/llama3 raise. The KV cache is float32. Generation is
single-stream. Sampling happens in C++, but the layer loop is Python, so
roughly 1-2 ms/token is interpreter and allocation overhead. No Metal
path for the packed kernels. The int8 activation rounding is on by
default for decode; `core.set_packed_int8_activations(False)` restores the
exact float32-activation kernels.

## GGUF, K-quants and speculative decoding

The next target after compressing models Kansai quantizes itself: run the
models already sitting in `~/.ollama` (Qwen2.5-Coder 7B/14B/32B in Q4_K_M,
Q5_K_M, Q3_K_M), without converting or re-downloading anything, and see
whether speculative decoding makes the big ones faster.

**GGUF reader.** A GGUF is a header of typed metadata (architecture
hyper-parameters, the tokenizer's vocabulary and merges, the chat template),
a tensor table and aligned data. `GGUFFile` memory-maps it and parses only
the header (0.16 s for a 20 GB file). One cheap, strong check of the format
knowledge: the byte size of every tensor, computed from the block sizes
(Q4_K 144, Q5_K 176, Q6_K 210, Q3_K 110 bytes per 256 weights), sums to the
file size exactly, for all four files. GGUF lists dimensions innermost-first;
shapes are reversed to row-major on read.

**K-quants as native packed formats.** `Q3K`/`Q4K`/`Q5K`/`Q6K` joined
`QFormat`, read in their own block layout (scales and minimums packed inside
the block, 6-bit scale unpacking, the split high bits of Q3/Q5/Q6).
`kquant_dequant_row` is the definition; `tests/test_kquant.py` checks it
against a numpy reference written per element (a different formulation than
the C++), then checks the dot-product kernels against the exact product.
The dot kernels quantize the activation to int8 in blocks of 256 with
sixteen per-16 sums (these carry the minimum terms of Q4_K/Q5_K) and
accumulate with SDOT. Verification against the outside world: Kansai vs
llama.cpp through the running Ollama server (`/api/generate` with
`logprobs`) on the 14B `Q5_K_M`: same top token at 40/40 positions,
log-probabilities of the 200 listed candidates within 0.0009 on average
(max 0.0074). Q3_K had no counterpart loaded in Ollama (memory: see below),
so it was cross-checked differently: the Q3_K_M and Q4_K_M files are the same
model, so their dequantized `Q3_K` vs `Q4_K` tensors must be close and are
(cosine 0.986, relative difference 0.17 ≈ Q3's own error; a layout bug would
give ~0), as are `Q5_K` vs `Q6_K` (cosine 0.9992).

*Composite weights.* A layer's q/k/v are often Q4_K, Q4_K, Q6_K: different
formats, so no single fused matrix. `PackedWeight.concat` stacks matrices of
any formats row-wise; each part's kernel writes its slice of one output.
Quantized embeddings (`gather_rows`) never expand the table.

*Llama-architecture files.* llama.cpp stores Llama/Mistral q/k weights with
rows permuted for interleaved-pair RoPE; this runtime uses rotate-half. The
inverse permutation is derived from the two RoPE definitions (new[2i] =
old[i], new[2i+1] = old[i + hd/2]) and applied with `take_rows` on packed
rows. Tested with synthetic llama-style files (including a tied quantized head
and `rope_freqs.weight` frequency factors); not yet with a real llama-
architecture file, because none is on disk — stated, not assumed.

`tests/test_gguf.py` writes real GGUF files from scratch (typed metadata,
tensor table, 32-byte alignment) with mixed K-quants of random valid blocks
and checks the whole path against the float64 numpy model on the
element-wise-dequantized weights: Qwen2-style (biases, quantized embedding)
and Llama-style, plus the embedded tokenizer, truncated/garbage files, and
Ollama manifest resolution.

**Batch-invariant kernels.** The first real-model speculative runs came back
`identical=False`: the greedy output of speculative decoding differed from
plain decoding. Not a logic bug (the unit tests, on random models, were
exact) but floating point: the single-row and multi-row kernels summed the
same numbers in different float orders, ~1e-7 apart, and a real model's
logits have near-ties that such a difference flips. The fix is structural:
every K-quant kernel now computes each 256-block's total in exact integer
arithmetic and then runs one fixed float sequence (an fma per block, in
block order) — single-row SDOT, multi-row SDOT, and the SMMLA kernel all do
the identical float operations, so a row's result is *bit-identical* alone
or in a group of 2–8. `test_kquant.py` asserts byte equality across the
three kernels. After that, every real speculative run is identical to plain
decoding.

**Multi-row kernels.** Verifying k guesses means multiplying k+1 activation
rows against each weight at once. SDOT kernels were generalized to S rows
(decode a weight block once, dot it with each row); then SMMLA (I8MM:
2 weight rows × 2 activation rows × 8 deep per instruction, selected at
run time with a `target("i8mm")` function attribute so the binary still runs
on M1) for Q4_K and Q6_K, with the minimum terms of Q4_K also done as SMMLA
by splitting the 32-sums into `64*hi + lo` int8 halves. Measured, 7B `Q4_K_M`,
one `ffn_gate` matmul (µs, ratio to one row): S=1 190, S=2 226 (1.2×), S=4 324
(1.7×), S=8 530 (2.8×). Honest assessment: instruction count, not bandwidth,
still limits multi-row work (by my count each (row, activation) pair costs
~40 vector instructions per block where memory bandwidth would allow ~30 at
S=4; removing the minimum term alone took 19% off the Q4_K kernel, which is
how the SMMLA minimum trick came about), so a whole-model pass over 4 tokens
costs about 2.1–2.6× of one (7B, measured repeatedly; the spread is real
noise — the machine was sharing memory with a local LLM server and was swapping). The Kansai-format `q8`/`q4`/
`q4nl` weights got an S ≤ 16 int8 kernel as well; before that, decoding even
2–3 tokens (a draft's catch-up, a short chat turn) dequantized the entire
matrix into float32 tiles.

**A thread-pool race, found by the speculative tests.** The first
`test_speculative.py` runs on the new kernels segfaulted about one run in
three, inside `lm_head.matmul`. The cause was in the spinning pool added
earlier for decode speed: a worker that woke late for job g read the job's
function/context/size *before* checking the job generation, so if the main
thread had already posted job g+1 it could pick up g+1's parameters with g's
chunk index and run a chunk that main also ran. Fix: the generation, chunk
count and next index live in one 64-bit word and a worker reads the job
parameters only after successfully claiming a chunk (a claim proves the job
is live, and a live job's parameters can't change). `tests/test_parallel.py`
hammers the pool with 20,000 regions of random sizes plus 6 Python threads
at once, asserting every index runs exactly once; the original crash stopped
(6/6 clean runs). The test passes after the fix; I did not re-create the old
bug to watch it fail.

**Speculative decoding.** `SpeculativeSession`: a draft proposes up to k
tokens; one pass over `[current token] + guesses` returns k+1 logit rows;
greedy keeps the longest prefix the target agrees with plus the target's own
next token, sampling uses the Leviathan/Chen rule (accept w.p. min(1, p/q),
else resample from max(0, p − q) normalized). `tests/test_speculative.py`:
greedy output equals plain decoding for lookup, an always-right oracle, pure
noise, an unrelated draft model and the target drafting for itself at k = 1,
3, 7 (all paths of the roll-back logic, stop tokens inside accepted runs,
length limits mid-draft, prefix reuse on a second turn, repetition penalty);
and for sampling, the joint distribution of the first two tokens over 4,000
trials matches the exact one computed from the target's logits within 0.013
for a one-hot guesser, an unrelated draft model, a 4-bit twin (accepted 3/4
of the time, q ≠ p) — the case that exercises accept, reject and residual.

Adaptive control: calibrate T_S/T_1 on the real model, track the acceptance
rate as an exponentially forgotten estimate, choose k maximizing
`(1 + a + ... + a^k) / (T_{k+1}/T_1 + k * draft_cost)` (k = 0 is plain
decoding), probe occasionally. Against pure noise it drafts 11 guesses where
a fixed k drafts 339.

*What it bought, measured (7B `Q4_K_M`, greedy, medians):* rewriting a
module with type hints, lookup draft: 1.10× (accept 0.74, 1.73 tokens/round);
writing new code: lookup 1.09×, a 1.5B draft 1.00×; explaining code: lookup
0.85×, 1.5B draft 0.54× — but those draft-model runs include the draft's
own prefill of the 630-token prompt (probably a couple of seconds; I did not
time it separately) inside a 128-token generation, so they say more about
short replies than about steady state. Fixed-k runs before
the controller were worse (0.6–0.9×). Why the ceiling is low: with p = 0.8
acceptance and k = 3 a round yields 3.4 tokens but a 4-token pass costs 2.1×,
plus draft time. The lever is the verification cost: at 1.3× it would be ~2×.
Candidate routes: a repacked weight layout for SMMLA (the decode and operand
building around each SMMLA currently outweigh it), SME on the M4, or Metal.

*What I could not test, and an incident.* The 14B and 32B were meant to be the
interesting targets, but another large process keeps an 11.4 GB model
resident on this 24 GB machine. A 14B speculative benchmark here pushed swap
to 9.3 of 10 GB and crawled for 25 minutes before I killed it; that is also
why Q3_K never got a llama.cpp counterpart. The 32B models were never loaded.
The numbers above are 7B-class and below because that is what fits next to that
server.

## Kansai Protocol, Gate 1(b): how sparse can a trained model's activations be, with no retraining?

First experiment of the Kansai Protocol plan (`KANSAI_PROTOCOL.md`). Question: the dense-1T research track
assumes ~100x from activation sparsity; before training anything, how far does a *finished* model tolerate
zeroing the inputs of its projections? Method (re-implemented on Kansai's runtime through a new
`LlamaModel.act_filter` hook, which is a no-op when unset): per (projection, layer) magnitude thresholds
calibrated on 2,048 tokens so a target fraction falls below them; zero those entries at evaluation; compare
perplexity on text not used for calibration (Shakespeare and this repo's DEVLOG). Models: TinyLlama-1.1B,
Qwen2.5-1.5B (bf16), Qwen2.5-Coder-7B (Q4_K_M GGUF, through the Ollama reader).

Uniform sparsity (perplexity ratio): 25 % costs 1-5 %, 40 % costs 6-19 %, 50 % costs 20-59 %, 60 % costs
1.6-3.6x, 70 % 4-41x, and from 80 % the models are destroyed (x24 to x400+); at 90 % the loss is x400 to x14,000.
Per input kind the picture is sharp: the `gate_up` input (58 % of the weights) is the fragile one; the `o` and
`down` inputs tolerate 90 % at x1.2-4.7 and x1.3-1.7. Allocating sparsity per kind ((0.3, 0.6, 0.2, 0.6) for
(qkv, o, gate_up, down)) reads 1.5x fewer weight bytes for +5-14 % perplexity on all three models; asking for
~2.4x costs a factor 2-22.

What it does and does not say. It is a training-free measurement, so it says nothing about whether a model
*trained* for sparsity reaches 90-99 % (that is Gate 1(a), not yet run). It does not reproduce the published
"40-50 % nearly free" result on these models and texts; I list possible reasons in KANSAI_PROTOCOL.md and tested
none. What changes in the plan: the 100x activation factor is unsupported, published trained results suggest
~10x, so the planning case becomes the "Partial" branch (whole stack ~1,900x: 10^9 tokens ~ 6 weeks, 10^10
~ 14 months). The raw per-run numbers are in `experiments/protocol/results/`.

## Kansai Protocol, Gate 1(a): trained activation sparsity fails at two sizes, and the plan changes

Gate 1(a) trained small decoder models from scratch on WikiText-103 with per-token top-k magnitude sparsity on the
input of every projection (masked gradient), against a dense baseline with identical settings and no tuning
(`experiments/protocol/gate1a_*.py`, thresholds frozen in `KANSAI_PROTOCOL.md` before the first run). Results
(validation cross-entropy, gap vs dense): size S (0.8 M body parameters, 3 seeds) 50 % +4.1 %, 90 % +11.2 %,
99 % +24.5 %; size M (4.8 M, one seed) 90 % +12.6 %. The frozen limits were 2 % at 90 % and 5 % at 99 %, and the gap
was not to grow with size; it grew slightly (11.2 % to 12.6 %). That is the Kill clause, so the dense-1T track is
on hold. I stopped the run early at the owner's request: the L runs and M seeds 1-2 never ran and the M 99 %
run was discarded. M is one seed, but the distance from the limit is about ten times the dense seed spread.

What it does not say: the models saw only 30-45 M tokens, the sparse runs were not tuned, SwiGLU has no true zeros,
and the straight-through reference never ran. Candidate follow-ups (ReLU-squared at S, sparsity on the down-projection
input only, four times the tokens) are post-hoc, on hold, and could not turn this into a pass.

The conversation afterwards changed the framing. The goal (a 1T model trained to its limit) cannot be run on this
machine, so `KANSAI_PROTOCOL.md` gained section 8, the *Scaling Case*: three levels of "can train a 1T model",
the 6ND arithmetic for machine classes (a better PC does not change the dense-1T answer; it would train a
compute-optimal dense model of roughly 10-30 B parameters in a year), and six pre-registered pieces of evidence (cost-model
validation, scaling-law fit, hyper-parameter transfer, an out-of-core step, exact resume, sharding invariance).
Section 9 adds a compression track: lossless 80 TB to a few GB is not possible (about 16,000 to 1 against a limit near 8-10
to 1), a zip-bomb ratio needs near-pure repetition, and the lossy answer is the model itself; compression lowers bytes, not
FLOPs, and on this machine compute, not data storage, is the limit. A budgeted streaming decoder and five measurements
(C1-C5) are listed. Nothing in sections 8-9 has been run. A background service of the owner's was paused 12:53-15:20 and is restored.

Later the same day the owner named the data format hyperzip (`.hzip`) and set the MVP: read training data from a `.hzip`,
train on the Protocol's store, run a 1T dense configuration with a scaling case. Written into the document: an
MVP definition in five stages (hyperzip v0, reader to batches with exact resume, train on the Protocol, a 1T dense
forward pass and one gradient step streamed from the SSD, the Scaling Case), a hyperzip format sketch (safe container,
caps that refuse, per-chunk selection metadata, tokens stored as uint16), and a FLOP ledger in section 2. The ledger's
main point is the square-root law: compute-optimal dense size grows as the square root of compute, so even a
combined 50-100x on the dense path moves this machine from about 0.5 B to about 5 B parameters, not to 10^12; only
cutting the active parameters (Track A) reaches a trillion slots. Experiments C6 (hyperzip v0) and C7 (does selection
buy about 2x in effective tokens on WikiText-103?) were added. Still nothing run.

## hyperzip v0: a safe, seekable container for training data (stage 1 of the MVP)

`python/kansai/hzip.py` and `tests/test_hzip.py`. A `.hzip` file is a 72-byte header (magic, version, payload kind,
tokenizer hash, caps, checksum), independently decodable chunks (raw, zlib or xz), and a table with per-chunk checksum and
selection metadata (quality, duplicate-cluster id, difficulty). It is a container, not a new algorithm: the ratio comes
from zlib/xz. What it adds is that reading it is safe and reproducible. Each chunk is decoded with an output limit equal to
its declared size, the caps (total output, expansion ratio, bytes per chunk) are checked at open before anything is
decoded, and the reader may only tighten them; xz additionally has a 256 MiB decoder-memory limit (a hostile xz stream
can request ~1.5 GB, which the first version of the test exposed and I fixed). `batch(step, ...)` is a pure function of
(file, recipe, seed, step) using a splitmix64 shuffle rather than Python's `random`, so a run resumes exactly at any step.

Results: all tests pass, including 2,100 randomly corrupted files (every one refused, none decoded to different data,
none raised another exception, with an unmodified control through the same path), a 32 MiB bomb stored in 5 KB refused at
open, and a table lying about the size refused with bounded memory. On 20 M real WikiText-103 tokens: xz stores them in
19.7 MB (2.03:1 against uint16 tokens, 4.05:1 against the text, 7.89 bits per token) and reads back at 4.7 M tokens/s,
about 140x the trainer's speed. A pointer worth a proper test (C2): the Gate 1(a) validation losses imply the M model
needs ~5.25 bits per token against xz's 7.89, before counting the model's own size. Not done: zstd, a model codec, the
selection scorer (C7), C++ reader. Next is stage 2: training from a `.hzip` must give losses identical to raw arrays.

## hyperzip stage 2: training from a .hzip is bit-identical to training from the raw array

`tests/test_hzip_training.py` trains a small Kansai transformer (embedding, one block, layer norm, linear head; AdamW and
gradient clipping) for 24 steps. Results: two raw-array runs give identical losses; the xz-compressed `.hzip` run gives all
24 losses bit-identical to them; a selection recipe is reproducible and really changes the stream; and a reader thrown
away and reopened at step 12 continues exactly. My first attempt failed the control, and the cause was my own test:
`randn(seed=0)` means "use a random seed" (`seed ? seed : random_device`), so the "identical" runs started from different
weights; with non-zero seeds the runs match. I also checked a larger model (width 256, batch 16, block 64): still
bit-identical across runs, so CPU training here is deterministic at that size. Limits: toy data, CPU only, and the model
and optimizer state stayed in memory across the reader reopen (saving and reloading them is separate work).

While recording this I corrected an error in `KANSAI_PROTOCOL.md`: it said Kansai had no collective communication. It has
`DeviceMesh`/`DTensor` with all-reduce and all-gather for forward and backward, but only across backends sharing one
machine's memory, with no multi-process, multi-machine or network layer.

## C2: a language model as a compressor

Measured the cross-entropy (ideal code length, no arithmetic coder) of three models on text they did not train on, in bits
per byte, against zlib, bzip2 and xz on the same bytes (`experiments/protocol/c2_model_as_compressor.py`, results in
`experiments/protocol/results/c2/`). 72-83 KB of text per cell, 512-token windows. On the WikiText-103 test set: classical
2.6-2.9, S (1.85 M parameters, trained on half the corpus) 1.46, TinyLlama-1.1B 0.92, Qwen2.5-1.5B 0.88. On this repository's
DEVLOG (unseen by every model): classical 2.6-3.0, S 5.07 (worse than bzip2: out of its domain), TinyLlama 1.33, Qwen 1.23.
So a model that knows the text compresses 2-3x better than the classical tools at this size, and a model that does not is
worse than bzip2. Against a large-file xz baseline (about 1.98 bits per byte on 80 MB) the big models' real advantage on
unseen text is about 1.5x. The big models' WikiText numbers are probably inflated by overlap with their training data.
Cost: about 1 KB/s of text on this machine, roughly 100x too slow to feed training, so the model codec stays an optional
reserved id in hyperzip. For the 80 TB question the best case is 6-9 to 1, so about 9-13 TB; my earlier 12-15 to 1 guess
was too optimistic. Memory note: running these 2-3 GB models next to the other large process's 11 GB model pushed swap to
3.9 GB; nothing was killed.

## C7: choosing training data by a reference model's loss does not help here

Pre-registered in `KANSAI_PROTOCOL.md` before any run: score 33,065 WikiText-103 chunks of 4,096 tokens with two
size-S reference models (each scoring the half it had not trained on), drop near-duplicates (394 chunks, 1.2 %; the detector
was validated on a synthetic file first), then train size-S on the lowest-loss 20 % (arm E, selected through hyperzip's
`select` on the stored scores), a random 20 % (R) and a median band (M), three seeds each, 30 M tokens.
Result (validation loss): R 4.1935 +- 0.0356, E 4.2372 +- 0.0230, M 4.2260 +- 0.0222; full corpus at 30 M tokens
4.1759. The primary arm is 1.04 % worse than random against a bar of 5 % better: fail. A random 20 % trains as well as
30 M distinct tokens of the whole corpus. Calibration runs (15 M: 4.5147, 60 M: 3.8884) show a doubling of tokens lowers
the loss by 7-8 %, so my frozen note that a 5 % gain is "about 2x in tokens" was wrong: 5 % is about 1.5x. Not tested:
a quality classifier, hardest-first selection, larger references, noisier corpora; WikiText-103 is curated and nearly
de-duplicated, so there is little for selection to remove. Effect on the plan: the 2-5x selection factor in the FLOP
ledger is unsupported by this experiment, and with Gate 1(a) the two cheapest levers tested so far both failed.

## The slot store: a 10^12-slot parameter space that costs disk only where it was written

`python/kansai/slotstore.py` and `tests/test_slotstore.py`, the reference implementation of the Protocol's lowest layer.
Unwritten slots are a pure function of (master seed, address): a sum of twelve 16-bit uniforms from counter-based
splitmix64 hashes, using only integer arithmetic and exact power-of-two scaling before one float cast, so it is
bit-identical on any IEEE machine and independent of batching (checked against a separate plain-Python version and
statistically). Each slot has fields (weights seeded, Adam moments zero), so optimizer state exists only where a slot was
written. The store is an append-only log of page records with checksums, an atomically published commit length, snapshots
(a snapshot is a committed length) and compaction.

The first version wrote whole 64-slot pages and the test exposed the cost: 60,000 scattered writes into a declared 10^12-slot
space took 737 MB, because 63 of every 64 rows in each page were just seed values. Records now hold only the slots
ever written (12.8 MB for the same content, 58x less). The test then passed: 60 Adam steps (weights and moments, repeated ids in
a batch) are bit-identical to a dense table; restore-from-snapshot and close-and-reopen mid-training reproduce the
uninterrupted run exactly; an uncommitted write and a torn tail are discarded on reopening; corruption inside the committed
log is refused; two identical runs write identical bytes. Not done: concurrency, low-precision slots, a C++ version, any SSD
measurement, and connecting a real model to it (the P1-lite memory-layer runs use a dense table in RAM).

## The memory layer on the slot store: bit-identical to a dense table

`experiments/protocol/p1_store_equiv.py` trains the size-S transformer with a product-key memory layer for 40 steps on
CPU, with the slot table either a NumPy array (twice, as a control) or a `SlotStore` (read for each batch, lazy Adam on
the touched rows, write back, commit every step). First attempt: the dense control was not repeatable run to run, so the
comparison meant nothing; the cause was multi-threaded CPU PyTorch reductions, fixed by `torch.set_num_threads(1)` and
`use_deterministic_algorithms(True)`. Then all 40 losses and the final table are bit-identical between the dense and the
store-backed runs. The cost it exposed: committing every step made the log 35x the live data, since at 4,096 slots every
page is rewritten every step; the Protocol will need hot rows coalesced in RAM, batched flushes and background compaction
(Gate 4 in miniature). Not shown: speed, learning at scale, an SSD.

## Checking the claims made from memory, and the P3 protocol

Searched the literature for every figure the Protocol document had marked "from memory" and for prior art on the flagship
idea (summaries in section 4.1 of `KANSAI_PROTOCOL.md`). Confirmed: memory layers to 128B parameters (ICML 2025), PEER,
Engram (hashed n-gram lookup, January 2026), infini-gram (n-gram suffix arrays over up to 5 trillion tokens, complements neural
LMs), the 8-month halving time of compute needed for a given language-modelling quality (90 % interval 2-22 months), the
NanoGPT speedrun (45 min to about 3 min), and pooled open training (INTELLECT-1, BLOOM). Two findings change how I
word things. First, huge sparse tables on SSD already exist in recommender systems (Baidu's AIBox, about 10 TB on one
node; Persia, 100 trillion parameters), and product-key memory and hashed n-gram memory are published, so any novelty
claim has to rest on the combination: a commodity-machine reference implementation with bit-reproducible lazy seeds, exact
resume, snapshots, a safe data container and pre-registered tests. Second, the best published perplexity-pruning gain is
about 1 %, while I froze a 5 % bar for C7, so C7 was nearly bound to fail; the measured -1 % is consistent with "no effect
at this scale". P3-lite (does free, gradient-less count memory from unseen text help held-out text?) is now frozen; it is
expected to pass because infini-gram shows the effect, so it checks the mechanism here rather than adding novelty. Not run.

## Two new protocols drafted from theory: S1 and L2

S1 tests the idea that the slot values need not be learned or stored at all: freeze the memory layer's value table at its random
initialisation and train only the keys, query and output projection. Theory: random features read through a learned
selector carry capacity. Prediction: loss still falls as slots grow (bar: at least 2 % below both the 1,024-slot run and the
no-memory control, with 2 seeds, 4 sizes). If it holds, the table can be regenerated from the lazy seed on every lookup and
costs no storage; if not, the lazy seed is only an initialiser. L2 fits power laws to the data P1, S1 and P3 produce (slot law,
ingest law, and a check of the Kansai formula's fill dynamics against measured table occupancy), each with a held-out point
and an explicit rule for rejecting the power law. Both are frozen before any code exists; the `--freeze-values` change is
deliberately held back until the P1-lite grid has finished, so a running experiment's script is not touched. Novelty
not checked beyond the searches in section 4.1 (random features, feature hashing and SeedLM are related).

## The fast engine: a hashed n-gram count memory, and the P3-lite pipeline

`python/kansai/countmemory.py` and `tests/test_countmemory.py`. Ingest is counting (no gradient): for context lengths 1-4 a
saturating 16-bit table of (context, next token) counts and a 32-bit table of context totals, addressed by seeded splitmix64
hashes of the token tuple. Tests: counts agree with a dictionary reference on 398 of 400 queries (the two misses are collisions in
the small test tables); block size does not change a single byte; removing a document restores the tables exactly, so
forgetting is exact (until a cell saturates, which is counted); and a memory built from shuffled text predicts nothing while
the real one does, so the effect comes from token order. My first saturation test failed because it repeated a pair 40,000 times,
below the 65,535 ceiling; the test, not the code, was wrong. Wrote the whole P3-lite pipeline (split, core scoring, memory
evaluation with mixing weights fitted on a separate calibration set, analyzer applying the frozen bar, driver) and
smoke-tested the CPU part on synthetic data. Nothing of P3 has been run on WikiText; the GPU is held by the P1 grid.

## P1-lite verdict: a small real effect, and a fail on the frozen bar

All 21 runs finished (control plus slot counts 1,024 to 1,048,576, 3 seeds each). Mean validation loss falls from 4.1752 (no memory)
to 4.0660 at 1M slots (-2.61 %, about three standard errors); the frozen bar asked for 5 % total improvement from 1K to 1M and
no step up by more than 0.25 %. Measured: 2.36 % total, and a +0.56 % step at 262K, so the explicit Fail clause applies (the
frozen text also lists 2-5 % under Partial, a drafting defect I recorded). Seed 0 alone had shown -4.56 % at 1M, which
the other seeds did not support: single runs overstate effects of this size, since seed spread is about 1 % of the loss. The
frozen slot-law fit (L2-a) is not rejected and the held-out 1M point lies inside its 90 % prediction interval, but the exponent
is not identified (bootstrap interval 0.005 to 3.0), so that pass is weak. Consequence: the S1 protocol I wrote just before
this result cannot realistically pass as written (it would need frozen values to capture ~80 % of a 2.6 % gain against a ~1 %
noise floor); I added a review note proposing an amendment and will not run S1 until the owner decides. The learned
memory layer needs a stronger effect first (more tokens, tuned table learning rate, placement), tried as labelled
exploratory runs; P3-lite (count memory from unseen text) is now the more promising test of the fast engine.

## P3-lite: free count memory from unseen text helps held-out text (after four runs)

Question: does memory written without gradients, from 104 M tokens the core never trained on, help held-out WikiText?
Run 1 looked like a 27 % win and was meaningless: the shuffled-text control gained 30 %, tripping the frozen "control >= 1 % means a
bug" rule. A diagnostic showed my untagged hash tables returned phantom counts, so the "probabilities" of all possible next
tokens summed to over a thousand and the mixture was cheating. Added check tags and a pre-registered normalisation audit.
Run 2: plausible numbers (+8.5 %, control 0.00 %), audit failed (3 % of contexts above probability 1). I blamed under-counted
context totals, changed totals to over-count only and declared the sum valid "by construction". Run 3: audit failed again
(2 %). My argument had a hole: a 16-bit tag falsely matches a foreign key with probability 2^-16, harmless for one
lookup per position but multiplied by 8,192 in the audit's vocabulary sweep (about 6 % of contexts expected, 2-3 % seen). Switched
pair tags to 32 bits. Run 4: audit clean (maximum vocabulary sum 1.000, none above 1.001), control 0.00 %, **primary gain 8.49 %,
a pass** (bar 5 %). The counts capture 94 % of the gain from training the core by gradient on all the data, at about
1/12 of the wall-clock and no GPU. The gain rises about 0.058 nats per doubling of ingested text up to 63 M tokens, then
flattens, probably table capacity. Known effect (infini-gram), same-domain text, so it confirms the mechanism and measures
its size; it is not a new result. A test also found a stale-tag bug in exact forgetting, fixed.

## X1: adding the learned memory layer on top of the count memory does not help, and its own gain did not replicate

Frozen before running: train six size-S cores with a product-key memory layer (3 seeds at 1,048,576 and at 65,536 slots) on A only,
mix each with the validated count memory, and ask whether the learned layer adds at least 1 % to core + counts (every seed at least
0.5 %). Result: mean change -0.26 % at 1,048,576 slots (+0.30, +0.09, -1.16 per seed) and -1.28 % at 65,536 slots (all
negative): fail. More important: the same layer trained alone on A gave only +0.06 % over the plain core on average (range
+0.73 % to -0.94 %) and was 0.9-1.8 % worse in every seed at 65,536 slots, against the -2.61 % I reported in P1-lite. The two
setups differ in data (random windows from the whole 135 M-token corpus against windows from a 30 M-token subset, so about a third
repeat); whether that is why is untested. I withdraw the claim that the learned layer helps until it shows a gain in a setup not
chosen after the fact, and shelve S1. The count memory remains the working fast engine. This is a small-scale regime (0.8 M
core parameters, 30 M tokens) and says nothing about memory layers at the scale where the literature reports gains.

## K1: knowledge packs through hyperzip; new domains in seconds, exact removal only without eviction

Added to hyperzip: `write_pack` (a token file whose chunks are documents, chunk i has cluster id i+1), `tokenizer_hash_of`,
`require_tokenizer`; and to the count memory `ingest_hzip` (one chunk at a time, so no context straddles two documents) with a
non-strict removal that reports counts it could not find. Tests: ingest from a pack equals direct ingest, pack X + pack Y equals one
pack of all documents, removing document 2 by re-reading its chunk equals building without it (all byte-identical in an
eviction-free configuration), a pack for another tokenizer and a pack with a flipped byte are refused. At scale (3 GB
Wikipedia memory built from its pack in 137 s, same as from a raw array) a Shakespeare pack lowered held-out Shakespeare loss
39.6 % (the Wikipedia-trained core is worse than uniform there, 9.26 against 9.01). Removing the pack restored the
Wikipedia loss to 3e-6 but not the Shakespeare-side loss (0.0138 off, bar 0.001) and not the tables: the big tables
are lossy, so adding a pack permanently evicts some entries of the older one and many of the new pack's entries never get stored
(the combined memory is worse on Shakespeare than the Shakespeare pack alone). Frozen verdict: fail. Conclusion: exact
add/remove/compose needs a store with no eviction, i.e. the slot store with 62-bit hashed addresses; that is the next build.

## V1: the count memory's gain follows from text statistics, and the flattening was table capacity

Exact coverage (no tables) of the validation set by prefixes of the ingest corpus: pair coverage of order-4 contexts rises
7.2 % -> 13.2 % -> 20.5 % -> 26.2 % -> 30.2 % over 3-100 % of B. A one-parameter law fitted on the three smallest sizes, gain ~ 0.32
points per percent of order-4 pair coverage, predicts the 60 % size within 0.43 points and the 100 % size 1.27 points too high
(measured 8.49 %). Frozen rule: fail (bar 1.0 point). The reading: the data keep supplying new 4-gram pairs, but the lossy
tables kept about 1.3 points less than coverage predicts, so the flattening seen in P3-lite is capacity, not data. An exact store
should recover most of it (estimate 9.8 %). The frozen recipe (sum of coefficients on four regressors, three data points) was
under-determined; I chose the best non-negative subset and recorded it.

## G1: a learned mixing gate gains only 0.2 %

Gate with 8 hidden units seeing memory order, log context total, core entropy and core max probability (nothing that depends on the
true token), trained on the calibration set, against the 20 fixed mixing weights: +0.22 %, +0.19 %, +0.21 % in the three cores
(bar 0.5 % each). Consistent and small; the core's uncertainty adds little over order and count. The hyperzip-built memory
mixes about 0.25 % worse than the single-stream memory of P3-lite (no contexts across 8,192-token chunk boundaries,
different eviction order); comparisons within each experiment use the same memory.

## H2: the pack as a shared dictionary for hyperzip

Ideal code length of the 1.1 MB WikiText-103 validation text: xz 2.318 bits per byte, bzip2 2.223, core alone 1.473, core plus
the count memory built from the Wikipedia pack 1.348 (5.93 : 1). Against a large-file xz (1.98) that is 32 % smaller; the 137 MB that
would have to be shared (the pack as a .hzip plus the core) pays for itself after about 1.7 GB of text. Domain-specific (out of
domain the same core was worse than bzip2) and not a built codec: no arithmetic coder, no cross-machine bit-identity test of the
combined probabilities.

## R1: training the core only on tokens the count memory handles poorly makes things worse

Nine cores, 3 seeds per arm, equal compute; the loss kept the top 50 % of each batch under a score. Core plus counts: all tokens
3.8407, "where the memory is weak" 4.0075 (-4.3 %), the Rho-1 recipe with the memory as reference 4.0744 (-6.1 %), every seed worse.
The memory gives the true token probability 0 at half of all positions, so the "weak" score kept mostly rare tokens and the core
lost ordinary ones; the Rho-1 score kept what the memory already covers. Frozen verdict: fail. Third failed selection lever.

## Knowledge files: hyperzip as the container for what a corpus teaches, not for the corpus

`python/kansai/knowledge.py`, `tests/test_knowledge.py`. A knowledge file is a .hzip holding exact n-gram statistics (contexts of
1-4 tokens seen at least m times, their totals and their K most frequent continuations, counted by 64-bit sorting, nothing
evicted), read through the budgeted reader, refused if written for another tokenizer or corrupted, and able to expand itself
into synthetic text under an explicit token budget (the safe version of the "zip bomb" idea). The frozen primary design
(m=2, K=8) failed badly: 204.7 MB, larger than the corpus's own token pack, and only 2.79 % gain against the count memory's 8.49 %.
Two causes, found with the frozen variants and then confirmed with labelled exploratory ones: the cap of 8 continuations zeroes the
true token at every frequent short context, and rare contexts make worse guesses than shorter, better-informed ones. With every
continuation kept and rare contexts pruned the frontier is: m=10 95 MB and 9.38 % (more than the full memory), m=20 70 MB and 8.73 %,
m=50 47 MB and 7.29 %. Because those settings were chosen on validation results, I froze a confirmatory test on the WikiText-103 test
split, which nothing had touched: the 47 MB file kept 85.1 % of the full memory's gain there (bar 80 %; 84.7-85.3 % per core), the
70 MB file 101.6 %. Pass. A 47 MB file, 8.9x smaller than the 417 MB of text it came from, loaded in 7 s into 0.31 GB, gives 85 % of
what the 3 GB memory gives. It does not reproduce the text and its knowledge is 4-token local; one corpus, same-domain evaluation.

## A loader bug in knowledge files, found by re-reading code; corrected numbers; HZ3

While planning a streaming save I re-read `KnowledgeMemory.load` and saw it summed the per-chunk key deltas across all chunks of an
order; each chunk starts with an absolute key, so every context after the first 1,048,576 of an order got a wrong key and was never
found. The files were fine. Checking every built file confirmed it exactly where an order spans more than one chunk. Fixed (per-chunk
sums), guarded (keys must stay in the 51-bit range) and tested (a file with 37 contexts per chunk must load back identically; the old
loader fails that test). Re-measured from the same files, the story changes: the frozen primary (m=2, K=8) gains 8.91 %, not 2.79 %
(still a fail, on size: 205 MB); more stored contexts help steadily (m=50 7.29 %, m=20 8.73 %, m=10 9.61 %, m=5 10.30 %, m=2 11.09 %), so
my "rare contexts hurt" was the bug talking and is withdrawn; the exact file beats the lossy 3 GB count memory (11.09 % vs 8.49 %).
The confirmed HZ1b files (m=20, m=50) never had a second chunk, re-measured identically, and their pass stands. HZ2's synthetic
arm had been generated from the wrongly loaded file and is being re-run.
HZ3 (unaffected): at fixed m the file grows almost as fast as the corpus (slope 0.975, bar < 0.85: fail), but the share of the
count memory's gain it keeps rises with the corpus (m=50: 39 % -> 59 % -> 86 % over 10 % -> 100 % of B). The on-disk bucketed builder
writes a byte-identical file but peaked at 0.58x the in-RAM memory (bar 0.33x: fail); its buffer and in-RAM output tables set the
peak, so the next step is streaming the output bucket by bucket.

## HZ2: expanding a knowledge file into training text does not teach; it hurts

Re-run after the loader fix (the first synthetic arm used the wrongly loaded file and is kept apart). 32 M tokens of synthetic text
from the primary knowledge file (291 k tokens/s), locally fluent, globally incoherent. Training the size-S core for
60 M tokens, half of every batch from A: A only 3.9315, plus real text 3.9073, plus synthetic text 4.1802; the synthetic arm is
worse than A alone in every seed. Frozen verdict: fail. The safe "zip bomb" works as a mechanism but misleads the network; use
knowledge files at inference (HZ1b), not as training data. Also: one Metal test failed on a timing assertion while HZ2 held the GPU
and passed when re-run on an idle GPU; the full suite otherwise passes (54 files).

## HZ4: ten times more Wikipedia does not make a knowledge file of the same size better

Downloaded (with approval) 8 of 41 English Wikipedia parquet files (2.48 GB, every size checked) and pyarrow; removed every article whose
title is in WikiText-103 (6,465), converted the rest to WikiText's format and tokenized 1,163,024,349 tokens. The 10x build
crashed on hyperzip's 256 MB chunk cap (a 416 MB chunk); chunks are now capped by continuations as well as contexts, in both writers,
tested to produce identical chunks. Result: at a 50 MB file the 10x corpus gives 3.29 %, the 1x corpus 3.94 % (frozen bar: +0.5 points;
fail). A bigger corpus needs a stricter cut to fit the same size, so the budget fills with generic phrases. The total gain keeps rising
when the file may grow (8.29 % at 420 MB from 1.16 B tokens), and relevance beats volume: 47 MB from WikiText's own pool gives 6.69 %.
Leak check clean (0.5 % / 2.1 % against 3.8 % for B). Also cleaned up for the download, with approval: my own 2.35 GB of leftovers
deleted, a 54.6 GB run folder from another project moved to the Trash (the owner emptied it).

## A research ledger

`RESULTS.md` lists every test this project has run (25 so far), the bar each had to clear before it ran, how it ended, the dead
ends not to retry, every claim taken back with the right number beside the wrong one, and what the controls taught. A companion
page (a private claude.ai dashboard, shared only if the owner chooses) draws the same results from the result files: the size-gain
frontier of knowledge files, the ingest curve against the coverage law, the memory-slot experiment, and the searchable ledger.
Its data files are generated by a script from `experiments/protocol/results/`, so no number on it is typed by hand.

## T1: Kansai's own training path, made about 10x faster without changing a single forward bit

Every experiment above was trained in PyTorch because Kansai's training was too slow; measured, it ran at about 1 % of
what this CPU can do (the Shakespeare model: 1.84 s per step, PyTorch 0.110 s). Timing single ops found the causes:
the general broadcast kernel decomposed every element's index with one division per axis (a bias add cost 10x a
same-shape add); softmax, LayerNorm and GELU were chains of those ops; gradients were computed for constants;
`reshape` copied (with a zero fill first); every op zero-filled outputs it then overwrote; a `(..., K) @ (K, N)`
matmul's backward was per-batch products reduced afterwards; and attention's large score matrices were fresh memory
each time, paying a page fault per 16 KB page.

Changed: coalesced, threaded broadcast/reduce/transpose kernels; fused softmax (with scale and mask), LayerNorm,
cross-entropy from integer targets and AdamW (`backend/cpu/src/TrainOps.cpp`, `core/src/TrainOps.cpp`); `reshape` as
a view (the memory planner skips storage flagged as aliased, which a Conv1d Metal test caught when the planner
recycled an input still in use); a parameter's gradient always gets its own buffer (two leaves could share one
before, and in-place clipping would have scaled it twice); one GEMM for `(..., K) @ (K, N)`; batched matmuls in
parallel; a cache for freed large blocks; and a backward profiler (`core.set_backward_profiling`). The forward kernels
do the same float operations in the same order as the compositions they replace (no fused multiply-adds), so forward
results are bit-identical to before, and so is the fused AdamW (it mirrors `axpy_`'s own FMA). A training step gives
the same bits with 1, 3 and 12 threads. `tests/test_train_kernels.py`; all 55 test files pass.

Shakespeare model: 1.843 -> 0.189 s per step (9.8x). The frozen bar (KANSAI_PROTOCOL.md 12.1) asked for PyTorch-CPU
parity within 1.25x on the research-size configs S and M: measured 6.34x and 2.36x, **a fail**. The benchmark
had used the old one-hot cross-entropy (1.0 s of S's 2.9 s step, and 7.7 GB of peak memory), and running PyTorch in the same
process pushed swap from 1.5 to 3.6 GB. T1b re-measures with `cross_entropy_index` and separate processes, under the
same bar frozen before it ran.

T1b (with a cache for freed large blocks, added before the run and logged as an amendment: attention's `q @ k^T`
went from 10.2 to 2.7 ms once its 134 MB output stopped being fresh memory): 1.37x PyTorch-CPU on S, 1.26x on M,
**a partial** (both within 2x, neither within 1.25x). S is 4.9x and M 1.9x faster than at T1. Left on the table:
a fused attention kernel (PyTorch's CPU attention never stores the score matrices) and memory (Kansai peaks at 1.8x
PyTorch's). PyTorch on the GPU is 2.5-3.2x faster than either CPU path; that is T2.

## T3b: training the core through its mixture with a knowledge file is worse, and the design was mine, not the paper's

Two size-S cores were trained on split A with exactly the baseline cores' seeds, initial weights and batches (the
first logged losses match to the digit), but on the loss of the mixture (1 - w) p_core + w p_file with the 46.8 MB
knowledge file and learned per-group weights. Evaluated by HZ1b's unchanged recipe (which first reproduced HZ1b's
numbers exactly), the mixed test loss is 6.14 % and 6.07 % *worse* than mixing a normally trained core afterwards
(frozen bar: 1 % better): a fail. The cores leaned on the file (w about 0.6; alone they score 5.6 against 4.1).
Checking the cited paper afterwards showed the error: "N-gram Is Back" combines the models in log space,
softmax(logits + alpha log p_ngram), and reports that the probability-space combination is far worse than the neural
model alone. So T3b tested the variant the paper argues against. Recorded as a correction and a process lesson (read
the method section before freezing). T3b' is the paper's method with the knowledge file's full back-off
distribution computed on the GPU (checked against `KnowledgeMemory.features` to 2e-6), frozen before it runs.

T3a (Muon against AdamW with 80 % of the steps, both swept, two sizes, two seeds) is running.

## A kernel that gives the same bits on any chip, and MX1's verdict

The owner asked to start on the fast kernel: the open question from Track VC was whether two different Macs give the same bits, because Accelerate and MPS pick their own order of arithmetic.

**The definition.** `kansai.use_fixed_order()` makes every matrix product a chain of fused multiply-adds over k in increasing order, starting from zero. IEEE 754 rounds each fma once, so that chain has one correct answer on any chip. The kernels may vectorize across outputs and split the work any way they like, but never reorder inside one output. A block of k left for later resumes from the float32 value it stopped at.
- **NEON** (`backend/cpu/src/FixedGemm.cpp`): BLIS-style packing, 8 × 12 tiles in registers, about 110 GFLOP/s on one core (80 % of its peak), 700–950 on 8–12 threads.
- **SME** (`FixedGemmSme.cpp`, the M4's matrix unit): its outer-product instruction rounds each multiply-add once, the same chain. 32 × 32 tiles in ZA. About 1,250 GFLOP/s on one thread; 1,100–3,150 on 12, against Accelerate's 1,800–3,200. It's built into one file with `+sme` and called only when the chip reports SME, so the same binary still runs on an M1, on NEON.
- **Checked:** 144 products (every layout, tile edges, k blocks, subnormals, signed zeros) equal a scalar `std::fma` loop bit for bit on both kernels. The whole suite of 74 tests passes, both normally and with fixed order forced on everywhere, and the Linux-style portable build (which now always uses it) passes too.
- **VC1's bar A for the new mode: PASS.** 64 training steps are identical at all 65 states twice, on 12 against 1 thread, and on SME against NEON.
- **A surprise:** this Mac's normal Accelerate mode gave the same 65 hashes. On the M4, Accelerate evidently also adds up k in order on its matrix unit. Nothing promises that on an M1 or a later macOS; the fixed mode guarantees it. A sweep of 2,048 product shapes (M and N from 1 to 512, K from 1 to 1,000) found the same: Accelerate equals the fixed chain bit for bit on every product with at least 4,096 outputs, and differs on 436 of the smaller ones, so small products evidently take another path.
- **Cost, development timing only:** 0.28 s a step on SME and 0.49 s on NEON, against 0.25 s normal: 1.13× and 1.97×. VC2's bar is 1.6×; its judged measurement is queued at the end of the queue, alone on the machine.
- **Getting there:** the first version ran at 2.15×. A shape log of one step showed the culprits. The weight gradients (k = 4,096) had too few parallel tasks and packed serially, and the 128 small attention products per layer cost more in packing than in arithmetic. Smaller tasks and parallel packing gave about 10 %; SME gave the rest.
- **Not done:** exp, log, tanh and erf still come from the system's maths library, the same on two Macs with the same macOS but not promised across versions or on Linux. Linux on Arm runs NEON, since SME is only detected through Apple's report so far. x86 is exact but slow without `-mfma`. The main build can't be rebuilt while the queue runs, so the mode lives in `~/KansaiData/vc_fixed` until then.

**Making NEON faster for M1–M3 (2026-11-04, after the frozen build).** Those chips have no SME, so the fixed mode there runs on NEON, the vector unit in every core.
- **Changes:** each operand is now packed once for all of k, and each thread takes its own tiles through every k block without waiting for the others. Packing uses 4 × 4 NEON transposes instead of one float at a time, and loads are paired.
- **Gains:**
  - The products that were losing time to copying got faster. Small attention products on one thread went from 71 to 91 GFLOP/s, and on SME from 156 to about 400.
  - In alternating runs, a whole NEON step was about 5 % faster (0.54 s against 0.57 s), and an SME step about 5 % too.
  - The new kernel gives the same 65 VC1 hashes as the frozen one, as it must.
- **Tried and dropped:** reading a panel in place when the matrix is already laid out as one (no gain, and twice as slow on a 32 KB stride), padding panels against cache-set aliasing (no change), and 2 to 8 tasks per thread (no change). Leaving out the efficiency cores (8 threads, not 12) made no difference either.
- **The ceiling:** a NEON core runs this kernel at 85–92 % of its peak, alone or on all 8 performance cores. A step costs 2× because Accelerate uses the chip's matrix unit, and a matrix unit does several times more multiply-adds per cycle. On an M1–M3 that unit (AMX) is undocumented and only Accelerate uses it. So the gap there is hardware, not code, and it widens for larger models, where products are a larger share of the step.
- **Two ways around it:**
  - If M1–M3's Accelerate also adds up k in order, as the M4's evidently does for this model, the normal mode is exact there at no cost. A second Mac answers this in VC1 bar B.
  - Every Mac's GPU has far more arithmetic than its CPU, so a fixed-order Metal kernel could do the same. Every other GPU op would then also have to be fixed, which is a project of its own.
- The frozen package `~/KansaiData/vc_fixed`, which VC1 and VC2 judge, keeps the first version.

**VC1's bar A complete, and VC2: PASS (2026-11-04).** The portable build's runs ended Track VC's long run. Twice and on 1 against 12 threads, they agreed at all 65 states, so all 8 pairs of bar A hold. Portable doesn't equal the other CPU modes after the first step. Its loops were frozen before the fixed kernels existed, and that's allowed. VC2, alone on the machine, timed the fixed mode at **1.11× a normal step** (0.2245 s against 0.2024 s), under the 1.6× bar. NEON forced was 1.99×, the portable build 352×. Bar B, across Macs, is now the one open question of VC1 and needs a second Mac.
- **DL1's reruns:** seed 3 finished alone at 5.027, so DL1 fails on all 4 seeds, a mean of 5.030 against 3.955. The data-parallel arm stopped at step 0 in every seed again, though nothing else of mine was running. In the first run it had also stopped at step 0, so I was wrong to blame it all on my side work. A batch of 64 in one pass doesn't fit beside the other large process under the swap guard. It runs unchanged once that process is paused.
- **VC4 seed 2 stopped** at 10.3 GB of swap, during its third arm. It was running beside VC1's portable runs and started with 5.5 GB already in swap. Seeds 2 and 3 rerun unchanged, alone, after DL1's reruns.
- **VC4: FAIL, both arms.** Modules that never talk lost to one model at the same compute.
  - Branched (a shared start, then 4 copies each on its own cluster) was 5.1 % worse than Dense: 4.130 against 3.928, and no seed below.
  - Separate (4 modules from scratch) was 18.4 % worse.
  - The modules did specialize, at 3.96–4.28 on their own cluster's text against 4.96 on the others'. But the smallest got only 501 steps of its own, and at 6.9 M parameters one model has room for all four clusters.
  - With DL1 failing too, neither way of training on many machines without a fast network works at this size yet. Both are untested at a size where one model runs out of room, which is where Branch-Train-Merge reports its gains.
- **DL1's data-parallel arm, with the other large process paused:** 3.999 over 4 seeds, only 1.1 % above one machine. A batch of 64 barely costs anything, so DiLoCo's 27 % is the price of syncing every 100 steps as set up here. That narrows the open causes to the outer step's settings, starting from scratch, or a bug in `kansai.diloco`. The arm wired about 18 GB at its peak, which is why it never fit beside the other process.
- **The field, checked again (two searches and one paper):**
  - Gensyn's Open-1B (September 2026) is a 1.6 B model trained on 48 H100s with their reproducible operators, RepOps. They call it "the first fully auditable open source LLM". Its arithmetic is unfused multiply-adds with subnormals flushed to zero. It runs 5–7× slower than stock PyTorch, and the paper calls RepOps proprietary. It claims the same bits on NVIDIA, x86, Arm and Apple GPUs but reports no match between two kinds of hardware.
  - Microsoft's RepDL (October 2025) is a research library for the same thing.
  - So exact training isn't new, and Kansai shouldn't say "first". What it can claim, once bar B holds: exactness *measured* across chips at about 1.1×, with fused multiply-adds and subnormals kept, and open code.

**The fixed-order GPU kernel (2026-11-04).** The owner asked to start on it. Every Mac's GPU has more arithmetic than its CPU, which matters most on M1–M3, where the CPU's fixed mode can only use NEON.
- **`fixed_gemm` in `backend/metal/src/TrainKernels.mm`:** a 64 × 64 tile per threadgroup and 4 × 4 outputs per thread, with a 128 × 128 version holding 8 × 8 outputs per thread for larger products. Each output is `fma` over k in order from zero, and steps past K are never taken. Padding a partial block with zeros could turn a −0 into +0, so the loop stops instead. With `fixed_order` on, every GPU product (`gpu_gemm` in `core/src/Compute.cpp`) uses it.
- **Exact:** forward products and both backward layouts (through autograd), plus batched ones, equal the CPU's scalar `std::fma` chain bit for bit: 60 of 60 in development and 36 plus a batched one in `tests/test_fixed_order.py`, subnormals and signed zeros included. So Metal's `fma` rounds once, like the CPU's, and keeps subnormals.
- **Speed:** 2.0–2.4 TFLOP/s against MPS's 4.0–5.3, with DL1 sharing the GPU. A whole MX1 step on the GPU took 0.21 s against MPS's 0.12 s (1.78×), already faster than the CPU's SME fixed step (0.28 s). The first version ran at 1.2 TFLOP/s; 8 × 8 outputs per thread nearly doubled it once the accumulators were float4s (as scalar arrays they spilled and it ran at 0.4), and loading 4 floats at a time changed little.
- **Not yet the CPU's step:** a GPU training run repeats bit for bit, but differs from the CPU's from the first step. Softmax, LayerNorm, GELU, cross-entropy and Adam on the GPU sum in a different order and use the GPU's own exp and erf. So the next stage is Kansai's own exp, log, tanh and erf, built from fma's on both CPU and GPU, plus reductions in one fixed order on both. That would also remove the macOS maths-library caveat.
- **A finding:** Apple doesn't document how the GPU's 8 × 8 matrix unit (`simdgroup_multiply_accumulate`) rounds. On this M4 Pro, run over k blocks in order, it gave exactly the fma chain on 200 of 200 test products, K from 8 to 256, extreme values included. A kernel built on it ran at only about 600 GFLOP/s in three attempts, so it isn't used. The check stays as a diagnostic (`core.gpu_matrix_unit_matches_fixed_chain()`) and VC1 records it on every Mac. If M1–M3 match too, a tuned kernel on the unit could be exact at MPS's speed.

**KD1: FAIL.** A student learning from D5-M's distillation pack at half the steps reached 4.287, against plain training's 4.187 at all the steps; no seed got there. It breaks even at 0.60 of the steps, so a good pack saves about 1.67× of a student's training, not 2×. It's still 0.28 nats better at equal steps.

**R2 (Kimi K2), run 1: stopped after 19 minutes, no verdict.** K2's own file reads at 0.627 GB/s from the SSD, and a token needs 7.79 GB of experts, so about 12.4 s of reading per token with no cache hits. The stop came from llama.cpp, the reference. Its loader repacks weights into its own CPU layout, copying them into ordinary memory, about 330 GB for K2's file. Swap reached 27 GB and the frozen stop rule ended the run, before llama.cpp produced a token. It never showed on R2a–R2g's 12–16 GB files. The fix is llama.cpp's own `--no-repack`, plus `--cache-ram 0`, frozen as an amendment before any rerun. A rerun needs the other large process paused again for 4–5 hours, so it waits for the owner's go-ahead.

**DL1: FAIL, and a mistake of mine.** Four simulated machines syncing every 100 steps (DiLoCo) reached a validation loss of 5.03 against one machine's 3.955: 27 % worse, where the bar allowed 2 %. Syncing every 500 steps barely learned (8.26 and 7.40, near a uniform guess's 9.01). Five of the 10 runs (seed 3, and the whole data-parallel arm) were stopped by the run's own swap guard. I caused that, by running the test suite, fingerprints and GPU benchmarks alongside it while the other large process and an emulator were up. They rerun unchanged at the end of the queue. The data-parallel arm is what tells whether the gap comes from the 4× larger batch or from syncing rarely, so the cause stays open until then. Track O's plan for a community run rests on this gate and can't go ahead as written.

**hyperzip, more useful (2026-11-04).** The owner asked to make hyperzip more useful. Its own list of gaps, and the fact that the command line could pack a file but not unpack it, set the order. A helper agent built these, and I reviewed the code and reran its tests.
- `unpack`, `cat` and `ls`. A refused unpack leaves no file.
- Parallel packing on threads, since zlib and xz release Python's lock, so there's nothing to pickle. The file is byte-identical for any number of workers. xz on 16.8 MB went from 5.5 s to 1.15 s on 8 workers.
- `merge` copies stored chunks after checking them, and keeps the tighter caps.
- `pack-text` takes a folder of .txt files or a .jsonl file.
- `HzipDataset` reads shards as one, with the same batches as a single file, and slices by position.
- `digest` is a SHA-256 of the content alone. Codec, merging and sharding don't change it, so with a recipe and seed it fixes exactly which tokens a model saw. That's the data half of VC5's "proof of what a model learned from".
- No format change. One web search found no other HyperZip or `.hzip`.

**LP1: FAIL.** Rounding every training product's inputs to 8 bits per row diverged once the backward products were rounded too, ending at a validation loss of 17.7 against float32's 4.0. Rounding the forward pass alone cost 2.1 %, twice the bar. So int8's speed for running models doesn't carry over to training as built.

**MX1: PARTIAL.** A plain mixture of experts did not beat dense by 1 % at 30 M tokens (moe64 0.33 % better, on 3 of 4 seeds). A shared expert with small experts was 1.29 % better at 0.84× the math. At 120 M tokens moe64 was 4.1 % better on both seeds, so the experts were short of data at 30 M.

## Kimi K2 on this laptop: R2's run 2

**R2: FAIL, on speed alone (2026-11-04, 10:27–13:32).** The owner paused the other large process, and the rerun went through with llama.cpp's `--no-repack` amendment. llama.cpp loaded K2 in 12.5 minutes instead of copying it into memory, and swap stayed under the stop rule the whole way.
- **Accuracy: all three bars met.** Kansai's normal mode is 0.0013 from llama.cpp in mean KL over 192 positions. Against a float64 model computed from the file, at 48 positions, it's 0.0016, with the same top token at every one. llama.cpp itself is 0.0016 from float64. Exact mode is 3.2e-12 from float64, which is float64's own rounding.
- **Speed: the bar missed.** Prompt 0 calibrates: 9.9 s a token, of which 8.6 s is reading experts. Prompts 1 and 2 took 12.86 s against the 9.36 s the cost model predicts from that, 37 % slower where the bar allowed 30 %. Reading took about what the model says. The rest of the step went from 1.4 s to 3.2–3.8 s, in spikes up to 13 s. My guess, untested: K2's always-read tensors (8.5 GB) and 8 cached experts per layer (7.8 GB) don't both fit beside everything else, so macOS drops pages that fault back in from the drive one at a time. Spotlight was also indexing the drive in those minutes.
- **Reported:** llama.cpp ran at 0.077–0.081 tokens/s, so Kansai is about as fast, faster on the calibration prompt. Greedy text agreed with llama.cpp on none of the 3 prompts in normal mode and on 2 of 3 in exact mode, over 16 positions. The published config's YaRN betas give 0.8807 nats on held-out Wikipedia against the file's 0.8838.
- **What I take from it:** a 1 T model runs here, from a USB drive, and gives the right numbers. It doesn't meet the bar I set for it, and at 0.08 tokens/s it's a demonstration, not something to use. The owner asked to make it faster; the plan is R2h's diagnostics, then a before-and-after test frozen as R2i.

**Making K2 faster: R2h measured, R2i FAIL (2026-11-04).** `WeightStream` gained four options, all off by default and all bit-identical to no stream in `tests/test_stream_overlap.py`:
- `pin()` locks the always-read tensors in RAM.
- `overlap` lets a layer run its shared expert and resident experts while its reads land. The outputs are still summed in the router's order, which keeps the bits.
- `ahead` guesses the next layer's experts with its router, one layer early.
- `piece` splits reads.

R2h then measured where the time goes:
- **The drive is the wall.** Every combination of threads, read size and waiting read at 0.61–0.64 GB/s.
- **R2's slow spikes mostly didn't come back.** Rerunning its step 3 gave 10.37 s a token and a normal compute time, so R2's 37 % miss came mostly from something outside the code.
- **The cache can't grow, and hot experts don't pay.** Bigger caches would help but don't fit in 24 GB. Expert use is too even for a hot set on the internal disk: 30 GB of them would serve 12 % of reads.
- **The next layer's router names 77 % of its experts a layer early.**

R2i put all of it together, against R2's settings in the same window:
- **The output stayed bit-identical, and the speed didn't move:** 10.43 s against 10.50 s, 1.007× where the bar was 1.10×.
- **Read-ahead did what it was built for,** pre-reading 71 % of what tokens needed and halving the time spent waiting on reads. But the drive was already reading almost the whole token, so starting a read earlier doesn't make it finish earlier. The time showed up elsewhere in the step, and I haven't pinned down exactly where.
- **The prompts ran 15–19 % faster.** A long chunk has enough compute to hide reads behind.

My earlier "1.5–2×" to the owner was wrong. I made it before measuring the drive. On this laptop, K2's decode speed is set by bytes per token over 0.62 GB/s, and only fewer bytes (more RAM, a better cache policy at 12 slots for about 10 %) or a faster drive can change it.

**Pooled experts (2026-11-04).** If one drive caps K2, more drives are the way past it: several machines, each streaming its share of the experts from its own disk, adding up their read speeds and their caches. `kansai.llm.pool` does the plumbing.
- **How it works:** a layer sends the experts it doesn't own to another Kansai process, with the layer's input and the rows that picked each one. It computes its own experts while it waits, and then sums every expert's output in the router's order, as before.
- **Same bits:** because nothing about the arithmetic changes, the output is the same to the bit. `tests/test_pool.py` shows that on the tiny K2 fixture: two servers with a third of the experts each, prompts and decoding, both activation modes, with or without a `WeightStream` on either side.
- **Plain data only:** only numbers cross the socket, never pickle or code, and a server drops a malformed request and serves the next client.
- **Smaller caches allowed:** `WeightStream` now accepts fewer slots than a token needs, since the rest can be computed elsewhere.
- **PX1 is frozen:** the same check on the real 1 T model, with half the experts in a second process on this Mac. It waits for a window with the other large process paused. It can't show speed, since both processes would share one drive. That needs a second Mac, as VC1's bar B does.
- **What I found already done (one round of searches):** experts split across Mac Studios in RAM, RAM pooled across Macs, and single-Mac SSD streaming. I didn't find per-machine SSD streaming with output identical to one machine's, or bit-exact checks of each machine's work.

**PX1: PASS (2026-11-04, 16:47–18:02).** The owner paused the other large process for 72 hours, from 16:46. With every odd-numbered expert of K2 computed in a second process, all 192 positions came out bit-identical to R2's run 2. So pooling keeps every bit of a 1 T model's output.
- **It ran at 22 s a token,** twice as slow as one process, while the prompts took the same time.
- **The diagnostic narrowed it down without finding the mechanism.** The client re-reads from disk about everything it touches each token, about 7.7 GB, with two thirds of memory free. It isn't the cache size, mapping the file twice, or the server's evictions. A loaded server that's sent no work already raises the client's faults threefold.
- **My best guess, untested:** it comes from two processes sharing one page cache on one machine, which machines on a network wouldn't.

**R2j: FAIL (18:48–20:18).** A 12-slot LFU cache hit 0.401 of experts, exactly what R2h's replay projected, and cut the time waited on reads from 8.6 s to 2.0 s a token. It still ran slower: 13.52 s against 11.50, 0.85×. macOS dropped the extra cached pages (171,000 major faults a token against 66,000) while reporting 69 % of memory free, so the hits were paid for again in small reads during the computation. That's the same limit PX1 ran into. On this Mac the page cache holds about one process's 8 slots plus the always-read tensors and no more. A bigger cache would need memory the OS can't take back, locked or owned by Kansai, within macOS's 19.6 GB wiring limit, for at most about 10 %. Today's speed work leaves K2 at the drive's limit on this machine: about 10–11 s a token.

## Quantized files anyone can rebuild, and receipts for a 1 T model's answer

**Q1: PASS (2026-11-04, 21:49–22:56).** The owner picked this from a list of things I couldn't find done.
- **The quantizer:** Kansai had no K-quant quantizer, only the readers. `backend/cpu/src/KQuantize.cpp` ports ggml's reference algorithm (`make_qkx2_quants`, `make_qx_quants`, Q4_K, Q5_K, Q6_K, Q8_0), built with `-ffp-contract=off` and software float16 conversion, so every operation is rounded on its own as written.
- **The input:** Ollama ships llama-quantize as a universal binary, so this Mac could run llama.cpp's quantizer as arm64 and, under Rosetta 2, as x86_64, on the same F16 file. Qwen3-30B-A3B, converted once by llama.cpp from its Q2_K_XL file (61 GB), was the common input.
- **The result:**
  - llama.cpp's two builds disagree in 470,886 of 119 million Q4_K blocks (0.39 %). Its arm64 build fuses a × b + c, and its x86 baseline build can't.
  - Kansai's quantizer gives one digest whatever runs it: 12 or 3 threads, arm64 at -O0, x86_64 at -O3. Its bytes equal llama.cpp's x86 output on every one of the 119 million blocks.
  - A control build with fused multiply-add allowed changed every K-quant hash on three sample tensors and no Q8_0 one, which pins down the cause.
- **What it's for:** a hub could ship one float model and the recipe, and anyone could rebuild the exact quantized file and check its hash, on a Mac or a Linux box.
- **Not yet covered:** importance-matrix quants (most published ones), Q2_K and Q3_K, a native x86 CPU.
- **Correction (2026-11-05): this wasn't undone.** ggufpacker (July 2026) already re-derives published GGUF quants from their source and checks the bytes, importance-matrix ones included, and its author's llama.cpp patch (PR #25353) applies the same `-ffp-contract=off` fix to llama.cpp itself, with identical K-quants reported on x86, arm64 and MSVC. The protocol credited that author with the cause, but my list to the owner called the whole idea undone. What Q1 adds is narrower: an independent port that gives llama.cpp's x86 bytes from an unpatched arm64 Mac, on a whole 30 B model.

**Receipts (built, VR1 frozen).** `kansai.llm.receipt` records, while a model runs, hashes of every layer's output, its cache rows and, in a mixture-of-experts layer, the experts' input, the router's picks and each expert's output, with a witness holding the states those hashes cover.
- **Checking:** because the bits repeat, anyone with the file can recompute one step of one call (`check_layer`) or one expert (`check_expert`, 16 MB of Kimi K2) and compare.
- **Disputes:** two receipts narrow by binary search to the first step and part they differ on, and a referee recomputes only that.
- **Groundwork in the model:** the model's layer loop became `_layer`, plus `forward_layer` for one layer alone, which keeps every bit (the fixture's decode digest is unchanged).
- **On the tiny K2 fixture,** in both activation modes:
  - every step and expert of an honest run checks out;
  - a forged witness is refused;
  - an expert's output nudged by one part in a million, a swapped router pick and a nudged cache row are each found at the exact call, layer and part, with the referee siding with the honest run.

**A finding that shaped the prompt cache:** Kansai isn't batch-invariant. Prefilling 12 ids in one call and decoding them one at a time wrote different cache rows at every position, so a row computed alone and in a batch don't share bits. The shared prompt cache (`kansai.llm.prompt_cache`, PC1 frozen) therefore addresses a cache by the receipt of a one-call prefill.
- Two publishers agree on that address.
- Decoding on from a loaded cache is bit-identical to prefilling it yourself.
- Rows changed after export are refused.
- A cache of a different document passed off under the original's ids is caught by its address and by layer 0. Later layers don't catch it, and that limit is written into the test.

**VR1: PASS (22:56–23:14).** Receipts on Kimi K2: prompt 0 and 16 tokens recorded, with the logits bit-identical to R2's, so recording costs no bit and, at 10.3 s a token, no time either.
- **Spot checks:** a referee in a fresh process, every expert evicted, checked 24 random steps (median 0.36 s each, 1.5 s at most for the prompt's layers) and 24 random experts (0.028 s each, the time to read 16 MB), and all reproduced their hashes.
- **Cheats:** three cheating workers each changed one thing at a place fixed in advance: an expert's output by one part in a million, the router's last pick, the latent key/value projection. Each dispute narrowed to the exact call, layer and part (`expert 61`, `picks`, `k`), and the referee recomputed only that part and sided with the honest receipt, in 0.03 to 0.40 s.
- **Size:** the receipt is 1.2 MB for 17 calls.
- **Caveat:** all of this is on one Mac. Another machine's check holds only where its kernels give the same bits.

**PC1: PASS (23:15–23:59).** Kimi K2's prompt cache for 512 tokens of held-out Wikipedia:
- **Content address:** two publishers, at 12 and 3 threads in separate cold processes, got the same address.
- **Reuse:** a third process loaded the 136 MB cache in 0.5 s, instead of 12 minutes of prefill, and decoding on from it gave logits bit-identical to a publisher's own.
- **Tampering:** a copy with one value changed was refused.
- **Checks:** recomputing four layers of the prompt (3–14 s each) matched.
- **A forgery** (one token of the text changed, published under the original ids) had a different address and failed layer 0. Its later layers passed, as predicted: they're consistent with the forged text. So the cheap defences are layer 0 and a second publisher's address.
- **My crash:** the consumer step first crashed on a hard link the external drive's filesystem doesn't support. I changed it to a copy and reran only that step.

**UL1: FAIL, on the bar I set for the tolerance verifier (00:02).** The question was whether a proof of unlearning can be forged when training replays bit for bit.
- **Setup:** a small model trained 512 steps on 2,047 windows with a batch schedule fixed by the seed, the step and the dataset's hash. The honest model is retrained without the 16 forgotten windows. The forgeries claim that schedule, but mix the forgotten windows back in at strength α wherever the full dataset's schedule would have shown them.
- **The forgery is real:** at full strength it kept their influence, 0.415 nats lower loss on them, as much as the original had.
- **Kansai's exact verifier** rejected every forged segment at every strength down to α = 10⁻⁵.
- **The tolerance verifier,** with ε set to what this Mac's own CPU and GPU disagree on, caught the strong forgeries. At α ≤ 10⁻⁴ it let through 9–72 % of forged segments, so a few spot checks would usually pass a forgery, though it never let through all of them.
- **Why it's a FAIL:** I had required that for a leak; the data shows a partial one, and the bar stays.
- **My bug, caught earlier:** in the smoke test before freezing, every run started from the end of the one before, which made a GPU step look as if it changed later CPU runs. Fixed before the freeze.

**EA1: PARTIAL (00:02–00:13).** For three tokens of Kimi K2's answer, each of the 8 experts picked at each of the 60 MoE layers was knocked out in turn, and the token recomputed from that layer on: 1,440 runs at 0.43 s each.
- **Exactness:** the controls, with nothing knocked out, gave the receipt's logits bit for bit, so every difference is the knockout's own.
- **The hypothesis failed:** I'd bet on a token resting on a few experts, and it doesn't. The top 10 carried only 9–15 % of the summed effect.
- **What the knockouts showed:**
  - None of the 1,440 changed the top token.
  - Every one changed the log-probability.
  - Many made the token more likely.
  - The effect is spread across early, middle and late layers alike.
- **What it means:** at this scale, an answer isn't held by a handful of experts. That's useful to know before reading anything into one expert's name.

**TZ1: PASS (00:13–00:14).** 2,048 characters of WikiText-103, coded one token at a time with Qwen3-30B-A3B's probabilities and an exact integer arithmetic coder, took 190 bytes: 0.74 bits per character, against xz -9e's 3.72, gzip's 3.46 and bzip2's 3.57. A fresh process decoded them to the identical text in 24 s.
- **Not new:** coding text with a language model is known (ts_zip, LLMZip).
- **What Kansai adds:** it works as written because the bits repeat. On the fixture, coding from a one-call prefill instead couldn't be decoded, the batch-invariance finding at work.
- **Untested:** decoding on another machine needs VC1's bar B.

## Proof of first sample, batch invariance, and what the owner asked for next (2026-11-05)

The owner asked for all the items from my last list, a fine-tune that runs automatically, and anything else that could change how models are trained. My answer to the last: version control for training, where a step's state is named by what made it, so runs share steps, check what they fetch, bisect and undo. I found branching from snapshots (Akka), deterministic replay (DETrain) and world-size-invariant training (det-train) done, but not steps shared between runs and people with a replay check.

- **Bar B kit (VC1):** GitHub's `macos-15` runner is an M1 with no SME, so it can be the second Mac.
  - `experiments/protocol/vc1b_kit.tar.gz` holds the frozen packages, the scripts and the token file. `.github/workflows/vc1b.yml` runs it there and compares every state's hash with this Mac's.
  - This Mac's reference, run from the kit, reproduces bar A's hashes for fixed, fixed-neon and gpu-fixed.
  - It needs the owner to push and start it by hand.
- **Prior art, corrected:** ggufpacker (July) already rebuilds GGUF quants and checks their bytes, and its author's llama.cpp patch applies the same `-ffp-contract=off` fix. I had called Q1 undone. RESULTS now has a correction row. opML (2024) is now credited in VR1's prior art.

**PS1: PASS (09:10–09:59).** `kansai.llm.firstsample`:
- **The rule:** the seed is the SHA-256 of the model's id, the settings and the prompt, and each step's random number is the SHA-256 of the seed and the step. So a prompt has one answer.
- **Checking:** a proof is that answer with a receipt that includes each call's logits. Every draw checks from the logits alone, in 0.01 s for all 16. A call's logits or a layer check with the model in under 0.2 s.
- **What was caught:** four answers drawn with other seeds, at their first differing token (0, 2, 2, 0); a forced token at step 9; logits made up at call 5, which pass the draw check and fail the logits check there and only there.
- **Not covered:** prompt shopping, and another machine.
- **My error, first attempt void:** I edited `model.py` for batch invariance while the queue ran. The second proof's process loaded the edited file and stopped on a function the running build didn't have. Lesson: a queue's later steps load the source as it is when they start, so nothing a queued step imports may change until the queue ends, Python included.
  - I rebuilt and checked that default mode's bits hadn't changed: 6 of 6 fixture digests matched. Then I reran everything.
  - The rerun's honest proof came out byte-identical to the first attempt's, which shows the new build changes nothing on the 1 T model itself.
- **A gap in my harness:** at call 5 the filtered distribution held one token, so "the likeliest other candidate" had to come from the raw logits. I clarified that in the protocol before the doctored proof ran.

**BI1: PASS (10:05–10:26).** `kansai.use_batch_invariant()`:
- **How it works:**
  - Every row of a quantized product is computed exactly as it is alone. K-quants run in groups of up to 8 rows, through kernels whose float sequence per row was already group-independent. Other formats run one row at a time.
  - Float products use the fixed-order kernels.
  - Attention takes the same path at every length.
  - Each token adds its experts in its own router order.
  - Default mode is untouched.
- **Qwen3-30B:** one call, chunks of 64 and 512 one-token calls give identical logits and cache rows (default mode: 0 of 512 positions agree).
  - Prefill got *faster*: 5.3 s against 9.5 s, because grouped int8 kernels beat dequantize-then-float.
  - Decoding costs 1.25×.
  - Textzip coded from one call decodes exactly one token at a time, encoding in 6.1 s instead of 36.5 s.
- **Kimi K2:** 64 ids, identical. One call took 270 s against 774 s, so an answer can be checked 2.9× cheaper already at 64 tokens.
- **Not new as an idea:** CUDA has batch-invariant kernels, and I found none for Apple Silicon.
- **Worth trying in default mode:** the grouped int8 prefill alone would make default prefill about 1.8× faster, though it changes default bits.

**VT1: PASS (10:33–10:36).** `kansai.lineage`, on MX1's 6.9 M model:
- **The sweep:** four schedules sharing 96 warm-up steps went through one store. Each ended bit-identical to training it alone, with 256 steps of work instead of 512.
- **Forgery:** a forged checkpoint was refused by replaying its segment, and the run fell back one checkpoint and still ended exactly.
- **Bisect:** it found a poisoned step (a memorised random sequence) at step 101 with 10 probes in 2.5 s.
- **Undo:** it cost nothing, since the clean run's state was already stored.
- **How the probe was chosen:** a development check on another canary showed that 16 different random rows barely move, while one sequence repeated drops 1.8 nats and stays there.
- **Prior art:** branching (Akka), deterministic replay (DETrain), restarts (a patent), bisect-to-divergence (VC3). Not found: sharing identical steps between runs and people with a replay check.

**SW1: PASS (10:37–11:09).** `kansai.llm.swarm.CheckedPool`: three pool servers on this Mac, every routed expert of K2 sent to two of them and taken only if both agree byte for byte.
- **Honest servers:** one machine's bits at all 17 calls.
- **A server lying on 30 % of answers:** caught at its first lie (call 0, layer 1, expert 327) and dropped. The output was still one machine's, and the evidence rechecks in 0.11 s.
- **Two servers lying alike:** they pass agreement and change the output, as designed. With 5 % audits both were caught in call 0, but their first lies had already changed that run.
- **The open problem:** an exact answer under collusion needs a rollback to the last audited point, not built.
- **Speed:** 23 s a token here, since the experts are computed twice on one drive. Speed needs machines with their own drives.

**FT1: PASS (11:08–14:29, after a void first attempt).** `python -m kansai.llm.finetune` on Kimi K2, with KansaiML's own documents as data:
- **The plan it chose:** adapters on layer 60, since one layer's experts fit its memory budget and two didn't.
- **The run:** the frozen part (60 layers over 20,480 tokens) took 99 minutes with each weight read once, then 120 steps of training took 28 minutes. It stopped by itself when held-out loss stopped improving.
- **Test text it never chose on:** 8.0 % lower loss (2.784 → 2.562). The frozen output was byte-identical to K2's own, and a run stopped after step 6 and resumed matched an uninterrupted one at every step. Peak 5.71 GB.
- **A greedy continuation:** with the adapters it picked up how these documents phrase things.
- **My bug, first attempt void:** `causal_softmax`'s backward captured its own output. That is the reference cycle the old `exp`/`sqrt`/`sigmoid` leak had, so every step's whole graph stayed alive. The footprint reached 15.5 GB by step 14 and swap 10.4 GB.
  - The fine-tuner's guard paused, then resumed too early, and I stopped it.
  - Fixed with a detached capture, as in softmax. The leak test now covers it and fails on the old build. The fine-tuner also stops itself if its own footprint passes its budget.
  - The rerun reproduced the first attempt's 14 steps bit for bit, as it should, since the bug held memory and changed no arithmetic.
- **Lesson:** a fixture test too small to show memory growth passed a leak that a real run found in ten minutes. A training test should assert that held storage is flat across steps.

**Full suite after the round:** 84 of 86 files passed at first. `test_net` and `test_cli` failed because discovery listed this Mac twice, on loopback and on its LAN address (192.168.68.122), now that its broadcast comes back on this network. That was a real bug: the LAN entry can't be reached when the host listens on loopback only. `discover` now drops an answer from one of this machine's own addresses when loopback answered on the same port, and all 86 pass.

## bfloat16 and float16 training: half the activation memory (2026-11-05)

The owner chose the order for making Kansai worth choosing for big models on a Mac: bfloat16/float16 first, then a compiler that fuses ops, then breadth (more models and ops). This is the first part. Nothing here is a frozen experiment yet: the numbers below are development measurements, and MP1 will be frozen before the measured runs.

**What was there.** float16 and bfloat16 were storage formats. Every op upcast its inputs through `Tensor::to`, which is differentiable, ran the float32 op and cast back. Correct, but the graph then kept the float32 copies and the float32 op's own saved tensors, so a bfloat16 model trained in *more* memory than a float32 one, and slower.

**What changed** (core/src/DTypeDispatch.hpp, Tensor.cpp, TrainOps.cpp, LlmOps.cpp, Compute.cpp, TrainKernels.mm, backend/cpu TrainOps.cpp and Cast.cpp, nn.py, optim.py):
- **The rule.** An op on low-precision inputs is the float32 op on float32 copies, rounded once to the inputs' dtype. The graph keeps only the inputs in their own 2-byte dtype. Three ways to get the gradient:
  - `lowp_apply` recomputes the float32 op in backward (the fallback, any op);
  - `lowp_apply_shapes` keeps the float32 op's backward when that keeps only shapes (add, sub, cat, slice);
  - `lowp_apply_vjp` takes an explicit backward from the saved inputs (gelu).
- **Ops with their own path:**
  - matmul: backward straight from float32 copies of the operands, no recompute. The three float32 backward closures now call one shared `matmul_grads`, the same kernels in the same order.
  - residual add/sub: the gradient passes through unconverted.
  - reshape: a view.
  - transpose and index_select: bytes.
  - softmax: backward from its saved, rounded output, as Megatron does.
  - LayerNorm: float32 row statistics kept.
  - cross-entropy: float32 log-sum-exps kept, a float32 loss.
- **Conversions.** GPU kernels for float32 to and from float16/bfloat16. They use the CPU's own integer rounding, so a value is the same whichever side converted it. Large CPU conversions now run on all cores.
- **Optimizer.** `Adam(..., precision=...)` for low-precision parameters:
  - "master": a float32 copy is the true value, which is float32 Adam exactly;
  - "kahan": the rounding error is kept in a second bfloat16 tensor;
  - "stochastic": bfloat16 rounded up with probability equal to the dropped remainder, from a counter-based hash of (seed, step, parameter, element), so a run still replays bit for bit;
  - "nearest".
  `moments=bfloat16` halves m and v, as DeepSeek-V3 does. There are CPU and GPU kernels for each.
- **Also new:** gradient clipping for low-precision gradients on the CPU and GPU, `Module.to(dtype)`, and the fused LayerNorm and softmax paths taking bfloat16.
- **Two memory fixes that also apply to float32, with no change to its bits:**
  - backward now drops each intermediate gradient once its node has run, instead of holding every one until the end;
  - with GPU compute on, buffers whose GPU work has completed are freed every 32 deferred frees, not only after a wait.

**Float32 is untouched.** VC1's 64-step digests are identical to this morning's reference in all five modes: cpu, gpu, fixed, fixed-neon and gpu-fixed, 65 states each. `tests/test_lowp_training.py` checks the rest:
- each op's value is float32's result rounded once, bit for bit;
- gradients agree with float32's;
- a GPT in all four precisions ends within 1 % of float32's loss;
- bfloat16 training (master and stochastic) gives the same bits on 1 and 12 threads;
- the GPU matches the CPU's loss.

**Measured (development, one machine, not judged):** the pre-LN GPT of t0_train_bench.py with a 256-token vocabulary, so activations rather than the output layer dominate. Peak live memory was measured with the block cache off (KANSAI_CACHE_MB=0).

| | float32 | bfloat16, float32 master | bfloat16, stochastic |
|---|---|---|---|
| d 256, 8 layers, 16 x 256 tokens: peak | 1,318 MB | 759 MB (0.58x) | 734 MB (0.56x) |
| d 128, 4 layers, 8 x 128 tokens: peak | 96 MB | 62 MB (0.65x) | 58 MB (0.61x) |
| CPU step (d 256) | 243 ms | 279 ms (1.15x) | 284 ms |
| GPU step (d 256) | 74 ms | 232 ms (3.1x) | 238 ms |

**What isn't good yet:**
- **Time on the GPU.** A bfloat16 step has about 1,700 GPU dispatches against float32's 570, and the GPU is busy 239 ms against 72. Nearly all of it is conversions: every op converts its inputs to float32 and its output back, and each conversion is a full pass over memory.
- **Memory on the GPU.** The peak is *higher* than float32's (3.5 GB against 2.45 GB): the CPU queues work far ahead of the GPU, and the float32 copies wait to be freed until their GPU work completes.
- **Time on the CPU.** It is 1.15x slower for the same reason, on a smaller scale.

The fix for both is kernels that read and write bfloat16 themselves and keep intermediate values in registers. That is the fusion compiler, the next item.

**Why the gain is memory, not speed:** F2 found float16 gives MLX only 1.24x and 1.15x on this GPU at these sizes, and PyTorch nothing. bfloat16's job here is to fit about twice the model or batch in the same memory, at float32's quality.


## bfloat16 on the GPU without conversions: compiler step 1 (2026-11-05)

The owner said to go ahead with step 1 of the fusion compiler: kernels that read and write float16/bfloat16 themselves, the building blocks any fusing compiler emits. A development build, not a frozen experiment; MP1 is still to be frozen.

**Four findings set the design (this M4 Pro, 16-core GPU, macOS 15.6):**
- **The GPU's 8 x 8 matrix unit is slow on float32 and fast on 2-byte floats.** In a microbenchmark it ran at 1.3 TFLOP/s with float32 fragments, against 5.9 with float16 and 6.2 with bfloat16 fragments (float32 accumulators in both); plain float32 fma's ran at 5.9. My first bfloat16 product loaded bfloat16 and multiplied in float32 fragments, and ran at 0.8 TFLOP/s. That is likely also why the earlier fixed-order attempts on the unit, in float32, got about 600 GFLOP/s.
- **MPS's GEMM can't take bfloat16.** `MPSMatrixMultiplication` asserts that its inputs are float32, float16, int8 or int16. With float16 inputs it gave its float32 result's bits on 10 shapes.
- **On bfloat16-valued inputs, MPS's float32 product is an in-order chain.** It equalled an fma chain over k from +0 at 4,000 sampled outputs on each of 15 shapes, the GPT's own included. Products of two float16 or bfloat16 values are exact in float32, so any sum that adds them in k order gives that chain, whatever adds them.
- **So a bfloat16 kernel on the unit can match both.** One that adds k in order equalled MPS's float32 result rounded once, at every output of 14 shapes. It is the fixed-order product's bits by construction.

**What was built:**
- **`gemm_lp`** (backend/metal/src/TrainKernels.mm), compiled as its own Metal 3.1 library so the float32 kernels build exactly as before:
  - 64 x 64 output tiles, or 32 x 32 when 64s would leave the GPU idle (a 256 x 256 weight gradient);
  - 4 SIMD groups, float16 or bfloat16 fragments, float32 accumulators, k in order from 0; steps past K are never taken;
  - the output stored as float32 or rounded once to the operands' dtype, with the CPU's rounding.

  On first use it checks itself against a CPU fma chain: 6 shapes, both dtypes, both tiles, both output kinds, with signed zeros, sums that cancel exactly, and bfloat16 products far below float32's smallest subnormal, which round at every step. It is used only if every output matches (`core.gpu_low_precision_gemm_exact()`); otherwise products convert as before. On the GPT's shapes it ran at 2.7–5.0 TFLOP/s, against MPS float32's 1.2–5.3 (a noisy harness).
- **Kernels for any dtype.** Twelve existing kernels take each operand's dtype as a Metal function constant: softmax, LayerNorm, GELU and cross-entropy, forward and backward; broadcast add/sub/mul; reductions; column sums; gather and scatter of rows; strided copies. They load each operand in its own dtype, compute exactly as before in float32, and round once on store. Copies between two tensors of one 2-byte dtype keep the bits. The float32 pipelines are built with no constant values, so they are the same kernels as before.
- **Native paths in the ops.** With GPU compute on, these ops run the kernels above on the tensors' own dtypes:
  - matmul, for two matrices, (..., M, K) @ (K, N), and batched products with equal leading axes;
  - add and sub;
  - gelu, transpose and embedding lookup;
  - LayerNorm, the fused softmax and cross-entropy.

  Where a kernel can't run (a product too small for the GPU, a shape or dtype it doesn't take), the op converts as before, and a gradient comes from float32 copies (`lowp_recompute_grads`).
- **A cap on memory waiting for the GPU** (`KANSAI_GPU_BACKLOG_MB`, default 256). The CPU queues a whole step ahead of the GPU, so every buffer freed during the step stayed held until the GPU caught up: about as much again as the live tensors. Past the cap, the thread freeing a buffer waits until the GPU has finished the older half of the backlog. The GPU still has the newer half queued, so it stays busy. This applies to float32 too, with no change to its bits.
- **Smaller fixes:**
  - LayerNorm's weight and bias gradients are no longer reshaped into views. A view made each leaf gradient a CPU copy that waited for the GPU: 17 waits a step.
  - `gpu_copy` now takes small copies whose source the GPU still writes.
  - LayerNorm's bias gradient is rounded to the bias's own dtype, where it used the weight's.
  - An encoder is ended if encoding throws.

**Bits:**
- **float32 is unchanged.** VC1's 64-step digests match this morning's reference in all five modes (cpu, gpu, fixed, fixed-neon, gpu-fixed), on the final build.
- **The native path changes no bits.** Three GPU training steps of the test GPT gave the same parameter bits as the previous build's converting path in all of these: bfloat16 with a float32 master, stochastic rounding and Kahan; float16 with a master; the fixed-order GPU mode; and the CPU.
- **New checks in `tests/test_lowp_training.py`:**
  - `check_gpu_native`: 12 ops, in both dtypes. Each value and gradient equals the float32 GPU op on the upcast inputs, rounded once; products are compared with the fixed-order product. The one exception is softmax's gradient, which comes from the saved, rounded output, so it is checked to the dtype's precision. Every result is the same with fixed order on and off. A training step's profile contains `gemm_lp` and neither conversions nor MPS's GEMM.
  - `check_gpu_memory`: bfloat16's GPU peak against float32's.
- **The suite:** 87 of 87 files pass.

**Measured (development, one machine, not judged):** the GPT of t0_train_bench.py, d 256, 8 layers, 16 x 256 tokens, 256-token vocabulary. Each figure is the GPU step's median over 10 steps, in two rounds that agreed within 0.3 ms.

| GPU | float32 | bfloat16, float32 master | bfloat16, stochastic |
|---|---|---|---|
| step, before (converting) | 74 ms | 232 ms (3.1x) | 238 ms |
| step, now | 68.8 ms | 69.0 ms (1.00x) | 68.9 ms (1.00x) |
| dispatches per step, before → now | 567 → 567 | 1,683 → 567 | |
| peak memory, now, no cap | 2,413 MB | 1,276 MB (0.53x) | 1,250 MB (0.52x) |
| peak memory, now, 256 MB cap (default) | 1,555 MB | 978 MB (0.63x) | 955 MB (0.61x) |

The CPU path's code and bits are unchanged. This script, which also times clipping and the optimizer step, measured it at 249 ms against float32's 197 (1.26x); the earlier 1.15x came from a different script.

**What it means and what it doesn't:**
- **bfloat16 now costs nothing on the GPU,** and roughly halves the memory a model's activations and weights take. Time hasn't improved on float32's, and it couldn't much: the products are about 60 % of the step, and the unit's bfloat16 rate is the float32 fma rate.
- **The rest of the gain needs fusion.** Fused attention would never store the scores, the largest activations. Product epilogues and fused elementwise chains would cut the remaining passes over memory. That is steps 2–4.
- **Not yet measured against MLX or PyTorch-MPS.** MP1 will do that.
- **Other Macs are untested.** `gemm_lp` checks itself on each GPU at first use, and where the check fails, products convert as before. Its speed on other chips is unknown.
- **The CPU still converts,** at 1.26x float32's time here.


## Fused attention: compiler step 2 (2026-11-05)

The owner said to go ahead with step 2: attention as one fused kernel, so the (sequence x sequence) scores, the largest activation, are never stored. A development build, not a frozen experiment.

**What it is.** `core.attention(q, k, v, scale, mask=None, causal=False)` (core/src/TrainOps.cpp; kernels in backend/metal/src/TrainKernels.mm), following FlashAttention-2 (Dao, 2023). It isn't new on Apple GPUs: Philip Turner's metal-flash-attention (2024) runs forward and backward there, and splits its backward the same way, into a dQ kernel and a dK/dV kernel with 7 products instead of 5, because Apple GPUs have no native float32 atomics.
- **Forward.** Each SIMD group owns 8 query rows. For each block of 32 keys it computes its scores in registers, updates a running row maximum and sum, rescales its output, and adds the block's probabilities times V. The probabilities are rounded to the operands' dtype before that product, as FlashAttention does. It keeps each row's log-sum-exp (float32, one per row) for backward.
- **Backward.** The scores are recomputed a block at a time from those log-sum-exps. One kernel accumulates dK and dV per block of keys, with the scores computed transposed so the products need no reshuffling. Another accumulates dQ per block of queries. Each runs in a fixed order with no atomics, so a run repeats bit for bit; the price is computing the scores twice (7 products, against FlashAttention-2's 5).
- **Masks.** Causal attention skips the blocks past the diagonal, and its masked keys within a block are excluded. An additive mask is read where it's used, broadcast as `fused_softmax` broadcasts it.
- **Coverage.** float16, bfloat16 and float32; head sizes that are multiples of 8, up to 128 (up to 64 in float32).
- **Fallback.** On the CPU, or for a mask that needs a gradient, `core.attention` is the composition: q k^T, then `fused_softmax`, then v.
- **`nn.MultiHeadAttention(fused="auto")`** uses it for float16/bfloat16 with GPU compute on. Float32 keeps the separate ops unless `fused=True`, so no float32 result changes: VC1 is identical in all five modes.
- **Causal masks are recognized.** An additive mask of 0 on and below the diagonal and at most -1e9 above it is run as `causal`, and gives the same bits. That's checked once per mask object.

**How the kernel got here:**
- **Version 1** had 4 SIMD groups sharing 32 x 32 score tiles through threadgroup memory, with four barriers per block. It was correct at once, but at a sequence of 1,024 its attention (8.3 ms forward, 28.6 backward per step) was slower than the separate ops (about 34 ms).
- **Version 2** gives each SIMD group its own rows, so scores, probabilities and statistics stay in registers; a row's reductions are two shuffles. The backward went from 28.6 to 21 ms.
- **The forward needed 8 rows per group, not 16.** With 16 it got 2.6x slower, likely from too many values per thread; with 8 it was back to 8.1 ms.
- **What didn't help:** 8 or 16 groups per threadgroup instead of 4, and the fast `exp`. The remaining limit appears to be reading 8 x 8 fragments from threadgroup memory: a group of 8 rows uses each K fragment once. That is where to tune next.
- **Achieved rate:** about 2.1 TFLOP/s forward and 2.9 backward, counting the causal work done.

**Checks** (`tests/test_fused_attention.py`, new):
- **Accuracy.** Against float64, values and all three gradients are within 6.5e-3 relative (bfloat16), 6.9e-4 (float16) and 1.0e-6 (float32): about one ulp of each dtype. That holds over head sizes 16–128, uneven lengths (100 queries, 77 keys; 37), causal and masked.
- **Determinism.** The causal flag gives the same bits as its -1e9 mask, and runs repeat bit for bit.
- **CPU.** Without the GPU it is the composition, bit for bit.
- **Module.** `MultiHeadAttention` in bfloat16 runs the fused kernel and agrees with the separate ops.
- **Training.** At 512 tokens per sequence: peak memory 0.47x the separate ops', and the same loss to 1 %.
- **The rest:** `tests/test_lowp_training.py` still passes, now with the fused path inside its GPU training, and so does the suite (88 files).

**Measured (development, one machine, not judged):** the GPT of t0_train_bench.py (d 256, 8 layers, 4 heads of 64), always 4,096 tokens per step, on the GPU, median of 10 steps (5 at 2,048). The 256 and 1,024 rows are two rounds each; their times varied by up to 2 ms.

| tokens per sequence (batch) | float32 | bfloat16, separate ops | bfloat16, fused attention |
|---|---|---|---|
| 256 (16): step | 70.1 ms | 70.4 ms | 68.8–70.3 ms |
| 256: peak | 1,555 MB | 978 MB | 827 MB (0.53x float32) |
| 1,024 (4): step | 99.5 ms | 92.7–94.9 ms | 89.6–90.4 ms (1.10x faster) |
| 1,024: peak | 2,422 MB | 1,442 MB | 835 MB (0.34x) |
| 2,048 (2): step | 152.5 ms | 133.6 ms | 116.6 ms (1.31x faster) |
| 2,048: peak | 3,474 MB | 1,994 MB | 849 MB (0.24x) |

**What it means:**
- **Memory no longer grows with the sequence:** 827–849 MB from 256 to 2,048 tokens, where float32 grows from 1.6 to 3.5 GB. Longer contexts and bigger models fit on the same Mac.
- **Speed improves with length:** at 256 the three are within noise, at 2,048 bfloat16 with fused attention is 1.31x faster than float32.
- **Not yet compared with MLX or PyTorch-MPS.** MP1 will do that.
- **The kernels have headroom:** they run at 2–3 TFLOP/s against the product kernel's 3–5.
- **Exactness:** the fused kernel is deterministic, but it isn't the separate ops' bits, nor the CPU's. So "auto" leaves fixed-order mode and float32 on the separate ops.


## Linear epilogues: compiler step 3 (2026-11-05)

The owner said to go ahead with step 3: fusing what follows a product (bias, GELU, a residual add) into the product's kernel. A development build, not a frozen experiment.

**The rule held here: a fused kernel rounds like the separate ops, so fusing changes no bits.** The epilogue of `gemm_lp` (backend/metal/src/TrainKernels.mm) works in registers, on each output as it leaves the matrix unit:
- the float32 sum is rounded to the operands' dtype, as the product's output is;
- the bias is added and the sum rounded, as `add` rounds it;
- GELU is applied and the result rounded (its input is stored for backward);
- the residual is added and rounded.

Each step is the separate kernel's own expression; GELU is the same `erf_` code, copied. Only the passes over memory and the dispatches go away. The GPU fusions are float16/bfloat16 only: the float32 product is MPS's, which takes no epilogue.

**What was built:**
- **`core.linear(x, w, bias=None, gelu=False, residual=None)`** (core/src/TrainOps.cpp) computes [residual +] [gelu(] x @ w [+ bias] [)]. On the GPU in float16/bfloat16 it is one product, with one autograd node. That node's backward uses the separate ops' kernels: GELU's backward from the saved pre-activation, the bias's gradient summed down, and two products.
- **The fallback replays the separate ops.** Where one of those kernels can't run (a weight gradient over 100 rows, not a multiple of 8), the node recomputes the separate ops in the operands' own dtypes and runs their backward, each with its own fallback. So the gradients are still the separate graph's bits. An earlier version recomputed in float32 and rounded once at the end; the test caught that the bits differed.
- **Where it's used:** `nn.Linear` adds its bias through it. `TransformerBlock` passes its residual into the attention's output projection (`MultiHeadAttention(..., residual=x)`), and runs fc1 + GELU as one call and fc2 + bias + residual as another. Anything else (another activation, a non-`Linear` layer, kir's tracing placeholders) takes the separate ops.
- **A bug found on the way, and older than this step:** `lowp_recompute_grads` ran its backward with gradients off when called from inside another node's backward. There a leaf keeps no gradient, so it returned zeros. It hit fused attention's fallback, which `check_backward_without_gpu` now covers, and step 1's add/sub fallback, which in practice never runs.

**Checks** (`tests/test_fused_linear.py`, new):
- **Every combination is bit for bit.** Bias, GELU and residual in all six combinations, in bfloat16 and float16, on three shapes (36 fused cases), the fallback shape included: value and every gradient equal the separate ops' bits.
- **GELU on every value.** The epilogue's GELU equals `gelu()` on all 65,280 finite bfloat16 values.
- **CPU and float32.** On the CPU and in float32, `core.linear` is the separate ops.
- **Training is unchanged.** Three GPU training steps of the test GPT give the same parameter bits with the fused epilogues as with the separate ops: bfloat16 with a master, stochastic, and float16.
- **The rest:** VC1's float32 digests are identical in all five modes, and the suite passes (89 files).

**Measured (development, one machine, not judged):** the same GPT and setup as step 2, bfloat16 with fused attention in both columns, on the GPU. The float32 column is step 2's measurement; float32 is unchanged by this step.

| tokens per sequence | float32 | bfloat16, separate epilogues | bfloat16, fused epilogues |
|---|---|---|---|
| 256: step / peak | 70.1 ms / 1,555 MB | 69.1–70.3 ms / 827 MB | 65.2–66.1 ms / 713 MB |
| 1,024: step / peak | 99.5 ms / 2,422 MB | 89.3–89.8 ms / 835 MB | 85.4 ms / 721 MB |
| 2,048: step / peak | 152.5 ms / 3,474 MB | 114.6 ms / 849 MB | 112.1 ms / 735 MB |

- **About 4–6 % less time and 14 % less memory than the separate epilogues.** The memory falls because the product's output before the bias, and the bias sum before GELU, are never stored.
- **Against float32,** the three steps together give: at 256 tokens 1.07x faster in 0.46x the memory; at 1,024, 1.17x in 0.30x; at 2,048, 1.36x in 0.21x.
- **Dispatches per step at 256 tokens:** 567 → 503 with fused attention → 462.

**Where a step's time goes now** (256 tokens; profile mode, which serializes kernels, so the parts sum to more than the step):
- products: 38.4 ms (29.4 plain, 9.0 with an epilogue);
- attention: 9.3 ms;
- the transposes that split and merge heads: 3.4 ms;
- adds, mostly gradients accumulating where a tensor is used three times: 3.8 ms;
- GELU's backward: 3.3 ms;
- Adam: 2.4 ms.

The next fusions are attention reading q, k and v in the (batch, sequence, heads, d) layout so the transposes disappear, and gradient accumulation folded into the products' output. That is step 4's general fusion work.


## Heads in place, gradients folded: compiler step 4 (2026-11-05)

The owner said to go ahead with step 4: the two targets step 3's profile pointed at. A development build, not a frozen experiment. Like step 3, it changes no bits: three GPU training steps give the same parameter hashes as step 3's build (`8d4c2346…`, `7ec41619…`, `c41f9a19…`), and float32 is unchanged (VC1 identical in all five modes).

**(a) Attention reads the projections as they come.** q = x @ w_q is (batch, seq, heads * d), each row holding every head. Until now `MultiHeadAttention` reshaped and transposed it to (batch, heads, seq, d) before attention, and back after: four copies forward and four backward per layer.
- **What changed:** the attention kernels take a head count and a row stride per operand (`slice_base` in TrainKernels.mm), so they read q, k and v in that layout and write the output, and the gradients, in it too. `core.attention(q, k, v, scale, mask, causal, heads=H)` takes that layout, and `MultiHeadAttention` passes its projections straight in.
- **Bits:** only addresses change, so the results are bit for bit those on split heads, values and gradients, in all three dtypes. On the CPU, `heads=` splits and merges around the composition, as the module did.
- **A trap I fell into:** a kernel parameter named `T` collided with the `T` dtype macro. The library failed to compile, every call fell back to the composition, and my first "identical" check passed vacuously. The checks now confirm the fused kernels ran (`attention_fwd`/`attention_bwd` in the GPU profile); `test_fused_attention`'s dispatch count couldn't tell the difference.

**(b) Gradient sums folded into kernels.** Where a tensor feeds several ops, backward added their gradients with separate kernels. In a GPT:
- the first LayerNorm's output feeds the q, k and v projections;
- each residual stream feeds a LayerNorm and a skip connection.

That was 2 adds per layer for each, 4 kernels and 4 passes per layer.
- **New in autograd:** `GradNode::backward_acc_fn`. Tensor::backward offers it, for each input, the gradient accumulated so far (not for an input that appears twice in one node). The node may add that sum inside the kernel computing its own gradient, with the separate add's rounding (`round(partial + round(own))`), and then marks it as folded.
- **Who folds:** the low-precision product's node (both operands' gradient products, through the residual epilogue of step 3), `core.linear`'s, and LayerNorm's (its dx kernel gained an accumulate input, a function constant off in every float32 pipeline).
- **Bits:** the same as separate adds, because float addition is commutative and these sums have two terms at a time in the walk's order. `core.set_fold_gradients(False)` turns folding off, to check exactly that.

**Checks** (`tests/test_gradient_folding.py`, new):
- **Heads layout:** 16 cases (dtypes, uneven lengths, causal, masks, head size 128) give split heads' bits, with the fused kernels confirmed running.
- **Training:** three GPU training steps give the same bits with folding on and off. With it on, a GPT's backward runs no add kernel: the 16 separate adds of the 4-layer test GPT become 8 product epilogues and 8 LayerNorm accumulations.
- **A repeated input:** x @ x + x isn't folded where x appears twice, and its gradient matches float64.
- **The rest:** `test_fused_attention` now checks its kernels ran. In the full suite, 89 of 90 files passed. `test_checkpoint` failed its last check once: it compares `ru_maxrss` deltas, a lifetime high-water mark, and measured 4.2 MB without checkpointing where it usually measures 16–19 MB. Rerun alone, it passed 3 times of 3 (5–7x less growth with checkpointing). It runs float32 on the CPU, whose bits this step doesn't change, so the failure is the measurement's. Making that check use Kansai's own storage counters is filed as a separate task.

**Measured (development, one machine, not judged):** the same GPT and setup as steps 2 and 3 (bfloat16, all fusions; float32 from step 2, unchanged since). Two rounds at 256 and 1,024 tokens, one at 2,048.

| tokens per sequence | float32 | step 3 | step 4 | step 4 vs float32 |
|---|---|---|---|---|
| 256 | 70.1 ms / 1,555 MB | 65.2–66.1 ms / 713 MB | 57.4–57.7 ms / 645–651 MB | 1.22x faster, 0.42x memory |
| 1,024 | 99.5 ms / 2,422 MB | 85.4 ms / 721 MB | 77.8–77.9 ms / 653 MB | 1.28x, 0.27x |
| 2,048 | 152.5 ms / 3,474 MB | 112.1 ms / 735 MB | 103.3 ms / 667 MB | 1.48x, 0.19x |

- **About 12 % faster at 256 tokens and 8–9 % at 2,048,** with dispatches per step down from 462 to 366. That is more than the profile's 7 ms of transposes and adds predicted, likely because those buffers' allocations and frees went too.
- **Since the converting bfloat16 path of this morning (232 ms, 1,683 dispatches),** the four steps together cut a 256-token step to 57.6 ms.

**What's left, by the profile** (256 tokens, profile mode): products 38.7 ms (27.5 plain, 11.2 with an epilogue) of a 60 ms step, attention 9.0, GELU's backward 3.3, LayerNorm 2.3, Adam 1.6. The products are about two thirds of the step and run at 3–5 TFLOP/s. The next real gain is in the products and attention kernels themselves (tuning, or larger fused blocks), not in removing more passes. A general elementwise compiler over KIR, the plan's original step 4, has little left to fuse in this GPT. It pays for models with longer elementwise chains, such as SwiGLU, RMSNorm and rotary embeddings, which come with Hugging Face import.


## MP1: KansaiML against MLX and PyTorch-MPS on real models (2026-11-05/06)

The owner asked for benchmarks on real models against MLX and PyTorch-MPS, after compiler steps 1–4. Both parts were frozen in the protocol before their measured runs, and both passed.

**MP1a, GPT-2 small (124 M) from scratch, bfloat16, 300 steps, 3 seeds: PASS.**
- Kansai ran at 0.91× compiled MLX's speed (0.813 s a step against 0.742 s) and 1.36× PyTorch-MPS's (1.109 s).
- Its peak live memory was 0.60× MLX's (4.28 against 7.10 GB) and at most 0.47× PyTorch's.
- Its validation loss was within 0.008 % of PyTorch's.
- Memory is each framework's own count of live allocations. The process footprint undercounts what Kansai's GPU path touches, so it is reported, not judged.
- **A correction found while preparing MP1b:** MLX's `AdamW` has no bias correction by default, and MP1a's harness didn't turn it on. MLX's losses therefore came from a different optimizer than the frozen text says. Speed, memory and the quality bar (decided against PyTorch) are unaffected. MLX's arm was rerun with bias correction as a reported addendum: its loss came out at 6.5242 against 6.5217 without, still 0.55 % above PyTorch's and Kansai's. So the optimizer setting wasn't the cause; MLX's pure-bfloat16 recipe, with no float32 master weights, remains the likeliest one.

**What MP1b needed: `kansai.hf`, and five new GPU kernels.**
- **`kansai.hf.load(path, dtype, lora=...)`** builds a trainable Llama, Mistral or Qwen2 model from a Hugging Face checkpoint directory:
  - RMSNorm, rotary positions, grouped-query attention, SwiGLU, q/k/v biases;
  - a tied output head, the embedding transposed once and frozen;
  - LoRA adapters on any of the seven projections.
- **Correctness:** in float32, Kansai's logits match transformers' to a relative 1.5e-5, with 100 % top-1 agreement and the same loss. In bfloat16, Kansai and transformers each differ from float32 by about the same: 0.142 and 0.148 maximum relative error, 97.3 % and 97.7 % top-1.
- **Kernels:**
  - `rms_norm_fwd`, `rms_norm_bwd_dx`, `rms_norm_bwd_w`, `swiglu_fwd`, `swiglu_bwd` and `rope`, for bfloat16 and float16 natively. `rope` works on (batch, seq, heads·d) as the projections come, and runs inverse for backward.
  - The fused attention kernels take a key/value head count, so 14 query heads read 2 key/value heads without copies.
  - Against float64, the kernels agree to about 3e-3 in bfloat16 and 3e-4 in float16.
- **`core.lora_linear(x, W, b, A, B, scale, residual)`:** a LoRA projection in three products, u = x·A, then t = scale·(u·B) in the epilogue, then y = x·W + b + t + residual, with t and the residual added in the base product's epilogue. Its backward folds the LoRA path's input gradient into the base product's. It gives the separate ops' bits, values and gradients.

**Memory: autograd held what nobody needed.** Kansai's first MP1b smoke run took 8.60 GB, more than MLX's.
- **The cause** wasn't the adds I suspected: each autograd node's `inputs` kept its parents' tensors, storage included, for the whole step. Every intermediate lived until backward, saved or not.
- **The fix:** `set_grad_node` now replaces a node's inputs with storage-free twins (`TensorData::graph_twin`), sharing shape, dtype and the grad node, except leaves that need a gradient. Backward still walks the same graph, but an intermediate nobody saved is freed when the program drops it.
- **The result:** 6.2 GB of activations became 2.5 GB, and the step fell from 1.40 s to 1.245 s. VC1's digests and the bfloat16 training hashes (`8d4c2346…`, `7ec41619…`, `c41f9a19…`) are unchanged.

**MP1b, Qwen2.5-0.5B LoRA (rank 8 on all 168 projections), 200 steps, 3 seeds: PASS.**

| | Kansai | MLX (mlx-lm, compiled) | PyTorch-MPS (transformers + peft) |
|---|---|---|---|
| step | 1.210 s | **1.047 s** | 1.485 s |
| peak live memory | **4.49 GB** | 10.04 GB | ≥ 9.22 GB |
| validation loss, before → after | 2.8297 → **2.5898** | 2.8296 → 2.5903 | 2.8302 → 2.5909 |

- Kansai ran at 0.87× MLX's speed and 1.23× PyTorch's.
- It used 0.45× MLX's memory.
- All three validation losses agree within 0.04 %, and the seeds rank the same in every framework: the three train the same thing.
- **The gap to MLX grew from 10 % to 16 %.** The likeliest cause is the rank-8 LoRA products, 8 columns wide, which Kansai's product kernel tiles as if they were wide. That is the next thing to measure.

**CR1: how to show crowd training without a second Mac.** It was frozen before any run. The design:
- GitHub's macOS runners are four separate machines (M1 virtual machines). Each trains a quarter of a round from a published start, in VC1's exact CPU mode, and publishes a claim.
- One runner is a lazy cheat.
- After all claims are published, 4 of each worker's 16 steps are drawn for checking. Each worker reveals the states those steps start from.
- A fifth runner replays the drawn steps, rejects any worker whose steps don't replay, and averages the rest.
- The result must be bit-identical to the same round computed on the M4 Pro.

The kit and the workflow are ready locally; the runners need the owner to push.

**After MP1b: where the gap to MLX went (development, not judged).** A profile of Kansai's MP1b step (3 steps in profile mode) showed it GPU-bound: 1.165 s of kernel time in a 1.173 s step.
- **Products:** 941 ms. The base and output products run at about 5.3 TFLOP/s. The rank-8 LoRA products run at 0.2–0.75, about 140 ms in all.
- **Elementwise:** 67 ms of multiplies and adds, 168 of them the adapters' gradient scaling (dv = g · scale, a separate pass over a 20 MB gradient in each gate and up adapter).
- **SwiGLU:** 49 ms. Its kernels did one 2-byte element per thread and reached about 60 GB/s.

What I tried:
- **A narrow-product kernel: slower, removed.** It was one fma chain per output, so the same bits as the tiled kernel by construction (products of 2-byte floats are exact in float32), and it passed its own check against the CPU's chain. But in a real step its 672 products took 205 ms, against 87 ms on the tiled kernel. That held with one thread per output and also with one per row holding all 8 accumulators. Apple's matrix unit beats scalar fma chains even when three quarters of its 32-wide tiles are empty.
- **The scale folded into the tiled kernel's loads: kept.** `gemm_lp` can multiply an operand's elements by a constant as it loads them, rounding each as the separate mul would (function constants 9 and 10, `GemmEpilogue::scale_a/scale_b`, `core gpu_gemm_lp_scaled`). LoRA's backward now feeds g and the scale straight into du = dv Bᵀ and dB = uᵀ dv, and dv is never written out. `core.lora_linear` still gives the separate ops' bits (`test_hf_llama`).
- **SwiGLU four elements per thread: kept.** When every operand is one 2-byte type and the size is a multiple of 4, `swiglu_fwd4`/`swiglu_bwd4` move 8 bytes per access, with each element's arithmetic written exactly as before. On 1.2 M elements with zeros, infinities and extremes, the outputs and both gradients are bit-identical to the one-element kernels', in bfloat16 and float16.

Result, the same profile:
- elementwise time 67 → 8 ms, SwiGLU 49 → 16 ms;
- the step 1.16–1.21 → 1.07–1.11 s (wall, 5 steps each; this machine's GPU varied by about 5 % across the evening).

Against MP1b's MLX median of 1.047 s, that is about 1.04×, from MP1b's 1.16×. Not judged: MP1b's verdict stands on its frozen runs, and a new comparison would need its own frozen entry.

Checks:
- VC1's digests are identical in all five modes;
- the three bfloat16 training hashes are unchanged (`8d4c2346…`, `7ec41619…`, `c41f9a19…`).

**What's left:** products are about 88 % of the step (957 of 1,090 ms of kernel time). The output layer alone (896 × 151,936) is about 105 ms forward and as much backward.

## The website, the community run's signed switch, and new icons (2026-11-06)

The owner asked for three things: a website on GitHub Pages in the app's own look, with the benchmarks; a way for Kansai
Odysseus 1.0, the community run and KansaiML's global test fire, to appear only when they say so; and quality icons made
with ZMode, their own 2.5D sprite editor.

**The signed switch** (`python/kansai/community.py`, `kansai community`, `tests/test_community.py`).
- **The key:** the owner holds an Ed25519 key made on their Mac (`kansai community keygen`, `~/.kansai/owner/community.key`, 0600).
  Its public half is `community.OWNER_KEY`, built into every copy of KansaiML and into the website.
- **Opening the run:** `kansai community announce` signs an announcement (run, status, summary, opening time, how to join, host,
  links) and writes `docs/community.json`. Publishing that file opens the run.
- **Who checks:** the website, `kansai community` and the app each check the signature against the built-in key before
  showing anything. A copy of the site, a hijacked address or a man in the middle can't open a run and lure volunteers to
  its own host.
- **The format:** `{format, key, payload, signature}`. The signature covers the payload text's UTF-8 bytes exactly as
  written, so nothing is re-serialized before checking, and the payload is parsed only after it checks.
- **Ed25519 itself** is RFC 8032's reference algorithm in plain Python, because the standard library has none and a verifier
  mustn't need anything installed. It matches the RFC's three test vectors: keys, exact signature bytes, verification
  (about 10 ms each). The page carries the same algorithm in JavaScript, with BigInt and Web Crypto's SHA-512.
- **What's refused:** a swapped host, a forged, malformed or out-of-range signature, a wrong format, an oversized file and
  an expired announcement, in Python and in the page. With nothing announced, the real address answers 404, and the
  command says "hasn't been announced yet".
- **Privacy:** nothing is fetched in the background. The app checks only when someone presses "Check whether it's open",
  and PRIVACY.md now says so.

**The website** (`site/` builds `docs/`).
- **Same materials as the app:** titles in the app's 5×7 pixel face, drawn as SVG with its one-pixel shadow. Panels,
  buttons, wells, chips and the rail's selection are 9-slice SVGs of the app's `PixelFrame` in its palette, and the
  ground carries the app's Bayer-dithered band.
- **Layout:** a sidebar rail like the app's on desktop, and a tab bar on a phone.
- **Numbers:** every benchmark figure, and the ledger's 111/32/46, is read from the verdict files and RESULTS.md at build
  time.
- **The community section** is empty and hidden until a signed announcement checks; its rail item appears with it.
- **Checked in the browser** at 1440, 800 and 375 px:
  - a genuine announcement, signed with the real key in a preview copy only, renders;
  - a tampered one stays hidden;
  - nothing overflows sideways.
- **A frame bug found and fixed:** stray line segments appeared at the middle of every panel edge. The cause was the 9-slice
  corner slices being smaller than the inner rings' stepped corners (inset plus two steps), so the stretched edge slices
  weren't uniform. The build now asserts that each corner slice is large enough.

**Icons.**
- **New icons:** four, in the app's art script (`app/art/build_art.lua`): chart, book, globe and branch, each with a red
  tile. Re-running the script first reproduced all 44 existing sprites pixel for pixel, so no hand edits were lost.
- **ZMode animations:** the logo tile and the Odysseus emblem, each as a flat slab with a thin edge, swaying 28° either way
  with an 8° tilt: 24 frames at 12 fps, a seamless loop (`site/zmode_sprites.sh`).
- **Spin tried first:** a full 360° turn showed glitches near edge-on, and depth taken from the artwork extruded the white
  strokes into streaks, so the sway replaced it.

**The app:** the empty Runs page and the About dialog have the check button, and show a verified run's details with
"Signed by KansaiML's owner". A closed announcement looks like none. The app's self-test passes against the real
command line, and the new screen is `app/shots/03c-runs-community-open.png` (demo content).

## MP1c, a model only Kansai fits, and a faster product kernel (2026-11-07)

The owner asked for a model that only Kansai fits, then a speed improvement. First, 30 GB of the internal disk was freed
(caches, installers of installed apps, unused models, with the owner's approval). The new model went on the external SSD.

**Choosing the model.**
- **The GPU's limit:** macOS lets the GPU use at most 16 GiB of this Mac's 24 GB (Metal's recommended working set). A 7B
  model's bfloat16 weights alone are 14.2 GiB, so nothing can fine-tune one here.
- **The pick:** Qwen2.5-3B. Scaling from MP1b's measured peaks predicted about 14 GiB for Kansai and about 28 for MLX's
  standard LoRA setup. It's under the Qwen Research License, which the owner accepted for the test.
- **The other apps:** the first smoke run didn't fit even for Kansai. Safari's 22 page processes held about 11 GB, so the
  owner's apps were closed for the day's runs.

**MP1c (frozen; PASS, KANSAI_PROTOCOL.md).** MP1b's recipe ran unchanged on the 3B model.
- **Standard setups:** Kansai trained in 14.15 GiB at 5.68 s per step. MLX's and PyTorch's overflowed into swap during
  their first step, on both attempts.
- **With gradient checkpointing,** both of the others fit: MLX in 12.48 GiB at 6.67 s, PyTorch at 9.24 s. All three ended
  within 0.011 % of each other.
- **What a reader should take from it:** Kansai fits by default, and it is faster than the others' way to fit. It is not
  the only framework that can.
- **A rule fixed before any measured run:** the queue's memory gate first counted the model's own file cache as used, and
  it stopped the queue before its first run. It now counts memory that no program holds.

**The product kernel.** After MP1b's speed work, Kansai's MP1b step was 1.12 s today; products were 87 % of it.
- **Measuring first:** a per-shape comparison with MLX's matmul on MP1b's shapes showed MLX's kernel 15–27 % faster on the large ones. That
  is where the gap was.
- **No help on their own:** prefetching the next tile's reads, a swizzled grid (so a block of the second operand is reused
  from cache), and an aligned variant without bounds checks.
- **The change that paid:** 16 values of k per tile instead of 32, giving 5.1–5.4 TFLOP/s against 4.6–4.9. With it, the
  three changes above did help on the real step: 1.082 s with none of them, 1.03 s with all three.
- **Tried and removed:**
  - float32 fragments: exact, but 5 × slower on this matrix unit;
  - per-lane fragment reads: no faster than `simdgroup_load`;
  - 64 × 128 tiles: 12 × slower, as 32 accumulators per SIMD group spill;
  - k-steps of 8 and 32: slower.
- **Bits:** k still runs 0, 1, …, K − 1 in order through every accumulator, so nothing rounds differently.
  - The library's self-check against the CPU's in-order chain passes, now with two more aligned cases.
  - The three bfloat16 training hashes are unchanged (`8d4c2346…`, `7ec41619…`, `c41f9a19…`).
  - VC1 is identical in all five modes, and the suite passes 92 of 92.
  - Kansai's MP1b losses repeat MP1b's frozen seed-1 run bit for bit, so neither round of speed work changed any arithmetic.
- **Result:** 1.12 → about 1.03 s per step in development.

**MP1d (frozen; PASS).** It reran MP1b's Kansai and MLX arms side by side, in alternating order.
- **Speed:** Kansai 0.964 s against compiled MLX's 0.990 s, so **1.03 × MLX's speed**. Kansai was faster in every seed.
- **Bits:** every one of the 600 training losses, and every validation loss, equals MP1b's frozen runs exactly.
- **What the code did:** MLX's own step was 0.95 × its MP1b time, so the quiet machine accounts for about 5 % of Kansai's
  1.210 → 0.964 s, and the code for the rest.
- **Also seen:** MLX's losses repeat MP1b's exactly too.

**The website** now shows MP1d and MP1c from their verdict files. MP1a stays beside a short note on where the speed
came from.

## Version 1.0.0 (2026-11-07)

The owner set the version to 1.0.0 for the public release.

**What changed:**
- `pyproject.toml` (with the PyPI status "Production/Stable"), the command line's fallback, the app's and installer's
  build defaults, and their demo screens.
- The website's footer now reads the version from `pyproject.toml` when it builds.
- The app's community-run line no longer says the run opens "when KansaiML is released": it opens once it's announced.

**Before publishing, a full check:**
- **Tests:** the suite passes 92 of 92; VC1's exactness check is identical in all five modes.
- **Packaging:** a wheel built the way CI builds it (`kansaiml-1.0.0`) installs into a clean environment, trains XOR there
  outside the source tree, and `kansai --version` says 1.0.0.
- **The app:** it builds at 1.0.0 and its self-test passes against the real command line. All 23 screenshots were
  re-rendered from the bundle.
- **The installer:** its end-to-end test passes 53 of 53 checks. Its 10 screenshots were re-rendered.
- **Files:** all 300 Python files parse, all 764 JSON files load, the shell scripts' syntax checks pass, the 4 workflows
  parse, and no relative link in the docs or on the built website is broken. Every pinned GitHub action points at a real
  release.
- **Privacy:** no keys or tokens, no model weights, the owner's key appears nowhere, and the private plan stays out of the
  repository. Two old scripts named the owner's private services; they now don't (`run_r2.sh` reads the labels from a
  local file), and the protocol records both edits.
- **Frozen files:** MP1b, MP1d and CR1 (after its clarification) match their hashes. MP1a's harness gained a flag after
  its runs, and MP1c's library was rebuilt after its runs, both as recorded.

## Track VC: training anyone can check, and a referee that needs one step

The owner asked what could make KansaiML revolutionary. My answer: none of its ideas is new, but three directions could matter, and all three rest on Kansai's bit-exact training:
- **Many machines as one cluster,** with modules trained apart and combined (Branch-Train-Merge, DiPaCo).
- **A model anyone can audit** by replaying disputed steps.
- **Knowledge that can be deleted exactly** from a store beside a small core (SILO, memory layers).

Checking the field before answering corrected me. I had said nobody verifies volunteer work exactly, but Gensyn's Verde does that on GPUs, at about 60 % extra cost, and Nous Research's Psyche trains across the internet. So what Kansai could add is narrower: Macs, exactness built in rather than added, and an open run with no blockchain.

The track is frozen in the protocol (VC1–VC4, plus VC5–VC8 planned). Tonight:
- **VC3 passed.** `kansai.verify` is a state hash over weights and Adam's state, a binary search over two machines' hashes, and a referee that replays one step. It caught 40 of 40 cheats of four kinds at their own step and never blamed an honest machine, always with 7 hash requests a side and one replayed step. Honest machines on 1 and 8 threads agreed at all 65 states.
- **VC1's bar A holds so far** for the CPU and GPU paths: the same bits on every run, and across thread counts.
- **The hard question is still open:** do *two different* Macs agree? Kansai's large matrix products go through Apple's Accelerate on the CPU and MPS on the GPU, which may run different code on different chips. Kansai's own loops (the portable build) are fixed in the binary, but at about 80 s a step they're far too slow to use. So a fast fixed-order kernel is likely the real work, and VC2 sets its bar at Verde's 1.6×. Answering VC1 needs a second Mac.
- **VC4 is queued after KD1:** modules that never communicate against one model at equal compute.

## Security 5: checking this machine instead of scanning it, and trust that's earned

The owner asked whether KansaiML should search a computer for malicious software and refuse to let it join if it finds any. I advised against it:
- **It would prove nothing to a run.** A member who wanted to cheat would run a changed copy that reports itself clean.
- **It would break the privacy promise.** PRIVACY.md says a host learns nothing outside a short list, and a scan of a member's files contradicts that.
- **Antivirus is its own craft,** and a weak one gives false comfort.

A run is protected by what it accepts, and a member by nobody else being able to tamper with their KansaiML. Four pieces do that:
- **`kansai doctor`.** It checks only KansaiML's own files and process.
  - Critical: running as root; `~/.kansai` or a secret in it readable by others; a symlink in it; KansaiML's code or its Python writable or owned by another user; `DYLD_INSERT_LIBRARIES`; a `PYTHONPATH` folder others can write to.
  - Warnings: `PYTHONSTARTUP` or `PYTHONINSPECT` set; a joined run without a well-formed pinned certificate.
  - `join`, `host` and `work` refuse while anything critical is found. `--unsafe` goes ahead and says so, and `--fix` repairs permissions without deleting anything. On this Mac it found nothing.
  - It found a real bug: `os.makedirs` creates intermediate folders with the default 0755, so the folders it made in `~/.kansai` (jobs, models, a run's folder) could be listed by other users. They're now closed explicitly.
  - Its own test found that it followed a planted symlink when reading a pinned certificate. It no longer does.
- **Every file from a host is checked before use** (`kansai.scan`). The GGUF reader now has hard limits on its header, keys, tensors, strings, arrays, nesting and dimensions. safetensors offsets must fit the file, and JSON is size- and depth-checked before parsing. Hostile files built to exhaust memory or the parser were each refused in under 2 seconds, and a download that fails is deleted.
- **Probation.** Results used to be sampled from the start, so a machine falsifying one window got through more often than not (5 times in 9, with 4 of 9 windows rechecked). Now every window is checked until a machine has 5 results accepted, and again for a week after any rejection. In the test, a new machine that falsified one window of its first result was caught.
- **Bans.** `kansai ban WHO|ADDRESS` keeps an address, or every address a user joined from, out of the run. An IPv6 address counts as its /64. The ban is checked before an invite is even tried. The list holds keyed pseudonyms, and `forget` leaves them, since erasing them would lift the ban. PRIVACY.md and the Odysseus notice now say so.

The collaboration and security suite (10 test files) passes.

## Kansai Odysseus 1.0: a plan, a look, and keeping a privacy notice true

The owner wants to host a public run when KansaiML is released, to train its first community model: Kansai Odysseus 1.0. Its plan (`ODYSSEUS.md`, kept out of the public repository for now) works out how big that can be. Kansai trains at an estimated 3 TFLOP/s per Mac (2.5 measured on a small model, 4.7 on large matrix products). A compute-optimal model costs 6·N·D operations on 20 tokens per parameter. 350 M parameters is the size every 16 GB Mac can train, and it finishes in about a week with 20 volunteers at half their power. 1 B needs 32 GB machines and about six weeks; 7 B would take years. The quality to expect is GPT-2 Medium's. What's new is who trains it.

The plan's gates come before any of that: DL1 tonight, then DiLoCo between real machines (DL2), and DL3, the most important for a public run: what one dishonest volunteer can do to the model, and whether clipping, a trimmed mean and replaying sampled rounds stop it.

A public run is a service, so it needs terms and a privacy notice. Drafts are in `odysseus/` for a lawyer to check. Writing the notice exposed two promises the software couldn't keep:
- **IP addresses for a limited time.** The audit log is append-only, with each entry holding the previous one's hash, and it stored addresses directly, so they could never be deleted. It now stores an HMAC pseudonym. The addresses themselves are in a separate file only the owner can read, dropped after 90 days.
- **Deleting a member on request.** The log only ever referred to members by random ids. `kansai forget` now erases a removed member's names, keys and addresses, and the hash chain stays whole.

The art now follows the owner's logo (assets/KansaiML.png, 80 × 80 pixels in four colours):
- **Style:** solid white shapes with a black shadow one pixel down and right, and red tiles with the logo's frame and cut corner. I measured both from the logo's pixels.
- **How it's made:** a Lua script run by Aseprite builds editable `.aseprite` sources: 33 icons as named frames with separate glyph and shadow layers, 8 tiles, and an emblem for Odysseus, a galley under a sail with the logo's K cut out of it. A second script exports them after hand edits.
- **What one look fixed:** a thin envelope, a muddled eye, and a sail that read as the character 中.

## Security 4: file descriptors, floods, and the papers a public project needs

**A host could be taken offline by idle connections.** macOS starts apps with a soft limit of 256 open files, and a host launched from the app inherits it. A few hundred idle TCP connections, from 8 addresses to get past the per-address cap, used them all up. Honest machines then couldn't connect, and the owner's next change failed to save, leaving the host's memory and its disk disagreeing (demonstrated). The host now raises its own limit as far as the system allows and keeps 256 descriptors in reserve. A save that fails now drops the unsaved change from memory too, so memory always matches what's on disk.

Three more came from reading the code:
- **Log floods.** A member re-reading a model's first chunk, or changing its key in a loop, wrote a line to the audit log and synced it to disk each time. That's about 5 GB a day of log, and a disk sync on every request. Now a download is logged once an hour, and a key can change once a minute.
- **Invite pile-up.** Anyone allowed to invite could make invites without limit, and dead ones stayed in `state.json` forever, which every change rewrites. Now each user can have 50 open, and dead ones are dropped.
- **IPv6.** The lockout and connection limits counted each IPv6 address separately, though one machine usually holds a whole /64. They now count the /64.

No terms of use or cookie policy is needed: KansaiML runs no website or service and sets no cookies, and the Apache licence is its terms. What a public project does need, now added:
- **SECURITY.md:** how to report a vulnerability, how collaboration is protected, and its known limits.
- **PRIVACY.md:** KansaiML collects nothing, and the page lists what a run's host learns about members and keeps.
- **A notice before joining** that says the same.
- **`THIRD_PARTY_NOTICES.txt`:** nanobind's BSD licence and tsl::robin_map's MIT licence require their notices to ship with any binary that contains them, and Kansai's compiled extension does. That was missing until now.

## Security 3: a white-hat pass, exploit first

This time every suspicion had to become a working exploit before it counted, and every fix a regression test. Four held up against the hardened code:

- **One unauthenticated message froze the host for 3.3 s.** Python 3.9 parses a decimal integer in time quadratic in its length. The host parses JSON on its event loop, so a hello holding a million digits stopped every other connection while it was read. A few such connections in a loop would freeze the host for good. Now no number may be longer than 20 digits, nothing before login may exceed 64 KiB, and a deeply nested message is refused rather than raising an error no one catches. The exploit now gets its connection closed in 0.01 s.
- **A viewer could break the owner's app.** Python's JSON reader accepts `NaN` and `Infinity`, which aren't JSON. One status report with `NaN` went into every member's view, and the app's strict JSON reader can't read it. Both directions now refuse them, and shares must be numbers.
- **A host could write files outside `~/.kansai` on a joining machine.** The run's name comes from the host and became a file name. A host that called its run `../../Library/LaunchAgents/com.evil` got `com.evil.json` written there. A `.json` in that folder isn't run, but the same trick could overwrite any JSON file the user owns. Names from a host are now reduced to safe characters, and every path in `~/.kansai` is checked.
- **A member that stopped reading broke the owner's moderation.** Its connection still had a reply waiting to go out when the owner made a change. The host then waited on the same connection a second time to send it a notice, which asyncio refuses with an assertion. The owner's command failed, and the rest of the notices and disconnections in that pass never went out, the disconnection of a just-suspended machine among them. Notices are now queued without waiting, and a machine that falls 8 MB behind or stops reading for 30 s is cut off.

Two more came from reading the code; neither can be shown reliably with a single exploit:
- **Thread races.** A teacher's check and a model read ran on worker threads, and from there wrote the run's state and audit log while the event loop did too. Every change to the run now happens on the loop, and only the heavy part runs elsewhere.
- **Jobs of any size.** A volunteer took jobs of any size. It now refuses one over 65,536 tokens or k = 32.

Also: invites last at most 30 days with at most 1,000 uses, and the interactive session no longer keeps invite codes in its history file. And a limit is now written down rather than left implicit: anyone who reads a run's `state.json` can join with any of its open invites, because over the network the stored hash is what a joiner proves it knows. Only a PAKE would avoid that.

A second tester took the newest code: model downloads, key changes, the app, the installer and the release pipeline. It found:
- **The installer trusted whoever controls the GitHub release.** Its only check was a checksum from the same release, and it then turns off macOS's first-launch check for the app. Releases are now signed with an Ed25519 key you keep offline (`packaging/sign-release.sh`). The installer carries the public key and refuses a release it can't verify. The build jobs lost write access; only the job that publishes the release has it.
- **Two `kansai` processes changing a machine's key at once could lock it out for good** (demonstrated). Key changes now hold a file lock and re-read the key first, and each write uses its own temp file. Twenty key changes from two processes at once left the machine able to log in.
- **The installer ran Python with whatever environment it was started in.** It now runs isolated, with a clean environment.
- **Smaller ones:**
  - A file model and a folder model could share a hash; hashes now carry what they name.
  - A cached model was used without being checked again.
  - Downloads had no size cap (now 100 GB unless raised).
  - The app passed ids from a host where the command line could read them as options.
  - `install.sh` overwrote an existing `kansai` command.

The symlink tricks it tried against downloads were all refused.

## KD1 frozen, models for volunteers, and a second hardening pass

KD1 is the test of the claim behind "hyperzip feeds the AI": does a student taught from a pack need less training? The D-series had already settled which packs teach. Top-8 labels, the format volunteer jobs produce today, kept almost none of the gain (D1, D2b-tail8). The teacher's 4-bit hidden states, or product-quantized codes at 64 bytes per token, kept about 90 % (D3c). A teacher about 3.7× the student's size taught best (D5-M, 0.28 nats better than plain training). None of them measured training saved. KD1 trains students from D5-M's pack on a half, a third and a quarter of the steps, against plain training on all of them. It passes if half the steps does at least as well. It's queued after R2.

If it passes, volunteer jobs should switch from top-8 labels to that format. That isn't built yet, and shouldn't be until KD1 says it's worth it.

Volunteers can now fetch the model their jobs need from the host, over the same session, in checked chunks they can resume. Only formats Kansai reads without running anything can be shared: pickled PyTorch files can run code when loaded, so a run can't publish them. The machine checks the host's file list again before writing a byte, writes only inside its download folder and never past a file's listed size, and checks every file's SHA-256 and then the whole model. A test plays a hostile host sending `../../.zshrc`, extra bytes and corrupted data; all are refused. `kansai work --model auto` fetches the run's teacher by itself.

The second hardening pass:
- **Ciphers:** TLS 1.2 is limited to forward-secret key exchange with AES-GCM or ChaCha20. Apple's Python ships LibreSSL 2.8.3, which has no TLS 1.3.
- **Secrets:** machines replace their secret every week. The new one is written down before the host is told, so a crash in between can't lock the machine out; a test crashes it on purpose.
- **Jobs:** a machine holds one job at a time, so nobody can take the whole queue. Three results failing their check within a day suspend the machine on the owner's authority.
- **Limits:** a machine may have 4 sessions open and make 200 requests a second.
- **Logging:** model downloads are logged.

Keychain storage for secrets is still not done. The macOS Keychain asks the user before a program reads an item, and it can ask again whenever Python's path changes. An unattended `kansai work` would then stall on a dialog nobody sees. Secrets stay in files only you can read, as SSH keys do.

## Collab 3 and J1: machines join over the network, a command line, and the first volunteer work

The network part waits on DL1 only where it moves weights. Joining, identity and permissions are the same whatever DL1 says, so they're built now (`kansai.net`). A host serves a run over TLS with a certificate it makes for itself. A joining machine never sends its code: the host sends each open invite's salt, and the joiner proves it holds the code with an HMAC that also covers the certificate it saw. The host then proves the same back. A machine in the middle with its own certificate fails both checks. The test builds exactly that, a relay that reads everything, and the join through it failed while the code itself never showed up in what the relay saw. After joining, a machine pins the host's certificate and sends nothing to any other. Every request is checked against the machine's permissions at that moment. Suspending or removing it closes its connection at once, and a run that moves to another server sends its machines there.

What protects a code: anyone who connects can try guesses offline, at one 100,000-round PBKDF2 each, so about 10^20 hash operations for a 15-digit code that's single-use and expires in a day. A proper short-code key exchange (SPAKE2) would leak nothing at all, but Python's standard library has none, and I'd rather not write one.

`kansai` is the command line. With no arguments it opens an interactive session like Claude Code's, with a box, a context line and commands with or without a slash. Hosting runs in the background there while you keep typing. Every command also takes `--json` for scripts and for the app.

J1 is the first work a volunteer can do without syncing: label text with a teacher model's top-k next-token log-probabilities, for distillation. A job is data in a fixed binary format, and the result comes back in one. The host recomputes a random sample of windows from every untrusted result. With half of a result's windows falsified and 4 of 9 rechecked, it caught 37 of 40, about what 1 − 2⁻⁴ predicts. `kansai work --model PATH` takes jobs, runs them within the machine's limits and hands them in. Accepted labels pack into a hyperzip file for training. Whether they make training faster here is an experiment still to freeze.

Linux: Kansai's C++ already fell back to plain loops wherever it used Accelerate, so a Linux build needed only OpenBLAS wired in and a bindings fix. `KANSAI_PORTABLE` builds that path on this Mac, into its own folder so tonight's runs kept the real build. 63 of 65 test files passed. One test assumed a GPU and now skips without one. The other asserts a speed gain that slow plain-loop matrix products drown out. The resource limits read `/proc` on Linux. CI builds and tests it on Ubuntu from the next push, without failing the workflow until it has passed once.

Installing: `packaging/install.sh` makes a private environment, installs `kansaiml` and links `kansai` into `~/.local/bin`, without root. It worked here with Apple's own Python on a hand-assembled wheel. The Debian package, the apt repository script and the Homebrew formula are written but can't be tested on this Mac. Publishing any of them needs the owner's accounts and a signing key. The package is now `kansaiml` on PyPI; the import name stays `kansai`.

R2 is ready to run. Its open details are frozen in the protocol: prompt 0 calibrates the speed model and prompts 1 and 2 are judged, the float64 reference covers 48 sampled positions, and YaRN's two settings are scored on 512 held-out tokens. Decoding one K2 expert in float64 takes 0.54 s, so checking every position would have taken about 8 hours. The decoding now runs on several processes, and the sums run in the same order, so the result is bit-identical (checked). A dry run on GLM-4.7-Flash found three bugs before K2 ever ran. The float64 pool's processes re-ran the script. In zsh, `log` is a built-in, so the USB-reset check read nothing. With `/usr/bin/log`, it matched its own command line, the same trap as this morning's `pgrep` stall.

The Mac app and its installer (`app/`, `installer/`) use a pixel look in five colours of red. The app is a front end to `kansai --json`, so it can't drift from the command line. The installer downloads a release and refuses it unless the SHA-256 matches. It installs the app, makes a private Python environment for the command line, and links `kansai` into `~/.local/bin`. Its end-to-end test passed 32 of 32 checks against a fake local release, and the app's live check against the real command passed 25 of 25. Neither has been used in a real window yet.

Then a security review, by a fresh reviewer told to attack the network layer, membership, jobs, command line, app and installer, and to report rather than fix. It found three serious holes, each shown with a working script:
- A member could lift the owner's suspension of one of their machines from another of their machines, so suspending a machine did nothing.
- One status report of a megabyte from any member made every `members` answer too big to send. Every moderation command looks members up first, so the owner couldn't even remove the attacker without stopping the host.
- Invites made by an admin kept working after that admin was removed.

Restrictions now remember who placed them and come off only by that person or someone who outranks them. Status reports are a few hundred bytes of known fields, and an answer that's still too big becomes an error rather than a dropped connection. An invite works only while its maker could still make it.

The smaller findings are fixed too:
- Wrong session secrets used to count toward the invite lockout, so they could lock out everyone behind one address; they no longer count.
- A hostile host can make a joining machine do at most 32 million rounds of key derivation (about 10 s), not 11 minutes.
- Names must be printable, and anything printed from another machine is stripped of control characters, so no terminal escape codes can come through.
- Discovery answers with the port alone, once a second per address.
- Redirects can't point at link-local or loopback addresses.
- There are connection caps.
- Run files are created readable only by their owner.
- The workflows' actions are pinned to commits.
- The install script builds from GitHub until someone registers `kansaiml` on PyPI, since until then anyone could.

The reviewer's own scripts are now refused. The GGUF reader, the job formats, TLS, the installer and the app's way of running commands held up.

Writing the fixes had a bug of its own: the discovery rate limit used 0 as the time of "no answer yet". On this Python the monotonic clock starts near zero, so that blocked every first answer. The test caught it.

Bugs and lessons along the way:
- A host started in the background by a shell ignores Ctrl-C (SIGINT), so three of my test hosts outlived their tests. `host` and `work` now also stop cleanly on SIGTERM, and on SIGINT even when started that way.
- macOS's LibreSSL writes `-newkey ec` keys with explicit curve parameters, which no TLS server accepts ("no shared cipher"), so hosts use RSA.
- My first `members` showed a command-line call as an online machine; "online" now means a machine that's reporting.
- One of my tests swallowed its own assertion; fixed before it could hide anything.

## Collab 2: how much a machine gives, and the first test that matters

Volunteers need control over their own machine before they'll lend it, the way BOINC has offered for twenty years. `kansai.resources` gives the machine's user ceilings for CPU, GPU and memory. In adaptive mode those shrink to what other programs leave free, and below a floor Kansai pauses, resuming only once it's a margin above, so it doesn't flap. The run's owner sets a minimum and maximum of their own, for the whole run, one user or one machine. The tighter ceiling and the higher floor win. macOS can't cap one program's share, so Kansai holds itself back with a duty cycle: after each step it waits long enough to stay inside its share. A real CPU loop came out at 4.7 % against a 5.7 % limit. My first version of that test set the limit above what the loop used anyway, so it tested nothing; the second measures the loop first.

`kansai.diloco` is the training method: workers train alone for a round, then the shared weights take a Nesterov step along their average move. With one worker and the outer step switched off it matches plain training to 1e-6. DL1 asks the question everything else rests on: do 4 machines syncing every 100 steps, with a quarter of the steps each, get within 2 % of one machine taking all 7,324 steps? It's frozen and runs after tonight's queue. If it fails, the networking needs rethinking before it's built, so networking waits for it.

## Collab 1: who's allowed in

Dense 1T can't be trained on one Mac by anything known, and the only lever that moves it by orders of magnitude is more machines. So KansaiML starts on training across machines, beginning with who may take part, since that's needed whatever the training method turns out to be.

`kansai.collab` keeps a run's members. The owner makes invites: 16-digit codes, four groups of four, single-use, with an expiry and a role. The last digit is a check digit, so a mistyped digit is caught on the spot. The host stores only a slow salted hash, so the code can't be read back, and a source that sends five wrong codes in a minute is locked out for ten. Once in, a machine is known by its own key. Roles run owner, admin, trusted, worker, viewer, and the owner or an admin can grant or take away permissions for a user or a single machine. Nobody can change someone of their own rank or give away a permission they don't have. Every change goes into a hash-chained log.

The tests caught two of my bugs: `grant` let an admin hand out a permission admins don't have, and saving reordered the members. Both are fixed. Nothing goes over a network yet. The next steps are the training method (DiLoCo-style, simulated on this Mac with a frozen bar), then two processes talking over localhost, then two real machines. Volunteers' machines will only ever receive data in fixed formats, never code to run.

## R2g: K2's router checks out on real weights, and a bug turns up in the checker

GLM-4.7-Flash has the parts of K2 that V2-Lite lacked: the sigmoid router with its selection bias, the q_a/q_b query, and the newer file layout for latent attention. Kansai's exact mode matches an independent float64 model of the file to 3.6e-12 nats, and its int8 mode is as close to that model as llama.cpp is. The router, bias and attention are right at 30 B parameters, on trained weights.

The float64 model is what broke. It had never seen a float16 tensor, and the dequant helper it fell back on returned zeros for unknown formats instead of failing. That's fixed: it raises now. It also read the absorbed head widths where the newer layout keeps the per-head ones under `_mla` keys. Kansai's loader already did this correctly, but K2's file uses the same layout, so this bug would have stopped the reference in the K2 run. Finding that in minutes on a 12 GB file is why R2g was there.

Two process mistakes from the same day, both cost time only. The queue sat idle from 01:59 to 08:23, because each script waited for its predecessor with `pgrep -f` on names that also appeared in its own launching shell's command line, so it waited on itself. It now runs from a script file. And three new test names, X1, S1 and P1, were already taken by October tests, so they're now MX1, ST1 and LP1. Then memory: with the other large process up, MX1's expert arms and the float64 head pushed swap past their limits and were stopped. With it paused, both run.

## F1, F2, ST1: faster than MLX; float16 and Strassen don't pay

MLX is Apple's own framework, and the obvious thing to compare against on this machine. On the same two transformers, with the same step and parameter counts, Kansai's GPU step was 1.71× faster on S and 1.45× on M, and 1.37× and 1.16× faster than PyTorch-MPS. The bar only asked for 0.8×. Two things temper it: the timings swing by about 20 % from run to run, and MLX was used without `mx.compile`, as an ordinary user would write it.

Float16 was meant to be the big cheap win. It isn't, at these sizes: MLX gained 1.24× and 1.15×, and PyTorch got slower. The steps aren't limited by float32 arithmetic, so narrowing the numbers doesn't help much. No float16 kernels get written.

Strassen lost everywhere: at 4,096, 0.24× plain matmul's speed on the GPU and 0.66× on the CPU. That should have been expected before the test. One level saves an eighth of the multiplies, so the most it can give is 1.14×, and the extra additions cost more than that. The "5× at K2's width" I'd quoted was the asymptotic exponent, which only applies far below any size where a level pays.

So the speed Kansai has comes from wasting less, not from doing less arithmetic.

## L1: hyperzip gets a job

W1 closed off compressing weights, so hyperzip now holds text. `kansai.library` stores passages in small xz blocks with a BM25 index beside them, all in one `.hzip`, read through the budgeted reader. 540 MB of WikiText became 250 MB including the index, and a search takes 90 ms from the SSD.

Qwen3 filled in blanked years from random Wikipedia sentences 36 times out of 100 from its weights and 98 with the library. It was never right alone and then wrong with help. That's the first thing here that gives a model knowledge without any training: 199 s of indexing.

The script's verdict says FAIL. I had measured the wrong peak: its footprint reading includes the build, 2.11 GB against a 2 GB limit on searching. A fresh process searching the same queries peaks at 0.14 GB. I noted this before the model's results came in and recorded both.

The test was easy, though. Each query nearly repeats the sentence it came from and the answer was always in the library, so this shows lookup and reading work. The next test should rephrase the questions and include ones the library can't answer. And 46 % isn't "TBs into GBs": 1 TB would become about 464 GB.

## Reading K2's own code: one real mismatch

K2's modeling code is public, `modeling_deepseek.py`, and its class is DeepSeek-V3's, so there's nothing to reverse engineer. I read it against ours anyway, because every check so far had been against llama.cpp, and that can't catch anything llama.cpp shares with us.

It caught one. The published config sets YaRN's two betas to 1.0. The GGUF doesn't carry them, so we use 32 and 1, the values I wrote to follow llama.cpp. Eleven of the 32 rotary frequencies come out different, at every position after the first. I don't know the size of the effect or which setting K2 was trained with, though the config is the better guess. Cross-entropy on real text will settle it once the weights are here, so that's now reported in R2.

The rest I read agrees. The other thing worth noting is that the published code can't train K2 at all: the router asserts `not self.training`. So the code tells us what K2 is, not how it was made.

## W1: hyperzip can't speed up K2's weights

The obvious job for hyperzip on K2 is to shrink what crosses the slow link. It can't. On samples of real Q2_K expert blocks, the best arm saved 5.4 % and cost more in decode time than it saved in reading, for 0.79× the raw speed. The two-bit codes are 80 % of each block and sit at 0.973 of their raw size under order-0 entropy, so nothing fast will get far: the bound for the whole block is 1.07×.

This is what you'd expect, since quantizing to 2 bits has already removed the redundancy a compressor looks for. So hyperzip's job should be compressing what's still compressible, which means text, and choosing what to keep, not squeezing weights.

## R2f again: it was the converter or its cable, and the cost model holds

The drive's box cable had reached the Mac through a converter to USB-C. A plain USB-C to USB-C cable rated 10 Gb/s ended the resets: none over the whole 25-minute run. I can't say whether the converter or the box cable was at fault, and it no longer matters.

The rerun passed all four checks with the script unchanged. The prediction for V2-Lite on the SSD was 1.255 s per token and the held-out text took 1.259 s. That closeness is partly luck, since the same formula is 11 % off on the internal disk, but it's what R2e was missing: each file's own read speed. So the cost model is now frozen for R2.

The drive itself is slower than I'd been saying. I had been using about 1 GB/s for 10 Gb/s. Measured, it reads 0.70 GB/s sustained, 0.61 on V2-Lite's file layer by layer, and writes 0.22 GB/s. Two things surprised me. Reads settle at either 0.70 or 0.90 GB/s depending on the passes, and I don't know why. And there's no thermal slowdown, unlike the internal disk, which is a point in its favour for long runs.

What this does to the plan: K2 at 7.79 GB of experts per token comes to roughly 9 to 14 s per token, depending on a hit rate I haven't measured, with its always-read tensors already in RAM. That's an estimate, not a result. The write speed is the larger problem for R1. A 48 GB state rewritten every step takes about 3.6 minutes at 0.22 GB/s, and overlap can only hide I/O up to the length of the compute, so R1's 10 % stall bar will probably fail on this drive.

## R1a: streaming a model through disk doesn't change a bit

`OutOfCoreAdam` keeps weights and Adam's two moments in one file and at most a few layers in memory. Forward runs with no graph and keeps each layer's output. Backward walks from the last layer: load it, recompute with a graph, backpropagate from the next layer's input gradient, update, write back. One thread reads a layer ahead and another writes a layer behind.

Over 10 steps on 57 M parameters, the loss and every byte of weights, m and v matched `optim.Adam` in RAM after every step, with the threads and without. That's the part of R1 I most wanted settled, because everything later depends on it and it doesn't need the drive.

The other two numbers flatter it, so here is what they mean. The streamed run peaked at 0.64 GB against 8.21 GB in RAM, but nearly all of that 8.21 GB is the graph of 34 layers, not the model, which is only 0.69 GB of state. So the saving here comes from cutting the graph into pieces, and the model is too small to show streaming's saving on the state itself. That 8.21 GB also broke my own 6 GB limit and pushed the machine into swap, which I hadn't sized for when I froze the model. Stall was 1.1 % against 44 % in line, on an internal disk much faster than the compute needs. R1 proper still has to show that at 2× RAM on the external drive.

## R2f: the SSD arrived and keeps dropping off the bus

The frozen plan was to write 64 GB, read it for five minutes and rerun the cost model from the drive. It never got past copying the first file. 14 GB took about 9 minutes, 0.03 GB/s on a 10 Gb/s link, and reading it back gave an I/O error at the first byte.

The kernel log explains it. The drive's USB connection was resetting from the moment it was plugged in: 15 resets before any load, then 21 to 46 a minute during the copy. The drive never disconnected in Finder during the copy, so nothing looked wrong from the outside. The run counts as INVALID and will be repeated unchanged.

Swapping things narrowed it down. A second cable only linked at 480 Mb/s, with no resets, and the samples I read back matched the original at 35 MB/s. The first cable reset at 10 Gb/s on both a back and a front port, and on the front the volume wouldn't even mount. So it isn't the port. It's that cable or the drive at full speed, and a third cable rated for 10 Gb/s would tell them apart.

The link speed matters even once this is fixed. 10 Gb/s means about 1 GB/s at best, against 3.6 to 5 GB/s on the internal disk, so K2 will be slower on this drive than on the internal one.

## R2e: the cache works; one file's read speed isn't another's

`WeightStream` keeps always-read tensors and recent experts in the page cache, and reads missing experts ahead on 4 threads once the router has picked. Output stays byte-identical on V2-Lite's real weights. On K2's layout, in its worst case where every expert misses on every token, a token takes 2.98 s against 5.57 s on a plain mapping.

The cost model got K2 right: 2.90 s predicted, 2.98 s measured. It missed V2-Lite by 32 % against a 30 % bar, so R2e is a FAIL and the model isn't frozen for R2. The bar told the formula to use K2's read speed for V2-Lite's file. K2's file read at 4.32 GB/s and V2-Lite's at about 3.2 in the cache's hands. The hit rate wasn't the problem, 40 % calibrated and 42 % held out. R2f asks the obvious follow-up, using each file's own speed, on data I haven't seen.

Two things I can't explain yet. Experts 0 to 7 of the K2 file read at 3.6 GB/s and experts 8 to 15 at 5.0, every pass. And R2d's fall from 5.0 to 3.2 GB/s over 40 s didn't appear this time, so what I called throttling may have had another cause. The other large process was stopped for this run and running for that one, which is a lead and not a finding.

## R2d: K2's compute is small; reading is the cost

The cost model for R2 was a scaled-up guess, so I measured it instead. R2b's sparse copy has K2's real headers, and its holes can be filled: 15.6 GB of random blocks, in each tensor's own format, covering everything a token reads plus eight experts per layer. That gives a real 1.026 T layout, running real tokens at a 0.87 GB footprint. The output is meaningless, but the arithmetic has K2's true shape.

Compute is 0.71–0.73 s per token. That looked too fast, so I checked it: the kernels run eagerly, match a float64 product to the 0.7 % int8 rounding should give, and do about 200 G weights/s on 2-bit weights. Exact activations are about 20 times slower, which is why they stay a checking mode.

The frozen predictions both missed. I also told the owner to expect about 19 s against 2.3 s per token, from a single-thread probe; the real figures are 6.92 s with page faults and 5.17 s with read-ahead. Kernels fault in from many threads at once, so the penalty is far smaller than one thread suggested. The read-ahead prediction missed for a more useful reason: this disk reads 5 GB/s for a burst and falls to 3.2 GB/s within about 40 s, recovering after a rest. A short speed test overstates what a long run gets, so the SSD has to be measured sustained.

The slowest way of all is the one R2a and R2c used. A plain mapping with no management takes about 10.5 s per token here, because 15 GB doesn't fit in the free RAM and the page cache thrashes.

Reuse came out better for the model with more experts: 34 % hits with one token's worth of cache on Qwen3's 128, against 16–20 % on V2-Lite's 64. So K2's 384 can't be read off a trend from these two. Half a token's worth of cache is nearly useless. Reading is about 80 % of K2's time, so the next job is the cache manager, not the kernels.

## R2c: trained weights in K2's family, and a greedy test the exact model also fails

R2b could only use random weights, so this is the first time latent attention has run on a model that learned something. K2's own files are 340 GB and up, so I looked for something small in the same architecture. The obvious candidate, a 0.9 GiB file with K2's exact tensor layout, turned out to be untrained: every norm weight I sampled was exactly 1.0. DeepSeek-V2-Lite-Chat is really trained, at 13.1 GiB for the smallest file with no new kernels.

Its older layout stores one `attn_q` and one unsplit `attn_kv_b`, and doesn't normalize expert weights. Rather than add a second attention path, the loader feeds it into the same absorbed code K2 uses, with `k_b` read as the transpose of the file's rows. I checked the formulas against llama.cpp's source at the reference build first, and they are R2b's formulas with this file's numbers.

The float64 model uses the plain, non-absorbed graph, so it and Kansai reach the answer by different algebra. They agree to a mean KL of 4 × 10⁻¹² across all 192 positions. The text is real language and working code, at a 0.31 GB footprint.

R2c still failed its bar, on greedy agreement with llama.cpp: identical on 1 of 3, needing 2. All the disagreements are near-ties, within 0.068 probability at most, and the exact model disagrees with llama.cpp at 5 of the 192 positions, so it would have scored 1 of 3 as well. A test the right answer fails isn't measuring correctness, so R2 now judges against float64 and only reports greedy agreement. That amendment is logged before R2 runs and doesn't touch R2a's or R2c's verdicts.

Not covered: K2's low-rank query, sigmoid router and selection bias on trained weights, and why llama.cpp's rounding differs from Kansai's.

## T3c: growth doesn't save 17 % of the FLOPs at these sizes

Training half depth, stacking the blocks and continuing failed its bar at both sizes. S finished about 2 % worse than its baseline (+2.82 %, +1.81 %). M was close but did not hold (−0.06 %, +0.66 %), and its one win is on the seed f was chosen on. The smallest fraction tried, f = 0.2, was best at both sizes, so more time at half depth only cost loss. The gap shrinks from S to M, in the direction the source paper would predict for its far larger models, but two sizes and two seeds are not a trend. Results: KANSAI_PROTOCOL.md 12.2.

## R2b: K2's latent attention and shared experts, before any weights

Reading the real K2 headers first changed the plan. They take a few megabytes of range requests, and they contradicted several things I had assumed:

- The hidden size is 7,168.
- The router is a sigmoid, with a bias that affects only the choice of experts.
- Latent attention is stored in its absorbed form, with `k_b` and `v_b` matrices per head. The cache holds one shared key and value per position instead of one per head, about 265 KB per position across all 61 layers. Decompressing per head would cost about 5 MB per position.
- K2.6's "Q2_K" file stores its experts as IQ2_XS and IQ3_XXS.

I built `LatentAttention`, shared experts, YaRN, shard loading and a Q8_0 kernel, and froze R2b before running it. It failed all three parts:

1. **Float64 reference.** 2.47 × 10⁻⁵ against a bar of 2 × 10⁻⁵. Float32 noise reaches 3 × 10⁻⁵ on this file; I set the bar without measuring that.
2. **llama.cpp.** KL 0.08 against a bar of 0.01. This one needed real digging. On a plain-float file, with no activation rounding possible, the reading implemented here gets KL 7 × 10⁻⁵ on one layer and every alternative tried is at least 50 times worse, including rotate-half order, no YaRN and other attention scales. That is the strongest check available without real weights. The remaining gap is still unexplained. Near-ties, the bias, expert selection and activation rounding were each tested and ruled out as the cause. Random weights amplify it, but that is only part of an explanation.
3. **Real layout.** I had picked K2-Thinking after reading one shard, and shard 1 holds Q4_1 tensors. Surveying every tensor of the 2-bit files then showed K2-Instruct UD-Q2_K_XL needs no further kernels. A sparse copy of it, with real headers and holes for weights, maps 1.026 T parameters in 1.2 s at 0.76 GB.

Sparse files are a cheap way to test a 382 GB layout with 31 MB of downloads. The same survey corrected R2's estimate: about 15 GB of weights per token, not 10, and 7.16 GB of that is read every token. Results and limits: KANSAI_PROTOCOL.md 12.2.

## R2a: a real 30-billion-parameter model runs at 2 bits

R2, running a 1T model, needs an expert router and a 2-bit kernel, so R2a built both and tried them on a real file:
Qwen3-30B-A3B at Unsloth's dynamic 2-bit quantization, 11.8 GB and 30.5 B parameters. A mixture-of-experts layer has 128
experts stored one after another in a single tensor; each position's router picks 8, and only their weights are read.
Kansai maps the file in under a second and needs 0.25 GB of its own memory, with the OS paging weights in from disk.

The first run produced gibberish. The Q2_K kernel added the block's minimum where it should subtract it, from my wrong
memory of the format, and my synthetic test had copied the same mistake, so it passed. Decoded weights from the real
file showed the sign error straight away (mean 0.07, should be about 0). A test built from the same assumption as the
code cannot catch that assumption.

Fixed, it writes "Tokyo. The capital of the United States is Washington, D.C." at around 3 tokens/s. Against llama.cpp
on three prompts, the frozen bar **fails**: greedy output was identical on 1 of 3 (2 needed), though KL (0.0027) and memory
pass easily.

To find out who was wrong, I computed the model a third way: exactly, in float64 numpy, from the file's own blocks. At
the first disagreement the true model is nearly tied (" in" 0.4904, " on" 0.4860). Kansai's exact path matches it to
9 × 10⁻⁷, and its int8 path is close. llama.cpp is far further off, at 0.5857 and 0.3852, and I don't know why. That is one
position, not a general result, but it means this disagreement is not evidence of a Kansai bug. R2's bar now also uses
the exact model as a reference, because a reference that is itself off can't settle a tie.

## D8: looking up by the model's state costs more than it gives

D7's key was at most 4 tokens long, so longer context was averaged away. D8 tried the model's own hidden state as the
key, since it reflects up to the whole 512-token window. Each core got a 4-stage residual quantizer of its final hidden
state and its own file of at most 47 MB, in two versions: state only, and tokens refined by a coarse state code. The
counts were plain counts from the real text.

Both **failed**: state only gained 1.95 %, tokens plus state 4.30 %, against 6.73 % for the ordinary file, and neither
beat it on any core. The token control reproduced the reference file exactly, and the shuffled controls gained nothing,
so these are real numbers.

A diagnostic with no size limit, on validation, shows why. Adding state levels to the reference's own token contexts
does help, by about 0.7 points on every core, but it doubles the file to 95.8 MB for 8.01 %. Keeping more token contexts
reaches 8.75 % at 70.2 MB. So the state carries real information, just less per byte than exact wording.

For now, exact token contexts are the best use of a knowledge file's bytes that we have measured. D7 and D8 both tried
to make small files smarter, and plain counts in a bigger file beat both.

## D7: a teacher's predictions are not better knowledge-file content

D5 and D6 said a small core cannot hold what a large teacher knows, so D7 tried the memory side. It kept the 47 MB
knowledge file's layout but replaced its counts: at each occurrence of a stored context, the teacher's whole predicted
distribution went in, instead of 1 for the token that actually came next. The control, using the real next token as the
"teacher", reproduced the ordinary counts exactly, so the pipeline did what it was meant to.

Both teachers **failed**: L's file gained 3.85 % and M's 2.73 %, against 6.73 % for hard counts, and neither beat the
reference on any of the four cores. On D5-M's distilled students, the hard file also stays ahead (3.702, against 3.803
and 3.841).

A diagnostic after the verdict split the loss in two, on the validation split and the same contexts:

- Most of it is a weakness in the design I froze. The teacher's probability on tokens the file doesn't store was thrown
  away while the totals stayed the same, so at order 4 the stored tokens hold only 65.6 % of the mass. The rehearsal
  didn't check this, and it should have. Scaling the mass back up takes the gain from 4.31 % to 7.02 %.
- The rest is real. With that fixed, L's counts still lose to hard counts, 7.02 % against 8.42 %, and a half-and-half
  blend reaches only 7.19 %.

The likely reason, not measured directly: hard counts record what this text actually did, which a core doesn't already
know, while a teacher's averaged predictions are closer to what a core already predicts. For the trillion-parameter
track, a 4-token count table is the wrong place to keep what a large model knows.

## D6: a teacher assistant does not get past the student's capacity

D5's capacity gap has a standard remedy: a teacher assistant of intermediate size. D6 trained one, an M model that
learned from L's full distribution on A+B. It was identical to D5's M teacher in every other way: the same initial
weights and the same batches (step 0's loss matched to the digit).

The first step worked. L's teaching made the assistant 0.073 nats stronger than an M trained on data alone (test
3.279 against 3.352), and its pq64 pack is as close to it as M's is to M. The second step did not. Its S students
score 3.9311 against D5-M's 3.9050, better in only 2 of 4 seeds: a **fail**.

Put next to D5, the picture is plain. Teachers from S (3.737) to L (3.093) leave the S student between 3.905 and
3.954, inside the seed spread. A 1.85 M-parameter student takes in about 0.25-0.28 nats from distillation here,
whoever teaches it and by whatever route; the limit is the student's room, not the teacher's knowledge. (D5-M's own
0.026 margin is of the same size as D6's seed noise.) For the trillion-parameter track, that moves the question from
"how to pack a big teacher" to "where a small model keeps what a big one knows": a larger core, or the memory side,
which is what the Protocol's design assumed.

## D5: a stronger teacher helps a small student, up to a point

Distilling a 1T model into a pack only pays if a stronger teacher teaches a small student more. D5 trained two new
teachers exactly as the S teacher had been: M (6.9 M parameters) and L (29.5 M), on A+B. Each wrote a pq64 pack of the
same size as D3c's (64 bytes per token, 1.92 GB), and four size-S students trained from each.
- **M passes:** its students score 3.9050 against the S teacher's 3.9310, better in 3 of 4 seeds. That is 0.282 nats
  over plain training, the best distillation result so far, although its pack is ten times further from its teacher
  (KL 0.122 against 0.013).
- **L fails:** 4.0762, worse in every seed. A fixed 64 bytes has to hold 512 values (KL 0.48).

The diagnostic, decided before D5 ran, separated the two possible causes. Students trained on L's full distribution,
no pack at all, scored 3.9541: no better than the S teacher's full-distribution students (3.9462), although L is 0.64
nats stronger. This is the capacity gap the distillation literature describes: a 1.85 M-parameter student cannot take
in what a 16× larger model knows, and the L pack loses 0.12 nats on top. A teacher about 3.7× the student was the best
measured, and it works through a pack.

For the trillion-parameter track this is a design constraint, not a dead end. A 1T teacher cannot be distilled
straight into a small core and pass on its extra knowledge. The ways around it can each be tested here: a chain of
teacher assistants, students that grow with the teacher, packs whose budget grows with the teacher's width, and
putting the extra knowledge into the memory side (knowledge files, the slot store) rather than the core.

## E1b: the CPU and GPU together, and Kansai faster than PyTorch on an idle GPU

Retrying E1 on the fast GPU path first meant changing its bar. Two engines working side by side can at most add their
throughputs, so the speed-up over the GPU alone is capped at 1 + t_GPU/t_CPU. With T2's slow GPU that was about
1.8×; with T2b's, about 1.3×. E1's 1.5× bar was unreachable by arithmetic, so E1b was frozen at ≥ 1.15× on both
configs (half the ideal gain), with E1's grades reported beside it.

A development profile of E1's own script showed why combining did not pay, and none of it was hardware:
- *The Python lock.* The GPU thread held the interpreter lock while it waited for the GPU. That froze the CPU
  replica's Python, so the halves ran one after the other: the CPU half took 252 ms beside the GPU half, against
  98 ms alone. Waits now release the lock (a hook the bindings install; the core stays free of Python).
- *Waiting for everything.* Reading any tensor the GPU had touched waited for all queued GPU work, the other
  replica's included. Command buffers are now numbered, each op stamps its buffer's number into the storages it
  uses, and a CPU read waits only for that buffer. Metal completes one queue's buffers in order, so this is exact.
  Deferred frees are released as their buffer completes. A test reads a tensor and finds later buffers still queued.
- *The combine on the CPU.* Averaging the two replicas' gradients, clipping, AdamW and copying the weights back ran
  single-threaded on the CPU while the GPU idled: about 20 ms a step on M. All of it now runs on the GPU, queued
  behind the GPU half, and `add_` gained a GPU path. Correct to 1.2e-6 against CPU-only training.

Checked along the way and ruled out: the CPU thread pool (the GPU thread runs no pool jobs, and nothing ran
contended), and the GPU's own traffic as the main cause. Beside a pure compute-bound GPU load the CPU half slows 4 %,
beside a memory-bound one 30 %.

The benchmarks now wait for all queued work before stopping the clock. With per-tensor waits, reading the loss no
longer waits for the optimizer, and a timing loop would otherwise stop with the last step still running.

Measured with the owner's local model service paused:
- **M: 1.16×** the GPU alone (0.095 against 0.110 s/step).
- **S: 1.06×** (0.101 against 0.108).
- That is a partial, against ceilings of 1.37× and 1.32×.
- The CPU's best share is far below what its own speed suggests (S: 4 windows out of 32, not 8). Shared memory
  bandwidth takes most of what it could add.

The same clean window re-ran T2b's speed test. **Kansai trains 1.30× faster than PyTorch-MPS on S and 1.08× on M**,
and every run is identical to three decimals. T2b's 0.75× on S had been measured while that service's model used the
GPU in 12 s bursts.

The idle check itself had a flaw. Each run's after-check counted one sample of load, and the frozen condition said
any load invalidates. A repeat run with a 10 s gap did the same. Then the cause showed up: the GPU counter reports
activity at its next read, so the first sample after a pause reads 97-98 % after a PyTorch or a Kansai run, then 0,
while two idle minutes read nothing. The check was reading back the last benchmark. E1b is recorded as a partial on
that evidence, with the letter of the condition stated beside it.

## T2b: Kansai trains on the GPU at 0.75-1.06x PyTorch's speed, faster than PyTorch on M

T2 left Kansai's GPU path at a third of PyTorch-MPS's speed: every GPU op was its own command buffer that the CPU
waited for, 122 times a step. T2b queues ops into one stream and commits every 8 without waiting. The CPU waits only
when it touches memory the GPU has used: `Storage::data()` checks a per-storage "used on the GPU" flag, so memory the
GPU never touched never waits. Memory that queued work still uses is freed after that work completes.

Getting from "asynchronous" to "fast" took measurement, in this order:
- *Waits per step.* The cross-entropy mean was summed on the CPU, clipping read every gradient back, and the CPU path
  of `data()` waited for everything queued, even for unrelated memory. Clipping and the loss mean moved to the GPU
  (norm, factor and scaling in one queued op), and the flag replaced the global wait. Two waits a step remain, at the
  clipping norm and at the loss.
- *Time after the wait.* About 0.12 s a step went to returning memory to the OS and asking for it again: the block
  cache was capped at 2 GiB against a 5 GiB step. The cap now follows the peak of live memory, so a step's buffers are
  recycled (the time fell to 2-5 ms). Recycled blocks keep their GPU buffers, and the peak is unchanged.
- *GPU time per op* (a new profiling mode, one command buffer per op, timed by the GPU):
  - LayerNorm forward took 23 ms on S for 8 MB tensors. The row kernels (softmax, LayerNorm, cross-entropy) used a
    256-thread block per row with barrier reductions, half idle on 128-wide rows. One SIMD group per row, with
    `simd_sum` and `simd_max`, brought it to 0.8 ms; softmax and cross-entropy also keep a running max and rescaled
    sum, reading a row twice instead of three times.
  - Copies and broadcast arithmetic did an integer divide and modulo per axis per element. The host now merges axes
    (a same-shape add becomes one axis, a bias add two), and the kernels run on a 3-D grid with no division up to
    three axes.
  - Bias gradients summed 16,384 rows with one thread per output column; they are now summed in parallel chunks, in a
    fixed order. Against an exact float64 sum the chunks are 14× more accurate than the CPU's single sequence.

Two bugs surfaced on the way. Exiting with GPU work still queued crashed, because a storage freed during interpreter
teardown locked a mutex already destroyed; the stream's state is now never destroyed, like the block cache. And
LayerNorm's weight gradient threw on batches whose partial sums were below the GPU threshold. Both have regression
tests. A new clipping test also showed that the CPU clipper's norm is 9e-5 from exact: it sums each gradient's
squares in one float32 sequence. The GPU's is 7e-9 from exact.

Measured on an idle GPU after D3c, with medians of 3 runs:
- **M:** 0.111 s/step, **1.06× PyTorch-MPS** (0.118 s).
- **S:** 0.186 s/step, **0.75×** (0.140 s).
- Against T2's own GPU path, 3.2× (M) and 2.7× (S) faster.
- Over 21 fresh random batches the losses match the CPU path within 9.5e-7, and two GPU runs are identical.

The frozen bar was 0.7× on both, so this is a **pass**. M's runs agree to a millisecond. S's spread from 0.111 to
0.229 s, with the first run slow for both frameworks, so S's margin over 0.7× is thin. Matrix multiplies (MPS) are now
about half of a step's GPU time.

## D3c: the fidelity law predicts two new packs; a 1.56 GB pack keeps 89 % of the gain

D3b fitted gain ≈ 0.283·exp(−KL/0.41) on two formats and predicted that hid4 (4-bit hidden states, KL 0.055) and
pq64 (product quantization, KL 0.013) would keep 87 % and 97 % of hid8's gain. Measured with D3b's recipe on seeds 1-4:
- **hid4 keeps 89 %** (mean test loss 3.9363) and **pq64 90 %** (3.9310).
- Both beat plain training in all 4 seeds, so both pass the 80 % bar.
- Both land within the frozen 12 points of their predictions, so the law is credited.

It is a coarse guide, not a fine one. pq64 sits 6.4 points under its prediction and is no better than hid4, at a
quarter of hid4's KL, so below a KL of about 0.05 the benefit stops tracking KL; seed noise is a large part of what is
left. hid4 is the pack to use: 1.56 GB for 30 M tokens (51.9 bytes per token), 2.26× smaller than hid8 and with 89 %
of its value.

## D4: selective packs choose well, but covering every position matters more

At pq32's budget (about 32 bytes per token) a pack can hold exact teacher distributions at 27 % of positions. Chosen
by the largest KL between the teacher and a plainly trained core (which hold 57 % of that KL), they keep 57 % of the
gain; chosen at random, 45 %. Choosing helps (3 of 4 seeds), but both lose to pq32, which compresses every position and
keeps 68 % at the same size: a fail against the 80 % bar. Distillation's benefit is concave in coverage, since random
guidance at a quarter of the positions already returns almost half the gain, so a budget is best spread thinly over
every position. Product quantization is the right shape for a pack.

## D3: how small a distillation pack can be; and rebuilding everything after a restart

The working files of every experiment lived in a temporary folder that a restart cleared. Everything was rebuilt in
~/KansaiData from the repository's own scripts (with the owner's approval for the 192 MB WikiText download and the
Python packages): every token count matches, saved models re-score their recorded losses with a difference of 0.0,
and the rebuilt knowledge file gives exactly the recorded result. The teacher did not rebuild bit for bit (validation
3.7672 against 3.7692; PyTorch's GPU training is not run-to-run reproducible), so D3 was amended before measuring
anything to use hid8 students from the rebuilt teacher as its reference; they score 3.9040, replicating D2 (3.9168).

D3a mapped 16 pack formats by size and KL from the teacher. Product quantization (k-means codebooks per group of
hidden-state values) wins at every size: 15.6 bytes per token at KL 0.60, 31.8 at 0.157, 64 at 0.013. PCA is poor at
every size, and a tail shaped by the knowledge file is worse than one shaped by word frequency. The fixed rule picked
pq16 and pq32. Their students keep 25 % and 68 % of hid8's gain (bar: 80 %): both fail, though every pack beats
plain training in all four seeds. Across the four formats trained, the gain follows about 0.283 * exp(-KL / 0.41):
a pack can shrink about 2.3x and keep 80 % of its value, which points at hid4 or pq64 as the next test.

## D2: distillation through a hyperzip pack makes a small model 6.45 % better, and stacks with the knowledge file

The lead from D1' was tested on four seeds it was not drawn from (1-4), at equal steps. With the teacher's full
distribution beside it, the student beats plain training in 4 of 4 seeds by 5.75 % on average (D2a: pass). Two pack
formats were then written once by the teacher and streamed through the budgeted reader. hid8 keeps the teacher's final
hidden state (128 values, int8 + a float16 scale) and its output matrix once, rebuilding the full distribution with
one matmul: 3.51 GB, and students from it are 6.45 % better than plain training, in 4 of 4 seeds (pass). tail8 keeps the
top 8 as they are and spreads the other 43 % of the probability by word frequency: 0.57 GB, 0.98 nats from the
teacher's distribution, and nearly all the benefit lost (fail). Mixing the 46.8 MB knowledge file into the distilled
students adds another 4.3 %: 10.94 % better than plain training, the teacher's own level although the student saw
4.5x less text. The costs, stated with it: the pack is 58x the size of its text, and a student run takes 27 % more
wall time. Shrinking a pack that keeps the whole distribution is the next hyperzip problem.

## E1: CPU and GPU together are no faster, because Kansai's GPU path still lives on the CPU

Two replicas, one per engine, in two threads (a per-thread GPU switch and a GIL-free backward made it possible), with
gradients averaged by tokens: exact to 6e-7 against single-engine training, but 0.519 s per step against 0.508 for
the GPU alone (0.98x), a fail. T2 had already shown that every GPU op waits for the GPU and the small ops and
reductions run on the CPU in between; with both replicas the CPU work doubles and the two threads share the same
cores, memory bandwidth and Python lock. Combining engines needs a GPU path that runs on its own first (T2b).

## D1': distillation works better than D1 showed; the pack format was the problem

Students trained on the teacher's full distribution (computed alongside, no pack) for 2/3 of the steps beat their
tuned baselines in 2 of 4 seeds, mean difference -0.0126: a fail against the frozen bar (3 of 4). But they beat D1's
top-8 pack students by up to 0.23 nats, so D1 failed on its format, and a full-length student (seed 0, no bar) is
2.5 % better than its baseline at equal compute (3.9090 against 4.0075), where the pack student was 2.1 % worse. Seeds
spread by about 0.2 at this learning rate, so that is a lead, not a result. The next hyperzip question is a pack
format that keeps the whole distribution.

## C1: the knowledge file's gain is stable across learning rates and four seeds

Four size-S cores trained on split A at learning rate 0.012 (T3a's winner) gain 6.15-7.13 % (mean 6.73 %) from the
46.8 MB knowledge file by HZ1b's recipe, against 6.69 % for the older cores: a pass. The honest limit: these cores
are not stronger than the older ones (4.137 against 4.115 alone, seeds from 4.01 to 4.22); the learning rate that won
on the full training split did not help on split A. So the file's gain is robust, and whether it survives a genuinely
stronger core is still open.

## D1: a distillation pack in hyperzip does not make a student learn faster, in this form

A size-S teacher trained on splits A + B wrote its top-8 predictions for all 30 M tokens of split A into a 541.6 MB
`.hzip` pack (one zlib chunk per window, streamed through the budgeted reader at about 4 s per run). Students trained
from it (target: half the renormalized top 8, half the true token) for 2/3 of the steps scored 4.2762 and 4.1013 on
test against baselines of 4.0089 and 4.1842: a fail, since seed 0 loses clearly and even a full-length student is 2.1 %
worse. Seed 1's pass is against a baseline 4.4 % weaker than seed 0's; seeds spread widely at the tuned learning rate.
The likely culprit is the renormalized top 8, which hold only 57 % of the teacher's probability; full-distribution
distillation would tell whether distillation or the pack format is at fault.

## T2 measured: correct on the GPU, but a third of PyTorch's GPU speed

On an idle GPU, Kansai with GPU compute takes 0.507 s per step on S and 0.352 s on M: 0.28x and 0.34x PyTorch-MPS's
speed and only 1.1-1.2x Kansai's own CPU path, a fail. The design is the reason: every GPU op is its own command
buffer that the CPU waits for, with the small ops and reductions on the CPU in between, so the GPU idles most of the
time; PyTorch queues its GPU work and lets the GPU run ahead. The next step is asynchronous execution. The CPU/GPU
agreement check also failed as frozen (6 % at step 100), but the curves are bit-identical for 3 steps and within
3e-6 for 60; they part only when the benchmark's single fixed batch has been memorized and the loss nears zero, where a
relative tolerance means nothing. A flaw in the check, recorded as a lesson; the verdict stands.

## T3b': the paper's method gives the same as mixing afterwards

Training the core in log space with the knowledge file's full back-off distribution (softmax(logits + 0.5 log p_file),
alpha chosen on validation; 1.0 is far worse) reaches test losses of 3.8404 and 3.8478 against 3.8396 and 3.8514 for
a normally trained core mixed with the file afterwards: -0.02 % and +0.09 %, a fail against the 1 % bar. Nothing lost
(unlike T3b), nothing gained: at this scale the knowledge file's value is all captured by mixing at inference.

## T3a: Muon does not save a fifth of the steps over a tuned AdamW here

AdamW swept over four learning rates, Muon over three; at the best rates, Muon trained for 80 % of the steps lost to
AdamW trained for all of them in all four pairs (S: 1.4 % and 1.0 %; M: 0.24 % and 0.73 %): a fail, closest at the
larger size. The sweep's side result matters more: the learning rate every earlier core used (3e-3) is 4.7 % worse at
size S than the best one (0.012), which sits at the top of the sweep, so the cores behind P3, HZ1b and T3b were
under-tuned and the gains measured on top of them may shrink. Recorded as a caveat and a process lesson.

## T2 built: training ops on the Apple GPU, in place, with no GPU tensors

Apple Silicon's CPU and GPU share memory, so Kansai needs no device type and no copies: with `kansai.use_gpu()` an op
that is large enough runs its kernel on the GPU directly on the tensors' own page-aligned buffers (Metal's
`newBufferWithBytesNoCopy`) and waits for it, and everything else stays on the CPU. On the GPU: every training matmul
through MPS (plain, `(..., K) @ (K, N)`, attention's batched products; forward and both gradients, with MPS's
transpose flags), and new Metal kernels for softmax with scale and mask, LayerNorm (dx on the GPU, the weight and bias
gradients as fixed-order per-block partial sums), GELU (Metal has no `erf`; a Chebyshev fit with error below 1.2e-7),
cross-entropy, AdamW, broadcast arithmetic and transpose, compiled with fast math off. Size thresholds keep small ops
on the CPU, whose threaded kernels already finish a 786 k-element bias add in about one GPU round trip.

Measured exactness (`tests/test_gpu_training.py`): the GPU matmuls give the CPU's bits exactly at every tested shape.
This was checked in fresh memory with the GPU run first, after a first version of the test passed without anything
having run on the GPU; the test now counts dispatches. MPS and Accelerate both appear to accumulate along K in order.
The other kernels are within 9e-7 of the CPU's, and three AdamW steps of a transformer block give identical bits on
CPU and GPU. Speed is not measured yet: the GPU is busy with T3a, and T2's measurement is frozen to run on an idle GPU.

## Build

Requires CMake ≥ 3.18, a C++17 compiler, Python ≥ 3.9, and `nanobind`
installed in that Python's environment:

```bash
python3 -m pip install --user nanobind
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The compiled extension lands directly in `python/kansai/`, so there's no
install step.

## Run

```bash
python3 tests/test_xor.py
```

## Design notes

- `float32` is the only compute and autograd dtype; the other nine `DType`s
  (float16, bfloat16, float64, fp8 x2, int8/uint8/int32/int64) are storage
  formats that compute ops promote through float32 (see "More floats" above).
- `add`/`matmul`/etc. are autograd-aware: they build a `GradNode` that
  captures its parent tensors and a backward closure. `backward()` does a
  DFS topo-sort over that graph and applies each closure in reverse.
- Parameter updates (`Tensor::add_`) bypass the graph entirely — they're
  not part of the forward computation, so they shouldn't be tracked.
- `matmul`'s backward pass needs transposes; those are computed as plain
  buffers inside the backward closure, not as their own differentiable op
  (no second-order gradients in Milestone 0).
