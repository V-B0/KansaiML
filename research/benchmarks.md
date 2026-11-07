# Benchmarks

Every speed, memory, I/O, cost and accuracy table from the research period, copied from the sources with its
conditions. Tables are copied as written; where a table is shortened, that is said. Section names in "Source" refer to
`KANSAI_PROTOCOL.md` (P) or `DEVLOG.md` (DEVLOG). Result paths are relative to `experiments/protocol/results/`.

Machine for everything: one Apple M4 Pro laptop, 24 GB unified memory, 16-core GPU, macOS 15.6. Unless a table says
otherwise, timings are medians of 3 runs in separate processes. "The other large process" is a resident process of
about 11 GB that normally shared the machine; each table says whether it was paused.

## Contents

0. [Common conditions and caveats](#0-common-conditions-and-caveats)
1. [CPU training speed](#1-cpu-training-speed)
2. [GPU training speed and comparisons with PyTorch and MLX](#2-gpu-training-speed-and-comparisons-with-pytorch-and-mlx)
3. [bfloat16 training and the fusion compiler (development, 2026-11-05)](#3-bfloat16-training-and-the-fusion-compiler-development-2026-11-05)
4. [Exactness: kernel throughput and cost](#4-exactness-kernel-throughput-and-cost)
5. [Data, compression and measurement tables](#5-data-compression-and-measurement-tables)
6. [Large mixture-of-experts inference](#6-large-mixture-of-experts-inference)
7. [The cost of checking](#7-the-cost-of-checking)
8. [MP1: against MLX and PyTorch-MPS on real models](#8-mp1-kansaiml-against-mlx-and-pytorch-mps-on-real-models)

---

## 0. Common conditions and caveats

- **Spread.** F1 reports run-to-run variation of about ±20 % on the GPU. Absolute GPU step times also differ between sessions
  (Kansai-GPU on config S: 0.186 s in T2b, 0.107 s in the T2b recheck, 0.191 s in F1). Compare ratios measured within one session.
- **Contention.** The other large process ran GPU bursts of about 12 s every 45–60 s during T2b, unnoticed at the time; T2b's S
  figure is contended. Later GPU benchmarks paused it and ran an idle check, whose counter itself reads back the previous run
  (E1b).
- **Configs named S and M differ between tests.** In T1–T2b, E1/E1b and F1/F2, S is the `t0_train_bench.py` pre-LN GPT with
  2,962,176 parameters (d 128, 4 layers, 4 heads, vocab 8,192, batch 32 × 512) and M has 17,036,288 (d 384, 6 layers, 6 heads,
  vocab 8,192, batch 16 × 256). The research cores of Gate 1(a), P3 and the D-series use other S and M sizes.
- **Development numbers** (DEVLOG, section 3 below) were measured without a frozen bar and are labelled as such in the source.

---

## 1. CPU training speed

### Before T1: what was slow (development)
Shakespeare model, 2.1 M parameters, batch 64 × 64, `t0_train_bench.py --config shk`: 1.84–1.92 s per step, about 2,200
tokens/s, about 28 GFLOP/s, against 0.110 s for PyTorch 2.8 on the CPU and 0.053 s on MPS. Single-op timings:

| Cause | Measured before | After |
|---|---|---|
| Broadcast add/sub/mul decomposed every element's index with one division per axis | 2.3 ms for a bias add on 786 k elements (10× a same-shape add) | 0.10 ms |
| Softmax as max → sub → exp → sum → div, each a broadcast op | 20.2 ms (64 × 6 × 64 × 64) | 0.69 ms |
| LayerNorm as ten small ops | 14.9 ms forward | 0.21 ms |
| GELU single-threaded (`erf` ≈ 10 ns per element) | 7.6 ms (786 k) | 1.2 ms |
| Gradients computed for constants (masks, scales, eps), `reshape` copying twice, zero fills before every overwrite, a 3-D × 2-D matmul backward done as per-batch products then reduced | — | removed |

After the changes: 0.189 s per step, 21,700 tokens/s, 9.8× faster, 1.7× slower than PyTorch-CPU. Forward results bit-identical
to before; a step gives the same bits on 1, 3 and 12 threads.
Source: P §12.1.

### T1 (2026-10-21, FAIL; bar ≤ 1.25× PyTorch-CPU on S and M)
Medians of 3 runs, one warm-up then 5 timed steps; PyTorch 2.8 with default threads.

| Config | Kansai CPU | PyTorch CPU | PyTorch MPS | Kansai ÷ PyTorch CPU |
|---|---|---|---|---|
| S (3.0 M params, 16,384 tokens/step) | 2.921 s | 0.461 s | 0.289 s | **6.34×** |
| M (17.0 M params, 4,096 tokens/step) | 0.718 s | 0.304 s | 0.119 s | **2.36×** |

The benchmark still used the one-hot cross-entropy: about 1.0 s of S's 2.9 s and a 7.7 GB peak. PyTorch and Kansai in one
process pushed swap from 1.5 to 3.6 GB; later benchmarks use separate processes.
Source: P §12.1; `t0/T1_{S,M}_run{1,2,3}.json`.

### T1b (2026-10-21, PARTIAL)
Separate processes; fused index cross-entropy; parallel batched matmuls; a cache for freed large blocks (amendment: `q @ kᵀ`
at S's attention shape went from 10.2 to 2.7 ms).

| Config | Kansai CPU | PyTorch CPU | PyTorch MPS | Kansai ÷ PyTorch CPU | Peak memory, Kansai / PyTorch |
|---|---|---|---|---|---|
| S | 0.595 s (27,500 tok/s) | 0.434 s | 0.239 s | **1.37×** | 5.6 / 3.1 GB |
| M | 0.383 s (10,700 tok/s) | 0.305 s | 0.119 s | **1.26×** | 3.9 / 2.2 GB |

Source: P §12.1b; `t0/T1b_*`.

---

## 2. GPU training speed and comparisons with PyTorch and MLX

### T2 (2026-10-21, FAIL; bar ≥ 0.7× PyTorch-MPS)
GPU otherwise idle (as believed at the time); every GPU op its own command buffer that the CPU waited for.

| Config | Kansai-GPU | Kansai-CPU (T1b) | PyTorch-CPU | PyTorch-MPS | Kansai-GPU ÷ PyTorch-MPS speed |
|---|---|---|---|---|---|
| S | 0.507 s/step | 0.595 s | 0.418 s | 0.140 s | **0.28×** |
| M | 0.352 s/step | 0.383 s | 0.299 s | 0.118 s | **0.34×** |

Agreement over 100 steps on one fixed batch failed as frozen (6.1 × 10⁻² relative) after the batch was memorized; bit-identical
for 3 steps, within 3 × 10⁻⁶ for 60. Two GPU runs identical.
Source: P §12.2 "T2"; `t0/t2.json`.

### T2b (2026-10-23, PASS)
Asynchronous stream, 2 waits per step instead of 122. PyTorch-MPS measured fresh in the same session.

| Config | Kansai-GPU | PyTorch-MPS | PyTorch-CPU | Kansai-GPU ÷ PyTorch-MPS speed | Against T2's Kansai-GPU |
|---|---|---|---|---|---|
| S | 0.186 s/step (88,105 tok/s) | 0.140 s | 0.437 s | **0.75×** | 2.73× faster (0.507 s) |
| M | 0.111 s/step (36,991 tok/s) | 0.118 s | 0.319 s | **1.06×** | 3.18× faster (0.352 s) |

- Spread: M's runs tight (Kansai 0.1107–0.1110 s, PyTorch 0.1177–0.1179 s). S's wide (Kansai 0.229, 0.186, 0.111 s; PyTorch
  0.237, 0.140, 0.140 s). Swap 10.2 GB used.
- Agreement over 21 fresh-batch losses: largest absolute CPU/GPU difference 9.5 × 10⁻⁷. Two GPU runs identical.
- Memory: asynchronous path peaks 0.2 GiB above the CPU path (S 5.33 against 5.13 GiB; M 3.23 against 3.02).
- Found afterwards: the other large process ran GPU bursts during these runs; S's 0.75× is contended.

Source: P §12.2 "T2b"; `t0/t2b.json`.

### T2b recheck (2026-10-24, MEASURED, other large process paused)
Current build (per-storage waits, released Python lock, GPU `add_`); the bench waits for all queued work before stopping its clock.

| Config | Kansai-GPU | PyTorch-MPS | Kansai ÷ PyTorch speed | T2b's contended figure |
|---|---|---|---|---|
| S | 0.107 s/step (0.107, 0.107, 0.107) | 0.139 s (0.139 ×3) | **1.30×** | 0.75× |
| M | 0.110 s/step (0.110 ×3) | 0.118 s (0.118 ×3) | **1.08×** | 1.06× |

Source: P §12.2 "T2b recheck"; `t0/T2r2_recheck.txt` (run 1 in `t0/T2r_*`).

### F1 (2026-11-03, PASS; bar Kansai ≥ 0.8× MLX on S and M) and F2 (FAIL)
T2b's sizes and step (pre-LN GPT, one fixed random batch, AdamW with bias correction, clip 1.0, 5 timed steps after one warm-up),
medians of 3 in fresh processes, other large process stopped. MLX 0.29.3 without `mx.compile`; PyTorch 2.8.0. Parameter counts
equal: 2,962,176 (S) and 17,036,288 (M). Kansai uses exact GELU (erf); MLX and PyTorch the tanh approximation.

Seconds per step (from the F1 and F2 result paragraphs):

| | S | M |
|---|---|---|
| Kansai, GPU | 0.191 | 0.214 |
| MLX, GPU | 0.327 | 0.310 |
| PyTorch-MPS | 0.262 | 0.248 |
| Kansai, CPU | 0.383 | 0.325 |
| PyTorch, CPU | 0.407 | 0.301 |
| MLX, CPU | 1.03 | 0.85 |

- F1: Kansai 1.71× faster than MLX on S and 1.45× on M; 1.37× and 1.16× faster than PyTorch-MPS. The second of each three runs
  was faster for every framework (Kansai S 0.106 s, MLX S 0.193 s); ratios good to perhaps ±20 %.
- F2, float32 time ÷ float16 time (float16 activations, float32 weights and Adam state): MLX 1.24 (S) and 1.15 (M); PyTorch 0.90
  and 0.98 (slower). One PyTorch float16 run on M took 0.135 s, twice as fast as its other two; the median 0.254 s counts.

Source: P §12.2 "F1", "F2"; `f1/`.

### E1 (2026-10-21, FAIL) and E1b (2026-10-24, PARTIAL): CPU and GPU at once
E1, config S: CPU alone 0.612 s/step, GPU alone 0.508 s, both 0.519 s with 17 of 32 windows on the GPU: 0.98×. Largest loss
difference 6.3 × 10⁻⁷. Source: P §12.2 combination round "E1"; `e1/e1.json`.

E1b, run 2 (judged; run 1 beside it), other large process paused:

| Config | CPU alone | GPU alone | Both (GPU windows; rule) | Speed-up over the GPU alone | Ceiling 1 + t_GPU/t_CPU |
|---|---|---|---|---|---|
| S | 0.337 s/step | 0.108 s | 0.101 s (28 of 32; 24) | **1.06×** (run 1: 1.05×) | 1.32× |
| M | 0.299 s/step | 0.110 s | 0.095 s (13 of 16; 12) | **1.16×** (run 1: 1.16×) | 1.37× |

Within each run the three measured runs agree to 0.3 % (S both: 0.1013, 0.1011, 0.1014 s); the two runs agree to 1 %. Correctness
1.2 × 10⁻⁶. Both runs' idle checks counted 1 of 60 samples with load (the counter reading back the previous benchmark), so the runs
are invalid by the letter of the condition. Source: P §12.2 "E1b"; `e1b_r2/e1b.json`, `e1b/`.

### MX1 wall time (2026-11-03)
Per 30 M-token run, on the GPU: dense 673 s, moe16 986 s, shared16 1,011 s, moe64 2,444 s. Source: P §12.2 "MX1".

### Accelerate matrix multiply on the CPU (2026-10-18, Metronome measurement)
CPU float32 matrix multiply through Accelerate: 0.39 / 1.77 / 2.13 TFLOPS at 1,024 / 2,048 / 4,096 square. Estimated from tokens/s and
6N (not measured directly): Gate 1(a) GPU runs about 0.8 TFLOPS (S) and 1.7 TFLOPS (L). Source: P §10.2.

### ST1: Strassen (2026-11-03, FAIL)
Square float32 matrices, 0–3 levels of recursion down to MPS or Accelerate, median of 3. At 4,096 the fastest Strassen level ran at
0.24× plain matmul's speed on the GPU (level 1, 123 ms against 29.5 ms) and 0.66× on the CPU (level 1, 72 ms against 47 ms). Every
level at every size was slower; errors below 7 × 10⁻⁶. Plain matmul ran at 4.7 TFLOP/s on the GPU and 2.9 on the CPU at 4,096.
Source: P §12.2 "ST1"; `s1/s1.json`.

---

## 3. bfloat16 training and the fusion compiler (development, 2026-11-05)

All of section 3 is development measurement, one machine, not judged. Model: the pre-LN GPT of `t0_train_bench.py` with a 256-token
vocabulary (so activations, not the output layer, dominate). Float32 bits are unchanged by every step (VC1's 64-step digests identical
in all five modes). The judged comparisons are MP1a and MP1b (section 8).

### bfloat16 and float16 training, converting path (before compiler step 1)
Peak live memory with the block cache off (`KANSAI_CACHE_MB=0`).

| | float32 | bfloat16, float32 master | bfloat16, stochastic |
|---|---|---|---|
| d 256, 8 layers, 16 x 256 tokens: peak | 1,318 MB | 759 MB (0.58x) | 734 MB (0.56x) |
| d 128, 4 layers, 8 x 128 tokens: peak | 96 MB | 62 MB (0.65x) | 58 MB (0.61x) |
| CPU step (d 256) | 243 ms | 279 ms (1.15x) | 284 ms |
| GPU step (d 256) | 74 ms | 232 ms (3.1x) | 238 ms |

A bfloat16 GPU step had about 1,700 dispatches against float32's 570; GPU peak was higher than float32's (3.5 GB against 2.45 GB).
Source: DEVLOG "bfloat16 and float16 training".

### Compiler step 1: bfloat16 on the GPU without conversions
Microbenchmark findings on this GPU: the 8 × 8 matrix unit ran at 1.3 TFLOP/s with float32 fragments, 5.9 with float16 and 6.2 with
bfloat16 fragments (float32 accumulators); plain float32 fma's ran at 5.9. `gemm_lp` ran at 2.7–5.0 TFLOP/s on the GPT's shapes against
MPS float32's 1.2–5.3 (a noisy harness).

d 256, 8 layers, 16 x 256 tokens; GPU step median over 10 steps, two rounds agreeing within 0.3 ms.

| GPU | float32 | bfloat16, float32 master | bfloat16, stochastic |
|---|---|---|---|
| step, before (converting) | 74 ms | 232 ms (3.1x) | 238 ms |
| step, now | 68.8 ms | 69.0 ms (1.00x) | 68.9 ms (1.00x) |
| dispatches per step, before → now | 567 → 567 | 1,683 → 567 | |
| peak memory, now, no cap | 2,413 MB | 1,276 MB (0.53x) | 1,250 MB (0.52x) |
| peak memory, now, 256 MB cap (default) | 1,555 MB | 978 MB (0.63x) | 955 MB (0.61x) |

CPU path, same script: bfloat16 249 ms against float32's 197 ms (1.26x); the earlier 1.15x came from a different script.
Source: DEVLOG "compiler step 1".

### Compiler step 2: fused attention
d 256, 8 layers, 4 heads of 64, always 4,096 tokens per step, GPU, median of 10 steps (5 at 2,048). The 256 and 1,024 rows are two
rounds each; their times varied by up to 2 ms.

| tokens per sequence (batch) | float32 | bfloat16, separate ops | bfloat16, fused attention |
|---|---|---|---|
| 256 (16): step | 70.1 ms | 70.4 ms | 68.8–70.3 ms |
| 256: peak | 1,555 MB | 978 MB | 827 MB (0.53x float32) |
| 1,024 (4): step | 99.5 ms | 92.7–94.9 ms | 89.6–90.4 ms (1.10x faster) |
| 1,024: peak | 2,422 MB | 1,442 MB | 835 MB (0.34x) |
| 2,048 (2): step | 152.5 ms | 133.6 ms | 116.6 ms (1.31x faster) |
| 2,048: peak | 3,474 MB | 1,994 MB | 849 MB (0.24x) |

- Achieved rate about 2.1 TFLOP/s forward and 2.9 backward (counting the causal work done).
- Accuracy against float64, values and all three gradients: within 6.5 × 10⁻³ relative (bfloat16), 6.9 × 10⁻⁴ (float16), 1.0 × 10⁻⁶
  (float32), over head sizes 16–128, uneven lengths, causal and masked. Runs repeat bit for bit. Not the separate ops' bits.
- Kernel history: version 1 at a sequence of 1,024 took 8.3 ms forward and 28.6 ms backward per step, slower than the separate ops
  (about 34 ms); version 2 brought backward to 21 ms; 8 rows per SIMD group (not 16) kept forward at 8.1 ms.

Source: DEVLOG "Fused attention: compiler step 2".

### Compiler step 3: Linear epilogues
Same GPT and setup as step 2, bfloat16 with fused attention in both bfloat16 columns; the float32 column is step 2's measurement.

| tokens per sequence | float32 | bfloat16, separate epilogues | bfloat16, fused epilogues |
|---|---|---|---|
| 256: step / peak | 70.1 ms / 1,555 MB | 69.1–70.3 ms / 827 MB | 65.2–66.1 ms / 713 MB |
| 1,024: step / peak | 99.5 ms / 2,422 MB | 89.3–89.8 ms / 835 MB | 85.4 ms / 721 MB |
| 2,048: step / peak | 152.5 ms / 3,474 MB | 114.6 ms / 849 MB | 112.1 ms / 735 MB |

Dispatches per step at 256 tokens: 567 → 503 with fused attention → 462. Profile at 256 tokens (profile mode serializes kernels, so the
parts sum to more than the step): products 38.4 ms (29.4 plain, 9.0 with an epilogue); attention 9.3; head split/merge transposes 3.4;
adds 3.8; GELU's backward 3.3; Adam 2.4.
Source: DEVLOG "Linear epilogues: compiler step 3".

### Compiler step 4: heads in place, gradients folded
Same GPT and setup (bfloat16, all fusions; float32 from step 2, unchanged since). Two rounds at 256 and 1,024 tokens, one at 2,048.
Three GPU training steps give the same parameter hashes as step 3's build.

| tokens per sequence | float32 | step 3 | step 4 | step 4 vs float32 |
|---|---|---|---|---|
| 256 | 70.1 ms / 1,555 MB | 65.2–66.1 ms / 713 MB | 57.4–57.7 ms / 645–651 MB | 1.22x faster, 0.42x memory |
| 1,024 | 99.5 ms / 2,422 MB | 85.4 ms / 721 MB | 77.8–77.9 ms / 653 MB | 1.28x, 0.27x |
| 2,048 | 152.5 ms / 3,474 MB | 112.1 ms / 735 MB | 103.3 ms / 667 MB | 1.48x, 0.19x |

Dispatches per step 462 → 366. Profile at 256 tokens: products 38.7 ms (27.5 plain, 11.2 with an epilogue) of a 60 ms step, attention 9.0,
GELU's backward 3.3, LayerNorm 2.3, Adam 1.6.
Source: DEVLOG "Heads in place, gradients folded: compiler step 4".

---

## 4. Exactness: kernel throughput and cost

### Fixed-order matrix kernels (development, 2026-11-03/04)
- NEON (`FixedGemm.cpp`): about 110 GFLOP/s on one core (80 % of its peak), 700–950 on 8–12 threads.
- SME (`FixedGemmSme.cpp`): about 1,250 GFLOP/s on one thread; 1,100–3,150 on 12, against Accelerate's 1,800–3,200.
- Later NEON packing work: small attention products on one thread 71 → 91 GFLOP/s (NEON), 156 → about 400 (SME); a whole step about 5 %
  faster (NEON 0.54 s against 0.57 s). A NEON core runs the kernel at 85–92 % of its peak.
- GPU `fixed_gemm`: 2.0–2.4 TFLOP/s against MPS's 4.0–5.3, with DL1 sharing the GPU. A whole MX1 step on the GPU 0.21 s against MPS's
  0.12 s (1.78×).
- Development step timings before VC2: 0.28 s (SME) and 0.49 s (NEON) against 0.25 s normal, 1.13× and 1.97×.
- Accelerate on this M4 Pro equals the fixed chain bit for bit on every product with at least 4,096 outputs in a sweep of 2,048 shapes
  (M, N 1–512, K 1–1,000), and differs on 436 smaller ones.
- The GPU's 8 × 8 matrix unit run over k in order gave exactly the fma chain on 200 of 200 test products on this M4 Pro; a kernel on it
  ran at only about 600 GFLOP/s (float32 fragments) and is not used.

Source: DEVLOG "A kernel that gives the same bits on any chip, and MX1's verdict".

### VC1 bar A timings (2026-11-04)
Fixed mode, 64 steps of MX1's dense model: 21 s on 12 threads, 76 s on 1, 32 s with NEON. Portable build: about 80 s per step.
Source: P §12.2 "VC1".

### VC2 (2026-11-04 06:36–07:13, PASS; bar fixed ≤ 1.6× normal)
MX1's dense CPU step, alone on the machine; each arm's figure is the median of 5 alternating runs' medians.

| Arm | Seconds per step | Ratio to normal |
|---|---|---|
| normal (Accelerate) | 0.2024 | 1 |
| fixed (SME) | 0.2245 | 1.11× |
| fixed-neon (NEON forced) | 0.4023 | 1.99× |
| portable (plain loops) | 71.3 | 352× |

Normal's run medians ranged 0.199–0.245 s and fixed's 0.216–0.231 s; round by round, fixed over normal was 0.94–1.16. Table assembled from
the result paragraph. Source: P §12.2 "VC2"; `vc/vc2.json`.

---

## 5. Data, compression and measurement tables

### C6: hyperzip v0 on real data (2026-10-18)
First 20 M tokens of the WikiText-103 training set, 8,192-token BPE, 1 M-token chunks (`hzip_bench.py`).

| Codec | Stored | vs uint16 tokens | vs original text (~79.8 MB, 3.99 bytes/token) | Bits per token | Pack time | Read speed |
|---|---|---|---|---|---|---|
| raw | 40.0 MB | 1.00:1 | 2.00:1 | 16.00 | 0.0 s | 5.6 M tokens/s |
| zlib | 24.3 MB | 1.65:1 | 3.29:1 | 9.71 | 1.4 s | 4.9 M tokens/s |
| xz | 19.7 MB | 2.03:1 | 4.05:1 | 7.89 | 5.3 s | 4.7 M tokens/s |

Parallel packing (2026-11-04): xz on 16.8 MB of tokens, 5.5 s on 1 worker, 1.15 s on 8, with the machine busy.
Source: P §9.5.

### C2: a language model as a compressor (2026-10-18)
Ideal code length (cross-entropy; no coder), bits per byte, 40 windows of 512 tokens (about 72–83 KB per cell).

| Model (16-bit size) | WikiText-103 test | vs best classical | DEVLOG (unseen) | vs best classical |
|---|---|---|---|---|
| zlib -9 / bzip2 -9 / xz -9e (this text size) | 2.93 / 2.59 / 2.70 | — | 3.02 / 2.60–2.72 / 2.81–2.91 | — |
| S, 1.85 M parameters (3.7 MB), trained on half of WikiText-103 | **1.46** | 1.78× better | **5.07** | **0.54× (worse)** |
| TinyLlama-1.1B (2.2 GB) | **0.92** | 2.82× better | **1.33** | 1.98× better |
| Qwen2.5-1.5B (3.1 GB) | **0.88** | 2.95× better | **1.23** | 2.11× better |

Scoring speed about 300 tokens/s (TinyLlama) and 165 tokens/s (Qwen), about 1.2 and 0.7 KB/s of text. xz reaches about 1.98 bits per byte
on 80 MB, so the large models' advantage on unseen text against a large-file baseline is about 1.5×. Source: P §9.4 "Result of C2"; `c2/`.

### H2: the count memory as a shared dictionary (2026-10-19)
WikiText-103 validation text (1,146,846 bytes): xz 2.318 bits/byte, bzip2 2.223, core alone 1.473, core plus count memory 1.348 (5.93:1).
The 137 MB to share pays off after about 1.7 GB of text. Source: P §7 "Result of H2"; `g1/h2.json`.

### TZ1: textzip (2026-11-05 00:13–00:14)
2,048 characters (525 ids) of WikiText-103, Qwen3-30B-A3B UD-Q2_K_XL, Witten–Neal–Cleary 32-bit arithmetic coder.

| Coder | Bytes | Bits per character |
|---|---|---|
| textzip (Kansai, one token at a time) | 190 | 0.742 |
| xz -9e | 952 | 3.719 |
| bzip2 -9 | — | 3.570 |
| gzip -9 | — | 3.457 |

Encode 36.5 s, decode 23.6 s in a fresh process (about 14 and 22 tokens a second); peak footprint 0.36 GiB. In batch-invariant mode (BI1):
189 bytes, encode 6.1 s from one call, decode 27.6 s. Table assembled from the result paragraphs. Source: P §12.2 "TZ1", "BI1".

### L1: a hyperzip library (2026-11-03)
WikiText-103 `wiki.train.raw` (539.7 MB) into 250.3 MB including a BM25 index (46.4 %); built in 199 s; 29,444 documents exact; median
search 90 ms; search footprint 0.14 GB (the script's 2.11 GB reading included the build); hit 99.7 % of 1,000 queries; Qwen3 98 of 100 with
the library, 36 of 100 closed book. Source: P §12.2 "L1"; `l1/`.

### D3a: distillation pack formats (2026-10-23, MEASURED)
256 measuring windows; codebooks and bases fitted on 256 others.

| Format | Bytes / position | KL (nats) | | Format | Bytes / position | KL (nats) |
|---|---|---|---|---|---|---|
| pq4 | 3.58 | 1.437 | | **pq32** | **31.81** | **0.157** |
| pq8 | 7.51 | 1.128 | | pca32 | 31.73 | 1.321 |
| pca8 | 9.45 | 2.376 | | hid3 | 38.61 | 0.289 |
| hid2 | 10.85 | 1.815 | | hid4 | 51.56 | 0.0549 |
| **pq16** | **15.64** | **0.605** | | pca64 | 59.28 | 0.548 |
| pca16 | 17.04 | 1.921 | | pq64 | 64.01 | 0.0129 |
| tail8-uni | 18.89 | 0.992 | | hid6 | 93.50 | 0.0028 |
| tail8-kf | 18.89 | 1.645 | | hid8 | 116.79 | 0.00017 |

Source: P §12.2 "D3a"; `d3/rate.json`.

### Gate 1(b): training-free activation sparsity (2026-10-18)
Perplexity ratio against the dense model on held-out Shakespeare and technical prose (3–6 windows × 512 tokens); thresholds per
(projection, layer) calibrated on 2,048 tokens. Baselines: TinyLlama-1.1B bf16 (19.2 / 29.4), Qwen2.5-1.5B bf16 (26.4 / 36.0),
Qwen2.5-Coder-7B Q4_K_M (21.7 / 26.7).

| Uniform input sparsity | TinyLlama 1.1B | Qwen2.5 1.5B | Qwen2.5-Coder 7B (Q4_K_M) |
|---|---|---|---|
| 25 % | ×1.03–1.05 | ×1.04 | ×1.01 |
| 40 % | ×1.09–1.10 | ×1.13–1.19 | ×1.06–1.08 |
| 50 % | ×1.22–1.24 | ×1.30–1.59 | ×1.20–1.26 |
| 60 % | ×1.6–1.9 | ×2.1–3.6 | ×1.6–2.1 |
| 70 % | ×4.3–6.3 | ×13–41 | ×5.8–23 |
| 80 % | ×24–36 | ×290–410 | ×110–200 |
| 90 % | ×400 | ×6,700+ | ×14,000+ |

Source: P §6 "Result of part (b)"; top-level `gate1b_*.json`.

### Gate 1(a): trained activation sparsity (2026-10-18)

| Size | Sparsity | Seeds | Validation loss (mean ± sd) | Perplexity | Gap vs dense |
|---|---|---|---|---|---|
| S (0.80 M body) | dense | 3 | 4.1759 ± 0.0403 | 65.1 | — |
| S | 50 % | 1 | 4.3461 | 77.2 | +4.07 % |
| S | 90 % | 3 | 4.6446 ± 0.0078 | 104.0 | **+11.22 %** |
| S | 99 % | 3 | 5.1976 ± 0.0096 | 180.8 | +24.46 % |
| M (4.82 M body) | dense | 1 | 3.6424 | 38.2 | — |
| M | 90 % | 1 | 4.1028 | 60.5 | **+12.64 %** |

Source: P §6 "Result of Gate 1(a)"; `gate1a/`.

### P3-lite run 4: count memory (2026-10-18)

| Arm (core: size-S trained on A only, 3 seeds; memory built from B, 104.4 M tokens) | Validation loss | Gain over core alone |
|---|---|---|
| Core alone | 4.1424 ± 0.0115 | — |
| **Core + count memory (big tables, 3.0 GB)** | **3.7909** | **8.49 %** (8.42, 8.53, 8.51 per core) |
| **Control: memory built from shuffled B** | 4.1424 | **−0.00 %** |
| Core + memory, 2²⁰-cell tables | 4.1056 | 0.89 % |
| Core + memory, 2²³-cell tables | 3.9940 | 3.58 % |
| Core + memory, 3 % of B (3.1 M tokens) | 4.0585 | 2.03 % |
| Core + memory, 10 % of B (10.4 M) | 3.9622 | 4.35 % |
| Core + memory, 30 % of B (31.3 M) | 3.8653 | 6.69 % |
| Core + memory, 60 % of B (62.7 M) | 3.8089 | 8.05 % |
| Reference (seed 0): core trained by gradient on A + B (134 M tokens) | 3.7692 | 9.0 % |

Ingest of 104 M tokens took 134 s on one CPU thread (0.78 M tokens/s) against 1,678 s of GPU training for the reference. Source: P §7
"Result of P3-lite — run 4"; `p3/`.

### HZ1b: the knowledge file on the untouched test split (2026-10-20)

| Memory | Size | Gain on the test split (per core) | Share of the reference gain |
|---|---|---|---|
| Reference: full count memory (3.0 GB in RAM, rebuilt from the corpus) | — | 7.87 % (7.80, 7.87, 7.94) | 100 % |
| **Primary knowledge file, m = 50** | **46.8 MB** | **6.69 %** | **85.1 %** (84.7, 85.2, 85.3) |
| Secondary knowledge file, m = 20 | 70.0 MB | 8.00 % | 101.6 % (101.3, 101.9, 101.6) |

Source: P §7 "Result of HZ1b"; `hz/hz1b.json`. The full size–gain frontier (HZ1, corrected after the loader bug) is in P §7 "CORRECTION".

---

## 6. Large mixture-of-experts inference

Drive figures used below (R2f rerun, R2 step 1): the external SSD sustains 0.702 GB/s reads at 4 threads (0.645 at 1, 0.703 at 8), writes
0.21–0.23 GB/s after the first 4 GB; K2's own file reads at R = 0.627 GB/s layer by layer; a K2 token needs E = 7.79 GB of experts plus
7.16 GB of always-read tensors.

### R2a: Qwen3-30B-A3B at 2 bits (2026-10-30)
Internal disk; T3c shared the machine and Kansai ran second with the file in the page cache, so speeds are not clean. llama.cpp CPU only, 8 threads.

| Prompt | Greedy, 64 tokens | Mean KL (nats) | Max KL | Kansai, tokens/s | llama.cpp, tokens/s |
|---|---|---|---|---|---|
| "The capital of Japan is a city that" | differs at token 15 | 0.0056 | 0.048 | 3.53 | 2.04 |
| `def fibonacci(n):` with its docstring | identical | 0.0004 | 0.004 | 3.42 | 2.26 |
| "Water boils at a lower temperature on a high mountain because" | differs at token 48 | 0.0022 | 0.026 | 2.75 | 2.07 |

Peak footprint 0.25 GB; 30.52 B parameters mapped in 0.68 s; on average 109 of 128 experts touched per layer. Diagnostic at the first
disagreement (prompt 1, token 15):

| Engine | P(" in") | P(" on") | Compared with the exact model |
|---|---|---|---|
| Exact (float64) | 0.4904 | 0.4860 | |
| Kansai, exact activations | 0.4904 | 0.4860 | largest relative logit error 9 × 10⁻⁷; KL 0.000000 |
| Kansai, int8 activations, all tokens at once | 0.4990 | 0.4757 | KL 0.0003 |
| llama.cpp | 0.5857 | 0.3852 | KL 0.0207 |

Source: P §12.2 "R2a"; `r2a/`.

### R2b: K2's architecture, random weights (2026-10-31)

| Part | Bar | Result | |
|---|---|---|---|
| (a) float64 model, exact mode | relative logit error < 2 × 10⁻⁵ | 2.47 × 10⁻⁵ | **Not met** |
| (b) llama.cpp, int8 mode | KL < 0.01; same top ≥ 90 % | KL 0.077; same top 91.1 % | **KL not met** |
| (b) llama.cpp, exact mode | KL < 0.01; same top ≥ 90 % | KL 0.080; same top 91.7 % | **KL not met** |
| (c) real K2-Thinking layout | every needed tensor maps | stopped at `blk.1.ffn_down_exps`: Q4_1 has no kernel | **Not met** |

Alternative readings against llama.cpp on a one-layer plain file (the implemented reading: KL 7.3 × 10⁻⁵):

| Alternative | KL |
|---|---|
| Epsilon 10⁻⁶ | 0.0039 |
| Epsilon 0 | 0.0047 |
| Attention scale × 1.416 | 0.0073 |
| Attention scale ÷ 1.416 | 0.012 |
| No YaRN frequency scaling | 0.029 |
| YaRN betas swapped | 0.028 |
| Attention scale ÷ 2.005 | 0.062 |
| Rotary magnitude ÷ 1.416 | 1.17 |
| Rotary magnitude × 1.416 | 1.32 |
| Rotate-half order instead of adjacent pairs | 2.0 |
| No rotary embeddings | 2.3 |

K2-Instruct UD-Q2_K_XL sparse copy (381.9 GB; 31 MB of real headers): all 1,096 tensors, 1.0262 T parameters mapped (1.0264 T in the file),
in 1.2 s, peak footprint 0.76 GB. Source: P §12.2 "R2b"; `r2b/`.

### R2c: DeepSeek-V2-Lite-Chat, trained weights (2026-10-31)

| Part | Bar | Result | |
|---|---|---|---|
| (a) llama.cpp, normal activations | identical on ≥ 2 of 3; mean KL < 0.01 | identical on **1 of 3**; mean KL 0.0058 | **Greedy not met**; KL met |
| (b) float64, normal activations | mean KL < 0.01; same top ≥ 95 % | KL 0.0034; same top 97.9 % | Met |
| (c) float64, exact activations | mean KL < 0.001 | **4.2 × 10⁻¹²**; same top 100 % | Met |
| (d) peak footprint | ≤ 6 GB | 0.31 GB | Met |

| Prompt | Greedy against llama.cpp | KL from llama.cpp | KL from float64 | Same top as float64 | Kansai, tokens/s | llama.cpp, tokens/s |
|---|---|---|---|---|---|---|
| "The capital of Japan is a city that" | differs at token 55 | 0.0057 | 0.0043 | 100 % | 2.84 | 1.00 |
| `def fibonacci(n):` with its docstring | identical | 0.0032 | 0.0016 | 100 % | 2.27 | 0.61 |
| "Water boils at a lower temperature on a high mountain because" | differs at token 5 | 0.0085 | 0.0042 | 93.8 % | 2.61 | 0.77 |

Speeds not clean (llama.cpp ran first with the file cold; another large process resident). Kansai's exact mode 1.45–1.60 tokens/s.
Source: P §12.2 "R2c"; `r2c/`.

### R2g: GLM-4.7-Flash (2026-11-03, PASS)
Int8 mean KL from llama.cpp 0.0053 (0.0034, 0.0041, 0.0082); from float64 0.0032, same top 95.8 %; exact mode 3.6 × 10⁻¹²; peak 0.25 GB;
llama.cpp's own KL to float64 0.0022, 0.0017 and 0.0039; 60.4 of 64 experts touched per layer. Source: P §12.2 "R2g"; `r2g/r2g.json`.

### R2d: K2's real layout, random weights, internal disk (2026-10-31)

| Part | Bar | Result | |
|---|---|---|---|
| (a) finite output, peak footprint | ≤ 6 GB | finite; 0.87 GB | Met |
| (b) page faults against T_c + B / R_fault | within 30 % | 6.92 s against 16.07 s predicted (57 % below) | **Not met** |
| (c) read-ahead against T_c + B / R_bulk | within 30 % | 5.17 s against 3.71 s predicted (39 % above) | **Not met** |

Per token, 14.95 GB read cold: compute 0.73 s (attention 0.23, experts 0.35, dense layer and head 0.13); R_bulk 5.01 GB/s, R_fault 0.97 GB/s.
Sustained cold reads of one token, no compute: 4.95, 5.06, 4.76, 4.14, 3.96, 3.82, 3.52, 3.52, 3.45, 3.22, 3.22, 3.23 GB/s, then 4.96, 5.06,
5.04 after 60 s of rest. Plain mapping 10.3–10.8 s per token. V2-Lite with warm pages 4.0–4.4 tokens/s.

Expert reuse (LRU replay of real router picks, 512 tokens per text):

| Slots per layer, in tokens' worth of experts | V2-Lite, 64 experts, Wikipedia / Python | Qwen3-30B, 128 experts, Wikipedia / Python |
|---|---|---|
| ½ | 3.3 % / 2.8 % | 3.9 % / 4.0 % |
| 1 | 19.9 % / 15.8 % | 34.9 % / 33.5 % |
| 2 | 37.4 % / 36.9 % | 60.9 % / 62.2 % |
| 4 | 59.0 % / 58.5 % | 79.1 % / 81.0 % |
| 8 | 86.7 % / 87.8 % | 94.8 % / 94.3 % |
| Overlap with the next token | 28 % / 23 % | 48 % / 46 % |

Source: P §12.2 "R2d"; `r2d/`.

### R2e: managed expert cache, internal disk (2026-10-31)

| Check | Bar | Measured | Met |
|---|---|---|---|
| (a) V2-Lite logits with and without the cache, 32 tokens | byte-identical | byte-identical | yes |
| (b) K2 layout, S against T_c + E / R_sust | within 30 % | 2.98 s against 2.90 s (+2.7 %) | yes |
| (c) V2-Lite held out, against T_c,lite + E_lite × (1 − h) / R_sust | within 30 % | 0.320 s against 0.242 s (+32.1 %) | **no** |
| (d) U / S | ≥ 1.5 | 5.57 s / 2.98 s = 1.87 | yes |
| (e) Finite output, peak footprint | ≤ 6 GB | finite, 0.91 GB | yes |

R_sust 4.32 GB/s (odd and even passes steady at 3.6 and 5.0 GB/s); V2-Lite hit rate 40.4 % calibration, 41.7 % held out; V2-Lite's reads
an effective 3.2 GB/s. Source: P §12.2 "R2e"; `r2e/r2e.json`.

### R2f rerun: the external SSD (2026-11-02, PASS)
V2-Lite held out on the SSD 1.259 s per token against 1.255 s predicted (+0.3 %), with R_file 0.614 GB/s, T_c 0.075 s, h 0.404 (0.417 held out),
E 1.22 GB; logits byte-identical over 32 tokens; peak 0.59 GB. Drive: writes 0.36 GB/s for the first 4 GB, then 0.21–0.23 GB/s to 60 GB; the
14 GB copy 0.32 GB/s; R_sust 0.702 GB/s at 4 threads; over 5 minutes, passes at 0.70 or 0.87–0.90 GB/s (mean 0.84), unexplained; after 60 s
rest 0.60, 0.79, 0.61 GB/s; no throttling. Internal disk's copy, reported: R_file 3.41 GB/s, 0.318 s against 0.286 s predicted (+11.4 %).
Source: P §12.2 "R2f" (rerun); `r2f/r2f.json`.

### R2: Kimi K2 from the SSD (run 2, 2026-11-04 10:27–13:32, other large process paused)

| Bar | Measured | Met |
|---|---|---|
| (a) Mean KL from llama.cpp, normal mode, 3 × 64 positions | 0.00131 (prompts 0.00107, 0.00072, 0.00215) | yes |
| (b) Normal mode against float64, 48 positions: mean KL; same top token | 0.00163; 100 % | yes |
| (c) Exact mode against float64: mean KL | 3.2e-12 | yes |
| (d) Prompts 1–2's decode time against T_c + E × (1 − h) / R, within 30 % | 12.86 s against 9.36 s predicted: **37.4 % slower** | **no** |

Calibration (prompt 0): T_c 1.36 s, hit rate 0.357, 9.90 s a token. Judged prompts: 13.49 and 12.23 s a token, hit rate 0.323; reading 8.81 s
against 8.41 s modelled. llama.cpp 0.077–0.081 tokens/s (13.0 s a token on prompt 0); Kansai 0.078 tokens/s on the judged prompts. Peak
footprint 1.04 GiB; 261–322 of 384 experts touched per MoE layer. Cross-entropy on 512 held-out Wikipedia tokens: 0.8838 (file's YaRN betas)
against 0.8807 (published config's). The 512-token prefill took 715 s. Source: P §12.2 "R2"; `r2/`.

### R2h: where the time goes (2026-11-04, MEASURED)
All 12 io settings read 0.611–0.637 GB/s (today's setting 0.621; best 0.637). Trace: 9.90, 10.96 and 10.25 s a token (mean 10.37 over 189 tokens),
hit rates 0.357, 0.297, 0.349; major faults 24,600–34,100 a token. Replay: LRU at 8, 10, 12, 16, 24 slots: 0.334, 0.355, 0.380, 0.424, 0.486;
LFU at 12: 0.401. Hot experts on the internal disk (10, 20, 30 GB): 5.1 %, 8.7 %, 11.9 % of bytes. Next layer's router names 77.3 % of its experts.
Source: P §12.2 "R2h"; `r2h/`.

### R2i: pinning, overlap, read-ahead (2026-11-04 14:44–16:00, FAIL)

| Bar | Measured | Met |
|---|---|---|
| (a) after's logits against before's, 192 positions | bit-identical; both arms are also bit-identical to R2's run 2 | yes |
| (b) after's mean time per decode token ≤ before's / 1.10 | 10.43 s against 10.50 s: **1.007×** | **no** |

Per prompt: before 10.07, 10.99, 10.44 s; after 9.97, 11.14, 10.19. Per token, before against after: waiting on reads 8.63 against 4.57 s; rest of the
step 1.66 against 5.65 s; experts read on demand 319.6 against 92.8 (226.8 guesses used, 93.7 dropped); major faults 34,800 against 30,300; peak
1.12 GiB both; pinning locked 7.16 GB. Prompts 15–19 % faster (67, 98, 74 s against 79, 116, 90). Source: P §12.2 "R2i"; `r2i/`.

### PX1: experts in a second process (2026-11-04 16:47–18:02, PASS)
Bit-identical at 192 positions. 22.13 s a token against 10.50 s for one process; prompts 78.9, 115.3, 90.1 s against 79.3, 116.2, 90.4; 60 requests and
8.7 MB a token; client hit rate 0.340; 6.5 s a token waiting on its own reads. Diagnostic (prompt 0, 16 decode tokens from cold, not a result):

| Setup | s/token | Major faults |
|---|---|---|
| one process, 8 slots | 10.92 | 49,000 |
| one process, 4 slots | 10.15 | 22,000 |
| one process beside a process that only maps the 8 shards | 11.39 | 59,000 |
| pooled, server attached but given no experts | 14.00 | 150,000 |
| pooled, 4 slots each | 18.42 | 290,000 |
| pooled, 8 slots each | 22.71 | 473,000 |
| pooled, the server with no WeightStream (never evicts) | 23.27 | 473,000 |

Source: P §12.2 "PX1"; `px1/px1.json`.

### R2j: 12-slot LFU cache (2026-11-04 18:48–20:18, FAIL)

| Bar | Measured | Met |
|---|---|---|
| (a) after's logits against before's, 192 positions | bit-identical; both also equal R2's run 2 | yes |
| (b) after's mean time per decode token ≤ before's / 1.05 | 13.52 s against 11.50 s: **0.85×, slower** | **no** |

Hit rate 0.401 against 0.334; time waited on reads 8.64 → 1.98 s a token; major faults 66,000 → 171,000 a token, with 69 % reported free. Before
ran slower than R2i's before arm (11.50 against 10.50 s) in a later window. Source: P §12.2 "R2j"; `r2j/`.

### W1: compressing K2's weights (2026-11-03, FAIL)
256 chunks of 1 MiB of Q2_K blocks; R = 0.614 GB/s. Best arm zlib split by field: ratio 0.946, decode 1.90 GB/s, delivered 0.484 GB/s, 0.79× raw.
Zlib whole: ratio 0.979, 0.78×. Xz: ratio 0.946–0.983, decode 0.12 GB/s, 0.16×. Order-0 entropy per byte: scales 0.840, codes 0.973, d 0.723,
dmin 0.731, overall 0.936; bound 1.07×. Source: P §12.2 "W1"; `w1/w1.json`.

### BI1: batch-invariant mode (2026-11-05 10:05–10:26, PASS)

| Bar | Measured | Met |
|---|---|---|
| (a) Qwen3: one call = 512 one-token calls = 8 calls of 64 | identical logits at 512 of 512 positions and identical cache rows, both comparisons | yes |
| (b) K2: one call = 64 one-token calls | identical logits at 64 of 64 positions and identical cache rows | yes |
| (c) text coded from one call decodes one token at a time | identical, 2,048 characters, in a fresh process | yes |
| (d) cost on Qwen3 | per one-token call 0.108 s against 0.087 s, **1.25×**; one-call prefill of 512 ids 5.3 s against 9.5 s, **0.56×** | yes |

K2: one call of 64 ids 270 s, 64 one-token calls 774 s (2.9×). CPU path only. Source: P §12.2 "BI1"; `bi1/`.

### FT1: fine-tuning Kimi K2 (2026-11-05, PASS)

| Bar | Measured | Met |
|---|---|---|
| (a) frozen output = K2's own | training window 0: byte-identical to the input of layer 60 in a one-call batch-invariant prefill (a fresh process, new build, 705 s) | yes |
| (b) test loss ≥ 1.0 % lower with the adapters | **2.7844 → 2.5618, 8.0 % lower** on the 4 test windows, which nothing was chosen on | yes |
| (c) stopped after 6 and resumed = run B | state hashes identical at all 12 compared steps. Also, the rerun's steps 1–14 equal the void first attempt's, step for step | yes |
| (d) lower in normal use | test window 0 through K2's normal forward: 2.6717 without, 2.4495 with the adapters | yes |
| (e) peak footprint ≤ 6 GB | training 5.71 GB (both processes), run B 5.69 GB, check 3.83 GB | yes |

Frozen part: 60 layers over 40 windows of 512 tokens (20,480 tokens) in 99 minutes, about 95 s a layer, 0.29 s a token for the whole depth, each
weight read once (computed in the void first attempt and reused). Training: 120 steps in 28 minutes (14 s a step), LoRA rank 16 on layer 60 only.
Held-out loss every 8 steps: 2.5968, then 2.5661, 2.4753, 2.4262, 2.3976, 2.3892, 2.3673, 2.3632, 2.3586, 2.3587, 2.3533, 2.3695, **2.3530**
(step 96), 2.3661, 2.3593, 2.3603. Source: P §12.2 "FT1"; `ft1/ft1.json`.

---

## 7. The cost of checking

### VC3: refereed training dispute (2026-11-03 22:24, PASS)
Small model (2 layers, width 64), 64 AdamW steps on the CPU, 4 kinds of cheat × 10 trials plus 10 honest pairs. Every dispute: 7 hash requests to
each side and one replayed step; 102 s for all 50 trials. Source: P §12.2 "VC3"; `vc/vc3.json`.

### VR1: receipts for K2's answer (2026-11-04 22:56–23:14, PASS)

| Bar | Measured | Met |
|---|---|---|
| (a) recording changes no bit | the honest worker's 17 logit rows equal R2's run 2's first 17, bit for bit | yes |
| (b) 24 step checks and 24 expert checks, cold referee | 24/24 and 24/24 reproduce their hashes | yes |
| (c) each cheat at its exact call and layer, changed part first, settled for the honest side | expert at (5, 30) → `expert 61`; router at (9, 45) → `picks`; cache row at (12, 15) → `k`; all three for the honest receipt | yes |

Step check median 0.36 s (at most 1.54 s); expert check 0.028 s (reading 16 MB); settling 0.03, 0.15 and 0.40 s; decode with recording 10.31 s a
token; receipt 1.24 MB and witness 90.7 MB for 17 calls. Source: P §12.2 "VR1"; `vr1/`.

### PC1: shared prompt cache (2026-11-04 23:15–23:59, PASS)

| Bar | Measured | Met |
|---|---|---|
| (a) A's and B's addresses | equal (`5623143413b86a54…`), at 12 and at 3 threads | yes |
| (b) the consumer's 8 logit rows against B's | bit-identical | yes |
| (c) a copy with one value of layer 1's keys changed | refused on load | yes |
| (d) A's layers 0, 17, 38 and 59 | all four check out | yes |
| (e) the forger's address; its layer 0 | different (`5225293a…`); layer 0 fails | yes |

Export 731 s at 12 threads and 850 s at 3; load 0.5 s; layer check 3.4 s (layer 0) and 10–14 s (MoE layers); rows 136 MB for 512 tokens; witness
1.8 GB; consumer decode 34 s for 8 tokens; publishers' own decode 24.9 and 44.8 s a token (cause untested). Source: P §12.2 "PC1"; `pc1/`.

### PS1: first-sample proofs (2026-11-05 09:10–09:59, PASS)

| Bar | Measured | Met |
|---|---|---|
| (a) proving changes no bit | the rule without a Recorder: the same 16 tokens and the same logits at all 16 calls | yes |
| (b) the proof replays from its rule | same tokens, seed, receipt chain and logits (a fresh process, 344 s) | yes |
| (c) the honest proof checks | all 16 draws (0.01 s for all 16, no model), all 16 calls' logits (about 0.01 s each), and 8 random (call, layer) steps in every part (0.14–0.20 s each) | yes |
| (d) answers from other seeds are rejected where they first differ | salts 1 and 4 first differ at token 0, salts 2 and 3 at token 2; each is valid under its own salt and rejected, shown as canonical, at exactly that token | yes |
| (e) forced token and doctored logits | forced: rejected at step 9 (token 11 for the honest 13). Doctored: the draws check (the raised token, 316, was drawn at step 5), and the logits fail at call 5 and nowhere else | yes |

Receipt 1.18 MB, witness 97 MB; each proof 260–430 s (prompt plus 16 tokens); peak 1.36 GB. Source: P §12.2 "PS1"; `ps1/ps1.json`.

### SW1: experts on untrusted servers (2026-11-05 10:37–11:09, PASS)

| Bar | Measured | Met |
|---|---|---|
| (a) honest servers give one machine's bits | 17 of 17 calls identical to the one-process run; 10,159 answers agreed, none disagreed, no one dropped | yes |
| (b) one liar dropped, output exact, evidence rechecks | server 1 caught at call 0 (layer 1, expert 327) and dropped, no other; 17 of 17 calls identical; its 4 pieces of evidence recheck from the model file in a fresh process (0.11 s) | yes |
| (c) colluders caught by 5 % audits, evidence rechecks | servers 1 and 2 both dropped at call 0, after 35 agreed answers, by the second audit; 2 of 2 pieces of evidence recheck | yes |

22–24 s a token in every run (10–13 s for one process); the honest run moved 124 MB to the servers and 661 MB back over 17 calls. Source:
P §12.2 "SW1"; `sw1/`.

### VT1: training lineage (2026-11-05 10:33–10:36, PASS)

| Bar | Measured | Met |
|---|---|---|
| (a) each schedule through the store ends as it does alone | cosine, linear, constant and step: 4 of 4 identical state hashes | yes |
| (b) the sweep's work ≤ 0.6 of four runs alone | 256 steps of work against 512: **0.50** | yes |
| (c) forged checkpoint refused, fifth schedule exact, checkpoint replaced | refused at step 96; started from step 80; ends as alone; a second run uses the replaced checkpoint | yes |
| (d) bisect finds the poisoned step | step **101**, with 10 probes and 5 replayed steps, in 2.5 s | yes |
| (e) undo ends in clean linear's state | identical; clean linear's own checkpoint at step 128 was already in the store, so undo computed nothing and replayed 16 steps to check it | yes |

Sweep 53 s against 105 s for the four runs alone. Source: P §12.2 "VT1"; `vt1/vt1.json`.

### UL1: forging unlearning under exact replay (2026-11-04 23:59 – 11-05 00:02, FAIL on bar c)

| Bar | Measured | Met |
|---|---|---|
| (a) exact verifier, honest transcript, every step | 512/512 accepted | yes |
| (b) exact verifier rejects every forged segment, every α whose weights differ, every K | all 6 α changed the weights; every forged segment rejected at K = 1, 16 and 32 | yes |
| (c) some α and K where the tolerance verifier accepts every forged segment, with the forged model's loss on U below the honest one's | no α and K where it accepted all; at best 21 of 29 (α = 10⁻⁵, K = 1) | **no** |

ε (CPU against GPU on honest segments): 1.5 × 10⁻⁴ at K = 1, 5.5 × 10⁻⁵ at K = 16, 2.1 × 10⁻⁵ at K = 32. Original model's loss on U 6.273; honest
unlearned model's 6.688.

| α | Loss on U below honest | Accepted by tolerance |
|---|---|---|
| 1 | 0.415 | 0, 0, 0 |
| 10⁻² | 0.035 | 0, 0, 0 |
| 10⁻⁴ | 7.7 × 10⁻⁴ | 9/29, 3/16, 1/11 |
| 10⁻⁵ | 6.8 × 10⁻⁵ | 21/29, 10/16, 5/11 |

Source: P §12.2 "UL1"; `ul1/ul1.json`.

### EA1: exact expert knockouts in K2 (2026-11-05 00:02–00:13, PARTIAL)

| Bar | Measured | Met |
|---|---|---|
| (a) no knockout gives the receipt's logits, bit for bit | all three calls | yes |
| (b) top 10 knockouts carry ≥ half the summed \|Δ log p\| for ≥ 2 of 3 calls | 15.4 % (" sleeps"), 9.6 % (" traditions"), 9.3 % (" technology") | no |

1,440 knockouts in 624 s (0.43 s each), peak 0.91 GiB. Source: P §12.2 "EA1"; `ea1/ea1.json`.

### Q1: reproducible quantization (2026-11-04 21:49–22:56, PASS)

| Bar | Measured | Met |
|---|---|---|
| (a) every Kansai arm gives the same bytes for every tensor | all four arms (main build at 12 threads and at 3, standalone arm64 -O0, standalone x86_64 -O3 under Rosetta 2): digest `6c1ac59355e4ee42` over all 338 tensors | yes |
| (b) Kansai equals one of llama.cpp's outputs on every block | equal to llama.cpp's **x86_64** output on all **119,216,128** Q4_K blocks | yes |

llama.cpp's arm64 and x86_64 outputs differ in 470,886 blocks (0.39 %). Times for the whole 61.1 GB F16 model: Kansai main build 528 s (drive-limited),
standalone arm64 -O0 1,395 s, x86_64 -O3 285 s; llama.cpp 228 s (arm64, 8 threads) and 337 s (x86_64). Source: P §12.2 "Q1"; `q1/`.

---

## 8. MP1: KansaiML against MLX and PyTorch-MPS on real models

Both parts were frozen before their measured runs and both passed. One machine (M4 Pro, 24 GB), each run in a fresh process, the arms'
order rotated per seed, the other large process stopped. Memory is each framework's own count of live allocations, in GB of 2³⁰ bytes;
PyTorch's is sampled, so a lower bound. Step time is the median over seeds of each run's median step.

**MP1a: GPT-2 small (124 M) from scratch, bfloat16, 300 steps, seeds 1–3: PASS** (frozen 2026-11-05 22:35 CET).

| Arm | Step | Tokens/s | Peak live memory | Validation loss (mean; by seed) |
|---|---|---|---|---|
| KansaiML, bf16 + float32 master | 0.813 s | 5,036 | **4.28 GB** | 6.4892 (6.4994, 6.4787, 6.4895) |
| MLX 0.29.3, bf16, `mx.compile` | **0.742 s** | **5,522** | 7.10 GB | 6.5217 (6.5348, 6.5108, 6.5197) |
| PyTorch 2.8.0 MPS, autocast bf16 | 1.109 s | 3,693 | ≥ 9.18 GB | **6.4887** (6.4990, 6.4785, 6.4886) |
| *Addendum:* MLX with Adam's bias correction | 0.770 s | 5,317 | 7.10 GB | 6.5242 (6.5371, 6.5150, 6.5206) |

Bars: speed 1.097× MLX's step (≤ 1.25), memory 0.60× (≤ 0.8), quality 1.00008× PyTorch's (≤ 1.01), all finite. Reported, seed 1, 30
steps: MLX bf16 uncompiled 0.874 s and 7.00 GB; float32, Kansai 1.145 s and 13.01 GB, MLX 1.096 s and 11.90 GB, PyTorch 1.169 s and
≥ 10.46 GB. The frozen MLX arm ran without bias correction (MLX's default); the addendum shows that was not the cause of its 0.5 %.

**MP1b: Qwen2.5-0.5B fine-tuned with LoRA (rank 8, all 168 projections), 200 steps, seeds 1–3: PASS** (frozen 2026-11-05 23:41 CET).

| Arm | Step | Tokens/s | Peak live memory | Validation loss before → after (mean; by seed) |
|---|---|---|---|---|
| KansaiML, bf16 base, bf16 adapters + float32 master | 1.210 s | 1,692 | **4.49 GB** | 2.8297 → **2.5898** (2.5890, 2.5881, 2.5922) |
| MLX 0.29.3 + mlx-lm 0.29.1, compiled, fp32 adapters | **1.047 s** | **1,956** | 10.04 GB | 2.8296 → 2.5903 (2.5892, 2.5883, 2.5933) |
| PyTorch 2.8.0 MPS + transformers 4.57.6 + peft 0.17.1 | 1.485 s | 1,379 | ≥ 9.22 GB | 2.8302 → 2.5909 (2.5900, 2.5895, 2.5931) |

Bars: speed 1.156× MLX's step (≤ 1.25), memory 0.49× the lower other (PyTorch's lower bound; 0.45× MLX's) (≤ 0.8), quality 0.9998×
MLX's (≤ 1.01), correctness: the checkpoint's loss within 0.015 % of transformers' (≤ 0.5 %), all finite. Footprints, reported: 2.57,
11.25 and 15.08 GB.

*Where Kansai's MP1b step goes* (development profile after the runs, not judged; 3 steps in profile mode): 1.165 s of GPU kernel time in
a 1.173 s step. Products 941 ms (the base and output products at about 5.3 TFLOP/s; the rank-8 LoRA products at 0.2–0.75 TFLOP/s, about
140 ms in all), elementwise multiplies and adds 67 ms (168 of them the adapters' gradient scaling), attention 79 ms, SwiGLU 49 ms.
After two changes that keep every bit (the adapters' gradient scale folded into the products' loads; SwiGLU four elements per
thread): elementwise 8 ms, SwiGLU 16 ms, and the step 1.07–1.11 s against 1.16–1.21 s before, about 1.04× MLX's MP1b median
(development, not judged; a third attempt, a narrow-product kernel, was slower and removed). DEVLOG "MP1".
