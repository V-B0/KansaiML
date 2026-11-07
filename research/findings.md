# Findings: every test, grouped by theme

This file covers every row of RESULTS.md's "Every test" table (111 rows, MP1a, MP1b and CR1 added 2026-11-06), and a
list of tests that were designed or planned but never frozen or run. Each entry gives the question, the frozen bar,
the verdict, the key numbers and a pointer.

**Pointers.** "P §x" is a section of `KANSAI_PROTOCOL.md`; the test's own block there carries the full bar, amendments
and result. Result paths are relative to `experiments/protocol/results/`. "DEVLOG: …" names a DEVLOG section.
See [`data_index.md`](data_index.md) for scripts.

**Verdict legend** (from RESULTS.md): PASS / FAIL against the frozen bar; PARTIAL; INVALID (the test itself was broken);
MEASURED (no bar); BUILT (engineering, judged by its tests); SHELVED (not run, for a stated reason). RESULTS.md also
uses FIXED for three security passes and "formal PASS, weak" for L2-a; neither is in its legend.

## Counts

By this file's count of the 111 rows:

| Outcome | Rows |
|---|---|
| PASS (including "PASS after a logged correction", "PASS (law credited)", and P3-lite's run 4) | 32 (MP1a and MP1b added) |
| FAIL | 46 |
| PARTIAL | 4 (T1b, MX1, EA1, E1b) |
| INVALID | 1 (R2f; P3-lite run 1 is inside the P3-lite row) |
| MEASURED | 8 |
| formal PASS, weak | 1 (L2-a) |
| SHELVED | 1 (S1) |
| BUILT | 14 |
| FIXED | 3 |
| Local bars passed, main bar pending | 1 (CR1) |

## Contents

1. [Exact and reproducible computation](#1-exact-and-reproducible-computation)
2. [Training speed, low precision and kernels](#2-training-speed-low-precision-and-kernels)
3. [Giant mixture-of-experts models on a laptop](#3-giant-mixture-of-experts-models-on-a-laptop)
4. [Verifiable inference and training](#4-verifiable-inference-and-training)
5. [Data and knowledge: hyperzip, count memory, knowledge files](#5-data-and-knowledge-hyperzip-count-memory-knowledge-files)
6. [Distillation packs](#6-distillation-packs)
7. [Distributed and crowd training](#7-distributed-and-crowd-training)
8. [Compression and quantization](#8-compression-and-quantization)
9. [Training methods at small scale](#9-training-methods-at-small-scale)
10. [Frozen but not finished; designed or planned but not frozen](#10-frozen-but-not-finished-designed-or-planned-but-not-frozen)
11. [Coverage check against RESULTS.md](#11-coverage-check-against-resultsmd)
12. [Inconsistencies noticed in the sources](#12-inconsistencies-noticed-in-the-sources)

---

## 1. Exact and reproducible computation

*Theme summary.* On this M4 Pro, KansaiML's training repeats bit for bit across runs and thread counts in every mode
tested; the fixed-order mode also agrees between the SME and NEON kernels and costs 1.11× a normal step. Streaming a
model through disk, reading data from a `.hzip`, and backing a memory layer with the slot store all change no bit.
Batch-invariant mode makes a token's bits independent of how it is batched, on the CPU. Across two different Macs
nothing is shown yet (VC1 bar B).

### Stage 2 — training from a `.hzip`
- **Question:** is training from a `.hzip` identical to training from raw arrays?
- **Bar:** bit-identical losses.
- **Verdict:** PASS.
- **Key numbers:** 24/24 step losses identical; a reader reopened at step 12 continued exactly. Toy model and data, CPU only.
- **Pointer:** P §9.5 (C6 result, "Stage 2"); `tests/test_hzip_training.py`; no results directory. DEVLOG: "hyperzip stage 2".

### Store L1 — the slot store
- **Question:** a 10¹²-slot store with lazy seeds, exact Adam state and resume.
- **Bar:** tests.
- **Verdict:** BUILT.
- **Key numbers:** 60,000 written slots in a declared 10¹²-slot space take 12.8 MB (the first, whole-page version took 737 MB);
  60 Adam steps bit-identical to a dense table; snapshot-restore and close-and-reopen reproduce the uninterrupted run.
- **Pointer:** P §3.2.1; `python/kansai/slotstore.py`, `tests/test_slotstore.py`. DEVLOG: "The slot store".

### Store + model — a memory layer on the slot store
- **Question:** can a real memory layer live in the slot store?
- **Bar:** bit-identical to a dense table.
- **Verdict:** PASS.
- **Key numbers:** 40/40 losses and the final table identical. Needed single-threaded deterministic PyTorch; multi-threaded
  CPU PyTorch was not repeatable even for the dense control. Committing every step made the log about 35× the live data (223 MB for 6.3 MB).
- **Pointer:** P §7 ("the memory layer running on the slot store"); `p1/store_equiv.json`.

### R1a — out-of-core training, on a small model
- **Question:** is training with weights and Adam state streamed through disk exact? (57 M parameters, internal disk)
- **Bar:** loss, weights, m, v bit-identical over 10 steps in both streamed modes; streamed footprint ≤ 50 % of in-RAM;
  stall with overlap ≤ 50 % of in-line.
- **Verdict:** PASS.
- **Key numbers:** bit-identical in both modes; 0.64 GB against 8.21 GB in RAM (7.8 %), though the 8.21 GB is mostly the
  in-RAM run's graph; stall 1.1 % against 44 %. R1's own ≥ 2× RAM case and its 10 % stall bar on the external drive are untested.
- **Pointer:** P §12.2 "R1a"; `r1a/r1a.json`.

### Fixed-order kernels (`kansai.use_fixed_order()`)
- **Question:** matrix products that give the same bits on any chip, thread count or kernel.
- **Bar:** equal to the scalar fused-multiply-add chain bit for bit; VC1 bar A.
- **Verdict:** BUILT; VC1 bar A PASS.
- **Key numbers:** every output is one fma chain over k in increasing order. NEON ~110 GFLOP/s a core; SME ~1,250 GFLOP/s on one
  thread and 1,100–3,150 on 12, against Accelerate's 1,800–3,200. 144 products (subnormals and signed zeros included) equal the
  scalar chain on both kernels. GPU kernel (2026-11-04): products equal the same chain, 2.0–2.4 TFLOP/s against MPS's 4.0–5.3;
  a GPU step at 1.78× MPS's, repeating bit for bit but not equal to the CPU's step. Across Macs: untested.
- **Pointer:** `backend/cpu/src/FixedGemm.cpp`, `FixedGemmSme.cpp`, `backend/metal/src/TrainKernels.mm`, `tests/test_fixed_order.py`.
  DEVLOG: "A kernel that gives the same bits on any chip".

### VC1 bar A — the same bits on this Mac
- **Question:** does each training mode give the same bits on every run and thread count on this Mac? (MX1's dense model, 64 AdamW steps,
  a SHA-256 of weights and optimizer state after each.)
- **Bar:** every pair identical at all 65 states.
- **Verdict:** PASS. Bar B (across Macs) waits for a second Mac.
- **Key numbers:** 8 of 8 pairs at 65 of 65: CPU, GPU, portable and fixed each twice; CPU, portable and fixed on 12 against 1 thread;
  fixed on SME against NEON. Reported: the CPU (Accelerate) mode equals fixed at 65 of 65 on this M4 Pro; portable equals neither
  after the first step; GPU differs from CPU.
- **Pointer:** P §12.2 "VC1"; `vc/vc1/bar_a.json`, `vc/vc1/`, `vc/vc1_fixed2/`, `vc/vc1b_ref/`.

### VC2 — the cost of exactness on every chip
- **Question:** what does the fixed-order mode cost? (MX1's dense CPU step, 5 alternating runs.)
- **Bar:** fixed mode ≤ 1.6× the normal build, and bit-identical (VC1 bar A).
- **Verdict:** PASS.
- **Key numbers:** 1.11× (0.2245 s against 0.2024 s), round by round 0.94–1.16. NEON forced 1.99× (what an M1–M3 would run);
  portable build 352× (71.3 s a step).
- **Pointer:** P §12.2 "VC2"; `vc/vc2.json`.

### BI1 — batch invariance on real models
- **Question:** does batch-invariant mode give a real model the same bits for a token alone and in a batch, and what does it cost?
  (Qwen3-30B-A3B and Kimi K2, CPU path.)
- **Bar:** Qwen3: 512 ids identical in one call, one at a time and in chunks of 64; K2: 64 ids identical one call vs one at a time;
  one-call textzip decodes; decode ≤ 1.5× and prefill ≤ 3× default.
- **Verdict:** PASS.
- **Key numbers:** identical at 512/512 and 64/64 positions, cache rows too (default mode: 0/512). Decode 1.25× (0.108 s against
  0.087 s a call); prefill 0.56× default's time (5.3 s against 9.5 s). Textzip from one call: 189 bytes, encoded in 6.1 s instead
  of 36.5 s. K2's 64 tokens in one call: 270 s against 774 s. Not new as an idea (CUDA has it).
- **Pointer:** P §12.2 "BI1"; `bi1/qwen.json`, `bi1/textzip.json`, `bi1/k2.json`.

---

## 2. Training speed, low precision and kernels

*Theme summary.* KansaiML's CPU training went from about 1 % of the CPU's capability to within 1.26–1.37× of PyTorch-CPU
(T1, T1b). Its GPU path went from 0.28× PyTorch-MPS (T2) to faster than PyTorch-MPS on an idle GPU (T2b recheck) and
faster than MLX without `mx.compile` (F1), with run-to-run spread of about ±20 %. Float16 did not pay in other
frameworks at these sizes (F2); Strassen lost (ST1); 8-bit training products diverged (LP1). On 2026-11-05 bfloat16
training and four fusion steps were built as development work without bars; their tables are in
[`benchmarks.md`](benchmarks.md). Two judged comparisons against MLX and PyTorch-MPS on real models then passed: GPT-2 small from scratch
(MP1a) and Qwen2.5-0.5B fine-tuned with LoRA (MP1b), at 0.91× and 0.87× compiled MLX's speed, 1.36× and 1.23× PyTorch's, in about half
the memory, with equal validation losses.

### T1 — CPU training against PyTorch-CPU
- **Question:** does Kansai's own CPU training match PyTorch's on the research models?
- **Bar:** ≤ 1.25× PyTorch-CPU step time on S and M (PARTIAL ≤ 2×).
- **Verdict:** FAIL.
- **Key numbers:** 6.34× (S), 2.36× (M). The benchmark still used the one-hot loss (1.0 s of S's 2.9 s). The Shakespeare model went
  1.84 → 0.19 s per step (9.8×), with forward results bit-identical to before.
- **Pointer:** P §12.1; `t0/T1_{S,M}_run{1,2,3}.json`.

### T1b — the second round
- **Question:** the same bar with the fused loss, parallel batched matmuls and a large-block cache.
- **Bar:** as T1.
- **Verdict:** PARTIAL.
- **Key numbers:** 1.37× (S), 1.26× (M); S 4.9× and M 1.9× faster than T1. Kansai used 1.8× PyTorch's memory (S 5.6 against 3.1 GB;
  M 3.9 against 2.2 GB). PyTorch on the GPU was 2.5–3.2× faster than both CPU paths.
- **Pointer:** P §12.1b; `t0/T1b_*`.

### T2 — GPU training against PyTorch-MPS
- **Question:** does Kansai train on the GPU at ≥ 0.7× PyTorch-MPS speed, matching the CPU within 10⁻³ over 100 steps, repeatably?
- **Bar:** speed on S and M; agreement; repeatability.
- **Verdict:** FAIL.
- **Key numbers:** 0.28× (S) and 0.34× (M) of PyTorch-MPS, only 1.1–1.2× Kansai's CPU path: each GPU op waited for the GPU.
  Agreement failed as frozen (6.1 × 10⁻²), but only after the one-batch benchmark had memorized its batch; the first 60 steps agree
  within 3 × 10⁻⁶. Repeatable bit for bit.
- **Pointer:** P §12.2 "T2"; `t0/t2.json`.

### T2b — asynchronous GPU execution
- **Question:** with asynchronous GPU execution, does Kansai train at ≥ 0.7× PyTorch-MPS (or ≥ 2× T2's speed) and match its CPU path
  within 10⁻³ on fresh batches?
- **Bar:** PASS ≥ 0.7× on S and M with agreement and repeatability; PARTIAL ≥ 2× T2's speed on both.
- **Verdict:** PASS.
- **Key numbers:** 1.06× on M (0.111 against 0.118 s/step), 0.75× on S (0.186 against 0.140); 3.2× and 2.7× faster than T2.
  Agreement 9.5 × 10⁻⁷; repeat identical. S's runs spread from 0.111 to 0.229 s. Found afterwards: the other large process ran
  GPU bursts of about 12 s during the runs, so S's 0.75× is a contended figure.
- **Pointer:** P §12.2 "T2b"; `t0/t2b.json`.

### T2b recheck — the same speed runs on an idle GPU
- **Question:** T2b's speed runs with the other large process paused, on the current build.
- **Bar:** none (T2b's verdict unchanged either way).
- **Verdict:** MEASURED.
- **Key numbers:** 1.30× PyTorch-MPS on S (0.107 against 0.139 s/step), 1.08× on M (0.110 against 0.118); every run identical
  to three decimals.
- **Pointer:** P §12.2 "T2b recheck"; `t0/T2r2_recheck.txt` (run 1: `t0/T2r_*`, `t0/t2r_recheck.txt`).

### E1 — CPU and GPU at once
- **Question:** does training on the CPU and GPU at the same time beat the faster engine by ≥ 1.5×?
- **Bar:** speed ≥ 1.5× (PARTIAL ≥ 1.2×) with correctness.
- **Verdict:** FAIL.
- **Key numbers:** 0.98× the GPU alone (0.519 against 0.508 s/step); exact within 6.3 × 10⁻⁷. The GPU path still leaned on the CPU.
- **Pointer:** P §12.2 (combination round, "E1"); `e1/e1.json`.

### E1b — CPU and GPU at once, on the asynchronous path
- **Question:** with the asynchronous GPU path, does CPU + GPU beat the GPU alone? (E1's 1.5× bar was unreachable by arithmetic
  once the GPU got faster, so a new bar was frozen before running.)
- **Bar:** ≥ 1.15× on S and M; PARTIAL ≥ 1.05× on both or 1.15× on one; correctness.
- **Verdict:** PARTIAL.
- **Key numbers:** 1.16× on M (0.095 against 0.110 s/step), 1.06× on S (0.101 against 0.108), against ceilings of 1.37× and 1.32×;
  two runs agree to 1 %; loss within 1.2 × 10⁻⁶. Both runs' idle checks flagged one sample, shown to be the GPU counter reading back
  the last benchmark: invalid by the letter of the condition.
- **Pointer:** P §12.2 "E1b"; `e1b_r2/e1b.json` (judged run 2), `e1b/` (run 1).

### F1 — KansaiML against MLX on the GPU
- **Question:** is KansaiML as fast as MLX, Apple's framework, on the Mac's GPU?
- **Bar:** Kansai ≥ 0.8× MLX's speed on S and M.
- **Verdict:** PASS.
- **Key numbers:** Kansai 1.71× faster than MLX on S (0.191 against 0.327 s), 1.45× on M (0.214 against 0.310); 1.37× and 1.16×
  faster than PyTorch-MPS. Medians of 3 with about ±20 % run-to-run spread. MLX without `mx.compile`. On the CPU Kansai is level with
  PyTorch and 2.6–2.7× faster than MLX.
- **Pointer:** P §12.2 "F1"; `f1/f1_verdict.json`, `f1/*`.

### F2 — float16 on the GPU
- **Question:** does float16 make GPU training much faster?
- **Bar:** float32 / float16 time ≥ 1.5 on S and M in MLX or PyTorch (then a quality run).
- **Verdict:** FAIL (no quality run).
- **Key numbers:** MLX 1.24× and 1.15×; PyTorch 0.90× and 0.98× (slower). The steps are not arithmetic-bound in float32.
- **Pointer:** P §12.2 "F2"; `f1/mlx_float16_*`, `f1/torch_float16_*`.

### ST1 — Strassen's multiply
- **Question:** does Strassen's multiply beat plain matmul at real sizes?
- **Bar:** some level ≥ 1.3× faster at 4,096, error < 10⁻³, GPU or CPU.
- **Verdict:** FAIL.
- **Key numbers:** best at 4,096: 0.24× on the GPU (123 ms against 29.5 ms), 0.66× on the CPU (72 ms against 47 ms). Slower at every
  size and level. One level saves at most 1.14×.
- **Pointer:** P §12.2 "ST1" (renamed from S1); `s1/s1.json`.

### LP1 — low-precision matrix products in training
- **Question:** does training survive 8-bit matrix products? (Fake quantization, per-row rounding, T3a's S recipe, 2 seeds.)
- **Bar:** forward and backward at 8 bits ≤ 1.0 % above float32.
- **Verdict:** FAIL.
- **Key numbers:** forward and backward at 8 bits diverged: 17.67 against 3.9986. Forward alone at 8 bits 4.0811 (2.06 % above);
  4 bits diverged (151.9).
- **Pointer:** P §12.2 "LP1" (renamed from P1); `p1/p1.json`, `p1/f*_b*_seed*.json`.

### MP1a — GPT-2 small from scratch, against MLX and PyTorch-MPS
- **Question:** is KansaiML a real alternative on a Mac at GPT-2 small's size (124 M), for speed, memory and quality? (300 steps, seeds
  1–3, bfloat16: Kansai with a float32 master, MLX 0.29.3 compiled, PyTorch 2.8.0 MPS autocast)
- **Bar:** Kansai's step ≤ 1.25× the faster other arm's; peak live memory ≤ 0.8× the lower other arm's; validation loss ≤ 1.01× the
  better other arm's; every loss finite.
- **Verdict:** PASS.
- **Key numbers:** step 0.813 s against MLX's 0.742 s (0.91× its speed) and PyTorch's 1.109 s (1.36× faster); peak 4.28 GB against
  7.10 GB (0.60×) and ≥ 9.18 GB; validation loss 6.4892 against PyTorch's 6.4887 and MLX's 6.5217. MLX ran without Adam's bias correction
  (its default, found after the run); rerun with it (reported addendum), MLX's loss is 6.5242, still 0.55 % above. Reported: float32 in
  Kansai uses the most memory of the three (13.01 GB).
- **Pointer:** P §12.2 "MP1a"; `mp1a/mp1a_verdict.json`, `mp1a_mlxbc/`.

### MP1b — a pretrained model fine-tuned with LoRA, against MLX and PyTorch-MPS
- **Question:** does KansaiML fine-tune a real checkpoint (Qwen2.5-0.5B, LoRA rank 8 on all 168 projections, 200 steps, seeds 1–3) as
  well as mlx-lm and transformers + peft?
- **Bar:** MP1a's three bars, plus correctness (the checkpoint's validation loss within 0.5 % of transformers') and every loss finite.
- **Verdict:** PASS.
- **Key numbers:** step 1.210 s against MLX's 1.047 s (0.87× its speed) and PyTorch's 1.485 s (1.23× faster); peak 4.49 GB against
  10.04 GB (0.45×) and ≥ 9.22 GB; validation loss 2.5898 against 2.5903 (MLX) and 2.5909 (PyTorch), all within 0.04 %; the checkpoint's
  loss within 0.015 % of transformers'. A development profile afterwards (not judged): the step is GPU-bound, products are 81 % of it, and
  the rank-8 LoRA products (≈ 140 ms) and the adapter-scale multiply (≈ 50 ms) roughly account for the gap to MLX. Two
  bit-preserving changes afterwards brought the step to 1.07–1.11 s, about 1.04× MLX's (development, not judged).
- **Pointer:** P §12.2 "MP1b"; `mp1b/mp1b_verdict.json`. Built for it: `kansai.hf`, `core.lora_linear`, RMSNorm/SwiGLU/rotary/GQA kernels,
  autograd's storage-free graph twins (DEVLOG "MP1").

### Development builds without a bar (2026-11-05)
Not tests: bfloat16/float16 training ("master", "kahan", "stochastic" and "nearest" optimizer precisions) and fusion compiler
steps 1–4 (bfloat16 GPU kernels, fused attention, Linear epilogues, heads in place and gradient folding). They change no float32
bit (VC1's digests identical in all five modes after each step). Headline development numbers, one machine, not judged: a 256-token
GPT step went from 232 ms (bfloat16, converting path) to 57.4–57.7 ms after step 4, against float32's 70.1 ms, at 0.42× float32's
peak memory; at 2,048 tokens 1.48× faster in 0.19× the memory. Tables: [`benchmarks.md`](benchmarks.md) §3. DEVLOG sections
"bfloat16 and float16 training" and "compiler step 1"–"compiler step 4".

---

## 3. Giant mixture-of-experts models on a laptop

*Theme summary.* KansaiML runs Qwen3-30B-A3B at 2 bits at about 3 tokens/s in 0.25 GB of its own memory, and Kimi K2
(1.026 T parameters, 381.9 GB file) from the external SSD at about 0.08 tokens/s, agreeing with llama.cpp and with a
float64 model within the frozen accuracy bars. Every speed bar for K2 failed: decode is set by bytes per token over the
drive's ~0.62 GB/s, and macOS's page cache would not hold a larger expert cache. llama.cpp ran K2 at about the same speed,
so there is no speed lead. Several greedy-agreement bars failed at near-ties that the exact float64 model also "fails".
A LoRA fine-tune of K2 ran on the laptop and replayed bit for bit (FT1).

### R2a — a real 30 B MoE at 2 bits
- **Question:** does Kansai run Qwen3-30B-A3B (Unsloth UD-Q2_K_XL, 11.8 GB) at 2 bits, matching llama.cpp?
- **Bar:** greedy identical on ≥ 2 of 3 prompts; mean KL < 0.01; footprint ≤ 6 GB.
- **Verdict:** FAIL (greedy only).
- **Key numbers:** identical on 1 of 3; KL 0.0027; footprint 0.25 GB; 2.75–3.53 tokens/s (llama.cpp 2.04–2.26; not clean, T3c
  shared the machine). At the first disagreement, an exact float64 model from the file: Kansai's exact path matches it
  (error 9 × 10⁻⁷, KL 0), its int8 path is at KL 0.0003, llama.cpp at 0.0207. A Q2_K sign error was found only on the real file.
- **Pointer:** P §12.2 "R2a"; `r2a/r2a.json`, `r2a/diag.json`, `r2a/exact.json`.

### R2b — K2's architecture before any weights
- **Question:** does Kansai's K2 architecture match a float64 model and llama.cpp, and does K2's real layout load? (random weights; real headers)
- **Bar:** logit error < 2 × 10⁻⁵; KL from llama.cpp < 0.01 and same top ≥ 90 %; all tensors of K2-Thinking map, 1.0–1.1 T, ≤ 60 s, ≤ 2 GB.
- **Verdict:** FAIL (all three parts).
- **Key numbers:** error 2.47 × 10⁻⁵ (float32 noise on this file reaches 3 × 10⁻⁵, which the bar ignored); KL 0.077–0.080, same top
  91–92 %; K2-Thinking needs a Q4_1 kernel. Diagnostics: the implemented reading beats every alternative tested by at least 50×;
  K2-Instruct's real layout maps all 1,096 tensors, 1.026 T parameters in 1.2 s at 0.76 GB. The remaining llama.cpp gap is unexplained.
- **Pointer:** P §12.2 "R2b"; `r2b/`.

### R2c — trained weights in K2's family
- **Question:** do trained weights in K2's architecture family (DeepSeek-V2-Lite-Chat, 15.7 B, Q6_K) match llama.cpp and a float64 model?
- **Bar:** identical to llama.cpp on ≥ 2 of 3, KL < 0.01; KL from float64 < 0.01, same top ≥ 95 %; exact mode KL < 0.001; ≤ 6 GB.
- **Verdict:** FAIL (greedy only).
- **Key numbers:** identical on 1 of 3, KL 0.0058; float64 KL 0.0034, same top 97.9 %; exact mode KL 4.2 × 10⁻¹²; 0.31 GB.
  All disagreements are near-ties; the exact model itself matches llama.cpp on only 1 of 3. From here on greedy agreement is reported, not judged.
- **Pointer:** P §12.2 "R2c"; `r2c/`, `r2c/diag.json`.

### R2d — K2's real cost per token, on its real layout
- **Question:** what does a token of K2's layout cost, and does T = compute + bytes / read speed predict it? (random weights, internal disk)
- **Bar:** finite output, ≤ 6 GB; page-fault and read-ahead times within 30 % of prediction.
- **Verdict:** FAIL (predictions).
- **Key numbers:** compute 0.73 s; read-ahead 5.17 s against 3.71 s predicted; page faults 6.92 s against 16.07 s; 0.87 GB. Sustained
  reads fell from 5.0 to 3.2 GB/s in about 40 s and recovered with rest. Unmanaged mapping about 10.5 s. Expert reuse on two trained
  models: one token's worth of cache gets 16–35 % hits; overlap with the next token 23–48 %.
- **Pointer:** P §12.2 "R2d"; `r2d/`.

### R2e — a managed expert cache
- **Question:** does a managed expert cache beat a plain mapping, and does the cost model hold with sustained read speed? (internal disk)
- **Bar:** output byte-identical; K2 layout and V2-Lite held-out within 30 % of prediction; plain mapping ≥ 1.5× slower; ≤ 6 GB.
- **Verdict:** FAIL (V2-Lite prediction, by 2 points).
- **Key numbers:** byte-identical. K2 layout 2.98 s per token against 2.90 s predicted (+2.7 %). Plain mapping 5.57 s, 1.87× slower.
  0.91 GB. V2-Lite 0.320 s against 0.242 s (+32.1 %), because K2's file read at 4.32 GB/s and V2-Lite's at about 3.2.
- **Pointer:** P §12.2 "R2e"; `r2e/r2e.json`.

### R2f — the 2 TB SSD (first run)
- **Question:** what does the SSD sustain, and does the cost model hold with each file's own read speed?
- **Bar:** copy intact; V2-Lite held-out within 30 %; output byte-identical; ≤ 6 GB.
- **Verdict:** INVALID (drive fault).
- **Key numbers:** the drive's USB connection reset 21–46 times a minute during the copy; 0.03 GB/s, then I/O errors. No speed measured.
- **Pointer:** P §12.2 "R2f"; no surviving result file for this run (`r2f/r2f.json` holds the rerun).

### R2f rerun — the SSD on a new cable
- **Question:** as R2f (new 10 Gb/s USB-C cable).
- **Bar:** as R2f.
- **Verdict:** PASS.
- **Key numbers:** copy intact, byte-identical, 0.59 GB, no USB resets. V2-Lite 1.259 s per token against 1.255 s predicted (+0.3 %).
  Reads 0.70 GB/s sustained (0.614 on V2-Lite's file), writes 0.22 GB/s. No throttling. Cost model frozen for R2.
- **Pointer:** P §12.2 "R2f" (rerun 2026-11-02); `r2f/r2f.json`.

### R2g — K2's router and latent attention on trained weights
- **Question:** are K2's sigmoid router and latent attention right on trained weights? (GLM-4.7-Flash, 30 B, 2-bit)
- **Bar:** int8 KL from llama.cpp < 0.01; int8 KL from float64 < 0.01, same top ≥ 95 %; exact KL from float64 < 0.001; ≤ 6 GB.
- **Verdict:** PASS (the float64 reference's reader needed two fixes first).
- **Key numbers:** exact mode matches float64 to 3.6 × 10⁻¹². Int8: 0.0053 from llama.cpp, 0.0032 from float64, same top 95.8 %;
  llama.cpp itself is 0.0017–0.0039 from float64. 0.25 GB. Greedy 0 of 3 (reported), near-ties.
- **Pointer:** P §12.2 "R2g"; `r2g/r2g.json`.

### R2 — Kimi K2 on this laptop
- **Question:** run Kimi K2 (1.026 T parameters, 2-bit) on this 24 GB laptop from the SSD.
- **Bar:** mean KL from llama.cpp < 0.01; KL from float64 < 0.01 and same top ≥ 95 % (normal mode); exact KL from float64 < 0.001;
  decode speed within 30 % of the cost model.
- **Verdict:** FAIL (speed only).
- **Key numbers:** KL 0.00131 from llama.cpp; 0.00163 from float64 with the same top token at all 48 sampled positions; exact mode
  3.2 × 10⁻¹². Decode 12.86 s a token against 9.36 s predicted (37.4 % slower). Reading took about the predicted time; the rest of
  the step rose from 1.36 s to 3.2–3.8 s in spikes, cause untested. llama.cpp 0.077–0.081 tokens/s, Kansai 0.078 on the judged
  prompts. The published config's YaRN betas give 0.8807 nats against the file's 0.8838 (0.35 % lower). Run 1 was stopped (llama.cpp's
  loader copied weights into RAM); run 2 used `--no-repack`.
- **Pointer:** P §12.2 "R2" (procedure and runs 1–2); `r2/r2.json`, `r2/`.

### R2h — where a K2 token's time goes (diagnostic)
- **Question:** where does a K2 token's time go, and what could each speed-up buy?
- **Bar:** none; it chose R2i's settings.
- **Verdict:** MEASURED.
- **Key numbers:** the drive is the limit: 0.611–0.637 GB/s whatever the threads, read size or waits. Rerunning R2's step 3 gave
  10.37 s a token; the slow spikes mostly did not recur (rest of step 1.35–1.63 s). At 8 slots 33 % of experts are cached (replay 0.334);
  24 slots would reach 49 % but don't fit in RAM. The 30 GB of most-used experts on the internal disk would serve 12 % of reads. The next
  layer's router names 77 % of its experts a layer early.
- **Pointer:** P §12.2 "R2h"; `r2h/io.json`, `r2h/trace.json`, `r2h/sim.json`.

### R2i — pinning, overlap, read-ahead
- **Question:** do pinning, overlap and read-ahead make K2 decode faster with the same output?
- **Bar:** after's logits bit-identical to before's; after's mean time per decode token ≤ before's / 1.10.
- **Verdict:** FAIL.
- **Key numbers:** bit-identical (both arms also match R2's run 2), but 10.43 s against 10.50 s: 1.007×. Read-ahead pre-read 71 % of
  what tokens needed and halved the time waited on reads (8.63 → 4.57 s), but the rest of the step grew (1.66 → 5.65 s). Prompts ran
  15–19 % faster (reported).
- **Pointer:** P §12.2 "R2i"; `r2i/before.json`, `r2i/after.json`.

### PX1 — half of K2's experts in a second process
- **Question:** does computing half of K2's experts in a second process keep every bit of the output?
- **Bar:** logits at all 192 positions bit-identical to R2's run 2.
- **Verdict:** PASS.
- **Key numbers:** bit-identical. Reported: 22.13 s a token, twice one process's 10.50 s, while prompts took the same time; 60 requests
  and 8.7 MB a token over the socket. The slowdown comes with heavy page faults in both processes, cause untested. Nothing about speed
  across machines.
- **Pointer:** P §12.2 "PX1"; `px1/px1.json`.

### R2j — a 12-slot least-frequently-used cache
- **Question:** does a 12-slot LFU cache make K2 decode ≥ 1.05× faster with the same output?
- **Bar:** bit-identical; after ≤ before / 1.05.
- **Verdict:** FAIL.
- **Key numbers:** bit-identical, but 0.85×: 13.52 s against 11.50 s a token. Hit rate 0.401, exactly as R2h's replay projected, but
  macOS dropped the extra cached pages (major faults 171,000 against 66,000 a token) while reporting 69 % free.
- **Pointer:** P §12.2 "R2j"; `r2j/before.json`, `r2j/after.json`.

### FT1 — fine-tuning Kimi K2 on the laptop
- **Question:** can this laptop fine-tune Kimi K2 automatically and exactly? (`python -m kansai.llm.finetune`, LoRA on the top layer,
  KansaiML's own documents as data)
- **Bar:** frozen layers' output = K2's own; test loss ≥ 1 % lower; stopped-and-resumed = uninterrupted; lower in normal use; footprint ≤ 6 GB.
- **Verdict:** PASS.
- **Key numbers:** test loss 2.7844 → 2.5618 (8.0 % lower) on 4 test windows nothing was chosen on; held-out 2.5968 → 2.3530 (best, step 96).
  Frozen output byte-identical to K2's own; 12 steps identical stopped-and-resumed against uninterrupted; normal use 2.6717 → 2.4495;
  peak 5.71 GB. The plan adapted layer 60 only (rank 16). Frozen part 99 min over 20,480 tokens; 120 training steps in 28 min.
  First attempt void: a reference cycle in `causal_softmax`'s backward leaked every step's graph (15.5 GB by step 14); fixed; the
  rerun reproduced the void attempt's 14 steps bit for bit. The frozen output from the void attempt was kept (computed without gradients)
  and checked against K2 in a fresh process on the new build. Training and test windows are sections of the same documents, so this
  measures domain adaptation, not new facts.
- **Pointer:** P §12.2 "FT1"; `ft1/ft1.json`; run directories under `~/KansaiData/ft1/`.

### MX1 — a mixture of experts against dense, at small scale
- **Question:** does a mixture of experts beat a dense model of the same math per token? (6.9–105 M parameters, 30 M tokens, 4 seeds)
- **Bar:** (a) moe16 or moe64 ≥ 1.0 % below dense on every seed; (b) shared16 ≤ 0.5 % above dense.
- **Verdict:** PARTIAL ((a) fails, (b) passes).
- **Key numbers:** moe64 3.9425 against dense 3.9554 (0.33 % below, 3 of 4 seeds); moe16 3.9589 (0.09 % above). shared16 3.9045 (1.29 %
  below at 0.84× the math, 3 of 4 seeds). Reported: at 120 M tokens moe64 3.4539 against dense 3.6008 (4.1 % below, both seeds).
- **Pointer:** P §12.2 "MX1" (renamed from X1; files keep the `x1_` prefix); `x1/x1_verdict.json`.

---

## 4. Verifiable inference and training

*Theme summary.* Because the bits repeat, checking can be byte comparison instead of tolerance. On one Mac: a referee
caught 40 of 40 training cheats at their own step by replaying one step (VC3); a 1.2 MB receipt lets anyone check any
step of K2's answer and pin a dispute to one expert (VR1); a sampled K2 answer can be shown to follow a public seeding
rule (PS1); a K2 prompt cache can be shared by content address (PC1); experts on untrusted servers give one machine's
bits unless two servers collude (SW1); training steps can be shared, bisected and undone by address (VT1); and exact replay
rejected every forged unlearning segment (UL1, which still failed its own stricter bar). None of this is shown across two
different machines, because VC1 bar B is open.

### VC3 — a referee that replays one step
- **Question:** can a referee find a cheating machine by replaying one step? (`kansai.verify`)
- **Bar:** 40 disputes (4 kinds of cheat, 10 each): cheat always blamed, honest never; the cheat's step found; ≤ 7 hash requests a side and
  1 replayed step; honest pairs on 1 and 8 threads agree at all 65 states, 10 of 10.
- **Verdict:** PASS.
- **Key numbers:** 40 of 40 caught at their own step (a skipped step, noise of 10⁻³ of a weight's RMS, a substituted batch, an altered final
  state); never an honest machine; always 7 requests a side and one replayed step; honest pairs identical at 65 of 65 states. 102 s, small
  model, one Mac playing both sides.
- **Pointer:** P §12.2 "VC3"; `vc/vc3.json`.

### VR1 — receipts for K2's answer
- **Question:** can a referee check Kimi K2's answer one step at a time, and pin a cheat to the exact expert? (`kansai.llm.receipt`)
- **Bar:** recording changes no bit; 24 step and 24 expert checks reproduce; 3 injected cheats found at the exact place and part, settled for the honest side.
- **Verdict:** PASS.
- **Key numbers:** logits bit-identical to R2 with recording on (10.31 s a token, no measurable cost). A cold referee checked 24/24 steps
  (median 0.36 s, at most 1.54 s) and 24/24 experts (0.028 s each). An expert nudged by 2⁻²⁰, a swapped router pick and a nudged cache row
  were each pinned to their call, layer and part (`expert 61`, `picks`, `k`), settled in 0.03–0.40 s. Receipt 1.24 MB and witness 90.7 MB for 17 calls.
- **Pointer:** P §12.2 "VR1"; `vr1/`; witnesses in `~/KansaiData/vr1/`.

### PC1 — a shared, content-addressed prompt cache
- **Question:** can Kimi K2's prompt cache for a 512-token document be shared, addressed by its contents and checked? (`kansai.llm.prompt_cache`)
- **Bar:** two publishers agree on the address; a consumer continues bit-identically; tampering refused; honest layers check out; a forgery's
  address differs and its layer 0 fails.
- **Verdict:** PASS.
- **Key numbers:** publishers at 12 and 3 threads gave one address. Loading the 136 MB cache took 0.5 s against 12 minutes of prefill
  (export 731 s), and decoding on from it was bit-identical. A document with one token changed, passed off under the original ids, had another
  address and failed layer 0; its later layers passed, as stated in advance.
- **Pointer:** P §12.2 "PC1"; `pc1/`; caches on the external SSD.

### PS1 — proof that a sampled answer follows the rule
- **Question:** can anyone check that Kimi K2's sampled answer is the one a public rule gives for that prompt, not the best of several? (`kansai.llm.firstsample`)
- **Bar:** proving changes no bit; the proof replays; the honest proof's draws, logits and 8 layers check; 4 other-seed answers rejected at their
  first differing token; a forced token and doctored logits caught at their step.
- **Verdict:** PASS.
- **Key numbers:** all five bars. Every draw checks from the logits in 0.01 s without the model; a call's logits or a layer in under 0.2 s with it.
  Other-salt answers rejected at tokens 0, 2, 2 and 0; the forced token at step 9; doctored logits at call 5 only. Receipt 1.18 MB, witness 97 MB.
  First attempt void (source edited during the queue). Prompt shopping is not covered.
- **Pointer:** P §12.2 "PS1"; `ps1/ps1.json`; proofs in `~/KansaiData/ps1/`.

### SW1 — experts on untrusted servers
- **Question:** can Kimi K2's experts run on servers that aren't trusted and still give one machine's bits? (`kansai.llm.swarm.CheckedPool`, 3 servers,
  every expert on two)
- **Bar:** honest: identical; one liar: dropped, output identical, evidence rechecks; colluders: caught by 5 % audits, evidence rechecks.
- **Verdict:** PASS.
- **Key numbers:** honest 17/17 calls identical, 10,159 answers agreed. One liar caught at its first lie (call 0, layer 1, expert 327), dropped,
  17/17 identical, 4/4 evidence recheck in 0.11 s. Colluders: without audits undetected and the output changed (the stated limit); with 5 % audits
  both caught in call 0, but their first lies had changed that run's output (0/17 identical). 22–24 s a token on one Mac (experts computed twice).
- **Pointer:** P §12.2 "SW1"; `sw1/`; per-client `info.json` in `~/KansaiData/sw1/`.

### VT1 — version control for training
- **Question:** can training runs share, check, bisect and undo their steps exactly? (`kansai.lineage`, MX1's 6.9 M model)
- **Bar:** 4 schedules through one store end as alone; work ≤ 0.6×; a forged checkpoint refused and the run still exact; bisect finds the
  poisoned step; undo ends in the clean state.
- **Verdict:** PASS.
- **Key numbers:** 4/4 identical; 256 steps of work instead of 512 (0.50×); forged checkpoint at step 96 refused, fell back to 80, still exact,
  replaced; bisect found step 101 in 10 probes and 5 replayed steps (2.5 s); undo reused the clean run's stored state after a 16-step check.
- **Pointer:** P §12.2 "VT1"; `vt1/vt1.json`.

### UL1 — can a proof of unlearning be forged under exact replay?
- **Question:** can a proof of unlearning be forged when every training step replays bit for bit? (VC3's small model; a forgery after Zhang et al., ICML 2024)
- **Bar:** (a) the exact verifier accepts every honest step; (b) it rejects every forged segment; (c) at some strength a tolerance verifier
  accepts every forged segment while the forgery keeps the forgotten data's influence.
- **Verdict:** FAIL (bar c).
- **Key numbers:** exact replay with a fixed batch schedule rejected every forged segment at every strength (α = 1 to 10⁻⁵) and checkpoint
  interval; full strength kept 0.415 nats, as much as training on the forgotten set. A tolerance verifier with ε from this Mac's CPU-against-GPU
  noise caught the strong forgeries and accepted 9–72 % of the faint ones (at best 21 of 29 segments), never all, which bar (c) required.
- **Pointer:** P §12.2 "UL1"; `ul1/ul1.json`.

### EA1 — which experts one token depends on
- **Question:** which of Kimi K2's experts does one token of its answer depend on? (480 exact knockouts each for " sleeps", " traditions", " technology")
- **Bar:** (a) recompute without knockout bit-identical; (b) top 10 knockouts carry ≥ half the effect for ≥ 2 of 3 tokens.
- **Verdict:** PARTIAL.
- **Key numbers:** controls bit-identical. The top 10 carried only 15.4 %, 9.6 % and 9.3 %; none of 1,440 knockouts changed the top token;
  every one changed the log-probability; many raised it (259, 70 and 346 of 480). Effects from every depth. 0.43 s per knockout.
- **Pointer:** P §12.2 "EA1"; `ea1/ea1.json`.

---

## 5. Data and knowledge: hyperzip, count memory, knowledge files

*Theme summary.* hyperzip (`.hzip`) is a safe container: 2,100 corrupted files all refused, bombs refused with bounded memory.
A count memory written without gradients lowers held-out loss by 8.49 % for a 0.8 M-parameter core (P3-lite, after three
invalid or superseded runs). A 46.8 MB knowledge file gives 85 % of that gain on an untouched test split (HZ1b). Most other
ideas built on top failed: a learned memory layer (P1-lite, X1), learned mixing gates (G1), selective training (R1, C7),
synthetic text (HZ2), more general text (HZ4), training through the file (T3b, T3b′). A hyperzip library of WikiText let
Qwen3 answer 98 of 100 easy look-up questions against 36 closed book (L1).

### C6 — hyperzip v0
- **Question:** a safe, exact, fast container for training data.
- **Bar:** tests pass, every cap refuses.
- **Verdict:** PASS.
- **Key numbers:** 2,100/2,100 corrupted files refused (none decoded to wrong data); a 32 MiB bomb stored in 5,124 bytes refused at open;
  a lying size table refused with peak memory < 16 MiB; 2.03:1 on uint16 tokens with xz (4.05:1 against text); 4.7 M tokens/s reading.
- **Pointer:** P §9.5 "Result of C6"; `python/kansai/hzip.py`, `tests/test_hzip.py`, `hzip_bench.py`; no results directory.

### hyperzip tools
- **Question:** making `.hzip` usable day to day.
- **Bar:** tests.
- **Verdict:** BUILT.
- **Key numbers:** `unpack`, `cat`, `ls`; parallel packing byte-identical for any number of workers (xz: 5.5 s on 1 worker, 1.15 s on 8);
  `merge` without recompressing; `pack-text`; `digest` (a content identity that survives codec, merging and sharding); multi-file datasets;
  slicing by position. Corrupt, lying and mixed inputs refused by every new reader. No format change.
- **Pointer:** P §9.5 (2026-11-04 additions); `python/kansai/hzip.py`, `tests/test_hzip_tools.py`.

### C3 — duplicates in WikiText-103
- **Question:** how much of WikiText-103 is duplicated?
- **Bar:** none.
- **Verdict:** MEASURED.
- **Key numbers:** 1.19 % of 4,096-token chunks at ≥ 50 % sampled n-gram overlap (394 chunks); 3.17 % at ≥ 20 %; 0.65 % at ≥ 80 %.
- **Pointer:** P §9.4 "C3"; `c7/dedup_report.json`.

### C7 — data selection by a reference model's loss
- **Question:** does choosing data by a reference model's loss help?
- **Bar:** the lowest-loss 20 % ≥ 5 % better than a random 20 %, beyond twice the seed spread.
- **Verdict:** FAIL.
- **Key numbers:** 1.04 % worse (4.2372 against 4.1935); the median band 0.77 % worse. The bar was set far above the ~1 % the
  literature reports. Calibration: 5 % in loss ≈ 1.5× tokens, not 2×.
- **Pointer:** P §9.4 "C7"; `c7/`.

### P1-lite — more memory slots at fixed compute
- **Question:** do more memory slots lower the loss at fixed compute?
- **Bar:** ≥ 5 % lower from 1,024 to 1,048,576 slots, no step up by more than 0.25 %.
- **Verdict:** FAIL.
- **Key numbers:** +2.36 % total, a +0.56 % step at 262,144 slots; 1M slots 2.61 % below no memory. Did not replicate later (X1); the claim is withdrawn.
- **Pointer:** P §7 "P1-lite"; `p1/P1_N*_seed*.json`.

### L2-a — the slot law
- **Question:** does the slot effect follow a power law?
- **Bar:** held-out point inside the 90 % prediction interval, half-width ≤ 2 %.
- **Verdict:** formal PASS, weak.
- **Key numbers:** predicted 4.0955 [4.0168, 4.1555], observed 4.0660; exponent γ = 0.15 but its bootstrap 90 % interval is [0.005, 3.0], so not identified.
- **Pointer:** P §7 (P1-lite result, "L2-a"); `p1/l2a_slot_law.json`.

### P3-lite — count memory written without gradients
- **Question:** does memory written without gradients, from 104 M tokens the core never trained on, help held-out text?
- **Bar:** gain ≥ 5 % with the shuffled-text control < 1 %; a validity audit (vocabulary sums ≤ 1.001) as a precondition.
- **Verdict:** run 1 INVALID, runs 2–3 superseded, run 4 PASS.
- **Key numbers:** run 1 "gained" 27 % but the shuffled control gained 30 % (untagged hash cells returned phantom counts). Runs 2–3 failed
  the audit (3.05 % and 2.05 % of contexts above 1.001). Run 4: +8.49 % (8.42, 8.53, 8.51 per core), control 0.00 %, audit clean
  (maximum 1.000). Captures 94 % of what training the core by gradient on the same text gives, at about 1/12 of the wall clock (134 s on one
  CPU thread against 1,678 s of GPU training). Known effect (infini-gram); this measures its size here.
- **Pointer:** P §7 "P3-lite" runs 1–4; `p3/`, `p3_run1_INVALID/`, `p3_run2_superseded/`, `p3_run3_superseded/`.

### L2-b — the ingest law
- **Question:** does the gain follow a power law in ingested tokens?
- **Bar:** held-out prediction (fit on 4 smaller sizes, predict 100 %).
- **Verdict:** FAIL (not confirmed).
- **Key numbers:** predicted 3.7667 at 104 M tokens; observed 3.7909 (0.64 % above). Flattening later traced to table capacity (V1).
- **Pointer:** P §7 (P3-lite run 4, "L2-b"); `p3/l2b_ingest_law.json`.

### X1 — the learned memory layer on top of the count memory
- **Question:** does the learned memory layer add to the count memory?
- **Bar:** mean Δ ≥ 1.0 % with every seed ≥ 0.5 %.
- **Verdict:** FAIL.
- **Key numbers:** −0.26 % at 1,048,576 slots (+0.30, +0.09, −1.16 per seed); −1.28 % at 65,536. The layer's own gain did not replicate
  (+0.06 % over the plain core, against −2.61 % in P1-lite).
- **Pointer:** P §7 "X1"; `x1/pkm*.json`, `x1/mixed.json` (the same directory also holds MX1).

### S1 — "the seed is the parameters"
- **Question:** can slot values be random and never stored?
- **Bar:** frozen values ≥ 2 % below both the 1,024-slot run and the no-memory control at 1M slots, beyond twice the seed spread.
- **Verdict:** SHELVED.
- **Key numbers:** none; no reliable learned-layer effect was left to compare against (X1).
- **Pointer:** P §7 "S1" (review note and 2026-10-19 update). `results/s1/` belongs to ST1, not this test.

### K1 — knowledge packs
- **Question:** can knowledge packs be added, removed and combined exactly, with no training?
- **Bar:** 4 requirements (including ≥ 20 % lower loss from a new pack, and exact removal).
- **Verdict:** FAIL (exact removal at scale).
- **Key numbers:** a Shakespeare pack lowered held-out Shakespeare loss 39.6 %. Removal restored the Wikipedia loss to 3 × 10⁻⁶ but left
  the Shakespeare side 0.0138 off (bar 0.001). Exact at small scale in an eviction-free configuration; lossy tables break exactness at scale.
- **Pointer:** P §7 "Result of K1"; `k1/k1.json`.

### V1 — the coverage law
- **Question:** does 4-gram coverage alone predict the count memory's gain?
- **Bar:** both held-out points within 1 point.
- **Verdict:** FAIL.
- **Key numbers:** gain ≈ 0.32 points per % of order-4 pair coverage; 60 %: +0.43; 100 %: +1.27 (predicted too high). The gap is table capacity.
- **Pointer:** P §7 "Result of V1"; `v1/v1.json`.

### G1 — a learned mixing gate
- **Question:** does a learned mixing gate beat the 20 fixed weights?
- **Bar:** ≥ 0.5 % better in every core.
- **Verdict:** FAIL.
- **Key numbers:** +0.22 %, +0.19 %, +0.21 %.
- **Pointer:** P §7 "Result of G1"; `g1/g1.json`.

### R1 (October) — training only where the count memory is weak
- **Question:** does training the core only on tokens the memory handles poorly help the combined model?
- **Bar:** ≥ 1 % better.
- **Verdict:** FAIL.
- **Key numbers:** all tokens 3.8407; "where the memory is weak" 4.0075 (−4.3 %); the Rho-1 recipe with the memory as reference 4.0744
  (−6.1 %); every seed worse. (Not the ladder rung "R1, out-of-core training"; see R1a.)
- **Pointer:** P §7 "Result of R1"; `r1/`.

### HZ1 — knowledge files
- **Question:** a knowledge file (m = 2, K = 8) ≥ 2× smaller than the token pack with ≥ 80 % of the count memory's gain.
- **Bar:** both.
- **Verdict:** FAIL.
- **Key numbers:** 204.7 MB (0.65× the token pack: too big); gain first reported as 2.79 %, corrected to 8.91 % after a loader bug.
  Exploratory frontier (K = 255): 46.8 MB 7.29 %; 70.0 MB 8.73 %; 256.2 MB 11.09 % (corrected numbers).
- **Pointer:** P §7 "Result of HZ1" and "CORRECTION — knowledge-file loader bug"; `hz/hz1_*.json`.

### HZ1b — the knowledge file on the untouched test split
- **Question:** confirm the 46.8 MB design (chosen on validation) on the never-used test split.
- **Bar:** ≥ 80 % of the reference gain on average, ≥ 75 % per core.
- **Verdict:** PASS.
- **Key numbers:** 85.1 % (84.7, 85.2, 85.3 per core): 6.69 % against the 3.0 GB memory's 7.87 %. The 70 MB file 101.6 %. The 46.8 MB file is
  8.9× smaller than its 416.8 MB of text and loads in about 7 s into 0.31 GB.
- **Pointer:** P §7 "Result of HZ1b"; `hz/hz1b.json`.

### HZ2 — training on text expanded from the knowledge file
- **Question:** can the knowledge file be expanded into useful training text?
- **Bar:** better than real-only in every seed.
- **Verdict:** FAIL.
- **Key numbers:** synthetic text hurts: 4.1802 against 3.9315 (A only) and 3.9073 (A plus real text); worse than A alone in every seed.
- **Pointer:** P §7 "Result of HZ2"; `hz/hz2_*.json`; the first synthetic arm (from the wrongly loaded file) in `hz2_AS_run1_INVALID/`.

### HZ3 — scaling with the corpus, and a bounded-memory builder
- **Question:** does the file's advantage grow with the corpus, and can it be built without the corpus in RAM?
- **Bar:** log-log size slope < 0.85 and text-to-file ratio ×1.2 from 10 % to 100 %; builder peak ≤ ⅓ of in-RAM.
- **Verdict:** FAIL (both).
- **Key numbers:** slope 0.975; the share of the count memory's gain kept grows 39 → 59 → 86 %; builder peaked at 0.58× the in-RAM memory.
  Fixed afterwards (post hoc): streaming build 0.65–1.10 GB against 2.87 GB, byte-identical output.
- **Pointer:** P §7 "Result of HZ3"; `hz/hz3_*.json`.

### HZ4 — knowledge files from 10× more text
- **Question:** is a 50 MB file better when distilled from 10× more text (1.16 B tokens of Wikipedia)?
- **Bar:** +0.5 points at 50 MB (D10 against D1).
- **Verdict:** FAIL.
- **Key numbers:** 3.29 % from 10× the text against 3.94 % (−0.65 points): at a fixed size more general text is worse. Total gain still
  rises (8.29 % at 420 MB). Domain-matched text beats 10× more general text (6.69 % against 3.94 % at ~47 MB). Leak check clean.
- **Pointer:** P §7 "Result of HZ4"; `hz4/`.

### C1 — the knowledge file's gain across learning rates and seeds
- **Question:** does the 46.8 MB file's gain survive cores trained at T3a's swept learning rate (4 seeds)?
- **Bar:** mean gain ≥ 5 %, every core ≥ 4 %.
- **Verdict:** PASS.
- **Key numbers:** 6.73 % mean (6.15, 6.87, 7.13, 6.76 %), against 6.69 % before. These cores are not stronger (4.137 against 4.115 alone),
  so it shows stability across learning rates and seeds, not survival on a better core.
- **Pointer:** P §12.2 (combination round, "C1"); `c1/c1.json`.

### T3b — training the core through its mixture with the knowledge file
- **Question:** does training the core through its (probability-space) mixture with the 46.8 MB file beat mixing a normally trained core afterwards?
- **Bar:** ≥ 1 % better mixed test loss, both seeds.
- **Verdict:** FAIL.
- **Key numbers:** 6.14 % and 6.07 % worse (4.0755 against 3.8396; 4.0852 against 3.8514). The cores learned to lean on the file
  (alone 5.6 against 4.1). The cited paper uses log space and reports the probability version fails: a design error, recorded.
- **Pointer:** P §12.2 "T3b"; `t3/t3b.json`.

### T3b′ — the cited paper's method (log space)
- **Question:** train the core in log space with the file, softmax(logits + α log p_file).
- **Bar:** ≥ 1 % better than mixing afterwards, both seeds.
- **Verdict:** FAIL.
- **Key numbers:** −0.02 % and +0.09 % (3.8404 and 3.8478 against 3.8396 and 3.8514): the same as mixing afterwards. α = 0.5, chosen on validation.
- **Pointer:** P §12.2 "T3b′"; `t3/t3b2.json`.

### L1 — a hyperzip library gives a model facts
- **Question:** does a hyperzip library give Qwen3 facts it doesn't have? (540 MB of WikiText, BM25)
- **Bar:** hit ≥ 70 %; text exact; ≤ 60 % of raw; search ≤ 1 s and ≤ 2 GB; library ≥ 20 points above closed book and ≥ 50 %.
- **Verdict:** PASS after a logged correction (the script recorded FAIL on memory, having read the build's 2.11 GB peak; search alone 0.14 GB).
- **Key numbers:** 98 of 100 against 36 closed book. Hit 99.7 %; 46.4 % of raw with index (250.3 of 539.7 MB); median search 90 ms; all 29,444
  documents exact. Queries nearly repeat the source sentence and the answer was always present, so this tests lookup and reading, not reasoning.
- **Pointer:** P §12.2 "L1"; `l1/l1.json`, `l1/search_only.json`.

---

## 6. Distillation packs

*Theme summary.* A small student (1.85 M parameters) learns more from a teacher's full distribution than from plain text,
and a hyperzip pack can carry that distribution: 4-bit hidden states (1.56 GB) keep 89 % of the gain. A fidelity law,
gain ≈ 0.283·exp(−KL/0.41), predicted two new packs within 12 points. Top-8 labels lose most of the gain. A teacher about
3.7× the student taught best; much larger teachers and a teacher assistant did not help (student capacity is the limit).
A good pack saves about 1.67× of a student's training, not 2× (KD1). Writing teacher predictions or model states into
knowledge files lost to plain counts (D7, D8).

### D1 — a top-8 distillation pack
- **Question:** does a student trained from a 541.6 MB pack (top-8 teacher probabilities) match the baseline with ⅔ of the steps?
- **Bar:** both seeds, test split.
- **Verdict:** FAIL.
- **Key numbers:** seed 0: 4.2762 against 4.0089, and 4.0946 even with all steps. Seed 1 passes (4.1013 against 4.1842) but against an
  unusually weak baseline. The renormalized top 8 hold 57 % of the teacher's probability.
- **Pointer:** P §12.2 "D1"; `d1/d1.json`.

### D1′ — the teacher's full distribution
- **Question:** does full-distribution distillation let a student match the baseline with ⅔ of the steps (4 seeds)?
- **Bar:** ≥ 3 of 4 seeds and mean ≤ 0.
- **Verdict:** FAIL.
- **Key numbers:** 2 of 4, mean −0.0126. Full-distribution students beat D1's pack students by up to 0.23 nats; a full-length seed-0 student
  (no bar) was 2.5 % better than its baseline (3.9090 against 4.0075): a lead, tested in D2a.
- **Pointer:** P §12.2 (combination round, "D1′"); `d1b/d1b.json`.

### D2a — full-distribution distillation at equal steps
- **Question:** does it beat plain training at equal steps on seeds 1–4 (not the seed that suggested it)?
- **Bar:** ≥ 3 of 4 seeds and mean ≥ 1 %.
- **Verdict:** PASS.
- **Key numbers:** 4 of 4, mean 5.75 % (3.6–6.7 %).
- **Pointer:** P §12.2 "D2"; `d2/d2.json`.

### D2b-hid8 — a pack of 8-bit hidden states
- **Question:** does a 3.51 GB pack of the teacher's 8-bit hidden states (117 B/token) carry that benefit?
- **Bar:** mean ≤ on-the-fly + 0.005, ≥ 3 of 4.
- **Verdict:** PASS.
- **Key numbers:** 3.9168 against 3.9462 on the fly; 6.45 % better than the baseline, 4 of 4. With the 46.8 MB knowledge file mixed in,
  10.94 % better, the teacher's own level.
- **Pointer:** P §12.2 "D2"; `d2/d2.json`.

### D2b-tail8 — a compact top-8 plus frequency tail
- **Question:** does a 0.57 GB pack (top 8 kept, leftover mass spread by frequency) carry it?
- **Bar:** as D2b-hid8.
- **Verdict:** FAIL.
- **Key numbers:** 4.1479: only 0.94 % better than baseline; its target is 0.98 nats from the teacher's.
- **Pointer:** P §12.2 "D2"; `d2/d2.json`.

### D3a — pack size against fidelity (16 formats)
- **Question:** how close to the teacher can a pack get at each size?
- **Bar:** none.
- **Verdict:** MEASURED.
- **Key numbers:** product quantization wins at every size: pq16 15.6 B/token at KL 0.60, pq32 31.8 B at 0.157, pq64 64 B at 0.013;
  PCA is poor at every size; a knowledge-file tail is worse than a frequency tail. Table in [`benchmarks.md`](benchmarks.md) §5.
- **Pointer:** P §12.2 "D3a"; `d3/rate.json`.

### D3b-pq32
- **Question:** does a 960 MB pack (31.9 B/token, ¼ of hid8) keep ≥ 80 % of hid8's gain?
- **Bar:** mean ≤ 3.9606, ≥ 3 of 4.
- **Verdict:** FAIL.
- **Key numbers:** 68 % kept (3.9947); beats plain training in 4 of 4.
- **Pointer:** P §12.2 "D3b"; `d3/d3.json`.

### D3b-pq16
- **Question:** does a 474 MB pack (15.6 B/token, ⅛ of hid8) keep ≥ 80 %?
- **Bar:** as above.
- **Verdict:** FAIL.
- **Key numbers:** 25 % kept (4.1169); beats plain training in 4 of 4. Across the four formats measured the gain follows ≈ 0.283·exp(−KL/0.41).
- **Pointer:** P §12.2 "D3b"; `d3/d3.json`.

### D4 — selective packs
- **Question:** at pq32's budget, do exact teacher distributions at the 27 % of positions where it differs most from a plainly trained core keep ≥ 80 % of the gain?
- **Bar:** mean ≤ 3.9606, ≥ 3 of 4; selection credited if chosen beats random in ≥ 3 of 4.
- **Verdict:** FAIL (selection credited).
- **Key numbers:** 57 % kept (random 45 %; chosen beats random 3 of 4), less than compressing every position (pq32: 68 %).
- **Pointer:** P §12.2 "D4"; `d4/d4.json`.

### D3c-hid4 — the fidelity law, predicting a new pack
- **Question:** does a 1.56 GB pack of 4-bit hidden states (51.9 B/token, KL 0.055) keep ≥ 80 %, as the law predicts (87 %)?
- **Bar:** mean ≤ 3.9606, ≥ 3 of 4; law credited if both D3c shares are within 12 points.
- **Verdict:** PASS (law credited).
- **Key numbers:** 89 % kept (3.9363); 4 of 4 seeds; 2.26× smaller than hid8.
- **Pointer:** P §12.2 "D3c"; `d3/d3c.json`.

### D3c-pq64
- **Question:** does a 1.93 GB product-quantized pack (64.2 B/token, KL 0.013) keep ≥ 80 % (predicted 97 %)?
- **Bar:** as above.
- **Verdict:** PASS.
- **Key numbers:** 90 % kept (3.9310); 4 of 4. 6.4 points under the prediction and no better than hid4: below KL ~0.05 the gain stops tracking KL.
- **Pointer:** P §12.2 "D3c"; `d3/d3c.json`.

### D5-M — a stronger teacher
- **Question:** does a stronger teacher (M, 6.9 M parameters, test loss 3.352) make a pq64 pack of the same size teach an S student more?
- **Bar:** mean ≤ 3.9110 and ≥ 3 of 4 seeds against D3c's S-teacher pq64 students.
- **Verdict:** PASS.
- **Key numbers:** 3.9050 against 3.9310 (3 of 4), although its pack is 10× further from its teacher (KL 0.122 against 0.013).
  0.282 nats over plain training, the best distillation result measured.
- **Pointer:** P §12.2 "D5"; `d5/d5.json`.

### D5-L — a much stronger teacher
- **Question:** the same with L (29.5 M parameters, test loss 3.093).
- **Bar:** as D5-M.
- **Verdict:** FAIL.
- **Key numbers:** 4.0762, worse in all 4 seeds (pack KL 0.48). Still 0.11 better than plain training.
- **Pointer:** P §12.2 "D5"; `d5/d5.json`.

### D5 diagnostic — L's full distribution, no pack
- **Question:** is L's failure the pack or the student?
- **Bar:** none.
- **Verdict:** MEASURED.
- **Key numbers:** 3.9541: no better than the S teacher's full-distribution students (3.9462). A 1.85 M student cannot take in a 16× teacher;
  the L pack loses 0.12 more. A teacher ~3.7× the student is the best measured.
- **Pointer:** P §12.2 "D5 diagnostic"; `d5/d5_diag.txt`.

### D6 — a teacher assistant
- **Question:** does a teacher assistant (L teaches an M assistant, whose pq64 pack teaches S) carry L's knowledge?
- **Bar:** mean ≤ 3.8850 and ≥ 3 of 4 against D5-M.
- **Verdict:** FAIL.
- **Key numbers:** the assistant is 0.073 nats stronger than plain M (3.279 against 3.352), but its students score 3.9311 against 3.9050,
  2 of 4. A 1.85 M student takes in ~0.25–0.28 nats, whoever teaches it.
- **Pointer:** P §12.2 "D6"; `d6/d6.json`.

### D7 — a knowledge file written from a teacher's predictions
- **Question:** does a same-size knowledge file written from a teacher's predictions beat the hard-count file?
- **Bar:** mean test gain ≥ reference + 0.50 points and higher in all 4 cores.
- **Verdict:** FAIL (both teachers).
- **Key numbers:** L's file 3.85 %, M's 2.73 %, reference 6.73 %; higher in 0 of 4. Control exact. Diagnostic: discarding probability on
  unstored tokens cost about two thirds of the loss (a weakness of the frozen design); fixed, L's counts still lose, 7.02 % against 8.42 %.
- **Pointer:** P §12.2 "D7"; `d7/d7.json`, `d7/diag.json`.

### D8 — a knowledge file looked up by the model's state
- **Question:** does a same-size knowledge file looked up by the core's quantized hidden state beat the hard-count file?
- **Bar:** mean test gain ≥ 7.23 % and higher in all 4 cores.
- **Verdict:** FAIL (both schemes).
- **Key numbers:** state only 1.95 %, tokens + state 4.30 %, reference 6.73 %; higher in 0 of 4. Controls clean. Diagnostic: state adds
  ~0.7 points on top of tokens with no size limit, at about twice the file; a token-only file 1.5× the size gains more.
- **Pointer:** P §12.2 "D8"; `d8/d8.json`, `d8/diag.json`.

### KD1 — does a pack halve a student's training?
- **Question:** does D5-M's pq64 pack let a 1.85 M student match plain training with half the steps (seeds 1–4)?
- **Bar:** at half the steps, mean ≤ plain training's and ≥ 3 of 4 seeds ≤ their own.
- **Verdict:** FAIL.
- **Key numbers:** 4.2873 at half the steps against 4.1874 (2.4 % above), 0 of 4. Break-even at 0.599 of the steps: a saving of about 1.67×, not 2×.
- **Pointer:** P §12.2 "KD1"; `kd1/kd1.json`.

---

## 7. Distributed and crowd training

*Theme summary.* Both tested ways of training on many machines without a fast network failed at 6.9 M parameters and
30 M tokens. DiLoCo syncing every 100 steps ended 27.2 % above one machine (DL1); plain data parallelism with batch 64
was only 1.1 % above, so nearly all of the gap comes from the rare syncing as set up here. Modules trained with no
communication lost to one model at equal compute (VC4). The membership, networking, job and security stack for a public
run is built and tested on one machine; nothing has run between two physical machines yet.

### DL1 — DiLoCo across four simulated machines
- **Question:** do four machines that sync every 100 steps train as well as one machine taking all the steps? (6.9 M parameters, 30 M tokens)
- **Bar:** DiLoCo's mean validation loss over seeds 0–3 ≤ 2.0 % above MX1's dense baseline.
- **Verdict:** FAIL (all 4 seeds).
- **Key numbers:** 5.0302 against 3.9554: 27.2 % above. Syncing every 500 steps barely learned (8.258, 7.405; uniform is 9.01). Seed 3 was
  stopped by the swap guard while other work ran alongside, then finished alone (5.0271). Data parallelism (one model, batch 64), with the other
  large process paused: 3.9994, 1.1 % above. Why rare syncing costs so much is untested.
- **Pointer:** P §12.2 "DL1"; `dl1/dl1_verdict.json`, `dl1/diloco_*`, `dl1/dp_seed{0..3}.json`.

### VC4 — modules that never communicate
- **Question:** do modules trained with no communication beat one model trained on everything, at the same compute? (4 tf-idf clusters of
  WikiText-103, 7,324 steps per arm, seeds 1–3)
- **Bar:** per arm, mean test loss below Dense's and lower in all 3 seeds (PARTIAL: mean only).
- **Verdict:** FAIL (both arms).
- **Key numbers:** Dense 3.9275. Branched (shared start, then 4 copies on their own clusters) 4.1298, +5.1 %, 0 of 3. Separate (4 modules from
  scratch) 4.6497, +18.4 %, 0 of 3. The modules did specialize (Branched 3.96–4.28 on their own cluster, 4.96 on the others). Averaging all 4
  modules was worse than routing.
- **Pointer:** P §12.2 "VC4"; `vc/vc4_verdict.json`, `vc/vc4_seed{1,2,3}.json`, `vc/vc4_clusters.npz`.

### CR1 — crowd training on separate machines, checked by replay
- **Question:** can separate machines each train part of a round out of sight, be checked by replaying a sample of their steps, and be
  combined into the bits one machine would compute? (VC1's model and exact CPU mode; 4 workers × 16 steps, worker 3 lazy; 4 checks per
  worker drawn after all claims are published)
- **Bar:** honest workers accepted, the lazy one rejected, and the outcome hash on 4 GitHub M1 runners plus a coordinator equal to the M4
  Pro's. Locally first: L1 (every role here) and L2 (workers on the NEON kernel an M1 has).
- **Verdict:** L1 PASS, L2 PASS; the runner bar is pending (it needs the owner's push).
- **Key numbers:** the lazy worker failed all 4 of its checks; on NEON every worker's 17 hashes and 16 losses were identical to SME's, with
  the same outcome (`1137ef31…`); the start, recomputed on NEON, matched its published hash. Same idea as Verde with RepOps (Gensyn, 2025).
- **Pointer:** P §12.2 "CR1"; `cr1/local_verdict.json`, `cr1/reference.json`; `cr1_kit.tar.gz`, `.github/workflows/cr1.yml`.

### Collab 1 — membership
- **Question:** membership for training across machines: 16-digit invites, roles, grant and revoke, audit log (`kansai.collab`).
- **Bar:** tests.
- **Verdict:** BUILT.
- **Key numbers:** every one-digit typo in a code caught; codes kept only as salted, stretched hashes; single use, expiry, lockout after 5 wrong
  codes; rank rules hold; an edited or deleted log entry is detected. No networking yet.
- **Pointer:** DEVLOG "Collab 1: who's allowed in".

### Collab 2 — resource limits and DiLoCo's outer step
- **Question:** user CPU/GPU/memory ceilings, adaptive shrinking, pausing below a floor; owner minimum and maximum; DiLoCo's outer step (`kansai.resources`, `kansai.diloco`).
- **Bar:** tests.
- **Verdict:** BUILT.
- **Key numbers:** a real CPU loop held to 4.7 % against a 5.7 % limit; one DiLoCo worker with the outer step off matches plain training to 10⁻⁶.
  Limits are approximate: macOS can't cap a program's share.
- **Pointer:** DEVLOG "Collab 2".

### Collab 3 — joining over the network, and the `kansai` command line
- **Question:** machines join over TLS (`kansai.net`) and a command line for all of it (`kansai`, `kansai.cli`).
- **Bar:** tests.
- **Verdict:** BUILT.
- **Key numbers:** the invite code never crosses the wire; a machine in the middle with its own certificate was caught by both sides; sessions pinned
  to the host's certificate; permissions checked on every request; suspending or removing a machine closed its sessions at once. Tested with real TLS
  on this machine and two simulated machines; not between two physical machines.
- **Pointer:** DEVLOG "Collab 3 and J1".

### J1 — volunteer labelling jobs
- **Question:** volunteer work that never syncs: teacher-labelling jobs (`kansai.jobs`), handed out, spot-checked and packed; `kansai work --model`.
- **Bar:** tests.
- **Verdict:** BUILT.
- **Key numbers:** labels matched the model at every position on a tiny real model. With half of a result's windows falsified and 4 of 9 rechecked,
  the host caught 37 of 40 (about what 1 − 2⁻⁴ predicts). `kansai work` ran 3 jobs unattended, all accepted. Whether labels speed up training is untested.
- **Pointer:** DEVLOG "Collab 3 and J1".

### Models — fetching the teacher from the host
- **Question:** volunteers fetch the run's teacher (`kansai.models`, `kansai models get`, `kansai work --model auto`).
- **Bar:** tests.
- **Verdict:** BUILT.
- **Key numbers:** only GGUF, safetensors and their JSON/text files can be shared; downloads resume and check every file's SHA-256 and the model's hash;
  hostile `../` paths, extra bytes and corrupted data refused in tests. Not tried on a real multi-GB model or between two machines.
- **Pointer:** DEVLOG "KD1 frozen, models for volunteers, and a second hardening pass".

### Security 1 — an independent adversarial review
- **Bar:** tests plus the review's own attack scripts.
- **Verdict:** FIXED.
- **Key numbers:** 3 high, 2 medium, 5 low findings, each demonstrated with a script except one (for example a member could lift the owner's
  suspension of their machine). All fixed; the GGUF reader, job formats, TLS, the installer and the app's command runner held.
- **Pointer:** DEVLOG "Collab 3 and J1" (security review).

### Security 2 — a second hardening pass
- **Bar:** tests.
- **Verdict:** BUILT.
- **Key numbers:** TLS 1.2 limited to ECDHE with AES-GCM or ChaCha20 (Apple's Python has no TLS 1.3); weekly two-step secret rotation; one job per
  machine; 3 failed results in a day suspend a machine; 4 sessions and 200 requests a second per machine.
- **Pointer:** DEVLOG "KD1 frozen, models for volunteers, and a second hardening pass".

### Security 3 — a white-hat pass, exploit first
- **Bar:** exploits plus regression tests.
- **Verdict:** FIXED.
- **Key numbers:** 4 working exploits on the hardened core (for example one unauthenticated message froze the host 3.3 s via a huge JSON integer),
  2 more from reading the code, and a second tester's findings (an unsigned release path, now Ed25519-signed with an offline key; a rekey race;
  the installer's inherited environment; 6 low). All fixed; each exploit is a test.
- **Pointer:** DEVLOG "Security 3".

### Security 4 — file descriptors, floods, and the project's papers
- **Bar:** exploits plus tests.
- **Verdict:** FIXED.
- **Key numbers:** a few hundred idle connections exhausted macOS's 256-file limit and stopped a host (demonstrated); the host now raises its limit
  and keeps reserve. Log floods rate-limited, invites capped at 50 per user, IPv6 counted by /64. Added SECURITY.md, PRIVACY.md, a pre-join notice
  and third-party notices.
- **Pointer:** DEVLOG "Security 4".

### Security 5 — checking this machine instead of scanning it
- **Bar:** tests.
- **Verdict:** BUILT.
- **Key numbers:** `kansai doctor` refused `join`, `host` and `work` on readable secrets, planted symlinks, `DYLD_INSERT_LIBRARIES` or a writable
  `PYTHONPATH` folder; it found a real 0755 folder bug, fixed. Hostile GGUF, JSON and safetensors files refused in under 2 s. Probation caught a new
  machine that falsified one window. Bans by address, /64 and user. 10 test files pass.
- **Pointer:** DEVLOG "Security 5".

### Odysseus plan + privacy by design
- **Question:** the plan for a public community run (350 M on ~7 B tokens, gates DL2, DL3, O0; kept private for now), draft terms and privacy notice, and
  what the software needs to keep that notice true.
- **Bar:** tests.
- **Verdict:** BUILT (plan; drafts need legal review).
- **Key numbers:** the audit log holds an HMAC pseudonym for each IP address; addresses in a separate owner-only file pruned after 90 days
  (`kansai retention`); `kansai forget` erases a member's names, keys and addresses with the hash chain intact. Art drawn in Aseprite.
- **Pointer:** DEVLOG "Kansai Odysseus 1.0"; [`PRIVACY.md`](../PRIVACY.md). The plan itself (`ODYSSEUS.md`) is not in the public repository.

### App — KansaiML.app and its installer
- **Bar:** tests.
- **Verdict:** BUILT.
- **Key numbers:** the installer's end-to-end test passed 32 of 32 checks against a local fake release; the app's live check against the real
  command passed 25 of 25. Not yet used in a real window, and the installer hasn't met a real GitHub release.
- **Pointer:** DEVLOG "Collab 3 and J1" (app paragraph); `app/`, `installer/`.

### Install — packaging
- **Bar:** install.sh tested.
- **Verdict:** BUILT.
- **Key numbers:** install.sh installed a hand-assembled wheel into a clean home folder with Apple's Python 3.9; the .deb, apt repository script
  and Homebrew formula are written but untested here.
- **Pointer:** DEVLOG "Collab 3 and J1" (installing); `packaging/`.

### Linux build
- **Question:** Kansai without Accelerate or Metal (`KANSAI_PORTABLE` on a Mac; OpenBLAS on Linux).
- **Bar:** tests.
- **Verdict:** BUILT.
- **Key numbers:** 63 of 65 test files passed on this Mac without Apple's frameworks (one assumed a GPU; one asserts a speed gain plain loops hide).
  Not yet built on Linux itself.
- **Pointer:** DEVLOG "Collab 3 and J1" (Linux).

---

## 8. Compression and quantization

*Theme summary.* A language model codes text far better than classical compressors when it knows the domain (C2, TZ1),
but too slowly to feed training, and decoding elsewhere needs VC1 bar B. Lossless compression does not speed up reading
2-bit weights (W1). Kansai's Q4_K quantizer gives one byte-identical file on every arm tested, equal to llama.cpp's x86 output;
reproducible GGUF quantization was already done by ggufpacker and a llama.cpp patch, so Q1 is an independent port.

### C2 — a language model as a compressor
- **Question:** is a language model a better compressor than xz?
- **Bar:** none.
- **Verdict:** MEASURED.
- **Key numbers:** ideal code length, bits per byte, on unseen DEVLOG text: Qwen2.5-1.5B 1.23, TinyLlama 1.33, the S core 5.07 (out of domain),
  classical tools 2.6–3.0. About 1 KB/s, roughly 100× too slow for bulk. Table in [`benchmarks.md`](benchmarks.md) §5.
- **Pointer:** P §9.4 "Result of C2"; `c2/`.

### H2 — the count memory as a shared dictionary
- **Question:** how small is text given a shared pack?
- **Bar:** none.
- **Verdict:** MEASURED.
- **Key numbers:** 1.348 bits/byte (core + count memory) against xz 2.318 and bzip2 2.223 on the same 1.1 MB file; core alone 1.473. The 137 MB to
  share pays off after about 1.7 GB of text. Ideal code lengths; no codec built.
- **Pointer:** P §7 "Result of H2"; `g1/h2.json`.

### TZ1 — text coded with a language model, decoded in another process
- **Question:** does text coded with Qwen3-30B-A3B decode to the exact same text in another process? (`kansai.llm.textzip`, 2,048 characters)
- **Bar:** decoded text identical; coded size ≤ half of xz -9e's.
- **Verdict:** PASS.
- **Key numbers:** identical text from a fresh process. 190 bytes (0.742 bits per character) against xz -9e's 952 bytes (3.719); gzip -9 3.457,
  bzip2 -9 3.570. Encode 36.5 s, decode 23.6 s. Not new as compression (ts_zip, LLMZip); decoding on another machine untested.
- **Pointer:** P §12.2 "TZ1"; `tz1/tz1.json`.

### W1 — hyperzip for K2's weights
- **Question:** does hyperzip make K2's weights arrive faster over the SSD?
- **Bar:** delivered speed ≥ 1.25× raw for at least one codec and layout.
- **Verdict:** FAIL.
- **Key numbers:** best: zlib split by field, 5.4 % smaller, 0.79× raw. Xz 0.16×. Order-0 entropy bounds any such coder at 1.07×. Hard-quantized
  weights are nearly random.
- **Pointer:** P §12.2 "W1"; `w1/w1.json`.

### Q1 — quantized files anyone can rebuild
- **Question:** does Kansai's quantizer give the same bytes on any machine, and the same bytes as llama.cpp's reference? (Qwen3-30B-A3B F16 → Q4_K, every tensor)
- **Bar:** (a) every Kansai arm identical for every tensor; (b) equal to one llama.cpp output on every block.
- **Verdict:** PASS.
- **Key numbers:** four Kansai arms (12 and 3 threads, arm64 -O0, x86_64 -O3 under Rosetta 2) give one digest over 338 tensors, and equal llama.cpp's
  x86_64 output on all 119,216,128 blocks. llama.cpp's own arm64 and x86_64 outputs differ in 470,886 blocks (0.39 %), from fused multiply-add.
  Prior art: ggufpacker (July 2026) and llama.cpp PR #25353 published the cause and the same fix first; Q1 is an independent port.
- **Pointer:** P §12.2 "Q1"; `q1/q1_verdict.json`, `q1/`.

---

## 9. Training methods at small scale

*Theme summary.* The cheap levers for cutting training compute that were tested all failed at 2–17 M parameters:
activation sparsity (Gate 1), Muon against a tuned AdamW (T3a), growth by stacking (T3c). Gate 1(a)'s failure suspended
the dense-1T track. MX1 (section 3) is the one partial: a shared expert plus small experts beat dense for less math.

### Gate 1(b) — training-free activation sparsity on real models
- **Question:** how sparse can a trained model's activations be made without retraining?
- **Bar:** none.
- **Verdict:** MEASURED.
- **Key numbers:** usable ceiling ~1.5× fewer weight reads (per-kind allocation (0.3, 0.6, 0.2, 0.6) for +5–14 % perplexity); 90 % uniform
  sparsity destroys every model tried (×400 to ×14,000 perplexity). Did not reproduce the published "40–50 % nearly free" result on these
  models and texts. TinyLlama-1.1B, Qwen2.5-1.5B, Qwen2.5-Coder-7B (Q4_K_M).
- **Pointer:** P §6 "Result of part (b)"; top-level `gate1b_*.json` and `gate1b_mixed_*.json`.

### Gate 1(a) — trained activation sparsity
- **Question:** can training make 90 % / 99 % of activations zero at ≤ 2 % / 5 % loss?
- **Bar:** gap ≤ 2 % at 90 % and ≤ 5 % at 99 % at every size, not growing with size.
- **Verdict:** FAIL.
- **Key numbers:** +11.22 % (S, 3 seeds) and +12.64 % (M, 1 seed) at 90 %; +24.46 % at 99 % (S); the gap grows with size. Stopped early at the
  owner's request; L and M seeds 1–2 never ran. Dense-1T track suspended.
- **Pointer:** P §6 "Gate 1(a)"; `gate1a/`.

### T3a — Muon against a tuned AdamW
- **Question:** does Muon reach tuned AdamW's loss with 80 % of the steps?
- **Bar:** all four pairs (S, M × 2 seeds).
- **Verdict:** FAIL.
- **Key numbers:** Muon 0.24–1.4 % worse in every pair (S 1.4 % and 1.0 %; M 0.24 % and 0.73 %). The sweep also showed the older experiments'
  learning rate (3 × 10⁻³) was under-tuned: 0.012 is 4.7 % better at S.
- **Pointer:** P §12.2 "T3a"; `t3/t3a.json`.

### T3c — growth (half depth, stack, continue)
- **Question:** does growth reach the full-depth baseline's loss with 0.83× the FLOPs?
- **Bar:** growth ≤ baseline on both seeds, at S and M (PARTIAL if one size).
- **Verdict:** FAIL.
- **Key numbers:** S +2.82 % and +1.81 %; M −0.06 % and +0.66 %. The one win is on the seed the fraction f was chosen on.
- **Pointer:** P §12.2 "T3c"; `t3c/t3c.json`.

---

## 10. Frozen but not finished; designed or planned but not frozen

These are not rows of RESULTS.md's "Every test" table.

**Open parts of frozen tests:**
- **CR1's runner bar** — the round on 4 GitHub M1 runners and a coordinator must reproduce the M4 Pro's outcome hash, with the lazy worker
  rejected; kit (`cr1_kit.tar.gz`, 3.0 MB) and workflow (`.github/workflows/cr1.yml`) ready; needs the owner to push and start it.
- **VC1 bar B** — the same `_core` and Python files on a Mac with a different chip generation; PASS per mode if all 64 hashes match. Kit
  (`vc1b_kit.tar.gz`) and workflow (`.github/workflows/vc1b.yml`, GitHub `macos-15`, a virtual M1 with no SME) ready; needs the owner to push and start it.
- **L2-c** (fill dynamics) — frozen with L2, never run.
- **R1** (the ladder rung, out-of-core at ≥ 2× RAM on the external drive, stall ≤ 10 %) — only its exactness part was tested (R1a).

**Planned, not frozen (KANSAI_PROTOCOL.md "Next round", written 2026-11-05):** SP1 (exact speculative decoding for K2), UL2 (provable removal of a
document from a K2 fine-tune), BI2 (batch invariance at no cost, then on by default), FT2 (K2's frozen pass computed by other machines, checked
exactly), SW2 (undoing what colluding servers did), RA1 (a map of how Macs round). Also MP1c (a model only Kansai fits), to be frozen separately.

**Planned in earlier sections, not frozen:** Track O gates DL2 (DiLoCo between real machines), DL3 (one dishonest machine in ten), O0 (training
speed at 125 M and 350 M), Odysseus 0.1 and 1.0; VC5–VC8 (replayable provenance, exact unlearning at 125 M, exact leave-one-out, modules at 125 M);
ladder rungs R3 (fine-tune a 1 T model, with its own bar; FT1 was frozen separately), R4 (a dense 1 T taking gradient steps), R5 (the Scaling Case),
R6 (many machines, checked by replay).

**Designed, never run:** Gates 2–5 of the dense-1T track (4-bit training, engines together, write-light training, layer streaming), suspended after
Gate 1(a); Track A gates P2 (SSD measurements) and P4 (determinism suite); Metronome claims M0, M2–M4 (M0b was run as E1; M1's exactness as R1a).

---

## 11. Coverage check against RESULTS.md

RESULTS.md's "Every test" table has 111 rows. This file has one entry for each of the 111, under the same ID, in sections 1–9:
section 1: 8; section 2: 13; section 3: 15; section 4: 8; section 5: 23; section 6: 18; section 7: 17; section 8: 5; section 9: 4. Total 111.
Section 10 adds the open parts of frozen tests and the planned and designed tests, which RESULTS.md does not list as rows.

---

## 12. Inconsistencies noticed in the sources

None of these changes a verdict. They are listed so they can be checked before publication. Items marked **Resolved** were fixed in the
sources on 2026-11-06.

1. **Resolved: scale statement.** RESULTS.md's intro said the trained models are 0.8 M to 25 M parameters. MX1's moe64 arm has 105 M, R1a's model 57 M, D5's L
   teacher 29.5 M, and MP1a is 124 M. The intro now names the 57–124 M models and the pretrained ones.
2. **"S" and "M" name different models in different tests.** Gate 1(a)/D-series S is 0.80 M non-embedding (1.85 M total, SwiGLU, RoPE); the
   `t0_train_bench.py` S of T1–T2b and F1 is 2,962,176 parameters (pre-LN GPT). M is 4.82 M non-embedding in Gate 1(a), 17.0 M (17,036,288) in
   T1–F1, and 6.9 M in MX1, D5, DL1 and VC1.
3. **K2 parameter count.** 1.026 T (mapped, 1.0262 T; RESULTS and R2), 1.0264 T in the file (R2b), 1.03 T (FT1 summary), 1.04 T (K2's published
   figure, R2 plan). Consistent definitions, but a paper should pick one and say which.
4. **K2 file size.** The R2 plan says about 340 GB "for the current K2 releases"; the file used is K2-Instruct UD-Q2_K_XL, 381.9 GB (the 340.5 GB
   file is K2.6, which needs kernels Kansai lacks).
5. **K2's always-read bytes.** 7.16 GB (R2b survey; R2i's pinning locked 7.16 GB) against 8.5 GB (R2 run 2's explanation and R2h). R2i notes the 8.5 GB
   estimate was high.
6. **Qwen3-30B-A3B parameter count.** 29.9 B in R2a's model line, 30.52 B mapped in its result, 30.5 B in RESULTS.md.
7. **Absolute GPU step times differ between sessions.** Kansai-GPU on S: 0.186 s (T2b), 0.107 s (T2b recheck), 0.191 s (F1, median; its second run
   0.106 s). PyTorch-MPS on S: 0.289 s (T1), 0.239 s (T1b), 0.140 s (T2, T2b), 0.139 s (recheck), 0.262 s (F1). The ratios were measured within
   sessions, but the spread is larger than ±20 % across sessions.
8. **The 46.8 MB knowledge file.** HZ1/HZ1b give 46.8 MB; D7 and D8 describe their reference as "the 47,031,076-byte hard-count file" (47.0 MB).
   Possibly the same file in different units or a rebuild; check. D7/D8's reference gain is C1's 6.73 %, not HZ1b's 6.69 %.
9. **The 11.09 % knowledge file.** DEVLOG lists "m=2 11.09 %" right after the 205 MB primary (m = 2, K = 8), which can be read as that file. The protocol
   shows 11.09 % is the 256.2 MB m = 2, K = 255 file.
10. **Pack sizes.** D3a measures hid4 at 51.56 and pq64 at 64.01 bytes per position; the packs judged in D3c are 51.9 and 64.2 B/token. The pq64 pack is
    1.93 GB in D3c (S teacher) and 1.92 GB in D5/KD1 (M teacher); these are different packs.
11. **Fixed mode's cost.** Development timing 1.13× (DEVLOG) against the judged VC2 figure 1.11×. The judged figure is the one to cite.
12. **Resolved: Q1's timing.** Q1 is marked FROZEN at 21:57 but its run is recorded as 21:49–22:56. The session's record shows llama.cpp's
    three runs were started at 21:49:51 as a diagnostic, before the freeze, and adopted as Q1's llama.cpp arms; only their file sizes were
    looked at before the freeze, and Kansai's arms ran after it. A correction note now says so in the protocol.
13. **FT1's "two hours".** 99 min of frozen pass (from the void first attempt, reused) plus 28 min of training is 127 min; the check step took another
    57 min (13:32–14:29).
14. **Resolved: FIXED and "formal PASS, weak"** appeared as outcomes in RESULTS.md but not in its legend; the legend now defines both.
15. **Reused file names.** `run_p1.sh` is named as P1-lite's driver (October) but now holds LP1's; `run_x1.sh` and `x1_analyze.py` are named for X1
    (October) but now serve MX1. `results/p1/` and `results/x1/` each hold two different tests; `results/s1/` is ST1, not the shelved S1. "R1" is both
    an October test (selective training) and a ladder rung (out-of-core training).
16. **R2f's invalid run** has no separate result file; `r2f/r2f.json` holds the rerun.
17. **L1's corpus size** is "about 541 MB" in its bar, 539.7 MB in its result, and "540 MB" in RESULTS.md (minor).
18. **Resolved: MP1a's freeze stamp.** It read 22:40 CET, but the entry and `mp1a/frozen.sha256` were written at 22:35:43 and the runs
    started at 22:35:58; the stamp now reads 22:35, with a note. CR1's first stamp (23:58) was corrected the same way, to 23:52, before
    any CR1 run.
