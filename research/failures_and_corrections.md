# Failures and corrections

What did not work, what was voided, and what was taken back, with what each taught. Sources: RESULTS.md ("Dead ends",
"Corrections", "Process lessons"), KANSAI_PROTOCOL.md (result paragraphs and amendments) and DEVLOG.md. Failures are
part of the result: 46 of the 108 ledger rows failed their frozen bar.

## Contents

1. [Dead ends (do not retry without a new idea)](#1-dead-ends-do-not-retry-without-a-new-idea)
2. [Every failed bar, with its lesson](#2-every-failed-bar-with-its-lesson)
3. [Voided, invalid and stopped runs](#3-voided-invalid-and-stopped-runs)
4. [Claims corrected or taken back](#4-claims-corrected-or-taken-back)
5. [Bugs found by tests, controls or real files](#5-bugs-found-by-tests-controls-or-real-files)
6. [Process lessons](#6-process-lessons)

---

## 1. Dead ends (do not retry without a new idea)

From RESULTS.md, with the evidence named.

| Dead end | Evidence | What was learned |
|---|---|---|
| Activation sparsity for compute savings at this scale | Gate 1(b): training-free it breaks models (×400 to ×14,000 perplexity at 90 %). Gate 1(a): trained, it costs 11–13 % at 90 %, growing with size | The 100× sparsity factor in the dense-1T plan had no support; the dense-1T track was suspended |
| Choosing data or tokens by a model's loss | C7 (−1.04 %), R1 "where the memory is weak" (−4.3 %) and the Rho-1 recipe with the memory as reference (−6.1 %) | All lost to plain training on curated WikiText; C7's bar was also far above the literature's ~1 % |
| A learned product-key memory layer at 0.8 M parameters and 30 M tokens | P1-lite's 2.6 % gain did not replicate in a second data regime (X1: +0.06 %) | One data regime is not enough; the claim was withdrawn |
| Training on text generated from n-gram statistics | HZ2: 4.18 against 3.93 | Locally fluent, globally incoherent text hurts; use knowledge files at inference |
| Learned mixing gates over count features | G1: +0.2 % | Real but tiny; the core's uncertainty adds little over order and count |
| 8-bit matrix products in training with per-row rounding | LP1: backward at 8 bits diverged; forward alone cost 2 % | int8 inference speed does not carry over to training as built; finer rounding untested |
| Distilling a fixed-size knowledge file from ever more general text | HZ4: at a fixed size more text is worse | Choose relevant text instead (6.69 % against 3.94 % at ~47 MB) |
| Training the core through its combination with a knowledge file | T3b: 6 % worse in probability space; T3b′: the same as mixing afterwards in log space | Mix at inference |
| Growth as a 1.2× training shortcut at 2–7 M parameters | T3c: about 2 % worse at S; did not hold at M | The gap shrank from S to M, but two sizes are not a trend |
| Muon as a 1.25× shortcut over a tuned AdamW at 3–17 M parameters | T3a: lost in all four pairs | Closest at the larger size, consistent with the literature's shrinking gains |
| A distillation pack of renormalized top-8 teacher probabilities | D1 worse than plain training; D1′ full distribution much better | A pack must keep the whole distribution |
| CPU and GPU training at the same time while the GPU path leans on the CPU | E1: 0.98× | Retried on the asynchronous path (E1b): 1.16× M, 1.06× S of a ~1.3× ceiling; shared memory bandwidth takes most of the rest |
| Distilling a much larger teacher into a small student | D5-L, D5 diagnostic, D6 | The student's capacity is the limit; give extra knowledge a larger core or the memory side |
| Writing a teacher's predictions into a knowledge file's counts | D7: 3.85 % against 6.73 %; fixed, still 7.02 % against 8.42 % | Plain counts remain the better content |
| Looking up a knowledge file by the core's quantized state | D8: 1.95 % and 4.30 % against 6.73 % | State adds information, but less per byte than more token contexts |
| Selective distillation packs at a fixed budget | D4: chosen beats random, but compressing every position is better | Distillation's benefit is concave in coverage |
| Dense 1T trained to convergence on one machine | About 1.2 × 10²⁶ FLOPs, roughly 4 million years of this laptop | No known lever closes that gap; the dense-1T question moves to other people's compute |

Not listed as dead ends in RESULTS.md but closed by a failed test and stated as closed in the protocol:

- **Lossless compression of hard-quantized weights as a read speed-up** (W1: 0.79× at best; order-0 bound 1.07×).
- **Strassen's multiply on this hardware** (ST1: slower at every size and level).
- **Float16 kernels for speed at these sizes** (F2: MLX 1.24× and 1.15×, PyTorch slower); bfloat16 was later built for memory, not speed.
- **More expert cache on this Mac's page cache** (R2j: macOS dropped the pages; 0.85×) and **timing-only read changes for K2** (R2i: 1.007×).
- **Hot experts on the internal disk** (R2h: 30 GB would serve 11.9 % of bytes).

---

## 2. Every failed bar, with its lesson

All 46 FAIL rows of RESULTS.md, oldest first. "Lesson" is what the source draws, or the stated limit of the result.

| Test | What failed | Lesson or open cause |
|---|---|---|
| Gate 1(a) | 90 % sparsity cost +11.2 % / +12.6 %, growing with size | Kill clause applied; dense-1T track suspended |
| C7 | Selected 20 % was 1.04 % worse than random | The bar was unrealistic (literature ~1 %); 5 % ≈ 1.5× tokens, not 2× |
| P1-lite | 2.36 % total, a +0.56 % step | Effect near seed noise; the frozen text allowed two readings (drafting defect), the stricter was adopted |
| L2-b | 100 % point 0.64 % above the power law | Flattening traced to table capacity (V1) |
| X1 | −0.26 % on top of counts | The learned layer's own gain did not replicate |
| K1 | Exact removal at scale (0.0138 off, bar 0.001) | Lossy tables evict; exactness needs an eviction-free store |
| V1 | 100 % point +1.27 off | The gap is table capacity, not data |
| G1 | +0.2 % per core, bar 0.5 % | Consistent and small |
| R1 | −4.3 % and −6.1 % | The memory gives probability 0 at half of positions, so "weak" kept mostly rare tokens |
| HZ1 | 204.7 MB, larger than the token pack | Cap of K continuations and pruning were the levers; a confirmatory test (HZ1b) followed |
| HZ2 | Synthetic text hurt in every seed | Use knowledge files at inference |
| HZ3 | Slope 0.975; builder 0.58× | The share of gain kept grows with the corpus; the builder was fixed afterwards |
| HZ4 | −0.65 points at 50 MB | Relevance beats volume |
| T1 | 6.34× and 2.36× PyTorch-CPU | The benchmark used the one-hot loss; profile before optimizing |
| T2 | 0.28× and 0.34× PyTorch-MPS; agreement check | Every op waited for the GPU; a relative tolerance on a memorized batch is meaningless |
| T3b | 6 % worse | The design tested the variant the cited paper argues against: read the method before freezing |
| T3b′ | Same as mixing afterwards | The file's value is captured at inference |
| T3a | Muon worse in every pair | Earlier cores' learning rate was under-tuned (4.7 %) |
| D1 | Seed 0 lost clearly | Top 8 hold only 57 % of the teacher's probability |
| D1′ | 2 of 4 seeds | But full-distribution students beat D1's by up to 0.23 nats: the pack format was the problem |
| E1 | 0.98× | The GPU path still lived on the CPU |
| D2b-tail8 | 0.94 % gain | A compact tail is 0.98 nats from the teacher |
| D3b-pq32 | 68 % kept | Fidelity law fitted: ≈ 0.283·exp(−KL/0.41) |
| D3b-pq16 | 25 % kept | As above |
| D4 | 57 % kept against pq32's 68 % | Cover every position |
| D5-L | Worse in all 4 seeds | Pack KL 0.48 at 64 B/token; and the capacity gap (D5 diagnostic) |
| D6 | 2 of 4 seeds | A teacher assistant does not get past the student's capacity |
| D7 | 0 of 4 cores higher | Design weakness (discarded mass) found afterwards; with it fixed, still worse |
| D8 | 0 of 4 cores higher | Exact token contexts are the best use of bytes measured |
| R2a | Greedy 1 of 3 | Near-ties; llama.cpp is further from the exact model at that position |
| R2b | All three parts | (a) threshold set without measuring float32 noise; (c) file chosen from one shard |
| T3c | S worse, M did not hold | Its one win was on the seed f was chosen on |
| R2c | Greedy 1 of 3 | The exact model also fails it: a test the right answer fails isn't measuring correctness; greedy demoted to reported |
| R2d | Both predictions | Kernels fault pages from many threads; sustained reads fall by a third in ~40 s on the internal disk |
| R2e | V2-Lite by 2 points (+32.1 %) | One file's read speed isn't another's |
| W1 | 0.79× raw at best | 2-bit codes are nearly random |
| F2 | 1.24× / 1.15× (MLX), slower (PyTorch) | The steps aren't arithmetic-bound in float32 at these sizes |
| LP1 | Diverged at 8 bits | Per-row rounding is too coarse for backward products |
| DL1 | 27.2 % above one machine | Nearly all from syncing every 100 steps as set up; outer settings, cold start or a bug untested |
| KD1 | 2.4 % above at half the steps | A pack saves ~1.67×, not 2× |
| VC4 | +5.1 % and +18.4 % | At 6.9 M one model has room for all clusters; the smallest module had 501 steps |
| R2 | 37.4 % slower than the cost model | The read term held; the rest of the step rose in spikes, cause untested |
| R2i | 1.007× | The drive was already reading almost the whole token |
| R2j | 0.85× | The page cache won't hold a bigger expert cache on this Mac |
| UL1 | Bar (c): tolerance never accepted all forged segments | The bar was stricter than needed to show a leak, and was not moved |
| ST1 | 0.24× and 0.66× | One level saves at most 1.14×; the "5×" figure was asymptotic |

---

## 3. Voided, invalid and stopped runs

| Run | What happened | How it was handled |
|---|---|---|
| Gate 1(a), M 99 % run | Killed part-way when the owner stopped the run; L runs and M seeds 1–2 never ran | Nothing from the killed run reported; verdict from the runs that finished |
| P3-lite run 1 | INVALID: the shuffled control gained 30.12 % (untagged hash cells, probabilities summing to 1,222) | Amendment 1 (check tags, a validity audit); thresholds unchanged |
| P3-lite runs 2 and 3 | Superseded: the audit failed (3.05 % and 2.05 % of contexts above 1.001) | Amendments 2 and 3 (over-counting totals; 32-bit tags); run 4 is the result |
| HZ2, first synthetic arm | Generated from the wrongly loaded knowledge file | Kept apart in `hz2_AS_run1_INVALID/`; rerun after the fix |
| T2b's S timing | The other large process used the GPU during the runs | Verdict kept (a clean S could only be faster); rechecked on an idle GPU (1.30×) |
| E1b, both runs | Idle checks flagged one sample each, which by the letter of the condition invalidates them | Shown to be the GPU counter reading back the previous run; recorded as PARTIAL with the letter stated |
| R2f, first run | INVALID: USB resets, 0.03 GB/s, I/O errors | Cable replaced; rerun unchanged; PASS |
| R1a's in-RAM baseline | 8.21 GB peak broke the project's 6 GB limit and swapped (2.2–15 s a step) | Reported as an unfair baseline; the verdict rests on bit identity and the streamed footprint |
| R2g, first attempt | Stopped by a swap watchdog while the other large process ran | The run that counts had it paused |
| MX1's expert arms, float64 head | Pushed swap past their limits beside the other large process and were stopped | Run with it paused |
| DL1, seed 3 and the data-parallel arm | Stopped by the swap guard (10.0–14.8 GB); the assistant ran test suites, fingerprints and benchmarks alongside | Seed 3 rerun alone (5.0271). The data-parallel arm stopped again at step 0 alone, so "the cause was mine" was corrected: it only fits with the other large process paused, and was run that way |
| VC4, seed 2 | Stopped by the swap guard at 10.3 GB beside VC1's portable runs | Seeds 2 and 3 rerun unchanged, alone |
| R2, run 1 | Stopped: llama.cpp's loader repacked K2 into ordinary memory (projected 331,875 MiB); swap 27 GB | Amended before rerun (`--no-repack`, `--cache-ram 0`); run 2 is the result |
| PC1, consumer step | Crashed on a hard link the external drive's filesystem lacks | Changed to a copy and rerun with nothing else changed |
| PS1, first attempt | Void: `model.py` edited for batch invariance while the queue ran; a later process loaded it | New build checked against 6 default-mode digests; everything rerun; the honest proof came out byte-identical |
| FT1, first attempt | Void: a reference cycle in `causal_softmax`'s backward kept every step's graph (15.5 GB, swap 10.4 GB) | Fixed with a detached capture; leak test added; rerun reproduced the first 14 steps bit for bit; frozen output kept and checked |
| L1's script verdict | FAIL on memory: it read the process's lifetime peak (2.11 GB, including the build) | Noticed and stated before the model results came in; fresh-process search measured 0.14 GB; recorded as PASS after a logged correction |
| Queue idle 01:59–08:23 on 2026-11-03 | Each script waited for its predecessor with `pgrep -f` on names in its own launching shell's command line, so it waited on itself | Queue now runs from a script file |

---

## 4. Claims corrected or taken back

### From RESULTS.md "Corrections"

| Claim | What was wrong | Correct statement |
|---|---|---|
| "Rare contexts hurt" knowledge files | A loader bug (key deltas summed across chunks) hid every context after the first 1,048,576 of an order | More stored contexts help steadily; the exact file beats the lossy memory (11.09 % vs 8.49 %). HZ1b and HZ3 were unaffected. |
| HZ1 primary gain 2.79 % | Same loader bug | 8.91 % (still a fail, on size). |
| HZ2 first synthetic run | Generated from the wrongly loaded file | Re-run; still fails. |
| P1-lite "a small real effect" | Did not replicate under a second data regime | Withdrawn until shown in a setup chosen in advance. |
| P3-lite run 1 "+27 %" | Hash tables without check tags returned phantom counts; probabilities summed to over 1,000 | Caught by the shuffled control; fixed in three amendments; run 4 is the result. |
| "Valid by construction" (P3 run 3) | Ignored tag false positives multiplied by the audit's vocabulary sweep | 32-bit tags; audit then clean. |
| C7: "5 % loss ≈ 2× tokens" | Calibration runs show 5 % ≈ 1.5× | Recorded; verdict unchanged. |
| "No collective communication in Kansai" | `DeviceMesh`/`DTensor` exist, within one machine | Corrected in the protocol. |
| "Tens of millions of years" for dense 1T here | Arithmetic slip | About 4 million years. |
| Test-split size in HZ1b's protocol | Written from memory | 323,640 tokens. |
| T3b "follows N-gram Is Back" | The frozen design trained through a probability mixture; the paper combines the models in log space and reports that the probability mixture is worse than the neural model alone | T3b tested the variant the paper argues against; its fail stands, and T3b′ tests the paper's actual method. |
| Q1 was "a thing I couldn't find done" (told to the owner, DEVLOG) | ggufpacker (July 2026) already re-derives GGUF quants and checks their bytes, with the same `-ffp-contract=off` fix proposed to llama.cpp (PR #25353); the protocol credited its author with the cause only | Reproducible GGUF quantization is prior art. Q1 shows an independent port matching llama.cpp's x86 output on a whole 30 B model from an unpatched arm64 Mac. |

### Other corrections in KANSAI_PROTOCOL.md and DEVLOG.md

| Claim | Correction | Source |
|---|---|---|
| Data-selection factor 2.5× | Strong evidence is for vision; none found for LLM pretraining: use ~1.1× | P §4 |
| Muon 2× | 1.5× central | P §4 |
| "Batching 16–32 parallel chains of an MoE gives ~10 tok/s" | Wrong: expert unions saturate; batching pays only at ≳ 500 tokens | P §4 |
| "Sparse activations make weight updates sparse, fixing SSD wear" | Wrong at large batch: at 99 % sparsity a 1,000-token batch touches 99.99 % of neurons | P §4, Gate 4 |
| "12–15 to 1" for language-model compression of text | Too optimistic: 6–9 to 1 at best measured | P §9.4 C2 |
| "About 19 s against 2.3 s per token" (page faults vs bulk reads, told to the owner) | Measured 6.92 s against 5.17 s; kernels fault from many threads | P §12.2 R2d |
| "1.5–2×" speed-up expected for K2 decode | Made before measuring the drive; measured 1.007× (R2i) | DEVLOG "Kimi K2 on this laptop" |
| "About 5× at K2's width" for Strassen | The asymptotic exponent; one level saves at most 1.14× | P §12.2 ST1 |
| R2 bytes per token about 10 GB, 3.6 GB in RAM | About 15 GB per token (7.79 GB experts + 7.16 GB always read) | P §12.2 R2b |
| Always-read tensors 8.5 GB | Pinning locked 7.16 GB; the 8.5 GB estimate was high | P §12.2 R2i |
| External drive about 1 GB/s for 10 Gb/s | Measured 0.70 GB/s sustained reads, 0.22 GB/s writes | DEVLOG "R2f again" |
| "Needs one new kernel" for K2-Thinking | Shard 1 holds Q4_1 tensors; K2-Instruct UD-Q2_K_XL needs none | P §12.2 R2b |
| "The cause was mine" for DL1's stopped data-parallel arm | Holds for DiLoCo's seed 3 only; the data-parallel arm doesn't fit beside the other large process | P §12.2 DL1 |
| "Nobody verifies volunteer work exactly" (to the owner) | Gensyn's Verde does it on GPUs at about 60 % extra cost; Nous Research's Psyche trains across the internet | DEVLOG "Track VC" |
| VC3's bisection as Kansai's own idea | Srivastava, Arora and Boneh (2024) used the same binary-search dispute game with exact FP32 replication across GPU types (found after VC3 ran) | P §12.2 Track VC |
| VR1's prior art (TOPLOC, DiFR, VeriLLM, Verde) | opML (2024) also settles disputes by bisection, to one instruction | P §12.2 VR1 |
| P1-lite's frozen text | Allowed two readings (Fail clause and Partial clause both applied); the stricter was adopted | P §7 |
| T2's partial grade | Did not say whether exactness was required; the analysis script (written before) required it, so FAIL | P §12.2 T2 |
| R2a's amendment | Left greedy agreement's status unclear; R2c judged it; for R2 greedy became reported, not judged | P §12.2 R2c |
| E1's 1.5× bar | Unreachable by arithmetic once the GPU was faster (ceiling 1 + t_GPU/t_CPU ≈ 1.3×); replaced before E1b ran | P §12.2 E1b |
| UL1's bar (c) | Stricter than needed to show a leak; kept | P §12.2 UL1 |
| D7's frozen design | Discarded probability on unstored tokens (stored tokens hold 65.6 % of the mass at order 4); the rehearsal should have checked it | DEVLOG "D7" |
| Under-tuned baselines | Every core before T3a used lr 3 × 10⁻³, 4.7 % worse at S than 0.012; gains measured on top may shrink | P §12.2 T3a |
| "T2b's 0.75× on S" in early summaries | Contended by the other large process; 1.30× on an idle GPU | RESULTS "What works"; P §12.2 T2b recheck |
| MP1a's MLX arm "the same optimizer" | MLX's `AdamW` defaults to no bias correction; the harness didn't set it. Verdict unchanged (decided against PyTorch); the addendum with bias correction gives 6.5242, still 0.55 % above | P §12.2 MP1a |
| MP1a's freeze stamp (22:40) | The entry and hashes were written at 22:35:43, the runs started 22:35:58; corrected to 22:35 | P §12.2 MP1a |
| Q1's "before the whole-model runs" | llama.cpp's three runs started at 21:49 as a diagnostic, before the 21:57 freeze, and became Q1's llama.cpp arms; no output was compared before the freeze | P §12.2 Q1 |
| CR1's freeze stamp (23:58) | Written at 23:52; corrected before any CR1 run | P §12.2 CR1 |

---

## 5. Bugs found by tests, controls or real files

| Bug | How it was found | Source |
|---|---|---|
| Untagged hash cells gave phantom counts (P3-lite run 1) | The shuffled-text control | P §7 |
| 16-bit tag false positives amplified by the audit's vocabulary sweep | The validity audit | P §7 |
| A stale tag broke exact forgetting | A test | P §7 |
| Knowledge-file loader summed key deltas across chunks | Re-reading code; a multi-chunk round-trip test now guards it | P §7 CORRECTION |
| A 256 MB chunk cap crashed the 10× build | HZ4's build | DEVLOG "HZ4" |
| `randn(seed=0)` meant "random seed", so "identical" runs started differently | Stage 2's control failed | DEVLOG "hyperzip stage 2" |
| A hostile xz stream could request ~1.5 GB of decoder memory | The first version of the hyperzip test | DEVLOG "hyperzip v0" |
| Q2_K kernel added the block minimum instead of subtracting; the synthetic test copied the mistake | Gibberish on the real file; decoded weights' mean 0.07 | P §12.2 R2a |
| The float64 reference returned zeros for unknown formats; read absorbed head widths | R2g, on a 12 GB file, before K2 | P §12.2 R2g |
| Memory planner recycled an input still in use when `reshape` became a view | A Conv1d Metal test | DEVLOG "T1" |
| Two parameter leaves could share one gradient buffer | During T1 work | DEVLOG "T1" |
| Exiting with GPU work queued crashed; LayerNorm's weight gradient threw on small batches | T2b work; regression tests added | DEVLOG "T2b" |
| `causal_softmax`'s backward reference cycle | FT1's real run (the fixture was too small) | P §12.2 FT1 |
| `lowp_recompute_grads` returned zero gradients inside another node's backward | Fused attention's fallback test | DEVLOG "compiler step 3" |
| A kernel parameter `T` collided with a dtype macro; the library didn't compile and an "identical" check passed vacuously | Compiler step 4; checks now confirm the fused kernels ran | DEVLOG "compiler step 4" |
| A first GPU test passed without anything running on the GPU | The test now counts dispatches | DEVLOG "T2 built" |
| `os.makedirs` left folders 0755 in `~/.kansai` | `kansai doctor` | DEVLOG "Security 5" |
| Discovery listed this Mac twice (loopback and LAN) | `test_net`, `test_cli` | DEVLOG "Proof of first sample…" |
| Discovery rate limit used 0 as "no answer yet" | A test | DEVLOG "Collab 3 and J1" |
| zsh's `log` built-in made the USB-reset check read nothing | R2's dry run on GLM-4.7-Flash | P §12.2 R2 |
| UL1 smoke test: each run started from the end of the one before | Before freezing | P §12.2 UL1 |
| Autograd nodes kept every intermediate alive until backward (their `inputs` held storage): 8.60 GB where 4.82 GB was needed | MP1b's smoke run, before freezing | DEVLOG "MP1" |
| A test's "freed" check read 0 MB: the block cache counts freed blocks as held | `test_hf_llama.py`'s first run | DEVLOG "MP1" |

---

## 6. Process lessons

From RESULTS.md, verbatim in substance:

- **Nothing heavy alongside a frozen run.** While DL1 trained, with the other large process up, the full test suite ran twice, plus
  fingerprint runs and GPU benchmarks. Swap passed DL1's guard and 5 of its 10 runs stopped. Development work now waits for the queue,
  or stays small and is checked against swap.
- **Controls catch what intuition misses.** The shuffled-text control (P3), the dense-twice control (store equivalence), the
  vocabulary-sum audit and the multi-chunk round-trip test each caught a bug that produced plausible numbers.
- **One seed lies.** P1's seed 0 showed −4.6 %; three seeds showed −2.6 %; a second data regime showed nothing.
- **Bars must match the literature.** C7's 5 % bar was unreachable by design; S1's bar was unreachable given P1's effect size.
- **Tune the baseline.** T3a's sweep showed the learning rate used for every earlier core was 4.7 % worse than the best one.
- **An agreement check must not use a relative tolerance on a loss that goes to zero** (T2), and **write each grade's conditions out in full**.
- **Read the method section of a cited paper before freezing a test of it** (T3b).
- **Test files must look like real files.** The loader bug lived in multi-chunk files, which the first tests never produced.
- **Profile before optimizing.** T2b's work followed measurements of waits per step and GPU time per op.
- **Know who else uses the machine.** The other large process ran GPU bursts during T2b, which made S look 0.75× PyTorch's speed when it was 1.30×.
- **Validate the validity check.** E1b's idle check read back the run itself; test a check against known-quiet and known-busy machines first.

Further lessons stated in DEVLOG.md and the protocol:

- **A queue's later steps load the source as it is when they start,** so nothing a queued step imports may change until the queue ends (PS1).
- **A training test should assert that held storage is flat across steps;** a fixture too small to show growth passed a leak a real run found in ten minutes (FT1).
- **A test built from the same assumption as the code cannot catch that assumption** (R2a's Q2_K sign).
- **A test the right answer fails isn't measuring correctness** (R2c's greedy agreement).
- **A short speed test overstates what a long run gets;** measure drives sustained (R2d).
- **Confirm the fast path actually ran** before trusting an "identical" check (T2 built; compiler step 4).
- **Sparse files test a huge layout cheaply:** 31 MB of real headers stood in for a 382 GB file (R2b).
- **Measure noise before setting a tolerance bar** (R2b part (a)).
- **Check every framework's optimizer defaults against the frozen text,** not only its name: MLX's `AdamW` has no bias correction by default (MP1a).
- **Stamp a freeze from the clock, not from memory;** compare it with the hashes file's time (MP1a, CR1).
- **Ship a large start state as its hash when every machine can recompute it;** recomputing is itself a cross-machine check (CR1).
