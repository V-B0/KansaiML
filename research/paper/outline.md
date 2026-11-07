# Paper outline (draft)

A draft for a systems/ML paper built from this folder. Every number here comes from [`../findings.md`](../findings.md) or
[`../benchmarks.md`](../benchmarks.md). Placeholders mark evidence that does not exist yet; none may be filled by estimate.

## Working title

Options (none claims priority):

1. *Exact by construction: training, running and checking large models on one Apple-silicon laptop*
2. *KansaiML: bit-exact training and checkable trillion-parameter inference on a 24 GB Mac, with 111 pre-registered tests*
3. *What one laptop can check: pre-registered experiments with a bit-exact deep-learning framework*

## Abstract (draft, about 200 words)

KansaiML is an open deep-learning framework for Apple-silicon Macs. We report the 111 tests the project ran on one 24 GB M4 Pro
laptop between 18 October and 6 November 2026. Each test's pass bar was written down before it ran, and every result is reported:
32 tests passed, 46 failed, and the rest were partial, pending, measured without a bar, or engineering builds judged by their tests.
Three groups of results hold up on this machine. Training repeats bit for bit across runs, thread counts and two CPU kernels when
every matrix product is defined as one chain of fused multiply-adds; on Apple's matrix unit this costs 1.11× a normal step. A
1.026-trillion-parameter mixture-of-experts model (Kimi K2 at 2 bits) runs from an external SSD at about 0.08 tokens/s and agrees
with llama.cpp and with a float64 model within the frozen bars, though it missed its speed bar by 37 %. Because the bits repeat,
checking becomes byte comparison: receipts pin a disputed step to one expert, a sampled answer can be shown to follow a public
seeding rule, and a LoRA fine-tune of the 1 T model replays exactly. Most of these ideas exist elsewhere, often on CUDA; we state
which parts are independent re-implementations. Against MLX and PyTorch-MPS on GPT-2 small (from scratch) and Qwen2.5-0.5B (LoRA),
KansaiML ran at 0.87–0.91× compiled MLX's speed and 1.23–1.36× PyTorch's, in about half the memory, with equal losses. Not yet shown:
identical bits on a second Mac, and training across volunteers' machines at one machine's quality, where both methods tested failed.

*(Word count about 240. The 32/46 counts are this folder's count of RESULTS.md's 111 rows; recount before submission.)*

## Contributions, phrased as measurements

1. A pre-registration protocol applied to a framework's own development: 111 tests, bars frozen with timestamps, failures and
   corrections kept (RESULTS.md, KANSAI_PROTOCOL.md).
2. A fixed-order arithmetic mode on Apple silicon whose products equal a scalar fma chain bit for bit, measured identical across
   NEON and SME kernels and 1 vs 12 threads, at 1.11× (VC1 bar A, VC2).
3. A batch-invariant CPU inference mode for quantized MoE models on Apple silicon, at 1.25× decode and 0.56× prefill time (BI1).
4. A 1 T-parameter MoE run and LoRA fine-tune on a 24 GB laptop from an external SSD, with accuracy checked against an
   independent float64 model, a measured cost model, and the negative results on making it faster (R2, R2h–R2j, PX1, FT1).
5. Checking tools that rely on exactness, each tested once on one machine: one-step referee (VC3), receipts (VR1), seeded-sampling
   proofs (PS1), shared prompt caches (PC1), byte-compared remote experts (SW1), training lineage (VT1), unlearning-forgery
   resistance (UL1, failed its own bar (c)).
6. Training-speed and memory measurements against PyTorch-MPS and MLX at small sizes (T2b recheck, F1), and bfloat16 + fusion
   development numbers (DEVLOG, 2026-11-05), and the judged comparisons on real models: MP1a (GPT-2 small) and MP1b (Qwen2.5-0.5B LoRA),
   both PASS.
7. A body of negative results at small scale (Gate 1, C7, P1/X1, T3a–c, LP1, ST1, F2, DL1, VC4, KD1), each against a bar set in advance.

## Sections

1. **Introduction.** Why a Mac with large unified memory; why exactness is the property everything else here rests on; what was and
   was not shown; the pre-registration discipline.
2. **Method: how the tests were run.** Freezing bars (timestamps, amendments below the block), controls and audits, the one machine,
   the other large process and when it was paused, medians of 3, seeds, swap guards and stop rules, voided runs. AI-assisted development
   and its consequence for review (shared misreadings; R2g's stated limit).
3. **System.** C++ core, Python front end, KIR; CPU backend (Accelerate, NEON and SME kernels); Metal backend (MPS GEMM, own kernels, the
   asynchronous stream, per-storage waits, the block cache); dtypes and the low-precision rule (an op is the float32 op rounded once);
   fixed-order and batch-invariant modes; `WeightStream` for SSD-resident experts; hyperzip.
4. **Exactness.** Fixed-order kernels; VC1 bar A (and the Accelerate-equals-fixed observation on this M4 Pro); VC2; BI1; R1a; Stage 2;
   store equivalence. What is not exact: GPU vs CPU steps; fused attention vs separate ops; macOS maths library across versions.
5. **Training speed and memory.** T1 → T1b → T2 → T2b → recheck; F1; E1/E1b; bfloat16 and compiler steps 1–4; MP1a and MP1b.
   Negative: F2, ST1, LP1.
6. **A 1 T model on a laptop.** R2a, R2c, R2g (correctness on trained weights, the float64 references, greedy near-ties); R2b (layout);
   R2d–R2f (cost model and drives); R2 (accuracy met, speed missed); R2h–R2j and PX1 (why it cannot go faster here); FT1 (fine-tune).
7. **Checking work by replay.** VC3, VR1, PS1, PC1, SW1, VT1, UL1, EA1, TZ1, Q1, with costs.
8. **Knowledge files and distillation packs** (possibly a separate paper or an appendix). P3-lite, HZ1b, C1, D2–D5, KD1, L1, and the
   failures around them.
9. **Negative results.** Gate 1, C7, P1/X1, G1, R1, HZ2–HZ4, T3a–c, D1, D4–D8, DL1, VC4, ST1, LP1, F2, W1, R2i, R2j.
10. **Related work.** From [`../prior_art.md`](../prior_art.md): exact training (RepOps/Open-1B, Verde, RepDL, Srivastava et al.),
    batch invariance (Thinking Machines, vLLM), reproducible quantization (ggufpacker, llama.cpp PR #25353), verifiable inference (opML,
    VeriLLM, TOPLOC, DiFR), unlearning verification (Thudi et al., Zhang et al.), fused attention (FlashAttention-2, metal-flash-attention),
    SSD-resident MoE (SGLang, MoE-Infinity, llama.cpp), distributed training (DiLoCo, INTELLECT-1, BTM, DiPaCo, Petals, Psyche).
11. **Threats to validity** (below).
12. **Conclusion and next tests.**

Appendices: A, the full test ledger (RESULTS.md's table); B, corrections and voided runs ([`../failures_and_corrections.md`](../failures_and_corrections.md));
C, data and scripts ([`../data_index.md`](../data_index.md)).

## Claims and the evidence for each

| Claim (as it may be written) | Evidence | Caveat to print beside it |
|---|---|---|
| Training in fixed-order mode gives identical weights and optimizer state at all 65 states across 1 and 12 threads and across SME and NEON kernels, on one M4 Pro | VC1 bar A (`vc/vc1/bar_a.json`) | One Mac. Bar B pending. exp/log/tanh/erf come from the system library |
| Fixed-order mode costs 1.11× a normal CPU step on SME (1.99× on NEON) | VC2 | One model (6.9 M), one machine; round-to-round 0.94–1.16 |
| On this M4 Pro, Accelerate's products in this training equal the fixed chain | VC1 bar A (reported) | Not promised by Apple; differs on 436 small product shapes in a sweep |
| Batch-invariant mode gives a token the same bits alone or batched, on Qwen3-30B and Kimi K2 | BI1 | CPU path only; default mode is not batch-invariant |
| KansaiML trains a 3 M / 17 M GPT 1.30× / 1.08× faster than PyTorch-MPS on an idle GPU | T2b recheck | Two small configs; absolute times vary across sessions |
| KansaiML's GPU step was 1.71× / 1.45× faster than MLX's (no `mx.compile`) | F1 | ±20 % spread; MLX uncompiled; superseded by MP1a/MP1b, where compiled MLX is 9–14 % faster |
| On GPT-2 small and Qwen2.5-0.5B LoRA, KansaiML ran at 0.91× / 0.87× compiled MLX's speed and 1.36× / 1.23× PyTorch-MPS's, in 0.60× / 0.45× MLX's memory, with equal validation losses | MP1a, MP1b | One machine; PyTorch's memory a lower bound; frameworks count memory differently |
| bfloat16 with fused kernels: a 256-token step 57.4–57.7 ms against float32's 70.1 ms, at 0.42× peak memory; 1.48× faster at 0.19× memory at 2,048 tokens | DEVLOG compiler step 4 | Development numbers, one model shape, no bar; MP1a is the judged test |
| Kimi K2 (1.026 T, 2-bit) runs on a 24 GB laptop from an external SSD and matches llama.cpp (KL 0.00131) and a float64 model (KL 0.00163, same top token at 48/48; exact mode 3.2 × 10⁻¹²) | R2 | Decode about 0.08 tokens/s; speed bar failed by 37 %; llama.cpp is as fast; 2-bit file, not K2's original weights |
| Decode speed is set by bytes per token over the drive's ~0.62 GB/s; read scheduling and a bigger cache did not help here | R2h, R2i, R2j, PX1 | One drive, one Mac; macOS page-cache behaviour |
| A LoRA fine-tune of Kimi K2 on this laptop lowered test loss 8.0 % and replayed bit for bit | FT1 | One adapted layer; 16,384 training tokens; domain adaptation, not new facts; first attempt void |
| A referee caught 40/40 injected training cheats at their own step with 7 hash requests a side and one replayed step | VC3 | One Mac played both sides; small model; cheats injected by the authors |
| A 1.2 MB receipt lets a referee check any step of K2's answer in under a second and pin a dispute to one expert | VR1 | One Mac; cheats injected; opML is close prior art |
| A sampled K2 answer can be checked as the draw a public rule gives for that prompt | PS1 | Prompt shopping not covered; one Mac |
| Experts on untrusted servers give one machine's bits unless two servers collude | SW1 | Colluders' first lies get through; one Mac, so nothing about speed |
| Training steps addressed by content were shared (half the work), checked, bisected and undone | VT1 | Small model; a store controller can forge a consistent chain |
| Exact replay rejected every forged unlearning segment; a tolerance verifier accepted 9–72 % of faint forgeries | UL1 | The test FAILED its bar (c); one small model, one forget set |
| Kansai's Q4_K quantizer gave one file across four arms equal to llama.cpp's x86 output on every block of a 30 B model | Q1 | Prior art (ggufpacker, PR #25353); Rosetta 2, not a native x86 CPU |
| Count memory written without gradients lowered held-out loss 8.49 % (control 0.00 %); a 46.8 MB knowledge file kept 85.1 % of it on an untouched test split | P3-lite run 4, HZ1b | Known effect (infini-gram); one corpus; same-domain evaluation; 0.8 M core |
| Methods for training across machines failed at this scale | DL1, VC4 | 6.9 M parameters; simulated machines; settings untuned |

## Threats to validity

- **One machine.** Every result is from one M4 Pro, one macOS version (15.6), one GPU. Exactness across machines (VC1 bar B) is untested.
  Timings and page-cache behaviour may differ on other Macs.
- **A shared machine.** The other large process (about 11 GB) ran beside most tests and used the GPU in bursts during T2b. Later tests
  paused it and ran idle checks, whose own reading was flawed (E1b). Swap guards stopped several runs.
- **Small trained models.** Trained models are 0.8 M–105 M parameters; most research cores are 0.8–7 M. Many negative results (Muon,
  growth, DiLoCo, modules, memory layers) are about this scale and may not hold larger, where the literature reports gains.
- **Quantized, pre-trained large models.** The 30 B–1 T models are 2-bit (or Q6_K) files; their behaviour is that of the files, not of the
  original weights (EA1 says so). Greedy agreement fails at near-ties, which is why it is reported, not judged, after R2c.
- **References written by the same team.** The float64 reference models were written from the same reading of llama.cpp's graph as the
  code under test; a shared misreading would only show against llama.cpp (R2g). The AI assistant wrote both code and references.
- **Bars set by the same team.** Some were too strict (UL1 bar (c), R2b part (a)) or unreachable (C7, S1, E1). Verdicts were kept; a reader
  should read each bar with its stated problem.
- **Few runs per arm.** Several speed tests ran one arm once in a fixed order (R2i, R2j); others are medians of 3 with ±20 % spread (F1).
  Absolute GPU times differ between sessions.
- **Post-hoc diagnostics.** Many explanations (why R2's step spiked, why PX1 slowed, why DiLoCo failed) are untested guesses, marked so in
  the sources. Diagnostics written after a verdict are not judged.
- **Same-domain evaluation.** Knowledge-file and count-memory gains are measured on Wikipedia text with Wikipedia memory.
- **Under-tuned baselines.** Cores before T3a used a learning rate 4.7 % worse than the best at S; C1 re-measured one gain on retuned cores.
- **Measurement definitions.** Frameworks count memory differently (MP1a); PyTorch's MPS memory is a lower bound. "S" and "M" name
  different models in different tests.
- **Prior-art searches were limited.** A few searches and papers per test, not a survey. Several earlier statements were corrected after
  more searching (Q1, VC3, VR1).
- **Non-exact paths remain.** The GPU's training step differs from the CPU's; fused attention is deterministic but not the separate ops'
  bits; the system maths library is not fixed across macOS versions.

## Evidence still needed (TODO)

### MP1: KansaiML against MLX and PyTorch-MPS: done, both PASS
- **MP1a** (GPT-2 small, 124 M, from scratch, bf16, 300 steps, seeds 1–3; frozen 2026-11-05 22:35 CET): **PASS.**

  | Arm | Step time | Peak live memory | Validation loss |
  |---|---|---|---|
  | KansaiML (bf16, float32 master) | 0.813 s | **4.28 GB** | 6.4892 |
  | MLX 0.29.3 (bf16, `mx.compile`) | **0.742 s** | 7.10 GB | 6.5217 (6.5242 with bias correction, addendum) |
  | PyTorch 2.8.0 MPS (autocast bf16) | 1.109 s | ≥ 9.18 GB | **6.4887** |

- **MP1b** (Qwen2.5-0.5B, LoRA rank 8 on all 168 projections, 200 steps, seeds 1–3; frozen 2026-11-05 23:41 CET): **PASS.**

  | Arm | Step time | Peak live memory | Validation loss after (before: 2.830 in all three) |
  |---|---|---|---|
  | KansaiML (`kansai.hf`, bf16 base, bf16 adapters + float32 master) | 1.210 s | **4.49 GB** | **2.5898** |
  | MLX 0.29.3 + mlx-lm 0.29.1 (compiled, fp32 adapters) | **1.047 s** | 10.04 GB | 2.5903 |
  | PyTorch 2.8.0 MPS + transformers + peft (fp32 adapters) | 1.485 s | ≥ 9.22 GB | 2.5909 |

- Print beside them: one machine; PyTorch's memory is a sampled lower bound; frameworks count memory differently; the losses are equal,
  not better; MLX is 9–14 % faster per step (the profile points at Kansai's rank-8 products and the adapters' gradient scaling).
- **MP1c** (a model only KansaiML fits): not yet frozen. FT1 (Kimi K2 LoRA on this Mac) already shows the capability; MP1c would add the
  comparison that MLX and PyTorch cannot run it here. *[Pending.]*

### Cross-Mac replication (VC1 bar B)
- Status: pending. The owner has no second Mac. Plan: GitHub's free Apple-silicon runner (`macos-15`, a virtual M1 with 3 cores, 7 GB and no SME)
  running `vc1b_kit.tar.gz` through `.github/workflows/vc1b.yml`, comparing every state's hash with this Mac's reference (`vc/vc1b_ref/`).
  Needs the owner to push and start the workflow.
- Prediction (not a bar): fixed matches across the two Macs; cpu (Accelerate) and gpu (MPS) may not. Note for the paper: the runner is virtualized
  and has no SME, so fixed mode there runs the NEON kernel; a pass compares two kernels and two chips at once.
- *[Result pending: per mode, identical at 65/65 states or not; both machines' chip and macOS version.]*
- Everything in section 7 of the outline (receipts, proofs, swarms, lineage) holds across machines only where bar B holds.

### Crowd training proof
- Two halves. **Quality:** does training across machines match one machine? DL1 (DiLoCo every 100 steps: +27.2 %) and VC4 (independent
  modules: +5.1 % and +18.4 %) both failed at 6.9 M parameters. **Trust:** can untrusted machines' work be checked and combined exactly?
- **CR1** (frozen 2026-11-05 23:52 CET) tests the second half: 4 GitHub M1 runners each train a quarter of a round in VC1's exact mode, one
  of them lazy; checks drawn after all claims are published; a fifth runner replays them and combines. Local bars **L1 and L2 PASS**: the
  lazy worker failed all 4 checks, and workers on the NEON kernel gave SME's bits at every step and the same outcome (`1137ef31…`).
  *[Runner result pending: the owner's push. PASS if the runners' outcome hash equals the M4 Pro's with workers 0–2 accepted.]*
- Prior art to cite beside it: Verde with RepOps (Gensyn, 2025) does refereed delegation with bitwise reproducibility on GPUs.
- Still planned, not frozen: DL2 (DiLoCo between real machines), DL3 (one dishonest machine in ten), O0, Odysseus 0.1, FT2.

### Smaller gaps worth closing before submission
- Re-run the prior-art searches for every "not found" claim in `../prior_art.md`, section 14.
- Resolve the inconsistencies listed at the end of `../findings.md`.
- Decide on one K2 parameter count (1.026 T mapped, 1.0264 T in the file, 1.04 T published) and one definition of each config name.

## Figures and tables to make (from existing data only)

1. The test ledger as a figure: 111 tests by theme and verdict.
2. GPU step time over the project: T2 (0.507 s) → T2b → recheck (0.107 s) for config S, with PyTorch-MPS beside it.
3. bfloat16 + fusion: step time and peak memory against sequence length (compiler steps 1–4, from DEVLOG).
4. K2's token time broken down: compute, reads, the rest of the step (R2, R2h, R2i).
5. Expert-cache hit rate against slots (R2d reuse table; R2h replay).
6. Cost of checking: step check, expert check, settle times, receipt sizes (VR1, PS1, PC1, SW1).
7. UL1: forgery influence against the tolerance verifier's acceptance.
8. The distillation fidelity law (D3b/D3c points and the fitted curve).
