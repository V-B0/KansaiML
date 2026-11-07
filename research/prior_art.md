# Prior art

Related work that the sources cite or found, and how KansaiML's work relates to each. The sources are KANSAI_PROTOCOL.md
(its "Prior art" lines per test, section 4.1 and the Sources list), DEVLOG.md, RESULTS.md and the project's notes on prior-art
searches.

**The project's rule.** Never claim "first". For each result, say what is an independent re-implementation of published work,
and what was *not found* in the searches made. "Not found" is not "new": the searches were a few web searches and a few papers
read, not a survey. Each "not found" below should be re-searched before a paper says anything about it.

**Reading the "Relation" column.**
- *Re-done:* the idea and its result are published; KansaiML implemented it independently, usually on Apple silicon.
- *Narrower difference:* the idea is published; what KansaiML adds is a specific measured property (hardware, scale, exactness, cost).
- *Not found:* no source was found doing this specific thing in the searches made; a candidate, not a claim.

## Contents

1. [Exact and reproducible training](#1-exact-and-reproducible-training)
2. [Batch invariance and deterministic inference](#2-batch-invariance-and-deterministic-inference)
3. [Reproducible quantization](#3-reproducible-quantization)
4. [Verifiable inference and training](#4-verifiable-inference-and-training)
5. [Unlearning and data attribution](#5-unlearning-and-data-attribution)
6. [Kernels, low precision and fusion](#6-kernels-low-precision-and-fusion)
7. [Large mixture-of-experts models on consumer hardware](#7-large-mixture-of-experts-models-on-consumer-hardware)
8. [Training across machines](#8-training-across-machines)
9. [Memory layers, n-gram memory, retrieval](#9-memory-layers-n-gram-memory-retrieval)
10. [Compression with language models](#10-compression-with-language-models)
11. [Distillation](#11-distillation)
12. [Training methods tested at small scale](#12-training-methods-tested-at-small-scale)
13. [Out-of-core training and fine-tuning](#13-out-of-core-training-and-fine-tuning)
14. [Summary: what may be new, stated carefully](#14-summary-what-may-be-new-stated-carefully)

---

## 1. Exact and reproducible training

| Work | What it did (as the sources describe it) | KansaiML tests | Relation |
|---|---|---|---|
| Gensyn, Open-1B (arXiv 2609.17380, Sep 2026), with RepOps | A 1.61 B model on 400 B tokens on 48 H100s, trained with reproducible operators: fixed reduction order, unfused multiply-add, subnormals flushed to zero, int8 QAT. 5–7× slower than stock PyTorch (12.2× in bf16 on one node). The paper calls RepOps proprietary and claims NVIDIA/x86/ARM/Apple-Metal bit identity, but reports no match across hardware types. | Fixed-order kernels, VC1, VC2 | Narrower difference. Exact training is not new. Kansai's differences, as measured: a fused fma chain with subnormals kept; 1.11× a normal step on Apple's SME unit (VC2); identity measured across NEON and SME kernels and thread counts on one M4 Pro; open code. Identity across two different Macs is not yet shown (VC1 bar B). VC2's note compares costs only loosely: different hardware and baselines. |
| Gensyn, Verde (Arun et al., arXiv 2502.19405, Feb 2025) | A refereed-delegation dispute protocol for ML work on untrusted GPUs, on bitwise-reproducible operators (RepOps); about 60 % extra cost for Llama-3.1-1B on an A100. | VC3, VC2 | Re-done (the method), on Macs. VC2's 1.6× bar was set at Verde's reported cost. |
| Srivastava, Arora and Boneh, "Optimistic Verifiable Training by Controlling Hardware Nondeterminism" (arXiv 2403.09603, 2024) | Exact FP32 training replicated across GPU types (ResNet-50, GPT-2, full training and fine-tuning), and a binary-search dispute game to find the first diverging step. | VC3 | Re-done. VC3's bisection follows the same idea; this paper was found after VC3 ran and credited on 2026-11-05. |
| Microsoft RepDL (arXiv 2510.09180, Oct 2025) | A research library for bit-reproducible ops across CPU and GPU. Not read in detail. | Fixed-order kernels | Prior art for the goal; not compared in detail. |
| det-train | Bit-identical training at any parallelism. | VC1, VT1 | Prior art for the property. |
| DETrain (CAIN 2022) | Deterministic replay of interrupted training. | VT1, FT1 resume | Prior art. |
| A patent on bit-identical restarts from step-indexed batches | (Named in VT1's prior art, not identified further.) | VT1 | Prior art. |
| Akka's trainer | Branching a run from a committed snapshot. | VT1 | Prior art for branching. |
| A small trace-and-replay runtime | Bisecting to the first step where two runs diverge. | VT1, VC3 | Prior art for bisection. |
| Proof-of-Learning (Jia et al., 2021) | Checkpoint transcripts replayed to verify training. | UL1, "considered and not planned" | Prior art; UL1's verifiers use its checkpoint-interval structure. |
| Nous Research, Psyche | Trained Hermes 4.3 across 24 machines over the internet. | Track VC, Track O | Prior art for internet-scale training. |

## 2. Batch invariance and deterministic inference

| Work | What it did | KansaiML tests | Relation |
|---|---|---|---|
| Thinking Machines' batch-invariant ops; vLLM's and SGLang's deterministic modes | Batch-invariant kernels on CUDA, so a token's result doesn't depend on its batch. | BI1, BI2 (planned) | Re-done on Apple silicon's CPU. RESULTS and the protocol say "not new as an idea (CUDA has it)". Not found for MLX or Apple Silicon (blogs and a 2026 survey list it as missing there). |
| vLLM with TorchTitan (Nov 2025; Qwen3 1.7B, about 2.4× slower); a later vLLM post (Oct 2026); a NeurIPS 2026 MoE paper (2.5 % generation cost) | Reinforcement learning whose sampler and trainer give the same bits. | "Considered and not planned" | Done; not pursued. Kansai's only angle would be Apple hardware or a laptop. |
| MLX issue #3568 | `mx.random.normal` gives different float32 output on M1 Max against M3 Ultra/M5 with the same software. | VC1 bar B, RA1 (planned) | Evidence that Apple chips can differ; motivates bar B. No published table of how Macs round was found. |
| llama.cpp | The reference engine for every GGUF comparison (R2a–R2g, R2). | R2a–R2g, R2 | Used as the reference, not compared for exactness; Kansai's exact mode is checked against independent float64 models instead. |

## 3. Reproducible quantization

| Work | What it did | KansaiML tests | Relation |
|---|---|---|---|
| ggufpacker (Adam Danielsson, PyPI, first release 2026-07-06) | Re-derives a published GGUF from its F16 source with llama-quantize, compares bytes, writes in-toto attestations only on a match; importance-matrix quants included; old quants built with contraction on can't be attested. | Q1 | Re-done. Reproducible GGUF quantization is prior art. RESULTS carries a correction for having called it undone. |
| llama.cpp PR #25353 (same author, opened 2026-07-06, open when checked) | Builds `ggml-quants.c` with `-ffp-contract=off`; reports identical K-quants on x86_64/gcc, arm64/clang and MSVC. | Q1 | The cause and the same fix were published first. Q1's own contribution: an independent port that matches llama.cpp's x86 output, from an unpatched arm64 Mac, measured on every block of a whole 30 B model (119,216,128 Q4_K blocks), plus the measured 0.39 % difference between llama.cpp's own arm64 and x86 builds. |
| Unsloth dynamic quantizations (UD-Q2_K_XL) | The 2-bit files used for Qwen3-30B-A3B, GLM-4.7-Flash and Kimi K2. | R2a, R2g, R2 | Inputs, not compared. |

## 4. Verifiable inference and training

| Work | What it did | KansaiML tests | Relation |
|---|---|---|---|
| opML (Conway et al., arXiv 2401.17555, 2024) | Settles disputes over an ML model's output by bisection, first over the computation graph and then to one instruction in a fraud-proof VM, with fixed-point and software floats for determinism. | VR1 | Close prior art, credited 2026-11-05. VR1's narrower difference: exact native arithmetic, a dispute narrowed to one expert of a 1 T mixture-of-experts model, on a laptop. |
| VeriLLM (arXiv 2509.24257) | Merkle-committed hidden states, VRF-chosen audits, about 1 % cost; reruns the prompt. | VR1, PS1, SW1 | Prior art for committed inference and sampled audits. |
| TOPLOC; DiFR / Token-DiFR (arXiv 2511.20621) | Statistical checks of inference that tolerate noise; Token-DiFR verifies tokens against a seed-matched reference. | VR1, PS1 | Prior art; they tolerate noise where Kansai compares bytes. |
| Zero-knowledge inference proofs | Bind inference to commitments, at great cost. | PS1 | Prior art (cost differs by orders of magnitude). |
| Petals | Volunteer inference and adapter fine-tuning across peers; its documentation says it doesn't guarantee correct outputs by default and suggests sending tensors to two peers to compare. | SW1, FT2 (planned) | SW1 implements the two-peer comparison byte for byte with exact recomputation on mismatch. Not found: a system that settles a mismatch by recomputing the expert exactly. |
| vLLM prefix caches | Shared within a trust group. | PC1 | Not found: a prompt cache shared between strangers on the strength of determinism. |
| AFTUNE (arXiv 2603.07466) | Audits cloud fine-tuning by spot-check recomputation, with TEEs. | FT1, FT2 (planned), "considered and not planned" | "Proof of fine-tune" is not new as an idea. |
| exo; Mac Studio expert splitting; RAM pooled across Macs; single-Mac SSD streaming | Found in one round of searches for PX1 (exo was not checked). | PX1 | Not found: per-machine SSD streaming with output identical to one machine's, or bit-exact checks of each machine's work. |

## 5. Unlearning and data attribution

| Work | What it did | KansaiML tests | Relation |
|---|---|---|---|
| Thudi et al., proof of unlearning | Replay-based verification with a tolerance. | UL1 | UL1's tolerance verifier follows this design. |
| Zhang et al., "Verification of Machine Unlearning is Fragile" (ICML 2024, arXiv 2408.00929) | Forges such proofs by picking batches that skip the deleted data, inside the tolerance. | UL1, UL2 (planned) | UL1's forgery is a simple mix "after" this paper, not its batch-search attack, which a fixed schedule rules out. |
| zkUnlearner (arXiv 2509.07290) | Unlearning proofs with zero-knowledge proofs; expensive. | UL1 | Prior art, different cost. |
| SISA (Bourtoule et al., 2021) | Sharded retraining for exact unlearning. | UL2 (planned) | Prior art. |
| Leave-one-out retraining as ground truth for attribution | Standard, with deterministic training used. | VC7 (planned) | Not to be pitched as new (the project's own note). |
| — | — | UL1 | Not found (searched 2026-11-04): bit-exact replay plus a batch schedule fixed by (seed, step, dataset commitment) as the defence. A candidate; UL1 itself failed its bar (c). |

## 6. Kernels, low precision and fusion

| Work | What it did | KansaiML tests | Relation |
|---|---|---|---|
| FlashAttention-2 (Dao, 2023) | Fused attention with online softmax; the forward/backward structure followed. | Compiler step 2 | Re-done. |
| Philip Turner's metal-flash-attention (2024; used by Draw Things) | Fused attention forward and backward on Apple GPUs; splits backward into a dQ kernel and a dK/dV kernel (7 products instead of 5) because Apple GPUs lack native float32 atomics. | Compiler step 2 | Re-done, with the same design. Must be cited; no novelty claimed for fused attention. |
| mps-flash-attn (PyPI) | A wrapper offering training gradients on MPS. | Compiler step 2 | Prior art (from the project's notes). |
| DeepSeek-V3 recipes | bfloat16 Adam moments; expert selection bias with γ 0.001 and scale 2.5. | bf16 training (`moments=bfloat16`), MX1 | Re-used. |
| Megatron | Softmax backward from the saved, rounded output. | bf16 training | Re-used. |
| BLIS-style packing | Packing and register tiling for GEMM. | NEON fixed-order kernel | Re-used. |
| Strassen's algorithm | Fast matrix multiplication. | ST1 | Tested and lost on this hardware. |
| MLX (0.29.3), PyTorch-MPS (2.8.0) | The frameworks a Mac user would choose. | F1, F2, MP1a | Compared. F1 ran MLX without `mx.compile`; MP1a uses it. |
| Apple Accelerate, MPS | The vendor libraries Kansai calls in its normal modes. | VC1, compiler step 1 | Measured: on this M4 Pro, Accelerate's products in MX1's training equal the fixed chain; MPS can't take bfloat16 inputs. Apple doesn't document how its matrix units round. |

## 7. Large mixture-of-experts models on consumer hardware

| Work | What it did | KansaiML tests | Relation |
|---|---|---|---|
| llama.cpp (mmap) | Runs GGUF models by mapping files; the reference for R2. | R2 | llama.cpp ran K2 here at about Kansai's speed (0.077–0.081 tokens/s): no speed lead. |
| SGLang SSD Expert Pack (Aug 2026) | A 284 B MoE at about 1.9 tokens/s and a Q2 Kimi-K3 at about 0.29 tokens/s on a 32 GB PC with a 2 TB NVMe (one report). | R2 | Prior art: SSD-resident experts on consumer hardware are published. |
| MoE-Infinity | Expert caching. | R2e, R2j | Re-used idea. |
| A blog report | K2 at about 0.005 tokens/s on a 128 GB M4 Max. | R2, FT1 | Context only. |
| Kimi K2 (arXiv 2507.20534); DeepSeek-V3's modeling code | The model and its published code (which has no training path: the router asserts `not self.training`). | R2, FT1 | Read against Kansai's implementation; one mismatch found (YaRN betas). |
| slowllama | LoRA fine-tuning of Llama-2-era models from SSD on Macs. | FT1 | Prior art for SSD-offload LoRA on Macs. Not found: a fine-tune of Kimi K2 on one Mac, or of a 1 T model replayable bit for bit. FT1 is "not new as a method (LoRA, frozen-feature caching)". |

## 8. Training across machines

| Work | What it did | KansaiML tests | Relation |
|---|---|---|---|
| DiLoCo (Douillard et al., 2023) | Workers training alone with rare outer Nesterov steps; reported to match synchronous training from 60 M to 400 M parameters with about 500× less communication. | DL1 | Re-done at 6.9 M parameters; failed (27.2 % above one machine). The paper's sizes are far larger. |
| INTELLECT-1 | A 10 B model on 1 T tokens across up to 14 nodes on three continents, with DiLoCo; downstream scores lagged in a later study. | DL1, R6 | Prior art. |
| Branch-Train-Merge (Li et al., 2022); DiPaCo (Douillard et al., 2024) | Modules trained apart and combined; BTM reports gains at 125 M–1.3 B with real domain labels. | VC4 | Re-done at 6.9 M with tf-idf clusters; failed. Untested at sizes where one model runs out of room. |
| BOINC; Folding@home | Volunteer computing; resource controls; an exaFLOP in 2020. | Collab 2, Track VC | Prior art for volunteer computing. |
| SILO (Min et al., 2023); memory layers (Berges et al., 2024) | Facts in a separate store beside a small model. | Track VC idea 3 | Prior art for deletable knowledge. |

## 9. Memory layers, n-gram memory, retrieval

| Work | What it did | KansaiML tests | Relation |
|---|---|---|---|
| Infini-gram (Liu et al.) | Unbounded n-gram models by suffix array over up to 5 trillion tokens; complements neural LMs. | P3-lite, HZ1b | Re-done: P3-lite "is not a new result"; it measures the size of a known effect here. |
| Engram (DeepSeek and Peking University, arXiv 2601.07372, Jan 2026) | Hashed n-gram lookup as a second sparsity axis; 27 B. | P3-lite, the slot store | Prior art for hashed n-gram memory. |
| Memory Layers at Scale (Berges et al., ICML 2025) | Up to 128 B memory parameters; beats dense models with over 2× compute. | P1-lite, X1 | The small-scale learned layer failed here; this says nothing about the paper's scale. |
| PEER (He, 2024) | Over a million product-key experts. | P1-lite | Prior art for product-key memory. |
| Recommender systems: Baidu AIBox (~10 TB on SSD), NVIDIA HugeCTR, Persia (100 trillion parameters) | Huge sparse tables on SSD. | Slot store | Prior art: trillion-scale sparse tables exist. The protocol's own claim is a combination: a commodity-machine reference implementation with bit-reproducible lazy seeds, exact resume, snapshots, a safe container and pre-registered tests. |
| N-gram Is Back (arXiv 2210.14431) | Combines an n-gram model with a neural one in log space; reports the probability-space mixture is worse than the neural model alone. | T3b, T3b′ | T3b implemented the variant the paper argues against (a recorded design error); T3b′ re-did the paper's method and found no gain over mixing afterwards here. |
| Rho-1 | Selective token training against a reference model. | R1 (October) | Re-done with the count memory as reference; harmful here. |
| Marion et al. 2023; Ankner et al. 2024 | Perplexity-based data pruning (~1 % gain); a small reference model helping a 3 B model. | C7 | Re-done on curated WikiText-103; no gain; the frozen bar was far above the literature. |
| SeedLM; random features; feature hashing | Weights as seeds plus coefficients; random-feature capacity. | S1 (shelved) | Related; the S1 test itself was not found in searches, and was never run. |
| Retrieval-augmented generation (the "trillion-token datastore" line, MassiveDS) | A smaller model plus a datastore beats a larger model on knowledge tasks. | L1 | Prior art; L1 is an easy lookup test, not a contribution to retrieval methods. |

## 10. Compression with language models

| Work | What it did | KansaiML tests | Relation |
|---|---|---|---|
| ts_zip; LLMZip; Delétang et al., "Language Modeling Is Compression" (ICLR 2024) | Coding text (and other data) with a language model's probabilities. | C2, TZ1 | Re-done: "Not new as compression". What Kansai adds is the exactness decoding needs, shown in another process on one machine (not across machines). |
| Witten, Neal and Cleary's arithmetic coder | The 32-bit integer coder used. | TZ1 | Re-used. |

## 11. Distillation

| Work | What it did | KansaiML tests | Relation |
|---|---|---|---|
| Distillation Scaling Laws (Busbridge et al., ICML 2025) | Distillation beats ordinary training when the teacher exists and the student's compute is limited. | D1–D6, KD1 | The project's premise for packs; measured at 1.85 M students. |
| Cho & Hariharan 2019; Mirzadeh et al. 2020 (teacher assistants) | Past some gap a bigger teacher stops helping; a teacher assistant can bridge it. | D5, D6 | Re-done: the capacity gap appeared (D5-L); the assistant did not help (D6). |
| Product quantization, PCA | Standard compression of vectors. | D3a | Used to compress hidden states. |

## 12. Training methods tested at small scale

| Work | What it did | KansaiML tests | Relation |
|---|---|---|---|
| Muon (arXiv 2502.16982; modded-nanogpt's Newton–Schulz); Wen et al. 2025, "Fantastic Pretraining Optimizers" | ~1.4× at 0.1 B parameters, shrinking to ~1.1× at 1.2 B (Wen et al.). | T3a | Re-done at 3–17 M against a swept AdamW; lost in every pair. |
| Gstack | Model growth: 54.6 % speed-up at 7 B. | T3c | Re-done at 2–7 M; failed. |
| TEAL; ProSparse; TurboSparse (secondary summary) | 40–50 % training-free activation sparsity; ~89–90 % trained sparsity. | Gate 1(b), Gate 1(a) | Gate 1(b) did not reproduce TEAL's "40–50 % nearly free" on these models and texts (causes untested). |
| DeepSeek-V3 MoE recipe | Shared expert, selection bias. | MX1 | Re-used at small scale. |

## 13. Out-of-core training and fine-tuning

| Work | What it did | KansaiML tests | Relation |
|---|---|---|---|
| ZeRO-Infinity; LoHan/Fuyou (fine-tuned a 175 B model on one RTX 4090) | Weights and optimizer state streamed from SSD, overlapped with compute. | R1a | Re-done on a small model; exactness shown, R1's ≥ 2× RAM case untested. |
| LoRA (Hu et al.) | Low-rank adapters. | FT1 | Re-used. |
| Speculative decoding (Leviathan et al.; Chen et al.); prompt lookup | Draft-then-verify decoding. | SP1 (planned) | Not new; the planned claim is bit-identical output on a 1 T MoE on one laptop. |

---

## 14. Summary: what may be new, stated carefully

Everything below is "not found in the searches made", with the date of the search where the sources give it. None of it should be
written as "first" or "novel". A paper should say "we did not find prior work that …" and cite the search scope.

| Candidate | Test | What exists nearby |
|---|---|---|
| Exactness *measured* across NEON and SME kernels and thread counts, with fused fma and subnormals kept, at 1.11× on Apple's matrix unit, in open code | VC1 bar A, VC2 | RepOps/Open-1B, Verde, RepDL, Srivastava et al. Across Macs not shown (bar B). |
| A receipt that narrows a dispute over a 1 T MoE answer to one expert, settled in under half a second on a laptop | VR1 | opML (bisection to one instruction), VeriLLM |
| Fixing the sampling randomness by a public rule (seed = hash of model id, settings, prompt) so a sampled answer can be checked as the rule's draw (searched 2026-11-05) | PS1 | VeriLLM's VRF audits, Token-DiFR, ZK proofs |
| A prompt cache shared between strangers by content address, on the strength of determinism | PC1 | vLLM prefix caches within a trust group |
| Byte comparison of expert outputs from two untrusted servers, with exact recomputation on mismatch (searched 2026-11-05) | SW1 | Petals' two-peer suggestion; VeriLLM; opML |
| Content-addressed training steps shared between runs and people, with a replay check before use (searched 2026-11-05) | VT1 | Akka branching, DETrain, det-train, a restart patent |
| Bit-exact replay with a fixed batch schedule as the defence against forged unlearning proofs (searched 2026-11-04) | UL1 | Thudi et al., Zhang et al., zkUnlearner. UL1 failed its own bar (c). |
| Batch invariance on Apple Silicon (searched 2026-11-05) | BI1 | CUDA batch-invariant kernels (Thinking Machines, vLLM, SGLang) |
| Per-machine SSD streaming of experts with output identical to one machine's | PX1 | Mac Studio expert splitting, RAM pooling, single-Mac SSD streaming; exo not checked |
| A public LoRA fine-tune of Kimi K2 on one Mac, replayable bit for bit | FT1 | slowllama (Llama-2-era), Petals adapters, AFTUNE |
| Exact single-expert knockouts for one token in a 1 T model on a laptop | EA1 | Expert ablations in smaller MoE models |
| A volunteer "rounding atlas" of Macs | RA1 (planned) | MLX issue #3568 |

Explicitly *not* candidates (the sources say so): exact training as such; reproducible GGUF quantization (Q1); refereed delegation (VC3);
batch invariance as an idea; fused attention on Apple GPUs; language-model compression (TZ1); count memories helping held-out text (P3-lite);
bitwise RL; proof of fine-tune; exact leave-one-out for attribution.
