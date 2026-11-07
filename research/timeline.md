# Timeline

Dated milestones, one line each, oldest first. Dates and times are as written in KANSAI_PROTOCOL.md (P) or DEVLOG.md;
times are local (CEST until 2026-10-25, CET after). Where a source gives no date, the line says how the date was inferred.

## Before the research period: the framework (undated)

The git history has 42 commits, all dated 2026-09-06; the DEVLOG's early sections carry no dates. In DEVLOG order:

- Milestone 0 and Phase 2: a CPU tensor engine with reverse-mode autograd (trained an MLP on XOR), and KIR, the graph IR.
- Phase 3: a Metal backend; elementwise batching, a tiled matmul, then parity through MPSMatrixMultiplication; zero-copy buffers.
- Phase 4 started: DeviceMesh and DTensor with all-reduce and all-gather within one machine.
- Core ops, NumPy broadcasting, Adam/AdamW, LayerNorm/BatchNorm, attention, embeddings, data loading, packaging and CI.
- An MNIST end-to-end benchmark; a tinyshakespeare training capstone; a permanent memory leak found by training.
- Gradient checkpointing, Conv1d/Conv2d, LR warm-up; serialization checked against every layer type.
- After the last commit (uncommitted, undated): more dtypes, packed 4/8-bit weights, a Llama-family runtime, a GGUF reader with native
  K-quant kernels (verified against llama.cpp: top-1 agreement 40/40, log-probability differences 0.0009 mean on a 14.8 B model, per P §0),
  batch-invariant K-quant kernels, exact speculative decoding.

## The pre-registered research period

### 2026-10-18
- The Kansai Protocol, draft v0, written (two tracks: the Protocol; the dense-1T research track).
- Gate 1(b), training-free activation sparsity on three real models: usable ceiling about 1.5×.
- 13:07 CEST: Gate 1(a) frozen. Stopped by the owner at 15:18: kill condition met (+11.2 % and +12.6 % at 90 %). Dense-1T track on hold.
- Section 8 (the Scaling Case) and section 9 (compression track) written; the data format named hyperzip (`.hzip`); the MVP defined.
- C6: hyperzip v0 built and passed (2,100 corrupted files refused). Stage 2: training from a `.hzip` bit-identical.
- C2 measured (a language model as a compressor). C3 measured (1.19 % duplicates).
- 16:26: C7 frozen; FAIL (selection by reference loss 1.04 % worse than random).
- Slot store built (12.8 MB for 60,000 slots in 10¹²); a memory layer on it trains bit-identically to a dense table.
- Literature verification pass (P §4.1): claims made from memory checked against sources.
- 16:38: P1-lite frozen; FAIL (+2.36 %, not monotone). L2-a: formal pass, exponent not identified.
- 20:09: P3-lite frozen. 20:17: S1 and L2 frozen.
- P3-lite runs 1 (INVALID: control fired), 2 and 3 (superseded: audit failed), 4 (PASS: +8.49 %, control 0.00 %).

### 2026-10-19
- 00:08: X1 frozen; FAIL; the learned memory layer's gain did not replicate; P1-lite claim withdrawn; S1 shelved.
- 07:42: Round 2 frozen (K1, V1, G1, H2, R1). Results the same day: K1 FAIL, V1 FAIL, G1 FAIL, H2 measured, R1 FAIL.

### 2026-10-20
- 17:51: HZ (knowledge files) frozen. HZ1 FAIL as frozen; an exploratory design meets the bar.
- 18:45: HZ1b frozen; PASS on the untouched test split (85.1 %).
- 19:09: HZ3 frozen. A knowledge-file loader bug found by re-reading code; numbers corrected, "rare contexts hurt" withdrawn.
- HZ3 FAIL (both bars). HZ2 FAIL (synthetic text hurts; rerun after the loader fix).
- 23:06: HZ4 frozen.

### 2026-10-21
- HZ4 FAIL (at a fixed size, 10× more general text is worse).
- The research ledger (RESULTS.md) created, with 25 tests.
- Section 12 added (efficient training, the ladder to a trillion). T1 frozen; FAIL (6.34×, 2.36×). T1b frozen; PARTIAL (1.37×, 1.26×).
- T3a and T3b frozen. T3b FAIL (a design error: probability space, not the paper's log space). T3b′ frozen; FAIL. T3a FAIL.
- T2 built (training ops on the Apple GPU, in place). T2 measured: FAIL (0.28×, 0.34× PyTorch-MPS).
- D1 frozen; FAIL. Combination round (C1, D1′, E1) frozen: C1 PASS, D1′ FAIL, E1 FAIL.
- D2 frozen: D2a PASS, D2b-hid8 PASS, D2b-tail8 FAIL.

### 2026-10-22
- A restart cleared the temporary folder holding every experiment's working files; everything rebuilt in `~/KansaiData` from the repository's
  scripts (inferred from DEVLOG "D3" and P's T2b note "since the restart of 2026-10-22"). D3 frozen.

### 2026-10-23
- D3a measured (16 pack formats). D3b FAIL (pq32 68 %, pq16 25 %); the fidelity law fitted. D4 frozen; FAIL (selection credited).
- D3c frozen; PASS for both formats, the law credited (hid4 89 %, pq64 90 %).
- T2b frozen before it was built; built; PASS (0.75× on S, 1.06× on M).

### 2026-10-24
- Found while preparing E1b: the other large process had used the GPU in bursts during T2b.
- E1b frozen (E1's bar replaced before running); PARTIAL (1.16× M, 1.06× S). T2b recheck on an idle GPU: 1.30× and 1.08× PyTorch-MPS.
- D5 frozen; D5-M PASS, D5-L FAIL. D5 diagnostic measured (student capacity is the limit). D6 frozen; FAIL.

### 2026-10-30
- D7 frozen; FAIL. D8 frozen; FAIL. T3c frozen.
- R2a frozen; FAIL on greedy agreement only (Qwen3-30B-A3B at 2 bits runs at about 3 tokens/s in 0.25 GB).

### 2026-10-31
- T3c FAIL.
- R2b frozen; FAIL on all three parts; K2-Instruct's real layout maps (1.026 T parameters in 1.2 s at 0.76 GB).
- R2c frozen; FAIL on greedy only (exact mode KL 4.2 × 10⁻¹² on trained V2-Lite weights). Greedy agreement demoted to "reported" for R2.
- R2d frozen; FAIL (both predictions missed). R2e frozen; FAIL by 2 points.
- R2f frozen; run INVALID (the external SSD's USB connection kept resetting).
- R1a frozen; PASS (out-of-core training bit-identical).

### 2026-11-02
- New 10 Gb/s cable: no resets. R2f rerun unchanged: PASS; the cost model frozen for R2.

### 2026-11-03 (times from P; DEVLOG engineering sections dated by their position between R2g and Track VC)
- W1 frozen; FAIL. Reading K2's published code finds one mismatch (YaRN betas); added to R2 as reported, not judged.
- L1 frozen; script verdict FAIL from a measurement bug, recorded as PASS after a logged correction (98/100 against 36/100).
- F1, F2, ST1 frozen. F1 PASS (1.71× and 1.45× faster than MLX); F2 FAIL; ST1 FAIL.
- R2g frozen; PASS after two fixes to the float64 reference's reader.
- MX1 frozen (renamed from X1); finished 23:22: PARTIAL. LP1 frozen (renamed from P1). ST1 renamed from S1. DL1 frozen. KD1 frozen.
- Collab 1 (membership), Collab 2 (resource limits, DiLoCo outer step), Collab 3 (joining over TLS, the `kansai` command line), J1 (labelling
  jobs), Linux build, Install, App, Models, Security 1 and 2: built and tested (DEVLOG, no times given).
- Security 3, Security 4, Odysseus plan and privacy by design, Security 5 (DEVLOG, no times given).
- 22:20 CET: Track VC planned; VC1–VC4 frozen. 22:24: VC3 PASS (40 of 40 cheats caught). 22:29: VC1 bar A so far, CPU and GPU modes.
- 23:58: VC1 and VC2 amended to add the fixed-order mode, before any run in it.

### 2026-11-04
- 00:02: VC1 bar A for the fixed mode: PASS (SME against NEON identical).
- 00:25: LP1 FAIL (8-bit training products diverged).
- 00:26–01:24: DL1 FAIL on 3 of 4 seeds (seed 3 and the data-parallel arm stopped by the swap guard).
- 01:00: VC1 amended to add the gpu-fixed mode.
- 01:24–01:43: R2 run 1 stopped (llama.cpp's loader copied the 382 GB file into memory). 01:45: amended (`--no-repack`, `--cache-ram 0`).
- 01:44–02:19: KD1 FAIL (a pack saves about 1.67×, not 2×).
- 02:20 onward: VC4 seed 1 finished; seed 2 stopped by the swap guard.
- 06:36: VC1 bar A complete (8 of 8 pairs). 06:36–07:13: VC2 PASS (1.11×).
- 07:13–07:24: DL1 seed 3 rerun alone: FAIL holds on all 4 seeds. 07:24–08:29: VC4 seeds 2–3 rerun alone: FAIL for both arms.
- 09:51–10:27: DL1's data-parallel arm, other large process paused: 1.1 % above one machine.
- 10:27–13:32: R2 run 2: FAIL on decode speed alone; all accuracy bars met; about 0.08 tokens/s.
- 13:36–14:42: R2h measured (the drive is the limit). 14:43: R2i frozen. 14:44–16:00: R2i FAIL (1.007×).
- 16:28: PX1 frozen. 16:46: the owner paused the other large process for 72 hours. 16:47–18:02: PX1 PASS.
- 18:48: R2j frozen. 18:48–20:18: R2j FAIL (0.85×).
- The fixed-order GPU kernel built; faster NEON packing; hyperzip tools built (DEVLOG, 2026-11-04).
- 21:57: Q1 frozen ("before the whole-model runs and before any comparison with llama.cpp's output"). Run recorded as 21:49–22:56:
  Q1 PASS. The run's start precedes the freeze time as written; see the inconsistency list in `findings.md`.
- 22:18: VR1 frozen. 22:29: PC1 frozen. 22:56–23:14: VR1 PASS. 23:05: UL1 frozen. 23:07: EA1 frozen. 23:09: TZ1 frozen. 23:15–23:59: PC1 PASS.
- 23:59 – 2026-11-05 00:02: UL1 FAIL (bar c).

### 2026-11-05
- 00:02–00:13: EA1 PARTIAL. 00:13–00:14: TZ1 PASS.
- 08:54: VC1 bar B clarified: GitHub's `macos-15` runner (a virtual M1) as the second Mac; kit and workflow prepared; waits for the owner to push.
- Prior art corrected: ggufpacker and llama.cpp PR #25353 credited for reproducible quantization; opML added to VR1's prior art.
- 09:01: PS1 frozen; first attempt (09:01–09:07) void. 09:26: BI1 frozen. 09:10–09:59: PS1 PASS.
- 10:05–10:26: BI1 PASS. 10:08: SW1 frozen. 10:32: VT1 and FT1 frozen. 10:33–10:36: VT1 PASS. 10:37–11:09: SW1 PASS.
- 11:08–12:55: FT1 first attempt void (memory leak in `causal_softmax`'s backward). 12:58–14:29: training, replay and check: FT1 PASS.
- Full test suite after the round: 86 of 86 files pass (after a discovery bug was fixed).
- Srivastava, Arora and Boneh (arXiv 2403.09603) added to Track VC's prior art.
- bfloat16 and float16 training built (development). Compiler steps 1–4 built (development): bfloat16 GPU kernels, fused attention, Linear
  epilogues, heads in place and gradient folding.
- "Next round" planned, not frozen: SP1, UL2, BI2, FT2, SW2, RA1.
- 22:35 CET: MP1a frozen (GPT-2 small: KansaiML against MLX and PyTorch-MPS; first stamped 22:40, corrected). 22:36–23:20: MP1a PASS.
- 23:30: MLX's default of no Adam bias correction found in MP1a's MLX arm; correction recorded, addendum queued.
- `kansai.hf` (Llama/Mistral/Qwen2 training), `core.lora_linear`, RMSNorm/SwiGLU/rotary/GQA GPU kernels and autograd's storage-free graph
  twins built for MP1b (development).
- 23:41: MP1b frozen (Qwen2.5-0.5B LoRA against mlx-lm and transformers + peft). 23:42–00:24 (6 November): MP1b PASS.
- 23:52: CR1 frozen (crowd training on separate machines, checked by replay; first stamped 23:58, corrected before any run).

## 2026-11-06

- 00:24–00:36: MP1a's MLX addendum with bias correction (reported): 6.5242, still 0.55 % above PyTorch and Kansai.
- 00:36–00:41: CR1's local bars L1 and L2 PASS (workers on NEON give SME's bits); the kit's start shipped as its hash (clarified 00:38).
  The runner bar waits for the owner's push.
- `tests/test_hf_llama.py` added and passing.
- Corrections from preparing the paper: MP1a's freeze stamp, Q1's timing note, RESULTS.md's legend and scale statement.
