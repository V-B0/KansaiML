# Changelog

## 1.0.0 — 2026-11-07

KansaiML's first release: a deep-learning framework for Apple silicon, written from scratch. It trains on the Mac's GPU in
bfloat16, fine-tunes Hugging Face models, runs and fine-tunes models far larger than the Mac's memory, and gives the same
bits every time it runs the same computation.

Every claim below comes from a test whose pass bar was written down before it ran. All of them were measured on one 24 GB
M4 Pro. The ledger has 113 tests: 34 passed, 46 failed and 33 ended otherwise, all reported in [RESULTS.md](https://github.com/V-B0/KansaiML/blob/v1.0.0/RESULTS.md).

### Highlights

- **Fine-tuning at MLX's speed in under half its memory.** LoRA on Qwen2.5-0.5B runs at 1.03× compiled MLX's speed
  (0.964 s against 0.990 s a step, side by side, faster in every seed) in 0.45× its memory: 4.49 against 10.04 GB (MP1d).
  - Every loss is bit-identical to the runs before the speed work, which ran at 0.87× (MP1b).
- **A bigger model on the same Mac.** At each framework's standard settings, KansaiML fine-tunes Qwen2.5-3B on a 24 GB Mac,
  where MLX's and PyTorch-MPS's setups run out of memory in their first step (MP1c).
  - With gradient checkpointing those two do fit, MLX in less memory than KansaiML. KansaiML is 1.17× and 1.63× faster
    than their checkpointed runs.
- **The same bits, every time.** Fixed-order products and no nondeterministic reductions. With `kansai.use_fixed_order()`,
  64 AdamW steps gave identical weights at every step on Apple's matrix unit and on NEON, on 1 thread or 12 (VC1 bar A).
  - `python3 tests/exactness_check.py` checks your Mac.
- **A trillion parameters on a laptop.** Kimi K2 (1.03 T, 2-bit) streams from an SSD and runs within its accuracy bars
  against llama.cpp and a float64 model, though 37 % short of its speed bar (R2).
  - It was fine-tuned with LoRA on the same laptop in two hours: 8 % lower loss on text it never saw (FT1).
- **Answers anyone can check.** Building on that exactness:
  - receipts that check any step of a 1 T model's answer in under a second (VR1);
  - batch-invariant inference (BI1);
  - experts on servers you don't trust (SW1);
  - version control for training steps (VT1);
  - shared prompt caches (PC1).

  The ideas have prior art, credited in [KANSAI_PROTOCOL.md](https://github.com/V-B0/KansaiML/blob/v1.0.0/KANSAI_PROTOCOL.md).

### What's in it

- **Training:**
  - tensors and autograd, with KIR tracing, fusion and memory planning;
  - CPU and Metal GPU backends;
  - layers from `Linear` and `Conv2d` to `MultiHeadAttention`;
  - SGD, Adam and AdamW with schedules;
  - gradient checkpointing;
  - bfloat16 and float16 with a float32 master copy, on dtype-native Metal kernels with fused attention and fused epilogues.
- **Hugging Face models:** `kansai.hf` loads Llama, Mistral and Qwen2 checkpoints as trainable models, with LoRA on any
  projection. See "Fine-tune a Hugging Face model" in the README.
- **Running models:**
  - Llama-family models at 1–2 B parameters in under 1 GB;
  - GGUF files read in place (Q2_K–Q6_K), matching llama.cpp's log-probabilities on a 14.8 B model;
  - mixture-of-experts models;
  - exact speculative decoding;
  - 8- and 4-bit packed weights used without expanding them.
- **Training together:** the `kansai` command hosts a run, invites machines with a 16-digit code, and lends a machine
  within limits you set.
  - Machines receive data in fixed formats, never code.
  - A host's certificate is pinned when a machine joins.
  - See [SECURITY.md](https://github.com/V-B0/KansaiML/blob/v1.0.0/SECURITY.md).
- **The Mac app and its installer:** KansaiML.app drives the `kansai` command. KansaiML Installer installs the app and the
  command line, and checks each release against its checksum and signature.
- **hyperzip (`.hzip`):** a checksummed, seekable container for training data, and knowledge files built from it.
- **Privacy:** no telemetry, analytics or accounts. KansaiML connects only when you ask it to ([PRIVACY.md](https://github.com/V-B0/KansaiML/blob/v1.0.0/PRIVACY.md)).

### Benchmarks

One 24 GB M4 Pro, each framework in its standard recipe; memory is each framework's own count of live allocations.

| | KansaiML | MLX, compiled | PyTorch-MPS |
|---|---|---|---|
| Qwen2.5-0.5B, LoRA, step (MP1d) | **0.964 s** | 0.990 s | 1.485 s (MP1b) |
| — peak memory | **4.49 GB** | 10.04 GB | ≥ 9.22 GB |
| Qwen2.5-3B, LoRA, standard setup (MP1c) | **5.68 s** | doesn't fit | doesn't fit |
| — with gradient checkpointing | not needed | 6.67 s, 12.48 GB | 9.24 s, ≥ 8.59 GB |
| GPT-2 small (124 M) from scratch, step (MP1a) | 0.813 s | **0.742 s** | 1.109 s |

Validation losses match the others' within 0.04 % in every comparison. The exception is GPT-2, where MLX's pure-bfloat16
recipe ended 0.5 % higher. PyTorch's memory is a sampled lower bound.

### Install

You need an Apple-silicon Mac with macOS 14 or later and Python 3.9 or later.

- **The app and the command line:** download `KansaiML-Installer-macos.zip` from this release and open the installer.
- **Python only:** install the wheel for your Python (3.9–3.13) from this release with `pip install`, or build from source
  with `python3 -m pip install .`.
- **Linux (CPU only, OpenBLAS):** the source archive and a `.deb`. This build is new and less tested than the Mac's.

Every file has a `.sha256` next to it.

### Known limits

- **Apple silicon only on the GPU.** There is no CUDA backend yet, and contributions are welcome
  ([CONTRIBUTING.md](https://github.com/V-B0/KansaiML/blob/v1.0.0/CONTRIBUTING.md)).
- **One machine.** Every result above comes from a single M4 Pro. Two tests on other Macs (GitHub's M1 runners) are
  ready but haven't run yet:
  - whether a different Mac gives the same bits (VC1 bar B);
  - crowd training checked by replay across separate machines (CR1).
- **Training one model across machines** isn't solved for quality yet: DiLoCo with four simulated machines ended 27 %
  worse than one machine (DL1).
- **GPT-2 from scratch** ran at 0.91× MLX's speed (MP1a), measured before the speed work.
- **Kimi K2's decoding** is 37 % short of its speed bar (R2).
- **Speculative decoding's** gains are small so far.
- **The Homebrew formula** isn't published yet.

### The community run

Kansai Odysseus 1.0, a community training run, opens once it's announced. The app's "Check whether it's open" button,
`kansai community` and [the website](https://v-b0.github.io/KansaiML/) show it, each after checking the announcement's
signature against the key built into KansaiML.
