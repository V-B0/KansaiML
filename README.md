<p align="center">
  <img src="assets/KansaiML.png" width="96" alt="Kansai">
</p>

<h1 align="center">Kansai</h1>

<p align="center">
  A deep learning framework where compilation and hardware parity are<br>
  the foundation, not features bolted on after the fact.
</p>

<p align="center">
  <a href="https://github.com/V-B0/KansaiML/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/V-B0/KansaiML/actions/workflows/tests.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-blue.svg"></a>
  <img alt="Status" src="https://img.shields.io/badge/status-active%20development-orange.svg">
  <img alt="Platform" src="https://img.shields.io/badge/platform-Apple%20Silicon-lightgrey.svg">
</p>

---

Python traces into **KIR** (Kansai Intermediate Representation), an
optimizer runs over that graph once, and any backend can consume the
result — CPU today, a real Metal GPU backend already, more later. Every
op the same graph produces is fair game for fusion, memory planning, or
a completely different backend, without touching the code that wrote it.

This is a from-scratch systems project, built and measured in the open.
Every performance claim below was actually run, not assumed — where a
technique lost to something simpler, that's written down too. The
[**devlog**](DEVLOG.md) has the full, unfiltered record: every
benchmark, every bug, every dead end, in the order it happened.

**Where it stands.** On a Mac, Kansai is an alternative to MLX and PyTorch-MPS for training, not a replacement for
PyTorch. Against both, in each one's standard recipe, on one 24 GB M4 Pro, with every bar set before the runs:

| | Kansai | MLX (compiled) | PyTorch-MPS |
|---|---|---|---|
| Qwen2.5-0.5B, LoRA fine-tune, step (MP1d) | **0.964 s** | 0.990 s | 1.485 s (MP1b) |
| — peak memory | **4.49 GB** | 10.04 GB | ≥ 9.22 GB |
| Qwen2.5-3B, LoRA fine-tune, standard setup (MP1c) | **5.68 s** | doesn't fit | doesn't fit |
| — with gradient checkpointing | not needed | 6.67 s, 12.48 GB | 9.24 s, ≥ 8.59 GB |
| GPT-2 small (124 M) from scratch, bfloat16, step (MP1a) | 0.813 s | **0.742 s** | 1.109 s |
| — peak memory | **4.28 GB** | 7.10 GB | ≥ 9.18 GB |

- **Fine-tuning:** Kansai runs at 1.03× MLX's speed in under half its memory, with every loss bit-identical to before its
  speed work (MP1d; in MP1b, before that work, it ran at 0.87×).
- **A bigger model:** on this Mac, Kansai fine-tunes Qwen2.5-3B where MLX's and PyTorch's standard setups run out of
  memory. Their gradient-checkpointed runs fit, but run 1.17× and 1.63× slower (MP1c).
- **From scratch:** on GPT-2, measured before the speed work, Kansai ran at 0.91× MLX's speed (MP1a).
- **Quality:** validation losses match the others' within 0.04 % in every comparison. The exception is GPT-2, where
  MLX's pure-bfloat16 recipe ended 0.5 % higher.

All four are in [`RESULTS.md`](RESULTS.md). Their limits: one machine; PyTorch's memory is a sampled lower bound; the
losses are equal, not better; and "doesn't fit" means a 24 GB Mac at each framework's default settings. CUDA is not
supported yet; [contributions are welcome](#contributing).

## Why

- **Compilation isn't optional.** Kansai is always building a graph
  KIR's optimizer can see — not an eager-by-default engine with a
  compiler bolted on as an afterthought.
- **One IR, many backends.** Adding hardware support means writing a
  new codegen pass against KIR, not touching the frontend or autograd.
  Metal already proves this: the same fused graph runs on Accelerate or
  on the GPU by swapping one interpreter.
- **Autograd is a source transformation.** `kir.grad(graph, wrt)`
  returns a *new graph* computing derivatives — not a tape replayed at
  runtime — so the backward pass is exactly as optimizable as the
  forward one.
- **Shapes and layout are first-class**, not something the runtime
  discovers by crashing.

## Quickstart

Requires CMake ≥ 3.18, a C++17 compiler, Python ≥ 3.9, and `nanobind`.
Apple Silicon is the main target (Accelerate for CPU, Metal +
MetalPerformanceShaders for GPU). Linux builds run on the CPU, with
OpenBLAS if installed. Built on a Mac without Apple's frameworks
(`-DKANSAI_PORTABLE=ON`, no OpenBLAS), it passes every test file but one
speed check that plain-loop matrix products can't meet. CI builds it on
Ubuntu.

Either `pip install` it directly (via `pyproject.toml`'s
`scikit-build-core` + `nanobind` build backend — no manual CMake
invocation needed, and this is what [CI](.github/workflows/tests.yml)
itself builds and imports on every push to check the packaging stays
real, not just configured):

```bash
python3 -m pip install .
```

or build in place from the source tree, with no install step at all —
the compiled extension lands directly in `python/kansai/`:

```bash
python3 -m pip install --user nanobind
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Then, from the source tree (skip the `sys.path` line if you `pip
install`ed instead):

```python
import sys; sys.path.insert(0, "python")
import kansai
from kansai import nn, optim

X = kansai.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = kansai.tensor([[0], [1], [1], [0]])

model = nn.Sequential(nn.Linear(2, 8, seed=3), nn.ReLU(), nn.Linear(8, 1, seed=4))
opt = optim.SGD(model.parameters(), lr=0.1)

for step in range(500):
    pred = model(X)
    loss = pred.sub(Y).mul(pred.sub(Y)).mean()
    model.zero_grad()
    loss.backward()
    opt.step()

print(loss.tolist())  # -> ~0.0
```

Run the whole test suite (fast, deterministic, no network access —
everything in the Status table below is exercised by it):

```bash
for f in tests/test_*.py; do python3 "$f"; done
```

## Fine-tune a Hugging Face model

`kansai.hf` loads a Llama, Mistral or Qwen2 checkpoint directory (`config.json` and `*.safetensors`) as a trainable
model, in bfloat16 on the Apple GPU, with LoRA adapters on the projections you choose. This is MP1b's setup:

```python
from kansai import _core as core, hf, optim

core.set_gpu_compute(True)
model = hf.load("Qwen2.5-0.5B", lora=dict(rank=8, alpha=16))       # base weights frozen; adapters trainable
params = model.parameters()                                         # the adapters only
opt = optim.AdamW(params, lr=2e-4, weight_decay=0.0, precision="master")   # bfloat16 adapters, float32 master copy

def step(ids):                                                      # ids: a NumPy (batch, seq + 1) array of token ids
    b, t = ids.shape[0], ids.shape[1] - 1
    logits = model(ids[:, :-1].tolist()).reshape([b * t, model.config.vocab_size])
    loss = logits.cross_entropy_index(ids[:, 1:].reshape(-1).tolist())
    loss.backward()
    optim.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad()
    return loss.tolist()[0]
```

`hf.load(path, dtype=core.DType.float32)` loads the full-precision model instead. In float32, its logits match
`transformers` to a relative 1.5 × 10⁻⁵. For a 1 T-parameter model that doesn't fit in memory,
`python -m kansai.llm.finetune` plans and runs the fine-tune itself (FT1, below).

## Training together: the `kansai` command

Installing the package also installs `kansai`, a command line for lending
a machine to a training run and for running one
([other ways to install](packaging/README.md)). With no arguments it opens
an interactive session; every command also takes `--json`.

```bash
kansai limits --cpu 50% --gpu 60% --ram 40% --pause-below 10%   # what Kansai may use on this machine
kansai create my-run && kansai host                             # host a run (port 7651)
kansai invite --role worker                                     # a 16-digit code for another machine
kansai join 4821-0937-5520-1846                                 # on that machine; --host ADDRESS from outside the network
kansai members                                                  # who's in, and what each machine is doing
kansai grant Bob download_model                                 # permissions per user or machine; also revoke, suspend, remove
kansai work --model PATH                                        # take labelling jobs, within this machine's limits
kansai doctor                                                   # is this machine set up safely to take part? --fix repairs it
kansai ban Mallory                                              # remove a user and keep their addresses out
```

The code itself never crosses the network, and a machine pins the host's
certificate when it joins. Every request is checked against its sender's
permissions at that moment. Volunteer machines receive data in fixed
formats, never code to run, and every file from a host is checked before
it's used. A new machine's work is checked in full until it has earned
trust. See [SECURITY.md](SECURITY.md).

Training one model across machines is two problems. **Quality:** DiLoCo (`kansai.diloco`), with four simulated
machines syncing every 100 steps, ended 27 % worse than one machine (DL1, failed). **Trust:** can untrusted machines'
work be checked and combined exactly? That is CR1. Each worker trains its share out of sight. Afterwards, a sample of
its steps is replayed, and a lazy worker is caught. The accepted work combines into the same bits one machine would
compute. CR1's local checks pass; its run on separate GitHub Mac runners is next. See
[`KANSAI_PROTOCOL.md`](KANSAI_PROTOCOL.md).

## Status

| Phase | What | State |
|---|---|---|
| 1 — Foundation | Tensor/autograd core, CPU backend, `nn`/`optim` | ✅ done |
| 2 — KIR | Tracing, fusion, memory pooling, source-transform autograd | ✅ done |
| 3 — GPU backend | Real Metal compute (tiled kernel + MPS, full op coverage) | ✅ done |
| 4 — Distributed | `DeviceMesh`/`DTensor`, distributed gradients, concurrent dispatch, int8 quantization, serialization | ✅ done |
| — Core ops | `reshape`/`transpose`/`slice`/`cat`, general broadcasting, `sqrt`/`reciprocal`/`div`, `Adam` | ✅ done |
| — Activations/losses | `tanh`/`sigmoid`/`gelu`/`leaky_relu`, `sum`/`mean`/`max(dim)`, `softmax`, `cross_entropy` | ✅ done |
| — Normalization | `LayerNorm`, `BatchNorm1d`/`BatchNorm2d`, `Module.train()`/`eval()` | ✅ done |
| — Convolution | `Conv1d`, `Conv2d`, `AvgPool2d`, `MaxPool2d` (real argmax gradient), `Dropout` | ✅ done |
| — Attention | Batched `matmul` (any rank ≥ 2), `MultiHeadAttention`, `TransformerBlock` | ✅ done |
| — Sequence modeling | `index_select`, `Embedding`, comparison ops (`gt`/`lt`/`eq`), `where` | ✅ done |
| — Optimizers/schedules | `SGD` (+ momentum/Nesterov), `AdamW`, `clip_grad_norm_`, `StepLR`/`CosineAnnealingLR`/`LinearWarmup` | ✅ done |
| — Training ergonomics | `Dataset`/`DataLoader`, `no_grad()`, gradient checkpointing | ✅ done |
| — Training speed (CPU) | Fused softmax, LayerNorm, cross-entropy and AdamW, threaded broadcast kernels, `reshape` views, a large-block cache: training is 9.8× faster than before and within 1.26–1.37× of PyTorch on the CPU at research sizes, with the old forward results bit for bit and identical bits on any thread count (KANSAI_PROTOCOL.md 12.1) | ✅ done |
| — Training speed (GPU) | Asynchronous Metal execution in place on unified memory (no GPU tensors): kernels queue without waiting, and a step waits twice. Clipping, cross-entropy and gradient reductions run on the GPU, and the row kernels use SIMD groups. Measured on an idle GPU at **1.30× PyTorch-MPS's speed on S and 1.08× on M**, matching the CPU path within 10⁻⁶; the CPU can train alongside it (1.16× more on M; KANSAI_PROTOCOL.md 12.2, T2b and E1b) | ✅ done |
| — `kir.grad` full parity | Both scope gaps closed (batched matmul, `conv2d`) — matches eager exactly | ✅ done |
| — Low-precision training (GPU) | bfloat16 and float16 training with a float32 master copy, through dtype-native Metal kernels: products with fused bias, GELU and residual epilogues, fused attention (grouped-query too), gradient sums folded into kernels, all bit-identical to the separate ops except attention. At 2,048 tokens a GPT step is 1.48× faster than float32 in 0.19× the memory | ✅ done |
| — Hugging Face training | `kansai.hf`: Llama, Mistral and Qwen2 checkpoints as trainable models, LoRA on any projection (`core.lora_linear`, bit-identical to the separate ops), RMSNorm, SwiGLU and rotary kernels; against MLX and PyTorch-MPS see "Where it stands" (MP1b, MP1c, MP1d) | ✅ done |
| — Packaging/CI | `pip install`-able as `kansaiml` (`scikit-build-core`), GitHub Actions on Apple Silicon and Ubuntu; an install script, a Debian package and a Homebrew formula (not yet published; see [`packaging/`](packaging/README.md)) | ✅ done |
| — Collaboration | Machines join a run with a 16-digit invite over TLS; roles and permissions per user and machine; the user's CPU/GPU/RAM limits and the owner's minimum and maximum; volunteer labelling jobs, spot-checked by the host; the `kansai` command line | 🔬 built, tested on one machine |
| — Real benchmark: MNIST | End to end, **97.58% test accuracy**, 31.7s | ✅ done |
| — Real benchmark: tinyshakespeare | 277K params, perplexity 8.28; 2.1M params, perplexity 6.27 | ✅ done |
| — Data types | `float16`, `bfloat16`, `float64`, `float8_e4m3`, `float8_e5m2`, `int8`/`uint8`/`int32`/`int64` beside `float32`; decoding checked for every bit pattern, encoding against a brute-force nearest-value search | ✅ done |
| — Compression | 8- and 4-bit packed weights used *without* expanding them (`q8`, `q4`, NormalFloat `q4nl`), `mmap` loading, `quantize_model` | ✅ done |
| — Language models | Llama-family decoders (Llama, TinyLlama, Mistral, Qwen2/2.5/3) at 1–2B parameters in under 1 GB, checked against Hugging Face | ✅ done |
| — GGUF / Ollama | Reads llama.cpp model files in place (Q2_K–Q6_K), straight from `~/.ollama`; matches llama.cpp's log-probabilities on a 14.8B model. Runs mixture-of-experts models too (Qwen3-30B-A3B at 2 bits; see R2a in `RESULTS.md`) and DeepSeek-V2-Lite, K2's architecture family (R2c). Runs Kimi K2's real weights (1.026 T parameters at 2 bits, streamed from an SSD) within its accuracy bars against llama.cpp and a float64 model, at about 0.08 tokens/s (R2: accuracy met, speed 37 % short of its cost model), and fine-tunes it on the 24 GB laptop (FT1). | ✅ done |
| — Speculative decoding | Exact (and sampling-correct) draft-and-verify with batch-invariant kernels; gains so far small (see below) | ✅ done |
| — hyperzip (`.hzip`) | A safe, seekable container for training data: checksummed chunks, selection metadata, caps that refuse bombs and lying files (2,100 corrupted files all refused), and batches that are a pure function of (file, recipe, seed, step) — training from it is bit-identical to training from a raw array. Tools: `pack` (parallel, byte-identical for any number of workers), `pack-text`, `unpack`, `cat`, `ls`, `merge` (no recompression), `digest` (a content identity for proving which data trained a model), and multi-file datasets with slicing by position | ✅ done (v0, tools 2026-11-04) |
| — Knowledge files (`.hzip`) | What a corpus *teaches*, stored exactly and compactly: contexts and their continuations, read through the budgeted hyperzip reader. On WikiText-103 a 46.8 MB file — 8.9× smaller than the 417 MB of text it came from — gives a small core 85 % of the improvement of a 3 GB count memory on held-out text (confirmed on the untouched test split); a 256 MB file beats that memory. Built exactly with bounded memory from a pack on disk | ✅ done (v1) |
| — Distillation packs (`.hzip`) | A teacher writes what it knows (its 8-bit hidden states) into a hyperzip pack once; a small model streaming it trains 6.45 % better than plain training at equal steps in all four seeds, and 10.9 % better with the knowledge file mixed in, matching a teacher that saw 4.5× the text. The pack is still 58× the size of its text | 🔬 first result |
| — The Kansai Protocol | A written plan, with pre-registered experiments and their results, for a sparse, SSD-resident parameter space of up to a trillion slots; see [`KANSAI_PROTOCOL.md`](KANSAI_PROTOCOL.md). Every test, pass or fail, every dead end and every correction is listed in [`RESULTS.md`](RESULTS.md). Nothing is claimed beyond what is measured there | 🔬 in progress |
| — Memory leak, found and fixed | Permanent `shared_ptr` cycle in five core ops, found training a real transformer | ✅ fixed |

## Exact by design: a trillion parameters on a laptop, with answers anyone can check

Kansai's arithmetic gives the same bits every time it runs the same computation: fixed-order products, no
nondeterministic reductions, and, with `kansai.use_batch_invariant()`, the same bits for a token whether it runs alone
or in a batch. On one 24 GB M4 Pro, streaming Kimi K2 (1.03 T parameters, 2-bit) from an SSD, that buys things a
framework whose last bits wander can't do. Every row below is a pre-registered test with its pass bar written before
it ran ([RESULTS.md](RESULTS.md), [KANSAI_PROTOCOL.md](KANSAI_PROTOCOL.md)); all are shown on one Mac, and whether two
different Macs give the same bits is the next test (VC1 bar B, a CI job on GitHub's M1, ready to run). You can check
your own Mac with `python3 tests/exactness_check.py`.

| What | Measured | Test |
|---|---|---|
| Receipts for a 1 T model's answer | any step of Kimi K2's answer checks in under a second from a 1.2 MB receipt; a cheat is pinned to the exact expert | VR1 |
| Proof that a sampled answer is the *first* sample | the seed comes from the model, settings and prompt, so a prompt has one answer; every draw checks in 0.01 s without the model; best-of-five answers are rejected at the token they differ | PS1 |
| Batch invariance on Apple Silicon | Qwen3-30B and Kimi K2 give identical bits for a prompt run in one call, in chunks or one token at a time; prompts 1.8× faster, decoding 1.25× slower | BI1 |
| Experts on servers you don't trust | each expert on two servers, accepted only if their bytes agree; a liar is caught at its first lie and the answer stays bit-identical | SW1 |
| Fine-tuning a 1 T model, by itself | one command planned, ran and stopped a LoRA fine-tune of Kimi K2 on the 24 GB laptop in two hours: 8 % lower loss on unseen text, and a run stopped halfway gives the same bits as one never stopped | FT1 |
| Version control for training | steps addressed by what made them: a sweep shares its common steps (half the work, same bits), fetched checkpoints are checked by replay, a poisoned step is found by bisection and undone | VT1 |
| Shared prompt caches | a 512-token K2 prompt cache loads in 0.5 s instead of 12 minutes of prefill, addressed by its receipt, and a forged one is refused | PC1 |
| Quantized files you can rebuild | Kansai's Q4_K quantizer gives llama.cpp's x86 bytes on arm64 and x86 alike (the fix itself was found first by ggufpacker) | Q1 |
| Crowd training checked by replay | workers train their shares out of sight; replaying a sample of their steps caught a lazy worker at every check, and workers on the NEON kernel gave the SME kernel's bits at every step. The run on separate GitHub runners is pending | CR1 (local bars) |

The ideas behind these have prior art (verified inference, batch-invariant kernels, deterministic replay, LoRA),
credited in the protocol. What Kansai adds is having them exact, together, on one laptop, at this scale.

## Running billion-parameter models

Kansai can run a 1–2 billion parameter language model on a laptop's
CPU in under a gigabyte of memory. The weights stay compressed — 4 or 8
bits each, with a 16-bit scale per group of 64 — and the matmul kernels
read them directly, so a float32 copy of a weight matrix never exists.
Checkpoints are memory-mapped, so they load in milliseconds and the OS
can evict them instead of swapping.

```python
from kansai import llm

model = llm.load("Qwen2.5-1.5B-Instruct", fmt="q4nl")       # a Hugging Face checkpoint directory
tok = llm.Tokenizer.from_pretrained("Qwen2.5-1.5B-Instruct")

messages = [{"role": "user", "content": "Write a haiku about Apple Silicon."}]
prompt = llm.apply_chat_template(messages, llm.detect_chat_format(tok))
session = llm.Session(model)
out = session.generate(tok.encode(prompt, add_special_tokens=False),
                       max_new_tokens=60, stop_ids={tok.eos_id})
print(tok.decode(out.ids, skip_special_tokens=True))
print(f"{out.decode_tps:.0f} tokens/s")
```

or interactively: `python3 examples/llm/chat.py <model dir> --format q4nl`.
Quantizing once with `--save <dir>` writes a compressed copy that
`llm.load` maps back in instantly. Models you trained yourself compress
too: `kansai.compress.quantize_model(model, "q4nl")`.

Measured on an M4 Pro (12 cores, 24 GB), single stream, greedy decoding
at about 1,000 tokens of context:

| Model | Format | Weights | Footprint¹ | Decode | Prefill | Perplexity² |
|---|---|---|---|---|---|---|
| TinyLlama-1.1B-Chat | bfloat16 | 1,973 MiB | — | 59 tok/s | 429 tok/s | 21.90 |
| | `q8` | 1,018 MiB | 1.1 GiB | 100 tok/s | 449 tok/s | 21.91 (+0.05%) |
| | `q4nl` | 556 MiB | 670 MiB | **131 tok/s** | 436 tok/s | 22.67 (+3.5%) |
| Qwen2.5-1.5B-Instruct | bfloat16 | 2,729 MiB | — | 41 tok/s | 322 tok/s | 30.54 |
| | `q8` | 1,519 MiB | 1.5 GiB | 73 tok/s | 313 tok/s | 30.55 (+0.05%) |
| | `q4nl` | 894 MiB | 936 MiB | **92 tok/s** | 351 tok/s | 33.35 (+9.2%) |

<sub>¹ Dirty memory of the process after a 500-token prompt, including the KV cache (what `phys_footprint` reports;
the memory-mapped weights of a saved compressed model don't count, since the OS can drop and re-read them — that
model runs generation at 127 MiB of footprint over a 1.4 GB file).
Weights are the packed matrices plus norms; the memory-mapped embedding table (131 / 467 MiB in bfloat16) is
excluded, since only the rows of tokens actually seen are ever paged in.
² Perplexity of the first 30,000 characters of tinyshakespeare in 512-token windows: a relative measure of what
quantization costs, not a benchmark of the model.</sub>

What was checked, against Hugging Face `transformers` in float32:
logits agree to 2e-6 (TinyLlama) and 9e-6 (Qwen) relative error in
bfloat16 and the greedy generations match token for token, in `bf16` and
`q8`, for three chat prompts per model; the tokenizers (a SentencePiece-style
BPE and a byte-level BPE, both read from `tokenizer.json`) and chat
templates produce identical ids. The 4-bit formats do change what the
model says — that is the price of the 4× — and Qwen2.5-1.5B is
noticeably more sensitive to it than TinyLlama; `edge_layers=2` (keep
the first and last two layers at 8 bits) recovers about a quarter of
that gap for 10% more memory. `tests/test_llm_model.py` runs the whole stack
against an independent float64 numpy implementation on random models
shaped like Llama, Qwen2 and Qwen3, so none of this depends on
downloading weights.

### Models you already have: GGUF and Ollama

Kansai reads GGUF files (the llama.cpp / Ollama format) in place: the
K-quant blocks on disk (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) are the weights the
kernels read, memory-mapped, so nothing is converted, copied or
re-quantized and a 20 GB model "loads" in a fraction of a second.

```python
from kansai import llm
model = llm.load("ollama:qwen2.5-coder:7b")      # resolved through ~/.ollama's manifests
tok = llm.load_tokenizer("ollama:qwen2.5-coder:7b")   # the tokenizer and chat template live in the file
```

Checked against llama.cpp itself (the Ollama server on the same machine,
asked for per-token log-probabilities of its greedy completion): on
Qwen2.5-Coder-14B in `Q5_K_M` Kansai picks the same token at 40 of 40
positions and the log-probabilities of all top-5 candidates differ by 0.0009 on
average (0.0074 at worst). A 7B `Q4_K_M` runs at about 31–35 tokens/s
(4.4 GB per token ≈ 150 GB/s). Supported architectures: `qwen2`, `qwen3` and
`llama`/`mistral` (their q/k un-permuted from llama.cpp's interleaved-RoPE
layout — covered by a synthetic-file test, not yet by a real llama-architecture
file), with a byte-level BPE tokenizer; `Q2_K`, `Q4_0`/`Q8_0`/`Q5_x`, the `IQ`
formats and SentencePiece-vocabulary models are not supported yet.

**Speculative decoding** (`llm.SpeculativeSession`) lets a cheap draft guess
the next few tokens and the big model score them all in one pass. It is
*exact*: with greedy decoding the output is token-for-token the plain output —
the K-quant kernels are batch-invariant (a row's result is bit-identical alone
or in a group), so even near-tied logits cannot flip — and with sampling it
uses the standard accept/resample rule, which provably draws from the big
model's own distribution (tested statistically). Drafts: n-gram lookup in the
conversation (`PromptLookup`, free) or a small model (`ModelDraft`). An
adaptive controller measures what a verification pass of 1…k+1 tokens costs on
this machine and drafts only when the expected gain is positive.

The honest result so far is small: on the 7B, verifying 4 tokens costs 2.1×
one token with the current CPU kernels (it would be ~1.0× if decode were
purely bandwidth-bound), so the best measured speed-up is about 1.1× (lookup,
rewriting code) and a 1.5B draft model roughly breaks even; the controller's
job is to make sure it never loses. Speculation pays when verification is
cheap, which needs faster multi-row kernels (or the GPU) — see the devlog.

## Proven, not just claimed

A representative sample — the full account for every line here,
including the numbers, the bugs, and the dead ends, is in
[DEVLOG.md](DEVLOG.md).

- **Cross-validated by construction.** The same model trained through
  three independent execution paths — eager autograd, a jit'd KIR
  graph, and source-transform `kir.grad` — agrees to the same result.
  This isn't a one-off check; every op added since gets the same
  three-way (or more) treatment: forward against an independent
  reference, backward against central differences, and the full traced
  path, before it's considered done.
- **A real bug, found the hard way.** Training a transformer for
  thousands of steps (not the few hundred every earlier benchmark used)
  surfaced a permanent C++ reference-cycle leak in five core ops
  (`exp`/`sqrt`/`reciprocal`/`tanh`/`sigmoid`) that had been silently
  leaking through every training loop in this project's history —
  `softmax` uses `exp` internally, and `Adam`/`AdamW` call `sqrt` every
  step. Bisected down to the exact five ops, root-caused (a
  self-referential `GradNode` cycle invisible to Python's own garbage
  collector), fixed, and covered by a dedicated regression test.
  [Full account →](DEVLOG.md#a-real-permanent-memory-leak-found-by-actually-training-something)
- **Real end-to-end training, not synthetic proxies.** MNIST (60,000
  training images, not a synthetic stand-in): **97.58% test accuracy in
  31.7s**, 15 epochs, one real run, zero hyperparameter search — see
  [`examples/mnist/`](examples/mnist/). A small transformer trained on
  the actual "tiny Shakespeare" corpus, twice: 277,601 parameters
  (perplexity 10.5 → 8.28) and a 7.6x-larger 2,110,913-parameter run
  (perplexity → 6.27, confirming scale actually helps, and that the
  leak fix holds under real sustained load) — see
  [`examples/tinyshakespeare/`](examples/tinyshakespeare/).
- **Honest benchmarking, including the negative result.** Before
  investing in GPU dispatch for eager mode, it was actually measured:
  eager CPU vs. Metal on the same `TransformerBlock`, batch sizes 48
  through 512, showed no real speedup at any of them (0.96x–1.00x) —
  Apple Silicon's Accelerate framework is already highly competitive at
  these sizes, so that work wasn't done just because a GPU was
  available. Where Metal *does* win — `MPSMatrixMultiplication` with
  zero-copy buffers on real matmul shapes — it's 1.3–1.6x over
  Accelerate, also measured, not assumed.
- **Distributed correctness verified against ground truth, not just
  "runs without crashing."** `dtensor_grad`'s auto-inserted collectives
  (all-reduce, all-gather) reproduce the exact full-batch gradient from
  two devices each seeing half the batch. A matmul split across
  `["cpu", "metal"]`, each device dispatched on its own real thread
  with the GIL released, measures a repeatable 1.52–1.53x speedup from
  genuine overlap — not just extra threads doing nothing in parallel.
- **`kir.grad` at full parity with eager autograd.** Both scope gaps
  that used to exist (batched `matmul`, `conv2d` — tracing either and
  differentiating via `kir.grad` used to be a hard error, even though
  eager `.backward()` was always fine) are closed, each checked to
  match eager backward to exact equality, including run back through
  the Metal interpreter.
- **Gradient checkpointing that actually saves memory**, not just
  correct in theory: checkpointing a real 40-layer stack measures
  multiple times less peak memory than running the identical stack
  without it, verified via `ru_maxrss` deltas, not asserted from the
  algorithm's description.
- **Bit-exact serialization and honest quantization.** `save`/`load`
  round-trips a trained model's parameters bit-for-bit through a
  pickle-free format, with four distinct failure modes each rejected
  with a specific error rather than a silent wrong load. Post-training
  int8 weight quantization measures an exact 4.00x memory reduction —
  reported as a memory-only win, since no int8 GEMM kernel exists yet
  to also claim a FLOPs speedup.

## Architecture

```
Python (Tensor, nn.Module, optim)
            │
            ▼
   KIR (trace → optimize → run)
   fusion · memory planning · autograd
            │
     ┌──────┴──────┐
     ▼             ▼
  CPU backend   Metal backend         DeviceMesh / DTensor
  (Accelerate)  (tiled kernel, MPS,   -- shards a graph's input across
                 batched dispatch)    both backends, dispatches each
                                      shard to its real interpreter
```

- `core/` — `Tensor`, `Storage`, the pooled allocator, and the
  tape-based eager autograd engine
- `backend/cpu/` — raw kernels (Accelerate-backed `matmul` on macOS,
  plus shape-generic `transpose`/`slice`/`scatter_range` for
  `reshape`/`transpose`/`slice`/`cat`)
- `backend/metal/` — real Metal compute: a hand-tiled kernel,
  `MPSMatrixMultiplication`, and batched elementwise dispatch, all
  zero-copy over page-aligned tensor storage
- `python/kansai/kir.py` — the IR: tracer, optimizer passes, and four
  interpreters (`run`, `run_fused`, `run_planned`, `run_metal`)
- `python/kansai/distributed.py` — `DeviceMesh`, `DTensor`,
  `Shard`/`Replicate` placements, `dtensor_run` (forward), and
  `dtensor_grad` (backward, with auto-inserted collectives) — both
  dispatch every mesh device on its own real, concurrently-overlapping
  thread
- `python/kansai/quantize.py` — post-training int8 weight quantization
  (`QTensor`, `QLinear`), standalone and inference-only
- `python/kansai/llm/` — the language-model runtime: memory-mapped
  `safetensors` reader/writer, Llama-family model with a KV cache and
  grouped-query attention, streaming quantizing loader, compressed
  checkpoints, `tokenizer.json` BPE tokenizer, chat templates, sampler,
  perplexity, GGUF reader/loader, speculative decoding; `python/kansai/compress.py` — `quantize_model` for any
  `nn` model (`nn.PackedLinear`)
- `backend/cpu/{Cast,Quant,KQuant,LlmOps,Parallel}` — dtype conversions, the
  packed-weight formats and their NEON kernels (int8 SDOT decode path; GGUF K-quants with SDOT and SMMLA multi-row kernels),
  RMSNorm/RoPE/SwiGLU/fused decode attention, and the spinning
  thread pool the decode loop depends on
- `python/kansai/hf.py` — Hugging Face checkpoints (Llama, Mistral, Qwen2) as trainable
  models, with LoRA adapters
- `python/kansai/serialize.py` — `save`/`load` a `Module`'s parameters
  to/from disk, a pickle-free length-prefixed-JSON-header + flat-blob
  format
- `python/kansai/{nn,optim}.py` — `Linear`, `Conv1d`, `Conv2d`, `ReLU`,
  `Tanh`, `Sigmoid`, `GELU`, `LeakyReLU`, `Softmax`, `LayerNorm`,
  `BatchNorm1d`, `BatchNorm2d`, `AvgPool2d`, `MaxPool2d`, `Dropout`,
  `MultiHeadAttention`, `TransformerBlock`, `Embedding`, `Sequential`,
  `SGD`, `Adam`, `AdamW`, `clip_grad_norm_`, `StepLR`,
  `CosineAnnealingLR`, `LinearWarmup`
- `python/kansai/data.py` — `Dataset`, `DataLoader` (map-style,
  per-epoch reshuffle, no worker-process plumbing)
- `python/kansai/__init__.py` — `kansai.no_grad()` and
  `kansai.checkpoint()` (activation checkpointing)
- `tests/` — every claim above, checked: numerical gradient checks,
  cross-checks between independent implementations, and benchmarks that
  assert real speedups rather than just printing numbers;
  `tests/exactness_check.py` checks that a change keeps the training bits
- `experiments/protocol/` — the pre-registered experiments' scripts and
  their results (JSON and logs; no model weights are kept in the repository)
- `research/` — every report, finding and benchmark collected in one
  place, and a draft paper outline
- `examples/llm/` — `chat.py`, a command-line chat with a compressed
  model, a GGUF file or an `ollama:` reference (optionally speculative)
- `examples/mnist/` — the real end-to-end MNIST benchmark above,
  kept separate from `tests/` (needs network access, takes tens of
  seconds) rather than part of the fast/deterministic suite
- `examples/tinyshakespeare/` — the transformer capstones above, same
  reason kept separate from `tests/` (network access, minutes not
  seconds)

## Documentation

- **[The website](https://v-b0.github.io/KansaiML/)** — the benchmarks, the exact results and how to start,
  in the app's own look (built from [`site/`](site/README.md) into `docs/`, served by GitHub Pages).
- **[CHANGELOG.md](CHANGELOG.md)** — what each release brought, and its known limits.
- **[RESULTS.md](RESULTS.md)** — every test the project has run, its bar,
  and how it ended, pass or fail; the bars themselves, frozen before each
  run, are in [KANSAI_PROTOCOL.md](KANSAI_PROTOCOL.md).
- **[research/](research/README.md)** — the findings, benchmarks, failures
  and corrections, prior art and a draft paper outline, in one folder.
- **[DEVLOG.md](DEVLOG.md)** — the complete engineering record: design
  rationale, every benchmark with its actual numbers, bugs found and
  how, and the honest limitations of everything listed above.
- **[SECURITY.md](SECURITY.md)** — how to report a vulnerability, how
  collaboration is protected, and its known limits.
- **[PRIVACY.md](PRIVACY.md)** — what KansaiML collects (nothing) and
  what a run's host learns about the machines that join it.
- **[packaging/README.md](packaging/README.md)** — every way to install,
  and what publishing and signing a release take.

## Contributing

Help is welcome, most of all with:
- a **CUDA backend**, so the same models train on NVIDIA GPUs;
- **faster matrix products** on Apple GPUs, where most of the remaining gap to MLX is;
- **more Hugging Face architectures** in `kansai.hf`;
- **replication reports**: `python3 tests/exactness_check.py` on your Mac shows whether it gives the same training
  bits as the M4 Pro every result comes from.

[CONTRIBUTING.md](CONTRIBUTING.md) explains how to build, how to check that a change keeps the bits, and the rules
every result here follows. A clone holds no models or datasets; bring your own.

## License

Apache License 2.0 — see [LICENSE](LICENSE). The compiled extension
includes nanobind (BSD 3-Clause) and tsl::robin_map (MIT), whose notices
are in [python/kansai/THIRD_PARTY_NOTICES.txt](python/kansai/THIRD_PARTY_NOTICES.txt)
and ship with every build.
