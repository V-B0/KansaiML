# Contributing to KansaiML

Thanks for looking. KansaiML is a deep-learning framework for Apple-silicon Macs, built in the open and measured as it
goes. It is meant as an alternative to MLX and PyTorch-MPS for training on a Mac, not a replacement for PyTorch. Two
things make it different, and every contribution keeps both:

- **Evidence over claims.** A speed or quality claim is measured, against a bar written down before the measurement,
  and reported whichever way it goes ([`RESULTS.md`](RESULTS.md), [`KANSAI_PROTOCOL.md`](KANSAI_PROTOCOL.md)).
- **Exact by design.** The same computation gives the same bits every time it runs. A faster kernel has to reproduce
  the bits of the ops it replaces, or say clearly that it is a new op.

## Where help matters most

1. **A CUDA backend.** KansaiML runs on Apple silicon and, on the CPU, on Linux. A CUDA backend would let the same
   models train on NVIDIA GPUs. The Metal backend (`backend/metal/`) shows the contract:
   - products as an fma chain over k in order, so they give the CPU's bits;
   - low-precision ops computed as the float32 op on upcast inputs, rounded once;
   - fused kernels that round each step as the separate ops would.

   Unified memory lets the Metal path run in place on CPU tensors; CUDA needs device memory, which touches `Storage`.
   It is a large piece of work, so **open an issue first** to agree on the design.
2. **Faster products on Apple GPUs.** In LoRA fine-tuning of Qwen2.5-0.5B, matrix products are about 88 % of a
   training step and run at about 5.3 TFLOP/s (`gemm_lp` in `backend/metal/src/TrainKernels.mm`). This is the gap to
   MLX. DEVLOG's "MP1" section lists what was tried, including what didn't work.
3. **More Hugging Face architectures** in `kansai.hf` (Llama, Mistral and Qwen2 today), each checked against
   `transformers` in float32 the way `tests/test_hf_llama.py` checks Qwen2.
4. **Replication on your Mac.** Every result so far comes from one M4 Pro. Running the exactness check below on another
   chip, and reporting the output in a [replication report](.github/ISSUE_TEMPLATE/replication_report.md), is real
   evidence: it shows whether a second Mac gives the same bits.
5. **Docs and examples**, especially a newcomer's cold read of the README: what was unclear?

Small fixes don't need an issue first. Anything that changes an API, a file format or a kernel does.

## Set up

Requirements: CMake ≥ 3.18, a C++17 compiler, Python ≥ 3.9 with `numpy` and `nanobind`. Apple silicon for the GPU paths.

```bash
python3 -m pip install --user nanobind numpy
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The extension lands in `python/kansai/`, so tests and examples run straight from the source tree.

## Check your change

**The test suite.** It is fast, deterministic and offline. Every file must pass:

```bash
for f in tests/test_*.py; do python3 "$f" || echo "FAILED: $f"; done
```

**The training bits.** If you touched kernels, autograd, ops or the optimizers, check that training still gives the
same bits. Save this Mac's fingerprints before your change, then compare after it:

```bash
git stash && cmake --build build -j && python3 tests/exactness_check.py --save /tmp/kansai_before
git stash pop && cmake --build build -j && python3 tests/exactness_check.py --compare /tmp/kansai_before
```

Run with no arguments, it compares with the M4 Pro's published reference. The CPU's fixed-order modes (`fixed`,
`fixed-neon`) should match it on any Mac; the other modes may differ on another chip. If your change is *meant* to change bits, say so in the pull
request and explain why.

## The rules a change follows

**Tests**
- A new op or kernel is checked against an independent reference: float64 NumPy for values, float64 or central
  differences for gradients.
- A GPU fast path's test asserts that the kernel actually ran (`core.set_gpu_profiling(True)`, then the names in
  `core.gpu_profile()`). A silently failing kernel once made a check pass by falling back to the slow path.
- A training test asserts that held memory stays flat across steps (`core.storage_bytes()`): a fixture too small to
  show growth once let a leak through.

**Exactness**
- Float32 results don't change unless that is the point of the change.
- A fused or low-precision kernel reproduces the separate ops' roundings bit for bit, and its test compares the bits
  directly. Fused attention is the one exception: a new op, with its own tests against float64.

**Benchmarks**
- Compare with MLX and PyTorch-MPS in their standard recipes, and set every optimizer option explicitly. For example,
  MLX's `AdamW` has no bias correction by default.
- Measure memory with each framework's own counter (for Kansai, `core.storage_bytes()` with `KANSAI_CACHE_MB=0`).
- Use fresh processes, more than one seed, and the medians. Report the runs that went badly too.

**Claims**
- A result that goes into the README or RESULTS.md is pre-registered: its bar is written into KANSAI_PROTOCOL.md,
  marked FROZEN with the time from the clock, before the measured run. Corrections go next to the original, never
  over it.
- Prior art is credited. Nothing here is called a "first".

**What the repository holds**
- Source, tests, docs, and results as JSON and logs.
- Never models, checkpoints or datasets: `.gitignore` keeps them out, so a clone is a clean slate. Keep yours outside
  the tree and link to where others can get them.

**Security and privacy**
- KansaiML collects nothing.
- Machines that join a run receive data in fixed formats, never code to run.
- Don't add telemetry, auto-updates or anything that phones home.
- Report vulnerabilities privately, as [`SECURITY.md`](SECURITY.md) describes, not in a public issue.

## Pull requests

- One logical change per pull request, with a message that says why, not only what.
- Fill in the [checklist](.github/pull_request_template.md): tests, exactness, numbers where you claim speed.
- Notable changes get a short entry in [`DEVLOG.md`](DEVLOG.md): what changed, what was measured, what didn't work.
- If an AI assistant wrote part of the change, say so, and make sure you have run every check it claims.
- C++ is C++17; Python stays compatible with 3.9 (the macOS system Python). Comments explain why the code is the way it
  is, especially where it's that way for exactness.

## License

KansaiML is Apache 2.0 ([`LICENSE`](LICENSE)). By contributing you agree that your contribution is licensed under it,
and that you have the right to submit it. Code from elsewhere needs a compatible license and its notice in
[`python/kansai/THIRD_PARTY_NOTICES.txt`](python/kansai/THIRD_PARTY_NOTICES.txt).

Be kind in issues and reviews. Everyone here is trying to get the numbers right.
