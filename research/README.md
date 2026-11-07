# KansaiML research folder

This folder gathers, in one place, every report, finding and benchmark from KansaiML's pre-registered research
period (2026-10-18 to 2026-11-05). It is the working basis for a paper.

Nothing here is a new measurement. Everything is copied or condensed from three source documents in the repository
root, which remain the ground truth:

- [`RESULTS.md`](../RESULTS.md): the curated ledger of every test, its frozen bar and its outcome.
- [`KANSAI_PROTOCOL.md`](../KANSAI_PROTOCOL.md): each test's bar, written and marked *FROZEN* before the test ran,
  followed by its result paragraph.
- [`DEVLOG.md`](../DEVLOG.md): the chronological narrative, including development measurements that had no bar.

If this folder and those documents disagree, the documents win. Please report the disagreement; the list of
inconsistencies already noticed is at the end of [`findings.md`](findings.md).

## How to read this folder

| File | What it holds |
|---|---|
| [`timeline.md`](timeline.md) | Dated milestones, one line each, oldest first. |
| [`findings.md`](findings.md) | Every test in RESULTS.md's "Every test" table (111 rows), grouped by theme: question, frozen bar, verdict, key numbers, pointer. Failures are kept. |
| [`benchmarks.md`](benchmarks.md) | Every speed, memory, I/O and accuracy table, copied with its conditions and run-to-run spread. |
| [`failures_and_corrections.md`](failures_and_corrections.md) | Dead ends, failed bars, voided runs, claims taken back, and what each taught. |
| [`prior_art.md`](prior_art.md) | Related work the sources cite, and how KansaiML's work relates to each. |
| [`data_index.md`](data_index.md) | Test ID → scripts → raw result paths under `experiments/protocol/results/`. |
| [`paper/outline.md`](paper/outline.md) | A draft paper outline: title, abstract, sections, evidence per claim, threats to validity, missing evidence. |

Suggested order for a first read: this file, then `findings.md` (skim the theme summaries), then `failures_and_corrections.md`,
then `paper/outline.md`.

## What KansaiML is

KansaiML is a deep-learning framework for Apple-silicon Macs, with a C++ core, a Python front end, a CPU backend
(Accelerate, plus its own NEON and SME kernels) and a Metal GPU backend. Its distinguishing property is bit-exact
computation: training gives the same bits on every run and thread count tested, an optional fixed-order mode defines
every matrix product as one chain of fused multiply-adds, and an optional batch-invariant mode gives a token the same bits
alone or in a batch. On top of that it has low-precision paths (bfloat16/float16 training with fused GPU kernels,
K-quant inference kernels, a reproducible Q4_K quantizer), runs very large mixture-of-experts models from an SSD
(Kimi K2, 1.026 T parameters at 2 bits, at about 0.08 tokens/s on this laptop), and ships tools that use exactness to
check work: step receipts, a proof that a sampled answer follows a public seeding rule, byte-compared expert results
from untrusted servers, content-addressed training lineage, and a one-step referee for disputed training. It also
has a safe data container (hyperzip, `.hzip`) and "knowledge files" built from n-gram counts. Most of the underlying
ideas exist elsewhere, often on CUDA; [`prior_art.md`](prior_art.md) says which parts are independent re-implementations.

## The machine

Everything ran on one Apple M4 Pro laptop with 24 GB of unified memory and a 16-core GPU, on macOS 15.6
(as recorded in VC1 and in compiler step 1). Large model files lived on a 2 TB SanDisk Portable SSD connected over
10 Gb/s USB, measured at about 0.70 GB/s sustained reads (0.627 GB/s on Kimi K2's own file) and 0.21–0.23 GB/s
writes. The internal disk read at 3.6–5 GB/s in bursts and fell to about 3.2 GB/s within about 40 s in one test (R2d).

The machine was not dedicated. Another large process (about 11 GB resident) normally ran beside the experiments. It
was paused for some runs, with the owner's go-ahead, and each test says which. It affected at least one result
(T2b's S figure) and is a standing threat to validity for timings.

## Research rules

- **Bars frozen before runs.** Each test's pass bar is written in KANSAI_PROTOCOL.md, marked FROZEN with a timestamp,
  before the run. Later edits are logged below the block as amendments, never silently.
- **Results reported whichever way they go.** Of the 111 ledger rows, 46 are FAIL against their frozen bar.
- **A bar is never moved after seeing data.** Where a bar turned out too strict or too loose (C7, R2b, UL1), the verdict
  stands and the problem is written next to it.
- **Corrections in the open.** A wrong claim is taken back with the wrong number kept beside the right one
  (RESULTS.md "Corrections").
- **Controls and audits.** Shuffled-text controls, dense-twice controls, validity audits and bit-identity checks are
  part of the bars; several caught real bugs.
- **Voided runs are recorded,** with the cause, and rerun unchanged.

## How the work was done

The code and documents were written largely with an AI coding assistant (Claude) under the owner's direction. The owner
chose the directions and the research questions, approved downloads and pauses of the other large process, and decided
what ran next. Every result is a measured run with its bar frozen beforehand. In DEVLOG.md and KANSAI_PROTOCOL.md,
"I" is the assistant writing and "the owner" is the person who directs the project.

This matters for review. The same assistant wrote the code under test, several references it was checked against
(for example the float64 reference models of R2a–R2g), and the bars. A shared misreading can hide in both code and
reference; R2g states this limit explicitly. Independent reproduction is therefore the most valuable next evidence.

## Scale, in one paragraph

The models trained from scratch are small: 0.8 M to 124 M parameters (GPT-2 small in MP1a). Qwen2.5-0.5B was
fine-tuned from its real checkpoint (MP1b). The large models (DeepSeek-V2-Lite 15.7 B, Qwen3-30B-A3B, GLM-4.7-Flash, Kimi K2
1.026 T) are pre-trained, quantized files that were run, checked, or fine-tuned with adapters, not trained. Every
result is about this scale and this one machine unless it says otherwise.

## Open evidence (see `paper/outline.md`)

- **MP1, done:** KansaiML passed both comparisons against MLX and PyTorch-MPS: GPT-2 small from scratch (MP1a) and
  Qwen2.5-0.5B fine-tuned with LoRA (MP1b), at 0.91× and 0.87× compiled MLX's speed, 1.36× and 1.23× PyTorch's, in
  about half the memory, with equal validation losses. Open: closing the speed gap to MLX (profiled: rank-8 products).
- **VC1 bar B:** do two different Macs give the same bits? The kit and a GitHub Actions workflow targeting a `macos-15`
  runner (a virtual Apple M1) are ready; the owner has no second Mac.
- **Training across machines:** both methods tested at small scale failed (DL1, VC4) at matching single-machine quality.
  CR1 tests the other half, whether untrusted machines' work can be checked and combined exactly: its local bars pass
  (a lazy worker caught; NEON workers give SME's bits), and the run on four GitHub M1 runners waits for the owner's push.

## Raw data

Raw JSON and logs are in `experiments/protocol/results/` (593 MB, 78 entries) and `experiments/protocol/logs/`.
They are not copied here; [`data_index.md`](data_index.md) maps them to tests. Some witnesses, proofs and caches are
outside the repository under `~/KansaiData/` or on the external SSD; the index says which.
