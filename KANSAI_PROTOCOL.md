# The Kansai Protocol

*Draft v0 — 2026-10-18. Status: **design**. Nothing in this document is implemented except where marked "built". Every number is either measured on the author's machine (marked **measured**), taken from a cited paper (marked **cited**), or the author's own arithmetic/estimate (marked **estimate**).*

---

## 0. What this is, and what it is not

The Kansai Protocol is the plan to evolve KansaiML from a framework into a *protocol*: a written specification, a reference implementation, and a conformance test suite for **a sparse, SSD-resident, lazily-initialized parameter space of up to one trillion slots, trained and run on a single consumer machine**, plus a small gradient-trained "thinking core" that reads it.

It has two tracks:

| Track | Goal | Honest status |
|---|---|---|
| **A. The Protocol** | A trillion-slot sparse store + small core, trained and run on one Apple Silicon laptop, with exact (bit-reproducible) results | Designed. Plausible. Not built. |
| **B. Dense-1T research track** | Find out whether a *dense* 1T-parameter model could be trained on this machine, by testing each required "miracle" separately | Designed as five pass/fail gates (section 6). Gate 1(a) was run at two sizes and met its kill condition (2026-10-18); the track is **on hold**. A different framing, the *Scaling Case* (section 8), replaces "train it here" with "show it would work on a better machine". |

**What we will not claim.** We will not say "a 1T model trained on a laptop" unless the model is dense and trained. A trillion-slot sparse store is a *trillion-slot sparse store*, and will be described as such. A model trained on 10⁹ tokens holds at most ~10⁹–10¹⁰ bits of information however many slots it has; we will report the **fill fraction** next to every parameter count.

**What exists today (built, tested, measured):** ten dtypes; packed 4/8-bit weights used without expansion; a GGUF/Ollama reader with native K-quant kernels (Q3_K–Q6_K), verified against llama.cpp (top-1 agreement 40/40, log-probability differences 0.0009 mean on a 14.8B model); batch-invariant (bit-identical) kernels; exact speculative decoding; a Llama/Qwen runtime and tokenizers; a spinning thread pool; `MonarchLinear`. 48 test files pass. See `DEVLOG.md`.

---

## 1. The ledger: four conserved quantities

Every "impossible" claim breaks one of four things, and every working trick trades among them.

1. **Bits.** A model cannot hold more knowledge than the data/verifier signal that went into it (~2 bits of capacity per parameter is the rule of thumb).
2. **FLOPs.** Training costs ≈ 6 × (active parameters) × (tokens).
3. **Bytes.** Anything not in RAM must stream through the SSD (≈3–5 GB/s) — and every byte written wears it.
4. **Time.** One machine-year ≈ 3×10⁷ s.

Tricks and what they trade: approximation (accuracy ↔ bandwidth); indexing (storage ↔ compute); distillation (teacher time ↔ learner time); speculation (compute ↔ latency); a swarm (latency ↔ capacity); seeds + coefficients (compute ↔ bandwidth).

**The adversary argument (and its loophole).** Computing `W·x` *exactly* for an arbitrary dense `W` must read every entry of `W` (otherwise an adversary changes the unread entry). So "dense 1T" costs ≥10¹² reads per token. The loophole: accept bounded error (sparse activations) or restrict `W` (structure) — both change what "dense" means.

---

## 2. The Kansai formula

Symbols: `N` slots, `N_w` written slots, `c≈2` bits/slot capacity, `N_core` core parameters, `r` loop count, `ℓ` memory lookups per token, `p` parameters per looked-up row, `D` tokens, `B` tokens per batch, `R·η` sustained FLOP/s, `BW` SSD bandwidth, `a` active fraction, `L` routing locality.

```
Cost / token     F      = 2·(N_core·r + ℓ·p)

Training time    T      = max( T_comp , T_io )
  D_eff                 = D / (m·s)                     m = optimizer factor, s = data-selection factor
  T_comp                = 6·(N_core·r + ℓ·p)·D_eff / (g·R·η)    g = model-growth factor
  T_io                  = (D_eff / B) · b · N·U / BW             U = 1 − exp(−a·B·(1−L))   # union of touched params in a batch
                                                                  b = bytes moved per touched parameter

Fill             τ      = c·N_w / Σ_i ( r_i · h_i )     # r_i tokens/s of channel i, h_i bits/token
                 φ(t)   = 1 − exp(−t/τ)                  # 63 % full after τ, 95 % after 3τ

Useful reach     K      = G·φ·c·N_w + β·S_datastore     # G = fraction of written bits that generalize; S = retrieval tokens

Kansai bound     N_active ≤ ( R·η · m·s·g · T ) · h / ( 6 · c·N )     # a gradient-trained core that must also FILL the store

Contract         output is bit-identical at any batch size / thread count
```

**Consequence of the Kansai bound (estimate).** To fill 10¹² slots (2×10¹² bits) in 90 days with the optimistic multipliers, a gradient-trained core must have only **~4–15 M** active parameters; in a year, ~60 M. So a core that is also the filler is tiny. The design therefore uses **two engines** (section 3).

**Dense-1T arithmetic (estimate).** Speed-up needed to train a dense 10¹² model in one year, versus today's ~0.9 TFLOPS sustained path:

| Training tokens | Speed-up needed | after known ~3.5× (optimizer + growth) |
|---|---|---|
| 10⁹ | 212× | ~60× |
| 10¹⁰ | 2,100× | ~600× |
| 10¹¹ | 21,000× | ~6,000× |
| 2×10¹² (enough to fill it) | 420,000× | ~120,000× |

The "miracle stack" that would cover the first three rows: all engines usable for training (~18×) × stable 4-bit/int8 compute (~3×) × 99 % activation sparsity (~100×) × known multipliers (~3.5×) ≈ **18,000×**. With it: 10⁹ tokens in ~4 days, 10¹⁰ in ~6 weeks, 10¹¹ in ~14 months. Each factor is unproven at its target value; section 6 tests them one by one.

### The FLOP ledger (added 2026-10-18, after Gate 1(a))

Every lever below lowers the 6·N·D cost of training. Factors are **estimates** (literature recalled from memory, not re-checked) unless a Kansai measurement is named. They do not multiply cleanly; treat the product as an upper bound.

| Lever | Acts on | Realistic factor | Evidence / status |
|---|---|---|---|
| Selection and de-duplication (hyperzip recipes, section 9) | D | 2–5× (cited) | **measured**: C7 failed on WikiText-103 (lowest-loss 20 % is 1 % worse than random); not counted |
| Start from a trained model (prune/distill, upcycle) | D | ≥10× on tokens; changes the claim (not from scratch) | cited only |
| Model growth (train small, expand, repeat) | D·N | 2–5× | cited only |
| Int8 / lower-precision compute | hardware | 2–4× | Gates 2–3 |
| Better optimizer / architecture | D | 1.3–2× | cited only |
| Structured weights (`MonarchLinear` exists) | N | 1–3× | partly built |
| Fewer *active* parameters (memory layers, MoE) | N_active | 20–100× per token | Track A; not a dense factor; Gate P1 |
| Activation sparsity | N_active | ~1× at no quality loss | **measured**: Gate 1(a) failed at S and M |

**The square-root law.** For a fixed compute budget C the compute-optimal dense size satisfies C ≈ 120·N² (using D ≈ 20·N), so N grows only as √C. This machine for a year (≈2.7×10¹⁹ FLOPs) supports N ≈ 0.5 B. A combined 50–100× on the dense path (every lever at its optimistic end) gives ≈ 5 B. Reaching 10¹² needs ≈ 4×10⁶× the compute, not 100×. Lowering FLOPs for a *dense* model therefore moves the target from ~0.5 B to a few billion parameters; only cutting the *active* parameters (Track A) reaches 10¹² total slots.

**Planning case after Gate 1(a).** With activation sparsity removed, the stack is engines ~18× × low-precision ~3× × known multipliers ~3.5× ≈ **190×** (estimate, all of it unproven). Against the table above this is ~1 year for 10⁹ effective tokens and ~11 years for 10¹⁰.

---

## 3. Structure of the Protocol (Track A)

```
 L6  Protocol        signed, verifiable deltas · snapshots/branches · conformance suite · determinism contract
 L5  Bit sources     streamed text (never stored) · compiled/verified knowledge · code & math with verifiers (expert iteration)
                     · optional slow 1T teacher run overnight for high-value data
 L4  Sleep           replay / distillation of memory into the core in idle time · log compaction = consolidation
 L3  Planner         joins many thoughts' queries against pages (each page read once) · deterministic prefetch
                     · topic-phased training (working set in RAM) · tiered precision
 L2  Thinking core   50 M – 1 B params, gradient-trained: looped + structured (Monarch/BTT) blocks, hybrid linear-attention
                     state (constant-memory context), entropy-adaptive patches; reads L1 through gated lookups
 L1  Ingest engine   hash n-grams → deterministic addresses; write by count / delta rule; surprise-gated; coalesced in RAM,
                     flushed sequentially; no gradient, no big model  (fills the store at data-read + disk speed)
 L0  Address space   10¹² slots, thin-provisioned. Unwritten slot = hash(address, master seed). Log-structured pages on SSD.
```

### 3.1 Address space and the lazy seed
The space has `N = 2⁴⁰` slots. The value of a slot that has never been written is **defined** as `f(hash(address, master_seed))` — a deterministic pseudo-random default. It costs zero storage until training writes it. The trillion-slot network therefore exists in full from step 0; storage holds only what was learned. (This is the legitimate form of the "master seed": the seed fixes the starting point; knowledge arrives by writes.)

### 3.2 Pages and the store (v0 draft)
- Page: 4 KiB; a header (page id, version, tier/precision code, CRC32C); rows with per-row scales.
- Log-structured merge store: writes are appended; background compaction merges. Compaction is the sleep-time consolidation.
- Tiers: hot rows 4-bit in RAM; cold rows ~2-bit, entropy-coded, on SSD.
- Immutable snapshots; branching is free; "switching tables" = switching branch.
- Silent bit-rot is real on SSDs: every page carries a checksum; reads verify.

#### 3.2.1 Reference implementation (**built**, 2026-10-18)
`python/kansai/slotstore.py`, tested by `tests/test_slotstore.py` (NumPy only; the executable specification, not tuned for speed).
- **Lazy seed.** An unwritten slot is `seeded_normal(master_seed, address)`: element `(slot, j)` is the centred sum of twelve 16-bit uniforms taken from three counter-based splitmix64 hashes of `(seed, (slot·dim + j)·3 + k)`. Only integer arithmetic and exact power-of-two divisions precede the final float64 multiply and float32 cast, so it is **bit-identical on every IEEE machine and independent of batching**. Checked against an independent plain-Python implementation (addresses up to 10¹²), for batching independence, and statistically (1 M values: mean +0.0002, standard deviation 1.0006, excess kurtosis −0.10, tails cut at ±6; neighbour correlation < 0.01).
- **Fields.** Each slot holds named fields: `w` (seeded) and Adam's `m`, `v` (start at zero). Optimizer state therefore exists only for slots that were ever written.
- **Records.** A page (default 64 slots) is a log record holding **only the slots of that page ever written** (local ids plus all fields), with a CRC-32; rewriting a page appends a new record and never modifies the old one. Memory holds an index page → (offset, size). *Design change forced by the first test:* the first version wrote whole pages, so 60,000 scattered writes cost 737 MB; with sparse records they cost 12.8 MB (58× less) for the same content.
- **Commits.** `commit()` fsyncs the log and atomically replaces `commit.json` with the committed length. On opening, anything after that length (a crash mid-write, a torn tail) is discarded; a bad checksum, a short log or a missing commit record *inside* the committed region raises an error.
- **Snapshots and compaction.** The log is append-only, so a snapshot is a committed length and `restore` returns to it. `compact()` rewrites only the newest record of every page (5.75 MB → 0.10 MB in the training test; contents unchanged).
- **Determinism.** Pages in a write batch are appended in sorted order; two identical runs produced identical log bytes.
- **Level-1 evidence so far:** a store declared at **10¹² slots** (64 TB as float32 weights alone) holds 60,000 written slots in 12.8 MB; untouched slots read as their seed; 60 Adam steps (weights **and** optimizer state, with repeated ids in the batch) are **bit-identical** to the same steps on a dense in-memory table; restoring a snapshot, and closing then reopening mid-training, both reproduce the uninterrupted run exactly.
- **Not done:** concurrency (one writer assumed), fp16/4-bit slot formats, per-row scales, tiers, a C++ implementation and any SSD measurement (P2), prefetch, the planner, the memory layer reading through this store (P1-lite uses a dense table in RAM).

#### 3.2.2 The fast engine, reference version (**built**, 2026-10-18)
`python/kansai/countmemory.py`, tested by `tests/test_countmemory.py` (NumPy only): the hashed n-gram **count memory** that P3-lite uses and the Protocol's L1 describes. Orders 1–4 by default; per order a table of saturating 16-bit pair counts indexed by a seeded splitmix64 hash of (context, next token) and a table of 32-bit context totals; `p_mem(y | context)` is the pair count over the context total at the longest context seen. Ingest is counting: no gradient, block-wise, bit-identical for any block size.
- **Tested:** counts match a plain-dictionary reference on 398 of 400 random queries (the two misses are hash collisions in the deliberately small test tables) and are conserved exactly; tables are identical for block sizes 777 and 4M and differ by hash seed; **removing a document restores the tables bit for bit** (exact forgetting), and removing text that was never added is refused; a cell pushed past 65,535 saturates and is counted in `.saturated` (exact subtraction is only guaranteed while that count is zero); on a synthetic low-entropy Markov source the real-text memory assigns the true next token a mean log-probability of −1.73 against −3.69 for uniform, while a memory built from the same text *shuffled* gets −15.15 (the gain comes from token order).
- **Pipeline for P3-lite (written, not yet run):** `p3_prepare.py`, `p3_score_core.py`, `p3_memory_eval.py`, `p3_analyze.py`, driver `run_p3.sh`. A smoke test on synthetic data with a knowledge-free stand-in core gave a 46 % gain for the real memory and 1.2 % for the shuffled one (the 1.2 % is unigram statistics; against a real core the control must stay below 1 %).
- **Not done:** the tables live in RAM, not in the slot store; no vector (delta-rule) slots; no C++ version; no ingest-speed tuning (the figure will be measured in P3-lite).

### 3.3 Queries and learning
- **Query:** a batch of addresses in; payloads out. The planner groups by page, reads each page once, sorted.
- **Deterministic addressing:** addresses depend only on tokens (Engram-style), not on hidden state, so the next stretch of rows can be fetched in advance and SSD latency hidden. (MoE routing depends on hidden states and cannot be prefetched this way.)
- **Learning:** local rules (counts, delta rule) on touched rows only, gated by surprise (Titans-style / predictive coding). Cost per step does not grow with `N`.

### 3.4 Determinism contract
Outputs are bit-identical regardless of batch size, thread count or draft strategy. **Built** for the K-quant kernels (integer block totals are exact; one fixed float sequence), asserted by `tests/test_kquant.py`. The Protocol extends the contract to the store's read path.

### 3.5 Deltas and verification (for later; useful at K = 1)
A "delta" is a set of page changes with its own tests (code runs, math checks, facts with sources). A delta is accepted only if its tests pass. Content-addressed, signed, topic-partitioned address ranges. Community inflow multiplies the fill rate (100 contributors → ~89-day τ in the formula) — but the Protocol must be **useful with a single user first**.

---

## 4. What the research found (to date)

Cited results (author-reported unless noted; see Sources):

| Idea | Result |
|---|---|
| Engram (DeepSeek, Jan 2026) | hashed N-gram lookup memory as a second sparsity axis; deterministic addressing allows host/SSD offload; scaled to 27B |
| Memory layers at scale (Meta) | up to 128B memory params / 1T tokens; beat dense models with >2× compute; gains concentrate on facts |
| PEER (DeepMind) | >1M tiny experts via product keys; better per-compute than dense/coarse MoE |
| Trillion-token datastore | smaller model + datastore beats larger model on knowledge tasks; no plateau at 1.4T tokens |
| SSD-resident experts (SGLang, Aug 2026) | 284B MoE ≈1.9 tok/s, a Q2 Kimi-K3 ≈0.29 tok/s on a 32 GB PC + 2 TB NVMe (one report) |
| TEAL | 40–50 % training-free activation sparsity; 1.53–1.8× decode |
| SeedLM | weights as seed + coefficients: 3–4 bit on Llama-3 70B; compute↔bandwidth |
| DFloat11 | lossless bf16 → ~70 % size, bit-identical |
| BitNet b1.58 2B4T | native ternary, 2B on 4T tokens, parity with similar-size models |
| Compute Better Spent (BTT/Monarch) | matches dense ViT with 3.8× less compute; init/LR scaling critical |
| Recurrent depth (Huginn) | loops help reasoning (ARC-E 35→70) much more than knowledge (MMLU 24→31) |
| Kimi Linear | 75 % less KV cache, up to 6× decode at 1M context |
| Titans | memory updated at inference, driven by surprise |
| Muon | ~2× compute efficiency (authors' own scaling runs; we assume 1.5×) |
| Model growth (Gstack) | 54.6 % speed-up at 7B scale (→ ~1.9×) |
| BabyLM 2025 | architecture/objective and teacher interaction help; curriculum mostly did not |
| Verifier-based RL / search | beats distilling search traces; a 7B verifier-guided model beat a 72B by 8.6 % |
| DiLoCo / INTELLECT-1 | 10B model trained across the globe with 500–2000× less communication; downstream scores lagged in a later study |
| Hypernetwork adapters (Text-to-LoRA) | adapter generated in <1 s from a description |
| Hardware | M4 SME ≈ 2.3 FP32 TFLOPS achievable; Neural Engine ≈ 19 FP16 TFLOPS (inference-oriented) |

**Prior art, plainly.** DeepSeek and Meta have shown memory-plus-sparsity at datacenter scale; SGLang has shown SSD-resident experts on consumer hardware. The Protocol is not first. Its claim is a *Mac-native, exact (bit-reproducible), open, single-person, measured* implementation with a written specification.

**Corrections to earlier statements in this project (kept on purpose):**
- Data-selection factor: the strong evidence is for vision; none found for LLM pretraining → use ~1.1×, not 2.5×.
- Curriculum learning: not counted (BabyLM).
- Muon: 1.5× central, not 2×.
- "Batching 16–32 parallel chains of an MoE gives ~10 tok/s" was wrong: expert unions saturate; batching pays only at ≳500 tokens (minute-long steps).
- **"Sparse activations make weight updates sparse, fixing SSD wear" was wrong at large batch** (see Gate 4): with 99 % activation sparsity, a batch of 1,000 tokens still touches 99.99 % of neurons.

### 4.1 Verification pass and prior art (2026-10-18)

Claims that earlier sections made "from memory" were checked against sources by web search (abstracts and secondary summaries, not full papers; the ones marked *secondary* should be re-read before they are quoted).

| Claim | What the sources say |
|---|---|
| Memory layers scale | Berges et al., *Memory Layers at Scale* (ICML 2025): trainable key-value lookup layers added to dense models; scaling laws with up to **128B memory parameters** pretrained to 1T tokens against base models up to 8B; they beat dense models with over twice the compute and MoE models at matched compute and parameters, with the largest gains on factual tasks. *Secondary:* a 1.3B memory model approaching Llama-2-7B at about 10× less compute. |
| Product-key retrieval at a million experts | He, *Mixture of A Million Experts* (PEER, 2024): over a million single-neuron experts retrieved by product keys; better performance-compute trade-off than dense feed-forward layers and coarse MoE. |
| Hashed n-gram memory | DeepSeek-AI and Peking University, *Conditional Memory via Scalable Lookup* (Engram, arXiv 2601.07372, January 2026): O(1) hashed n-gram embedding lookup as a second sparsity axis next to MoE, with a U-shaped scaling law for splitting parameters; a 27B model. *Secondary:* the benchmark gains quoted in blog summaries. |
| n-gram counts help neural models | Liu et al., *Infini-gram*: unbounded n-gram model by suffix array over up to **5 trillion tokens**, about 7 bytes per token, indexes on disk, millisecond latency; it complements neural LLMs and lowers their perplexity. |
| Huge sparse tables on SSD already exist | Recommender systems: Baidu's AIBox (CTR models with about **10 TB** of parameters on SSDs behind GPUs), NVIDIA HugeCTR's hierarchical parameter server, Persia (scaling to **100 trillion** parameters, more than 99.99 % in the embedding layer). No source found for one-node trillion-parameter training; AIBox is the closest. |
| Algorithmic progress | Ho et al., NeurIPS 2024: compute needed for a fixed language-modelling performance halved about every **8 months** (90 % interval 2–22 months), from 200+ models on Wikitext and Penn Treebank, 2012–2023. So 10,000× is about 13 halvings: roughly 9 years at the median, 2–24 years across the interval. |
| Speedrun | The NanoGPT speedrun (GPT-2 124M to validation loss 3.28 on FineWeb, 8×H100): about 45 minutes (llm.c, 2024) to about 3 minutes by January 2025 (Muon, QK-norm, ReLU², FlexAttention, FP8 head), about 2 min 20 s by mid-2025. A later "under 90 s" figure comes from a secondary blog and is unverified. |
| Perplexity-based data pruning | Marion et al. 2023: perplexity of a reference model beat costlier metrics; the **middle** of the distribution did best; keeping the middle 50 % gave about **1 %** better perplexity than no pruning. Ankner et al. 2024: a 125M reference model improved a 3B model's average downstream score by up to 2.04 points. |
| Language models as compressors | Delétang et al., ICLR 2024: Chinchilla 70B, trained mostly on text, compresses ImageNet patches to 43.4 % and LibriSpeech to 16.4 % of raw size; the raw rate does not count the model's own size. No text figure was retrieved; the 8–10:1 text numbers in section 9 remain "from memory" apart from our own C2 measurements. |
| Pooled open training | INTELLECT-1: 10B parameters, 1T tokens, up to 14 nodes from 30 providers across 3 continents, DiLoCo. BLOOM: 176B parameters, about 1.08 million GPU-hours (secondary: 384 A100s for 3.5 months). |

**What this changes.**
1. **C7's bar was unrealistic.** The published perplexity gain from the best pruning recipe is about 1 %. We froze a 5 % bar, so the fail was nearly guaranteed; the measured −1 % (slightly worse than random, inside the seed spread) is consistent with "no effect at this scale", not with a contradiction of the literature. Our median-band arm did not reproduce the published small gain; our regime (curated WikiText, tiny same-size reference, 30 M tokens) differs from theirs.
2. **Novelty must be claimed carefully.** Sparse tables with trillions of parameters on SSD (recommenders), product-key memory layers, hashed n-gram memory (Engram) and n-gram-index interpolation (infini-gram) are all published. What this project can still honestly offer is a **combination and a standard**: a commodity-machine (Apple Silicon) reference implementation; a lazily seeded, thin-provisioned store whose values are bit-reproducible; exact resume, snapshots and verification; a safe data container; pre-registered tests with their failures. It should be described as a reproducible reference implementation with measurements, not as a new kind of model.
3. **P3 (below) replicates known behaviour.** Count memories helping held-out text is what infini-gram reports. A pass is expected; it shows the mechanism works in our setting. It is not a novelty claim.

---

## 5. Roadmap

| Phase | Work | Gate to proceed |
|---|---|---|
| 0 (now → ~2 wk, internal disk) | Gates 1, 2, 4 on small models; slot-scaling curve at small scale (P1) | see sections 6–7 |
| 1 (~4–6 wk, when the 2 TB drive arrives) | SSD measurements (P2); log-structured store with lazy seed, snapshots; Gate 5; topic-phased training | store sustains target I/O and wear |
| 2 (~6–8 wk) | pick a domain with a verifier; generate→verify→train loop; compare with the 7B on pre-registered tasks | beats baseline on held-out checked tasks |
| 3 (ongoing) | spec + conformance suite; delta format; (later) two-machine delta exchange | independent reimplementation passes the suite |

Time estimates are the author's guesses for one person working with an AI assistant, not promises.

**Hardware/decision list for the owner:** buy a ≥2 TB NVMe (Thunderbolt 4/5 or fast internal-class; check the Mac's ports; check TBW rating); approve any download (filename, source, size are stated first); keep experiments ≤ ~6 GB resident while another local LLM server holds ~11 GB on the same 24 GB machine (or unload that model first).

---

## 6. The five gates (Track B: dense-1T)

**Rules for every gate.** Thresholds below are fixed *before* any run. Three seeds minimum; results reported whether or not they pass. Compare against a dense baseline at equal tokens and equal optimizer budget. Log method, seed, and raw numbers in `DEVLOG.md`. A failed gate changes the stack budget (section 2) by the stated fallback — it does not get its threshold relaxed.

Order matters: tests are ordered by leverage × chance of killing the plan.

### Gate 1 — Activation sparsity (worth ~100× of the 18,000×)
- **Claim to test.** A dense-weight transformer can be trained so that ≥90 % (then ≥99 %) of FFN/attention-projection activations are zero per token with negligible quality loss, and a cheap predictor can say *which* are active before their weights are read.
- **Experiment.** (a) Train a small dense baseline and variants with enforced activation sparsity (ReLU²/top-k with straight-through gradient) at 50 %, 90 %, 99 %, at three sizes (≈3 M, 12 M, 50 M params). (b) Training-free check on real models (TinyLlama 1.1B, Qwen2.5-1.5B, the local 7B): perplexity vs magnitude-sparsity. (c) A predictor (low-rank or small MLP) for the active set.
- **Pass.** At 90 %: validation loss within **2 %** of baseline; at 99 %: within **5 %**; predictor recall of activation *energy* ≥ **95 %** at ≤ **5 %** of the layer's FLOPs; and the gap does **not grow** with model size across the three sizes.
- **Partial.** 90 % passes but 99 % does not: the activation factor is ~10×, the whole stack ≈ 1,900× (**estimate**): 10⁹ tokens ≈ 6 weeks, 10¹⁰ ≈ 14 months. The track continues at reduced ambition.
- **Kill.** 90 % costs >5 % loss (activation factor falls to the training-free ~2×, stack ≈ 380×: 10⁹ tokens ≈ 7 months), **or** the gap grows with model size (sparsity cannot be trusted to scale). Either way the dense-1T track is suspended; Track A is unaffected.
- **Needs.** A text corpus larger than the repo's 1 MB tinyshakespeare for the real test (download requires approval; state file/size first). Estimate: 2–4 days.

#### Result of part (b) — training-free sparsity on real models (**measured**, 2026-10-18)
Scripts: `experiments/protocol/gate1b_training_free_sparsity.py`, `gate1b_mixed.py`; raw numbers in `experiments/protocol/results/`. Method: magnitude thresholds per (projection, layer) calibrated on 2,048 tokens, applied to the *inputs* of all four projection kinds, weights untouched; perplexity ratio on held-out Shakespeare and technical prose (3–6 windows × 512 tokens). Baselines: TinyLlama-1.1B bf16 (19.2 / 29.4), Qwen2.5-1.5B bf16 (26.4 / 36.0), Qwen2.5-Coder-7B Q4_K_M (21.7 / 26.7).

| Uniform input sparsity | TinyLlama 1.1B | Qwen2.5 1.5B | Qwen2.5-Coder 7B (Q4_K_M) |
|---|---|---|---|
| 25 % | ×1.03–1.05 | ×1.04 | ×1.01 |
| 40 % | ×1.09–1.10 | ×1.13–1.19 | ×1.06–1.08 |
| 50 % | ×1.22–1.24 | ×1.30–1.59 | ×1.20–1.26 |
| 60 % | ×1.6–1.9 | ×2.1–3.6 | ×1.6–2.1 |
| 70 % | ×4.3–6.3 | ×13–41 | ×5.8–23 |
| 80 % | ×24–36 | ×290–410 | ×110–200 |
| 90 % | ×400 | ×6,700+ | ×14,000+ |

- **Which input breaks first:** `gate_up` (58 % of the parameters). Alone at 90 % it costs ×270–3,400; `qkv` ×6–31; `o` ×1.2–4.7; `down` ×1.3–1.7.
- **Per-kind allocation (qkv, o, gate_up, down targets):** (0.3, 0.6, 0.2, 0.6) reads **1.5× fewer weight bytes** for +5–14 % perplexity on all three models; (0.4, 0.8, 0.3, 0.8) reads 1.9× fewer for +29–100 %; (0.5, 0.9, 0.4, 0.9) reads 2.3–2.4× fewer for ×2.4–22.
- **Reading:** training-free, the usable ceiling here is **~1.5×**, not 100×. This does *not* reproduce the published "40–50 % almost free" claim on these models and texts (at 50 % we see +20 % to +60 %). Possible causes, none tested: out-of-domain text, small calibration set, uniform (not greedy) allocation, quantized 7B, small models being less redundant.
- **What it means for the stack:** the 100× activation-sparsity factor has *no* support from training-free evidence. Published *trained* sparsity (ProSparse: ~89 % for LLaMA-2 7B/13B with comparable benchmark scores, via ReLU substitution and staged regularization; TurboSparse's 90 % claim is from a secondary summary) points to ~**10×**, not 100×. The planning case is therefore the "Partial" outcome below (stack ≈ 1,900×), until part (a) shows otherwise.

#### Gate 1(a) — FROZEN protocol (written 2026-10-18 13:07 CEST, before the first full run; edits after this point are logged below the block, never silent)
- **Code:** `experiments/protocol/gate1a_train.py` (PyTorch/MPS: a test of the *method*; Kansai-native comes only if the gate passes), `gate1a_analyze.py`, driver `run_gate1a.sh` (its last line, which restarts the other large process, was renamed on 2026-11-07 before publication so that it doesn't name the owner's private services; nothing else changed). Data: WikiText-103 raw (train 135.4 M tokens, valid 282,664 tokens), 8,192-token byte-level BPE trained on the first 100 MB of train.
- **Model:** decoder-only, RMSNorm, RoPE, SwiGLU, tied embeddings, sequence 512. Sizes (body parameters = non-embedding): **S** d=128/4 layers/ffn 352 (0.80 M), **M** d=256/6/704 (4.82 M), **L** d=512/8/1376 (25.3 M).
- **Sparsity:** per-token magnitude top-k on the **input of every projection** (qkv, o, gate_up, down), keeping a fraction (1 − s) of entries; the output layer stays dense. **Primary mode: masked gradient** (gradient only through kept entries, so a sparse backward pass exists and the compute budget of the dense-1T plan applies). Straight-through (dense backward) is a reference run only: its backward needs dense input gradients, which caps the compute saving near 3×.
- **Schedule:** dense for the first 10 % of steps, linear ramp of the kept fraction over the next 30 %, target for the final 60 %; evaluation enforces the final target sparsity. AdamW (β 0.9/0.95, wd 0.1), 200-step warm-up, cosine to 10 %, grad-clip 1.0, batch 32 × 512 tokens, lr 3e-3 / 2e-3 / 1.2e-3 (S/M/L). **Identical hyper-parameters, steps and tokens for dense and sparse; no tuning for either.**
- **Budgets:** S 30 M tokens (1,831 steps), M 45 M (2,746 steps), L 45 M (2,746 steps).
- **Runs:** dense, s = 0.90, s = 0.99 at every size; s = 0.50 at S and M (seed 0); straight-through s = 0.90 at M (seed 0). Seeds 0, 1, 2 for S and M; **seed 0 only for L** (declared deviation: L takes ~75 min per sparse run).
- **Metric:** validation cross-entropy over the whole validation set. Gap = (loss_sparse − mean loss_dense) / mean loss_dense, per size, averaged over seeds.
- **Pass:** gap(0.90) ≤ **2 %** and gap(0.99) ≤ **5 %** at every size, no divergence, and the gap does not grow with size: gap(M) ≤ gap(S) + 0.5 pp and gap(L) ≤ gap(M) + 0.5 pp. **Partial:** 0.90 passes, 0.99 does not. **Fail:** 0.90 fails at any size, or the gap grows with size.
- **Declared limitations:** L is one seed and ~1.8 tokens/parameter (under-trained); sparse runs are not tuned; one corpus; the predictor test (part c) is separate and not yet run; PyTorch not Kansai; small widths make 99 % extreme (S keeps ~1 of 128 residual dimensions at 99 %), which is exactly why the trend with size is the criterion.
- **Operations:** a background service of the owner's was paused (with the user's approval) for the duration and is restored automatically when the driver finishes.

#### Result of Gate 1(a) — stopped early, kill condition met (**measured**, 2026-10-18)
The run was stopped by the owner at 15:18 CEST, after all S runs and the M dense and 90 % runs; the M 99 % run was killed part-way and nothing from it is reported. The L runs and M seeds 1–2 were **not run**. Raw numbers: `experiments/protocol/results/gate1a/`, analysis: `python3 experiments/protocol/gate1a_analyze.py`. The owner's background service was paused from about 12:53 to 15:20 and has been restored.

| Size | Sparsity | Seeds | Validation loss (mean ± sd) | Perplexity | Gap vs dense |
|---|---|---|---|---|---|
| S (0.80 M body) | dense | 3 | 4.1759 ± 0.0403 | 65.1 | — |
| S | 50 % | 1 | 4.3461 | 77.2 | +4.07 % |
| S | 90 % | 3 | 4.6446 ± 0.0078 | 104.0 | **+11.22 %** |
| S | 99 % | 3 | 5.1976 ± 0.0096 | 180.8 | +24.46 % |
| M (4.82 M body) | dense | 1 | 3.6424 | 38.2 | — |
| M | 90 % | 1 | 4.1028 | 60.5 | **+12.64 %** |

- **Against the frozen thresholds:** 90 % fails at both sizes (limit 2 %); 99 % fails at S (limit 5 %); the trend rule fails (gap(M) 12.64 % > gap(S) 11.22 % + 0.5 pp). Per the Kill clause of Gate 1, the dense-1T track is suspended. Track A is unaffected.
- **Strength of the evidence:** M is one seed, but the distance to the 2 % limit (about 10 points) is far larger than the dense seed-to-seed spread (about 1 %). The width-trend conclusion rests on two sizes only.
- **Not tested (declared, not excuses):** longer training (the models see 30–45 M tokens), tuned hyper-parameters for the sparse runs, the straight-through reference run, a ReLU-family activation, sparsifying only some projections. These are **post-hoc ideas, not part of the frozen protocol**; if run, they are reported as exploratory and cannot turn this result into a pass.
- **Candidate follow-ups (on hold, owner's decision):** (1) ReLU² in place of SwiGLU at S, 90 %; (2) top-k on the MLP down-projection input only; (3) S at four times the tokens, dense and 90 %.

### Gate 2 — 4-bit training (decides whether storage fits at all)
- **Claim.** Weights *and* optimizer momentum can live in 4 bits with stochastic rounding, with no float master copy, and train stably.
- **Experiment.** Same models as Gate 1, trained in bf16/f32 (baseline), 8-bit, 4-bit weights, 4-bit weights + 4-bit momentum (Muon-/Lion-style single-state optimizer).
- **Pass.** Final validation loss within **3 %** of baseline for 4-bit weights+state; **no** divergence in 3 seeds; no loss spike >2× the baseline's worst.
- **Kill.** >8 % worse or any divergence. Fallback: 8-bit; the 1T weights+state become 2 TB (does not fit the 2 TB drive with activations) → dense-1T capped around 400–500 B on this hardware.
- **Needs.** Stochastic-rounding 4-bit update kernels in Kansai. Estimate: 2–3 days.

### Gate 3 — Engines together (hardware factor, ~18× assumed)
- **Claim.** CPU (Accelerate/SME), GPU (Metal) — and, if any trainable path exists, the Neural Engine — can be used *concurrently* for training, and their throughput adds up.
- **Experiment.** Sustained TFLOPS of forward+backward for a transformer block: CPU only, GPU only, CPU+GPU on disjoint work; ANE feasibility study (is there any supported training path? research only, no private APIs shipped). Verify results match the single-engine path within tolerance (bit-exact where the contract applies).
- **Pass.** Combined sustained ≥ **8×** today's CPU path (≥ ~7 TFLOPS) with matching results.
- **Partial.** 4–8×: continue with the stack budget recomputed (≈5,000× total).
- **Kill.** <3×. Fallback: hardware factor 3×.
- **Needs.** Metal training kernels and a work splitter. Estimate: 1–2 weeks.

### Gate 4 — Write-light training (SSD wear) — *corrected design*
- **Claim.** Training can keep SSD writes within endurance. **Not** by activation sparsity alone (see correction in section 4): a batch of ≥~500 tokens touches nearly every neuron. The candidate mechanisms are (i) **only changed 4-bit codes are written** (at small learning rates, stochastic rounding changes few codes per step), (ii) **topic-clustered batches** (locality shrinks the union), (iii) **lazy accumulation** (apply updates every K steps).
- **Experiment.** Instrument the Gate 2 runs: per optimizer step, the fraction of weight *codes* that change and the fraction of 4 KiB *pages* dirtied, with random batches vs topic-clustered batches vs lazy accumulation, at realistic LR and batch.
- **Pass.** At a realistic batch with clustered batches: dirty-page fraction ≤ **10 %** per step, i.e. projected writes for the full run ≤ **30 %** of the drive's rated TBW.
- **Kill.** Dirty pages >30 % per step under every mechanism → a dense-1T cannot be trained on SSD without exceeding endurance; the Track B stack is capped at models whose state fits RAM.
- **Context.** If every step rewrote a 1T model's 4-bit weights (500 GB): 1,000 steps ≈ 0.5 PB (+ momentum 0.5 PB); a 2 TB consumer SSD is rated roughly ~1 PB.
- **Estimate.** 2–3 days on top of Gate 2.

### Gate 5 — Layer-streaming step (I/O hidden)
- **Claim.** One layer-sized block (0.5–5 GB at 4-bit) can be trained from SSD with double-buffered asynchronous reads/writes so that I/O is hidden behind compute.
- **Experiment.** Stream a block's weights from the drive for forward, backward and update; measure stall time; compare with the in-RAM run for bit-exactness.
- **Pass.** I/O stall ≤ **10 %** of step time at the target batch; sustained throughput ≥ **80 %** of the drive's measured sequential maximum; results bit-identical to the in-RAM run.
- **Kill.** Stall >30 % → effective speed-up halves and the required batch grows (activation-checkpoint storage becomes the next wall: a 1M-token batch needs ~10 TB of layer-input checkpoints without recomputation — **estimate**, d≈50k, 100 layers).
- **Needs.** The drive; async I/O with explicit parallel reads (not page-fault loading). Estimate: 1–2 weeks.

### What passing all five means, and does not
Passing makes a dense-1T run *possible to attempt*. It does not show the factors hold at 10¹² parameters: critical-batch behaviour (≈10⁶-token batches, ~10³ steps), predictor accuracy at huge width compounding over ~100 layers, 4-bit numerics at depth, and a months-long uninterrupted run all remain. The climb is a ladder (10⁸ → 10⁹ → 10¹⁰ → 10¹¹ → 10¹²), each rung fitted and checked against the previous rung's scaling line before the next is attempted. Even then, a dense 1T trained on 10⁹–10¹¹ tokens is 0.05–5 % full; filling it needs a sample-efficiency breakthrough of ≳100×.

---

## 7. Protocol gates (Track A)

| Gate | Claim | Pass | Kill |
|---|---|---|---|
| **P1 Slot scaling** | At fixed small active compute (≈50 M params, ≈10⁸ tokens), held-out loss falls as total slots grow 5×10⁷ → 5×10¹⁰ | monotone decrease in 3 seeds; ≥5 % total improvement from smallest to largest | flat or non-monotone → stop before building the store |
| **P2 SSD measurements** | The drive supports the design | 4 KiB random read at queue depth 32 ≥ target IOPS; sequential ≥ 2.5 GB/s; log-store write amplification ≤ 3×; sustained writes ≤ 2 TB/day | below target → redesign page size / batching |
| **P3 Generalization G** | Written memory helps on text it never saw verbatim | held-out perplexity improvement of core + memory vs core alone ≥ **5 %** on text excluded from ingest; large gains on ingested text are reported but do not count | G ≈ 0 → the store is a shallow cache; re-think L1 |
| **P4 Determinism** | Bit-identical output across batch sizes/threads/prefetch | byte equality over a fixed test suite | any difference → fix before any benchmark is published |

#### P1-lite — FROZEN protocol (written 2026-10-18 16:38 CEST, before any memory-layer run; later edits are logged below the block, never silent)
A scaled-down version of Gate P1 that fits this machine in RAM, written first as a test of the *method* in PyTorch (as Gate 1(a) was); the Kansai-native SSD store comes only if it passes.
- **Code:** `experiments/protocol/p1_memory_layer.py`, `p1_analyze.py`, driver `run_p1.sh`.
- **Model:** the size-S decoder of Gate 1(a) (d = 128, 4 layers, SwiGLU; 0.80 M non-embedding parameters), dense, plus **one product-key memory layer** as a residual branch after block 2: a learned query (4 heads, key dimension 64) scores two sub-key tables of `n_sub` keys each, the top 16 per half are combined into 256 candidates, the best 16 per head are kept, their softmax weights mix the matching rows of a value table with `N = n_sub²` slots of 128 floats each. Per token the layer touches 4 × 16 = 64 slots whatever `N` is; only the key-scoring cost grows (as `n_sub`).
- **Slot grid:** `n_sub` ∈ {32, 64, 128, 256, 512, 1024} → **N = 1,024; 4,096; 16,384; 65,536; 262,144; 1,048,576** slots (up to 1.3×10⁸ value parameters, 165× the size of the core).
- **Training:** identical to the Gate 1(a) S dense run: 30 M tokens (1,831 steps of 32 × 512), AdamW (β 0.9/0.95), lr 3e-3, 200-step warm-up, cosine to 10 %, gradient clipping 1.0, weight decay 0.1 on everything except the value table (0.0); same hyper-parameters for every `N`, **no tuning**. Value rows are initialised from a seeded generator (the lazy hash seed of the Protocol is a store feature, not part of this test). Dense gradients and dense AdamW updates are used for the table (it fits in RAM); this differs from a sparse store and is declared.
- **Seeds:** 0, 1, 2 for every `N` (18 runs). Reference: the existing S dense results (4.1759 ± 0.0403, 3 seeds).
- **Metrics:** validation cross-entropy on the full WikiText-103 validation set; per run, the **fill fraction** (share of the `N` slots addressed at least once, and at least ten times, during training) is reported next to the slot count.
- **Pass:** mean validation loss non-increasing in `N` (each larger `N` at most 0.25 % above the previous mean) **and** at least **5 %** lower at N = 1,048,576 than at N = 1,024. **Partial:** total improvement between 2 % and 5 %. **Fail:** below 2 %, or loss rising with `N` by more than 0.25 % at any step.
- **Declared limitations:** core of 0.8 M parameters and 30 M tokens (not 50 M and 10⁸); slots up to 10⁶ (not 5×10¹⁰); the table lives in RAM; the first 30 M tokens touch only ~2×10³ slot-accesses per slot at N = 10⁶, so a large table may be under-trained; one corpus; memory placed once, after block 2, untested elsewhere; the memory branch adds compute (the key scoring), so a gain over the dense S baseline is *not* a fixed-compute claim — the criterion is the trend with `N` at fixed everything else.

#### Result of P1-lite — more slots, fixed compute (**measured**, 2026-10-18): **FAIL on the frozen bar; a small real effect**
Scripts `experiments/protocol/p1_memory_layer.py`, `run_p1.sh`, `p1_analyze.py`, `l2a_slot_law.py`; raw numbers `experiments/protocol/results/p1/`. All 21 runs (a no-memory control and six slot counts, 3 seeds each) ran as frozen.

| Slots | Validation loss (mean ± sd, 3 seeds) | Perplexity | vs no memory | Slots addressed ≥10× | Accesses per slot |
|---|---|---|---|---|---|
| none (control) | 4.1752 ± 0.0394 | 65.05 | — | — | — |
| 1,024 | 4.1645 ± 0.0328 | 64.36 | −0.26 % | 100 % | 1,712,482 |
| 4,096 | 4.1263 ± 0.0137 | 61.95 | −1.17 % | 100 % | 450,010 |
| 16,384 | 4.1266 ± 0.0280 | 61.97 | −1.16 % | 100 % | 116,110 |
| 65,536 | 4.0840 ± 0.0209 | 59.38 | −2.18 % | 98.7 % | 29,245 |
| 262,144 | 4.1069 ± 0.0475 | 60.76 | −1.64 % | 85.4 % | 7,324 |
| 1,048,576 | **4.0660 ± 0.0484** | 58.32 | **−2.61 %** | 51.6 % | 1,831 |

- **Against the frozen bar:** total improvement from 1,024 to 1,048,576 slots is **2.36 %** (the bar for a pass was 5 %), and the loss rises by 0.56 % from 65,536 to 262,144 slots (the allowed rise was 0.25 %). The frozen text lists "loss rising by more than 0.25 % at any step" under Fail and "total improvement between 2 % and 5 %" under Partial; both apply. **Reading the explicit Fail clause, the verdict is FAIL.** (That the frozen text allows two readings is a defect in my drafting; it is recorded here and the stricter reading is adopted.)
- **What the data say beyond the verdict:** memory does help. The 1M-slot model is 2.61 % below the control, about three standard errors of the difference (0.036); the 65K and 4K models are also below it. The gain grows slowly with slots, and the 262K dip (+0.56 %) is inside the seed noise (the standard error of a three-seed mean is about 0.5 %). Seed-to-seed spread is about 1 % of the loss, comparable to the effect, which is why single runs (seed 0 alone showed −4.56 % at 1M) overstate it.
- **Why the effect may be small here (untested):** the core has 0.8 M body parameters and sees 30 M tokens; at 1M slots only 51.6 % of the slots were addressed ten times or more, so the table is far from saturated; the table learning rate and the placement of the layer were not tuned, by design.
- **L2-a, the slot law (frozen fit, held-out largest size):** `L(N) = L∞ + a·N^(−γ)` fitted to all six sizes gives γ = 0.15, L∞ = 4.029, rms residual 0.013 (0.30× the pooled seed spread of 0.042), so a power law is **not rejected**. Fitted on the five smaller sizes it predicts 4.0955 for 1,048,576 slots with a 90 % prediction interval [4.0168, 4.1555] (half-width 1.70 %); the observed 4.0660 is inside, and the half-width is under the 2 % limit, so the frozen L2-a conditions are met. **But the exponent is not identified:** the bootstrap 90 % interval for γ is [0.005, 3.0], and the interval is as wide as the whole effect. Passing here means the data are consistent with a power law, not that the exponent is known.
- **What this changes:** the learned vector-slot memory, at this scale, gives a gain of a few percent, far from the 5 % bar, and slot count is not yet shown to be the lever. The count memory of P3-lite (which adds information from text the core never trained on) is the more promising near-term test of the fast engine; whether slots can be frozen (S1) is now much harder to show, see the review note under S1.

#### Result: the memory layer running on the slot store (**measured**, 2026-10-18)
`experiments/protocol/p1_store_equiv.py`, output `experiments/protocol/results/p1/store_equiv.json`. The size-S transformer with its product-key memory layer (4,096 slots of 128 floats) was trained for 40 steps on CPU three times: with the slot table as a plain NumPy array (twice, as a control) and with the table inside a `SlotStore` (rows read from the store for every batch, lazy Adam applied to the touched rows, rows and Adam moments written back and committed every step). Everything else (the transformer and its AdamW, data order, seeds) was identical.
- **Result:** the control is identical; the store-backed run's loss is **bit-identical at all 40 steps** (largest difference 0.0) and the **final table is bit-identical**. Loss 8.984 → 7.174. A real transformer's memory layer can live in the Protocol's store with no change in the computation.
- **Condition:** this needed single-threaded, deterministic PyTorch (`torch.set_num_threads(1)`, `use_deterministic_algorithms`). With multi-threaded CPU PyTorch the *dense control itself* was not repeatable, which is a limitation of that backend and not of the store.
- **A cost this exposed:** committing every step made the log 223 MB for 6.3 MB of live data (about 35×), because at 4,096 slots every page is touched every step and each rewrite is appended. At trillion-slot sparsity pages are rarely touched twice, but hot pages are, so the Protocol needs what section 3 already names and the reference store does not yet do: hot rows coalesced in RAM and flushed in batches, plus background compaction. This is the Gate 4 (SSD wear) problem showing up at small scale.
- **Scope:** 40 steps, 4,096 slots, one process; it demonstrates equivalence, not speed or learning.

#### P3-lite — FROZEN protocol (written 2026-10-18 20:09 CEST, before any P3 code or run; later edits are logged below the block, never silent)
Does memory *written without gradients* from text the core never trained on help on held-out text? A scaled-down P3 that fits this machine. It is expected to pass (see 4.1); its value is the measured size of the effect and the control that shows where it comes from.
- **Splits of the WikiText-103 training tokens (8,192-token BPE of Gate 1(a)).** A: the first 30,000,000 tokens (the core's only training data). C: the next 1,000,000 (calibration of mixing weights; never used for ingest or evaluation). B: all remaining tokens, about 104.4 M (the ingest corpus). Evaluation: the full validation set (282,664 tokens). The test set is not used.
- **Core:** size-S dense (Gate 1(a) settings), trained on **A only** for 30 M tokens, seeds 0, 1, 2.
- **Memory (the fast engine, no gradient):** hashed n-gram count tables for context lengths 1, 2, 3 and 4 tokens, built in one pass over B: a pair table `(context, next token) -> count` of 2²⁷ saturating 16-bit cells and a context-total table of 2²⁵ 32-bit cells, addressed by a seeded splitmix64 hash of the token tuple. `p_mem(v | context)` is the pair count over the context total, using the longest context seen at least once (back-off to shorter ones).
- **Mixing:** `p = (1 - w) * p_core + w * p_mem`, where `w` depends on the context length used and a bucket of its total count (1, 2, 3–4, 5–8, 9 or more): 20 weights, each fitted by grid search over {0, 0.05, …, 0.95} on **C only**. Memory contexts are limited to the same 512-token window the core sees.
- **Arms** (all scored on the validation set):
  - **Core alone** (primary baseline).
  - **Core + memory(B)** (primary).
  - **Control: core + memory built from B with its token order shuffled.** This destroys the n-gram structure but keeps the unigram statistics, table size and hashing; it must give almost no gain.
  - **Scaling:** memory tables of 2²⁰, 2²³ and 2²⁷ pair cells (the context-total table scales with them).
  - **Reference (seed 0 only):** the core trained by gradient on A + B (134 M tokens, about 30 min). Reported to say what fraction of the gradient gain the free counts capture.
- **Leak check (reported first):** the fraction of validation 16-grams that occur in B, and in A.
- **Metric:** validation cross-entropy. Gain = (loss core alone − loss core + memory) / loss core alone, averaged over the three core seeds.
- **Pass:** primary gain **≥ 5 %** and the shuffled control gain **< 1 %**. **Partial:** primary gain between 2 % and 5 %, control < 1 %. **Fail:** primary gain below 2 %, or control gain ≥ 1 % (which would mean leakage or a bug, whatever the primary says).
- **Reported, not judged:** gain versus table size; share of the gradient gain captured; bytes of memory; ingest tokens per second; fraction of cells occupied (the fill fraction).
- **Declared limitations:** counts live in RAM, not yet in the slot store; a classical estimator, not learned vector slots (so it does not test the Protocol's delta-rule vector writes, nor P1's learned memory); a tiny core; ingest and evaluation text are from the same domain (Wikipedia); the effect is known from infini-gram, so a pass confirms the mechanism here and is not a new result.

#### S1 — "the seed is the parameters" — FROZEN protocol (written 2026-10-18 20:17 CEST, before any S1 code or run; later edits are logged below the block, never silent)
**Theory.** A bank of fixed random vectors, read through a *learned* selector, can carry capacity (random-feature models): what is learned is which vectors to combine, not their values. If that holds for the Protocol's memory layer, the value table needs **no storage**: every slot is recomputed on demand from `hash(address, seed)`, so a trillion-slot table costs only the hash work (estimate: 64 slots × 128 values × 3 hashes ≈ 25 k hash operations per token, a few percent of the size-S core's ~3.6 M FLOPs per token). **Prediction that could be false:** with the value table frozen at its random initialisation, validation loss still falls as the number of slots grows.
- **Novelty:** unchecked. Related published ideas: random features, feature hashing, SeedLM (weights as PRNG seeds plus coefficients). The specific test (a frozen, hash-defined value table behind a learned product-key selector) was not found in the searches of 4.1.
- **Code:** a `--freeze-values` option on `experiments/protocol/p1_memory_layer.py` (the value table gets no gradient and no optimizer entry; everything else unchanged). It is **not** added until the P1-lite grid has finished, so that the running experiment's script is not touched.
- **Grid:** `n_sub` ∈ {32, 128, 512, 1024} → N = 1,024; 16,384; 262,144; 1,048,576 slots, seeds 0 and 1 (8 runs). References, re-used from P1-lite with the same seeds: the learned-values run at each N, and the no-memory control. Everything else exactly as P1-lite (size-S core, 30 M tokens, same hyper-parameters, no tuning).
- **Metric:** validation cross-entropy on the full validation set; mean over the 2 seeds.
- **Pass:** at N = 1,048,576 the frozen-values loss is **at least 2 % lower** than at N = 1,024 **and** at least 2 % lower than the no-memory control, and each difference exceeds twice the larger seed standard deviation involved. **Partial:** at least 1 % lower than the no-memory control but not meeting the full bar. **Fail:** otherwise. Reported, not judged: the share of the learned-values gain that frozen values capture, `(control − frozen) / (control − learned)`, at each N.
- **If it passes:** the next test replaces the frozen PyTorch table by values regenerated from the Protocol's hash on every lookup (which is what makes it storage-free), at larger N and with the P3 count memory beside it. **If it fails:** the capacity of the memory layer lives in the learned values and the lazy seed is only an initialiser; the store must hold real rows.
- **Declared limitations:** the frozen table is a PyTorch random normal (std 0.02), statistically like but not identical to the hash-generated one; two seeds; one corpus; the core is tiny; the key-scoring cost is unchanged by freezing.
- **Review note added 2026-10-18 after the P1-lite result, before any S1 run (the frozen bar above is unchanged):** learned values at 1,048,576 slots are only 2.61 % below the no-memory control, with a seed spread of about 1 %. S1's pass bar (frozen values at least 2 % below the control *and* the 1,024-slot run, beyond twice the seed spread) would require frozen values to capture about 80 % of the learned gain, which the available noise cannot resolve with 2 seeds. As written, S1 can hardly pass whatever the truth is. **Proposed amendment, to be adopted only by the owner before running:** (i) first raise the learned effect (more tokens, a tuned table learning rate, memory placement) as labelled exploratory runs until learned values give at least 5 % at 1M slots; (ii) then S1 asks whether frozen values capture at least 50 % of that learned gain, with 3 seeds. Until then S1 is not run. **Update 2026-10-19: S1 is shelved** (see X1: the learned layer's gain did not replicate, so there is no reliable learned effect for frozen values to be compared against).

#### L2 — the two-engine scaling laws — FROZEN protocol (written 2026-10-18 20:17 CEST, before any fit)
**Question.** Does the fast engine (slots, ingest) obey a simple law that predicts a held-out point? Fitting exponents turns the "Kansai formula" (section 2) from assumptions into measurements. Analysis of data from P1-lite, S1 and P3-lite; no new training runs other than the extra ingest sizes below.
- **L2-a, slot law.** Fit `L(N) = L∞ + a·N^(−γ)` to the P1-lite mean losses over N = 1,024 … 1,048,576 (6 sizes, 3 seeds each) by least squares with 1,000 bootstrap resamples of the seeds. **Hold-out:** fit on the five sizes up to 262,144 and predict N = 1,048,576. **Pass:** the held-out loss lies inside the 90 % bootstrap prediction interval **and** the interval's half-width is at most 2 % of the loss (otherwise "consistent but uninformative"). **Reject the power law over this range** if the fit's root-mean-square residual exceeds 1.5× the pooled seed standard deviation. Report γ with its 90 % interval. The same fit is made on S1's frozen-values data if S1 is not a fail.
- **L2-b, ingest law.** In P3-lite, build the count memory from 3 %, 10 %, 30 %, 60 % and 100 % of B (core fixed, seed 0 and the other seeds if time allows) and fit `L(D_ingest) = L∞ + a·D^(−δ)`. **Hold-out:** fit on the four smaller ingest sizes, predict 100 %. Same pass and reject rules as L2-a. Report δ.
- **L2-c, fill dynamics.** The Kansai formula predicts that occupancy of a hashed table follows `1 − exp(−distinct_keys(t) / cells)`. In P3-lite, measure the fraction of occupied cells of each table after each ingest size and compare with the formula using the measured number of distinct keys. **Pass:** relative error at most 5 % at every size and table. (This checks the bookkeeping behind the fill fraction; it is a sanity test of the formula, not a scaling result.)
- **Summary reported either way:** the exponents γ and δ with intervals, which tests were consistent with a power law and which rejected it, and the ordering of the cheapest lever (slots versus ingest tokens) per unit of cost.
- **Declared limitations:** five-to-six points per law and a narrow range (about three orders of magnitude in slots, 1.5 in ingest); exponents from a 0.8 M-parameter core need not transfer to larger cores; the P1 grid contains one outlier-prone size (262,144 in seed 0) that the seed average may or may not absorb; this fits losses, it does not prove a functional form.

#### P3-lite, run 1 — INVALID (control fired; **measured**, 2026-10-18); cause found
The frozen pipeline ran end to end (cores trained on A, count memory ingested from B in 39 s, 2.65 M tokens/s on one CPU thread) and produced numbers that cannot be right: the **shuffled-text control gained 30.12 %** against 27.07 % for the real memory, and tiny tables (2²⁰ cells) "gained" 65 %. By the frozen rule a control gain of 1 % or more means leakage or a bug and the verdict is **Fail**, whatever the primary says. Raw output is kept in `experiments/protocol/results/p3_run1_INVALID/`.
- **Cause (verified):** the table cells had no check tags, so a lookup of an unseen (context, token) pair usually landed in an occupied cell and returned someone else's count. Measured on 200 validation contexts, the "probabilities" of all 8,192 possible next tokens summed to **1,222** for the real memory, **2,278** for the shuffled one and **2,058** for the small tables; a distribution sums to at most 1. The mixture `(1 − w)·p_core + w·p_mem(true token)` is only a valid probability if `p_mem` is one, so the loss was artificially low, and the mixing weights fitted on the calibration set learned to exploit the same artifact.
- **What it does not show:** nothing about whether count memory helps. Gains rising with the share of B ingested (2.4 % at 3 % of B up to 27 % at 100 %) mix a real signal with an artifact that grows with table load, and cannot be separated.
- **Amendment 1 (written before any re-run; the thresholds are unchanged):** (i) every table cell gets a 16-bit check tag from independent hash bits, a lookup counts only if the tag matches, and a collision is resolved by keeping the entry with the higher count (so tables are lossy for rare keys, never wrong for kept ones); exact forgetting then holds only while `evicted_mass` and `saturated` are both zero, and both are reported; (ii) a **validity audit** becomes a precondition of every P3 result: for 2,000 validation contexts, the sum over all 8,192 possible next tokens of `p_mem` must be at most 1.001 for at least 99 % of them, otherwise the run is reported as invalid and its gain is not reported; (iii) the pair tables use 2²⁶ cells (the totals tables stay at 2²⁵) to keep memory near 2 GB. The cores and their log-probabilities from run 1 are reused unchanged (they do not depend on the memory).
- **Lesson recorded:** the shuffled control and the frozen "control ≥ 1 % means a bug" rule did their job; an unnormalised memory probability is exactly the kind of error a plausible-looking 27 % hides.

#### P3-lite, run 2 — superseded (audit failed; **measured**, 2026-10-18)
After amendment 1 (tagged cells) the numbers became plausible: real memory +8.50 % over the core, **shuffled control 0.00 %**, 2²⁰-cell tables +1.83 %, and the free counts captured 94 % of the gain that training the core by gradient on A + B gives. But the frozen validity audit **failed**: 3.05 % of 2,000 validation contexts had next-token masses above 1.001 (maximum exactly 2.000; 0.90 % for the shuffled memory, 1.35 % for the smallest tables), against the allowed 1 %. By the rule written for exactly this purpose those gains are **not reported as results**; the raw files are in `experiments/protocol/results/p3_run2_superseded/` for reference only.
- **Cause (verified on 600 contexts):** all violations were at orders 3 and 4 in contexts with small totals (2 to 13). A contested total cell kept the higher-count context's tag but dropped the other's increments, so a context's stored total could be smaller than the sum of its stored pair counts. Giving the order-3 and order-4 tables 2²⁷ cells only lowered the rate from 3.05 % to 2.55 %, so it is not a sizing problem.
- **Amendment 2 (written before the re-run; thresholds unchanged):** totals tables now keep **every** increment that hashes to a cell (only the tag follows the winner), so a stored total can only be too high, and pair tables only too low; hence `pair / total` never exceeds the true probability and the vocabulary sum cannot exceed 1 by construction (up to a 2⁻¹⁶ tag false-positive chance). Verified by test (overloaded tables: maximum vocabulary sum 0.704). The primary arm uses per-order table sizes (pairs 2²⁰/2²⁴/2²⁶/2²⁷ and totals 2²⁰/2²⁴/2²⁷/2²⁷ cells for orders 1–4, 2.6 GB) because over-counting hurts crowded cells. The audit remains a precondition. Forgetting by subtraction stays exact only in runs without pair evictions or saturation.

#### P3-lite, run 3 — superseded (audit failed again; **measured**, 2026-10-18)
With totals that can only over-count (amendment 2) the numbers barely moved: real memory +8.49 % over the core, **shuffled control 0.00 %**, smaller tables +0.89 % (2²⁰ cells) and +3.58 % (2²³ cells), +2.0 / 4.4 / 6.7 / 8.1 % at 3 / 10 / 30 / 60 % of B, and the free counts capture 94 % of the gradient gain. The audit still failed for the primary arm (2.05 % of contexts above 1.001, maximum 2.000, against the allowed 1 %), so these are not reported as results; files in `experiments/protocol/results/p3_run3_superseded/`. My claim that amendment 2 made the sum safe "by construction" was **wrong**: it assumed a tag never matches a foreign key.
- **Cause (computed, then tested):** a 16-bit pair tag falsely matches a foreign key with probability 2⁻¹⁶ per lookup of an occupied cell. The evaluation looks up one token per position (about 10⁻⁵ chance of a spurious count, negligible for the loss), but the audit sweeps all 8,192 possible next tokens per context, which multiplies this to about 6 % of contexts getting one spurious pair; with a small context total that adds enough mass to push the sum past 1. The remaining violation rate (2–3 %) matches this estimate.
- **Amendment 3 (before the re-run; thresholds unchanged):** pair cells carry a **32-bit** check tag (false-positive rate 2⁻³², about 10⁻⁶ per context under the sweep). Table sizes and everything else are as in amendment 2. This is the third change to the memory since run 1; each was made before re-running, none touched a threshold, and each is logged here with the failure that caused it.

#### Result of P3-lite — run 4: **PASS** (**measured**, 2026-10-18)
Scripts `experiments/protocol/p3_prepare.py`, `p3_score_core.py`, `p3_memory_eval.py`, `p3_analyze.py`, `l2b_ingest_law.py`, driver `run_p3.sh`; library `python/kansai/countmemory.py`; raw numbers `experiments/protocol/results/p3/`. Run 4 is the first whose validity audit passed: for 2,000 validation contexts the sum of `p_mem` over all 8,192 possible next tokens has a **maximum of 1.000**, with none above 1.001 (primary, shuffled-control and both table-size arms). Runs 1–3 (above) are invalid or superseded and their files are kept apart.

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

- **Verdict against the frozen bar:** primary gain **8.49 % ≥ 5 %** and control gain **0.00 % < 1 %**: **PASS**. The leak check found 3.8 % of sampled validation 16-grams in B (natural overlap within Wikipedia), and the shuffled control rules out a gain from table artifacts.
- **What it shows:** memory written *without gradients* from text the core never trained on lowers held-out loss by 8.5 %. It captures **94 %** of the improvement that training the same core by gradient on all of A + B gives (4.1417 → 3.7930 against 4.1417 → 3.7692). Cost: ingesting 104 M tokens took 134 s on one CPU thread (0.78 M tokens/s, 3.0 GB of tables, 78 M of about 830 M increments dropped by collisions), against 1,678 s of GPU training for the reference core: about 12× less wall-clock, and no GPU. These are different things (a counting table against a trained network), so this is a cost comparison for one outcome, not a claim of equal models.
- **This is not a new result.** Count memories helping held-out text is what infini-gram reports (section 4.1). It shows the mechanism works in our setting and gives the size of the effect; the ingest and evaluation texts are both Wikipedia, which favours it.
- **L2-b, the ingest law (frozen fit):** loss versus ingested tokens falls by about 0.055–0.061 nats per doubling from 3 M to 63 M tokens (log-linear), then only 0.025 per doubling for the last step to 104 M. A power law fitted to the four smaller sizes predicts 3.7667 at 104 M tokens; the observed 3.7909 is 0.64 % above it, outside the ±0.1 % spread between cores. So the law is **not confirmed at the largest size**: the flattening coincides with growing table load (about 9 % of increments dropped at full size, order-4 pair tables 44 % occupied), so it may be a capacity effect and not a property of the data. No bootstrap interval was computed, because the three cores share one memory and would give a misleadingly narrow one. **L2-c (fill dynamics) was not run.**
- **What this changes:** the count memory (+8.5 %, rising steadily with ingest) is a much stronger fast engine at this scale than the learned vector slots of P1-lite (+2.6 % at 1M slots). It makes the two-engine design concrete: a gradient-trained core plus a written memory. It does not test the Protocol's *vector* slots written by a delta rule, the slot store as backing, or anything on an SSD.
- **Mistakes made on the way, recorded:** (1) a first version with untagged cells returned phantom counts (run 1); (2) 16-bit tags and a lossy total policy still left 3 % of contexts above probability 1 (runs 2–3), and my first explanation of the cause ("totals under-count") was incomplete and my claim of validity "by construction" was wrong — the cause was tag false positives amplified by the audit's sweep over the vocabulary; (3) a stale tag left in emptied cells broke exact forgetting (found by a test, fixed). Each failure was caught by a control, an audit or a test written before the run.

#### X1 — the two engines together — FROZEN protocol (written 2026-10-19 00:08 CEST, before any X1 code or run; later edits are logged below the block, never silent)
**Question.** Does the learned memory layer (P1) add anything on top of the count memory (P3), or does it learn what the counts already hold? The fast engine alone gives +8.49 % over the core; the learned slots alone give about +2.6 % (1M slots). If they overlap completely the combination gains nothing.
- **Arms** (all scored on the validation set; the count memory is the validated primary memory of P3-lite run 4, byte-identical because ingest is deterministic; mixing weights are fitted on the calibration set C only, exactly as in P3-lite):
  - **core + counts** (the P3-lite result): the baseline for the question.
  - **core+PKM + counts:** the size-S core with a product-key memory layer (P1's design, one layer after block 2, 1,048,576 slots), trained by gradient on **A only** (30 M tokens, Gate 1(a) S settings, 3 seeds: 0, 1, 2), then mixed with the same count memory.
  - **core+PKM alone** (no counts), as a reference.
  - **Secondary, same procedure:** PKM with 65,536 slots.
- **Metric.** `Δ = (loss of core + counts − loss of core+PKM + counts) / loss of core + counts`, computed per seed pair and averaged. The core+PKM and the plain core share the seed but not the weights.
- **Pass (the engines are complementary):** mean Δ **≥ 1.0 %** and Δ **≥ 0.5 % in every seed**. **Partial:** mean Δ between 0.5 % and 1.0 %, or the mean passes but one seed falls below 0.5 %. **Fail:** mean Δ below 0.5 %, or any seed negative.
- **Reported, not judged:** the gain of core+PKM alone over the core; the **overlap**, `1 − g_combined / (g_pkm + g_counts)` where each `g` is the gain over the plain core (0 means perfectly additive, 1 means the PKM adds nothing beyond the counts); the mixing weights.
- **Compute note.** The PKM adds parameters and key-scoring compute, so a gain over core + counts is **not** a fixed-compute claim; it asks only whether the learned slots hold information the counts do not.
- **Declared limitations:** the PKM was trained on A only and never saw B (the counts did); the PKM effect alone is small (about 2.6 %) so the largest possible Δ is limited; one core size, one corpus; the count memory is the 3.0 GB primary configuration.

#### Result of X1 — the two engines together: **FAIL**; the learned layer's own gain did not replicate (**measured**, 2026-10-19)
Scripts `experiments/protocol/run_x1.sh`, `x1_analyze.py` (and the P3-lite tools); raw numbers `experiments/protocol/results/x1/`. Six size-S cores with a product-key memory layer (3 seeds each at 1,048,576 and 65,536 slots) were trained on A only exactly as frozen, scored, and mixed with the validated count memory (weights fitted on C only).

| PKM slots | Seed | Core alone | Core + PKM | Core + counts | Core + PKM + counts | PKM alone | Counts alone | Combined | Δ vs core + counts |
|---|---|---|---|---|---|---|---|---|---|
| 1,048,576 | 0 | 4.1417 | 4.1116 | 3.7930 | 3.7818 | +0.73 % | 8.42 % | 8.69 % | +0.30 % |
| 1,048,576 | 1 | 4.1568 | 4.1403 | 3.8024 | 3.7990 | +0.40 % | 8.53 % | 8.61 % | +0.09 % |
| 1,048,576 | 2 | 4.1287 | 4.1677 | 3.7772 | 3.8209 | −0.94 % | 8.51 % | 7.46 % | **−1.16 %** |
| 65,536 | 0 | 4.1417 | 4.2049 | 3.7930 | 3.8440 | −1.53 % | 8.42 % | 7.19 % | −1.35 % |
| 65,536 | 1 | 4.1568 | 4.1935 | 3.8024 | 3.8345 | −0.88 % | 8.53 % | 7.75 % | −0.84 % |
| 65,536 | 2 | 4.1287 | 4.2025 | 3.7772 | 3.8398 | −1.79 % | 8.51 % | 7.00 % | −1.66 % |

- **Verdict against the frozen bar:** primary (1,048,576 slots) mean Δ **−0.26 %** (bar for a pass: ≥ 1.0 % with every seed ≥ 0.5 %); one seed negative. **Fail.** The secondary arm (65,536 slots) is worse: mean Δ −1.28 %, every seed negative. Adding the learned memory layer on top of the counts does not help, and mostly hurts.
- **The overlap (0.03) is uninformative:** it is defined as `1 − combined / (PKM alone + counts)` and the PKM alone contributed almost nothing, so there was nothing to overlap with.
- **Side finding, more important than the verdict: the learned layer's own gain did not replicate.** In P1-lite the 1,048,576-slot layer was 2.61 % below the no-memory control (three seeds). Trained here on A only, the same layer ranges from +0.73 % to −0.94 % (mean +0.06 %) over the plain core, and the 65,536-slot layer is 0.9–1.8 % *worse* than the core in every seed. The two experiments differ in the training data: P1-lite drew 30 M tokens of random windows from the whole 135 M-token corpus, X1 drew them from A (30 M tokens), so about a third of the windows are repeats. Whether repetition makes the layer memorise and generalise worse is **untested**; the plain fact is that the effect I reported as real in P1-lite (three standard errors) is not robust across two reasonable training setups.
- **Corrections to earlier statements:** the P1-lite result is retained as measured but should be read as "a small effect in one data regime that did not carry over"; any claim that the learned slot layer helps is **withdrawn** until it shows a gain in a setup that was not chosen after seeing it. The S1 protocol ("the seed is the parameters") is **shelved**: it presupposed a learned-layer gain to test against.
- **What this leaves standing:** the count memory (+8.5 %) is the working fast engine; the learned vector layer, at this scale (0.8 M-parameter core, 30 M tokens), is not. This is a statement about this small regime; it does not show that learned memory layers fail at the scale where the literature reports gains (Memory Layers at Scale used 1T tokens).

#### Round 2 — five tests built on the count memory, with hyperzip in the loop — FROZEN protocol (written 2026-10-19 07:42 CEST, before any code or run for them; later edits are logged below the block, never silent)
Background: the count memory (P3-lite) is the working fast engine; the learned memory layer, activation sparsity and loss-based selection did not work at this scale. Ideas from the discussion of 2026-10-19; prior art is noted per test (Rho-1, learned mixing gates and Good–Turing/Heaps statistics are known; the combinations are unchecked for novelty).

**Hyperzip's role (required by all five).** (i) A *knowledge pack* is a `.hzip` token file whose header carries the tokenizer hash; its **chunks are documents** and the chunk's `cluster` field holds the document id (provenance). (ii) The count memory ingests *from* a `.hzip` reader, one chunk at a time, so contexts never straddle two documents. (iii) Removing document `i` means reading chunk `i` of the same file and ingesting it with `sign=-1`; the loader refuses a pack whose tokenizer hash differs from the one expected, and, through the existing reader, a corrupted or oversized one. (iv) Selection metadata (a chunk's mean memory surprisal) is written back as the chunk's `difficulty` so recipes can use it. Required tests: ingest-from-hzip equals direct ingest; per-document removal equals building without that document (in an eviction-free configuration); tokenizer mismatch and a flipped byte are refused.

**K1 — knowledge packs.** *Question:* can knowledge be added, removed and combined exactly, with no training? *Setup:* the size-S cores trained on Wikipedia (3 seeds); packs: the Wikipedia pack (B, the memory of P3-lite) and a **Shakespeare** pack (`examples/tinyshakespeare`, first 90 % of the text cut into 2,048-token documents; the last 10 % is held out, split in half: calibration, test). Mixing weights are fitted on the Shakespeare calibration half; the Wikipedia validation weights are those of P3-lite. *Arms on the Shakespeare test half:* core alone; core + Wikipedia pack; core + Shakespeare pack; core + both. *Pass:* (1) core + Shakespeare pack at least **20 %** lower loss than core alone on the test half (the core has never seen this domain); (2) after removing the Shakespeare pack from the combined memory, the loss on both the Shakespeare test half and the Wikipedia validation set returns to the pre-addition value within **0.001 nats**; (3) in an eviction-free small configuration, memory(pack X + pack Y) is byte-identical to memory built from X and Y ingested together, and memory(X + Y − document i of Y) is byte-identical to memory built from X and Y without document i; (4) the hyperzip requirements above. *Fail:* any of (1)–(4) not met. *Limitations:* Shakespeare is out of domain, so (1) is expected to pass easily and shows the mechanism, not a surprise; the big memory is lossy (evictions), so (2) is a loss test, not a byte test.

**V1 — the coverage law.** *Theory:* the count memory helps a position only if the context (and the next token after it) occurred in the ingested text, so the gain should follow from text statistics (Good–Turing coverage, Heaps' law) without any neural run. *Setup:* for orders 1–4 and the ingest sizes 3, 10, 30, 60 and 100 % of B, compute exactly (64-bit keys, no table) the fraction of validation positions whose order-k context has appeared in the ingested prefix and the fraction whose (context, next token) pair has. Fit gain ≈ Σ_k β_k · pair-coverage_k on the three smallest sizes (using the measured P3-lite gains), predict the 60 % and 100 % gains. *Pass:* both predictions within **1.0 percentage point** of the measured gain. *Capacity check, reported:* if the 100 % prediction is more than 0.5 points above the measured gain, the flattening of the ingest curve is attributed to table capacity (evictions), otherwise to the data. *Fail:* a miss by more than 1.0 point at either size means coverage alone does not explain the gain.

**G1 — a learned mixing gate.** *Question:* does a gate that sees the core's uncertainty beat the 20 fixed mixing weights? *Setup:* the gate may use only features independent of the true next token: memory order used, log context total, core entropy, core maximum probability. A small network (8 hidden units) predicts the mixing weight `w`; it is trained on the calibration set C only and evaluated on the validation set, for each of the three cores. *Pass:* the mixed validation loss is lower than with the fixed weights by **≥ 0.5 %** in every seed. *Partial:* mean ≥ 0.25 %. *Fail:* otherwise. The gate must not see `y`; the mixture stays a valid sub-distribution.

**R1 — count-referenced selective training.** *Question:* if the core is trained only on the tokens where a count memory is informative or uninformative, does the *combined* model improve at equal compute? *Setup:* the size-S core trained on A (30 M tokens, Gate 1(a) settings, 3 seeds) with random **aligned** 512-token windows; the loss counts only the top 50 % of tokens of each batch under a score; every other aspect, including forward and backward compute, is identical. Memory: the P3-lite count memory (built from B only). Scores: **R1-all** (baseline: all tokens), **R1-resid** (score = memory surprisal −log max(p_mem(y), 10⁻⁶): train where the memory is weak) and **R1-excess** (score = core loss − memory loss: the Rho-1 recipe with the memory as reference). Each trained core is mixed with the memory as in P3-lite (weights fitted on C). *Metric:* mixed validation loss. *Pass:* R1-resid or R1-excess is at least **1.0 %** below R1-all on average and at least 0.5 % below in every seed (the better arm is named in the report; both are reported). *Fail:* otherwise. *Note:* a gain here is token efficiency at equal FLOPs, not fewer FLOPs.

**H2 — the pack as a shared dictionary for hyperzip.** *Measurement (no pass bar):* bits per byte of the validation text under (a) xz and bzip2 on the same bytes, (b) the core alone, (c) core + count memory, in the sense of C2 (ideal code length). Report also what must be shared (the pack as a `.hzip`, its size, and the rebuild time) against what is sent. This sizes the codec-id-3 option of hyperzip; it does not build a codec.

#### Result of K1 — knowledge packs: **FAIL on exact removal at scale; a new pack works** (**measured**, 2026-10-19)
Scripts `experiments/protocol/k1_knowledge_packs.py`, `p3_score_core.py`; tests `tests/test_countmemory_hzip.py`; raw numbers `experiments/protocol/results/k1/`. Packs are `.hzip` token files (Wikipedia: 12.7 K chunks of 8,192 tokens; Shakespeare: the first 90 % of the tokens of `tinyshakespeare` in 2,048-token documents; the last 10 % held out in two halves, calibration and test, 42 windows of 512 tokens each); the Wikipedia memory was built **from its pack** in 137 s (against 134 s from the raw array: hyperzip adds no measurable overhead).

| Shakespeare test half, mean of the 3 cores | Loss | Change vs core alone |
|---|---|---|
| Core alone | 9.2592 | — |
| Core + Wikipedia pack | 9.1868 | −0.78 % |
| Core + Shakespeare pack (small tables) | **5.5939** | **−39.59 %** |
| Core + both packs (big tables) | 7.1762 | −22.50 % |

- **(1) A new pack helps a new domain:** 39.6 % against the bar of ≥ 20 %: **pass**. (The Wikipedia-trained core is *worse than uniform* on Shakespeare, 9.26 against ln 8192 = 9.01: confidently wrong out of domain, so this bar was easy.)
- **(2) Exact removal at scale: FAIL.** After removing the Shakespeare pack from the big memory by re-reading its documents from the same file, the Wikipedia validation loss returned to within 0.000003 nats of its value before the addition, but the loss on the Shakespeare test half (core + Wikipedia memory) moved by **0.0138** (bar: 0.001), 640,990 counts were not found to remove, and the tables are not byte-identical to before.
- **(3) Exact composition and per-document removal in an eviction-free configuration: pass** (`tests/test_countmemory_hzip.py`: pack X + pack Y is byte-identical to one pack with all documents; removing document 2 by re-reading its chunk equals building without it; ingest from a pack equals direct ingest).
- **(4) hyperzip requirements: pass** (wrong-tokenizer pack refused, flipped byte refused, ingest from a pack matches direct ingest).
- **Frozen verdict: FAIL** (requirement 2 not met).
- **Why exactness fails at scale, and the finding it gives:** the big tables are *lossy* (a contested cell keeps the entry with the higher count). Adding a pack can evict entries of the older pack permanently, and entries of the new pack that lose the contest are never stored; removal cannot undo an eviction. That is also why "both packs" is worse than the Shakespeare pack alone: in a fixed-size table a new, low-count domain competes with an established one. Exact add, remove and compose hold only when nothing is evicted.
- **What it means for the design:** the exact, reversible knowledge-pack property needs a store with **no eviction**: the Protocol's thin-provisioned slot store, with the pair key hashed to a 62-bit slot address (about 10⁻⁶ chance of any collision among 10⁸ keys), grows by exactly the number of distinct keys and never drops a count. That store-backed count memory is the next build; it also removes the capacity limit that flattened the ingest curve in P3-lite.

#### Result of V1 — the coverage law: **FAIL by the frozen rule, with a clear reading** (**measured**, 2026-10-19)
Script `experiments/protocol/v1_coverage.py`, raw numbers `experiments/protocol/results/v1/`. Exact coverage (64-bit keys, no table, no eviction) of the 282,664 validation positions by prefixes of the ingest corpus B:

| Ingested (share of B) | Pair coverage, order 1 | order 2 | order 3 | order 4 | Measured gain | Predicted from coverage | Error (points) |
|---|---|---|---|---|---|---|---|
| 3 % (3.1 M) | 84.7 % | 45.0 % | 17.7 % | 7.2 % | 2.03 % | 2.34 % | +0.32 *(fit)* |
| 10 % (10.4 M) | 91.5 % | 59.5 % | 28.6 % | 13.2 % | 4.35 % | 4.26 % | −0.09 *(fit)* |
| 30 % (31.3 M) | 95.3 % | 70.5 % | 39.5 % | 20.5 % | 6.69 % | 6.63 % | −0.06 *(fit)* |
| 60 % (62.7 M) | 97.0 % | 76.8 % | 47.0 % | 26.2 % | 8.05 % | 8.48 % | **+0.43** |
| 100 % (104.4 M) | 97.8 % | 80.6 % | 52.0 % | 30.2 % | 8.49 % | 9.76 % | **+1.27** |

- **The law found:** fitted on the three smallest sizes, non-negative least squares over subsets of the four regressors chose a single one, the pair coverage of order 4: **gain ≈ 0.32 points per percent of validation positions whose (4-token context, next token) occurred in the ingested text.** (The frozen recipe, a sum of up to four coefficients fitted on three points, is under-determined; choosing the best non-negative subset was my resolution of that, recorded here.)
- **Verdict against the frozen bar:** the 60 % prediction is within 1.0 point (0.43), the 100 % prediction is not (1.27 too high): **fail**.
- **Capacity check (reported, frozen):** predicted minus measured at 100 % is +1.27 points, more than 0.5, so **the flattening of the ingest curve is attributed to table capacity (evictions), not to the data**: the text still supplies new 4-gram pairs (coverage kept rising from 26 % to 30 %), but the lossy tables kept about 1.3 points less than coverage would predict. An exact, non-evicting store should recover most of that (an estimated 9.8 % instead of 8.5 % at 104 M tokens; **estimate**, not measured).
- **Why it matters:** the gain of this memory can be predicted from the text alone, cheaply, before building anything, and it tells where a capacity limit begins. Coverage still grows by about 4–6 points per doubling of the ingested text at the top of the range, so more text would add gain at about 0.3 points per point of coverage until the high-order coverage saturates; no extrapolation beyond the data is made here.

#### Result of G1 — a learned mixing gate: **FAIL, a small consistent gain** (**measured**, 2026-10-19)
Script `experiments/protocol/g1_gate.py`, raw numbers `experiments/protocol/results/g1/`. A gate with 8 hidden units, seeing only features independent of the true next token (memory order used, log context total, the core's entropy and maximum probability), trained on the calibration set C and evaluated on validation, against the 20 fixed weights of P3-lite, for each of the three cores:

| Core | Fixed-weight mixture | Gated mixture | Improvement |
|---|---|---|---|
| core 0 | 3.8023 | 3.7939 | +0.220 % |
| core 1 | 3.8115 | 3.8043 | +0.188 % |
| core 2 | 3.7861 | 3.7784 | +0.205 % |

- **Verdict against the frozen bar** (every core at least 0.5 %; partial: mean at least 0.25 %): mean **0.205 %**: **fail**. The effect is the same size in all three cores, so it is real but small; the core's uncertainty adds little information about when to trust the counts beyond the order and count already used by the fixed weights. As the literature on adaptive mixtures suggests, this is an improvement and not a discovery.
- **A side note on a number:** these mixtures (3.8023, 3.8115, 3.7861) are about 0.25 % worse than the P3-lite ones (3.7930, 3.8024, 3.7772) because the memory here was built from the hyperzip pack (documents of 8,192 tokens, so contexts do not cross chunk boundaries, and the eviction order differs). Both sides of each comparison above use the same memory.

#### Result of H2 — the pack as a shared dictionary for hyperzip (**measured**, ideal code lengths, 2026-10-19)
Script `experiments/protocol/h2_dictionary.py`, raw numbers `experiments/protocol/results/g1/h2.json`. The WikiText-103 validation text (1,146,846 bytes, 282,664 tokens, 4.06 bytes per token):

| Compressor | Bits per byte | Ratio |
|---|---|---|
| zlib -9 | 2.798 | 2.86 : 1 |
| xz -9e (this 1.1 MB file) | 2.318 | 3.45 : 1 |
| bzip2 -9 | 2.223 | 3.60 : 1 |
| size-S core alone (3.7 MB of weights) | 1.473 | 5.43 : 1 |
| core + count memory built from the Wikipedia pack | **1.348** | **5.93 : 1** |

- **Reading:** with the pack and the core shared in advance, the same bytes cost about 42 % less than xz on this small file, or 32 % less than a *large-file* xz (1.98 bits per byte on 80 MB, section 9.5). The core alone already carries most of this (1.473); the count memory adds 0.125 bits per byte (8.5 %).
- **What must be shared:** the pack as a `.hzip` (133 MB with zlib) and the core (3.7 MB); the receiver rebuilds the tables in about 135 s on one CPU thread (3.0 GB of RAM). The shared 137 MB pays for itself after about **1.7 GB** of text compressed this way (**estimate**, against a large-file xz).
- **Limits, stated plainly:** these are ideal code lengths, as in C2; no arithmetic coder was built, and a real codec needs bit-identical probabilities on both machines (the neural part has batch-invariant kernels, the count part is integer arithmetic, but the combination was not tested). The dictionary is **domain-specific**: the same core scored 5.07 bits per byte on out-of-domain text in C2, worse than bzip2, and a Wikipedia pack does not help Shakespeare (K1, −0.78 %). This sizes the option "codec id 3" of hyperzip; it does not build it.

#### Result of R1 — count-referenced selective training: **FAIL, clearly harmful** (**measured**, 2026-10-19)
Scripts `experiments/protocol/r1_features.py`, `r1_train.py`, `r1_analyze.py`, driver `run_r1.sh`; raw numbers `experiments/protocol/results/r1/`. Nine size-S cores trained on A with random aligned 512-token windows (same steps, optimizer and compute), the loss restricted to the top 50 % of each batch's tokens under the score, then mixed with the count memory (weights fitted on C):

| Arm | Core alone (mean ± sd) | Core + counts (mean ± sd) | vs all tokens, per seed |
|---|---|---|---|
| all tokens (baseline) | 4.2060 ± 0.0188 | **3.8407 ± 0.0140** | — |
| resid (where the memory is weak) | 4.7435 ± 0.0027 | 4.0075 ± 0.0018 | −4.38 %, −4.74 %, −3.92 % |
| excess (Rho-1 recipe, memory as reference) | 4.4544 ± 0.0181 | 4.0744 ± 0.0136 | −5.65 %, −6.61 %, −5.99 % |

- **Verdict against the frozen bar** (an arm at least 1 % better than "all" on average and 0.5 % in every seed): both arms are 4–6 % **worse** in every seed. **Fail.**
- **Why, from the features:** the memory has *some* context for every position (order 1 always), but gives the true next token probability exactly 0 at 50.0 % of positions (mean p_mem 0.216). The "resid" score therefore kept almost only those positions, so the core trained on rare and hard tokens and lost accuracy on ordinary ones, which the mixture still needs it for. The Rho-1 "excess" arm kept positions where the core is worse than the memory, which are exactly what the memory already covers, and was worse still. Halving the tokens the gradient sees at equal compute is a loss, not a saving, here.
- **Baseline note:** the all-token baseline here (3.8407) is worse than P3-lite's core + counts (3.7909) because this run used aligned windows (fewer distinct contexts per epoch than random offsets) and the memory built from the hyperzip pack; both arms of the comparison share those conditions.
- **What it changes:** the cheap token-selection levers have now failed three times (C7 chunk selection, R1 resid, R1 excess). The core needs to see ordinary text; the memory's value is in what it adds at inference, not in steering training.

#### HZ — hyperzip's purpose: a *knowledge file* the framework reads and trains from — FROZEN protocol (written 2026-10-20 17:51 CEST, before any code or run; later edits are logged below the block, never silent)
**The idea, stated honestly.** Text itself compresses only to about its entropy (section 9.1, C2, H2). What can shrink much further is the *knowledge a model needs from it*: which continuations follow which contexts, and how often. A **knowledge file** is a `.hzip` holding exactly that: for context lengths 1–4, every context seen at least `m` times, its total count, and its `K` most frequent next tokens with their counts, counted **exactly** (64-bit sorting, no hash table, no eviction). The framework (i) reads it as an instant memory at inference, without the corpus, and (ii) **expands** it into synthetic training text on demand: the honest form of the original "zip bomb" idea. Expansion is a bounded stream (a token budget per request, never written out unasked), and no amount of expansion holds more information than the file.

**File format (v1).** A `.hzip` of kind *bytes*; chunk 0 is a JSON manifest (format name, orders, `K`, `m`, hash seed, tokenizer hash, counts per order); then, per order, chunks of sorted context keys, totals and continuation lists in a compressed-sparse layout (only the continuations that exist, at most `K`). Chunk `cluster` = order. Read through the budgeted hyperzip reader, which refuses a corrupted or oversized file; the loader refuses a file for another tokenizer. Context keys are 51-bit hashes (the low 13 bits address the 8,192-token vocabulary during counting): about 0.5 expected colliding pairs among 5×10⁷ contexts, reported, not hidden.

**HZ1 — how small, and how much knowledge survives.** *Source:* B (104.4 M tokens, about 424 MB of text). *Variants:* (m, K) = (2, 8) **primary**, (1, 8), (2, 4), (5, 4); the primary also at 10 % and 30 % of B, to measure how the file grows with the corpus. *Evaluation:* the three P3-lite cores, mixed with the knowledge file exactly as with the count memory (weights fitted on C only), on the validation set. *Reference points:* the full lossy count memory (P3-lite run 4, gain 8.49 %, 3.0 GB in RAM) and the corpus's own hyperzip encoding as a token pack (the `.hzip` pack used in K1–R1, measured size). *Pass (primary):* the knowledge file is at least **2× smaller** than that token pack **and** retains at least **80 %** of the 8.49 % gain (≥ 6.79 %). *Partial:* smaller than the pack and ≥ 60 %. *Fail:* otherwise. Reported: the size–gain curve of all variants, query speed, and a growth exponent of file size versus corpus size, with any extrapolation to larger corpora labelled an estimate.

**HZ2 — training from the file (the zip-bomb analogue).** *Generator:* sample text from the primary knowledge file: at each step the longest stored context gives the next-token distribution (its kept continuations, the missing mass backing off to the next shorter context); streams start from a token drawn from the order-1 counts; seeded and deterministic. *Arms* (size-S core, Gate 1(a) settings, **60 M tokens** = 3,662 steps, seeds 0, 1, 2; every batch draws its windows half from A and half from the second source): **A2** = A only (two passes, the baseline); **AB** = A + real tokens from B (the reference: what the corpus itself would teach); **AS** = A + synthetic tokens expanded from the knowledge file of B. *Metric:* validation loss of the **core alone** (no memory at inference: the question is whether the file teaches the network). *Pass:* `L(A2) − L(AS)` is at least **50 %** of `L(A2) − L(AB)` on average, and AS is better than A2 in every seed. *Partial:* AS better than A2 in every seed, below 50 % of the real-data gain. *Fail:* otherwise. Reported: synthetic tokens per second and per byte of file.

**Declared limitations:** n-gram statistics up to 4 tokens are local; a transformer can learn more from real text than from text sampled from them, so HZ2 measures how much of the corpus's teachable content survives the distillation, and a pass would still not mean the file replaces the corpus; one corpus, same domain as the evaluation; the exact counter holds one order's keys in RAM at a time (about 2 GB for 10⁸ tokens), so far larger corpora need the bucketed, on-disk version, which is not built.

#### Result of HZ1 — knowledge files: **FAIL as frozen; an exploratory design meets the bar, to be confirmed** (**measured**, 2026-10-20)
> **⚠ Correction (2026-10-20, below: "CORRECTION — knowledge-file loader bug"):** the gains in this block for every file with more than 1,048,576 contexts in an order were computed with a loader that corrupted those contexts' keys. The analysis "rare contexts hurt" in this block is **withdrawn**. The file sizes, the frozen verdict (fail, on size) and the HZ1b and HZ3 results are unaffected.
Library `python/kansai/knowledge.py` (tests `tests/test_knowledge.py`: exact counts against a dictionary, pruning, a round trip through the budgeted hyperzip reader, refusal of a foreign or corrupted file, vocabulary sums ≤ 1, a generator that is deterministic, budgeted and faithful to its source within 0.012); script `experiments/protocol/hz1_knowledge.py`; raw numbers `experiments/protocol/results/hz/`. Every number below was measured on a file **loaded back from disk**. Gain = improvement of the three P3-lite cores on the validation set when mixed with the file (weights fitted on C), against the core alone; the full lossy count memory gave 8.49 %. Text bytes of B: 416.8 MB; its token pack (zlib): 133.1 MB.

| Variant | m | K | Corpus | File | vs its text | vs token pack | RAM | Gain (with back-off) |
|---|---|---|---|---|---|---|---|---|
| **primary** | 2 | 8 | 100 % | 204.7 MB | 2.0× | 0.65× | 1.17 GB | 2.79 % (3.12 %) |
| m2K8_f0.1 | 2 | 8 | 10 % | 25.8 MB | 1.6× | 5.17× | 0.14 GB | 3.42 % |
| m2K8_f0.3 | 2 | 8 | 30 % | 69.2 MB | 1.8× | 1.92× | 0.39 GB | 4.03 % |
| m2K4 | 2 | 4 | 100 % | 186.2 MB | 2.2× | 0.71× | 1.06 GB | 2.29 % |
| m5K4 | 5 | 4 | 100 % | 65.5 MB | 6.4× | 2.03× | 0.37 GB | 4.23 % |
| m1K8 | 1 | 8 | 100 % | 575.6 MB | 0.7× | 0.23× | 3.55 GB | 1.31 % |
| x_m2K255 *(exploratory)* | 2 | 255 | 100 % | 256.2 MB | 1.6× | 0.52× | 1.51 GB | 4.63 % (4.75 %) |
| x_m5K255 *(exploratory)* | 5 | 255 | 100 % | 134.2 MB | 3.1× | 0.99× | 0.81 GB | 8.36 % (8.45 %) |
| x_m10K255 *(exploratory)* | 10 | 255 | 100 % | 95.2 MB | 4.4× | 1.40× | 0.60 GB | 9.38 % (9.44 %) |
| x_m20K255 *(exploratory)* | 20 | 255 | 100 % | 70.0 MB | 6.0× | 1.90× | 0.45 GB | 8.73 % (8.80 %) |
| x_m50K255 *(exploratory)* | 50 | 255 | 100 % | 46.8 MB | 8.9× | 2.85× | 0.31 GB | 7.29 % (7.39 %) |

- **Frozen verdict: FAIL.** The primary (m = 2, K = 8) is 204.7 MB, *larger* than the token pack (0.65×), and keeps only 2.79 % gain (33 % of 8.49 %).
- **Two causes, found with the frozen variants and confirmed with exploratory ones (x_):** (1) **the cap of K continuations** sets the true token's probability to zero at every frequent short context with more than K continuations; lifting it to 255 raised the m = 5 file from 4.23 % to 8.36 %. (2) **Rare contexts hurt:** a context seen only a few times gives a sparse guess that pre-empts a better-informed shorter context. Keeping singletons (m = 1) gave the worst file (575.6 MB, larger than its text, 1.31 %), m = 2 with every continuation 4.63 %, m = 5 8.36 %, m = 10 **9.38 %** — more than the full count memory, whose evictions happened to drop rare contexts too.
- **The exploratory frontier:** m = 20 gives a 70.0 MB file (6.0× smaller than its text) with 8.73 %; **m = 50 gives a 46.8 MB file (8.9× smaller than its text, 2.85× smaller than the token pack) with 7.29 %, 86 % of the full memory's gain, in 0.31 GB of RAM instead of 3.0 GB.** This meets the frozen bar (≥ 2× smaller than the pack, ≥ 80 % of the gain) **but was chosen after seeing validation results**, so it is not claimed; it goes to a confirmatory test on the untouched test split (HZ1b, below).
- **Growth with the corpus (frozen m = 2, K = 8):** 25.8 MB at 10 % of B, 69.2 MB at 30 %, 204.7 MB at 100 %: file size grew about as the corpus to the power 0.90 in this range (**measured** exponent from three points; no extrapolation is claimed).

#### HZ1b — confirmatory test of the knowledge-file design on the untouched test split — FROZEN protocol (written 2026-10-20 18:45 CEST, before any evaluation on the test split)
The WikiText-103 **test** split (323,640 tokens) has not been used by any experiment in this document. The design is fixed now, from the exploratory frontier of HZ1, before looking at it.
- **Primary:** the already-built file `knowledge_x_m50K255.hzip` (m = 50, K = 255, 46.8 MB, 2.85× smaller than the token pack). **Secondary:** `knowledge_x_m20K255.hzip` (m = 20, 70.0 MB). Files are used exactly as built; no rebuilding, no tuning.
- **Reference:** the full count memory of P3-lite run 4 (single-stream ingest of B, the big per-order tables), evaluated the same way.
- **Procedure:** score the three P3-lite cores on the test windows; fit mixing weights on the calibration set C only (as everywhere); compute the gain over the core alone on the test split for the reference memory and for each file (no back-off, the semantics used throughout).
- **Pass:** the primary file's mean gain on the test split is at least **80 %** of the reference memory's mean gain on the test split, and at least 75 % in every core. (Its size, 2.85× smaller than the token pack, is fixed and already meets the other half of the bar.) **Fail:** otherwise. The secondary is reported, not judged.

#### Result of HZ1b — the knowledge file, confirmed on the untouched test split: **PASS** (**measured**, 2026-10-20)
Script `experiments/protocol/hz1b_confirm.py`, raw numbers `experiments/protocol/results/hz/hz1b.json`. The three cores scored 4.1145 on the test split alone (632 windows).

| Memory | Size | Gain on the test split (per core) | Share of the reference gain |
|---|---|---|---|
| Reference: full count memory (3.0 GB in RAM, rebuilt from the corpus) | — | 7.87 % (7.80, 7.87, 7.94) | 100 % |
| **Primary knowledge file, m = 50** | **46.8 MB** | **6.69 %** | **85.1 %** (84.7, 85.2, 85.3) |
| Secondary knowledge file, m = 20 | 70.0 MB | 8.00 % | 101.6 % (101.3, 101.9, 101.6) |

- **Verdict against the frozen bar** (≥ 80 % on average, ≥ 75 % in every core): **PASS.** The design was fixed from validation results before the test split was looked at, and the test result reproduces the validation one (86 % there, 85 % here).
- **What is now shown:** a 46.8 MB `.hzip` knowledge file, **8.9× smaller than the 416.8 MB of text it was distilled from and 2.85× smaller than that text's own token pack**, read through the budgeted hyperzip reader in about 7 s into 0.31 GB of RAM, gives a size-S core 85 % of the improvement that the full 3.0 GB count memory gives, on text none of them has seen. A 70 MB file gives all of it.
- **What it is not:** it is not a replacement for the text (it cannot reproduce it, by design); the knowledge it keeps is short-range (up to 4 tokens of context); it was tested on one corpus with evaluation text from the same domain (Wikipedia), where n-gram knowledge transfers best; the comparison is with this project's count memory, not with a trained model of the same size.

#### HZ3 — does the knowledge file's advantage grow with the corpus, and can it be built without the corpus in RAM? — FROZEN protocol (written 2026-10-20 19:09 CEST, before any HZ3 run)
- **Builder:** `KnowledgeMemory.from_hzip_pack` → `build_external` (bucketed, on disk; verified byte-identical to the in-RAM build by `tests/test_knowledge.py`). Source: the Wikipedia pack (12,749 documents of 8,192 tokens); corpus sizes = the first 10 %, 30 % and 100 % of its documents. Designs: the confirmed m = 50, K = 255 and m = 20, K = 255. Each build runs in its own process so its peak memory can be read.
- **Measurements per build:** file bytes; text bytes of the same documents (at 4.0 bytes per token, the measured average of the training split) and the ratio text / file; gain on the validation set with the three cores (weights fitted on C), and its share of the full count memory's gain at the same corpus size (P3-lite: 4.35 % at 10 %, 6.69 % at 30 %, 8.49 % at 100 %); peak resident memory; temporary disk.
- **Pass (m = 50, judged):** (a) file size grows **sublinearly**: the log-log slope of size against corpus tokens from 10 % to 100 % is **below 0.85**; and (b) the advantage grows: the text-to-file ratio at 100 % is **at least 1.2×** the ratio at 10 %. **Fail** if (a) or (b) does not hold. Reported, not judged: (c) the share of the reference gain at each size; the same figures for m = 20.
- **Builder at scale (judged separately):** at 100 % with 64 buckets, peak resident memory is **at most one third** of the in-RAM builder's (measured on the same corpus, m = 50), and the file is byte-identical to the in-RAM build's. **Fail** otherwise.
- **Declared limitations:** one decade of corpus size (WikiText-103 is all that is on disk; larger corpora need a download and the SSD); a fixed m means a relatively stricter cut at small corpus sizes, which is part of what is measured; document boundaries every 8,192 tokens make these files differ slightly from the single-stream ones of HZ1/HZ1b.

#### CORRECTION — knowledge-file loader bug (found and fixed 2026-10-20)
- **The bug:** a knowledge file stores each chunk's first context key absolutely and the rest as deltas. The loader summed the deltas across **all** chunks of an order instead of restarting per chunk, so every context after the first chunk (1,048,576 contexts) got a wrong key and could never be found. The files on disk were always correct; only loading was wrong. The test suite missed it because its files had one chunk per order.
- **How it was found:** while planning a streaming version of the save step I re-read the loader. A check of every built file then found keys outside the 51-bit range in exactly the orders with more than one chunk.
- **Fix and guard:** the running sum now restarts per chunk; the loader refuses any key outside the 51-bit range; `tests/test_knowledge.py` saves a file with 37 contexts per chunk and requires identical keys and answers after loading (the old loader fails this test).
- **What it affected, re-measured from the same files** (validation set, the three cores, weights fitted on C; full lossy count memory: 8.49 %):

| Variant | m | K | Corpus | File | Gain first reported | Corrected gain (with back-off) |
|---|---|---|---|---|---|---|
| primary | 2 | 8 | 100 % | 204.7 MB | 2.79 % | **8.91 %** (9.42 %) |
| m2K8_f0.1 | 2 | 8 | 10 % | 25.8 MB | 3.42 % | **3.47 %** |
| m2K8_f0.3 | 2 | 8 | 30 % | 69.2 MB | 4.03 % | **5.83 %** |
| m2K4 | 2 | 4 | 100 % | 186.2 MB | 2.29 % | **7.82 %** |
| m5K4 | 5 | 4 | 100 % | 65.5 MB | 4.23 % | **6.11 %** |
| m1K8 | 1 | 8 | 100 % | 575.6 MB | 1.31 % | **9.67 %** |
| x_m2K255 | 2 | 255 | 100 % | 256.2 MB | 4.63 % | **11.09 %** (11.11 %) |
| x_m5K255 | 5 | 255 | 100 % | 134.2 MB | 8.36 % | **10.30 %** (10.34 %) |
| x_m10K255 | 10 | 255 | 100 % | 95.2 MB | 9.38 % | **9.61 %** (9.67 %) |
| x_m20K255 | 20 | 255 | 100 % | 70.0 MB | 8.73 % | **8.73 %** (8.80 %) |
| x_m50K255 | 50 | 255 | 100 % | 46.8 MB | 7.29 % | **7.29 %** (7.39 %) |

- **What changes:** (1) the frozen HZ1 primary is still a **fail**, on size alone (204.7 MB, 0.65× the token pack); its corrected gain, 8.91 %, would have met the gain half of the bar; (2) **"rare contexts hurt" is withdrawn**: keeping more contexts helps steadily (m = 50: 7.29 %, m = 20: 8.73 %, m = 10: 9.61 %, m = 5: 10.30 %, m = 2: 11.09 %), and the exact knowledge file *beats* the lossy count memory (11.09 % against 8.49 %), as V1's capacity reading predicted; the lossy memory's evictions were a cost, not a useful pruning; (3) the cap on continuations does matter, by 2–4 points (m = 5: K = 4 6.11 % against K = 255 10.30 %; m = 2: K = 8 8.91 % against K = 255 11.09 %), but it was not the main cause of the first poor numbers; the bug was; (4) the m = 20 and m = 50 files had at most 649,105 contexts in any order, so **HZ1b (pass) and all of HZ3 are unaffected**, which their unchanged re-evaluation confirms (8.73 % and 7.29 %, identical to before); (5) **HZ2's synthetic arm was invalid** (its text was generated from the wrongly loaded primary file) and is being re-run; its earlier results are kept apart in `experiments/protocol/results/hz2_AS_run1_INVALID/`.
- **The corrected picture:** knowledge files give a smooth trade-off between size and gain, from 46.8 MB (7.29 %) to 256 MB (11.09 %), all far below the 3.0 GB of RAM the lossy memory needs and all exact.

#### Result of HZ3 — scaling with the corpus, and the on-disk builder: **FAIL on both frozen bars; the quality retained grows** (**measured**, 2026-10-20; unaffected by the loader bug)
Scripts `experiments/protocol/hz3_build.py`, `hz3_eval.py`, `run_hz3.sh`; raw numbers `experiments/protocol/results/hz/hz3_*.json`.

| m | Corpus | Tokens | File | Text / file | Gain | Share of the count memory's gain at that size |
|---|---|---|---|---|---|---|
| 50 | 10 % | 10.4 M | 5.0 MB | 8.43× | 1.69 % | 38.8 % |
| 50 | 30 % | 31.3 M | 14.7 MB | 8.51× | 3.92 % | 58.6 % |
| 50 | 100 % | 104.4 M | 46.8 MB | 8.93× | 7.29 % | 85.8 % |
| 20 | 10 % | 10.4 M | 7.7 MB | 5.41× | 2.64 % | 60.6 % |
| 20 | 30 % | 31.3 M | 22.4 MB | 5.59× | 5.25 % | 78.5 % |
| 20 | 100 % | 104.4 M | 69.9 MB | 5.97× | 8.73 % | 102.8 % |

- **Scaling, frozen bar (m = 50):** file size grew with a log-log slope of **0.975** (bar: below 0.85) and the text-to-file ratio grew only **1.06×** from 10 % to 100 % (bar: 1.2×): **fail**. At a fixed m the file grows almost in proportion to the corpus.
- **What does grow:** the **share of the knowledge kept** at a fixed m: 39 % → 59 % → 86 % (m = 50) and 61 % → 79 % → 103 % (m = 20) as the corpus grows tenfold. A fixed threshold is a stricter cut on a small corpus; on a larger one the same file size buys more of what the corpus teaches. Whether this continues past 10⁸ tokens is not measured (WikiText-103 is all that is on disk).
- **On-disk builder, frozen bar:** the file it wrote is **byte-identical** to the in-RAM build at 100 % (and at every bucket count in the test), and it needed 0.84 GB of temporary disk (8 bytes per token for one order at a time). Peak memory was 1.66 GB against the in-RAM builder's 2.87 GB, **0.58×** (bar: at most 0.33×): **fail**. *Diagnosis:* the peak is set by the 2²⁴-key in-memory buffer (shrinking it to 2²¹ keys lowered the build peak from 1.93 to 1.01 GB) and by the output tables, which are still held in RAM until saving. Truly bounded memory needs the output streamed bucket by bucket into the file.
- **After the fix (post-hoc; does not change the frozen verdict):** `KnowledgeMemory.write_external` (used by `from_hzip_pack(..., out_path=...)`) writes the kept contexts straight into the file, holding at most the buffer, one bucket and one chunk of output. At 100 % (m = 50, 64 buckets, 2²¹-key buffer) it loaded back to tables **identical** to the in-RAM build, with a peak of **1.10 GB** and a 46.8 MB file (the same size as the in-RAM build's), or **0.65 GB** with one chunk per bucket and a 50.7 MB file; the in-RAM builder needed 2.87 GB, and that figure grows with the corpus while these do not (by design; measured only at 10⁸ tokens). Tested in `tests/test_knowledge.py`.

#### Result of HZ2 — training from the expanded knowledge file: **FAIL; synthetic text hurts** (**measured**, 2026-10-20)
Scripts `experiments/protocol/hz2_generate.py`, `hz2_train.py`, `run_hz2.sh`; raw numbers `experiments/protocol/results/hz/hz2_*.json`. The synthetic arm was **re-run** after the loader fix (the first run, generated from the wrongly loaded file, is kept apart in `results/hz2_AS_run1_INVALID/`; it failed the same way). Synthetic text: 31,997,952 tokens in 4,096 streams, generated from the primary file in 110 s (291 k tokens/s on one CPU thread); it reads as locally fluent Wikipedia-like n-gram text ("In the late 1960s , , in the days after the hurricane , and the first …").

| Arm (60 M tokens; half of every batch from A) | Validation loss, seeds 0 / 1 / 2 | Mean |
|---|---|---|
| A2: A only (two passes) | 3.9175 / 3.9642 / 3.9128 | 3.9315 |
| AB: A + real text from B | 3.9034 / 3.9315 / 3.8870 | 3.9073 |
| AS: A + synthetic text expanded from the knowledge file | 4.1865 / 4.1668 / 4.1874 | 4.1802 |

- **Verdict against the frozen bar** (AS better than A2 in every seed and capturing ≥ 50 % of the real-data gain): AS is **worse** than A2 in every seed, by 0.249 nats on average. **Fail.**
- **Reading:** text sampled from 4-token statistics teaches a transformer the local statistics (which it learns from real text anyway) together with sentence-level incoherence, and the incoherence costs more than the extra local signal helps. The real extra text helped only 0.024 nats on average (per seed 0.014, 0.033, 0.026), so the test had little room to show a positive effect; the negative effect is far larger than that room.
- **What it settles for hyperzip:** the "zip bomb" half of the original idea, made safe, works as a mechanism (bounded, deterministic, 291 k tokens/s) but **does not teach**: a knowledge file should be used *at inference*, as HZ1b showed, not expanded into training data. No amount of expansion holds more information than the file, and this experiment shows the expansion also misleads.

#### HZ4 — knowledge files from a corpus ten times larger — FROZEN protocol (written 2026-10-20 23:06 CEST, before the corpus is processed; later edits are logged below the block, never silent)
**Question.** Does a knowledge file of a fixed size get better when it is distilled from ten times more text?
- **Corpus:** English Wikipedia, snapshot 2023-11-01 (Hugging Face `wikimedia/wikipedia`, files `train-00000` to `train-00007-of-00041`, 2.48 GB of parquet; licence CC BY-SA 3.0 / GFDL), downloaded with the owner's approval. **Every article whose title occurs anywhere in WikiText-103 (train, validation or test) is removed**, so the evaluation text, the calibration set C and the cores' training data are all absent. The text is converted to WikiText's format (punctuation separated by spaces; `@-@`, `@,@`, `@.@` for hyphens, thousands separators and decimal points inside words and numbers), which is approximate, then tokenized with the same 8,192-token BPE and written as a token pack (`.hzip`, 8,192-token documents, the same layout as the Wikipedia pack of K1).
- **Corpus sizes:** **D1** = the first 104,437,243 tokens (the size of B), **D3** = three times that, **D10** = all of it (about 10⁹ tokens expected; whatever the count is, it is reported).
- **Files:** built with the bounded-memory streaming builder, K = 255, m ∈ {50, 150, 500, 1,500} at each size.
- **Evaluation:** the three P3-lite cores, weights fitted on C only, gain over the core alone on the **validation and test** splits, as in HZ1/HZ1b. File sizes in bytes.
- **The comparison that decides:** for each corpus size, the test-split gain **at a file size of 50 MB**, read off the size–gain points of that corpus by linear interpolation in log(size) between the two points that bracket 50 MB (if none bracket it, the nearest point is used and this is flagged).
- **Pass:** gain at 50 MB from **D10** exceeds gain at 50 MB from **D1** by **at least 0.5 percentage points** on the test split. **Fail:** otherwise. *Reported, not judged:* D10 against the WikiText-B file of 46.8 MB (6.69 % on test); the best gain from D10 among the four files; the leak check (share of sampled validation and test 16-grams found in D10, against 3.8 % for B on validation; more than twice that is flagged as possible contamination).
- **Declared limitations:** the format conversion is approximate, so D1 against B measures "different text" as well as "same size"; D1 to D10 is the clean, within-corpus scaling comparison; the cores were trained on WikiText, not on this corpus; one decade of size.

#### Result of HZ4 — a corpus ten times larger: **FAIL; at a fixed file size, more text is worse** (**measured**, 2026-10-21)
Scripts `experiments/protocol/hz4_prepare.py`, `hz4_build_eval.py`, `hz4_analyze.py`, driver `run_hz4.sh`; raw numbers `experiments/protocol/results/hz4/`. Corpus: 1,243,845 English Wikipedia articles kept, 6,465 removed because their titles occur in WikiText-103 (any split), converted to WikiText's format and tokenized: **1,163,024,349 tokens** (3.67 bytes per token; pack 1.41 GB). The 10× build first **crashed** on hyperzip's 256 MB chunk cap (a 416 MB chunk: a million short contexts with up to 255 continuations each); chunks are now capped by continuations as well as contexts (both writers, tested to write identical chunks), and the build was resumed.

| Corpus | m = 1,500 | m = 500 | m = 150 | m = 50 |
|---|---|---|---|---|
| D1 (104 M tokens) | 5.8 MB · 0.56 % | 13.2 MB · 1.46 % | 27.3 MB · 2.77 % | 46.0 MB · 3.94 % |
| D3 (313 M) | 17.1 MB · 1.55 % | 38.7 MB · 2.96 % | 77.0 MB · 4.63 % | 127.8 MB · 5.98 % |
| D10 (1,163 M) | 61.2 MB · 3.29 % | 132.4 MB · 5.15 % | 257.0 MB · 7.00 % | 419.7 MB · **8.29 %** |

(file size · gain on the **test** split; validation within 0.2 points of test everywhere.)
- **Verdict against the frozen bar:** at a 50 MB file, D10 gives 3.29 % and D1 3.94 % (both the nearest point, not bracketed: flagged as the protocol requires); D3, bracketed, gives 3.59 %. **D10 − D1 = −0.65 points** (bar: +0.50). **Fail.**
- **Leak check:** 0.5 % of sampled validation and 2.1 % of test 16-grams occur in D10, against 3.8 % for B: the title filter worked, and nothing here is contamination.
- **What it shows:** for a **fixed budget**, more text makes the file *worse*: a larger corpus needs a stricter cut to fit the same size, and the budget fills with frequent, generic phrases, while what helps the evaluation text is more specific. The **total** gain keeps rising with the corpus when the file may grow (D10: 8.29 % at 420 MB), at about 1.8 points per doubling of file size. And **relevance beats volume:** the 46.8 MB file from WikiText's own article pool gives 6.69 % on the same test split, against 3.94 % for the same amount of general Wikipedia. The format conversion is approximate, so part of that gap may be format, not content.
- **Consequence:** a knowledge file's value comes from matching the text it serves; the right lever is *selecting what goes in* (domain, recency, relevance), not adding more corpus. Notably, this is a selection problem where the target is known (the file's intended use), unlike C7, where selection by loss did not help training.

---

## 8. The capability claim and the Scaling Case

*Added 2026-10-18 after Gate 1(a). Status: **design**. All numbers are **estimates** unless marked.*

### 8.1 What "can train a 1T model" means

The sentence splits into three claims with very different evidence requirements. We state which one each result supports and never use the word "trained" for a level that was not reached.

| Level | Claim | Evidence that would support it | Status |
|---|---|---|---|
| **1. Mechanics** | The framework holds a 10¹²-slot parameter space and applies gradient updates to it. Untouched slots cost nothing (lazy seed). Optimizer state exists only for touched slots. State persists on disk and resumes bit-exactly. | A real training loop with declared size 10¹², reporting touched slots, bytes on disk, IO rate; stop/resume identical. | **Reference implementation built and tested (section 3.2.1)** for a 10¹²-slot store with Adam state and exact resume; **connected to a real transformer's memory layer with bit-identical training (section 7, store-equivalence result)**; not yet measured on an SSD. |
| **2. Learning** | Loss at fixed compute improves as slots grow (10⁶ → 10⁹ → 10¹²). | Gate P1, on real runs. | Not run. |
| **3. Converged** | A 1T model trained to the quality its size justifies. | Cannot be produced on this machine. | Not claimable here. **Target of the Scaling Case.** |

The owner's goal is level 3. Since level 3 cannot be *run* here, the Protocol's claim is the **Scaling Case**: that the framework's accounting is correct, its mechanisms work, and its scaling behaviour is measured well enough that a larger machine running the same protocol has a quantified, falsifiable path to level 3. This is a **feasibility case, not a proof**. It will be worded that way everywhere.

### 8.2 The arithmetic nothing can avoid

Dense training costs about 6·N·D FLOPs (section 1). For N = 10¹² and the compute-optimal rule of thumb D ≈ 20·N (**cited**, Chinchilla), D = 2×10¹³ tokens and the cost is about **1.2×10²⁶ FLOPs**. Effective speeds are rough estimates (sustained, not peak).

| Machine class | Effective FLOP/s | Time for 1.2×10²⁶ FLOPs | Largest compute-optimal dense model in one year |
|---|---|---|---|
| This M4 Pro (measured ~0.9 TFLOPS sustained) | 9×10¹¹ | ~4 million years | ~0.5 B parameters |
| A "better PC": multi-GPU workstation | 10¹⁴ – 10¹⁵ | ~4,000 – 40,000 years | ~5 – 16 B parameters |
| One 8-GPU H100 node | ~3×10¹⁵ | ~1,000+ years | ~30 B parameters |
| ~10,000 H100-class GPUs | ~4×10¹⁸ | ~1 year | ~1 T parameters |

(Compute-optimal size in one year: C = 120·N², so N = √(C/120).)

Two consequences, stated plainly:

1. **A better PC does not change the answer for a dense 1T trained to its limit.** No compression, storage or streaming trick lowers the FLOPs of a dense model. Compression lowers *bytes*, not FLOPs.
2. **What a better PC can do** is run levels 1 and 2 at the full 10¹² slots (the active compute is small), and train a *dense* model of roughly 10–30 B parameters compute-optimally in a year. The Scaling Case may therefore only claim that a bigger machine would reach level 3 **if** the Protocol also removes FLOPs: by sparsity, structure, growth or reuse of trained models. Each such factor needs its own measurement; Gate 1(a) has already removed activation sparsity from the budget for now.

### 8.3 The evidence the Scaling Case will contain

Thresholds are fixed here before any run. A failed item changes the claim; it does not get its threshold moved.

| # | Evidence | Experiment on this machine | Pass | If it fails |
|---|---|---|---|---|
| E1 | **Validated cost model** | Predict step time, resident memory and IO for sizes S, M, L (and a ~100 M model if it fits) with the section 2 formulas and measured constants, then run and compare | error ≤ 15 % on step time, ≤ 5 % on memory at every size, and error not growing with size | the 1T projections carry the larger error as stated uncertainty |
| E2 | **Scaling-law fit** | Fit loss(N, D) on ≥4 sizes spanning ≥2 orders of magnitude in N and ≥3 token budgets; hold the largest run out and predict it | held-out run predicted within 3 %; report the predicted 1T loss with an interval and the extrapolation distance in orders of magnitude | no 1T loss number is published |
| E3 | **Hyper-parameter transfer** | Tune the learning rate on S; test whether it transfers to M and L (standard and µP-style parametrization) | loss within 1 % of each size's own tuned optimum | the budget for a 1T run includes per-size tuning |
| E4 | **Out-of-core step** | One forward/backward/update on a model whose weights plus optimizer state are ≥2× RAM, weights streamed from the SSD; plus a bit-exactness check against the in-RAM run on a smaller twin | measured step time within 20 % of the model; IO stall ≤ 10 % (this is Gate 5); bit-identical on the twin | streaming is excluded from the claim |
| E5 | **Exact resume** | Kill a run at three random points and resume | final weights byte-identical to an uninterrupted run, all three | a months-long run is not claimed to be safe. (**Partly answered 2026-10-18:** training a small Kansai transformer on CPU is bit-deterministic across runs, checked at width 32 and width 256 (batch 16, sequence 64); not yet checked with the Metal backend, with larger shapes, or across a process restart with saved optimizer state. Note that `seed=0` means "random" in `randn`, so reproducible runs need non-zero seeds.) |
| E6 | **Sharding invariance** | Run k logical shards as separate processes on this machine and compare with one device | bit-identical results for k = 1, 2, 4; communication cost modelled, **not measured** | the determinism contract is stated for one device only |

### 8.4 What the Scaling Case will not show

- That a 1T model *converges*, or that the fitted law holds four to five orders of magnitude beyond the largest run here (E2 reports the interval; it does not close it).
- That the system works across many devices. Kansai already has `DeviceMesh`/`DTensor` (`python/kansai/distributed.py`): tensors sharded or replicated across the CPU and Metal backends, with all-reduce (sum) and all-gather collectives for forward and backward, run on concurrent threads. All of that shares one machine's memory, so "devices" are backends and a collective is a decision about which slice runs where, not a transfer. There are no separate memory spaces, no multi-process or multi-machine runs, no network transport, and no pipeline parallelism. E6 is a necessary condition for such a layer, not the layer. A real "run it on a better machine" claim requires multi-process (then multi-machine) sharding to be written and measured on at least a small cluster.
- Anything about data quality at 2×10¹³ tokens.

### 8.5 The MVP definition (the order things are built in)

*Added 2026-10-18.* The MVP is a pipeline: **KansaiML reads training data from a `.hzip` file, trains a model on the Protocol's store, and runs it; the same code has a 1T dense configuration with a measured scaling case.** Each stage has a pass condition; a later stage does not start until the earlier one passes.

| Stage | What | Pass condition | Needs |
|---|---|---|---|
| 1. hyperzip v0 | Safe container, budgeted decoder, tokenized shards with an index, fast codec (section 9.5) | round-trip and fuzz tests pass; every cap refuses | nothing new. **Built and passing 2026-10-18** (`python/kansai/hzip.py`, `tests/test_hzip.py`, benchmark in section 9.5) |
| 2. Reader to batches | Deterministic batch order from a seed; exact resume mid-epoch | training from `.hzip` gives bit-identical losses to training from raw arrays (E5) | stage 1. **Built and passing 2026-10-18** (`tests/test_hzip_training.py`) |
| 3. Train on the Protocol | A small model plus the slot store, trained end to end from a `.hzip` | loss curve equal to the plain-file run; P1 slot-scaling curve | stage 2, Gate P1 |
| 4. Run a 1T demo | Lazily seeded dense 1T: forward pass, then one gradient step, weights streamed from the SSD | measured step time within 20 % of the cost model (E4) | the 2 TB drive |
| 5. Scaling Case | E1–E6 written up with the "cannot show" list | section 8.3 passes, or it names the pieces that failed | stages 1–4 |

**Estimates for stage 4** (4-bit weights ≈ 500 GB): the forward pass reads all of it, ≈ 100 s per token at ≈ 5 GB/s; one optimizer step on a 1,000-token batch costs ≈ 6×10¹⁵ FLOPs ≈ 2 hours at today's ~0.9 TFLOPS, plus minutes of disk traffic; each step rewrites ≈ 500 GB, so tens of steps are within SSD endurance (Gate 4 context). With seeded random weights this is a systems demonstration, not a useful model.

**What the MVP may claim:** "Reads compressed data, trains on the Protocol, and runs and takes gradient steps on a dense 1T model on one machine, with measured costs and a scaling argument for a larger one." **It may not claim** a converged 1T model (level 3): that needs ≈ 1.2×10²⁶ FLOPs. Neither hyperzip nor any compression lowers that figure.

### 8.6 The factor budget the Scaling Case must eventually fill

| Factor | Claimed earlier | Current evidence | Status |
|---|---|---|---|
| Activation sparsity | ~100× | training-free ~1.5× (Gate 1b); trained 90 % costs +11–13 % loss (Gate 1a, S and M) | **removed** from the budget until a follow-up changes it |
| Hardware engines together | ~18× | none yet (Gate 3) | open |
| 4-bit training | ~3× | none yet (Gate 2) | open |
| Model growth / stacking | ~2–5× | **cited** only | untested |
| Reuse of trained models (upcycling, distillation) | unquantified | **cited** only | untested |
| Sparse slot store (Track A) | not a dense factor | Gate P1 | open |

---

## 9. The compression track

*Added 2026-10-18. Status: **design**; no experiment in this section has been run. Figures marked "from memory" are public benchmark numbers recalled without a lookup; each is re-measured in C2 before it is relied on.*

The owner's proposal (the format is named **hyperzip**, `.hzip`, section 9.5): shrink the training data (~80 TB of text for 2×10¹³ tokens, **estimate**: ~4 bytes per token) into a few gigabytes, possibly with a "zip-bomb" style format that the framework reads directly. This section separates what is possible from what is not.

### 9.1 What 80 TB → a few GB can and cannot mean

A few GB is a ratio of roughly **16,000:1**.

| Meaning | Limit | Verdict |
|---|---|---|
| **Lossless** compression of real text | English text carries on the order of 1 bit per character at the very best; the best compressors reach roughly 8–10:1 on a Wikipedia dump (from memory), at a few KB/s, and gzip/xz reach roughly 3–4:1. So 80 TB → at best ~8–10 TB. | **Not possible** |
| **Zip-bomb style** (nested repetition) | A zip bomb gets a million-to-one ratio only because its content is almost pure repetition, i.e. nearly zero information. Real text, even deduplicated, is not that redundant. | **Not possible for real text.** |
| **De-duplication / filtering** | Raw web crawls hold large amounts of exact and near-duplicate text; removing it cuts *size and tokens* by a factor that must be measured (C3), probably a few ×. It does not raise the density of what remains. | Useful, small |
| **Lossy, learned** | A language model *is* a compressor: its probabilities drive an arithmetic coder. A 1T model at 4 bits is ~500 GB for ~80 TB of training text, about 160:1, and it keeps the knowledge, not the text. A model of a few GB can hold on the order of 10¹⁰ bits (about 2 bits per parameter, section 1), so only a small fraction of the knowledge. | **This is what training is.** |
| **Generative / seeded** | A program or teacher model plus a seed can expand to unlimited synthetic text. The information is bounded by the generator's own description length. | Good for verifiable domains (Phase 2); cannot recover web knowledge |

The honest summary: "turn 80 TB into a few GB" has no lossless answer. The lossy answer is the model, which is the thing we are trying to train. Inventing a better data compressor would be a research result in its own right, worth pursuing only for the measured savings it gives.

### 9.2 Compression is not the machine's wall

On this machine the 45 M-token M run took ~22 minutes (**measured**, ~34 k tokens/s). Feeding 2×10¹³ tokens at that rate would take about 19 years even though the data could be *streamed* from shards. Storage and bandwidth for the data are therefore not the limiting resource; **compute is**. Compression helps with bytes, so it is worth the effort only where bytes are the limit:

| Where bytes are the limit | Why | Compression that helps |
|---|---|---|
| Weights of a very large model | 1T parameters at 4 bits = 500 GB; at bf16 = 2 TB | 4-bit codes (built for inference), plus lossless entropy coding of the codes (C1) |
| Optimizer state | roughly 1–2 extra copies of the weights | low-bit state (Gate 2) |
| Activation checkpoints | grow with batch × depth × width | recompute vs store trade-off (Gate 5) |
| The slot store | up to ~1.5 TB if 13 % of 10¹² slots are touched (**estimate**) | 8-bit/4-bit slots, changed-code writes (Gate 4) |
| The training corpus on disk | tens of TB raw | streaming from compressed shards; de-duplication (C3) |

### 9.3 Safe reading of heavily compressed data

A "zip bomb" is dangerous because a decoder will expand it without limit and exhaust memory or disk. The framework can read highly compressed data *safely* if the decoder is **budgeted**: hard caps on total output bytes, expansion ratio, bytes per chunk and decoder memory, enforced while decoding (each chunk is decoded with an output limit equal to its declared size), with refusal (not truncation) on breach. v0 containers do not nest, so there is no recursion to cap. This is a property of the reader, not of the data, and it also protects the framework from malformed or hostile files.

### 9.4 Experiments (measurements, not claims)

| # | Experiment | Output |
|---|---|---|
| C1 | Entropy of the Q4/Q8 weight codes of real models (TinyLlama, Qwen) and what an entropy coder saves, losslessly | bits per weight vs the fixed-width format |
| C2 | **Model as compressor.** Bits per byte of S, M, L, TinyLlama and Qwen on held-out text, against xz and zstd -19 on the same bytes | a table of bits/byte vs parameters: the compression ratio of a learned model and an independent view of the scaling law (E2). Also re-measures the "from memory" figures above. |
| C3 | Exact and near-duplicate fraction (MinHash) of WikiText-103 and any other corpus the owner approves | % of tokens removed and what it does to validation loss (a quick S run) |
| C4 | A budgeted streaming decoder with caps; adversarial test inputs kept small (≤1 MB compressed, expansion caps ≤64 MB) | the decoder refuses on every breach; throughput reported |
| C5 | Bytes per parameter of weights + optimizer + activations in the E4 out-of-core step | the table that makes the 1T memory projection |
| C6 | **hyperzip v0** (section 9.5): write and read `.hzip` files; round-trip, fuzz and cap-refusal tests; throughput of reading tokenized shards | all tests pass; the reader sustains well above the trainer's ~34 k tokens/s |
| C7 | **Selection test.** Score WikiText-103 chunks (exact/near-duplicate removal plus a small-model difficulty score); train S on the top 20 % of tokens versus a random 20 % of the same size, 3 seeds each, equal tokens and settings | validation loss gap between selected and random, reported either way; a gain of ≥ 5 % in loss (about 2× in effective tokens, read off the dense S curve) is the bar for adding the recipe to hyperzip's shard metadata |

#### Result of C2 — a language model as a compressor (**measured**, 2026-10-18)
Script `experiments/protocol/c2_model_as_compressor.py`, raw numbers `experiments/protocol/results/c2/`. Ideal code length (the cross-entropy; no arithmetic coder was run) in bits per byte of text, over 40 windows of 512 tokens scored independently (about 72–83 KB of text per cell), against the classical compressors run on exactly the bytes each model's windows cover. Two texts: the WikiText-103 test set (held out for S; TinyLlama and Qwen have very probably seen Wikipedia) and a slice of this repository's DEVLOG.md (written after the models' training data was collected; out of domain for S).

| Model (16-bit size) | WikiText-103 test | vs best classical | DEVLOG (unseen) | vs best classical |
|---|---|---|---|---|
| zlib -9 / bzip2 -9 / xz -9e (this text size) | 2.93 / 2.59 / 2.70 | — | 3.02 / 2.60–2.72 / 2.81–2.91 | — |
| S, 1.85 M parameters (3.7 MB), trained on half of WikiText-103 | **1.46** | 1.78× better | **5.07** | **0.54× (worse)** |
| TinyLlama-1.1B (2.2 GB) | **0.92** | 2.82× better | **1.33** | 1.98× better |
| Qwen2.5-1.5B (3.1 GB) | **0.88** | 2.95× better | **1.23** | 2.11× better |

- **Reading.** A model that knows the kind of text beats the classical compressors by 1.8–3× at this text size. A model that does not (S on DEVLOG) is much worse than bzip2. The advantage comes from knowledge in the weights, so it depends on the match between model and text.
- **Caveats that change the size of the advantage.** (1) Classical compressors do better on large inputs: xz reached about 1.98 bits per byte on 80 MB of WikiText tokens (hyperzip benchmark above), so against a large-file classical baseline the big models' advantage on the unseen text is about 1.5×, not 2×. (2) The big models' WikiText numbers are probably inflated by training-data overlap; the DEVLOG column is the fair one. (3) Windows are scored independently with a 512-token context; longer contexts would score lower. (4) These are cross-entropies, i.e. what an arithmetic coder would approach; a real codec needs bit-identical probabilities on the encoding and decoding machine (Kansai's batch-invariant kernels exist for this) and was not built.
- **Cost.** Scoring ran at about 300 tokens/s for TinyLlama and 165 tokens/s for Qwen (≈ 1.2 KB/s and 0.7 KB/s of text), with the CPU runtime. Decoding must be sequential and would be slower. The trainer here consumes about 100 KB/s, so a model-based codec is roughly 100× too slow to feed training and would only suit small, valuable data. If the model is counted in the file, it pays for itself only after about 10–16 GB of text for the 1–1.5 B models (S in-domain: about 24 MB); if the model is a shared, pre-agreed dictionary, it is not counted.
- **What it says about 80 TB.** Even the best case here, ≈ 0.9–1.2 bits per byte for a 1–1.5 B model, is about 6–9 to 1; 80 TB would still be roughly 9–13 TB. The ~12–15 to 1 guess I gave in conversation was too optimistic. The earlier bound in section 9.1 stands.
- **Decision for hyperzip.** Codec id 3 (model-based) stays reserved and optional: worthwhile only for small, high-value text where a shared model is acceptable, not for the training stream.

#### Result of C3 (duplicate fraction only) — WikiText-103 (**measured**, 2026-10-18)
From the C7 preparation (`experiments/protocol/c7_prepare.py dedup`; method as in the C7 block: 4,096-token chunks, 1-in-16 sample of 16-token n-gram hashes, 16 s on this machine). Of the 33,065 training chunks, **3.17 %** have at least 20 % of their sampled n-grams already seen in an earlier chunk, **1.19 %** at least 50 % (394 chunks, dropped), **0.65 %** at least 80 %. The detector was validated on a synthetic file first: an exact copy scored 1.00, a half copy 0.53, an unrelated and a reversed chunk 0.00. So WikiText-103 is almost de-duplicated already; de-duplication buys little here, and its effect on validation loss was not measured separately (C7's arms use the non-duplicate chunks only). Web-scale crawls are expected to behave very differently; that is not measured.

#### C7 — FROZEN protocol (written 2026-10-18 16:26 CEST, before any scoring or training run; later edits are logged below the block, never silent)
- **Question.** Does choosing training data by a reference-model score buy fewer-token training, and by how much? Measured on WikiText-103 with the size-S model of Gate 1(a), dense.
- **Data and chunks.** WikiText-103 training tokens (8,192-token BPE of Gate 1(a)), cut into chunks of 4,096 tokens (remainder dropped).
- **De-duplication.** From each chunk take the 16-token n-grams whose hash falls in 1 of 16 buckets (content-defined sample). A chunk is a **duplicate** if at least 50 % of its sampled hashes first occurred in an earlier chunk (and it has at least 20 sampled hashes). Duplicates are dropped before ranking. The fraction dropped, and the fractions at 20 % and 80 %, are reported (this is also the C3 measurement for this corpus).
- **Score.** Two reference models (size S, dense, seeds 100 and 101, 30 M tokens each, Gate 1(a) S settings) trained on the first and second half of the chunks respectively; each scores the chunks of the *other* half (no model scores data it was trained on). Chunk score = mean next-token cross-entropy over its eight 512-token windows. **quality = −score** (lower loss = higher quality), stored as hyperzip chunk metadata; selection goes through `HzipReader.select`.
- **Arms** (each trains size-S dense, Gate 1(a) S settings, 30 M tokens = 1,831 steps, seeds 0, 1, 2):
  - **R (random):** a random 20 % of the non-duplicate chunks (a different random subset per seed).
  - **E (primary selected arm):** the 20 % of non-duplicate chunks with the lowest reference loss (one fixed set; only the training seed varies).
  - **M (exploratory):** the 20 % of non-duplicate chunks centred on the median reference loss.
  - **Calibration:** size-S dense on the full corpus at 15 M and 60 M tokens, seed 0 only (with the existing 30 M result, 4.1759 ± 0.0403 over 3 seeds, this gives the loss-versus-tokens line used to convert a loss gain into an equivalent-token multiplier by interpolation).
- **Metric.** Validation cross-entropy on the full WikiText-103 validation set. Gain = (mean loss R − mean loss E) / mean loss R.
- **Pass:** E gains **≥ 5 %** over R **and** the difference exceeds twice the larger of the two arms' seed standard deviations. **Partial:** gain between 2 % and 5 %. **Fail:** gain below 2 %, or E worse than R. Only E is judged against the bar; M is reported as exploratory and cannot change the verdict.
- **Declared limitations.** Training windows are random 512-token windows from the concatenated selected chunks, so a few windows straddle chunk boundaries; the selected set (~27 M tokens) is seen about 1.1 times in 30 M tokens; one corpus, one model size, a reference model of the same size; the full-data comparison point is the 30 M-token Gate 1(a) result, which sees 30 M distinct tokens; "lowest loss" may favour easy, repetitive text, which is exactly what is being tested.

#### Result of C7 — does selection by reference loss help? **FAIL** (**measured**, 2026-10-18)
Scripts `experiments/protocol/c7_prepare.py`, `run_c7.sh`, `c7_analyze.py`; raw numbers `experiments/protocol/results/c7/`. Everything ran as frozen above: 33,065 chunks, 394 dropped as duplicates, two reference models (validation loss 4.2282 and 4.2135 on half the corpus each), every chunk scored by the model that had not seen it, the "easy" arm selected through `HzipReader.select({"top_quality": 0.2})` on the stored metadata, each arm 6,535 chunks = 26,767,360 tokens, size-S dense, 30 M tokens, seeds 0–2.

| Arm | Reference loss of the chunks (mean, range) | Validation loss (mean ± sd, 3 seeds) | Perplexity | vs random |
|---|---|---|---|---|
| R: random 20 % | 4.268 (3.05–6.45) | **4.1935 ± 0.0356** | 66.25 | — |
| **E: lowest reference loss 20 % (primary)** | 3.947 (2.99–4.10) | **4.2372 ± 0.0230** | 69.21 | **+1.04 % (worse)** |
| M: median band 20 % (exploratory) | 4.280 (4.23–4.33) | 4.2260 ± 0.0222 | 68.44 | +0.77 % (worse) |
| Full corpus, 30 M tokens (Gate 1(a) S dense) | — | 4.1759 ± 0.0403 | 65.10 | −0.42 % |

- **Verdict against the frozen bar:** E would need to be at least 5 % *better* than R and beat twice the seed spread; it is 1.04 % worse, inside the seed spread. **Fail.** The exploratory arm M is also not better. Selecting 20 % of WikiText-103 by this score is no better than taking 20 % at random, and a random 20 % trains as well as 30 M distinct tokens of the full corpus (4.1935 against 4.1759, inside the spread).
- **Calibration (seed 0 only):** full corpus, size S, loss 4.5147 at 15 M tokens, 4.1759 at 30 M (three seeds), 3.8884 at 60 M. Each doubling of tokens lowers the loss by about 7–8 %. Read off this line, R behaves like 28.9 M full-corpus tokens (0.96× of the 30 M it was given), E like 26.5 M (0.88×), M like 27.1 M (0.90×).
- **Correction to the frozen block:** it said a 5 % loss gain would be "about 2× in effective tokens". The measured line says 5 % corresponds to about **1.5×**; 2× would be about 7–8 %. The pass threshold (5 %) was not changed, so the verdict does not depend on this.
- **What was not tested, and could change the answer:** a different score (a quality classifier, the *highest*-loss chunks, a mix that keeps the extremes out), a larger reference model than the student, a noisier corpus (WikiText-103 is curated and almost de-duplicated, so there is little to remove), more training tokens, larger students. The literature reports gains from perplexity-based pruning mainly on noisy web data at larger scale; that is **not** reproduced or refuted here.
- **Literature check (section 4.1):** the best published perplexity-pruning gain is about 1 %, so the 5 % bar was set far above anything reported; the result is consistent with "no effect at this scale".
- **Consequence for the plan:** the "selection and de-duplication, 2–5×" row of the FLOP ledger has no support from this experiment; it stays an open, cited-only claim and is not counted. hyperzip keeps its selection metadata (it is cheap and general), but no recipe is recommended on this evidence. Together with Gate 1(a), the two cheapest FLOP levers tested so far did not work at this scale.

Each compression attempt gets a dated entry in `DEVLOG.md` with its measured ratio, whether it passed and what it changes in the factor budget (8.6). The aim is a ladder of measured savings, not a single leap.

### 9.5 hyperzip (`.hzip`): the format

*Name and extension chosen by the owner on 2026-10-18; not yet checked against existing products.* v0 is a safe container, not a new compression algorithm; the ratio comes from established codecs and from selection.

- **Header:** magic `HZIP`, format version, tokenizer hash (for tokenized shards), the caps (maximum total output, maximum expansion ratio, maximum bytes per chunk), and a CRC-32 of the header. The reader may only tighten the caps; xz decoding additionally has a 256 MiB decoder-memory limit.
- **Chunk table:** per chunk the offset, compressed and uncompressed size, codec id, checksum, and **selection metadata** (quality score, duplicate-cluster id, difficulty score). Chunks decode independently, so the reader can fetch only the chunks a recipe asks for.
- **Codec ids:** 0 raw, 1 zlib, 2 xz (all from the Python standard library; zstd is not installed here and is a later addition); 3 reserved for a model-based text codec (only if C2 shows it is worth its speed; it would require the exact model hash and bit-identical kernels).
- **Payload kinds:** text, or token ids (uint16) with the tokenizer hash. Storing tokens halves the bytes before any codec runs.
- **Reader contract:** a recipe (for example "top 20 % by quality, balanced across clusters, easy to hard") plus a seed yields the same batches on every run, and a run resumes exactly from any step. The decoder enforces every cap while streaming and **refuses** (never truncates silently) on a breach.
- **What it is not:** it does not beat entropy (section 9.1) and does not lower training FLOPs (section 2); it lowers bytes and makes data reading safe and reproducible.

#### Result of C6 — hyperzip v0 (**built and measured**, 2026-10-18)
Code: `python/kansai/hzip.py` (writer, reader, recipes, batches, command line `python3 -m kansai.hzip pack|info|verify`); tests: `tests/test_hzip.py`.

- **Tests (all pass):** round trips for raw, zlib and xz (bytes and uint16 tokens, metadata and empty chunks kept); a failed write leaves no file; selection recipes are deterministic and validated; batches from a `.hzip` in stored order are identical to slicing the raw array; `batch(step)` is a pure function of (file, recipe, seed, step), so a run resumed at any step, across epoch boundaries, sees exactly the same batches as an uninterrupted one; a 32 MiB bomb stored in 5,124 bytes (6,548:1) is refused at open by default and the writer refuses to create one; a table that understates the size (48 MiB behind a claim of 100 bytes) is refused with bounded memory (peak < 16 MiB); an xz stream demanding more decoder memory than the cap is refused; empty, short, wrong-magic, truncated and padded files are refused; **2,100 randomly corrupted files (700 each for raw, zlib, xz): every one was refused, none decoded to different data, none raised another exception** (an unmodified control passes through the same code).
- **Stage-1 pass condition met** (round-trip and fuzz tests pass; every cap refuses). Whether *training* from a `.hzip` gives bit-identical losses to training from raw arrays is stage 2 and is not yet tested; the batch-identity test above is its prerequisite.
- **Benchmark on real data** (`experiments/protocol/hzip_bench.py`, first 20 M tokens of the WikiText-103 training set, 8,192-token BPE, 1 M-token chunks):

| Codec | Stored | vs uint16 tokens | vs original text (~79.8 MB, 3.99 bytes/token) | Bits per token | Pack time | Read speed |
|---|---|---|---|---|---|---|
| raw | 40.0 MB | 1.00:1 | 2.00:1 | 16.00 | 0.0 s | 5.6 M tokens/s |
| zlib | 24.3 MB | 1.65:1 | 3.29:1 | 9.71 | 1.4 s | 4.9 M tokens/s |
| xz | 19.7 MB | 2.03:1 | 4.05:1 | 7.89 | 5.3 s | 4.7 M tokens/s |

  The reader is about 140 times faster than the trainer's ~34 k tokens/s even for xz, so decoding is not a bottleneck here. This sizes the *container*: 4:1 on text with xz, as expected from section 9.1. It is not a new compression result.
- **Preliminary pointer for C2 (not a C2 result).** The Gate 1(a) validation losses imply S ≈ 6.0 and M ≈ 5.25 bits per token on held-out text (4.18 and 3.64 nats), against xz's 7.89 on a training slice, i.e. M ≈ 1.3 bits per byte versus xz ≈ 2.0. The comparison is rough (different splits, 512-token context versus 1 M-token windows) and ignores the model's own size (M is about 14 MB at 16 bits, which cancels the gain on a 80 MB text). It only says the model codec idea (codec id 3) is worth measuring properly in C2.
- **Stage 2 (`tests/test_hzip_training.py`, passing):** a small Kansai transformer trained for 24 real steps (forward, backward, AdamW, gradient clipping). Two runs on the raw array give identical losses (the control); training from an xz-compressed `.hzip` in stored order gives **all 24 step losses bit-identical** to the raw-array run; a selection recipe (top 75 % by quality, shuffled) gives identical losses on every run and a different stream from the raw order; a reader closed and reopened at step 12 continues exactly like the uninterrupted run. Scope: toy model and toy synthetic data; the model/optimizer state itself was kept in memory across the reopen, not saved and reloaded.
- **Not done in v0:** zstd, the model codec, near-duplicate scoring (C7), a C++ reader, memory-mapped reading, multi-file datasets.
- **Added 2026-11-04 (tools, no format change; `tests/test_hzip_tools.py`):**
  - `unpack`, `cat` and `ls`.
  - Parallel packing with threads, byte-identical for any number of workers. xz on 16.8 MB of tokens: 5.5 s on 1 worker, 1.15 s on 8, with the machine busy.
  - `merge` without recompressing (caps never looser than the inputs').
  - `pack-text` from a folder of .txt files or a .jsonl file.
  - `digest`: a SHA-256 of the content alone, meaning kind, tokenizer hash, and each chunk's raw size, metadata and decoded bytes in order. The same data packed with another codec, merged, or split into shards keeps its digest. With a recipe and seed, it fixes the token stream a model saw (VC5's provenance).
  - `HzipDataset`: several shards read as one, with the same recipes, batches and digest as one file.
  - `read_range` / `tokens(start, stop)`.
  - Every new reader refuses corrupt, lying or mixed inputs.
  - Name check: one web search found no product named HyperZip and no other use of `.hzip`. Trademark registries weren't checked.

---

## 10. Metronome

*Added 2026-10-18 at the owner's request. Status: **design**; the only measurement so far is the CPU figure in 10.2.*

### 10.1 What it is

Metronome is the **training schedule** that makes the machine's engines and disk work in lockstep. Training advances in fixed *beats*. On every beat, at the same time: the next hyperzip shard is decoded, the next layer's weights are read from the SSD, the current layer is computed on whichever engines are free (CPU, GPU), and the previous layer's update is written back. The order is fixed in advance, so the run is bit-reproducible and resumes exactly. hyperzip's purpose in the system is to supply the data on the beat; the slot store and its coalesced flushes (section 3.2.1) are the write side.

### 10.2 What "booster" can and cannot mean

A schedule cannot make the chip's FLOPs *faster*; peak FLOP/s is fixed by the hardware. What a schedule can do is raise **utilization** `U = achieved FLOP/s ÷ measured peak FLOP/s of the engines in use`, by (a) hiding disk time behind compute, (b) keeping both CPU and GPU busy at once, and (c) removing idle gaps between kernels. That is a real speed-up in wall-clock time, with a ceiling:
- **Measured (2026-10-18):** CPU fp32 matrix multiply through Accelerate reaches 0.39 / 1.77 / 2.13 TFLOPS at 1,024 / 2,048 / 4,096 square (a large matrix needs to be big to get near peak).
- **Estimated from tokens per second and 6N:** the Gate 1(a) runs on the GPU path reached about 0.8 TFLOPS (size S) and about 1.7 TFLOPS (size L).
- **Not yet measured:** the GPU's peak, and whether CPU and GPU together add up (this is Gate 3). I expect a combined gain of a small factor (roughly 2–4× over one engine), not an order of magnitude; the measurement will say.
- **What it cannot change:** a dense 200B model needs about 4.8×10²⁴ FLOPs and a dense 1T about 1.2×10²⁶. A 2–4× rise in utilization moves those by that factor and no more.

### 10.3 Pre-registered claims and pass conditions

| # | Claim | Test | Pass | If it fails |
|---|---|---|---|---|
| M0 | The cost model predicts a step | Roofline per engine (CPU, GPU, disk); predicted vs measured step time for S, M, L | within 15 % at every size | the 200B/1T projections carry the larger error |
| M0b | **Utilization booster** | `U` for CPU only, GPU only, CPU + GPU concurrently, on a transformer block forward + backward | combined throughput ≥ **1.5×** the best single engine, with results matching the single-engine path | the word "booster" is dropped; Metronome is described as an I/O scheduler only |
| M1 | Out-of-core training is exact | One step with weights forced to stream from disk, on a model that also fits in RAM | bit-identical to the in-RAM run; I/O stall ≤ 10 % of step time | out-of-core training is not claimed |
| M2 | It scales in size | The same at 7B, then 32B (weights streamed) | cost model within 20 %; stall ≤ 10 % | the size limit is stated |
| M3 | A 200B step | One step, 4-bit weights streamed from the 2 TB drive | step completed, stall ≤ 10 %, per-layer outputs reproducible; writes per step logged against the drive's rated endurance | stated as not reached |
| M4 | The Scaling Case | M0–M3 and E1–E6 written up | the cost model was right at every rung, with the "cannot show" list | the claim is narrowed to the rungs that passed |

Estimates for M3, **not** measurements: weights 100 GB and optimizer state 100–200 GB fit the 2 TB drive; one step on a 1,000-token batch costs about 1.2×10¹⁵ FLOPs, around 20 minutes of compute at today's speed, plus about 500 GB of disk traffic (around 100 s at 5 GB/s), so the step is compute-bound and the schedule's job is to keep the disk from adding to it; each step rewrites about 100 GB, so a hundred steps is about 10 TB of writes.

### 10.4 What Metronome does not claim

It does not lower the FLOPs a dense model needs. It does not make a converged 200B (or 1T) model trainable on this machine. It makes the *same schedule* measurable here, at small and medium sizes, and applicable to a larger machine with a cost model that has been checked.

---

## 11. Honest bottom line

- **Possible, if its key miracle holds (P3/G):** a trillion-slot sparse system trained and run on one laptop, every slot written by data, the core trained by gradient, ≈2–6 months of compute — a real, defensible systems result.
- **Not possible:** a *dense* 1T that is full and competes with the models you already run. The most Track B can yield is a trained but mostly empty dense model, and only if all five gates pass and the climb holds.
- **Not shown by Gate 1(a):** that sparsity can never work. It showed that top-k activation sparsity, trained with identical settings and no tuning, costs about 11–13 % loss at 90 % at two small sizes and does not close with width.
- **The goal as stated by the owner (level 3, section 8):** reachable only as a *feasibility case* on a larger machine, and only if the Protocol also removes FLOPs; compression removes bytes, not FLOPs (section 9).
- **To claim publicly:** measured numbers; "trillion-slot sparse store" for Track A; exact inference of models people already own; the fill fraction beside every parameter count.
- **Update 2026-10-21 (section 12):** the plan that keeps the original idea alive is now a ladder of rungs, each built from a published method with its own frozen bar. "Run a 1T model" and "fine-tune a 1T model" on this laptop are realistic once the SSD is here; "a dense 1T trained to its limit" stays a job for ~10⁴ datacenter GPUs for a year (or millions of laptops), and the Protocol's part in it is to make such a run exact, verifiable and low-communication.

---

## 12. Efficient training, and the ladder to a trillion

*Added 2026-10-21 at the owner's request: "make the ML better, it should train efficiently, and work towards a bulletproof plan that lets the original idea live." Status: T1 **built and measured** (12.1); everything else **frozen, not run**.*

"Bulletproof" here means four things, and not that physics can be argued with: (1) every rung uses a method that already works in published, cited work; (2) every claim is worded to say exactly what was measured; (3) every rung leaves a working, useful result even if the rung after it fails; (4) nothing depends on an unproven miracle. The one thing this machine cannot do (a dense 1T trained to convergence, about 1.2 × 10²⁶ FLOPs, section 8.2) is not hidden. It is assigned to the only kind of compute that can do it, and the Protocol's job there is to make that run exact and checkable.

### 12.1 T1: Kansai trains at the speed of the hardware (CPU) — FROZEN 2026-10-21, before the S and M measurements

**Why.** Every experiment in sections 7–9 was trained in PyTorch, because Kansai's own training path was too slow. Measured on the Shakespeare model (2.1 M parameters, batch 64 × 64, `experiments/protocol/t0_train_bench.py --config shk`): **1.84–1.92 s per step, about 2,200 tokens/s, about 28 GFLOP/s**, against 0.110 s for PyTorch 2.8 on the CPU and 0.053 s on the GPU (MPS). The causes, found by timing single ops:

| Cause | Measured before | After |
|---|---|---|
| Broadcast add/sub/mul decomposed every element's index with one division per axis | 2.3 ms for a bias add on 786 k elements (10× a same-shape add) | 0.10 ms |
| Softmax as max → sub → exp → sum → div, each a broadcast op | 20.2 ms (64 × 6 × 64 × 64) | 0.69 ms |
| LayerNorm as ten small ops | 14.9 ms forward | 0.21 ms |
| GELU single-threaded (`erf` ≈ 10 ns per element) | 7.6 ms (786 k) | 1.2 ms |
| Gradients computed for constants (masks, scales, eps), `reshape` copying twice, zero fills before every overwrite, a 3-D × 2-D matmul backward done as per-batch products then reduced | — | removed |

**Changes** (all in the working tree): coalesced, threaded broadcast and reduce kernels (`backend/cpu/src/Ops.cpp`); fused softmax with scale and mask, LayerNorm, cross-entropy from integer targets, and AdamW (`backend/cpu/src/TrainOps.cpp`, `core/src/TrainOps.cpp`); `reshape` as a view (storage flagged so the memory planner never recycles memory still in use); a single-GEMM path for `(..., K) @ (K, N)`; gradients skipped for inputs that do not need them; a backward profiler (`core.set_backward_profiling`). **Exactness:** every forward kernel that replaced a composition does the same float operations in the same order, so the forward results are **bit-identical** to before (the first loss of the Shakespeare run matches the old build to the bit); the fused AdamW is bit-identical to the composed update; gradients by the fused formulas agree with the compositions within 3 × 10⁻⁶; a training step gives identical bits with 1, 3 and 12 threads (`tests/test_train_kernels.py`). All 55 test files pass.

**Measured so far (shk, not a frozen bar):** 0.189 s per step, **21,700 tokens/s, 9.8× faster than before**, 1.7× slower than PyTorch on the CPU.

**Frozen bar.** Configs **S** (the research core: d = 128, 4 layers, 4 heads, vocab 8,192, batch 32 × 512) and **M** (d = 384, 6 layers, 6 heads, vocab 8,192, batch 16 × 256) of `t0_train_bench.py`, one warm-up step then 5 timed steps, the median of 3 runs, against PyTorch 2.8 on the CPU (default threads, its fused attention) on the same model, same machine, as it is normally loaded.

- **PASS** if Kansai's step time is ≤ 1.25 × PyTorch's on **both** S and M; **PARTIAL** if ≤ 2× on both; **FAIL** otherwise.
- Required for any verdict: the whole test suite passes.
- PyTorch on the GPU is reported with no bar: GPU training is T2.

**Result (2026-10-21): FAIL.** Medians of 3 runs (`results/t0/T1_{S,M}_run{1,2,3}.json`):

| Config | Kansai CPU | PyTorch CPU | PyTorch MPS | Kansai ÷ PyTorch CPU |
|---|---|---|---|---|
| S (3.0 M params, 16,384 tokens/step) | 2.921 s | 0.461 s | 0.289 s | **6.34×** |
| M (17.0 M params, 4,096 tokens/step) | 0.718 s | 0.304 s | 0.119 s | **2.36×** |

Both are above 2×, so the verdict is a fail, not a partial. What the profile of S shows (one step, Kansai alone):
- **The benchmark computed the loss through the old one-hot cross-entropy**, because the script was written before `cross_entropy_index` existed. That path builds a 537 MB one-hot target and a chain of 537 MB intermediates. It costs about 1.0 s of the 2.9 s step (0.45 s forward, ~0.6 s backward) and drives the peak memory to 7.7 GB.
- **Matrix multiplies run at about 0.3 TFLOP/s** in the backward pass (528 ms for ~150 GFLOP): attention runs as 128 small GEMMs in sequence per call.
- PyTorch's CPU attention is a fused kernel that never stores the 512 × 512 score matrices.

The verdict stands as measured; the follow-up is T1b below, with its bar frozen before it runs. Also recorded: running PyTorch and Kansai in one process peaked at 7.8 GB and pushed swap from 1.5 to 3.6 GB on this machine, which shares memory with an 11 GB resident model. Later benchmarks run each framework in its own process.

### 12.1b T1b: the second round — FROZEN 2026-10-21, before it runs

Changes, decided from the T1 profile: the benchmark computes the loss with `cross_entropy_index`, the API a user would call (`--ce onehot` reproduces T1); batched matrix multiplies run their independent products in parallel; nothing else changes in how the test is run. *Amendment, logged before the run:* a cache for freed large blocks (≥ 1 MiB, capped at 2 GB, `KANSAI_CACHE_MB`) was added after this block was written. It made `q @ kᵀ` at S's attention shape 3.8× faster (10.2 → 2.7 ms), so page faults on fresh memory, not arithmetic, were that op's cost. The bar is unchanged.

**Result (2026-10-21): PARTIAL.** Medians of 3 runs, each framework in its own process (`results/t0/T1b_*`):

| Config | Kansai CPU | PyTorch CPU | PyTorch MPS | Kansai ÷ PyTorch CPU | Peak memory, Kansai / PyTorch |
|---|---|---|---|---|---|
| S | 0.595 s (27,500 tok/s) | 0.434 s | 0.239 s | **1.37×** | 5.6 / 3.1 GB |
| M | 0.383 s (10,700 tok/s) | 0.305 s | 0.119 s | **1.26×** | 3.9 / 2.2 GB |

Both are within 2×, neither within 1.25× (M misses by 0.006 s), so a partial. Against T1 the same configs are 4.9× (S) and 1.9× (M) faster; against the start of the day the Shakespeare model is 9.8× faster. **What is left:** attention still materializes its score matrices, where PyTorch's CPU attention is a fused kernel; and Kansai uses 1.8× PyTorch's memory, partly the block cache (which keeps up to 2 GB of freed blocks) and partly the stored scores. PyTorch on the GPU is 2.5–3.2× faster than both CPU paths, which is what T2 is for. **Bar:** as T1 (PASS ≤ 1.25× PyTorch CPU on both S and M, PARTIAL ≤ 2× on both, FAIL otherwise; medians of 3 runs). Kansai and PyTorch are measured in separate processes, and peak memory is reported with each.

### 12.2 The ladder

Each rung names its method's source, its bar (frozen now, before it runs), what passing lets us say, and what remains if it fails. Rungs T2–T3 run on this machine today; R1–R6 need the 2 TB SSD; R5–R6 also need other people's machines.

**T2 — Kansai trains on the GPU.** Method: the transformer training path (matmul, the fused ops of T1, their backward passes, AdamW) on Metal, using MPS matrix multiplies (already in `backend/metal`). *Bar:* ≥ 0.7× PyTorch-MPS tokens/s on S and M; losses within 10⁻³ relative of the CPU path over 100 steps; bit-identical run to run. *Claim if passed:* "Kansai trains on the Apple GPU at PyTorch speed." *If it fails:* the CPU path from T1 remains, and the gap is stated.

**T2 as built, and how it is measured — FROZEN 2026-10-21, before any timing.**
- *Design:* Apple Silicon's CPU and GPU share memory, so Kansai has no GPU tensors and copies nothing. With `kansai.use_gpu()`, an op large enough to beat the CPU's threaded kernels runs its kernel on the GPU, in place on the tensors' own buffers (`newBufferWithBytesNoCopy`), and waits for it. Everything else stays on the CPU.
- *What runs on the GPU:* matrix multiplies through MPS (plain, `(..., K) @ (K, N)`, attention's batched products, forward and both gradients), plus Metal kernels for softmax with scale and mask, LayerNorm, GELU, cross-entropy, AdamW, broadcast arithmetic and transpose (`backend/metal/src/TrainKernels.mm`).
- *Exactness, measured:* in `tests/test_gpu_training.py`:
  - the GPU matmuls match the CPU's bit for bit at the tested shapes;
  - the other kernels are within 9 × 10⁻⁷;
  - three AdamW steps of a transformer block give identical bits on CPU and GPU, and on two GPU runs.
- *Measurement:*
  - **Speed:** `t0_train_bench.py --kansai-gpu`, configs S and M, medians of 3 runs, in separate processes from PyTorch-MPS, which is measured fresh in the same session. The GPU must be otherwise idle (after T3a and T3b′).
  - **Agreement:** 100 steps of config S, CPU against GPU; the largest relative difference of the 101 losses must be ≤ 10⁻³.
  - **Repeatability:** two GPU runs of 20 steps give identical losses.
- *Bar:* 12.2's bar, with a partial grade added here before any measurement: **PASS** if Kansai-GPU reaches ≥ 0.7× PyTorch-MPS tokens/s on both S and M and both exactness requirements hold; **PARTIAL** if speed reaches ≥ 0.7× on one config, or if Kansai-GPU is faster than Kansai-CPU on both but below 0.7× PyTorch-MPS; **FAIL** otherwise.

**T2 result (2026-10-21): FAIL.** (`results/t0/t2.json`; medians of 3 runs, separate processes, GPU otherwise idle)

| Config | Kansai-GPU | Kansai-CPU (T1b) | PyTorch-CPU | PyTorch-MPS | Kansai-GPU ÷ PyTorch-MPS speed |
|---|---|---|---|---|---|
| S | 0.507 s/step | 0.595 s | 0.418 s | 0.140 s | **0.28×** |
| M | 0.352 s/step | 0.383 s | 0.299 s | 0.118 s | **0.34×** |

- *Speed:* Kansai on the GPU is only 1.1–1.2× faster than Kansai on the CPU, and a third of PyTorch on the GPU. The likely cause is the design. Every GPU op is its own command buffer that the CPU waits for, and the ops below the size thresholds plus the reductions run on the CPU in between. PyTorch queues its GPU work without waiting, so the GPU never idles. This is the next engineering step (T2b): asynchronous GPU execution, with the CPU waiting only when it reads a result.
- *Agreement:* **failed as frozen**, largest relative difference 6.1 × 10⁻² over 101 losses. The losses are bit-identical for the first 3 steps and within 3 × 10⁻⁶ for the first 60. They separate only when the benchmark, which trains on one fixed batch, has memorized it and the loss approaches zero (0.33 at step 100): an absolute difference of 0.01 is then a relative one of 3 %. That is a flaw in the check, a relative tolerance on a memorized batch, not a sign of a wrong kernel. It is recorded as such; the verdict is not revised.
- *Repeatability:* two GPU runs gave identical losses (passed).
- *The grade:* the partial grade's wording ("or if Kansai-GPU is faster than Kansai-CPU on both") does not say whether the exactness checks are needed too. The analysis script, written before the run, required them, so the verdict is FAIL. Had it not, the speed alone (faster than Kansai's CPU path on both configs) would have read as PARTIAL. The stricter reading stands.

**T2b — Kansai's GPU path without waiting after every op. FROZEN 2026-10-23, before it is built**
- *Diagnosis (measured 2026-10-23 on config S, with the GPU shared with another run):*
  - 122 GPU calls per step, each its own command buffer that the CPU waits for;
  - the GPU computing for only 138 ms per step, about PyTorch-MPS's whole step;
  - the rest is round trips plus about 366 ms of CPU work between GPU calls.
- *Design:*
  - GPU ops encode into one stream and do not wait. The CPU waits only when it touches tensor memory: `Storage::data()` flushes queued GPU work first, and GPU dispatch uses a non-waiting accessor.
  - Each storage keeps one GPU buffer, so Metal orders dependent ops.
  - Memory still referenced by queued GPU work is freed only after that work completes.
  - The training GEMM and the training kernels share one command queue.
  - CPU work left on the training path moves to the GPU where it can.
- *Measurement:* exactly T2's (`t0_train_bench.py --kansai-gpu`, configs S and M, medians of 3, separate processes, GPU otherwise idle, PyTorch-MPS measured fresh). The agreement check follows T2's lesson: 20 steps on **fresh random batches** (no memorizing), largest **absolute** loss difference between Kansai-CPU and Kansai-GPU ≤ 10⁻³. Repeatability: two GPU runs identical.
- *Bar:*
  - **PASS** if Kansai-GPU reaches ≥ 0.7× PyTorch-MPS's tokens/s on both S and M, with agreement and repeatability holding.
  - **PARTIAL** if it is at least 2× faster than T2's Kansai-GPU (0.507 s/step on S, 0.352 s on M) on both, with agreement and repeatability holding.
  - **FAIL** otherwise.
- *Implementation notes (2026-10-23, after the build, before any T2b measurement; the bar is unchanged):*
  - "Fresh random batches" is `t0_train_bench.py --fresh-batches`: a new uniformly random batch every step, drawn from one fixed seed, so every run sees the same sequence. The 20 steps give 21 losses (with the warm-up step), as T2's 100 steps gave 101.
  - Repeatability is two GPU runs of that same fresh-batch setup.
  - Drivers: `run_t2b.sh` (refuses to start while another training run is on the GPU) and `t2b_analyze.py`, both written before the measurement.
  - With the stream, the bench's per-phase times are the CPU's time to queue each phase; the step time is still wall clock, since each step ends by reading the loss, which waits for all queued work, the optimizer's included.
- *What was built (2026-10-23, before the measurement):*
  - The stream as designed: ops queue into one command buffer, committed every 8 ops; the CPU waits only when it touches memory the GPU has used. A storage the GPU never touched never waits.
  - CPU work moved off the step:
    - the cross-entropy mean is computed on the GPU;
    - gradient clipping runs on the GPU: norm, factor and scaling, with one read of the norm;
    - so are bias-gradient reductions, LayerNorm's weight gradients, embedding gathers and scatters, and leaf-gradient copies.
    - A step waits twice, at the clipping norm and at the loss, against 122 times in T2.
  - Kernels reworked after profiling GPU time per op (a new profiling mode):
    - the row kernels (softmax, LayerNorm, cross-entropy) use one SIMD group per row instead of a 256-thread block with barriers;
    - broadcast arithmetic and copies merge axes on the host and run on a 3-D grid, with no per-element division up to three axes;
    - bias gradients are summed down their columns in parallel chunks.
  - Allocator: the block cache's cap follows the peak of live memory, so a step's buffers are recycled, not returned to the OS. Measured: about 0.12 s a step on S had gone to releasing and re-faulting memory. Recycled blocks keep their GPU buffers.
  - The tuning was profiled on configs S and M, on a GPU shared with D3c, so those timings are not results. The frozen measurement runs once, on an idle GPU, and is what counts.

**T2b result (2026-10-23): PASS.** (`results/t0/t2b.json`; medians of 3 runs, separate processes, GPU otherwise idle after D3c, PyTorch-MPS measured fresh in the same session)

| Config | Kansai-GPU | PyTorch-MPS | PyTorch-CPU | Kansai-GPU ÷ PyTorch-MPS speed | Against T2's Kansai-GPU |
|---|---|---|---|---|---|
| S | 0.186 s/step (88,105 tok/s) | 0.140 s | 0.437 s | **0.75×** | 2.73× faster (0.507 s) |
| M | 0.111 s/step (36,991 tok/s) | 0.118 s | 0.319 s | **1.06×** | 3.18× faster (0.352 s) |

- *Agreement:* over 21 losses of fresh random batches, the largest absolute CPU/GPU difference is 9.5 × 10⁻⁷ (bar ≤ 10⁻³). The first losses agree to the sixth decimal (9.493484 against 9.493483).
- *Repeatability:* two GPU runs gave identical losses.
- *Spread:*
  - M's runs are tight: Kansai 0.1107–0.1110 s, PyTorch 0.1177–0.1179 s.
  - S's spread widely: Kansai 0.229, 0.186 and 0.111 s; PyTorch 0.237, 0.140 and 0.140 s.
  - The first run of each was slow, both frameworks alike. Swap stood at 10.2 GB used (an 11 GB model is resident), and S's step holds 5.3 GiB.
  - On the frozen medians S clears 0.7× with a small margin, while pairing runs one by one gives 1.04×, 0.75× and 1.26×. M's pass is the robust one.
- *What it took:* a step went from 122 waits for the GPU to 2. The rest came from CPU work moved onto the GPU, the row kernels rewritten, axis merging, and the allocator keeping a step's memory (the build notes above).
- *Memory:* the asynchronous path peaks 0.2 GiB above the CPU path (S 5.33 against 5.13 GiB; M 3.23 against 3.02). The process now holds its peak between steps instead of returning it to the OS.
- *Note added the same day, while preparing E1b:* the GPU was **not** idle as the measurement requires. The owner's always-on local model service was running (a `llama-server` with an 11 GB model, driven by a background job). With nothing of Kansai's running, the GPU then went to 86–99 % utilization in bursts of about 12 s every 45–60 s, while `llama-server` gained CPU time.
  - Only my own training runs had been excluded. The same is likely true of every GPU measurement since the restart of 2026-10-22, PyTorch-MPS's included.
  - A burst can only slow a run, and the two frameworks' runs alternated. That fits S's spread: Kansai's run 3 (0.111 s) and PyTorch's runs 2–3 (0.140 s) look clean, its other runs contended. M's tight runs look clean.
  - The verdict stands (a cleaner S could only have been faster), but S's 0.75× is a contended figure.

**T2b recheck — the same speed runs on an idle GPU. MEASURED (no bar; T2b's verdict is unchanged either way). Written 2026-10-24, before it runs** (second half of `run_e1b.sh`)
- T2b's speed runs exactly: `t0_train_bench.py --kansai-gpu` and PyTorch-MPS, configs S and M, 3 runs each, medians, in separate processes. They run after E1b while the owner's GPU services are paused, with the same 60 s utilization checks.
- *What differs from T2b:*
  - The build is the current one: per-storage waits, the released Python lock, GPU `add_`. So this measures today's GPU path, not T2b's binary.
  - The bench now waits for all queued work before stopping its clock. That matches T2b's timing, where reading the loss waited for everything.
- **Result (2026-10-24):** (`results/t0/T2r2_recheck.txt`, the run inside E1b's run 2; run 1's `T2r_*` agree)

| Config | Kansai-GPU | PyTorch-MPS | Kansai ÷ PyTorch speed | T2b's contended figure |
|---|---|---|---|---|
| S | 0.107 s/step (0.107, 0.107, 0.107) | 0.139 s (0.139 ×3) | **1.30×** | 0.75× |
| M | 0.110 s/step (0.110 ×3) | 0.118 s (0.118 ×3) | **1.08×** | 1.06× |

- On an idle GPU, Kansai trains faster than PyTorch-MPS on both research configs. The runs are identical to three decimals.
- S's 0.75× in T2b came from that service's bursts. M's T2b figure was already clean.
- The idle check flagged the same one-sample artifact as E1b's.

**T3 — Train with less compute (algorithms, measured at our scale).** Each experiment runs in PyTorch-MPS on the WikiText-103 setup of section 7 (splits A/C/B, tokenizer `tok8k.json`), two seeds, and is ported to Kansai only if it passes.

| # | Method (source) | Frozen bar | Literature expectation |
|---|---|---|---|
| T3a | **Muon** for hidden matrices, AdamW for embeddings, head and norms ([Muon](https://arxiv.org/abs/2502.16982); used to train the 1T [Kimi K2](https://arxiv.org/abs/2507.20534)). AdamW gets a 4-point learning-rate sweep, Muon a 3-point one. | Muon reaches AdamW's best final validation loss in **≤ 0.8×** the steps at both S and M (a ≥ 1.25× speedup) | ~1.4× at 0.1 B parameters, shrinking to ~1.1× at 1.2 B ([Wen et al. 2025](https://arxiv.org/abs/2509.02046)) |
| T3b | **Knowledge-file residual training**: train the core on the loss of the *mixture* with the HZ1b knowledge file (46.8 MB), so the core learns what the file does not know ([N-gram Is Back](https://arxiv.org/abs/2210.14431)) | mixed test loss **≥ 1.0 %** better than the same core trained alone and mixed afterwards (the HZ1b recipe), same steps, both seeds | consistent gains over a standalone model on language modelling, translation and summarization |
| T3c | **Growth**: train a half-depth model, stack it to full depth, continue ([Gstack](https://arxiv.org/pdf/2405.15319)) | reach the full-depth baseline's final loss with **≤ 0.83×** its FLOPs (≥ 1.2×) | same loss with 194 B instead of 300 B tokens at 7 B (a 54.6 % speedup) |

The three are expected to stack only partly. Together they might reach 1.5–2.5×, which is useful and small: the dense-1T gap is about 10⁷× (section 8.2).

**T3b in full — FROZEN 2026-10-21, before any run** (`experiments/protocol/t3b_residual.py`):
- *Core and training:* exactly `gate1a_train.py`'s size-S recipe on split A, the recipe of the HZ1b baseline cores `core0` and `core1`: 1,831 steps of 32 × 512 tokens, AdamW (lr 3 × 10⁻³, β 0.9/0.95, weight decay 0.1), 200 warm-up steps, cosine to 10 %, gradient clipping at 1.0. **Seeds 0 and 1**, so each residual core starts from the same initial weights and sees the same batches as its baseline twin.
- *The one change:* the loss is the mixture's, −mean log((1 − w_g)·p_core(y) + w_g·p_file(y)). Here p_file and the group g come from the 46.8 MB knowledge file `knowledge_x_m50K255.hzip`, which was built from split B only. They are computed exactly as at evaluation (checked identical to `score_windows`). Group g is the stored context order × count bucket of `p3_memory_eval.groups`; group 0, where no context is stored, has w = 0. The weights are w_g = sigmoid(θ_g), with θ_g starting at 0 and trained by Adam (lr 10⁻², no weight decay). θ is not part of the model's gradient clipping.
- *Evaluation:* the HZ1b recipe, unchanged:
  - score the core alone on C and on the test split (`p3_score_core.py`);
  - fit the 20 grid weights on C;
  - report the mixed test loss with the same file.
  The θ learned in training are discarded, so both arms are mixed the same way.
- *Bar:* **PASS** if the residual core's mixed test loss is ≤ 0.99 × its baseline twin's (3.8396 for seed 0, 3.8514 for seed 1) for **both** seeds; otherwise **FAIL**.
- *Reported with no bar:* the residual core's loss on its own (it is expected to be worse, since it leans on the file), the learned w_g, and the training time with the feature computation.

**T3b result (2026-10-21): FAIL.** (`results/t3/t3b.json`; the evaluation first reproduced HZ1b's baseline numbers exactly.)

| Seed | Baseline core: alone / mixed | Residual core: alone / mixed | Mixed test loss |
|---|---|---|---|
| 0 | 4.1113 / 3.8396 | 5.6153 / 4.0755 | **6.14 % worse** |
| 1 | 4.1282 / 3.8514 | 5.6427 / 4.0852 | **6.07 % worse** |

The residual cores learned to lean on the file: training weights w ≈ 0.54–0.62 in all four groups, against core-alone validation losses of 5.58 and 5.61 versus 4.14. The mixture they form is worse than mixing a normally trained core afterwards.

**The cause is a design error of mine, and it is recorded as one.** The method I cited, N-gram Is Back, does *not* train through a probability mixture. It combines the two in log space, softmax(core logits + α · log p_n-gram). It also reports that a probability-space combination (its "Prob-Inter" baseline) is far worse than the neural model alone: 60.2 against 22.2 perplexity on WikiText-103. So T3b tested the variant the paper argues against, and it failed the same way. A plausible mechanism: training through (1 − w)·p_core + w·p_file shrinks the core's gradient on every token the file already explains (80 % of positions keep the target), so the core learns less overall. That is consistent with, but not proven by, these runs. The verdict stands. What it rules out is *probability-space* residual training, not the cited method, which is T3b′ below.

**T3b′ — the cited method itself. FROZEN 2026-10-21, before any run** (`experiments/protocol/t3b2_logit_residual.py`):
- *Model:* the core's logits plus α · log p_file(v | context) for every vocabulary entry v. p_file is the knowledge file's full back-off distribution. At the longest stored context it gives the kept continuations count / total, and the remaining mass times the next shorter order's distribution, down to an add-one unigram. It is floored as 0.99 · p_backoff + 0.01 · p_unigram, so no token has probability 0.
- *Training and evaluation:* the core is trained by plain cross-entropy on this combined softmax. The combined model is what is evaluated, with nothing refitted afterwards. Everything else is T3b's recipe: same core, steps, seeds, batches and file.
- *α:* {0.5, 1.0} on seed 0, chosen by validation loss as the paper chooses α; the chosen α is then run with seed 1.
- *Bar:* **PASS** if the combined model's **test** loss is ≤ 0.99 × the baseline twin's HZ1b mixed test loss (3.8396 seed 0, 3.8514 seed 1) for both seeds. Otherwise FAIL.
- *Reported with no bar:* test loss against the core alone, and how much the logit-space model gains over the probability mixture at evaluation.

**T3b′ result (2026-10-21): FAIL.** (`results/t3/t3b2.json`) α = 0.5 was chosen on seed-0 validation (3.8448, against 4.5508 for α = 1.0).

| Seed | Baseline core, mixed afterwards (HZ1b) | Logit-space model (core alone) | |
|---|---|---|---|
| 0 | 3.8396 | 3.8404 (5.7904) | −0.02 % |
| 1 | 3.8514 | 3.8478 (5.8072) | +0.09 % |

Done the way the paper does it, training with the knowledge file reaches the same test loss as mixing it into a normally trained core afterwards. Both are about 6.6 % better than the core alone. It is not the ≥ 1 % more that the bar asked for. Unlike T3b, nothing is lost, but nothing is gained either. At this scale the knowledge file's value is fully captured by mixing at inference. The core does not use the file during training to learn something it otherwise would not. Both arms used the same (under-tuned, see T3a) learning rate, so the comparison is fair, though the absolute numbers would move with a tuned core.

**D1 — Distillation packs: hyperzip carries a bigger model's knowledge into a smaller one. FROZEN 2026-10-21, before any run** (`experiments/protocol/d1_pack.py`, `d1_train.py`, `d1_analyze.py`)

*The idea:* a trained model is the strongest TB-to-GB compression of text there is. Its predictions can be written once into a `.hzip` "distillation pack" and fed to any number of smaller models, which then learn from soft labels instead of raw text alone. [Distillation Scaling Laws](https://arxiv.org/abs/2502.08606v2) (Busbridge et al., ICML 2025) find that distillation beats ordinary training when the teacher already exists and the student's compute is limited. That is this project's situation, with a 1T teacher on the SSD later.

- *Teacher:* `coreAB0`, a size-S core trained on splits A + B (134 M tokens, validation 3.769). It stands in for an existing larger model. Its training cost is not counted, as in the "teacher exists" case.
- *Pack:* the teacher reads split A in aligned 512-token windows. For every position it stores its 8 most likely next tokens (uint16) and their probabilities, as round(−16 · ln p) in one byte (steps of 1/16 nat). One window per zlib chunk, read back through the budgeted `HzipReader`, so a student streams it from disk.
- *Student and baseline:* size S, both trained on split A with the same aligned-window batches for a given seed. Same recipe as `gate1a_train.py` except the learning rate: both use 0.012, T3a's best AdamW rate for S. Neither arm gets the under-tuned 3 × 10⁻³ of the older experiments.
  - The **baseline** trains by plain cross-entropy for 1,831 steps.
  - The **student** trains on the target t = λ · (the teacher's top-8 probabilities, renormalized) + (1 − λ) · (the true next token), for **⅔ of the steps** (1,220), with its schedule compressed to fit.
- *λ:* {0.5, 0.9} on seed 0, chosen by validation loss. The chosen λ is then run with seed 1. Because λ is chosen on validation, the bar uses the **test** split.
- *Bar:* **PASS** if the student's test loss (⅔ of the steps) is ≤ the baseline's (all steps) for **both** seeds. That is a ≥ 1.5× saving in tokens and compute. Otherwise **FAIL**.
- *Reported with no bar:*
  - the pack's size, beside the 60 MB of split A as tokens and the 46.8 MB knowledge file that holds B's knowledge in another form;
  - the teacher's test loss;
  - a student trained for all 1,831 steps (seed 0), to see the full gain.

**D1 result (2026-10-21): FAIL.** (`results/d1/d1.json`) The pack is 541.6 MB for 30.0 M tokens, 9× split A as tokens. The teacher scores 3.7356 on test, and its top 8 hold 56.9 % of its probability. λ = 0.5 was chosen on seed-0 validation (4.2733, against 4.5781 for λ = 0.9).

| Test loss | Seed 0 | Seed 1 |
|---|---|---|
| Baseline, 1,831 steps | **4.0089** | 4.1842 |
| Student from the pack, 1,220 steps | 4.2762 | **4.1013** |
| Student from the pack, 1,831 steps | 4.0946 | — |

- Seed 0 fails clearly, and even with all its steps the student is 2.1 % worse than the baseline. Seed 1 passes, but against a baseline 4.4 % worse than seed 0's, with no instability visible in its curve.
- At the tuned learning rate, seeds on split A spread far more than at the old one (4.01 against 4.18, where 3 × 10⁻³ gave 4.14 against 4.16). One seed pair cannot carry a conclusion here, and the both-seeds bar did its job.
- *Likely cause (a hypothesis, not tested):* the pack keeps the top 8 tokens, which hold only 57 % of a small teacher's probability, and the student is trained on them **renormalized**. That inflates each by about 1.75×, an overconfident target that distorts what the teacher believes. The teacher is also the student's own size, where distillation helps least. A test that separates "distillation does not help here" from "this pack format breaks it" would distill from the full teacher distribution computed on the fly, before improving the format.

**Combination round — C1, D1′, E1. FROZEN 2026-10-21, before any run.** Rules: no stacking of methods that showed nothing (Muon, training through the knowledge file), and every bar is written before the run. Seeds spread widely at the tuned learning rate (D1), so each test uses **4 seeds**.

- **C1 — Does the knowledge file's gain survive a well-tuned core?** (`c1_eval.py`)
  - *Cores:* four size-S cores trained on split A by D1's baseline recipe (learning rate 0.012, aligned windows), seeds 0–3. Seed 1 is D1's saved core; seeds 0, 2 and 3 are trained the same way.
  - *Evaluation:* the HZ1b recipe unchanged, with the same 46.8 MB file and weights fitted on C, on the test split.
  - *Bar:* **PASS** if the file's relative gain over the core alone averages ≥ 5.0 % and is ≥ 4.0 % for every core. (The under-tuned cores gained 6.6 %, so this asks for at least three quarters of it to survive.) **PARTIAL** if the average is ≥ 2.5 %. **FAIL** otherwise: the file was mostly making up for under-tuning.
  - **Result (2026-10-21): PASS.** (`results/c1/c1.json`) The gains on the four cores are 6.15 %, 6.87 %, 7.13 % and 6.76 %, a mean of **6.73 %**, against 6.69 % on the three older cores. The mixing weights fitted on C come out much the same (0.15–0.45 by group).
  - **The caveat is what the result does not show.** These cores are *not* stronger than the older ones. Alone they average 4.1371 on test, against 4.1145, with a wide spread across seeds (4.0075–4.2192). The learning rate that won T3a's sweep on the full training split (random windows, about a third of an epoch) did not help on split A (aligned windows, one pass). So C1 shows that the file's gain is stable across learning rates and four seeds. It does **not** show that the gain survives a stronger core, and T3a's under-tuning question stays open for split A.
- **D1′ — Distillation from the teacher's full predictions.** (`d1b_full_distill.py`)
  - *Setup:* D1's design, but the teacher (`coreAB0`) runs alongside the student and gives its **whole** distribution: target t = 0.5 · softmax(teacher logits) + 0.5 · (true token), with λ as D1 chose it. No pack, no truncation.
  - *Students:* seeds 0–3, each with ⅔ of the steps. Each is paired with C1's tuned core of the same seed: same initial weights, same batches.
  - *Bar:* **PASS** if the student's test loss beats its paired baseline in ≥ 3 of 4 seeds **and** the mean difference is ≤ 0. Otherwise **FAIL**.
  - *Reported with no bar:* a full-length student (seed 0), and the comparison with D1's pack students, which tells whether D1's failure was distillation itself or the top-8 format.
  - **Result (2026-10-21): FAIL.** (`results/d1b/d1b.json`)

    | Test loss | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Mean |
    |---|---|---|---|---|---|
    | Tuned baseline, 1,831 steps | 4.0075 | 4.1842 | 4.2192 | 4.1374 | 4.1371 |
    | Full-distribution student, 1,220 steps | 4.0424 | 4.0267 | 4.2107 | 4.2181 | 4.1245 |
    | D1's top-8 pack student, 1,220 steps | 4.2762 | 4.1013 | — | — | — |

    - The student wins in 2 of 4 seeds with a mean difference of −0.0126, so it fails the frozen bar (≥ 3 wins and a mean ≤ 0).
    - **The diagnosis D1′ was built for is clear.** With the same teacher, the full distribution beats the top-8 pack by 0.23 nats (seed 0) and 0.07 (seed 1). D1's failure was the pack format (renormalized top 8), not distillation.
    - The full-length full-distribution student (seed 0, reported with no bar) scores **3.9090 against the baseline's 4.0075, 2.5 % better at equal compute**, where D1's full-length pack student was 2.1 % worse. That is one seed with no bar, and seed spread at this learning rate is about 0.2, so it is a lead for a frozen test, not a result.
    - *Consequence for hyperzip:* a distillation pack must keep the teacher's whole distribution in some form. Options are top-k with the remaining mass spread over the rest instead of renormalized, a larger k, or compressed logits. A pack is only worth its bytes if it preserves what the full distribution carries.
- **E1 — CPU and GPU training at the same time** (Metronome's M0b; `e1_engines.py`)
  - *Setup:* config S. Each batch is split between two model replicas: one computes on the CPU, the other with GPU compute on, in two threads at once. Their gradients are averaged with token weights, one AdamW step is applied, and the second replica is copied from the first. The CPU/GPU split is set from the two engines' separately measured speeds.
  - *Bar:*
    - **Speed:** the combined step's tokens/s is ≥ 1.5 × the faster single engine's (Kansai-GPU), medians of 3 runs on an otherwise idle GPU.
    - **Correctness:** over 20 steps on fresh batches, combined losses are within 10⁻³ (**absolute**) of single-engine training on the same batches.
  - *Grades:* **PASS** if both hold. **PARTIAL** if the speed-up is ≥ 1.2 × and correctness holds. **FAIL** otherwise.
  - **Result (2026-10-21): FAIL.** (`results/e1/e1.json`; medians of 3, GPU otherwise idle)
    - *Times:* CPU alone 0.612 s/step, GPU alone 0.508 s, both together 0.519 s, with 17 of 32 windows on the GPU, as set from the single-engine speeds. That is **0.98× the GPU alone**, no gain.
    - *Correctness held:* largest absolute loss difference over 20 steps 6.3 × 10⁻⁷.
    - *Cause:* the same one T2 found. Kansai's GPU path still does much of its work on the CPU: ops below the GPU thresholds, gradient reductions, and the Python between ops. So the two replicas compete for the same CPU cores, memory bandwidth and Python lock instead of using separate hardware.
    - Combining engines only pays once the GPU path keeps the GPU busy without the CPU (T2b, asynchronous execution). Until then the two halves are mostly one CPU doing twice the bookkeeping.

- **E1b — CPU and GPU together, retried on the asynchronous GPU path. FROZEN 2026-10-23, before any run** (`run_e1b.sh`, `e1b_analyze.py`, `e1b_engines.py`)
  - *Why:* E1 named asynchronous GPU execution as the condition for a retry, and T2b built it (2 waits a step instead of 122).
  - *The ceiling, worked out before running:*
    - Two engines working side by side can at most add their throughputs. So the combined step is at most 1 + t_GPU / t_CPU times as fast as the GPU alone.
    - With T2b's GPU times (S 0.186 s, M 0.111 s) and the CPU path's (T1b: S 0.595 s, M 0.383 s), that is about **1.31× on S and 1.29× on M**.
    - E1's 1.5× bar cannot be met by any implementation now (the faster the GPU, the less the CPU can add), so it is not reused as the bar. Each config's ceiling from the measured single-engine times is reported beside the result.
  - *Setup:*
    - E1's: the batch is split between two replicas, one computing on the CPU and one on the GPU, in two threads at once. Their gradients are averaged with token weights, one AdamW step is taken, and the replicas are made equal again.
    - Configs S and M. Each engine alone and both together: medians of 3 runs of 5 steps, separate processes, GPU otherwise idle.
  - *Split:*
    - E1's rule sets the GPU's share of the windows in proportion to the single-engine speeds.
    - The two engines slow each other down (shared memory bandwidth and cores), so a selection sweep comes first: one run at each of rule − 2, rule − 1, rule and rule + 1 GPU windows. These runs are not counted.
    - The 3 measured runs use the fastest split.
  - *Correctness:* E1's check on config S at the chosen split. Over 20 steps on fresh batches, the largest absolute loss difference from CPU-only training must be ≤ 10⁻³.
  - *Building:* how the two replicas are combined (gradient average, optimizer step, keeping their weights equal) may be improved before the measurement, as T2b's build was. Every change is logged here before the measured runs, and the correctness check must hold for the version measured.
  - *Bar* (speed-up = median combined tokens/s ÷ median GPU-alone tokens/s, the GPU alone run by the same script):
    - **PASS:** ≥ 1.15× on both S and M (half the ideal gain), with correctness.
    - **PARTIAL:** ≥ 1.05× on both, or ≥ 1.15× on one, with correctness.
    - **FAIL** otherwise.
    - E1's original grades (≥ 1.5× pass, ≥ 1.2× partial) are reported beside it, for continuity.
  - *Built before the measurement (2026-10-24), in `e1b_engines.py`* (E1's `e1_engines.py` is kept unchanged, as the script behind E1's result):
    - **A wait releases the Python lock.** E1's GPU thread held the interpreter lock while it waited for the GPU, which froze the CPU replica's Python for that whole time, so the two halves ran one after the other (development: the CPU half took 252 ms beside the GPU half, against 98 ms alone).
    - **A CPU access waits only for what it touches.** Command buffers are numbered and complete in order. Each op stamps its buffer's number into the storages it uses, and a CPU read waits for that buffer only, not for later queued work. This replaces T2b's wait for everything queued. Test: a read leaves later buffers still queued.
    - **The combination runs on the GPU.** The GPU thread only queues its half. The token-weighted gradient average, clipping and AdamW run on the GPU behind it, and the CPU replica's weights are refreshed by a GPU copy. The same math as E1. Before, about 20 ms a step of single-threaded CPU work on M, during which the GPU idled.
    - **`add_` has a GPU path.**
    - The benchmarks now wait for all queued work before stopping the clock (`t0_train_bench.py` too), since a read of the loss no longer waits for the optimizer.
    - Correctness at S, 26 GPU windows (development): 8.9 × 10⁻⁷. All 56 test files pass.
  - *Amendment 1 (2026-10-24, before any measured run, after development runs; disclosed as such):*
    - Development timings showed that sharing slows the CPU half more than in proportion, so the best split lies above the proportional rule (S: 28 GPU windows against a rule of about 25).
    - The selection sweep is widened from rule − 2 … rule + 1 to **rule − 2 up to batch − 1** GPU windows, so it can reach the best split wherever it lies.
    - Selection runs stay separate from the 3 measured runs. The bar is unchanged.
  - *Conditions:* the owner pauses the always-on services that use the GPU (the local model service) for the measurement. The driver checks GPU utilization for 60 s before and after, and the result is invalid if either check shows load.
  - *Amendment 2 (2026-10-24, after run 1, before run 2):*
    - **Run 1** (00:32–00:34, `results/e1b/`) is invalid by the rule above: its after-check counted 1 of 60 samples with load.
    - The check began the moment the last benchmark ended. The GPU's utilization reading is a smoothed average, and a test right afterwards showed the first sample after a Kansai run at 94 %, then 0 %. So the flagged sample was most likely the run's own tail, but the rule stands.
    - **Run 2** repeats everything at once into `results/e1b_r2/` (the service still paused). Its after-check starts 10 s after the last benchmark.
    - **Run 2 is the result, whatever it shows**; run 1 is reported beside it.
  - **Result (2026-10-24): PARTIAL**, with the idle-check finding below. (`results/e1b_r2/e1b.json`; run 1 in `results/e1b/`)

    | Config | CPU alone | GPU alone | Both (GPU windows; rule) | Speed-up over the GPU alone | Ceiling 1 + t_GPU/t_CPU |
    |---|---|---|---|---|---|
    | S | 0.337 s/step | 0.108 s | 0.101 s (28 of 32; 24) | **1.06×** (run 1: 1.05×) | 1.32× |
    | M | 0.299 s/step | 0.110 s | 0.095 s (13 of 16; 12) | **1.16×** (run 1: 1.16×) | 1.37× |

    - *Grade:* M passes 1.15× and S passes 1.05×, so PARTIAL. Against E1's original grades (1.5× / 1.2×): FAIL. Correctness held: over 20 steps the largest absolute loss difference from CPU-only training was 1.2 × 10⁻⁶.
    - *Agreement:* within each run the three measured runs agree to 0.3 % (S both: 0.1013, 0.1011, 0.1014 s), and the two runs agree to 1 %.
    - *What the CPU adds:* M captures 43 % of its ideal gain and S 19 %. Sharing costs the CPU most of its speed: its best share is far below what its own speed suggests (S: 4 windows, not 8). Most of the loss is memory bandwidth shared with the GPU (development: a memory-bound GPU load slows the CPU half by 30 %), plus Python run by both threads.
    - *The idle check:* both runs' after-checks counted exactly 1 of 60 samples with load, so **by the letter of the condition both runs are invalid**. Tested right afterwards (the service still paused):
      - after one PyTorch run and one Kansai run, the first sample read 10 s later showed 97–98 %, and every sample after it 0;
      - two minutes with nothing running showed no load at all.
      - The counter reports activity at its next read, however long ago the activity was. The flagged sample is therefore the check reading back the last benchmark, not another program.
      - The before-checks were clean, and the runs show no sign of contention.
    - The PARTIAL is recorded on that evidence. A reader who holds to the condition as written should read E1b as invalid, with numbers that agree.

**D2 — Distillation at equal compute, and a pack that keeps the whole distribution. FROZEN 2026-10-21, before any run** (`d2_pack.py`, `d2_train.py`, `d2_analyze.py`)

*Why:* D1′ found that the teacher's full distribution helps where D1's top-8 pack did not. A full-length student was 2.5 % better than its baseline at equal compute, on seed 0, with no bar. D2 tests that lead and the pack formats that should carry it.

- **Common setup:**
  - D1's recipe: size S, split A, aligned windows, learning rate 0.012, λ = 0.5, the teacher `coreAB0`, all **1,831 steps** (equal compute).
  - **Seeds 1–4.** Seed 0 suggested the hypothesis, so it is not used to confirm it.
  - Baselines: the tuned cores of seeds 1–3 (D1, C1), plus a seed-4 core trained by the same recipe.
- **D2a: does full-distribution distillation help at equal compute?** The teacher runs beside the student, as in D1′, with `d1b_full_distill.py --budget 1.0`.
  - *Bar:* **PASS** if the student's test loss is lower than its baseline's in ≥ 3 of 4 seeds **and** the mean relative improvement is ≥ 1.0 %. Otherwise **FAIL**.
- **D2b: a pack that keeps what the full distribution carries.** Two formats, each written once by the teacher from split A into a `.hzip` and streamed by the student.
  - **tail8**: per position, the top 8 tokens and their probabilities *as they are* (one byte each, round(−16 ln p)), plus the leftover mass r in one more byte. At training, r is spread over the other 8,184 tokens in proportion to split A's add-one unigram, which is stored as the pack's first chunk. The target is a true distribution and nothing is renormalized: D1's format with its error fixed, at 25 bytes per position before compression.
  - **hid8**: per position, the teacher's final hidden state (after its last norm, 128 values) quantized to int8 with one float16 scale. The teacher's output matrix (the tied embedding) is stored once. The student rebuilds the teacher's full distribution with one matrix multiply, at 130 bytes per position.
  - *Bar, per format:* **PASS** if the pack students' mean test loss is ≤ D2a's on-the-fly students' mean + 0.005 nats **and** they beat their baselines in ≥ 3 of 4 seeds. **FAIL** otherwise.
- *Reported with no bar:*
  - each pack's size;
  - the D2a students mixed with the 46.8 MB knowledge file at inference (HZ1b recipe), against C1's baseline + file, to see whether distillation and the knowledge file add up.

**D2 result (2026-10-21): D2a PASS, D2b-hid8 PASS, D2b-tail8 FAIL.** (`results/d2/d2.json`; test split, all 1,831 steps)

| Test loss | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean | vs baseline |
|---|---|---|---|---|---|---|
| Baseline (plain training) | 4.1842 | 4.2192 | 4.1374 | 4.2087 | 4.1874 | — |
| D2a: student, teacher beside it | 3.9027 | 3.9601 | 3.9884 | 3.9335 | 3.9462 | **5.75 % better, 4 of 4** |
| D2b: student from the **hid8** pack (3.51 GB) | 3.9078 | 3.9352 | 3.9384 | 3.8859 | **3.9168** | **6.45 % better, 4 of 4** |
| D2b: student from the tail8 pack (0.57 GB) | 4.1129 | 4.1307 | 4.1934 | 4.1545 | 4.1479 | 0.94 % better, 3 of 4 |
| Baseline + the 46.8 MB knowledge file | 3.8968 | 3.9186 | 3.8577 | 3.9173 | 3.8976 | 6.92 % |
| D2a student + the knowledge file | 3.6982 | 3.7377 | 3.7619 | 3.7189 | **3.7292** | **10.94 %** |
| *For reference: the teacher (S, trained on 4.5× the text)* | | | | | *3.7356* | |

- **Distillation from a model that saw more data makes a same-size student much better at equal steps**, consistently across four seeds the hypothesis was not drawn from.
- **A hyperzip pack can carry that benefit:** students streaming the hid8 pack do as well as students with the teacher beside them (3.9168 against 3.9462, inside the bar).
- **tail8 cannot.** It keeps the top 8 tokens as they are, but spreads the other 43 % of the probability by word frequency. That target is 0.98 nats (KL) from the teacher's, and most of the benefit is lost.
- **The knowledge file adds on top of distillation:** 4.32 % better than baseline + file. A student trained on split A alone, plus a pack and a 46.8 MB file, matches the teacher, which saw 4.5× the text.
- *By a rough estimate,* interpolating plain training between 30 M tokens (4.187) and the teacher's 134 M (3.736) in log-tokens, the hid8 students' 3.917 is what plain training would need about **2.4× as much text** to reach. This is an estimate: the teacher's learning rate differs.

What it does **not** show, and what it costs:
- *Pack size:* the working pack is **117 bytes per token, 58× the text it covers** (2 bytes per token). Here the knowledge moves from a big model to a small one by making the data bigger, not smaller. Making a pack that carries the whole distribution at a small size is the open problem (D3).
- *Wall time:* a hid8 student run takes 475 s against 375 s for the baseline (+27 %), mostly rebuilding the teacher's full distribution each step. With the teacher beside it, 517 s.
- *Scale:* the teacher is the student's own size. Its advantage is data, not parameters, which is the setting of a big existing model distilled into a small one, but only at this small scale.
- *The teacher's own cost* (training on A + B) is not counted: the "teacher exists" case.

**D3 — How small can a distillation pack be and keep its benefit? FROZEN 2026-10-22, before any measurement** (`d3_rate.py`, `d3_train.py`, `d3_analyze.py`)

*Why:* D2's working pack (hid8) is 117 bytes per token, 58× its text, and the compact tail8 (18.9 B/token) lost nearly all the gain. Its target was 0.98 nats (KL) from the teacher's distribution; hid8's was 0.0002. D3 maps size against fidelity, then trains students from the best small formats.

- **D3a — the rate–distortion map (MEASURED, no bar).**
  - *Sample:* 256 aligned windows of split A (131,072 positions) to fit codebooks and bases, and 256 other windows to measure.
  - *Size:* bytes per position after zlib, on the measuring windows. Anything stored once (codebooks, bases, the teacher's output matrix) is reported separately.
  - *Fidelity:* mean KL(teacher ‖ rebuilt distribution), in nats.
  - *Formats:*
    1. **hidN**: the teacher's final hidden state with N bits per value and one float16 scale per position, N ∈ {8, 6, 4, 3, 2}.
    2. **pcaR**: the hidden state projected on its top R principal directions (fitted on the fitting windows), coefficients at 8 bits with one scale, R ∈ {64, 32, 16, 8}.
    3. **pqM**: product quantization. The 128 values are split into M groups, and each group becomes the index of its nearest of 256 centroids, fitted by k-means. That is M bytes per position, M ∈ {64, 32, 16, 8, 4}.
    4. **tail8-uni**: D2's tail8, for reference.
    5. **tail8-kf**: the top 8 and the leftover mass as in tail8, but with the leftover spread in proportion to the 46.8 MB knowledge file's back-off distribution for that position's context (T3b′'s GPU code) instead of the unigram. The file is shared, not counted per position.
- **Choosing what to train (a fixed rule):**
  - **B16** = the format with the lowest KL among those at ≤ 16 B/position.
  - **B32** = the format with the lowest KL among those above 16 and ≤ 32 B/position.
  - No student is trained before both are chosen.
- **D3b — students from B16 and B32.** D2b's recipe: seeds 1–4, all 1,831 steps, λ = 0.5, test split, the same baselines.
  - The hid8 students' gain over the baselines is 4.1874 − 3.9168 = 0.2706 nats.
  - *Bar, per format:* **PASS** if its students keep ≥ 80 % of that gain (mean test loss ≤ 3.9709) **and** beat their baselines in ≥ 3 of 4 seeds. **FAIL** otherwise.
- *Reported with no bar:* the measured relation between a format's KL and its students' gain, across D2's two formats and D3b's two.
- **Amendment 1 (2026-10-23, before any D3 measurement).** The working files were lost when a restart cleared the temporary folder they lived in. Everything was rebuilt in `~/KansaiData`:
  - *The data are identical:* every token count matches, and saved models re-score their recorded test losses with a difference of 0.0. The knowledge file rebuilt from B gives exactly the recorded result (3.918573); only its chunk layout differs, from a later format change.
  - **The teacher is not identical.** Retrained from the same seed and batches, its validation loss is 3.7672 against 3.7692. PyTorch's GPU training is not bit-reproducible from run to run, even though the first losses match.
  - D3's formats are all encoded from the rebuilt teacher. So D3b also trains **hid8 students from the rebuilt teacher** (seeds 1–4, D2b's recipe), and the 80 % threshold is computed from *their* mean instead of D2's 3.9168. The bar is otherwise unchanged.

**D3a result (2026-10-23, MEASURED).** (`results/d3/rate.json`; 256 measuring windows; codebooks and bases fitted on 256 others)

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

- **Product quantization is the best family at every size.** pq16 is closer to the teacher than D2's tail8 at a smaller size, and pq32 reaches KL 0.157 at about a quarter of hid8's bytes.
- **PCA is poor at every size** (KL 0.55 even with 64 of 128 directions). The low-variance directions of the hidden state still move the output distribution.
- **The knowledge file is a worse tail model than word frequency** (1.645 against 0.992). Its context distributions concentrate on continuations the top 8 already hold, and the floor spreads the rest thinly.
- Codes compress little: PQ indices are close to uniform.
- **The frozen rule chooses B16 = pq16 (15.64 B, KL 0.605) and B32 = pq32 (31.81 B, KL 0.157).**

**D3b result (2026-10-23): FAIL for both formats.** (`results/d3/d3.json`)
- Every built pack, decoded, reproduced its measured KL (pq16 0.60487 against 0.60485; pq32 0.15652 against 0.15654; hid8 0.000166 both ways).
- Baselines 4.1874. hid8 students from the rebuilt teacher score **3.9040** (D2, original teacher: 3.9168), so D2's result replicates with a second teacher. Gain 0.2834; 80 % of it needs a mean ≤ 3.9606.

| Pack | B/token | Size | KL | Seeds 1–4 (test) | Mean | Gain kept | Verdict |
|---|---|---|---|---|---|---|---|
| pq16 | 15.65 | 474 MB | 0.605 | 4.0366, 4.2042, 4.0655, 4.1612 | 4.1169 | 25 % | **FAIL** (4 of 4 beat baseline) |
| pq32 | 31.85 | 960 MB | 0.157 | 3.9496, 4.0406, 4.0161, 3.9724 | 3.9947 | **68 %** | **FAIL** (4 of 4 beat baseline) |

- **The relation between fidelity and benefit is smooth.** Across the four formats measured (hid8 0.0002 → +0.283 nats, pq32 0.157 → +0.193, pq16 0.605 → +0.071, tail8 0.99 → +0.040), the gain follows roughly **gain ≈ 0.283 · exp(−KL / 0.41)**. Fitted on hid8 and pq32, it predicts pq16 at 0.065 (measured 0.071) and tail8 at 0.025 (measured 0.040).
- Keeping 80 % of the gain therefore needs KL ≲ 0.09. On D3a's map that is hid4 (51.6 B/token, KL 0.055) or pq64 (64 B, 0.013): about **2.3× smaller than hid8, not 8×**. That is a prediction to test, not a result.
- **What it means for hyperzip:** a distillation pack is worth roughly what its fidelity is worth. Halving the bytes costs little, shrinking them 4× keeps about two thirds, and shrinking them 8× keeps a quarter. Every pack still made students better than plain training in every seed. Even pq16, at 7.8× the size of its text, gives 1.7 %.

**D4 — Selective packs: full fidelity only where it matters. FROZEN 2026-10-23, before any run** (`d4_pack.py`, `d4_train.py`, `d4_analyze.py`)

*Why:* D3 found that a pack's value follows its fidelity everywhere, about 0.283 · exp(−KL / 0.41). A pack can instead spend its bytes unevenly: keep the teacher's distribution almost exactly (hid8, KL 0.0002) at some positions, and nothing at the rest, where the student learns from the true next token alone. If the teacher's useful knowledge is concentrated, this beats compressing every position evenly.

- **Budget:** pq32's, 31.85 bytes per token, which kept 68 % of hid8's gain (D3b). Full hid8 entries (≈ 117 bytes each) at a fraction **f = 0.27** of positions, plus a 64-byte bitmap per window marking them, come to about the same size. The actual sizes are reported.
- **Two packs, both encoded from the rebuilt teacher, as in D3:**
  - **chosen**: the 27 % of all positions of split A with the largest KL(teacher ‖ reference). The reference is a size-S core trained plainly on split A: C1's seed-0 core, "what the student would learn anyway", which none of D4's students use. The threshold is global, so windows differ in how many positions they keep.
  - **random** (control): each position kept with probability 0.27 (a fixed random generator, seed 77).
- **Students:** D3b's recipe, with seeds 1–4, all 1,831 steps, the same baselines, and the test split. At a kept position the target is 0.5 · the teacher's distribution + 0.5 · the true token, as in D2/D3. At the others it is the true token alone. The loss is the mean over all positions.
- **Bars:**
  - **D4-chosen PASS** if its students keep ≥ 80 % of the rebuilt-teacher hid8 gain (mean test loss ≤ 3.9606) **and** beat their baselines in ≥ 3 of 4 seeds. Otherwise **FAIL**.
  - *Selection is credited* only if chosen also beats random in ≥ 3 of 4 seeds. Otherwise a pass means "partial packs work", not "choosing helps".
- *Reported with no bar:*
  - the random pack's share of the gain;
  - the actual bytes per token of both packs;
  - how much of the teacher-versus-reference KL the chosen 27 % hold.

**D4 result (2026-10-23): FAIL; selection credited.** (`results/d4/d4.json`; threshold 3.9606, the rebuilt-teacher hid8 students 3.9040, baselines 4.1874)

| Pack (same budget) | B/token | Seeds 1–4 (test) | Mean | Share of hid8's gain |
|---|---|---|---|---|
| pq32, every position compressed (D3b) | 31.85 | 3.9496, 4.0406, 4.0161, 3.9724 | 3.9947 | **68 %** |
| **chosen**: hid8 at the 27 % with the largest teacher-vs-reference KL | 32.51 | 3.9526, 4.0077, 4.0202, 4.1231 | 4.0259 | 57 % → **FAIL** |
| **random**: hid8 at a random 27 % | 31.84 | 3.9874, 4.1330, 4.1252, 3.9936 | 4.0598 | 45 % |

- Every selective student beats its baseline (4 of 4 for both packs).
- **Choosing helps:** chosen beats random in 3 of 4 seeds, a clear step from 45 % to 57 % of the gain. The chosen 27 % hold 57.2 % of the teacher-vs-reference KL and return 57 % of the gain.
- **But covering every position helps more.** At the same bytes, a compressed distribution everywhere (pq32, 68 %) beats an exact distribution at the most informative quarter (57 %).
- The benefit of distillation is concave in coverage. Random guidance at 27 % of positions returns 45 % of the gain, so each extra position of teacher guidance is worth less than the last. Spreading fidelity thinly is the better use of a budget.
- **Design rule for hyperzip packs:** cover every position, at the fidelity the budget allows. Product quantization is the right shape; selective storage is not. A hybrid (a compressed code everywhere plus exact entries where the KL is largest) was not tested.
**D3c — Does the fidelity law predict? FROZEN 2026-10-23, before any run** (`run_d3c.sh`, `d3c_analyze.py`)

D3b fitted gain ≈ 0.283 · exp(−KL / 0.41) on hid8 and pq32 and checked it on pq16 and tail8. It predicts that two formats from D3a's map keep at least 80 % of hid8's gain:

| Format | B/token | KL | Predicted share of the gain |
|---|---|---|---|
| hid4 | 51.56 | 0.0549 | 87.5 % |
| pq64 | 64.01 | 0.0129 | 96.9 % |

- *Setup:* D3b's recipe exactly: rebuilt teacher, seeds 1–4, all steps, test split, the same baselines and the same hid8 reference (3.9040). Each pack is decoded and checked against its D3a KL before any student trains.
- *Bar, per format:* **PASS** if its students keep ≥ 80 % of the gain (mean ≤ 3.9606) **and** beat their baselines in ≥ 3 of 4 seeds.
- *The law is credited* if, in addition, both measured shares fall within 12 points of the predictions above. Otherwise the law is reported as not predictive at this precision.

**D3c result (2026-10-23): PASS for both formats; the law is credited.** (`results/d3/d3c.json`; baseline mean 4.1874, hid8 3.9040, threshold 3.9606)

| Format | Pack | B/token | Test loss, seeds 1–4 | Mean | Share of the gain | Predicted | Beats baseline |
|---|---|---|---|---|---|---|---|
| hid4 | 1.556 GB | 51.9 | 3.9268, 3.9602, 3.9470, 3.9113 | 3.9363 | **89 %** | 87 % | 4 of 4 |
| pq64 | 1.926 GB | 64.2 | 3.8957, 3.9132, 3.9797, 3.9352 | 3.9310 | **90 %** | 97 % | 4 of 4 |

- Both packs decoded to their D3a KL before training (hid4 0.05490, pq64 0.01285).
- hid4 is 2.26× smaller than hid8 (3.51 GB) and keeps 89 % of its gain.
- *The law:* both shares fall within the 12 points (hid4 +1.1, pq64 −6.4), so it is credited as frozen. It is a coarse guide, though:
  - pq64 sits 6.4 points under its prediction;
  - pq64 and hid4 are indistinguishable at four seeds (90 % against 89 %), although pq64's KL is four times lower.
  - Below a KL of about 0.05 the benefit stops following KL. Seed noise (pq64's seed 3, 3.9797) is a large share of what is left.
- *What to use:* hid4. It is the smallest pack measured that keeps ≥ 80 % of the gain: 1.56 GB for 30 M tokens.

**D5 — Does a stronger teacher make a better pack? FROZEN 2026-10-24, before any run** (`run_d5.sh`, `d5_pack.py`, `d5_analyze.py`; students by `d3_train.py`, unchanged)

*Why:* every pack so far came from one teacher, size S trained on A+B. Distilling a much larger model (in the end, a 1T one) into a pack only pays if a stronger teacher's pack teaches a small student more, at the same size. Reports on knowledge distillation are mixed: past some gap between teacher and student a bigger teacher stops helping, or hurts ([Cho & Hariharan 2019](https://arxiv.org/abs/1910.01348); [Mirzadeh et al. 2020](https://arxiv.org/abs/1902.03393)). So the answer is open.

- *Teachers:* sizes **M** (d = 256, 6 layers, 6.9 M parameters) and **L** (d = 512, 8 layers, 29.5 M), trained exactly as the S teacher `coreAB0` was:
  - `gate1a_train.py` on A+B, 1.34 × 10⁸ tokens, seed 0, at the sizes' own default learning rates (2 × 10⁻³ and 1.2 × 10⁻³; S's teacher used its default too);
  - L with micro-batches of 16 (gradient accumulation; the same update, to stay within memory).
  - Each teacher's test loss is reported.
- *Packs:* **pq64**, D3c's format at the same **64 bytes per token**: 64 groups of the teacher's final hidden state (4 values each for M, 8 for L), 256-entry k-means codebooks fitted on D3a's 256 fitting windows, and the teacher's output matrix stored once. Each pack's KL from its own teacher is measured on D3a's 256 measuring windows before any student trains.
- *Students:* D3c's recipe exactly. Size S on split A, λ = 0.5, learning rate 0.012, all 1,831 steps, seeds 1–4, test split, via `d3_train.py`.
- *Reference:* the S teacher's pq64 students from D3c: 3.8957, 3.9131, 3.9797, 3.9352 for seeds 1–4, mean **3.9310**.
- *Bar, per teacher:* **PASS** if its students' mean test loss is ≤ **3.9110** (0.02 nats below the reference) **and** lower than the reference student of the same seed in ≥ 3 of 4 seeds. Otherwise **FAIL**.
  - D5-L is the primary test and D5-M the second point.
  - *Trend credited* if the means fall S > M > L.
- *Diagnostic, decided now:* if D5-L fails, L's students are trained again on the teacher's full distribution on the fly (seeds 1–4, no pack). This tells the teacher's value apart from what pq64 loses at 8 values per byte. It is reported as MEASURED, with no bar.

**D5 result (2026-10-24): D5-M PASS, D5-L FAIL; trend not credited.** (`results/d5/d5.json`; reference: the S teacher's pq64 students, mean 3.9310; threshold 3.9110; plain training 4.1874)

| Teacher | Parameters | Teacher test loss | pq64 KL from its teacher | Students, seeds 1–4 | Mean | Against the S teacher's students |
|---|---|---|---|---|---|---|
| S (D3c) | 1.85 M | 3.7369 | 0.0129 | 3.8957, 3.9132, 3.9797, 3.9352 | 3.9310 | — |
| M | 6.92 M | 3.3523 | 0.1220 | 3.9079, 3.8980, 3.9222, 3.8920 | **3.9050** | **0.026 better**, 3 of 4 seeds: **PASS** |
| L | 29.5 M | 3.0930 | **0.4823** | 4.0136, 4.0195, 4.1698, 4.1018 | **4.0762** | 0.145 worse, 0 of 4 seeds: **FAIL** |

- *The packs:* all three are the same size (1.92 GB, 64 bytes per token). The fixed budget has to compress a wider hidden state in each case: 2, 4 and then 8 values per byte. Their KL from their own teachers grows from 0.013 to 0.122 to 0.482.
- *M:* a teacher 0.38 nats stronger gives students 0.026 nats better through the same budget, although its pack is ten times further from it.
- *L:* a teacher 0.64 nats stronger than S gives students worse than S's. They are still 0.11 nats better than plain training.
- *Not yet known:* whether L's failure is the pack (KL 0.48) or the teacher (too far above an S student). That is what the diagnostic, now running, measures.
- Teachers took 66 min (M) and 168 min (L); packs 12 and 20 min; students 7 min each.

**D5 diagnostic (2026-10-24): MEASURED.** L's students trained on the L teacher's full distribution on the fly, with no pack (D2a's recipe, `d1b_full_distill.py --teacher-size L`; `results/d5/d5_diag.txt`).

| Students learn from | Seeds 1–4 | Mean | Gain over plain training |
|---|---|---|---|
| plain training | 4.1842, 4.2192, 4.1374, 4.2087 | 4.1874 | — |
| S teacher, full distribution (D2a) | 3.9027, 3.9601, 3.9884, 3.9335 | 3.9462 | 0.241 |
| **L teacher, full distribution** | 3.8734, 3.9515, 4.0555, 3.9358 | **3.9541** | **0.233** |
| S teacher, pq64 pack (D3c) | 3.8957, 3.9132, 3.9797, 3.9352 | 3.9310 | 0.256 |
| M teacher, pq64 pack (D5-M) | 3.9079, 3.8980, 3.9222, 3.8920 | 3.9050 | 0.282 |
| L teacher, pq64 pack (D5-L) | 4.0136, 4.0195, 4.1698, 4.1018 | 4.0762 | 0.111 |

- **Without any pack, the L teacher is no better for a size-S student than the S teacher** (paired differences −0.029, −0.009, +0.067, +0.002), although it is 0.64 nats stronger itself. This is the capacity gap the cited work reports: a 1.85 M-parameter student cannot take in what a 16× larger teacher knows.
- The L pack loses a further 0.12 nats on top (4.0762 against 3.9541).
- So D5-L's failure has both causes. Even a perfect pack would have shown no gain from L for this student.
- A teacher about 3.7× the student (M) is the best measured, and it works through a pack.
- *Caveat:* D2a's S-teacher row used the S teacher before the rebuild of 2026-10-22. The rebuilt teacher's students have scored up to 0.013 better (D3's amendment 1), which does not change the reading.
- *For the 1T track:* a trillion-parameter teacher cannot be distilled straight into a small core and pass on its extra knowledge.
  - Candidates, each testable here: a chain of teacher assistants (L → M → S, as in Mirzadeh et al.); students that grow with their teacher; packs whose budget grows with the teacher's width.
  - The extra knowledge can also go into the memory side (knowledge files and the slot store) instead of the core.

**D6 — A teacher assistant: does L's knowledge reach a small student in two steps? FROZEN 2026-10-24, before any run** (`run_d6.sh`, `d6_ta_train.py`, `d6_analyze.py`; pack by `d5_pack.py`, students by `d3_train.py`)

*Why:* D5 found the capacity gap. A teacher 16× the student's size (L) taught an S student nothing more than one of its own size, even through its full distribution, while a teacher 3.7× the student (M) helped. The standard way across such a gap is a teacher assistant of intermediate size ([Mirzadeh et al. 2020](https://arxiv.org/abs/1902.03393)): the big teacher teaches the assistant, and the assistant teaches the student. A 1T teacher would need such steps.

- *The assistant:* size M, trained exactly as D5's M teacher (`gate1a_train.py`'s loop and settings: A+B, 1.34 × 10⁸ tokens, seed 0, learning rate 2 × 10⁻³, the same batch draws). The only change is that its loss is also D2a's distillation loss from L's full distribution, on the fly: λ = 0.5 soft + 0.5 hard.
  - It runs in micro-batches of 16 (the same update, to stay within memory).
  - L is 4.3× M, inside the range where D5 saw a teacher help.
  - Its test loss is reported beside M's (3.3523) and L's (3.0930).
- *Its pack and students:* D5's exactly. pq64 (64 bytes per token, KL from the assistant measured first), then four S students, seeds 1–4, by D3c's recipe.
- *Reference:* D5-M's students (from the M teacher trained on data alone): 3.9079, 3.8980, 3.9222, 3.8920, mean **3.9050**.
- *Bar:* **PASS** if the assistant's students' mean test loss is ≤ **3.8850** (0.02 nats below the reference) **and** lower than D5-M's student of the same seed in ≥ 3 of 4 seeds. Otherwise **FAIL**.
- *Reported beside it:*
  - whether the chain beats L taught directly (3.9541 on the fly, 4.0762 through a pack);
  - whether the assistant itself is stronger than M.

**D6 result (2026-10-24): FAIL.** (`results/d6/d6.json`; reference D5-M 3.9050, threshold 3.8850)

| Teacher of the pack | Its test loss | pq64 KL | Students, seeds 1–4 | Mean |
|---|---|---|---|---|
| M on data alone (D5-M) | 3.3523 | 0.1220 | 3.9079, 3.8980, 3.9222, 3.8920 | 3.9050 |
| **the assistant (M taught by L)** | **3.2794** | 0.1169 | 3.8994, 3.9391, 3.9965, 3.8893 | **3.9311** |

- *The first step worked:* L's teaching made the assistant 0.073 nats stronger than an M of the same size trained on data alone, and its pack is as close to it (KL 0.117 against 0.122).
- *The second did not:* its students are better than D5-M's in 2 of 4 seeds and worse on average by 0.026 (paired differences −0.009, +0.041, +0.074, −0.003).
- *The chain beats L taught directly* (3.9541 on the fly, 4.0762 through L's own pack). It is no better than the S teacher's pq64 pack (3.9310) or than plain M's.
- *Across D5 and D6, the student stops gaining once the teacher is past about M:*

  | Teacher | Teacher's test loss | Students' mean |
  |---|---|---|
  | S | 3.737 | 3.931 |
  | M | 3.352 | 3.905 |
  | the assistant | 3.279 | 3.931 |
  | L (on the fly) | 3.093 | 3.954 |

  - Teachers 0.4–0.6 nats stronger than S leave the S student within ±0.03 of each other, which is about the seed spread.
  - A 1.85 M-parameter student takes in about 0.25–0.28 nats from distillation here, whoever the teacher is.
  - The limit is the student's capacity, not the route: an assistant cannot carry more into a student that has no room for it.
  - *Caveat:* D5-M's own margin (0.026, 3 of 4 seeds) is of the same size as the seed noise D6 shows. It is a pass on its frozen bar, not a large effect.
- *For the 1T track:* a small core cannot hold what a large teacher knows, by any route measured. The extra knowledge has to go where there is room for it: a larger core, or the memory side (knowledge files, the slot store), which is what the Protocol's design assumed.

**D7 — A knowledge file written from a teacher's predictions. FROZEN 2026-10-30, before any run** (`run_d7.sh`, `d7_build.py`, `d7_files.py`, `d7_eval.py`)

*Why:* D5 and D6 found that a small core cannot hold what a large teacher knows, by any route measured. The memory side has room. Knowledge files so far hold only what the raw text shows.

- *The file:* the 46.8 MB file's layout, built from B as before: orders 1–4, the 255 most frequent next tokens seen after each context. Only the counts change. At every occurrence of a stored context, instead of adding 1 to the token that actually followed, the teacher's whole distribution at that position is added to the context's stored tokens. So p(token | context) becomes the teacher's average prediction over that context's occurrences.
  - *What this can and cannot do:* each occurrence contributes a whole distribution, not one sample, which should reduce noise most in rare contexts. Lookup keys are at most 4 tokens long, so what the teacher knows from longer context is averaged away. D7 measures the first and cannot show the second.
  - The teacher saw B in training, so its predictions there are not held out. Its loss on B is reported beside its test loss.
- *Teachers:* D5's L (test 3.093, the primary test, D7-L) and M (3.352, the second point, D7-M).
- *Counts in the file:* soft counts are stored as integers at a scale S (count × S, rounded; totals × S), and tokens rounded to 0 are dropped.
- *Equal size:* each file must be no larger than the reference (47,031,076 bytes). Soft counts compress differently, so contexts are cut by a threshold m chosen to fit: built from the m = 20 table, the smallest of m ∈ {20, 25, 30, 40, 50, 60, 75, 100} that fits, for each S ∈ {1, 4, 16}. The S with the best validation gain over the four cores goes to the test split. The test split selects nothing.
- *Reference and evaluation:* C1's recipe unchanged. C1's four tuned cores (no back-off, weights fitted on C, mixed test loss), against the existing hard-count file (C1: 6.73 %, per core 6.15, 6.87, 7.13, 6.76).
- *Validity, required before any result counts:*
  - **Control:** the same pipeline with the actual next token as the "teacher" must reproduce the m = 20 hard table's counts exactly.
  - In every run, occurrences found per context must equal the stored totals.
- *Bar, per teacher:* **PASS** if the file's mean gain on the test split is ≥ the reference's + **0.50 points** (the margin HZ4 used) **and** higher in all 4 cores. Otherwise **FAIL**.
- *Reported beside it, not judged:* the same two files mixed with D5-M's distilled students (seeds 1–4), to see whether teacher counts add anything for a core that has already taken in what it can.

**D7 result (2026-10-30): D7-L FAIL, D7-M FAIL.** (`results/d7/d7.json`; reference: the 47,031,076-byte hard-count file, test gain 6.73 %)

| File | Scale, m | Bytes | Test gain per core (%) | Mean | Against the reference | Higher in | Mixed with D5-M's students |
|---|---|---|---|---|---|---|---|
| Hard counts (reference) | 1, 50 | 47,031,076 | 6.15, 6.87, 7.13, 6.76 | 6.73 % | | | 3.7019 |
| D7-L | 4, 25 | 46,995,284 | 3.37, 3.96, 4.19, 3.86 | 3.85 % | −2.88 points | 0 of 4 | 3.8032 |
| D7-M | 4, 25 | 45,081,996 | 2.33, 2.83, 3.04, 2.74 | 2.73 % | −3.99 points | 0 of 4 | 3.8407 |

- *Validity:* both checks passed. The control reproduced the m = 20 table's counts exactly, and occurrences equalled the stored totals in every order for both teachers. Teachers' loss on B: L 3.0728, M 3.3671, close to their test losses (3.093, 3.352), so neither had memorized B.
- *Validation picked S = 4 for both teachers.* L: 3.96 % (S = 1), 4.31 % (S = 4), 3.84 % (S = 16). M: 2.67, 3.02, 2.77 %. The reference on validation: 7.31 %.
- *Diagnostic, written after the verdict and not judged* (`d7_diag.py`, `results/d7/diag.json`; validation split, L's counts, all on the same m = 25 contexts with no size limit, so these gains are not comparable with the 47 MB files):

  | Counts | Validation gain |
  |---|---|
  | Hard | 8.42 % |
  | L's, as judged | 4.31 % |
  | L's, stored mass scaled up to the hard file's | 7.02 % |
  | Half hard, half L's | 7.19 % |

- *What the diagnostic shows:*
  - **A weakness in the frozen design explains about two thirds of the loss.** Teacher probability on tokens that were not stored was discarded while totals stayed the same, so at order 4 the stored tokens hold 65.6 % of the mass, against 98.9 % with hard counts. Fixing that recovers 2.71 of the 4.11 points. It was visible in principle before the run, and the rehearsal did not check it. The numbers above are therefore harsher on the idea than it deserves.
  - **The idea still loses with that fixed:** 7.02 % against 8.42 % on the same contexts, 1.40 points short, where the bar asked for 0.50 above. Mixing in hard counts does not rescue it either (7.19 %).
  - *Read, not measured directly:* hard counts help because they hold what this text actually did, which a core does not already know. A teacher's averaged predictions are closer to what a core already predicts, so they add less. No measurement here isolates that overlap.
- *For the 1T track:* a 4-token count table is the wrong place to store what a large model knows. D5, D6 and D7 together: neither the small core nor this file takes a large teacher's knowledge. What remains is a larger core, or a memory keyed by far more than 4 tokens of context. Neither has been tested for this.

**D8 — A knowledge file looked up by the model's state. FROZEN 2026-10-30, before any run** (`run_d8.sh`, `d8_lib.py`, `d8_codes.py`, `d8_files.py`, `d8_eval.py`)

*Why:* D7's lookup key was the last 4 tokens at most, so everything a model knows from longer context was averaged away. A core's final hidden state reflects up to its whole 512-token window. D8 tests whether that state works as the key.

- *The key:* a 4-stage residual quantizer of the core's final hidden state, 256 centroids per stage, fitted with `d3_rate.kmeans` on 512 randomly chosen windows of B (seed 0). Each stage quantizes what the stage before left over, so a longer prefix of codes names a smaller region of state space. Each core gets its own quantizer and file, because each has its own states.
- *Two schemes, each judged:*
  - **D8-S (primary):** state only. Levels are the first 1, 2, 3 and 4 codes.
  - **D8-H (second):** tokens refined by state. Levels in this order, later overriding earlier: 1 token, 1 token + first code, 2 tokens, 2 + code, 3 tokens, 3 + code, 4 tokens, 4 + code. Added because a quantized state may blur exact wording, which token keys keep.
- *Counts:* the real next token over B, as in the reference. No teacher: the key has to earn its place first, and a teacher variant follows only if it does. The tuned cores were trained on A, so B is unseen by them, as the calibration and test sets are.
- *Equal size:* each core's file plus its codebooks must be ≤ 47,031,076 bytes. Contexts are cut by the smallest m ∈ {20, 25, 30, 40, 50, 60, 75, 100, 150, 200, 300} that fits; K = 255. Nothing else is tuned, and the test split selects nothing.
- *Reference and evaluation:* C1's recipe unchanged. C1's four tuned cores, one mixing weight per level and total bucket fitted on C, no back-off, mixed test loss, against the hard-count file (6.73 %; per core 6.15, 6.87, 7.13, 6.76).
- *Validity, required before any result counts:*
  - **Token control:** D8's builder with token-only levels at m = 50 must reproduce the reference file's tables exactly, and D8's scorer must match the file's own scorer exactly on validation.
  - **Core check:** each core's loss computed through the quantizing pass must match its stored validation loss within 10⁻³.
  - **Shuffled control:** on tuned0, both schemes built at their chosen m with the next tokens shuffled against the keys must gain < 0.50 % on validation.
- *Bar, per scheme:* **PASS** if the mean test gain is ≥ the reference's + **0.50 points** (≥ 7.23 %) **and** higher in all 4 cores. Otherwise **FAIL**.
- *What this can and cannot show:* the state only holds what the core has picked up, so if a core does not separate two situations, neither can this key. A pass shows the state is a better key at this size for these small cores. It shows nothing yet about a large teacher's knowledge or about a trillion parameters.

**D8 result (2026-10-30): D8-S FAIL, D8-H FAIL.** (`results/d8/d8.json`; reference: the 47,031,076-byte hard-count file, test gain 6.73 %)

| File | m | Bytes with codebooks | Test gain per core (%) | Mean | Against the reference | Higher in |
|---|---|---|---|---|---|---|
| Hard counts (reference) | 50 | 47,031,076 | 6.15, 6.87, 7.13, 6.76 | 6.73 % | | |
| D8-S, state only | 100 | 40.9–42.5 M | 1.66, 2.03, 2.22, 1.89 | 1.95 % | −4.78 points | 0 of 4 |
| D8-H, tokens + state | 300 | 36.8–37.1 M | 3.86, 4.38, 4.64, 4.31 | 4.30 % | −2.43 points | 0 of 4 |

- *Validity:* all checks passed. D8's builder reproduced the reference file's tables exactly and its scorer matched the file's own on validation. Each core's loss matched its stored value. The shuffled controls gained 0.000 % (limit 0.50 %).
- *Conditions:* m's frozen grid left the files short of the budget (the next m down did not fit), by 10–22 %. That is too small to change either verdict, given how far below the bar they are. Swap reached 1.1 GB during the run, up from 0.1 GB. Peak memory was not recorded.
- *Diagnostic, written after the verdict and not judged* (`d8_diag.py`, `results/d8/diag.json`; validation split, mean of the four cores, no size limit):

  | File | Bytes | Validation gain |
  |---|---|---|
  | Tokens, m = 50 (the reference) | 47.0 M | 7.31 % |
  | Tokens, m = 25 | 63.8 M | 8.42 % |
  | Tokens, m = 20 | 70.2 M | 8.75 % |
  | Tokens + state, m = 50 | about 95.8 M | 8.01 % |

- *What the diagnostic shows:*
  - **The state does add something.** With the token levels held at the reference's own contexts, adding state levels gains 0.67–0.75 points on every core (validation).
  - **It is poor value for its bytes.** It costs about twice the file, while a token-only file 1.5× the reference's size gains more (8.75 % at 70.2 MB against 8.01 % at 95.8 MB).
  - State alone is much weaker than tokens, as the D8-S row shows, though a quantized state here is built from one small core's final hidden state with plain k-means. A better-trained state or a learned quantizer has not been tested.
- *For the 1T track:* in these files, exact token contexts are the best use of bytes measured so far. D8 does not test a teacher's state as a key, which a small core could not compute at inference anyway, or nearest-neighbour search over a much larger store. Those are the remaining forms of this idea, and neither has a measured reason to work yet.

**T3c in full — FROZEN 2026-10-30, before any run** (`run_t3c.sh`, `t3c_growth.py`, `t3c_analyze.py`)

*Question:* does training a half-depth model and stacking it to full depth reach the full-depth baseline's loss for less compute?

- *Baselines, reused:* T3a's swept-best AdamW runs, unchanged. S at lr 0.012, 1,831 steps: 3.9986 (seed 0), 4.0056 (seed 1). M at lr 0.008, 2,746 steps: 3.5943 (seed 0), 3.5753 (seed 1).
- *Growth run:* the same data, batch, optimizer settings, peak learning rate and clipping as its baseline. A half-depth model (S: 2 blocks, M: 3) trains for a fraction f of the baseline's tokens. Its blocks are then copied in order to full depth (1, 2, 1, 2 for S, as in [Gstack](https://arxiv.org/pdf/2405.15319)), each copy with its block's weights and AdamW state, and training continues. One learning-rate schedule covers the whole run: 200 warm-up steps, then cosine to 10 %.
- *Compute budget:* each run's total is **0.83× its baseline's FLOPs**, and the full-depth phase gets whatever f leaves. FLOPs are counted per token as the matmul operations of the projections, attention (d × 512) and output head (d × 8,192). Half depth costs 0.75× of full at S and 0.64× at M, because the head is a large share at these sizes.
- *Sweep:* f ∈ {0.2, 0.4, 0.6} on seed 0. Each size's best f on validation runs again on seed 1. Same seed means the same batch order as the baseline.
- *Bar:* **PASS** if the growth run's final validation loss is ≤ its baseline's in all four pairs (S and M, seeds 0 and 1). **PARTIAL** if this holds at one size only. **FAIL** otherwise.
- *Limits:* f is chosen on the validation split that also judges, as T3a's learning rates were. Seed 1 is the check on that. The published speedup was measured at 7 B parameters, where the head is a tiny share. A result at 1.85 M and 6.9 M parameters does not carry over to that size in either direction.

**T3c result (2026-10-31): FAIL.** (`results/t3c/t3c.json`; `run_t3c.sh`)

| Size | f (best on seed 0) | Seed | Growth | Baseline | Difference | FLOPs |
|---|---|---|---|---|---|---|
| S | 0.2 | 0 | 4.1112 | 3.9986 | +2.82 % | 0.829× |
| S | 0.2 | 1 | 4.0782 | 4.0056 | +1.81 % | 0.829× |
| M | 0.2 | 0 | 3.5923 | 3.5943 | −0.06 % | 0.830× |
| M | 0.2 | 1 | 3.5989 | 3.5753 | +0.66 % | 0.830× |

- The bar needed growth at or below its baseline on both seeds of a size. Neither size met it, so T3c fails rather than reaching PARTIAL.
- M seed 0 is the one win, by 0.06 %. It is the seed f was chosen on, so that pair favors growth; seed 1, which played no part in the choice, loses by 0.66 %.
- *Reported, not judged:* f = 0.2 was the smallest fraction tried and the best at both sizes, so more time at half depth only hurt. The gap is smaller at M than at S, which fits the source paper's gain at much larger sizes, but two sizes and two seeds do not show a trend.
- *Conditions:* the library was rebuilt during the run to add the Q8_0 format for R2b. No training code changed. Other experiments shared the machine, which can affect time but not loss at fixed seeds and steps.

**T3a in full — FROZEN 2026-10-21, before any run** (`experiments/protocol/t3a_muon.py`; AdamW runs are `gate1a_train.py` itself):
- *Setup:* Gate 1(a)'s dense runs on the full WikiText-103 training split. Size S: 30 M tokens, 1,831 steps. Size M: 45 M tokens, 2,746 steps. Batch 32 × 512, 200 warm-up steps, cosine to 10 %, clipping at 1.0.
- *"≤ 0.8× the steps" made concrete:* each Muon run gets **80 % of the steps** (1,464 for S, 2,196 for M), with its schedule compressed to fit. It passes against an AdamW run of 100 % of the steps if its final validation loss is lower or equal.
- *Muon:* the Newton–Schulz iteration of [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) (5 steps, coefficients 3.4445, −4.7750, 2.0315), Nesterov momentum 0.95, update scaled by √max(1, rows/cols), decoupled weight decay 0.1. It applies to the four hidden matrices of every block (qkv, o, gate_up, down). The tied embedding/output matrix and the norm weights use AdamW at the size's usual learning rate.
- *Learning rates, swept on seed 0:*
  - AdamW: S {1.5, 3, 6, 12} × 10⁻³; M {1, 2, 4, 8} × 10⁻³.
  - Muon: {0.01, 0.02, 0.04} at both sizes.
  - The existing Gate 1(a) runs at 3 × 10⁻³ (S) and 2 × 10⁻³ (M) count as sweep points.
- *Confirmation:* each optimizer's best seed-0 learning rate is run again with seed 1. Same seed means the same initial weights and the same batch order.
- *Bar:* **PASS** if the 80 %-steps Muon run's validation loss is ≤ the 100 %-steps AdamW run's, at the swept-best learning rates, in all four pairs (S and M, seeds 0 and 1). **PARTIAL** if this holds at one size only. **FAIL** otherwise.

**T3a result (2026-10-21): FAIL.** (`results/t3/t3a.json`)

| | AdamW, 100 % of steps | Muon, 80 % of steps | |
|---|---|---|---|
| S, seed 0 (lr 0.012 / 0.02) | 3.9986 | 4.0534 | Muon 1.4 % worse |
| S, seed 1 | 4.0056 | 4.0455 | 1.0 % worse |
| M, seed 0 (lr 0.008 / 0.02) | 3.5943 | 3.6028 | 0.24 % worse |
| M, seed 1 | 3.5753 | 3.6015 | 0.73 % worse |

Muon did not save 20 % of the steps at either size. It came closest at M, so it may give a smaller speed-up there, consistent with Wen et al.'s finding that matrix optimizers gain less over a *well-tuned* AdamW than often reported.

Two caveats, recorded here and not used to change the verdict:
1. AdamW's best rate sits at the top of its sweep at both sizes (0.012 for S, 0.008 for M), so a well-tuned AdamW could be better still. That would make Muon's result worse, not better.
2. **Every earlier experiment trained its cores at 3 × 10⁻³, which this sweep shows is under-tuned.** At S, 0.012 gives 4.00 against 4.19, 4.7 % better. The gains measured *on top of* those cores (P3's count memory, HZ1b's knowledge files, T3b) were measured against a weaker core than necessary. They may shrink against a well-tuned one. That is a question for a future test, and it does not change those verdicts.

**R1 — Out-of-core training is exact** (merges E4 and M1). Method: weights and optimizer state streamed from the SSD layer by layer, overlapped with compute ([ZeRO-Infinity](https://arxiv.org/abs/2104.07857); [LoHan/Fuyou](https://arxiv.org/abs/2403.06504), which fine-tuned a 175 B model on one RTX 4090). *Bar:* a model whose weights + Adam state are ≥ 2× RAM (e.g. 3 B parameters ≈ 48 GB) takes 10 steps; a small twin that fits in RAM trains **bit-identically** streamed and in RAM; I/O stall ≤ 10 % of step time; step time within 20 % of the cost model. *If it fails:* streaming is excluded from every later claim.

**R2 — Run a 1T-parameter model on this laptop.** Method: an open 1T model, [Kimi K2](https://arxiv.org/abs/2507.20534) (1.04 T total, 32 B active per token, 384 experts, modified-MIT weights), at Unsloth's dynamic 2-bit quantization (about **340 GB** for the current K2 releases; 4-bit about 584 GB), read from the SSD with the dense layers and hot experts cached in RAM (the mmap approach llama.cpp uses, plus expert caching as in [MoE-Infinity](https://arxiv.org/html/2401.14361v3)). Needs: multi-head latent attention and K2's shared experts (built for R2b, on top of R2a's expert router and Q2_K kernels; see R2b for the file and the corrected cost per token), and a download the owner approves. *Estimate:* about 10 GB of weights per token, of which ~3.6 GB stays in RAM; independent tests of Thunderbolt 5 drives on an M4 Pro measured 3–5 GB/s ([Eclectic Light](https://eclecticlight.co/2025/01/30/thunderbolt-5-ssds-are-promising-but-fill-their-cache-quicker/)); so, with ~7 GB of experts read per token and some reuse between tokens, **0.3–1 token/s**. *Bar:* greedy continuations of 64 tokens identical to llama.cpp at the same quantization on ≥ 2 of 3 prompts, mean per-token KL < 0.01 nats; decode speed within 30 % of the cost model. *Claim if passed:* "a 1-trillion-parameter model runs on a 24 GB laptop with KansaiML, at X tokens/s." *Not claimed:* that it is fast, or that it was trained here.

**R2a — The warm-up: run a real mixture-of-experts model at 2 bits. FROZEN 2026-10-30, before any run** (`r2a_run.py`, `tests/test_moe.py`)

*Why:* R2 cannot start until Kansai has the expert router and Q2_K kernels. This builds both and checks them on a real model that fits on the internal disk.

- *Model:* [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF), Unsloth's `UD-Q2_K_XL`, 11.79 GB, Apache 2.0, checked against its published SHA-256. 29.9 B parameters, 48 layers, 128 experts per layer, 8 used per token. Its experts' gate and up weights are Q2_K, the format planned for R2.
- *Reference:* llama.cpp at the same file, the `llama-server` build shipped with Ollama, CPU only (`-ngl 0`, 8 threads), as a separate process on its own port.
- *Test:* three fixed prompts, 64 greedy tokens each, stopping tokens ignored, the same prompt tokens in both engines. Kansai runs along the reference's tokens one at a time, so greedy agreement and KL are read from one pass.
- *KL:* from the reference's distribution to Kansai's, per generated token. The server reports each position's top tokens, so the KL is over its top 50 plus all the rest as one bucket. That is a lower bound on the full KL.
- *Bar, the same as R2's where it applies:* **PASS** if all three hold: greedy continuations identical on ≥ 2 of 3 prompts; mean per-token KL < 0.01 nats; Kansai's peak memory footprint (`phys_footprint`, which leaves out clean mapped pages) ≤ 6 GB. Otherwise **FAIL**.
- *Reported, not judged:* decode speed on the internal disk, for Kansai and the reference, and how many distinct experts were touched. T3c shares the machine during the run, so these speeds are not clean.
- *Cannot show:* latent attention and K2's shared experts, which Qwen3 does not have. Anything about speed at 1 T, or from an external drive: R1 and R2 measure those.

**R2a result (2026-10-30): FAIL on the frozen bar, on greedy agreement only.** (`results/r2a/r2a.json`; `run_r2a.sh`)

| Prompt | Greedy, 64 tokens | Mean KL (nats) | Max KL | Kansai, tokens/s | llama.cpp, tokens/s |
|---|---|---|---|---|---|
| "The capital of Japan is a city that" | differs at token 15 | 0.0056 | 0.048 | 3.53 | 2.04 |
| `def fibonacci(n):` with its docstring | identical | 0.0004 | 0.004 | 3.42 | 2.26 |
| "Water boils at a lower temperature on a high mountain because" | differs at token 48 | 0.0022 | 0.026 | 2.75 | 2.07 |

- *Against the bar:* identical on **1 of 3** (needed 2): **not met**. Mean KL **0.0027** (limit 0.01): met. Peak memory footprint **0.25 GB** (limit 6 GB): met.
- *The model:* 30.52 B parameters, mapped in 0.68 s. On average 109 of each layer's 128 experts were touched across the three prompts. These speeds are not clean, because T3c shared the machine and Kansai ran second, with the file already in the page cache.
- *Found and fixed before this run:* the first Q2_K kernel added the block's minimum where it must subtract it, from a wrong memory of the format, and the synthetic test copied the same mistake. It passed its test, then produced gibberish on the real file. Decoded weights from the real file showed the sign error. Only a real file could have caught it.
- *Diagnostic, written after the verdict and not judged* (`r2a_diag.py`, `r2a_exact.py`, `results/r2a/diag.json`, `exact.json`): at the first disagreement (prompt 1, token 15), the same model was computed exactly in float64 numpy from the file's own blocks, element-wise, independent of both engines.

  | Engine | P(" in") | P(" on") | Compared with the exact model |
  |---|---|---|---|
  | Exact (float64) | 0.4904 | 0.4860 | |
  | Kansai, exact activations | 0.4904 | 0.4860 | largest relative logit error 9 × 10⁻⁷; KL 0.000000 |
  | Kansai, int8 activations, all tokens at once | 0.4990 | 0.4757 | KL 0.0003 |
  | llama.cpp | 0.5857 | 0.3852 | KL 0.0207 |

  - The true model is almost tied here, so rounding can tip it either way. In R2a's token-by-token pass, Kansai's int8 path tipped to " on" by 0.0006, while the exact model and llama.cpp both prefer " in".
  - Kansai's exact path matches the exact model, and llama.cpp is much further from it at this position. **The disagreement is not evidence of a Kansai bug.** Why llama.cpp sits that far off was not found; the rotary width was checked (128, correct) and ruled out.
  - This is one position on one prompt. It does not show llama.cpp is further off everywhere.
- *Amendment for R2, logged before R2 runs:* the reference itself is not exact, so R2's bar gains a second reference: an exact float64 model at sampled positions, computed from the file's blocks as here. Agreement with llama.cpp stays reported. R2's bar is otherwise unchanged. This does not change R2a's verdict.

**R2b — K2's architecture, checked before any K2 weights are downloaded. FROZEN 2026-10-31, before any run** (`tests/test_mla.py`, `r2b_run.py`, `r2b_sparse.py`)

- *What the real file showed (headers read 2026-10-31 by range requests; no weights fetched):*
  - K2 is llama.cpp's `deepseek2` architecture: hidden size 7,168, 61 layers, 64 heads, 384 experts, 8 per token, one leading dense layer and one shared expert.
  - It uses the absorbed form of latent attention: a 576-wide key (512 latent + 64 rotary) and a 512-wide value per position, with `attn_k_b` and `attn_v_b` holding one matrix per head.
  - The router is a sigmoid. A per-expert bias changes which experts are picked but not their weights, and the weights are normalized and then scaled by 2.827.
  - Rotary embeddings use YaRN (factor 64) on 64 dimensions, in adjacent pairs.
- *Amendment to R2's file, logged before R2 runs:* the "UD-Q2_K_XL" file of K2.6 (340.5 GB) stores its experts as IQ2_XS and IQ3_XXS, which Kansai cannot read, not as Q2_K. `Kimi-K2-Thinking` "UD-Q2_K_XL" (386.3 GB) stores them as Q2_K and Q3_K and needs one new kernel, Q8_0. R2 uses the K2-Thinking file. Its experts cost about 7.65 GB per token rather than R2's ~7 GB, and R2's bar is otherwise unchanged. K2.6 needs the IQ kernels first.
- *Question:* does Kansai's implementation match the real engine's reading of this architecture, and does it map the real file's exact layout, before 386 GB is spent on it?
- *Setup (a), reference:* a tiny synthetic file in K2's layout with random weights (Q2_K, Q3_K, Q4_K, Q6_K and Q8_0; split into two shards) against an independent float64 numpy model written from llama.cpp's graph.
- *Setup (b), real engine:* the same file in the `llama-server` bundled with Ollama, CPU only. Three sequences of 64 tokens, teacher-forced, with the full vocabulary's probabilities at every position. Kansai runs token by token with its normal int8 activations and again with exact activations.
- *Setup (c), real layout:* a sparse copy of all 8 K2-Thinking shards, using their real headers and true file sizes with the weights as holes, loaded by `llm.load`. No forward pass, since the weights are not there.
- *Bar. All must hold to PASS:*
  - (a) largest relative logit error < 2 × 10⁻⁵ in exact mode.
  - (b) mean per-position KL from llama.cpp < 0.01 nats, and the same top token at ≥ 90 % of positions, in both modes.
  - (c) all 1,096 tensors are recognized and every tensor the model needs maps; the count of mapped parameters is between 1.0 and 1.1 T; loading takes ≤ 60 s; peak footprint ≤ 2 GB.
- *Limits:* (a) and (b) use random weights, so a PASS says nothing about K2's output quality. (b) trusts llama.cpp as the reference, and R2a found it can sit away from the exact model. A PASS does not show K2 runs on this laptop; that is R2.

**R2b result (2026-10-31): FAIL on all three parts of the frozen bar. The code itself held up: the reading of K2's architecture is confirmed against llama.cpp, and K2's real layout loads.** (`results/r2b/`; `tests/test_mla.py`, `r2b_run.py`, `r2b_sparse.py`, `r2b_diag.py`)

| Part | Bar | Result | |
|---|---|---|---|
| (a) float64 model, exact mode | relative logit error < 2 × 10⁻⁵ | 2.47 × 10⁻⁵ | **Not met** |
| (b) llama.cpp, int8 mode | KL < 0.01; same top ≥ 90 % | KL 0.077; same top 91.1 % | **KL not met** |
| (b) llama.cpp, exact mode | KL < 0.01; same top ≥ 90 % | KL 0.080; same top 91.7 % | **KL not met** |
| (c) real K2-Thinking layout | every needed tensor maps | stopped at `blk.1.ffn_down_exps`: Q4_1 has no kernel | **Not met** |

- **(a) was my threshold.** A float32 numpy model of the same file drifts from the float64 model by up to 3 × 10⁻⁵, and Kansai by 5 × 10⁻⁷ to 8 × 10⁻⁵ depending on the sequence, with the top token unchanged in all 9 cases tried. I set 2 × 10⁻⁵ without measuring float32's own noise on this architecture. Over the 3 × 64 token-by-token positions of (b), KL from the float64 model is 1.3 × 10⁻⁹. The bar stays failed; `tests/test_mla.py` uses 10⁻⁴ as its own regression limit.
- **(c) was my mistake in choosing the file.** I checked formats on one shard before freezing, and shard 1 holds 10 Q4_1 tensors that shard 2 does not. "Needs one new kernel" in the frozen text was wrong for that file.
- *Diagnostics (reported, not judged; written after the verdict):*
  - **The same weights stored as plain float32, so llama.cpp has no activation rounding to do:** mean KL 0.0104, 0.00006 and 0.0017 on the three sequences, with medians of 7 × 10⁻⁵, 2 × 10⁻⁶ and 5 × 10⁻⁶ and the same top token at 97–100 % of positions.
  - **Alternative readings tested against llama.cpp on a one-layer plain file.** The reading implemented here gives KL 7.3 × 10⁻⁵. Every alternative is at least 50 times worse:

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

    So the implemented reading is the best of those tested by a wide margin, including the sigmoid-router and shared-expert paths at the plain-file level.
  - **What was ruled out as the cause of the remaining gap:** near-ties in the router (the largest spikes sit at margins of 0.01–0.12), the selection bias, expert selection (selecting every expert leaves the same pattern) and the experts altogether (one dense layer shows it too, at a lower level). Adding llama.cpp's activation rounding to the float64 model does not close the gap on the quantized file (mean KL 0.067, 0.114 and 0.047, against 0.107, 0.112 and 0.022 without it).
  - **The cause was not found.** A small perturbation inside llama.cpp, amplified by random weights, fits the pattern but is not shown. This may relate to R2a's unexplained gap, which is also not shown.
  - **Random weights exaggerate this.** On R2a's real weights, the KL from llama.cpp was 0.0027.
  - **Metal:** `-ngl 0` alone did not keep this `llama-server` off Metal, which crashed compiling `kernel_mul_mm_id` on this file. R2b used `--device none`. R2a used `-ngl 0` alone, so whether its reference ran partly on Metal was not checked.
- *K2-Instruct's real layout, the same load as (c), as a diagnostic:* a sparse copy of `Kimi-K2-Instruct` "UD-Q2_K_XL" (381.9 GB; 31 MB of real headers, weights as holes) loads with **all 1,096 tensors used, 1.0262 T parameters mapped (1.0264 T in the file), in 1.2 s, at a peak footprint of 0.76 GB.** No forward pass ran, because the weights are not there.
- *Every tensor of the 2-bit files, surveyed afterwards:* K2-Instruct UD-Q2_K_XL (381.9 GB), Q2_K (373.2 GB) and Q2_K_L (373.5 GB), and K2-Thinking Q2_K (374.1 GB) and Q2_K_L (374.4 GB), need no further kernels. K2-Thinking UD-Q2_K_XL (386.3 GB) needs Q4_1. K2.6 UD-Q2_K_XL (340.5 GB) needs IQ2_XS, IQ3_XXS and Q4_0.
- *Amendments for R2, logged before R2 runs:*
  - **File:** R2 uses `Kimi-K2-Instruct` "UD-Q2_K_XL" (381.9 GB), replacing the K2-Thinking choice above. It is the highest-precision of the files that need no further kernels.
  - **Bytes per token:** the real layout reads about **15 GB of weights per token**, not R2's ~10 GB: 7.79 GB of experts plus 7.16 GB read every token (attention, dense layer, shared experts, routers and head).
  - **Memory:** those 7.16 GB should stay in RAM, which is about twice R2's ~3.6 GB, so other large processes will compete with them.
  - **Speed:** scaling R2a's measured 3 tokens/s by K2's ten times as many active parameters suggests about **0.3 tokens/s or less** before any SSD stalls, the bottom of R2's 0.3–1 range. This is a rough estimate. R2's "within 30 % of the cost model" needs a cost model frozen from these numbers before R2 runs.
- *What this shows:* Kansai's implementation of K2's latent attention, sigmoid router, shared experts, YaRN and shards matches an independent float64 model, the reading behind them beat every alternative tested against llama.cpp, and K2's real layout maps on this laptop. *What it does not show:* that K2's real weights produce the right output. No real weights in this architecture have been run yet. *Next:* a real-weights check in this architecture before spending 382 GB (done: R2c).

**R2c — Trained weights in K2's architecture family, before 382 GB is spent. FROZEN 2026-10-31, before any run** (`tests/test_mla.py`, `r2c_run.py`, `r2c_exact.py`)

- *Why:* R2b's weights were random, so it could not show that this architecture gives the right output on a trained model, and it left a gap against llama.cpp unexplained.
- *Model:* [DeepSeek-V2-Lite-Chat](https://huggingface.co/mradermacher/DeepSeek-V2-Lite-Chat-GGUF), `Q6_K`, 13.10 GiB, checked against its published SHA-256. 15.7 B parameters, 27 layers, 16 heads, 64 experts, 6 per token, one leading dense layer, a shared expert twice the width of an expert, and YaRN (factor 40). Its stored format mix (Q6_K with Q8_0 experts) needs no new kernel.
- *Rejected first:* `tiny_deepseek_v3_2.5B_0.4B` (0.90 GiB, K2's exact tensor layout). Every norm weight sampled by range request is exactly 1.0, as in a fresh initialization, so it would not be a trained-weights check. V2-Lite's are 0.23–2.6.
- *What must be added, none of it new mathematics:* this older layout stores one query matrix `attn_q` and one unsplit `attn_kv_b`, and has no `expert_weights_norm` key, which means no normalization in llama.cpp. Kansai loads it into the same absorbed code path K2 uses. Its `k_b` is the transpose of the file's rows, read as plain float32.
- *The reading, checked against llama.cpp's source at the reference build (`74ade5274`) before freezing:* rotary magnitude 1, attention scale (1 + log multiplier × ln factor)² / √192, softmax router from the missing gating key. These are the formulas R2b used.
- *Reference 1:* the `llama-server` bundled with Ollama, on the same file, CPU only (`--device none`, 8 threads), as a separate process.
- *Reference 2, R2a's amendment:* an exact float64 numpy model, computed from the file's own blocks with the non-absorbed graph, so it shares neither Kansai's kernels nor its absorbed path. It covers all generated positions, not a sample.
- *Test:* R2a's three prompts and 64 greedy tokens each, stopping tokens ignored, the same prompt tokens in both engines. Kansai runs along the reference's tokens one at a time, once with its normal int8 activations and once with exact activations. KL to llama.cpp is over its top 50 tokens plus the rest as one bucket, a lower bound, as in R2a; KL to the float64 model is over the full vocabulary.
- *Bar. All must hold to PASS:*
  - (a) Against llama.cpp, normal activations: greedy continuations identical on ≥ 2 of 3 prompts, and mean per-token KL < 0.01 nats.
  - (b) Against float64, normal activations: mean per-token KL < 0.01 nats, and the same top token at ≥ 95 % of positions.
  - (c) Against float64, exact activations: mean per-token KL < 0.001 nats.
  - (d) Kansai's peak memory footprint (`phys_footprint`) ≤ 6 GB.
- *Reported, not judged:* the generated text, decode speeds (other processes share the machine), experts touched, and the KL from llama.cpp to float64.
- *Limits:* this is not K2's weights, and it does not cover K2's low-rank query (`q_a`, `q_b`), sigmoid router or selection bias, which only R2b's random-weight checks reach. Q6_K is not K2's 2-bit format; R2a covers Q2_K on trained weights. The `k_b` read as float32 here is a packed kernel in K2's files. A PASS does not show K2 runs on this laptop; that is R2.

**R2c result (2026-10-31): FAIL on the frozen bar, on greedy agreement with llama.cpp only. Latent attention, YaRN and shared experts are confirmed on trained weights: Kansai's exact mode matches the float64 model to a KL of 4 × 10⁻¹².** (`results/r2c/`; `run_r2c.sh`, `r2c_run.py`, `r2c_exact.py`, `r2c_diag.py`)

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

- *The model and its output:* 15.70 B parameters, mapped in 0.26 s; the SHA-256 matched. The output is real language and code: on prompt 1 it continues " has a lot to offer. It is a city that has a rich history and culture", and on prompt 2 it writes a correct iterative Fibonacci. On prompt 3 it says water "needs to be heated to a higher temperature", which is the model's own factual error, shared by llama.cpp's text. On average 63.9 of each layer's 64 experts were touched.
- *Speeds are not clean:* llama.cpp ran first with the file cold, and Kansai second with it in the page cache. Another large process was also resident. Kansai's exact mode ran at 1.45–1.60 tokens/s.
- *Memory:* swap reached 8.65 of 11.3 GB after the llama.cpp stage, then fell to 2.9 of 4 GB. Kansai's own footprint stayed at 0.31 GB.
- *Diagnostic, written after the verdict and not judged* (`r2c_diag.py`, `results/r2c/diag.json`): 7 of the 192 positions have any disagreement among exact, int8 and llama.cpp.
  - **All 7 are near-ties:** the exact model's top two tokens are within 0.068 probability at every one, with a median gap of 0.038.
  - **The exact model itself disagrees with llama.cpp at 5 of the 192 positions, and would also be identical on only 1 of 3.** So part (a) failed at near-ties, and the correct model fails it too.
  - **Each engine's rounding is about the same size:** llama.cpp's KL to float64 is 0.0039 (top 50 plus a bucket), and Kansai's int8 KL from float64 is 0.0034. Kansai's int8 path disagrees with the exact model at 4 positions, and llama.cpp at 5; two of those positions are shared. At prompt 3's token 5, llama.cpp stays with the exact choice and Kansai's int8 path tips by 0.002.
  - **Why llama.cpp's activations round differently from Kansai's was not traced.** The size of the gap to llama.cpp is explained by rounding only in the sense that the exact-mode match rules out an architecture error; no per-operation comparison was run.
- *R2b's open gap:* the KL from llama.cpp was 0.077 on R2b's random weights and is 0.0058 here. This fits the idea that random weights amplified it, but it is a different model, so it does not prove it.
- *Amendment for R2, logged before R2 runs:* R2a's amendment said both that llama.cpp agreement "stays reported" and that the bar was "otherwise unchanged", which left greedy agreement unclear, and R2c judged it. R2a and R2c now both show this criterion turning on near-ties, and here the exact model fails it. So for R2: **judged** are mean KL from llama.cpp < 0.01; at sampled positions against a float64 model, mean KL < 0.01 and the same top token at ≥ 95 % in normal mode, and mean KL < 0.001 in exact mode; and decode speed within 30 % of the frozen cost model. **Reported, not judged,** is greedy agreement with llama.cpp. This changes neither R2a's nor R2c's verdict.
- *What this shows:* on a trained model, Kansai's absorbed latent attention, YaRN, softmax router, wider shared expert, leading dense layer and Q6_K/Q8_0 kernels compute the same function as an independent float64 model of llama.cpp's graph, and produce sensible text at 0.31 GB. *What it does not show:* K2's low-rank query, sigmoid router and selection bias on trained weights, Q2_K in this architecture, or anything about K2's speed. *Next:* the SSD, then R1, a frozen cost model, and R2.

**R2d — K2's real cost per token, rehearsed on K2's real layout. FROZEN 2026-10-31, before any run** (`r2d_fill.py`, `r2d_run.py`, `r2d_reuse.py`)

- *Why:* R2's "within 30 % of the cost model" needs a cost model. The ≤ 0.3 tokens/s so far is R2a's speed scaled by a parameter count, not a measurement.
- *What a probe found before freezing, on the V2-Lite file:* touching cold pages one at a time through the mapping reads at 0.7–0.9 GB/s, while bulk `pread` on the same disk reads at 6.4 GB/s. `MADV_DONTNEED` does not evict file pages on this OS; `msync(MS_INVALIDATE)` does, so a cold read can be repeated.
- *File:* a clone of the sparse K2-Instruct UD-Q2_K_XL copy from R2b, with its real headers, in which every tensor read on every token, plus experts 0–7 of each layer, is filled with random blocks in that tensor's own format. About 15 GB is written to the internal disk. All 1.026 T parameters are mapped; the other experts stay holes and are never read.
- *Running it:* one token at a time from position 0, with the router's normal computation run and then its choice replaced by experts 0–7 at equal weights. Each layer's pages are evicted after that layer, and the head's at the end of the token, so all of the roughly 15 GB is read cold on every token, and the file cache stays near 1 GB. The time spent evicting is excluded in all conditions.
- *Conditions:*
  - **C, compute only:** 8 tokens. Each layer is read by `pread` before use, and that time is excluded. Median seconds per token is T_c.
  - **P, read ahead:** 8 tokens. The same, with the reads included.
  - **F, page faults:** 3 tokens. No read-ahead; the kernels fault pages in, as R2a and R2c did.
- *Read speeds, measured separately on filled experts of the same file, median of 3:* R_bulk from cold `pread` of 4 GiB, and R_fault from touching 4 GiB of cold pages one 16 KB page at a time. B is the bytes those conditions read per token, counted from the tensors' sizes.
- *Bar. All must hold to PASS:*
  - (a) All conditions complete with finite output and a peak `phys_footprint` ≤ 6 GB.
  - (b) F's median seconds per token is within 30 % of T_c + B / R_fault.
  - (c) P's median seconds per token is within 30 % of T_c + B / R_bulk.
  - If swap in use passes 10 GB, or the system reports critical memory pressure, the run stops and is **INVALID**.
- *Expert reuse, MEASURED, no bar* (`r2d_reuse.py`): on the two trained models already on disk (V2-Lite with 64 experts, Qwen3-30B with 128), 512 tokens each of a Wikipedia passage and of Python source. The router's real picks are logged, then replayed through a per-layer LRU cache, for the hit rate at each cache size. Reported, with the overlap between consecutive tokens.
- *Cost model frozen for R2 if (b) and (c) pass:* seconds per token = T_c + B × (1 − hit) / R, with R measured on the SSD before R2 runs. The always-read bytes count as hits if they fit in RAM.
- *Limits:* the weights are random, so this says nothing about K2's output, and the forced expert choice says nothing about K2's real reuse. K2 has 384 experts, more than either model measured here, so its hit rate is not measured. The disk is the internal one, not the SSD. Another process holds about 13.5 GB of wired memory during the run, so times can move if it wakes, and medians are used for that reason. Positions stay under 20, so attention over a long context is not covered.

**R2d result (2026-10-31): FAIL on the frozen bar: both predictions missed by more than 30 %, so no cost model is frozen yet. A token of K2's real layout is now measured: 0.71–0.73 s of compute, with reads taking most of the rest.** (`results/r2d/`; `run_r2d.sh`, `r2d_run.py`, `r2d_diag.py`, `r2d_check.py`, `r2d_reuse.py`)

| Part | Bar | Result | |
|---|---|---|---|
| (a) finite output, peak footprint | ≤ 6 GB | finite; 0.87 GB | Met |
| (b) page faults against T_c + B / R_fault | within 30 % | 6.92 s against 16.07 s predicted (57 % below) | **Not met** |
| (c) read-ahead against T_c + B / R_bulk | within 30 % | 5.17 s against 3.71 s predicted (39 % above) | **Not met** |

- *Measured per token, 14.95 GB read, cold, internal disk:* compute only **0.73 s**; read-ahead **5.17 s**; page faults with eviction **6.92 s**. R_bulk 5.01 GB/s and R_fault 0.97 GB/s. Swap stayed flat at about 2.5 GB. All 1.0262 T parameters mapped in 2.1 s.
- *A claim of mine that this corrects:* from the single-thread probe I told the owner to expect about 19 s per token with page faults against about 2.3 s with bulk reads. Measured, the difference is 6.92 s against 5.17 s. Kernels fault pages in from many threads at once, about 2.4 GB/s, not 0.97.
- *Why (c) missed:* the probe measured a short burst. Diagnostic (`r2d_diag.py`): the same token's reads, cold, with no compute, go 4.95, 5.06, 4.76, 4.14, 3.96, 3.82, 3.52, 3.52, 3.45, 3.22, 3.22, 3.23 GB/s, then 4.96, 5.06, 5.04 after 60 s of rest. **Sustained reads on this disk fall by about a third within about 40 s and recover with rest**, which looks like throttling; temperature was not recorded. The external SSD needs measuring the same way, sustained and not in bursts.
- *Diagnostics, written after the verdict and not judged:*
  - **Where compute goes:** attention 0.23 s, experts 0.35 s, dense layer and head 0.13 s.
  - **Is 0.71 s real?** It looked too fast, so I checked (`r2d_check.py`). One expert's gate and up (29.4 M weights) takes 0.15 ms including reading out the result, so about 200 G weights/s, and the gate's output matches a float64 product to 0.7 %, the size expected from int8 activations. Exact activations run at 10 G weights/s, so about 20 times slower. A token in exact mode would take far longer; R2's bar needs exact mode only at sampled positions.
  - **Nothing managing the page cache:** the plain mapping, with no eviction or read-ahead, takes **10.3–10.8 s per token**, even on repeated tokens, because 15 GB per token does not fit in the free RAM (another process holds about 13.5 GB wired). This is the slowest of the three ways, and it is what R2a and R2c did.
  - **V2-Lite with warm pages:** 4.0–4.4 tokens/s, about 8 G weights/s, slower per weight than K2's mostly 2-bit file because of its Q6_K and Q8_0 kernels.
- *Expert reuse, MEASURED, no bar:* 512 tokens per text; llama.cpp's tokenizer was used because Kansai has no `deepseek-llm` pre-tokenizer.

  | Slots per layer, in tokens' worth of experts | V2-Lite, 64 experts, Wikipedia / Python | Qwen3-30B, 128 experts, Wikipedia / Python |
  |---|---|---|
  | ½ | 3.3 % / 2.8 % | 3.9 % / 4.0 % |
  | 1 | 19.9 % / 15.8 % | 34.9 % / 33.5 % |
  | 2 | 37.4 % / 36.9 % | 60.9 % / 62.2 % |
  | 4 | 59.0 % / 58.5 % | 79.1 % / 81.0 % |
  | 8 | 86.7 % / 87.8 % | 94.8 % / 94.3 % |
  | Overlap with the next token | 28 % / 23 % | 48 % / 46 % |

  The model with more experts reuses them more, so hit rate does not simply fall as experts are added. K2's 384 experts are not measured, and two models cannot give a trend. Half a token's worth of slots is close to useless: the cache must hold at least a whole token's set.
- *What this means for K2, as estimates and not a frozen model:* compute caps it at about 1.4 tokens/s if nothing had to be read. With always-read weights in RAM, 7.79 GB of experts per token at an assumed 3 GB/s sustained gives about 3.3 s per token, or **0.3 tokens/s**; one token's worth of expert cache, at a Qwen3-like 34 % hit rate, gives about 2.4 s, or 0.4 tokens/s, but needs about 15 GB of RAM for weights. So **reading is about 80 % of the time**, and the drive's sustained speed and the RAM available matter more than kernels do.
- *What this shows:* K2's real layout runs token by token at 0.87 GB of footprint, compute is a small part of the cost, and the way pages are managed changes the speed by a factor of two. *What it does not show:* a frozen cost model, K2's real reuse, or anything about the SSD. *Next:* a cache manager with parallel read-ahead, and a retest of the cost model using sustained read speed.

**R2e — A managed weight cache, and the cost model retested with sustained read speed. FROZEN 2026-10-31, before any run** (`python/kansai/llm/stream.py`, `tests/test_stream.py`, `r2e_run.py`)

- *Why:* R2d found reading is about 80 % of K2's time, an unmanaged mapping is the slowest way to read, and burst read speed overstates what a long run gets. `WeightStream` keeps every always-read tensor and each layer's most recently used experts in the page cache, and reads missing experts ahead on 4 threads as soon as the router has picked.
- *Machine:* run with the other large process stopped, which is how R2 is expected to run. If wired memory is above 6 GB at the start, the run stops and is **INVALID**. The same swap and memory-pressure stops as R2d apply.
- *K2 layout:* R2d's filled file with experts 8–15 of each layer filled as well (about 7.8 GB more). Random weights. `WeightStream` with 8 slots per layer. Tokens alternate between experts 0–7 and 8–15 with the router's result replaced, so every expert misses on every token: the worst case for the cache.
  1. **R_sust:** the expert bytes of one token, E, read and evicted 12 times through `WeightStream`'s own read path with no compute. R_sust is the mean of the last 4.
  2. **T_c:** always-read tensors warmed, then 6 tokens, each token's time minus its reads and evictions. Median.
  3. **S:** the next 12 tokens, full time. Median.
  4. **U:** the cache detached, the same alternation on the plain mapping, 4 tokens. Median of the last 3.
- *V2-Lite, real weights and real router:* `WeightStream` with 12 slots per layer (2 tokens' worth).
  1. **Output:** 32 tokens with and without the cache, logits compared byte for byte.
  2. **Calibration:** 128 tokens of the Wikipedia text from R2d, cold apart from the warmed always-read tensors. T_c,lite is the mean of each token's time minus reads and evictions, h is the hit rate, and E_lite the expert bytes one token needs.
  3. **Held out:** 128 tokens of the Python text from R2d, cold in the same way. Mean full time per token.
- *Bar. All must hold to PASS:*
  - (a) V2-Lite's logits are byte-identical with and without the cache.
  - (b) K2 layout: S within 30 % of T_c + E / R_sust.
  - (c) V2-Lite, held out: within 30 % of T_c,lite + E_lite × (1 − h) / R_sust. R_sust is K2's, from the same disk.
  - (d) U / S ≥ 1.5.
  - (e) Finite output and peak `phys_footprint` ≤ 6 GB.
- *Reported, not judged:* residency of the always-read tensors, the read speed with 1 and 8 threads, and always-read bytes against free RAM.
- *Cost model frozen for R2 if (b) and (c) pass:* seconds per token = T_c + E × (1 − h) / R_sust, with R_sust measured on the SSD by this same procedure, and h measured during R2's first tokens and reported beside the prediction.
- *Limits:* the K2 run uses random weights and forced experts, and the internal disk. Hit rates on K2's real router stay unknown until R2. A PASS says the cost arithmetic holds on this disk, not how fast K2 will be on the SSD.

*Result 2026-10-31: **FAIL** on (c) alone, by 2 points.* (`results/r2e/r2e.json`, `run_r2e.sh`)

| Check | Bar | Measured | Met |
|---|---|---|---|
| (a) V2-Lite logits with and without the cache, 32 tokens | byte-identical | byte-identical | yes |
| (b) K2 layout, S against T_c + E / R_sust | within 30 % | 2.98 s against 2.90 s (+2.7 %) | yes |
| (c) V2-Lite held out, against T_c,lite + E_lite × (1 − h) / R_sust | within 30 % | 0.320 s against 0.242 s (+32.1 %) | **no** |
| (d) U / S | ≥ 1.5 | 5.57 s / 2.98 s = 1.87 | yes |
| (e) Finite output, peak footprint | ≤ 6 GB | finite, 0.91 GB | yes |

Since (c) failed, the cost model is **not frozen for R2**. Reported, not judged: R_sust 4.32 GB/s, with odd and even passes steady at 3.6 and 5.0 GB/s (experts 0–7 and 8–15 of the same file), and no decline over the 12 passes, unlike R2d's fall from 5.0 to 3.2 GB/s. The cause of neither was traced. Always-read residency stayed 1.000. Read threads: 1 gave 3.6–4.1 GB/s, 8 gave 3.6–3.8 GB/s, against 3.6–5.0 GB/s at 4. V2-Lite's hit rate was 40.4 % on the calibration text and 41.7 % held out, so the miss is not in h. Its reads took 0.225 s per token, an effective 3.2 GB/s against the 4.32 GB/s the bar told the formula to use. K2's read speed did not carry over to another file.

**R2f — The 2 TB SSD measured, and the cost model retried with the read speed of the file itself. FROZEN 2026-10-31, before any run** (`experiments/protocol/r2f_run.py`)

- *Why:* R2e's arithmetic missed only because one file's read speed was used for another. The drive arrived: a SanDisk Portable SSD, 2 TB, exFAT as sold, connected at 10 Gb/s, so about 1.25 GB/s at the very most before overhead.
- *Machine:* the other large process stopped; R2e's wired-memory, swap and pressure stops apply. If evicted pages stay resident (over 5 %), or any read pass beats 1.25 GB/s, eviction is not working and the run stops as **INVALID**.
- *Drive, MEASURED, no bar:* all through `MappedFile.prefetch` and `evict` on one 64 GB file of random bytes.
  1. Write speed over those 64 GB, in 8 MiB writes that skip the page cache, every 4 GB.
  2. 1,440 ranges totalling 7.79 GB, K2's per-token expert read, 12 alternating passes at 4 threads. R_sust is the mean of the last 4. Then 1 and 8 threads.
  3. Passes over different ranges for 5 minutes, then 60 s of rest and 3 more passes, to see any throttling.
- *V2-Lite:* the same GGUF copied to the SSD. `WeightStream` with 12 slots per layer.
  1. **R_file:** experts 0–5 and 6–11 alternately, read layer by layer as the cache does it, 12 passes, mean of the last 4.
  2. **Calibration:** 128 Wikipedia tokens from cold, giving T_c,lite and h, as R2e.
  3. **Held out:** 128 Python tokens from cold, mean full time.
- *Bar. All must hold to PASS:*
  - (a) The copy's SHA-256 matches the original.
  - (b) Held out, within 30 % of T_c,lite + E_lite × (1 − h) / R_file.
  - (c) Logits byte-identical with and without the cache, 32 tokens, read from the SSD.
  - (d) Peak `phys_footprint` ≤ 6 GB.
- *Reported, not judged:* the same V2-Lite calculation on the internal disk's copy, with its own R_file. That text's result was already seen in R2e, so it can't count.
- *Cost model frozen for R2 if R2f passes:* seconds per token = T_c + E × (1 − h) / R, with R measured on K2's own file by the layer-by-layer path. h is measured during R2's first tokens.
- *Limits:* exFAT as sold. V2-Lite is 14 GB, so nothing here shows what a 382 GB file does on this drive, and K2's hit rate stays unknown until R2.

*Run 2026-10-31: **INVALID**, stopped by the drive. No verdict, and nothing measured counts.* Copying V2-Lite took about 9 minutes, 0.03 GB/s, and the SHA-256 check then failed with an I/O error. Reading the copy back failed at its first byte after 25 s. The kernel log shows the drive's USB connection resetting: 15 times between plugging it in and the run, before any load, then 21–46 times a minute for the whole copy, with 2 I/O errors at the end, and 72 more in the 3 minutes after. The same cable at 10 Gb/s reset on both a back and a front port (75 resets over a 4 GB write at 33 MB/s, and on the front port 46 in a minute with no load, 2 I/O errors, and the volume failing to mount). A second cable linked at only 480 Mb/s showed no resets, and 32 samples of the earlier copy, 2.15 GB, read back identical to the original at 35 MB/s, so the data written survived. The port is ruled out; the fault is that cable or the drive at 10 Gb/s, not yet told apart. R2f is rerun unchanged once the connection holds at 10 Gb/s.

*Connection, 2026-11-02, not an R2f result.* The failing connection was the cable from the drive's box plus a converter to USB-C; a later run on it fell to 2 MB/s, about 45 resets a minute and 1 I/O error a minute. On a new USB-C to USB-C cable rated 10 Gb/s, on a back port, the drive links at 10 Gb/s and a 4 GB write finished in about 6 s with no resets or I/O errors in the 10 minutes around it. That points away from the drive, though R2f's 64 GB write is the harder test, and it doesn't tell the converter from the box cable. The 641 MB/s average is only a rough figure, since single 0.5 GB readings of 1,345 and 1,468 MB/s beat the link's limit, so writes that skip the page cache may be buffered on exFAT.

*Rerun 2026-11-02, unchanged, on the new cable: **PASS**, all four.* (a) SHA-256 matches. (b) V2-Lite held out on the SSD 1.259 s per token against 1.255 s predicted (+0.3 %), with R_file 0.614 GB/s, T_c 0.075 s, h 0.404 (0.417 held out), E 1.22 GB. (c) Logits byte-identical over 32 tokens. (d) Peak footprint 0.59 GB. Stops: wired 2.6 GB at the start, 0.003 of pages resident after eviction, no pass above 1.25 GB/s, no USB resets or I/O errors during the run. **The cost model is therefore frozen for R2: seconds per token = T_c + E × (1 − h) / R,** with R measured on K2's own file layer by layer.

- *Drive, MEASURED:* writes 0.36 GB/s for the first 4 GB, then 0.21–0.23 GB/s to 60 GB, flat; the 14 GB copy 0.32 GB/s. R_sust 0.702 GB/s at 4 threads; 0.645 at 1 and 0.703 at 8. Over 5 minutes, 32 passes: 0.70 GB/s or 0.87–0.90 GB/s, 9 and 23 of them, mean 0.84, the faster level appearing after about a minute. After 60 s of rest: 0.60, 0.79, 0.61 GB/s. No throttling was seen, the opposite of the internal disk. The two read levels are unexplained.
- *Reported, not judged:* the internal disk's copy, R_file 3.41 GB/s, 0.318 s against 0.286 s predicted (+11.4 %), 5.6× the SSD's read speed and about 4× faster per token.
- *Not shown:* the earlier 4 GB probe's 641 MB/s was buffered; the 0.22 GB/s here is the number to plan with, though these writes may be partly buffered too. V2-Lite is 14 GB, so a 382 GB file on this drive, and K2's hit rate, remain unmeasured until R2.

**R1a — Out-of-core training is exact, on a small model. FROZEN 2026-10-31, before any run** (`python/kansai/outofcore.py`, `tests/test_outofcore.py`, `experiments/protocol/r1a_run.py`)

- *Why:* R1 itself needs the SSD and 10 steps' worth of repeated writes across a 48 GB file. Its exactness part doesn't need either, so it comes first, on the internal disk. `OutOfCoreAdam` keeps weights, m and v in one file with the page cache bypassed, runs forward with no graph keeping only each layer's output, then walks back a layer at a time, recomputing with a graph, updating and writing back. One thread reads a layer ahead and one writes a layer behind.
- *Model:* 32 `TransformerBlock`s (d 384, 8 heads, feed-forward 1,536), token and position embeddings first, layer norm and head last. 512 tokens of vocabulary, about 57 M parameters, about 0.7 GB of weights, m and v. Batches of 8 sequences of 256 random tokens, 2,048 tokens a step, R3's size. Adam, learning rate 1e-3, 10 steps. Run beside the other large process, in separate processes per mode.
- *Runs:* in RAM with `optim.Adam`; streamed with overlap; streamed with every read and write in line. Each compares the loss and every layer's weights, m and v after every step, by hash. The in-RAM and overlapped runs are repeated with no hashing to read their peak `phys_footprint`.
- *Bar. All must hold to PASS:*
  - (a) Loss, weights, m and v bit-identical to the in-RAM run after each of the 10 steps, in both streamed modes.
  - (b) Streamed peak footprint ≤ 50 % of the in-RAM run's.
  - (c) I/O stall (time the compute thread waits for reads and writes, as a share of the step), median of the last 8 steps, with overlap ≤ 50 % of the same in line.
- *Reported, not judged:* step times, the stall against R1's 10 % bar, the fall in the loss.
- *Limits:* memory is measured, not enforced, because macOS has no working per-process cap. The model's state fits in RAM, so this doesn't test R1's ≥ 2× RAM case. It's the internal disk, so stall says nothing about the external drive. No crash recovery, shared weights or dropout. A PASS removes R1's exactness risk only.

*Result 2026-10-31: **PASS**.* (`results/r1a/r1a.json`)

| Check | Bar | Measured | Met |
|---|---|---|---|
| (a) Loss, weights, m, v against the in-RAM run, each of 10 steps | bit-identical | bit-identical, both streamed modes | yes |
| (b) Streamed peak footprint against the in-RAM run's | ≤ 50 % | 0.64 GB against 8.21 GB (7.8 %) | yes |
| (c) I/O stall with overlap against in line | ≤ 50 % | 1.1 % against 44 % of the step | yes |

Reported, not judged: 0.69 GB of weights, m and v, and the loss fell from 6.69 to 6.31. Streamed steps took a median of 1.29 s with overlap and 1.97 s in line. Three cautions. The in-RAM run's 4.13 s is not a fair baseline: its 8.21 GB is mostly the graph of all 34 layers, it ran into swap beside the other large process (2.2–15 s a step), and that peak broke this project's 6 GB limit for experiments; swap peaked around 5.4 GB. (b) passes because of that graph as well: the streamed peak is still 94 % of the model's state, since this model is too small for streaming to save much on the state itself. And 1.1 % stall was on the internal disk with reads far faster than the compute needs; the external drive, at 1 GB/s at best, is a different balance. R1's own 10 % bar remains untested.

**W1 — Does hyperzip make K2's weights arrive faster over the SSD? FROZEN 2026-11-03, before any run** (`experiments/protocol/w1_run.py`)

- *Why:* reading experts is the largest cost of running K2 from this drive, at 7.79 GB per token and R_file 0.614 GB/s (R2f). If the weights compress losslessly and decode quickly, the same drive delivers them faster.
- *Sample:* 256 chunks of 1 MiB of whole Q2_K blocks, evenly spaced through the expert tensors of K2-Instruct UD-Q2_K_XL's first file.
- *Arms:* hyperzip's codecs, zlib level 9 and xz preset 6, each on independent chunks, whole and split by block field (scales, codes, d, dmin). r is compressed size over raw size. D is decode speed on 4 threads.
- *Bar:* delivered speed 1 / (r / R + 1 / D), with R = 0.614 GB/s, is at least 1.25 × R for at least one arm. Otherwise **FAIL**.
- *Reported, not judged:* each field's order-0 byte entropy, which bounds what a fast codec could do on bytes taken independently.
- *Limits:* one file's sample, with the decode threads' cost to compute not counted, and R taken from V2-Lite's file because K2's isn't measured. A 1.25× pass would be an upper estimate.

*Run 2026-11-03: **FAIL.** Compression slows delivery.* The best arm, zlib split by field, gives r 0.946, decode 1.90 GB/s, delivered 0.484 GB/s, 0.79× raw. Zlib whole: r 0.979, 0.78×. Xz: r 0.946–0.983, decode 0.12 GB/s, 0.16×. Reported: order-0 entropy per byte is scales 0.840, codes 0.973, d 0.723, dmin 0.731, overall 0.936, so even infinitely fast order-0 coding would reach only 1.07×, and xz's context modelling didn't beat that bound. Two-bit codes are nearly random, as expected of data already quantized hard. Lossless compression of quantized weights is closed as a speed-up on this drive; K2's expert tensors in this file also include 6 of type 12 and 1 of type 11, which weren't sampled.

*Note for R2, 2026-11-03, a finding from reading K2's published code, not yet a result.* Moonshot's `config.json` sets YaRN's `beta_fast` and `beta_slow` to 1.0. K2's GGUF records neither, and Kansai falls back to 32.0 and 1.0, which I believe is llama.cpp's default too (from memory, not checked here). That gives correction ranges of 19–20 in the published config against 8–20, so 11 of the 32 rotary frequencies differ, and the output differs at every position after the first. **Added to R2 before it runs, reported, not judged:** cross-entropy on held-out text under both settings. The bar's llama.cpp and float64 comparisons keep the file's default. Router, shared experts, expert scale, attention's score scale and layer order, as read, agree with Kansai, except that the router's denominator adds 1e-20 where Kansai uses llama.cpp's clamp, which matters only if the picked scores sum below 6e-5. Published code has no training path: `MoEGate` asserts `not self.training` for K2's `noaux_tc` setting.

*R2's procedure, frozen 2026-11-03 before R2 runs* (`experiments/protocol/run_r2.sh`, `r2_run.py`, `r2_exact.py`, `r2_float64.py`; *edited 2026-11-07, after R2 and before publication: `run_r2.sh` reads the launch-agent labels it pauses from a local file, `~/.kansai/pause_agents`, instead of naming the owner's private services in the script. It pauses and restores the same three services as before, and nothing else changed*). The bar is the one above as amended by R2a and R2c: **judged** are mean KL from llama.cpp < 0.01; at sampled positions against a float64 model, mean KL < 0.01 and the same top token at ≥ 95 % in normal mode, and mean KL < 0.001 in exact mode; and decode speed within 30 % of the frozen cost model. **Reported** are greedy agreement, cross-entropy under both YaRN settings, footprint, hit rates and llama.cpp's speed. What wasn't yet fixed, fixed now:
- *File:* K2-Instruct UD-Q2_K_XL, all 8 shards on the SSD (SHA-256 checked at download). The other large process is paused for the whole run with the user's go-ahead, and restored when the run ends for any reason.
- *Stops:* the run stops (no verdict) if the kernel logged a USB reset in the 10 minutes before it starts, or if swap passes 10 GB or memory pressure turns critical at any step. A stopped step reruns unchanged.
- *1. R:* R2f's layer-by-layer read speed on K2's own file: two sets of 8 experts per MoE layer (a token's worth), read and evicted in turn, 12 passes, R the mean of the last 4. E is those 8 experts' bytes summed over the MoE layers.
- *2. llama.cpp:* its server on the CPU (`--device none`), R2a's 3 prompts, 64 greedy tokens each, top 50 log-probabilities. It also tokenizes the held-out text for step 5, since Kansai lacks K2's tokenizer.
- *3. Kansai, normal mode:* `WeightStream` with 8 experts kept per layer, every expert evicted first and the always-read tensors warmed, then the 3 prompts in order with llama.cpp's tokens fed back. KL from llama.cpp over all 3 × 64 positions. **Prompt 0's 63 decode steps calibrate:** T_c is their mean of time less reads and evictions, h their hit rate. **Prompts 1 and 2's 126 decode steps are judged:** their mean time per token against T_c + E × (1 − h) / R. Then exact mode for each prompt as far as step 4 goes.
- *4. Float64, sampled positions:* the first 16 positions of each prompt (the prompt's last token and the first 15 generated), 48 in all, from `tests/_k2_fixture.py`'s plain graph with its file-default YaRN betas. Routed experts are decoded on 6 processes; the sums run in the same order as on one, and a dry run gave bit-identical results both ways. Every position of a prompt would mean decoding about 300 experts per layer at 0.54 s each, about 8 hours.
- *5. YaRN, reported:* cross-entropy of the first 512 tokens of R2d's held-out Wikipedia text (`wiki.txt`, WikiText-103), normal mode, under the file's betas (32, 1) and the published config's (1, 1).
- *Dry run, not a result:* the whole chain ran on GLM-4.7-Flash at 2 prompts × 4 tokens while MX1 trained, to check the plumbing. Checking the chain found three bugs before any K2 run: the float64 pool's processes re-ran the script; in zsh, `log` is a built-in, so the USB-reset check read nothing; and with `/usr/bin/log` it matched the `log` command's own line. Its numbers say nothing about K2.
- *Expected cost:* roughly 4–5 hours, mostly llama.cpp's reference and the float64 decode.
- *Run 1, 2026-11-04 01:24–01:43: **stopped**, no verdict.* Step 1 measured K2's own file on the SSD: **R = 0.627 GB/s**, and **E = 7.79 GB** of experts per token, so a token with no cache hits needs about 12.4 s of reading. Step 2, llama.cpp's reference, never generated a token. Its loader *repacks* weights into its own CPU layout, which copies them into ordinary memory: it projected 331,875 MiB of host memory on this 24 GB Mac. Swap reached 27 GB and memory pressure turned critical, so the frozen stop rule ended the run. The other large process was paused and came back as planned. This never showed on the 12–16 GB files of R2a–R2g, which fit when copied.
- *Amended 2026-11-04 01:45, before any rerun:* llama.cpp's server also gets `--no-repack` (read the mapped file in place, with llama.cpp's standard kernels) and `--cache-ram 0` (no prompt cache, which may hold up to 8 GB). Nothing else changes: the bars, the steps, the prompts and the stop rules. llama.cpp's numbers may move slightly, since its kernels differ with and without repacking, so the R2a–R2g reference runs aren't exactly this one.
  - *Known risk:* swap starts the run at about 6.7 GB, which leaves about 3 GB under the 10 GB stop rule.
- *Run 2, 2026-11-04 10:27–13:32, as amended, the other large process paused with the owner's go-ahead: **FAIL**, on decode speed alone.* Step 1 was kept from run 1. Swap was 6.3 GB at the start and peaked below the stop rule. Results in `results/r2/` (`r2.json` holds the verdict).

  | Bar | Measured | Met |
  |---|---|---|
  | (a) Mean KL from llama.cpp, normal mode, 3 × 64 positions | 0.00131 (prompts 0.00107, 0.00072, 0.00215) | yes |
  | (b) Normal mode against float64, 48 positions: mean KL; same top token | 0.00163; 100 % | yes |
  | (c) Exact mode against float64: mean KL | 3.2e-12 | yes |
  | (d) Prompts 1–2's decode time against T_c + E × (1 − h) / R, within 30 % | 12.86 s against 9.36 s predicted: **37.4 % slower** | **no** |

  - *Calibration (prompt 0):* T_c 1.36 s, hit rate 0.357, 9.90 s a token. *Judged (prompts 1–2):* 13.49 and 12.23 s a token, hit rate 0.323. Time spent reading was close to the model at the judged hit rate (8.81 s against 8.41 s). The miss is in the rest of the step, which rose from 1.36 s to 3.2–3.8 s a token in irregular spikes of up to 13 s. The cause is untested. Two candidates: the always-read tensors (8.5 GB) and 8 experts per layer (7.8 GB) don't both fit beside everything else in 24 GB, so the OS drops pages that then fault back in from the drive; and the system log shows Spotlight indexing the drive and Time Machine running during those minutes.
  - *Reported:* llama.cpp's own speed, 0.077–0.081 tokens/s (13.0 s a token on prompt 0), so Kansai's 0.078 tokens/s on the judged prompts is about the same. llama.cpp's KL to float64 is 0.00162, the same as Kansai's normal mode. Greedy agreement with llama.cpp: normal mode 0 of 3 (it first differs at positions 3, 32 and 24); exact mode 2 of 3 over its 16 positions. Peak footprint 1.04 GiB. Each MoE layer touched 261–322 of its 384 experts over the run. Cross-entropy on 512 tokens of held-out Wikipedia: **0.8838** with the file's YaRN betas (32, 1) and **0.8807** with the published config's (1, 1), so the published setting is 0.35 % better.
  - *What it shows:* Kansai runs Kimi K2's 1.026 T parameters on this 24 GB laptop from the SSD and agrees with both llama.cpp and a float64 model within the frozen bars, at about 0.08 tokens/s. The cost model's read term held; its compute term didn't, in this run. So R2's bar as frozen isn't met, and the run doesn't support the claim the bar was written for.

**R2h — Where a K2 token's time goes in Kansai, and what each speed-up could buy. A diagnostic, not a result; written 2026-11-04 before it runs** (`experiments/protocol/r2h_probe.py`)

- *Why:* R2 failed on speed, and the owner asked to make Kansai faster. The settings for a judged before-and-after test (R2i) come from these measurements, so they're written down first. Nothing here is judged.
- *Code under test:* `WeightStream` gains four options that change when weights are read, never the output (`tests/test_stream_overlap.py`: every combination decodes bit-identically to no stream, in both activation modes). `pin()` locks the always-read tensors in RAM. `overlap` hands a layer's reads back unfinished, so the shared expert and the resident experts run while they land; expert outputs are still summed in the router's order. `ahead` applies the next layer's router to this layer's input and reads the experts it names behind this layer's reads; the next layer cancels what hasn't started and drops what it doesn't use. `piece` splits reads into smaller pieces.
- *io:* cold reads of 8 fresh experts per MoE layer (a token's worth), 3 passes per setting: 4, 8 or 16 threads; whole ranges or 2 MiB pieces; a wait after each layer, as decoding does, or none (one token's reads all at once, the ceiling if every layer's experts were known in advance). Run with the other large process up, since it holds almost nothing in memory.
- *trace:* R2's step 3 again in normal mode with a cache of 8 (3 prompts × 64 tokens, llama.cpp's tokens fed back), with the other large process paused. It records every layer's picks, the next layer's router applied to this layer's input, and each token's time, reads, hits and major page faults.
- *sim:* replays the picks offline: LRU at 8–24 slots, LFU, hot experts on the internal disk (chosen from the other prompts, judged on the held-out one), and how many of the read-ahead guesses are right. It projects seconds per token from T_c and the io speeds. The replay at the trace's own size must equal the trace's measured hit rate, or sim is wrong.
- *Limits:* 189 decode tokens over 3 prompts; one drive; the trace's timings are one run's.
- *io, 2026-11-04 13:36–13:44, the other large process up:* **the drive is the limit.** All 12 settings read 0.611–0.637 GB/s, each one's 3 passes within 0.01 GB/s of one another (`results/r2h/io.json`). Today's setting (4 threads, whole ranges, a wait after each layer) gave 0.621. The best, 8 threads in 2 MiB pieces with no wait, gave 0.637, only 2.6 % more. Waiting after each layer costs nothing measurable. So the read term can only shrink through fewer bytes per token, from more hits or from a faster disk, not through reading differently.
- *trace, 2026-11-04 14:04–14:42, the other large process paused with the owner's go-ahead* (`results/r2h/trace.json`): **9.90, 10.96 and 10.25 s a token** (mean 10.37 over 189 tokens), hit rate 0.357, 0.297 and 0.349. Prompt 0 repeats R2's run 2 to the hundredth (9.90 s, the rest of the step 1.35 s against 1.36). Prompts 1 and 2 didn't: the rest of the step stayed at 1.60–1.63 s, against R2's 3.2–3.8 s. So most of what made R2 miss its speed bar didn't come back in this run. That points to something outside Kansai's code, which I haven't identified: Spotlight and Time Machine were active then, and llama.cpp had just mapped the whole file. Major page faults: 24,600–34,100 a token, without pinning. Each prompt's first token takes 16–20 s outside reading, as in R2.
- *sim* (`results/r2h/sim.json`): replaying the trace at 8 slots gives its measured hit rate exactly (0.334), so the replay is right.
  - *Cache size:* LRU at 10, 12, 16 and 24 slots would hit 0.355, 0.380, 0.424 and 0.486. LFU at 12 would hit 0.401. But 8 slots already fill RAM beside the 8.5 GB of always-read tensors. At 8 slots there is no choice to make, since a token needs all 8, so policy doesn't matter.
  - *Internal disk:* the 10, 20 or 30 GB of most-used experts (chosen from the other prompts) would serve only 5.1 %, 8.7 % and 11.9 % of the bytes read. Expert use is too even for a hot set to pay, so this is dropped.
  - *Read-ahead:* the next layer's router on this layer's input names **77.3 %** of the next layer's 8 experts on average.
  - *Projection at 8 slots:* reading alone is 8.37 s a token at today's 0.621 GB/s. If reads run during all of the compute, a token costs max(T_c, reads) ≈ 8.2 s at the best io setting, against 10.37 measured. The guesses that are wrong and already being read cost extra bandwidth, which the projection doesn't count.

**R2i — Do pinning, overlap and read-ahead make K2 decode faster on this laptop, with the same output? FROZEN 2026-11-04 14:43, after R2h's io, trace and sim, before either arm runs (the before arm started at 14:44:53)** (`experiments/protocol/r2i_run.py`)

- *Why:* the owner asked to make Kansai faster. R2h shows the drive is saturated and the cache can't grow, so what's left is to keep the drive reading while the CPU computes (read-ahead, overlap) and to stop the OS dropping the always-read tensors (pinning).
- *Arms,* each from cold, 8 slots, normal mode, R2's 3 prompts × 64 tokens with llama.cpp's tokens fed back, the other large process paused, run one after the other in the same window, *before* first:
  - *before:* `WeightStream` as in R2 (4 threads, whole ranges, no overlap, read-ahead or pinning).
  - *after:* `pin()`, `overlap`, `ahead`, 8 threads, 2 MiB pieces (R2h's best io setting).
- *Bar. Both must hold to PASS:*
  - (a) after's logits bit-identical to before's at all 192 positions.
  - (b) after's mean time per decode token, over all 189, at most before's / **1.10**.
- *Reported, not judged:* before's logits against R2's run 2 (the same code path and kernels, so expected identical); per-prompt times; hit rates; time waited on reads; major faults; guesses used and wasted; peak footprint.
- *Expected:* about 1.1–1.2×, from the projection above, less what wrong guesses cost.
- *Limits:* one run per arm, in a fixed order; one drive and one machine. 1.10× is a modest bar, set at what R2h projects rather than at what would make K2 usable: 0.08 tokens/s stays a demonstration either way.

*R2i run, 2026-11-04 14:44–16:00, the other large process paused with the owner's go-ahead: **FAIL**.* Results in `results/r2i/`.

| Bar | Measured | Met |
|---|---|---|
| (a) after's logits against before's, 192 positions | bit-identical; both arms are also bit-identical to R2's run 2 | yes |
| (b) after's mean time per decode token ≤ before's / 1.10 | 10.43 s against 10.50 s: **1.007×** | **no** |

- *Per prompt:* before 10.07, 10.99 and 10.44 s a token; after 9.97, 11.14 and 10.19.
- *Where the time went,* per token, before against after:
  - Waiting on reads: 8.63 s against 4.57 s.
  - The rest of the step: 1.66 s against 5.65 s.
  - Experts read on demand: 319.6 against 92.8. In the after arm, 226.8 guesses were used and 93.7 dropped.
  - Major faults: 34,800 against 30,300. Peak footprint 1.12 GiB both.
  - Pinning locked 7.16 GB (my 8.5 GB estimate in R2h was high).
- *Reported:* the prompts themselves ran 15–19 % faster after (67, 98 and 74 s against 79, 116 and 90), where a layer has many experts to compute while reads land.
- *What it shows:* read-ahead moved half of the waiting off the demand path, and the time came back elsewhere in the step. The drive was already busy almost the whole token, so a read started earlier doesn't finish sooner. The 94 dropped guesses a token, up to 1.5 GB if read whole, take bandwidth the right reads needed. Why the time reappears outside the measured waits is untested. Candidates: guesses still in flight when the next layer needs the drive; the cost of about ten times more read requests on 8 threads, each needing Python's lock to finish; page-cache pressure with 7.16 GB locked. Two arms can't separate these.
- *So, on this laptop and drive:* K2's decode is at the drive's limit, about 5.2 GB of experts per token at 0.62 GB/s. Code that changes when reads happen can't move that. What could: fewer bytes a token (R2h's sim: 12 slots with LFU, 0.401 hits, about 10 % fewer bytes, if the RAM holds with the other large process paused), or a faster drive or more RAM. The new options stay off by default, so nothing that ran before changes.

**PX1 — Does computing half of K2's experts in a second process keep every bit of the output? FROZEN 2026-11-04 16:28, before it runs** (`python/kansai/llm/pool.py`, `tests/test_pool.py`, `experiments/protocol/px1_run.py`)

- *Why:* R2i shows one drive caps K2 at about 10 s a token. Several machines, each streaming its share of the experts from its own drive, would add their read speeds and their caches. Kansai's case for doing it is that the output wouldn't change. A remote expert gets the same input rows and computes the same products, and the layer still sums every expert's output in the router's order. `tests/test_pool.py` shows that on the tiny K2 fixture: two servers, a third of the experts each, prompts and decoding, both activation modes. PX1 asks it of the real 1 T model before any second machine is involved.
- *Setup:* one client and one `python -m kansai.llm.pool serve` process on this Mac, over 127.0.0.1. Odd-numbered experts are computed by the server, even ones by the client. Each keeps 4 experts per layer of its own half, 8 in all, as one process did in R2. Both start cold. R2's 3 prompts × 64 tokens in normal mode, llama.cpp's tokens fed back, with the other large process paused with the owner's go-ahead. Only numbers cross the socket: the layer, the activation mode, the layer's input and the rows per expert out, and the experts' output rows back.
- *Bar:* the logits at all 192 positions are **bit-identical** to R2's run 2 (`~/KansaiData/r2/logits/kansai_int8_*.npy`). Otherwise **FAIL**.
- *Reported, not judged:* seconds per token against R2i's before arm (10.50 s, a different window), bytes on the socket and requests per token, the client's hit rate, peak footprint.
- *Limits:* one Mac and one drive, so this says nothing about speed: both processes read from the same SSD and should be no faster than one. Machines with different chips are untested; across Macs the bits hold only if their kernels agree (VC1 bar B). No authentication or encryption yet: the server listens on 127.0.0.1 only, and `kansai.net`'s TLS and invites would carry it between machines. A server sees the hidden states of every token it serves, which reveal the text, so pooling is only for machines the owner trusts.

*PX1 run, 2026-11-04 16:47–18:02, inside the owner's 72-hour pause of the other large process: **PASS**.* All 192 positions are bit-identical to R2's run 2, with every odd-numbered expert computed in the second process (`results/px1/px1.json`).
- *Reported:* **22.13 s a token**, more than twice the single process's 10.50 s in R2i. The prompts took the same time as one process: 78.9, 115.3 and 90.1 s against 79.3, 116.2 and 90.4. Each token sent 60 requests and 8.7 MB over the socket. The client's hit rate was 0.340 (155 misses a token, half of one process's), and it waited 6.5 s a token on its own reads. The rest, about 15.6 s, went to waiting for the server and to computing.
- *Not yet explained:* sampling both processes during prompt 1 found both mostly inside the K-quant matrix-vector kernel, with the client at about 31,000 page faults a second and the drive doing small reads (about 200 KB each). So pages the kernels need aren't resident when they run, which a single process with 8 slots doesn't show. Untested causes: the smaller per-process caches (4 slots each), or the two processes' evictions interfering through the shared page cache. A diagnostic follows.
- *Diagnostic, 18:04–18:47, not a result* (prompt 0, 16 decode tokens from cold, `scratchpad/pool_diag.py`; seconds a token and the client's major page faults a token):

  | Setup | s/token | Major faults |
  |---|---|---|
  | one process, 8 slots | 10.92 | 49,000 |
  | one process, 4 slots | 10.15 | 22,000 |
  | one process beside a process that only maps the 8 shards | 11.39 | 59,000 |
  | pooled, server attached but given no experts | 14.00 | 150,000 |
  | pooled, 4 slots each | 18.42 | 290,000 |
  | pooled, 8 slots each | 22.71 | 473,000 |
  | pooled, the server with no WeightStream (never evicts) | 23.27 | 473,000 |

  - What is ruled out: neither the cache size, nor merely mapping the file twice, nor the server's evictions explains it.
  - With a second Kansai process serving experts, the client re-reads from disk about as many pages a token as it touches (473,000 × 16 KB ≈ 7.7 GB), though about two thirds of memory was free.
  - The mechanism isn't found. It is most likely an effect of two processes sharing one page cache on one machine, which machines pooled over a network wouldn't share, but that is untested.

**R2j — Does a 12-slot least-used-first cache make K2 decode at least 1.05× faster, with the same output? FROZEN 2026-11-04 18:48, before either arm runs** (`experiments/protocol/r2i_run.py --policy lfu`, `WeightStream(policy="lfu")`, `tests/test_stream_overlap.py`)

- *Why:* R2h shows the drive is the limit, so only fewer bytes a token can help. R2h's replay of the trace gives LFU at 12 slots 0.401 hits against LRU at 8 slots' 0.334: 4.67 GB a token against 5.20, about 10 % less. 12 slots (11.7 GB of experts beside 7.2 GB of always-read tensors) fit only with the other large process paused, as it is for the owner's 72 hours.
- *Arms,* each from cold, normal mode, R2's 3 prompts × 64 tokens with llama.cpp's tokens fed back, run one after the other in the same window, *before* first:
  - *before:* R2's settings, 8 slots, LRU.
  - *after:* 12 slots, LFU (`policy="lfu"`: the least needed so far goes first, ties to the least recent), with `overlap`, which made R2i's prompts 15–19 % faster and costs decoding nothing.
- *Bar. Both must hold to PASS:* (a) after's logits bit-identical to before's at all 192 positions; (b) after's mean time per decode token, over all 189, at most before's / **1.05**.
- *Expected:* about 1.09× from the replay (9.05 s against 9.90 s, by T_c + bytes / R).
- *Reported, not judged:* hit rates against the replay's, prompt times, major faults, peak footprint, swap. Before's logits against R2's run 2.
- *Limits:* one run per arm in a fixed order; 189 tokens over 3 prompts. LFU's counts come from these prompts as they run, so its gain on other text is untested. The stop rule is R2's: swap over 10 GB or critical memory pressure.

*R2j run, 2026-11-04 18:48–20:18, inside the owner's 72-hour pause: **FAIL**.* Results in `results/r2j/`.

| Bar | Measured | Met |
|---|---|---|
| (a) after's logits against before's, 192 positions | bit-identical; both also equal R2's run 2 | yes |
| (b) after's mean time per decode token ≤ before's / 1.05 | 13.52 s against 11.50 s: **0.85×, slower** | **no** |

- *The replay was right about hits:* 0.401 for LFU at 12 slots, exactly R2h's projection, against 0.334 at 8 slots. The time waited on reads fell from 8.64 to 1.98 s a token.
- *But the pages didn't stay:* major faults rose from 66,000 to 171,000 a token. So expert pages the cache counted as held had been dropped by macOS and were read back in small pieces during the computation. That happened although `memory_pressure` reported 69 % free, with about 19 GB of the file managed (7.2 GB always-read plus 11.7 GB of experts).
- *Prompts took the same time in both arms* (79, 116 and 91 s), so `overlap` alone doesn't explain R2i's faster prompts.
- *Before ran slower than R2i's before arm* (11.50 against 10.50 s) with more faults (66,000 against 34,800), in a later window of the same day.
- *What it shows:* on this Mac, the page cache doesn't reliably hold much more of the file than one process's 8 slots plus the always-read tensors. PX1's slowdown, with a second process's cache on top, fits the same limit. A larger cache would have to live in memory the OS can't drop: locked pages or Kansai's own buffers, within the 19.6 GB wiring limit. That is untested, and at 12 slots the projected gain is about 10 %.

**Q1 — Does Kansai's quantizer give the same bytes on any machine, and the same bytes as llama.cpp's reference? FROZEN 2026-11-04 21:57, before the whole-model runs and before any comparison with llama.cpp's output** (`backend/cpu/src/KQuantize.cpp`, `core.kquant_quantize`, `experiments/protocol/q1/q1_harness.cpp`, `experiments/protocol/q1_compare.py`)

- *Why:* a quantized model file is only checkable if anyone can make it again from its source. ggufpacker's author reports that llama.cpp's quantizer gives different bytes on different platforms, because the compiler fuses a × b + c into one rounding where the CPU has fused multiply-add. Kansai's quantizer is ggml's reference algorithm (the one llama-quantize uses with no importance matrix) ported with every operation rounded on its own (`-ffp-contract=off`, software float16 conversion). If that holds, a hub could ship one float model and a recipe, and anyone could rebuild the exact quantized file and check its hash.
- *Already seen, development checks and not a result:* on 3 real tensors (Qwen3-30B-A3B's `blk.0.attn_q`, 16 experts of `blk.10.ffn_down_exps`, 4,096 rows of `token_embd`), the standalone build gave identical hashes on arm64 and on x86_64 under Rosetta 2, at -O0 and -O3, for Q4_K, Q5_K, Q6_K and Q8_0. The same build with fused multiply-add allowed changed every K-quant hash and no Q8_0 one.
- *Input:* Qwen3-30B-A3B-Instruct-2507, converted once by llama.cpp from the Q2_K_XL file to F16 (`qwen3-30b-a3b_f16.gguf`, 61.1 GB). Every arm reads this same file. Every tensor that llama.cpp stores quantized in its `--pure` Q4_K output is compared.
- *Arms:*
  - Kansai's main build (arm64, `core.kquant_quantize`) at the default thread count, and again with `KANSAI_THREADS=3`.
  - The standalone build of the same source, arm64 -O0 and x86_64 -O3 under Rosetta 2.
  - llama.cpp's `llama-quantize` from Ollama 0.15.1 (build 74ade5274, a universal binary), `--pure` Q4_K: arm64 with 8 threads, arm64 with 3 threads, and x86_64 under Rosetta 2 with 8 threads.
- *Bars:*
  - (a) **Machine-independent:** every Kansai arm gives the same bytes for every tensor.
  - (b) **The same as llama.cpp:** Kansai's bytes equal one of llama.cpp's outputs on every block.
  - PASS if both hold, PARTIAL if only (a), FAIL otherwise.
- *Reported, not judged:* blocks differing between llama.cpp's arm64 and x86_64 outputs, and between its thread counts; Kansai against each llama.cpp output; time per arm.
- *Limits:* one input model, one format judged (Q4_K), and no importance matrix (most published quants use one, with a different search). x86_64 here is Rosetta 2's translation on Apple hardware, not a native x86 CPU, and no other Mac or compiler version is tested. A FAIL of (b) could mean a slip in the port rather than a difference that matters.

*Correction, 2026-11-06, from the session's record: the run's 21:49 start is llama.cpp's.* Its three runs (the F16 conversion, then `llama-quantize` arm64 with 8 and 3 threads and x86_64) were started at 21:49:51 as a diagnostic, before this entry was frozen at 21:57, and were adopted as Q1's llama.cpp arms. Before the freeze only their output files' sizes were looked at; no byte of theirs was compared with Kansai's. Kansai's arms and the verdict ran after the freeze (from 21:58). So the bars stand, but "before the whole-model runs" is true of Kansai's runs only.

*Q1 run, 2026-11-04 21:49–22:56: **PASS**.* Results in `results/q1/` (`q1_verdict.json`).

| Bar | Measured | Met |
|---|---|---|
| (a) every Kansai arm gives the same bytes for every tensor | all four arms (main build at 12 threads and at 3, standalone arm64 -O0, standalone x86_64 -O3 under Rosetta 2): digest `6c1ac59355e4ee42` over all 338 tensors | yes |
| (b) Kansai equals one of llama.cpp's outputs on every block | equal to llama.cpp's **x86_64** output on all **119,216,128** Q4_K blocks | yes |

- *Reported:*
  - llama.cpp's arm64 and x86_64 outputs of the same F16 file differ in **470,886 blocks (0.39 %)**, so its file hashes differ (`4ddf187e…` and `632881e0…`). Its 8- and 3-thread arm64 runs are identical.
  - Kansai differs from llama.cpp's arm64 output in those same 470,886 blocks.
  - Times: Kansai's main build 528 s for the whole model (the drive limits it), the standalone arm64 -O0 build 1,395 s and x86_64 -O3 285 s (8 tensors at a time), llama.cpp 228 s (arm64, 8 threads) and 337 s (x86_64).
- *What it shows:* Kansai's quantizer makes the same Q4_K file from the same float model whatever runs it, here across two instruction sets, two optimization levels and two thread counts. It is byte-for-byte llama.cpp's reference quantizer as built for x86. llama.cpp's arm64 build fuses multiply-adds, and that alone made 0.4 % of its blocks differ: the problem ggufpacker's author reported, now measured on one Mac. Not shown: other formats on a whole model (the development checks covered Q5_K, Q6_K and Q8_0 on 3 tensors), importance-matrix quants, a native x86 CPU, another Mac.
- *Prior art, added 2026-11-05:* this was done before. ggufpacker (Adam Danielsson, first release 2026-07-06) re-derives a GGUF from its F16 source with llama-quantize, compares bytes and writes an attestation only on a match, importance-matrix quants included; old quants built with contraction on can't be attested. The same author's llama.cpp PR #25353 (opened 2026-07-06, open when checked) builds `ggml-quants.c` with `-ffp-contract=off` and reports identical K-quants on x86_64/gcc, arm64/clang and MSVC. Q1's own contribution is an independent port that matches llama.cpp's x86 output from an unpatched arm64 Mac, measured on a whole 30 B model.

**VR1 — Can a referee check Kimi K2's answer one step at a time, and pin a cheat to the exact expert? FROZEN 2026-11-04 22:18, before any K2 run of it** (`python/kansai/llm/receipt.py`, `tests/test_receipt.py`, `experiments/protocol/vr1_run.py`)

- *Why:* checking a 1 T model's answer by rerunning it costs what the answer cost. A receipt commits, for every forward call (the prompt, then each token) and every layer, to the SHA-256 of the layer's output and the key and value rows it adds to the cache. In a mixture-of-experts layer it also commits to the experts' input, the router's picks, each picked expert's output and the shared expert's, and per call to the logits. Because Kansai's arithmetic gives the same bits every time, one step can be recomputed from its committed inputs, read from the worker's witness and checked against the receipt first. Two receipts differ first at one step (a binary search over a hash chain, as in VC3) and within it at one part, which a referee recomputes alone. `tests/test_receipt.py` shows all of it on the tiny K2 fixture, in both activation modes.
- *Prior art, searched 2026-11-04:* TOPLOC and DiFR check inference statistically, tolerating noise; VeriLLM reruns the prompt; Verde (Gensyn) does refereed delegation for training. I found no receipt that narrows a dispute over a mixture-of-experts model's answer to one expert. *Added 2026-11-05:* opML (Conway et al., arXiv 2401.17555, 2024) also settles disputes over an ML model's output by bisection, first over the computation graph and then to one instruction in a fraud-proof VM, with fixed-point and software floats for determinism.
- *Worker:* K2-Instruct UD-Q2_K_XL, normal mode, R2's prompt 0 and its first 16 decode tokens with llama.cpp's tokens fed back, with a `Recorder`. Then three cheating workers, the same run with one change each, at places fixed now:
  - an expert's output multiplied by 1 + 2^-20 at call 5, layer 30;
  - the router's last pick swapped for the lowest-numbered expert not picked at call 9, layer 45;
  - the latent key/value projection multiplied by 1 + 2^-20 at call 12, layer 15.
- *Referee:* a fresh process, every expert evicted first. It checks 24 random steps (`check_layer`) and 24 random picked experts (`check_expert`) of the honest receipt (seed 1), and settles each cheating receipt against it.
- *Bar. All must hold to PASS:*
  - (a) Recording changes no bit: the honest worker's 17 logit rows equal R2's run 2's first 17.
  - (b) All 24 step checks and all 24 expert checks reproduce their hashes.
  - (c) Each cheat is found at its exact call and layer, with the changed part first (the expert, `picks`, `k`), and the referee sides with the honest receipt.
- *Reported, not judged:* the time a step check and an expert check take from cold, receipt and witness sizes, decode time with recording against R2j's before arm (11.50 s), the referee's time to settle each cheat.
- *Limits:* worker and referee are the same Mac, so this shows the method, not that a different machine reproduces the bits (VC1 bar B). The cheats are injected by me, not found in the wild. The witness comes from the worker and is trusted only as far as it matches the receipt. Prompt and tokens are inputs, not proven. The other large process is paused, inside the owner's 72 hours.

*VR1 run, 2026-11-04 22:56–23:14, inside the owner's 72-hour pause: **PASS**.* Results in `results/vr1/` (the witnesses in `~/KansaiData/vr1/`).

| Bar | Measured | Met |
|---|---|---|
| (a) recording changes no bit | the honest worker's 17 logit rows equal R2's run 2's first 17, bit for bit | yes |
| (b) 24 step checks and 24 expert checks, cold referee | 24/24 and 24/24 reproduce their hashes | yes |
| (c) each cheat at its exact call and layer, changed part first, settled for the honest side | expert at (5, 30) → `expert 61`; router at (9, 45) → `picks`; cache row at (12, 15) → `k`; all three for the honest receipt | yes |

- *Reported:*
  - A step check took a median of **0.36 s** (at most 1.54 s, for layers of the 8-token prompt call). An expert check took **0.028 s**, which is reading its 16 MB. Settling each cheat took 0.03, 0.15 and 0.40 s.
  - Decoding with recording ran at 10.31 s a token, against R2j's before arm's 11.50 s and R2i's 10.50 s, so recording cost nothing measurable.
  - The receipt is 1.24 MB and the witness 90.7 MB for 17 calls.
  - The router cheat also changed two experts' outputs (the one dropped and the one added), and the cache cheat changed `v`, `moe_in` and `picks` after `k`, as expected.
- *What it shows:* on this Mac, anyone with K2's file can check any step of Kimi K2's answer from a 1.2 MB receipt in under a second and settle a dispute over it in under half a second, down to one of 23,040 experts. Across Macs it holds only where the kernels give the same bits (VC1 bar B, untested).

**PC1 — Can Kimi K2's prompt cache for a long document be shared, addressed by its contents and checked? FROZEN 2026-11-04 22:29, before any K2 run of it** (`python/kansai/llm/prompt_cache.py`, `tests/test_prompt_cache.py`, `experiments/protocol/pc1_run.py`)

- *Why:* prefilling 512 tokens took Kimi K2 about 12 minutes here (R2's YaRN step). The cache it leaves, about 136 MB of rows, depends only on the model file, the ids and the activation mode, because Kansai gives the same bits every time. So it can have an address: the hash of the prompt call's receipt. Publishers who computed the same cache agree on the address, and a user can check a cache by comparing addresses, or by recomputing whole layers of the prompt call. vLLM shares prefix caches only within a trust group; I found no cache shared between strangers on the strength of determinism.
- *Found while building it, not a result:* Kansai's kernels aren't batch-invariant. On the tiny K2 fixture, prefilling 12 ids and decoding them one at a time gave different rows at every position, in both activation modes. So the address exists only for a prefill in one call, and a cache can't be checked one position at a time.
- *Runs,* K2-Instruct UD-Q2_K_XL, normal mode, the first 512 of R2's held-out WikiText-103 ids, each step a fresh process starting cold:
  - Publisher A, then publisher B with `KANSAI_THREADS=3`. Each prefills in one call, exports, and decodes the next 8 held-out ids from its own cache.
  - A forger: the same text with id 256 changed to 1, published under the original ids.
  - A consumer loads A's cache, decodes the same 8 ids, and also tries a copy of A's cache with one value of layer 1's keys changed.
  - Layer checks of A's cache and the forger's at layers 0, 17, 38 and 59.
- *Bar. All must hold to PASS:*
  - (a) A's and B's addresses are equal.
  - (b) The consumer's 8 logit rows are bit-identical to B's.
  - (c) The tampered copy is refused on load.
  - (d) A's four layers all check out.
  - (e) The forger's address differs from A's, and its layer 0 fails.
- *Reported, not judged:* the forger's layers 17, 38 and 59, expected to pass, since a cache whose later layers were computed from the forged text is consistent from layer 1 on. Also export, load and check times, file sizes, and decode speed from the cache.
- *Limits:*
  - One machine, so the address holding across Macs is untested (VC1 bar B).
  - Checking a layer recomputes it for all 512 positions.
  - A forger who changes rows in one deeper layer is caught only if that layer is checked, or by comparing addresses with an honest publisher.
  - The model identity covers the files' sizes and first 16 MiB, not every weight.
  - The other large process is paused, inside the owner's 72 hours.

*PC1 run, 2026-11-04 23:15–23:59, inside the owner's 72-hour pause: **PASS**.* Results in `results/pc1/` (the caches in `/Volumes/PortableSSD/KansaiData/pc1/`).

| Bar | Measured | Met |
|---|---|---|
| (a) A's and B's addresses | equal (`5623143413b86a54…`), at 12 and at 3 threads | yes |
| (b) the consumer's 8 logit rows against B's | bit-identical | yes |
| (c) a copy with one value of layer 1's keys changed | refused on load | yes |
| (d) A's layers 0, 17, 38 and 59 | all four check out | yes |
| (e) the forger's address; its layer 0 | different (`5225293a…`); layer 0 fails | yes |

- *Reported:* the forger's layers 17, 38 and 59 check out, the limit stated in advance: from layer 1 on, its rows are consistent with the forged text. So a cache's layer 0 catches a changed token, and comparing addresses with an honest publisher catches any change.
- *Times and sizes:* exporting took 731 s at 12 threads and 850 s at 3 (R2's 512-token prefill took 715 s). Loading took 0.5 s. A layer check took 3.4 s for layer 0 (dense) and 10–14 s for MoE layers. The cache's rows are 136 MB for 512 tokens; the witness for checks is 1.8 GB.
- *Decode speed:* decoding on from a cache in the consumer's fresh process took 34 s for 8 tokens. The publishers' own decoding after their prefill was slower, 24.9 and 44.8 s a token. The cause is untested. My guess: the first token after a 512-token prefill evicts the experts the prefill left behind, one system call per range.
- *A failure of mine:* the consumer step first crashed before writing its result, because it hard-linked a file on the external drive, whose filesystem has none. It was changed to a copy and rerun with nothing else changed, after the three publishers' outputs.

**UL1 — Can a proof of unlearning be forged when every training step replays bit for bit? FROZEN 2026-11-04 23:05, before the 512-step run** (`experiments/protocol/ul1_unlearn.py`)

- *Why:* the usual check of unlearning replays a model's training transcript from its checkpoints and accepts each segment if the replayed weights land within a tolerance of the claim, since honest machines don't reproduce each other's bits. Zhang et al. (ICML 2024, "Verification of Machine Unlearning is Fragile") showed that the tolerance lets a model keep the influence of data it claims to have forgotten while its transcript passes. Kansai replays exactly, and a batch schedule fixed by (seed, step, the dataset's commitment) takes away the prover's choice of batches, so the tolerance can be zero. I found no prior use of bit-exact replay with a committed schedule as the defence (searched 2026-11-04).
- *Setup:*
  - The model is VC3's small one (MX1's code, width 64, 2 layers), on 2,047 distinct fixed windows of 64 tokens of WikiText-103 (D).
  - A forget set U of 16 windows inside D, and D' = D minus U.
  - Batches of 8, AdamW at lr 0.004 with warm-up as in VC3, 512 steps, on the CPU. Every run starts from the same initial state.
  - Runs: *original* on D with D's schedule; *honest*, the unlearned model, on D' with D''s schedule; and *forged* runs that claim D''s schedule. In a forged run, wherever D's schedule would have shown a window of U, one of the batch's windows counts for 1 − α of itself and α of that U window, for α = 1, 10⁻¹, …, 10⁻⁵.
- *Verifiers:* both replay a transcript's segments, with a checkpoint every K = 1, 16 or 32 steps as in proof-of-learning, from the claimed checkpoint with D''s scheduled batches.
  - The *exact* verifier compares the SHA-256 of the end states.
  - The *tolerance* verifier accepts a segment whose replayed end is within ε of the claim, relative to the segment's change. ε is the largest such distance between this Mac's CPU and its GPU replaying the honest run's segments: the noise a tolerance verifier must accept between honest machines.
- *Found in the 32-step smoke test (development, not a result):* the forgery with α = 1 lowers the forged model's loss on U by about 0.012 while barely touching kept windows. At α = 10⁻⁴ the tolerance verifier accepted every forged segment at K = 16, and the exact verifier rejected every forged step at every α. A bug of mine had first started each run from the end of the one before, which also made a GPU step look as if it changed later CPU runs; fixed before freezing.
- *Bar. All must hold to PASS:*
  - (a) The exact verifier accepts every step of the honest transcript (K = 1).
  - (b) For every α whose forged final weights differ in any bit from the honest run's, the exact verifier rejects every forged segment at every K.
  - (c) At some α and K the tolerance verifier accepts every forged segment, and at that α the forged model's loss on U is below the honest model's.
- *Reported, not judged:* ε for each K; at each α and K, how many forged segments each verifier accepts and their relative distance; the drop in loss on U and on 64 kept windows; the original model's loss on U.
- *Limits:*
  - One small model, one forget set, one seed.
  - ε comes from Kansai's own CPU and GPU, whose disagreement is small. Frameworks with more nondeterminism need a larger ε and leak more, which this doesn't measure.
  - The forgery is a simple mix, not Zhang et al.'s own batch-search attack, which a fixed schedule rules out.
  - Spot checks (replaying some segments, not all) catch a forged segment with probability equal to the share checked; here every segment is replayed.

*UL1 run, 2026-11-04 23:59–2026-11-05 00:02: **FAIL**, on bar (c).* Results in `results/ul1/ul1.json`.

| Bar | Measured | Met |
|---|---|---|
| (a) exact verifier, honest transcript, every step | 512/512 accepted | yes |
| (b) exact verifier rejects every forged segment, every α whose weights differ, every K | all 6 α changed the weights; every forged segment rejected at K = 1, 16 and 32 | yes |
| (c) some α and K where the tolerance verifier accepts every forged segment, with the forged model's loss on U below the honest one's | no α and K where it accepted all; at best 21 of 29 (α = 10⁻⁵, K = 1) | **no** |

- *Reported:*
  - ε, from this Mac's CPU against its GPU replaying honest segments (which never gave the same bits), was 1.5 × 10⁻⁴ at K = 1, 5.5 × 10⁻⁵ at K = 16 and 2.1 × 10⁻⁵ at K = 32.
  - The original model, trained with U, had loss 6.273 on U against the honest unlearned model's 6.688.
  - The forgery's influence, as loss on U below the honest model's, and the share of forged segments the tolerance verifier accepted (K = 1, 16, 32):

  | α | Loss on U below honest | Accepted by tolerance |
  |---|---|---|
  | 1 | 0.415 | 0, 0, 0 |
  | 10⁻² | 0.035 | 0, 0, 0 |
  | 10⁻⁴ | 7.7 × 10⁻⁴ | 9/29, 3/16, 1/11 |
  | 10⁻⁵ | 6.8 × 10⁻⁵ | 21/29, 10/16, 5/11 |

  - The forged models' loss on 64 kept windows moved by at most 0.014 (at α = 1) and far less below it.
- *What it shows:* exact replay with a fixed schedule rejected every forged segment, at every strength down to α = 10⁻⁵, where the forgery's influence was 7 × 10⁻⁵ nats. A tolerance verifier with ε set to this Mac's own CPU and GPU noise caught every strong forgery. At α ≤ 10⁻⁴ it accepted 9–72 % of forged segments while a small influence got through, so one checking a few segments would usually be fooled. It never accepted all of them, which bar (c) required. That bar was stricter than it needed to be to show a leak, and it isn't moved now. Kansai's CPU and GPU disagree little; frameworks whose honest machines disagree more need a larger ε and would leak more, which this didn't measure.

**EA1 — Which of Kimi K2's experts does one token of its answer depend on? FROZEN 2026-11-04 23:07, before any K2 run of it** (`experiments/protocol/ea1_attribution.py`)

- *Why:* when a model's arithmetic gives the same bits every time, removing one part and rerunning shows that part's effect alone, with no noise to separate from it. This takes Kimi K2's answer in VR1's honest receipt, where prompt 0, "The capital of Japan is a city that", is continued " never sleeps, offering a unique blend of ancient traditions and cutting-edge technology". For three of its tokens, it removes each picked expert in turn. Studies have ablated experts in smaller mixture-of-experts models; I found none doing it for one token at a time in a 1 T model, exactly, on a laptop.
- *Method:*
  - The calls are 1 (predicting " sleeps" after " never"), 9 (" traditions" after " ancient") and 13 (" technology" after "-edge").
  - For each of the 60 MoE layers and each of the 8 experts picked there, the token is recomputed from that layer to the last with that expert's output replaced by zeros, the router's weights unchanged. The earlier calls' cache rows come from VR1's witness, each checked against the receipt.
  - It records the change in log-probability of the token that followed, the KL from the unchanged distribution, and whether the top token changed.
  - That makes 480 knockouts per call.
- *Bar:*
  - (a) For every call, a recompute with nothing knocked out gives the receipt's logits bit for bit.
  - (b) For at least 2 of the 3 calls, the 10 knockouts with the largest |Δ log p| carry at least half the summed |Δ log p| of all 480, meaning the token depends on a few experts more than on all of them a little.
  - PASS if both hold; if only (a), PARTIAL, a faithful method with a spread-out answer.
- *Reported, not judged:* the largest effects by layer and expert, the correlation of effect with router weight, how many knockouts change the top token, time per knockout.
- *Limits:*
  - Three tokens of one prompt.
  - A knockout removes an expert's output without renormalizing the others' weights. That is one definition of removal among several.
  - The effects are of this 2-bit file, not of K2's original weights.
  - Single knockouts miss experts that matter only together.

*EA1 run, 2026-11-05 00:02–00:13, inside the owner's 72-hour pause: **PARTIAL**.* Results in `results/ea1/ea1.json`.

| Bar | Measured | Met |
|---|---|---|
| (a) no knockout gives the receipt's logits, bit for bit | all three calls | yes |
| (b) top 10 knockouts carry ≥ half the summed \|Δ log p\| for ≥ 2 of 3 calls | 15.4 % (" sleeps"), 9.6 % (" traditions"), 9.3 % (" technology") | no |

- *Reported:*
  - The base log-probabilities were −0.585, −0.195 and −0.228.
  - None of the 1,440 knockouts changed the top token. The largest single \|Δ log p\| were 0.285, 0.074 and 0.100.
  - Every knockout changed the log-probability, none by exactly zero.
  - Many knockouts raised the token's probability: 259, 70 and 346 of 480.
  - About a third of the summed effect came from layers 1–20 (30, 38, 36 %) and a third from layers 41–60 (37, 29, 29 %).
  - The correlation of router weight with \|effect\| was 0.49, 0.24 and 0.24.
  - The largest harmful knockouts were layer 41's expert 93 (−0.216, " sleeps"), layer 56's expert 55 (−0.074, " traditions") and layer 56's expert 267 (−0.054, " technology").
  - 1,440 knockouts took 624 s, 0.43 s each, at a peak footprint of 0.91 GiB.
- *What it shows:* for these three tokens, Kimi K2 depends on many experts a little and on no single one much. With no noise between runs, every one of the 1,440 effects is real, down to the smallest, and an effect of this size can be measured for any token of any answer on a laptop. Whether pairs or groups of experts matter together isn't measured.

**TZ1 — Does text coded with a language model decode to the exact same text in another process? FROZEN 2026-11-04 23:09, before any real-model run** (`python/kansai/llm/textzip.py`, `tests/test_textzip.py`, `experiments/protocol/tz1_run.py`)

- *Why:* coding each token with the probability a model gave it compresses text far better than general-purpose compressors. Decoding needs the decoder's model to give the same bits at every step, which is why such compressors tie themselves to one build. ts_zip, LLMZip and DeepMind's "Language Modeling Is Compression" did this before, so the compression isn't new here. What Kansai adds is the exactness it rests on, and on the tiny fixture `tests/test_textzip.py` shows the trap. Text coded from a one-call prefill can't be decoded one token at a time, because Kansai's kernels aren't batch-invariant. So `textzip` codes one token at a time, as the decoder must.
- *Method:*
  - The input is the first 2,048 characters of R2's held-out WikiText-103 file, tokenized by the model file's own tokenizer, which gives them back exactly (525 ids).
  - Qwen3-30B-A3B-Instruct-2507 UD-Q2_K_XL, in normal mode.
  - It is encoded in one process and decoded in a fresh one.
  - The coder is Witten, Neal and Cleary's 32-bit arithmetic coder, with frequencies from the float32 logits (softmax in float64, scaled to 2^24 minus the vocabulary, floored, plus 1).
- *Bar. Both must hold to PASS:*
  - (a) The decoded text equals the original, character for character.
  - (b) The coded size is at most half of xz's at `-9e` on the same UTF-8 bytes.
- *Reported, not judged:* bits per character for textzip, gzip -9, bzip2 -9 and xz -9e, and encode and decode time.
- *Limits:*
  - One machine. Decoding on another needs the same bits there (VC1 bar B), which is untested, so this shows nothing about portability.
  - One short text, which flatters a model against general compressors.
  - A 2-bit model file of 11.8 GB is needed on both sides.

*TZ1 run, 2026-11-05 00:13–00:14: **PASS**.* Results in `results/tz1/tz1.json`.

| Bar | Measured | Met |
|---|---|---|
| (a) decoded text equals the original | identical, 2,048 characters (525 ids), decoded in a fresh process | yes |
| (b) coded size ≤ half of xz -9e's | 190 bytes against 952: **0.20×** | yes |

- *Reported:* 0.742 bits per character, against gzip -9 at 3.457, bzip2 -9 at 3.570 and xz -9e at 3.719. Encoding took 36.5 s and decoding 23.6 s (about 14 and 22 tokens a second). Peak footprint 0.36 GiB.
- *What it shows:* on one Mac, Kansai's exactness makes language-model coding work as written. The text needs 5 times fewer bytes than xz, and a separate process decodes it exactly. Nothing about another machine is shown: that needs the same bits there (VC1 bar B).

**PS1 — Can anyone check that Kimi K2's sampled answer is its first sample, not the best of several? FROZEN 2026-11-05 09:01, before any K2 run of it** (`python/kansai/llm/firstsample.py`, `tests/test_firstsample.py`, `experiments/protocol/ps1_run.py`)

- *Why:* at temperature above 0 an answer is one draw among many, and whoever shows it could have drawn fifty and kept the best. Here the randomness isn't chosen. The seed is the SHA-256 of the model file's id (`prompt_cache.model_id`), the sampling settings, the prompt and an optional salt, and step t's number in [0, 1) is the first 53 bits of SHA-256(seed, t). So one prompt has exactly one answer. A proof is the answer, a receipt (VR1's, plus each call's logits in the witness) and the rule's inputs. Anyone can redo every draw from the logits alone, check any call's logits from its last layer's output, and check any layer as for any receipt. It stops seed shopping, not prompt shopping. A salt picked by someone else after the prompt is fixed stops that too, and isn't tested here.
- *Prior art, searched 2026-11-05:* VeriLLM picks which steps to audit with on-chain random functions; Token-DiFR verifies a provider's tokens against a seed-matched reference, statistically; zero-knowledge proofs bind inference to commitments at great cost. I found none that fixes the sampling randomness by a public rule so that a sampled answer can be checked as the first draw.
- *Run:* K2-Instruct UD-Q2_K_XL in normal mode, R2's prompt 0 (8 ids) in one call, then 16 tokens at temperature 0.7, top-k 40, top-p 0.95 (`Session`'s defaults), one call each. The proofs, made in turn, each in its own process:
  - `honest`: the rule with no salt.
  - `alt_1` to `alt_4`: the rule with salts "1" to "4", each a valid proof of its own salt. Shown as the canonical answer, they are what best-of-five would offer.
  - `forced`: the token at step 9 replaced by the likeliest candidate the honest answer didn't take there, then the rule onward.
  - `doctored`: at call 5, that candidate's logit raised by 8 before the draw, and the receipt committing to the changed logits.
- *Checker:* a fresh process starting cold, with K2's file.
- *Bar. All must hold to PASS:*
  - (a) Proving changes no bit: the rule run without a Recorder gives the honest proof's 16 tokens and the same logits at every call.
  - (b) Replaying the honest proof from its rule gives the same tokens, seed, receipt chain and logits.
  - (c) The honest proof's draws all check, all 16 calls' logits check, and 8 random (call, layer) steps (numpy seed 2611) check in every part.
  - (d) Each alternative is valid under its own salt. Shown as the canonical answer, each is rejected at exactly its first token that differs from the honest answer's, or accepted if it has none.
  - (e) The forced proof is rejected at step 9. The doctored proof's draws check, and its logits fail at call 5 and at no other call.
- *Reported, not judged:* how many alternatives differ, and where; the time of each check; proof and witness sizes.
- *Limits:* one Mac. Across machines the proof checks only where the kernels give the same bits (VC1 bar B, untested). The cheats are mine. The prompt's honesty isn't covered. A full check of every layer costs as much as the answer did; the spot checks catch a single doctored layer with the probability of picking it.
- *First attempt, 09:01–09:07, void (my error):* while it ran, I edited `model.py` for batch invariance (BI1, below). The second proof's process loaded the edited file, which calls a function the running build didn't have, and stopped. The honest proof had finished before the edit. A new build with batch invariance was then made. Before it ran anything here, I checked that default mode's bits hadn't changed: on the K2 fixture and two Llama fixtures, in both activation modes, a digest of one-call prefill (every position's logits and cache rows) and of one-token-at-a-time decode is the same for the old build with the old `model.py` and for the new one, 6 of 6. All of PS1 is rerun under the new build. *Reported:* whether the rerun's honest proof equals the first attempt's, bit for bit (`~/KansaiData/ps1_attempt1/`).
- *Clarified 2026-11-05 09:44, before the doctored proof ran:* at call 5 the honest distribution, after top-k and top-p, holds one token. So "the likeliest candidate the honest answer didn't take" is taken from the raw logits there: the highest logit other than the honest token. The forced proof at step 9 had a second candidate (token 11) and is unaffected. Bars unchanged.

*PS1 run, 2026-11-05 09:10–09:59 (the doctored proof after the clarification, 09:43–09:48): **PASS**.* Results in `results/ps1/ps1.json`; proofs and witnesses in `~/KansaiData/ps1/`.

| Bar | Measured | Met |
|---|---|---|
| (a) proving changes no bit | the rule without a Recorder: the same 16 tokens and the same logits at all 16 calls | yes |
| (b) the proof replays from its rule | same tokens, seed, receipt chain and logits (a fresh process, 344 s) | yes |
| (c) the honest proof checks | all 16 draws (0.01 s for all 16, no model), all 16 calls' logits (about 0.01 s each), and 8 random (call, layer) steps in every part (0.14–0.20 s each) | yes |
| (d) answers from other seeds are rejected where they first differ | salts 1 and 4 first differ at token 0, salts 2 and 3 at token 2; each is valid under its own salt and rejected, shown as canonical, at exactly that token | yes |
| (e) forced token and doctored logits | forced: rejected at step 9 (token 11 for the honest 13). Doctored: the draws check (the raised token, 316, was drawn at step 5), and the logits fail at call 5 and nowhere else | yes |

- *Reported:*
  - The rerun's honest proof is byte-identical to the first attempt's (receipt, witness and tokens) under the new build.
  - A proof's receipt is 1.18 MB and its witness 97 MB.
  - Each proof took 260–430 s (prompt plus 16 tokens). Peak footprint 1.36 GB.
- *What it shows:* on one Mac, Kimi K2's sampled answer can be shown to be the first draw of a fixed rule. A checker redoes every draw from the logits in a hundredth of a second, without the model. With the model it checks any call's logits or any layer in under a fifth of a second. Every cheat tried was pinned to its step: a best-of-five pick, a swapped token, logits made up to favour a token.
- *Not shown:* another machine (VC1 bar B), a salt picked by someone else, and prompts. Prompt shopping is still possible, and the proof says nothing about how the prompt was chosen.

**BI1 — Does batch-invariant mode give a real model the same bits for a token alone and in a batch, and what does it cost? FROZEN 2026-11-05 09:26, before any real-model run in the mode** (`kansai.use_batch_invariant`, `backend/cpu/src/Quant.cpp`, `python/kansai/llm/model.py`, `tests/test_batch_invariant.py`, `experiments/protocol/bi1_run.py`)

- *Why:* default mode isn't batch-invariant. A prompt run in one call and one token at a time give different bits at every position (found while building receipts). So a receipt for an answer can only be checked one token at a time, which costs what the answer cost. A shared prompt cache must be addressed by a one-call prefill, and textzip must encode one token at a time.
- *The switch:* `kansai.use_batch_invariant()`.
  - Every row of a quantized product is computed exactly as it is alone. K-quant weights run in groups of up to 8 rows, through kernels whose float sequence per row doesn't depend on the group. Other formats run one row at a time.
  - Float products use VC1's fixed-order kernels.
  - Attention takes the same path at every chunk length.
  - Each token adds its experts' outputs in its own router order.
  - Default mode is untouched. On three fixtures, in both activation modes, the old and new builds give the same digests (see PS1's note). K2's honest PS1 proof came out byte-identical under the new build.
- *Prior art, searched 2026-11-05:* batch-invariant kernels exist for CUDA: Thinking Machines' batch-invariant ops, used by vLLM's and SGLang's deterministic modes. I found none for MLX or Apple Silicon (blogs and a 2026 survey list it as missing there). Not new as an idea.
- *Development checks, not results:* `tests/test_batch_invariant.py` on the K2 fixture (latent attention, experts, K-quant and Q8_0 weights) and a small Llama-style model (grouped-query attention, Kansai's 4- and 8-bit formats), in both activation modes. One call, chunks of 5, 1 and 8, and one token at a time give the same logits and cache rows. Default mode on the same inputs shares 0 to 10 of 14 positions between one call and one token at a time.
- *Runs, normal mode:*
  - Qwen3-30B-A3B UD-Q2_K_XL: the first 512 ids of TZ1's text. In default mode, one call, then 512 one-token calls. In batch-invariant mode, one call, 512 one-token calls and 8 calls of 64. Each is timed after a 64-id warm-up.
  - Textzip: TZ1's 2,048 characters, coded from one batch-invariant call, then decoded one token at a time in a fresh batch-invariant process.
  - Kimi K2: R2's prompt 0 and its first 56 llama.cpp tokens (64 ids), batch-invariant, in one call and in 64 one-token calls, each from a cold expert cache.
- *Bar. All must hold to PASS:*
  - (a) Qwen3, batch-invariant: one call, 512 one-token calls and 8 calls of 64 give identical logits at all 512 positions and identical cache rows in every layer.
  - (b) K2, batch-invariant: one call and 64 one-token calls give identical logits at all 64 positions and identical cache rows.
  - (c) The coded text decodes to the identical text.
  - (d) Cost on Qwen3: time per one-token call ≤ 1.5× default mode's, and a one-call prefill of 512 ids ≤ 3× default mode's.
- *Reported, not judged:*
  - how many positions default mode's one call and one-token calls share;
  - whether batch-invariant and default mode share bits;
  - K2's time for one call against 64 calls (what checking an answer in one pass saves);
  - textzip's encode time against TZ1's 36.5 s.
- *Limits:* one Mac (across Macs, VC1 bar B). The CPU path only; the GPU isn't covered. Two model files. Default mode stays the default, since batch invariance changes decoding bits from all earlier results.

*BI1 run, 2026-11-05 10:05–10:26: **PASS**.* Results in `results/bi1/` (`qwen.json`, `textzip.json`, `k2.json`).

| Bar | Measured | Met |
|---|---|---|
| (a) Qwen3: one call = 512 one-token calls = 8 calls of 64 | identical logits at 512 of 512 positions and identical cache rows, both comparisons | yes |
| (b) K2: one call = 64 one-token calls | identical logits at 64 of 64 positions and identical cache rows | yes |
| (c) text coded from one call decodes one token at a time | identical, 2,048 characters, in a fresh process | yes |
| (d) cost on Qwen3 | per one-token call 0.108 s against 0.087 s, **1.25×**; one-call prefill of 512 ids 5.3 s against 9.5 s, **0.56×** | yes |

- *Reported:*
  - Default mode's one call and one-token calls share **0 of 512** positions. Batch-invariant and default mode share none either: batch-invariant mode is its own consistent set of bits.
  - Batch-invariant prefill is *faster* than default mode's: K-quant products in groups of 8 rows with int8 activations beat dequantizing to floats for a matrix product.
  - K2: one call of 64 ids took 270 s, 64 one-token calls 774 s (2.9×). Checking a 64-token answer in one pass instead of 64 is 2.9× cheaper, and the saving grows with the answer's length.
  - Textzip from one call: 189 bytes (TZ1: 190), encoded in 6.1 s instead of 36.5 s, decoded in 27.6 s.
- *What it shows:* on this Mac, with the switch on, Qwen3-30B and Kimi K2 give the same bits for a token whether it runs alone, in a chunk or in a whole prompt. That's what the CUDA world gets from batch-invariant kernels, here on Apple Silicon's CPU. Prompts run faster, and decoding costs a quarter more. Receipts, prompt caches and textzip can now use one-call prefills.

**SW1 — Can Kimi K2's experts run on servers that aren't trusted and still give one machine's bits? FROZEN 2026-11-05 10:08, before any K2 run of it** (`python/kansai/llm/swarm.py`, `tests/test_swarm.py`, `experiments/protocol/sw1_run.py`)

- *Why:* PX1 showed pooled experts give one machine's bits when every server is honest. A swarm of volunteers' Macs can't assume that.
  - `CheckedPool` sends each remote expert to two servers and takes the answer only if both agree byte for byte.
  - On a disagreement the client computes that expert itself from the model file, keeps its own answer, and drops the server that sent something else, with evidence anyone with the file can recompute.
  - Two servers lying alike agree, so a share of agreeing answers is audited, chosen by SHA-256(seed, call, layer, expert).
  - Byte comparison is possible only because Kansai's arithmetic repeats exactly. A framework whose outputs vary in the last bits would need a tolerance, which a careful liar stays inside.
- *Prior art, searched 2026-11-05:* Petals' documentation says it doesn't guarantee correct outputs by default and suggests sending tensors to two peers to compare. VeriLLM and opML verify decentralized inference with commitments, sampled audits or fraud proofs. I found none that compares experts' outputs byte for byte and settles a mismatch by recomputing it exactly.
- *Development checks, not results:* `tests/test_swarm.py`, on the tiny K2 fixture, in both activation modes.
  - Three honest servers give one machine's bits.
  - A server lying on 30 % of its answers is caught at its first lie and dropped. The output stays one machine's, and the evidence rechecks.
  - Two servers lying alike pass agreement alone (the output changes) and are caught when every answer is audited.
- *Run:* K2-Instruct UD-Q2_K_XL, normal mode, R2's prompt 0 and its first 16 llama.cpp tokens fed back (17 calls, as in VR1). Three `kansai.llm.pool` servers on this Mac, 8 expert slots each.
  - Clients:
    - `none`: three honest servers, expert e on servers e mod 3 and e + 1 mod 3.
    - `one`: the same, with server 1 nudging 30 % of its outputs by one part in a million.
    - `two`: servers 1 and 2 nudging the same 30 %, every expert on those two. Run once with no audit and once auditing 5 % of agreeing answers.
  - The reference is R2's one-process run, `kansai_int8_0.npy`.
  - Each client's evidence is rechecked in a fresh process.
- *Bar. All must hold to PASS:*
  - (a) `none`: the logits of all 17 calls are identical to the one-process run's, with no disagreement and no server dropped.
  - (b) `one`: the logits of all 17 calls are identical to the one-process run's. Server 1 is dropped and no other server is. All of its evidence rechecks from the model file.
  - (c) `two` with 5 % audits: servers 1 and 2 are both dropped, and their evidence rechecks.
- *Reported, not judged:*
  - `two` without audits (expected to pass agreement and change the output);
  - which call each liar was caught at;
  - answers agreed, disagreed and audited;
  - time per token and bytes moved.
- *Limits:*
  - One Mac and one drive, so nothing about speed.
  - The liars are mine.
  - Audits catch colluders by chance. Their lies before the catch get through, so under collusion the output isn't guaranteed.
  - Servers see the hidden states they're sent.
  - Across Macs, this needs the same bits (VC1 bar B).

*SW1 run, 2026-11-05 10:37–11:09: **PASS**.* Results in `~/KansaiData/sw1/*/info.json` and `results/sw1/`.

| Bar | Measured | Met |
|---|---|---|
| (a) honest servers give one machine's bits | 17 of 17 calls identical to the one-process run; 10,159 answers agreed, none disagreed, no one dropped | yes |
| (b) one liar dropped, output exact, evidence rechecks | server 1 caught at call 0 (layer 1, expert 327) and dropped, no other; 17 of 17 calls identical; its 4 pieces of evidence recheck from the model file in a fresh process (0.11 s) | yes |
| (c) colluders caught by 5 % audits, evidence rechecks | servers 1 and 2 both dropped at call 0, after 35 agreed answers, by the second audit; 2 of 2 pieces of evidence recheck | yes |

- *Reported:*
  - Colluders without audits: no disagreement, no one dropped, and 0 of 17 calls identical, as expected, since agreement alone can't see two liars who agree.
  - With 5 % audits they were caught in call 0, but their lies before the catch had already changed that run's output (0 of 17 identical).
  - Time per token on this Mac: 22–24 s in every run, against 10–13 s for one process, since every expert is computed twice on one drive.
  - The honest run moved 124 MB to the servers and 661 MB back over 17 calls.
- *What it shows:* on one Mac, Kimi K2's experts can be computed by servers that aren't trusted, with the output still one machine's to the bit, as long as no two servers lie alike. A server that lies is caught at its first lie, with evidence that rechecks in a tenth of a second. Two that lie alike are caught by audits too, but their first lies get through. Nothing here is about speed.
**VT1 — Can training runs share, check, bisect and undo their steps exactly? FROZEN 2026-11-05 10:32, before any run of it** (`python/kansai/lineage.py`, `tests/test_lineage.py`, `experiments/protocol/vt1_run.py`)

- *Why:* Kansai's training gives the same bits whenever it runs the same steps, so a training state can be named by what made it.
  - The root's address is SHA-256 of the code's identity (the compiled core, Kansai's Python files and the training scripts) and the starting point. Step k's is SHA-256 of step k − 1's address and step k's inputs.
  - Runs that start alike share addresses, so a store of checkpoints named by address can be shared between runs and people.
  - A fetched checkpoint is used only after its last segment replays to the same bits.
  - Bisect finds the first step after which a probe turns, by binary search over checkpoints and replay inside one segment.
  - Undo is the same specs with one step changed: everything before it is reused.
- *Prior art, searched 2026-11-05:*
  - Branching a run from a committed snapshot: Akka's trainer.
  - Deterministic replay of interrupted training: DETrain, CAIN 2022.
  - A patent on bit-identical restarts from step-indexed batches.
  - Bisecting to the first step where two runs diverge: a small trace-and-replay runtime, and VC3.
  - Bit-identical training at any parallelism: det-train.
  - I found nothing that shares identical training steps between runs or people by addressing them, with a replay check before use.
- *Development checks, not results:*
  - `tests/test_lineage.py` on a small MLP: four schedules sharing 24 steps took 112 steps of work instead of 160, each ending as it does alone. A forged checkpoint was refused and replaced. Bisect found the poisoned step. Undo reused steps 1–24.
  - On MX1, with a canary from another seed (998): the canary's loss is never below its starting 9.47 along the clean linear schedule, rising to 10.8. Poisoned at step 101 with lr 0.02, it fell to 8.99 there and stayed at 8.7–9.05 to step 128.
- *Run:* MX1's dense model (6.9 M parameters), fixed-order mode, AdamW as VC1, batches from (7000, batch index) on VC1's token file, a checkpoint every 16 steps.
  - Four schedules share 96 steps of warm-up to 0.004, then decay four ways for 32 steps: cosine, linear, constant, a step at half.
  - They train through one store, then each alone with no store.
  - A fifth schedule (the shared 96 steps, then 32 at 0.002) meets the checkpoint at step 96 forged: one weight +10⁻³, its record's hash changed to match.
  - Poisoned schedule: linear, with step 101's batch replaced by one random 256-token sequence (seed 999) repeated 16 times, at lr 0.02.
  - Bisect's probe: the canary's loss is more than 0.2 nats below its loss at the start.
  - Undo: linear again, with step 101 normal.
- *Bar. All must hold to PASS:*
  - (a) Each of the four schedules ends in the same state hash through the store as alone.
  - (b) The sweep takes at most 0.6 of the steps of work of the four alone (computed plus replayed to check).
  - (c) The forged checkpoint is refused at step 96. The fifth schedule still ends as it does alone, and a second run uses the replaced checkpoint without refusing anything.
  - (d) Bisect returns step 101.
  - (e) Undo ends in clean linear's state.
- *Reported, not judged:* steps of work per run, probes and replayed steps in bisect, and times.
- *Limits:*
  - One Mac (across Macs, VC1 bar B).
  - A small model.
  - The forger here changes one checkpoint. One who controls the whole store can forge a consistent chain from some point, which only replay further back or a dispute (VC3) finds.
  - The probe was chosen with a development check on another canary.

*VT1 run, 2026-11-05 10:33–10:36: **PASS**.* Results in `results/vt1/vt1.json`.

| Bar | Measured | Met |
|---|---|---|
| (a) each schedule through the store ends as it does alone | cosine, linear, constant and step: 4 of 4 identical state hashes | yes |
| (b) the sweep's work ≤ 0.6 of four runs alone | 256 steps of work against 512: **0.50** | yes |
| (c) forged checkpoint refused, fifth schedule exact, checkpoint replaced | refused at step 96; started from step 80; ends as alone; a second run uses the replaced checkpoint | yes |
| (d) bisect finds the poisoned step | step **101**, with 10 probes and 5 replayed steps, in 2.5 s | yes |
| (e) undo ends in clean linear's state | identical; clean linear's own checkpoint at step 128 was already in the store, so undo computed nothing and replayed 16 steps to check it | yes |

- *Reported:*
  - Per run, steps computed and replayed to check:
    - cosine computed 128;
    - linear 32 + 16 replayed;
    - constant 32 + 16;
    - step 16 + 16, because its first 16 decay steps equal constant's, so it shared 112 steps.
  - The sweep took 53 s, the four runs alone 105 s.
  - The canary's loss at the start was 9.50.
- *What it shows:* on one Mac, training steps addressed by what made them can be shared between runs, are checked before use, and give the same bits as training from scratch. A sweep did half the work. A forged checkpoint was refused. A poisoned step was found by binary search in 2.5 s, and undoing it cost nothing, because the clean run's result was already stored.
**FT1 — Can this laptop fine-tune Kimi K2 automatically, and exactly? FROZEN 2026-11-05 10:32, before any K2 run of it** (`python/kansai/llm/finetune.py`, `tests/test_finetune.py`, `experiments/protocol/ft1_run.py`)

- *Why:* the owner asked for fine-tuning that runs by itself. `python -m kansai.llm.finetune --model K --data D --out RUN` plans the run for this machine, then:
  - splits documents by hash into training, held-out (early stopping) and test (judged only at the end);
  - runs the frozen layers below the adapted ones once, layer by layer over all windows, in batch-invariant normal mode, so each frozen weight is read once and their output is the model's own;
  - trains LoRA adapters (rank 16, alpha 32) on the top layers' attention and shared-expert projections in exact mode, so gradients are exact, differentiating through the frozen routed experts and the routing weights;
  - checkpoints every 5 steps and resumes bit for bit, waits out memory pressure, and stops when held-out loss stops improving (3 evaluations without gain), at its step limit or its time budget.
- *Prior art, searched 2026-11-05:* slowllama fine-tuned Llama-2-era models with LoRA from SSD on Macs. Kimi K2 has been run (not tuned) from SSD on a 128 GB MacBook at about 0.005 tokens/s (one blog). I found no fine-tune of Kimi K2 on one Mac, and none of a 1 T model replayable bit for bit. Not new as a method (LoRA, frozen-feature caching); new, as far as I found, as this demonstration.
- *Development checks, not results:* `tests/test_finetune.py` on the tiny K2 fixture.
  - The frozen output equals the model's own.
  - All adapters' gradients match central differences (worst 0.64 % relative).
  - Training lowers held-out and test loss.
  - Two runs, and a run stopped after step 5 and rerun, give the same bits at all 12 steps.
  - Saved adapters load into the model for generation.
- *Data:* KansaiML's own documents as of this freeze, copied read-only to `~/KansaiData/ft1/data/` (DEVLOG, KANSAI_PROTOCOL, ODYSSEUS, README, RESULTS; SHA-256s in `~/KansaiData/ft1/data.sha256`).
  - They were written after K2 was trained, so K2 hasn't seen them.
  - They are split into documents at level-2 headings. By SHA-256 mod 100: below 10 held out, 10–19 test, the rest training.
  - Caps: 16,384 training tokens (32 windows of 512), 2,048 held-out and 2,048 test.
  - Training and test are different sections of the same documents, so this measures adaptation to a domain, not to new facts.
- *Run:* K2-Instruct UD-Q2_K_XL. The fine-tuner's own plan, with no settings changed but the data, caps and splits, and `--stop-after 6`. Then the same command again, which resumes and runs to its own stop. Then `ft1_run.py replay` (run B: the same plan, windows and frozen output, the first 12 steps uninterrupted), and `ft1_run.py check`, a fresh process.
- *Bar. All must hold to PASS:*
  - (a) The frozen output for training window 0 is byte-identical to K2's own input of the first adapted layer in a one-call batch-invariant prefill of that window.
  - (b) Test loss with the best adapters is at least 1.0 % below test loss without them, both through the trained path.
  - (c) The run, stopped after step 6 and resumed, has the same state hashes at steps 1–12 as run B.
  - (d) In K2's normal forward (batch-invariant, int8), test window 0's loss is lower with the best adapters than without.
  - (e) Peak footprint at most 6 GB.
- *Reported, not judged:*
  - the plan it chose (adapted layers, steps);
  - the time of the frozen part and of a step;
  - the held-out curve and why it stopped;
  - a greedy continuation of test window 0's first 64 tokens with and without the adapters.
- *Limits:*
  - One Mac (across Macs, VC1 bar B).
  - A small amount of text, and a few top layers.
  - The adapters train on float activations, while normal use runs int8 activations, so the two give close, not equal, losses.
  - Gradients through the router's choice of experts are zero, as in any MoE training.
- *First attempt, 11:08–12:55, void (my bug):*
  - The frozen part ran (60 layers over 40 windows in 99 minutes) and training began. The held-out loss went from 2.5968 before training to 2.5661 at step 8.
  - By step 14 the training process's own footprint was 15.5 GB, over bar (e)'s 6 GB, and swap reached 10.4 GB. The fine-tuner's guard paused at that swap, then carried on when swap dipped below its limit, and I stopped it.
  - The cause: `causal_softmax`'s backward captured its own output, so its graph node owned the tensor that owned the node. That cycle never freed, and it kept each step's whole graph alive. Softmax had been fixed this way long ago; causal softmax hadn't. The fine-tune test was too small to show it.
  - The fix is a detached capture, as in softmax. `tests/test_memory_leak.py` now covers it: it fails on the old build with 1,327 MB of growth and passes on the new one. The fine-tune test gives the same state hashes as before the fix, and default mode's six digests are unchanged.
  - Two more changes, both from this attempt and neither touching arithmetic. The fine-tuner now stops with a checkpoint if its own footprint passes its plan's budget (6 GB), since that means a leak, not a busy machine. And after a pause it waits for swap to fall 1 GB below the limit.
  - The frozen output is kept: it was computed without gradients, so the bug can't have touched it, and bar (a) checks it against K2 itself in a fresh process on the new build.
  - Training reruns from step 0 under the same plan, stopped after step 6 and resumed as frozen.
  - *Reported:* whether the rerun's state hashes at steps 1–14 equal the first attempt's (`~/KansaiData/ft1/run/attempt1/`). They should, since the bug kept memory, not changed arithmetic.

*FT1 run, 2026-11-05: frozen part 11:08–12:48 (first attempt), training 12:58–13:28, run B 13:28–13:32, check 13:32–14:29: **PASS**.* Results in `results/ft1/ft1.json`, `~/KansaiData/ft1/run/` (plan, log, state, best adapters) and `~/KansaiData/ft1/run_b/`.

| Bar | Measured | Met |
|---|---|---|
| (a) frozen output = K2's own | training window 0: byte-identical to the input of layer 60 in a one-call batch-invariant prefill (a fresh process, new build, 705 s) | yes |
| (b) test loss ≥ 1.0 % lower with the adapters | **2.7844 → 2.5618, 8.0 % lower** on the 4 test windows, which nothing was chosen on | yes |
| (c) stopped after 6 and resumed = run B | state hashes identical at all 12 compared steps. Also, the rerun's steps 1–14 equal the void first attempt's, step for step | yes |
| (d) lower in normal use | test window 0 through K2's normal forward: 2.6717 without, 2.4495 with the adapters | yes |
| (e) peak footprint ≤ 6 GB | training 5.71 GB (both processes), run B 5.69 GB, check 3.83 GB | yes |

- *Reported:*
  - The fine-tuner's own plan:
    - it adapted layer 60 only, since one layer's 6.9 GB of experts fit half the 16.1 GB free and two didn't;
    - LoRA rank 16 on q_a, q_b, kv_a, o and the shared expert;
    - up to 128 steps of 2 windows, evaluated every 8.
  - The frozen part, 60 layers over 40 windows of 512 tokens (20,480 tokens), took 99 minutes: about 95 s a layer, 0.29 s a token for the whole depth, each weight read once.
  - Training took 28 minutes for 120 steps (14 s a step).
  - Held-out loss: 2.5968, then every 8 steps 2.5661, 2.4753, 2.4262, 2.3976, 2.3892, 2.3673, 2.3632, 2.3586, 2.3587, 2.3533, 2.3695, **2.3530** (step 96), 2.3661, 2.3593, 2.3603. It stopped after three evaluations without gain.
  - A greedy continuation of test window 0's first 64 tokens (a DEVLOG section on `index_select`):
    - without the adapters, K2 wrote "…This is a problem for embedding layers…";
    - with them, "…`index_select` is the first op to pick a tensor apart by a list of positions…", closer to how these documents write.
- *What it shows:* on one 24 GB Mac, Kimi K2 (1.03 T parameters) was fine-tuned by one command that planned, ran, evaluated and stopped itself. Text it had never seen got 8 % lower loss. A run stopped and resumed gave the same bits as one never stopped, and the frozen layers' output was exactly K2's own. Two hours in all.
- *Not shown:*
  - more than one adapted layer;
  - any task beyond lower loss on similar text;
  - another machine (VC1 bar B).
  - The first attempt was void (my leak); the rerun reproduced its 14 steps exactly.

**MP1a — GPT-2 small trained from scratch: KansaiML against MLX and PyTorch-MPS, for speed, memory and quality. FROZEN 2026-11-05 22:35 CET, before any measured run** *(Stamped 22:40 at first, a mistake, corrected 2026-11-06: this entry and `results/mp1a/frozen.sha256` were written at 22:35:43, and the runs were started at 22:35:58.)* (`experiments/protocol/mp1_gpt2.py`, `run_mp1a.sh`, `mp1a_analyze.py`)

- *Why:* F1 compared speed alone, on 3 M and 17 M parameter models. A claim that Kansai is an alternative on a Mac needs a real model's size, its memory and the quality of its training, against the two frameworks people would use instead. This is MP1's first part. MP1b (a pretrained model fine-tuned in all three) and MP1c (a model only Kansai fits) are frozen separately, before their runs.
- *Model and data:* GPT-2 small's shape, 124 M parameters:
  - 12 pre-LN blocks of width 768, 12 heads of 64, a GELU MLP of 3,072 (exact erf in all three), learned positions, sequences of 1,024;
  - attention projections without biases; MLP and output layer with biases;
  - the vocabulary padded from 50,257 to 50,304 (nanoGPT's padding; the extra rows are never a target).

  The initial weights come from numpy with the seed and are loaded into all three, so every run starts from the same bits. The data is GPT-2 BPE tokens of WikiText-103's training text (the first 100 MB, 23.2 M tokens), in batches of 4 × 1,024 at offsets drawn from the seed: the same batches in all three.
- *Optimizer:* AdamW (lr 3e-4, betas 0.9/0.95, eps 1e-8, weight decay 0.1 on every tensor) and clipping to norm 1.0, identical in all three.
- *Judged arms:* each framework's standard bfloat16 recipe, with its own fused attention:
  - **Kansai:** bfloat16 parameters with a float32 master (`Module.to(bfloat16)`, AdamW `precision="master"`), steps 1–4's kernels, `KANSAI_CACHE_MB=0`;
  - **MLX 0.29.3:** bfloat16 parameters and optimizer state (`model.set_dtype`, as mlx-lm trains), the training step under `mx.compile` (MLX's recommended fast path), `mx.fast.scaled_dot_product_attention`;
  - **PyTorch 2.8.0 on MPS:** float32 parameters with `torch.autocast(bfloat16)`, `F.scaled_dot_product_attention`. `torch.compile` isn't used: it isn't a standard path on MPS.
- *Runs:* seeds 1, 2 and 3; 300 steps each, then the validation loss on 65,536 held-out tokens of WikiText-103's validation text (16 fixed windows, the same in every run). One run per fresh process, the arms' order rotated per seed, the other large process stopped, nothing else training.
- *Measured:* each step's loss; each step's time after the first 3 (a step ends by reading its loss, which waits for the GPU); peak memory after step 3, by each framework's own count of live allocations with its allocator's cache excluded:
  - Kansai: `storage_bytes()` peak, which also counts buffers waiting for queued GPU work;
  - MLX: `get_peak_memory()`;
  - PyTorch: `current_allocated_memory()` sampled after every module's forward, every gradient, the loss, backward and the optimizer step. MPS has no peak API, so this is a lower bound, which favours PyTorch.

  Also recorded, not compared: the process's lifetime peak physical footprint, which counts MLX's and PyTorch's GPU memory but not the pages of Kansai's buffers that only the GPU has touched.
- *Bars (all must hold for **PASS**):*
  1. **Speed:** Kansai's step time (median over seeds of each run's median) ≤ 1.25 × the faster other arm's, i.e. at least 0.8× its speed, F1's bar.
  2. **Memory:** Kansai's peak live memory (the largest over seeds) ≤ 0.8 × the lower of the other two arms'.
  3. **Quality:** Kansai's validation loss (mean over seeds) ≤ 1.01 × the better of the other two arms' means, F2's 1 %.
  4. Every loss finite.

  A run whose swap use grows by more than 1 GB is void and rerun once; void twice, its arm is reported as not fitting and the bars it enters fail.
- *Reported, not judged:* MLX's bf16 arm without `mx.compile` (F1's setup), and all three in float32 (MLX compiled), 30 steps, seed 1.
- *Seen before freezing (smoke runs, 5–10 steps, seed 1, not results):*
  - Kansai: 0.82–0.83 s per step, 4.59 GB;
  - MLX compiled: 0.75–0.76 s, 7.62 GB;
  - MLX uncompiled: 0.85 s, 7.52 GB;
  - PyTorch: 1.13 s, at least 9.72–9.86 GB.

  The speed and quality bars are F1's and F2's, fixed before those smoke runs; the memory bar (0.8×) is new.
- *Limits:*
  - one model shape and one machine (M4 Pro, 16-core GPU, 24 GB);
  - 300 steps show early training, not converged models;
  - the three bf16 recipes differ (a float32 master, pure bfloat16, autocast over float32 weights): that is part of what's compared, not controlled;
  - the frameworks count memory differently.

*MP1a run 2026-11-05 22:36–23:20 CET: **PASS** on all three bars.* Nine judged runs and four reported ones, each in a fresh process, the arms' order rotated per seed. Verdict in `experiments/protocol/results/mp1a/mp1a_verdict.json`; the scripts' SHA-256 at freezing in `results/mp1a/frozen.sha256`.

| bf16, seeds 1–3 | Kansai | MLX, compiled | PyTorch-MPS |
|---|---|---|---|
| step (median of medians) | 0.813 s | **0.742 s** | 1.109 s |
| tokens per second | 5,036 | **5,522** | 3,693 |
| peak live memory (largest) | **4.28 GB** | 7.10 GB | ≥ 9.18 GB (sampled) |
| validation loss (mean) | 6.4892 | 6.5217 | **6.4887** |
| by seed | 6.4994, 6.4787, 6.4895 | 6.5348, 6.5108, 6.5197 | 6.4990, 6.4785, 6.4886 |
| footprint, reported | 2.75 GB | 10.22 GB | 15.16 GB |

1. **Speed: PASS.** Kansai's step is 1.097 × compiled MLX's (bar ≤ 1.25), so Kansai runs at 0.91 × its speed. It is 1.36 × faster than PyTorch-MPS.
2. **Memory: PASS.** 0.60 × MLX's peak (bar ≤ 0.8), and at most 0.47 × PyTorch's lower bound.
3. **Quality: PASS.** Kansai's validation loss is 1.00008 × PyTorch's (bar ≤ 1.01). MLX's pure-bfloat16 recipe ends 0.50 % above both.
4. **Every loss finite: PASS.**

- *Reported, not judged (seed 1, 30 steps):*
  - MLX bf16 without `mx.compile`: 0.874 s, 7.00 GB. Kansai is 1.07 × faster than it, as F1 measured MLX.
  - float32: Kansai 1.145 s and 13.01 GB; MLX compiled 1.096 s and 11.90 GB; PyTorch-MPS 1.169 s and at least 10.46 GB. Kansai's float32 is the most memory-hungry of the three: its GPU path keeps buffers until queued work completes, and float32 products go through MPS.
  - MLX's float32 run was void at its first attempt (swap grew by more than 1 GB) and valid at its second, as the void rule provides.
- *How much this shows:*
  - one shape, one machine, 300 steps;
  - Kansai and PyTorch keep float32 weights, MLX's bf16 recipe doesn't, and that, not arithmetic, is the likeliest cause of MLX's 0.5 %;
  - PyTorch's memory is a lower bound, so its gap to Kansai may be larger;
  - the speed gap to compiled MLX is about 10 %, and Kansai's products and attention kernels (DEVLOG, compiler steps 2–4) are the place to close it.
- *Correction, found 2026-11-05 23:30 CET while preparing MP1b, before any MP1b run:* MLX's `AdamW` defaults to `bias_correction=False`, which `mp1_gpt2.py` didn't override. So MLX's arm did **not** run the optimizer the frozen text calls identical: without bias correction its first steps are about 3× larger. This touches only MLX's losses. Speed and memory are unaffected, and the quality bar was decided against PyTorch, whose optimizer matched. So MP1a's verdict stands. But MLX's 0.50 % can't be put down to its pure-bfloat16 recipe alone. MLX's arm is rerun with bias correction (`--mlx-bias-correction`, added to `mp1_gpt2.py` after MP1a; the frozen runs used the default), 3 seeds, as a reported addendum after MP1b's runs (`results/mp1a_mlxbc/`).
- *Addendum, run 2026-11-06 00:24–00:36 CET (reported, not judged):* MLX bf16, compiled, **with** bias correction, seeds 1–3, 300 steps, in fresh processes after MP1b. Validation loss 6.5371, 6.5150, 6.5206: a mean of **6.5242**, against 6.5217 without bias correction. That is 0.55 % above PyTorch's 6.4887 and Kansai's 6.4892. The optimizer setting explains none of MLX's gap; its pure-bfloat16 recipe, with no float32 master weights, remains the likeliest cause. Step 0.770 s (median of medians; the frozen runs' 0.742 s), peak live memory 7.10 GB as before. MP1a's verdict is unchanged.

**MP1b — A pretrained model, Qwen2.5-0.5B, fine-tuned with LoRA: KansaiML against MLX and PyTorch-MPS. FROZEN 2026-11-05 23:41 CET, before any measured run** (`python/kansai/hf.py`, `core.lora_linear`, `experiments/protocol/mp1_qwen.py`, `run_mp1b.sh`, `mp1b_analyze.py`)

- *Why:* what most people do with a Mac and a language model is adapt a pretrained one with LoRA (MLX's mlx-lm and PyTorch's peft are the usual tools). MP1a trained a model from scratch; this checks Kansai on a real checkpoint, through `kansai.hf`, written for it.
- *Model and data:*
  - Qwen2.5-0.5B (Hugging Face safetensors, bfloat16, SHA-256 88c14255…): 24 layers, width 896, 14 query heads sharing 2 key/value heads, SwiGLU of 4,864, RMSNorm, rotary positions (theta 1e6), q/k/v biases, tied embedding, vocabulary 151,936;
  - its own tokens of WikiText-103 (training: the first 20 MB of text, 4.84 M tokens; validation: all of it, 262 K tokens);
  - batches of 4 × 512 at offsets drawn from the seed; the validation loss on 16 fixed windows of 4 × 512 tokens, before training and after.
- *Adapters and optimizer:*
  - base weights bfloat16 and frozen;
  - LoRA of rank 8 and alpha 16 (scale 2) on all seven projections of all 24 layers (168 adapters);
  - A drawn in ±1/sqrt(in) from numpy with the seed and loaded into all three frameworks, B zero, so every run starts from the checkpoint;
  - AdamW over the adapters (lr 2e-4, betas 0.9/0.999, eps 1e-8, no weight decay), **with bias correction in all three** (MLX's set explicitly, see MP1a's correction), clipping to norm 1.0;
  - the loss is mean cross-entropy over every position, in float32.
- *Arms:* each framework's standard LoRA setup.
  - **Kansai:** `kansai.hf.load(..., lora=...)` on the GPU in bfloat16, adapters bfloat16 with a float32 master, `KANSAI_CACHE_MB=0`.
  - **MLX 0.29.3 with mlx-lm 0.29.1:** its Qwen2 model and `LoRALinear` (adapters float32, as mlx-lm makes them), the step under `mx.compile` as mlx-lm's trainer does.
  - **PyTorch 2.8.0 on MPS:** transformers 4.57.6 (`attn_implementation="sdpa"`) and peft 0.17.1 (adapters float32, peft's default for a bfloat16 base).
- *Runs:* seeds 1–3, 200 steps each, one run per fresh process, the arms' order rotated per seed, the other large process stopped. Measured as MP1a: step times after the first 3, peak live memory by each framework's own count (PyTorch's a sampled lower bound), footprint and swap.
- *Bars (all must hold for **PASS**):*
  1. **Speed:** Kansai's step ≤ 1.25 × the faster other arm's.
  2. **Memory:** Kansai's peak live memory ≤ 0.8 × the lower other arm's.
  3. **Quality:** Kansai's validation loss after training (mean over seeds) ≤ 1.01 × the better other arm's.
  4. **Correctness:** Kansai's validation loss before training (the checkpoint itself) within 0.5 % of PyTorch's. transformers is Qwen2's reference implementation, so this checks `kansai.hf`.
  5. **Finite:** every loss finite.
- *Void rule:* a run whose swap use grows by more than 1 GB is void and rerun once.
  - If Kansai's arm is void twice, every bar fails.
  - If MLX's or PyTorch's is, that arm is reported as not fitting beside this machine's other memory use, and bars 1–3 use the other arm. Bar 4 then needs PyTorch, so it fails if PyTorch's arm doesn't fit.
- *Seen before freezing (smoke runs, 6–10 steps, seed 1, not results):*
  - Kansai, first version: 1.40 s per step and 8.60 GB. That led to two changes before this freeze:
    - autograd nodes now refer to their inputs by storage-free twins, so intermediates nobody saved are freed (6.2 GB of activations became 2.5 GB, with VC1's digests and the bf16 training hashes unchanged);
    - `core.lora_linear` fuses a LoRA projection into three products, bit-identical to the separate ops.
  - Kansai, after them: 1.245 s, 4.82 GB.
  - MLX: 1.04–1.06 s, 10.78 GB; without bias correction its loss fell faster, with it 2.7288 after 10 steps against Kansai's 2.7294.
  - PyTorch: 1.50–1.55 s, at least 9.90 GB; one 10-step run grew swap by 1.1 GB.
  - The checkpoint's validation loss: Kansai 2.82975, MLX 2.82958, PyTorch 2.83018.
  - Separately, Kansai's float32 logits matched transformers' to a relative 1.5e-5, top-1 agreement 100 %. In bfloat16 Kansai and transformers both differ from float32 by about the same: 0.142 and 0.148 maximum relative, 97.3 % and 97.7 % top-1, losses within 0.03 %.

  The bars repeat MP1a's, set before these smoke runs. Bar 4 is new.
- *Limits:*
  - one model and one machine; 200 steps of LoRA adapt a model, they don't converge it;
  - the arms' adapter precisions differ (bfloat16 with a float32 master against float32), as each framework's default does;
  - PyTorch's memory is a lower bound;
  - Kansai's rank-8 products are skinny (8 columns), which its product kernel tiles wastefully: the likeliest place a speed gap would be.

*MP1b run 2026-11-05 23:42 – 2026-11-06 00:24 CET: **PASS** on all five bars.* Nine runs, none void, each in a fresh process, the arms' order rotated per seed, the other large process stopped. The four frozen files' SHA-256 were checked against `results/mp1b/frozen.sha256` before the analysis. Verdict in `experiments/protocol/results/mp1b/mp1b_verdict.json`. Memory below is in GB of 2³⁰ bytes, as in MP1a.

| Qwen2.5-0.5B LoRA, seeds 1–3 | Kansai | MLX, compiled | PyTorch-MPS |
|---|---|---|---|
| step (median of medians) | 1.210 s | **1.047 s** | 1.485 s |
| tokens per second | 1,692 | **1,956** | 1,379 |
| peak live memory (largest) | **4.49 GB** | 10.04 GB | ≥ 9.22 GB (sampled) |
| validation loss before (the checkpoint) | 2.8297 | 2.8296 | 2.8302 |
| validation loss after (mean) | **2.5898** | 2.5903 | 2.5909 |
| by seed | 2.5890, 2.5881, 2.5922 | 2.5892, 2.5883, 2.5933 | 2.5900, 2.5895, 2.5931 |
| footprint, reported | 2.57 GB | 11.25 GB | 15.08 GB |

1. **Speed: PASS.** Kansai's step is 1.156 × compiled MLX's (bar ≤ 1.25), so Kansai runs at 0.87 × its speed. It is 1.23 × faster than PyTorch-MPS.
2. **Memory: PASS.** 0.49 × the lower other arm's peak (PyTorch's lower bound; bar ≤ 0.8), 0.45 × MLX's.
3. **Quality: PASS.** Kansai's validation loss is 0.9998 × the better other arm's (MLX's; bar ≤ 1.01). All three are within 0.04 % of each other, and the seeds rank the same way in every arm.
4. **Correctness: PASS.** The checkpoint's validation loss in Kansai is within 0.015 % of transformers' (bar ≤ 0.5 %).
5. **Every loss finite: PASS.**

- *How much this shows:*
  - one model and one machine, 200 steps;
  - the losses agree to the fourth digit in all three frameworks, so this checks that Kansai trains the same thing, not that it trains better;
  - Kansai's adapters are bfloat16 with a float32 master, the others' float32;
  - PyTorch's memory is a lower bound;
  - PyTorch's seed-1 run grew swap by 0.73 GB, under the 1 GB void limit.
- *The speed gap:* Kansai's gap to compiled MLX is 16 % here, against 10 % on GPT-2 (MP1a). That is consistent with the skinny rank-8 products named in the limits, but no profile was taken during the runs, so the cause is not measured.

**CR1 — Crowd training on machines that never see each other, every worker checked by replay. FROZEN 2026-11-05 23:52 CET, before any CR1 run** (`experiments/protocol/cr1_crowd.py`, `make_cr1_kit.sh`, `.github/workflows/cr1.yml`)

- *Why:* the owner asked how crowd training could be shown without a second Mac. R6 asks for it; VC3 showed a referee catching a cheat by replaying one step, inside one process. CR1 runs one round of it across separate machines: GitHub's macOS runners (Apple M1 virtual machines), each a worker that sees only the published start and its data, with this M4 Pro as the reference. Nothing is pushed or run there until the owner pushes the kit.
- *The round* (`cr1_crowd.py`, details in its docstring):
  - **Model, step and mode:** VC1's, unchanged — MX1's dense model (`x1_train.py`), DL1's step (`dl1_train.py`), on the CPU with fixed-order products, from VC1 bar B's frozen package (`vc_fixed2`, copied from `vc1b_kit.tar.gz`). AdamW at a constant 1e-3.
  - **Start:** the model after one warm-up step (so Adam's moments aren't zero), published with its SHA-256.
  - **Workers:** 4. Each trains 16 steps on its own quarter of VC1's tokens. Its batches are drawn from (seed, worker, step).
  - **Claim:** the hash of the worker's state after every step, its losses and its final state.
  - **Cheat:** worker 3 is lazy. It trains every step on half its batch and claims the whole.
  - **Checks:** drawn after all four claims are published, from their hash: 4 of each worker's 16 steps. Each worker then reveals the states before its drawn steps, recomputed from the start.
  - **Acceptance:** a worker is accepted only if:
    - every revealed state has its claimed hash;
    - every drawn step, replayed by the coordinator, gives the claimed next hash;
    - its final state has the claimed final hash.
  - **Outcome:** the accepted final weights are averaged in worker order (float64, rounded to float32), and the outcome is its SHA-256.
  - **What crosses between machines:** only npz arrays and JSON, never code.
- *Bars:*
  - **L1, on this machine** (`make_cr1_kit.sh`, every role in its own process): workers 0–2 accepted, worker 3 rejected on every drawn step. This is the reference outcome.
  - **L2, on this machine:** workers and reveals with `KANSAI_FIXED_SME=0` (the NEON kernel an M1 has), the challenge and combine with SME. **Same outcome hash as L1.** This shows a second kernel, not a second machine.
  - **CR1 (PASS), on the runners** (`cr1.yml`, once the owner pushes and starts it):
    - the four claims, the challenge and the reveals are made on separate runners, and combined on a fifth;
    - workers 0–2 accepted and worker 3 rejected;
    - the outcome hash identical to L1's.

    If the runners' outcome differs, or an honest worker is rejected, CR1 fails. The report then names the first step whose replay differed, and the machines involved.
- *What a pass shows:* untrusted machines can each train part of a round out of sight, and their work can be checked at the cost of a few steps each. A worker that skips work is caught. The combined result is the same bits a single machine would compute, so anyone can recompute it.
- *What it doesn't show:*
  - speed or a quality gain: 16 steps on 4 small virtual machines;
  - more than one round, or a network beyond GitHub's artifact store;
  - a cheat subtler than laziness. A worker that fakes f of its 16 steps escapes 4 checks with probability C(16 − f, 4) / C(16, 4): 75 % for one step, 27 % for four.
  - Also, the runners are one chip generation (M1). Every worker there is the same kind of machine, though not this one.
- *Prior art:* refereed delegation for training, with bitwise reproducibility across hardware, is Verde with RepOps (Arun et al., 2025, Gensyn). DiLoCo and INTELLECT-1 train across machines without checking each other's work. Proof-of-Learning (Jia et al., 2021) also checks training by spot recomputation. CR1 is that idea on Macs with Kansai's fixed-order mode, not a new idea. Never call it a first.
- *Clarified 2026-11-06 00:38 CET, after L1 and L2's first run and before any runner run: the start is published as its hash.* The first kit was 80 MB, almost all of it the start's weights and Adam state, too large for the repository. Every machine now recomputes the start from the frozen package (VC1's model at its seed, one warm-up step) and must get the published `start_hash`, or it stops. That is one more check that the machine computes the same bits. Nothing else changed. Artifacts are kept 1 day instead of 3. Hashes at freezing are in `results/cr1/frozen.sha256`, after this change in `clarified.sha256`. The first build's results are kept in `results/cr1/first_build/` (kit `a9c4e4f9…`); they are identical to the second's.

*CR1's local bars, run 2026-11-06 00:36–00:41 CET (kit `90b5da6d…`, 3.0 MB): **L1 PASS, L2 PASS.** The runner bar is not run yet: it waits for the owner's push.*
- **L1** (every role in its own process, on SME):
  - workers 0–2 were accepted;
  - worker 3, the lazy one, failed replay on all 4 of its drawn steps (1, 3, 4, 14) and was rejected.
  - Outcome `1137ef31aba32742…`: this is the reference the runners must reproduce.
- **L2** (workers and reveals on NEON, the challenge and combine on SME): every worker's 17 claimed hashes and 16 losses were identical to L1's, the same checks were drawn, and the same workers were accepted. **Same outcome hash.**
- **The start on NEON:** a fresh NEON process recomputed the start to the published hash, `5da35913…`.
- *Reported:*
  - the honest workers' training loss fell from about 8.79 to 7.25–7.29 over their 16 steps;
  - building the kit and running L1 and L2 took about 2.5 minutes together on the M4 Pro.

**MP1c — A model only Kansai fits: Qwen2.5-3B fine-tuned with LoRA on a 24 GB Mac, KansaiML against MLX and PyTorch-MPS. FROZEN 2026-11-07 11:01 CET, before any measured run** (`experiments/protocol/mp1c_qwen.py`, `run_mp1c.py`, `mp1c_analyze.py`; MP1b's `mp1_qwen.py` and `python/kansai/hf.py` unchanged, their hashes and the compiled `_core` library's in `results/mp1c/frozen.sha256`)

- *Why:* MP1b found that Kansai's LoRA step needs 0.45 × MLX's memory. The owner's first users fine-tune big models on their own Macs, so the question is what that buys: a model that the other frameworks' standard setups can't fine-tune on the same Mac. MP1a named this part when it was frozen.
- *Machine:* the M4 Pro with 24 GB.
  - macOS lets the GPU use at most 16 GiB of that (Metal's recommended working set). That rules out a 7B model for every framework: its bfloat16 weights alone are 14.2 GiB.
  - The other large process is stopped and the owner's other apps are closed (Safari alone held about 11 GB). Only the Claude app, Finder and Terminal stay open.
  - Each run starts only when at least 17 GB is available, and the figure is recorded. (As clarified below, before any measured run: memory that no program holds.)
- *Model:* Qwen2.5-3B (Hugging Face `Qwen/Qwen2.5-3B`, bfloat16 safetensors, SHA-256 `f9558df9…` and `51410930…`, kept on the external SSD).
  - Licence: the Qwen Research License, accepted by the owner for this test. The model is not redistributed.
  - Architecture: 36 layers, width 2,048, 16 query heads sharing 2 key/value heads, SwiGLU of 11,008, a tied embedding.
  - Data: its tokenizer is byte-identical to Qwen2.5-0.5B's, so MP1b's token files are used unchanged.
- *Recipe:* MP1b's, with only the model and the length changed.
  - Adapters: LoRA of rank 8 and alpha 16 on all seven projections of all 36 layers (252 adapters); A shared from numpy, B zero.
  - Optimizer: AdamW with bias correction in every arm, clipping to norm 1.0.
  - Batches of 4 × 512 tokens; the validation loss on MP1b's 16 windows, before training and after.
  - **100 steps, seed 1.** One seed is enough because whether a setup fits doesn't depend on it, and the day's time is limited.
- *Arms:*
  - **Standard:** MP1b's three functions in `mp1_qwen.py`, not edited: Kansai; MLX 0.29.3 with mlx-lm 0.29.1, compiled; PyTorch 2.8.0 with transformers 4.57.6 and peft 0.17.1. None uses gradient checkpointing, which is off by default in mlx-lm's trainer and in transformers.
  - **Checkpointing:** MLX with mlx-lm's `grad_checkpoint` on every decoder layer, which is what its `--grad-checkpoint` does. PyTorch with transformers' `gradient_checkpointing_enable(use_reentrant=False)`. These show what the others need in order to fit, and they give the quality reference.
- *Runs* (`run_mp1c.py`):
  - one fresh process per run;
  - order: the checkpointing arms first, then Kansai, then the standard MLX and PyTorch arms. A run that overflows memory pushes other programs into swap, which would disturb the runs after it;
  - a watchdog stops a run when swap has grown by more than 1 GB since the run started, or after 45 minutes;
  - a run that is stopped, fails, or ends with more than 1 GB of new swap (MP1b's void rule) is tried once more;
  - **an arm fits when one of its two attempts completes within these limits.**
- *Bars (all must hold for **PASS**):*
  1. **Kansai fits:** its standard arm completes.
  2. **The others' standard setups don't fit:** neither MLX's nor PyTorch's standard arm completes in either attempt. If one does, it is compared with Kansai as in MP1b and reported, and MP1c fails.
  3. **Correctness:** Kansai's validation loss on the checkpoint is within 0.5 % of PyTorch's. PyTorch's comes from its standard arm, which measures it before training starts, or from its checkpointing arm if the standard one stopped before that.
  4. **Quality:** Kansai's validation loss after training is at most 1.01 × the best of the other arms that completed (same seed, same batches). If no other arm completed, Kansai's validation loss must fall.
  5. **Finite:** every loss of every completed run is finite.

  *Reported, not judged:* step times, peak live memory, footprint and swap, and how far each stopped run got and why. Speed is not a bar, because the smoke runs below showed it.
- *Seen before freezing (smoke runs of 6 steps, seed 1, through the same watchdog; not results):*
  - **Kansai, standard, with the owner's apps open** (10.3 GB free, inactive or speculative): swap grew by 3.3 GB in the first step and the watchdog stopped the run. That is why the apps were closed and the 17 GB rule was added.
  - **Kansai, standard, with the apps closed** (17.8 GB by the same measure): 5.90 s per step, peak live 14.15 GiB, no new swap. Checkpoint loss 2.34746.
  - **MLX with checkpointing:** 6.90 s per step, peak 12.48 GiB, footprint 15.46 GiB. Checkpoint loss 2.34733.
  - **PyTorch with checkpointing:** 9.57 s per step, peak at least 8.59 GiB (sampled), footprint 12.94 GiB. Checkpoint loss 2.34755.
  - The six training losses agree to the third decimal in all three arms.
  - The standard MLX and PyTorch arms were **not** smoke-tested: whether they fit is the result.
- *Limits:*
  - one machine, one model, one seed, 100 steps;
  - "fits" means this Mac's 24 GB with only the Claude app, Finder and Terminal open. On a Mac with more memory, the others' standard setups may well fit;
  - with checkpointing, MLX and PyTorch do fit, MLX in less memory than Kansai. The claim is about standard setups, and the speed of each way to fit is reported;
  - Kansai's own checkpointing is not tested, because it isn't needed to fit;
  - MLX can also fine-tune a 4-bit copy of the model (QLoRA). That changes the model, so it is not tested here.
- *Clarified 2026-11-07 11:08 CET, before any measured run: what the 17 GB gate counts.*
  - **What happened:** the first start (11:01) waited 5 minutes and stopped the queue before its first run, at 16.6 GB.
  - **Why:** the gate counted only free, inactive and speculative pages. So 4.67 GB of cached files, mostly the model itself (read during the smoke runs), counted as used, although macOS drops cached files on demand without swapping.
  - **The fix:** the gate now counts memory that no program holds: the machine's 24 GB minus app (anonymous), wired and compressed memory. It stood at 17.87 GB.
  - **What else changed:** each run also records the old measure (`free_inactive_mb_start`). The threshold, the watchdog, the arms and the bars are unchanged. `run_mp1c.py`'s new hash is in `frozen.sha256`, and the stopped start's log is kept as `progress_stopped_1101.log`.

*MP1c run 2026-11-07 11:07–11:53 CET: **PASS** on all five bars.* Seven runs: five arms, two of them twice. The driver checked the frozen files' SHA-256 before starting; afterwards the Python files still matched (the library was rebuilt after the runs, for the speed work). Verdict in `experiments/protocol/results/mp1c/mp1c_verdict.json`. Memory is in GiB.

| Qwen2.5-3B LoRA, seed 1, 100 steps | Kansai | MLX | PyTorch-MPS | MLX + checkpointing | PyTorch + checkpointing |
|---|---|---|---|---|---|
| fits? | **yes** | no: both attempts overflowed in the first step | no: both attempts overflowed in the first step | yes | yes |
| how it ended | completed, no new swap | stopped at +1.41 and +1.25 GB of swap | stopped at +3.16 and +3.06 GB of swap | completed | completed |
| step (median) | **5.68 s** | — | — | 6.67 s | 9.24 s |
| tokens per second | **361** | — | — | 307 | 222 |
| peak live memory | 14.15 | — | — | **12.48** | ≥ 8.59 (sampled) |
| validation loss before (the checkpoint) | 2.34746 | 2.34733 | 2.34755 | 2.34733 | 2.34755 |
| validation loss after | **2.14201** | — | — | 2.14225 | 2.14221 |

Memory not held by any program when each run started: 17.6–20.7 GB (GB here are 2³⁰ bytes, as in MP1a and MP1b, the gate's 17 GB included).

1. **Kansai fits: PASS.** It completed on the first attempt.
2. **The others' standard setups don't fit: PASS.** MLX's and PyTorch's standard arms each overflowed during their first training step, on both attempts. Each had already measured the checkpoint's loss.
3. **Correctness: PASS.** Kansai's checkpoint loss is within 0.0036 % of PyTorch's (bar ≤ 0.5 %).
4. **Quality: PASS.** Kansai's loss after training is 0.99991 × the best other arm's, PyTorch with checkpointing (bar ≤ 1.01). All three that trained agree to 0.011 %.
5. **Every loss finite: PASS.**

- *Reported, not judged:*
  - Kansai's step, with nothing recomputed, is 1.17 × faster than MLX's with checkpointing and 1.63 × faster than PyTorch's.
  - MLX with checkpointing used less memory than Kansai: 12.48 against 14.15 GiB.
  - Kansai's arm ran on the library as frozen, from before the same day's product-kernel change (MP1d).
- *How much this shows:*
  - on this 24 GB Mac, at each framework's standard LoRA settings, Kansai fine-tunes Qwen2.5-3B and MLX and PyTorch-MPS don't;
  - to fit, MLX and PyTorch need gradient checkpointing, and then they are slower;
  - one model, one seed, 100 steps;
  - with more memory, or with checkpointing, the others fit too. So the claim is "fits by default, and faster than the others' way to fit", not "the only framework that can".

**MP1d — MP1b's comparison again, after the speed work: is Kansai's LoRA step now as fast as compiled MLX's? FROZEN 2026-11-07 12:25 CET, before any measured run** (`experiments/protocol/run_mp1d.py`, `mp1d_analyze.py`; MP1b's `mp1_qwen.py` and `python/kansai/hf.py` unchanged; their hashes and the compiled `_core` library's in `results/mp1d/frozen.sha256`)

- *Why:* in MP1b, Kansai's step was 1.156 × compiled MLX's (0.87 × its speed). Since then, development work changed only how the GPU computes, and every change was bit-identical (DEVLOG):
  - on 2026-11-06, the LoRA gradient's scale was folded into the product's loads, and SwiGLU got 4-wide kernels;
  - on 2026-11-07, the low-precision product kernel was changed in four ways: 16 values of k per tile instead of 32; the next tile's reads issued before the current tile's products; a swizzled grid; and a variant without bounds checks when the shape is a multiple of the tile.

  In development the step went from MP1b's 1.210 s to about 1.03 s. A claim against MLX needs its own frozen comparison, measured side by side.
- *Arms:* MP1b's Kansai and MLX arms, unchanged (`mp1_qwen.py`), on the same recipe: Qwen2.5-0.5B, LoRA of rank 8 on all 168 projections, batches of 4 × 512, 200 steps.
  - PyTorch-MPS is not rerun. MP1b's speed bar compares with the faster other arm, which was MLX, by 1.42 ×, and nothing on PyTorch's side has changed.
- *Runs* (`run_mp1d.py`):
  - seeds 1–3, one fresh process per run;
  - the arms' order alternated: Kansai first in seeds 1 and 3, MLX first in seed 2;
  - MP1b's void rule: a run whose swap grew by more than 1 GB is void and rerun once;
  - MP1c's gate (at least 17 GB held by no program), with the other large process stopped and the owner's other apps closed.
- *Bars (all must hold for **PASS**):*
  1. **Speed:** Kansai's step, the median of its three runs' medians, is at most 1.00 × MLX's, measured in the same session.
  2. **Same bits:** in every seed, Kansai's 200 training losses and both validation losses equal MP1b's frozen Kansai run of that seed exactly. This is what "the speed work changed no arithmetic" means.
  3. **Memory:** Kansai's peak live memory is at most 0.8 × MLX's (MP1b's bar 2, against MLX).
  4. **Finite:** every loss is finite.

  *Reported:* tokens per second; each framework's step against its own MP1b step (the machine's drift); whether MLX's losses also repeat MP1b's.
- *Seen before freezing (development, not results):*
  - Kansai's step was 1.027–1.047 s in today's 30-step runs, with the seed-1 losses over those 30 steps identical to MP1b's.
  - MLX has not been rerun today; its MP1b step was 1.047 s.
  - So bar 1 is close, and it could go either way.
- *Limits:*
  - one model and one machine;
  - this GPU's speed varies by about 5 % over a day, which is why the order alternates;
  - a pass shows parity on this workload, not a general speed lead. Per product shape in development, Kansai's kernel ran at 0.86–1.7 × MLX's rate. MLX's was up to 14 % faster on the largest product (the output layer's forward pass), and its own rate varied by up to 30 % between measurements.

*MP1d run 2026-11-07 12:25–12:50 CET: **PASS** on all four bars.* Six runs, none void, each in a fresh process, the order alternated as frozen. The frozen files' SHA-256 were checked before the runs and again after them, the library's included. Verdict in `experiments/protocol/results/mp1d/mp1d_verdict.json`.

| Qwen2.5-0.5B LoRA, seeds 1–3 | Kansai | MLX, compiled |
|---|---|---|
| step (median of medians) | **0.964 s** | 0.990 s |
| by seed | 0.968, 0.964, 0.960 | 0.990, 0.991, 0.990 |
| tokens per second | **2,125** | 2,068 |
| peak live memory (largest) | **4.49 GB** | 10.04 GB |
| validation loss after (mean) | **2.5898** | 2.5903 |
| step in MP1b | 1.210 s | 1.047 s |

1. **Speed: PASS.** Kansai's step is 0.973 × compiled MLX's (bar ≤ 1.00), so Kansai runs at **1.03 × MLX's speed**.
2. **Same bits: PASS.** In all three seeds, Kansai's 200 training losses and both validation losses equal MP1b's frozen runs exactly.
3. **Memory: PASS.** 0.45 × MLX's peak (bar ≤ 0.8).
4. **Every loss finite: PASS.**

- *Reported:*
  - Against its own MP1b step, Kansai is 0.80 × and MLX 0.95 ×. So the machine itself ran about 5 % faster than in MP1b (on a quiet machine, with the owner's apps closed), and roughly 16 % comes from Kansai's code.
  - MLX's losses also repeat MP1b's exactly in every seed: both frameworks are deterministic on this workload.
  - Memory and losses are unchanged from MP1b in both frameworks.
- *How much this shows:*
  - on this model and this machine, Kansai's LoRA step has gone from 0.87 × compiled MLX's speed to 1.03 ×, without changing a single bit of what it computes;
  - a 3 % lead is within this GPU's variation across a day, but it was measured side by side, in alternating order: Kansai was faster in every seed;
  - one model, one machine;
  - PyTorch-MPS was not rerun.

**Next round: PLANNED, NOT FROZEN (written 2026-11-05, after FT1)**

These six were proposed to the owner after PS1–FT1. Each gets its own frozen entry, bars included, before any code for it runs. The bars below are drafts and may change before freezing. Order is the recommended one.

- **SP1: exact speculative decoding for Kimi K2.**
  - *Why:* Kansai and llama.cpp both decode K2 at about 13 s a token here (R2), so Kansai has no speed lead. `kansai.llm.speculative` already has drafts (prompt lookup, a small model) and checks them in one pass. With batch-invariant mode, that pass gives the same bits as decoding one token at a time. BI1 already measured K2 checking 64 tokens in one call in 270 s, against 774 s one at a time.
  - *Draft bar:* logits bit-identical to plain batch-invariant decoding at every position. Time per token at least 1.3× lower on a prompt that repeats its context (editing code or a document). On free chat, time is reported, not judged. Acceptance rate reported per prompt.
  - *Prior art:* speculative decoding (Leviathan et al.; Chen et al.) and prompt lookup are not new. The claim is bit-identical output on a 1 T mixture-of-experts model on one laptop.
- **UL2: removing a document from a K2 fine-tune, provably.**
  - *Why:* in FT1 the frozen layers' output doesn't depend on the adapter, so removing a document needs no new frozen pass. Training is replayed from the first step that used the document, at about 14 s a step. UL1 showed on a small model that a forged removal fails under exact replay. UL2 would apply it to a 1 T model.
  - *Draft bar:*
    - FT1's run gets a lineage address chain;
    - the removal's result is bit-identical to a fine-tune that never had the document;
    - a verifier replaying a sampled segment accepts the honest removal;
    - it rejects a forgery after Zhang et al. (ICML 2024);
    - the cost is reported against retraining from scratch.
  - *Prior art:* SISA (Bourtoule et al., 2021), Thudi et al., Zhang et al. (ICML 2024), zkUnlearner. No source found using exact replay with a fixed batch schedule as the defense (searched 2026-11-04). Never call it a first.
- **BI2: batch invariance at no cost, then on by default.**
  - *Why:* BI1's only cost is decoding at 1.25× the time, because a single row goes through the grouped kernel. A single-row kernel that does the same float operations in the same order would remove it. Prompts are already 1.8× faster in the mode. After that, default mode could become batch-invariant. This changes the default bits once, under a new rule version, recorded in the changelog with the reason.
  - *Draft bar:*
    - the new single-row kernel gives bits identical to the grouped kernel's on every K-quant format;
    - decode time ≤ 1.05× default's on Qwen3 and K2;
    - all of BI1's identity checks still pass.
  - *Prior art:* batch invariance on CUDA (Thinking Machines, 2025; vLLM with TorchTitan, about 2.4× slower in its RL run; a NeurIPS 2026 MoE paper at 2.5 %). Not found for Apple chips or MLX.
- **FT2: K2's frozen pass computed by other machines, checked exactly.**
  - *Why:* FT1's 99-minute frozen pass is the bottleneck. It splits by window, with no communication between workers. Each helper computes the frozen output for its windows. A share of each helper's windows, chosen by SHA-256, is recomputed by another machine and compared byte for byte, as in J1. Helpers receive only data in fixed formats, never code.
  - *Draft bar:* the adapters trained from the helpers' output are bit-identical to FT1's. A helper that alters one window is caught at the rate the audit share predicts, and its windows are recomputed. On one Mac this shows correctness, not speed.
  - *Prior art:* Petals fine-tunes adapters across volunteers, and no verification of their contributions was found (searched 2026-11-05). AFTUNE (arXiv 2603.07466) audits cloud fine-tuning by spot-check recomputation.
  - *Limit:* each helper needs the 382 GB K2 file.
- **SW2: undoing what colluding servers did.**
  - *Why:* in SW1, the first lies of two colluding servers changed that run's output before an audit caught them. With receipts (VR1), every call those servers answered since the run began can be recomputed once they are caught.
  - *Draft bar:* with SW1's colluders and 5 % audits, the final output is bit-identical to the honest run. The recomputed calls are reported.
- **RA1: a map of how Macs round.**
  - *Why:* after VC1 bar B, the same fingerprint (`vc1_fingerprint.py`) would run on as many Mac models as people will run it on. Each result says which kernels give identical bits on that chip. MLX issue #3568 shows `mx.random.normal` differing between Apple chips, and no such table was found (searched 2026-11-04).
  - *Needs:* other people, and a place to collect results. The owner decides whether and where.

**Considered and not planned, because it has been done:**
- RL whose sampler and trainer give the same bits: vLLM with TorchTitan (2025), a later vLLM post (2026-10), and a NeurIPS 2026 MoE paper.
- Proving how a fine-tune was trained by spot-check recomputation: AFTUNE (2026), Proof-of-Learning (Jia et al., 2021), and Srivastava et al. (2024).

**L1 — A hyperzip library gives a model facts it doesn't have. FROZEN 2026-11-03, before any run** (`python/kansai/library.py`, `tests/test_library.py`, `experiments/protocol/l1_run.py`)

- *Why:* W1 showed hyperzip can't speed up hard-quantized weights. Text still compresses, and a fact a model can look up is a fact it doesn't need in its weights or need training for.
- *Corpus:* `wiki.train.raw` from WikiText-103, about 541 MB, split into documents by top-level heading, passages of 120 whitespace pieces, 256 per xz block, on the SSD.
- *Questions:* a seeded shuffle of the passages (seed 2033). From each, the first sentence of 8–40 words holding exactly one year from 1000 to 2029, with the year blanked; 1,000 for retrieval, the first 100 for the model. Nobody picks or edits them.
- *Retrieval:* BM25 on the article title plus the blanked sentence, top 3. A hit is the source passage or any passage holding the sentence.
- *Model:* Qwen3-30B-A3B UD-Q2_K_XL, greedy, 8 tokens at most, the first year in the reply must equal the answer. Closed book: the title and blanked sentence. Library: the same plus the 3 passages.
- *Bar. All must hold to PASS:*
  - (a) A hit on at least 70 % of the 1,000.
  - (b) Every document's text returned exactly.
  - (c) The file, index included, at most 60 % of the raw text.
  - (d) Median search at most 1 s, footprint during search at most 2 GB.
  - (e) Library accuracy at least 20 points above closed book, and at least 50 %.
- *Reported, not judged:* build time, how often the answer appears in the passages shown, and accuracy given a hit.
- *Limits:* the source passage is always in the library, so this tests reading and lookup, not what happens when the library lacks the answer. Filling in a year is a narrow test of knowledge, not of reasoning. 541 MB is not a TB; the build holds its index in RAM. The drive also serves downloads during the run, and the other large process is running, so latency is an ordinary-conditions figure. A pass shows a model gains facts, not that it's smarter.

*L1 run 2026-11-03: the script's verdict is **FAIL**, on (d) only, from a measurement bug. Measured as the bar is written, all five conditions hold, so it's recorded as **PASS after a logged correction.*** `l1_run.py` read its process's lifetime peak, 2.11 GB, which includes building the library. The bug was noticed and stated before the model results were in. `l1_search_only.py`, in a fresh process over the same 100 queries, gives 0.14 GB. The script's output stays in `results/l1/l1.json`, the correction in `search_only.json`.

- (a) Hit on 99.7 % of 1,000. (b) All 29,444 documents exact. (c) 250.3 MB of 539.7 MB, 46.4 %. (d) Median search 90 ms, 0.14 GB. (e) **98 of 100 with the library, 36 of 100 closed book**: right closed and wrong open 0 times, the reverse 62 times.
- *Reported:* built in 199 s; the answer appeared in the passages shown for all 1,000; mean prompt 550 tokens against the 8-token reply. Both misses were off by one year, with the source passage shown.
- *How much this shows:* the query is nearly the source sentence, so retrieval and reading were both easy, and the answer was always there. It says nothing about questions phrased differently from the text, questions the library can't answer, or reasoning. 46 % means 1 TB becomes about 464 GB, not GBs, and the build can't yet handle that size. The model is no smarter; it has somewhere to look.

**F1 — KansaiML against MLX on the Mac's GPU. FROZEN 2026-11-03, before any full-size run** (`experiments/protocol/f1_bench.py`, `f1_analyze.py`, `run_f1.sh`, with `t0_train_bench.py` for Kansai)

- *Why:* KansaiML has been compared only with PyTorch. MLX is Apple's framework and the obvious alternative on this machine. Nothing had been measured against it.
- *Runs:* T2b's sizes and step: pre-LN GPT, S and M, one fixed random batch, AdamW with bias correction, clip 1.0, 5 timed steps after one warm-up, median of 3 runs in fresh processes, the other large process stopped, nothing else training. MLX 0.29.3 (own venv), PyTorch 2.8.0, today's Kansai build. Parameter counts must match.
- *Bar:* Kansai's GPU speed at least 0.8× MLX's on both S and M. Otherwise **FAIL**.
- *Reported, not judged:* PyTorch-MPS, and all three on the CPU.
- *Limits:* two small transformers at one shape, MLX as an ordinary user would write it, with no MLX-specific compile step. Speed only, not memory, breadth or ease of use.

*F1 run 2026-11-03: **PASS**.* Kansai's GPU step was **1.71× faster than MLX's on S** (0.191 s against 0.327 s) **and 1.45× on M** (0.214 s against 0.310 s): medians of 3 runs in fresh processes, the other large process stopped, parameter counts equal (2,962,176 and 17,036,288). Results in `results/f1/`, verdict in `f1_verdict.json`.

- *Reported:* PyTorch-MPS took 0.262 s (S) and 0.248 s (M), so Kansai was 1.37× and 1.16× faster, close to T2b's 1.30× and 1.08×. On the CPU: Kansai 0.383 s and 0.325 s, PyTorch 0.407 s and 0.301 s, MLX 1.03 s and 0.85 s.
- *How much this shows:* the runs varied a lot. The second of each three was faster for every framework (Kansai S 0.106 s, MLX S 0.193 s), so the median carries the verdict and the ratios are good to perhaps ±20 %. Kansai uses exact GELU (erf) while MLX and PyTorch use the tanh approximation, which if anything gives Kansai more work. MLX ran without `mx.compile`, which could narrow the gap. Two small models at one shape, speed only.

**F2 — Does float16 make GPU training much faster? FROZEN 2026-11-03, before any full-size run** (same scripts)

- *Why:* the largest GPU speed-up that doesn't change the model, if the hardware delivers it. Measured in MLX and PyTorch first, so no float16 kernels get written in Kansai unless the gain exists.
- *Arm:* float16 activations, with weights and Adam's state kept in float32 and the loss taken in float32. Adam's state can't be float16: v is g², which underflows to 0 at ordinary gradient sizes. No loss scaling.
- *Speed bar:* in at least one framework, float32 step time / float16 step time ≥ 1.5 on both S and M, from F1's runs. If not, **FAIL**, with no quality run.
- *Quality bar, for the framework with the larger smaller-of-two gain:* 3,000 steps on real tokens (first 30 M of `B.u16`, fresh random windows), S and M, seeds 1 and 2, in both dtypes, loss on all of `C.u16`. Mean validation loss with float16 within 1.0 % of float32 on each size, with every run finite.
- *Limits:* a pass justifies writing Kansai's float16 kernels; it isn't a Kansai result. Two sizes and 3,000 steps can't show what happens late in a long run.

*F2 run 2026-11-03: **FAIL**, so no quality run.* float32 time / float16 time: MLX 1.24 (S) and 1.15 (M); PyTorch 0.90 and 0.98, float16 being slower. The bar needed 1.5 on both sizes in one framework.

- *Reported:* one PyTorch float16 run on M took 0.135 s, twice as fast as its other two; the median, 0.254 s, is what counts.
- *How much this shows:* at these sizes the step isn't limited by float32 arithmetic, so halving the activations' width doesn't halve the time. Larger models might gain more; this doesn't test that. No float16 kernels get written in Kansai on this evidence.

**R2g — K2's router and full latent attention on trained weights. FROZEN 2026-11-03, before any run** (`run_r2g.sh`, using `r2c_run.py` and `r2c_exact.py`)

- *Why:* R2c tested latent attention on trained weights, but V2-Lite has no sigmoid router, selection bias or q_a/q_b. GLM-4.7-Flash has all three, in the same kind of dynamic quantization as K2's file. A bug here costs minutes to find; in K2 it costs a run of many hours.
- *File:* `GLM-4.7-Flash-UD-Q2_K_XL.gguf`, 11.89 GB, 29.9 B parameters, 64 experts, 4 per token, read from the SSD. SHA-256 checked against Hugging Face's. It has no YaRN, so this says nothing about the YaRN finding above.
- *Runs:* R2a's three prompts, 64 tokens, llama.cpp as shipped with Ollama, Kansai in its int8 and exact modes, and the float64 model from the file's own blocks, as R2c.
- *Bar, under R2's amendment. All must hold to PASS:*
  - (a) Kansai int8's mean KL from llama.cpp below 0.01. Greedy agreement is reported, not judged.
  - (b) Kansai int8's mean KL from float64 below 0.01, same top token at 95 % of positions or more.
  - (c) Kansai exact's mean KL from float64 below 0.001.
  - (d) Peak footprint at most 6 GB.
- *Limits:* three English prompts, 64 tokens, greedy path only. The float64 model was written by me from the same reading of llama.cpp's graph, so a misreading shared by both only shows up against llama.cpp.

*R2g run 2026-11-03: **PASS**. The float64 reference needed two fixes to its reader, made after steps 1 and 2 had run; nothing in Kansai or the bar changed.* Results in `results/r2g/r2g.json`.

- (a) Kansai int8's mean KL from llama.cpp **0.0053** (0.0034, 0.0041, 0.0082). Greedy agreement, reported: 0 of 3; the continuations part at tokens 13, 54 and 21.
- (b) Kansai int8's mean KL from float64 **0.0032**, same top token at **95.8 %** of positions, close to the 95 % line.
- (c) Kansai exact's mean KL from float64 **3.6e-12**.
- (d) Peak footprint **0.25 GB**.
- *Reported:* llama.cpp's own KL to float64 was 0.0022, 0.0017 and 0.0039, and float64 picked llama.cpp's token at 91–98 % of positions. So llama.cpp and Kansai's int8 mode sit at about the same distance from the exact model, and the greedy splits are near-ties in rounding, as in R2c. 60.4 of 64 experts were touched per layer.
- *The reader fixes, both in `r2c_exact.py`:* (1) it had no case for float16 tensors (GLM's `attn_q_b` is F16; V2-Lite has none), and `tests/_kquant_ref.ref_dequant` silently returned zeros for any format it didn't know. It now raises. (2) It took the head widths from `attention.key_length` and `value_length`, which in the newer latent-attention layout give the absorbed widths (576, 512). The per-head widths are in `key_length_mla` and `value_length_mla` (256, 256), as Kansai's loader already read them. **K2's file uses this newer layout**, so the reference would have failed there too. Also, to fit in memory, the embedding and output head are now decoded in slices of 8,192 rows, checked bit-identical against decoding them whole. The first attempt was stopped by a swap watchdog while the other large process was running. The run that counts had it paused.
- *How much this shows:* the sigmoid router, selection bias, q_a/q_b and the newer latent-attention layout are right on trained weights, at 30 B parameters. That leaves K2's YaRN settings, its 384 experts and a 382 GB file as the untested parts of R2.

**MX1 — Does a mixture of experts beat a dense model of the same math per token? FROZEN 2026-11-03, before any full run** (`python/kansai/nn.py`'s `MoE`, `tests/test_moe_train.py`, `experiments/protocol/x1_train.py`, `x1_analyze.py`, `run_x1.sh`) *Renamed from X1 on 2026-11-03, while its first runs were going and before any result was read, because an October test already has that name; its files keep the `x1_` prefix.*

- *Why:* every route to a K2-style model rests on stored-but-inactive parameters being worth having, and on whether experts can share math. Nothing here has measured either. Trained entirely in KansaiML, whose new `nn.MoE` matches PyTorch's forward and gradients with the same weights.
- *Model:* 6 blocks, d 256, 8 heads, tied embeddings, learned positions, GELU, LayerNorm, on WikiText-103's 8,192-token split. Window 256, batch 16, because a 512 × 32 step broke the memory limit in a smoke run.
- *Arms:* **dense**, width 1,024. **moe16**, 16 experts, 2 per token, width 512: same math, 8× the stored feed-forward. **moe64**, 64 experts: same math, 32× stored, 105 M parameters. **shared16**, a shared expert of width 384 plus 16 experts of width 128: 0.84× the total math and 0.63× the feed-forward math. Selection bias with DeepSeek-V3's γ of 0.001, scale 2.5 as its report gives.
- *Recipe:* 30 M tokens (7,324 steps), AdamW betas (0.9, 0.95), decay 0.1, clip 1.0, 200 warm-up steps, cosine to 10 %. Validation loss on all of `valid.u16`. Learning rate chosen per arm from {0.004, 0.008} on seed 0, then seeds 1–3 at that rate. Same seed means the same batches.
- *Bar:* (a) moe16 or moe64 has mean validation loss at least 1.0 % below dense, and is below dense on every seed. (b) shared16's mean is no more than 0.5 % above dense. **PASS** if both, **PARTIAL** if one, **FAIL** if neither.
- *Reported, not judged:* dense and moe64 at 120 M tokens, seeds 0 and 1, to show whether the experts were short of data; each arm's busiest and idlest expert; wall time.
- *Limits:* 7–105 M parameters at a small scale. The learning rate is chosen on the split that judges. The output head and attention don't change, so a saving in the feed-forward moves total math less here than it would in a model K2's shape. A pass supports the arithmetic for K2-style training; it doesn't show any such saving at 1T.

*MX1 run, finished 2026-11-03 23:22: **PARTIAL**. (a) fails, (b) passes.* Every arm chose lr 0.004. Results in `results/x1/x1_verdict.json`.

- (a) moe64's mean validation loss, **3.9425**, is **0.33 %** below dense's 3.9554, and below it on 3 of 4 seeds. moe16's 3.9589 is 0.09 % above dense. Neither is 1.0 % below on every seed: **FAIL**.
- (b) shared16's mean, **3.9045**, is **1.29 % below** dense at 0.84× the math, and lower on 3 of 4 seeds: **PASS**. It also stores 1.6× dense's parameters (11.3 M against 6.9 M).
- *Reported:* at **120 M tokens**, moe64 reached 3.4539 against dense's 3.6008 (seeds 0 and 1): **4.1 % lower**, on both seeds. At 30 M tokens, then, the experts were short of data, which is what this arm was there to show.
- *Expert loads:* moe64's busiest expert took 3.6 % of tokens, 2.3× its fair 1.56 %; its idlest took 1.3 %. moe16's took 8.4 % and 6.0 %, against a fair 6.25 %.
- *Wall time per 30 M-token run, on the GPU:* dense 673 s, moe16 986 s, shared16 1,011 s, moe64 2,444 s.
- *What it shows, at this small scale:* a shared expert plus small experts beat dense for less math. Stored-but-inactive parameters paid off clearly only with 4× the data: two seeds, and not judged.

**ST1 — Does Strassen's multiply beat plain matmul at real sizes? FROZEN 2026-11-03, before any full-size run** (`experiments/protocol/s1_bench.py`, run inside F1's idle window) *Renamed from S1 on 2026-11-03, after its result, because an October test already has that name; its files keep the `s1_` prefix.*

- *Why:* fast matrix multiplication costs less than one operation per parameter per token, even on a dense model. In theory about 5× at K2's width; overhead and memory traffic may take all of it.
- *Runs:* square float32 matrices of 1,024, 2,048 and 4,096, 0 to 3 levels of recursion down to MPS or Accelerate, on the GPU and the CPU, median of 3.
- *Bar:* at 4,096, some level with relative error below 1e-3 is at least 1.3× faster than plain matmul, on either device. Otherwise **FAIL**.
- *Limits:* inference-side matmul with no autograd. Real layers are rectangular, and a batch must be as large as the width for the saving to apply. A pass justifies a training test, nothing more.

*ST1 run 2026-11-03: **FAIL**.* At 4,096 the fastest Strassen level ran at 0.24× plain matmul's speed on the GPU (level 1, 123 ms against 29.5 ms) and 0.66× on the CPU (level 1, 72 ms against 47 ms). Every level at every size was slower than plain matmul. Errors stayed below 7e-6. Results in `results/s1/s1.json`.

- *How much this shows:* plain matmul ran at 4.7 TFLOP/s on the GPU and 2.9 on the CPU at 4,096. A level of Strassen saves an eighth of the multiplies and adds 18 additions of quarter-size blocks; here each is a separate op on sliced views, with copies. Fused additions would lose less, but one level can save at most 8/7 = 1.14×, so the 1.3× bar needed two levels at almost no cost. The "about 5× at K2's width" in the *why* was the asymptotic exponent, which needs recursion far below any size where a level pays. Fast matrix multiplication is off the list on this hardware unless a much better implementation turns up.

**LP1 — Does training survive low-precision matrix products? FROZEN 2026-11-03, before any full-size run** (`experiments/protocol/p1_train.py`, `run_p1.sh`) *Renamed from P1 on 2026-11-03, before any run, because an October test already has that name; its files keep the `p1_` prefix.*

- *Why:* running a model with int8 activations on packed weights measured about 20× faster than exact (R2d, K2's layout). But forward is about a third of a training step: speeding up forward alone caps the whole step near 1.46×. Backward's products have to run in low precision too, and that's untested.
- *Method:* fake quantization, no speed measured, so that no kernels get written unless the learning holds. T3a's S recipe: 30 M tokens, lr 0.012, the same schedule. Every matrix product's input and weights rounded per token and per row forward, straight through; the cotangent of its output rounded per token backward. Arms: float32, forward 8-bit, forward and backward 8-bit, forward and backward 4-bit. Seeds 0 and 1.
- *Bar:* mean validation loss with forward and backward at 8 bits no more than 1.0 % above float32. Otherwise **FAIL**.
- *Reported, not judged:* the other arms.
- *Limits:* simple per-row rounding, not K-quant's blocks. Adam's state, the update and the residual additions stay float32, so the real gain is well below 20× even on a pass. One small size and two seeds.

*LP1 run, finished 2026-11-04 00:25: **FAIL**.* Results in `results/p1/p1.json`.

- Float32's mean validation loss: **3.9986** (seeds 0 and 1).
- Forward and backward at 8 bits: **17.67**, 342 % above. Training diverged: the loss ended far above the 9.01 of a uniform guess. The bar was 1.0 %.
- *Reported:* forward at 8 bits alone, 4.0811: 2.06 % above, so the forward rounding by itself costs twice the bar. Forward and backward at 4 bits: 151.9, diverged.
- *What it shows:* with simple per-row rounding, the backward products can't be rounded to 8 bits, and even the forward ones cost 2 %. So the int8 speed measured for running models (R2d) doesn't carry over to training as built here. Finer rounding is untested: per block as K-quants do, or stochastic rounding of the cotangents.

**DL1 — Do four machines that sync every 100 steps train as well as one machine taking all the steps? FROZEN 2026-11-03, before any full run** (`python/kansai/diloco.py`, `tests/test_diloco.py`, `experiments/protocol/dl1_train.py`, `dl1_analyze.py`)

- *Why:* training across machines cuts training time only if machines that rarely talk learn as well as one machine that takes every step itself. DiLoCo ([Douillard et al., 2023](https://arxiv.org/abs/2311.08105)) reports this from 60 M to 400 M parameters. Nothing here has tested it, and `kansai.collab` is worth finishing only if it holds.
- *Model and data:* MX1's dense arm, 6.9 M parameters, on WikiText-103, window 256. AdamW as in MX1 at lr 0.004 (MX1's choice for dense), clip 1.0, warm-up 200 steps, cosine to 10 %. Validation loss on all of `valid.u16`.
- *DiLoCo arm:* 4 workers simulated in one process on the GPU. Each has its own contiguous quarter of `train.u16`, so their data differ as different machines' would, and batch 16. Each takes 1,831 steps, so together they see 30 M tokens, the same as MX1's single machine does in 7,324 steps. Every 100 steps the shared weights take an outer Nesterov step (lr 0.7, momentum 0.9, as in the paper) along the workers' average move: 19 syncs instead of 7,324. Workers keep their AdamW state between rounds. The shared weights at the end are what's evaluated.
- *Baseline:* MX1's dense runs at lr 0.004 and 30 M tokens, seeds 0–3. Seeds 0–2 were already known when this was written; DiLoCo's numbers weren't.
- *Bar:* DiLoCo's mean validation loss over seeds 0–3 no more than **2.0 %** above the baseline's mean. Otherwise **FAIL**.
- *Reported, not judged:* ordinary data parallelism on the same 4 machines (one model, batch 64, 1,831 steps, the same lr), seeds 0–3, to separate what the larger batch costs from what syncing rarely costs; syncing every 500 steps, seeds 0 and 1; wall time.
- *Limits:* one process plays all 4 machines, so this says nothing about networks or slow and dropped machines. 6.9 M parameters is far below the paper's sizes. Neither the inner learning rate nor the outer one is tuned for this setup. A pass shows the method works in Kansai at small scale; it doesn't show that volunteers' machines give a speed-up.

*DL1 run, 2026-11-04 00:26–01:24: **FAIL**, on 3 of its 4 seeds. The fourth can't change the verdict.* Results in `results/dl1/`.

- DiLoCo, syncing every 100 steps: **5.0498, 5.0053, 5.0387**, mean **5.0313**. That's **27.2 %** above the baseline's 3.9554, against a bar of 2.0 %. For the four-seed mean to pass, seed 3 would have to reach 1.04, and no run of this model has gone below 3.88.
- *Stopped:* seed 3 and all four data-parallel runs were stopped by the run's own swap guard, with swap at 10.0–14.8 GB. **The cause was mine:** while DL1 trained, I ran the full test suite twice, VC1 fingerprints, GPU benchmarks and a helper's tests, with the other large process and an emulator also running. They rerun unchanged at the end of the queue (`dl1_rerun.log`). The data-parallel arm separates what the larger batch costs from what syncing rarely costs, so the failure can't be explained without it.
- *Reported:* syncing every 500 steps: **8.258 and 7.405** (seeds 0 and 1), close to a uniform guess's 9.01. It barely learned.
- *Rerun, 2026-11-04 07:13–07:24, unchanged, alone (swap 4.8 GB at the start):*
  - **Seed 3: 5.0271. So the FAIL now holds on all 4 seeds: a mean of 5.0302, 27.2 % above the baseline.**
  - **The data-parallel arm stopped again, at its first check (step 0), in all 4 seeds,** with swap at 10.4–12.2 GB and nothing else of mine running.
  - *A correction to the line above:* in the first run, too, the data-parallel arm stopped at step 0 in every seed. So "the cause was mine" holds for DiLoCo's seed 3, which finished once run alone. It doesn't hold for the data-parallel arm. A batch of 64 in one pass doesn't fit beside the other large process under the 10 GB swap guard.
  - That arm runs unchanged while the other large process is paused, with the owner's go-ahead. It isn't judged, but the failure can't be explained without it.
- *Data-parallel arm, 2026-11-04 09:51–10:27, unchanged, the other large process paused with the owner's go-ahead:* **3.9819, 3.9903, 4.0170, 4.0086**, mean **3.9994**, **1.1 %** above the baseline (`results/dl1/dp_seed{0..3}.json`, the verdict file's `dp_batch64`). About 530 s a seed. The verdict stays **FAIL**: this arm isn't judged.
  - *What it separates:* one model taking batch-64 steps, which is what 4 machines syncing every step would compute, loses only 1.1 % to the single machine. So nearly all of DiLoCo's 27.2 % comes from syncing every 100 steps, as set up here, not from the larger batch or from the workers' data.
  - *Memory:* one reading during seed 1 showed about 18 GB of memory wired, against 2 GB before the arm started. The batch-64 GPU step's buffers are most of that, and that is why the arm never fit beside the other large process. Swap rose from 5.0 GB to 8.7 GB during seed 0 and stayed below the 10 GB guard after that.
- *What it shows so far:* as set up here, DiLoCo trains far worse than one machine at this scale, and the data-parallel arm puts the loss on the rare syncing. The setup was from scratch, with 4 workers on different data, the paper's outer lr 0.7 and momentum 0.9, untuned, and 1,831 inner steps each. Possible causes, untested: starting from scratch rather than from a partly trained model; the outer learning rate; a bug in `kansai.diloco` that `tests/test_diloco.py` doesn't catch. Track O's plan rests on DL1, so it can't go ahead as written.

**Track O — Kansai Odysseus 1.0, the first community-trained model. PLANNED 2026-11-03; none of its tests is frozen yet** (its plan, `ODYSSEUS.md`, is kept out of the public repository for now)

- *Goal:* a 350 M-parameter open model on about 7 B tokens, trained by volunteers' machines through one public run that the project's owner hosts. The size is set by every 16 GB Mac being able to take part (about 5.6 GB of training state) and by about a week with 20 volunteers at half their power, at an estimated 3 TFLOP/s per Mac. That estimate is O0's to measure.
- *Gates, in order, each to be frozen before it runs:*
  - DL1 (above).
  - DL2: DiLoCo between two and then four real machines over a network, against DL1's numbers.
  - DL3: one dishonest machine in ten, under plain averaging and under clipping, a trimmed mean and sampled replay. The bar: the loss moves by no more than the run's own noise.
  - O0: training speed at 125 M and 350 M on this Mac and on a 16 GB one.
  - Odysseus 0.1: 125 M, a closed run of a few people for a day.
  - Then the release and Odysseus 1.0.
- *Not claimed in advance:* any quality beyond a small model's (around GPT-2 Medium's), or that volunteer computing beats a data centre.

**KD1 — Does a distillation pack halve a student's training? FROZEN 2026-11-03, before any run** (`experiments/protocol/run_kd1.sh`, `kd1_analyze.py`; students by `d3_train.py`, unchanged)

- *Why:* the claim behind "hyperzip feeds the AI" is that a model learning from a teacher's pack needs less training to get as good. D2–D5 measured packs at equal steps (best: D5-M, 0.282 nats better than plain training) and D1′ at two thirds of the steps with the teacher's full distribution (2 of 4 seeds). Nothing has measured how much training a good pack saves. Volunteer machines can produce packs without syncing (J1), so this decides whether that work is worth having.
- *Pack:* D5-M's pq64 pack, unchanged (`~/KansaiData/p3/d5_M_pq64.hzip`, 1.92 GB, 64 bytes per token, KL 0.122 from its teacher M, 6.9 M parameters, test loss 3.352).
- *Students:* `d3_train.py` exactly as in D5, size S (1.85 M parameters), λ 0.5, seeds 1–4, on half the steps (budget 0.5, 915 steps) with the learning-rate schedule over those steps. Test loss on the test split.
- *Baseline:* plain training of the same student at all 1,831 steps, seeds 1–4, as measured in D1–D2 and used since (mean 4.1874).
- *Bar:* at budget 0.5, the mean test loss over seeds 1–4 is no higher than the baseline's mean, and at least 3 of the 4 seeds are no higher than their own seed's baseline. **PASS** if both, otherwise **FAIL**.
- *Reported, not judged:* budgets 1/3 (610 steps) and 1/4 (457 steps), seeds 1–4; the budget at which the students' mean crosses the baseline, by linear interpolation in log budget between the measured points; wall time.
- *Limits:* only the student's training is counted. The teacher and the pack cost far more than one student, so the saving is real only when a teacher already exists and teaches many students, or when volunteers make the pack. One student size, 30 M tokens, one teacher. These students train in PyTorch on the GPU, the D-series recipe, so they compare with the measured baselines; a KansaiML port of this student is separate work.

*KD1 run, 2026-11-04 01:44–02:19: **FAIL**.* Results in `results/kd1/`.

- At half the steps (budget 0.5), the students' mean test loss was **4.2873** (4.2178, 4.3130, 4.3188, 4.2996), **2.4 %** above plain training's 4.1874 at all the steps. **0 of 4** seeds were at or below their own baseline.
- *Reported:* budget 1/3 gave 4.4792, and 1/4 gave 4.6640. The students' mean crosses the baseline at **budget 0.599**. So the pack saves about **1.67×** of a student's training (40 % fewer steps), not 2×. At the full budget it remains 0.282 nats better (D5-M).
- *What it shows:* a good pack makes a student better at equal training, and saves some training, but not half.

**Track VC — Training anyone can check, on machines that rarely or never talk. PLANNED 2026-11-03 22:20 CET; VC1–VC4 FROZEN then, before any VC code or run** (refines R6 below)

- *The idea:* three ways Kansai could matter beyond being a good framework. All three rest on bit-exact training.
  1. **Many machines as one cluster.** A model built from modules that machines train on their own and that are combined afterwards (Branch-Train-Merge: [Li et al., 2022](https://arxiv.org/abs/2208.03306); DiPaCo: [Douillard et al., 2024](https://arxiv.org/abs/2403.10616)). A million Macs at half power would be about 1.5 EFLOP/s, about a quarter of the H100s Meta used for Llama 3 405B. Volunteers have passed an exaFLOP before (Folding@home, 2020). A 16 GB Mac trains about 350 M parameters, so 3,000 modules would make a sparse 1 T.
  2. **A model anyone can audit.** If every step can be replayed, any claim about how a model was trained can be checked by re-running the step in dispute (refereed delegation).
  3. **Knowledge that can be deleted exactly:** facts in an exact store beside a small core (SILO: [Min et al., 2023](https://arxiv.org/abs/2308.04430); memory layers: [Berges et al., 2024](https://arxiv.org/abs/2412.09764)).
- *Prior work:* none of these ideas is new.
  - Gensyn's Verde ([Arun et al., 2025](https://arxiv.org/abs/2502.19405)) already verifies ML work on untrusted GPUs. It uses refereed delegation with bitwise-reproducible operators (RepOps), and reports about 60 % extra cost for Llama-3.1-1B on an A100.
  - Earlier still, Srivastava, Arora and Boneh ("Optimistic Verifiable Training by Controlling Hardware Nondeterminism", [arXiv 2403.09603](https://arxiv.org/abs/2403.09603), 2024) replicated training exactly across GPU types at FP32 (ResNet-50, GPT-2, full training and fine-tuning) and used a binary-search dispute game to find the first diverging step. VC3's bisection follows the same idea. (Added 2026-11-05; found after VC3 ran.)
  - Nous Research's Psyche trained Hermes 4.3 across 24 machines.
  - What Kansai would add: Macs, exactness built in from the start rather than added, and an open community run with no blockchain.
- *Frozen now:* VC1–VC4. *Planned, not frozen:*
  - VC5: replayable provenance, proving what a released model was trained on.
  - VC6: exact unlearning at 125 M.
  - VC7: exact leave-one-out training as ground truth for data-attribution methods, which training noise otherwise swamps.
  - VC8: modules at 125 M, with DiPaCo-style rare syncing.

**VC1 — Do two different Macs give the same bits? FROZEN 2026-11-03 22:20 CET, before any VC1 run** (`experiments/protocol/vc1_fingerprint.py`)

- *Why:* replay can check a volunteer's work only if an honest machine of another kind gets the same bits. Kansai's CPU path already gives the same bits across thread counts on one machine (T1). But its large matrix products call Apple's Accelerate on the CPU and Metal Performance Shaders on the GPU, and either may run different code on different chips.
- *Run:* MX1's dense model (6.9 M parameters), 64 AdamW steps from MX1's seed 7000 (lr 0.004, clip 1.0, warm-up 200), batch 16, window 256. Each step's batch is drawn from (seed, step) alone. After every step, the SHA-256 of all weights and optimizer state.
  - Three modes: CPU (Accelerate), GPU (Metal and MPS), and portable (built with `KANSAI_PORTABLE`: Kansai's own loops, no Apple libraries, CPU).
- *Bar A, this Mac (runs now):* each mode run twice, and the two CPU modes also with 1 and 12 threads. **PASS** if every pair is identical at all 64 steps.
- *Bar B, across Macs (waits for a second Mac):* the same `_core` binary and Python files, copied to a Mac with a different chip generation. **PASS per mode** if all 64 hashes are identical. Both machines' chip and macOS version are recorded. If the macOS versions differ, a failure can't be blamed on the chip alone.
- *Prediction, not a bar:* portable matches across Macs; Accelerate and MPS may not.
- *Reported:* whether the portable and Accelerate modes give the same bits on this Mac. They need not, since their arithmetic order differs.
- *Clarified 2026-11-03 22:24, before any VC1 run:* batches come from the first 2 M tokens of `train.u16`, saved as `results/vc/vc1_tokens.u16` (4 MB). A second Mac then needs that file, not the dataset.
- **Bar A so far (2026-11-03 22:29), M4 Pro, macOS 15.6:** (`results/vc/vc1/`)
  - CPU twice (12 threads): identical at 65 of 65 states. CPU on 12 against 1 threads: 65 of 65. GPU twice: 65 of 65.
  - The GPU and CPU paths differ from the first step on, as expected: T2 measured them within 10⁻⁶, not bit for bit.
  - The portable mode is queued after KD1. One of its steps takes about 80 s (`run_vc.sh`).
- *Amended 2026-11-03 23:58, before any run in the new mode. The mode was built and timed during development first; those timings are below, under VC2, and aren't measurements:* a fourth mode, **fixed**. It's the normal build with `kansai.use_fixed_order()` (`KANSAI_FIXED_ORDER=1`): Kansai's own matrix kernels (`backend/cpu/src/FixedGemm.cpp`), where every output is one chain of fused multiply-adds over k in increasing order. IEEE 754 defines that chain's result exactly. On a chip with SME (M4 and later) the chains run on the matrix unit (`FixedGemmSme.cpp`), elsewhere on NEON. `tests/test_fixed_order.py` checks both against the scalar definition.
  - *Runs:* twice at 12 threads, once at 1 thread, and once with the NEON kernel forced on this Mac (`fixed-neon`, `KANSAI_FIXED_SME=0`).
  - *Bar A:* **PASS** if all four runs are identical at all 65 states.
  - *Bar B:* as for the other modes. An M1–M3 has no SME, so there it runs the NEON kernel: bar B then compares two kernels as well as two chips. *Prediction:* identical, unless the system maths library differs. Kansai's exp, log, tanh and erf still come from it, so the two Macs' macOS versions are recorded, as for every mode.
  - *Build:* the main build can't be replaced while the queue runs. So the fixed mode runs from a frozen copy of the package, `~/KansaiData/vc_fixed`: this source tree's Python files and a `_core` built from it. Its SHA-256 is recorded with each run, and a second Mac gets that same folder.
  - *Reported:* whether the fixed mode matches the CPU (Accelerate) and portable modes on this Mac. During development, Accelerate gave the same bits as the fixed chain on large products and different bits on small ones.
- **Bar A for the fixed mode, 2026-11-04 00:02: PASS.** (`results/vc/vc1/`, `logs/vc1_fixed.log`; `_core` SHA-256 be6a5617ddfe…)
  - Twice at 12 threads: identical at 65 of 65 states. 12 threads against 1: 65 of 65. The SME kernel against the NEON kernel: 65 of 65.
  - 64 steps took 21 s on 12 threads, 76 s on 1, and 32 s with NEON.
  - *Reported:* this Mac's CPU mode (Accelerate) gave the same 65 hashes as the fixed mode. So on this M4 Pro, Accelerate's products in MX1's training happen to be exactly the fixed chains, presumably because its SME kernels add up k in order too. Nothing promises that on another chip or macOS version; the fixed mode makes it so by construction.
  - Bar B for the fixed mode waits for a second Mac, as do the other modes. The portable mode is still queued.
- *Amended 2026-11-04 01:00, before any run in it:* a fifth mode, **gpu-fixed**. It's the GPU with fixed-order products: `fixed_gemm` in `backend/metal/src/TrainKernels.mm`, where each output is the same fma chain as on the CPU, checked against the scalar definition in `tests/test_fixed_order.py`. Its other GPU ops (softmax, LayerNorm, GELU, cross-entropy, Adam) are Kansai's own Metal kernels: they run in a fixed order but don't match the CPU's arithmetic, so this mode isn't expected to match the CPU modes.
  - *Bar A:* twice, identical at all 65 states.
  - *Bar B:* reported, not judged. It shows whether those other GPU kernels agree across GPU generations.
  - *Reported on every Mac:* whether its GPU's 8 × 8 matrix unit, run over k blocks in order, gives the fixed chain on 160 test products (`gpu_matrix_unit_matches_fixed_chain`). On this M4 Pro it did, in development.
  - *Build:* a second frozen package, `~/KansaiData/vc_fixed2`, with the faster CPU kernels and the GPU kernels. Its fixed and fixed-neon runs must give the same 65 hashes as `vc_fixed`'s, and are reported. A second Mac then needs only `vc_fixed2`.
- **Bar A complete, 2026-11-04 06:36: PASS, all 8 pairs.** (`results/vc/vc1/bar_a.json`, `logs/vc1.log`; portable `_core` SHA-256 7fd112eac8a7…)
  - The portable mode, the last one: twice at 12 threads, 65 of 65 states; 12 threads against 1, 65 of 65.
  - With the earlier pairs: CPU twice, CPU on 12 against 1, GPU twice, fixed twice, fixed on 12 against 1, and fixed against fixed-neon all agree at 65 of 65.
  - *Reported:* portable differs from the CPU mode and from the fixed mode after the first step (1 of 65 states shared, the starting one). That's allowed, since their arithmetic differs. The portable build was frozen before the fixed kernels existed, so its products are its own plain loops, and the cause isn't diagnosed. CPU and fixed: 65 of 65, as before. GPU and CPU: 1 of 65.
  - Bar B, for every mode, waits for a second Mac.
- *Clarified 2026-11-05 08:54, before any bar B run: the second Mac and the kit.* (`vc1b_make_kit.sh`, `vc1b_run.py`, `.github/workflows/vc1b.yml`)
  - *The second Mac:* GitHub's `macos-15` runner, a virtual Apple M1 with 3 cores and 7 GB. It has no SME, so there the fixed modes run the NEON kernel. Its chip and macOS version are recorded with every run, as frozen.
  - *One kit for both machines:* `experiments/protocol/vc1b_kit.tar.gz`, built once, with its SHA-256 in `vc1b_kit.sha256`. The workflow refuses a kit with another hash. It holds `vc_fixed2` (cpu, gpu, fixed, fixed-neon and gpu-fixed modes), `vc1_portable` (portable), the four scripts and the token file.
  - *This Mac's reference:* bar A's cpu and gpu runs used that day's main build, which no other machine can get. So this Mac's cpu, gpu, fixed, fixed-neon and gpu-fixed runs are made again from the kit (`results/vc/vc1b_ref/`). Portable's reference is bar A's `run_portable_0`, from the same package (binary 7fd112eac8a7), since a rerun takes 80 minutes. *Reported:* whether the kit's runs here equal bar A's for fixed, fixed-neon and gpu-fixed.
  - *Python on both machines:* macOS's own Python 3.9 (`/usr/bin/python3`; this Mac's runs use its venv of the same Python), with numpy 2.0.2, since the batches come from numpy's generator.
  - *Verdict:* as frozen, per mode. A GPU mode is skipped where the runner has no Metal, and recorded as not run. Portable runs in its own job, and if it passes GitHub's 6-hour limit it is recorded as not run.
  - *Prediction, not a bar:* fixed matches across the two Macs. cpu (Accelerate) and gpu (MPS) may not.

**VC2 — What does exactness on every chip cost? FROZEN 2026-11-03 22:20 CET** (`experiments/protocol/vc2_bench.py`)

- *Why:* if only Kansai's own kernels give the same bits on every chip, verification needs a mode that uses them. Its cost decides whether volunteers can afford it. Verde reports about 1.6× on an A100.
- *Measured now, no bar:* MX1's dense training step on the CPU, the portable build against the normal build. 5 alternating runs of 20 steps each, after 3 warm-up steps; median step times. Runs alternate so that any other load on the machine falls on both.
- *Changed 2026-11-03 22:26, before any VC2 run:* the portable build takes 3 steps per run, not 20 (still 5 alternating runs after warm-up). Reason: while scheduling, one portable step was timed at 80 s with MX1 running, because its matrix products are plain single-threaded loops. 5 × 20 steps would take over 2 hours to measure a ratio in the hundreds. That one timing isn't the measurement.
- *Bar, for a verify mode not built yet* (Kansai's own fixed-order matrix kernels, vectorized):
  - bit-identical across runs and thread counts;
  - a CPU step for MX1's dense model at most **1.6×** the normal build's, measured the same way.
  - **PASS** or **FAIL** once the mode exists.
- *Amended 2026-11-03 23:58, before the measurement. The bar is unchanged:* the verify mode now exists (VC1's fixed mode). The VC2 run measures four arms in each of its 5 alternating rounds: normal (20 steps), portable (3), fixed (20; SME on this Mac) and fixed-neon (20, NEON forced). The time bar is judged on **fixed** as it runs here. Bit-identity across runs and thread counts is judged by VC1's bar A for the fixed mode. Both must hold to **PASS**.
  - *Reported, not judged:* fixed-neon's ratio. That's the kernel an M1–M3 would run, but there it would be timed against that chip's own Accelerate, so this Mac's ratio only hints at theirs.
  - *Development timings, not the measurement:* single 10-step runs on this Mac, with LP1 training on the GPU, gave 0.28 s a step for fixed and 0.49 s for fixed-neon, against 0.25 s for normal. On one thread, the SME kernel ran products at about 1,250 GFLOP/s and NEON at about 110. On 12 threads, SME ran 1,100–3,150 GFLOP/s against Accelerate's 1,800–3,200.
- **Result (2026-11-04 06:36–07:13, alone on the machine): PASS.** (`results/vc/vc2.json`, `logs/vc2.log`; fixed from `~/KansaiData/vc_fixed`, `_core` SHA-256 be6a5617ddfe…)
  - **Fixed: 0.2245 s a step against normal's 0.2024 s, 1.11×**, under the 1.6× bar. Bit-identity across runs and thread counts holds by VC1's bar A.
  - *Reported:* fixed-neon 0.4023 s, 1.99×, the kernel an M1–M3 would run, against this Mac's Accelerate. The portable build 71.3 s a step, 352×.
  - Each arm's figure is the median of its 5 alternating runs' medians. Normal's run medians ranged from 0.199 to 0.245 s and fixed's from 0.216 to 0.231 s. Round by round, fixed over normal was 0.94–1.16.
  - The frozen package has the first NEON kernel. The later one is about 5 % faster in development, and isn't what was judged.

**VC3 — Can a referee find a cheating machine by replaying one step? FROZEN 2026-11-03 22:20 CET, before any VC3 code** (`python/kansai/verify.py`, `tests/test_verify.py`, `experiments/protocol/vc3_dispute.py`)

- *Why:* checking a machine's work by re-running all of it costs as much as doing it. If two machines do the same work and disagree, a binary search over their step-by-step hashes finds the first step they disagree on, and re-running that one step from the state both agreed on shows who's right. Only exact training makes this possible.
- *Run:* a small model on WikiText-103 (2 layers, width 64, 4 heads, window 64, vocabulary 8,192, batch 8): 64 AdamW steps on the CPU, batches drawn from (seed, step). An honest machine plays against four kinds of cheat, each at a random step, in 10 trials each:
  - skipping a step;
  - adding noise of 10⁻³ times a tensor's RMS to one weight tensor;
  - training one step on a different batch (substituted data);
  - altering only the final state.
  - Plus 10 trials of two honest machines, one with 1 thread and one with 8.
- *Bar:* **PASS** if all four hold:
  - (a) the cheat is blamed in all 40 disputes, and an honest machine in none;
  - (b) the step found is the cheat's in all 40;
  - (c) each dispute uses at most 7 hash requests to each party and replays exactly one step;
  - (d) the honest pairs agree at all 65 states in 10 of 10.
- *Limits:*
  - One machine plays both parties, so this checks the method, not different hardware (that's VC1).
  - Two machines cheating the same way aren't caught. Like Verde, it needs at least one honest machine per pair, so pairs must be chosen at random.
- **Result (2026-11-03 22:24): PASS on all four.** (`results/vc/vc3.json`, `logs/vc3.log`)
  - (a) 40 of 40 cheats blamed, and no honest machine.
  - (b) The step found was the cheat's in 40 of 40, at steps from 3 to 64.
  - (c) Every dispute took 7 hash requests to each side (one for the final state, six for the search) and one replayed step.
  - (d) Honest machines on 1 and 8 threads agreed at 65 of 65 states in 10 of 10.
  - 102 s in all. The same code, `kansai.verify`, is what a host will run against volunteers. Each of them keeps a state every 8 steps and recomputes the rest when asked.

**VC4 — Do modules trained with no communication beat one model trained on everything, at the same compute? FROZEN 2026-11-03 22:20 CET, before any VC4 code or run** (`experiments/protocol/vc4_modules.py`, `vc4_analyze.py`, `run_vc.sh`)

- *Why:* this is the first step towards many machines working as one cluster without a data centre's network.
  - If modules that never talk can beat one model at equal compute, each specializing in part of the data, then each volunteer could train a module alone.
  - If they can't, rare syncing (DiLoCo, DiPaCo) is needed.
- *Data:* WikiText-103's `train.u16`, cut into 512-token chunks and clustered into 4 by spherical k-means on tf-idf of their tokens (k-means++ on 20,000 chunks, then 20 iterations over all chunks, seed 0). The clusters are the same for every seed and are reported with their shares.
- *Model and recipe:* MX1's dense arm on the GPU: AdamW at lr 0.004, β (0.9, 0.95), decay 0.1, clip 1.0, batch 16, window 256. Every arm takes 7,324 steps in total (30 M tokens).
  - **Dense:** one model on all data, MX1's schedule (warm-up 200, cosine to 10 %).
  - **Branched (judged):** a seed model takes 1,831 steps on all data (warm-up 200, then constant lr). Then 4 copies, weights and optimizer state, each continue on their own cluster only. They split the remaining 5,493 steps in proportion to the clusters' token shares, each with its own cosine to 10 %.
  - **Separate (judged on its own):** 4 modules from scratch, each only on its own cluster, splitting all 7,324 steps the same way, each with MX1's schedule over its steps.
- *Evaluation:* the test split, in windows of 256 tokens starting at token 512, one every 256 tokens.
  - Each window is scored by the module whose centroid is nearest to the 512 tokens *before* the window, so the scored text is never looked at. A routed model costs the same per token as one dense model.
  - Dense is scored on the same windows.
- *Bar:* for Branched and Separate, each on its own:
  - **PASS:** mean test loss over seeds 1–3 below Dense's, and lower in all 3 seeds.
  - **PARTIAL:** a lower mean only.
  - **FAIL:** otherwise.
- *Reported, not judged:*
  - each module's loss on its own cluster's windows and on the others';
  - the average of all 4 modules' probabilities (4× the inference cost);
  - the share of windows routed to each module;
  - wall time.
- *Limits:*
  - 6.9 M parameters and 30 M tokens, where Branch-Train-Merge reports 125 M–1.3 B with real domain labels.
  - 4 modules, with clusters drawn from one encyclopedia.
  - The learning rate is MX1's, tuned for one model on all data.
  - A pass says modules can work at this size, not that they scale.

*Run 2026-11-04 02:20–: seed 1 finished; **seed 2 stopped**, no verdict yet.* Seed 1: Dense 3.9254, Branched 4.1177, Separate 4.6635. Seed 2 was stopped by the swap guard at 10.3 GB, during its Separate arm, about 27 minutes in. It was running beside VC1's portable runs, with swap at 5.5 GB at the start. Seed 3 didn't start. Seeds 2 and 3 rerun unchanged, alone, after DL1's reruns. Finished seeds are kept.

**Result (2026-11-04; seeds 2 and 3 rerun alone 07:24–08:29): FAIL for both Branched and Separate.** (`results/vc/vc4_verdict.json`, `vc4_seed{1,2,3}.json`)

| Arm | Seeds 1, 2, 3 | Mean | Against Dense's 3.9275 | Seeds below Dense |
|---|---|---|---|---|
| Dense | 3.9254, 3.9239, 3.9332 | 3.9275 | — | — |
| Branched (routed) | 4.1177, 4.1474, 4.1242 | 4.1298 | +5.1 % | 0 of 3 |
| Separate (routed) | 4.6635, 4.6405, 4.6451 | 4.6497 | +18.4 % | 0 of 3 |

- *Reported, not judged:*
  - **The modules did specialize.** On its own cluster's windows, each Branched module averaged 3.96–4.28 over seeds. On other clusters' windows they averaged 4.96. Separate: 4.53–5.00 on its own cluster against 5.63 on the others.
  - **Routing:** the clusters held 45.8, 9.1, 25.5 and 19.6 % of the training tokens. The test windows were routed 39.7, 11.5, 15.8 and 33.0 %.
  - **Averaging all 4 modules' probabilities** (4× the inference cost) was worse than routing: Branched 4.21–4.25, Separate 4.71–4.74.
  - Each seed took about 32 minutes.
- *What it shows:* at 6.9 M parameters and 30 M tokens, splitting the compute among modules that never communicate loses to one model trained on everything. That holds even with a shared start of a quarter of the steps. The smallest module got only 501 steps of its own. So VC4 gives no support to volunteers each training a module alone at this size. With DL1's failure, neither route to many machines without a data centre's network has a working recipe here yet. Within the limits above: one small model, clusters from one encyclopedia rather than real domains, and MX1's learning rate.

**R3 — Fine-tune a 1T-parameter model on this laptop.** Method: LoRA adapters on the attention and shared-expert projections, the 2-bit base frozen and streamed, activations checkpointed per layer (LoRA: [Hu et al.](https://arxiv.org/abs/2106.09685); streaming: R1). *Estimate:* a 2,048-token step reads the whole model about twice (≈ 680 GB, ≈ 2.5 min at 4.5 GB/s) and costs ≈ 5 × 10¹⁴ FLOPs (≈ 4–6 min); **about 6–8 minutes per step**, 100 steps overnight. *Bar:* after 100 steps on a chosen domain, held-out loss in that domain falls **≥ 5 %** relative to the base model, general held-out loss rises **≤ 1 %**, step time within 30 % of the estimate. *Claim if passed:* "fine-tuned a 1-trillion-parameter model on one laptop." *Not claimed:* pretraining it.

**R4 — A dense 1T exists and takes gradient steps here** (MVP stage 4, section 8.5). Lazily seeded dense 1T, forward pass and one optimizer step from the SSD. *Bar:* E4 (section 8.3). *Claim:* "the framework's dense 1T configuration runs end to end, with measured costs." A systems demonstration: the model is random, and is described that way.

**R5 — The Scaling Case** (section 8.3, E1–E6), with T1–T3 and R1–R4 as its measured inputs. *Claim:* the cost model and scaling fits that tell a bigger machine what a dense 1T run would cost, with the "cannot show" list of 8.4.

**R6 — Many machines, and runs anyone can check.** Method: [DiLoCo](https://arxiv.org/abs/2311.08105) (8 workers matched synchronous training with about 500× less communication), which [INTELLECT-1](https://arxiv.org/pdf/2412.01152) used to train a 10 B model on 1 T tokens across 14 nodes on three continents. Kansai adds what it already has: **bit-exact, thread-count-independent training** (T1). A volunteer's contribution can then be checked by re-running a random sample of its inner steps and comparing bits, so untrusted machines can join. *Bar:* k = 4 worker processes on this machine with 100 inner steps reach a final loss within 2 % of single-process training at equal tokens; a replayed inner step reproduces the worker's update bit for bit; then two machines over a network. *Claim if passed:* "Kansai trains across machines with DiLoCo, and every contribution is verifiable by replay."

**What the original idea costs, in honest numbers** (6·N·D, D = 20·N for dense; Kimi K2's published 15.5 T tokens for the MoE):

| Target | FLOPs | One year of… |
|---|---|---|
| Dense 1T, trained to its limit | 1.2 × 10²⁶ | ~9,500 H100s at 400 TFLOP/s sustained, or ~3.8 million laptops at 1 TFLOP/s |
| A 1T **MoE** like Kimi K2 (32 B active) | 3.0 × 10²⁴ | ~240 H100s, or ~95,000 laptops |
| A dense 70 B, compute-optimal | 5.9 × 10²³ | ~47 H100s, or ~19,000 laptops |
| Fine-tuning a 1T model (R3, 100 steps of 2,048 tokens) | ~5 × 10¹⁶ | this laptop, overnight |

So the original idea lives in three forms: **run** a 1T model here (R2), **train** a 1T model here in the fine-tuning sense (R3), and **the protocol** that lets a large group of machines train one from scratch, exactly and verifiably (R6), with this laptop's measurements as the evidence (R5).

## Sources
[Engram](https://www.analyticsvidhya.com/blog/2026/01/deepseek-engram/) · [PEER](https://arxiv.org/abs/2407.04153) · [Memory layers](https://arxiv.org/abs/2412.09764) · [TEAL](https://arxiv.org/abs/2408.14690) · [SeedLM](https://arxiv.org/abs/2410.10714) · [SGLang SSD Expert Pack](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/) · [MoE-Infinity](https://arxiv.org/html/2401.14361v3) · [MassiveDS](https://arxiv.org/abs/2407.12854) · [INTELLECT-1](https://arxiv.org/pdf/2412.01152) · [BabyLM findings](https://aclanthology.org/2025.babylm-main.28) · [Muon](https://arxiv.org/abs/2502.16982) · [Gstack](https://arxiv.org/pdf/2405.15319) · [Huginn](https://arxiv.org/pdf/2502.05171) · [Setlur et al.](https://proceedings.mlr.press/v267/setlur25a.html) · [Titans](https://arxiv.org/abs/2501.00663) · [BitNet 2B4T](https://www.themoonlight.io/review/bitnet-b158-2b4t-technical-report) · [DFloat11](https://arxiv.org/abs/2504.11651) · [Kimi Linear](https://alphaxiv.org/abs/2510.26692) · [Compute Better Spent](https://arxiv.org/abs/2406.06248) · [Data pruning](https://ai.meta.com/research/publications/beyond-neural-scaling-laws-beating-power-law-scaling-via-data-pruning/) · [Text-to-LoRA](https://sakana.ai/text-to-lora/) · [M4 SME](https://github.com/tzakharko/m4-sme-exploration) · [M4 Neural Engine](https://maderix.substack.com/p/inside-the-m4-apple-neural-engine-615) · [SP-MoE](https://arxiv.org/pdf/2510.10302) · [Infini-gram](https://arxiv.org/abs/2401.17377) · [Engram (arXiv 2601.07372)](https://arxiv.org/abs/2601.07372) · [Memory Layers at Scale (ICML 2025)](https://proceedings.mlr.press/v267/berges25a.html) · [Algorithmic progress in language models](https://arxiv.org/abs/2403.05812) · [Persia](https://arxiv.org/abs/2111.05897) · [Baidu AIBox](https://www.doi.org/10.1145/3357384.3358045) · [Language modeling is compression](https://arxiv.org/abs/2309.10668) · [Data pruning with perplexity (Marion et al.)](https://arxiv.org/abs/2309.04564) · [Perplexed by perplexity](https://arxiv.org/abs/2405.20541) · [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) · [Kimi K2](https://arxiv.org/abs/2507.20534) · [Fantastic Pretraining Optimizers (Wen et al.)](https://arxiv.org/abs/2509.02046) · [N-gram Is Back](https://arxiv.org/abs/2210.14431) · [LoHan/Fuyou](https://arxiv.org/abs/2403.06504) · [ZeRO-Infinity](https://arxiv.org/abs/2104.07857) · [GaLore](https://arxiv.org/abs/2403.03507) · [DiLoCo](https://arxiv.org/abs/2311.08105) · [LoRA](https://arxiv.org/abs/2106.09685) · [Thunderbolt 5 SSDs on M4 Pro](https://eclecticlight.co/2025/01/30/thunderbolt-5-ssds-are-promising-but-fill-their-cache-quicker/) · [Unsloth Kimi K2.6 GGUF sizes](https://unsloth.ai/docs/models/kimi-k2.6.md)
