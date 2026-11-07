# Data index

Where each test's scripts and raw results live. Scripts are in `experiments/protocol/` unless a path says otherwise; results are in
`experiments/protocol/results/` (593 MB, 78 entries: 64 directories and 14 loose files) and logs in `experiments/protocol/logs/`
(473 files, 1.9 MB). Nothing is copied into this folder.

Most of the 593 MB is PyTorch checkpoints (`*.pt`) of distillation students and cores: `d3/` 142 MB, `d2/` 92 MB, `d5/` 85 MB,
`kd1/` 85 MB, `d4/` 57 MB, `d1/` and `d1b/` 35 MB each, `d6/` 28 MB, `c1/` 21 MB. Everything else is under 5 MB per entry.
Those checkpoints are not in the public repository: `.gitignore` keeps every model file out (`*.pt`, `*.safetensors`,
`*.gguf` and the like), so a clone holds the results as JSON and logs only. The checkpoints stay on the owner's machine
and can be published separately (for example as a release download) if a replication needs them.

Large model data used by MP1 (not in the repository): GPT-2 and Qwen2.5-0.5B tokens of WikiText-103 in `~/KansaiData/mp1/`, the
Qwen2.5-0.5B checkpoint in `~/KansaiData/models/qwen2.5-0.5b/`.

## Name collisions to know about

- `results/p1/` holds **P1-lite** (October: `P1_N*_seed*.json`, `l2a_slot_law.json`), the **store + model** check (`store_equiv.json`)
  and **LP1** (November: `p1.json`, `f*_b*_seed*.json`). `run_p1.sh` is now LP1's driver; `p1_analyze.py` and `p1_memory_layer.py` are P1-lite's;
  `p1_train.py` is LP1's.
- `results/x1/` holds **X1** (October: `pkm*.json`, `mixed.json`) and **MX1** (November: `dense_*`, `moe16_*`, `moe64_*`, `shared16_*`,
  `x1_verdict.json`). `run_x1.sh`, `x1_train.py` and `x1_analyze.py` are now MX1's.
- `results/s1/` and `s1_bench.py` are **ST1** (Strassen). S1 ("the seed is the parameters") was shelved and has no files.
- **R1** names an October test (count-referenced selective training: `r1_*.py`, `results/r1/`) and a ladder rung (out-of-core training), whose
  only run is **R1a** (`r1a_run.py`, `results/r1a/`).
- `results/r2j/` was produced by `r2i_run.py --policy lfu`; there is no `r2j_run.py`.

## Test → scripts → results

| Test | Scripts | Raw results | Notes |
|---|---|---|---|
| Gate 1(b) | `gate1b_training_free_sparsity.py`, `gate1b_mixed.py`, `run_gate1b.sh`, `run_gate1b_mixed.sh` | top-level `gate1b_{tinyllama,qwen2.5-1.5b,qwen2.5-coder-7b-q4km}.json`, `gate1b_mixed_*.json`, their `.log` files, `gate1b_done.flag`, `gate1b_mixed_done.flag` | The 14 loose files in `results/` |
| Gate 1(a) | `gate1a_prepare_data.py`, `gate1a_train.py`, `gate1a_analyze.py`, `run_gate1a.sh` | `gate1a/` (12 runs) | Logs `logs/{S,M}_masked_*.log` |
| C6 (hyperzip v0) | `python/kansai/hzip.py`, `tests/test_hzip.py`, `hzip_bench.py` | — | Numbers in P §9.5 only |
| Stage 2 | `tests/test_hzip_training.py` | — | Test only |
| Store L1 | `python/kansai/slotstore.py`, `tests/test_slotstore.py` | — | Test only |
| Store + model | `p1_store_equiv.py` | `p1/store_equiv.json` | |
| C2 | `c2_model_as_compressor.py` | `c2/` | |
| C3 | `c7_prepare.py dedup` | `c7/dedup_report.json` | |
| C7 | `c7_prepare.py`, `run_c7.sh`, `c7_analyze.py` | `c7/` (`E_`, `R_`, `M_seed*.json`, `cal_15M.json`, `cal_60M.json`, `ref0.json`, `ref1.json`, `arms_stats.json`) | Logs `logs/c7_*` |
| P1-lite | `p1_memory_layer.py`, `p1_analyze.py` (driver named `run_p1.sh` in the protocol, since overwritten by LP1's) | `p1/P1_N*_seed*.json` | |
| L2-a | `l2a_slot_law.py` | `p1/l2a_slot_law.json` | |
| P3-lite | `p3_prepare.py`, `p3_score_core.py`, `p3_memory_eval.py`, `p3_analyze.py`, `run_p3.sh`; `python/kansai/countmemory.py` | `p3/` (run 4), `p3_run1_INVALID/`, `p3_run2_superseded/`, `p3_run3_superseded/` | Only run 4 counts |
| L2-b | `l2b_ingest_law.py` | `p3/l2b_ingest_law.json` | |
| X1 | `run_x1.sh`, `x1_analyze.py` as of October (both since reused by MX1) | `x1/pkm1048576_*.json`, `x1/pkm65536_*.json`, `x1/mixed.json` | |
| S1 | — | — | Shelved |
| K1 | `k1_knowledge_packs.py` | `k1/k1.json` | |
| V1 | `v1_coverage.py` | `v1/v1.json` | |
| G1 | `g1_gate.py` | `g1/g1.json` | |
| H2 | `h2_dictionary.py` | `g1/h2.json` | Stored under `g1/` |
| R1 (October) | `r1_features.py`, `r1_train.py`, `r1_analyze.py`, `run_r1.sh` | `r1/` | |
| HZ1 | `hz1_knowledge.py`, `hz1_reeval.py`; `python/kansai/knowledge.py` | `hz/hz1_*.json` | Re-evaluated after the loader fix |
| HZ1b | `hz1b_confirm.py` | `hz/hz1b.json` | |
| HZ2 | `hz2_generate.py`, `hz2_train.py`, `run_hz2.sh` | `hz/hz2_*.json`, `hz2_AS_run1_INVALID/` | The INVALID folder is the arm generated from the wrongly loaded file |
| HZ3 | `hz3_build.py`, `hz3_eval.py`, `run_hz3.sh` | `hz/hz3_external_*.json`, `hz/hz3_ram_m50_f1.0.json`, `hz/hz3_stream_m50_f1.0.json` | |
| HZ4 | `hz4_prepare.py`, `hz4_build_eval.py`, `hz4_analyze.py`, `run_hz4.sh` | `hz4/` (`D1_*`, `D3_*`, `D10_*`, `leak.json`, `analysis.txt`) | |
| T1 | `t0_train_bench.py` | `t0/T1_{S,M}_run{1,2,3}.json` (+ `.time`), `t0/baseline_shk.json`, `t0/after1_shk.json`, `t0/after2_shk.json` | |
| T1b | `t0_train_bench.py` | `t0/T1b_{S,M}_{kansai,torch}_run*.json` | |
| T2 | `t0_train_bench.py --kansai-gpu`, `run_t2.sh`, `t2_analyze.py` | `t0/t2.json`, `t0/t2_verdict.txt`, `t0/T2_*` | |
| T2b | `run_t2b.sh`, `t2b_analyze.py` | `t0/t2b.json`, `t0/t2b_verdict.txt`, `t0/T2b_*` | |
| T2b recheck | second half of `run_e1b.sh` | `t0/T2r2_recheck.txt`, `t0/T2r2_*` (run 2, counts); `t0/t2r_recheck.txt`, `t0/T2r_*` (run 1) | Logs `logs/T2r2_*` |
| T3a | `t3a_muon.py`, `gate1a_train.py`, `run_t3a.sh`, `t3a_analyze.py` | `t3/t3a.json`, `t3/adamw_*`, `t3/muon_*` | |
| T3b | `t3b_residual.py`, `t3b_eval.py`, `run_t3b.sh` | `t3/t3b.json`, `t3/res_seed*.json`, `t3/t3b_eval.txt` | |
| T3b′ | `t3b2_logit_residual.py`, `t3b2_analyze.py`, `run_t3b2.sh` | `t3/t3b2.json`, `t3/lres_*` | |
| T3c | `t3c_growth.py`, `t3c_analyze.py`, `run_t3c.sh` | `t3c/` | |
| D1 | `d1_pack.py`, `d1_train.py`, `d1_analyze.py`, `run_d1.sh` | `d1/` | |
| C1 | `c1_eval.py`, `run_c1_d1b.sh` | `c1/` | |
| D1′ | `d1b_full_distill.py`, `d1b_analyze.py`, `run_c1_d1b.sh` | `d1b/` | |
| E1 | `e1_engines.py`, `e1_analyze.py`, `run_e1.sh` | `e1/` | |
| E1b | `e1b_engines.py`, `e1b_analyze.py`, `run_e1b.sh` | `e1b_r2/e1b.json` (run 2, judged), `e1b/` (run 1) | |
| D2a, D2b-hid8, D2b-tail8 | `d2_pack.py`, `d2_train.py`, `d2_analyze.py`, `run_d2.sh` | `d2/` | |
| D3a | `d3_rate.py`, `d3_formats.py` | `d3/rate.json` | |
| D3b-pq32, D3b-pq16 | `d3_train.py`, `d3_analyze.py`, `run_d3.sh` | `d3/d3.json`, `d3/pq16_*`, `d3/pq32_*` | |
| D3c-hid4, D3c-pq64 | `run_d3c.sh`, `d3c_analyze.py`, `d3_train.py` | `d3/d3c.json`, `d3/hid4_*`, `d3/pq64_*` | |
| D4 | `d4_pack.py`, `d4_train.py`, `d4_analyze.py`, `run_d4.sh` | `d4/` | |
| D5-M, D5-L | `d5_pack.py`, `d5_analyze.py`, `run_d5.sh`, `d3_train.py` | `d5/d5.json`, `d5/M_pq64_*`, `d5/L_pq64_*` | |
| D5 diagnostic | `run_d5_diag.sh`, `d1b_full_distill.py --teacher-size L` | `d5/d5_diag.txt`, `d5/L_online_*` | |
| D6 | `d6_ta_train.py`, `d6_analyze.py`, `run_d6.sh` | `d6/` | |
| D7 | `d7_build.py`, `d7_files.py`, `d7_eval.py`, `d7_diag.py`, `run_d7.sh` | `d7/` | |
| D8 | `d8_lib.py`, `d8_codes.py`, `d8_files.py`, `d8_eval.py`, `d8_diag.py`, `run_d8.sh` | `d8/` | |
| R2a | `r2a_run.py`, `r2a_diag.py`, `r2a_exact.py`, `run_r2a.sh`; `tests/test_moe.py` | `r2a/` | `exact_logits.npy` is in this folder |
| R2b | `r2b_run.py`, `r2b_sparse.py`, `r2b_diag.py`; `tests/test_mla.py` | `r2b/` (`sparse_instruct.json` is the K2-Instruct layout map) | |
| R2c | `r2c_run.py`, `r2c_exact.py`, `r2c_diag.py`, `run_r2c.sh` | `r2c/` | |
| R2d | `r2d_fill.py`, `r2d_run.py`, `r2d_reuse.py`, `r2d_diag.py`, `r2d_check.py`, `r2d_tok.py`, `run_r2d.sh` | `r2d/` | |
| R2e | `r2e_fill.py`, `r2e_run.py`, `run_r2e.sh`; `python/kansai/llm/stream.py` | `r2e/r2e.json` | |
| R2f (INVALID) | `r2f_run.py` | — | No separate file survives |
| R2f rerun | `r2f_run.py` | `r2f/r2f.json` | |
| R1a | `r1a_run.py`; `python/kansai/outofcore.py` | `r1a/r1a.json` | |
| W1 | `w1_run.py` | `w1/w1.json` | |
| L1 | `l1_run.py`, `l1_search_only.py`; `python/kansai/library.py` | `l1/l1.json` (script verdict), `l1/search_only.json` (correction), `l1/l1.json.partial` | |
| F1, F2 | `f1_bench.py`, `f1_analyze.py`, `run_f1.sh`, `t0_train_bench.py` | `f1/f1_verdict.json`, `f1/{kansai,mlx,torch}_{float32,float16}_{cpu,gpu}_{S,M}_run*.json` | |
| R2g | `run_r2g.sh` (uses `r2c_run.py`, `r2c_exact.py`) | `r2g/r2g.json` | |
| VC3 | `vc3_dispute.py`; `python/kansai/verify.py` | `vc/vc3.json` | Log `logs/vc3.log` |
| MX1 | `x1_train.py`, `x1_analyze.py`, `run_x1.sh` | `x1/x1_verdict.json`, `x1/dense_*`, `x1/moe16_*`, `x1/moe64_*` (incl. `_120M`), `x1/shared16_*` | |
| Fixed-order kernels | `backend/cpu/src/FixedGemm.cpp`, `FixedGemmSme.cpp`, `backend/metal/src/TrainKernels.mm`, `tests/test_fixed_order.py` | (via VC1, VC2) | Frozen packages in `~/KansaiData/vc_fixed`, `vc_fixed2` |
| LP1 | `p1_train.py`, `run_p1.sh` | `p1/p1.json`, `p1/f{0,4,8}_b{0,4,8}_seed*.json` | |
| hyperzip tools | `python/kansai/hzip.py`, `tests/test_hzip_tools.py` | — | Test only |
| DL1 | `dl1_train.py`, `dl1_analyze.py`; `python/kansai/diloco.py`, `tests/test_diloco.py` | `dl1/dl1_verdict.json`, `dl1/diloco_h100_seed*.json`, `dl1/diloco_h500_seed*.json`, `dl1/dp_seed*.json` | |
| KD1 | `run_kd1.sh`, `kd1_analyze.py`, `d3_train.py` | `kd1/` | Pack in `~/KansaiData/p3/d5_M_pq64.hzip` |
| VC1 bar A | `vc1_fingerprint.py`, `run_vc.sh` | `vc/vc1/bar_a.json`, `vc/vc1/run_*`, `vc/vc1_fixed2/`, `vc/vc1_tokens.u16` | |
| VC1 bar B (pending) | `vc1b_make_kit.sh`, `vc1b_run.py`, `vc1b_kit.tar.gz`, `vc1b_kit.sha256`, `.github/workflows/vc1b.yml` | `vc/vc1b_ref/` (this Mac's reference from the kit) | Second Mac's results not yet produced |
| VC2 | `vc2_bench.py` | `vc/vc2.json` | Log `logs/vc2.log` |
| VC4 | `vc4_modules.py`, `vc4_analyze.py`, `run_vc.sh` | `vc/vc4_verdict.json`, `vc/vc4_verdict.txt`, `vc/vc4_seed{1,2,3}.json`, `vc/vc4_clusters.npz` | |
| R2 | `r2_run.py`, `r2_exact.py`, `r2_float64.py`, `run_r2.sh` | `r2/r2.json` (verdict), `r2/kansai.json`, `r2/reference.json`, `r2/exact.json`, `r2/read.json`, `r2/yarn.json`, server logs | Logits in `~/KansaiData/r2/logits/` |
| R2h | `r2h_probe.py` | `r2h/io.json`, `r2h/trace.json`, `r2h/sim.json` | |
| R2i | `r2i_run.py` | `r2i/before.json`, `r2i/after.json`, `r2i/FROZEN` | |
| PX1 | `px1_run.py`; `python/kansai/llm/pool.py`, `tests/test_pool.py` | `px1/px1.json` | The diagnostic used a scratch script (`scratchpad/pool_diag.py`) |
| R2j | `r2i_run.py --policy lfu` | `r2j/before.json`, `r2j/after.json` | |
| Q1 | `q1/q1_harness.cpp`, `q1/q1_harness_all.py`, `q1/q1_verdict.py`, `q1_compare.py`; `backend/cpu/src/KQuantize.cpp` | `q1/q1_verdict.json`, `q1/kansai_main.json`, `q1/kansai_threads3.json`, `q1/harness_arm64_O0.json`, `q1/harness_x86_64_O3.json` | |
| VR1 | `vr1_run.py`; `python/kansai/llm/receipt.py`, `tests/test_receipt.py` | `vr1/vr1.json`, `vr1/*.info.json` | Witnesses in `~/KansaiData/vr1/` |
| PC1 | `pc1_run.py`; `python/kansai/llm/prompt_cache.py` | `pc1/` | Caches on the external SSD (`/Volumes/PortableSSD/KansaiData/pc1/`) |
| UL1 | `ul1_unlearn.py` | `ul1/ul1.json` | |
| EA1 | `ea1_attribution.py` | `ea1/ea1.json` | |
| TZ1 | `tz1_run.py`; `python/kansai/llm/textzip.py`, `tests/test_textzip.py` | `tz1/tz1.json` | |
| PS1 | `ps1_run.py`; `python/kansai/llm/firstsample.py`, `tests/test_firstsample.py` | `ps1/ps1.json` | Proofs in `~/KansaiData/ps1/`; void attempt in `~/KansaiData/ps1_attempt1/` |
| BI1 | `bi1_run.py`; `backend/cpu/src/Quant.cpp`, `tests/test_batch_invariant.py` | `bi1/qwen.json`, `bi1/textzip.json`, `bi1/k2.json` | Log `logs/bi1.log` |
| VT1 | `vt1_run.py`; `python/kansai/lineage.py`, `tests/test_lineage.py` | `vt1/vt1.json` | |
| SW1 | `sw1_run.py`; `python/kansai/llm/swarm.py`, `tests/test_swarm.py` | `sw1/one_recheck.json`, `sw1/two_audit_recheck.json` | Per-client `info.json` in `~/KansaiData/sw1/` |
| FT1 | `ft1_run.py`; `python/kansai/llm/finetune.py`, `tests/test_finetune.py` | `ft1/ft1.json` | Runs in `~/KansaiData/ft1/run/`, `run_b/`, `run/attempt1/` |
| MP1a | `mp1_gpt2.py`, `run_mp1a.sh`, `mp1a_analyze.py` | `mp1a/mp1a_verdict.json`, per-run JSON and logs, `frozen.sha256`; addendum `mp1a_mlxbc/` | Tokens in `~/KansaiData/mp1/` |
| MP1b | `mp1_qwen.py`, `run_mp1b.sh`, `mp1b_analyze.py`; `python/kansai/hf.py`, `tests/test_hf_llama.py` | `mp1b/mp1b_verdict.json`, per-run JSON and logs, `frozen.sha256` | Checkpoint in `~/KansaiData/models/qwen2.5-0.5b/` |
| CR1 | `cr1_crowd.py`, `make_cr1_kit.sh`, `.github/workflows/cr1.yml`; kit `cr1_kit.tar.gz` (+ `.sha256`) | `cr1/reference.json`, `cr1/l2_neon_workers.json`, `cr1/local_verdict.json`, claims, `frozen.sha256`, `clarified.sha256`; first build in `cr1/first_build/` | Runner results arrive as a workflow artifact |
| Collab 1–3, J1, Models, Security 1–5, Odysseus, App, Install, Linux build | `python/kansai/collab.py`, `net.py`, `cli.py`, `jobs.py`, `models.py`, `resources.py`, `scan.py`, `doctor.py`, `diloco.py` and their tests; `app/`, `installer/`, `packaging/`, `odysseus/` | — | Judged by tests; no `results/` entries |
| Development: bf16 training, compiler steps 1–4 | `tests/test_lowp_training.py`, `tests/test_fused_attention.py`, `tests/test_fused_linear.py`, `tests/test_gradient_folding.py`; `t0_train_bench.py` | — | Numbers in DEVLOG only |

Not matched to a ledger test: `limits_cpu_disk.py` (its docstring says it measures Metronome M0's CPU, memory-bandwidth and SSD ceilings;
no result for it is cited in the sources).

## All 78 entries in `results/`, with their tests

| Entry | Test | | Entry | Test |
|---|---|---|---|---|
| `bi1/` | BI1 | | `pc1/` | PC1 |
| `c1/` | C1 | | `ps1/` | PS1 |
| `c2/` | C2 | | `px1/` | PX1 |
| `c7/` | C7, C3 | | `q1/` | Q1 |
| `d1/` | D1 | | `r1/` | R1 (October) |
| `d1b/` | D1′ | | `r1a/` | R1a |
| `d2/` | D2a, D2b | | `r2/` | R2 |
| `d3/` | D3a, D3b, D3c | | `r2a/` | R2a |
| `d4/` | D4 | | `r2b/` | R2b |
| `d5/` | D5-M, D5-L, D5 diagnostic | | `r2c/` | R2c |
| `d6/` | D6 | | `r2d/` | R2d |
| `d7/` | D7 | | `r2e/` | R2e |
| `d8/` | D8 | | `r2f/` | R2f rerun |
| `dl1/` | DL1 | | `r2g/` | R2g |
| `e1/` | E1 | | `r2h/` | R2h |
| `e1b/` | E1b run 1 | | `r2i/` | R2i |
| `e1b_r2/` | E1b run 2 (judged) | | `r2j/` | R2j |
| `ea1/` | EA1 | | `s1/` | ST1 |
| `f1/` | F1, F2 | | `sw1/` | SW1 |
| `ft1/` | FT1 | | `t0/` | T1, T1b, T2, T2b, T2b recheck |
| `g1/` | G1, H2 | | `t3/` | T3a, T3b, T3b′ |
| `gate1a/` | Gate 1(a) | | `t3c/` | T3c |
| `hz/` | HZ1, HZ1b, HZ2, HZ3 | | `tz1/` | TZ1 |
| `hz2_AS_run1_INVALID/` | HZ2 (invalid first arm) | | `ul1/` | UL1 |
| `hz4/` | HZ4 | | `v1/` | V1 |
| `k1/` | K1 | | `vc/` | VC1, VC2, VC3, VC4 |
| `kd1/` | KD1 | | `vr1/` | VR1 |
| `l1/` | L1 | | `vt1/` | VT1 |
| `mp1a/`, `mp1a_mlxbc/` | MP1a, its addendum | | `w1/` | W1 |
| `mp1b/` | MP1b | | `cr1/` | CR1 |
| `p1/` | P1-lite, L2-a, store + model, LP1 | | `x1/` | X1, MX1 |
| `p3/` | P3-lite run 4, L2-b | | 14 loose `gate1b_*` files | Gate 1(b) |
| `p3_run1_INVALID/` | P3-lite run 1 | | | |
| `p3_run2_superseded/` | P3-lite run 2 | | | |
| `p3_run3_superseded/` | P3-lite run 3 | | | |

## Logs

`experiments/protocol/logs/` holds one or more logs per run, named by test prefix (for example `c7_*`, `d3_*`, `kd1_*`, `vc1*`, `T2r2_*`,
`bi1.log`, `ft1*`). The protocol cites `logs/vc1.log`, `logs/vc1_fixed.log`, `logs/vc2.log`, `logs/vc3.log` and `dl1_rerun.log`.

## Data outside the repository

The sources refer to files under `~/KansaiData/` (datasets, frozen packages `vc_fixed` and `vc_fixed2`, the venv used for runs, R2 logits, VR1
witnesses, PS1 proofs, SW1 per-client results, FT1 run folders, the KD1 pack) and on the external SSD (`/Volumes/PortableSSD/KansaiData/`, PC1's
caches; the K2 file). These are not in the repository and not indexed here beyond these pointers. Model files (Qwen3-30B-A3B UD-Q2_K_XL 11.79 GB,
GLM-4.7-Flash UD-Q2_K_XL 11.89 GB, DeepSeek-V2-Lite-Chat Q6_K 13.10 GiB, Kimi-K2-Instruct UD-Q2_K_XL 381.9 GB) were checked against published
SHA-256s at download.
