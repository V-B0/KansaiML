"""K1 (KANSAI_PROTOCOL.md, Round 2, frozen): knowledge packs. Add a Shakespeare pack to a Wikipedia count memory, measure,
remove it by re-reading its documents from the same .hzip, measure again.

    python k1_knowledge_packs.py --data <wikitext103 dir> --work <p3 work dir> --shakes <input.txt>
Needs the P3-lite outputs (cores, logp arrays, B.u16). Orchestrates a GPU scoring step by subprocess."""
import argparse, json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.countmemory import CountMemory
from kansai.hzip import HzipReader, tokenizer_hash_of, write_pack
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--work", required=True); ap.add_argument("--shakes", required=True)
ap.add_argument("--python", default=sys.executable)
a = ap.parse_args()
W = a.work
tokj = os.path.join(a.data, "tok8k.json")
TH = tokenizer_hash_of(tokj)
TAGS = ["core0", "core1", "core2"]

# ---- 1. data: tokenise Shakespeare, build the two packs (documents = chunks)
from tokenizers import Tokenizer
tok = Tokenizer.from_file(tokj)
ids = np.array(tok.encode(open(a.shakes, encoding="utf-8").read()).ids, dtype=np.uint16)
n_pack = int(len(ids) * 0.9)
pack_tokens, held = ids[:n_pack], ids[n_pack:]
half = len(held) // 2
held[:half].tofile(os.path.join(W, "shk_cal.u16")); held[half:].tofile(os.path.join(W, "shk_test.u16"))
DOC = 2048
shk_docs = [pack_tokens[i:i + DOC] for i in range(0, len(pack_tokens), DOC)]
shk_path = os.path.join(W, "shakes_pack.hzip")
write_pack(shk_path, shk_docs, TH)
wiki_path = os.path.join(W, "wiki_pack.hzip")
if not os.path.exists(wiki_path):
    B = np.fromfile(os.path.join(W, "B.u16"), dtype=np.uint16)
    write_pack(wiki_path, [B[i:i + 8192] for i in range(0, len(B), 8192)], TH)
print(f"Shakespeare: {len(ids):,} tokens -> pack {len(pack_tokens):,} tokens in {len(shk_docs)} documents; held out {len(held):,} (calibration {half:,}, test {len(held) - half:,})", flush=True)

# ---- 2. core log-probabilities on the Shakespeare windows (GPU)
for t in TAGS:
    if not os.path.exists(os.path.join(W, f"logp_{t}_shk_test.npy")):
        subprocess.run([a.python, os.path.join(HERE, "p3_score_core.py"), "--work", W, "--weights", os.path.join(W, f"{t[:-1]}{t[-1]}.pt"),
                        "--tag", t, "--sets", "shk_cal", "shk_test"], check=True)

def load(name):
    X, Y = windows(np.fromfile(os.path.join(W, f"{name}.u16"), dtype=np.uint16)); return X, Y
data = {n: load(n) for n in ("C", "valid", "shk_cal", "shk_test")}
logp = {t: {n: np.load(os.path.join(W, f"logp_{t}_{n}.npy")).ravel() for n in data} for t in TAGS}

def feats(mem):
    out = {}
    for n, (X, Y) in data.items():
        O, T, P = mem.score_windows(X, Y); out[n] = (groups(O, T).ravel(), P.ravel())
    return out

def evaluate(f, fit_on, eval_on, tag, w=None):
    if w is None:
        w = fit_weights(f[fit_on][0], logp[tag][fit_on], f[fit_on][1])
    return mixed_loss(f[eval_on][0], logp[tag][eval_on], f[eval_on][1], w), w

res = {"core_alone": {n: [float(-logp[t][n].mean()) for t in TAGS] for n in ("valid", "shk_test")}}

# ---- 3. the Wikipedia memory, built from its pack
t0 = time.time()
mem = CountMemory(orders=(1, 2, 3, 4), pair_bits={1: 20, 2: 24, 3: 26, 4: 27}, total_bits={1: 20, 2: 24, 3: 27, 4: 27}, seed=0)
with HzipReader(wiki_path, cache_chunks=2) as r:
    mem.ingest_hzip(r, expected_tokenizer=TH)
print(f"Wikipedia pack ingested from .hzip in {time.time() - t0:.0f} s ({mem.tokens_ingested:,} tokens, {mem.nbytes() / 1e9:.1f} GB)", flush=True)
digest_before = mem.snapshot_digest()
f0 = feats(mem)
wiki_w = [fit_weights(f0["C"][0], logp[t]["C"], f0["C"][1]) for t in TAGS]
res["wiki_pack_only"] = {"valid": [mixed_loss(f0["valid"][0], logp[t]["valid"], f0["valid"][1], wiki_w[i]) for i, t in enumerate(TAGS)]}
res["wiki_pack_only"]["shk_test"] = [evaluate(f0, "shk_cal", "shk_test", t)[0] for t in TAGS]       # weights refitted on Shakespeare calibration
res["wiki_pack_only"]["shk_test_wiki_weights"] = [mixed_loss(f0["shk_test"][0], logp[t]["shk_test"], f0["shk_test"][1], wiki_w[i]) for i, t in enumerate(TAGS)]

# ---- 4. a Shakespeare-only memory (small tables), for the arm "core + Shakespeare pack"
small = CountMemory(orders=(1, 2, 3, 4), pair_bits=22, total_bits=22, seed=0)
with HzipReader(shk_path) as r:
    small.ingest_hzip(r, expected_tokenizer=TH)
fs = feats(small)
res["shakes_pack_only"] = {"shk_test": [evaluate(fs, "shk_cal", "shk_test", t)[0] for t in TAGS]}

# ---- 5. add the Shakespeare pack to the Wikipedia memory
with HzipReader(shk_path) as r:
    mem.ingest_hzip(r, expected_tokenizer=TH)
f1 = feats(mem)
res["both_packs"] = {"shk_test": [evaluate(f1, "shk_cal", "shk_test", t)[0] for t in TAGS],
                     "valid": [mixed_loss(f1["valid"][0], logp[t]["valid"], f1["valid"][1], wiki_w[i]) for i, t in enumerate(TAGS)]}

# ---- 6. remove it again, document by document, from the same file
with HzipReader(shk_path) as r:
    mem.ingest_hzip(r, sign=-1, strict=False, expected_tokenizer=TH)
res["removal"] = {"missing_mass": int(mem.missing_mass), "digest_restored": mem.snapshot_digest() == digest_before}
f2 = feats(mem)
res["after_removal"] = {"valid": [mixed_loss(f2["valid"][0], logp[t]["valid"], f2["valid"][1], wiki_w[i]) for i, t in enumerate(TAGS)],
                        "shk_test": [evaluate(f2, "shk_cal", "shk_test", t)[0] for t in TAGS]}

# ---- report
def m(x): return float(np.mean(x))
core_s, wiki_s, shk_s, both_s = m(res["core_alone"]["shk_test"]), m(res["wiki_pack_only"]["shk_test"]), m(res["shakes_pack_only"]["shk_test"]), m(res["both_packs"]["shk_test"])
print(f"\nShakespeare test half, mean over 3 cores (loss, change vs core alone):")
for name, v in (("core alone", core_s), ("core + Wikipedia pack", wiki_s), ("core + Shakespeare pack", shk_s), ("core + both packs", both_s)):
    print(f"  {name:26} {v:8.4f}  {100 * (core_s - v) / core_s:6.2f} %")
dv = abs(m(res["after_removal"]["valid"]) - m(res["wiki_pack_only"]["valid"])); ds = abs(m(res["after_removal"]["shk_test"]) - wiki_s)
print(f"\nafter removing the Shakespeare pack: Wikipedia validation loss {m(res['after_removal']['valid']):.6f} vs before adding {m(res['wiki_pack_only']['valid']):.6f} (difference {dv:.6f}); "
      f"Shakespeare test {m(res['after_removal']['shk_test']):.6f} vs {wiki_s:.6f} (difference {ds:.6f}); missing counts on removal {mem.missing_mass:,}; "
      f"tables byte-identical to before: {res['removal']['digest_restored']}")
res["summary"] = dict(gain_shakes_pack_pct=100 * (core_s - shk_s) / core_s, diff_valid=dv, diff_shk=ds)
os.makedirs(os.path.join(HERE, "results", "k1"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results", "k1", "k1.json"), "w"), indent=1)
