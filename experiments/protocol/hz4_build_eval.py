"""HZ4 step 2 (protocol frozen in KANSAI_PROTOCOL.md): knowledge files from 1x, 3x and 10x the size of B, m in {50, 150, 500, 1500},
evaluated on validation and test; verdict at a file size of 50 MB.   python hz4_build_eval.py --data D --work W --w4 W4"""
import argparse, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import HzipReader, tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss, leak_fraction

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--work", required=True); ap.add_argument("--w4", required=True)
a = ap.parse_args(); W, W4 = a.work, a.w4
TH = tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))
OUT = os.path.join(HERE, "results", "hz4"); os.makedirs(OUT, exist_ok=True)
pack = os.path.join(W4, "wiki8_pack.hzip")
with HzipReader(pack) as r:
    n_chunks = r.n_chunks
D1 = 104_437_243
SIZES = {"D1": min(n_chunks, math.ceil(D1 / 8192)), "D3": min(n_chunks, math.ceil(3 * D1 / 8192)), "D10": n_chunks}
MS = [50, 150, 500, 1500]
TAGS = ["core0", "core1", "core2"]
data = {n: windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)) for n in ("C", "valid", "test")}
logp = {t: {n: np.load(os.path.join(W, f"logp_{t}_{n}.npy")).ravel() for n in data} for t in TAGS}

def prune_to(km, m):
    """The same tables as a direct build with this m: pruning keeps whole contexts with total >= m."""
    tables = {}
    for k, t in km.tables.items():
        keep = t["totals"] >= m
        rows = np.repeat(keep, t["lens"].astype(np.int64))
        tables[k] = KnowledgeMemory._table(t["keys"][keep], t["totals"][keep], t["lens"][keep], t["tok"][rows], t["cnt"][rows])
    return KnowledgeMemory(km.orders, km.K, m, km.seed, tables, km.unigram, km.tokenizer_hash)

def evaluate(km):
    F = {n: km.score_windows(*data[n]) for n in data}; g = {n: groups(F[n][0], F[n][1]).ravel() for n in data}; res = {}
    for split in ("valid", "test"):
        gs = []
        for t in TAGS:
            w = fit_weights(g["C"], logp[t]["C"], F["C"][2].ravel()); core = float(-logp[t][split].mean())
            gs.append((core - mixed_loss(g[split], logp[t][split], F[split][2].ravel(), w)) / core)
        res[split] = gs
    return res

for name, nch in SIZES.items():
    base = os.path.join(W4, f"k_{name}_m50.hzip")
    info = os.path.join(OUT, f"{name}_build.json")
    if not os.path.exists(info):
        with HzipReader(pack) as r:
            tokens = sum(r.entries[i].raw_size // 2 for i in range(nch))
        t0 = time.time()
        st = KnowledgeMemory.from_hzip_pack(pack, os.path.join(W4, "tmp"), chunks=range(nch), expected_tokenizer=TH, out_path=base, K=255, m=50, buckets=128)
        json.dump(dict(size=name, chunks=nch, tokens=tokens, build_s=time.time() - t0, **{k: v for k, v in st.items()}), open(info, "w"), indent=1, default=str)
    binfo = json.load(open(info))
    print(f"{name}: {binfo['tokens']:,} tokens, m=50 file built in {binfo['build_s']:.0f}s", flush=True)
    km50 = KnowledgeMemory.load(base, expected_tokenizer=TH)
    for m in MS:
        res_path = os.path.join(OUT, f"{name}_m{m}.json")
        if os.path.exists(res_path):
            continue
        km = km50 if m == 50 else prune_to(km50, m)
        path = base if m == 50 else os.path.join(W4, f"k_{name}_m{m}.hzip")
        if m != 50:
            km.save(path)
        ev = evaluate(KnowledgeMemory.load(path, expected_tokenizer=TH))             # always evaluate the file as loaded from disk
        r = dict(size=name, tokens=binfo["tokens"], m=m, file_bytes=os.path.getsize(path), gain_valid=100 * float(np.mean(ev["valid"])),
                 gain_test=100 * float(np.mean(ev["test"])), per_core=ev, stats=km.stats())
        json.dump(r, open(res_path, "w"), indent=1)
        print(f"  m={m:5d}: file {r['file_bytes'] / 1e6:7.1f} MB  gain valid {r['gain_valid']:5.2f} %  test {r['gain_test']:5.2f} %", flush=True)
    del km50

# one exactness check of the derive-by-pruning shortcut: a direct D1 build at m=150 must equal the derived one
chk = os.path.join(OUT, "D1_m150_direct_check.json")
if not os.path.exists(chk):
    direct = os.path.join(W4, "k_D1_m150_direct.hzip")
    KnowledgeMemory.from_hzip_pack(pack, os.path.join(W4, "tmp"), chunks=range(SIZES["D1"]), expected_tokenizer=TH, out_path=direct, K=255, m=150, buckets=128)
    x, y = KnowledgeMemory.load(direct), KnowledgeMemory.load(os.path.join(W4, "k_D1_m150.hzip"))
    same = all(np.array_equal(x.tables[k][f], y.tables[k][f]) for k in x.orders for f in ("keys", "totals", "lens", "tok", "cnt"))
    json.dump(dict(identical=bool(same)), open(chk, "w")); print(f"derived m=150 file identical to a direct build: {same}", flush=True)

# leak check against the full corpus
lk = os.path.join(OUT, "leak.json")
if not os.path.exists(lk):
    corpus = np.memmap(os.path.join(W4, "corpus.u16"), dtype=np.uint16, mode="r")
    res = {s: leak_fraction(np.fromfile(os.path.join(W, f"{s}.u16"), dtype=np.uint16), corpus) for s in ("valid", "test")}
    json.dump(res, open(lk, "w")); print(f"leak check (share of sampled 16-grams found in D10): {res}", flush=True)
print("ALL_BUILT", flush=True)
