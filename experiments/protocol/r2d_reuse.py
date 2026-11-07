"""R2d's expert reuse (KANSAI_PROTOCOL.md 12.2, frozen; measured, no bar): the routers' real picks on real text, replayed through a per-layer LRU cache.
    python r2d_reuse.py --gguf F --name NAME --ids IDS.json --out results/r2d/reuse_NAME.json     (IDS.json from r2d_tok.py)"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai import llm

N, CHUNK = 512, 64
ap = argparse.ArgumentParser(); ap.add_argument("--gguf", required=True); ap.add_argument("--name", required=True); ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
model = llm.load(a.gguf); cfg = model.cfg
moe = [(i, L.moe) for i, L in enumerate(model.layers) if L.moe is not None]
log = {i: [] for i, _ in moe}
for i, m in moe:
    def wrap(orig, i=i):
        def picks(h, top):
            r = orig(h, top)
            log[i].extend([e for e, _ in row] for row in r)
            return r
        return picks
    m.picks = wrap(m.picks)
texts = json.load(open(a.ids))
out = dict(model=a.name, experts=cfg.num_experts, used=cfg.num_experts_per_tok, layers=len(moe), tokens=N, texts={})
U = cfg.num_experts_per_tok
sizes = sorted({1, U // 2, U, 2 * U, 4 * U, 8 * U, 16 * U})


def replay(rows, k):
    """Hit rate of a k-slot LRU over one layer's picks; slots are whole experts. Each token's experts are loaded on arrival, so a cache smaller than a token's set still counts its hits."""
    cache, hits, total = [], 0, 0
    for row in rows:
        for e in row:
            total += 1
            if e in cache:
                hits += 1; cache.remove(e)
            cache.append(e)
            if len(cache) > k:
                cache.pop(0)
    return hits, total


for name, ids in texts.items():
    ids = ids[:N]
    assert len(ids) == N, len(ids)
    for v in log.values():
        v.clear()
    c = model.new_cache(N + 1)
    t0 = time.time()
    for s in range(0, N, CHUNK):
        model.forward(ids[s:s + CHUNK], c)
    res = dict(seconds=time.time() - t0, hit={})
    for k in sizes:
        h = t = 0
        for rows in log.values():
            a_, b_ = replay(rows, k); h += a_; t += b_
        res["hit"][str(k)] = h / t
    same = [len(set(a_) & set(b_)) / U for rows in log.values() for a_, b_ in zip(rows, rows[1:])]
    res["next_token_overlap"] = sum(same) / len(same)
    res["distinct_per_layer"] = sum(len({e for row in rows for e in row}) for rows in log.values()) / len(log)
    out["texts"][name] = res
    print(a.name, name, f"{res['seconds']:.0f}s; overlap with the next token {res['next_token_overlap']:.3f}; distinct experts per layer {res['distinct_per_layer']:.1f} of {cfg.num_experts}; hit by slots per layer " + ", ".join(f"{k}:{v:.3f}" for k, v in res["hit"].items()), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
