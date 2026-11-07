"""D7 (frozen): the m = 20 hard table for the build, and files from soft counts at the fixed budget.
    python d7_files.py table --work W --data D --out W/d7_hard_m20.npz
    python d7_files.py files --work W --data D --table W/d7_hard_m20.npz --soft W/d7_soft_L.npz --tag L"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory

ORDERS = (1, 2, 3, 4); BUDGET = 47_031_076; MS = (20, 25, 30, 40, 50, 60, 75, 100); SCALES = (1, 4, 16)


def build(t, soft, uni, S, m, th):
    tables = {}
    for k in ORDERS:
        keep_ctx = t[f"totals{k}"] >= m
        offs = t[f"offsets{k}"]; lens = np.diff(offs)
        g = np.repeat(np.arange(len(lens)), lens)
        c = np.rint(soft[f"soft{k}"] * S).astype(np.int64)
        rows = keep_ctx[g] & (c > 0)
        g2, tok, c = g[rows], t[f"tok{k}"][rows], c[rows]
        order = np.lexsort((tok, -c, g2))                       # the hard file's order: by context, count descending, token
        g2, tok, c = g2[order], tok[order], c[order]
        new_lens = np.bincount(g2, minlength=len(lens))[keep_ctx].astype(np.uint8)
        tables[k] = KnowledgeMemory._table(t[f"keys{k}"][keep_ctx], t[f"totals{k}"][keep_ctx] * S, new_lens, tok, c)
    return KnowledgeMemory(ORDERS, 255, m, 0, tables, uni, th)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what")
    ap.add_argument("--work", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out")
    ap.add_argument("--table"); ap.add_argument("--soft"); ap.add_argument("--tag")
    a = ap.parse_args()
    th = tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))
    if a.what == "table":
        km = KnowledgeMemory.from_tokens(np.fromfile(os.path.join(a.work, "B.u16"), dtype=np.uint16), K=255, m=20, seed=0, tokenizer_hash=th)
        d = dict(unigram=km.unigram)
        for k in ORDERS:
            tb = km.tables[k]
            d.update({f"keys{k}": tb["keys"], f"offsets{k}": tb["offsets"], f"tok{k}": tb["tok"], f"cnt{k}": tb["cnt"], f"totals{k}": tb["totals"]})
        np.savez(a.out, **d)
        print({k: (len(km.tables[k]["keys"]), len(km.tables[k]["tok"])) for k in ORDERS}, flush=True)
        return
    t = np.load(a.table); soft = np.load(a.soft); uni = t["unigram"]
    out = {}
    for S in SCALES:
        for m in MS:                                            # the smallest m that fits
            path = os.path.join(a.work, f"d7_{a.tag}_S{S}.hzip")
            build(t, soft, uni, S, m, th).save(path)
            size = os.path.getsize(path)
            print(f"{a.tag} S={S} m={m}: {size} bytes", flush=True)
            if size <= BUDGET:
                out[S] = dict(m=m, bytes=size, path=path)
                break
        else:
            raise SystemExit(f"no m fits at S={S}")
    os.makedirs(os.path.join(HERE, "results", "d7"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "d7", f"files_{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
