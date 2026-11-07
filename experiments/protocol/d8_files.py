"""D8 (frozen): files keyed by state codes and tokens, at the fixed budget.
    python d8_files.py control --work W --data D --ref W/knowledge_x_m50K255.hzip     (token control: must match exactly)
    python d8_files.py files --work W --data D --scheme S --tag tuned0
    python d8_files.py shuffled --work W --data D --scheme S --tag tuned0 --m 50"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory, _group, _prune, V_BITS, _U64
from gate1a_train import SEQ
from p3_score_core import windows
from d8_lib import SCHEMES, K, BUDGET, MS, level_hash, score

ap = argparse.ArgumentParser(); ap.add_argument("what")
ap.add_argument("--work", required=True); ap.add_argument("--data", required=True); ap.add_argument("--ref")
ap.add_argument("--scheme"); ap.add_argument("--tag"); ap.add_argument("--m", type=int); ap.add_argument("--budget", type=int, default=BUDGET)
ap.add_argument("--results", default=os.path.join(HERE, "results", "d8"))
a = ap.parse_args(); W = a.work
os.makedirs(a.results, exist_ok=True)
th = tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))
B = np.fromfile(os.path.join(W, "B.u16"), dtype=np.uint16); n = len(B)
uni = np.bincount(B.astype(np.int64), minlength=1 << V_BITS)


def table(levels, codes, m0, shuffle=False):
    """Exact counts per level, pruned at m0. Token positions run over the whole stream, like from_tokens; a state needs a code."""
    target = B[1:]
    if shuffle:
        target = np.random.default_rng(0).permutation(target)
    out = {}
    for lv, spec in enumerate(levels, 1):
        t0 = time.time()
        first = max(spec[0] - 1, 0)
        last = len(codes) if spec[1] else n - 1
        keys = np.empty(last - first, dtype=_U64)
        for s in range(0, last - first, 8_000_000):
            idx = np.arange(first + s, min(first + s + 8_000_000, last))
            keys[s:s + len(idx)] = (level_hash(B, codes, spec, lv, idx) << _U64(V_BITS)) | target[idx].astype(_U64)
        keys.sort()
        ctx, totals, gstart, tok, counts = _group(keys); del keys
        out[lv] = KnowledgeMemory._table(*_prune(ctx, totals, gstart, tok, counts, m0, K))
        print(f"level {lv} {spec}: {len(out[lv]['keys'])} contexts, {len(out[lv]['tok'])} rows; {time.time() - t0:.0f}s", flush=True)
    return out


def cut(tables, m):
    out = {}
    for lv, t in tables.items():
        keep = t["totals"] >= m
        rows = np.repeat(keep, t["lens"])
        out[lv] = KnowledgeMemory._table(t["keys"][keep], t["totals"][keep], t["lens"][keep], t["tok"][rows], t["cnt"][rows])
    return out


if a.what == "control":
    levels = SCHEMES["T"]
    ref = KnowledgeMemory.load(a.ref, expected_tokenizer=th)
    mine = cut(table(levels, np.zeros((0, 4), np.uint8), 50), 50)
    for lv in ref.tables:
        for f in ("keys", "totals", "lens", "tok", "cnt"):
            if not np.array_equal(mine[lv][f], ref.tables[lv][f]):
                raise SystemExit(f"INVALID: level {lv} field {f} differs from the reference file")
    print("tables identical to the reference file", flush=True)
    X, Y = windows(np.fromfile(os.path.join(W, "valid.u16"), dtype=np.uint16))
    got = score(KnowledgeMemory((1, 2, 3, 4), K, 50, 0, mine, uni, th), levels, X, Y, np.zeros((X.size, 4), np.uint8))
    want = ref.score_windows(X, Y)
    for g, w in zip(got, want):
        if not np.array_equal(g, w.ravel()):
            raise SystemExit("INVALID: D8's scorer differs from the file's own on validation")
    print("CONTROL OK: tables and scores match the reference exactly", flush=True)
    json.dump(dict(ok=True), open(os.path.join(a.results, "control.json"), "w"))
    sys.exit(0)

levels = SCHEMES[a.scheme]
orders = tuple(range(1, len(levels) + 1))
codes = np.load(os.path.join(W, f"d8_codes_{a.tag}_B.npy"), mmap_mode="r")
if a.what == "shuffled":
    t = table(levels, codes, a.m, shuffle=True)
    KnowledgeMemory(orders, K, a.m, 0, t, uni, th).save(os.path.join(W, f"d8_shuffled_{a.scheme}_{a.tag}.hzip"))
    sys.exit(0)

cb = os.path.join(W, f"d8_cb_{a.tag}.npz"); side = os.path.getsize(cb)
base = table(levels, codes, MS[0])
path = os.path.join(W, f"d8_{a.scheme}_{a.tag}.hzip")
lo, hi, best = 0, len(MS) - 1, None
while lo <= hi:                                               # sizes fall as m rises, so a binary search finds the smallest m that fits
    mid = (lo + hi) // 2
    KnowledgeMemory(orders, K, MS[mid], 0, cut(base, MS[mid]), uni, th).save(path)
    size = os.path.getsize(path) + side
    print(f"{a.scheme} {a.tag} m={MS[mid]}: {size} bytes with codebooks", flush=True)
    if size <= a.budget:
        best, hi = mid, mid - 1
    else:
        lo = mid + 1
if best is None:
    raise SystemExit("no m fits")
t = cut(base, MS[best])
KnowledgeMemory(orders, K, MS[best], 0, t, uni, th).save(path)
res = dict(scheme=a.scheme, tag=a.tag, m=MS[best], bytes=os.path.getsize(path) + side, side_bytes=side, path=path,
           contexts={lv: int(len(x["keys"])) for lv, x in t.items()}, rows={lv: int(len(x["tok"])) for lv, x in t.items()})
assert res["bytes"] <= a.budget
json.dump(res, open(os.path.join(a.results, f"file_{a.scheme}_{a.tag}.json"), "w"), indent=1)
print(f"{a.scheme} {a.tag}: m={res['m']}, {res['bytes']} bytes", flush=True)
