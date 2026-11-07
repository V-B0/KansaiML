"""C7 data preparation (protocol frozen in KANSAI_PROTOCOL.md section 9.4): de-duplicate WikiText-103 chunks, score
them with reference models, store the scores as hyperzip metadata, and build the training sets of the arms.

    python c7_prepare.py dedup  --data D --work W
    python c7_prepare.py halves --data D --work W
    python c7_prepare.py score  --data D --work W      (needs W/ref0.pt, W/ref1.pt from gate1a_train.py --save)
    python c7_prepare.py arms   --data D --work W
"""
import argparse, json, os, shutil, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
CH = 4096          # tokens per chunk
NGRAM = 16
SAMPLE = 16        # keep 1 in SAMPLE n-gram hashes
P1 = np.uint64(0x9E3779B97F4A7C15)
P2 = np.uint64(0xD6E8FEB86659FD93)


def load_chunks(data):
    tok = np.fromfile(os.path.join(data, "train.u16"), dtype=np.uint16)
    n = (len(tok) - 1) // CH          # keep one spare token for the final window's target
    return tok, n


def dedup(a):
    tok, n = load_chunks(a.data)
    total = n * CH
    hashes, chunk_of = [], []
    BLOCK = 8_000_000
    t0 = time.time()
    with np.errstate(over="ignore"):
        for start in range(0, total - NGRAM + 1, BLOCK):
            end = min(start + BLOCK, total - NGRAM + 1)
            b = tok[start:end + NGRAM - 1].astype(np.uint64)
            h = np.zeros(end - start, dtype=np.uint64)
            for k in range(NGRAM):
                h = h * P1 + b[k:k + end - start]
            h ^= h >> np.uint64(32)
            h *= P2
            h ^= h >> np.uint64(32)
            idx = np.nonzero((h & np.uint64(SAMPLE - 1)) == 0)[0]
            hashes.append(h[idx])
            chunk_of.append(((idx + start) // CH).astype(np.int32))
    hashes, chunk_of = np.concatenate(hashes), np.concatenate(chunk_of)
    uniq, first = np.unique(hashes, return_index=True)
    first_chunk = chunk_of[first]
    seen_earlier = first_chunk[np.searchsorted(uniq, hashes)] < chunk_of
    n_sampled = np.bincount(chunk_of, minlength=n)
    n_seen = np.bincount(chunk_of, weights=seen_earlier, minlength=n)
    frac = np.where(n_sampled > 0, n_seen / np.maximum(n_sampled, 1), 0.0)
    ok = n_sampled >= 20
    report = {"chunks": int(n), "tokens": int(total), "sampled_hashes": int(len(hashes)), "seconds": round(time.time() - t0, 1)}
    for thr in (0.2, 0.5, 0.8):
        report[f"dup_fraction_ge_{int(thr * 100)}pct"] = float(np.mean(ok & (frac >= thr)))
    dup = ok & (frac >= 0.5)
    report["dropped_chunks"] = int(dup.sum())
    report["kept_chunks"] = int(n - dup.sum())
    os.makedirs(a.work, exist_ok=True)
    np.save(os.path.join(a.work, "dup_frac.npy"), frac.astype(np.float32))
    np.save(os.path.join(a.work, "keep.npy"), ~dup)
    json.dump(report, open(os.path.join(a.work, "dedup_report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


def halves(a):
    tok, n = load_chunks(a.data)
    h = n // 2
    for i, (lo, hi) in enumerate(((0, h), (h, n))):
        d = os.path.join(a.work, f"half{i}")
        os.makedirs(d, exist_ok=True)
        tok[lo * CH:hi * CH].tofile(os.path.join(d, "train.u16"))
        for f in ("valid.u16", "test.u16"):
            shutil.copy(os.path.join(a.data, f), os.path.join(d, f))
        print(f"half{i}: chunks {lo}..{hi - 1}, {(hi - lo) * CH:,} tokens")
    json.dump({"split": h, "chunks": n}, open(os.path.join(a.work, "halves.json"), "w"))


def score(a):
    import torch, torch.nn.functional as F
    from gate1a_train import LM, SIZES, SEQ, VOCAB
    tok, n = load_chunks(a.data)
    h = n // 2
    dev = torch.device("mps")
    cfg = SIZES["S"]
    out = np.full(n, np.nan, dtype=np.float32)
    per = CH // SEQ
    t0 = time.time()
    for ref, (lo, hi) in ((1, (0, h)), (0, (h, n))):      # ref1 (trained on half 1) scores half 0, and vice versa
        model = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
        model.load_state_dict(torch.load(os.path.join(a.work, f"ref{ref}.pt"), map_location=dev))
        model.eval()
        with torch.no_grad():
            for c0 in range(lo, hi, 8):
                c1 = min(hi, c0 + 8)
                xs, ys = [], []
                for c in range(c0, c1):
                    for w in range(per):
                        s = c * CH + w * SEQ
                        xs.append(tok[s:s + SEQ]); ys.append(tok[s + 1:s + SEQ + 1])
                x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(dev)
                y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(dev)
                loss = F.cross_entropy(model(x).view(-1, VOCAB), y.view(-1), reduction="none").view(len(xs), SEQ).mean(1)
                out[c0:c1] = loss.view(c1 - c0, per).mean(1).cpu().numpy()
                if (c0 - lo) % 800 == 0:
                    print(f"ref{ref} scoring chunks {c0}/{hi}  {time.time() - t0:.0f}s", flush=True)
        del model
    assert not np.isnan(out).any()
    np.save(os.path.join(a.work, "scores.npy"), out)
    print(f"scored {n} chunks: mean {out.mean():.4f} nats/token, sd {out.std():.4f}, min {out.min():.3f}, max {out.max():.3f}")


def arms(a):
    from kansai.hzip import HzipReader, HzipWriter
    tok, n = load_chunks(a.data)
    keep = np.load(os.path.join(a.work, "keep.npy"))
    scores = np.load(os.path.join(a.work, "scores.npy"))
    ids = np.nonzero(keep)[0]
    path = os.path.join(a.work, "scored.hzip")
    with HzipWriter(path, "tokens", codec="raw") as w:
        for c in ids:
            w.add_tokens(tok[c * CH:(c + 1) * CH], quality=-float(scores[c]), difficulty=float(scores[c]))
    np.save(os.path.join(a.work, "hzip_chunk_ids.npy"), ids)
    stats = {"nonduplicate_chunks": int(len(ids))}
    with HzipReader(path, cache_chunks=4) as r:
        k = int(np.ceil(0.2 * r.n_chunks))
        sel = {"E": r.select({"top_quality": 0.2, "order": "shuffle"}, seed=0)}
        order = np.argsort(scores[ids], kind="stable")             # ascending loss
        mid = r.n_chunks // 2
        band = order[mid - k // 2: mid - k // 2 + k]
        sel["M"] = list(np.random.default_rng(7).permutation(band))
        for s in range(3):
            sel[f"R{s}"] = list(np.random.default_rng(1000 + s).permutation(r.n_chunks)[:k])
        assert len(sel["E"]) == k, (len(sel["E"]), k)
        for name, chosen in sel.items():
            d = os.path.join(a.work, "arms", name)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "train.u16"), "wb") as f:
                for i in chosen:
                    r.read_tokens(int(i)).tofile(f)
            for fn in ("valid.u16", "test.u16"):
                shutil.copy(os.path.join(a.data, fn), os.path.join(d, fn))
            sc = scores[ids[np.array(chosen, dtype=int)]]
            stats[name] = {"chunks": len(chosen), "tokens": len(chosen) * CH, "mean_ref_loss": float(sc.mean()), "min": float(sc.min()), "max": float(sc.max())}
            print(f"arm {name}: {len(chosen)} chunks, {len(chosen) * CH:,} tokens, reference loss mean {sc.mean():.3f} (range {sc.min():.2f}..{sc.max():.2f})")
    stats["all_nonduplicate_mean_ref_loss"] = float(scores[ids].mean())
    json.dump(stats, open(os.path.join(a.work, "arms_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dedup", "halves", "score", "arms"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    globals()[a.stage](a)
