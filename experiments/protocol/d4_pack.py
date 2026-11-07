"""D4 (KANSAI_PROTOCOL.md 12.2, frozen): a selective distillation pack. Full-fidelity hid8 entries (the teacher's final
hidden state, int8 with a float16 scale) at a fraction of split A's positions, nothing at the rest. chunk 0 = the
teacher's output matrix (.npz); then per aligned window: a 64-byte bitmap of the kept positions, their float16 scales,
and their int8 hidden states.
  chosen: the globally largest KL(teacher || reference) positions, the reference being a plainly trained core
  random: each position kept with probability frac (seed 77)
    python d4_pack.py --work W --data D --select chosen --frac 0.27 --reference results/c1/base_seed0.pt --out W/d4_chosen.hzip"""
import argparse, io, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, VOCAB
from d2_pack import hidden
from d3_rate import quant_vec, D
from kansai.hzip import HzipWriter, tokenizer_hash_of

BITMAP = SEQ // 8


def load(path, dev):
    cfg = SIZES["S"]
    m = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev)); m.eval()
    return m


def decode(raw):
    """-> (kept positions, their hidden states (k, D))"""
    keep = np.flatnonzero(np.unpackbits(np.frombuffer(raw[:BITMAP], dtype=np.uint8))[:SEQ])
    k = len(keep)
    sc = np.frombuffer(raw[BITMAP:BITMAP + 2 * k], dtype="<f2").astype(np.float32)
    q = np.frombuffer(raw[BITMAP + 2 * k:], dtype=np.int8).reshape(k, D).astype(np.float32)
    return keep, q * sc[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--select", choices=["chosen", "random"], required=True); ap.add_argument("--frac", type=float, default=0.27)
    ap.add_argument("--reference", default=os.path.join(HERE, "results", "c1", "base_seed0.pt")); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("mps")
    teacher = load(os.path.join(a.work, "coreAB0.pt"), dev)
    E = teacher.emb.weight.detach().float()
    A = np.fromfile(os.path.join(a.work, "dirA", "train.u16"), dtype=np.uint16)
    nwin = (len(A) - 1) // SEQ
    win = lambda idx: torch.from_numpy(np.stack([A[s * SEQ:(s + 1) * SEQ] for s in idx]).astype(np.int64)).to(dev)
    t0 = time.time()
    info = {}
    if a.select == "chosen":
        ref = load(a.reference, dev)
        scores = np.empty((nwin, SEQ), np.float32)
        with torch.no_grad():
            for i in range(0, nwin, 16):
                idx = range(i, min(nwin, i + 16))
                x = win(idx)
                lp = F.log_softmax(teacher(x).float(), dim=-1)
                lr = F.log_softmax(ref(x).float(), dim=-1)
                scores[i:i + len(idx)] = (lp.exp() * (lp - lr)).sum(-1).cpu().numpy()
        thr = float(np.quantile(scores, 1 - a.frac))
        mask = scores >= thr
        info.update(threshold=thr, kl_share_kept=float(scores[mask].sum() / scores.sum()), mean_kl=float(scores.mean()),
                    mean_kl_kept=float(scores[mask].mean()))
        print(f"scored {scores.size:,} positions in {time.time() - t0:.0f}s: mean KL(teacher || reference) {scores.mean():.4f}; "
              f"the kept {100 * mask.mean():.1f} % hold {100 * info['kl_share_kept']:.1f} % of it", flush=True)
        del scores
    else:
        mask = np.random.default_rng(77).random((nwin, SEQ)) < a.frac
    buf = io.BytesIO(); np.savez(buf, E=E.cpu().numpy())
    with HzipWriter(a.out, kind="bytes", tokenizer_hash=tokenizer_hash_of(os.path.join(a.data, "tok8k.json")), codec="zlib") as w, torch.no_grad():
        w.add_chunk(buf.getvalue())
        for i in range(0, nwin, 16):
            idx = range(i, min(nwin, i + 16))
            H = hidden(teacher, win(idx)).float()
            for b, s in enumerate(idx):
                keep = mask[s]
                raw = np.packbits(keep).tobytes()
                if keep.any():
                    q, sc = quant_vec(H[b][torch.from_numpy(keep).to(dev)], 8)
                    raw += sc.half().cpu().numpy().tobytes() + q.to(torch.int8).cpu().numpy().tobytes()
                w.add_chunk(raw)
    size = os.path.getsize(a.out)
    res = dict(select=a.select, frac=a.frac, kept_fraction=float(mask.mean()), windows=nwin, tokens=nwin * SEQ, pack_bytes=size,
               side_bytes=len(buf.getvalue()), bytes_per_token=(size - len(buf.getvalue())) / (nwin * SEQ), seconds=time.time() - t0, **info)
    os.makedirs(os.path.join(HERE, "results", "d4"), exist_ok=True)
    json.dump(res, open(os.environ.get("D4_PACK_JSON", os.path.join(HERE, "results", "d4", f"pack_{a.select}.json")), "w"), indent=1)
    print(f"{a.select} pack: {100 * res['kept_fraction']:.1f} % of positions, {size / 1e6:.0f} MB, {res['bytes_per_token']:.2f} bytes per token; "
          f"{res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
