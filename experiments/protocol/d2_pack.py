"""D2b (KANSAI_PROTOCOL.md 12.2, frozen): distillation packs that keep the teacher's whole distribution.
  tail8: chunk 0 = split A's add-one unigram (float32); then one chunk per aligned window: top-8 ids (uint16), their
         probabilities as round(-16 ln p) (uint8), and the leftover mass r as round(-16 ln r) (uint8).
  hid8:  chunk 0 = the teacher's output matrix (tied embedding, float32 V x d); then one chunk per window: the final
         hidden state (after the last norm) per position as int8 with one float16 scale.
    python d2_pack.py --work W --data D --format tail8 --out W/d2_tail8.hzip"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, VOCAB
from kansai.hzip import HzipWriter, tokenizer_hash_of

K = 8
D = SIZES["S"]["d"]


def q16(p):
    return np.clip(np.rint(-16.0 * np.log(np.maximum(p, 1e-30))), 0, 255).astype(np.uint8)


def dq16(q):
    return np.exp(-q.astype(np.float32) / 16.0)


def decode_tail8(raw):
    ids = np.frombuffer(raw[:SEQ * K * 2], dtype="<u2").reshape(SEQ, K)
    p = dq16(np.frombuffer(raw[SEQ * K * 2:SEQ * K * 3], dtype=np.uint8).reshape(SEQ, K))
    r = dq16(np.frombuffer(raw[SEQ * K * 3:], dtype=np.uint8))
    return ids, p, r


def decode_hid8(raw):
    scale = np.frombuffer(raw[:SEQ * 2], dtype="<f2").astype(np.float32)
    q = np.frombuffer(raw[SEQ * 2:], dtype=np.int8).reshape(SEQ, D).astype(np.float32)
    return q * scale[:, None]


def hidden(model, ids):
    """The teacher's final hidden state, after its last norm (its logits are this @ emb.T)."""
    T = ids.shape[1]
    x = model.emb(ids)
    for b in model.blocks:
        x = b(x, 1.0, False, model.cos[:T], model.sin[:T])
    return model.norm(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--format", choices=["tail8", "hid8"], required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default=None)
    a = ap.parse_args()
    dev = torch.device("mps")
    cfg = SIZES["S"]
    teacher = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
    teacher.load_state_dict(torch.load(a.teacher or os.path.join(a.work, "coreAB0.pt"), map_location=dev)); teacher.eval()
    A = np.fromfile(os.path.join(a.work, "dirA", "train.u16"), dtype=np.uint16)
    n = (len(A) - 1) // SEQ
    t0 = time.time()
    stats = []
    with HzipWriter(a.out, kind="bytes", tokenizer_hash=tokenizer_hash_of(os.path.join(a.data, "tok8k.json")), codec="zlib") as w, torch.no_grad():
        if a.format == "tail8":
            uni = (np.bincount(A, minlength=VOCAB).astype(np.float64) + 1) / (len(A) + VOCAB)
            w.add_chunk(uni.astype("<f4").tobytes())
        else:
            w.add_chunk(teacher.emb.weight.detach().float().cpu().numpy().astype("<f4").tobytes())
        for i in range(0, n, 16):
            idx = range(i, min(n, i + 16))
            x = torch.from_numpy(np.stack([A[s * SEQ:(s + 1) * SEQ] for s in idx]).astype(np.int64)).to(dev)
            if a.format == "tail8":
                p = F.softmax(teacher(x).float(), dim=-1)
                top = p.topk(K, dim=-1)
                ids, tp = top.indices.cpu().numpy(), top.values.cpu().numpy()
                r = np.maximum(1.0 - tp.sum(-1), 0.0)
                stats.append(float(r.mean()))
                for b in range(len(idx)):
                    w.add_chunk(ids[b].astype("<u2").tobytes() + q16(tp[b]).tobytes() + q16(r[b]).tobytes())
            else:
                h = hidden(teacher, x).float().cpu().numpy()                     # (B, SEQ, D)
                scale = np.maximum(np.abs(h).max(-1), 1e-12) / 127.0
                qv = np.clip(np.rint(h / scale[..., None]), -127, 127).astype(np.int8)
                stats.append(float(np.abs(qv * scale[..., None] - h).max() / np.abs(h).max()))
                for b in range(len(idx)):
                    w.add_chunk(scale[b].astype("<f2").tobytes() + qv[b].tobytes())
    res = dict(format=a.format, windows=n, tokens=n * SEQ, pack_bytes=os.path.getsize(a.out), seconds=time.time() - t0,
               mean_tail_mass=float(np.mean(stats)) if a.format == "tail8" else None,
               max_rel_quant_error=float(np.max(stats)) if a.format == "hid8" else None)
    os.makedirs(os.path.join(HERE, "results", "d2"), exist_ok=True)
    json.dump(res, open(os.environ.get("D2_PACK_JSON", os.path.join(HERE, "results", "d2", f"pack_{a.format}.json")), "w"), indent=1)
    print(f"{a.format} pack: {n:,} windows, {res['pack_bytes'] / 1e6:.1f} MB ({res['pack_bytes'] / (n * SEQ):.1f} bytes per token); "
          f"{res['seconds']:.0f}s" + (f"; mean leftover mass {res['mean_tail_mass']:.3f}" if a.format == "tail8" else
                                      f"; largest quantization error {res['max_rel_quant_error']:.2e} of the largest value"))


if __name__ == "__main__":
    main()
