"""D1 (KANSAI_PROTOCOL.md 12.2, frozen): write a distillation pack. The teacher reads split A in aligned 512-token
windows; for every position the pack keeps its top-8 next tokens and their probabilities (one byte each:
round(-16 ln p), steps of 1/16 nat), one window per zlib chunk of a .hzip file.
    python d1_pack.py --work W --data D --teacher W/coreAB0.pt --out W/d1_pack_A.hzip"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, VOCAB, evaluate
from kansai.hzip import HzipWriter, tokenizer_hash_of

K = 8


def encode(window_ids, window_logp):
    """(SEQ, K) uint16 ids and (SEQ, K) log-probabilities -> the chunk's bytes."""
    q = np.clip(np.rint(-16.0 * window_logp), 0, 255).astype(np.uint8)
    return window_ids.astype("<u2").tobytes() + q.tobytes()


def decode(raw):
    ids = np.frombuffer(raw[:SEQ * K * 2], dtype="<u2").reshape(SEQ, K)
    p = np.exp(-np.frombuffer(raw[SEQ * K * 2:], dtype=np.uint8).reshape(SEQ, K).astype(np.float32) / 16.0)
    return ids, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--teacher", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("mps")
    cfg = SIZES["S"]
    teacher = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
    teacher.load_state_dict(torch.load(a.teacher, map_location=dev)); teacher.eval()
    A = np.fromfile(os.path.join(a.work, "dirA", "train.u16"), dtype=np.uint16)
    n = (len(A) - 1) // SEQ
    th = tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))
    t0 = time.time()
    kept_mass = []
    with HzipWriter(a.out, kind="bytes", tokenizer_hash=th, codec="zlib") as w, torch.no_grad():
        for i in range(0, n, 16):
            idx = range(i, min(n, i + 16))
            x = torch.from_numpy(np.stack([A[s * SEQ:(s + 1) * SEQ] for s in idx]).astype(np.int64)).to(dev)
            lp = F.log_softmax(teacher(x).float(), dim=-1)
            top = lp.topk(K, dim=-1)
            ids, tl = top.indices.cpu().numpy(), top.values.cpu().numpy()
            kept_mass.append(np.exp(tl).sum(-1).mean())
            for b in range(len(idx)):
                w.add_chunk(encode(ids[b], tl[b]))
    valid = np.fromfile(os.path.join(a.work, "dirA", "valid.u16"), dtype=np.uint16)
    test = np.fromfile(os.path.join(a.work, "test.u16"), dtype=np.uint16)
    res = dict(windows=n, tokens=n * SEQ, k=K, pack_bytes=os.path.getsize(a.out), seconds=time.time() - t0,
               teacher_top8_mass=float(np.mean(kept_mass)), teacher_val=evaluate(teacher, valid, 1.0, False, dev),
               teacher_test=evaluate(teacher, test, 1.0, False, dev), a_tokens_bytes=int(len(A) * 2))
    json.dump(res, open(os.environ.get("D1_PACK_JSON", os.path.join(HERE, "results", "d1", "pack.json")), "w"), indent=1)
    print(f"pack: {n:,} windows, {res['pack_bytes'] / 1e6:.1f} MB (split A as uint16 tokens: {res['a_tokens_bytes'] / 1e6:.1f} MB); "
          f"the top 8 hold {100 * res['teacher_top8_mass']:.1f} % of the teacher's probability; teacher validation "
          f"{res['teacher_val']:.4f}, test {res['teacher_test']:.4f}; {res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
