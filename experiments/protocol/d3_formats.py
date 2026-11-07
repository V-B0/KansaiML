"""D3 (KANSAI_PROTOCOL.md 12.2, frozen): the pack formats of D3a, as a pack writer and a decoder for students. Uses
d3_rate.py's encoders and the same fitting windows, so a trained format is exactly the one that was measured.
A pack: chunk 0 = the side information stored once (an .npz: the teacher's output matrix, PCA mean and basis, or
product-quantization codebooks, or the unigram); then one chunk per aligned window of split A.
    python d3_formats.py --work W --data D --format pq16 --out W/d3_pq16.hzip"""
import argparse, io, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, VOCAB
from d2_pack import hidden, q16, dq16
from d3_rate import quant_vec, pack_bits, kmeans, D, K
from t3b2_logit_residual import file_tables, log_p_file
from kansai.hzip import HzipWriter, HzipReader, tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory


def family(fmt):
    for f in ("hid", "pca", "pq"):
        if fmt.startswith(f) and fmt[len(f):].isdigit():
            return f, int(fmt[len(f):])
    if fmt in ("tail8-uni", "tail8-kf"):
        return fmt, K
    raise ValueError(f"unknown format {fmt}")


def unpack_bits(raw, n, bits):
    planes = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:n * bits].reshape(n, bits)
    return (planes * (1 << np.arange(bits - 1, -1, -1))).sum(1)


def write(work, data, fmt, out, teacher_path=None):
    dev = torch.device("mps")
    cfg = SIZES["S"]
    teacher = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
    teacher.load_state_dict(torch.load(teacher_path or os.path.join(work, "coreAB0.pt"), map_location=dev)); teacher.eval()
    E = teacher.emb.weight.detach().float()
    A = np.fromfile(os.path.join(work, "dirA", "train.u16"), dtype=np.uint16)
    nwin = (len(A) - 1) // SEQ
    fit_w = np.array(json.load(open(os.path.join(HERE, "results", "d3", "rate.json")))["fit_windows"])
    win = lambda idx: torch.from_numpy(np.stack([A[s * SEQ:(s + 1) * SEQ] for s in idx]).astype(np.int64)).to(dev)
    fam, n = family(fmt)
    side = {}
    with torch.no_grad():
        if fam in ("pca", "pq"):
            Hf = torch.cat([hidden(teacher, win(fit_w[i:i + 16])).float().reshape(-1, D) for i in range(0, 256, 16)])
            if fam == "pca":
                mu = Hf.mean(0)
                U = torch.linalg.eigh((((Hf - mu).T @ (Hf - mu)) / len(Hf)).cpu())[1].flip(1).to(Hf.device)[:, :n]
                side.update(mu=mu.cpu().numpy(), U=U.cpu().numpy())
            else:
                side["codebooks"] = np.stack([kmeans(Hf[:, j * (D // n):(j + 1) * (D // n)].contiguous(), seed=j).cpu().numpy() for j in range(n)])
        if fam in ("hid", "pca", "pq"):
            side["E"] = E.cpu().numpy()
        if fam == "tail8-uni":
            side["u"] = ((np.bincount(A, minlength=VOCAB) + 1) / (len(A) + VOCAB)).astype(np.float32)
    buf = io.BytesIO(); np.savez(buf, **side)
    t0 = time.time()
    tensors = {k: torch.from_numpy(v).to(dev) for k, v in side.items() if k != "u"}
    with HzipWriter(out, kind="bytes", tokenizer_hash=tokenizer_hash_of(os.path.join(data, "tok8k.json")), codec="zlib") as w, torch.no_grad():
        w.add_chunk(buf.getvalue())
        for i in range(0, nwin, 16):
            idx = range(i, min(nwin, i + 16))
            H = hidden(teacher, win(idx)).float()
            for b in range(len(idx)):
                h = H[b]
                if fam == "hid":
                    q, sc = quant_vec(h, n)
                    raw = sc.half().cpu().numpy().tobytes() + pack_bits((q + 2 ** (n - 1) - 1).cpu().numpy(), n)
                elif fam == "pca":
                    q, sc = quant_vec((h - tensors["mu"]) @ tensors["U"], 8)
                    raw = sc.half().cpu().numpy().tobytes() + q.to(torch.int8).cpu().numpy().tobytes()
                elif fam == "pq":
                    g = D // n; C = tensors["codebooks"]
                    codes = [((h[:, j * g:(j + 1) * g] ** 2).sum(1, keepdim=True) - 2 * h[:, j * g:(j + 1) * g] @ C[j].T + (C[j] ** 2).sum(1)).argmin(1)
                             for j in range(n)]
                    raw = torch.stack(codes, 1).to(torch.uint8).cpu().numpy().tobytes()
                else:
                    P = F.softmax(h @ E.T, dim=-1)
                    top = P.topk(K, dim=-1)
                    r = np.maximum(1 - top.values.sum(-1).cpu().numpy(), 0)
                    raw = top.indices.cpu().numpy().astype("<u2").tobytes() + q16(top.values.cpu().numpy()).tobytes() + q16(r).tobytes()
                w.add_chunk(raw)
    res = dict(format=fmt, windows=nwin, tokens=nwin * SEQ, pack_bytes=os.path.getsize(out), side_bytes=len(buf.getvalue()), seconds=time.time() - t0)
    json.dump(res, open(os.path.join(HERE, "results", "d3", f"pack_{fmt}.json"), "w"), indent=1)
    print(f"{fmt} pack: {res['pack_bytes'] / 1e6:.1f} MB ({(res['pack_bytes'] - res['side_bytes']) / res['tokens']:.2f} bytes per token "
          f"+ {res['side_bytes'] / 1e6:.1f} MB stored once); {res['seconds']:.0f}s")


class Decoder:
    """Turns a batch of pack chunks into the teacher's distribution as the pack gives it, (N, V)."""

    def __init__(self, reader, fmt, dev, km=None):
        self.fam, self.n = family(fmt)
        self.dev = dev
        side = np.load(io.BytesIO(reader.read_chunk(0)), allow_pickle=False)
        self.side = {k: torch.from_numpy(side[k].copy()).to(dev) for k in side.files}
        self.km = km
        if self.fam == "tail8-kf":
            self.uni = torch.from_numpy(((km.unigram + 1) / (km.unigram.sum() + VOCAB)).astype(np.float32)).to(dev)

    def __call__(self, raws, X):
        if self.fam in ("hid", "pca", "pq"):
            hs = []
            for raw in raws:
                if self.fam == "hid":
                    sc = np.frombuffer(raw[:SEQ * 2], dtype="<f2").astype(np.float32)
                    q = unpack_bits(raw[SEQ * 2:], SEQ * D, self.n).reshape(SEQ, D).astype(np.float32) - (2 ** (self.n - 1) - 1)
                    hs.append(torch.from_numpy(q * sc[:, None]))
                elif self.fam == "pca":
                    sc = np.frombuffer(raw[:SEQ * 2], dtype="<f2").astype(np.float32)
                    z = np.frombuffer(raw[SEQ * 2:], dtype=np.int8).reshape(SEQ, self.n).astype(np.float32) * sc[:, None]
                    hs.append(torch.from_numpy(z))
                else:
                    hs.append(torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).reshape(SEQ, self.n).astype(np.int64)))
            H = torch.cat(hs).to(self.dev)
            if self.fam == "pca":
                H = self.side["mu"] + H @ self.side["U"].T
            elif self.fam == "pq":
                C = self.side["codebooks"]                                        # (M, 256, g)
                H = torch.cat([C[j][H[:, j]] for j in range(self.n)], 1)
            return F.softmax(H @ self.side["E"].T, dim=-1)
        ids = np.concatenate([np.frombuffer(r[:SEQ * K * 2], dtype="<u2").reshape(SEQ, K) for r in raws]).astype(np.int64)
        p = np.concatenate([dq16(np.frombuffer(r[SEQ * K * 2:SEQ * K * 3], dtype=np.uint8).reshape(SEQ, K)) for r in raws])
        rr = np.concatenate([dq16(np.frombuffer(r[SEQ * K * 3:], dtype=np.uint8)) for r in raws])
        ids, p, rr = (torch.from_numpy(v).to(self.dev) for v in (ids, p, rr))
        if self.fam == "tail8-uni":
            T = self.side["u"].expand(len(ids), -1).clone()
        else:
            T = log_p_file(file_tables(self.km, X), self.uni, self.dev).exp()
        T.scatter_(1, ids, 0.0)
        T = T / T.sum(1, keepdim=True) * rr[:, None]
        T.scatter_(1, ids, p)
        return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--format", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    write(a.work, a.data, a.format, a.out)
