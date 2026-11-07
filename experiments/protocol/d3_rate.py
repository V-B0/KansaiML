"""D3a (KANSAI_PROTOCOL.md 12.2, frozen): the rate-distortion map of distillation-pack formats. For each format, the
bytes per position after zlib (one chunk per window, as a pack stores it) and the mean KL(teacher || rebuilt) in
nats, measured on 256 aligned windows of split A; codebooks and bases are fitted on 256 other windows. Then B16 and
B32 are chosen by the frozen rule.
    python d3_rate.py --work W --data D"""
import argparse, json, math, os, sys, time, zlib
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, VOCAB
from d2_pack import hidden, q16, dq16
from t3b2_logit_residual import file_tables, log_p_file
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory

D = SIZES["S"]["d"]
K = 8


def quant_vec(h, bits):
    """per-position symmetric quantization: integer codes and the float16 scale"""
    qmax = 2 ** (bits - 1) - 1
    scale = (h.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qmax).half().float()
    return torch.clamp(torch.round(h / scale), -qmax, qmax), scale


def pack_bits(codes, bits):
    """codes: (n, m) small non-negative ints -> bytes, `bits` bits each"""
    c = codes.astype(np.uint8).reshape(-1, 1)
    planes = np.unpackbits(c, axis=1)[:, 8 - bits:]            # the low `bits` bits, most significant first
    return np.packbits(planes.reshape(-1)).tobytes()


def kmeans(X, k=256, iters=25, seed=0):
    g = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g)[:k].to(X.device)].clone()
    for _ in range(iters):
        d = (X * X).sum(1, keepdim=True) - 2 * X @ C.T + (C * C).sum(1)
        a = d.argmin(1)
        S = torch.zeros_like(C).index_add_(0, a, X)
        n = torch.bincount(a, minlength=k).float()
        C = torch.where(n[:, None] > 0, S / n.clamp_min(1)[:, None], C)
    return C


def kl(P, Q):
    return float((P * (P.clamp_min(1e-30).log() - Q.clamp_min(1e-30).log())).sum(-1).mean())


def tail_target(P, u_rows, k=K):
    """top k of P as they are (after the pack's 1/16-nat byte quantization), the leftover r spread over the other
    tokens in proportion to u_rows (rows: a distribution over the vocabulary per position)."""
    top = P.topk(k, dim=-1)
    p = torch.from_numpy(dq16(q16(top.values.cpu().numpy()))).to(P.device)
    r = torch.from_numpy(dq16(q16(np.maximum(1 - top.values.sum(-1).cpu().numpy(), 0)))).to(P.device)
    T = u_rows.clone()
    T.scatter_(1, top.indices, 0.0)
    T = T / T.sum(1, keepdim=True) * r[:, None]
    T.scatter_(1, top.indices, p)
    raw = top.indices.cpu().numpy().astype("<u2").tobytes() + q16(top.values.cpu().numpy()).tobytes() + q16(r.cpu().numpy()).tobytes()
    return T, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
    a = ap.parse_args()
    dev = torch.device("mps")
    cfg = SIZES["S"]
    teacher = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
    teacher.load_state_dict(torch.load(os.path.join(a.work, "coreAB0.pt"), map_location=dev)); teacher.eval()
    E = teacher.emb.weight.detach().float()
    A = np.fromfile(os.path.join(a.work, "dirA", "train.u16"), dtype=np.uint16)
    nwin = (len(A) - 1) // SEQ
    pick = np.random.default_rng(123).choice(nwin, 512, replace=False)
    fit_w, eval_w = pick[:256], pick[256:]
    win = lambda idx: torch.from_numpy(np.stack([A[s * SEQ:(s + 1) * SEQ] for s in idx]).astype(np.int64)).to(dev)
    t0 = time.time()
    with torch.no_grad():
        Hf = torch.cat([hidden(teacher, win(fit_w[i:i + 16])).float().reshape(-1, D) for i in range(0, 256, 16)])
        mu = Hf.mean(0)
        U = torch.linalg.eigh((((Hf - mu).T @ (Hf - mu)) / len(Hf)).cpu())[1].flip(1).to(Hf.device)       # principal directions, largest first
        pq = {M: [kmeans(Hf[:, j * (D // M):(j + 1) * (D // M)].contiguous(), seed=j) for j in range(M)] for M in (64, 32, 16, 8, 4)}
    print(f"fitted PCA and product-quantization codebooks on {len(Hf):,} positions in {time.time() - t0:.0f}s", flush=True)
    km = KnowledgeMemory.load(os.path.join(a.work, "knowledge_x_m50K255.hzip"), expected_tokenizer=tokenizer_hash_of(os.path.join(a.data, "tok8k.json")))
    uni_kf = torch.from_numpy(((km.unigram + 1) / (km.unigram.sum() + VOCAB)).astype(np.float32)).to(dev)
    uniA = torch.from_numpy(((np.bincount(A, minlength=VOCAB) + 1) / (len(A) + VOCAB)).astype(np.float32)).to(dev)

    names = [f"hid{b}" for b in (8, 6, 4, 3, 2)] + [f"pca{r}" for r in (64, 32, 16, 8)] + [f"pq{m}" for m in (64, 32, 16, 8, 4)] + ["tail8-uni", "tail8-kf"]
    kls = {n: [] for n in names}; sizes = {n: 0 for n in names}
    once = {"hid": E.numel() * 4, "pca": (D + D * 64) * 4 + E.numel() * 4, "pq": sum(256 * (D // m) * m for m in (64, 32, 16, 8, 4)) // 5 * 4 + E.numel() * 4,
            "tail8-uni": VOCAB * 4, "tail8-kf": os.path.getsize(os.path.join(a.work, "knowledge_x_m50K255.hzip"))}
    t0 = time.time()
    with torch.no_grad():
        for i, s in enumerate(eval_w):
            x = win([s])
            h = hidden(teacher, x).float().reshape(-1, D)
            P = F.softmax(h @ E.T, dim=-1)
            for b in (8, 6, 4, 3, 2):
                q, sc = quant_vec(h, b)
                kls[f"hid{b}"].append(kl(P, F.softmax((q * sc) @ E.T, dim=-1)))
                codes = (q + 2 ** (b - 1) - 1).cpu().numpy()
                sizes[f"hid{b}"] += len(zlib.compress(sc.half().cpu().numpy().tobytes() + pack_bits(codes, b)))
            for r in (64, 32, 16, 8):
                z = (h - mu) @ U[:, :r]
                q, sc = quant_vec(z, 8)
                kls[f"pca{r}"].append(kl(P, F.softmax((mu + (q * sc) @ U[:, :r].T) @ E.T, dim=-1)))
                sizes[f"pca{r}"] += len(zlib.compress(sc.half().cpu().numpy().tobytes() + q.to(torch.int8).cpu().numpy().tobytes()))
            for m in (64, 32, 16, 8, 4):
                g = D // m
                rec, codes = torch.empty_like(h), []
                for j, C in enumerate(pq[m]):
                    sub = h[:, j * g:(j + 1) * g]
                    c = ((sub * sub).sum(1, keepdim=True) - 2 * sub @ C.T + (C * C).sum(1)).argmin(1)
                    rec[:, j * g:(j + 1) * g] = C[c]
                    codes.append(c.to(torch.uint8).cpu().numpy())
                kls[f"pq{m}"].append(kl(P, F.softmax(rec @ E.T, dim=-1)))
                sizes[f"pq{m}"] += len(zlib.compress(np.stack(codes, 1).tobytes()))
            T, raw = tail_target(P, uniA.expand(len(P), -1))
            kls["tail8-uni"].append(kl(P, T)); sizes["tail8-uni"] += len(zlib.compress(raw))
            Pkf = log_p_file(file_tables(km, x.cpu().numpy()), uni_kf, dev).exp()
            T, raw = tail_target(P, Pkf)
            kls["tail8-kf"].append(kl(P, T)); sizes["tail8-kf"] += len(zlib.compress(raw))
            if i % 64 == 63:
                print(f"  {i + 1} of 256 measuring windows ({time.time() - t0:.0f}s)", flush=True)
    npos = 256 * SEQ
    rows = []
    for n in names:
        fam = "hid" if n.startswith("hid") else "pca" if n.startswith("pca") else "pq" if n.startswith("pq") else n
        rows.append(dict(format=n, bytes_per_position=sizes[n] / npos, kl=float(np.mean(kls[n])), stored_once_bytes=once[fam]))
    rows.sort(key=lambda r: r["bytes_per_position"])
    print(f"\n{'format':>10} {'B/position':>11} {'KL (nats)':>11}")
    for r in rows:
        print(f"{r['format']:>10} {r['bytes_per_position']:11.2f} {r['kl']:11.5f}")
    b16 = min((r for r in rows if r["bytes_per_position"] <= 16), key=lambda r: r["kl"])
    b32 = min((r for r in rows if 16 < r["bytes_per_position"] <= 32), key=lambda r: r["kl"])
    out = dict(rows=rows, B16=b16["format"], B32=b32["format"], fit_windows=fit_w.tolist(), eval_windows=eval_w.tolist())
    os.makedirs(os.path.join(HERE, "results", "d3"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "d3", "rate.json"), "w"), indent=1)
    print(f"\nchosen by the frozen rule: B16 = {b16['format']} ({b16['bytes_per_position']:.2f} B, KL {b16['kl']:.4f}); "
          f"B32 = {b32['format']} ({b32['bytes_per_position']:.2f} B, KL {b32['kl']:.4f})")


if __name__ == "__main__":
    main()
