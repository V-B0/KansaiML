"""D5 (KANSAI_PROTOCOL.md 12.2, frozen): a pq pack from a teacher of any size, written like D3's (d3_formats.py) so
d3_train.py's Decoder reads it unchanged, then checked: the KL of the decoded pack from its own teacher on D3a's 256
measuring windows, and the teacher's test loss.
    python d5_pack.py --work W --data D --size L --teacher W/coreAB0_L.pt --format pq64 --out W/d5_L_pq64.hzip"""
import argparse, io, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ, evaluate
from d2_pack import hidden
from d3_rate import kmeans, kl
from d3_formats import Decoder, family
from kansai.hzip import HzipWriter, HzipReader, tokenizer_hash_of

R = os.path.join(HERE, "results", "d5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--size", required=True, choices=list(SIZES)); ap.add_argument("--teacher", required=True)
    ap.add_argument("--format", default="pq64"); ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None, help="the name in the result files (default: the size; D6's assistant: MTA)")
    ap.add_argument("--results", default=R)
    a = ap.parse_args()
    tag, res_dir = a.tag or a.size, a.results
    os.makedirs(res_dir, exist_ok=True)
    fam, n = family(a.format)
    assert fam == "pq", "D5 uses product-quantization packs"
    dev = torch.device("mps")
    cfg = SIZES[a.size]; D = cfg["d"]
    assert D % n == 0
    g = D // n
    teacher = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev)
    teacher.load_state_dict(torch.load(a.teacher, map_location=dev)); teacher.eval()
    E = teacher.emb.weight.detach().float()
    A = np.fromfile(os.path.join(a.work, "dirA", "train.u16"), dtype=np.uint16)
    nwin = (len(A) - 1) // SEQ
    rate = json.load(open(os.path.join(HERE, "results", "d3", "rate.json")))
    fit_w, eval_w = np.array(rate["fit_windows"]), rate["eval_windows"]
    win = lambda idx: torch.from_numpy(np.stack([A[s * SEQ:(s + 1) * SEQ] for s in idx]).astype(np.int64)).to(dev)
    t0 = time.time()
    with torch.no_grad():
        Hf = torch.cat([hidden(teacher, win(fit_w[i:i + 16])).float().reshape(-1, D) for i in range(0, 256, 16)])
        C = torch.stack([kmeans(Hf[:, j * g:(j + 1) * g].contiguous(), seed=j) for j in range(n)])     # (n, 256, g)
        side = dict(codebooks=C.cpu().numpy(), E=E.cpu().numpy())
        buf = io.BytesIO(); np.savez(buf, **side)
        with HzipWriter(a.out, kind="bytes", tokenizer_hash=tokenizer_hash_of(os.path.join(a.data, "tok8k.json")), codec="zlib") as w:
            w.add_chunk(buf.getvalue())
            for i in range(0, nwin, 16):
                idx = range(i, min(nwin, i + 16))
                H = hidden(teacher, win(idx)).float()
                for b in range(len(idx)):
                    h = H[b]
                    codes = [((h[:, j * g:(j + 1) * g] ** 2).sum(1, keepdim=True) - 2 * h[:, j * g:(j + 1) * g] @ C[j].T
                              + (C[j] ** 2).sum(1)).argmin(1) for j in range(n)]
                    w.add_chunk(torch.stack(codes, 1).to(torch.uint8).cpu().numpy().tobytes())
    pack = dict(size=a.size, tag=tag, format=a.format, windows=nwin, tokens=nwin * SEQ, pack_bytes=os.path.getsize(a.out),
                side_bytes=len(buf.getvalue()), seconds=time.time() - t0)
    json.dump(pack, open(os.path.join(res_dir, f"pack_{tag}_{a.format}.json"), "w"), indent=1)
    print(f"{a.size} {a.format} pack: {pack['pack_bytes'] / 1e6:.1f} MB "
          f"({(pack['pack_bytes'] - pack['side_bytes']) / pack['tokens']:.2f} bytes per token); {pack['seconds']:.0f}s", flush=True)

    # the check: the pack as a student will read it, against its teacher's own distribution
    rd = HzipReader(a.out); dec = Decoder(rd, a.format, dev)
    kls = []
    with torch.no_grad():
        for s in eval_w:
            X = A[s * SEQ:(s + 1) * SEQ].astype(np.int64)[None]
            P = F.softmax(hidden(teacher, torch.from_numpy(X).to(dev)).float().reshape(-1, D) @ E.T, dim=-1)
            kls.append(kl(P, dec([rd.read_chunk(s + 1)], X)))
    test = np.fromfile(os.path.join(a.work, "test.u16"), dtype=np.uint16)
    chk = dict(size=a.size, tag=tag, format=a.format, kl=float(np.mean(kls)), teacher_test_loss=evaluate(teacher, test, 1.0, False, dev))
    json.dump(chk, open(os.path.join(res_dir, f"check_{tag}_{a.format}.json"), "w"), indent=1)
    print(f"{a.size} teacher: test loss {chk['teacher_test_loss']:.4f}; {a.format} pack KL from it {chk['kl']:.4f} "
          f"(D3c's S-teacher pq64: 0.0129)", flush=True)


if __name__ == "__main__":
    main()
