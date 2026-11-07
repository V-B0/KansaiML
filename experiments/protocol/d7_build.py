"""D7 (KANSAI_PROTOCOL.md 12.2, frozen): soft counts for a knowledge table. At every position of B, the distribution of a
teacher is added to the stored continuations of each stored context ending there. --control uses the actual next token
instead of a teacher, and must reproduce the table's own counts exactly. Occurrences per context must equal its total.
    python d7_build.py --work W --table W/d7_hard_m20.npz --size L --teacher W/coreAB0_L.pt --out W/d7_soft_L.npz
    python d7_build.py --work W --table W/d7_hard_m20.npz --control --out W/d7_soft_control.npz"""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from gate1a_train import LM, SIZES, SEQ
from kansai.knowledge import context_hash

ORDERS = (1, 2, 3, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--table", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--size", choices=list(SIZES)); ap.add_argument("--teacher"); ap.add_argument("--control", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    B = np.fromfile(os.path.join(a.work, "B.u16"), dtype=np.uint16)
    t = np.load(a.table)
    keys = {k: t[f"keys{k}"] for k in ORDERS}; offs = {k: t[f"offsets{k}"] for k in ORDERS}; toks = {k: t[f"tok{k}"] for k in ORDERS}
    totals = {k: t[f"totals{k}"] for k in ORDERS}
    soft = {k: np.zeros(len(toks[k]), np.float64) for k in ORDERS}
    seen = {k: np.zeros(len(keys[k]), np.int64) for k in ORDERS}
    dev = torch.device("mps")
    teacher = None
    if not a.control:
        c = SIZES[a.size]
        teacher = LM(c["d"], c["L"], c["nh"], c["h"]).to(dev)
        teacher.load_state_dict(torch.load(a.teacher, map_location=dev)); teacher.eval()
    n_pos = len(B) - 1                                       # positions with a next token
    tt, lp, cnt = time.time(), 0.0, 0
    with torch.no_grad():
        for s in range(0, n_pos, SEQ * 32):
            e = min(s + SEQ * 32, n_pos)
            starts = range(s, e, SEQ)
            P = None
            if teacher is not None:
                Ps = []
                full = [q for q in starts if q + SEQ <= e]
                if full:
                    x = torch.from_numpy(np.stack([B[q:q + SEQ] for q in full]).astype(np.int64)).to(dev)
                    Ps.append(F.softmax(teacher(x).float().view(-1, teacher.emb.weight.shape[0]), dim=-1))
                if full[-1] + SEQ < e if full else True:             # the tail, shorter than a window
                    q = full[-1] + SEQ if full else s
                    x = torch.from_numpy(B[q:e].astype(np.int64))[None].to(dev)
                    Ps.append(F.softmax(teacher(x).float().view(-1, teacher.emb.weight.shape[0]), dim=-1))
                P = torch.cat(Ps)
                y_ = torch.from_numpy(B[s + 1:e + 1].astype(np.int64)).to(dev)
                lp += float(-P.gather(1, y_[:, None]).clamp_min(1e-30).log().sum()); cnt += e - s
            for k in ORDERS:
                pos = np.arange(max(s, k - 1), e)
                if len(pos) == 0:
                    continue
                win = np.stack([B[pos - k + 1 + m] for m in range(k)], axis=1)
                h = context_hash(win, k, a.seed)
                j = np.minimum(np.searchsorted(keys[k], h), len(keys[k]) - 1)
                hit = keys[k][j] == h
                pos, j = pos[hit], j[hit]
                np.add.at(seen[k], j, 1)
                lens = offs[k][j + 1] - offs[k][j]
                rep = np.repeat(np.arange(len(j)), lens)
                rows = offs[k][j][rep] + (np.arange(len(rep)) - np.repeat(np.cumsum(lens) - lens, lens))
                tk = toks[k][rows].astype(np.int64)
                if a.control:
                    v = (tk == B[pos[rep] + 1].astype(np.int64)).astype(np.float64)
                else:
                    v = P[torch.from_numpy(pos[rep] - s).to(dev), torch.from_numpy(tk).to(dev)].cpu().numpy().astype(np.float64)
                np.add.at(soft[k], rows, v)
            if (s // (SEQ * 32)) % 200 == 0:
                print(f"{e / n_pos * 100:5.1f} %  {e / (time.time() - tt):8.0f} tok/s", flush=True)
    for k in ORDERS:
        bad = int((seen[k] != totals[k]).sum())
        print(f"order {k}: {len(keys[k])} contexts, {len(toks[k])} rows; contexts whose occurrences differ from the stored total: {bad}", flush=True)
        if bad:
            raise SystemExit("INVALID: occurrences do not match the table's totals")
    if a.control:
        for k in ORDERS:
            d = np.abs(soft[k] - t[f"cnt{k}"]).max()
            print(f"control, order {k}: largest difference from the table's counts {d}", flush=True)
            if d != 0:
                raise SystemExit("INVALID: the control does not reproduce the counts")
        print("CONTROL OK: the pipeline reproduces the hard counts exactly", flush=True)
    else:
        print(f"teacher's mean loss on B: {lp / cnt:.4f}", flush=True)
    np.savez(a.out, teacher_loss_on_B=(lp / cnt if cnt else np.nan), **{f"soft{k}": soft[k] for k in ORDERS})


if __name__ == "__main__":
    main()
