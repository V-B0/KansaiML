"""D3 (KANSAI_PROTOCOL.md 12.2, frozen).
    python d3_analyze.py check FORMAT --work W --data D   -> KL of the built pack, decoded, on D3a's measuring windows
    python d3_analyze.py verdict"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
R = os.path.join(HERE, "results", "d3")
ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("fmt", nargs="?"); ap.add_argument("--work"); ap.add_argument("--data")
a = ap.parse_args()
rate = json.load(open(os.path.join(R, "rate.json")))

if a.what == "check":
    import torch, torch.nn.functional as F
    from gate1a_train import LM, SIZES, SEQ
    from d2_pack import hidden
    from d3_formats import Decoder
    from kansai.hzip import HzipReader, tokenizer_hash_of
    from kansai.knowledge import KnowledgeMemory
    dev = torch.device("mps"); cfg = SIZES["S"]
    T = LM(cfg["d"], cfg["L"], cfg["nh"], cfg["h"]).to(dev); T.load_state_dict(torch.load(os.path.join(a.work, "coreAB0.pt"), map_location=dev)); T.eval()
    A = np.fromfile(os.path.join(a.work, "dirA", "train.u16"), dtype=np.uint16)
    km = KnowledgeMemory.load(os.path.join(a.work, "knowledge_x_m50K255.hzip"), expected_tokenizer=tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))) if a.fmt == "tail8-kf" else None
    rd = HzipReader(os.path.join(a.work, f"d3_{a.fmt}.hzip")); dec = Decoder(rd, a.fmt, dev, km)
    kls = []
    with torch.no_grad():
        for s in rate["eval_windows"]:
            X = A[s * SEQ:(s + 1) * SEQ].astype(np.int64)[None]
            P = F.softmax(hidden(T, torch.from_numpy(X).to(dev)).float().reshape(-1, cfg["d"]) @ T.emb.weight.float().T, dim=-1)
            Q = dec([rd.read_chunk(s + 1)], X)
            kls.append(float((P * (P.clamp_min(1e-30).log() - Q.clamp_min(1e-30).log())).sum(-1).mean()))
    want = [r for r in rate["rows"] if r["format"] == a.fmt][0]["kl"]
    got = float(np.mean(kls))
    ok = abs(got - want) <= max(0.02 * want, 1e-5)
    json.dump(dict(format=a.fmt, kl_from_pack=got, kl_measured=want, consistent=ok), open(os.path.join(R, f"check_{a.fmt}.json"), "w"), indent=1)
    print(f"{a.fmt}: KL decoded from the built pack {got:.6f}, measured in D3a {want:.6f} -> {'consistent' if ok else 'INCONSISTENT'}")
    sys.exit(0 if ok else 1)

L = lambda rel: json.load(open(os.path.join(HERE, "results", rel + ".json")))["test_loss"]
SEEDS = (1, 2, 3, 4)
BASE = {1: "d1/base_seed1", 2: "c1/base_seed2", 3: "c1/base_seed3", 4: "d2/base_seed4"}
base = {s: L(BASE[s]) for s in SEEDS}
bmean = float(np.mean(list(base.values())))
# amendment 1: the reference is hid8 from the rebuilt teacher (the one every D3 format is encoded from)
hid8 = float(np.mean([L(f"d3/hid8_seed{s}") for s in SEEDS]))
hid8_d2 = float(np.mean([L(f"d2/hid8_seed{s}") for s in SEEDS]))
need = bmean - 0.8 * (bmean - hid8)
out = dict(baseline_mean=bmean, hid8_mean=hid8, hid8_mean_d2_original_teacher=hid8_d2, threshold=need, formats={})
kl_of = {r["format"]: r for r in rate["rows"]}
print(f"baselines {bmean:.4f}; hid8 students from the rebuilt teacher {hid8:.4f} (from the original teacher, D2: {hid8_d2:.4f}); "
      f"gain {bmean - hid8:.4f}; 80 % of it needs a mean of <= {need:.4f}")
for tag in ("B16", "B32"):
    f = rate[tag]
    t = {s: L(f"d3/{f}_seed{s}") for s in SEEDS}
    m = float(np.mean(list(t.values()))); wins = sum(t[s] < base[s] for s in SEEDS)
    v = "PASS" if m <= need and wins >= 3 else "FAIL"
    size = json.load(open(os.path.join(R, f"pack_{f}.json")))
    out["formats"][tag] = dict(format=f, test=t, mean=m, wins=wins, kept_share_of_gain=(bmean - m) / (bmean - hid8),
                               bytes_per_token=(size["pack_bytes"] - size["side_bytes"]) / size["tokens"], pack_bytes=size["pack_bytes"],
                               kl=kl_of[f]["kl"], verdict=v)
    print(f"{tag} = {f} ({out['formats'][tag]['bytes_per_token']:.2f} B/token, {size['pack_bytes'] / 1e6:.0f} MB, KL {kl_of[f]['kl']:.4f}): "
          + ", ".join(f"seed {s} {t[s]:.4f}" for s in SEEDS) + f" | mean {m:.4f}, keeps {100 * (bmean - m) / (bmean - hid8):.0f} % of hid8's gain, "
          f"beats the baseline in {wins} of 4 -> {v}")
pts = [("hid8 (rebuilt teacher)", kl_of["hid8"]["kl"], bmean - hid8), ("tail8-uni (D2)", kl_of["tail8-uni"]["kl"], bmean - float(np.mean([L(f'd2/tail8_seed{s}') for s in SEEDS])))]
pts += [(f"{out['formats'][t]['format']} (D3)", out["formats"][t]["kl"], bmean - out["formats"][t]["mean"]) for t in ("B16", "B32")]
out["kl_vs_gain"] = [dict(format=n, kl=k, gain=g) for n, k, g in pts]
print("KL of the target against the students' gain over the baselines (no bar): " + "; ".join(f"{n}: KL {k:.4f} -> {g:+.4f}" for n, k, g in pts))
json.dump(out, open(os.path.join(R, "d3.json"), "w"), indent=1)
