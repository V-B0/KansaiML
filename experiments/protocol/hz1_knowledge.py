"""HZ1 (KANSAI_PROTOCOL.md, protocol HZ, frozen): build knowledge files from B, save them as .hzip, load them back, and measure
size against the corpus and gain against the full count memory.   python hz1_knowledge.py --data D --work W [--only primary]"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from kansai.hzip import tokenizer_hash_of
from kansai.knowledge import KnowledgeMemory
from p3_score_core import windows
from p3_memory_eval import fit_weights, groups, mixed_loss

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--work", required=True)
ap.add_argument("--only", default=None, help="comma-separated variant names to run")
a = ap.parse_args(); W = a.work
TH = tokenizer_hash_of(os.path.join(a.data, "tok8k.json"))
B = np.fromfile(os.path.join(W, "B.u16"), dtype=np.uint16)
train_bytes = os.path.getsize(os.path.join(a.data, "wikitext-103-raw", "wiki.train.raw"))
bytes_per_token = train_bytes / (os.path.getsize(os.path.join(a.data, "train.u16")) // 2)
PACK = os.path.getsize(os.path.join(W, "wiki_pack.hzip"))
TAGS = ["core0", "core1", "core2"]
data = {n: windows(np.fromfile(os.path.join(W, f"{n}.u16"), dtype=np.uint16)) for n in ("C", "valid")}
logp = {t: {n: np.load(os.path.join(W, f"logp_{t}_{n}.npy")).ravel() for n in data} for t in TAGS}
VARIANTS = [("primary", 2, 8, 1.0), ("m2K8_f0.1", 2, 8, 0.1), ("m2K8_f0.3", 2, 8, 0.3), ("m2K4", 2, 4, 1.0), ("m5K4", 5, 4, 1.0), ("m1K8", 1, 8, 1.0),
            ("x_m5K255", 5, 255, 1.0), ("x_m2K255", 2, 255, 1.0), ("x_m10K255", 10, 255, 1.0), ("x_m20K255", 20, 255, 1.0), ("x_m50K255", 50, 255, 1.0)]       # x_ = exploratory, added after the frozen variants ran
if a.only:
    VARIANTS = [v for v in VARIANTS if v[0] in a.only.split(",")]
os.makedirs(os.path.join(HERE, "results", "hz"), exist_ok=True)
for name, m, K, frac in VARIANTS:
    out = os.path.join(HERE, "results", "hz", f"hz1_{name}.json")
    if os.path.exists(out):
        continue
    src = B[:int(len(B) * frac)]
    t0 = time.time(); km = KnowledgeMemory.from_tokens(src, K=K, m=m, seed=0, tokenizer_hash=TH); t_build = time.time() - t0
    path = os.path.join(W, f"knowledge_{name}.hzip")
    t0 = time.time(); km.save(path); t_save = time.time() - t0
    del km
    t0 = time.time(); km = KnowledgeMemory.load(path, expected_tokenizer=TH); t_load = time.time() - t0      # everything below uses the FILE
    size = os.path.getsize(path)
    res = dict(variant=name, m=m, K=K, frac=frac, corpus_tokens=int(len(src)), corpus_text_bytes=int(len(src) * bytes_per_token),
               file_bytes=size, token_pack_bytes_full_B=PACK, ram_bytes=km.nbytes(), stats=km.stats(),
               build_s=t_build, save_s=t_save, load_s=t_load, cores=[])
    for back in ((False, True) if name == "primary" or name.startswith("x_") else (False,)):
        t0 = time.time(); F = {n: km.score_windows(*data[n], backoff=back) for n in data}; t_q = time.time() - t0
        g = {n: groups(F[n][0], F[n][1]).ravel() for n in data}
        for t in TAGS:
            w = fit_weights(g["C"], logp[t]["C"], F["C"][2].ravel())
            core = float(-logp[t]["valid"].mean()); mix = mixed_loss(g["valid"], logp[t]["valid"], F["valid"][2].ravel(), w)
            res["cores"].append(dict(tag=t, backoff=back, core_loss=core, mixed_loss=mix, gain=(core - mix) / core))
        res[f"query_positions_per_s{'_backoff' if back else ''}"] = sum(data[n][0].size for n in data) / t_q
    json.dump(res, open(out, "w"), indent=1)
    gm = np.mean([c["gain"] for c in res["cores"] if not c["backoff"]])
    print(f"{name}: m={m} K={K} on {100 * frac:g} % of B -> file {size / 1e6:.1f} MB ({res['corpus_text_bytes'] / size:.1f}x smaller than its text, "
          f"{PACK / size:.2f}x smaller than the full-B token pack), RAM {res['ram_bytes'] / 1e9:.2f} GB, build {t_build:.0f}s, gain {100 * gm:.2f} %"
          + (f", with back-off {100 * np.mean([c['gain'] for c in res['cores'] if c['backoff']]):.2f} %" if any(c["backoff"] for c in res["cores"]) else ""), flush=True)
    del km
