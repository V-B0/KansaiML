"""Gate 1(b), part 2: per-projection sparsity. The uniform runs showed that the gate_up input is the fragile one and
the o / down inputs tolerate far more. Here each projection kind gets its own target sparsity, and we report the
perplexity ratio together with the fraction of WEIGHT BYTES that would still have to be read (each kind weighted by
its parameter count). Training-free, quality only (see gate1b_training_free_sparsity.py).
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate1b_training_free_sparsity as g
from kansai import llm

CONFIGS = {  # (qkv, o, gate_up, down) target input sparsity
    "A": (0.3, 0.6, 0.2, 0.6),
    "B": (0.4, 0.8, 0.3, 0.8),
    "C": (0.5, 0.9, 0.4, 0.9),
    "D": (0.2, 0.9, 0.2, 0.9),
    "E": (0.6, 0.9, 0.5, 0.95),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True); ap.add_argument("--label", required=True)
    ap.add_argument("--windows", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    model, tok = g.load(a.model_path)
    cal, sets = g.corpora(tok, a.windows)
    col = g.Collector(); model.act_filter = col
    for i in range(0, len(cal), 256):
        c = cal[i:i + 256]
        if len(c) > 8: model.forward(c, model.new_cache(len(c)))
    model.act_filter = None
    L = model.layers[0]
    share = {k: np.prod(w.shape) for k, w in (("qkv", L.qkv), ("o", L.o), ("gate_up", L.gate_up), ("down", L.down))}
    tot = sum(share.values())
    base = g.evaluate(model, sets)
    print(f"[{a.label}] baseline: " + ", ".join(f"{k} {v:.3f}" for k, v in base.items()))
    print(f"[{a.label}] parameter share per projection: " + ", ".join(f"{k} {100 * v / tot:.1f}%" for k, v in share.items()), flush=True)
    res = {"label": a.label, "baseline": base, "share": {k: float(v / tot) for k, v in share.items()}, "configs": {}}
    for name, ss in CONFIGS.items():
        thr = {}
        for kind, s in zip(g.KINDS, ss):
            thr.update({k: v for k, v in col.thresholds(s).items() if k[0] == kind})
        sp = g.Sparsifier(thr, count=True)
        model.act_filter = sp
        ppl = g.evaluate(model, sets)
        model.act_filter = None
        ach = sp.achieved()
        read = sum(share[k] * (1 - ach.get(k, 0.0)) for k in share) / tot
        res["configs"][name] = {"target": dict(zip(g.KINDS, ss)), "ratio": {k: ppl[k] / base[k] for k in base}, "read_fraction": read, "achieved": ach}
        print(f"[{a.label}] config {name} target(qkv,o,gate_up,down)={ss}: " + "  ".join(f"{k.split()[0]} x{ppl[k] / base[k]:6.3f}" for k in base)
              + f"   weight bytes still read: {100 * read:4.1f}%  (= {1 / read:3.1f}x less)   [{time.time() - t0:.0f}s]", flush=True)
    json.dump(res, open(os.path.join(HERE, "results", f"gate1b_mixed_{a.label}.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
