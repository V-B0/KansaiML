"""Gate 1(b) of the Kansai Protocol (see KANSAI_PROTOCOL.md, section 6): how far can the INPUT activations of a
trained model's projections be zeroed -- with no retraining -- before quality breaks?

Method (TEAL-style, re-implemented on Kansai's own runtime): for every projection input (qkv, o, gate_up, down) of
every layer, calibrate a magnitude threshold from held-out activations so that a target fraction of entries falls
below it; at evaluation, entries below the threshold are set to zero. Weights are untouched. Quality is the
perplexity change on text that was not used for calibration. This measures QUALITY only (no speed): zeros are
multiplied like any other number.

Run:  python3 gate1b_training_free_sparsity.py --model-path <dir | ollama:name> --label tinyllama --windows 6

Output: results/gate1b_<label>.json  (also printed).
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))

from kansai import _core as core
from kansai import llm

KINDS = ("qkv", "o", "gate_up", "down")
GRID = [0.0, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
PER_KIND_AT = [0.5, 0.9]
WINDOW = 512


class Collector:
    """Records a random sample of |activation| per (kind, layer) during a calibration pass."""
    def __init__(self, per_call=20000, seed=0):
        self.samples = defaultdict(list)
        self.rng = np.random.default_rng(seed)
        self.per_call = per_call

    def __call__(self, kind, li, t):
        a = np.frombuffer(t.tobytes(), dtype=np.float32)
        idx = self.rng.integers(0, a.size, min(self.per_call, a.size))
        self.samples[(kind, li)].append(np.abs(a[idx]))
        return t

    def thresholds(self, sparsity):
        return {k: float(np.quantile(np.concatenate(v), sparsity)) for k, v in self.samples.items()}


class Sparsifier:
    def __init__(self, thr, kinds=None, count=False):
        self.thr, self.kinds, self.count = thr, set(kinds) if kinds else None, count
        self.zeros, self.total = defaultdict(float), defaultdict(float)

    def __call__(self, kind, li, t):
        if self.kinds is not None and kind not in self.kinds:
            return t
        thr = self.thr.get((kind, li))
        if thr is None or thr <= 0.0:
            return t
        mask = t.mul(t).gt(core.from_flat([thr * thr], [1]))
        if self.count:
            n = t.numel()
            self.zeros[kind] += n - mask.sum().tolist()[0]
            self.total[kind] += n
        return t.mul(mask)

    def achieved(self):
        return {k: self.zeros[k] / self.total[k] for k in self.total if self.total[k]}


def load(path):
    if path.startswith("ollama:") or os.path.isfile(path):
        return llm.load(path), llm.load_tokenizer(path)
    return llm.load_model(path, fmt="bf16", head_fmt="bf16"), llm.Tokenizer.from_pretrained(path)


def corpora(tok, windows):
    """(calibration ids, [ (name, evaluation ids) ]) -- evaluation text is disjoint from calibration text."""
    out = []
    shakes = open(os.path.join(ROOT, "examples", "tinyshakespeare", "data", "input.txt")).read()
    devlog = open(os.path.join(ROOT, "DEVLOG.md")).read()
    cal_text = shakes[:60000] + "\n" + devlog[:60000]
    cal = tok.encode(cal_text)[: 8 * 256]
    n = windows * WINDOW
    out.append(("shakespeare", tok.encode(shakes[400000:400000 + 6 * n])[:n]))
    out.append(("technical prose (DEVLOG)", tok.encode(devlog[len(devlog) // 2:])[:n]))
    return cal, out


def evaluate(model, sets):
    return {name: llm.perplexity(model, ids, WINDOW)[0] for name, ids in sets}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--skip-per-kind", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    model, tok = load(a.model_path)
    cal, sets = corpora(tok, a.windows)
    print(f"[{a.label}] loaded in {time.time() - t0:.1f}s; calibration {len(cal)} tokens; "
          f"eval sets: " + ", ".join(f"{n} {len(i)} tok" for n, i in sets), flush=True)

    # calibration pass
    col = Collector()
    model.act_filter = col
    for i in range(0, len(cal), 256):
        chunk = cal[i:i + 256]
        if len(chunk) > 8:
            model.forward(chunk, model.new_cache(len(chunk)))
    model.act_filter = None

    results = {"label": a.label, "model_path": a.model_path, "window": WINDOW, "eval_tokens": {n: len(i) for n, i in sets},
               "calibration_tokens": len(cal), "grid": {}, "per_kind": {}}
    base = evaluate(model, sets)
    results["baseline"] = base
    print(f"[{a.label}] baseline perplexity: " + ", ".join(f"{k} {v:.3f}" for k, v in base.items()), flush=True)

    for s in GRID[1:]:
        thr = col.thresholds(s)
        sp = Sparsifier(thr, count=True)
        model.act_filter = sp
        # achieved sparsity measured on one window of the first eval set
        ppl = evaluate(model, sets)
        model.act_filter = None
        row = {"perplexity": ppl, "ratio": {k: ppl[k] / base[k] for k in base}, "achieved_sparsity": sp.achieved()}
        results["grid"][str(s)] = row
        print(f"[{a.label}] sparsity {s:4.2f}: " + "  ".join(f"{k.split()[0]} x{row['ratio'][k]:6.3f}" for k in base)
              + f"   (achieved mean {np.mean(list(sp.achieved().values())):.3f}, {time.time() - t0:.0f}s)", flush=True)

    if not a.skip_per_kind:
        for s in PER_KIND_AT:
            thr = col.thresholds(s)
            for kind in KINDS:
                model.act_filter = Sparsifier(thr, kinds=[kind])
                ppl = evaluate(model, sets)
                model.act_filter = None
                results["per_kind"][f"{kind}@{s}"] = {k: ppl[k] / base[k] for k in base}
                print(f"[{a.label}] only {kind:8s} at {s:4.2f}: " + "  ".join(f"{k.split()[0]} x{ppl[k] / base[k]:6.3f}" for k in base), flush=True)

    out = os.path.join(HERE, "results", f"gate1b_{a.label}.json")
    json.dump(results, open(out, "w"), indent=1)
    print(f"[{a.label}] done in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
