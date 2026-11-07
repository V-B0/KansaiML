"""R2's float64 reference (KANSAI_PROTOCOL.md 12.2, R2's procedure): K2's real file computed exactly in float64 numpy
from its own blocks, at the first `--positions` positions after each prompt, with the plain non-absorbed graph of
tests/_k2_fixture.py, and compared with Kansai's logits in both modes and with llama.cpp's.
    python r2_exact.py --gguf F --ref results/r2/reference.json --logits DIR --out results/r2/exact.json [--workers 6] [--positions 16]
Resumable: prompts already in the output's .partial file are kept."""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from r2_float64 import ExpertPool, Weights, config
from _k2_fixture import k2_forward
from kansai.llm.gguf import GGUFFile

def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def kl_full(lp, lq):
    return (np.exp(lp) * (lp - lq)).sum(-1)


def kl_top(top, lq):
    """KL from llama.cpp's top list, plus the rest as one bucket, to a full distribution."""
    p_top = {t: math.exp(v) for t, v in top}
    s_p, s_q = sum(p_top.values()), sum(math.exp(lq[t]) for t in p_top)
    kl = sum(p * (math.log(p) - lq[t]) for t, p in p_top.items() if p > 0)
    return kl + (1 - s_p) * math.log(max(1 - s_p, 1e-30) / max(1 - s_q, 1e-30)) if 1 - s_p > 1e-9 else kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--logits", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--positions", type=int, default=16); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--prompts", type=int, default=None)
    a = ap.parse_args()
    np.seterr(all="ignore")
    g = GGUFFile(a.gguf)
    c = config(g)
    W = Weights(g)
    ref = json.load(open(a.ref))["prompts"][:a.prompts]


    partial = a.out + ".partial"
    per_prompt = json.load(open(partial)) if os.path.exists(partial) else []
    pool = ExpertPool(a.gguf, a.workers) if a.workers else None  # 0: every expert in this process
    try:
        for pi, r in enumerate(ref):
            if pi < len(per_prompt):
                continue
            P = a.positions
            ids, toks = r["prompt_ids"], r["tokens"][:P]
            seq = ids + toks[:-1]
            t0 = time.time()
            lg = k2_forward(W, seq, c, progress=lambda L: print(f"prompt {pi}: layer {L + 1}/{c['L']}, {time.time() - t0:.0f}s", flush=True), experts=pool)
            lp = log_softmax(lg[len(ids) - 1:])
            res = dict(seconds=time.time() - t0, positions=len(lp), float64_tokens=lp.argmax(1).tolist(),
                       float64_same_as_llama=float((lp.argmax(1) == np.array(toks)).mean()),
                       llama_kl_to_float64=float(np.mean([kl_top(t, lp[i]) for i, t in enumerate(r["top"][:P])])))
            for mode in ("int8", "exact"):
                lq = log_softmax(np.load(os.path.join(a.logits, f"kansai_{mode}_{pi}.npy"))[:P].astype(np.float64))
                d = kl_full(lp, lq)
                res[mode] = dict(kl_from_float64=float(d.mean()), max_kl_from_float64=float(d.max()), same_top_as_float64=float((lq.argmax(1) == lp.argmax(1)).mean()))
                print(f"prompt {pi}, Kansai {mode}: KL from float64 {d.mean():.2e} (max {d.max():.2e}); same top {res[mode]['same_top_as_float64']:.3f}", flush=True)
            print(f"prompt {pi}: llama.cpp's KL to float64 {res['llama_kl_to_float64']:.5f}; float64 picks llama.cpp's token at {res['float64_same_as_llama']:.3f}; {res['seconds']:.0f}s", flush=True)
            per_prompt.append(res)
            json.dump(per_prompt, open(partial, "w"), indent=1)
    finally:
        if pool:
            pool.close()
    n = sum(p["positions"] for p in per_prompt)
    mean = lambda mode, key: sum(p[mode][key] * p["positions"] for p in per_prompt) / n
    out = dict(per_prompt=per_prompt, positions=n,
               int8=dict(kl_from_float64=mean("int8", "kl_from_float64"), same_top_as_float64=mean("int8", "same_top_as_float64")),
               exact=dict(kl_from_float64=mean("exact", "kl_from_float64"), same_top_as_float64=mean("exact", "same_top_as_float64")),
               llama_kl_to_float64=sum(p["llama_kl_to_float64"] * p["positions"] for p in per_prompt) / n)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("positions", "int8", "exact", "llama_kl_to_float64")}, indent=1))


if __name__ == "__main__":  # the expert pool's processes import this file
    main()
