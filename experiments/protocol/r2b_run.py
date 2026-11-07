"""R2b (a) and (b) (KANSAI_PROTOCOL.md 12.2, frozen): Kansai on a tiny synthetic file in Kimi K2's layout, against the float64
numpy model and against llama.cpp itself, with the full vocabulary's probabilities at every position.
    python r2b_run.py --dir D --out results/r2b/engine.json"""
import argparse, json, math, os, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
import numpy as np
from _k2_fixture import SIZE, build_k2, k2_forward
from _llm_fixtures import relerr
from kansai import _core as core
from kansai import llm

SERVER = "/Applications/Ollama.app/Contents/Resources/llama-server"
N, SEQS, PORT = 64, 3, 49779
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
np.seterr(all="ignore")
os.makedirs(a.dir, exist_ok=True); os.makedirs(os.path.dirname(a.out), exist_ok=True)
path, W = build_k2(a.dir)
V = SIZE["V"]
rng = np.random.default_rng(1)
seqs = [[int(t) for t in rng.integers(4, V, N)] for _ in range(SEQS)]


def post(route, body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{route}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))


log = open(a.out + ".server.log", "w")
srv = subprocess.Popen([SERVER, "-m", path, "--device", "none", "-ngl", "0", "-t", "4", "-c", "256", "-np", "1", "--no-warmup", "--port", str(PORT), "--host", "127.0.0.1"], stdout=log, stderr=log)
llama = []
try:
    for _ in range(120):
        if srv.poll() is not None:
            raise SystemExit(f"llama-server exited with {srv.returncode}; see {a.out}.server.log")
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)).get("status") == "ok":
                break
        except Exception:
            time.sleep(1)
    else:
        raise SystemExit("llama-server did not start")
    for sq in seqs:
        rows = []
        for t in range(1, N + 1):
            r = post("/completion", {"prompt": sq[:t], "n_predict": 1, "temperature": 0.0, "top_k": 1, "n_probs": V, "cache_prompt": False, "ignore_eos": True, "seed": 1})
            lp = np.full(V, -np.inf)
            for x in r["completion_probabilities"][0]["top_logprobs"]:
                lp[x["id"]] = x["logprob"]
            rows.append(lp)
        llama.append(np.array(rows))
        print(f"llama.cpp: {N} positions, finite entries per position {np.isfinite(rows[0]).sum()}", flush=True)
finally:
    srv.terminate(); srv.wait(30)


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def kl(lp, lq):
    p = np.exp(lp)
    return np.where(p > 0, p * (lp - lq), 0.0).sum(-1)


model = llm.load(path)
out = dict(sequences=[])
for sq, lg in zip(seqs, llama):
    t0 = time.time()
    ref = k2_forward(W, sq)
    res = dict(float64_seconds=time.time() - t0)
    lr = log_softmax(ref)
    res["llama_kl_to_float64"] = float(kl(lr, lg).mean())
    res["llama_same_top_as_float64"] = float((lr.argmax(1) == lg.argmax(1)).mean())
    for mode, flag in (("int8", True), ("exact", False)):
        core.set_packed_int8_activations(flag)
        c = model.new_cache(N + 1)
        steps = np.array([model.forward([t], c).tolist() for t in sq]).reshape(N, V)
        lq = log_softmax(steps.astype(np.float64))
        res[mode] = dict(kl_from_llama=float(kl(lg, lq).mean()), max_kl_from_llama=float(kl(lg, lq).max()), same_top_as_llama=float((lq.argmax(1) == lg.argmax(1)).mean()),
                         kl_from_float64=float(kl(lr, lq).mean()), same_top_as_float64=float((lq.argmax(1) == lr.argmax(1)).mean()), relerr_float64=relerr(steps, ref))
        print(f"{mode}: KL from llama.cpp {res[mode]['kl_from_llama']:.6f} (max {res[mode]['max_kl_from_llama']:.6f}), same top {res[mode]['same_top_as_llama']:.3f}; KL from float64 {res[mode]['kl_from_float64']:.6f}, "
              f"same top {res[mode]['same_top_as_float64']:.3f}, relative logit error {res[mode]['relerr_float64']:.2e}", flush=True)
    core.set_packed_int8_activations(True)
    print(f"llama.cpp against float64: KL {res['llama_kl_to_float64']:.6f}, same top {res['llama_same_top_as_float64']:.3f}", flush=True)
    out["sequences"].append(res)
mean = lambda m, k: float(np.mean([s[m][k] for s in out["sequences"]]))
out["summary"] = {m: dict(kl_from_llama=mean(m, "kl_from_llama"), same_top_as_llama=mean(m, "same_top_as_llama"), kl_from_float64=mean(m, "kl_from_float64")) for m in ("int8", "exact")}
out["summary"]["llama_kl_to_float64"] = float(np.mean([s["llama_kl_to_float64"] for s in out["sequences"]]))
out["pass_b"] = all(out["summary"][m]["kl_from_llama"] < 0.01 and out["summary"][m]["same_top_as_llama"] >= 0.9 for m in ("int8", "exact"))
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out["summary"], indent=1)); print(f"\nR2b (b): {'met' if out['pass_b'] else 'NOT met'}")
