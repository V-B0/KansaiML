"""R2c (KANSAI_PROTOCOL.md 12.2, frozen): Kansai against llama.cpp on trained weights in K2's architecture family.
    python r2c_run.py reference --gguf F --out results/r2c/reference.json     (starts its own llama-server, then stops it)
    python r2c_run.py kansai --gguf F --ref results/r2c/reference.json --logits DIR --out results/r2c/kansai.json"""
import argparse, json, math, os, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from r2a_run import N, PROMPTS, SERVER, TOP, footprint

PORT = 49781


def post(path, body, timeout=3600):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def reference(a):
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    log = open(a.out + ".server.log", "w")
    srv = subprocess.Popen([SERVER, "-m", a.gguf, "--device", "none", "-ngl", "0", "-t", "8", "-c", "512", "-np", "1", "--no-warmup", "--port", str(PORT), "--host", "127.0.0.1"], stdout=log, stderr=log)
    try:
        for _ in range(1200):
            if srv.poll() is not None:
                raise SystemExit(f"llama-server exited with {srv.returncode}; see {a.out}.server.log")
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)).get("status") == "ok":
                    break
            except Exception:
                time.sleep(1)
        else:
            raise SystemExit("the reference server did not start")
        out = []
        for p in PROMPTS:
            ids = post("/tokenize", {"content": p, "add_special": False})["tokens"]
            t0 = time.time()
            r = post("/completion", {"prompt": ids, "n_predict": N, "temperature": 0.0, "top_k": 1, "n_probs": TOP, "cache_prompt": False, "ignore_eos": True, "seed": 1})
            cp = r["completion_probabilities"]
            out.append(dict(prompt=p, prompt_ids=ids, tokens=[c["id"] for c in cp], top=[[(x["id"], x["logprob"]) for x in c["top_logprobs"]] for c in cp],
                            content=r["content"], seconds=time.time() - t0, timings=r.get("timings")))
            print(f"reference: {len(ids)} + {len(cp)} tokens, {r.get('timings', {}).get('predicted_per_second', 0):.2f} tok/s: {r['content']!r}", flush=True)
        json.dump(dict(prompts=out), open(a.out, "w"))
    finally:
        srv.terminate(); srv.wait(30)


def kl_top(top, q):
    """KL from a reference's [(token, logprob)] top list, plus the rest as one bucket, to Kansai's logits."""
    q = q - q.max(); ex = np.exp(q); z = ex.sum()
    p_top = {k: math.exp(v) for k, v in top}
    s_p = sum(p_top.values()); s_q = sum(ex[k] for k in p_top) / z
    kl = sum(p * math.log(p / max(ex[k] / z, 1e-30)) for k, p in p_top.items() if p > 0)
    if 1 - s_p > 1e-9:
        kl += (1 - s_p) * math.log((1 - s_p) / max(1 - s_q, 1e-30))
    return kl


def kansai(a):
    from kansai import _core as core
    from kansai import llm
    t0 = time.time()
    model = llm.load(a.gguf)
    load_s = time.time() - t0
    print(f"loaded {model.num_parameters() / 1e9:.2f} B parameters in {load_s:.2f}s; footprint {footprint()[0] / 2**30:.2f} GiB", flush=True)
    os.makedirs(a.logits, exist_ok=True)
    seen = [set() for _ in model.layers]
    for L, s in zip(model.layers, seen):                       # record the experts each layer picks
        if L.moe is not None:
            def wrap(orig, s=s):
                def picks(h, top):
                    r = orig(h, top)
                    s.update(e for row in r for e, _ in row)
                    return r
                return picks
            L.moe.picks = wrap(L.moe.picks)
    out = dict(load_seconds=load_s, parameters=model.num_parameters(), modes={})
    ref = json.load(open(a.ref))["prompts"]
    for mode, flag in (("int8", True), ("exact", False)):
        core.set_packed_int8_activations(flag)
        results = []
        for pi, r in enumerate(ref):
            ids = r["prompt_ids"]
            c = model.new_cache(len(ids) + N + 1)
            t0 = time.time()
            logits = model.forward(ids, c)
            prompt_s = time.time() - t0
            rows, kls, agree, first_diff = [], [], True, None
            t1 = time.time()
            for i, (t, top) in enumerate(zip(r["tokens"], r["top"])):
                q = np.array(logits.tolist(), np.float32)
                rows.append(q)
                kls.append(kl_top(top, q.astype(np.float64)))
                if int(q.argmax()) != t and agree:
                    agree, first_diff = False, i
                if i + 1 < len(r["tokens"]):
                    logits = model.forward([t], c)
            dt = time.time() - t1
            np.save(os.path.join(a.logits, f"kansai_{mode}_{pi}.npy"), np.array(rows))
            res = dict(identical=agree, first_difference=first_diff, mean_kl=sum(kls) / len(kls), max_kl=max(kls), prompt_seconds=prompt_s, tokens_per_second=(len(kls) - 1) / dt,
                       reference_tokens_per_second=(r.get("timings") or {}).get("predicted_per_second"), footprint_peak=footprint()[1])
            results.append(res)
            print(f"{mode}, prompt {pi}: {'identical' if agree else f'differs at {first_diff}'}; KL from llama.cpp {res['mean_kl']:.5f} (max {res['max_kl']:.4f}); {res['tokens_per_second']:.2f} tok/s "
                  f"(reference {res['reference_tokens_per_second']}); peak footprint {res['footprint_peak'] / 2**30:.2f} GiB", flush=True)
        out["modes"][mode] = dict(results=results, identical=sum(x["identical"] for x in results), mean_kl=sum(x["mean_kl"] for x in results) / len(results))
    core.set_packed_int8_activations(True)
    out["peak_footprint"] = footprint()[1]
    out["experts_touched"] = [len(s) for s in seen]
    moe = [len(s) for L, s in zip(model.layers, seen) if L.moe is not None]
    print(f"experts touched per layer: mean {sum(moe) / len(moe):.1f} of {model.cfg.num_experts}; peak footprint {out['peak_footprint'] / 1e9:.2f} GB", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["reference", "kansai"])
    ap.add_argument("--gguf", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ref"); ap.add_argument("--logits")
    a = ap.parse_args()
    reference(a) if a.what == "reference" else kansai(a)
