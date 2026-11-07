"""R2a (KANSAI_PROTOCOL.md 12.2, frozen): Kansai against llama.cpp on a real mixture-of-experts model at 2 bits.
    python r2a_run.py reference --gguf F --out results/r2a/reference.json     (starts its own llama-server, then stops it)
    python r2a_run.py kansai --gguf F --ref results/r2a/reference.json --out results/r2a/r2a.json"""
import argparse, ctypes, json, math, os, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

SERVER = "/Applications/Ollama.app/Contents/Resources/llama-server"
PROMPTS = ["The capital of Japan is a city that",
           "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
           "Water boils at a lower temperature on a high mountain because"]
N, TOP, PORT = 64, 50, 49777


def post(path, body, timeout=3600):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def footprint():
    """(current, peak) phys_footprint in bytes."""
    class Info(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]
    i = Info()
    if ctypes.CDLL("libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(i)):
        raise OSError("proc_pid_rusage failed")
    return i.f7, i.f28          # ri_phys_footprint, ri_lifetime_max_phys_footprint (rusage_info_v4)


def reference(a):
    log = open(a.out + ".server.log", "w")
    srv = subprocess.Popen([SERVER, "-m", a.gguf, "-ngl", "0", "-t", "8", "-c", "512", "-np", "1", "--no-warmup", "--port", str(PORT), "--host", "127.0.0.1"], stdout=log, stderr=log)
    try:
        for _ in range(1200):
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
                            seconds=time.time() - t0, timings=r.get("timings")))
            print(f"reference: {len(ids)} + {len(cp)} tokens, {r.get('timings', {}).get('predicted_per_second', 0):.2f} tok/s: {r['content'][:70]!r}", flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(dict(prompts=out), open(a.out, "w"))
    finally:
        srv.terminate(); srv.wait(30)


def kansai(a):
    from kansai import llm
    t0 = time.time()
    model = llm.load(a.gguf); tok = llm.load_tokenizer(a.gguf)
    load_s = time.time() - t0
    print(f"loaded {model.num_parameters() / 1e9:.2f} B parameters in {load_s:.2f}s; footprint {footprint()[0] / 2**30:.2f} GiB", flush=True)
    ref = json.load(open(a.ref))["prompts"]
    seen = [set() for _ in model.layers]
    for L, s in zip(model.layers, seen):                       # record the experts each layer picks
        def wrap(orig, s=s):
            def picks(h, top):
                r = orig(h, top)
                s.update(e for row in r for e, _ in row)
                return r
            return picks
        L.moe.picks = wrap(L.moe.picks)
    results = []
    for r in ref:
        ids = r["prompt_ids"]
        mine = tok.encode(r["prompt"], add_special_tokens=False)
        same_tok = list(mine) == list(ids)
        c = model.new_cache(len(ids) + N + 1)
        logits = model.forward(ids, c)
        kls, agree, first_diff = [], True, None
        t1 = time.time()
        for i, (t, top) in enumerate(zip(r["tokens"], r["top"])):
            q = logits.tolist()
            m = max(q); ex = [math.exp(x - m) for x in q]; z = sum(ex)
            arg = q.index(m)
            p_top = {k: math.exp(v) for k, v in top}
            s_p = sum(p_top.values()); s_q = sum(ex[k] for k in p_top) / z
            kl = sum(p * math.log(p / max(ex[k] / z, 1e-30)) for k, p in p_top.items() if p > 0)
            if 1 - s_p > 1e-9:
                kl += (1 - s_p) * math.log((1 - s_p) / max(1 - s_q, 1e-30))
            kls.append(kl)
            if arg != t and agree:
                agree, first_diff = False, i
            if i + 1 < len(r["tokens"]):
                logits = model.forward([t], c)
        dt = time.time() - t1
        res = dict(prompt=r["prompt"], same_prompt_tokens=same_tok, identical=agree, first_difference=first_diff, mean_kl=sum(kls) / len(kls), max_kl=max(kls), seconds=dt,
                   tokens_per_second=(len(kls) - 1) / dt, reference_tokens_per_second=(r.get("timings") or {}).get("predicted_per_second"), footprint_peak=footprint()[1],
                   text=tok.decode(r["tokens"]))
        results.append(res)
        print(f"{'identical' if agree else f'differs at {first_diff}'}; KL {res['mean_kl']:.5f} (max {res['max_kl']:.4f}); {res['tokens_per_second']:.2f} tok/s (reference {res['reference_tokens_per_second']}); "
              f"peak footprint {res['footprint_peak'] / 2**30:.2f} GiB; prompt tokens match {same_tok}", flush=True)
    kl = sum(r["mean_kl"] for r in results) / len(results)
    n_same = sum(r["identical"] for r in results); peak = footprint()[1]
    v = "PASS" if n_same >= 2 and kl < 0.01 and peak <= 6 * 10**9 else "FAIL"
    out = dict(results=results, identical=n_same, mean_kl=kl, peak_footprint=peak, load_seconds=load_s, parameters=model.num_parameters(), experts_touched=[len(s) for s in seen], verdict=v)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"experts touched per layer: mean {sum(out['experts_touched']) / len(seen):.1f} of {model.cfg.num_experts}")
    print(f"\nR2a verdict: {v} (identical on {n_same} of 3; mean KL {kl:.5f}; peak footprint {peak / 1e9:.2f} GB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["reference", "kansai"])
    ap.add_argument("--gguf", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ref")
    a = ap.parse_args()
    reference(a) if a.what == "reference" else kansai(a)
