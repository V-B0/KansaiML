"""R2 (KANSAI_PROTOCOL.md 12.2, R2's procedure): Kimi K2 run on this laptop, step by step. run_r2.sh runs them in order.
    python r2_run.py measure   --gguf F --out results/r2/read.json                   read speed R on K2's own file, layer by layer
    python r2_run.py reference --gguf F --out results/r2/reference.json              llama.cpp: 3 prompts x 64 tokens, top 50; held-out ids
    python r2_run.py kansai    --gguf F --ref REF --read READ --logits DIR --out results/r2/kansai.json
    python r2_run.py yarn      --gguf F --ref REF --out results/r2/yarn.json         cross-entropy under both YaRN settings (reported)
    python r2_run.py verdict   --dir results/r2
--n, --prompts, --positions and --heldout shrink a run for a dry run on a smaller file; R2 itself uses the defaults."""
import argparse, json, math, os, statistics, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from r2a_run import PROMPTS, SERVER, footprint

N, TOP, POSITIONS, HELDOUT, PORT = 64, 50, 16, 512, 49783
TEXT = os.path.expanduser("~/KansaiData/r2d/wiki.txt")


def guard():
    """Stop the run (exit 3) if swap or memory pressure gets dangerous; returns swap used in MB."""
    used = float(subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).split("used = ")[1].split("M")[0])
    level = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True))
    if used > 10000 or level >= 4:
        print(f"STOPPED: swap {used:.0f} MB, memory pressure level {level}", flush=True)
        raise SystemExit(3)
    return used


def load(gguf, slots):
    from kansai import llm
    model = llm.load(gguf)
    st = llm.WeightStream(model, slots, threads=4)
    return model, st


def all_cold(model, st):
    st.clear()
    for li in st.lru:
        for e in range(model.cfg.num_experts):
            st.evict(st.expert_ranges(li, e))


def measure(a):
    """R2f's layer-by-layer read speed, on K2's file: two sets of a token's worth of experts per layer, read and evicted
    in turn, 12 passes; R is the mean of the last 4. E is the expert bytes one token needs."""
    guard()
    model, st = load(a.gguf, a.slots)
    k = model.cfg.num_experts_per_tok
    all_cold(model, st)
    sets = [{li: [r for e in range(base, base + k) for r in st.expert_ranges(li, e)] for li in st.lru} for base in (0, k)]
    E = sum(r[2] for rs in sets[0].values() for r in rs)
    passes = []
    for i in range(12):
        guard()
        dt = sum(st.read(rs) for rs in sets[i % 2].values())
        for rs in sets[i % 2].values():
            st.evict(rs)
        passes.append(E / dt)
        print(f"read pass {i}: {passes[-1] / 1e9:.3f} GB/s", flush=True)
    R = statistics.mean(passes[-4:])
    out = dict(R=R, E=E, passes=passes, slots=a.slots, experts_per_token=k, moe_layers=len(st.lru), peak_footprint=footprint()[1])
    print(f"R {R / 1e9:.3f} GB/s; E {E / 1e9:.2f} GB per token", flush=True)
    st.detach()
    json.dump(out, open(a.out, "w"), indent=1)


def post(path, body, timeout=7200):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def reference(a):
    """llama.cpp on the CPU (its server, no Metal), greedy, top 50 log-probabilities per position; and the held-out text's
    ids from llama.cpp's tokenizer, which Kansai lacks for K2."""
    log = open(a.out + ".server.log", "w")
    # --no-repack and --cache-ram 0 added 2026-11-04 (KANSAI_PROTOCOL.md, R2's run 1): repacking copied the weights
    # into ordinary memory, about 330 GB for K2's file, and the prompt cache may hold up to 8 GB
    srv = subprocess.Popen([SERVER, "-m", a.gguf, "--device", "none", "-ngl", "0", "-t", "8", "-c", "1024", "-np", "1", "--no-warmup",
                            "--no-repack", "--cache-ram", "0", "--port", str(PORT), "--host", "127.0.0.1"], stdout=log, stderr=log)
    try:
        for _ in range(3600):
            if srv.poll() is not None:
                raise SystemExit(f"llama-server exited with {srv.returncode}; see {a.out}.server.log")
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)).get("status") == "ok":
                    break
            except Exception:
                time.sleep(1)
        else:
            raise SystemExit("the reference server did not start")
        held = post("/tokenize", {"content": open(TEXT, encoding="utf-8").read()[:20000], "add_special": False})["tokens"][:a.heldout + 1]
        out = []
        for p in PROMPTS[:a.prompts]:
            guard()
            ids = post("/tokenize", {"content": p, "add_special": False})["tokens"]
            t0 = time.time()
            r = post("/completion", {"prompt": ids, "n_predict": a.n, "temperature": 0.0, "top_k": 1, "n_probs": TOP, "cache_prompt": False,
                                     "ignore_eos": True, "seed": 1})
            cp = r["completion_probabilities"]
            out.append(dict(prompt=p, prompt_ids=ids, tokens=[c["id"] for c in cp], top=[[(x["id"], x["logprob"]) for x in c["top_logprobs"]] for c in cp],
                            content=r["content"], seconds=time.time() - t0, timings=r.get("timings")))
            print(f"reference: {len(ids)} + {len(cp)} tokens, {r.get('timings', {}).get('predicted_per_second', 0):.3f} tok/s: {r['content']!r}", flush=True)
        json.dump(dict(prompts=out, heldout_ids=held), open(a.out, "w"))
    finally:
        srv.terminate(); srv.wait(60)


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
    """Normal (int8) mode over every prompt, from cold, with the expert cache: logits, KL from llama.cpp, and each decode
    token's time, reads and cache hits. Prompt 0's decode tokens calibrate T_c and h; prompts 1 and 2 are judged.
    Then exact mode, only as far as the float64 reference goes."""
    from kansai import _core as core
    guard()
    t0 = time.time()
    model, st = load(a.gguf, a.slots)
    load_s = time.time() - t0
    print(f"loaded {model.num_parameters() / 1e12:.3f} T parameters in {load_s:.1f}s; footprint {footprint()[0] / 2**30:.2f} GiB", flush=True)
    os.makedirs(a.logits, exist_ok=True)
    ref = json.load(open(a.ref))["prompts"]
    seen = [set() for _ in model.layers]
    for L, s in zip(model.layers, seen):
        if L.moe is not None:
            def wrap(orig, s=s):
                def picks(h, top):
                    r = orig(h, top)
                    s.update(e for row in r for e, _ in row)
                    return r
                return picks
            L.moe.picks = wrap(L.moe.picks)
    out = dict(load_seconds=load_s, parameters=model.num_parameters(), slots=a.slots, modes={})
    all_cold(model, st); st.warm()
    for mode, flag in (("int8", True), ("exact", False)):
        core.set_packed_int8_activations(flag)
        results = []
        for pi, r in enumerate(ref):
            ids = r["prompt_ids"]
            n = len(r["tokens"]) if mode == "int8" else min(a.positions, len(r["tokens"]))
            c = model.new_cache(len(ids) + n + 1)
            t0 = time.time()
            logits = model.forward(ids, c)
            prompt_s = time.time() - t0
            rows, kls, agree, first_diff, steps = [], [], True, None, []
            for i, (t, top) in enumerate(zip(r["tokens"][:n], r["top"][:n])):
                q = np.array(logits.tolist(), np.float32).reshape(-1)
                rows.append(q)
                kls.append(kl_top(top, q.astype(np.float64)))
                if int(q.argmax()) != t and agree:
                    agree, first_diff = False, i
                if i + 1 < n:
                    guard()
                    r0, e0, h0, m0 = st.read_seconds, st.evict_seconds, st.hits, st.misses
                    t1 = time.perf_counter()
                    logits = model.forward([t], c)
                    steps.append(dict(wall=time.perf_counter() - t1, read=st.read_seconds - r0, evict=st.evict_seconds - e0, hits=st.hits - h0, misses=st.misses - m0))
            np.save(os.path.join(a.logits, f"kansai_{mode}_{pi}.npy"), np.array(rows))
            res = dict(identical=agree, first_difference=first_diff, mean_kl=sum(kls) / len(kls), max_kl=max(kls), prompt_seconds=prompt_s, steps=steps,
                       seconds_per_token=statistics.mean(x["wall"] for x in steps) if steps else None, footprint_peak=footprint()[1])
            results.append(res)
            print(f"{mode}, prompt {pi}: {'identical' if agree else f'differs at {first_diff}'}; KL from llama.cpp {res['mean_kl']:.5f} (max {res['max_kl']:.4f}); "
                  f"{res['seconds_per_token'] or 0:.2f} s/token; peak footprint {res['footprint_peak'] / 2**30:.2f} GiB", flush=True)
            json.dump(dict(out, partial=dict(mode=mode, results=results)), open(a.out + ".partial", "w"))
        out["modes"][mode] = dict(results=results, identical=sum(x["identical"] for x in results), mean_kl=sum(x["mean_kl"] for x in results) / len(results))
    core.set_packed_int8_activations(True)
    out["peak_footprint"] = footprint()[1]
    out["experts_touched"] = [len(s) for s in seen]
    st.detach()
    json.dump(out, open(a.out, "w"), indent=1)


def yarn(a):
    """Cross-entropy of the held-out text under the file's YaRN betas (32, 1) and the published config's (1, 1). Reported."""
    guard()
    model, st = load(a.gguf, a.slots)
    rs = model.cfg.rope_scaling
    if not rs or rs.get("rope_type", rs.get("type")) != "yarn":
        json.dump(dict(applies=False), open(a.out, "w"))
        print("this file has no YaRN scaling", flush=True)
        return
    ids = json.load(open(a.ref))["heldout_ids"]
    out = dict(applies=True, tokens=len(ids) - 1, settings={})
    for name, fast, slow in (("file", rs["beta_fast"], rs["beta_slow"]), ("published_config", 1.0, 1.0)):
        guard()
        rs["beta_fast"], rs["beta_slow"] = fast, slow
        model._rope_n = 0  # rebuild the rotary tables
        t0 = time.time()
        lg = model.forward(ids[:-1], model.new_cache(len(ids)), last_only=False)
        x = np.frombuffer(lg.tobytes(), np.float32).reshape(len(ids) - 1, -1).astype(np.float64)
        x -= x.max(1, keepdims=True)
        lp = x - np.log(np.exp(x).sum(1, keepdims=True))
        ce = float(-lp[np.arange(len(ids) - 1), ids[1:]].mean())
        out["settings"][name] = dict(beta_fast=fast, beta_slow=slow, cross_entropy=ce, seconds=time.time() - t0)
        print(f"YaRN betas {fast}/{slow}: cross-entropy {ce:.4f} over {len(ids) - 1} tokens, {time.time() - t0:.0f}s", flush=True)
    st.detach()
    json.dump(out, open(a.out, "w"), indent=1)


def verdict(a):
    d = lambda name: json.load(open(os.path.join(a.dir, name)))
    read, kan, exact = d("read.json"), d("kansai.json"), d("exact.json")
    yr = d("yarn.json") if os.path.exists(os.path.join(a.dir, "yarn.json")) else None
    res = kan["modes"]["int8"]["results"]
    cal = res[0]["steps"]
    Tc = statistics.mean(x["wall"] - x["read"] - x["evict"] for x in cal)
    h = sum(x["hits"] for x in cal) / max(1, sum(x["hits"] + x["misses"] for x in cal))
    predicted = Tc + read["E"] * (1 - h) / read["R"]
    judged = [x for r in res[1:] for x in r["steps"]]
    T = statistics.mean(x["wall"] for x in judged)
    h_judged = sum(x["hits"] for x in judged) / max(1, sum(x["hits"] + x["misses"] for x in judged))
    parts = dict(a_mean_kl_from_llama=kan["modes"]["int8"]["mean_kl"], b_int8_kl_from_float64=exact["int8"]["kl_from_float64"],
                 b_int8_same_top=exact["int8"]["same_top_as_float64"], c_exact_kl_from_float64=exact["exact"]["kl_from_float64"],
                 d_seconds_per_token=T, d_predicted=predicted, d_off=(T - predicted) / predicted)
    met = dict(a=parts["a_mean_kl_from_llama"] < 0.01, b=parts["b_int8_kl_from_float64"] < 0.01 and parts["b_int8_same_top"] >= 0.95,
               c=parts["c_exact_kl_from_float64"] < 0.001, d=abs(parts["d_off"]) <= 0.30)
    out = dict(verdict="PASS" if all(met.values()) else "FAIL", met=met, parts=parts, T_c=Tc, hit_calibration=h, hit_judged=h_judged, R=read["R"], E=read["E"],
               greedy_identical_reported=kan["modes"]["int8"]["identical"], tokens_per_second=1 / T, peak_footprint=max(kan["peak_footprint"], read["peak_footprint"]),
               llama_kl_to_float64=exact["llama_kl_to_float64"], yarn=yr)
    json.dump(out, open(os.path.join(a.dir, "r2.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["measure", "reference", "kansai", "yarn", "verdict"])
    ap.add_argument("--gguf"); ap.add_argument("--out"); ap.add_argument("--ref"); ap.add_argument("--read"); ap.add_argument("--logits"); ap.add_argument("--dir")
    ap.add_argument("--slots", type=int, default=8, help="experts kept per layer (K2 picks 8 per token)")
    ap.add_argument("--n", type=int, default=N); ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--positions", type=int, default=POSITIONS); ap.add_argument("--heldout", type=int, default=HELDOUT)
    a = ap.parse_args()
    dict(measure=measure, reference=reference, kansai=kansai, yarn=yarn, verdict=verdict)[a.what](a)
