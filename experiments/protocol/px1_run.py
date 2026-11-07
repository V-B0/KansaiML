"""PX1 (KANSAI_PROTOCOL.md): Kimi K2 with every odd-numbered expert computed in a second Kansai process on this Mac.
    python px1_run.py --gguf F --ref results/r2/reference.json --out results/px1/px1.json
R2's 3 prompts in normal mode with llama.cpp's tokens fed back, as R2's step 3 does. Each process keeps 4 experts per
layer of its own half, 8 in all, as one process did in R2. Logits are compared bit for bit with R2's run 2."""
import argparse, json, os, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); PY = os.path.join(HERE, "..", "..", "python")
sys.path.insert(0, PY); sys.path.insert(0, HERE)
import numpy as np
from r2_run import all_cold, guard
from r2a_run import footprint


def main(a):
    from kansai import _core as core
    from kansai import llm
    guard()
    srv = subprocess.Popen([sys.executable, "-u", "-m", "kansai.llm.pool", "serve", a.gguf, "--slots", str(a.slots)], stdout=subprocess.PIPE, text=True,
                           env=dict(os.environ, PYTHONPATH=PY))
    try:
        line = srv.stdout.readline()
        if not line.startswith("listening on 127.0.0.1:"):
            raise SystemExit(f"the expert server didn't start: {line!r}")
        model = llm.load(a.gguf)
        st = llm.WeightStream(model, a.slots)
        all_cold(model, st)                                  # the file's pages are shared, so the server starts cold too
        st.warm()
        pool = llm.ExpertPool(model, [("127.0.0.1", int(line.rsplit(":", 1)[1]))], lambda li, e: 0 if e % 2 else -1)
        core.set_packed_int8_activations(True)
        os.makedirs(a.logits, exist_ok=True)
        ref, prompts = json.load(open(a.ref))["prompts"], []
        for pi, r in enumerate(ref):
            ids = r["prompt_ids"]
            c = model.new_cache(len(ids) + len(r["tokens"]) + 1)
            t1 = time.perf_counter()
            logits = model.forward(ids, c)
            prompt_s = time.perf_counter() - t1
            rows, steps = [], []
            for i, t in enumerate(r["tokens"]):
                rows.append(np.array(logits.tolist(), np.float32).reshape(-1))
                if i + 1 < len(r["tokens"]):
                    guard()
                    c0 = (st.read_seconds, st.hits, st.misses, pool.requests, pool.bytes_sent, pool.bytes_received)
                    t1 = time.perf_counter()
                    logits = model.forward([t], c)
                    wall = time.perf_counter() - t1
                    c1 = (st.read_seconds, st.hits, st.misses, pool.requests, pool.bytes_sent, pool.bytes_received)
                    steps.append(dict(wall=wall, **{k: y - x for k, x, y in zip(("wait", "hits", "misses", "requests", "sent", "received"), c0, c1)}))
            rows = np.array(rows)
            np.save(os.path.join(a.logits, f"px1_{pi}.npy"), rows)
            other = np.load(os.path.join(a.r2_logits, f"kansai_int8_{pi}.npy"))
            same = bool(other.shape == rows.shape and other.tobytes() == rows.tobytes())
            res = dict(prompt_seconds=prompt_s, steps=steps, seconds_per_token=statistics.mean(s["wall"] for s in steps), identical_to_r2=same)
            prompts.append(res)
            print(f"prompt {pi}: {res['seconds_per_token']:.2f} s/token, {statistics.mean(s['requests'] for s in steps):.0f} requests and "
                  f"{statistics.mean(s['sent'] + s['received'] for s in steps) / 1e6:.2f} MB on the wire a token, identical to R2: {same}", flush=True)
        pool.detach(); st.detach()
        allsteps = [s for p in prompts for s in p["steps"]]
        out = dict(slots_each=a.slots, prompts=prompts, seconds_per_token=statistics.mean(s["wall"] for s in allsteps),
                   identical_all=all(p["identical_to_r2"] for p in prompts), peak_footprint=footprint()[1])
        print(f"PX1: {out['seconds_per_token']:.2f} s/token over {len(allsteps)} tokens, identical to R2 on all prompts: {out['identical_all']}", flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
    finally:
        srv.kill()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--logits", default=os.path.expanduser("~/KansaiData/r2/logits")); ap.add_argument("--r2-logits", default=os.path.expanduser("~/KansaiData/r2/logits"))
    main(ap.parse_args())
