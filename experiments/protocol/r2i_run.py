"""R2i (KANSAI_PROTOCOL.md): Kansai's K2 streaming before and after the speed-ups, on R2's 3 prompts.
    python r2i_run.py --gguf F --ref results/r2/reference.json --arm NAME --out results/r2i/NAME.json [stream settings]
Each arm starts cold and runs normal mode with llama.cpp's tokens fed back, as R2's step 3 does, timing every decode
token. Its logits are saved and compared bit for bit with R2's run 2 (--r2-logits) and, with --against, another arm's."""
import argparse, json, os, resource, statistics, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from r2_run import all_cold, guard
from r2a_run import footprint


def main(a):
    from kansai import _core as core
    from kansai import llm
    guard()
    model = llm.load(a.gguf)
    st = llm.WeightStream(model, a.slots, threads=a.threads, piece=a.piece << 20 if a.piece else None, overlap=a.overlap, ahead=a.ahead, policy=a.policy)
    all_cold(model, st)
    t0 = time.perf_counter(); st.warm(); warm_s = time.perf_counter() - t0
    pinned = st.pin() if a.pin else 0
    print(f"{a.arm}: warm {warm_s:.1f}s, pinned {pinned / 1e9:.2f} GB, settings slots {a.slots} ({a.policy}), threads {a.threads}, piece {a.piece} MiB, "
          f"overlap {a.overlap}, ahead {a.ahead}", flush=True)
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
                c0 = (st.read_seconds, st.evict_seconds, st.hits, st.misses, st.ahead_used, st.ahead_wasted, resource.getrusage(resource.RUSAGE_SELF).ru_majflt)
                t1 = time.perf_counter()
                logits = model.forward([t], c)
                wall = time.perf_counter() - t1
                c1 = (st.read_seconds, st.evict_seconds, st.hits, st.misses, st.ahead_used, st.ahead_wasted, resource.getrusage(resource.RUSAGE_SELF).ru_majflt)
                steps.append(dict(wall=wall, **{k: y - x for k, x, y in zip(("wait", "evict", "hits", "misses", "ahead_used", "ahead_wasted", "majflt"), c0, c1)}))
        rows = np.array(rows)
        np.save(os.path.join(a.logits, f"r2i_{a.arm}_{pi}.npy"), rows)
        same = {}
        for name, path in (("r2", os.path.join(a.r2_logits, f"kansai_int8_{pi}.npy")), ("against", a.against and os.path.join(a.logits, f"r2i_{a.against}_{pi}.npy"))):
            if path and os.path.exists(path):
                other = np.load(path)
                same[name] = bool(other.shape == rows.shape and other.tobytes() == rows.tobytes())
        res = dict(prompt_seconds=prompt_s, steps=steps, seconds_per_token=statistics.mean(s["wall"] for s in steps), identical=same)
        prompts.append(res)
        print(f"{a.arm}, prompt {pi}: {res['seconds_per_token']:.2f} s/token, wait {statistics.mean(s['wait'] for s in steps):.2f} s, "
              f"{statistics.mean(s['majflt'] for s in steps):.0f} major faults/token, hit rate "
              f"{sum(s['hits'] for s in steps) / sum(s['hits'] + s['misses'] for s in steps):.3f}, identical {same}", flush=True)
    st.detach()
    allsteps = [s for p in prompts for s in p["steps"]]
    out = dict(arm=a.arm, settings=dict(slots=a.slots, threads=a.threads, piece_mib=a.piece, overlap=a.overlap, ahead=a.ahead, pin=a.pin, policy=a.policy),
               warm_seconds=warm_s, pinned=pinned, prompts=prompts, seconds_per_token=statistics.mean(s["wall"] for s in allsteps),
               identical_all={k: all(p["identical"].get(k) for p in prompts) for k in ("r2", "against") if any(k in p["identical"] for p in prompts)},
               peak_footprint=footprint()[1])
    print(f"{a.arm}: {out['seconds_per_token']:.2f} s/token over {len(allsteps)} tokens, identical {out['identical_all']}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--logits", default=os.path.expanduser("~/KansaiData/r2/logits")); ap.add_argument("--r2-logits", default=os.path.expanduser("~/KansaiData/r2/logits"))
    ap.add_argument("--against")
    ap.add_argument("--slots", type=int, default=8); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--piece", type=int, default=0, help="MiB; 0 reads whole ranges")
    ap.add_argument("--overlap", action="store_true"); ap.add_argument("--ahead", action="store_true"); ap.add_argument("--pin", action="store_true")
    ap.add_argument("--policy", default="lru", choices=("lru", "lfu"), help="added for R2j; R2i ran with lru")
    main(ap.parse_args())
