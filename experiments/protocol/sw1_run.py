"""SW1 (KANSAI_PROTOCOL.md): Kimi K2's experts on three servers that aren't trusted, every expert on two of them.
    python sw1_run.py client  --gguf K --liars none|one|two [--audit A] --out DIR/X
    python sw1_run.py recheck --gguf K --dir DIR/X --out results/sw1/X_recheck.json
client starts three `kansai.llm.pool` servers on this Mac (8 slots each; with --liars one, server 1 nudges 30 % of its
outputs by one part in a million; with two, servers 1 and 2 nudge the same 30 %), runs R2's prompt 0 and its first 16
llama.cpp tokens in normal mode with a CheckedPool, and compares each call's logits with R2's one-process run. With
none and one, expert e goes to servers e mod 3 and e + 1 mod 3; with two, every expert goes to servers 1 and 2.
recheck is a fresh process: it recomputes every piece of evidence from the model file."""
import argparse, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); PY = os.path.join(HERE, "..", "..", "python")
sys.path.insert(0, PY); sys.path.insert(0, HERE)
import numpy as np
from r2_run import all_cold, guard, load
from r2a_run import footprint

R2_LOGITS = os.path.expanduser("~/KansaiData/r2/logits/kansai_int8_0.npy")
REF = os.path.join(HERE, "results", "r2", "reference.json")


def server(gguf, extra):
    p = subprocess.Popen([sys.executable, "-u", "-m", "kansai.llm.pool", "serve", gguf, "--slots", "8", *extra],
                         stdout=subprocess.PIPE, text=True, env=dict(os.environ, PYTHONPATH=PY))
    line = p.stdout.readline()
    assert line.startswith("listening on 127.0.0.1:"), line
    return p, int(line.rsplit(":", 1)[1])


def client(a):
    from kansai import _core as core
    from kansai.llm.swarm import CheckedPool
    guard()
    lie = {"none": [[], [], []], "one": [[], ["--cheat", "0.3", "--cheat-seed", "1"], []],
           "two": [[], ["--cheat", "0.3", "--cheat-seed", "2"], ["--cheat", "0.3", "--cheat-seed", "2"]]}[a.liars]
    pair = (lambda li, e: (1, 2)) if a.liars == "two" else (lambda li, e: (e % 3, (e + 1) % 3))
    procs = [server(a.gguf, x) for x in lie]
    try:
        model, st = load(a.gguf, 8)
        all_cold(model, st); st.warm()
        core.set_packed_int8_activations(True)
        pool = CheckedPool(model, [("127.0.0.1", port) for _, port in procs], pair, audit=a.audit, seed=4)
        r = json.load(open(REF))["prompts"][0]
        calls = [r["prompt_ids"]] + [[t] for t in r["tokens"][:16]]
        cache = model.new_cache(len(r["prompt_ids"]) + 18)
        logits, walls, caught = [], [], {}
        for i, ids in enumerate(calls):
            guard()
            t0 = time.perf_counter()
            logits.append(np.array(model.forward(ids, cache).tolist(), np.float32).reshape(-1))
            walls.append(time.perf_counter() - t0)
            for k in pool.banned:
                caught.setdefault(k, i)
        pool.detach(); st.detach()
    finally:
        for p, _ in procs:
            p.terminate(); p.wait()
    ref = np.load(R2_LOGITS)[:len(calls)]
    same = [bool(x.tobytes() == y.tobytes()) for x, y in zip(logits, ref)]
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "evidence.npz"), **{f"e{i}": ev["input"] for i, ev in enumerate(pool.evidence)})
    json.dump([{k: v for k, v in ev.items() if k != "input"} for ev in pool.evidence], open(os.path.join(a.out, "evidence.json"), "w"))
    first = pool.evidence[0] if pool.evidence else None
    info = dict(liars=a.liars, audit=a.audit, calls=len(calls), identical_calls=sum(same), identical_to_one_process=all(same),
                first_differing_call=next((i for i, s in enumerate(same) if not s), None), banned=sorted(pool.banned),
                caught_at_call=caught, evidence=len(pool.evidence),
                first_evidence=None if first is None else {k: first[k] for k in ("call", "layer", "expert", "server")},
                agreed=pool.agreed, disagreed=pool.disagreed, audited=pool.audited, computed_here=pool.computed_here,
                bytes_sent=pool.bytes_sent, bytes_received=pool.bytes_received, seconds_per_call=walls,
                mean_decode_seconds=float(np.mean(walls[1:])), peak_footprint=footprint()[1])
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "seconds_per_call"}), flush=True)


def recheck(a):
    from kansai.llm.swarm import recheck as rc
    guard()
    model, st = load(a.gguf, 8)
    all_cold(model, st)
    evs = json.load(open(os.path.join(a.dir, "evidence.json")))
    z = np.load(os.path.join(a.dir, "evidence.npz"))
    ok, t0 = [], time.perf_counter()
    for i, ev in enumerate(evs):
        guard()
        ev["input"] = z[f"e{i}"]
        ok.append(rc(model, ev))
    st.detach()
    out = dict(dir=a.dir, evidence=len(evs), all_recheck=all(ok) and len(ok) > 0, rechecked=sum(ok),
               servers=sorted({ev["server"] for ev in evs}), seconds=time.perf_counter() - t0)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("client", "recheck"))
    ap.add_argument("--gguf", required=True); ap.add_argument("--liars", default="none"); ap.add_argument("--audit", type=float, default=0.0)
    ap.add_argument("--out", required=True); ap.add_argument("--dir")
    a = ap.parse_args()
    dict(client=client, recheck=recheck)[a.cmd](a)
