"""VR1 (KANSAI_PROTOCOL.md): receipts for Kimi K2's answer, checked one step at a time.
    python vr1_run.py worker  --gguf F --ref results/r2/reference.json --out DIR/honest [--cheat expert|router|cache --at CALL LAYER]
    python vr1_run.py referee --gguf F --honest DIR/honest --cheats DIR/cheat_* --out results/vr1/vr1.json
The worker runs R2's prompt 0 and its first N decode tokens in normal mode with llama.cpp's tokens fed back, as R2's
step 3 does, with a Recorder: the receipt goes to DIR/X.json, the witness to DIR/X.npz and the logits to DIR/X_logits.npy.
The referee is a fresh process starting cold: it checks random steps and experts of the honest receipt, settles each
cheating receipt against it, and times every check."""
import argparse, json, os, random, statistics, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from r2_run import all_cold, guard, load
from r2a_run import footprint


def save(rec, path, logits):
    json.dump(rec.receipt, open(path + ".json", "w"))
    arrays, meta = {}, []
    for c, call in enumerate(rec.witness):
        m = []
        for li, w in enumerate(call["steps"]):
            arrays[f"c{c}_l{li}_out"] = w["out"]
            arrays[f"c{c}_l{li}_k"], arrays[f"c{c}_l{li}_v"] = w["k"][0], w["v"][0]
            d = dict(shape=w["shape"], k_shape=w["k"][1], v_shape=w["v"][1])
            if "moe_in" in w:
                arrays[f"c{c}_l{li}_moe_in"] = w["moe_in"]
                d.update(moe_shape=w["moe_shape"], by_expert={str(e): v for e, v in w["by_expert"].items()})
            m.append(d)
        meta.append(m)
    np.savez(path + ".npz", **arrays)
    json.dump(meta, open(path + ".witness.json", "w"))
    np.save(path + "_logits.npy", np.array(logits))


def read(path):
    receipt, meta, z = json.load(open(path + ".json")), json.load(open(path + ".witness.json")), np.load(path + ".npz")
    witness = []
    for c, m in enumerate(meta):
        steps = []
        for li, d in enumerate(m):
            w = dict(out=z[f"c{c}_l{li}_out"], shape=d["shape"], k=(z[f"c{c}_l{li}_k"], d["k_shape"]), v=(z[f"c{c}_l{li}_v"], d["v_shape"]))
            if "moe_shape" in d:
                w.update(moe_in=z[f"c{c}_l{li}_moe_in"], moe_shape=d["moe_shape"], by_expert={int(e): v for e, v in d["by_expert"].items()})
            steps.append(w)
        witness.append(dict(steps=steps))
    return receipt, witness


def worker(a):
    from kansai import _core as core
    from kansai.llm import receipt as R
    guard()
    model, st = load(a.gguf, 8)
    all_cold(model, st); st.warm()
    core.set_packed_int8_activations(True)
    r = json.load(open(a.ref))["prompts"][0]
    calls = [r["prompt_ids"]] + [[t] for t in r["tokens"][:a.tokens]]
    if a.cheat:
        c_at, l_at = a.at
        L, I = model.layers[l_at], model.cfg.intermediate_size
        mul = core.from_flat([1.0 + 2 ** -20], [1])
        if a.cheat == "expert":                    # the first picked expert's output, nudged by one part in a million
            def remote(by_expert, h):
                if call_now[0] != c_at:
                    return {}
                e = next(iter(by_expert))
                gu = L.moe.gate_up[e].matmul(h.index_select(0, by_expert[e][0]))
                y = L.moe.down[e].matmul(gu.slice(1, 0, I).swiglu(gu.slice(1, I, 2 * I))).mul(mul)
                return {e: (lambda: y)}
            L.moe.remote = remote
        elif a.cheat == "router":                  # the last pick swapped for the lowest-numbered expert not picked
            orig = L.moe.picks
            def picks(h, top):
                res = orig(h, top)
                if call_now[0] == c_at:
                    used = {e for e, _ in res[-1]}
                    res[-1][-1] = (next(e for e in range(model.cfg.num_experts) if e not in used), res[-1][-1][1])
                return res
            L.moe.picks = picks
        else:                                      # the cache row: the latent key/value projection, nudged
            orig_kv = L.mla.kv_a
            class Nudged:
                shape, nbytes = orig_kv.shape, orig_kv.nbytes
                def matmul(self, x):
                    y = orig_kv.matmul(x)
                    return y.mul(mul) if call_now[0] == c_at else y
            L.mla.kv_a = Nudged()
    rec = R.Recorder(model)
    cache = model.new_cache(len(r["prompt_ids"]) + a.tokens + 2)
    call_now, logits, t0 = [0], [], time.perf_counter()
    walls = []
    for i, ids in enumerate(calls):
        guard()
        call_now[0] = i
        t1 = time.perf_counter()
        logits.append(np.array(rec.forward(ids, cache).tolist(), np.float32).reshape(-1))
        walls.append(time.perf_counter() - t1)
    rec.detach(); st.detach()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    save(rec, a.out, logits)
    ref_rows = np.load(os.path.join(a.r2_logits, "kansai_int8_0.npy"))[:len(logits)]
    same = bool(np.array(logits).tobytes() == ref_rows.tobytes())
    info = dict(calls=len(calls), seconds=time.perf_counter() - t0, decode_seconds_per_token=statistics.mean(walls[1:]),
                identical_to_r2=same, receipt_bytes=os.path.getsize(a.out + ".json"), witness_bytes=os.path.getsize(a.out + ".npz"),
                peak_footprint=footprint()[1], cheat=a.cheat, at=a.at)
    json.dump(info, open(a.out + ".info.json", "w"), indent=1)
    print(json.dumps(info), flush=True)


def referee(a):
    from kansai import _core as core
    from kansai.llm import receipt as R
    guard()
    model, st = load(a.gguf, 8)
    all_cold(model, st)                            # start cold: every check reads what it needs from the drive
    honest, hw = read(a.honest)
    rng = random.Random(a.seed)
    steps = R.steps(honest)
    moe_steps = [(c, li) for c, li in steps if "by_expert" in hw[c]["steps"][li]]
    out = dict(layer_checks=[], expert_checks=[], cheats=[])
    for c, li in rng.sample(steps, a.n_layers):
        guard()
        t1 = time.perf_counter()
        res = R.check_layer(model, honest, hw, c, li)
        out["layer_checks"].append(dict(call=c, layer=li, all_match=all(res.values()), parts=len(res), seconds=time.perf_counter() - t1))
        print(f"layer check call {c} layer {li}: {'match' if all(res.values()) else res} in {out['layer_checks'][-1]['seconds']:.2f}s", flush=True)
    for c, li in rng.sample(moe_steps, a.n_experts):
        guard()
        e = rng.choice(sorted(hw[c]["steps"][li]["by_expert"]))
        t1 = time.perf_counter()
        st.read(st.expert_ranges(li, e))           # one plain read of its 3 matrices, as the stream would
        ok = R.check_expert(model, honest, hw, c, li, e)
        out["expert_checks"].append(dict(call=c, layer=li, expert=e, match=ok, seconds=time.perf_counter() - t1))
        print(f"expert check call {c} layer {li} expert {e}: {'match' if ok else 'MISMATCH'} in {out['expert_checks'][-1]['seconds']:.2f}s", flush=True)
    for path in a.cheats:
        bad, bw = read(path)
        info = json.load(open(path + ".info.json"))
        t1 = time.perf_counter()
        where = R.first_difference(honest, bad)
        c, li, part, side = R.settle(model, honest, hw, bad, bw, where)
        out["cheats"].append(dict(kind=info["cheat"], at=info["at"], found=[c, li], part=part, parts=where[2], side=side, seconds=time.perf_counter() - t1))
        print(f"{info['cheat']} cheat at {info['at']}: found at call {c} layer {li} part {part!r}, referee sides with {side!r}, {out['cheats'][-1]['seconds']:.2f}s", flush=True)
    st.detach()
    out["peak_footprint"] = footprint()[1]
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("worker", "referee"))
    ap.add_argument("--gguf", required=True); ap.add_argument("--ref"); ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--cheat", choices=("expert", "router", "cache")); ap.add_argument("--at", type=int, nargs=2)
    ap.add_argument("--honest"); ap.add_argument("--cheats", nargs="*", default=[])
    ap.add_argument("--n-layers", type=int, default=24); ap.add_argument("--n-experts", type=int, default=24); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--r2-logits", default=os.path.expanduser("~/KansaiData/r2/logits"))
    a = ap.parse_args()
    dict(worker=worker, referee=referee)[a.cmd](a)
