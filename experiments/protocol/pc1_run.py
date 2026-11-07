"""PC1 (KANSAI_PROTOCOL.md): a shared prompt cache for Kimi K2, from two publishers.
    python pc1_run.py publish --gguf F --ref REF --out DIR/A [--n 512] [--continue 8] [--forge-at POS]
    python pc1_run.py consume --gguf F --ref REF --cache DIR/A --against DIR/B --out results/pc1/consume.json
    python pc1_run.py check   --gguf F --cache DIR/X --layers 0 ... --out results/pc1/check_X.json
publish prefills the first n held-out ids of R2's reference (WikiText-103 text, as R2's YaRN step) in one call with a
Recorder and exports the cache (llm.prompt_cache); with --continue it then decodes the next ids from its own cache and
saves those logits. With --forge-at it publishes the text with the id at POS changed to 1, under the original ids.
consume loads a published cache, decodes the same next ids, and compares its logits with another publisher's."""
import argparse, json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from r2_run import all_cold, guard, load
from r2a_run import footprint


def ids_of(a):
    held = json.load(open(a.ref))["heldout_ids"]
    return held[:a.n], held[a.n:a.n + a.cont]


def publish(a):
    from kansai import _core as core
    from kansai.llm import prompt_cache as PC
    guard()
    model, st = load(a.gguf, 8)
    all_cold(model, st); st.warm()
    core.set_packed_int8_activations(True)
    doc, nxt = ids_of(a)
    claimed = list(doc)
    if a.forge_at is not None:
        doc = list(doc); doc[a.forge_at] = 1
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    t0 = time.perf_counter()
    addr = PC.export(model, doc, a.out)
    export_s = time.perf_counter() - t0
    if a.forge_at is not None:                          # relabel: the forged rows under the original ids
        meta = json.load(open(a.out + ".json"))
        meta["ids"] = claimed; meta["call"]["ids"] = claimed; meta["address"] = addr = PC.address(meta)
        json.dump(meta, open(a.out + ".json", "w"))
    info = dict(address=addr, n=len(doc), export_seconds=export_s, forged_at=a.forge_at, threads=core.parallel_threads(),
                kv_bytes=os.path.getsize(a.out + ".kv.npz"), witness_bytes=os.path.getsize(a.out + ".witness.npz"))
    if a.cont and a.forge_at is None:                   # decode on from this publisher's own prefill, for consume to match
        cache, _ = PC.load(model, a.out, extra=a.cont + 1)
        t0 = time.perf_counter()
        rows = [np.array(model.forward([t], cache).tolist(), np.float32).reshape(-1) for t in nxt]
        info["continue_seconds_per_token"] = (time.perf_counter() - t0) / len(nxt)
        np.save(a.out + "_next_logits.npy", np.array(rows))
    st.detach()
    info["peak_footprint"] = footprint()[1]
    json.dump(info, open(a.out + ".info.json", "w"), indent=1)
    print(json.dumps(info), flush=True)


def consume(a):
    from kansai import _core as core
    from kansai.llm import prompt_cache as PC
    guard()
    model, st = load(a.gguf, 8)
    all_cold(model, st); st.warm()
    core.set_packed_int8_activations(True)
    _, nxt = ids_of(a)
    t0 = time.perf_counter()
    cache, meta = PC.load(model, a.cache, extra=len(nxt) + 1)
    load_s = time.perf_counter() - t0
    rows = [np.array(model.forward([t], cache).tolist(), np.float32).reshape(-1) for t in nxt]
    theirs = np.load(a.against + "_next_logits.npy")
    other = json.load(open(a.against + ".json"))["address"]
    out = dict(address=meta["address"], against_address=other, same_address=meta["address"] == other,
               identical_to_own_prefill=bool(np.array(rows).tobytes() == theirs.tobytes()), load_seconds=load_s)
    # rows changed after export: the same cache with one value of layer 1's keys nudged must be refused
    kv = dict(np.load(a.cache + ".kv.npz")); kv["k1"] = kv["k1"].copy(); kv["k1"].flat[0] += 1e-3
    tampered = a.cache + "_tampered"
    np.savez(tampered + ".kv.npz", **kv)
    shutil.copyfile(a.cache + ".json", tampered + ".json")      # a copy: the external drive's filesystem has no hard links
    try:
        PC.load(model, tampered)
        out["tampered_refused"] = False
    except ValueError:
        out["tampered_refused"] = True
    st.detach()
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out), flush=True)


def check(a):
    from kansai import _core as core
    from kansai.llm import prompt_cache as PC
    guard()
    model, st = load(a.gguf, 8)
    all_cold(model, st)
    core.set_packed_int8_activations(True)
    res, secs = {}, {}
    for li in a.layers:
        guard()
        t0 = time.perf_counter()
        res[li] = PC.check(model, a.cache, [li])[li]
        secs[li] = time.perf_counter() - t0
        print(f"{a.cache}: layer {li} {'matches' if res[li] else 'DOES NOT match'} ({secs[li]:.1f}s)", flush=True)
    st.detach()
    json.dump(dict(cache=a.cache, layers=res, seconds=secs), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("publish", "consume", "check"))
    ap.add_argument("--gguf", required=True); ap.add_argument("--ref"); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=512); ap.add_argument("--continue", dest="cont", type=int, default=8)
    ap.add_argument("--forge-at", type=int); ap.add_argument("--cache"); ap.add_argument("--against")
    ap.add_argument("--layers", type=int, nargs="*", default=[0])
    a = ap.parse_args()
    dict(publish=publish, consume=consume, check=check)[a.cmd](a)
