"""PS1 (KANSAI_PROTOCOL.md): proof of first sample for Kimi K2.
    python ps1_run.py prove --gguf F --ref REF --out DIR/honest                          the canonical answer
    python ps1_run.py prove --gguf F --ref REF --out DIR/alt_1 --salt 1                  an answer drawn with another seed
    python ps1_run.py prove --gguf F --ref REF --out DIR/forced --force 9 --honest DIR/honest
    python ps1_run.py prove --gguf F --ref REF --out DIR/doctored --doctor 5 --honest DIR/honest
    python ps1_run.py check --gguf F --dir DIR --out results/ps1/ps1.json
prove samples R2's prompt 0 for 16 tokens in normal mode with llm.firstsample (temperature 0.7, top-k 40, top-p 0.95,
Session's defaults) and saves the proof (DIR/X.json), the receipt's witness (DIR/X.npz, DIR/X.witness.json, as VR1) and
the logits. --force makes the token at that step the likeliest candidate the honest answer didn't take there; --doctor
adds 8 to that candidate's logit at that call before the draw and commits to the changed logits. check is a fresh
process: it runs the rule without a Recorder, replays the honest proof, checks its draws, every call's logits and 8
random layers, and runs every check on the other answers."""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "python")); sys.path.insert(0, HERE)
import numpy as np
from r2_run import all_cold, guard, load
from r2a_run import footprint
from vr1_run import read as read_receipt

N, SETTINGS, REF = 16, dict(temperature=0.7, top_k=40, top_p=0.95), "results/r2/reference.json"


def setup(gguf):
    from kansai import _core as core
    guard()
    model, st = load(gguf, 8)
    all_cold(model, st); st.warm()
    core.set_packed_int8_activations(True)
    return model, st


def save(proof, witness, path):
    json.dump(proof["receipt"], open(path + ".json", "w"))
    json.dump({k: v for k, v in proof.items() if k != "receipt"}, open(path + ".proof.json", "w"))
    arrays, meta = {}, []
    for c, call in enumerate(witness):
        m = []
        for li, w in enumerate(call["steps"]):
            arrays[f"c{c}_l{li}_out"] = w["out"]
            arrays[f"c{c}_l{li}_k"], arrays[f"c{c}_l{li}_v"] = w["k"][0], w["v"][0]
            d = dict(shape=w["shape"], k_shape=w["k"][1], v_shape=w["v"][1])
            if "moe_in" in w:
                arrays[f"c{c}_l{li}_moe_in"] = w["moe_in"]
                d.update(moe_shape=w["moe_shape"], by_expert={str(e): v for e, v in w["by_expert"].items()})
            m.append(d)
        arrays[f"c{c}_logits"] = call["logits"]
        meta.append(m)
    np.savez(path + ".npz", **arrays)
    json.dump(meta, open(path + ".witness.json", "w"))


def read(path):
    receipt, witness = read_receipt(path)
    z = np.load(path + ".npz")
    for c, w in enumerate(witness):
        w["logits"] = z[f"c{c}_logits"]
    proof = json.load(open(path + ".proof.json"))
    proof["receipt"] = receipt
    return proof, witness


def other_candidate(honest, at):
    """The likeliest candidate at step `at` other than the honest answer's token there, from the honest logits."""
    from kansai import _core as core
    from kansai.llm import firstsample as F
    proof, wit = read(honest)
    V = len(wit[at]["logits"])
    ids, _ = F._distribution(core.from_bytes(wit[at]["logits"], core.DType.float32, [1, 1, V]), V, proof["params"],
                             proof["prompt"] + proof["tokens"][:at])
    other = [int(i) for i in ids if int(i) != proof["tokens"][at]]
    if other:
        return other[0]
    order = np.argsort(-np.asarray(wit[at]["logits"], np.float64), kind="stable")   # one candidate left after the
    return next(int(i) for i in order if int(i) != proof["tokens"][at])              # filters: the next raw logit


def prove(a):
    from kansai import _core as core
    from kansai.llm import firstsample as F
    from kansai.llm.prompt_cache import model_id
    model, st = setup(a.gguf)
    prompt = json.load(open(a.ref))["prompts"][0]["prompt_ids"]
    cheat = None
    if a.force is not None:
        cheat = {"force": {a.force: other_candidate(a.honest, a.force)}}
    elif a.doctor is not None:
        tok = other_candidate(a.honest, a.doctor)
        def boost(lg):
            x = np.frombuffer(lg.tobytes(), np.float32).copy()
            x[tok] += 8.0
            return core.from_bytes(x, core.DType.float32, list(lg.shape))
        cheat = {"doctor": {a.doctor: boost}}
    mid = model_id(model)
    t0 = time.perf_counter()
    proof, wit = F.prove(model, prompt, N, mid, salt=a.salt, _cheat=cheat, **SETTINGS)
    secs = time.perf_counter() - t0
    st.detach()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    save(proof, wit, a.out)
    info = dict(tokens=proof["tokens"], seed=proof["seed"], salt=a.salt, force=a.force, doctor=a.doctor, cheat=str(cheat),
                seconds=secs, receipt_bytes=os.path.getsize(a.out + ".json"), witness_bytes=os.path.getsize(a.out + ".npz"),
                peak_footprint=footprint()[1])
    json.dump(info, open(a.out + ".info.json", "w"), indent=1)
    print(json.dumps(info), flush=True)


def check(a):
    from kansai import _core as core
    from kansai.llm import firstsample as F
    from kansai.llm import receipt as R
    model, st = setup(a.gguf)
    V = model.cfg.vocab_size
    honest, hw = read(os.path.join(a.dir, "honest"))
    out, t = {}, {}

    # (a) the rule without a Recorder: same tokens and logits
    t0 = time.perf_counter()
    cache, hist, plain = model.new_cache(len(honest["prompt"]) + N + 1), list(honest["prompt"]), []
    logits, same_logits = model.forward(honest["prompt"], cache), True
    for k in range(N):
        same_logits &= F._h(logits.tobytes()) == honest["receipt"]["calls"][k]["logits"]
        ids, probs = F._distribution(logits, V, honest["params"], hist)
        plain.append(F.draw(ids, probs, F.uniform(honest["seed"], k)))
        hist.append(plain[-1])
        if k + 1 < N:
            logits = model.forward([plain[-1]], cache)
    t["plain"] = time.perf_counter() - t0
    out["a_no_bit_changed"] = dict(tokens=plain == honest["tokens"], logits=bool(same_logits))
    # (b) a fresh replay from the rule
    t0 = time.perf_counter()
    same, _, _ = F.replay(model, honest)
    t["replay"] = time.perf_counter() - t0
    out["b_replays_exactly"] = same
    # (c) the draws, every call's logits, 8 random layers
    t0 = time.perf_counter()
    ok, at, why = F.check_samples(honest, hw, V)
    t["check_samples"] = time.perf_counter() - t0
    logit_ok, t["check_logits_each"] = [], []
    for c in range(N):
        guard()
        t0 = time.perf_counter()
        logit_ok.append(F.check_logits(model, honest, hw, c))
        t["check_logits_each"].append(time.perf_counter() - t0)
    rng = np.random.default_rng(2611)
    all_steps = R.steps(honest["receipt"])
    picks = [all_steps[i] for i in rng.choice(len(all_steps), 8, replace=False)]
    layer_ok, t["check_layer_each"] = [], []
    for c, li in picks:
        guard()
        t0 = time.perf_counter()
        layer_ok.append(all(R.check_layer(model, honest["receipt"], hw, int(c), int(li)).values()))
        t["check_layer_each"].append(time.perf_counter() - t0)
    out["c_honest_checks"] = dict(samples=ok, logits=logit_ok, layers=[dict(call=int(c), layer=int(li), ok=o) for (c, li), o in zip(picks, layer_ok)])
    # (d) answers drawn with other salts, presented as the canonical answer
    alts = []
    for s in ("1", "2", "3", "4"):
        p, w = read(os.path.join(a.dir, f"alt_{s}"))
        own = F.check_samples(p, w, V)[0]
        p["salt"], p["seed"] = "", honest["seed"]
        ok2, at2, why2 = F.check_samples(p, w, V)
        first = next((k for k in range(N) if p["tokens"][k] != honest["tokens"][k]), None)
        alts.append(dict(salt=s, valid_under_own_salt=own, first_differing_token=first, accepted_as_canonical=ok2,
                         rejected_at=at2, reason=why2, correct=(ok2 if first is None else (not ok2 and at2 == first))))
    out["d_other_seeds"] = alts
    # (e) a forced token, and doctored logits
    p, w = read(os.path.join(a.dir, "forced"))
    ok3, at3, why3 = F.check_samples(p, w, V)
    out["e_forced"] = dict(at=a.force_at, rejected=not ok3, rejected_at=at3, reason=why3)
    p, w = read(os.path.join(a.dir, "doctored"))
    ok4 = F.check_samples(p, w, V)[0]
    lg4 = [F.check_logits(model, p, w, c) for c in range(N)]
    out["e_doctored"] = dict(at=a.doctor_at, draws_accepted=ok4, logits_ok=lg4, fails_only_at=[c for c, o in enumerate(lg4) if not o])
    st.detach()

    bars = dict(a=all(out["a_no_bit_changed"].values()), b=same,
                c=ok and all(logit_ok) and all(layer_ok),
                d=all(x["correct"] and x["valid_under_own_salt"] for x in alts),
                e=(not ok3 and at3 == a.force_at) and ok4 and out["e_doctored"]["fails_only_at"] == [a.doctor_at])
    out.update(bars=bars, verdict="PASS" if all(bars.values()) else "FAIL", seconds=t,
               sizes={k: json.load(open(os.path.join(a.dir, k + ".info.json")))["witness_bytes"] for k in ("honest",)},
               peak_footprint=footprint()[1])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(dict(verdict=out["verdict"], bars=bars, alts=[(x["salt"], x["first_differing_token"], x["rejected_at"]) for x in alts]), indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prove", "check"))
    ap.add_argument("--gguf", required=True); ap.add_argument("--ref", default=REF); ap.add_argument("--out", required=True)
    ap.add_argument("--salt", default=""); ap.add_argument("--force", type=int); ap.add_argument("--doctor", type=int)
    ap.add_argument("--honest"); ap.add_argument("--dir")
    ap.add_argument("--force-at", type=int, default=9); ap.add_argument("--doctor-at", type=int, default=5)
    a = ap.parse_args()
    dict(prove=prove, check=check)[a.cmd](a)
