"""Proof of first sample: evidence that a sampled answer is what the model gives for this prompt under a fixed rule,
not the best of many tries.

At temperature > 0 an answer is one draw among many, and whoever shows it could have drawn fifty and kept the best.
Here the randomness isn't chosen: the seed is the SHA-256 of the model file's id, the sampling settings, the prompt and
an optional public salt, and step t's random number is the SHA-256 of the seed and t. So for one prompt there is
exactly one answer. `prove` runs the model with a `receipt.Recorder` and keeps each step's logits, and a checker
can then:

    check_samples(proof, witness)              every draw, from the logits alone (no model needed, milliseconds)
    check_logits(model, proof, witness, c)     call c's logits from its last layer's output (the final norm and head)
    receipt.check_layer(model, proof["receipt"], witness, c, layer)   any one layer of any call, as for any receipt
    replay(model, proof)                       everything again from the rule, which must give the same bits

What it doesn't stop: trying many prompts. A canonical proof (no salt) stops seed shopping only; a salt someone else
picks after the prompt is fixed (a challenger's nonce, or a public randomness beacon round named in advance) stops
grinding the prompt for a lucky seed as well. As with every receipt, another machine reproduces the bits only where
its kernels give the same ones (KANSAI_PROTOCOL.md, VC1 bar B)."""

import hashlib
import json

import numpy as np

from kansai import _core as core
from .receipt import Recorder, _h, _verified, chain

RULE = "kansai-first-sample-1"


def _params(temperature, top_k, top_p, min_p, repetition_penalty):
    return dict(temperature=float(temperature), top_k=int(top_k), top_p=float(top_p), min_p=float(min_p),
                repetition_penalty=float(repetition_penalty))


def seed_of(model_id, params, prompt, salt=""):
    """The seed every draw comes from: SHA-256 of the rule's name, the model's id, the settings, the prompt and the salt."""
    doc = dict(rule=RULE, model=model_id, params=params, prompt=[int(t) for t in prompt], salt=salt)
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def uniform(seed, t):
    """Step t's number in [0, 1): the first 53 bits of SHA-256(seed, t)."""
    d = hashlib.sha256(bytes.fromhex(seed) + int(t).to_bytes(8, "little")).digest()
    return (int.from_bytes(d[:8], "little") >> 11) * 2.0 ** -53


def _distribution(logits, vocab, params, history):
    p = params
    return core.Sampler(0).distribution(logits, vocab, p["temperature"], p["top_k"], p["top_p"], p["min_p"],
                                        p["repetition_penalty"], history if p["repetition_penalty"] != 1.0 else [])


def draw(ids, probs, u):
    """The candidate u falls on, walking the distribution in its order (Kansai's Sampler.draw, with u given)."""
    if len(ids) == 1:
        return int(ids[0])
    r = u
    for i, p in zip(ids, probs):
        r -= p
        if r <= 0.0:
            return int(i)
    return int(ids[-1])


def prove(model, prompt, max_new_tokens, model_id, temperature=0.7, top_k=40, top_p=0.95, min_p=0.0,
          repetition_penalty=1.0, salt="", stop_ids=(), seed=None, _cheat=None):
    """Sample an answer to `prompt` by the rule and return (proof, witness). The prompt runs in one call and each new
    token in its own, as a checker replays them. `seed` and `_cheat` exist for tests that need a cheater: `seed`
    replaces the rule's seed; `_cheat` = {"force": {step: token}, "doctor": {call: f}} picks a token regardless of the
    draw, or replaces a call's logits with f(logits) before the draw and commits to those instead."""
    params = _params(temperature, top_k, top_p, min_p, repetition_penalty)
    seed = seed or seed_of(model_id, params, prompt, salt)
    V = model.cfg.vocab_size
    cache = model.new_cache(len(prompt) + max_new_tokens + 1)
    rec = Recorder(model)
    tokens, rows, stop = [], [], "length"
    history = [int(t) for t in prompt]
    force, doctor = (_cheat or {}).get("force", {}), (_cheat or {}).get("doctor", {})
    try:
        logits = rec.forward(list(prompt), cache)
        for t in range(max_new_tokens):
            if t in doctor:
                logits = doctor[t](logits)
                rec.receipt["calls"][t]["logits"] = _h(logits.tobytes())
            rows.append(np.frombuffer(logits.tobytes(), np.float32).copy())
            ids, probs = _distribution(logits, V, params, history)
            tok = force.get(t, draw(ids, probs, uniform(seed, t)))
            tokens.append(tok)
            history.append(tok)
            if tok in stop_ids:
                stop = "eos"
                break
            if t + 1 == max_new_tokens:
                break
            logits = rec.forward([tok], cache)
    finally:
        rec.detach()
    witness = rec.witness
    for c, row in enumerate(rows):
        witness[c]["logits"] = row
    proof = dict(rule=RULE, model=model_id, params=params, prompt=[int(t) for t in prompt], salt=salt, seed=seed,
                 tokens=tokens, stop_ids=[int(t) for t in stop_ids], stop=stop, receipt=rec.receipt)
    return proof, witness


def check_samples(proof, witness, vocab):
    """Check every draw from the logits alone: the seed is the rule's, each call's logits match the receipt, each token
    is the draw step t's number gives, and each token is what the next call was fed. Returns (True, None, "") or
    (False, step, reason) at the first step that fails."""
    if proof.get("rule") != RULE:
        return False, None, "not this rule"
    if seed_of(proof["model"], proof["params"], proof["prompt"], proof["salt"]) != proof["seed"]:
        return False, None, "the seed isn't the rule's seed for this model, prompt, settings and salt"
    calls, toks = proof["receipt"]["calls"], proof["tokens"]
    if not calls or calls[0]["ids"] != proof["prompt"]:
        return False, None, "the first call isn't the prompt"
    history = list(proof["prompt"])
    for t, tok in enumerate(toks):
        if t >= len(calls) or t >= len(witness) or "logits" not in witness[t]:
            return False, t, "no logits for this step"
        row = np.ascontiguousarray(witness[t]["logits"], np.float32)
        if _h(row.tobytes()) != calls[t]["logits"]:
            return False, t, "the logits don't match the receipt"
        logits = core.from_bytes(row, core.DType.float32, [1, 1, vocab])
        ids, probs = _distribution(logits, vocab, proof["params"], history)
        if draw(ids, probs, uniform(proof["seed"], t)) != tok:
            return False, t, "the token isn't the rule's draw"
        if tok in proof["stop_ids"] and t + 1 < len(toks):
            return False, t, "should have stopped at this stop token"
        history.append(tok)
        if t + 1 < len(toks) and calls[t + 1]["ids"] != [tok]:
            return False, t, "the next call wasn't fed this token"
    if len(calls) != len(toks):
        return False, len(toks), "calls and tokens don't line up"
    if proof["stop"] == "eos" and (not toks or toks[-1] not in proof["stop_ids"]):
        return False, len(toks) - 1, "says it stopped on a stop token but didn't"
    if proof["stop"] == "length" and toks and toks[-1] in proof["stop_ids"]:
        return False, len(toks) - 1, "should have stopped at a stop token"
    return True, None, ""


def check_logits(model, proof, witness, c):
    """Recompute call c's logits from its last layer's output in the witness (checked against the receipt first):
    the final norm and the head, as at the end of forward. True if they hash to the receipt's."""
    receipt = proof["receipt"]
    call, li = receipt["calls"][c], len(model.layers) - 1
    w = witness[c]["steps"][li]
    x = _verified(w["out"], w["shape"], call["steps"][li]["out"], f"call {c} layer {li}'s output")
    S = len(call["ids"])
    flag = core.packed_int8_activations()
    core.set_packed_int8_activations(receipt["int8_activations"])
    try:
        x = x.slice(1, S - 1, S).rms_norm(model.final_norm, model.cfg.rms_norm_eps)
        logits = model.lm_head.matmul(x)
    finally:
        core.set_packed_int8_activations(flag)
    return _h(logits.tobytes()) == call["logits"]


def replay(model, proof):
    """Run the rule again from the proof's model id, prompt, settings and salt. True if it gives the same tokens and
    the same receipt, bit for bit, plus the replayed (proof, witness)."""
    p = proof["params"]
    again, wit = prove(model, proof["prompt"], len(proof["tokens"]), proof["model"], p["temperature"], p["top_k"],
                       p["top_p"], p["min_p"], p["repetition_penalty"], proof["salt"], tuple(proof["stop_ids"]))
    same = (again["tokens"] == proof["tokens"] and again["seed"] == proof["seed"]
            and chain(again["receipt"]) == chain(proof["receipt"])
            and [c["logits"] for c in again["receipt"]["calls"]] == [c["logits"] for c in proof["receipt"]["calls"]])
    return same, again, wit
