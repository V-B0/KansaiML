"""Proof of first sample (llm.firstsample) on the tiny K2 fixture, in both activation modes: proving changes no bit; an
honest proof checks from its logits alone and replays exactly; answers drawn with other seeds, a forced token and
doctored logits are each caught, at the step they change."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import numpy as np
from _k2_fixture import build_k2
from kansai import _core as core
from kansai import llm
from kansai.llm import firstsample as F
from kansai.llm import receipt as R

np.seterr(all="ignore")
PROMPT, N, MID = [3, 1, 4, 1, 5, 9, 2, 6], 14, "fixture"
SET = dict(temperature=1.3, top_k=0, top_p=1.0)            # a flat distribution, so draws differ between seeds

with tempfile.TemporaryDirectory() as tmp:
    path, _ = build_k2(tmp)
    model = llm.load(path)
    V = model.cfg.vocab_size
    for flag in (True, False):
        core.set_packed_int8_activations(flag)
        proof, wit = F.prove(model, PROMPT, N, MID, **SET)
        toks = proof["tokens"]
        assert len(toks) == N and len(proof["receipt"]["calls"]) == N

        # proving changes no bit: the same rule without a Recorder gives the same tokens and logits
        cache, logits, plain, hist = model.new_cache(len(PROMPT) + N + 1), None, [], list(PROMPT)
        logits = model.forward(PROMPT, cache)
        for t in range(N):
            assert F._h(logits.tobytes()) == proof["receipt"]["calls"][t]["logits"], f"logits differ at {t}"
            ids, probs = F._distribution(logits, V, proof["params"], hist)
            plain.append(F.draw(ids, probs, F.uniform(proof["seed"], t)))
            hist.append(plain[-1])
            if t + 1 < N:
                logits = model.forward([plain[-1]], cache)
        assert plain == toks
        print(f"int8 {flag}: proving changes no bit ({N} tokens, {len(set(toks))} distinct): OK")

        ok, at, why = F.check_samples(proof, wit, V)
        assert ok, (at, why)
        same, _, _ = F.replay(model, proof)
        assert same
        assert all(F.check_logits(model, proof, wit, c) for c in range(N))
        rng = np.random.default_rng(1)
        for c, li in [R.steps(proof["receipt"])[i] for i in rng.choice(len(R.steps(proof["receipt"])), 6, replace=False)]:
            assert all(R.check_layer(model, proof["receipt"], wit, c, li).values())
        print(f"int8 {flag}: the honest proof checks from its logits, replays exactly, and its logits and layers check: OK")

        # best of five: answers drawn with other seeds, shown as the rule's
        caught = 0
        for salt in "1234":
            alt, awit = F.prove(model, PROMPT, N, MID, salt=salt, **SET)
            ok, at, why = F.check_samples(alt, awit, V)          # under its own salt it is a valid proof...
            assert ok
            alt["salt"], alt["seed"] = "", proof["seed"]         # ...but not of the canonical answer
            ok, at, why = F.check_samples(alt, awit, V)
            first = next((t for t in range(N) if alt["tokens"][t] != toks[t]), None)
            if first is None:
                assert ok
            else:
                assert not ok and at == first and why == "the token isn't the rule's draw", (at, first, why)
                caught += 1
            alt["seed"] = F.seed_of(MID, alt["params"], PROMPT, "1")   # or relabelled with a seed that isn't the salt's
            assert F.check_samples(alt, awit, V)[2].startswith("the seed isn't")
        assert caught >= 3
        print(f"int8 {flag}: {caught} of 4 other-seed answers caught at their first differing token: OK")

        # a forced token at step 9 (the rest drawn honestly after it)
        ids, probs = F._distribution(core.from_bytes(wit[9]["logits"], core.DType.float32, [1, 1, V]), V, proof["params"], PROMPT + toks[:9])
        other = next(int(i) for i in ids if int(i) != toks[9])
        forced, fwit = F.prove(model, PROMPT, N, MID, _cheat={"force": {9: other}}, **SET)
        assert F.check_samples(forced, fwit, V)[:2] == (False, 9)
        # doctored logits at call 5: the draws check out, but the logits don't come from the model
        def boost(lg):
            a = np.frombuffer(lg.tobytes(), np.float32).copy()
            a[other] += 8.0
            return core.from_bytes(a, core.DType.float32, list(lg.shape))
        doc, dwit = F.prove(model, PROMPT, N, MID, _cheat={"doctor": {5: boost}}, **SET)
        assert F.check_samples(doc, dwit, V)[0]
        assert [F.check_logits(model, doc, dwit, c) for c in range(N)] == [c != 5 for c in range(N)]
        assert not F.replay(model, doc)[0]
        # the stop rule
        stop = toks[3]
        sp, swit = F.prove(model, PROMPT, N, MID, stop_ids=(stop,), **SET)
        k = toks.index(stop)
        assert sp["stop"] == "eos" and sp["tokens"] == toks[:k + 1] and F.check_samples(sp, swit, V)[0]
        sp2 = dict(sp, stop="length")
        assert not F.check_samples(sp2, swit, V)[0]
        print(f"int8 {flag}: a forced token is caught at its step, doctored logits pass the draws but fail at their call, stops check: OK")
    core.set_packed_int8_activations(True)
