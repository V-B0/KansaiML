"""Speculative decoding.

  * GREEDY EXACTNESS: with any draft -- n-gram lookup, a draft model, an
    oracle that is always right, pure noise that is always wrong -- the
    generated tokens equal plain greedy decoding's, token for token. This
    exercises every path through the verify-and-roll-back logic (all guesses
    accepted, none accepted, a stop token inside the accepted run, the
    length limit landing mid-draft, prefix reuse across turns).
  * SAMPLING CORRECTNESS: the rejection scheme must sample from exactly the
    target model's distribution whatever the draft proposes. The joint
    distribution of the first two sampled tokens is compared with the exact
    one computed from the target's own logits.
"""

import itertools
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

try:
    import numpy as np
except ImportError:
    print("numpy not installed: skipping test_speculative.py")
    sys.exit(0)

from _llm_fixtures import make_checkpoint
from kansai import _core as core
from kansai import llm

np.seterr(all="ignore")
CFG = dict(model_type="llama", hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=8,
           num_key_value_heads=2, vocab_size=101, rms_norm_eps=1e-5, rope_theta=10000.0,
           max_position_embeddings=256, tie_word_embeddings=False, hidden_act="silu")


class Oracle:
    """Always proposes exactly what plain greedy decoding will produce next."""
    needs_distribution = False

    def __init__(self, truth, prompt_len):
        self.truth, self.n = truth, prompt_len

    def propose(self, tokens, k, sampling=None):
        i = len(tokens) - self.n
        return self.truth[i:i + k], None


class Noise:
    """Always proposes garbage (a token the target will essentially never choose)."""
    needs_distribution = False

    def __init__(self, vocab):
        self.vocab = vocab
        self.i = 0

    def propose(self, tokens, k, sampling=None):
        self.i += 1
        return [(self.i * 37 + j * 11) % self.vocab for j in range(k)], None


with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as d2:
    make_checkpoint(d, CFG, seed=5)
    make_checkpoint(d2, CFG, seed=77)
    target = llm.load_model(d, fmt="bf16", head_fmt="bf16")
    quantized_twin = llm.load_model(d, fmt="q4nl", group=32)   # same weights at 4 bits: close to the target, but q != p
    other = llm.load_model(d2, fmt="bf16", head_fmt="bf16")
    # repetitive prompt so the n-gram lookup has something to find
    prompt = [3, 14, 15, 9, 26, 5, 35, 8, 97, 93, 3, 14, 15, 9, 26, 5, 35]

    plain = llm.Session(target, max_len=160)
    truth = plain.generate(prompt, max_new_tokens=60, temperature=0.0).ids
    assert len(truth) == 60

    drafts = {
        "prompt lookup": llm.PromptLookup(),
        "oracle (always right)": Oracle(truth, len(prompt)),
        "noise (always wrong)": Noise(CFG["vocab_size"]),
        "unrelated draft model": llm.ModelDraft(other, 160),
        "the target as its own draft": llm.ModelDraft(target, 160),
    }
    for name, dr in drafts.items():
        for k in (1, 3, 7):
            sess = llm.SpeculativeSession(target, dr, draft_k=k, max_len=160, adaptive=False)
            got = sess.generate(prompt, max_new_tokens=60, temperature=0.0).ids
            assert got == truth, (name, k, got, truth)
        print(f"greedy output identical to plain decoding with draft = {name} (k = 1, 3, 7); "
              f"last run accepted {sess.stats['accepted']}/{sess.stats['drafted']} guesses")
    # the extremes behave as they should
    s_or = llm.SpeculativeSession(target, Oracle(truth, len(prompt)), draft_k=4, max_len=160, adaptive=False)
    s_or.generate(prompt, max_new_tokens=60, temperature=0.0)
    assert s_or.stats["accepted"] == s_or.stats["drafted"] > 0
    s_no = llm.SpeculativeSession(target, Noise(101), draft_k=4, max_len=160, adaptive=False)
    s_no.generate(prompt, max_new_tokens=60, temperature=0.0)
    assert s_no.stats["accepted"] <= 2     # noise essentially never matches
    self_draft = llm.SpeculativeSession(target, llm.ModelDraft(target, 160), draft_k=4, max_len=160, adaptive=False)
    self_draft.generate(prompt, max_new_tokens=60, temperature=0.0)
    assert self_draft.acceptance() > 0.95, self_draft.acceptance()
    print(f"acceptance: oracle {s_or.acceptance():.2f}, noise {s_no.acceptance():.2f}, the target drafting for itself {self_draft.acceptance():.2f}")

    # the adaptive controller: exact whatever it decides, stops drafting when guesses keep failing, and keeps
    # drafting when they succeed
    ad_noise = llm.SpeculativeSession(target, Noise(101), draft_k=6, max_len=160, adaptive=True)
    assert ad_noise.generate(prompt, max_new_tokens=60, temperature=0.0).ids == truth
    fixed_noise = llm.SpeculativeSession(target, Noise(101), draft_k=6, max_len=160, adaptive=False)
    fixed_noise.generate(prompt, max_new_tokens=60, temperature=0.0)
    assert ad_noise.stats["drafted"] < fixed_noise.stats["drafted"] / 2, (ad_noise.stats, fixed_noise.stats)
    ad_oracle = llm.SpeculativeSession(target, Oracle(truth, len(prompt)), draft_k=6, max_len=160, adaptive=True)
    assert ad_oracle.generate(prompt, max_new_tokens=60, temperature=0.0).ids == truth
    assert ad_oracle.acceptance() == 1.0 and ad_oracle.stats["drafted"] > 20
    print(f"adaptive controller: exact; drafted {ad_noise.stats['drafted']} guesses against pure noise (a fixed k drafts {fixed_noise.stats['drafted']}), "
          f"{ad_oracle.stats['drafted']} against a perfect oracle: OK")

    # stop token inside an accepted run, and length limits landing in the middle of a draft
    for stop_at in (3, 11, 40):
        stop = truth[stop_at]
        first = truth.index(stop)
        sess = llm.SpeculativeSession(target, Oracle(truth, len(prompt)), draft_k=6, max_len=160)
        g = sess.generate(prompt, max_new_tokens=60, temperature=0.0, stop_ids={stop})
        assert g.ids == truth[:first] and g.stop_reason == "eos", (stop_at, g.ids, truth[:first])
    for n in (1, 2, 5, 6, 7, 13):
        sess = llm.SpeculativeSession(target, Oracle(truth, len(prompt)), draft_k=6, max_len=160)
        assert sess.generate(prompt, max_new_tokens=n, temperature=0.0).ids == truth[:n], n
    print("stop tokens inside accepted runs and length limits mid-draft are handled exactly: OK")

    # the cache after a speculative generation is a clean prefix: continuing the conversation reuses it and stays exact
    sess = llm.SpeculativeSession(target, llm.PromptLookup(), draft_k=5, max_len=160)
    g1 = sess.generate(prompt, max_new_tokens=20, temperature=0.0)
    turn2 = prompt + g1.ids + [7, 8, 9]
    g2 = sess.generate(turn2, max_new_tokens=25, temperature=0.0)
    ref2 = llm.Session(target, max_len=160).generate(turn2, max_new_tokens=25, temperature=0.0).ids
    assert g2.ids == ref2
    assert g2.prefill_tokens < len(turn2) - 10, "the second turn should reuse the cached prefix"
    print("a second turn reuses the rolled-back cache and stays exact: OK")

    # greedy with a repetition penalty (the penalized argmax) is also identical
    ref = llm.Session(target, max_len=160).generate(prompt, max_new_tokens=30, temperature=0.0, repetition_penalty=1.3).ids
    got = llm.SpeculativeSession(target, llm.PromptLookup(), draft_k=4, max_len=160).generate(
        prompt, max_new_tokens=30, temperature=0.0, repetition_penalty=1.3).ids
    assert got == ref
    print("greedy + repetition penalty identical too: OK")

    # ---- sampling: the output distribution must be the target's, whatever the draft does
    ctx = prompt[:8]
    V = CFG["vocab_size"]
    TK = 3
    def row_probs(tokens):
        c = target.new_cache(64)
        lg = target.forward(tokens, c)
        ids, probs = core.Sampler(0).distribution(lg, V, 1.0, TK, 1.0, 0.0, 1.0, [])
        return dict(zip(ids, probs))
    p1 = row_probs(ctx)
    exact = {}
    for t1, pr1 in p1.items():
        for t2, pr2 in row_probs(ctx + [t1]).items():
            exact[(t1, t2)] = pr1 * pr2

    class TopOne:
        """Proposes the target's current favourite continuation (right about half the time)."""
        needs_distribution = False
        def __init__(self): self.tm = target
        def propose(self, tokens, k, sampling=None):
            c = self.tm.new_cache(64)
            lg = self.tm.forward(tokens, c)
            out, cur = [], list(tokens)
            for _ in range(k):
                t = core.Tensor.argmax_rows(lg)[0]
                out.append(t); cur.append(t)
                lg = self.tm.forward(cur, self.tm.new_cache(64))
            return out, None

    trials = 4000
    for dname, mk in [("one-hot favourite guesser", lambda: TopOne()),
                      ("unrelated sampled draft model", lambda: llm.ModelDraft(other, 160, seed=3)),
                      ("4-bit twin of the target (q close to p)", lambda: llm.ModelDraft(quantized_twin, 160, seed=4)),
                      ("prompt lookup", lambda: llm.PromptLookup())]:
        sess = llm.SpeculativeSession(target, mk(), draft_k=3, max_len=160, seed=2024)
        counts = {}
        for _ in range(trials):
            g = sess.generate(ctx, max_new_tokens=2, temperature=1.0, top_k=TK, top_p=1.0)
            key = tuple(g.ids)
            counts[key] = counts.get(key, 0) + 1
        assert set(counts) <= set(exact), (dname, set(counts) - set(exact))
        worst = max(abs(counts.get(k, 0) / trials - v) for k, v in exact.items())
        # 3 sigma of a binomial proportion at p ~ 0.25 over 4000 trials is ~0.020
        assert worst < 0.025, (dname, worst, counts, exact)
        if "twin" in dname:
            assert 0.2 < sess.stats["accepted"] / sess.stats["drafted"] < 0.999, "the twin should be accepted often but not always"
        print(f"sampling with {dname}: joint distribution of the first two tokens matches the target's "
              f"(max deviation {worst:.4f} over {len(exact)} cells, accepted {sess.stats['accepted']}/{sess.stats['drafted']})")

print("\nSpeculative decoding test passed.")
