"""The C++ token sampler: greedy, the exact temperature distribution, and
each filter (top-k, top-p, min-p, repetition penalty) checked against the
distribution computed by hand."""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from kansai import _core as core

logits_list = [2.0, 1.0, 0.5, 0.0, -1.0, -3.0]
V = len(logits_list)
L = core.from_flat(logits_list, [1, 1, V])   # shaped like the model's output


def softmax(xs, T=1.0):
    m = max(xs)
    e = [math.exp((x - m) / T) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def freqs(sampler, n=60000, **kw):
    c = [0] * V
    for _ in range(n):
        c[sampler.sample(L, V, **kw)] += 1
    return [v / n for v in c]


s = core.Sampler(1234)
assert all(s.sample(L, V, temperature=0.0) == 0 for _ in range(5))
print("temperature 0 is argmax: OK")

for T in (1.0, 0.5, 1.7):
    got = freqs(s, temperature=T, top_k=0, top_p=1.0)
    want = softmax(logits_list, T)
    worst = max(abs(a - b) for a, b in zip(got, want))
    assert worst < 0.012, (T, got, want)
    print(f"temperature {T}: empirical == softmax(logits/T) (max dev {worst:.4f})")

got = freqs(s, temperature=1.0, top_k=2, top_p=1.0)
want = softmax(logits_list[:2])
assert got[2:] == [0.0] * (V - 2) and abs(got[0] - want[0]) < 0.012, got
print("top_k=2 samples only the two best, renormalized: OK")

# top_p: smallest prefix of the sorted distribution reaching p
p = softmax(logits_list)
cum, keep = 0.0, 0
for q in p:
    cum += q
    keep += 1
    if cum >= 0.7:
        break
got = freqs(s, temperature=1.0, top_k=0, top_p=0.7)
assert all(g == 0.0 for g in got[keep:]) and all(g > 0.0 for g in got[:keep]), (got, keep)
z = sum(p[:keep])
assert max(abs(got[i] - p[i] / z) for i in range(keep)) < 0.012
print(f"top_p=0.7 keeps exactly the {keep} most likely tokens, renormalized: OK")

# min_p: drop tokens whose probability is below min_p * the best token's
got = freqs(s, temperature=1.0, top_k=0, top_p=1.0, min_p=0.3)
kept = [i for i in range(V) if p[i] >= 0.3 * p[0]]
assert [i for i in range(V) if got[i] > 0] == kept, (got, kept)
print("min_p=0.3 drops the tokens below 30% of the best's probability: OK")

# repetition penalty (HF semantics): positive logits divided, negative multiplied
shifted = core.from_flat([2.0, 1.9, -1.0], [3])
assert core.Sampler(0).sample(shifted, 3, temperature=0.0) == 0
assert core.Sampler(0).sample(shifted, 3, temperature=0.0, repetition_penalty=1.5, history=[0]) == 1
neg = core.from_flat([-1.0, -1.1, -5.0], [3])
assert core.Sampler(0).sample(neg, 3, temperature=0.0, repetition_penalty=1.5, history=[0]) == 1   # -1.0 -> -1.5
print("repetition penalty divides positive / multiplies negative logits of seen tokens: OK")

# reproducible per seed, different across seeds
a = [core.Sampler(7).sample(L, V, temperature=1.0, top_k=0, top_p=1.0) for _ in range(1)]
sa, sb, sc = core.Sampler(7), core.Sampler(7), core.Sampler(8)
seq = lambda smp: [smp.sample(L, V, temperature=1.0, top_k=0, top_p=1.0) for _ in range(40)]
assert seq(sa) == seq(sb) and seq(core.Sampler(7)) != seq(sc)
print("same seed -> same stream, different seed -> different: OK")

# reads the LAST `vocab` entries of a larger tensor
big = core.from_flat([100.0] * 4 + logits_list, [10])
assert core.Sampler(0).sample(big, V, temperature=0.0) == 0
for bad in (lambda: core.Sampler(0).sample(L, V + 1), lambda: core.Sampler(0).sample(L.to("float16"), V)):
    try:
        bad()
    except RuntimeError:
        pass
    else:
        raise AssertionError("bad sampler input accepted")
print("\nSampler test passed.")
